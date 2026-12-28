//! Map a pasted stack trace onto indexed symbols.
//!
//! Rust module paths are matched against the workspace's `Cargo.toml`
//! packages under the conventional `<crate>/src/` layout; a `[lib]` or
//! `[[bin]]` target with a `path` outside `src/` is not modelled, so frames
//! from it fall back to bare-name leads.

use std::collections::HashMap;
use std::path::Path;
use std::sync::LazyLock;

use anyhow::Result;
use codesage_protocol::{
    FromTraceReport, FromTraceRequest, Handle, Language, Symbol, SymbolKind, TraceFrame,
    TraceFrameStatus, TraceSymbol,
};
use codesage_storage::Database;
use regex::Regex;

/// Order in `frames` of every report; Python tracebacks and Xdebug input are
/// reversed to match.
pub const TRACE_ORDER: &str = "innermost-first";

/// A frame as printed, before any index lookup.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawFrame {
    pub raw: String,
    pub function: Option<String>,
    pub file: Option<String>,
    pub line: Option<u32>,
}

/// Where a format's `file:line` points relative to the named function.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Location {
    /// Inside the named function's body (every format but PHP).
    InBody,
    /// The call site of the named function, in the caller's body. PHP's
    /// `#0 file(123): Foo->bar()` says `bar` was invoked at `file:123`, so the
    /// symbol spanning that line is the caller, not `bar`.
    CallSite,
}

/// How a multi-stack report orders its stacks so that `frames[0]` is the
/// innermost frame of the root cause.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StackOrder {
    /// The first stack printed is the root cause (ASan access → freed →
    /// allocated).
    AsPrinted,
    /// As printed, which puts the cause first in PHP's own `Next` chains. The
    /// `[previous exception]` stacks of a Monolog entry are printed after the
    /// exception they caused and come before it, the last one first.
    PreviousFirst,
    /// As printed, but an exception group's own stack comes after those of its
    /// sub-exceptions: the group is raised where the failures were collected,
    /// often inside `asyncio.TaskGroup` (Python). The `Current thread` of a
    /// `faulthandler` dump comes before the dump's other threads.
    GroupsLast,
    /// The last stack printed is the root cause (Java `Caused by:` chains).
    Reversed,
    /// The `[running]` goroutine first, the rest as printed.
    RunningFirst,
}

struct Format {
    name: &'static str,
    location: Location,
    /// Frames of one stack, innermost first.
    extract: fn(&[&str]) -> Vec<RawFrame>,
    /// A line matching this starts a new stack; `None` means one stack.
    separator: Option<&'static LazyLock<Regex>>,
    stack_order: StackOrder,
    /// Definition languages a bare function name may be matched against.
    languages: &'static [Language],
    /// The index stores absolute fully qualified names for this language
    /// (PHP `Ns\Class\method`, Java `pkg.Class.method`), so a stored name
    /// shorter than the printed one is a different, shallower namespace,
    /// not a partial spelling of the same definition.
    qualified_names_absolute: bool,
}

/// Longest `candidates` list on a frame; `candidates_total` keeps the count.
const MAX_CANDIDATES: usize = 10;
/// Weak name-only leads get a smaller cap to leave room for other frames.
const MAX_CANDIDATES_NAME_ONLY: usize = 5;

const FORMATS: &[Format] = &[
    Format {
        name: "python",
        location: Location::InBody,
        extract: extract_python,
        separator: Some(&PY_SEP),
        stack_order: StackOrder::GroupsLast,
        languages: &[Language::Python],
        qualified_names_absolute: false,
    },
    Format {
        name: "php",
        location: Location::CallSite,
        extract: extract_php,
        separator: Some(&PHP_SEP),
        stack_order: StackOrder::PreviousFirst,
        languages: &[Language::Php],
        qualified_names_absolute: true,
    },
    Format {
        name: "php-xdebug",
        location: Location::CallSite,
        extract: extract_xdebug,
        separator: None,
        stack_order: StackOrder::AsPrinted,
        languages: &[Language::Php],
        qualified_names_absolute: true,
    },
    Format {
        name: "rust",
        location: Location::InBody,
        extract: extract_rust,
        separator: Some(&RUST_SEP),
        stack_order: StackOrder::AsPrinted,
        languages: &[Language::Rust],
        qualified_names_absolute: false,
    },
    Format {
        name: "java",
        location: Location::InBody,
        extract: extract_java,
        separator: Some(&JAVA_SEP),
        stack_order: StackOrder::Reversed,
        languages: &[Language::Java],
        qualified_names_absolute: true,
    },
    Format {
        name: "go",
        location: Location::InBody,
        extract: extract_go,
        separator: Some(&GO_SEP),
        stack_order: StackOrder::RunningFirst,
        languages: &[Language::Go],
        qualified_names_absolute: false,
    },
    Format {
        name: "node",
        location: Location::InBody,
        extract: extract_node,
        separator: None,
        stack_order: StackOrder::AsPrinted,
        languages: &[Language::JavaScript, Language::TypeScript],
        qualified_names_absolute: false,
    },
    Format {
        name: "gdb-asan",
        location: Location::InBody,
        extract: extract_gdb_asan,
        separator: Some(&ASAN_SEP),
        stack_order: StackOrder::AsPrinted,
        languages: &[Language::C, Language::Cpp],
        qualified_names_absolute: false,
    },
];

macro_rules! re {
    ($name:ident, $pat:literal) => {
        static $name: LazyLock<Regex> = LazyLock::new(|| Regex::new($pat).expect("static regex"));
    };
}

// Optional Windows drive letter ahead of a path, so `C:\src\a.js:1:2` keeps
// its drive instead of splitting at the first colon.
//
// An exception group prints its frames behind a `|` margin. A `faulthandler`
// dump prints `line 3 in f`, without the comma, and `???` for an unknown line.
re!(
    PY_FRAME,
    r#"^\s*(?:\|\s*)?File "(?P<file>[^"]+)", line (?:(?P<line>\d+)|\?\?\?)(?:,? in (?P<func>\S+))?"#
);
// Besides tracebacks: a thread of a `faulthandler` dump, gdb's `py-bt`, and
// the stack that `logging` or `Task.print_stack()` prints.
re!(
    PY_SEP,
    r"^\s*(?:(?:[+|]\s*)?(?:Exception Group )?Traceback \(most recent call last\):|(?:\+-)?\+-{16}|(?:\|\s*)?(?:During handling of the above exception|The above exception was the direct cause)|(?:(?:Current thread|Thread) 0x.*|(?:Stack|Traceback)(?: for <.*>)?) \(most recent call (?:first|last)\):)"
);
re!(
    PY_INNERMOST_FIRST,
    r#"^\s*(?:Traceback \(most recent call first\):|File "[^"]+", line [\d?]+ in )"#
);
re!(PY_THREAD, r"^\s*(?P<name>Current thread|Thread) 0x");
// An absolute path may hold spaces and parentheses, and ends in
// `(12) : eval()'d code` for evaluated code; `(line): ` closes it.
re!(
    PHP_FRAME,
    r"^\s*#\d+\s+(?:\[internal function\]|(?P<file>[^\s(]+|(?:phar://)?(?:/|[A-Za-z]:[/\\]).*?)\((?P<line>\d+)\)): (?P<call>.+)"
);
re!(PHP_MAIN, r"^\s*#\d+\s+\{main\}\s*$");
re!(PHP_EVAL, r"^(?P<file>.+?)\((?P<line>\d+)\) : ");
// Where an exception was thrown or an error raised. `.* in ` is greedy so a
// message that itself contains " in " does not truncate the path; the last one
// is PHP's. Only an absolute path may hold spaces, so `php_site` tries both.
re!(
    PHP_SITE,
    r"^.* in (?P<file>(?:phar://)?(?:/|\\\\|[A-Za-z]:[/\\]).*?)(?::(?P<line>\d+)| on line (?P<on_line>\d+))"
);
re!(
    PHP_SITE_RELATIVE,
    r"^.* in (?P<file>[^\s:(]+)(?::(?P<line>\d+)| on line (?P<on_line>\d+))"
);
re!(PHP_SITE_AT_END, r" in \S.*(?::\d+| on line \d+)\s*$");
// Monolog closes the exception right after the line: ` at a.php:12)`.
re!(
    MONOLOG_SITE,
    r#"^.* at (?P<file>(?:phar://)?(?:/|\\\\|[A-Za-z]:[/\\]).*?):(?P<line>\d+)\)(?:"[,}]|\s*$)"#
);
// First line of an error as PHP prints it.
re!(
    PHP_PLAIN_ERROR,
    r"^\s*(?:PHP )?(?:Fatal error|Warning|Notice|Deprecated|Parse error|Uncaught [A-Za-z\\_]+|Next [A-Za-z\\_]+)"
);
// The same in a log, which puts a timestamp, `PHP message: ` or Apache's fields
// ahead of `PHP Fatal error:`.
re!(
    PHP_ERROR,
    r"^(?:.*\bPHP |\s*)(?:Fatal error|Warning|Notice|Deprecated|Parse error|Uncaught [A-Za-z\\_]+|Next [A-Za-z\\_]+)"
);
re!(MONOLOG_EXCEPTION, r"\[object\] \([^(]+\(code: ");
re!(
    PHP_SEP,
    r"^\[\d+-[\w-]+[ T]\d+:\d+:[^\]]+\] |^(?:.*\bPHP |\s*)(?:Fatal error|Warning|Notice|Deprecated|Parse error|Uncaught [A-Za-z\\_]+|Next [A-Za-z\\_]+)|^\s*\[previous exception\] |\[object\] \([^(]+\(code: "
);
re!(PHP_TRACE, r"^\s*(?:Stack trace:|\[stacktrace\])\s*$");
// Apache and Monolog's default format write a line break as `\n`. Splitting
// only ahead of a known line, or of the quote that ends Monolog's string, keeps
// a path such as `C:\new\a.php` whole.
re!(
    PHP_BREAK,
    r#"(?:\\n)+\s*(?P<next>Stack trace:|\[stacktrace\]|\[previous exception\] |#\d+ |Next [A-Za-z\\_]+|thrown in |"[,}])"#
);
// Xdebug `Call Stack:` table: `N  time  memory  func()  file:line`, or the
// compact `N. func() file:line` form.
re!(
    XDEBUG_FRAME,
    r"^\s*(?:[\d.]+\s+\d+\s+)?\d+[.)]?\s+(?P<func>[^\s(]+)\((?:[^()]|\([^()]*\))*\)\s+(?P<file>(?:[A-Za-z]:)?[^\s:]+):(?P<line>\d+)\s*$"
);
// The same line with an absolute path, which may hold spaces.
re!(
    XDEBUG_ABSOLUTE,
    r"^\s*(?:[\d.]+\s+\d+\s+)?\d+[.)]?\s+(?P<call>\S.*\))\s+(?P<file>(?:phar://)?(?:/|[A-Za-z]:[/\\]).*):(?P<line>\d+)\s*$"
);
re!(
    RUST_FRAME,
    r"^\s*(?P<n>\d+):\s+(?:0x[0-9a-fA-F]+ - )?(?P<func>\S.*?)\s*$"
);
re!(RUST_AT, r"^\s+at (?P<file>\S+?):(?P<line>\d+)(?::\d+)?\s*$");
// Rust 1.91 added the thread id: `thread 'main' (4242) panicked at`.
re!(RUST_SEP, r"^thread '.*'(?: \(\d+\))? panicked at ");
re!(
    RUST_PANIC,
    r"panicked at (?P<file>\S+?):(?P<line>\d+)(?::\d+)?:?\s*$"
);
// Logback and Log4j append the jar: `(Foo.java:12) ~[app.jar:1.0]`.
re!(
    JAVA_FRAME,
    r"^\s*at (?P<func>[^\s(]+)\((?P<file>[^:)]+)(?::(?P<line>\d+))?\)(?:\s+~?\[[^\]]*\])?\s*$"
);
re!(JAVA_SEP, r"^\s*(?:Caused by|Suppressed):");
re!(JAVA_SUPPRESSED, r"^\s*Suppressed:");
// Go prints type arguments as `[...]`, a range-over-func loop body as
// `f-range1`, and a dot in the last import path element as `%2e`.
re!(
    GO_FUNC,
    r"^(?P<func>[A-Za-z_][\w./%\-]*?(?:\.\(\*?\w+(?:\[\.\.\.\])?\))?(?:\.\w+(?:\[\.\.\.\]|-range\d+)*)+)\((?:[^()]|\([^()]*\))*\)\s*$"
);
// `GOTRACEBACK=system` adds ` fp=0x… sp=0x… pc=0x…` here and
// ` gp=0x… m=0 mp=0x…` to the goroutine header.
re!(
    GO_LOC,
    r"^\s+(?P<file>\S.*?\.go):(?P<line>\d+)(?:\s+\+0x[0-9a-fA-F]+)?(?:\s+(?:fp|sp|pc)=0x[0-9a-fA-F]+)*\s*$"
);
re!(GO_SEP, r"^goroutine \d+ (?:\w+=\w+ )*\[");
// ES modules print `file://` URLs. Only an absolute path may hold spaces or
// parentheses (`/srv/app/(shop)/page.js`), so `eval at f (…)` is no path. A
// function name may hold spaces: `get total`, `Object.run [as go]`.
re!(
    NODE_FRAME,
    r"^\s*at (?:async )?(?:new )?(?:(?P<func>[^\s(][^(]*) \()?(?P<file>(?:node:|[A-Za-z]:)?[^\s():]+|(?:file://)?(?:/?[A-Za-z]:)?[/\\][^:]*):(?P<line>\d+):\d+\)?\s*$"
);
// The rest of the line is scanned by `cpp_frame`: a C++ signature nests
// brackets without limit, and both it and the path may hold spaces.
re!(GDB_HEAD, r"^\s*#\d+\s+(?P<addr>0x[0-9a-fA-F]+ in )?");
re!(GDB_LOC, r"^(?P<file>(?:[A-Za-z]:)?[^:]+):(?P<line>\d+)");
re!(GDB_ABSOLUTE, r"^(?:/|[A-Za-z]:[/\\])");
re!(GDB_RELATIVE, r"^(?:[A-Za-z]:)?[^\s:(][^\s:]*:\d+");
re!(GDB_MODULE, r"\+0x[0-9a-fA-F]+\)$");
re!(
    GDB_UNKNOWN,
    r"^\s*#\d+\s+(?:0x[0-9a-fA-F]+ in )?\?\?\s*\(\)"
);
re!(
    ASAN_SEP,
    r"^\s*(?:freed by thread|previously allocated by thread|(?:Direct|Indirect) leak of)"
);
re!(RUST_HASH, r"::h[0-9a-f]{16}$");

fn cap_u32(caps: &regex::Captures<'_>, name: &str) -> Option<u32> {
    caps.name(name).and_then(|m| m.as_str().parse().ok())
}

fn cap_str(caps: &regex::Captures<'_>, name: &str) -> Option<String> {
    caps.name(name).map(|m| m.as_str().to_string())
}

fn extract_python(lines: &[&str]) -> Vec<RawFrame> {
    let mut frames: Vec<RawFrame> = lines
        .iter()
        .filter_map(|l| {
            let caps = PY_FRAME.captures(l)?;
            Some(RawFrame {
                raw: l.trim_end().to_string(),
                function: cap_str(&caps, "func"),
                file: cap_str(&caps, "file"),
                line: cap_u32(&caps, "line"),
            })
        })
        .collect();
    if !lines.iter().any(|l| PY_INNERMOST_FIRST.is_match(l)) {
        frames.reverse();
    }
    frames
}

/// The function printed ahead of its arguments. A closure's name holds
/// parentheses of its own from PHP 8.4 on: `{closure:App\Foo::bar():12}`.
fn php_callee(call: &str) -> Option<String> {
    let mut depth = 0usize;
    let end = call.find(|c: char| {
        match c {
            '{' => depth += 1,
            '}' => depth = depth.saturating_sub(1),
            _ => {}
        }
        depth == 0 && (c == '(' || c.is_whitespace())
    });
    // A closure's path may hold a lone brace, which leaves no end.
    let name = &call[..end.or_else(|| call.find('('))?];
    if !call[name.len()..].starts_with('(') {
        return None;
    }
    (!name.is_empty()).then(|| php_unescape(name))
}

/// A field of an escaped log line as PHP had it: Apache and Monolog write each
/// backslash twice, and Apache a quote as `\"` and a byte outside ASCII as
/// `\xc3`. Text with any other backslash, such as `C:\srv\a.php`, is not escaped.
fn php_unescape(text: &str) -> String {
    let unescaped = || {
        let mut out = Vec::with_capacity(text.len());
        let mut rest = text;
        while let Some(at) = rest.find('\\') {
            out.extend_from_slice(&rest.as_bytes()[..at]);
            let (byte, len) = match rest.as_bytes().get(at + 1)? {
                b'x' => (u8::from_str_radix(rest.get(at + 2..at + 4)?, 16).ok()?, 4),
                c @ (b'\\' | b'"') => (*c, 2),
                _ => return None,
            };
            out.push(byte);
            rest = &rest[at + len..];
        }
        out.extend_from_slice(rest.as_bytes());
        String::from_utf8(out).ok()
    };
    unescaped().unwrap_or_else(|| text.to_string())
}

/// Code run by `eval()` has no file of its own, so its frames point at the
/// `eval()` call: `a.php(12) : eval()'d code` line 3 is `a.php` line 12.
fn php_location(file: &str, line: Option<u32>) -> (Option<String>, Option<u32>) {
    match PHP_EVAL.captures(file) {
        Some(caps) => (Some(php_unescape(&caps["file"])), cap_u32(&caps, "line")),
        None => (Some(php_unescape(file)), line),
    }
}

/// Where the message of a PHP error ends in ` in file:line`. A message can name
/// a path and a line too, so the form that ends later is PHP's. When both end at
/// the same line number, the absolute path holds an ` in ` of its own.
fn php_site(l: &str) -> Option<regex::Captures<'_>> {
    let end = |caps: &regex::Captures<'_>| caps.get(0).map(|m| m.end());
    [&PHP_SITE, &PHP_SITE_RELATIVE]
        .into_iter()
        .filter_map(|form| form.captures(l))
        .reduce(|a, b| if end(&b) > end(&a) { b } else { a })
}

/// Whether `lines` go on with the trace of the exception the line before names:
/// a header, `Stack trace:` or `[stacktrace]`, and a PHP frame. Other runtimes
/// print the same header.
fn php_trace_header<'a>(lines: &[&'a str]) -> Option<&'a str> {
    let (header, frame) = (lines.first()?, lines.get(1)?);
    (PHP_TRACE.is_match(header) && (PHP_FRAME.is_match(frame) || PHP_MAIN.is_match(frame)))
        .then(|| header.trim())
}

/// `lines`, with a log entry that has its line breaks written as `\n` split.
fn php_log_lines<'a>(lines: &[&'a str]) -> Vec<&'a str> {
    let mut out = Vec::with_capacity(lines.len());
    for l in lines {
        let logged = MONOLOG_EXCEPTION.is_match(l);
        let mut breaks = Vec::new();
        if logged || PHP_ERROR.is_match(l) {
            breaks = PHP_BREAK
                .captures_iter(l)
                .map(|caps| (caps.get(0), caps.name("next")))
                .filter_map(|(all, next)| Some((all?.start(), next?.start())))
                .filter(|&(_, next)| logged || !l[next..].starts_with('"'))
                .collect();
        }
        // An error whose message quotes such an entry ends in its own site.
        if (!logged || PHP_PLAIN_ERROR.is_match(l))
            && breaks.last().is_some_and(|&(_, next)| {
                !l[next..].starts_with("thrown in ") && PHP_SITE_AT_END.is_match(&l[next..])
            })
        {
            breaks.clear();
        }
        let mut start = 0;
        for (end, next) in breaks {
            out.push(&l[start..end]);
            start = next;
        }
        out.push(&l[start..]);
    }
    out
}

fn extract_php(lines: &[&str]) -> Vec<RawFrame> {
    let mut out = Vec::new();
    for (i, l) in lines.iter().enumerate() {
        let (function, (file, line)) = if PHP_MAIN.is_match(l) {
            (Some("{main}".to_string()), (None, None))
        } else if let Some(caps) = PHP_FRAME.captures(l) {
            let Some(function) = caps.name("call").and_then(|c| php_callee(c.as_str())) else {
                continue;
            };
            let location = match caps.name("file") {
                Some(file) => php_location(file.as_str(), cap_u32(&caps, "line")),
                None => (None, None),
            };
            (Some(function), location)
        } else {
            // A message may hold line breaks, so the site can be on its last
            // line, right ahead of the trace.
            let header = php_trace_header(&lines[i + 1..]);
            let logged = MONOLOG_EXCEPTION.is_match(l);
            let plain = PHP_PLAIN_ERROR.is_match(l);
            let monolog = header == Some("[stacktrace]") || logged && !plain;
            let php = plain || !monolog && (header.is_some() || PHP_ERROR.is_match(l));
            let caps = (monolog.then(|| MONOLOG_SITE.captures(l)).flatten())
                .or_else(|| php.then(|| php_site(l)).flatten())
                .or_else(|| logged.then(|| MONOLOG_SITE.captures(l)).flatten());
            let Some(caps) = caps else {
                continue;
            };
            let line = cap_u32(&caps, "line").or_else(|| cap_u32(&caps, "on_line"));
            (None, php_location(&caps["file"], line))
        };
        out.push(RawFrame {
            raw: l.trim_end().to_string(),
            function,
            file,
            line,
        });
    }
    out
}

fn extract_xdebug(lines: &[&str]) -> Vec<RawFrame> {
    // The table lists the outermost call first.
    lines
        .iter()
        .rev()
        .filter_map(|l| {
            let (function, caps) = match XDEBUG_FRAME.captures(l) {
                Some(caps) => (cap_str(&caps, "func")?, caps),
                None => {
                    let caps = XDEBUG_ABSOLUTE.captures(l)?;
                    (php_callee(&caps["call"])?, caps)
                }
            };
            let (file, line) = php_location(&caps["file"], cap_u32(&caps, "line"));
            Some(RawFrame {
                raw: l.trim_end().to_string(),
                function: Some(function),
                file,
                line,
            })
        })
        .collect()
}

fn extract_rust(lines: &[&str]) -> Vec<RawFrame> {
    let mut out: Vec<RawFrame> = Vec::new();
    let mut pending: Option<RawFrame> = None;
    let mut panic_at: Vec<usize> = Vec::new();
    for l in lines {
        if let Some(caps) = RUST_FRAME.captures(l) {
            if let Some(p) = pending.take() {
                out.push(p);
            }
            let func = cap_str(&caps, "func").map(|f| RUST_HASH.replace(&f, "").into_owned());
            pending = Some(RawFrame {
                raw: l.trim_end().to_string(),
                function: func,
                file: None,
                line: None,
            });
        } else if let Some(caps) = RUST_AT.captures(l) {
            if let Some(p) = pending.as_mut() {
                p.raw.push('\n');
                p.raw.push_str(l.trim_end());
                p.file = cap_str(&caps, "file");
                p.line = cap_u32(&caps, "line");
                out.push(pending.take().expect("pending checked"));
            }
        } else if let Some(caps) = RUST_PANIC.captures(l) {
            if let Some(p) = pending.take() {
                out.push(p);
            }
            panic_at.push(out.len());
            out.push(RawFrame {
                raw: l.trim_end().to_string(),
                function: None,
                file: cap_str(&caps, "file"),
                line: cap_u32(&caps, "line"),
            });
        }
    }
    if let Some(p) = pending {
        out.push(p);
    }
    // The `panicked at file:line` header repeats the numbered frame that
    // carries the panic; keep the frame, which also names the function.
    let mut drop: Vec<usize> = panic_at
        .into_iter()
        .filter(|&i| {
            // The header prints the path relative to the build root while
            // the frame prints it absolute, so compare by `/`-bounded suffix.
            let p = &out[i];
            out.iter().enumerate().any(|(j, f)| {
                j != i
                    && f.function.is_some()
                    && f.line == p.line
                    && match (&f.file, &p.file) {
                        (Some(a), Some(b)) => {
                            let (a, b) = (normalize_path(a), normalize_path(b));
                            a == b
                                || a.strip_suffix(b.as_str()).is_some_and(|r| r.ends_with('/'))
                                || b.strip_suffix(a.as_str()).is_some_and(|r| r.ends_with('/'))
                        }
                        _ => false,
                    }
            })
        })
        .collect();
    drop.sort_unstable_by(|a, b| b.cmp(a));
    for i in drop {
        out.remove(i);
    }
    out
}

fn extract_java(lines: &[&str]) -> Vec<RawFrame> {
    lines
        .iter()
        .filter_map(|l| {
            let caps = JAVA_FRAME.captures(l)?;
            let file = cap_str(&caps, "file")
                .filter(|f| f != "Native Method" && f != "Unknown Source" && f.contains('.'));
            Some(RawFrame {
                raw: l.trim_end().to_string(),
                function: cap_str(&caps, "func"),
                line: if file.is_some() {
                    cap_u32(&caps, "line")
                } else {
                    None
                },
                file,
            })
        })
        .collect()
}

fn extract_go(lines: &[&str]) -> Vec<RawFrame> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < lines.len() {
        let l = lines[i];
        if l.starts_with("goroutine ") || l.starts_with("created by ") {
            i += 1;
            continue;
        }
        if let Some(caps) = GO_FUNC.captures(l)
            && let Some(next) = lines.get(i + 1)
            && let Some(loc) = GO_LOC.captures(next)
        {
            out.push(RawFrame {
                raw: format!("{}\n{}", l.trim_end(), next.trim_end()),
                function: cap_str(&caps, "func"),
                file: cap_str(&loc, "file"),
                line: cap_u32(&loc, "line"),
            });
            i += 2;
            continue;
        }
        i += 1;
    }
    out
}

/// The path in a `file://` URL: query and fragment cut, percent escapes
/// decoded, no slash ahead of a Windows drive. Anything else is returned as is.
fn path_of_file_url(file: String) -> String {
    let Some(url) = file.strip_prefix("file://") else {
        return file;
    };
    let encoded = url.split(['?', '#']).next().unwrap_or(url);
    let mut bytes = Vec::with_capacity(encoded.len());
    let mut rest = encoded.as_bytes();
    while let [first, tail @ ..] = rest {
        let escaped = tail
            .get(..2)
            .filter(|hex| *first == b'%' && hex.iter().all(u8::is_ascii_hexdigit))
            .and_then(|hex| std::str::from_utf8(hex).ok())
            .and_then(|hex| u8::from_str_radix(hex, 16).ok());
        bytes.push(escaped.unwrap_or(*first));
        rest = if escaped.is_some() { &tail[2..] } else { tail };
    }
    let path = String::from_utf8_lossy(&bytes);
    match path.as_bytes() {
        [b'/', drive, b':', ..] if drive.is_ascii_alphabetic() => path[1..].to_string(),
        _ => path.into_owned(),
    }
}

fn extract_node(lines: &[&str]) -> Vec<RawFrame> {
    lines
        .iter()
        .enumerate()
        .filter_map(|(i, l)| {
            // A Rust `at path:line:col` line has this exact shape; it is never
            // a Node frame when the line above it is a numbered Rust frame.
            if i > 0 && RUST_FRAME.is_match(lines[i - 1]) {
                return None;
            }
            let caps = NODE_FRAME.captures(l)?;
            Some(RawFrame {
                raw: l.trim_end().to_string(),
                function: cap_str(&caps, "func"),
                file: cap_str(&caps, "file").map(path_of_file_url),
                line: cap_u32(&caps, "line"),
            })
        })
        .collect()
}

/// End of the token that starts at `i`: a string or character literal, a C++
/// operator name such as `operator<<`, or one character. Skipping these keeps
/// the brackets they hold out of the nesting count.
fn cpp_token_end(s: &str, i: usize) -> usize {
    let rest = &s.as_bytes()[i..];
    match rest {
        [b'"', tail @ ..] => {
            let mut escaped = false;
            let close = tail.iter().position(|&c| {
                let closes = c == b'"' && !escaped;
                escaped = c == b'\\' && !escaped;
                closes
            });
            // Without a closing quote the rest of the line is one string.
            close.map_or(s.len(), |n| i + n + 2)
        }
        [b'\'', _, b'\'', ..] => i + 3,
        _ if rest.starts_with(b"operator")
            && !s[..i].ends_with(|c: char| c.is_alphanumeric() || c == '_') =>
        {
            let symbol = ["()", "<=>", "->", "<<", ">>", "<", ">"]
                .into_iter()
                .find(|op| rest[8..].starts_with(op.as_bytes()));
            i + 8 + symbol.map_or(0, str::len)
        }
        _ => i + s[i..].chars().next().map_or(1, char::len_utf8),
    }
}

/// Length of the qualifiers between a parameter list and the `::` of a local
/// scope, 6 in `Cart::total() const::{lambda()#1}`; `None` without that `::`.
fn local_scope(after: &str) -> Option<usize> {
    let mut rest = after;
    for qualifier in [" const", " volatile", " &", "&"] {
        rest = rest.strip_prefix(qualifier).unwrap_or(rest);
    }
    rest.starts_with("::").then(|| after.len() - rest.len())
}

/// `(*List[go.shape.int])` as Go's own tracebacks print it: `(*List[...])`.
fn elide_go_types(receiver: &str) -> String {
    match (receiver.find('['), receiver.rfind(']')) {
        (Some(from), Some(to)) => format!("{}[...]{}", &receiver[..from], &receiver[to + 1..]),
        _ => receiver.to_string(),
    }
}

/// A gdb or sanitizer frame after its `#N 0x… in ` head. The function is named
/// as its definition: no return type, parameters, template arguments, ABI tag
/// or `(anonymous namespace)::`. A Go name is kept as Go's tracebacks print it,
/// with type arguments as `[...]`. `None` when the line has no function, or
/// neither a `file:line` nor, after an address, a `(module+0x…)`.
fn cpp_frame(sig: &str, has_addr: bool) -> Option<(String, Option<(String, u32)>)> {
    let b = sig.as_bytes();
    let mut name = String::new();
    // A conversion operator's name holds spaces: `operator unsigned long`.
    let mut conversion = false;
    // Set by a word ahead of the name, such as a return type.
    let mut prefixed = false;
    let mut params_seen = false;
    let mut open: Vec<u8> = Vec::new();
    let mut parens = 0usize;
    let mut brackets = 0usize;
    let mut group = 0;
    let mut i = 0;
    let mut location = None;
    while i < b.len() {
        let mut end = cpp_token_end(sig, i);
        let c = b[i];
        let close = match c {
            b'(' => b')',
            b'[' => b']',
            b'{' => b'}',
            // Inside parentheses `<` may be text, as in gdb's `<optimized out>`,
            // and inside brackets half of Go's `chan<- int` or `<-chan int`.
            b'<' if parens == 0 && brackets == 0 => b'>',
            _ => 0,
        };
        if close != 0 {
            if open.is_empty() {
                group = i;
            }
            open.push(close);
            parens += usize::from(c == b'(');
            brackets += usize::from(c == b'[');
        } else if open.last() == Some(&c) {
            open.pop();
            parens -= usize::from(c == b')');
            brackets -= usize::from(c == b']');
            if open.is_empty() {
                let text = &sig[group..end];
                let scope = local_scope(&sig[end..]);
                let at_scope = name.is_empty() || name.ends_with("::");
                match c {
                    b')' if has_addr && GDB_MODULE.is_match(text) => break,
                    b')' if scope.is_some() => {
                        end += scope.unwrap_or(0);
                        if at_scope {
                            // `ns::(anonymous namespace)::f` is `ns::f`.
                            name.truncate(name.len().saturating_sub(2));
                        }
                    }
                    b')' if name == "decltype" => {}
                    // Go: the receiver of `main.(*T).Method`.
                    b')' if name.ends_with('.') => {
                        name.push_str(&elide_go_types(text));
                    }
                    b')' => params_seen = true,
                    b'>' if !at_scope => {}
                    b']' if params_seen || text.starts_with("[abi:") => {}
                    // Go: `main.Map[go.shape.int]`. Kept: `operator[]`, the crate
                    // hash of Rust's `core[8b…]::f`, Objective-C's `-[A b]`.
                    b']' if text != "[]"
                        && name.ends_with(|c: char| c.is_alphanumeric() || c == '_')
                        && !sig[end..].starts_with("::") =>
                    {
                        name.push_str("[...]");
                    }
                    _ => name.push_str(text),
                }
            }
        } else if open.is_empty() && c.is_ascii_whitespace() {
            let rest = sig[end..].trim_start();
            end = sig.len() - rest.len();
            let path = rest.strip_prefix("at ").map(str::trim_start);
            if path.is_some() || GDB_ABSOLUTE.is_match(rest) || GDB_RELATIVE.is_match(rest) {
                let caps = GDB_LOC.captures(path.unwrap_or(rest))?;
                location = Some((cap_str(&caps, "file")?, cap_u32(&caps, "line")?));
                break;
            }
            let qualifier = ["const", "volatile", "&", "(", "["]
                .iter()
                .any(|q| rest.starts_with(q));
            conversion |= name == "operator" || name.ends_with("::operator");
            if params_seen {
                if !qualifier {
                    return None;
                }
            } else if conversion {
                name.push(' ');
            } else if !rest.starts_with(['(', '<']) {
                name.clear();
                prefixed = true;
            }
        } else if open.is_empty() && !params_seen {
            name.push_str(&sig[i..end]);
        }
        i = end;
    }
    let name = name.trim_matches(|c| c == ':' || c == ' ');
    if i >= b.len() || name.is_empty() || (prefixed && !params_seen) {
        return None;
    }
    Some((name.to_string(), location))
}

fn extract_gdb_asan(lines: &[&str]) -> Vec<RawFrame> {
    lines
        .iter()
        .filter_map(|l| {
            let head = GDB_HEAD.captures(l)?;
            let sig = &l[head.get(0)?.end()..];
            let (function, location) = cpp_frame(sig, head.name("addr").is_some())
                .or_else(|| GDB_UNKNOWN.is_match(l).then(|| ("??".to_string(), None)))?;
            let (file, line) = location.unzip();
            Some(RawFrame {
                raw: l.trim_end().to_string(),
                function: Some(function),
                file,
                line,
            })
        })
        .collect()
}

/// Frames of one detected format, grouped by stack in root-cause-first
/// order, each stack innermost-first.
pub struct ParsedTrace {
    pub format: &'static str,
    pub stacks: Vec<Vec<RawFrame>>,
    /// Stack 0 is a cause, not merely the first printed: a Java cause chain,
    /// or a Go dump whose `[running]` goroutine was found.
    pub root_cause_first: bool,
}

/// One separator-delimited chunk of the input with the line that opened it
/// (`None` for the text before the first separator).
struct Chunk<'a> {
    header: Option<&'a str>,
    /// Leading whitespace of the header line: Java nests a suppressed
    /// exception's own `Caused by:` under the `Suppressed:` indent, Python a
    /// sub-exception's traceback under its group's.
    indent: usize,
    lines: Vec<&'a str>,
}

/// Split `lines` at every separator match; the separator line opens the
/// stack it belongs to (Go needs its `goroutine N [running]:` header, Java
/// its `Caused by:` / `Suppressed:` kind).
fn split_stacks<'a>(lines: &[&'a str], sep: Option<&LazyLock<Regex>>) -> Vec<Chunk<'a>> {
    let Some(sep) = sep else {
        return vec![Chunk {
            header: None,
            indent: 0,
            lines: lines.to_vec(),
        }];
    };
    let mut chunks: Vec<Chunk<'a>> = vec![Chunk {
        header: None,
        indent: 0,
        lines: Vec::new(),
    }];
    for l in lines {
        if sep.is_match(l) {
            chunks.push(Chunk {
                header: Some(l),
                indent: l.len() - l.trim_start().len(),
                lines: Vec::new(),
            });
        }
        chunks.last_mut().expect("never empty").lines.push(l);
    }
    chunks
}

struct Parsed {
    stacks: Vec<Vec<RawFrame>>,
    root_cause_first: bool,
}

fn parse_with(f: &Format, lines: &[&str]) -> Parsed {
    let chunks = if f.stack_order == StackOrder::PreviousFirst {
        split_stacks(&php_log_lines(lines), f.separator)
    } else {
        split_stacks(lines, f.separator)
    };
    let stacks: Vec<(Option<&str>, usize, Vec<RawFrame>)> = chunks
        .iter()
        .map(|chunk| {
            let frames = (f.extract)(&chunk.lines);
            (chunk.header, chunk.indent, frames)
        })
        // A frameless Python chunk, a group's `+---- 2 ----` rule or a chain
        // message, still tells which groups are complete.
        .filter(|(_, _, frames)| {
            !frames.is_empty()
                || matches!(
                    f.stack_order,
                    StackOrder::GroupsLast | StackOrder::PreviousFirst
                )
        })
        .collect();
    let (ordered, root_cause_first): (Vec<Vec<RawFrame>>, bool) = match f.stack_order {
        StackOrder::AsPrinted => (stacks.into_iter().map(|(_, _, s)| s).collect(), false),
        StackOrder::PreviousFirst => {
            let mut done: Vec<Vec<RawFrame>> = Vec::new();
            // Where in `done` the current log entry begins.
            let mut entry = 0;
            for (header, _, frames) in stacks {
                if !header.is_some_and(|h| h.trim_start().starts_with("[previous exception]")) {
                    done[entry..].reverse();
                    entry = done.len();
                }
                done.push(frames);
            }
            done[entry..].reverse();
            done.retain(|frames| !frames.is_empty());
            (done, false)
        }
        StackOrder::GroupsLast => {
            let mut done: Vec<Vec<RawFrame>> = Vec::new();
            // Groups whose sub-exceptions are still being read, innermost last.
            let mut open: Vec<(usize, Vec<RawFrame>)> = Vec::new();
            // Where in `done` the next `Current thread` of a dump goes.
            let mut dump: Option<usize> = None;
            for (header, indent, frames) in stacks {
                // Python replaces two spaces of the first child's indent with `+-`
                // to connect it to the parent group's vertical bar.
                let indent = if header.is_some_and(|h| h.trim_start().starts_with("+-+")) {
                    indent + 2
                } else {
                    indent
                };
                while let Some((_, group)) = open.pop_if(|(group, _)| *group >= indent) {
                    done.push(group);
                }
                if let Some(thread) = header.and_then(|h| PY_THREAD.captures(h)) {
                    let front = dump.get_or_insert(done.len());
                    if &thread["name"] == "Current thread" {
                        done.insert(*front, frames);
                        *front += 1;
                    } else {
                        done.push(frames);
                    }
                    continue;
                }
                dump = None;
                if header.is_some_and(|h| h.contains("Exception Group Traceback")) {
                    open.push((indent, frames));
                } else {
                    done.push(frames);
                }
            }
            done.extend(open.into_iter().rev().map(|(_, group)| group));
            done.retain(|frames| !frames.is_empty());
            (done, false)
        }
        StackOrder::Reversed => {
            // Reverse the primary cause chain. Suppressed exceptions and their
            // nested causes remain last in printed order.
            let mut chain: Vec<Vec<RawFrame>> = Vec::new();
            let mut side: Vec<Vec<RawFrame>> = Vec::new();
            // Open suppressed-block indents, innermost last. A cause joins the
            // primary chain only after every suppressed block closes.
            let mut open: Vec<usize> = Vec::new();
            for (header, indent, frames) in stacks {
                let Some(h) = header else {
                    chain.push(frames);
                    continue;
                };
                while open.last().is_some_and(|&last| last > indent) {
                    open.pop();
                }
                if JAVA_SUPPRESSED.is_match(h) {
                    open.push(indent);
                    side.push(frames);
                } else if !open.is_empty() {
                    side.push(frames);
                } else {
                    chain.push(frames);
                }
            }
            chain.reverse();
            chain.extend(side);
            (chain, true)
        }
        StackOrder::RunningFirst => {
            let is_running = |h: &Option<&str>| {
                h.is_some_and(|h| h.starts_with("goroutine ") && h.contains("[running]"))
            };
            let any_running = stacks.iter().any(|(h, _, _)| is_running(h));
            let mut s = stacks;
            s.sort_by_key(|(h, _, _)| !is_running(h));
            (s.into_iter().map(|(_, _, s)| s).collect(), any_running)
        }
    };
    Parsed {
        stacks: ordered,
        root_cause_first,
    }
}

/// Whether all that was read is PHP errors inside other text, such as a log
/// line that the message of a Node error quotes.
fn quotes_php_errors(stacks: &[Vec<RawFrame>]) -> bool {
    stacks
        .iter()
        .flatten()
        .all(|f| f.function.is_none() && !PHP_PLAIN_ERROR.is_match(&f.raw))
}

/// Detect the format with the most recognized frames. `None` when no line
/// parsed.
pub fn parse_trace(trace: &str) -> Option<ParsedTrace> {
    let lines: Vec<&str> = trace.lines().collect();
    let mut best: Option<(&Format, Parsed, usize)> = None;
    for f in FORMATS {
        let parsed = parse_with(f, &lines);
        let count: usize = parsed.stacks.iter().map(Vec::len).sum();
        if count == 0 {
            continue;
        }
        if best.as_ref().is_none_or(|(b, p, n)| {
            count > *n || count == *n && b.name == "php" && quotes_php_errors(&p.stacks)
        }) {
            best = Some((f, parsed, count));
        }
    }
    let (f, parsed, _) = best?;
    Some(ParsedTrace {
        format: f.name,
        stacks: parsed.stacks,
        root_cause_first: parsed.root_cause_first,
    })
}

fn format_of(name: &str) -> Option<&'static Format> {
    FORMATS.iter().find(|f| f.name == name)
}

/// Names runtimes print where no definition exists.
fn is_placeholder(seg: &str) -> bool {
    matches!(
        seg,
        "" | "<anonymous>" | "<lambda>" | "<module>" | "<listcomp>" | "<genexpr>" | "??" | "{main}"
    )
}

/// Rust closure/shim segments; the enclosing function is the definition.
fn is_rust_shim(seg: &str) -> bool {
    matches!(seg, "{{closure}}" | "{{vtable.shim}}")
}

/// The path segments of a printed function name, separators normalized away:
/// `crate::mod::func` → `[crate, mod, func]`, `Ns\Class->method` →
/// `[Ns, Class, method]`, `main.(*T).m` → `[main, T, m]`. Rust closure
/// segments are dropped, a leading `<T as Trait>` group is stripped, and a
/// trailing generic list is cut. A PHP 8.4 closure gives the function that
/// declares it: `{closure:Ns\Class::method():12}` → `[Ns, Class, method]`.
/// Empty when the name is a placeholder (`<module>`, `{main}`, `??`,
/// `Object.<anonymous>`) or a Java lambda.
pub fn name_segments(function: &str) -> Vec<String> {
    let f = function.trim().trim_end_matches("()");
    if let Some((_, closure)) = f.split_once("{closure:") {
        // `scope:line}`; the scope is a function, an outer closure or a file.
        let scope = closure.rsplit_once(':').map_or("", |(scope, _)| scope);
        return if scope.ends_with("()") || scope.starts_with("{closure:") {
            name_segments(scope)
        } else {
            Vec::new()
        };
    }
    let f = strip_generic_prefix(f);
    // Go's elided type arguments: `main.(*List[...]).Push`.
    let normalized = f
        .replace("[...]", "")
        .replace("->", "::")
        .replace(['\\', '.'], "::");
    let mut segs: Vec<String> = normalized
        .split("::")
        .map(|s| {
            s.trim_matches(|c| c == '(' || c == ')' || c == '*')
                .to_string()
        })
        .collect();
    while segs.last().is_some_and(|s| is_rust_shim(s)) {
        segs.pop();
    }
    let Some(last) = segs.last().cloned() else {
        return Vec::new();
    };
    if is_placeholder(&last) || last.starts_with("lambda$") {
        return Vec::new();
    }
    if last == "<init>" || last == "<clinit>" {
        segs.pop();
        return segs;
    }
    let cut = last.split('<').next().unwrap_or(&last).to_string();
    if cut.is_empty()
        || !cut
            .chars()
            .all(|c| c.is_alphanumeric() || c == '_' || c == '$')
    {
        return Vec::new();
    }
    *segs.last_mut().expect("checked non-empty") = cut;
    segs.retain(|s| !s.is_empty());
    segs
}

/// The bare definition name: the last segment of [`name_segments`].
#[cfg(test)]
fn leaf_name(function: &str) -> Option<String> {
    name_segments(function).pop()
}

fn strip_generic_prefix(f: &str) -> &str {
    if !f.starts_with('<') {
        return f;
    }
    let mut depth = 0usize;
    for (i, c) in f.char_indices() {
        match c {
            '<' => depth += 1,
            '>' => {
                depth -= 1;
                if depth == 0 {
                    return &f[i + 1..];
                }
            }
            _ => {}
        }
    }
    f
}

/// Segments of an indexed qualified name, which the parser stores with the
/// language's own separator (`Ns\Class\method`, `Type::method`,
/// `pkg.Class.method`).
fn qualified_segments(q: &str) -> Vec<&str> {
    q.split(['\\', '.', ':'])
        .filter(|s| !s.is_empty())
        .collect()
}

/// Require agreement beyond the bare name. A shorter printed name may match
/// a stored suffix; a shorter stored name is allowed only for relative-name
/// languages. Rust free functions can instead agree through their crate path.
fn qualified_agrees(
    def: &Symbol,
    frame_segs: &[String],
    format: &Format,
    crates: &CrateMap,
) -> bool {
    if frame_segs.len() < 2 {
        return false;
    }
    let def_segs = qualified_segments(&def.qualified_name);
    let frame: Vec<&str> = frame_segs.iter().map(String::as_str).collect();
    if def_segs.len() < 2 {
        return !format.qualified_names_absolute && crates.path_agrees(&def.file_path, &frame);
    }
    if def_segs.len() >= frame.len() {
        return def_segs.ends_with(&frame);
    }
    !format.qualified_names_absolute && frame.ends_with(&def_segs)
}

/// Cargo package names → crate root directory (project-relative, `""` for a
/// root package), read from the project's `Cargo.toml` and its workspace
/// members. Empty when the project has no `Cargo.toml`, in which case no
/// printed module path can agree with a bare-stored definition.
#[derive(Debug, Default)]
struct CrateMap {
    dirs: HashMap<String, String>,
}

re!(TOML_SECTION, r"(?m)^\s*\[(?P<name>[^\]]+)\]\s*$");
re!(TOML_NAME, r#"(?m)^\s*name\s*=\s*"(?P<name>[^"]+)""#);
re!(TOML_MEMBERS, r"(?ms)^\s*members\s*=\s*\[(?P<inside>.*?)\]");
re!(TOML_STRING, r#""(?P<s>[^"]+)""#);

/// Bound reads of repository-supplied manifests.
const MAX_MANIFEST_BYTES: u64 = 1 << 20;

fn read_manifest(path: &Path) -> Option<String> {
    let meta = std::fs::metadata(path).ok()?;
    if !meta.is_file() || meta.len() > MAX_MANIFEST_BYTES {
        return None;
    }
    let raw = std::fs::read_to_string(path).ok()?;
    Some(
        raw.lines()
            .map(|l| l.split_once('#').map_or(l, |(code, _)| code))
            .collect::<Vec<_>>()
            .join("\n"),
    )
}

/// Body of the first `[section]` in `toml`, up to the next section header.
fn toml_section<'a>(toml: &'a str, section: &str) -> Option<&'a str> {
    let mut headers = TOML_SECTION.captures_iter(toml).peekable();
    while let Some(h) = headers.next() {
        if h.name("name")?.as_str().trim() != section {
            continue;
        }
        let start = h.get(0)?.end();
        let end = headers
            .peek()
            .and_then(|n| n.get(0))
            .map_or(toml.len(), |m| m.start());
        return Some(&toml[start..end]);
    }
    None
}

fn package_name(toml: &str) -> Option<String> {
    let body = toml_section(toml, "package")?;
    Some(TOML_NAME.captures(body)?.name("name")?.as_str().to_string())
}

fn crate_key(name: &str) -> String {
    name.replace('-', "_")
}

impl CrateMap {
    fn load(root: &Path) -> Self {
        let mut dirs = HashMap::new();
        let Some(root_toml) = read_manifest(&root.join("Cargo.toml")) else {
            return Self { dirs };
        };
        if let Some(name) = package_name(&root_toml) {
            dirs.insert(crate_key(&name), String::new());
        }
        let members: Vec<String> = toml_section(&root_toml, "workspace")
            .and_then(|ws| TOML_MEMBERS.captures(ws))
            .and_then(|c| c.name("inside").map(|m| m.as_str().to_string()))
            .map(|inside| {
                TOML_STRING
                    .captures_iter(&inside)
                    .filter_map(|c| {
                        c.name("s")
                            .map(|m| m.as_str().trim_end_matches('/').to_string())
                    })
                    .collect()
            })
            .unwrap_or_default();
        for member in members {
            // Members stay under the project root: no parent traversal and
            // no absolute paths (`/etc/*`).
            if member.contains("..") || member.starts_with('/') || member.contains(':') {
                continue;
            }
            // `crates/*` style globs: one level of directories under the prefix.
            let candidates: Vec<String> = match member.strip_suffix("/*") {
                Some(prefix) if !prefix.contains(['*', '?']) => {
                    std::fs::read_dir(root.join(prefix))
                        .map(|rd| {
                            rd.filter_map(|e| e.ok())
                                .filter(|e| e.path().is_dir())
                                .map(|e| format!("{prefix}/{}", e.file_name().to_string_lossy()))
                                .collect()
                        })
                        .unwrap_or_default()
                }
                Some(_) => Vec::new(),
                None if member.contains(['*', '?']) => Vec::new(),
                None => vec![member],
            };
            for dir in candidates {
                if let Some(toml) = read_manifest(&root.join(&dir).join("Cargo.toml"))
                    && let Some(name) = package_name(&toml)
                {
                    dirs.insert(crate_key(&name), normalize_path(&dir));
                }
            }
        }
        Self { dirs }
    }

    /// Whether the module path printed ahead of a bare-stored definition is
    /// exactly the file it lives in: the first segment must be a known
    /// package name (`-` ↔ `_`), and the remaining segments must be the
    /// ordered path from that crate's `src/` to the file stem, with
    /// `mod.rs`, `lib.rs`, and `main.rs` as silent terminals
    /// (`codesage::commands::query::f` ↔ `crates/cli/src/commands/query.rs`,
    /// `codesage::main` ↔ `crates/cli/src/main.rs`).
    fn path_agrees(&self, file_path: &str, frame: &[&str]) -> bool {
        let Some((_leaf, modules)) = frame.split_last() else {
            return false;
        };
        let Some((crate_seg, module_segs)) = modules.split_first() else {
            return false;
        };
        let Some(dir) = self.dirs.get(&crate_key(crate_seg)) else {
            return false;
        };
        let file = normalize_path(file_path);
        let src_prefix = if dir.is_empty() {
            "src/".to_string()
        } else {
            format!("{dir}/src/")
        };
        let Some(rel) = file.strip_prefix(src_prefix.as_str()) else {
            return false;
        };
        let rel = rel.rsplit_once('.').map_or(rel, |(stem, _)| stem);
        let mut components: Vec<&str> = rel.split('/').filter(|c| !c.is_empty()).collect();
        if matches!(components.last(), Some(&"mod" | &"lib" | &"main")) {
            components.pop();
        }
        components == module_segs
    }
}

fn normalize_path(p: &str) -> String {
    let p = p.replace('\\', "/");
    p.strip_prefix("./").map_or(p.clone(), |s| s.to_string())
}

/// Indexed paths that share a suffix with `file`: equal, or one is a `/`-
/// bounded suffix of the other (absolute trace path vs project-relative index
/// path, or a bare `main.c` from gdb vs `src/main.c`). An exact match wins
/// alone.
fn match_files<'a>(indexed: &'a [String], file: &str) -> Vec<&'a String> {
    let f = normalize_path(file);
    if let Some(exact) = indexed.iter().find(|p| **p == f) {
        return vec![exact];
    }
    indexed
        .iter()
        .filter(|p| {
            f.strip_suffix(p.as_str())
                .is_some_and(|rest| rest.ends_with('/'))
                || p.strip_suffix(f.as_str())
                    .is_some_and(|rest| rest.ends_with('/'))
        })
        .collect()
}

fn kind_rank(k: SymbolKind) -> u8 {
    match k {
        SymbolKind::Method | SymbolKind::Function | SymbolKind::Macro => 0,
        SymbolKind::Constant => 1,
        SymbolKind::Class
        | SymbolKind::Trait
        | SymbolKind::Interface
        | SymbolKind::Struct
        | SymbolKind::Enum => 2,
        SymbolKind::Module | SymbolKind::Namespace => 3,
    }
}

/// The innermost symbol spanning `line`: smallest range, then callable kinds
/// over containers.
fn containing_symbol(symbols: &[Symbol], line: u32) -> Option<&Symbol> {
    symbols
        .iter()
        .filter(|s| s.line_start <= line && line <= s.line_end)
        .min_by_key(|s| (s.line_end - s.line_start, kind_rank(s.kind)))
}

fn trace_symbol(s: &Symbol) -> TraceSymbol {
    TraceSymbol {
        name: s.name.clone(),
        qualified_name: s.qualified_name.clone(),
        kind: s.kind,
        path: s.file_path.clone(),
        line_start: s.line_start,
        line_end: s.line_end,
    }
}

fn candidate_of(s: &Symbol) -> String {
    format!("{}:{}", s.file_path, s.line_start)
}

fn dedupe_symbols(mut syms: Vec<Symbol>) -> Vec<Symbol> {
    syms.sort_by(|a, b| {
        (&a.file_path, a.line_start, &a.qualified_name).cmp(&(
            &b.file_path,
            b.line_start,
            &b.qualified_name,
        ))
    });
    syms.dedup_by(|a, b| {
        a.file_path == b.file_path && a.line_start == b.line_start && a.name == b.name
    });
    syms
}

/// Everything the resolver needs about the index, loaded once per request.
struct Index {
    paths: Vec<String>,
    language: HashMap<String, Language>,
    crates: CrateMap,
}

impl Index {
    fn load(db: &Database, root: &Path) -> Result<Self> {
        let files = db.all_files_with_id_and_language()?;
        let mut paths = Vec::with_capacity(files.len());
        let mut language = HashMap::with_capacity(files.len());
        for (_, path, lang) in files {
            language.insert(path.clone(), lang);
            paths.push(path);
        }
        Ok(Self {
            paths,
            language,
            crates: CrateMap::load(root),
        })
    }

    fn compatible(&self, def: &Symbol, format: &Format) -> bool {
        self.language
            .get(&def.file_path)
            .is_some_and(|l| format.languages.contains(l))
    }
}

/// Definitions sharing the frame's bare name, in a language the detected
/// format can produce, split into those whose qualified name agrees with the
/// printed one and the rest.
struct NamePool {
    qualified: Vec<Symbol>,
    bare: Vec<Symbol>,
}

fn name_pool(db: &Database, index: &Index, format: &Format, segs: &[String]) -> Result<NamePool> {
    let Some(leaf) = segs.last() else {
        return Ok(NamePool {
            qualified: Vec::new(),
            bare: Vec::new(),
        });
    };
    let hits: Vec<Symbol> = dedupe_symbols(db.find_symbols(leaf, None)?)
        .into_iter()
        .filter(|s| index.compatible(s, format))
        .collect();
    let (qualified, bare): (Vec<Symbol>, Vec<Symbol>) = hits
        .into_iter()
        .partition(|s| qualified_agrees(s, segs, format, &index.crates));
    Ok(NamePool { qualified, bare })
}

/// Cap ambiguous candidates while preserving their total count.
fn set_ambiguous(frame: &mut TraceFrame, candidates: Vec<String>) {
    frame.status = TraceFrameStatus::Ambiguous;
    frame.symbol = None;
    frame.candidates_total = candidates.len();
    let cap = if frame.file.is_none() {
        MAX_CANDIDATES_NAME_ONLY
    } else {
        MAX_CANDIDATES
    };
    frame.candidates = candidates.into_iter().take(cap).collect();
}

/// Place `frame` on a unique qualified match, or mark it ambiguous with the
/// candidates. Returns `false` when the pool offered nothing qualified.
fn apply_qualified(frame: &mut TraceFrame, pool: &NamePool) -> bool {
    match pool.qualified.as_slice() {
        [] => false,
        [one] => {
            frame.status = TraceFrameStatus::Resolved;
            frame.file.get_or_insert_with(|| one.file_path.clone());
            // The frame's own path may be a vendor call site; the handle names
            // the indexed file the qualified match lives in.
            frame.handle = Handle::file(one.file_path.as_str()).map(|h| h.to_string());
            frame.symbol = Some(trace_symbol(one));
            true
        }
        many => {
            set_ambiguous(frame, many.iter().map(candidate_of).collect());
            true
        }
    }
}

/// A bare-name hit outside the frame's own file is a lead, not a location:
/// with only a leaf to go on, even a single same-named definition is
/// reported as `ambiguous` with that one candidate.
fn apply_bare_lead(frame: &mut TraceFrame, pool: &NamePool) -> bool {
    if pool.bare.is_empty() {
        return false;
    }
    set_ambiguous(frame, pool.bare.iter().map(candidate_of).collect());
    true
}

fn resolve_frame(
    db: &Database,
    index: &Index,
    format: &Format,
    index_in_report: usize,
    stack: u32,
    raw: RawFrame,
) -> Result<TraceFrame> {
    let mut frame = TraceFrame {
        handle: None,
        index: index_in_report,
        stack,
        raw: raw.raw,
        function: raw.function,
        file: raw.file,
        line: raw.line,
        status: TraceFrameStatus::Unresolved,
        symbol: None,
        candidates: Vec::new(),
        candidates_total: 0,
    };
    let segs: Vec<String> = frame
        .function
        .as_deref()
        .map(name_segments)
        .unwrap_or_default();
    let has_qualifier = segs.len() >= 2;

    let Some(file) = frame.file.clone() else {
        if !segs.is_empty() {
            let pool = name_pool(db, index, format, &segs)?;
            if !apply_qualified(&mut frame, &pool) {
                apply_bare_lead(&mut frame, &pool);
            }
        }
        return Ok(frame);
    };

    let matches = match_files(&index.paths, &file);
    let path = match matches.as_slice() {
        // Vendor PHP call sites may name project methods; require qualified evidence.
        [] => {
            if format.location == Location::CallSite && has_qualifier {
                let pool = name_pool(db, index, format, &segs)?;
                apply_qualified(&mut frame, &pool);
            }
            return Ok(frame);
        }
        [one] => (*one).clone(),
        many => {
            set_ambiguous(&mut frame, many.iter().map(|p| (*p).clone()).collect());
            return Ok(frame);
        }
    };
    frame.file = Some(path.clone());
    frame.handle = Handle::file(path.as_str()).map(|h| h.to_string());
    frame.status = TraceFrameStatus::Resolved;

    let symbols = db.symbols_for_file(&path)?;
    let leaf = segs.last().cloned();
    let container = frame.line.and_then(|l| containing_symbol(&symbols, l));

    match format.location {
        Location::InBody => {
            if let Some(c) = container
                && leaf.as_deref().is_none_or(|n| n == c.name)
            {
                frame.symbol = Some(trace_symbol(c));
                return Ok(frame);
            }
            // Resolve conflicting names within the printed file, not project-wide.
            if let Some(n) = &leaf {
                let in_file: Vec<&Symbol> = symbols.iter().filter(|s| s.name == *n).collect();
                match in_file.as_slice() {
                    [] => {}
                    [one] => {
                        frame.symbol = Some(trace_symbol(one));
                        return Ok(frame);
                    }
                    many => {
                        set_ambiguous(&mut frame, many.iter().map(|s| candidate_of(s)).collect());
                        return Ok(frame);
                    }
                }
            }
            if let Some(c) = container {
                frame.symbol = Some(trace_symbol(c));
            }
        }
        Location::CallSite => {
            // `file:line` is where the named function was called, so its
            // definition can live anywhere.
            if segs.is_empty() {
                // A fatal-error line names the throw point itself.
                if frame.function.is_none()
                    && let Some(c) = container
                {
                    frame.symbol = Some(trace_symbol(c));
                }
                return Ok(frame);
            }
            let pool = name_pool(db, index, format, &segs)?;
            if has_qualifier {
                if !apply_qualified(&mut frame, &pool) {
                    apply_bare_lead(&mut frame, &pool);
                }
                return Ok(frame);
            }
            // No class or module printed: a plain function. One defined in
            // the calling file is what was called; elsewhere is a lead.
            let in_file: Vec<&Symbol> = pool.bare.iter().filter(|s| s.file_path == path).collect();
            match in_file.as_slice() {
                [one] => frame.symbol = Some(trace_symbol(one)),
                [] => {
                    apply_bare_lead(&mut frame, &pool);
                }
                many => {
                    set_ambiguous(&mut frame, many.iter().map(|s| candidate_of(s)).collect());
                }
            }
        }
    }
    Ok(frame)
}

fn empty_report(note: String) -> FromTraceReport {
    FromTraceReport {
        frames: Vec::new(),
        format: "unknown".to_string(),
        order: TRACE_ORDER.to_string(),
        stacks: 0,
        root_cause_first: false,
        parsed: 0,
        resolved: 0,
        with_symbol: 0,
        ambiguous: 0,
        unresolved: 0,
        note: Some(note),
    }
}

/// Parse `req.trace` and resolve every frame against the index.
/// `root` is the project root; its `Cargo.toml` (if any) tells which printed
/// Rust module paths name which indexed files.
pub fn from_trace(db: &Database, root: &Path, req: &FromTraceRequest) -> Result<FromTraceReport> {
    let Some(parsed) = parse_trace(&req.trace) else {
        return Ok(empty_report(
            "no stack frames recognized; supported formats: python (traceback, faulthandler), php (fatal, stack trace, Monolog/Laravel log, Xdebug), rust, java, go, node, gdb/asan/ubsan"
                .to_string(),
        ));
    };
    let format = format_of(parsed.format).expect("parsed format is registered");
    let total: usize = parsed.stacks.iter().map(Vec::len).sum();
    // Zero selects the default limit.
    let keep = req.limit.filter(|&l| l > 0).map_or(total, |l| l.min(total));
    let stack_count = parsed.stacks.len();
    let note = (keep < total).then(|| {
        // Distinguish a partial stack from entirely dropped trailing stacks.
        let mut seen = 0usize;
        let last_kept_stack = parsed
            .stacks
            .iter()
            .position(|s| {
                seen += s.len();
                seen >= keep
            })
            .unwrap_or(stack_count.saturating_sub(1));
        if stack_count > 1 && last_kept_stack + 1 < stack_count {
            format!(
                "showing the first {keep} of {total} parsed frames, covering stacks 0..={last_kept_stack} of {stack_count} (stacks {}..={} dropped entirely); raise `limit` for the rest",
                last_kept_stack + 1,
                stack_count - 1
            )
        } else if stack_count > 1 {
            format!(
                "showing the first {keep} of {total} parsed frames across all {stack_count} stacks (stack {last_kept_stack} cut short); raise `limit` for the rest"
            )
        } else {
            format!(
                "showing the innermost {keep} of {total} parsed frames; raise `limit` for the rest"
            )
        }
    });

    let index = Index::load(db, root)?;
    let mut frames = Vec::with_capacity(keep);
    'outer: for (stack, raws) in parsed.stacks.iter().enumerate() {
        for raw in raws {
            if frames.len() >= keep {
                break 'outer;
            }
            let i = frames.len();
            frames.push(resolve_frame(
                db,
                &index,
                format,
                i,
                stack as u32,
                raw.clone(),
            )?);
        }
    }
    let count = |st: TraceFrameStatus| frames.iter().filter(|f| f.status == st).count();
    Ok(FromTraceReport {
        resolved: count(TraceFrameStatus::Resolved),
        with_symbol: frames.iter().filter(|f| f.symbol.is_some()).count(),
        ambiguous: count(TraceFrameStatus::Ambiguous),
        unresolved: count(TraceFrameStatus::Unresolved),
        stacks: stack_count,
        root_cause_first: parsed.root_cause_first,
        frames,
        format: format.name.to_string(),
        order: TRACE_ORDER.to_string(),
        parsed: total,
        note,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use codesage_protocol::FileInfo;

    fn frames_of(trace: &str) -> (&'static str, Vec<(u32, RawFrame)>) {
        let p = parse_trace(trace).expect("trace should parse");
        let flat = p
            .stacks
            .into_iter()
            .enumerate()
            .flat_map(|(i, s)| s.into_iter().map(move |f| (i as u32, f)))
            .collect();
        (p.format, flat)
    }

    fn brief(f: &RawFrame) -> (Option<&str>, Option<&str>, Option<u32>) {
        (f.function.as_deref(), f.file.as_deref(), f.line)
    }

    #[test]
    fn python_traceback_is_reversed_to_innermost_first() {
        let trace = r#"Traceback (most recent call last):
  File "/srv/app/main.py", line 12, in <module>
    run()
  File "/srv/app/app/runner.py", line 40, in run
    handle(req)
  File "/srv/app/app/handlers.py", line 88, in handle
    return int(payload["n"])
  File "<frozen importlib._bootstrap>", line 1027, in _find_and_load
ValueError: invalid literal for int() with base 10: 'x'
"#;
        let (fmt, frames) = frames_of(trace);
        assert_eq!(fmt, "python");
        assert_eq!(frames.len(), 4);
        assert_eq!(
            brief(&frames[0].1),
            (
                Some("_find_and_load"),
                Some("<frozen importlib._bootstrap>"),
                Some(1027)
            )
        );
        assert_eq!(
            brief(&frames[1].1),
            (Some("handle"), Some("/srv/app/app/handlers.py"), Some(88))
        );
        assert_eq!(
            brief(&frames[3].1),
            (Some("<module>"), Some("/srv/app/main.py"), Some(12))
        );
        assert_eq!(leaf_name("<module>"), None);
    }

    #[test]
    fn python_chained_tracebacks_keep_the_first_as_root_cause() {
        let trace = r#"Traceback (most recent call last):
  File "/srv/app/db.py", line 30, in connect
    sock.connect(addr)
ConnectionRefusedError: [Errno 111] Connection refused

During handling of the above exception, another exception occurred:

Traceback (most recent call last):
  File "/srv/app/main.py", line 5, in <module>
    boot()
  File "/srv/app/boot.py", line 9, in boot
    raise StartupError("db") from exc
StartupError: db
"#;
        let (fmt, frames) = frames_of(trace);
        assert_eq!(fmt, "python");
        assert_eq!(frames.len(), 3);
        assert_eq!(frames[0].0, 0);
        assert_eq!(brief(&frames[0].1).0, Some("connect"));
        assert_eq!(frames[1].0, 1);
        assert_eq!(
            brief(&frames[1].1).0,
            Some("boot"),
            "second stack innermost-first"
        );
        assert_eq!(frames[2].0, 1);
        assert_eq!(brief(&frames[2].1).0, Some("<module>"));
    }

    #[test]
    fn php_fatal_with_numbered_frames_keeps_text_order_and_emits_main() {
        let trace = r#"PHP Fatal error:  Uncaught RuntimeException: boom in payload in /var/www/src/Service/Mailer.php:57
Stack trace:
#0 /var/www/src/Http/Controller.php(120): App\Service\Mailer->send(Object(App\Mail))
#1 /var/www/vendor/laravel/framework/src/Router.php(700): App\Http\Controller->store()
#2 [internal function]: Closure->__invoke()
#3 {main}
  thrown in /var/www/src/Service/Mailer.php on line 57
"#;
        let (fmt, frames) = frames_of(trace);
        assert_eq!(fmt, "php");
        assert_eq!(frames.len(), 5, "{frames:#?}");
        assert_eq!(
            brief(&frames[0].1),
            (None, Some("/var/www/src/Service/Mailer.php"), Some(57))
        );
        assert_eq!(
            brief(&frames[1].1),
            (
                Some("App\\Service\\Mailer->send"),
                Some("/var/www/src/Http/Controller.php"),
                Some(120)
            )
        );
        assert_eq!(brief(&frames[3].1), (Some("Closure->__invoke"), None, None));
        assert_eq!(brief(&frames[4].1), (Some("{main}"), None, None));
        assert_eq!(
            name_segments("App\\Service\\Mailer->send"),
            vec!["App", "Service", "Mailer", "send"]
        );
        assert!(name_segments("{main}").is_empty());
    }

    #[test]
    fn php_next_exception_chain_is_as_printed() {
        let trace = "PHP Fatal error:  Uncaught PDOException: gone in /srv/app/src/Db.php:20\nStack trace:\n#0 /srv/app/src/Repo.php(8): App\\Db->query()\n#1 {main}\n\nNext App\\RepoException: wrapped in /srv/app/src/Repo.php:10\nStack trace:\n#0 /srv/app/src/Main.php(3): App\\Repo->load()\n#1 {main}\n";
        let (fmt, frames) = frames_of(trace);
        assert_eq!(fmt, "php");
        assert_eq!(frames.len(), 6, "{frames:#?}");
        assert_eq!(frames[0].0, 0);
        assert_eq!(
            brief(&frames[0].1),
            (None, Some("/srv/app/src/Db.php"), Some(20))
        );
        assert_eq!(frames[3].0, 1);
        assert_eq!(
            brief(&frames[3].1),
            (None, Some("/srv/app/src/Repo.php"), Some(10))
        );
    }

    /// `stack function file:line` per frame, `-` for what a frame lacks.
    fn php_rows(trace: &str) -> Vec<String> {
        let (fmt, frames) = frames_of(trace);
        assert!(fmt.starts_with("php"), "{fmt}");
        frames
            .iter()
            .map(|(stack, f)| {
                let line = f.line.map_or("-".to_string(), |l| l.to_string());
                let function = f.function.as_deref().unwrap_or("-");
                format!(
                    "{stack} {function} {}:{line}",
                    f.file.as_deref().unwrap_or("-")
                )
            })
            .collect()
    }

    /// Shortened from real PHP 8.3 output; the messages span two lines.
    #[test]
    fn php_exceptions_are_found_in_every_log_format() {
        let cause = [
            "0 - /srv/app/Repo.php:8",
            "0 App\\Repo->find /srv/app/Repo.php:43",
            "0 {main} -:-",
            "1 - /srv/app/Repo.php:45",
            "1 App\\Repo->wrapped /srv/run.php:7",
            "1 {main} -:-",
        ];
        let printed = "RuntimeException: no such table: users\nwhere id = 1 in /srv/app/Repo.php:8\nStack trace:\n#0 /srv/app/Repo.php(43): App\\Repo->find(1)\n#1 {main}\n\nNext LogicException: load\nfailed in /srv/app/Repo.php:45\nStack trace:\n#0 /srv/run.php(7): App\\Repo->wrapped()\n#1 {main}";
        let fatal = format!(
            "PHP Fatal error:  Uncaught {printed}\n  thrown in /srv/app/Repo.php on line 45"
        );
        let apache = fatal.replace('\\', "\\\\").replace('\n', "\\n");
        let laravel = "[2026-12-27 03:55:03] local.ERROR: load in step:4 {\"exception\":\"[object] (LogicException(code: 5): load\nfailed at /srv/app/Repo.php:45)\n[stacktrace]\n#0 /srv/run.php(7): App\\\\Repo->wrapped()\n#1 {main}\n\n[previous exception] [object] (RuntimeException(code: 0): no such table: users\nwhere id = 1 at /srv/app/Repo.php:8)\n[stacktrace]\n#0 /srv/app/Repo.php(43): App\\\\Repo->find(1)\n#1 {main}\n\"} \n";
        for trace in [
            printed.to_string(),
            fatal.clone(),
            format!("[27-Dec-2026 03:55:03 UTC] {fatal}"),
            format!("[27-Dec-2026 03:55:03 UTC] {printed}"),
            format!("[Sun Dec 27 03:58:26.32 2026] [php:notice] [pid 1] {apache}"),
            laravel.to_string(),
        ] {
            assert_eq!(php_rows(&trace), cause, "{trace}");
        }
        // An escaped line break ends the frame's own text.
        let raw = &frames_of(&apache).1[0].1.raw;
        assert!(raw.ends_with("Repo.php:8"), "{raw}");

        // Monolog without traces puts the entry on one line.
        let line = "[2026-12-27T03:55:03+00:00] local.ERROR: load in step:4 {\"exception\":\"[object] (LogicException(code: 5): load failed at /srv/app/Repo.php:45)\\n[previous exception] [object] (RuntimeException(code: 0): users in /tmp/x:80 at /srv/app/Repo.php:8)\"} []";
        assert_eq!(php_rows(line), [cause[0], cause[3]]);

        // Entries stay in the log's order, each with its own causes. The second
        // has no location, and still keeps its cause apart from the first.
        let stdin = line.replace("/srv/app/Repo.php:45)", "Standard input code:2)");
        assert_eq!(
            php_rows(&format!("{line}\n{stdin}\n{line}")),
            [
                "0 - /srv/app/Repo.php:8",
                "1 - /srv/app/Repo.php:45",
                "2 - /srv/app/Repo.php:8",
                "3 - /srv/app/Repo.php:8",
                "4 - /srv/app/Repo.php:45",
            ]
        );
        assert_eq!(
            php_rows(
                "PHP Warning:  a in C:\\new\\#1 (x)\\a.php on line 9\nPHP Notice:  b in lib/b.php on line 2\n[27-Dec-2026 03:55:03 UTC] E: c in /c.php:3\nStack trace:\n#0 {main}\nWarning: d in phar:///a b.phar/d.php on line 4\n[object] (E(code: 0): e at phar:///a b.phar/e.php:5)\n[object] (E(code: 0): f at C:/a b/f.php:6)\n"
            ),
            [
                "0 - C:\\new\\#1 (x)\\a.php:9",
                "1 - lib/b.php:2",
                "2 - /c.php:3",
                "2 {main} -:-",
                "3 - phar:///a b.phar/d.php:4",
                "4 - phar:///a b.phar/e.php:5",
                "5 - C:/a b/f.php:6",
            ]
        );
    }

    #[test]
    fn php_escaped_log_entries_are_read_whole() {
        // Monolog's default format on one line, from a Windows server.
        let entry = r#"[object] (LogicException(code: 5): load at C:\\srv\\new\\Repo.php:45)\n[stacktrace]\n#0 C:\\srv\\run.php(7): App\\Repo->wrapped()\n#1 C:\\srv\\e.php(12) : eval()'d code(1): f()\n#2 {main}\n\n[previous exception] [object] (RuntimeException(code: 0): say \"hi\" at \\\\host\\share\\Repo.php:8)\n[stacktrace]\n#0 {main}\n"#;
        let rows = [
            r"0 - \\host\share\Repo.php:8",
            "0 {main} -:-",
            r"1 - C:\srv\new\Repo.php:45",
            r"1 App\Repo->wrapped C:\srv\run.php:7",
            r"1 f C:\srv\e.php:12",
            "1 {main} -:-",
        ];
        let line =
            format!(r#"[2026-12-27 03:55:03] local.ERROR: load {{"exception":"{entry}"}} []"#);
        assert_eq!(php_rows(&line), rows);
        assert_eq!(php_rows(&format!("{line} in /srv/log.php:3")), rows);
        // Laravel keeps the line breaks and still writes each backslash twice.
        let broken = |text: &str| {
            text.replace(r"\\", "\0")
                .replace(r"\n", "\n")
                .replace('\0', r"\\")
        };
        assert_eq!(php_rows(&broken(&line)), rows);
        // Entries cut out of a log have no timestamp to tell them apart.
        let stacks: Vec<u32> = frames_of(&broken(&format!("{entry}{entry}")))
            .1
            .iter()
            .map(|(stack, _)| *stack)
            .collect();
        assert_eq!(stacks, [0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 3, 3]);
        // Apache escapes quotes and bytes outside ASCII too.
        assert_eq!(
            php_rows(
                r#"[Sun Dec 27 03:58:26.32 2026] [php:error] [pid 1] PHP Fatal error:  Uncaught E: x in /srv/caf\xc3\xa9/say \"hi\".php:3\nStack trace:\n#0 /srv/caf\xc3\xa9/a.php(4): App\\\xc3\x89t\xc3\xa9->go()\n#1 {main}\n  thrown in /srv/caf\xc3\xa9/say \"hi\".php on line 3, referer: http://h/"#
            ),
            [
                r#"0 - /srv/café/say "hi".php:3"#,
                r"0 App\Été->go /srv/café/a.php:4",
                "0 {main} -:-",
            ]
        );
        // An exception handler prints no `thrown in`.
        assert_eq!(
            php_rows(r"PHP message: PHP Warning:  E: x in /a.php:3\nStack trace:\n#0 {main}"),
            ["0 - /a.php:3", "0 {main} -:-"]
        );
        // Not escaped: a backslash that starts no escape, or bytes that are no text.
        for file in [
            r"\\host\share\a.php",
            r"C:\xampp\a.php",
            r"C:\srv\a.php",
            r"/a\xff.php",
        ] {
            assert_eq!(
                php_rows(&format!("#0 {file}(3): f()")),
                [format!("0 f {file}:3")]
            );
        }
    }

    /// The later of two sites in a line is PHP's, whichever form it has.
    #[test]
    fn php_sites_are_found_after_messages_that_look_like_one() {
        for (line, site) in [
            ("failed in /tmp/x:80 in lib/b.php on line 2", "lib/b.php:2"),
            (
                "failed in lib/q.php:7 in /srv/b.php on line 2",
                "/srv/b.php:2",
            ),
            (
                r"failed in /tmp/x in \\host\share\b.php:2",
                r"\\host\share\b.php:2",
            ),
            ("x in /a.php:3 (called at /b.php:9)", "/a.php:3"),
            (
                "cannot show [object] (foo) in lib/b.php on line 2",
                "lib/b.php:2",
            ),
            (
                "got [object] (E(code: 0): m at /a.php:3)\", in lib/b.php on line 2",
                "lib/b.php:2",
            ),
            (
                r"log x in /a.php:3\nStack trace:\n#0 {main} in lib/b.php on line 2",
                "lib/b.php:2",
            ),
            (
                r#"log {"t":"[object] (E(code: 0): m at /a.php:3)\n#0 {main}\n"} in lib/b.php on line 2"#,
                "lib/b.php:2",
            ),
            (r#"bad \n", in lib/b.php on line 2, retry"#, "lib/b.php:2"),
            // Only an absolute path holds spaces.
            (
                "failed in /tmp/x:80 in /srv/My App/b.php on line 2",
                "/srv/My App/b.php:2",
            ),
            (
                "failed in /tmp in /srv/look in here/b.php on line 2",
                "/srv/look in here/b.php:2",
            ),
        ] {
            assert_eq!(
                php_rows(&format!("PHP Warning:  {line}")),
                [format!("0 - {site}")],
                "{line}"
            );
        }
        let call = "1. log('(see) /tmp/x') src/b.php:3";
        assert_eq!(php_rows(call), ["0 log src/b.php:3"]);
        // A Monolog message can start like an error.
        let steps = "Next steps {\"exception\":\"[object] (E(code: 0): m at /srv/a.php:3)\"}";
        assert_eq!(php_rows(steps), ["0 - /srv/a.php:3"]);
        let last = "Warning: b in /srv/b.php on line 2 at /srv/a.php:3)\n[stacktrace]\n#0 {main}";
        assert_eq!(php_rows(last), ["0 - /srv/a.php:3", "0 {main} -:-"]);
        let plain = "Warning: b in /srv/b.php on line 2\n[stacktrace]\n#0 {main}";
        assert_eq!(php_rows(plain), ["0 - /srv/b.php:2", "0 {main} -:-"]);
        let message = format!("local.ERROR: PHP Warning:  x in step:4 {steps}");
        assert_eq!(php_rows(&message), ["0 - /srv/a.php:3"]);
        let stdin =
            "[object] (E(code: 0): x in step:4 at Standard input code:2)\n[stacktrace]\n#0 {main}";
        assert_eq!(php_rows(stdin), ["0 {main} -:-"]);
        let log = "[27-Dec-2026 03:55:03 UTC] PHP Warning:  b in /srv/b.php on line 2";
        assert_eq!(php_rows(log), ["0 - /srv/b.php:2"]);
    }

    #[test]
    fn traces_that_quote_php_keep_their_own_format() {
        let node = "\n    at handler (/app/server.js:12:5)";
        for (trace, format) in [
            (
                format!("Error: boom in /app/server.js:12\nStack trace:{node}"),
                "node",
            ),
            (
                format!("Error: boom at /app/server.js:12)\n[stacktrace]{node}"),
                "node",
            ),
            (
                format!("Error: PHP Warning:  x in /srv/a.php:3{node}"),
                "node",
            ),
            (
                "Error in /srv/app.c:12\nStack trace:\n#0 0x5581 in main /srv/app.c:12:3".into(),
                "gdb-asan",
            ),
            (format!("  File \"/app/a.py\", line 3{node}"), "python"),
            // An error on a line of its own still counts, and so does a frame.
            (format!("#0 /srv/a.php(3): f(){node}"), "php"),
            (format!("PHP Warning:  x in /srv/a.php:3{node}"), "php"),
            (
                format!("Error: PHP Warning:  x in /srv/a.php:3\n#0 {{main}}{node}"),
                "php",
            ),
        ] {
            assert_eq!(frames_of(&trace).0, format, "{trace}");
        }
        assert!(parse_trace("Stopped in /app/a.c:3\nStack trace:\n  main + 0x12\n").is_none());
    }

    #[test]
    fn php_paths_closures_and_evaluated_code_are_read_whole() {
        // PHP 8.4 names a closure after the function or file that declares it.
        let trace = "Error: x in /srv/Work in Progress (2)/a.php(9) : eval()'d code:1\nStack trace:\n#0 /srv/My App (v2)/Repo.php(32) : eval()'d code(1): App\\Repo->find(3)\n#1 /srv/My App (v2)/Repo.php(13): App\\Repo->{closure:App\\Repo::each():25}(1)\n#2 [internal function]: {closure:{closure:/srv/My App (v2)/run.php:5}:6}()\n#3 C:\\My App (v2)\\run.php(8): {closure:/srv/a{b/run.php:5}()\n#4 phar:///srv/a b.phar/c.php(4): foo('x(3): y')\n#5 {main}\nsee note (12): find()\n#1 see note (12): find()\n#1 /srv/note(12): see find()\n";
        assert_eq!(
            php_rows(trace),
            [
                "0 - /srv/Work in Progress (2)/a.php:9",
                "0 App\\Repo->find /srv/My App (v2)/Repo.php:32",
                "0 App\\Repo->{closure:App\\Repo::each():25} /srv/My App (v2)/Repo.php:13",
                "0 {closure:{closure:/srv/My App (v2)/run.php:5}:6} -:-",
                "0 {closure:/srv/a{b/run.php:5} C:\\My App (v2)\\run.php:8",
                "0 foo phar:///srv/a b.phar/c.php:4",
                "0 {main} -:-",
            ]
        );
        let xdebug = "Call Stack:\n    0.0001     495968   1. {main}() /srv/My App (v2)/run.php:0\n    0.0002     503232   2. eval('/srv/My App (v2)/Repo.php(32) : eval()'d code') /srv/My App (v2)/Repo.php:32\n    0.0002     503232   3. App\\Repo->find($id = 3) /srv/My App (v2)/Repo.php(32) : eval()'d code:1\n    0.0002     503336   4. App\\Repo->App\\{closure:/srv/My App (v2)/Repo.php:26-26}($id = 1) C:\\My App\\Repo.php:13\n    5. App\\Repo->each() phar:///srv/a b.phar/c.php:4\n    6 find (x) /srv/a.php:3\n";
        assert_eq!(
            php_rows(xdebug),
            [
                "0 App\\Repo->each phar:///srv/a b.phar/c.php:4",
                "0 App\\Repo->App\\{closure:/srv/My App (v2)/Repo.php:26-26} C:\\My App\\Repo.php:13",
                "0 App\\Repo->find /srv/My App (v2)/Repo.php:32",
                "0 eval /srv/My App (v2)/Repo.php:32",
                "0 {main} /srv/My App (v2)/run.php:0",
            ]
        );
        let bar = "App\\Foo->{closure:App\\Foo::bar():12}";
        assert_eq!(name_segments(bar), ["App", "Foo", "bar"]);
        let nested = "{closure:{closure:App\\Foo::bar():12}:13}";
        assert_eq!(name_segments(nested), ["App", "Foo", "bar"]);
        assert!(name_segments("{closure:/srv/run.php:5}").is_empty());
        assert!(name_segments("App\\{closure}").is_empty());
    }

    #[test]
    fn php_warning_on_line_form_parses() {
        let trace = "PHP Warning:  Undefined variable $x in /srv/app/lib/util.php on line 9\n";
        let (fmt, frames) = frames_of(trace);
        assert_eq!(fmt, "php");
        assert_eq!(
            brief(&frames[0].1),
            (None, Some("/srv/app/lib/util.php"), Some(9))
        );
    }

    #[test]
    fn xdebug_call_stack_table_is_reversed_to_innermost_first() {
        let trace = "PHP Fatal error:  Uncaught Error: nope in /srv/app/src/Foo.php on line 12\nCall Stack:\n    0.0001     393512   1. {main}() /srv/app/public/index.php:0\n    0.0020     512000   2. App\\Kernel->handle($req = class Request) /srv/app/public/index.php:17\n    0.0031     600000   3. App\\Foo->bar(1, 'x') /srv/app/src/Kernel.php:40\n";
        let (fmt, frames) = frames_of(trace);
        assert_eq!(fmt, "php-xdebug", "{frames:#?}");
        assert_eq!(frames.len(), 3);
        assert_eq!(
            brief(&frames[0].1),
            (
                Some("App\\Foo->bar"),
                Some("/srv/app/src/Kernel.php"),
                Some(40)
            )
        );
        assert_eq!(
            brief(&frames[2].1),
            (Some("{main}"), Some("/srv/app/public/index.php"), Some(0))
        );
        let compact = "1. App\\Foo->bar() /srv/app/src/Kernel.php:40\n2. {main}() /srv/app/public/index.php:0\n";
        let (fmt, frames) = frames_of(compact);
        assert_eq!(fmt, "php-xdebug");
        assert_eq!(frames.len(), 2);
    }

    #[test]
    fn rust_backtrace_attaches_at_lines_strips_hashes_and_dedupes_the_panic_line() {
        let trace = r#"thread 'main' panicked at crates/cli/src/main.rs:812:9:
bad input
stack backtrace:
   0: rust_begin_unwind
             at /rustc/abc123/library/std/src/panicking.rs:665:5
   1: core::panicking::panic_fmt
             at /rustc/abc123/library/core/src/panicking.rs:74:14
   2: codesage::run_from_trace::{{closure}}::h1a2b3c4d5e6f7a8b
             at /home/u/codesage/crates/cli/src/main.rs:812:9
   3: <alloc::vec::Vec<T> as core::clone::Clone>::clone
   4: codesage::main
             at /home/u/codesage/crates/cli/src/main.rs:900:5
note: Some details are omitted, run with `RUST_BACKTRACE=full` for a verbose backtrace.
"#;
        let (fmt, frames) = frames_of(trace);
        assert_eq!(fmt, "rust");
        assert_eq!(
            frames.len(),
            5,
            "the panic header repeats frame 2 and is dropped: {frames:#?}"
        );
        assert_eq!(
            brief(&frames[0].1),
            (
                Some("rust_begin_unwind"),
                Some("/rustc/abc123/library/std/src/panicking.rs"),
                Some(665)
            )
        );
        assert_eq!(
            brief(&frames[2].1),
            (
                Some("codesage::run_from_trace::{{closure}}"),
                Some("/home/u/codesage/crates/cli/src/main.rs"),
                Some(812)
            )
        );
        assert!(frames[2].1.raw.contains("\n             at "));
        assert_eq!(
            brief(&frames[3].1),
            (
                Some("<alloc::vec::Vec<T> as core::clone::Clone>::clone"),
                None,
                None
            )
        );
        assert_eq!(
            leaf_name("codesage::run_from_trace::{{closure}}").as_deref(),
            Some("run_from_trace")
        );
        assert_eq!(
            name_segments("<alloc::vec::Vec<T> as core::clone::Clone>::clone"),
            vec!["clone"]
        );

        // A panic header whose location no numbered frame repeats is kept.
        let lone = "thread 'main' panicked at src/lib.rs:3:5:\nboom\n   0: std::rt::lang_start\n             at /rustc/x/library/std/src/rt.rs:1:1\n";
        let (_, frames) = frames_of(lone);
        assert_eq!(frames.len(), 2);
        assert_eq!(brief(&frames[0].1), (None, Some("src/lib.rs"), Some(3)));
    }

    #[test]
    fn java_frames_skip_native_and_unknown_source() {
        let trace = r#"Exception in thread "main" java.lang.NullPointerException: x
	at com.acme.billing.Invoice.total(Invoice.java:88)
	at com.acme.billing.Invoice.<init>(Invoice.java:20)
	at java.base/jdk.internal.reflect.NativeMethodAccessorImpl.invoke0(Native Method)
	at com.acme.Main.lambda$run$0(Main.java:14)
	at com.acme.Main.main(Unknown Source)
"#;
        let (fmt, frames) = frames_of(trace);
        assert_eq!(fmt, "java");
        assert_eq!(frames.len(), 5);
        assert_eq!(
            brief(&frames[0].1),
            (
                Some("com.acme.billing.Invoice.total"),
                Some("Invoice.java"),
                Some(88)
            )
        );
        assert_eq!(
            name_segments("com.acme.billing.Invoice.<init>"),
            vec!["com", "acme", "billing", "Invoice"]
        );
        assert_eq!(brief(&frames[2].1).1, None);
        assert_eq!(leaf_name("com.acme.Main.lambda$run$0"), None);
        assert_eq!(
            brief(&frames[4].1),
            (Some("com.acme.Main.main"), None, None)
        );
    }

    #[test]
    fn java_caused_by_chain_puts_the_root_cause_first() {
        let trace = r#"javax.persistence.PersistenceException: could not execute statement
	at org.hibernate.internal.ExceptionConverterImpl.convert(ExceptionConverterImpl.java:154)
	at com.acme.OrderService.place(OrderService.java:44)
Caused by: org.hibernate.exception.ConstraintViolationException: could not execute statement
	at org.hibernate.exception.internal.SQLStateConversionDelegate.convert(SQLStateConversionDelegate.java:112)
	... 12 more
Caused by: org.postgresql.util.PSQLException: ERROR: duplicate key value
	at org.postgresql.core.v3.QueryExecutorImpl.receiveErrorResponse(QueryExecutorImpl.java:2676)
	at com.acme.OrderRepo.insert(OrderRepo.java:19)
	... 20 more
"#;
        let (fmt, frames) = frames_of(trace);
        assert_eq!(fmt, "java");
        assert_eq!(frames.len(), 5, "{frames:#?}");
        // Root cause (last `Caused by`) is stack 0 and its innermost frame is first.
        assert_eq!(frames[0].0, 0);
        assert_eq!(
            brief(&frames[0].1).0,
            Some("org.postgresql.core.v3.QueryExecutorImpl.receiveErrorResponse")
        );
        assert_eq!(brief(&frames[1].1).0, Some("com.acme.OrderRepo.insert"));
        assert_eq!(frames[2].0, 1);
        assert_eq!(
            brief(&frames[2].1).0,
            Some("org.hibernate.exception.internal.SQLStateConversionDelegate.convert")
        );
        assert_eq!(frames[3].0, 2);
        assert_eq!(
            brief(&frames[3].1).0,
            Some("org.hibernate.internal.ExceptionConverterImpl.convert")
        );
    }

    #[test]
    fn go_panic_pairs_function_and_location_lines_and_puts_running_goroutine_first() {
        let trace = "panic: runtime error: index out of range [3] with length 3\n\ngoroutine 18 [chan receive]:\nmain.worker(0xc000010000)\n\t/home/u/svc/internal/worker.go:9 +0x35\n\ngoroutine 1 [running]:\nmain.(*Server).handle(0xc000010000, {0x4b, 0x2})\n\t/home/u/svc/internal/server.go:42 +0x1a5\nmain.main()\n\t/home/u/svc/cmd/svc/main.go:15 +0x25\ncreated by net/http.(*Server).Serve\n";
        let (fmt, frames) = frames_of(trace);
        assert_eq!(fmt, "go");
        assert_eq!(frames.len(), 3, "{frames:#?}");
        assert_eq!(frames[0].0, 0);
        assert_eq!(
            brief(&frames[0].1),
            (
                Some("main.(*Server).handle"),
                Some("/home/u/svc/internal/server.go"),
                Some(42)
            )
        );
        assert_eq!(frames[2].0, 1);
        assert_eq!(brief(&frames[2].1).0, Some("main.worker"));
        assert_eq!(
            name_segments("main.(*Server).handle"),
            vec!["main", "Server", "handle"]
        );
        assert_eq!(leaf_name("main.main").as_deref(), Some("main"));
    }

    #[test]
    fn node_frames_with_and_without_function_and_windows_paths() {
        let trace = r#"TypeError: Cannot read properties of undefined (reading 'id')
    at Object.<anonymous> (/srv/api/src/users.js:12:18)
    at async handleRequest (/srv/api/src/server.js:40:5)
    at /srv/api/node_modules/express/lib/router/index.js:280:10
    at node:internal/main/run_main_module:28:49
    at render (C:\Users\dev\api\src\view.js:7:3)
"#;
        let (fmt, frames) = frames_of(trace);
        assert_eq!(fmt, "node");
        assert_eq!(frames.len(), 5, "{frames:#?}");
        assert_eq!(
            brief(&frames[0].1),
            (
                Some("Object.<anonymous>"),
                Some("/srv/api/src/users.js"),
                Some(12)
            )
        );
        assert_eq!(leaf_name("Object.<anonymous>"), None);
        assert_eq!(
            brief(&frames[1].1),
            (
                Some("handleRequest"),
                Some("/srv/api/src/server.js"),
                Some(40)
            )
        );
        assert_eq!(
            brief(&frames[3].1),
            (None, Some("node:internal/main/run_main_module"), Some(28))
        );
        assert_eq!(
            brief(&frames[4].1),
            (
                Some("render"),
                Some(r"C:\Users\dev\api\src\view.js"),
                Some(7)
            )
        );
        assert_eq!(
            normalize_path(r"C:\Users\dev\api\src\view.js"),
            "C:/Users/dev/api/src/view.js"
        );
    }

    /// `(stack, function, file, line)` of every frame.
    fn located(trace: &str) -> Vec<(u32, String, String, u32)> {
        frames_of(trace)
            .1
            .into_iter()
            .map(|(stack, f)| {
                (
                    stack,
                    f.function.unwrap_or_default(),
                    f.file.unwrap_or_default(),
                    f.line.unwrap_or_default(),
                )
            })
            .collect()
    }

    fn row(stack: u32, function: &str, file: &str, line: u32) -> (u32, String, String, u32) {
        (stack, function.to_string(), file.to_string(), line)
    }

    #[test]
    fn node_module_urls_and_paths_with_spaces_or_parentheses_are_frames() {
        // Frames as Node 22 prints them for ES modules and CommonJS files.
        let trace = r#"Error: x
    at file:///srv/web/app/(shop)/my%20dir/deep.mjs:1:55
    at Array.map (<anonymous>)
    at deep (file:///srv/web/app/(shop)/my%20dir/deep.mjs:2:37)
    at async file:///srv/web/esm.mjs:3:7
    at get total (/srv/web/app/(shop)/my dir/cart.cjs:4:27)
    at Object.run [as go] (/srv/web/app/(shop)/my dir/cart.cjs:5:73)
"#;
        let deep = "/srv/web/app/(shop)/my dir/deep.mjs";
        let cart = "/srv/web/app/(shop)/my dir/cart.cjs";
        assert_eq!(
            located(trace),
            [
                row(0, "", deep, 1),
                row(0, "deep", deep, 2),
                row(0, "", "/srv/web/esm.mjs", 3),
                row(0, "get total", cart, 4),
                row(0, "Object.run [as go]", cart, 5),
            ]
        );

        for (printed, file) in [
            ("file:///C:/web/a.mjs", "C:/web/a.mjs"),
            ("file:///srv/a.mjs?v=1#x", "/srv/a.mjs"),
            ("file:///srv/%C3%A9%2525.mjs", "/srv/é%25.mjs"),
            ("file:///srv/100%.mjs", "/srv/100%.mjs"),
            ("file:///srv/%zz%+4%4", "/srv/%zz%+4%4"),
            ("file:///srv/b.mjs#x", "/srv/b.mjs"),
            ("file:///1%3A/a.mjs", "/1:/a.mjs"),
            (r"C:\my web\(a)\b.js", r"C:\my web\(a)\b.js"),
            ("/srv/a%20b.js", "/srv/a%20b.js"),
        ] {
            for line in [
                format!("    at {printed}:7:1"),
                format!("    at f ({printed}:7:1)"),
            ] {
                assert_eq!(located(&line)[0].2, file, "{line}");
            }
        }
        // The innermost location of an `eval` frame is no file.
        for line in [
            "    at eval (eval at run (/srv/a.js:1:1), <anonymous>:1:7)",
            "    at two words.js:1:7",
        ] {
            assert!(parse_trace(line).is_none(), "{line}");
        }

        let db = fixture_db();
        let path = "app/(shop)/my dir/deep.mjs";
        let deep = sym("deep", "deep", SymbolKind::Function, path, 1, 3);
        seed(&db, path, Language::JavaScript, &[deep]);
        let r = run(&db, trace);
        assert_eq!((r.parsed, r.with_symbol), (5, 2));
        assert_eq!(r.frames[0].file.as_deref(), Some(path));
    }

    #[test]
    fn go_generic_range_over_func_and_escaped_package_frames_are_kept() {
        // Frames as Go 1.27 prints them, some with `GOTRACEBACK=system`.
        let trace = "panic: boom\n\ngoroutine 1 gp=0x16c7e87a1e0 m=0 mp=0x53f560 [running]:\nexample.com/my-app/pkg%2ev3.(*List[...]).Push.func1()\n\t/srv/my app/pkg.v3/p.go:6 +0x25\nexample.com/my-app/pkg%2ev3.Map[...]({0x456057940f0, 0x1, 0x52ca00}, 0x4560580cde8?)\n\t/srv/my app/pkg.v3/p.go:9 +0xbb fp=0x16c7e904dc0 sp=0x16c7e904d90 pc=0x483145\nmain.Each[...]-range1.1-range1()\n\t/srv/my app/main.go:10 +0x4e\nmain.Box[...].Get(0x0?)\n\t/srv/my app/main.go:8\nmain.P.Go-range1(0x412b3d?)\n\t/srv/my app/main.go:12 +0x4e\n\ngoroutine 2 gp=0x16c7e87a780 m=nil [force gc (idle)]:\nruntime.gopark(0x0?)\n\t/usr/local/go/src/runtime/proc.go:474 +0xca fp=0x16c7e8dafa8 sp=0x16c7e8daf88 pc=0x476eaa\n";
        let (p, main) = ("/srv/my app/pkg.v3/p.go", "/srv/my app/main.go");
        assert_eq!(
            located(trace),
            [
                row(
                    0,
                    "example.com/my-app/pkg%2ev3.(*List[...]).Push.func1",
                    p,
                    6
                ),
                row(0, "example.com/my-app/pkg%2ev3.Map[...]", p, 9),
                row(0, "main.Each[...]-range1.1-range1", main, 10),
                row(0, "main.Box[...].Get", main, 8),
                row(0, "main.P.Go-range1", main, 12),
                row(
                    1,
                    "runtime.gopark",
                    "/usr/local/go/src/runtime/proc.go",
                    474
                ),
            ]
        );
        assert_eq!(name_segments("main.Map[...]"), ["main", "Map"]);
        assert_eq!(
            name_segments("main.(*List[...]).Push"),
            ["main", "List", "Push"]
        );
    }

    #[test]
    fn java_frames_with_packaging_data_are_kept() {
        // The suffix as Logback 1.5.12 writes it, without `~` for an exact jar.
        let trace = "java.lang.RuntimeException: outer\n\tat com.acme.Shop.main(Shop.java:6) [shop.jar!/:1.0]\nCaused by: java.lang.IllegalStateException: x\n\tat com.acme.Shop.place(Shop.java:4) ~[classes/:na]\n\tat com.acme.Shop.run(Native Method) ~[na:na]\n\t... 1 common frames omitted\n";
        assert_eq!(
            located(trace),
            [
                row(0, "com.acme.Shop.place", "Shop.java", 4),
                row(0, "com.acme.Shop.run", "", 0),
                row(1, "com.acme.Shop.main", "Shop.java", 6),
            ]
        );
    }

    #[test]
    fn asan_report_splits_access_freed_and_allocated_stacks_in_that_order() {
        let trace = r#"==4242==ERROR: AddressSanitizer: heap-use-after-free on address 0x602000000014
READ of size 4 at 0x602000000014 thread T0
    #0 0x55d3f0 in read_header /home/u/proj/src/parse.c:123:12
    #1 0x55d590 in main /home/u/proj/src/main.c:31:9
    #2 0x7f1c2a029d8f in __libc_start_call_main (/lib/x86_64-linux-gnu/libc.so.6+0x29d8f)
0x602000000014 is located 4 bytes inside of 16-byte region
freed by thread T0 here:
    #0 0x4f0a2d in free ../../../../src/libsanitizer/asan/asan_malloc_linux.cpp:52
    #1 0x55d4a1 in release_header /home/u/proj/src/parse.c:210
previously allocated by thread T0 here:
    #0 0x4f0e6d in malloc ../../../../src/libsanitizer/asan/asan_malloc_linux.cpp:69
    #1 0x55d3a0 in alloc_header /home/u/proj/src/parse.c:100
SUMMARY: AddressSanitizer: heap-use-after-free /home/u/proj/src/parse.c:123:12 in read_header
"#;
        let (fmt, frames) = frames_of(trace);
        assert_eq!(fmt, "gdb-asan");
        assert_eq!(frames.len(), 7, "{frames:#?}");
        assert_eq!(frames[0].0, 0);
        assert_eq!(
            brief(&frames[0].1),
            (
                Some("read_header"),
                Some("/home/u/proj/src/parse.c"),
                Some(123)
            )
        );
        assert_eq!(
            brief(&frames[2].1),
            (Some("__libc_start_call_main"), None, None)
        );
        assert_eq!(frames[3].0, 1);
        assert_eq!(brief(&frames[4].1).0, Some("release_header"));
        assert_eq!(frames[5].0, 2);
        assert_eq!(brief(&frames[6].1).0, Some("alloc_header"));
    }

    #[test]
    fn gdb_backtrace_with_cpp_signatures_args_operators_and_unknown_frames() {
        let trace = "#0  0x00005555555551a9 in read_header (buf=0x5555555592a0 \"x\", n=4) at src/parse.c:123\n#1  0x000055555555520f in Foo::bar(int, char const*) (this=0x0, n=1, s=0x0) at src/foo.cpp:12\n#2  0x0000555555555300 in ns::f(void (*)(int)) (cb=0x555555555189) at src/ns.cpp:5\n#3  0x0000555555555400 in operator delete(void*) (p=0x0) at src/mem.cpp:3\n#4  0x0000555555555500 in main () at C:\\src\\main.c:31\n#5  0x00007ffff7c29d90 in ?? () from /lib/x86_64-linux-gnu/libc.so.6\n";
        let (fmt, frames) = frames_of(trace);
        assert_eq!(fmt, "gdb-asan");
        assert_eq!(frames.len(), 6, "{frames:#?}");
        assert_eq!(
            brief(&frames[0].1),
            (Some("read_header"), Some("src/parse.c"), Some(123))
        );
        assert_eq!(
            brief(&frames[1].1),
            (Some("Foo::bar"), Some("src/foo.cpp"), Some(12))
        );
        assert_eq!(
            brief(&frames[2].1),
            (Some("ns::f"), Some("src/ns.cpp"), Some(5))
        );
        assert_eq!(
            brief(&frames[3].1),
            (Some("operator delete"), Some("src/mem.cpp"), Some(3))
        );
        assert_eq!(
            brief(&frames[4].1),
            (Some("main"), Some(r"C:\src\main.c"), Some(31))
        );
        assert_eq!(brief(&frames[5].1), (Some("??"), None, None));
        assert!(name_segments("operator delete").is_empty());
        assert_eq!(name_segments("Foo::bar"), vec!["Foo", "bar"]);
    }

    #[test]
    fn cpp_frames_with_nested_signatures_and_spaced_paths_are_kept() {
        // Shaped after the output of gdb 15 and of GCC 13's sanitizers.
        for (frame, want) in [
            // Member functions, and what follows their parameters.
            (
                "0x1 in shop::Cart::total(int) const /a.cpp:5:3",
                "shop::Cart::total /a.cpp:5",
            ),
            (
                "Cart::each(int) const volatile & /a.cpp:5 (app+0x1)",
                "Cart::each /a.cpp:5",
            ),
            ("0x1 in f(int) volatile /a.cpp:5", "f /a.cpp:5"),
            ("0x1 in f(int) & /a.cpp:5", "f /a.cpp:5"),
            ("0x1 in f(int) [clone .cold] /a.cpp:5", "f /a.cpp:5"),
            ("0x1 in f(int) const (this=0x0) at a.cpp:5", "f a.cpp:5"),
            // Paths.
            ("0x1 in f /my app (v2)/a.cpp:5:3", "f /my app (v2)/a.cpp:5"),
            ("f (x=1) at my app/a.cpp:5", "f my app/a.cpp:5"),
            ("0x1 in f C:\\my app\\a.cpp:5", "f C:\\my app\\a.cpp:5"),
            ("0x1 in f(int) const src/a.cpp:5", "f src/a.cpp:5"),
            // Namespaces, templates, return types, ABI tags.
            (
                "0x1 in (anonymous namespace)::f(int) /a.cpp:5",
                "f /a.cpp:5",
            ),
            (
                "0x1 in ns::(anonymous namespace)::f (p=0x0) at a.cpp:5",
                "ns::f a.cpp:5",
            ),
            (
                "0x1 in P<A<int>, B<(E)1> >::go (this=0x0) at a.cpp:5",
                "P::go a.cpp:5",
            ),
            (
                "0x1 in unsigned long ns::f<int (*)(A<int>)>(int) /a.cpp:5",
                "ns::f /a.cpp:5",
            ),
            (
                "0x1 in invoke<int, main()::<lambda(int)>&> /a.cpp:5",
                "invoke /a.cpp:5",
            ),
            ("0x1 in void f<((1)<(4))>(int) /a.cpp:5", "f /a.cpp:5"),
            (
                "0x1 in decltype ({parm#1}+{parm#2}) add<int>(int) /a.cpp:5",
                "add /a.cpp:5",
            ),
            (
                "0x1 in ns::str[abi:cxx11](int) /a.cpp:5",
                "ns::str /a.cpp:5",
            ),
            (
                "0x1 in <F as Iterator>::next /a.rs:5",
                "<F as Iterator>::next /a.rs:5",
            ),
            ("0x1 in ns::été(int) const /a.cpp:5", "ns::été /a.cpp:5"),
            // Lambdas and other local scopes.
            (
                "0x1 in A::f() const::{lambda(int)#1}::operator()(int) const /a.cpp:5",
                "A::f::{lambda(int)#1}::operator() /a.cpp:5",
            ),
            (
                "0x1 in main()::<lambda(int)>::operator()(int) const (x=1) at a.cpp:5",
                "main::<lambda(int)>::operator() a.cpp:5",
            ),
            (
                "0x1 in A::f() volatile::B::g() /a.cpp:5",
                "A::f::B::g /a.cpp:5",
            ),
            ("0x1 in A::f() &::B::g() /a.cpp:5", "A::f::B::g /a.cpp:5"),
            ("0x1 in A::f() &&::B::g() /a.cpp:5", "A::f::B::g /a.cpp:5"),
            // Operators.
            (
                "0x1 in A::operator< (this=0x0, o=...) at a.cpp:5",
                "A::operator< a.cpp:5",
            ),
            (
                "0x1 in S& ns::operator<< <C, T<C> >(S&, int) /a.cpp:5",
                "ns::operator<< /a.cpp:5",
            ),
            (
                "0x1 in call<&A::operator->, int>::f() const /a.cpp:5",
                "call::f /a.cpp:5",
            ),
            (
                "0x1 in call<&A::operator<=>, int>::f() const /a.cpp:5",
                "call::f /a.cpp:5",
            ),
            (
                "0x1 in call<&A::operator>>, int>::f() const /a.cpp:5",
                "call::f /a.cpp:5",
            ),
            (
                "0x1 in call<&A::operator>, int>::f() const /a.cpp:5",
                "call::f /a.cpp:5",
            ),
            (
                "0x1 in A::operator B<int>() const /a.cpp:5",
                "A::operator B /a.cpp:5",
            ),
            (
                "0x1 in A::operator bool (this=0x0) at a.cpp:5",
                "A::operator bool a.cpp:5",
            ),
            (
                "0x1 in myoperator<int>(int) const /a.cpp:5",
                "myoperator /a.cpp:5",
            ),
            (
                "0x1 in my_operator<int>(int) const /a.cpp:5",
                "my_operator /a.cpp:5",
            ),
            // Brackets, quotes and `at` in gdb's argument values.
            (r#"0x1 in f (s="a) \" at x.c:1", n=1) at a.c:5"#, "f a.c:5"),
            (
                r#"0x1 in f (s="\\", a=39 '\'', b=34 '"', c=40 '(') at a.c:5"#,
                "f a.c:5",
            ),
            (r#"0x1 in f (s="\\") at a.c:5"#, "f a.c:5"),
            ("0x1 in f (t=12:30, u=1) at a.c:5", "f a.c:5"),
            // Templates and comparisons inside brackets.
            (
                "0x1 in f(int) [with T = P<A<int>, B[3]>; U = void (*)(A<T>)] /a.cpp:5",
                "f /a.cpp:5",
            ),
            (
                "0x1 in P<int [(1<2)], A<int [3]> >::go (this=0x0) at a.cpp:5",
                "P::go a.cpp:5",
            ),
            (
                "0x1 in <[A<T>; 3] as Iterator>::next /a.rs:5",
                "<[A<T>; 3] as Iterator>::next /a.rs:5",
            ),
            // No debug info: the module is no source file.
            (
                "0x1 in A::f(int) const (/my app (v2)/a.so+0x1f) (BuildId: ab)",
                "A::f :0",
            ),
            ("0x1 in f (a.so+0x1f)", "f :0"),
        ] {
            let got: Vec<String> = located(&format!("#1  {frame}"))
                .into_iter()
                .map(|(_, function, file, line)| format!("{function} {file}:{line}"))
                .collect();
            assert_eq!(got, [want], "{frame}");
        }
        for frame in [
            "fixed the crash at src/a.c:3",
            "0x1 in f my dir/a.c:3",
            "0x1 in f(int) my dir/a.c:3",
            "f (a.so+0x1f)",
            "0x1  (/lib/a.so+0x1f)",
            "0x1 in (/lib/a.so+0x1f)",
            "0x1 in A::f(int) const",
            "0x1 in raise () from /lib/libc.so.6",
            "0x1 in f (s=\"é\\",
        ] {
            assert!(parse_trace(&format!("#4  {frame}")).is_none(), "{frame}");
        }
    }

    #[test]
    fn gdb_names_go_methods_and_generics_as_go_tracebacks_do() {
        // As gdb 15 prints them for a Go 1.27 binary. The dot in the package
        // path `pkg.v3` is `%2e` there too.
        for (frame, want) in [
            (
                r#"0x1 in main.(*T).Method (t=0xc000012080, a=3, s="x (y)", ~r0=0) at /srv/main.go:8"#,
                "main.(*T).Method /srv/main.go:8",
            ),
            (
                "main.(*T).Method (t=<optimized out>) at /srv/main.go:8",
                "main.(*T).Method /srv/main.go:8",
            ),
            (
                "0x1 in main.V.Val (v=..., a=3, ~r0=0) at /srv/main.go:13",
                "main.V.Val /srv/main.go:13",
            ),
            (
                "0x1 in main.(*T).Method.func1 () at /srv/main.go:9",
                "main.(*T).Method.func1 /srv/main.go:9",
            ),
            (
                "0x1 in main.(*T).Run-range1 (x=1) at /srv/main.go:12",
                "main.(*T).Run-range1 /srv/main.go:12",
            ),
            (
                "0x1 in example.com/my-app/pkg%2ev3.(*Pair[go.shape.string,go.shape.func(int) string]).Set (p=0x1, .dict=0x492460 <example.com/my-app/pkg%2ev3..dict.Pair[string,func(int) string]>, k=...) at /srv/p.go:19",
                "example.com/my-app/pkg%2ev3.(*Pair[...]).Set /srv/p.go:19",
            ),
            (
                "0x1 in main.Pair[go.shape.int,go.shape.map[string][]int].Get (p=...) at /srv/p.go:22",
                "main.Pair[...].Get /srv/p.go:22",
            ),
            (
                "0x1 in main.Map[go.shape.struct { main.a string; main.b string }] (k=...) at /srv/main.go:21",
                "main.Map[...] /srv/main.go:21",
            ),
            // The arrow of a channel type is no bracket.
            (
                "0x1 in main.Box[go.shape.chan<- int].Get (b=...) at /srv/main.go:8",
                "main.Box[...].Get /srv/main.go:8",
            ),
            (
                "0x1 in main.Map[go.shape.<-chan int,go.shape.struct { main.a <-chan int }] (k=...) at /srv/main.go:21",
                "main.Map[...] /srv/main.go:21",
            ),
            (
                "0x1 in main.(*Box[go.shape.<-chan int]).Put (b=0x1) at /srv/main.go:9",
                "main.(*Box[...]).Put /srv/main.go:9",
            ),
            // A sanitizer prints no arguments.
            (
                "0x1 in main.(*T).Method /srv/main.go:8",
                "main.(*T).Method /srv/main.go:8",
            ),
            // Not Go: C++ operators and clones, a Rust crate hash, Objective-C.
            (
                "0x1 in A::operator[](int) const /a.cpp:5",
                "A::operator[] /a.cpp:5",
            ),
            (
                "0x1 in core[8b5fd0a1]::fmt::write (out=...) at a.rs:5",
                "core[8b5fd0a1]::fmt::write a.rs:5",
            ),
            (
                "0x1 in -[Cart total:] (self=0x1) at a.m:5",
                "-[Cart total:] a.m:5",
            ),
            ("0x1 in f.part.0(int*) at a.cpp:5", "f.part.0 a.cpp:5"),
        ] {
            let got: Vec<String> = located(&format!("#1  {frame}"))
                .into_iter()
                .map(|(_, function, file, line)| format!("{function} {file}:{line}"))
                .collect();
            assert_eq!(got, [want], "{frame}");
        }
        assert_eq!(name_segments("main.(*T).Method"), ["main", "T", "Method"]);
        assert_eq!(name_segments("main.Pair[...].Get"), ["main", "Pair", "Get"]);
    }

    #[test]
    fn unknown_text_parses_nothing() {
        assert!(parse_trace("nothing to see here\njust logs\n").is_none());
        assert!(parse_trace("").is_none());
    }

    fn sym(name: &str, qualified: &str, kind: SymbolKind, path: &str, a: u32, b: u32) -> Symbol {
        Symbol {
            name: name.to_string(),
            qualified_name: qualified.to_string(),
            kind,
            file_path: path.to_string(),
            line_start: a,
            line_end: b,
            col_start: 0,
            col_end: 0,
            rationale: Vec::new(),
            visibility: None,
            is_test: false,
            signature: None,
            overloaded: false,
            same_line_overload: false,
        }
    }

    fn seed(db: &Database, path: &str, lang: Language, symbols: &[Symbol]) {
        let id = db
            .upsert_file(&FileInfo {
                path: path.to_string(),
                language: lang,
                content_hash: format!("h-{path}"),
                is_test: false,
            })
            .unwrap();
        db.insert_symbols(id, symbols).unwrap();
    }

    const MODEL: &str = "src/Illuminate/Database/Eloquent/Model.php";
    const HAS_ONE_OR_MANY: &str = "src/Illuminate/Database/Eloquent/Relations/HasOneOrMany.php";
    const SESSION_HANDLER: &str = "src/Illuminate/Session/DatabaseSessionHandler.php";

    /// Qualified names as the parser stores them: PHP `Ns\Class\method`
    /// (sampled from the laravel-framework index), Rust `Type::method`.
    fn fixture_db() -> Database {
        let db = Database::open_in_memory().unwrap();
        seed(
            &db,
            "crates/graph/src/search.rs",
            Language::Rust,
            &[
                sym(
                    "search",
                    "search",
                    SymbolKind::Function,
                    "crates/graph/src/search.rs",
                    10,
                    80,
                ),
                sym(
                    "rerank",
                    "search::rerank",
                    SymbolKind::Function,
                    "crates/graph/src/search.rs",
                    30,
                    50,
                ),
            ],
        );
        seed(
            &db,
            "crates/cli/src/util.rs",
            Language::Rust,
            &[sym(
                "helper",
                "helper",
                SymbolKind::Function,
                "crates/cli/src/util.rs",
                1,
                5,
            )],
        );
        seed(
            &db,
            "crates/graph/src/util.rs",
            Language::Rust,
            &[sym(
                "helper",
                "helper",
                SymbolKind::Function,
                "crates/graph/src/util.rs",
                1,
                5,
            )],
        );
        seed(
            &db,
            "crates/cli/src/mcp/mod.rs",
            Language::Rust,
            &[sym(
                "capped_limit_tracked",
                "capped_limit_tracked",
                SymbolKind::Function,
                "crates/cli/src/mcp/mod.rs",
                104,
                125,
            )],
        );
        seed(
            &db,
            MODEL,
            Language::Php,
            &[
                sym(
                    "Model",
                    "Illuminate\\Database\\Eloquent\\Model",
                    SymbolKind::Class,
                    MODEL,
                    10,
                    2000,
                ),
                sym(
                    "save",
                    "Illuminate\\Database\\Eloquent\\Model\\save",
                    SymbolKind::Method,
                    MODEL,
                    1345,
                    1380,
                ),
                sym(
                    "performUpdate",
                    "Illuminate\\Database\\Eloquent\\Model\\performUpdate",
                    SymbolKind::Method,
                    MODEL,
                    1459,
                    1490,
                ),
            ],
        );
        seed(
            &db,
            HAS_ONE_OR_MANY,
            Language::Php,
            &[
                sym(
                    "HasOneOrMany",
                    "Illuminate\\Database\\Eloquent\\Relations\\HasOneOrMany",
                    SymbolKind::Class,
                    HAS_ONE_OR_MANY,
                    21,
                    629,
                ),
                sym(
                    "updateOrCreate",
                    "Illuminate\\Database\\Eloquent\\Relations\\HasOneOrMany\\updateOrCreate",
                    SymbolKind::Method,
                    HAS_ONE_OR_MANY,
                    298,
                    305,
                ),
                sym(
                    "save",
                    "Illuminate\\Database\\Eloquent\\Relations\\HasOneOrMany\\save",
                    SymbolKind::Method,
                    HAS_ONE_OR_MANY,
                    334,
                    340,
                ),
            ],
        );
        seed(
            &db,
            SESSION_HANDLER,
            Language::Php,
            &[sym(
                "performUpdate",
                "Illuminate\\Session\\DatabaseSessionHandler\\performUpdate",
                SymbolKind::Method,
                SESSION_HANDLER,
                170,
                180,
            )],
        );
        // A shallow, absolute PHP name that shares only its leaf and class
        // segment with a deeper namespace's frame.
        seed(
            &db,
            "types/Support/Collection.php",
            Language::Php,
            &[sym(
                "__invoke",
                "Invokable\\__invoke",
                SymbolKind::Method,
                "types/Support/Collection.php",
                28,
                30,
            )],
        );
        seed(
            &db,
            "src/com/acme/Foo.java",
            Language::Java,
            &[sym(
                "run",
                "com.acme.Foo.run",
                SymbolKind::Method,
                "src/com/acme/Foo.java",
                12,
                20,
            )],
        );
        seed(
            &db,
            "crates/cli/src/commands/query.rs",
            Language::Rust,
            &[sym(
                "cmd_search",
                "cmd_search",
                SymbolKind::Function,
                "crates/cli/src/commands/query.rs",
                100,
                160,
            )],
        );
        seed(
            &db,
            "crates/cli/src/main.rs",
            Language::Rust,
            &[sym(
                "main",
                "main",
                SymbolKind::Function,
                "crates/cli/src/main.rs",
                800,
                900,
            )],
        );
        seed(
            &db,
            "crates/parser/src/parse.rs",
            Language::Rust,
            &[sym(
                "ParsedTree",
                "ParsedTree",
                SymbolKind::Struct,
                "crates/parser/src/parse.rs",
                3,
                30,
            )],
        );
        // Rust free functions are stored with a bare qualified name.
        seed(
            &db,
            "crates/graph/src/mention.rs",
            Language::Rust,
            &[sym(
                "apply_mention_anchor",
                "apply_mention_anchor",
                SymbolKind::Function,
                "crates/graph/src/mention.rs",
                5,
                40,
            )],
        );
        db
    }

    /// A project root whose `Cargo.toml` mirrors this workspace's shape:
    /// package `codesage` at `crates/cli`, `codesage-graph` at
    /// `crates/graph`, plus a `libs/*` glob member.
    static ROOT: LazyLock<tempfile::TempDir> = LazyLock::new(|| {
        let dir = tempfile::tempdir().unwrap();
        let w = |rel: &str, body: &str| {
            let p = dir.path().join(rel);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, body).unwrap();
        };
        w(
            "Cargo.toml",
            "[workspace]\n# members = [\"crates/ghost\"]\nmembers = [\n    \"crates/graph\",\n    \"crates/cli\",\n    \"libs/*\",\n]\n\n[workspace.package]\nversion = \"0.1.0\"\n",
        );
        w(
            "crates/graph/Cargo.toml",
            "[package]\nname = \"codesage-graph\"\nversion.workspace = true\n\n[dependencies]\nname = \"not-a-package-name\"\n",
        );
        w(
            "crates/cli/Cargo.toml",
            "[package]\nname = \"codesage\"\n\n[[bin]]\nname = \"codesage\"\n",
        );
        w(
            "libs/parser/Cargo.toml",
            "[package]\nname = \"toml-parser\"\n",
        );
        dir
    });

    fn run_limit(db: &Database, trace: &str, limit: Option<usize>) -> FromTraceReport {
        from_trace(
            db,
            ROOT.path(),
            &FromTraceRequest {
                trace: trace.to_string(),
                limit,
            },
        )
        .unwrap()
    }

    fn run(db: &Database, trace: &str) -> FromTraceReport {
        run_limit(db, trace, None)
    }

    #[test]
    fn crate_map_reads_packages_members_and_globs() {
        let m = CrateMap::load(ROOT.path());
        assert_eq!(
            m.dirs.get("codesage_graph").map(String::as_str),
            Some("crates/graph")
        );
        assert_eq!(
            m.dirs.get("codesage").map(String::as_str),
            Some("crates/cli")
        );
        assert_eq!(
            m.dirs.get("toml_parser").map(String::as_str),
            Some("libs/parser")
        );
        assert!(
            !m.dirs.contains_key("ghost"),
            "commented-out member ignored"
        );
        assert!(!m.dirs.contains_key("not_a_package_name"));
        assert_eq!(m.dirs.len(), 3);

        let empty = tempfile::tempdir().unwrap();
        assert!(CrateMap::load(empty.path()).dirs.is_empty());
        // Place real manifests at escaped paths so the guard test is non-vacuous.
        let hostile = tempfile::tempdir().unwrap();
        let root = hostile.path().join("outside/root");
        let sibling = hostile.path().join("outside/sibling");
        let abs = hostile.path().join("abs");
        for d in [&root, &sibling, &abs] {
            std::fs::create_dir_all(d).unwrap();
        }
        std::fs::write(
            sibling.join("Cargo.toml"),
            "[package]\nname = \"escapee\"\n",
        )
        .unwrap();
        std::fs::write(abs.join("Cargo.toml"), "[package]\nname = \"absolutee\"\n").unwrap();
        std::fs::write(
            root.join("Cargo.toml"),
            format!(
                "[workspace]\nmembers = [\"../sibling\", \"{}\", \"{}/*\"]\n",
                abs.display(),
                hostile.path().display()
            ),
        )
        .unwrap();
        assert_eq!(
            package_name(&read_manifest(&sibling.join("Cargo.toml")).unwrap()).as_deref(),
            Some("escapee")
        );
        assert_eq!(
            package_name(&read_manifest(&abs.join("Cargo.toml")).unwrap()).as_deref(),
            Some("absolutee")
        );
        let escaped = CrateMap::load(&root);
        assert!(
            escaped.dirs.is_empty(),
            "members outside the root were followed: {:?}",
            escaped.dirs
        );
        let frame = ["codesage_graph", "search", "f"];
        assert!(
            !CrateMap::load(empty.path()).path_agrees("crates/graph/src/search.rs", &frame),
            "no Cargo.toml: no module path can agree"
        );

        assert!(m.path_agrees("crates/graph/src/search.rs", &frame));
        assert!(m.path_agrees("crates/graph/src/search/mod.rs", &frame));
        assert!(m.path_agrees("crates/cli/src/main.rs", &["codesage", "main"]));
        assert!(m.path_agrees("crates/cli/src/lib.rs", &["codesage", "f"]));
        assert!(m.path_agrees(
            "crates/cli/src/commands/query.rs",
            &["codesage", "commands", "query", "cmd_search"]
        ));
        assert!(!m.path_agrees(
            "crates/cli/src/commands/query.rs",
            &["codesage", "query", "cmd_search"],
        ));
        assert!(!m.path_agrees("crates/graph/src/search.rs", &["foo_graph", "search", "f"]));
        assert!(!m.path_agrees("crates/cli/src/main.rs", &["foo_cli", "main"]));
        assert!(!m.path_agrees("crates/parser/src/parse.rs", &["toml_parser", "parse", "T"]));
    }

    #[test]
    fn rust_frame_resolves_to_innermost_spanning_symbol() {
        let db = fixture_db();
        let r = run(
            &db,
            "   0: codesage_graph::search::rerank::{{closure}}\n             at /home/u/codesage/crates/graph/src/search.rs:35:9\n   1: codesage_graph::search::search\n             at /home/u/codesage/crates/graph/src/search.rs:70:5\n   2: std::rt::lang_start\n             at /rustc/abc/library/std/src/rt.rs:100:5\n",
        );
        assert_eq!(r.format, "rust");
        assert_eq!(r.order, "innermost-first");
        assert_eq!(r.stacks, 1);
        assert_eq!(
            (
                r.parsed,
                r.resolved,
                r.with_symbol,
                r.ambiguous,
                r.unresolved
            ),
            (3, 2, 2, 0, 1)
        );
        let f0 = &r.frames[0];
        assert_eq!(f0.status, TraceFrameStatus::Resolved);
        assert_eq!(f0.stack, 0);
        assert_eq!(f0.file.as_deref(), Some("crates/graph/src/search.rs"));
        assert_eq!(f0.symbol.as_ref().unwrap().name, "rerank");
        assert_eq!(r.frames[1].symbol.as_ref().unwrap().name, "search");
        let f2 = &r.frames[2];
        assert_eq!(f2.status, TraceFrameStatus::Unresolved);
        assert!(f2.candidates.is_empty());
        assert!(f2.symbol.is_none());
        assert_eq!(f2.file.as_deref(), Some("/rustc/abc/library/std/src/rt.rs"));
    }

    #[test]
    fn same_suffix_in_two_files_is_ambiguous_with_candidates() {
        let db = fixture_db();
        let r = run(&db, "#0 0x1 in helper src/util.rs:3\n");
        assert_eq!(r.format, "gdb-asan");
        let f = &r.frames[0];
        assert_eq!(f.status, TraceFrameStatus::Ambiguous);
        assert!(f.symbol.is_none());
        assert_eq!(
            f.candidates,
            vec!["crates/cli/src/util.rs", "crates/graph/src/util.rs"]
        );
        assert_eq!(r.ambiguous, 1);
    }

    #[test]
    fn name_only_frames_resolve_only_on_qualified_agreement() {
        let db = fixture_db();
        // Two bare definitions: ambiguous with both.
        let r = run(&db, "   0: codesage::helper\n");
        let f = &r.frames[0];
        assert_eq!(f.status, TraceFrameStatus::Ambiguous);
        assert_eq!(
            f.candidates,
            vec!["crates/cli/src/util.rs:1", "crates/graph/src/util.rs:1"]
        );
        // The index's `search::rerank` is a suffix of the printed path.
        let r = run(&db, "   0: codesage_graph::search::rerank\n");
        let f = &r.frames[0];
        assert_eq!(f.status, TraceFrameStatus::Resolved);
        assert_eq!(f.file.as_deref(), Some("crates/graph/src/search.rs"));
        assert_eq!(f.symbol.as_ref().unwrap().qualified_name, "search::rerank");
        // A bare-stored Rust free function agrees through its file path:
        // `codesage_graph` ↔ `crates/graph`, `search` ↔ `search.rs`.
        let r = run(&db, "   0: codesage_graph::search::search\n");
        let f = &r.frames[0];
        assert_eq!(f.status, TraceFrameStatus::Resolved, "{f:#?}");
        assert_eq!(f.file.as_deref(), Some("crates/graph/src/search.rs"));
        let r = run(&db, "   0: codesage_graph::mention::apply_mention_anchor\n");
        let f = &r.frames[0];
        assert_eq!(f.status, TraceFrameStatus::Resolved, "{f:#?}");
        assert_eq!(
            f.symbol.as_ref().unwrap().path,
            "crates/graph/src/mention.rs"
        );
        // The module path names a different file: a lead, not a location.
        let r = run(&db, "   0: codesage_graph::index::apply_mention_anchor\n");
        let f = &r.frames[0];
        assert_eq!(f.status, TraceFrameStatus::Ambiguous, "{f:#?}");
        assert_eq!(f.candidates, vec!["crates/graph/src/mention.rs:5"]);
        assert_eq!(f.candidates_total, 1);
        // Another crate's module of the same name does not agree either.
        let r = run(&db, "   0: codesage_cli::search::search\n");
        assert_eq!(r.frames[0].status, TraceFrameStatus::Ambiguous);
        // The binary crate is package `codesage`, whose directory is
        // `crates/cli`: only the manifest knows that.
        let r = run(&db, "   0: codesage::commands::query::cmd_search\n");
        let f = &r.frames[0];
        assert_eq!(f.status, TraceFrameStatus::Resolved, "{f:#?}");
        assert_eq!(f.file.as_deref(), Some("crates/cli/src/commands/query.rs"));
        // Crates that merely end in a path component, or are not in the
        // workspace at all, never agree.
        for frame in [
            "   0: toml_parser::parse::ParsedTree\n",
            "   0: foo_graph::search::search\n",
            "   0: foo_cli::main\n",
            "   0: anstyle_query::commands::query::cmd_search\n",
        ] {
            let r = run(&db, frame);
            assert_ne!(
                r.frames[0].status,
                TraceFrameStatus::Resolved,
                "{frame:?} must not resolve: {:#?}",
                r.frames[0]
            );
        }
    }

    #[test]
    fn name_only_frames_never_cross_languages() {
        let db = fixture_db();
        // A Java frame on an index that only has a Rust `helper`.
        let r = run(&db, "\tat com.acme.Util.helper(Unknown Source)\n");
        assert_eq!(r.format, "java");
        let f = &r.frames[0];
        assert_eq!(f.status, TraceFrameStatus::Unresolved, "{f:#?}");
        assert!(f.candidates.is_empty());
        // A PHP internal-function frame naming a Rust function.
        let r = run(
            &db,
            "#0 [internal function]: capped_limit_tracked()\n#1 {main}\n",
        );
        assert_eq!(r.format, "php");
        assert_eq!(
            r.frames[0].status,
            TraceFrameStatus::Unresolved,
            "{:#?}",
            r.frames[0]
        );
        assert!(r.frames[0].candidates.is_empty());
        assert_eq!(r.frames[1].function.as_deref(), Some("{main}"));
        assert_eq!(r.frames[1].status, TraceFrameStatus::Unresolved);
        assert_eq!(r.unresolved, 2);
    }

    #[test]
    fn vendor_path_is_unresolved_without_candidates() {
        let db = fixture_db();
        let r = run(
            &db,
            "  File \"/srv/app/vendor/lib/thing.py\", line 3, in helper\n",
        );
        let f = &r.frames[0];
        assert_eq!(f.status, TraceFrameStatus::Unresolved);
        assert!(
            f.candidates.is_empty(),
            "no guessing by name for out-of-index files"
        );
        assert!(f.symbol.is_none());
    }

    #[test]
    fn php_call_site_frames_resolve_the_named_method_by_qualified_agreement() {
        let db = fixture_db();
        // `Model->save()` called from inside HasOneOrMany, which has its own
        // `save`: the qualified form must win over the in-file bare name.
        let r = run(
            &db,
            "#0 /var/www/src/Illuminate/Database/Eloquent/Relations/HasOneOrMany.php(300): Illuminate\\Database\\Eloquent\\Model->save()\n",
        );
        let f = &r.frames[0];
        assert_eq!(f.status, TraceFrameStatus::Resolved);
        assert_eq!(f.file.as_deref(), Some(HAS_ONE_OR_MANY));
        assert_eq!(f.line, Some(300));
        let s = f.symbol.as_ref().unwrap();
        assert_eq!(
            s.qualified_name,
            "Illuminate\\Database\\Eloquent\\Model\\save"
        );
        assert_eq!(s.path, MODEL);

        // Short class name: the printed `Model\save` is a suffix of the stored
        // name, and only one definition satisfies it.
        let r = run(
            &db,
            "#0 /var/www/src/Illuminate/Database/Eloquent/Relations/HasOneOrMany.php(300): Model->save()\n",
        );
        assert_eq!(r.frames[0].symbol.as_ref().unwrap().path, MODEL);

        // Vendor call site naming a project method: two bare `performUpdate`
        // definitions, one qualified agreement.
        let r = run(
            &db,
            "#0 /var/www/vendor/foo/Bootstrap.php(9): Illuminate\\Database\\Eloquent\\Model->performUpdate()\n",
        );
        let f = &r.frames[0];
        assert_eq!(f.status, TraceFrameStatus::Resolved, "{f:#?}");
        assert_eq!(
            f.file.as_deref(),
            Some("/var/www/vendor/foo/Bootstrap.php"),
            "the call site stays as printed"
        );
        assert_eq!(f.symbol.as_ref().unwrap().path, MODEL);

        // A bare function name from a vendor call site is not enough.
        let r = run(&db, "#0 /var/www/vendor/x.php(5): performUpdate()\n");
        assert_eq!(r.frames[0].status, TraceFrameStatus::Unresolved);
        assert!(r.frames[0].symbol.is_none());

        // A qualified name nothing agrees with falls back to a lead: both
        // bare definitions as candidates, no symbol.
        let r = run(
            &db,
            "#0 /var/www/src/Illuminate/Database/Eloquent/Model.php(1350): App\\Legacy\\Thing->performUpdate()\n",
        );
        let f = &r.frames[0];
        assert_eq!(f.status, TraceFrameStatus::Ambiguous, "{f:#?}");
        assert_eq!(
            f.candidates,
            vec![format!("{MODEL}:1459"), format!("{SESSION_HANDLER}:170")]
        );

        // A PHP 8.4 closure resolves to the method that declares it, not to the
        // other `performUpdate`.
        let r = run(
            &db,
            "#0 /var/www/src/Illuminate/Database/Eloquent/Model.php(1350): Illuminate\\Database\\Eloquent\\Model->{closure:Illuminate\\Database\\Eloquent\\Model::performUpdate():1470}()\n",
        );
        let f = &r.frames[0];
        assert_eq!(f.status, TraceFrameStatus::Resolved, "{f:#?}");
        assert_eq!(f.symbol.as_ref().unwrap().line_start, 1459);

        // The fatal line names the throw point: the spanning method.
        let r = run(
            &db,
            "PHP Fatal error:  Uncaught RuntimeException: boom in /var/www/src/Illuminate/Database/Eloquent/Model.php:1360\n",
        );
        assert_eq!(r.frames[0].symbol.as_ref().unwrap().name, "save");
    }

    #[test]
    fn limit_truncates_and_notes_and_zero_means_default() {
        let db = fixture_db();
        let r = run_limit(&db, "   0: a\n   1: b\n   2: c\n", Some(2));
        assert_eq!(r.parsed, 3);
        assert_eq!(r.frames.len(), 2);
        assert!(r.note.as_deref().unwrap().contains("2 of 3"));

        let r = run_limit(&db, "   0: a\n   1: b\n   2: c\n", Some(0));
        assert_eq!(r.frames.len(), 3);
        assert!(r.note.is_none());
    }

    #[test]
    fn absolute_qualified_names_never_agree_with_a_shallower_stored_name() {
        let db = fixture_db();
        // The stored `Invokable\__invoke` is shorter than the printed
        // `App\Domain\Rules\Invokable\__invoke`; in PHP that is a different
        // namespace, so it is at most a lead.
        let r = run(
            &db,
            "#0 /var/www/src/Illuminate/Database/Eloquent/Model.php(1350): App\\Domain\\Rules\\Invokable->__invoke()\n",
        );
        let f = &r.frames[0];
        assert_ne!(f.status, TraceFrameStatus::Resolved, "{f:#?}");
        assert!(f.symbol.is_none());
        assert_eq!(f.candidates, vec!["types/Support/Collection.php:28"]);
        // The frame-shorter direction still agrees: `Model->save()` and a
        // Java `Foo.run(Native Method)` pin their absolute definitions.
        let r = run(
            &db,
            "#0 /var/www/src/Illuminate/Database/Eloquent/Relations/HasOneOrMany.php(300): Model->save()\n",
        );
        assert_eq!(r.frames[0].status, TraceFrameStatus::Resolved);
        assert_eq!(r.frames[0].symbol.as_ref().unwrap().path, MODEL);
        let r = run(&db, "\tat Foo.run(Native Method)\n");
        assert_eq!(r.format, "java");
        let f = &r.frames[0];
        assert_eq!(f.status, TraceFrameStatus::Resolved, "{f:#?}");
        assert_eq!(
            f.symbol.as_ref().unwrap().qualified_name,
            "com.acme.Foo.run"
        );
        assert!(r.root_cause_first, "a Java trace is a cause chain");
    }

    #[test]
    fn java_suppressed_blocks_are_siblings_never_the_root_cause() {
        // try-with-resources: primary plus a Suppressed close failure.
        let trace = "java.io.IOException: read failed\n\tat com.acme.Reader.read(Reader.java:10)\n\tSuppressed: java.io.IOException: close failed\n\t\tat com.acme.Reader.close(Reader.java:30)\n";
        let (fmt, frames) = frames_of(trace);
        assert_eq!(fmt, "java");
        assert_eq!(frames.len(), 2);
        assert_eq!(frames[0].0, 0);
        assert_eq!(brief(&frames[0].1).0, Some("com.acme.Reader.read"));
        assert_eq!(frames[1].0, 1);
        assert_eq!(brief(&frames[1].1).0, Some("com.acme.Reader.close"));

        // A suppressed exception with its own `Caused by:` (printed at the
        // Suppressed indent) stays in the suppressed subtree; the primary
        // chain's `Caused by:` at indent 0 is the root cause.
        let trace = "java.lang.RuntimeException: wrapped\n\tat com.acme.Service.run(Service.java:5)\n\tSuppressed: java.io.IOException: close failed\n\t\tat com.acme.Reader.close(Reader.java:30)\n\tCaused by: java.io.IOException: flush failed\n\t\tat com.acme.Reader.flush(Reader.java:44)\nCaused by: java.io.IOException: read failed\n\tat com.acme.Reader.read(Reader.java:10)\n";
        let (_, frames) = frames_of(trace);
        assert_eq!(frames.len(), 4, "{frames:#?}");
        assert_eq!(
            (frames[0].0, brief(&frames[0].1).0),
            (0, Some("com.acme.Reader.read"))
        );
        assert_eq!(
            (frames[1].0, brief(&frames[1].1).0),
            (1, Some("com.acme.Service.run"))
        );
        assert_eq!(
            (frames[2].0, brief(&frames[2].1).0),
            (2, Some("com.acme.Reader.close"))
        );
        assert_eq!(
            (frames[3].0, brief(&frames[3].1).0),
            (3, Some("com.acme.Reader.flush"))
        );

        // Three levels: a `Caused by:` printed after a deeper nested
        // `Suppressed:` but at the outer suppressed block's indent still
        // belongs to that outer block, not the primary chain. Primary A,
        // \tSuppressed B, \t\tSuppressed C, \tCaused by D → A, B, C, D.
        let trace = "java.lang.RuntimeException: A\n\tat com.acme.A.a(A.java:1)\n\tSuppressed: java.io.IOException: B\n\t\tat com.acme.B.b(B.java:2)\n\t\tSuppressed: java.io.IOException: C\n\t\t\tat com.acme.C.c(C.java:3)\n\tCaused by: java.io.IOException: D\n\t\tat com.acme.D.d(D.java:4)\n";
        let (_, frames) = frames_of(trace);
        let order: Vec<(u32, Option<&str>)> =
            frames.iter().map(|(s, f)| (*s, brief(f).0)).collect();
        assert_eq!(
            order,
            vec![
                (0, Some("com.acme.A.a")),
                (1, Some("com.acme.B.b")),
                (2, Some("com.acme.C.c")),
                (3, Some("com.acme.D.d")),
            ],
            "{frames:#?}"
        );
        // With a real outer cause after the suppressed subtree: F, A, B, C, D.
        let trace =
            format!("{trace}Caused by: java.io.IOException: F\n\tat com.acme.F.f(F.java:6)\n");
        let (_, frames) = frames_of(&trace);
        let order: Vec<(u32, Option<&str>)> =
            frames.iter().map(|(s, f)| (*s, brief(f).0)).collect();
        assert_eq!(
            order,
            vec![
                (0, Some("com.acme.F.f")),
                (1, Some("com.acme.A.a")),
                (2, Some("com.acme.B.b")),
                (3, Some("com.acme.C.c")),
                (4, Some("com.acme.D.d")),
            ],
            "{frames:#?}"
        );

        // A cause with its own Suppressed block: the cause is stack 0, the
        // primary stack 1, the suppressed block last.
        let trace = "java.lang.RuntimeException: wrapped\n\tat com.acme.Service.run(Service.java:5)\nCaused by: java.io.IOException: read failed\n\tat com.acme.Reader.read(Reader.java:10)\n\tSuppressed: java.io.IOException: close failed\n\t\tat com.acme.Reader.close(Reader.java:30)\n";
        let (_, frames) = frames_of(trace);
        assert_eq!(frames.len(), 3);
        assert_eq!(
            (frames[0].0, brief(&frames[0].1).0),
            (0, Some("com.acme.Reader.read"))
        );
        assert_eq!(
            (frames[1].0, brief(&frames[1].1).0),
            (1, Some("com.acme.Service.run"))
        );
        assert_eq!(
            (frames[2].0, brief(&frames[2].1).0),
            (2, Some("com.acme.Reader.close"))
        );
    }

    #[test]
    fn candidates_are_capped_with_the_total_kept() {
        let db = Database::open_in_memory().unwrap();
        for i in 0..57 {
            let path = format!(
                "src/Illuminate/Console/View/Components/Mutators/EnsureDynamicContentIsHighlighted{i:02}.php"
            );
            seed(
                &db,
                &path,
                Language::Php,
                &[sym(
                    "__invoke",
                    &format!(
                        "Illuminate\\Console\\View\\Components\\Mutators\\Highlighted{i:02}\\__invoke"
                    ),
                    SymbolKind::Method,
                    &path,
                    13,
                    19,
                )],
            );
        }
        let r = run(
            &db,
            "#0 /srv/app/src/Illuminate/Console/View/Components/Mutators/EnsureDynamicContentIsHighlighted00.php(5): Closure->__invoke()\n",
        );
        let f = &r.frames[0];
        assert_eq!(f.status, TraceFrameStatus::Ambiguous);
        assert_eq!(f.candidates.len(), MAX_CANDIDATES);
        assert_eq!(f.candidates_total, 57);
        let r = run(&db, "#0 [internal function]: Closure->__invoke()\n");
        let f = &r.frames[0];
        assert_eq!(f.status, TraceFrameStatus::Ambiguous);
        assert_eq!(f.candidates.len(), MAX_CANDIDATES_NAME_ONLY);
        assert_eq!(f.candidates_total, 57);
        assert!(f.candidates[0].ends_with("Highlighted00.php:13"));

        // Long name-only traces must leave enough MCP budget to retain every frame.
        let mut trace = String::new();
        for i in 0..42 {
            trace.push_str(&format!("#{i} [internal function]: Closure->__invoke()\n"));
        }
        let r = run(&db, &trace);
        assert_eq!(r.frames.len(), 42);
        assert_eq!(r.ambiguous, 42);
        let json = serde_json::to_string(&r).unwrap();
        let candidate_chars: usize = r
            .frames
            .iter()
            .flat_map(|f| f.candidates.iter())
            .map(|c| c.len() + 4)
            .sum();
        let uncapped_estimate = json.len() - candidate_chars + candidate_chars * 57 / 5;
        assert!(
            json.len() <= 32_000,
            "42 capped name-only frames serialize to {} chars (uncapped would be ~{uncapped_estimate})",
            json.len()
        );
        assert!(
            json.len() * 3 < uncapped_estimate,
            "cap should cut the payload by more than 3x: {} vs ~{uncapped_estimate}",
            json.len()
        );
        eprintln!(
            "from_trace: 42 name-only frames = {} chars capped, ~{uncapped_estimate} uncapped",
            json.len()
        );

        let db = Database::open_in_memory().unwrap();
        for i in 0..12 {
            seed(&db, &format!("pkg{i:02}/src/util.rs"), Language::Rust, &[]);
        }
        let r = run(&db, "#0 0x1 in helper src/util.rs:3\n");
        let f = &r.frames[0];
        assert_eq!(f.status, TraceFrameStatus::Ambiguous);
        assert_eq!(f.candidates.len(), MAX_CANDIDATES);
        assert_eq!(f.candidates_total, 12);
    }

    #[test]
    fn rust_panics_on_several_threads_split_into_stacks() {
        let trace = "thread 'worker' panicked at src/worker.rs:9:5:\nboom\nstack backtrace:\n   0: app::worker::run\n             at /home/u/app/src/worker.rs:9:5\nthread 'main' panicked at src/main.rs:20:9:\nworker died\nstack backtrace:\n   0: app::main\n             at /home/u/app/src/main.rs:20:9\n";
        let (fmt, frames) = frames_of(trace);
        assert_eq!(fmt, "rust");
        assert_eq!(frames.len(), 2, "{frames:#?}");
        assert_eq!(
            (frames[0].0, brief(&frames[0].1).0),
            (0, Some("app::worker::run"))
        );
        assert_eq!((frames[1].0, brief(&frames[1].1).0), (1, Some("app::main")));
        // Rust 1.91 and later print the thread id.
        let with_ids = trace
            .replace("'worker' ", "'worker' (4243) ")
            .replace("'main' ", "'main' (4242) ");
        assert_eq!(frames_of(&with_ids), (fmt, frames));
        let db = fixture_db();
        let r = run(&db, trace);
        assert_eq!(r.stacks, 2);
        assert!(
            !r.root_cause_first,
            "thread order is positional, not causal"
        );
    }

    #[test]
    fn multi_stack_truncation_note_names_the_dropped_stacks() {
        let db = fixture_db();
        let trace = "a.X: outer\n\tat com.acme.A.a(A.java:1)\nCaused by: b.X: mid\n\tat com.acme.B.b(B.java:2)\nCaused by: c.X: deep\n\tat com.acme.C.c(C.java:3)\nCaused by: d.X: deepest\n\tat com.acme.D.d(D.java:4)\n\tat com.acme.D.e(D.java:5)\n";
        let r = run_limit(&db, trace, Some(2));
        assert_eq!(r.stacks, 4);
        assert_eq!(r.frames.len(), 2);
        assert!(r.frames.iter().all(|f| f.stack == 0));
        let note = r.note.as_deref().unwrap();
        assert!(note.contains("stacks 0..=0 of 4"), "{note}");
        assert!(note.contains("stacks 1..=3 dropped"), "{note}");
        assert!(!note.contains("innermost"), "{note}");

        let r = run_limit(&db, trace, Some(4));
        let note = r.note.as_deref().unwrap();
        assert!(note.contains("stacks 0..=2 of 4"), "{note}");
        assert!(note.contains("stacks 3..=3 dropped"), "{note}");
    }

    #[test]
    fn indented_python_chained_traceback_splits_into_stacks() {
        let trace = "    Traceback (most recent call last):\n      File \"/srv/app/db.py\", line 30, in connect\n        sock.connect(addr)\n    ConnectionRefusedError: refused\n\n    The above exception was the direct cause of the following exception:\n\n    Traceback (most recent call last):\n      File \"/srv/app/boot.py\", line 9, in boot\n        raise StartupError(\"db\") from exc\n    StartupError: db\n";
        let (fmt, frames) = frames_of(trace);
        assert_eq!(fmt, "python");
        assert_eq!(frames.len(), 2);
        assert_eq!((frames[0].0, brief(&frames[0].1).0), (0, Some("connect")));
        assert_eq!((frames[1].0, brief(&frames[1].1).0), (1, Some("boot")));
    }

    #[test]
    fn python_exception_group_puts_the_failed_tasks_before_the_group() {
        // Python 3.13, two failing tasks in an `asyncio.TaskGroup`.
        let trace = r#"  + Exception Group Traceback (most recent call last):
  |   File "/srv/shop/page.py", line 17, in <module>
  |     asyncio.run(page())
  |     ~~~~~~~~~~~^^^^^^^^
  |   File "/usr/lib/python3.13/asyncio/runners.py", line 196, in run
  |     return runner.run(main)
  |            ~~~~~~~~~~^^^^^^
  |   File "/usr/lib/python3.13/asyncio/runners.py", line 119, in run
  |     return self._loop.run_until_complete(task)
  |            ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^^^^^
  |   File "/usr/lib/python3.13/asyncio/base_events.py", line 726, in run_until_complete
  |     return future.result()
  |            ~~~~~~~~~~~~~^^
  |   File "/srv/shop/page.py", line 13, in page
  |     async with asyncio.TaskGroup() as tasks:
  |                ~~~~~~~~~~~~~~~~~^^
  |   File "/usr/lib/python3.13/asyncio/taskgroups.py", line 71, in __aexit__
  |     return await self._aexit(et, exc)
  |            ^^^^^^^^^^^^^^^^^^^^^^^^^^
  |   File "/usr/lib/python3.13/asyncio/taskgroups.py", line 173, in _aexit
  |     raise BaseExceptionGroup(
  |     ...<2 lines>...
  |     ) from None
  | ExceptionGroup: unhandled errors in a TaskGroup (2 sub-exceptions)
  +-+---------------- 1 ----------------
    | Traceback (most recent call last):
    |   File "/srv/shop/page.py", line 8, in load_cart
    |     return {}[uid]
    |            ~~^^^^^
    | KeyError: 7
    |
    | The above exception was the direct cause of the following exception:
    |
    | Traceback (most recent call last):
    |   File "/srv/shop/page.py", line 10, in load_cart
    |     raise RuntimeError("cart") from e
    | RuntimeError: cart
    +---------------- 2 ----------------
    | Traceback (most recent call last):
    |   File "/srv/shop/page.py", line 4, in load_user
    |     raise ValueError(uid)
    | ValueError: 7
    +------------------------------------
"#;
        assert_eq!(frames_of(trace).0, "python");
        let page = "/srv/shop/page.py";
        let lib = "/usr/lib/python3.13/asyncio";
        let taskgroups = format!("{lib}/taskgroups.py");
        let runners = format!("{lib}/runners.py");
        assert_eq!(
            located(trace),
            [
                row(0, "load_cart", page, 8),
                row(1, "load_cart", page, 10),
                row(2, "load_user", page, 4),
                row(3, "_aexit", &taskgroups, 173),
                row(3, "__aexit__", &taskgroups, 71),
                row(3, "page", page, 13),
                row(
                    3,
                    "run_until_complete",
                    &format!("{lib}/base_events.py"),
                    726
                ),
                row(3, "run", &runners, 119),
                row(3, "run", &runners, 196),
                row(3, "<module>", page, 17),
            ]
        );

        let db = Database::open_in_memory().unwrap();
        let load_cart = sym(
            "load_cart",
            "load_cart",
            SymbolKind::Function,
            "page.py",
            6,
            10,
        );
        seed(&db, "page.py", Language::Python, &[load_cart]);
        let first = &run_limit(&db, trace, Some(1)).frames[0];
        assert_eq!(first.status, TraceFrameStatus::Resolved);
        assert_eq!(first.symbol.as_ref().unwrap().name, "load_cart");
        assert_eq!(
            first.raw,
            "    |   File \"/srv/shop/page.py\", line 8, in load_cart"
        );
    }

    #[test]
    fn python_nested_exception_groups_follow_their_own_sub_exceptions() {
        // Python 3.13, source lines cut. `outer` holds five groups. Those named
        // `bare` were never raised, so they print no traceback of their own;
        // the third has a raised group as its cause, the fourth as its context.
        let trace = r#"  + Exception Group Traceback (most recent call last):
  |   File "/srv/shop/groups.py", line 20, in <module>
  | ExceptionGroup: outer (5 sub-exceptions)
  +-+---------------- 1 ----------------
    | Exception Group Traceback (most recent call last):
    |   File "/srv/shop/groups.py", line 9, in group
    | ExceptionGroup: raised (1 sub-exception)
    +-+---------------- 1 ----------------
      | Traceback (most recent call last):
      |   File "/srv/shop/groups.py", line 3, in error
      | ValueError: 1
      +------------------------------------
    +---------------- 2 ----------------
    | ExceptionGroup: bare (1 sub-exception)
    +-+---------------- 1 ----------------
      | Traceback (most recent call last):
      |   File "/srv/shop/groups.py", line 3, in error
      | ValueError: 2
      +------------------------------------
    +---------------- 3 ----------------
    | Exception Group Traceback (most recent call last):
    |   File "/srv/shop/groups.py", line 9, in group
    | ExceptionGroup: raised (1 sub-exception)
    +-+---------------- 1 ----------------
      | Traceback (most recent call last):
      |   File "/srv/shop/groups.py", line 3, in error
      | ValueError: 4
      +------------------------------------
    |
    | The above exception was the direct cause of the following exception:
    |
    | ExceptionGroup: bare (1 sub-exception)
    +-+---------------- 1 ----------------
      | Traceback (most recent call last):
      |   File "/srv/shop/groups.py", line 3, in error
      | ValueError: 3
      +------------------------------------
    +---------------- 4 ----------------
    | Exception Group Traceback (most recent call last):
    |   File "/srv/shop/groups.py", line 9, in group
    | ExceptionGroup: raised (1 sub-exception)
    +-+---------------- 1 ----------------
      | Traceback (most recent call last):
      |   File "/srv/shop/groups.py", line 3, in error
      | ValueError: 6
      +------------------------------------
    |
    | During handling of the above exception, another exception occurred:
    |
    | ExceptionGroup: bare (1 sub-exception)
    +-+---------------- 1 ----------------
      | Traceback (most recent call last):
      |   File "/srv/shop/groups.py", line 3, in error
      | ValueError: 5
      +------------------------------------
    +---------------- 5 ----------------
    | Exception Group Traceback (most recent call last):
    |   File "/srv/shop/groups.py", line 9, in group
    | ExceptionGroup: raised (1 sub-exception)
    +-+---------------- 1 ----------------
      | Traceback (most recent call last):
      |   File "/srv/shop/groups.py", line 3, in error
      | ValueError: 7
      +------------------------------------
"#;
        let at = |function, line| move |stack| row(stack, function, "/srv/shop/groups.py", line);
        let (error, group, outer) = (at("error", 3), at("group", 9), at("<module>", 20));
        assert_eq!(
            located(trace),
            [
                error(0),
                group(1),
                error(2),
                error(3),
                group(4),
                error(5),
                error(6),
                group(7),
                error(8),
                error(9),
                group(10),
                outer(11),
            ]
        );
    }

    #[test]
    fn python_exception_group_separates_first_unraised_syntax_error() {
        // Real stderr of Python 3.11 for:
        // python3 -c 'raise ExceptionGroup("g", [SyntaxError("x", ("a.py", 1, 1, "x")), SyntaxError("y", ("b.py", 2, 1, "y"))])'
        let trace = r#"  + Exception Group Traceback (most recent call last):
  |   File "<string>", line 1, in <module>
  | ExceptionGroup: g (2 sub-exceptions)
  +-+---------------- 1 ----------------
    |   File "a.py", line 1
    x
    ^
    | SyntaxError: x
    +---------------- 2 ----------------
    |   File "b.py", line 2
    y
    ^
    | SyntaxError: y
    +------------------------------------
"#;
        assert_eq!(frames_of(trace).0, "python");
        assert_eq!(
            located(trace),
            [
                row(0, "", "a.py", 1),
                row(1, "", "b.py", 2),
                row(2, "<module>", "<string>", 1),
            ]
        );
    }

    #[test]
    fn python_faulthandler_dump_puts_the_crashed_thread_first() {
        // Python 3.14, some library frames cut. Before 3.14 the headers have no
        // thread name and the dump has no C stack.
        let trace = r#"Fatal Python error: Segmentation fault

Thread 0x00007f250e9ff6c0 [poller] (most recent call first):
  File "/srv/shop/worker.py", line 8 in poll_queue
  File "/usr/lib/python3.14/threading.py", line 1024 in run

Current thread 0x00007f250f54f740 [python3.14] (most recent call first):
  File "/usr/lib/python3.14/ctypes/__init__.py", line 559 in string_at
  File "/srv/shop/worker.py", line 13 in read_native
  File "/srv/shop/worker.py", line ??? in load_page
  File "/srv/shop/worker.py", line 46 in <module>

Current thread's C stack trace (most recent call first):
  Binary file "/usr/bin/python3.14", at _Py_DumpStack+0x30 [0x4e0bc0]
  Binary file "/lib/x86_64-linux-gnu/libc.so.6", at +0x45330 [0x7f1bd9045330]
"#;
        let worker = "/srv/shop/worker.py";
        let stacks = |trace| {
            let (format, frames) = frames_of(trace);
            assert_eq!(format, "python");
            frames
                .into_iter()
                .map(|(stack, f)| (stack, f.function.unwrap(), f.file.unwrap(), f.line))
                .collect::<Vec<_>>()
        };
        let at = |stack, function: &str, file: &str, line| {
            (stack, function.to_string(), file.to_string(), line)
        };
        assert_eq!(
            stacks(trace),
            [
                at(
                    0,
                    "string_at",
                    "/usr/lib/python3.14/ctypes/__init__.py",
                    Some(559)
                ),
                at(0, "read_native", worker, Some(13)),
                at(0, "load_page", worker, None),
                at(0, "<module>", worker, Some(46)),
                at(1, "poll_queue", worker, Some(8)),
                at(1, "run", "/usr/lib/python3.14/threading.py", Some(1024)),
            ]
        );

        let db = Database::open_in_memory().unwrap();
        // A line above the definition, as after an edit: the name finds it.
        let moved = sym(
            "poll_queue",
            "poll_queue",
            SymbolKind::Function,
            "worker.py",
            20,
            22,
        );
        seed(&db, "worker.py", Language::Python, &[moved]);
        let frame = &run(&db, trace).frames[4];
        assert_eq!(frame.symbol.as_ref().unwrap().name, "poll_queue");
    }

    #[test]
    fn python_faulthandler_dumps_after_a_traceback_keep_printed_order() {
        // After a handled exception: two dumps of a process with one thread, a
        // `dump_traceback(all_threads=False)`, and a dump with a second thread.
        let trace = r#"Traceback (most recent call last):
  File "/srv/shop/both.py", line 4, in crash
    boom()
  File "/srv/shop/both.py", line 2, in boom
    raise KeyError(1)
KeyError: 1
Current thread 0x00007f0a5d756740 (most recent call first):
  File "/srv/shop/both.py", line 6 in crash
  File "/srv/shop/both.py", line 10 in <module>
Current thread 0x00007f0a5d756740 (most recent call first):
  File "/srv/shop/both.py", line 7 in crash
  File "/srv/shop/both.py", line 10 in <module>
Stack (most recent call first):
  File "/srv/shop/both.py", line 8 in crash
  File "/srv/shop/both.py", line 10 in <module>
Thread 0x00007f0a5d000000 (most recent call first):
  File "/srv/shop/both.py", line 12 in idle
Current thread 0x00007f0a5d756740 (most recent call first):
  File "/srv/shop/both.py", line 9 in crash
"#;
        let at = |stack, function, line| row(stack, function, "/srv/shop/both.py", line);
        assert_eq!(
            located(trace),
            [
                at(0, "boom", 2),
                at(0, "crash", 4),
                at(1, "crash", 6),
                at(1, "<module>", 10),
                at(2, "crash", 7),
                at(2, "<module>", 10),
                at(3, "crash", 8),
                at(3, "<module>", 10),
                at(4, "crash", 9),
                at(5, "idle", 12),
            ]
        );
    }

    #[test]
    fn python_stacks_from_logging_asyncio_and_gdb_are_split_off() {
        // `logging.exception(…, stack_info=True)`, two `Task.print_stack()`
        // calls, and gdb's `py-bt`, which prints the innermost frame first.
        let trace = r#"ERROR:root:bad
Traceback (most recent call last):
  File "/srv/shop/app.py", line 23, in read
    raise ValueError("x")
ValueError: x
Stack (most recent call last):
  File "/srv/shop/app.py", line 46, in <module>
    main()
  File "/srv/shop/app.py", line 25, in main
    logging.exception("bad", stack_info=True)
Traceback for <Task finished name='Task-3' coro=<fail() done, defined at /srv/shop/app.py:3> exception=ValueError(1)> (most recent call last):
  File "/srv/shop/app.py", line 3, in fail
    raise ValueError(1)
ValueError: 1
Stack for <Task pending name='Task-2' coro=<wait() running at /srv/shop/app.py:2> wait_for=<Future pending cb=[Task.task_wakeup()]>> (most recent call last):
  File "/srv/shop/app.py", line 2, in wait
    await asyncio.sleep(9)
Traceback (most recent call first):
  File "/srv/shop/app.py", line 31, in inner
    time.sleep(9)
  File "/srv/shop/app.py", line 35, in outer
    inner()
"#;
        let at = |stack, function, line| row(stack, function, "/srv/shop/app.py", line);
        assert_eq!(
            located(trace),
            [
                at(0, "read", 23),
                at(1, "main", 25),
                at(1, "<module>", 46),
                at(2, "fail", 3),
                at(3, "wait", 2),
                at(4, "inner", 31),
                at(4, "outer", 35),
            ]
        );
    }

    #[test]
    fn unknown_input_reports_unknown_format() {
        let db = fixture_db();
        let r = run(&db, "just some log line\n");
        assert_eq!(r.format, "unknown");
        assert_eq!(r.parsed, 0);
        assert_eq!(r.stacks, 0);
        assert!(r.frames.is_empty());
        assert!(r.note.is_some());
    }
}
