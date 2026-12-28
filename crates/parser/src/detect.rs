use std::path::Path;

use codesage_protocol::Language;

/// Maximum leading bytes inspected on an extensionless file when probing for a
/// Python shebang. Matches Linux's `BINPRM_BUF_SIZE` (256 bytes); a longer
/// first line is skipped so repositories with thousands of extensionless files
/// stay bounded to at most 256 bytes per candidate.
pub const SHEBANG_PREFIX_BYTES: usize = 256;

/// Path-based detection; `.h` and `.c` map to C. Discovery uses
/// [`detect_language_with_dialect`] for project-aware header routing.
pub fn detect_language(path: &Path) -> Option<Language> {
    detect_language_with_dialect(path, false)
}

/// With `header_is_cpp`, `.h` maps to C++; `.c` always maps to C.
pub fn detect_language_with_dialect(path: &Path, header_is_cpp: bool) -> Option<Language> {
    let ext = extension(path)?;
    match ext {
        "php" => Some(Language::Php),
        "py" | "pyi" => Some(Language::Python),
        "c" => Some(Language::C),
        "h" => Some(if header_is_cpp {
            Language::Cpp
        } else {
            Language::C
        }),
        // C++ error recovery tolerates CUDA qualifiers. CUDA alone must not
        // switch the project's C headers to C++.
        "cu" | "cuh" => Some(Language::Cpp),
        _ if is_unambiguous_cpp_extension(ext) => Some(Language::Cpp),
        "java" => Some(Language::Java),
        "rs" => Some(Language::Rust),
        "js" | "mjs" | "cjs" | "jsx" => Some(Language::JavaScript),
        "ts" | "tsx" | "mts" | "cts" => Some(Language::TypeScript),
        "go" => Some(Language::Go),
        "blood" => Some(Language::Blood),
        _ => None,
    }
}

/// True when `path` has a non-hidden file name with no extension.
pub fn is_extensionless(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
        return false;
    };
    !name.is_empty() && !name.starts_with('.') && extension(path).is_none()
}

/// Detect Python from a bounded leading byte slice (`<= SHEBANG_PREFIX_BYTES`).
/// Rejects binary prefixes (any NUL byte), non-UTF-8 first lines, and first
/// lines exceeding [`SHEBANG_PREFIX_BYTES`] without a newline.
pub fn detect_language_from_shebang(prefix: &[u8]) -> Option<Language> {
    is_python_shebang(prefix).then_some(Language::Python)
}

/// Extension-based detection with a bounded Python shebang fallback for
/// extensionless paths. Known extensions always take precedence.
pub fn detect_language_for_bytes(
    path: &Path,
    header_is_cpp: bool,
    bytes: &[u8],
) -> Option<Language> {
    if let Some(language) = detect_language_with_dialect(path, header_is_cpp) {
        return Some(language);
    }
    if !is_extensionless(path) {
        return None;
    }
    let limit = bytes.len().min(SHEBANG_PREFIX_BYTES);
    detect_language_from_shebang(&bytes[..limit])
}

fn is_python_shebang(prefix: &[u8]) -> bool {
    let Some(rest) = prefix.strip_prefix(b"#!") else {
        return false;
    };
    // Python source cannot hold NUL bytes; checking the whole bounded prefix
    // rejects binary archives or payloads prefixed with a shebang line.
    if prefix.contains(&0) {
        return false;
    }
    let line_bytes = match rest.iter().position(|&b| b == b'\n') {
        Some(end) => &rest[..end],
        None if prefix.len() >= SHEBANG_PREFIX_BYTES => return false,
        None => rest,
    };
    let line_bytes = line_bytes.strip_suffix(b"\r").unwrap_or(line_bytes);
    let Ok(line) = std::str::from_utf8(line_bytes) else {
        return false;
    };
    let line = line.trim_matches(|c| matches!(c, ' ' | '\t'));
    if line.is_empty() {
        return false;
    }
    let (interpreter, args) = split_first_whitespace(line);
    let base = interpreter.rsplit('/').next().unwrap_or(interpreter);
    if is_python_interpreter(base) {
        return true;
    }
    base == "env" && env_targets_python(args)
}

fn split_first_whitespace(line: &str) -> (&str, &str) {
    match line.find([' ', '\t']) {
        Some(idx) => (&line[..idx], &line[idx..]),
        None => (line, ""),
    }
}

fn is_python_interpreter(name: &str) -> bool {
    let Some(rest) = name.strip_prefix("python") else {
        return false;
    };
    if rest.is_empty() {
        return true;
    }
    if !matches!(rest.as_bytes().first(), Some(b'2' | b'3')) {
        return false;
    }
    match &rest[1..] {
        "" => true,
        tail => tail
            .strip_prefix('.')
            .is_some_and(|minor| !minor.is_empty() && minor.bytes().all(|b| b.is_ascii_digit())),
    }
}

fn is_env_assignment(token: &str) -> bool {
    let Some((name, _)) = token.split_once('=') else {
        return false;
    };
    !name.is_empty()
        && name
            .bytes()
            .enumerate()
            .all(|(i, b)| b == b'_' || b.is_ascii_alphabetic() || (i > 0 && b.is_ascii_digit()))
}

fn split_env_tokens(input: &str, split_string: bool) -> Option<Vec<String>> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    let mut in_token = false;
    let mut quote: Option<char> = None;
    let mut chars = input.chars().peekable();
    while let Some(ch) = chars.next() {
        // GNU env -S treats an unquoted # at the start of an argument as
        // a comment. A # in a quote, escape, or existing token is literal.
        if split_string && quote.is_none() && !in_token && ch == '#' {
            break;
        }
        if split_string && ch == '\\' {
            match chars.peek().copied() {
                Some('_') if quote.is_none() => {
                    chars.next();
                    if in_token {
                        tokens.push(std::mem::take(&mut current));
                        in_token = false;
                    }
                    continue;
                }
                Some('_') if quote == Some('"') => {
                    chars.next();
                    current.push(' ');
                    in_token = true;
                    continue;
                }
                Some(next @ ('\\' | '\'')) => {
                    chars.next();
                    current.push(next);
                    in_token = true;
                    continue;
                }
                Some(next @ ('"' | '#')) if quote != Some('\'') => {
                    chars.next();
                    current.push(next);
                    in_token = true;
                    continue;
                }
                _ => {}
            }
        }
        match quote {
            Some(q) if ch == q => quote = None,
            Some(_) => current.push(ch),
            None if matches!(ch, '\'' | '"') => {
                quote = Some(ch);
                in_token = true;
            }
            None if matches!(ch, ' ' | '\t') => {
                if in_token {
                    tokens.push(std::mem::take(&mut current));
                    in_token = false;
                }
            }
            None => {
                current.push(ch);
                in_token = true;
            }
        }
    }
    if quote.is_some() {
        return None;
    }
    if in_token {
        tokens.push(current);
    }
    Some(tokens)
}

/// Recognize `env` shebang forms: optional `-S`, optional `--`, zero or more
/// `NAME=VALUE` assignments, then a Python interpreter name or path.
fn env_targets_python(args: &str) -> bool {
    let (option, _) = split_first_whitespace(args.trim_start_matches([' ', '\t']));
    let Some(tokens) = split_env_tokens(args, option == "-S") else {
        return false;
    };
    let mut rest = tokens.as_slice();
    if rest.first().is_some_and(|t| t == "-S") {
        rest = &rest[1..];
    }
    if rest.first().is_some_and(|t| t == "--") {
        rest = &rest[1..];
    }
    while rest.first().is_some_and(|t| is_env_assignment(t)) {
        rest = &rest[1..];
    }
    let Some(first) = rest.first() else {
        return false;
    };
    let cmd = first.rsplit('/').next().unwrap_or(first);
    is_python_interpreter(cmd)
}

/// [`Path::extension`] as text. Candidate filters ask for the language of
/// every same-named definition, so the usual `dir/name.ext` is read from the
/// end of the string instead of through path components.
fn extension(path: &Path) -> Option<&str> {
    if let Some((stem, ext)) = path.to_str().and_then(|text| text.rsplit_once('.'))
        && !ext.is_empty()
        && !ext.contains(['/', '\\'])
        && !stem.is_empty()
        && !stem.ends_with(['/', '\\'])
    {
        return Some(ext);
    }
    path.extension()?.to_str()
}

/// Header extensions indexed as C or C++. Internal linkage in these files
/// can be visible in a different file through a textual include.
pub fn is_c_header_extension(ext: &str) -> bool {
    matches!(
        ext,
        "h" | "hh" | "hpp" | "hxx" | "h++" | "cuh" | "tpp" | "ipp"
    )
}

/// Extensions that provide local C++ header-routing evidence.
pub fn is_unambiguous_cpp_extension(ext: &str) -> bool {
    matches!(
        ext,
        "cpp"
            | "cc"
            | "cxx"
            | "c++"
            | "cppm"
            | "ixx"
            | "hpp"
            | "hh"
            | "hxx"
            | "h++"
            | "tpp"
            | "ipp"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every extension the router sends to C or C++, so a routing change that
    /// adds or drops a header shape must revisit the header table.
    const C_FAMILY_EXTENSIONS: &[&str] = &[
        "c", "h", "cu", "cuh", "cpp", "cc", "cxx", "c++", "cppm", "ixx", "hpp", "hh", "hxx", "h++",
        "tpp", "ipp",
    ];
    const HEADER_EXTENSIONS: &[&str] = &["h", "cuh", "hpp", "hh", "hxx", "h++", "tpp", "ipp"];

    #[test]
    fn header_table_matches_c_family_routing() {
        for ext in C_FAMILY_EXTENSIONS {
            let lang = detect_language_with_dialect(Path::new(&format!("x.{ext}")), false);
            assert!(
                matches!(lang, Some(Language::C | Language::Cpp)),
                "{ext} routes to {lang:?}"
            );
            assert_eq!(
                is_c_header_extension(ext),
                HEADER_EXTENSIONS.contains(ext),
                "{ext}"
            );
        }
        for ext in ["inl", "tcc", "rs", "py", "hs"] {
            assert!(!is_c_header_extension(ext), "{ext}");
            assert!(!matches!(
                detect_language_with_dialect(Path::new(&format!("x.{ext}")), false),
                Some(Language::C | Language::Cpp)
            ));
        }
    }

    #[test]
    fn extension_equals_the_path_component_rule() {
        for path in [
            "app/a.php",
            "a.php",
            ".php",
            "app/.php",
            "app/a",
            "app.d/a",
            "app.d/a.b.rs",
            "a..rs",
            "..rs",
            "..",
            "app/..",
            "app/a.",
            "a.php/",
            "app/a.php/.",
            "a\\b.php",
            "a.x\\b",
            "",
            "/",
            ".",
            "é.c",
        ] {
            let path = Path::new(path);
            assert_eq!(
                extension(path),
                path.extension().and_then(|ext| ext.to_str()),
                "{}",
                path.display()
            );
        }
    }

    #[test]
    fn php_extension() {
        assert_eq!(detect_language(Path::new("foo.php")), Some(Language::Php));
    }

    #[test]
    fn python_extensions() {
        assert_eq!(detect_language(Path::new("bar.py")), Some(Language::Python));
        assert_eq!(
            detect_language(Path::new("types.pyi")),
            Some(Language::Python)
        );
    }

    #[test]
    fn c_extensions_default_to_c() {
        assert_eq!(detect_language(Path::new("main.c")), Some(Language::C));
        assert_eq!(detect_language(Path::new("header.h")), Some(Language::C));
    }

    #[test]
    fn h_routes_to_cpp_when_dialect_is_cpp() {
        assert_eq!(
            detect_language_with_dialect(Path::new("header.h"), true),
            Some(Language::Cpp)
        );
        assert_eq!(
            detect_language_with_dialect(Path::new("main.c"), true),
            Some(Language::C)
        );
    }

    #[test]
    fn cpp_source_extensions() {
        for ext in [
            "main.cpp",
            "main.cc",
            "main.cxx",
            "main.c++",
            "module.cppm",
            "module.ixx",
        ] {
            assert_eq!(
                detect_language(Path::new(ext)),
                Some(Language::Cpp),
                "{ext} should be C++"
            );
        }
    }

    #[test]
    fn cpp_header_extensions() {
        for ext in ["h.hpp", "h.hh", "h.hxx", "h.h++", "tpl.tpp", "tpl.ipp"] {
            assert_eq!(
                detect_language(Path::new(ext)),
                Some(Language::Cpp),
                "{ext} should be C++"
            );
        }
    }

    #[test]
    fn cuda_extensions_are_cpp() {
        assert_eq!(detect_language(Path::new("kernel.cu")), Some(Language::Cpp));
        assert_eq!(
            detect_language(Path::new("kernel.cuh")),
            Some(Language::Cpp)
        );
    }

    #[test]
    fn cuda_extension_does_not_route_c_headers_to_cpp() {
        assert!(!is_unambiguous_cpp_extension("cu"));
        assert!(!is_unambiguous_cpp_extension("cuh"));
    }

    #[test]
    fn rust_extension() {
        assert_eq!(detect_language(Path::new("lib.rs")), Some(Language::Rust));
        assert_eq!(detect_language(Path::new("main.rs")), Some(Language::Rust));
    }

    #[test]
    fn java_extension() {
        assert_eq!(
            detect_language(Path::new("Example.java")),
            Some(Language::Java)
        );
    }

    #[test]
    fn javascript_extensions() {
        assert_eq!(
            detect_language(Path::new("app.js")),
            Some(Language::JavaScript)
        );
        assert_eq!(
            detect_language(Path::new("index.mjs")),
            Some(Language::JavaScript)
        );
        assert_eq!(
            detect_language(Path::new("lib.cjs")),
            Some(Language::JavaScript)
        );
        assert_eq!(
            detect_language(Path::new("App.jsx")),
            Some(Language::JavaScript)
        );
    }

    #[test]
    fn typescript_extensions() {
        assert_eq!(
            detect_language(Path::new("app.ts")),
            Some(Language::TypeScript)
        );
        assert_eq!(
            detect_language(Path::new("App.tsx")),
            Some(Language::TypeScript)
        );
        assert_eq!(
            detect_language(Path::new("mod.mts")),
            Some(Language::TypeScript)
        );
        assert_eq!(
            detect_language(Path::new("mod.cts")),
            Some(Language::TypeScript)
        );
    }

    #[test]
    fn go_extension() {
        assert_eq!(detect_language(Path::new("main.go")), Some(Language::Go));
        assert_eq!(
            detect_language(Path::new("handler_test.go")),
            Some(Language::Go)
        );
    }

    #[test]
    fn unrecognized_extensions() {
        assert_eq!(detect_language(Path::new("readme.txt")), None);
        assert_eq!(detect_language(Path::new("Makefile")), None);
    }

    #[test]
    fn unambiguous_cpp_extension_classifier() {
        assert!(is_unambiguous_cpp_extension("cpp"));
        assert!(is_unambiguous_cpp_extension("hpp"));
        assert!(is_unambiguous_cpp_extension("h++"));
        assert!(!is_unambiguous_cpp_extension("h"));
        assert!(!is_unambiguous_cpp_extension("c"));
        assert!(!is_unambiguous_cpp_extension("rs"));
    }

    #[test]
    fn is_extensionless_rejects_extensions_and_dotfiles() {
        for path in [
            "bench/codesage-bench-runner",
            "Makefile",
            "app.d/runner",
            "bin/tool-v2",
        ] {
            assert!(is_extensionless(Path::new(path)), "{path}");
        }
        for path in [
            "script.py",
            "notes.txt",
            "deploy.sh",
            "app/a.",
            ".bashrc",
            "dir/.env",
            "",
            "/",
            ".",
            "..",
        ] {
            assert!(!is_extensionless(Path::new(path)), "{path}");
        }
    }

    #[test]
    fn env_split_string_keeps_quoted_and_escaped_literals() {
        let input = r#"-S A="one\_two" B='one\_two' C=\# D='a\'b' E="a\"b" F=a\\_b G=a#b H="\#literal" I='a\#b' J='a\"b' python3\_-u # don't buffer"#;
        assert_eq!(
            split_env_tokens(input, true).unwrap(),
            [
                "-S",
                "A=one two",
                r"B=one\_two",
                "C=#",
                "D=a'b",
                r#"E=a"b"#,
                r"F=a\_b",
                "G=a#b",
                "H=#literal",
                r"I=a\#b",
                r#"J=a\"b"#,
                "python3",
                "-u",
            ]
        );
        // The legacy parser (without a literal -S) retains its prior behavior.
        assert_eq!(
            split_env_tokens(r"FOO=1\_node python3", false).unwrap(),
            [r"FOO=1\_node", "python3"]
        );
    }

    #[test]
    fn python_shebang_accepts_direct_and_env_forms_and_rejects_controls() {
        for valid in [
            b"#!/usr/bin/python\n".as_slice(),
            b"#!/usr/bin/python2\n",
            b"#!/usr/bin/python2.7\n",
            b"#!/usr/bin/python3\n",
            b"#!/usr/local/bin/python3.12 -u\n",
            b"#! /usr/bin/python3\r\n",
            b"#!/usr/bin/env python",
            b"#!/usr/bin/env python3\n",
            b"#!/usr/bin/env python3.12\n",
            b"#!/usr/bin/env -S python3 -u\n",
            b"#!/usr/bin/env -S FOO=1 BAR=\"a b\" python3.12 -B\n",
            b"#!/usr/bin/env -S -- python3\n",
            b"#!/usr/bin/env -S python3 -u # don't buffer\n",
            br"#!/usr/bin/env -S python3\_-u",
            br"#!/usr/bin/env -S FOO=1\_python3 -u",
            br#"#!/usr/bin/env -S FOO="a\"b" python3"#,
            br"#!/usr/bin/env -S FOO='a\'b' python3",
            br#"#!/usr/bin/env -S FOO="one\_two" python3"#,
            br"#!/usr/bin/env -S FOO=\# python3",
            br#"#!/usr/bin/env -S FOO='#not comment' python3"#,
            b"#!/usr/bin/env -S FOO=a#b python3\n",
            b"#!/usr/bin/env FOO=1 python3\n",
            br"#!/usr/bin/env FOO=1\_node python3",
            b"#!/usr/bin/env /opt/venv/bin/python3.13\n",
        ] {
            assert_eq!(
                detect_language_from_shebang(valid),
                Some(Language::Python),
                "{}",
                String::from_utf8_lossy(valid)
            );
        }

        let mut overlong = b"#!/usr/bin/env -S ".to_vec();
        overlong.extend_from_slice(&[b'X'; SHEBANG_PREFIX_BYTES]);
        overlong.truncate(SHEBANG_PREFIX_BYTES);

        for invalid in [
            b"".as_slice(),
            b"#!\n",
            b"#!/usr/bin/env\n",
            b"#!/usr/bin/env -S\n",
            b"#!/usr/bin/env -S FOO=python3\n",
            b"#!/usr/bin/env -S # python3\n",
            b"#!/usr/bin/env -S FOO=1 # python3\n",
            br"#!/usr/bin/env -S FOO=1\_node python3",
            br#"#!/usr/bin/env -S "python3\_-u""#,
            br"#!/usr/bin/env -S 'python3\_-u'",
            br"#!/usr/bin/env -S \# python3",
            br"#!/usr/bin/env -S python3\#not-command",
            b"#!/usr/bin/env -S \"\" python3\n",
            b"#!/usr/bin/env -u python3\n",
            b"#!/usr/bin/env -u PYTHONPATH python3\n",
            b"#!/usr/bin/env --unknown python3\n",
            b"#!/usr/bin/env -x python3\n",
            b"#!/usr/bin/env bash\n",
            b"#!/usr/bin/env bash python3\n",
            b"#!/usr/bin/env node\n",
            b"#!/usr/bin/env uv run python3\n",
            b"#!/usr/bin/env python3-config\n",
            b"#!/usr/bin/python4\n",
            b"#!/usr/bin/python3.\n",
            b"def plain(): pass\n",
            b"\xef\xbb\xbf#!/usr/bin/env python3\n",
            b"\x7fELF\x00\x01",
            b"#!/usr/bin/env python3\n\x00binary",
            b"#!/usr/bin/env \xff python3\n",
            overlong.as_slice(),
        ] {
            assert_eq!(detect_language_from_shebang(invalid), None, "{:?}", invalid);
        }

        // Known extensions are never overridden by a Python shebang.
        assert_eq!(
            detect_language_for_bytes(Path::new("notes.txt"), false, b"#!/usr/bin/env python3\n"),
            None
        );
        assert_eq!(
            detect_language_for_bytes(Path::new("main.rs"), false, b"#!/usr/bin/env python3\n"),
            Some(Language::Rust)
        );
        assert_eq!(
            detect_language_for_bytes(Path::new("bin/runner"), false, b"#!/usr/bin/env python3\n"),
            Some(Language::Python)
        );
    }
}
