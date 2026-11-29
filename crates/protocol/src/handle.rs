//! Legible entity handles carried on every emitted row.
//!
//! ```text
//! sym:<path>#<qualified>            a symbol, line-independent
//! sym:<path>#<qualified>@<line>     one of several definitions sharing a
//!                                   qualified name inside one file
//! file:<path>
//! dir:<path>
//! chunk:<path>:<start>-<end>
//! feat_<hex16>                      feature ids keep their derivation
//! ```
//!
//! Escaping rule: inside the `path` and `qualified` components, `%`, `#`,
//! and `@` are written as `%25`, `%23`, and `%40`. Nothing else is escaped:
//! `#` is then the only delimiter a `sym:` handle needs, `@` can only be the
//! overload separator, and `chunk:` takes its range from the last `:`, so a
//! `:` inside a path never needs escaping. Decoding leaves any other `%`
//! sequence untouched.
//!
//! Paths are repository-relative: an absolute path, a `..` segment, or a
//! backslash makes a handle unparseable.

use std::collections::HashMap;
use std::fmt;
use std::path::{Component, Path};

use crate::Symbol;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Handle {
    Symbol {
        path: String,
        qualified: String,
        /// `line_start`, present only when several definitions in `path`
        /// share `qualified`.
        line: Option<u32>,
    },
    File {
        path: String,
    },
    Dir {
        path: String,
    },
    Chunk {
        path: String,
        start: u32,
        end: u32,
    },
    Feature {
        id: String,
    },
}

const FEATURE_PREFIX: &str = "feat_";
const FEATURE_HEX_LEN: usize = 16;

fn escape(component: &str) -> String {
    let mut out = String::with_capacity(component.len());
    for c in component.chars() {
        match c {
            '%' => out.push_str("%25"),
            '#' => out.push_str("%23"),
            '@' => out.push_str("%40"),
            other => out.push(other),
        }
    }
    out
}

fn unescape(component: &str) -> String {
    let mut out = String::with_capacity(component.len());
    let mut rest = component;
    while let Some(pos) = rest.find('%') {
        out.push_str(&rest[..pos]);
        let after = &rest[pos..];
        let decoded = match after.get(..3) {
            Some("%25") => Some('%'),
            Some("%23") => Some('#'),
            Some("%40") => Some('@'),
            _ => None,
        };
        match decoded {
            Some(c) => {
                out.push(c);
                rest = &after[3..];
            }
            None => {
                out.push('%');
                rest = &after[1..];
            }
        }
    }
    out.push_str(rest);
    out
}

/// A repository-relative path that cannot escape the repository.
fn valid_path(path: &str) -> bool {
    !path.is_empty()
        && !path.starts_with('/')
        && !path.contains('\\')
        && !path.chars().any(char::is_control)
        && !path.split('/').any(|segment| segment == "..")
}

fn parse_line(digits: &str) -> Option<u32> {
    (!digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()))
        .then(|| digits.parse().ok())
        .flatten()
}

impl Handle {
    /// True when `path` is a valid repository-relative handle path (non-empty,
    /// not absolute, no backslashes, no control characters, no `..` segments).
    pub fn is_valid_path(path: &str) -> bool {
        valid_path(path)
    }

    /// Normalize a repository-relative filesystem path losslessly into a POSIX
    /// handle path.
    ///
    /// Rejects non-UTF-8 components, absolute or drive-prefixed paths, `..`
    /// segments, empty paths, control characters, and literal `\` or `/` inside
    /// a single path component (so a Unix filename containing `\` is rejected
    /// rather than aliased to a nested path). On Windows, platform `\`
    /// separators are split into `Component::Normal` entries by `Path::components`
    /// and joined with `/`.
    pub fn normalize_relative_path(rel: &Path) -> Option<String> {
        let mut parts = Vec::new();
        for component in rel.components() {
            match component {
                Component::Normal(os) => {
                    let seg = os.to_str()?;
                    if seg.is_empty()
                        || seg == "."
                        || seg == ".."
                        || seg.contains('/')
                        || seg.contains('\\')
                        || seg.chars().any(char::is_control)
                    {
                        return None;
                    }
                    parts.push(seg);
                }
                Component::CurDir => {}
                Component::Prefix(_) | Component::RootDir | Component::ParentDir => return None,
            }
        }
        if parts.is_empty() {
            return None;
        }
        let joined = parts.join("/");
        valid_path(&joined).then_some(joined)
    }

    /// Strip `root` from `path` and validate/normalize the remainder with
    /// [`Handle::normalize_relative_path`]. Returns `None` when `path` is
    /// outside `root`, equals `root`, or cannot form a lossless handle path.
    pub fn relative_path(root: &Path, path: &Path) -> Option<String> {
        let rel = path.strip_prefix(root).ok()?;
        Self::normalize_relative_path(rel)
    }

    pub fn symbol(
        path: impl Into<String>,
        qualified: impl Into<String>,
        line: Option<u32>,
    ) -> Self {
        Handle::Symbol {
            path: path.into(),
            qualified: qualified.into(),
            line,
        }
    }

    /// Validated counterpart to [`Handle::symbol`]: `None` when `path` fails
    /// [`Handle::is_valid_path`] or `qualified` is empty, so emitted handles
    /// always round-trip through [`Handle::parse`].
    pub fn try_symbol(
        path: impl Into<String>,
        qualified: impl Into<String>,
        line: Option<u32>,
    ) -> Option<Self> {
        let path = path.into();
        let qualified = qualified.into();
        (valid_path(&path) && !qualified.is_empty()).then_some(Handle::Symbol {
            path,
            qualified,
            line,
        })
    }

    /// `None` when `path` is not a repository-relative path (absolute, `..`
    /// segment, backslash, control character, empty), so a caller-echoed
    /// path never becomes a handle that `parse` would reject.
    pub fn file(path: impl Into<String>) -> Option<Self> {
        let path = path.into();
        valid_path(&path).then_some(Handle::File { path })
    }

    /// Same validation as [`Handle::file`].
    pub fn dir(path: impl Into<String>) -> Option<Self> {
        let path = path.into();
        valid_path(&path).then_some(Handle::Dir { path })
    }

    pub fn chunk(path: impl Into<String>, start: u32, end: u32) -> Self {
        Handle::Chunk {
            path: path.into(),
            start,
            end,
        }
    }

    /// Validated counterpart to [`Handle::chunk`]: `None` when `path` fails
    /// [`Handle::is_valid_path`] or `start > end`, so emitted handles always
    /// round-trip through [`Handle::parse`].
    pub fn try_chunk(path: impl Into<String>, start: u32, end: u32) -> Option<Self> {
        let path = path.into();
        (valid_path(&path) && start <= end).then_some(Handle::Chunk { path, start, end })
    }

    /// The repository-relative path a handle names; `None` for a feature.
    pub fn path(&self) -> Option<&str> {
        match self {
            Handle::Symbol { path, .. }
            | Handle::File { path }
            | Handle::Dir { path }
            | Handle::Chunk { path, .. } => Some(path),
            Handle::Feature { .. } => None,
        }
    }

    /// Parse a handle; `None` for anything that is not one, including a
    /// handle whose path is absolute or carries a `..` segment.
    pub fn parse(input: &str) -> Option<Handle> {
        if let Some(hex) = input.strip_prefix(FEATURE_PREFIX) {
            let well_formed = hex.len() == FEATURE_HEX_LEN
                && hex
                    .bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b));
            return well_formed.then(|| Handle::Feature {
                id: input.to_string(),
            });
        }
        if let Some(rest) = input.strip_prefix("sym:") {
            let (path, tail) = rest.split_once('#')?;
            let (qualified, line) = match tail.rsplit_once('@') {
                Some((qualified, digits)) => (qualified, Some(parse_line(digits)?)),
                None => (tail, None),
            };
            // Raw `#` and `@` are escaped inside components, so any extra one
            // in the qualified portion makes the handle malformed.
            if qualified.contains('@') || qualified.contains('#') {
                return None;
            }
            let path = unescape(path);
            let qualified = unescape(qualified);
            return (valid_path(&path) && !qualified.is_empty()).then_some(Handle::Symbol {
                path,
                qualified,
                line,
            });
        }
        if let Some(rest) = input.strip_prefix("file:") {
            let path = unescape(rest);
            return valid_path(&path).then_some(Handle::File { path });
        }
        if let Some(rest) = input.strip_prefix("dir:") {
            let trimmed = rest.strip_suffix('/').unwrap_or(rest);
            let path = unescape(trimmed);
            return valid_path(&path).then_some(Handle::Dir { path });
        }
        if let Some(rest) = input.strip_prefix("chunk:") {
            let (path, range) = rest.rsplit_once(':')?;
            let (start, end) = range.split_once('-')?;
            let start = parse_line(start)?;
            let end = parse_line(end)?;
            let path = unescape(path);
            return (valid_path(&path) && start <= end).then_some(Handle::Chunk {
                path,
                start,
                end,
            });
        }
        None
    }
}

impl fmt::Display for Handle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Handle::Symbol {
                path,
                qualified,
                line,
            } => {
                write!(f, "sym:{}#{}", escape(path), escape(qualified))?;
                if let Some(line) = line {
                    write!(f, "@{line}")?;
                }
                Ok(())
            }
            Handle::File { path } => write!(f, "file:{}", escape(path)),
            Handle::Dir { path } => write!(f, "dir:{}", escape(path)),
            Handle::Chunk { path, start, end } => {
                write!(f, "chunk:{}:{start}-{end}", escape(path))
            }
            Handle::Feature { id } => f.write_str(id),
        }
    }
}

/// Serde helper: omit wire handle strings that are empty or fail [`Handle::parse`].
pub(crate) fn is_unparseable_handle_str(handle: &str) -> bool {
    Handle::parse(handle).is_none()
}

/// Serde helper: omit optional wire handles that are `None` or fail [`Handle::parse`].
pub(crate) fn is_unparseable_handle_opt(handle: &Option<String>) -> bool {
    handle.as_deref().is_none_or(|h| Handle::parse(h).is_none())
}

/// Flag every definition that shares its `(file_path, qualified_name)` with
/// another one in `symbols`, so its handle carries `@line_start`, and flag
/// definitions that also share `line_start` as `same_line_overload` so
/// [`Symbol::try_handle`] and JSON serialization omit the ambiguous `@line_start`
/// handle. Exact only when `symbols` holds every definition of each name it
/// contains for each file it contains, which is what the storage read paths
/// return.
pub fn mark_overloads(symbols: &mut [Symbol]) {
    let mut counts: HashMap<(&str, &str), usize> = HashMap::with_capacity(symbols.len());
    let mut line_counts: HashMap<(&str, &str, u32), usize> = HashMap::with_capacity(symbols.len());
    for s in symbols.iter() {
        let qualified = if s.qualified_name.is_empty() {
            s.name.as_str()
        } else {
            s.qualified_name.as_str()
        };
        *counts.entry((s.file_path.as_str(), qualified)).or_insert(0) += 1;
        *line_counts
            .entry((s.file_path.as_str(), qualified, s.line_start))
            .or_insert(0) += 1;
    }
    let flags: Vec<(bool, bool)> = symbols
        .iter()
        .map(|s| {
            let qualified = if s.qualified_name.is_empty() {
                s.name.as_str()
            } else {
                s.qualified_name.as_str()
            };
            (
                counts[&(s.file_path.as_str(), qualified)] > 1,
                line_counts[&(s.file_path.as_str(), qualified, s.line_start)] > 1,
            )
        })
        .collect();
    for (s, (overloaded, same_line_overload)) in symbols.iter_mut().zip(flags) {
        s.overloaded = overloaded;
        s.same_line_overload = same_line_overload;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SymbolKind;

    fn round_trip(handle: Handle) {
        let text = handle.to_string();
        assert_eq!(Handle::parse(&text), Some(handle), "{text}");
    }

    fn round_trip_opt(handle: Option<Handle>) {
        round_trip(handle.expect("a valid repository-relative path"));
    }

    #[test]
    fn file_and_dir_constructors_reject_paths_parse_would_reject() {
        for hostile in ["../../../etc/passwd", "/etc/passwd", "src\\x.rs"] {
            assert_eq!(Handle::file(hostile), None, "{hostile}");
            assert_eq!(Handle::dir(hostile), None, "{hostile}");
        }
        assert_eq!(
            Handle::dir(""),
            None,
            "the repository root has no dir handle"
        );
        assert_eq!(
            Handle::file("src/lib.rs").map(|h| h.to_string()),
            Some("file:src/lib.rs".to_string())
        );
    }

    #[test]
    fn symbol_handles_round_trip() {
        round_trip(Handle::symbol(
            "crates/graph/src/search.rs",
            "search_page",
            None,
        ));
        round_trip(Handle::symbol("src/Db.php", "App\\Db::open", None));
        round_trip(Handle::symbol("src/db.rs", "Database::open", Some(120)));
        round_trip(Handle::symbol("pkg/mod.py", "Class.method", None));
        assert_eq!(
            Handle::symbol("src/db.rs", "Database::open", Some(120)).to_string(),
            "sym:src/db.rs#Database::open@120"
        );
    }

    #[test]
    fn file_dir_chunk_feature_round_trip() {
        round_trip_opt(Handle::file("src/lib.rs"));
        round_trip_opt(Handle::dir("crates/graph/src"));
        round_trip(Handle::chunk("src/lib.rs", 10, 42));
        round_trip(Handle::Feature {
            id: "feat_0123456789abcdef".to_string(),
        });
        assert_eq!(
            Handle::chunk("src/lib.rs", 10, 42).to_string(),
            "chunk:src/lib.rs:10-42"
        );
        assert_eq!(
            Handle::parse("dir:crates/graph/"),
            (Handle::dir("crates/graph"))
        );
    }

    #[test]
    fn reserved_characters_in_components_are_escaped() {
        let awkward = Handle::symbol("odd/a#b@c:d%e.rs", "Ns::f#g@h%", Some(7));
        let text = awkward.to_string();
        assert_eq!(text, "sym:odd/a%23b%40c:d%25e.rs#Ns::f%23g%40h%25@7");
        assert_eq!(Handle::parse(&text), Some(awkward));

        round_trip_opt(Handle::file("with:colon/and#hash@at.rs"));
        round_trip(Handle::chunk("with:colon/and#hash.rs", 1, 3));
        round_trip_opt(Handle::dir("weird%dir/x@y"));
        assert_eq!(
            Handle::parse("chunk:with:colon/a.rs:1-3"),
            Some(Handle::chunk("with:colon/a.rs", 1, 3))
        );
    }

    #[test]
    fn unknown_percent_sequences_stay_literal() {
        assert_eq!(
            Handle::parse("file:src/100%done.rs"),
            (Handle::file("src/100%done.rs"))
        );
        assert_eq!(Handle::parse("file:a%"), (Handle::file("a%")));
    }

    #[test]
    fn path_escapes_are_rejected() {
        for bad in [
            "file:/etc/passwd",
            "file:../secret",
            "file:src/../../x.rs",
            "sym:/abs.rs#f",
            "sym:a/..#f",
            "dir:..",
            "dir:/",
            "chunk:../a.rs:1-2",
            "file:src\\x.rs",
            "file:",
            "sym:#f",
            "file:a\nb",
        ] {
            assert_eq!(Handle::parse(bad), None, "{bad}");
        }
        assert_eq!(
            Handle::parse("file:src/..hidden/x..rs"),
            (Handle::file("src/..hidden/x..rs")),
            "`..` is rejected only as a whole segment"
        );
    }

    #[test]
    fn malformed_handles_are_rejected() {
        for bad in [
            "sym:a.rs",
            "sym:a.rs#",
            "sym:a.rs#f@",
            "sym:a.rs#f@x",
            "sym:a.rs#f@1@2",
            "chunk:a.rs",
            "chunk:a.rs:1",
            "chunk:a.rs:x-2",
            "chunk:a.rs:5-2",
            "feat_",
            "feat_0123",
            "feat_0123456789ABCDEF",
            "feat_0123456789abcdefg",
            "symbol:a.rs#f",
            "",
            "a.rs",
        ] {
            assert_eq!(Handle::parse(bad), None, "{bad}");
        }
    }

    fn symbol(file_path: &str, qualified: &str, line_start: u32) -> Symbol {
        Symbol {
            visibility: None,
            name: qualified.rsplit("::").next().unwrap().to_string(),
            qualified_name: qualified.to_string(),
            kind: SymbolKind::Function,
            file_path: file_path.to_string(),
            line_start,
            line_end: line_start + 1,
            col_start: 0,
            col_end: 0,
            rationale: Vec::new(),
            is_test: false,
            signature: None,
            overloaded: false,
            same_line_overload: false,
        }
    }

    #[test]
    fn overloads_get_line_handles_only_within_one_file_and_name() {
        let mut symbols = vec![
            symbol("a.cpp", "Foo::run", 10),
            symbol("a.cpp", "Foo::run", 30),
            symbol("a.cpp", "Foo::stop", 50),
            symbol("b.cpp", "Foo::run", 10),
        ];
        mark_overloads(&mut symbols);
        assert_eq!(
            symbols
                .iter()
                .map(|s| s.handle().to_string())
                .collect::<Vec<_>>(),
            [
                "sym:a.cpp#Foo::run@10",
                "sym:a.cpp#Foo::run@30",
                "sym:a.cpp#Foo::stop",
                "sym:b.cpp#Foo::run",
            ]
        );
        assert!(symbols.iter().all(|s| !s.same_line_overload));

        // Two definitions sharing `(file_path, qualified_name, line_start)` get
        // `same_line_overload = true` so `try_handle()` and JSON serialization
        // omit the non-disambiguating `@line_start` handle.
        let mut same_line = vec![
            symbol("a.rs", "solo", 1),
            symbol("a.rs", "solo", 1),
            symbol("a.rs", "solo", 9),
        ];
        mark_overloads(&mut same_line);
        assert!(same_line[0].overloaded && same_line[0].same_line_overload);
        assert!(same_line[1].overloaded && same_line[1].same_line_overload);
        assert!(same_line[2].overloaded && !same_line[2].same_line_overload);
        assert_eq!(same_line[0].try_handle(), None);
        assert_eq!(same_line[1].try_handle(), None);
        assert_eq!(
            same_line[2].try_handle().map(|h| h.to_string()),
            Some("sym:a.rs#solo@9".to_string())
        );
        let serialized_colliding = serde_json::to_value(&same_line[0]).unwrap();
        assert!(
            serialized_colliding.get("handle").is_none(),
            "{serialized_colliding}"
        );
        let serialized_unique = serde_json::to_value(&same_line[2]).unwrap();
        assert_eq!(serialized_unique["handle"], "sym:a.rs#solo@9");
    }

    #[test]
    fn symbol_handle_falls_back_to_name_without_qualified_name() {
        let mut s = symbol("a.rs", "run", 1);
        s.qualified_name.clear();
        assert_eq!(s.handle().to_string(), "sym:a.rs#run");
    }

    #[test]
    fn try_symbol_and_try_chunk_reject_unparseable_inputs() {
        assert!(Handle::is_valid_path("src/lib.rs"));
        for bad_path in [
            "",
            "/etc/passwd",
            "../secret.rs",
            "src/../a.rs",
            "src\\a.rs",
            "src/a\\b.rs",
            "src/a\nb.rs",
            "src/a\x00b.rs",
        ] {
            assert!(!Handle::is_valid_path(bad_path), "{bad_path:?}");
            assert_eq!(
                Handle::try_symbol(bad_path, "foo", None),
                None,
                "try_symbol must reject {bad_path:?}"
            );
            assert_eq!(
                Handle::try_chunk(bad_path, 1, 2),
                None,
                "try_chunk must reject {bad_path:?}"
            );
        }
        assert_eq!(Handle::try_symbol("src/lib.rs", "", None), None);
        assert_eq!(Handle::try_symbol("src/lib.rs", "", Some(10)), None);
        assert_eq!(Handle::try_chunk("src/lib.rs", 10, 5), None);

        round_trip_opt(Handle::try_symbol("src/lib.rs", "Foo::bar", None));
        round_trip_opt(Handle::try_symbol("src/lib.rs", "Foo::bar", Some(42)));
        round_trip_opt(Handle::try_chunk("src/lib.rs", 5, 5));
        round_trip_opt(Handle::try_chunk("src/lib.rs", 5, 10));
    }

    #[test]
    fn parse_rejects_raw_hash_in_symbol_handles() {
        assert_eq!(Handle::parse("sym:src/a#b.rs#foo"), None);
        assert_eq!(Handle::parse("sym:src/a#b.rs#foo@10"), None);
        assert!(Handle::parse("sym:src/a%23b.rs#foo").is_some());
    }

    #[test]
    fn normalize_relative_path_validates_and_normalizes() {
        assert_eq!(
            Handle::normalize_relative_path(Path::new("src/lib.rs")).as_deref(),
            Some("src/lib.rs")
        );
        assert_eq!(
            Handle::normalize_relative_path(Path::new("./src/./lib.rs")).as_deref(),
            Some("src/lib.rs")
        );
        assert_eq!(
            Handle::normalize_relative_path(Path::new("odd/a#b@c:d%e.rs")).as_deref(),
            Some("odd/a#b@c:d%e.rs")
        );
        for bad in [
            "",
            ".",
            "/etc/passwd",
            "../secret.rs",
            "src/../secret.rs",
            "src/bad\nname.rs",
            "src/bad\x00name.rs",
        ] {
            assert_eq!(
                Handle::normalize_relative_path(Path::new(bad)),
                None,
                "must reject {bad:?}"
            );
        }

        let root = Path::new("/tmp/project");
        assert_eq!(
            Handle::relative_path(root, &root.join("src/main.rs")).as_deref(),
            Some("src/main.rs")
        );
        assert_eq!(Handle::relative_path(root, root), None);
        assert_eq!(
            Handle::relative_path(root, Path::new("/tmp/other.rs")),
            None
        );
    }

    #[cfg(unix)]
    #[test]
    fn normalize_relative_path_rejects_unix_backslash_and_non_utf8() {
        use std::ffi::OsStr;
        use std::os::unix::ffi::OsStrExt;

        assert_eq!(
            Handle::normalize_relative_path(Path::new("src/a\\b.rs")),
            None,
            "literal backslash in a Unix filename must not alias to src/a/b.rs"
        );
        let non_utf8 = Path::new(OsStr::from_bytes(b"src/bad\xff.rs"));
        assert_eq!(
            Handle::normalize_relative_path(non_utf8),
            None,
            "non-UTF-8 path must be rejected losslessly"
        );
    }
}
