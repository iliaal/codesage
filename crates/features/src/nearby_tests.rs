//! Discover nearby tests by language convention from a shared file inventory.

use crate::mappers::types::FeatureSeed;
use codesage_protocol::Language;

const MAX_TESTS_PER_SEED: usize = 5;

/// Test-shaped inventory classified once per map run to avoid scanning
/// every repository file for each seed.
pub struct TestFileIndex<'a> {
    /// Sorted for prefix range scans, even when callers supply unsorted input.
    test_shaped: Vec<&'a str>,
}

impl<'a> TestFileIndex<'a> {
    pub fn build(all_files: &'a [String]) -> Self {
        let mut test_shaped: Vec<&'a str> = all_files
            .iter()
            .filter(|f| is_test_file_any_language(f))
            .map(|f| f.as_str())
            .collect();
        test_shaped.sort_unstable();
        Self { test_shaped }
    }

    /// Contiguous run of test-shaped files under `pfx_slash` (which must end
    /// in `/`), found by binary search: O(log n + hits) per declared prefix
    /// instead of a full-inventory scan.
    fn with_dir_prefix(&self, pfx_slash: &str) -> &[&'a str] {
        let lo = self.test_shaped.partition_point(|f| *f < pfx_slash);
        let run = self.test_shaped[lo..].partition_point(|f| f.starts_with(pfx_slash));
        &self.test_shaped[lo..lo + run]
    }

    fn contains_exact(&self, path: &str) -> bool {
        self.test_shaped.binary_search(&path).is_ok()
    }
}

pub fn nearby_tests(seed: &FeatureSeed, all_files: &[String]) -> Vec<String> {
    nearby_tests_indexed(seed, &TestFileIndex::build(all_files))
}

pub fn nearby_tests_indexed(seed: &FeatureSeed, index: &TestFileIndex) -> Vec<String> {
    let stem = file_stem(&seed.entry_path);
    let dir = parent_dir(&seed.entry_path);

    let mut out: Vec<String> = Vec::new();

    // Declared prefixes precede heuristics so loose matches cannot exhaust the cap.
    let (lang_hits, other_hits) = declared_prefix_hits(seed, index);
    for f in lang_hits.into_iter().chain(other_hits) {
        if out.len() >= MAX_TESTS_PER_SEED {
            break;
        }
        out.push(f.to_string());
    }

    // Heuristic convention/stem discovery fills the remaining slots from the
    // seed-language candidates. Index order matches walk order, so
    // cap-truncation picks the same winners a full re-scan would.
    let candidates = index
        .test_shaped
        .iter()
        .filter(|f| matches_language(f, seed.language) && is_test_file(f, seed.language));
    for f in candidates {
        if out.len() >= MAX_TESTS_PER_SEED {
            break;
        }
        if *f == seed.entry_path {
            continue;
        }
        if out.iter().any(|x| x == f) {
            continue;
        }
        if file_relates_to(seed, stem, &dir, f) {
            out.push(f.to_string());
        }
    }

    out.sort();
    out.dedup();
    out.truncate(MAX_TESTS_PER_SEED);
    out
}

/// Test-shaped files under `seed.test_prefixes`, split into seed-language
/// tests and other tests (e.g. .phpt for a C extension) so the seed's own
/// language gets the first slots. Only the first `MAX_TESTS_PER_SEED` of each
/// list can reach the output, so the scan stops at that many seed-language
/// hits and keeps at most that many other hits. Both lists stay that short,
/// so the duplicate check (overlapping prefixes such as `tests/Feature` and
/// `tests`) compares each file against at most `2 * MAX_TESTS_PER_SEED`
/// entries instead of every earlier hit under the prefix.
fn declared_prefix_hits<'a>(
    seed: &'a FeatureSeed,
    index: &'a TestFileIndex<'a>,
) -> (Vec<&'a str>, Vec<&'a str>) {
    let mut lang_hits: Vec<&str> = Vec::new();
    let mut other_hits: Vec<&str> = Vec::new();
    for prefix in &seed.test_prefixes {
        let pfx = prefix.trim_end_matches('/');
        if pfx.is_empty() {
            continue;
        }
        let pfx_slash = format!("{pfx}/");
        let exact = if index.contains_exact(pfx) {
            Some(pfx)
        } else {
            None
        };
        for &f in exact.iter().chain(index.with_dir_prefix(&pfx_slash)) {
            if lang_hits.contains(&f) || other_hits.contains(&f) {
                continue;
            }
            if matches_language(f, seed.language) && is_test_file(f, seed.language) {
                lang_hits.push(f);
                if lang_hits.len() >= MAX_TESTS_PER_SEED {
                    return (lang_hits, other_hits);
                }
            } else if other_hits.len() < MAX_TESTS_PER_SEED {
                other_hits.push(f);
            }
        }
    }
    (lang_hits, other_hits)
}

fn file_relates_to(seed: &FeatureSeed, stem: &str, dir: &str, candidate: &str) -> bool {
    let cand_dir = parent_dir(candidate);
    if !dir.is_empty() && cand_dir == dir {
        return true;
    }
    // Identical stems must not cross monorepo package/crate boundaries.
    let cand_stem = file_stem(candidate);
    if stem_at_word_boundary(cand_stem, stem)
        && same_stem_scope(seed.entry_path.as_str(), candidate)
    {
        return true;
    }
    // Rust integration tests exercise the crate as a whole; other languages
    // need a stem match to avoid attaching an entire suite to every entrypoint.
    let convention_dirs: &[&str] = match seed.language {
        Language::Rust => &["tests"],
        Language::Php => &["tests", "test"],
        Language::Python => &["tests", "test"],
        Language::Go | Language::Blood => &[],
        Language::Java => &["src/test", "test", "tests"],
        Language::JavaScript | Language::TypeScript => &["__tests__", "tests"],
        Language::C | Language::Cpp => &["tests", "test"],
    };
    let always_attach_in_convention_dir = matches!(seed.language, Language::Rust);
    for default in convention_dirs {
        if !path_has_dir_prefix(candidate, default) {
            continue;
        }
        if always_attach_in_convention_dir && same_stem_scope(&seed.entry_path, candidate) {
            return true;
        }
        if stem_match(candidate, stem) && same_stem_scope(seed.entry_path.as_str(), candidate) {
            return true;
        }
    }
    false
}

fn stem_match(candidate: &str, stem: &str) -> bool {
    stem_at_word_boundary(file_stem(candidate), stem)
}

/// Match a prefix or suffix at a separator, uppercase letter, or string edge.
/// This accepts `main_test` while rejecting `maintenance_test` for `main`.
fn stem_at_word_boundary(cand_stem: &str, stem: &str) -> bool {
    if stem.is_empty() || cand_stem.len() < stem.len() {
        return false;
    }
    // A lowercase letter or digit continues a word; anything else (separator,
    // uppercase, edge) is a boundary.
    let is_word = |c: char| c.is_ascii_lowercase() || c.is_ascii_digit();
    if let Some(rest) = cand_stem.strip_prefix(stem) {
        match rest.chars().next() {
            None => return true,
            Some(c) if !is_word(c) => return true,
            _ => {}
        }
    }
    // Suffix: stem at the end, preceded by a boundary, or the stem itself begins
    // a CamelCase word (its first char is uppercase, e.g. `...Foo` for `Foo`).
    if let Some(head) = cand_stem.strip_suffix(stem) {
        let stem_starts_upper = stem.chars().next().is_some_and(|c| c.is_ascii_uppercase());
        match head.chars().last() {
            None => return true,
            Some(c) if !is_word(c) => return true,
            _ if stem_starts_upper => return true,
            _ => {}
        }
    }
    false
}

/// Test-shaped in ANY language: the file carries some language's extension and
/// that language's test conventions accept it. Requiring a language match keeps
/// docs and fixture data out of declared test dirs while still accepting
/// cross-language suites (.phpt under a C extension's tests dir).
pub(crate) fn is_test_file_any_language(path: &str) -> bool {
    const ALL: [Language; 10] = [
        Language::Blood,
        Language::Rust,
        Language::Php,
        Language::Python,
        Language::Go,
        Language::Java,
        Language::JavaScript,
        Language::TypeScript,
        Language::C,
        Language::Cpp,
    ];
    ALL.iter()
        .any(|&l| matches_language(path, l) && is_test_file(path, l))
}

fn matches_language(path: &str, language: Language) -> bool {
    match language {
        Language::Rust => path.ends_with(".rs"),
        Language::Php => path.ends_with(".php") || path.ends_with(".phpt"),
        Language::Python => path.ends_with(".py"),
        Language::Go => path.ends_with(".go"),
        Language::Blood => path.ends_with(".blood"),
        Language::Java => path.ends_with(".java"),
        Language::JavaScript => {
            path.ends_with(".js") || path.ends_with(".jsx") || path.ends_with(".mjs")
        }
        Language::TypeScript => path.ends_with(".ts") || path.ends_with(".tsx"),
        Language::C => path.ends_with(".c") || path.ends_with(".h"),
        Language::Cpp => {
            path.ends_with(".cpp")
                || path.ends_with(".cc")
                || path.ends_with(".cxx")
                || path.ends_with(".hpp")
                || path.ends_with(".hh")
                || path.ends_with(".hxx")
        }
    }
}

/// Shared per-language test-shape predicate for mappers and test association.
pub(crate) fn is_test_file(path: &str, language: Language) -> bool {
    match language {
        Language::Rust => {
            path.starts_with("tests/") || path.contains("/tests/") || path.ends_with("_test.rs")
        }
        Language::Php => {
            path.ends_with("Test.php")
                || path.ends_with("_test.php")
                || path.ends_with(".phpt")
                || path.starts_with("tests/")
                || path.contains("/tests/")
                || path.contains("/test/")
        }
        Language::Python => {
            is_python_test_basename(path) || path.starts_with("tests/") || path.contains("/tests/")
        }
        Language::Go => path.ends_with("_test.go"),
        Language::Blood => path.ends_with("_tests.blood"),
        Language::Java => {
            path.ends_with("Test.java")
                || path.ends_with("Tests.java")
                || path.starts_with("src/test/")
                || path.contains("/src/test/")
                || path.starts_with("test/")
                || path.starts_with("tests/")
        }
        Language::JavaScript | Language::TypeScript => {
            path.ends_with(".test.ts")
                || path.ends_with(".test.tsx")
                || path.ends_with(".test.js")
                || path.ends_with(".test.jsx")
                || path.ends_with(".test.mts")
                || path.ends_with(".test.cts")
                || path.ends_with(".test.mjs")
                || path.ends_with(".test.cjs")
                || path.ends_with(".spec.ts")
                || path.ends_with(".spec.tsx")
                || path.ends_with(".spec.js")
                || path.ends_with(".spec.jsx")
                || path.starts_with("__tests__/")
                || path.contains("/__tests__/")
                || path.starts_with("tests/")
        }
        Language::C | Language::Cpp => is_c_or_cpp_test_path(path),
    }
}

/// `test_*.py` / `*_test.py` basename convention; callers check the `.py` extension.
pub(crate) fn is_python_test_basename(path: &str) -> bool {
    let base = path.rsplit('/').next().unwrap_or(path);
    base.starts_with("test_") || base.ends_with("_test.py")
}

/// Path looks like a C/C++ test fixture under conventional naming:
/// directory under `tests/` / `test/` / `__tests__/` (any depth,
/// case-insensitive); basename prefixed with `test_` or `test-`; basename
/// suffixed `_tests.cpp` / `-test.c`; `FooTest.cpp` / `BarTests.cc`.
/// Shared by CMake target classification, C main suppression, and test association.
pub(crate) fn is_c_or_cpp_test_path(rel: &str) -> bool {
    let base = rel.rsplit('/').next().unwrap_or(rel);
    let lower = rel.to_ascii_lowercase();
    if lower.starts_with("test/")
        || lower.starts_with("tests/")
        || lower.starts_with("__tests__/")
        || lower.contains("/test/")
        || lower.contains("/tests/")
        || lower.contains("/__tests__/")
    {
        return true;
    }
    let base_lower = base.to_ascii_lowercase();
    if base_lower.starts_with("test_") || base_lower.starts_with("test-") {
        return true;
    }
    let stem = base.rsplit_once('.').map(|(s, _)| s).unwrap_or(base);
    let stem_lower = stem.to_ascii_lowercase();
    if stem_lower.ends_with("_test")
        || stem_lower.ends_with("-test")
        || stem_lower.ends_with("_tests")
        || stem_lower.ends_with("-tests")
    {
        return true;
    }
    // FooTest.cpp / BarTests.cc (case-sensitive Test/Tests suffix on the
    // *original* stem so `foo_test.c` doesn't double-match here).
    if stem.ends_with("Test") || stem.ends_with("Tests") {
        return true;
    }
    false
}

/// When both paths live under `packages/<name>/` or `crates/<name>/`, require
/// the same `<name>`. Non-monorepo layouts allow cross-directory
/// stem-match behavior (e.g. `acme/widget.py` + `other/widget_test.py`).
fn same_stem_scope(entry: &str, candidate: &str) -> bool {
    match (monorepo_member_root(entry), monorepo_member_root(candidate)) {
        (Some(e), Some(c)) => e == c,
        (Some(_), None) | (None, Some(_)) => false,
        (None, None) => true,
    }
}

fn monorepo_member_root(rel: &str) -> Option<String> {
    for prefix in ["packages/", "crates/"] {
        let Some(rest) = rel.strip_prefix(prefix) else {
            continue;
        };
        let member = rest.split('/').next().unwrap_or("");
        if !member.is_empty() {
            return Some(format!("{prefix}{member}"));
        }
    }
    None
}

/// True if `dir` is the first path segment of `path` (i.e. `path` starts with
/// `dir/`). Avoids the `format!("{dir}/")` allocation on the per-candidate hot
/// path.
fn path_has_dir_prefix(path: &str, dir: &str) -> bool {
    path.len() > dir.len() && path.as_bytes()[dir.len()] == b'/' && path.starts_with(dir)
}

fn parent_dir(rel: &str) -> String {
    match rel.rfind('/') {
        Some(i) => rel[..i].to_string(),
        None => String::new(),
    }
}

fn file_stem(rel: &str) -> &str {
    let base = rel.rsplit('/').next().unwrap_or(rel);
    base.rsplit_once('.').map_or(base, |(stem, _)| stem)
}

#[cfg(test)]
mod tests {
    use super::*;
    use codesage_protocol::FeatureKind;

    fn seed(entry: &str, language: Language) -> FeatureSeed {
        FeatureSeed {
            source: "test",
            ..FeatureSeed::new(FeatureKind::CliCommand, language, "", entry)
        }
    }

    #[test]
    fn is_c_or_cpp_test_path_covers_documented_patterns() {
        for path in [
            "tests/main.c",
            "test/main.cpp",
            "__tests__/widget.c",
            "src/__tests__/widget.cpp",
            "src/test_widget.c",
            "src/test-widget.c",
            "src/widget_test.c",
            "src/widget-test.c",
            "src/widget_tests.cpp",
            "src/WidgetTest.cpp",
            "src/WidgetTests.cc",
        ] {
            assert!(is_c_or_cpp_test_path(path), "should match: {path}");
        }
        for path in [
            "src/main.c",
            "src/widget.cpp",
            "include/widget.h",
            "src/testimony.c", // `test` prefix but not separator-followed
        ] {
            assert!(!is_c_or_cpp_test_path(path), "should NOT match: {path}");
        }
    }

    /// The declared-prefix scan before it was bounded, kept as the reference:
    /// every hit is classified and kept, and the output takes seed-language
    /// hits first.
    fn declared_prefix_reference<'a>(
        seed: &'a FeatureSeed,
        index: &'a TestFileIndex<'a>,
    ) -> Vec<&'a str> {
        let mut lang_hits: Vec<&str> = Vec::new();
        let mut other_hits: Vec<&str> = Vec::new();
        for prefix in &seed.test_prefixes {
            if lang_hits.len() >= MAX_TESTS_PER_SEED {
                break;
            }
            let pfx = prefix.trim_end_matches('/');
            if pfx.is_empty() {
                continue;
            }
            let pfx_slash = format!("{pfx}/");
            let exact = index.contains_exact(pfx).then_some(pfx);
            for &f in exact.iter().chain(index.with_dir_prefix(&pfx_slash)) {
                if lang_hits.contains(&f) || other_hits.contains(&f) {
                    continue;
                }
                if matches_language(f, seed.language) && is_test_file(f, seed.language) {
                    lang_hits.push(f);
                } else {
                    other_hits.push(f);
                }
            }
        }
        lang_hits
            .into_iter()
            .chain(other_hits)
            .take(MAX_TESTS_PER_SEED)
            .collect()
    }

    #[test]
    fn declared_prefix_hits_match_the_unbounded_scan() {
        const LANGS: [Language; 9] = [
            Language::Rust,
            Language::Php,
            Language::Python,
            Language::Go,
            Language::Java,
            Language::JavaScript,
            Language::TypeScript,
            Language::C,
            Language::Cpp,
        ];
        const DIRS: [&str; 6] = [
            "tests",
            "tests/Feature",
            "tests/Unit",
            "test",
            "ext/a/tests",
            "src",
        ];
        const NAMES: [&str; 9] = [
            "test_{}.py",
            "{}_test.go",
            "{}Test.php",
            "{}.phpt",
            "{}.test.ts",
            "{}_test.rs",
            "test_{}.c",
            "{}Test.java",
            "{}.md",
        ];
        const PREFIXES: [&str; 8] = [
            "tests",
            "tests/Feature",
            "tests/",
            "test",
            "ext/a/tests",
            "tests/Feature/1Test.php",
            "",
            "/",
        ];
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next = |n: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % n as u64) as usize
        };
        let mut nonempty = 0;
        for _ in 0..4000 {
            let mut all: Vec<String> = Vec::new();
            for _ in 0..next(40) {
                let name = NAMES[next(NAMES.len())].replace("{}", &next(8).to_string());
                let path = format!("{}/{name}", DIRS[next(DIRS.len())]);
                if next(6) == 0 {
                    all.push(path.clone());
                }
                all.push(path);
            }
            let mut s = seed("src/app.c", LANGS[next(LANGS.len())]);
            s.test_prefixes = (0..1 + next(4))
                .map(|_| PREFIXES[next(PREFIXES.len())].to_string())
                .collect();
            let index = TestFileIndex::build(&all);
            let (lang, other) = declared_prefix_hits(&s, &index);
            let head: Vec<&str> = lang
                .into_iter()
                .chain(other)
                .take(MAX_TESTS_PER_SEED)
                .collect();
            let reference = declared_prefix_reference(&s, &index);
            nonempty += usize::from(!reference.is_empty());
            assert_eq!(
                head, reference,
                "prefixes {:?}, files {all:?}",
                s.test_prefixes
            );
        }
        assert!(
            nonempty > 1000,
            "generator must exercise real hits: {nonempty}"
        );
    }

    #[test]
    fn declared_prefix_hits_stop_at_the_cap() {
        // Sorted, `tests/00.phpt` .. precede `tests/test_00.py` ..: thirty
        // other-language hits come before thirty seed-language hits.
        let mut s = seed("src/app.py", Language::Python);
        s.test_prefixes = vec!["tests".to_string()];
        let mut all: Vec<String> = (0..30).map(|i| format!("tests/{i:02}.phpt")).collect();
        all.extend((0..30).map(|i| format!("tests/test_{i:02}.py")));
        let index = TestFileIndex::build(&all);
        let (lang, other) = declared_prefix_hits(&s, &index);
        assert_eq!(
            lang,
            [
                "tests/test_00.py",
                "tests/test_01.py",
                "tests/test_02.py",
                "tests/test_03.py",
                "tests/test_04.py"
            ]
        );
        assert_eq!(
            other,
            [
                "tests/00.phpt",
                "tests/01.phpt",
                "tests/02.phpt",
                "tests/03.phpt",
                "tests/04.phpt"
            ]
        );
    }

    #[test]
    fn empty_declared_prefix_matches_nothing() {
        // Without the empty-prefix guard, "" and "/" would scan for `/`-rooted paths.
        let mut s = seed("src/app.py", Language::Python);
        s.test_prefixes = vec![String::new(), "/".to_string(), "//".to_string()];
        let all = vec![
            "/tests/test_a.py".to_string(),
            "tests/test_b.py".to_string(),
        ];
        let index = TestFileIndex::build(&all);
        let (lang, other) = declared_prefix_hits(&s, &index);
        assert!(lang.is_empty() && other.is_empty(), "{lang:?} {other:?}");
    }

    #[test]
    fn rust_integration_test_found() {
        let s = seed("src/main.rs", Language::Rust);
        let all = vec![
            "src/main.rs".to_string(),
            "tests/integration.rs".to_string(),
            "tests/other.rs".to_string(),
        ];
        let t = nearby_tests(&s, &all);
        assert!(t.contains(&"tests/integration.rs".to_string()));
    }

    #[test]
    fn dotted_source_stem_keeps_matching_test_within_cap() {
        let s = seed("src/auth.service.ts", Language::TypeScript);
        // Sorted unrelated dotted names must not consume all five slots and
        // exclude the actual test before build_record can attach it.
        let all = [
            "tests/auth.a.spec.ts",
            "tests/auth.b.spec.ts",
            "tests/auth.c.spec.ts",
            "tests/auth.d.spec.ts",
            "tests/auth.e.spec.ts",
            "tests/auth.service.spec.ts",
        ]
        .map(str::to_string);
        assert_eq!(
            nearby_tests(&s, &all),
            vec!["tests/auth.service.spec.ts".to_string()]
        );
    }

    #[test]
    fn php_unit_test_found_by_stem() {
        let s = seed("src/UserService.php", Language::Php);
        let all = vec![
            "src/UserService.php".to_string(),
            "tests/UserServiceTest.php".to_string(),
            "tests/OtherTest.php".to_string(),
        ];
        let t = nearby_tests(&s, &all);
        assert!(t.contains(&"tests/UserServiceTest.php".to_string()));
    }

    #[test]
    fn python_test_with_test_prefix() {
        let s = seed("acme/handler.py", Language::Python);
        let all = vec![
            "acme/handler.py".to_string(),
            "tests/test_handler.py".to_string(),
        ];
        let t = nearby_tests(&s, &all);
        assert!(t.contains(&"tests/test_handler.py".to_string()));
    }

    #[test]
    fn go_sibling_test_found() {
        let s = seed("internal/auth/login.go", Language::Go);
        let all = vec![
            "internal/auth/login.go".to_string(),
            "internal/auth/login_test.go".to_string(),
        ];
        let t = nearby_tests(&s, &all);
        assert!(t.contains(&"internal/auth/login_test.go".to_string()));
    }

    #[test]
    fn cap_at_5_per_seed() {
        let s = seed("src/foo.rs", Language::Rust);
        let mut all = vec!["src/foo.rs".to_string()];
        for i in 0..10 {
            all.push(format!("tests/foo{i}.rs"));
        }
        let t = nearby_tests(&s, &all);
        assert!(t.len() <= 5);
    }

    #[test]
    fn substring_stem_does_not_attach_unrelated_test() {
        // entry stem "main" must NOT match "maintenance_test": that's a bare
        // substring, not a word-boundary match. The noise file is outside the
        // entry's dir and any convention dir so only rule 2 could attach it.
        let s = seed("src/app/main.py", Language::Python);
        let all = vec![
            "src/app/main.py".to_string(),
            "src/util/maintenance_test.py".to_string(),
        ];
        let t = nearby_tests(&s, &all);
        assert!(
            !t.contains(&"src/util/maintenance_test.py".to_string()),
            "substring stem match should not attach: {t:?}"
        );
    }

    #[test]
    fn separator_boundary_stem_still_attaches() {
        // Word-boundary matches that ARE real conventions must still attach,
        // even outside the entry's directory (so this isn't a rule-1 match).
        let s = seed("acme/widget.py", Language::Python);
        let all = vec![
            "acme/widget.py".to_string(),
            "other/widget_test.py".to_string(),
        ];
        let t = nearby_tests(&s, &all);
        assert!(
            t.contains(&"other/widget_test.py".to_string()),
            "separator-boundary stem match should attach: {t:?}"
        );
    }

    #[test]
    fn monorepo_entry_does_not_attach_root_convention_tests() {
        let s = seed("packages/api/src/index.ts", Language::TypeScript);
        let all = vec![
            "packages/api/src/index.ts".to_string(),
            "tests/index.test.ts".to_string(),
        ];
        let t = nearby_tests(&s, &all);
        assert!(
            !t.contains(&"tests/index.test.ts".to_string()),
            "root tests/ must not attach to a packages/* entry: {t:?}"
        );
    }

    #[test]
    fn identical_stem_does_not_cross_monorepo_packages() {
        let s = seed("packages/api/src/index.ts", Language::TypeScript);
        let all = vec![
            "packages/api/src/index.ts".to_string(),
            "packages/ui/src/index.test.ts".to_string(),
        ];
        let t = nearby_tests(&s, &all);
        assert!(
            !t.contains(&"packages/ui/src/index.test.ts".to_string()),
            "cross-package stem match should not attach: {t:?}"
        );
    }

    #[test]
    fn crates_member_does_not_cross_attach_sibling_crate_test() {
        let s = seed("crates/foo/src/lib.rs", Language::Rust);
        let all = vec![
            "crates/foo/src/lib.rs".to_string(),
            "crates/bar/tests/lib.rs".to_string(),
        ];
        let t = nearby_tests(&s, &all);
        assert!(
            !t.contains(&"crates/bar/tests/lib.rs".to_string()),
            "sibling-crate test must not cross-attach: {t:?}"
        );
    }

    #[test]
    fn crates_member_attaches_own_crate_test() {
        let s = seed("crates/foo/src/lib.rs", Language::Rust);
        let all = vec![
            "crates/foo/src/lib.rs".to_string(),
            "crates/foo/tests/lib.rs".to_string(),
        ];
        let t = nearby_tests(&s, &all);
        assert!(
            t.contains(&"crates/foo/tests/lib.rs".to_string()),
            "own-crate test should attach: {t:?}"
        );
    }

    #[test]
    fn candidate_partition_preserves_output_on_mixed_fixture() {
        let mut s = seed("src/app/widget.py", Language::Python);
        s.test_prefixes = vec!["integration".to_string()];
        let all = vec![
            "src/app/widget.py".to_string(),
            "src/app/helper.py".to_string(), // non-test, same dir
            "src/app/test_widget.py".to_string(), // sibling-dir test
            "tests/test_widget.py".to_string(), // convention + stem match
            "tests/test_unrelated.py".to_string(), // convention, no stem
            "integration/widget_smoke_test.py".to_string(), // declared prefix
            "README.md".to_string(),         // wrong language
        ];
        let mut t = nearby_tests(&s, &all);
        t.sort();
        assert_eq!(
            t,
            vec![
                "integration/widget_smoke_test.py".to_string(),
                "src/app/test_widget.py".to_string(),
                "tests/test_widget.py".to_string(),
            ]
        );
    }

    #[test]
    fn c_seed_declared_prefix_attaches_phpt_tests() {
        // php-src extension seeds are C-language but their declared test dirs
        // hold .phpt files. The declared prefix is authoritative: it must
        // attach those tests even though .phpt is not a C extension.
        let mut s = seed("ext/foo/config.m4", Language::C);
        s.test_prefixes = vec!["ext/foo/tests".to_string()];
        let all = vec![
            "ext/foo/config.m4".to_string(),
            "ext/foo/foo.c".to_string(),
            "ext/foo/tests/001.phpt".to_string(),
            "ext/foo/tests/002.phpt".to_string(),
        ];
        let t = nearby_tests(&s, &all);
        assert!(
            t.contains(&"ext/foo/tests/001.phpt".to_string()),
            ".phpt under the declared prefix must attach to a C seed: {t:?}"
        );
        assert!(
            t.contains(&"ext/foo/tests/002.phpt".to_string()),
            ".phpt under the declared prefix must attach to a C seed: {t:?}"
        );
    }

    #[test]
    fn declared_prefix_is_path_anchored() {
        let mut s = seed("src/main.rs", Language::Rust);
        s.test_prefixes = vec!["tests".to_string()];
        let all = vec![
            "src/main.rs".to_string(),
            "other/tests/helper_test.py".to_string(),
        ];
        let t = nearby_tests(&s, &all);
        assert!(
            !t.contains(&"other/tests/helper_test.py".to_string()),
            "nested dir must not match a root-anchored declared prefix: {t:?}"
        );
    }

    #[test]
    fn declared_prefix_skips_non_test_shaped_files() {
        let mut s = seed("ext/foo/config.m4", Language::C);
        s.test_prefixes = vec!["ext/foo/tests".to_string()];
        let all = vec![
            "ext/foo/tests/README.md".to_string(),
            "ext/foo/tests/001.phpt".to_string(),
        ];
        let t = nearby_tests(&s, &all);
        assert!(
            !t.contains(&"ext/foo/tests/README.md".to_string()),
            "non-code file under declared prefix must not attach: {t:?}"
        );
        assert!(
            t.contains(&"ext/foo/tests/001.phpt".to_string()),
            "test-shaped file under declared prefix must attach: {t:?}"
        );
    }

    #[test]
    fn declared_prefix_prioritizes_seed_language_tests() {
        // Earlier Python files must not exhaust the cap before the Rust test.
        let mut s = seed("src/main.rs", Language::Rust);
        s.test_prefixes = vec!["tests".to_string()];
        // Sorted, matching walk_files' production output: the .py files
        // precede the .rs integration test.
        let mut all = vec!["src/main.rs".to_string()];
        for i in 0..5 {
            all.push(format!("tests/test_a{i}.py"));
        }
        all.push("tests/zz_integration.rs".to_string());
        all.sort();
        let t = nearby_tests(&s, &all);
        assert!(
            t.contains(&"tests/zz_integration.rs".to_string()),
            "own-language test must not be starved by other-language files: {t:?}"
        );
        assert!(t.len() <= 5);
    }

    #[test]
    fn declared_test_prefix_not_starved_by_convention_matches() {
        // Five sibling convention tests (same dir as the entry → rule-1 match)
        // would fill the cap; a declared `test_prefixes` entry must still land.
        let mut s = seed("src/widget.py", Language::Python);
        s.test_prefixes = vec!["integration".to_string()];
        let mut all = vec!["src/widget.py".to_string()];
        for i in 0..5 {
            all.push(format!("src/widget_{i}_test.py"));
        }
        all.push("integration/widget_smoke_test.py".to_string());
        let t = nearby_tests(&s, &all);
        assert!(
            t.contains(&"integration/widget_smoke_test.py".to_string()),
            "declared test_prefix must not be starved by convention matches: {t:?}"
        );
    }
}
