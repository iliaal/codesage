//! Validate lazy tree-sitter queries before incompatible grammars panic at first use.

use anyhow::{Result, bail};
use codesage_protocol::Language;
use tree_sitter::Query;

use crate::parse::ts_language;

/// Compile all queries and verify required captures and positional kind mappings.
/// Aggregate failures by language and query kind for tests and `codesage doctor`.
pub fn validate_all_queries() -> Result<()> {
    validate_query_sources(
        crate::extract::SYMBOL_QUERY_SOURCES,
        crate::references::REF_QUERY_SOURCES,
    )
}

/// Each language and the pattern count of its compiled query, or `None` if it failed to compile.
type CompiledQueries = Vec<(Language, Option<usize>)>;

fn validate_query_sources(
    symbol_sources: &[(Language, &str)],
    reference_sources: &[(Language, &str)],
) -> Result<()> {
    let mut errors = Vec::new();

    // Compile each query once. Pattern checks run afterwards so their errors
    // still follow all capture and compile errors.
    let symbols: CompiledQueries = symbol_sources
        .iter()
        .map(|&(lang, src)| {
            (
                lang,
                validate_one(lang, "symbol", src, &["name", "def"], &mut errors),
            )
        })
        .collect();
    let references: CompiledQueries = reference_sources
        .iter()
        .map(|&(lang, src)| {
            (
                lang,
                validate_one(lang, "reference", src, &["ref"], &mut errors),
            )
        })
        .collect();
    validate_pattern_counts(&symbols, &references, &mut errors);
    if errors.is_empty() {
        Ok(())
    } else {
        bail!(
            "{} query validation failure(s):\n{}",
            errors.len(),
            errors.join("\n")
        )
    }
}

/// Keep counts and kind maps synchronized with `.scm` pattern order.
/// Counts catch additions/removals, but cannot detect same-count reordering.
const EXPECTED_SYMBOL_PATTERN_COUNTS: &[(Language, usize)] = &[
    (Language::Php, 8),
    (Language::Python, 2),
    (Language::C, 11),
    (Language::Cpp, 11),
    (Language::Java, 9),
    (Language::Rust, 10),
    (Language::JavaScript, 12),
    (Language::TypeScript, 15),
    (Language::Go, 7),
    (Language::Blood, 12),
];

const EXPECTED_REF_PATTERN_COUNTS: &[(Language, usize)] = &[
    (Language::Php, 34),
    (Language::Python, 14),
    (Language::C, 8),
    (Language::Cpp, 14),
    (Language::Java, 16),
    (Language::Rust, 15),
    (Language::JavaScript, 18),
    (Language::TypeScript, 22),
    (Language::Go, 3),
    (Language::Blood, 13),
];

fn validate_pattern_counts(
    symbols: &[(Language, Option<usize>)],
    references: &[(Language, Option<usize>)],
    errors: &mut Vec<String>,
) {
    for &(lang, actual) in symbols {
        let Some(&(_, expected)) = EXPECTED_SYMBOL_PATTERN_COUNTS
            .iter()
            .find(|(l, _)| *l == lang)
        else {
            errors.push(format!(
                "{lang:?} symbol query missing from EXPECTED_SYMBOL_PATTERN_COUNTS"
            ));
            continue;
        };
        check_patterns(
            lang,
            "symbol",
            actual,
            expected,
            crate::extract::kind_map_for(lang),
            errors,
        );
    }
    for &(lang, actual) in references {
        let Some(&(_, expected)) = EXPECTED_REF_PATTERN_COUNTS.iter().find(|(l, _)| *l == lang)
        else {
            errors.push(format!(
                "{lang:?} reference query missing from EXPECTED_REF_PATTERN_COUNTS"
            ));
            continue;
        };
        check_patterns(
            lang,
            "reference",
            actual,
            expected,
            crate::references::ref_kind_map_for(lang),
            errors,
        );
    }
}

/// One query's share of the positional contract: the compiled pattern count
/// must equal the table, and every index below it must map to a kind (a
/// pattern no map arm covers is silently skipped at extraction time).
fn check_patterns<K>(
    lang: Language,
    kind: &str,
    actual: Option<usize>,
    expected: usize,
    kind_map: fn(usize) -> Option<K>,
    errors: &mut Vec<String>,
) {
    let Some(actual) = actual else {
        return; // compile failure already reported by validate_one
    };
    if actual != expected {
        errors.push(format!(
            "{lang:?} {kind} query has {actual} patterns but the count table says {expected}: \
             update the .scm file, the kind map, and the table together"
        ));
        return;
    }
    for i in 0..actual {
        if kind_map(i).is_none() {
            errors.push(format!(
                "{lang:?} {kind} query pattern {i} maps to no kind (silently skipped): \
                 add a kind-map arm"
            ));
        }
    }
}

#[cfg(test)]
thread_local! {
    static COMPILATIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
thread_local! {
    static VISITED_QUERIES: std::cell::RefCell<Vec<(Language, String)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

fn compile_query(lang: Language, src: &str) -> Result<Query, tree_sitter::QueryError> {
    #[cfg(test)]
    COMPILATIONS.with(|count| count.set(count.get() + 1));
    Query::new(&ts_language(lang), src)
}

fn validate_one(
    lang: Language,
    kind: &str,
    src: &str,
    required_captures: &[&str],
    errors: &mut Vec<String>,
) -> Option<usize> {
    #[cfg(test)]
    VISITED_QUERIES.with(|visited| visited.borrow_mut().push((lang, kind.to_string())));
    match compile_query(lang, src) {
        Ok(query) => {
            for cap in required_captures {
                if query.capture_index_for_name(cap).is_none() {
                    errors.push(format!("{lang:?} {kind} query missing @{cap} capture"));
                }
            }
            Some(query.pattern_count())
        }
        Err(e) => {
            errors.push(format!("{lang:?} {kind} query failed to compile: {e}"));
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_embedded_queries_compile_against_their_grammars() {
        if let Err(e) = validate_all_queries() {
            panic!("embedded tree-sitter queries failed validation:\n{e:#}");
        }
    }

    #[test]
    fn source_tables_cover_every_language() {
        let langs = [
            Language::Php,
            Language::Python,
            Language::C,
            Language::Cpp,
            Language::Java,
            Language::Rust,
            Language::JavaScript,
            Language::TypeScript,
            Language::Go,
            Language::Blood,
        ];
        for lang in langs {
            assert!(
                crate::extract::SYMBOL_QUERY_SOURCES
                    .iter()
                    .any(|(l, _)| *l == lang),
                "{lang:?} missing from SYMBOL_QUERY_SOURCES"
            );
            assert!(
                crate::references::REF_QUERY_SOURCES
                    .iter()
                    .any(|(l, _)| *l == lang),
                "{lang:?} missing from REF_QUERY_SOURCES"
            );
            assert!(
                super::EXPECTED_SYMBOL_PATTERN_COUNTS
                    .iter()
                    .any(|(l, _)| *l == lang),
                "{lang:?} missing from EXPECTED_SYMBOL_PATTERN_COUNTS"
            );
            assert!(
                super::EXPECTED_REF_PATTERN_COUNTS
                    .iter()
                    .any(|(l, _)| *l == lang),
                "{lang:?} missing from EXPECTED_REF_PATTERN_COUNTS"
            );
        }
    }

    #[test]
    fn pattern_counts_match_the_kind_maps() {
        if let Err(e) = validate_all_queries() {
            panic!("pattern-count gate failed:\n{e:#}");
        }
    }

    #[test]
    fn reports_compile_capture_and_pattern_errors_in_order() {
        let symbols = [
            (
                Language::Python,
                "(function_definition name: (identifier) @name) @def",
            ),
            (Language::Python, "("),
            (Language::Python, "(function_definition) @other"),
        ];
        let references = [
            (Language::Python, "("),
            (
                Language::Python,
                "(identifier) @name (identifier) @name (identifier) @name (identifier) @name",
            ),
        ];
        let error = validate_query_sources(&symbols, &references)
            .unwrap_err()
            .to_string();
        let compile_error = Query::new(&ts_language(Language::Python), "(")
            .unwrap_err()
            .to_string();
        let expected = [
            format!("Python symbol query failed to compile: {compile_error}"),
            "Python symbol query missing @name capture".to_string(),
            "Python symbol query missing @def capture".to_string(),
            format!("Python reference query failed to compile: {compile_error}"),
            "Python reference query missing @ref capture".to_string(),
            "Python symbol query has 1 patterns but the count table says 2: update the .scm file, the kind map, and the table together".to_string(),
            "Python symbol query has 1 patterns but the count table says 2: update the .scm file, the kind map, and the table together".to_string(),
            "Python reference query has 4 patterns but the count table says 14: update the .scm file, the kind map, and the table together".to_string(),
        ];
        assert_eq!(
            error,
            format!(
                "{} query validation failure(s):\n{}",
                expected.len(),
                expected.join("\n")
            )
        );
        assert!(validate_query_sources(&[], &[]).is_ok());
    }

    #[test]
    fn checks_every_mapped_pattern_and_distinguishes_zero_from_compile_failure() {
        fn only_first(i: usize) -> Option<usize> {
            (i == 0).then_some(i)
        }
        let mut errors = Vec::new();
        check_patterns(Language::Python, "symbol", None, 0, only_first, &mut errors);
        assert!(errors.is_empty());
        check_patterns(
            Language::Python,
            "symbol",
            Some(0),
            0,
            only_first,
            &mut errors,
        );
        assert!(errors.is_empty());
        check_patterns(
            Language::Python,
            "symbol",
            Some(0),
            1,
            only_first,
            &mut errors,
        );
        assert_eq!(errors.len(), 1);
        assert!(errors[0].starts_with("Python symbol query has 0 patterns"));
        errors.clear();
        check_patterns(
            Language::Python,
            "reference",
            Some(3),
            3,
            only_first,
            &mut errors,
        );
        assert_eq!(
            errors,
            [
                "Python reference query pattern 1 maps to no kind (silently skipped): add a kind-map arm",
                "Python reference query pattern 2 maps to no kind (silently skipped): add a kind-map arm",
            ]
        );
        errors.clear();
        assert_eq!(
            validate_one(Language::Python, "symbol", "", &[], &mut errors),
            Some(0)
        );
        assert_eq!(
            validate_one(Language::Python, "symbol", "(", &[], &mut errors),
            None
        );
    }

    #[test]
    fn compiles_each_query_once() {
        COMPILATIONS.with(|count| count.set(0));
        validate_all_queries().unwrap();
        let expected =
            crate::extract::SYMBOL_QUERY_SOURCES.len() + crate::references::REF_QUERY_SOURCES.len();
        assert_eq!(COMPILATIONS.with(|count| count.get()), expected);

        COMPILATIONS.with(|count| count.set(0));
        assert!(
            validate_query_sources(
                &[(Language::Python, "(")],
                &[
                    (Language::Python, ""),
                    (Language::Python, "(identifier) @ref")
                ],
            )
            .is_err()
        );
        assert_eq!(COMPILATIONS.with(|count| count.get()), 3);
    }

    /// Records the queries the public entry point validates, independently of the
    /// compilation counter.
    #[test]
    fn public_entry_point_visits_every_language_and_query_kind() {
        let languages = [
            Language::Php,
            Language::Python,
            Language::C,
            Language::Cpp,
            Language::Java,
            Language::Rust,
            Language::JavaScript,
            Language::TypeScript,
            Language::Go,
            Language::Blood,
        ];
        let mut expected = Vec::new();
        for kind in ["symbol", "reference"] {
            for lang in languages {
                expected.push((format!("{lang:?}"), kind.to_string()));
            }
        }
        expected.sort();
        assert_eq!(expected.len(), 20);

        VISITED_QUERIES.with(|visited| visited.borrow_mut().clear());
        validate_all_queries().unwrap();
        let mut actual: Vec<_> = VISITED_QUERIES
            .with(|visited| std::mem::take(&mut *visited.borrow_mut()))
            .into_iter()
            .map(|(lang, kind)| (format!("{lang:?}"), kind))
            .collect();
        actual.sort();
        assert_eq!(
            actual, expected,
            "validate_all_queries must validate the symbol and reference queries of every language"
        );
    }

    #[test]
    fn production_queries_are_compiled_only_by_compile_query() {
        let source = include_str!("validate.rs").replace("\r\n", "\n");
        let (production, _) = source
            .split_once("\n#[cfg(test)]\nmod tests {")
            .expect("validate.rs must contain #[cfg(test)] mod tests");

        let start = production
            .find("\nfn compile_query(")
            .expect("validate.rs must define compile_query");
        let open = start
            + production[start..]
                .find('{')
                .expect("compile_query must have a body");
        let mut depth = 0;
        let mut end = None;
        for (offset, ch) in production[open..].char_indices() {
            match ch {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        end = Some(open + offset + 1);
                        break;
                    }
                }
                _ => {}
            }
        }
        let end = end.expect("compile_query body must be closed");

        let normalize = |text: &str| text.split_whitespace().collect::<String>();
        let needle = concat!("Query", "::new");
        assert!(
            normalize(&production[open..end]).contains(needle),
            "compile_query must compile queries"
        );
        let outside = normalize(&format!("{}{}", &production[..open], &production[end..]));
        assert!(
            !outside.contains(needle),
            "production code in validate.rs calls Query::new outside compile_query; \
             use compile_query so the compilation count remains accurate"
        );
    }

    /// Compare with the original two-pass validator, which compiled every query twice.
    #[test]
    fn matches_two_pass_validation_on_modified_queries() {
        let symbols = crate::extract::SYMBOL_QUERY_SOURCES;
        let references = crate::references::REF_QUERY_SOURCES;
        let normalize = |r: Result<()>| r.map_err(|e| e.to_string());
        let mut cases = 0;
        let mut failures = 0;
        let mut compare = |s: &[(Language, &str)], r: &[(Language, &str)]| {
            let current = normalize(validate_query_sources(s, r));
            assert_eq!(current, normalize(legacy_validate_query_sources(s, r)));
            cases += 1;
            if current.is_err() {
                failures += 1;
            }
        };
        compare(symbols, references);
        compare(&[], &[]);
        // Rotate through the input classes so every language and both query groups
        // are covered in a small number of cases.
        for offset in 0..2 {
            let change = |table: &[(Language, &'static str)], shift: usize| {
                let mut changed: Vec<(Language, String)> = table
                    .iter()
                    .enumerate()
                    .map(|(i, &(lang, src))| {
                        let replacement = match (i + offset + shift) % 7 {
                            0 => src.to_string(),
                            1 => String::new(),
                            2 => "   ".to_string(),
                            3 => "(".to_string(),
                            4 => "(_) @extra".to_string(),
                            5 => format!("{src}\n(_) @extra"),
                            _ => src.replace('@', "@x"),
                        };
                        (lang, replacement)
                    })
                    .collect();
                if offset == 1 {
                    changed.reverse();
                }
                changed
            };
            let changed_symbols = change(symbols, 0);
            let changed_references = change(references, 3);
            let cs: Vec<_> = changed_symbols
                .iter()
                .map(|(l, q)| (*l, q.as_str()))
                .collect();
            let cr: Vec<_> = changed_references
                .iter()
                .map(|(l, q)| (*l, q.as_str()))
                .collect();
            compare(&cs, &cr);
        }
        // Small queries against every language.
        for replacement in [
            "",
            "   ",
            "(",
            "(identifier) @ref",
            "(_) @extra",
            "(_ @name) @def",
        ] {
            let s: Vec<_> = symbols
                .iter()
                .map(|&(lang, _)| (lang, replacement))
                .collect();
            let r: Vec<_> = references
                .iter()
                .rev()
                .map(|&(lang, _)| (lang, replacement))
                .collect();
            compare(&s, &r);
        }
        assert_eq!(cases, 10);
        assert!(failures > 0);
    }

    // Original two-pass implementation, retained as the differential oracle.
    fn legacy_validate_query_sources(
        symbol_sources: &[(Language, &str)],
        reference_sources: &[(Language, &str)],
    ) -> Result<()> {
        let mut errors = Vec::new();
        for &(lang, src) in symbol_sources {
            legacy_validate_one(lang, "symbol", src, &["name", "def"], &mut errors);
        }
        for &(lang, src) in reference_sources {
            legacy_validate_one(lang, "reference", src, &["ref"], &mut errors);
        }
        legacy_validate_pattern_counts(symbol_sources, reference_sources, &mut errors);
        if errors.is_empty() {
            Ok(())
        } else {
            bail!(
                "{} query validation failure(s):\n{}",
                errors.len(),
                errors.join("\n")
            )
        }
    }

    fn legacy_validate_pattern_counts(
        symbol_sources: &[(Language, &str)],
        reference_sources: &[(Language, &str)],
        errors: &mut Vec<String>,
    ) {
        for &(lang, src) in symbol_sources.iter() {
            let Some(&(_, expected)) = EXPECTED_SYMBOL_PATTERN_COUNTS
                .iter()
                .find(|(l, _)| *l == lang)
            else {
                errors.push(format!(
                    "{lang:?} symbol query missing from EXPECTED_SYMBOL_PATTERN_COUNTS"
                ));
                continue;
            };
            legacy_check_patterns(
                lang,
                "symbol",
                src,
                expected,
                crate::extract::kind_map_for(lang),
                errors,
            );
        }
        for &(lang, src) in reference_sources.iter() {
            let Some(&(_, expected)) = EXPECTED_REF_PATTERN_COUNTS.iter().find(|(l, _)| *l == lang)
            else {
                errors.push(format!(
                    "{lang:?} reference query missing from EXPECTED_REF_PATTERN_COUNTS"
                ));
                continue;
            };
            legacy_check_patterns(
                lang,
                "reference",
                src,
                expected,
                crate::references::ref_kind_map_for(lang),
                errors,
            );
        }
    }

    /// One query's share of the positional contract: the compiled pattern count
    /// must equal the table, and every index below it must map to a kind (a
    /// pattern no map arm covers is silently skipped at extraction time).
    fn legacy_check_patterns<K>(
        lang: Language,
        kind: &str,
        src: &str,
        expected: usize,
        kind_map: fn(usize) -> Option<K>,
        errors: &mut Vec<String>,
    ) {
        let ts = ts_language(lang);
        let query = match Query::new(&ts, src) {
            Ok(q) => q,
            Err(_) => return, // compile failure already reported by validate_one
        };
        let actual = query.pattern_count();
        if actual != expected {
            errors.push(format!(
                "{lang:?} {kind} query has {actual} patterns but the count table says {expected}: \
                 update the .scm file, the kind map, and the table together"
            ));
            return;
        }
        for i in 0..actual {
            if kind_map(i).is_none() {
                errors.push(format!(
                    "{lang:?} {kind} query pattern {i} maps to no kind (silently skipped): \
                     add a kind-map arm"
                ));
            }
        }
    }

    fn legacy_validate_one(
        lang: Language,
        kind: &str,
        src: &str,
        required_captures: &[&str],
        errors: &mut Vec<String>,
    ) {
        let ts = ts_language(lang);
        match Query::new(&ts, src) {
            Ok(query) => {
                for cap in required_captures {
                    if query.capture_index_for_name(cap).is_none() {
                        errors.push(format!("{lang:?} {kind} query missing @{cap} capture"));
                    }
                }
            }
            Err(e) => errors.push(format!("{lang:?} {kind} query failed to compile: {e}")),
        }
    }
}
