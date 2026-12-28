use codesage_parser::extract::extract_symbols;
use codesage_parser::parse::parse_file_tolerant;
use codesage_parser::references::extract_references;
use codesage_protocol::{Language, Reference, ReferenceKind, Symbol, SymbolKind, Visibility};

fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(format!(
        "{}/tests/fixtures/blood/{name}",
        env!("CARGO_MANIFEST_DIR")
    ))
    .unwrap()
}

fn extract(source: &[u8], file: &str) -> (bool, Vec<Symbol>, Vec<Reference>) {
    let parsed = parse_file_tolerant(source, Language::Blood).unwrap();
    let symbols = extract_symbols(&parsed.tree, source, Language::Blood, file).unwrap();
    let references = extract_references(&parsed.tree, source, Language::Blood, file).unwrap();
    (parsed.degraded, symbols, references)
}

fn rows(symbols: &[Symbol]) -> Vec<(&str, SymbolKind, u32, u32)> {
    symbols
        .iter()
        .map(|s| (s.qualified_name.as_str(), s.kind, s.line_start, s.line_end))
        .collect()
}

fn named<'a>(symbols: &'a [Symbol], qualified_name: &str) -> &'a Symbol {
    symbols
        .iter()
        .find(|s| s.qualified_name == qualified_name)
        .unwrap_or_else(|| panic!("no symbol {qualified_name}: {:?}", rows(symbols)))
}

#[test]
fn blood_definitions_are_named_and_qualified_by_their_paths() {
    use SymbolKind::*;
    let (degraded, symbols, _) = extract(&fixture("items.blood"), "items.blood");
    assert!(!degraded);
    assert_eq!(
        rows(&symbols),
        [
            ("std", Namespace, 1, 1),
            ("std.Result", Enum, 4, 8),
            ("std.Result.Ok", Constant, 6, 6),
            ("std.Result.Err", Constant, 7, 7),
            ("std.Result.ok", Method, 11, 16),
            ("std.Width", Constant, 18, 18),
            ("std.DEFAULT_PERIOD_US", Constant, 20, 20),
            ("std.Snapshot", Struct, 22, 25),
            ("std.Wipe", Trait, 27, 29),
            ("std.Wipe.wipe_in_place", Method, 28, 28),
            ("std.Snapshot.show", Method, 32, 34),
            ("std.Telemetry", Interface, 37, 39),
            ("std.Telemetry.sample", Method, 38, 38),
            ("std.Telemetry.Live", Class, 41, 43),
            ("std.Telemetry.Live.sample", Method, 42, 42),
            ("std.Snapshot.scaled", Method, 45, 45),
        ]
    );
    let ok = named(&symbols, "std.Result.ok");
    assert_eq!(ok.name, "ok");
    assert_eq!(ok.visibility, Some(Visibility::Public));
    assert_eq!(ok.rationale.len(), 1, "{:?}", ok.rationale);
    assert_eq!(
        ok.signature.as_ref().unwrap().returns.as_deref(),
        Some("Option<T>")
    );
    let scaled = named(&symbols, "std.Snapshot.scaled");
    assert_eq!(scaled.visibility, Some(Visibility::Private));
    let signature = scaled.signature.as_ref().unwrap();
    assert_eq!(
        signature.declaration,
        "priv fn Snapshot.scaled(x: Self, factor: u64 = 2) -> u64"
    );
    assert_eq!(signature.parameters[1].default_value.as_deref(), Some("2"));
}

#[test]
fn blood_references_keep_dotted_paths_and_the_types_they_pass_through() {
    use ReferenceKind::*;
    let (_, _, references) = extract(&fixture("items.blood"), "items.blood");
    let found: Vec<_> = references
        .iter()
        .map(|r| (r.line, r.kind, r.to_name.as_str()))
        .collect();
    for expected in [
        (11, TypeHint, "Result"),
        (11, TypeHint, "Option"),
        (13, TypeHint, "Result"),
        (13, Call, "Option.Some"),
        (13, TypeHint, "Option"),
        (14, ValueUse, "Option.None"),
        (24, TypeHint, "std.cell.Cell"),
        (24, TypeHint, "std.Width"),
        (31, Inheritance, "std.Show"),
        (31, TypeHint, "Snapshot"),
        (33, Call, "std.Show.show"),
        (41, Inheritance, "std.Telemetry"),
        (41, TypeHint, "std.os.Libc"),
        (42, Instantiation, "Snapshot"),
        (42, ValueUse, "DEFAULT_PERIOD_US"),
    ] {
        assert!(found.contains(&expected), "no {expected:?} in {found:?}");
    }
    // A match pattern names the variant's type but calls nothing.
    assert!(!found.contains(&(13, Call, "Result.Ok")), "{found:?}");
    assert!(
        !found
            .iter()
            .any(|(_, _, name)| matches!(*name, "Ok" | "Err" | "T" | "E" | "Self")),
        "{found:?}"
    );
}

#[test]
fn blood_test_blocks_are_test_symbols_and_their_calls_are_references() {
    let (_, symbols, references) = extract(&fixture("cell_tests.blood"), "cell_tests.blood");
    let test = named(&symbols, "Cell scalars: new, get, set");
    assert_eq!(
        (test.kind, test.line_start, test.line_end, test.is_test),
        (SymbolKind::Function, 11, 17, true)
    );
    assert!(!named(&symbols, "std.cell_tests.swap_generic").is_test);
    assert!(codesage_parser::discover::is_test_like_path(
        "std/cell_tests.blood"
    ));
    for (kind, name) in [
        (ReferenceKind::Call, "std.cell.Cell.new"),
        (ReferenceKind::Call, "c.replace"),
        (ReferenceKind::Call, "swap_generic"),
        (ReferenceKind::Instantiation, "Padded"),
        (ReferenceKind::TypeHint, "std.sys.Host"),
    ] {
        assert!(
            references
                .iter()
                .any(|r| r.kind == kind && r.to_name == name),
            "no {kind:?} {name}: {references:?}"
        );
    }
}

#[test]
fn blood_syntax_errors_degrade_without_losing_the_other_definitions() {
    let source =
        b"fn before() -> u64 { 1 }\n\nfn broken() {\n    let = )\n}\n\nfn after() -> u64 { before() }\n";
    let (degraded, symbols, references) = extract(source, "broken.blood");
    assert!(degraded);
    assert!(symbols.iter().any(|s| s.name == "before"));
    assert!(symbols.iter().any(|s| s.name == "after"));
    assert!(references.iter().any(|r| r.to_name == "before"));
}
