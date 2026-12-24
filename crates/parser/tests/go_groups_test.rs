use codesage_parser::{extract::extract_symbols, parse::parse_file};
use codesage_protocol::{Language, SymbolKind};

#[test]
fn go_grouped_types_have_individual_kinds_and_spans() {
    let source = "package main\ntype (\n    Record struct {\n        Value int\n    }\n    Reader interface {\n        Read() int\n    }\n    Alias = Record\n    Count int\n)\n";
    let tree = parse_file(source.as_bytes(), Language::Go).unwrap();
    assert!(!tree.root_node().has_error());
    let symbols = extract_symbols(&tree, source.as_bytes(), Language::Go, "groups.go").unwrap();
    let members: Vec<_> = symbols
        .iter()
        .map(|symbol| {
            (
                symbol.name.as_str(),
                symbol.kind,
                symbol.line_start,
                symbol.col_start,
                symbol.line_end,
                symbol.col_end,
            )
        })
        .collect();
    assert_eq!(
        members,
        [
            ("Record", SymbolKind::Struct, 3, 4, 5, 5),
            ("Reader", SymbolKind::Interface, 6, 4, 8, 5),
            ("Alias", SymbolKind::Constant, 9, 4, 9, 18),
            ("Count", SymbolKind::Constant, 10, 4, 10, 13),
        ]
    );
}

#[test]
fn go_pointer_receivers_share_value_receiver_qualification() {
    let source = r#"package receiver
type Box[T any] struct { Value T }
func (b Box[T]) ValueGet() T { return b.Value }
func (b *Box[T]) PointerGet() T { return b.Value }
type Pair[K comparable, V any] struct { Key K; Value V }
func (p *Pair[K, V]) PairGet() V { return p.Value }
type Plain struct { Value int }
func (p *Plain) PlainGet() int { return p.Value }
"#;
    let tree = parse_file(source.as_bytes(), Language::Go).unwrap();
    assert!(!tree.root_node().has_error());
    let symbols = extract_symbols(&tree, source.as_bytes(), Language::Go, "receiver.go").unwrap();
    let methods: Vec<_> = symbols
        .iter()
        .filter(|symbol| symbol.kind == SymbolKind::Method)
        .map(|symbol| (symbol.name.as_str(), symbol.qualified_name.as_str()))
        .collect();
    assert_eq!(
        methods,
        [
            ("ValueGet", "Box[T].ValueGet"),
            ("PointerGet", "Box[T].PointerGet"),
            ("PairGet", "Pair[K, V].PairGet"),
            ("PlainGet", "Plain.PlainGet"),
        ]
    );
}

#[test]
fn go_grouped_package_variables_have_individual_specs_but_not_locals() {
    let source = "package main\nvar Before = 0\nvar (\n    First = 1\n    A, B int\n    Last = 3\n)\nvar After = 4\nfunc f() { var (\nLocal = 5\n); _ = Local }\n";
    let tree = parse_file(source.as_bytes(), Language::Go).unwrap();
    assert!(!tree.root_node().has_error());
    let symbols = extract_symbols(&tree, source.as_bytes(), Language::Go, "groups.go").unwrap();
    let variables: Vec<_> = symbols
        .iter()
        .filter(|symbol| symbol.kind == SymbolKind::Constant)
        .map(|symbol| {
            (
                symbol.name.as_str(),
                symbol.line_start,
                symbol.col_start,
                symbol.line_end,
                symbol.col_end,
            )
        })
        .collect();
    assert_eq!(
        variables,
        [
            ("Before", 2, 4, 2, 14),
            ("First", 4, 4, 4, 13),
            ("A", 5, 4, 5, 12),
            ("B", 5, 4, 5, 12),
            ("Last", 6, 4, 6, 12),
            ("After", 8, 4, 8, 13),
        ]
    );
}

#[test]
fn go_blank_names_are_no_symbols() {
    let source = "package main\nvar _ error = nil\nvar (\n    _ error = nil\n    _, Kept = f()\n)\nconst (\n    _ = iota\n    One\n)\n";
    let tree = parse_file(source.as_bytes(), Language::Go).unwrap();
    assert!(!tree.root_node().has_error());
    let symbols = extract_symbols(&tree, source.as_bytes(), Language::Go, "blank.go").unwrap();
    let names: Vec<_> = symbols.iter().map(|symbol| symbol.name.as_str()).collect();
    assert_eq!(names, ["Kept", "One"]);
}

#[test]
fn go_blank_functions_methods_and_types_are_not_symbols() {
    let source = r#"package sample
type _ struct{}
type _ = int
type (
    _ interface{}
    Kept interface{}
    _ = Kept
    Alias = Kept
)
type Receiver struct{}
func _() {}
func KeptFunction() {}
func (Receiver) _() {}
func (Receiver) KeptMethod() {}
"#;
    let tree = parse_file(source.as_bytes(), Language::Go).unwrap();
    assert!(!tree.root_node().has_error());
    let symbols = extract_symbols(&tree, source.as_bytes(), Language::Go, "blank.go").unwrap();
    let names: Vec<_> = symbols
        .iter()
        .map(|symbol| (symbol.name.as_str(), symbol.kind))
        .collect();
    assert_eq!(
        names,
        [
            ("Kept", SymbolKind::Interface),
            ("Alias", SymbolKind::Constant),
            ("Receiver", SymbolKind::Struct),
            ("KeptFunction", SymbolKind::Function),
            ("KeptMethod", SymbolKind::Method),
        ]
    );
}

#[test]
fn go_blank_callable_names_have_no_fingerprints_but_keep_references() {
    use codesage_parser::{fingerprint::file_fingerprints, references::extract_references};
    use codesage_protocol::ReferenceKind;

    let body = "{ return helper(1) + helper(2) + helper(3) + helper(4) + helper(5) + helper(6) }";
    let source = format!(
        "package sample\ntype Receiver struct{{}}\nfunc helper(x int) int {{ return x }}\n\
         func _() int {body}\nfunc _keep() int {body}\n\
         func (Receiver) _() int {body}\nfunc (Receiver) _keep() int {body}\n"
    );
    let tree = parse_file(source.as_bytes(), Language::Go).unwrap();
    assert!(!tree.root_node().has_error());
    let fingerprints = file_fingerprints(&tree, source.as_bytes(), Language::Go);
    let names: Vec<_> = fingerprints
        .iter()
        .map(|fp| (fp.name.as_str(), fp.kind))
        .collect();
    assert_eq!(
        names,
        [
            ("_keep", SymbolKind::Function),
            ("_keep", SymbolKind::Method)
        ]
    );
    let refs = extract_references(&tree, source.as_bytes(), Language::Go, "blank.go").unwrap();
    let mut calls: Vec<_> = refs
        .iter()
        .filter(|r| r.to_name == "helper" && r.kind == ReferenceKind::Call)
        .map(|r| r.line)
        .collect();
    calls.sort_unstable();
    assert_eq!(
        calls,
        [4; 6]
            .into_iter()
            .chain([5; 6])
            .chain([6; 6])
            .chain([7; 6])
            .collect::<Vec<_>>()
    );
}
