use codesage_parser::{
    extract::extract_symbols, parse::parse_file, references::extract_references_and_bindings,
};
use codesage_protocol::{Language, ReferenceKind, SymbolKind};

const SOURCE: &str = r#"pub const LIMIT: usize = 16;
const _: () = assert!(LIMIT > 0);
const _: usize = size();
const fn size() -> usize { LIMIT }
const _kept: usize = size();
mod inner {
    const _: usize = super::LIMIT;
    const NAMED: usize = super::LIMIT;
    fn local() { const _: usize = super::LIMIT; const LOCAL: usize = 1; }
}
struct Holder;
trait Limits { const VALUE: usize; }
impl Limits for Holder { const VALUE: usize = LIMIT; }
static STATIC: usize = LIMIT;
fn discard() { _ = size(); }
type Word = usize;
const _: Word = size();
"#;

#[test]
fn rust_anonymous_constants_create_no_symbol_but_named_constants_remain() {
    let tree = parse_file(SOURCE.as_bytes(), Language::Rust).unwrap();
    assert!(!tree.root_node().has_error());
    let symbols = extract_symbols(&tree, SOURCE.as_bytes(), Language::Rust, "limits.rs").unwrap();
    let constants: Vec<_> = symbols
        .iter()
        .filter(|s| s.kind == SymbolKind::Constant)
        .map(|s| (s.name.as_str(), s.line_start))
        .collect();
    assert_eq!(
        constants,
        [
            ("LIMIT", 1),
            ("_kept", 5),
            ("NAMED", 8),
            ("LOCAL", 9),
            ("VALUE", 12),
            ("VALUE", 13),
            ("STATIC", 14),
            ("Word", 16),
        ]
    );
}

#[test]
fn rust_anonymous_const_initializers_keep_value_and_call_references() {
    let tree = parse_file(SOURCE.as_bytes(), Language::Rust).unwrap();
    let (references, _) =
        extract_references_and_bindings(&tree, SOURCE.as_bytes(), Language::Rust, "limits.rs")
            .unwrap();
    for (line, name, kind) in [
        (2, "LIMIT", ReferenceKind::ValueUse),
        (3, "size", ReferenceKind::Call),
        (7, "LIMIT", ReferenceKind::ValueUse),
        (9, "LIMIT", ReferenceKind::ValueUse),
        (17, "Word", ReferenceKind::TypeHint),
    ] {
        assert!(
            references
                .iter()
                .any(|r| r.line == line && r.to_name == name && r.kind == kind),
            "missing reference at {line}: {name} in {references:?}"
        );
    }
}

#[test]
fn rust_discard_assignment_does_not_reference_an_anonymous_const() {
    let tree = parse_file(SOURCE.as_bytes(), Language::Rust).unwrap();
    assert!(!tree.root_node().has_error());
    let (references, _) =
        extract_references_and_bindings(&tree, SOURCE.as_bytes(), Language::Rust, "limits.rs")
            .unwrap();
    assert!(
        !references.iter().any(|r| r.to_name == "_"),
        "{references:?}"
    );
    assert!(
        references
            .iter()
            .any(|r| r.line == 15 && r.to_name == "size" && r.kind == ReferenceKind::Call)
    );
}

#[test]
fn rust_local_anonymous_const_does_not_bind_a_discard_assignment() {
    let source =
        b"const fn size() -> usize { 1 }\nfn f() { const _: usize = size(); _ = size(); }\n";
    let tree = parse_file(source, Language::Rust).unwrap();
    assert!(!tree.root_node().has_error());
    let (references, _) =
        extract_references_and_bindings(&tree, source, Language::Rust, "local.rs").unwrap();
    assert!(
        !references.iter().any(|r| r.to_name == "_"),
        "{references:?}"
    );
    assert_eq!(
        references
            .iter()
            .filter(|r| r.to_name == "size" && r.kind == ReferenceKind::Call)
            .count(),
        2
    );
}
