//! Symbol-level test marks: is this definition test code by the language's
//! own conventions? File-level classification (`tests/` directories,
//! `*_test.go`, `*Test.php`, ...) lives in `discover::is_test_like_path` and
//! is applied by the indexer; this module only sees the syntax tree.

use codesage_protocol::Language;
use tree_sitter::Node;

/// Rust attribute paths that make a function a test. `#[test_case(...)]`
/// and `#[rstest(...)]` carry arguments; the path is compared without them.
const RUST_TEST_ATTRIBUTES: &[&str] = &[
    "test",
    "tokio::test",
    "rstest",
    "sqlx::test",
    "async_std::test",
    "test_case",
];

const JS_TEST_CALLEES: &[&str] = &["describe", "it", "test"];

const JAVA_TEST_ANNOTATIONS: &[&str] = &["Test", "ParameterizedTest"];

/// Per-file facts computed once before symbols are walked.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct FileTestContext {
    /// A JavaScript/TypeScript program with a top-level `describe(` / `it(` /
    /// `test(` call is a test file; every symbol in it is test code.
    pub(crate) js_top_level_test_call: bool,
    /// Test-shaped names with a directly declared local callable.
    js_local_test_callees: [bool; JS_TEST_CALLEES.len()],
    /// A Rust file headed by the inner attribute `#![cfg(test)]` compiles
    /// only in a test build, so every item in it is test code.
    pub(crate) rust_inner_cfg_test: bool,
}

impl FileTestContext {
    pub(crate) fn scan(root: &Node, source: &[u8], language: Language) -> Self {
        match language {
            Language::JavaScript | Language::TypeScript => {
                let (declared_callees, js_local_test_callees) =
                    js_program_local_test_callees(root, source);
                Self {
                    js_top_level_test_call: js_program_has_top_level_test_call(
                        root,
                        source,
                        &declared_callees,
                    ),
                    js_local_test_callees,
                    ..Self::default()
                }
            }
            Language::Rust => Self {
                rust_inner_cfg_test: rust_file_has_inner_cfg_test(root, source),
                ..Self::default()
            },
            _ => Self::default(),
        }
    }

    /// Whether the file's own syntax makes every definition in it test code,
    /// the way a test-like path does. The indexer ORs this with the discovery
    /// path heuristic before storing `files.is_test`.
    pub(crate) fn marks_whole_file(self) -> bool {
        self.js_top_level_test_call || self.rust_inner_cfg_test
    }
}

/// Whether `def_node` is test code by the language's syntax-level rules.
/// Ancestors count: a helper defined inside a `#[cfg(test)]` module, a
/// `Test*` class, a `describe` callback, or a `test_*` function is test code.
pub(crate) fn symbol_is_test(
    def_node: &Node,
    source: &[u8],
    language: Language,
    ctx: FileTestContext,
) -> bool {
    match language {
        Language::Rust => ctx.rust_inner_cfg_test || rust_is_test(def_node, source),
        Language::Python => python_is_test(def_node, source),
        Language::JavaScript | Language::TypeScript => {
            ctx.js_top_level_test_call
                || js_inside_test_call(def_node, source, &ctx.js_local_test_callees)
        }
        Language::Java => java_is_test(def_node, source),
        Language::Blood => def_node.kind() == "test_item",
        Language::Php | Language::C | Language::Cpp | Language::Go => false,
    }
}

fn node_text(node: &Node, source: &[u8]) -> String {
    crate::parse::node_text_lossy(node, source)
}

/// Attribute text with whitespace removed and the `#[` / `#![` / `]` shell
/// dropped, e.g. `cfg(test)` or `tokio::test(flavor="multi_thread")`.
fn rust_attribute_body(attribute_item: &Node, source: &[u8]) -> String {
    let mut cursor = attribute_item.walk();
    let inner = attribute_item
        .children(&mut cursor)
        .find(|c| c.kind() == "attribute")
        .unwrap_or(*attribute_item);
    node_text(&inner, source)
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect()
}

/// Outer attributes of a Rust item are `attribute_item` siblings written
/// directly above it; comments between them do not break the run.
fn rust_outer_attributes<'tree>(item: &Node<'tree>) -> Vec<Node<'tree>> {
    let mut out = Vec::new();
    let mut prev = item.prev_sibling();
    while let Some(node) = prev {
        match node.kind() {
            "attribute_item" => out.push(node),
            "line_comment" | "block_comment" => {}
            _ => break,
        }
        prev = node.prev_sibling();
    }
    out
}

/// Split only direct token-tree children at commas. A string literal (raw
/// or escaped), nested group, or comment cannot supply a predicate separator.
fn rust_cfg_arguments<'tree>(tree: Node<'tree>) -> Option<Vec<Vec<Node<'tree>>>> {
    if tree.kind() != "token_tree" || tree.has_error() {
        return None;
    }
    let mut cursor = tree.walk();
    let mut tokens = tree.children(&mut cursor).filter(|node| !node.is_extra());
    if tokens.next()?.kind() != "(" {
        return None;
    }
    let mut args = vec![Vec::new()];
    for token in tokens {
        match token.kind() {
            ")" => {
                if args.last()?.is_empty() {
                    args.pop();
                }
                return Some(args);
            }
            "," => {
                if args.last()?.is_empty() {
                    return None;
                }
                args.push(Vec::new());
            }
            _ => args.last_mut()?.push(token),
        }
    }
    None
}

/// A bare `test` or an `all(...)` containing a test-only predicate. A
/// value such as `feature = "a,test,b"` does not name a predicate `test`.
fn rust_cfg_predicate_is_test(tokens: &[Node], source: &[u8]) -> bool {
    match tokens {
        [name] if name.kind() == "identifier" => name.utf8_text(source) == Ok("test"),
        [name, args] if name.kind() == "identifier" && name.utf8_text(source) == Ok("all") => {
            rust_cfg_arguments(*args).is_some_and(|args| {
                args.iter()
                    .any(|predicate| rust_cfg_predicate_is_test(predicate, source))
            })
        }
        _ => false,
    }
}

/// Whether an outer or inner Rust attribute is a test-only `cfg` gate.
/// Used by symbol extraction, file classification and the Rust service mapper.
pub fn rust_attribute_is_cfg_test(attribute_item: &Node, source: &[u8]) -> bool {
    let mut cursor = attribute_item.walk();
    let Some(attribute) = attribute_item
        .named_children(&mut cursor)
        .find(|node| node.kind() == "attribute")
    else {
        return false;
    };
    let mut cursor = attribute.walk();
    let Some(name) = attribute
        .named_children(&mut cursor)
        .find(|node| !node.is_extra())
    else {
        return false;
    };
    if name.kind() != "identifier" || name.utf8_text(source) != Ok("cfg") {
        return false;
    }
    attribute
        .child_by_field_name("arguments")
        .and_then(rust_cfg_arguments)
        .is_some_and(|args| {
            matches!(args.as_slice(), [predicate] if rust_cfg_predicate_is_test(predicate, source))
        })
}

/// `#![cfg(test)]` written at the top of a file gates the whole file. Inner
/// attributes are only legal there, so the scan stays on the root's children.
fn rust_file_has_inner_cfg_test(root: &Node, source: &[u8]) -> bool {
    let mut cursor = root.walk();
    root.children(&mut cursor).any(|child| {
        child.kind() == "inner_attribute_item" && rust_attribute_is_cfg_test(&child, source)
    })
}

/// Inner attributes in an item body gate the item itself, just as an
/// outer attribute does. Look only at leading attributes and comments, not
/// at attributes in a nested item or at the rest of a large function body.
fn rust_item_has_inner_cfg_test(item: &Node, source: &[u8]) -> bool {
    let Some(body) = item.child_by_field_name("body") else {
        return false;
    };
    let mut cursor = body.walk();
    body.named_children(&mut cursor)
        .take_while(|child| {
            child.is_extra()
                || matches!(
                    child.kind(),
                    "inner_attribute_item" | "line_comment" | "block_comment"
                )
        })
        .any(|child| {
            child.kind() == "inner_attribute_item" && rust_attribute_is_cfg_test(&child, source)
        })
}

fn rust_attribute_is_test_marker(body: &str) -> bool {
    let path = body.split('(').next().unwrap_or(body);
    RUST_TEST_ATTRIBUTES.contains(&path)
}

/// The item itself or any enclosing item carries a test-only outer or inner
/// cfg gate, or the item or an enclosing function carries a test-marker
/// attribute.
fn rust_is_test(def_node: &Node, source: &[u8]) -> bool {
    let mut current = Some(*def_node);
    while let Some(node) = current {
        match node.kind() {
            "mod_item"
            | "function_item"
            | "impl_item"
            | "foreign_mod_item"
            | "struct_item"
            | "enum_item"
            | "trait_item"
            | "const_item"
            | "static_item"
            | "type_item"
            | "macro_definition"
            | "function_signature_item" => {
                if matches!(
                    node.kind(),
                    "mod_item" | "function_item" | "impl_item" | "trait_item" | "foreign_mod_item"
                ) && rust_item_has_inner_cfg_test(&node, source)
                {
                    return true;
                }
                for attribute in rust_outer_attributes(&node) {
                    if rust_attribute_is_cfg_test(&attribute, source) {
                        return true;
                    }
                    if node.kind() == "function_item"
                        && rust_attribute_is_test_marker(&rust_attribute_body(&attribute, source))
                    {
                        return true;
                    }
                }
            }
            _ => {}
        }
        current = node.parent();
    }
    false
}

/// A `def`'s or `class`'s decorators live on the wrapping
/// `decorated_definition`. `@pytest.mark.<x>`, `@pytest.fixture`, and their
/// call forms mark the definition as test code.
fn python_has_pytest_decorator(definition: &Node, source: &[u8]) -> bool {
    let Some(parent) = definition.parent() else {
        return false;
    };
    if parent.kind() != "decorated_definition" {
        return false;
    }
    let mut cursor = parent.walk();
    parent.children(&mut cursor).any(|child| {
        child.kind() == "decorator" && {
            let text: String = node_text(&child, source)
                .chars()
                .filter(|c| !c.is_whitespace())
                .collect();
            let body = text.trim_start_matches('@');
            body.starts_with("pytest.mark.") || body.starts_with("pytest.fixture")
        }
    })
}

fn python_definition_name(definition: &Node, source: &[u8]) -> Option<String> {
    definition
        .child_by_field_name("name")
        .map(|n| node_text(&n, source))
}

/// `test_*` functions, `Test*` classes, pytest-decorated definitions, and
/// everything nested inside one of those.
fn python_is_test(def_node: &Node, source: &[u8]) -> bool {
    let mut current = Some(*def_node);
    while let Some(node) = current {
        let marked = match node.kind() {
            "function_definition" => {
                python_definition_name(&node, source).is_some_and(|name| name.starts_with("test_"))
                    || python_has_pytest_decorator(&node, source)
            }
            // `Test` followed by an uppercase letter, digit, or nothing;
            // `Testament` is a word, not a suite.
            "class_definition" => {
                python_definition_name(&node, source).is_some_and(|name| {
                    name.strip_prefix("Test")
                        .is_some_and(|rest| rest.chars().next().is_none_or(|c| !c.is_lowercase()))
                }) || python_has_pytest_decorator(&node, source)
            }
            _ => false,
        };
        if marked {
            return true;
        }
        current = node.parent();
    }
    false
}

/// The identifier a `describe.each(...)`, `it.only(...)`, or plain
/// `test(...)` call ultimately names.
fn js_callee_root<'a>(function: &Node<'a>) -> Option<Node<'a>> {
    let mut node = *function;
    loop {
        match node.kind() {
            "identifier" => return Some(node),
            "member_expression" => node = node.child_by_field_name("object")?,
            // `describe.each([...])("name", fn)`: the inner call names it.
            "call_expression" => node = node.child_by_field_name("function")?,
            _ => return None,
        }
    }
}

fn js_test_callee_index(name: &Node, source: &[u8]) -> Option<usize> {
    let text = name.utf8_text(source).ok()?;
    JS_TEST_CALLEES.iter().position(|&callee| callee == text)
}

fn js_call_is_test(
    call: &Node,
    source: &[u8],
    local_callees: &[bool; JS_TEST_CALLEES.len()],
) -> bool {
    call.child_by_field_name("function")
        .and_then(|f| js_callee_root(&f))
        .and_then(|id| js_test_callee_index(&id, source))
        .is_some_and(|index| !local_callees[index])
}

/// Record each plain test-shaped name declared by the program itself.
/// A framework import binds through `import_statement` or a destructuring
/// pattern and does not count. A local `test` must not hide `describe`.
/// Separately record direct callable definitions: an opaque initializer
/// (such as `require("node:test")`) must not erase existing callback marks.
fn js_program_local_test_callees(
    root: &Node,
    source: &[u8],
) -> ([bool; JS_TEST_CALLEES.len()], [bool; JS_TEST_CALLEES.len()]) {
    let mut declared = [false; JS_TEST_CALLEES.len()];
    let mut callable = [false; JS_TEST_CALLEES.len()];
    let mut cursor = root.walk();
    for statement in root.children(&mut cursor) {
        let declaration = if statement.kind() == "export_statement" {
            let Some(declaration) = statement.child_by_field_name("declaration") else {
                continue;
            };
            declaration
        } else {
            statement
        };
        match declaration.kind() {
            "function_declaration" => {
                if let Some(index) = declaration
                    .child_by_field_name("name")
                    .and_then(|name| js_test_callee_index(&name, source))
                {
                    declared[index] = true;
                    callable[index] = true;
                }
            }
            "lexical_declaration" | "variable_declaration" => {
                let mut inner = declaration.walk();
                for declarator in declaration.children(&mut inner) {
                    if declarator.kind() == "variable_declarator"
                        && let Some(name) = declarator.child_by_field_name("name")
                        && name.kind() == "identifier"
                        && let Some(index) = js_test_callee_index(&name, source)
                    {
                        declared[index] = true;
                        if declarator
                            .child_by_field_name("value")
                            .is_some_and(|value| {
                                matches!(value.kind(), "arrow_function" | "function_expression")
                            })
                        {
                            callable[index] = true;
                        }
                    }
                }
            }
            _ => {}
        }
    }
    (declared, callable)
}

/// A top-level `describe(` / `it(` / `test(` call marks the program as a
/// test file unless the program itself declares that particular callee.
fn js_program_has_top_level_test_call(
    root: &Node,
    source: &[u8],
    local_callees: &[bool; JS_TEST_CALLEES.len()],
) -> bool {
    let mut cursor = root.walk();
    root.children(&mut cursor).any(|statement| {
        statement.kind() == "expression_statement"
            && statement.child(0).is_some_and(|expr| {
                expr.kind() == "call_expression" && js_call_is_test(&expr, source, local_callees)
            })
    })
}

fn js_inside_test_call(
    def_node: &Node,
    source: &[u8],
    local_callees: &[bool; JS_TEST_CALLEES.len()],
) -> bool {
    let mut current = def_node.parent();
    while let Some(node) = current {
        if node.kind() == "call_expression" && js_call_is_test(&node, source, local_callees) {
            return true;
        }
        current = node.parent();
    }
    false
}

/// A Java method carrying `@Test` or `@ParameterizedTest` (simple or
/// qualified, with or without arguments).
fn java_is_test(def_node: &Node, source: &[u8]) -> bool {
    if def_node.kind() != "method_declaration" {
        return false;
    }
    let mut cursor = def_node.walk();
    let Some(modifiers) = def_node
        .children(&mut cursor)
        .find(|c| c.kind() == "modifiers")
    else {
        return false;
    };
    let mut inner = modifiers.walk();
    modifiers.children(&mut inner).any(|child| {
        matches!(child.kind(), "marker_annotation" | "annotation")
            && child.child_by_field_name("name").is_some_and(|name| {
                let text = node_text(&name, source);
                let simple = text.rsplit('.').next().unwrap_or(&text);
                JAVA_TEST_ANNOTATIONS.contains(&simple)
            })
    })
}
