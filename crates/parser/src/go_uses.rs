//! Names a Go file uses other than by calling them, and the declared
//! receivers of its method calls, read by Go's own scope rules.
//!
//! Every name is a local, a declaration of the file, an import, a predeclared
//! name, or an item another file of the package declares, so nothing here is
//! a guess: a row is recorded only for the second, third, and last.

use std::collections::{HashMap, HashSet};

use anyhow::Result;
use codesage_protocol::python::{
    PythonBindingTarget, PythonBindings, PythonClassBinding, PythonReferenceBinding,
};
use codesage_protocol::{Language, Reference, ReferenceKind};
use tree_sitter::{Node, Tree};

/// Name of the export row a file with a dot import stores.
pub const DOT_IMPORT: &str = ".";
/// Member name of the class row that stores what a type alias stands for;
/// every other member of a Go type is a type its struct embeds.
pub const ALIASED: &str = "=";

/// Longest chain of expressions, aliases, or embedded fields followed.
const MAX_DEPTH: usize = 12;

const PREDECLARED: &[&str] = &[
    "any",
    "append",
    "bool",
    "byte",
    "cap",
    "clear",
    "close",
    "comparable",
    "complex",
    "complex128",
    "complex64",
    "copy",
    "delete",
    "error",
    "false",
    "float32",
    "float64",
    "imag",
    "int",
    "int16",
    "int32",
    "int64",
    "int8",
    "iota",
    "len",
    "make",
    "max",
    "min",
    "new",
    "nil",
    "panic",
    "print",
    "println",
    "real",
    "recover",
    "rune",
    "string",
    "true",
    "uint",
    "uint16",
    "uint32",
    "uint64",
    "uint8",
    "uintptr",
];

/// First path segments of the standard library. No module can be imported
/// under them, so a receiver typed by one never reaches a project method.
const STD_ROOTS: &[&str] = &[
    "C",
    "archive",
    "arena",
    "bufio",
    "bytes",
    "cmp",
    "compress",
    "container",
    "context",
    "crypto",
    "database",
    "debug",
    "embed",
    "encoding",
    "errors",
    "expvar",
    "flag",
    "fmt",
    "go",
    "hash",
    "html",
    "image",
    "index",
    "io",
    "iter",
    "log",
    "maps",
    "math",
    "mime",
    "net",
    "os",
    "path",
    "plugin",
    "reflect",
    "regexp",
    "runtime",
    "slices",
    "sort",
    "strconv",
    "strings",
    "structs",
    "sync",
    "syscall",
    "testing",
    "text",
    "time",
    "unicode",
    "unique",
    "unsafe",
    "weak",
];

/// The package name an import path suggests: its last segment, without a
/// major version.
pub fn import_name(path: &str) -> &str {
    let is_version = |text: &str| {
        text.strip_prefix('v')
            .is_some_and(|digits| !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()))
    };
    let mut segments = path.rsplit('/');
    let mut name = segments.next().unwrap_or(path);
    if is_version(name)
        && let Some(previous) = segments.next()
    {
        name = previous;
    }
    match name.rsplit_once('.') {
        Some((stem, version)) if is_version(version) => stem,
        _ => name,
    }
}

/// The type of each result a Go function declares, as an optional package
/// qualifier and a name; `None` for a result that is not one named type. A
/// pointer counts as the type it points to.
pub fn declared_results(declaration: &str) -> Vec<Option<(Option<String>, String)>> {
    let source = format!("package p\n{declaration} {{}}\n");
    let Ok(parsed) = crate::parse::parse_file_tolerant(source.as_bytes(), Language::Go) else {
        return Vec::new();
    };
    if parsed.degraded {
        return Vec::new();
    }
    let root = parsed.tree.root_node();
    let Some(function) = children(root)
        .into_iter()
        .find(|node| matches!(node.kind(), "function_declaration" | "method_declaration"))
    else {
        return Vec::new();
    };
    let text = |node: Node<'_>| source[node.byte_range()].to_owned();
    let type_parameters: HashSet<String> = function
        .child_by_field_name("type_parameters")
        .into_iter()
        .flat_map(children)
        .flat_map(names)
        .chain(receiver_type_arguments(function))
        .map(text)
        .collect();
    let named = |mut node: Node<'_>| loop {
        node = match node.kind() {
            "pointer_type" | "parenthesized_type" => first_child(node)?,
            "generic_type" => node.child_by_field_name("type")?,
            "type_identifier" => {
                return Some((None, text(node)))
                    .filter(|(_, name)| !type_parameters.contains(name));
            }
            "qualified_type" => {
                return Some((
                    Some(text(node.child_by_field_name("package")?)),
                    text(node.child_by_field_name("name")?),
                ));
            }
            _ => return None,
        };
    };
    let Some(result) = function.child_by_field_name("result") else {
        return Vec::new();
    };
    if result.kind() != "parameter_list" {
        return vec![named(result)];
    }
    children(result)
        .into_iter()
        .flat_map(|declaration| {
            let result = declaration.child_by_field_name("type").and_then(named);
            vec![result; names(declaration).len().max(1)]
        })
        .collect()
}

fn children(node: Node<'_>) -> Vec<Node<'_>> {
    node.named_children(&mut node.walk())
        .filter(|child| child.kind() != "comment")
        .collect()
}

fn first_child(node: Node<'_>) -> Option<Node<'_>> {
    children(node).first().copied()
}

fn names(node: Node<'_>) -> Vec<Node<'_>> {
    node.children_by_field_name("name", &mut node.walk())
        .filter(Node::is_named)
        .collect()
}

/// The `T` of `func (l *List[T]) Push()`, which declare type parameters.
fn receiver_type_arguments(method: Node<'_>) -> Vec<Node<'_>> {
    receiver_type(method)
        .and_then(|receiver| receiver.child_by_field_name("type_arguments"))
        .into_iter()
        .flat_map(children)
        .filter_map(first_child)
        .filter(|name| name.kind() == "type_identifier")
        .collect()
}

fn receiver_type(method: Node<'_>) -> Option<Node<'_>> {
    let receiver = first_child(method.child_by_field_name("receiver")?)?;
    let mut node = receiver.child_by_field_name("type")?;
    while matches!(node.kind(), "pointer_type" | "parenthesized_type") {
        node = first_child(node)?;
    }
    Some(node)
}

fn has_token(node: Node<'_>, token: &str) -> bool {
    node.children(&mut node.walk())
        .any(|child| child.kind() == token)
}

fn unwrap_parentheses(mut node: Node<'_>) -> Node<'_> {
    while node.kind() == "parenthesized_expression"
        && let Some(inner) = first_child(node)
    {
        node = inner;
    }
    node
}

/// A declared type as [`PythonBindingTarget::receiver`] spells it, without the
/// method.
#[derive(Clone, Debug, PartialEq)]
struct Named {
    module: Option<String>,
    path: String,
}

/// What a local name is declared as: the type of a variable, the bounds of a
/// type parameter, or nothing the source names.
type Scope<'t> = HashMap<&'t str, Vec<Named>>;

#[derive(Clone, Copy)]
enum Item<'t> {
    Type(Node<'t>),
    /// A `var_spec` and the position of the name in it.
    Var(Node<'t>, usize),
    Other,
}

struct Import<'t> {
    name: &'t str,
    path: String,
    aliased: bool,
    used: bool,
}

/// How a composite literal of some type reads its elements.
#[derive(Clone, Copy)]
enum Shape<'t> {
    Struct,
    Map(Node<'t>, Node<'t>),
    List(Node<'t>),
}

/// One unit of the walk. An explicit stack keeps deeply nested generated
/// expressions off the call stack.
enum Step<'t> {
    Visit(Node<'t>),
    Open,
    Close,
    /// The type parameters of a declaration.
    TypeParameters(Node<'t>),
    /// The receiver type arguments of a method.
    ReceiverTypeParameters(Node<'t>),
    /// Receiver, parameters, and named results of a function.
    Parameters(Node<'t>),
    /// The names a statement or specification declares in the current block.
    Declare(Node<'t>),
    /// The alias of a type switch, in one of its cases.
    CaseAlias(Node<'t>, Node<'t>),
    Literal(Node<'t>, Option<Node<'t>>),
}

struct Uses<'t> {
    source: &'t [u8],
    file: &'t str,
    columns: crate::position::Utf8Columns<'t>,
    imports: Vec<Import<'t>>,
    items: HashMap<&'t str, Item<'t>>,
    scopes: Vec<Scope<'t>>,
    steps: Vec<Step<'t>>,
    /// `x.Name` where `x` is neither declared in the file nor a package name an
    /// import path suggests.
    unknown_qualifiers: Vec<(Node<'t>, String)>,
    refs: Vec<Reference>,
    bindings: PythonBindings,
}

/// The type and value uses in `tree`, and the bindings of its method calls.
pub(crate) fn go_uses(
    tree: &Tree,
    source: &[u8],
    file: &str,
) -> Result<(Vec<Reference>, PythonBindings)> {
    let mut uses = Uses {
        source,
        file,
        columns: crate::position::Utf8Columns::new(source),
        imports: Vec::new(),
        items: HashMap::new(),
        scopes: Vec::new(),
        steps: vec![Step::Visit(tree.root_node())],
        unknown_qualifiers: Vec::new(),
        refs: Vec::new(),
        bindings: PythonBindings::default(),
    };
    for declaration in children(tree.root_node()) {
        uses.declare_item(declaration);
    }
    let mut count = 0usize;
    while let Some(step) = uses.steps.pop() {
        if count.is_multiple_of(256) {
            codesage_protocol::work::checkpoint()?;
        }
        count += 1;
        uses.step(step);
    }
    // Go rejects an unused import, so an import whose suggested name qualifies
    // nothing is one whose package goes by another name.
    if uses
        .imports
        .iter()
        .any(|import| !import.aliased && !import.used)
    {
        for (node, name) in std::mem::take(&mut uses.unknown_qualifiers) {
            uses.record(ReferenceKind::ValueUse, name, node);
        }
    }
    uses.class_rows();
    Ok((uses.refs, uses.bindings))
}

impl<'t> Uses<'t> {
    fn text(&self, node: Node<'t>) -> &'t str {
        std::str::from_utf8(&self.source[node.byte_range()]).unwrap_or_default()
    }

    fn declare_item(&mut self, node: Node<'t>) {
        match node.kind() {
            "import_declaration" | "import_spec_list" | "type_declaration"
            | "const_declaration" | "var_declaration" | "var_spec_list" => {
                for child in children(node) {
                    self.declare_item(child);
                }
            }
            "import_spec" => self.declare_import(node),
            "type_spec" | "type_alias" => {
                for name in names(node) {
                    self.items.insert(self.text(name), Item::Type(node));
                }
            }
            "var_spec" => {
                for (index, name) in names(node).into_iter().enumerate() {
                    self.items.insert(self.text(name), Item::Var(node, index));
                }
            }
            "const_spec" | "function_declaration" => {
                for name in names(node) {
                    self.items.insert(self.text(name), Item::Other);
                }
            }
            _ => {}
        }
    }

    fn declare_import(&mut self, spec: Node<'t>) {
        let Some(literal) = spec.child_by_field_name("path").map(|path| self.text(path)) else {
            return;
        };
        let Some(path) = crate::go_imports::decode_import_path(literal) else {
            return;
        };
        let alias = spec.child_by_field_name("name").map(|name| self.text(name));
        match alias {
            Some("_") => {}
            Some(".") => self.bindings.exports.push((
                DOT_IMPORT.to_owned(),
                PythonBindingTarget {
                    module: Some(path.into_owned()),
                    name: DOT_IMPORT.to_owned(),
                    ..PythonBindingTarget::default()
                },
            )),
            _ => {
                let name = match alias {
                    Some(alias) => alias,
                    // An escaped path is not a slice of the source.
                    None => {
                        let name = import_name(&path);
                        literal
                            .find(name)
                            .map_or("", |start| &literal[start..start + name.len()])
                    }
                };
                self.imports.push(Import {
                    name,
                    path: path.into_owned(),
                    aliased: alias.is_some(),
                    used: false,
                });
            }
        }
    }

    fn import(&self, name: &str) -> Option<&Import<'t>> {
        self.imports.iter().find(|import| import.name == name)
    }

    fn local<'a>(scopes: &'a [Scope<'t>], name: &str) -> Option<&'a Vec<Named>> {
        scopes.iter().rev().find_map(|scope| scope.get(name))
    }

    fn is_local(&self, name: &str) -> bool {
        Self::local(&self.scopes, name).is_some()
    }

    /// The import `operand` names, when no local shadows it.
    fn qualifier(&self, operand: Node<'t>) -> Option<&Import<'t>> {
        if operand.kind() != "identifier" {
            return None;
        }
        let name = self.text(operand);
        (!self.is_local(name) && !self.items.contains_key(name))
            .then(|| self.import(name))
            .flatten()
    }

    fn mark_used(&mut self, name: &str) {
        if let Some(import) = self.imports.iter_mut().find(|import| import.name == name) {
            import.used = true;
        }
    }

    fn record(&mut self, kind: ReferenceKind, to_name: String, node: Node<'t>) {
        let (row, col) = self.columns.node_start(&node);
        self.refs.push(Reference {
            macro_mask: 0,
            from_file: self.file.to_owned(),
            from_symbol: None,
            to_name,
            kind,
            line: row + 1,
            col,
            lazy: false,
            type_checking: false,
            to: None,
            from_line: None,
            is_test: false,
        });
    }

    /// Record `node`, a bare name, unless it is a local, an import, or
    /// predeclared.
    fn record_name(&mut self, kind: ReferenceKind, node: Node<'t>) {
        let name = self.text(node);
        if matches!(name, "" | "_") || self.is_local(name) {
            return;
        }
        let kind = match self.items.get(name) {
            Some(Item::Type(_)) => ReferenceKind::TypeHint,
            Some(_) => kind,
            None if self.import(name).is_some() || PREDECLARED.contains(&name) => return,
            None => kind,
        };
        self.record(kind, name.to_owned(), node);
    }

    /// Record `package.name` when `package` names an import.
    fn record_qualified(
        &mut self,
        kind: ReferenceKind,
        package: Node<'t>,
        name: Node<'t>,
        node: Node<'t>,
    ) -> bool {
        let package = self.text(package);
        let Some(path) = self.import(package).map(|import| import.path.clone()) else {
            return false;
        };
        self.mark_used(package);
        if path != "C" {
            let name = self.text(name);
            self.record(kind, format!("{path}.{name}"), node);
        }
        true
    }

    fn run(&mut self, steps: impl IntoIterator<Item = Step<'t>, IntoIter: DoubleEndedIterator>) {
        self.steps.extend(steps.into_iter().rev());
    }

    fn visit_fields(&mut self, node: Node<'t>, fields: &[&str]) {
        let steps: Vec<_> = fields
            .iter()
            .flat_map(|field| {
                node.children_by_field_name(field, &mut node.walk())
                    .filter(Node::is_named)
                    .map(Step::Visit)
                    .collect::<Vec<_>>()
            })
            .collect();
        self.run(steps);
    }

    fn step(&mut self, step: Step<'t>) {
        match step {
            Step::Visit(node) => self.visit(node),
            Step::Open => self.scopes.push(Scope::new()),
            Step::Close => {
                self.scopes.pop();
            }
            Step::TypeParameters(list) => {
                let parameters = children(list);
                self.declare_type_parameters(
                    parameters
                        .iter()
                        .flat_map(|parameter| {
                            let bound = parameter.child_by_field_name("type");
                            names(*parameter).into_iter().map(move |name| (name, bound))
                        })
                        .collect(),
                );
            }
            Step::ReceiverTypeParameters(method) => {
                let bounds: Vec<Option<Node<'t>>> = receiver_type(method)
                    .and_then(|receiver| receiver.child_by_field_name("type"))
                    .and_then(|name| match self.items.get(self.text(name)) {
                        Some(Item::Type(spec)) => spec.child_by_field_name("type_parameters"),
                        _ => None,
                    })
                    .into_iter()
                    .flat_map(children)
                    .flat_map(|parameter| {
                        vec![parameter.child_by_field_name("type"); names(parameter).len()]
                    })
                    .collect();
                self.declare_type_parameters(
                    receiver_type_arguments(method)
                        .into_iter()
                        .enumerate()
                        .map(|(index, name)| (name, bounds.get(index).copied().flatten()))
                        .collect(),
                );
            }
            Step::Parameters(function) => {
                let mut declared = Vec::new();
                for list in ["receiver", "parameters", "result"] {
                    let Some(list) = function
                        .child_by_field_name(list)
                        .filter(|list| list.kind() == "parameter_list")
                    else {
                        continue;
                    };
                    for parameter in children(list) {
                        let types = parameter
                            .child_by_field_name("type")
                            .filter(|_| parameter.kind() == "parameter_declaration")
                            .map_or_else(Vec::new, |ty| self.named_types(&self.scopes, ty, 0));
                        declared.extend(
                            names(parameter)
                                .into_iter()
                                .map(|name| (self.text(name), types.clone())),
                        );
                    }
                }
                self.declare(declared, false);
            }
            Step::Declare(node) => self.declare_names(node),
            Step::CaseAlias(switch, case) => {
                let Some(alias) = switch
                    .child_by_field_name("alias")
                    .and_then(first_child)
                    .map(|alias| self.text(alias))
                else {
                    return;
                };
                let cases: Vec<_> = case
                    .children_by_field_name("type", &mut case.walk())
                    .filter(Node::is_named)
                    .collect();
                let types = match cases.as_slice() {
                    [only] if self.text(*only) != "nil" => self.named_types(&self.scopes, *only, 0),
                    _ => switch
                        .child_by_field_name("value")
                        .map_or_else(Vec::new, |value| self.value_types(&self.scopes, value, 0)),
                };
                self.declare(vec![(alias, types)], false);
            }
            Step::Literal(value, ty) => self.literal(value, ty),
        }
    }

    /// Add names to the innermost scope. `:=` keeps the declaration a name
    /// already has in that scope.
    fn declare(&mut self, names: Vec<(&'t str, Vec<Named>)>, keep: bool) {
        let Some(scope) = self.scopes.last_mut() else {
            return;
        };
        for (name, types) in names {
            if name == "_" || (keep && scope.contains_key(name)) {
                continue;
            }
            scope.insert(name, types);
        }
    }

    fn declare_type_parameters(&mut self, parameters: Vec<(Node<'t>, Option<Node<'t>>)>) {
        // A bound may name any parameter of its list.
        let names = parameters
            .iter()
            .map(|(name, _)| (self.text(*name), Vec::new()))
            .collect();
        self.declare(names, false);
        let bounded = parameters
            .into_iter()
            .map(|(name, bound)| {
                let types =
                    bound.map_or_else(Vec::new, |bound| self.bound_types(&self.scopes, bound));
                (self.text(name), types)
            })
            .collect();
        self.declare(bounded, false);
    }

    fn declare_names(&mut self, node: Node<'t>) {
        if self.scopes.is_empty() {
            return;
        }
        let (names, keep) = match node.kind() {
            "short_var_declaration" => {
                let left = node
                    .child_by_field_name("left")
                    .map_or_else(Vec::new, children);
                let right = node
                    .child_by_field_name("right")
                    .map_or_else(Vec::new, children);
                let count = left.len();
                let names = left
                    .into_iter()
                    .enumerate()
                    .filter(|(_, name)| name.kind() == "identifier")
                    .map(|(index, name)| {
                        let types = self.assigned_types(&self.scopes, &right, index, count, 0);
                        (self.text(name), types)
                    })
                    .collect();
                (names, true)
            }
            // The element types of a range or channel are not followed.
            "range_clause" | "receive_statement" => {
                let left = node
                    .child_by_field_name("left")
                    .map_or_else(Vec::new, children);
                let names = left
                    .into_iter()
                    .filter(|name| name.kind() == "identifier")
                    .map(|name| (self.text(name), Vec::new()))
                    .collect();
                (names, false)
            }
            "var_spec" => {
                let names = names(node)
                    .into_iter()
                    .enumerate()
                    .map(|(index, name)| {
                        let types = self.variable_types(&self.scopes, node, index, 0);
                        (self.text(name), types)
                    })
                    .collect();
                (names, false)
            }
            "type_alias" => {
                let types = node
                    .child_by_field_name("type")
                    .map_or_else(Vec::new, |ty| self.named_types(&self.scopes, ty, 0));
                let names = names(node)
                    .into_iter()
                    .map(|name| (self.text(name), types.clone()))
                    .collect();
                (names, false)
            }
            _ => {
                let names = names(node)
                    .into_iter()
                    .map(|name| (self.text(name), Vec::new()))
                    .collect();
                (names, false)
            }
        };
        self.declare(names, keep);
    }

    fn visit(&mut self, node: Node<'t>) {
        match node.kind() {
            "package_clause" | "import_declaration" => {}
            "function_declaration" | "method_declaration" | "func_literal" => {
                let mut steps = vec![Step::Open];
                if let Some(parameters) = node.child_by_field_name("type_parameters") {
                    steps.push(Step::TypeParameters(parameters));
                    steps.push(Step::Visit(parameters));
                }
                if node.kind() == "method_declaration" {
                    steps.push(Step::ReceiverTypeParameters(node));
                }
                for field in ["receiver", "parameters", "result"] {
                    steps.extend(node.child_by_field_name(field).map(Step::Visit));
                }
                // The parameters and the body are one block.
                steps.push(Step::Parameters(node));
                steps.extend(
                    node.child_by_field_name("body")
                        .into_iter()
                        .flat_map(children)
                        .map(Step::Visit),
                );
                steps.push(Step::Close);
                self.run(steps);
            }
            "parameter_declaration"
            | "variadic_parameter_declaration"
            | "type_parameter_declaration"
            | "field_declaration" => self.visit_fields(node, &["type"]),
            "type_spec" | "type_alias" => {
                let mut steps = Vec::new();
                if !self.scopes.is_empty() {
                    steps.push(Step::Declare(node));
                }
                steps.push(Step::Open);
                if let Some(parameters) = node.child_by_field_name("type_parameters") {
                    steps.push(Step::TypeParameters(parameters));
                    steps.push(Step::Visit(parameters));
                }
                steps.extend(node.child_by_field_name("type").map(Step::Visit));
                steps.push(Step::Close);
                self.run(steps);
            }
            "const_spec" | "var_spec" => {
                self.steps.push(Step::Declare(node));
                self.visit_fields(node, &["type", "value"]);
            }
            "short_var_declaration" => {
                self.steps.push(Step::Declare(node));
                self.visit_fields(node, &["right"]);
            }
            "range_clause" | "receive_statement" if has_token(node, ":=") => {
                self.steps.push(Step::Declare(node));
                self.visit_fields(node, &["right"]);
            }
            "block"
            | "if_statement"
            | "for_statement"
            | "expression_switch_statement"
            | "expression_case"
            | "default_case"
            | "communication_case" => {
                let steps: Vec<_> = std::iter::once(Step::Open)
                    .chain(children(node).into_iter().map(Step::Visit))
                    .chain([Step::Close])
                    .collect();
                self.run(steps);
            }
            "type_switch_statement" => {
                let mut steps = vec![Step::Open];
                for field in ["initializer", "value"] {
                    steps.extend(node.child_by_field_name(field).map(Step::Visit));
                }
                for case in children(node) {
                    if !matches!(case.kind(), "type_case" | "default_case") {
                        continue;
                    }
                    let types: Vec<_> = case
                        .children_by_field_name("type", &mut case.walk())
                        .filter(Node::is_named)
                        .collect();
                    steps.push(Step::Open);
                    steps.extend(types.iter().copied().map(Step::Visit));
                    steps.push(Step::CaseAlias(node, case));
                    steps.extend(
                        children(case)
                            .into_iter()
                            .filter(|child| !types.contains(child))
                            .map(Step::Visit),
                    );
                    steps.push(Step::Close);
                }
                steps.push(Step::Close);
                self.run(steps);
            }
            "composite_literal" => {
                let ty = node.child_by_field_name("type");
                let mut steps: Vec<_> = ty.map(Step::Visit).into_iter().collect();
                steps.extend(
                    node.child_by_field_name("body")
                        .map(|body| Step::Literal(body, ty)),
                );
                self.run(steps);
            }
            "call_expression" => self.call(node),
            "selector_expression" => self.selector(node),
            "qualified_type" => {
                if let (Some(package), Some(name)) = (
                    node.child_by_field_name("package"),
                    node.child_by_field_name("name"),
                ) && !self.record_qualified(ReferenceKind::TypeHint, package, name, node)
                {
                    let name = format!("{}.{}", self.text(package), self.text(name));
                    self.record(ReferenceKind::TypeHint, name, node);
                }
            }
            "type_identifier" => self.record_name(ReferenceKind::TypeHint, node),
            "identifier" => self.record_name(ReferenceKind::ValueUse, node),
            _ => {
                let steps: Vec<_> = children(node).into_iter().map(Step::Visit).collect();
                self.run(steps);
            }
        }
    }

    /// A selector that is not a callee.
    fn selector(&mut self, node: Node<'t>) {
        let (Some(operand), Some(field)) = (
            node.child_by_field_name("operand"),
            node.child_by_field_name("field"),
        ) else {
            return;
        };
        if self.qualifier(operand).is_some() {
            self.record_qualified(ReferenceKind::ValueUse, operand, field, node);
            return;
        }
        if operand.kind() == "identifier" {
            let (name, member) = (self.text(operand), self.text(field));
            if !self.is_local(name)
                && !self.items.contains_key(name)
                && member.starts_with(char::is_uppercase)
            {
                self.unknown_qualifiers
                    .push((node, format!("{name}.{member}")));
            }
        }
        self.steps.push(Step::Visit(operand));
    }

    fn call(&mut self, node: Node<'t>) {
        let Some(function) = node.child_by_field_name("function") else {
            return;
        };
        self.visit_fields(node, &["type_arguments", "arguments"]);
        match function.kind() {
            "identifier" => {
                let name = self.text(function);
                if self.is_local(name) {
                    // An empty path binds nothing: the row must not reach the
                    // package's own function of that name.
                    self.bind(function, name.to_owned(), PythonBindingTarget::default());
                }
            }
            "selector_expression" => {
                let (Some(operand), Some(field)) = (
                    function.child_by_field_name("operand"),
                    function.child_by_field_name("field"),
                ) else {
                    return;
                };
                if self.qualifier(operand).is_some() {
                    self.mark_used(self.text(operand));
                    return;
                }
                let method = self.text(field);
                let receivers = self.value_types(&self.scopes, operand, 0);
                if let Some(target) = PythonBindingTarget::receiver(
                    receivers
                        .into_iter()
                        .map(|named| (named.module, format!("{}.{method}", named.path))),
                ) {
                    let name = crate::references::go_call_name(function, self.source);
                    self.bind(function, name, target);
                }
                self.steps.push(Step::Visit(operand));
            }
            "parenthesized_expression" => match pointer_conversion(function) {
                Some(ty) if ty.kind() == "identifier" => {
                    self.record_name(ReferenceKind::TypeHint, ty);
                }
                Some(ty) => {
                    let (Some(package), Some(name)) = (
                        ty.child_by_field_name("operand"),
                        ty.child_by_field_name("field"),
                    ) else {
                        return;
                    };
                    if self.qualifier(package).is_some() {
                        self.record_qualified(ReferenceKind::TypeHint, package, name, ty);
                    } else {
                        self.steps.push(Step::Visit(ty));
                    }
                }
                None => self.steps.push(Step::Visit(function)),
            },
            _ => self.steps.push(Step::Visit(function)),
        }
    }

    fn bind(&mut self, function: Node<'t>, to_name: String, target: PythonBindingTarget) {
        let (row, col) = self.columns.node_start(&function);
        self.bindings.references.push(PythonReferenceBinding {
            to_name,
            kind: ReferenceKind::Call,
            line: row + 1,
            col,
            target,
        });
    }

    fn literal(&mut self, value: Node<'t>, ty: Option<Node<'t>>) {
        let shape = ty.and_then(|ty| self.shape(ty));
        let (key_type, element_type) = match shape {
            Some(Shape::Map(key, element)) => (Some(key), Some(element)),
            Some(Shape::List(element)) => (None, Some(element)),
            _ => (None, None),
        };
        let mut steps = Vec::new();
        let mut element = |node: Node<'t>, ty: Option<Node<'t>>| {
            steps.extend(first_child(node).map(|inner| {
                if inner.kind() == "literal_value" {
                    Step::Literal(inner, ty)
                } else {
                    Step::Visit(inner)
                }
            }));
        };
        for child in children(value) {
            if child.kind() != "keyed_element" {
                element(child, element_type);
                continue;
            }
            if let Some(key) = child.child_by_field_name("key") {
                // The syntax of `T{Name: v}` does not say whether Name is a
                // field or a map key; only the type of the literal does.
                let is_field = match shape {
                    Some(Shape::Struct) => true,
                    Some(_) => false,
                    None => first_child(key).is_some_and(|key| key.kind() == "identifier"),
                };
                if !is_field {
                    element(key, key_type);
                }
            }
            if let Some(value) = child.child_by_field_name("value") {
                element(value, element_type);
            }
        }
        self.run(steps);
    }

    fn shape(&self, mut ty: Node<'t>) -> Option<Shape<'t>> {
        for _ in 0..MAX_DEPTH {
            ty = match ty.kind() {
                "struct_type" => return Some(Shape::Struct),
                "map_type" => {
                    return Some(Shape::Map(
                        ty.child_by_field_name("key")?,
                        ty.child_by_field_name("value")?,
                    ));
                }
                "slice_type" | "array_type" | "implicit_length_array_type" => {
                    return Some(Shape::List(ty.child_by_field_name("element")?));
                }
                "pointer_type" | "parenthesized_type" => first_child(ty)?,
                "generic_type" => ty.child_by_field_name("type")?,
                "type_identifier" => match self.items.get(self.text(ty)) {
                    Some(Item::Type(spec)) if !self.is_local(self.text(ty)) => {
                        spec.child_by_field_name("type")?
                    }
                    _ => return None,
                },
                _ => return None,
            };
        }
        None
    }

    /// The named type a type expression denotes, seen through one pointer:
    /// one candidate, or the bounds of a type parameter.
    fn named_types(&self, scopes: &[Scope<'t>], ty: Node<'t>, depth: usize) -> Vec<Named> {
        if depth >= MAX_DEPTH {
            return Vec::new();
        }
        let through = |field: Option<Node<'t>>| {
            field.map_or_else(Vec::new, |inner| self.named_types(scopes, inner, depth + 1))
        };
        match ty.kind() {
            "pointer_type" | "parenthesized_type" => through(first_child(ty)),
            "generic_type" => through(ty.child_by_field_name("type")),
            "type_identifier" => {
                let name = self.text(ty);
                if let Some(types) = Self::local(scopes, name) {
                    return types.clone();
                }
                match self.items.get(name) {
                    Some(Item::Type(spec)) if spec.kind() == "type_alias" => {
                        return spec
                            .child_by_field_name("type")
                            .map_or_else(Vec::new, |ty| self.named_types(&[], ty, depth + 1));
                    }
                    None if PREDECLARED.contains(&name) => return Vec::new(),
                    _ => {}
                }
                vec![Named {
                    module: None,
                    path: name.to_owned(),
                }]
            }
            "qualified_type" => {
                let (Some(package), Some(name)) = (
                    ty.child_by_field_name("package"),
                    ty.child_by_field_name("name"),
                ) else {
                    return Vec::new();
                };
                self.import(self.text(package))
                    .and_then(|import| imported(import, self.text(name).to_owned()))
                    .into_iter()
                    .collect()
            }
            _ => Vec::new(),
        }
    }

    /// The types a type parameter bounded by `bound` has the methods of.
    fn bound_types(&self, scopes: &[Scope<'t>], bound: Node<'t>) -> Vec<Named> {
        let [ty] = children(bound)[..] else {
            return Vec::new();
        };
        if ty.kind() != "interface_type" {
            return self.named_types(scopes, ty, 0);
        }
        children(ty)
            .into_iter()
            .filter(|element| element.kind() == "type_elem")
            .filter_map(|element| match children(element)[..] {
                [only] => Some(self.named_types(scopes, only, 0)),
                _ => None,
            })
            .flatten()
            .collect()
    }

    /// Types of name `index` of the `count` that `values` are assigned to.
    fn assigned_types(
        &self,
        scopes: &[Scope<'t>],
        values: &[Node<'t>],
        index: usize,
        count: usize,
        depth: usize,
    ) -> Vec<Named> {
        if values.len() == count {
            return self.value_types(scopes, values[index], depth);
        }
        let [value] = values else {
            return Vec::new();
        };
        let value = unwrap_parentheses(*value);
        match value.kind() {
            "call_expression" => self
                .value_types(scopes, value, depth)
                .into_iter()
                .filter(|named| named.path.ends_with("()"))
                .map(|named| Named {
                    path: format!("{}[{index}]", named.path),
                    ..named
                })
                .collect(),
            // `v, ok := x.(T)`
            "type_assertion_expression" if index == 0 => self.value_types(scopes, value, depth),
            _ => Vec::new(),
        }
    }

    /// Types of variable `index` of a `var_spec`.
    fn variable_types(
        &self,
        scopes: &[Scope<'t>],
        spec: Node<'t>,
        index: usize,
        depth: usize,
    ) -> Vec<Named> {
        if let Some(ty) = spec.child_by_field_name("type") {
            return self.named_types(scopes, ty, depth);
        }
        let values = spec
            .child_by_field_name("value")
            .map_or_else(Vec::new, children);
        self.assigned_types(scopes, &values, index, names(spec).len(), depth)
    }

    /// The declared type of an expression, seen through one pointer.
    fn value_types(&self, scopes: &[Scope<'t>], value: Node<'t>, depth: usize) -> Vec<Named> {
        if depth >= MAX_DEPTH {
            return Vec::new();
        }
        let through = |field: &str| {
            value
                .child_by_field_name(field)
                .map_or_else(Vec::new, |inner| self.value_types(scopes, inner, depth + 1))
        };
        match value.kind() {
            "parenthesized_expression" => {
                self.value_types(scopes, unwrap_parentheses(value), depth + 1)
            }
            "unary_expression" if has_token(value, "&") || has_token(value, "*") => {
                through("operand")
            }
            "composite_literal" | "type_assertion_expression" | "type_conversion_expression" => {
                value
                    .child_by_field_name("type")
                    .map_or_else(Vec::new, |ty| self.named_types(scopes, ty, depth + 1))
            }
            "identifier" => {
                let name = self.text(value);
                if let Some(types) = Self::local(scopes, name) {
                    return types.clone();
                }
                match self.items.get(name) {
                    Some(Item::Var(spec, index)) => {
                        self.variable_types(&[], *spec, *index, depth + 1)
                    }
                    _ => Vec::new(),
                }
            }
            "selector_expression" => {
                let Some(field) = value.child_by_field_name("field") else {
                    return Vec::new();
                };
                through("operand")
                    .iter()
                    .flat_map(|owner| self.field_types(owner, self.text(field), depth + 1))
                    .collect()
            }
            "call_expression" => value
                .child_by_field_name("function")
                .map_or_else(Vec::new, |function| {
                    self.result_types(scopes, value, function, depth + 1)
                }),
            _ => Vec::new(),
        }
    }

    fn result_types(
        &self,
        scopes: &[Scope<'t>],
        call: Node<'t>,
        mut function: Node<'t>,
        depth: usize,
    ) -> Vec<Named> {
        if function.kind() == "index_expression"
            && let Some(generic) = function.child_by_field_name("operand")
        {
            function = generic;
        }
        match function.kind() {
            "identifier" => {
                let name = self.text(function);
                if Self::local(scopes, name).is_some() {
                    return Vec::new();
                }
                match self.items.get(name) {
                    None if name == "new" => {
                        return call
                            .child_by_field_name("arguments")
                            .and_then(first_child)
                            .map_or_else(Vec::new, |ty| self.named_types(scopes, ty, depth));
                    }
                    None if PREDECLARED.contains(&name) => return Vec::new(),
                    _ => {}
                }
                vec![Named {
                    module: None,
                    path: format!("{name}()"),
                }]
            }
            "selector_expression" => {
                let (Some(operand), Some(field)) = (
                    function.child_by_field_name("operand"),
                    function.child_by_field_name("field"),
                ) else {
                    return Vec::new();
                };
                let member = format!("{}()", self.text(field));
                let name = self.text(operand);
                if operand.kind() == "identifier"
                    && Self::local(scopes, name).is_none()
                    && !self.items.contains_key(name)
                    && let Some(import) = self.import(name)
                {
                    return imported(import, member).into_iter().collect();
                }
                self.value_types(scopes, operand, depth)
                    .into_iter()
                    .map(|named| Named {
                        path: format!("{}.{member}", named.path),
                        ..named
                    })
                    .collect()
            }
            "parenthesized_expression" => match pointer_conversion(function) {
                Some(ty) if ty.kind() == "identifier" => {
                    let name = self.text(ty);
                    if Self::local(scopes, name).is_some()
                        || !matches!(self.items.get(name), Some(Item::Type(_)))
                    {
                        return Vec::new();
                    }
                    vec![Named {
                        module: None,
                        path: name.to_owned(),
                    }]
                }
                _ => Vec::new(),
            },
            _ => Vec::new(),
        }
    }

    /// Types of `field` in `owner`, when the file declares `owner` as a struct.
    fn field_types(&self, owner: &Named, field: &str, depth: usize) -> Vec<Named> {
        if depth >= MAX_DEPTH || owner.module.is_some() {
            return Vec::new();
        }
        let Some(Item::Type(spec)) = self.items.get(owner.path.as_str()) else {
            return Vec::new();
        };
        let scope = [self.spec_scope(*spec)];
        let mut embedded = Vec::new();
        for declaration in struct_fields(*spec) {
            let Some(ty) = declaration.child_by_field_name("type") else {
                continue;
            };
            let fields = names(declaration);
            let named = if fields.is_empty() {
                embedded.push(ty);
                embedded_name(ty).is_some_and(|name| self.text(name) == field)
            } else {
                fields.iter().any(|name| self.text(*name) == field)
            };
            if named {
                return self.named_types(&scope, ty, depth + 1);
            }
        }
        embedded
            .into_iter()
            .flat_map(|ty| self.named_types(&scope, ty, depth + 1))
            .map(|owner| self.field_types(&owner, field, depth + 1))
            .find(|types| !types.is_empty())
            .unwrap_or_default()
    }

    /// The type parameters of a declaration, which its body must not read as
    /// types of the package.
    fn spec_scope(&self, spec: Node<'t>) -> Scope<'t> {
        spec.child_by_field_name("type_parameters")
            .into_iter()
            .flat_map(children)
            .flat_map(names)
            .map(|name| (self.text(name), Vec::new()))
            .collect()
    }

    /// The types each struct embeds and each alias stands for, through which
    /// a receiver reaches methods its own type does not declare.
    fn class_rows(&mut self) {
        let mut specs: Vec<_> = self
            .items
            .iter()
            .filter_map(|(name, item)| match item {
                Item::Type(spec) => Some((*name, *spec)),
                _ => None,
            })
            .collect();
        specs.sort_by_key(|(_, spec)| spec.start_byte());
        for (owner, spec) in specs {
            let scope = [self.spec_scope(spec)];
            let members: Vec<(&str, Node<'t>)> = if spec.kind() == "type_alias" {
                spec.child_by_field_name("type")
                    .map(|ty| (ALIASED, ty))
                    .into_iter()
                    .collect()
            } else {
                struct_fields(spec)
                    .into_iter()
                    .filter(|declaration| names(*declaration).is_empty())
                    .filter_map(|declaration| declaration.child_by_field_name("type"))
                    .filter_map(|ty| Some((self.text(embedded_name(ty)?), ty)))
                    .collect()
            };
            for (name, ty) in members {
                let types = self.named_types(&scope, ty, 0);
                if let Some(target) = PythonBindingTarget::receiver(
                    types.into_iter().map(|named| (named.module, named.path)),
                ) {
                    self.bindings.classes.push(PythonClassBinding {
                        qualified_class: owner.to_owned(),
                        definition_line: spec.start_position().row as u32 + 1,
                        name: name.to_owned(),
                        target,
                    });
                }
            }
        }
    }
}

fn imported(import: &Import<'_>, path: String) -> Option<Named> {
    let root = import.path.split('/').next().unwrap_or_default();
    (!STD_ROOTS.contains(&root)).then(|| Named {
        module: Some(import.path.clone()),
        path,
    })
}

fn struct_fields(spec: Node<'_>) -> Vec<Node<'_>> {
    spec.child_by_field_name("type")
        .filter(|ty| ty.kind() == "struct_type")
        .and_then(first_child)
        .map_or_else(Vec::new, children)
}

fn embedded_name(ty: Node<'_>) -> Option<Node<'_>> {
    match ty.kind() {
        "generic_type" => embedded_name(ty.child_by_field_name("type")?),
        "qualified_type" => ty.child_by_field_name("name"),
        "type_identifier" => Some(ty),
        _ => None,
    }
}

/// The `T` or `pkg.T` of the conversion `(*T)(x)`, given its `(*T)`.
fn pointer_conversion(function: Node<'_>) -> Option<Node<'_>> {
    let mut node = unwrap_parentheses(function);
    if node.kind() != "unary_expression" || !has_token(node, "*") {
        return None;
    }
    while node.kind() == "unary_expression" && has_token(node, "*") {
        node = unwrap_parentheses(node.child_by_field_name("operand")?);
    }
    matches!(node.kind(), "identifier" | "selector_expression").then_some(node)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn uses(source: &str) -> (Vec<Reference>, PythonBindings) {
        let parsed = crate::parse::parse_file_tolerant(source.as_bytes(), Language::Go).unwrap();
        assert!(!parsed.degraded, "{source}");
        go_uses(&parsed.tree, source.as_bytes(), "a.go").unwrap()
    }

    /// The names recorded on the last line of `source`, prefixed by their kind.
    fn last_line(source: &str) -> Vec<String> {
        let line = source.trim_end().lines().count() as u32;
        let mut names: Vec<_> = uses(source)
            .0
            .into_iter()
            .filter(|row| row.line == line)
            .map(|row| match row.kind {
                ReferenceKind::TypeHint => format!("type {}", row.to_name),
                ReferenceKind::ValueUse => format!("value {}", row.to_name),
                kind => panic!("{kind:?}"),
            })
            .collect();
        names.sort_unstable();
        names
    }

    const HEAD: &str = "package p\nimport (\"net/http\"; chi \"example.com/chi/v5\"; \"example.com/wire/v2\"; \"gopkg.in/yaml.v3\"; \"C\")\n";

    #[test]
    fn go_type_and_value_uses_name_what_the_scope_supplies() {
        for (line, expected) in [
            (
                "func f(a, b Box) *Lid { return nil }",
                vec!["type Box", "type Lid"],
            ),
            (
                "func f(a ...Box) (l Lid, err error) { return }",
                vec!["type Box", "type Lid"],
            ),
            ("func (b *Box) Open(l Lid) {}", vec!["type Box", "type Lid"]),
            (
                "type S struct { Box; *Lid; a, b map[Key][]chan Val }",
                vec!["type Box", "type Key", "type Lid", "type Val"],
            ),
            (
                "type I interface { Box; Get(k Key) Val }",
                vec!["type Box", "type Key", "type Val"],
            ),
            ("type A = Box", vec!["type Box"]),
            ("type F func(Box) Lid", vec!["type Box", "type Lid"]),
            (
                "type G[T Bound] struct { v T; l List[T] }",
                vec!["type Bound", "type List"],
            ),
            (
                "func f[T Bound, U any](x T, y U) Box { var z T; return z }",
                vec!["type Bound", "type Box"],
            ),
            (
                "func (l *List[T]) Push(x T) { var y T; _ = y }",
                vec!["type List"],
            ),
            ("var x = Box{}", vec!["type Box"]),
            ("var x = &Box{Name: Limit}", vec!["type Box", "value Limit"]),
            (
                "var x = []Box{{Name: Limit}}",
                vec!["type Box", "value Limit"],
            ),
            (
                "var x = map[Key]Box{One: {Name: Two}}",
                vec!["type Box", "type Key", "value One", "value Two"],
            ),
            ("var x = [...]Box{One: {}}", vec!["type Box", "value One"]),
            ("var x [Size]Box", vec!["type Box", "value Size"]),
            ("var x = y.(Box)", vec!["type Box", "value y"]),
            ("var x = (*Box)(nil)", vec!["type Box"]),
            ("var x = []Box(y)", vec!["type Box", "value y"]),
            ("var x = new(Box)", vec!["type Box"]),
            (
                "var x = make(map[Key]Box, Size)",
                vec!["type Box", "type Key", "value Size"],
            ),
            (
                "func f(x any) { switch y := x.(type) { case Box, *Lid: _ = y; case nil: } }",
                vec!["type Box", "type Lid"],
            ),
            (
                "func f() { use(Limit, handler) }",
                vec!["value Limit", "value handler"],
            ),
            (
                "func f() { Count++; Total = Limit }",
                vec!["value Count", "value Limit", "value Total"],
            ),
            ("func f() { Default.Run() }", vec!["value Default"]),
            (
                "func f() { switch x := Limit; x { case One: } }",
                vec!["value Limit", "value One"],
            ),
            (
                "func f(r chi.Router, w http.ResponseWriter) {}",
                vec![
                    "type example.com/chi/v5.Router",
                    "type net/http.ResponseWriter",
                ],
            ),
            (
                "func f() { use(wire.Limit, yaml.Node{}) }",
                vec![
                    "type gopkg.in/yaml.v3.Node",
                    "value example.com/wire/v2.Limit",
                ],
            ),
            (
                "func f() { use(wire.Default.Name) }",
                vec!["value example.com/wire/v2.Default"],
            ),
            (
                "func f() { wire.Default.Run() }",
                vec!["value example.com/wire/v2.Default"],
            ),
            (
                "var x = (*wire.Box)(nil)",
                vec!["type example.com/wire/v2.Box"],
            ),
            (
                "var x = map[string]wire.Box{wire.One: {}}",
                vec![
                    "type example.com/wire/v2.Box",
                    "value example.com/wire/v2.One",
                ],
            ),
            ("var x unknown.Box", vec!["type unknown.Box"]),
        ] {
            assert_eq!(last_line(&format!("{HEAD}{line}\n")), expected, "{line}");
        }
    }

    #[test]
    fn go_uses_skip_locals_predeclared_names_callees_and_declarations() {
        for line in [
            "func f(a int, b string) error { return nil }",
            "func f() { x := 1; use(x) }",
            "func f(x int) { use(x, len(\"\"), true, iota) }",
            "func f() { var x, y = 1, 2; use(x, y) }",
            "func f() { const x = 1; use(x) }",
            "func f() { for i, v := range list() { use(i, v) } }",
            "func f() { for i := 0; i < 1; i++ { use(i) } }",
            "func f() { if x, err := get(); err != nil { use(x) } else { use(x) } }",
            "func f() { select { case x := <-get(): use(x) } }",
            "func f() { type box struct{}; var b box; use(b, box{}) }",
            "func f() { get(func(x int) (y int) { return x + y }) }",
            "func f() { wire := 1; use(wire.Limit) }",
            "func f() { wire.Open(); open() }",
            "func f() { out: for { break out } }",
            "func f() { use(C.LIMIT) }",
            "func f() { _ = 1 }",
            "func f() { x := get(); use(x.Name); x.Run() }",
        ] {
            assert_eq!(
                last_line(&format!("{HEAD}{line}\n")),
                Vec::<String>::new(),
                "{line}"
            );
        }
    }

    #[test]
    fn go_uses_respect_where_a_scope_ends() {
        for (line, expected) in [
            ("func f() { { x := 1; use(x) }; use(x) }", vec!["value x"]),
            ("func f() { x := x; use(x) }", vec!["value x"]),
            ("func f() { if x := 1; x > 0 {}; use(x) }", vec!["value x"]),
            ("func f() { func(x int) {}(1); use(x) }", vec!["value x"]),
            (
                "func f(v any) { switch x := v.(type) { case int: use(x) }; use(x) }",
                vec!["value x"],
            ),
            ("func f() { use(x); var x = 1; use(x) }", vec!["value x"]),
        ] {
            assert_eq!(last_line(&format!("{HEAD}{line}\n")), expected, "{line}");
        }
    }

    #[test]
    fn go_literal_keys_are_values_only_where_the_literal_is_no_struct() {
        for (declarations, line, expected) in [
            (
                "type Box struct { Name int }",
                "var x = Box{Name: 1}",
                vec!["type Box"],
            ),
            (
                "type Boxes map[Key]int",
                "var x = Boxes{Name: 1}",
                vec!["type Boxes", "value Name"],
            ),
            ("", "var x = Other{Name: 1}", vec!["type Other"]),
            (
                "",
                "var x = Other{wire.Name: 1}",
                vec!["type Other", "value example.com/wire/v2.Name"],
            ),
        ] {
            assert_eq!(
                last_line(&format!("{HEAD}{declarations}\n{line}\n")),
                expected,
                "{line}"
            );
        }
    }

    #[test]
    fn go_names_of_the_file_replace_predeclared_ones() {
        assert_eq!(
            last_line(
                "package p\nfunc max() int { return 0 }\ntype error struct{}\nvar x, y = max, error{}\n"
            ),
            ["type error", "value max"]
        );
    }

    #[test]
    fn go_raw_qualifiers_are_kept_only_beside_an_import_nothing_else_uses() {
        let source = |body: &str| format!("package p\nimport \"example.com/go-wire\"\n{body}\n");
        assert_eq!(
            last_line(&source("var x = wire.Limit")),
            ["value wire", "value wire.Limit"]
        );
        assert_eq!(
            last_line(
                "package p\nimport \"example.com/wire\"\nvar x, y = wire.Limit, other.Limit\n"
            ),
            ["value example.com/wire.Limit", "value other"]
        );
    }

    /// The binding targets on the last line of `source`, in source order.
    fn receivers(source: &str) -> Vec<String> {
        let line = source.trim_end().lines().count() as u32;
        let mut rows: Vec<_> = uses(source)
            .1
            .references
            .into_iter()
            .filter(|row| row.line == line)
            .collect();
        rows.sort_by_key(|row| (row.col, row.to_name.len()));
        rows.iter()
            .map(|row| {
                std::iter::successors(Some(&row.target), |target| target.fallback.as_deref())
                    .map(|target| match &target.module {
                        Some(module) => format!("{module}:{}", target.name),
                        None => target.name.clone(),
                    })
                    .collect::<Vec<_>>()
                    .join("|")
            })
            .collect()
    }

    #[test]
    fn go_method_calls_carry_the_declared_type_of_their_receiver() {
        const TYPES: &str = "type Mux struct { tree *Node; Inner; sub wire.Tree }\ntype Inner struct { log Log }\ntype Gen[T Runner] struct { v T }\ntype Alias = Mux\nvar Default = NewMux()\nvar typed Lid\n";
        for (line, expected) in [
            ("func (m *Mux) F() { m.Run() }", vec!["Mux.Run"]),
            ("func f(a, b *Mux) { b.Run() }", vec!["Mux.Run"]),
            ("func f() (m Mux) { m.Run(); return }", vec!["Mux.Run"]),
            (
                "func f(r chi.Router) { r.Get() }",
                vec!["example.com/chi/v5:Router.Get"],
            ),
            ("func f() { var m Mux; m.Run() }", vec!["Mux.Run"]),
            ("func f() { m := Mux{}; m.Run() }", vec!["Mux.Run"]),
            (
                "func f() { m := &wire.Box{}; m.Run() }",
                vec!["example.com/wire/v2:Box.Run"],
            ),
            ("func f() { (&Mux{}).Run() }", vec!["Mux.Run"]),
            ("func f() { m := new(Mux); m.Run() }", vec!["Mux.Run"]),
            ("func f(x any) { x.(*Mux).Run() }", vec!["Mux.Run"]),
            (
                "func f(x any) { m, ok := x.(Mux); m.Run(); ok.Run() }",
                vec!["Mux.Run"],
            ),
            ("func f() { m := NewMux(); m.Run() }", vec!["NewMux().Run"]),
            (
                "func f() { m, err := wire.Open(); m.Run(); err.Run() }",
                vec![
                    "example.com/wire/v2:Open()[0].Run",
                    "example.com/wire/v2:Open()[1].Run",
                ],
            ),
            (
                "func f() { var a, b = NewMux(), Lid{}; b.Run() }",
                vec!["Lid.Run"],
            ),
            (
                "func f() { NewMux().With(1).Get() }",
                vec!["NewMux().With", "NewMux().With().Get"],
            ),
            (
                "func f() { chi.NewRouter().Get() }",
                vec!["example.com/chi/v5:NewRouter().Get"],
            ),
            ("func f(m *Mux) { m.tree.Insert() }", vec!["Node.Insert"]),
            (
                "func f(m *Mux) { m.sub.Insert() }",
                vec!["example.com/wire/v2:Tree.Insert"],
            ),
            (
                "func f(m *Mux) { m.Inner.Run(); m.log.Run() }",
                vec!["Inner.Run", "Log.Run"],
            ),
            ("func f(m Alias) { m.Run() }", vec!["Mux.Run"]),
            (
                "func f() { Default.Run(); typed.Run() }",
                vec!["NewMux().Run", "Lid.Run"],
            ),
            (
                "func (g *Gen[T]) F(x T) { g.Run(); x.Run() }",
                vec!["Gen.Run", "Runner.Run"],
            ),
            (
                "func f[T interface{ A; wire.B }](x T) { x.Run() }",
                vec!["A.Run|example.com/wire/v2:B.Run"],
            ),
            (
                "func f(x any) { switch y := x.(type) { case Mux: y.Run(); case A, B: y.Run() } }",
                vec!["Mux.Run"],
            ),
            (
                "func f(m Mux) { switch m := m.(type) { default: m.Run() } }",
                vec!["Mux.Run"],
            ),
            ("func f() { Mux(x).Run() }", vec!["Mux().Run"]),
            (
                "func f() { m, err := NewMux(), 1; m, n := Lid{}, 2; m.Run() }",
                vec!["NewMux().Run"],
            ),
            // A call to a local function value is bound to nothing.
            ("func f(run func()) { run() }", vec![""]),
        ] {
            assert_eq!(
                receivers(&format!("{HEAD}{TYPES}{line}\n")),
                expected,
                "{line}"
            );
        }
    }

    #[test]
    fn go_receivers_without_a_declared_named_type_carry_no_binding() {
        for line in [
            "func f(ms []Mux) { for _, m := range ms { m.Run() } }",
            "func f(ms []Mux) { ms[0].Run() }",
            "func f(c chan Mux) { m := <-c; m.Run() }",
            "func f(m map[string]Mux) { x, ok := m[\"\"]; x.Run(); _ = ok }",
            "func f(err error) { err.Error() }",
            "func f(r *http.Request) { r.Context() }",
            "func f() { type Mux struct{}; m := Mux{}; m.Run() }",
            "func f[T int | string](x T) { x.Run() }",
            "func f(m Mux) { m := get; m.x.Run() }",
            "func f() { other.Run() }",
            "func f() { chi.Run(); run() }",
        ] {
            assert_eq!(
                receivers(&format!("{HEAD}{line}\n")),
                Vec::<String>::new(),
                "{line}"
            );
        }
    }

    #[test]
    fn go_struct_and_alias_rows_name_the_types_they_lead_to() {
        let classes: Vec<_> = uses(&format!(
            "{HEAD}type A struct {{ B; *wire.C; http.Client; D[int]; name E }}\ntype F = chi.Mux\ntype G B\n"
        ))
        .1
        .classes
        .into_iter()
        .map(|row| {
            (
                row.qualified_class,
                row.definition_line,
                row.name,
                row.target.module,
                row.target.name,
            )
        })
        .collect();
        let row = |class: &str, line, name: &str, module: Option<&str>, target: &str| {
            (
                class.to_string(),
                line,
                name.to_string(),
                module.map(str::to_string),
                target.to_string(),
            )
        };
        assert_eq!(
            classes,
            [
                row("A", 3, "B", None, "B"),
                row("A", 3, "C", Some("example.com/wire/v2"), "C"),
                row("A", 3, "D", None, "D"),
                row("F", 4, ALIASED, Some("example.com/chi/v5"), "Mux"),
            ]
        );
    }

    #[test]
    fn go_import_names_skip_major_versions() {
        for (path, name) in [
            ("fmt", "fmt"),
            ("example.com/chi/v5", "chi"),
            ("gopkg.in/yaml.v3", "yaml"),
            ("example.com/vault", "vault"),
            ("example.com/go.uuid", "go.uuid"),
            ("v2", "v2"),
        ] {
            assert_eq!(import_name(path), name, "{path}");
        }
    }

    #[test]
    fn go_results_are_read_from_the_declaration() {
        let named = |qualifier: Option<&str>, name: &str| {
            Some((qualifier.map(str::to_string), name.to_string()))
        };
        for (declaration, expected) in [
            ("func f() *Mux", vec![named(None, "Mux")]),
            (
                "func f() (*chi.Mux, error)",
                vec![named(Some("chi"), "Mux"), named(None, "error")],
            ),
            (
                "func f() (a, b Mux, err error)",
                vec![named(None, "Mux"), named(None, "Mux"), named(None, "error")],
            ),
            ("func f() []Mux", vec![None]),
            ("func f() List[int]", vec![named(None, "List")]),
            ("func f[T any](x T) T", vec![None]),
            ("func (l *List[T]) Head() T", vec![None]),
            ("func f()", vec![]),
            ("func f(", vec![]),
        ] {
            assert_eq!(declared_results(declaration), expected, "{declaration}");
        }
    }

    #[test]
    fn go_deep_expressions_do_not_exhaust_the_stack() {
        let sum = vec!["x"; 20_000].join(" + ");
        assert_eq!(uses(&format!("package p\nvar y = {sum}\n")).0.len(), 20_000);
    }
}
