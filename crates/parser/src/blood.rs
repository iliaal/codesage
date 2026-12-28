//! Blood naming and reference rules. Blood has no import statements: names are
//! written as dotted paths (`blood.Sigs.push_instance`), and a declaration can
//! carry one (`fn Cell.get`, `pub type std.sys.Width`). Types start uppercase,
//! namespaces and values lowercase, constants are all caps.

use std::collections::{HashMap, HashSet};

use codesage_protocol::{
    BLOOD_NOT_NAMESPACE_NAME, Reference, ReferenceKind, SymbolKind, Visibility,
};
use tree_sitter::Node;

use crate::parse::node_text_lossy;

/// Containers whose functions and constants are members of the container.
const MEMBER_CONTAINERS: &[&str] = &["impl_item", "trait_item", "service_item", "layer_item"];

const SCALARS: &[&str] = &[
    "bool", "str", "u8", "u16", "u32", "u64", "i8", "i16", "i32", "i64", "f16", "f32", "f64",
];

fn named_children(node: Node<'_>) -> Vec<Node<'_>> {
    node.named_children(&mut node.walk())
        .filter(|child| !child.is_extra())
        .collect()
}

fn is_name(node: &Node<'_>) -> bool {
    matches!(node.kind(), "identifier" | "raw_identifier")
}

/// The name segments a definition declares, in source order.
fn declared_segments(def: Node<'_>) -> Vec<Node<'_>> {
    if def.kind() == "namespace_item" {
        return named_children(def).into_iter().filter(is_name).collect();
    }
    def.children_by_field_name("name", &mut def.walk())
        .filter(Node::is_named)
        .collect()
}

fn join(segments: &[Node<'_>], source: &[u8]) -> String {
    segments
        .iter()
        .map(|segment| node_text_lossy(segment, source))
        .collect::<Vec<_>>()
        .join(".")
}

/// The name to store for a captured name node: a test's title without its
/// quotes, a namespace's whole path, otherwise the identifier.
pub(crate) fn name_text(name: Node<'_>, source: &[u8]) -> String {
    if name.kind() == "string" {
        let text = node_text_lossy(&name, source);
        return text
            .strip_prefix('"')
            .and_then(|text| text.strip_suffix('"'))
            .map_or(text.clone(), str::to_string);
    }
    match name.parent() {
        Some(parent) if parent.kind() == "namespace_item" => {
            join(&declared_segments(parent), source)
        }
        _ => node_text_lossy(&name, source),
    }
}

/// The last declared segment, and `Method` for a function that belongs to a
/// type, trait, service, or layer.
pub(crate) fn definition<'tree>(
    def: Node<'tree>,
    name: Node<'tree>,
    kind: SymbolKind,
    source: &[u8],
) -> (Node<'tree>, SymbolKind) {
    let segments = declared_segments(def);
    let name = segments.last().copied().unwrap_or(name);
    let member = def.kind() == "fn_item"
        && (enclosing_container(def).is_some()
            || segments
                .len()
                .checked_sub(2)
                .is_some_and(|owner| names_a_type(&node_text_lossy(&segments[owner], source))));
    (name, if member { SymbolKind::Method } else { kind })
}

fn names_a_type(segment: &str) -> bool {
    segment.starts_with(|c: char| c.is_ascii_uppercase()) || SCALARS.contains(&segment)
}

fn is_constant_name(segment: &str) -> bool {
    segment.len() > 1
        && segment.bytes().any(|b| b.is_ascii_uppercase())
        && segment
            .bytes()
            .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
}

fn enclosing_container(def: Node<'_>) -> Option<Node<'_>> {
    let parent = def.parent()?;
    MEMBER_CONTAINERS.contains(&parent.kind()).then_some(parent)
}

/// Every `namespace` line of a file with its byte offset, in source order.
pub(crate) fn namespaces(root: Node<'_>, source: &[u8]) -> Vec<(usize, String)> {
    named_children(root)
        .into_iter()
        .filter(|child| child.kind() == "namespace_item")
        .map(|child| (child.start_byte(), join(&declared_segments(child), source)))
        .collect()
}

fn owner_path(def: Node<'_>, source: &[u8]) -> Option<String> {
    if def.kind() == "variant" {
        let owner = def.parent()?;
        return Some(join(&declared_segments(owner), source));
    }
    let container = enclosing_container(def)?;
    if container.kind() != "impl_item" {
        return Some(join(&declared_segments(container), source));
    }
    let ty = container.child_by_field_name("type")?;
    Some(path_of(ty).map_or_else(
        || node_text_lossy(&ty, source),
        |segments| join(&segments, source),
    ))
}

/// The namespace-qualified name of a definition. A path that already starts
/// with the namespace's root, or with another lowercase root
/// (`std.sys.Width`), is complete as written.
pub(crate) fn qualified_name(
    name: &str,
    def: Node<'_>,
    source: &[u8],
    namespaces: &[(usize, String)],
) -> String {
    // A test title is prose, and a namespace is already its own full path.
    if matches!(def.kind(), "test_item" | "namespace_item") {
        return name.to_string();
    }
    let mut path = join(&declared_segments(def), source);
    if let Some(owner) = owner_path(def, source) {
        path = format!("{owner}.{path}");
    }
    let preceding = namespaces.partition_point(|(start, _)| *start < def.start_byte());
    let Some((_, namespace)) = preceding.checked_sub(1).map(|index| &namespaces[index]) else {
        return path;
    };
    if let Some((first, _)) = path.split_once('.')
        && (namespace.split('.').next() == Some(first)
            || (first.starts_with(|c: char| c.is_ascii_lowercase()) && !SCALARS.contains(&first)))
    {
        return path;
    }
    format!("{namespace}.{path}")
}

/// Bare items are public; `priv` is file- or namespace-local. A variant takes
/// its enum's visibility.
pub(crate) fn visibility(def: Node<'_>, source: &[u8]) -> Option<Visibility> {
    let item = match def.kind() {
        "test_item" | "namespace_item" => return None,
        "variant" => def.parent()?,
        _ => def,
    };
    let private = named_children(item)
        .into_iter()
        .any(|child| child.kind() == "visibility" && node_text_lossy(&child, source) == "priv");
    Some(if private {
        Visibility::Private
    } else {
        Visibility::Public
    })
}

/// The segments of a dotted path, or `None` when the node is not a plain path
/// (a call result, a `.Variant`, a literal).
fn path_of(node: Node<'_>) -> Option<Vec<Node<'_>>> {
    let mut segments = Vec::new();
    let mut current = node;
    loop {
        match current.kind() {
            "identifier" | "raw_identifier" | "self" | "self_type" => {
                segments.push(current);
                break;
            }
            "primary" | "applied_head" => current = *named_children(current).first()?,
            "member_expr" | "applied_member_expr" => {
                let property = current.child_by_field_name("property")?;
                if !is_name(&property) {
                    return None;
                }
                segments.push(property);
                current = current.child_by_field_name("object")?;
            }
            "path" | "type_path" => {
                for segment in named_children(current).into_iter().rev() {
                    segments.push(*named_children(segment).first()?);
                }
                break;
            }
            _ => return None,
        }
    }
    segments.reverse();
    Some(segments)
}

/// Whether `node` is (part of) a pattern: a match or catch arm's left side, a
/// binding, or the right side of `is`. `Option.Some(v)` there destructures.
fn in_pattern(node: Node<'_>) -> bool {
    let mut current = node;
    while let Some(parent) = current.parent() {
        match parent.kind() {
            "match_arm" | "catch_arm" | "let_statement" | "for_expr" | "comprehension" => {
                return parent.child_by_field_name("pattern") == Some(current);
            }
            "binary_expr"
                if parent.child(1).is_some_and(|op| op.kind() == "is")
                    && parent.child_by_field_name("right") == Some(current) =>
            {
                return true;
            }
            "block" | "statement" => return false,
            _ => current = parent,
        }
    }
    false
}

/// Every name a parameter or pattern inside `function` binds. Only lowercase
/// names are taken from patterns, where capitals spell types and variants.
fn local_names(function: Node<'_>, source: &[u8]) -> HashSet<String> {
    let mut names = HashSet::new();
    let mut pending = vec![(function, false)];
    while let Some((node, in_binding)) = pending.pop() {
        if in_binding && matches!(node.kind(), "identifier" | "raw_identifier") {
            let name = node_text_lossy(&node, source);
            if !name.starts_with(|c: char| c.is_ascii_uppercase()) {
                names.insert(name);
            }
        }
        if matches!(
            node.kind(),
            "parameter" | "closure_parameter" | "block_params" | "loop_state" | "let_member"
        ) {
            for name in node.children_by_field_name("name", &mut node.walk()) {
                names.insert(node_text_lossy(&name, source));
            }
        }
        let tests_variant =
            node.kind() == "binary_expr" && node.child(1).is_some_and(|op| op.kind() == "is");
        let mut cursor = node.walk();
        let mut more = cursor.goto_first_child();
        while more {
            let field = cursor.field_name();
            let binds =
                in_binding || field == Some("pattern") || (tests_variant && field == Some("right"));
            pending.push((cursor.node(), binds));
            more = cursor.goto_next_sibling();
        }
    }
    names
}

fn is_type_parameter(node: Node<'_>, name: &str, source: &[u8]) -> bool {
    let declares = |parameter: Node<'_>| {
        parameter
            .child_by_field_name("name")
            .is_some_and(|n| node_text_lossy(&n, source) == name)
    };
    let mut current = node.parent();
    while let Some(scope) = current {
        if matches!(
            scope.kind(),
            "fn_item"
                | "impl_item"
                | "struct_item"
                | "enum_item"
                | "trait_item"
                | "type_item"
                | "service_item"
                | "layer_item"
        ) {
            for child in named_children(scope) {
                if matches!(child.kind(), "type_parameters" | "where_clause")
                    && named_children(child).into_iter().any(declares)
                {
                    return true;
                }
            }
        }
        current = scope.parent();
    }
    false
}

/// Whether a value expression is already covered by the call, construction, or
/// longer path around it.
fn covered_by_parent(node: Node<'_>) -> bool {
    let Some(parent) = node.parent() else {
        return false;
    };
    match parent.kind() {
        "call_expr" | "generic_call_expr" => parent.child_by_field_name("function") == Some(node),
        "member_expr" | "applied_member_expr" => parent.child_by_field_name("object") == Some(node),
        "construct_expr" => named_children(parent).first() == Some(&node),
        "applied_head" => true,
        _ => false,
    }
}

struct Rows<'a> {
    source: &'a [u8],
    file_path: &'a str,
    columns: crate::position::Utf8Columns<'a>,
    refs: Vec<Reference>,
    /// Local names of each function already walked, by node id.
    locals: HashMap<usize, HashSet<String>>,
}

impl Rows<'_> {
    fn push(&mut self, kind: ReferenceKind, segments: &[Node<'_>]) {
        let Some(last) = segments.last() else {
            return;
        };
        let to_name = join(segments, self.source);
        if matches!(to_name.as_str(), "self" | "Self" | "_") {
            return;
        }
        let (row, col) = self.columns.node_start(last);
        self.refs.push(Reference {
            macro_mask: 0,
            from_file: self.file_path.to_string(),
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

    /// The type a member is reached through: `blood.Sigs` of
    /// `blood.Sigs.push_instance`, `Option` of `Option.Some`. Returns whether
    /// there is one.
    fn push_scope(&mut self, segments: &[Node<'_>]) -> bool {
        let Some(owners) = segments.len().checked_sub(1) else {
            return false;
        };
        let Some(last_type) = segments[..owners].iter().rposition(|segment| {
            node_text_lossy(segment, self.source).starts_with(|c: char| c.is_ascii_uppercase())
        }) else {
            return false;
        };
        let scope = &segments[..=last_type];
        if let [only] = scope
            && is_type_parameter(*only, &node_text_lossy(only, self.source), self.source)
        {
            return false;
        }
        self.push(ReferenceKind::TypeHint, scope);
        true
    }

    /// Whether the function around `node` binds `name`. Scopes inside the
    /// function are not told apart, so a name bound anywhere in it counts.
    fn is_local(&mut self, node: Node<'_>, name: &str) -> bool {
        let mut function = None;
        let mut current = node.parent();
        while let Some(scope) = current {
            if matches!(scope.kind(), "fn_item" | "test_item" | "layer_item") {
                function = Some(scope);
                if scope.kind() != "fn_item" {
                    break;
                }
            }
            current = scope.parent();
        }
        let Some(function) = function else {
            return false;
        };
        let source = self.source;
        self.locals
            .entry(function.id())
            .or_insert_with(|| local_names(function, source))
            .contains(name)
    }

    /// Mark the row just pushed as not naming a namespace item.
    fn not_namespace_name(&mut self) {
        if let Some(row) = self.refs.last_mut() {
            row.macro_mask = BLOOD_NOT_NAMESPACE_NAME;
        }
    }

    fn call(&mut self, function: Node<'_>) {
        let Some(segments) = path_of(function) else {
            // A method on a call result or an index has no path to keep.
            if function.kind() == "member_expr"
                && let Some(property) = function.child_by_field_name("property")
                && is_name(&property)
            {
                self.push(ReferenceKind::Call, &[property]);
                self.not_namespace_name();
            }
            return;
        };
        if !in_pattern(function) {
            self.push(ReferenceKind::Call, &segments);
            if let [only] = segments.as_slice()
                && self.is_local(function, &node_text_lossy(only, self.source))
            {
                self.not_namespace_name();
            }
        }
        self.push_scope(&segments);
    }

    fn construct(&mut self, head: Node<'_>) {
        let Some(segments) = path_of(head) else {
            return;
        };
        if !in_pattern(head) {
            self.push(ReferenceKind::Instantiation, &segments);
            self.push_scope(&segments);
        } else if !self.push_scope(&segments) {
            self.push(ReferenceKind::TypeHint, &segments);
        }
    }

    fn type_path(&mut self, node: Node<'_>) {
        // The trait of an `impl` and the service of a layer have their own
        // patterns.
        if let Some(parent) = node.parent()
            && ((parent.kind() == "impl_item" && parent.child_by_field_name("trait") == Some(node))
                || (parent.kind() == "layer_item"
                    && parent
                        .children_by_field_name("service", &mut parent.walk())
                        .any(|service| service == node)))
        {
            return;
        }
        let Some(segments) = path_of(node) else {
            return;
        };
        if let [only] = segments.as_slice()
            && is_type_parameter(node, &node_text_lossy(only, self.source), self.source)
        {
            return;
        }
        self.push(ReferenceKind::TypeHint, &segments);
    }

    /// The paths of `needs { a.B, C }`, `fails { .. }`, or a bundle's list.
    fn brace_list(&mut self, list: Node<'_>) {
        let mut path: Vec<Node<'_>> = Vec::new();
        let mut dotted = false;
        for child in list.children(&mut list.walk()) {
            if child.is_extra() {
                continue;
            }
            if is_name(&child) {
                if !dotted {
                    self.push(ReferenceKind::TypeHint, &path);
                    path.clear();
                }
                path.push(child);
                dotted = false;
            } else {
                dotted = child.kind() == ".";
            }
        }
        self.push(ReferenceKind::TypeHint, &path);
    }

    /// A path read as a value: a constant, an enum variant, a service or layer
    /// named in `provide`, or a function passed along. Fields of locals have no
    /// type or constant in them and are left out.
    fn value(&mut self, node: Node<'_>) {
        if covered_by_parent(node) {
            return;
        }
        let Some(segments) = path_of(node) else {
            return;
        };
        let Some(last) = segments.last() else {
            return;
        };
        let last = node_text_lossy(last, self.source);
        let scoped = self.push_scope(&segments);
        let pattern = in_pattern(node);
        if is_constant_name(&last) {
            self.push(ReferenceKind::ValueUse, &segments);
        } else if scoped {
            if !pattern {
                self.push(ReferenceKind::ValueUse, &segments);
            }
        } else if names_a_type(&last)
            && !pattern
            && !(segments.len() == 1 && is_type_parameter(node, &last, self.source))
        {
            self.push(ReferenceKind::TypeHint, &segments);
        }
    }
}

/// Expand the captures of `blood_refs.scm`, given as (pattern index, node).
pub(crate) fn references<'tree>(
    captures: impl Iterator<Item = (usize, Node<'tree>)>,
    source: &[u8],
    file_path: &str,
) -> anyhow::Result<Vec<Reference>> {
    let mut rows = Rows {
        source,
        file_path,
        columns: crate::position::Utf8Columns::new(source),
        refs: Vec::new(),
        locals: HashMap::new(),
    };
    for (pattern, node) in captures {
        codesage_protocol::work::checkpoint()?;
        match pattern {
            0 | 1 => rows.call(node),
            2 => rows.construct(node),
            3 => rows.type_path(node),
            4 | 5 => {
                if let Some(segments) = path_of(node) {
                    rows.push(ReferenceKind::Inheritance, &segments);
                }
            }
            6 | 7 | 9 | 10 => rows.brace_list(node),
            8 => {
                if let Some(segments) = path_of(node) {
                    rows.push(ReferenceKind::TypeHint, &segments);
                }
            }
            // `(primary (path))` captures the path; its `primary` is the
            // expression the parent sees.
            11 => rows.value(node.parent().unwrap_or(node)),
            _ => rows.value(node),
        }
    }
    rows.refs.sort_by_key(|r| (r.line, r.col));
    Ok(rows.refs)
}
