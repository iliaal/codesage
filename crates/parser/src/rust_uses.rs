//! Rust names used without a call, and the declared receivers of method calls.
//!
//! One walk over the tree keeps a stack of lexical scopes, so a name is
//! recorded only when the file declares it, imports it, or could see it
//! through a glob. An imported name is recorded by the path its `use` spells
//! (`crate::de::Visitor`), which needs no rename or scope lookup later.

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use anyhow::Result;
use codesage_protocol::python::{
    MAX_RECEIVER_CANDIDATES, MAX_RECEIVER_SEGMENTS, PythonBindingTarget, PythonBindings,
    PythonClassBinding, PythonReferenceBinding,
};
use codesage_protocol::{Reference, ReferenceKind};
use tree_sitter::{Node, Tree};

use crate::parse::node_text_lossy;
use crate::position::Utf8Columns;
use crate::references::{RustFragments, RustStdMacroShadows, is_std_root};

/// `use` paths and type aliases followed for one name.
const MAX_FOLLOW: usize = 8;
/// Nesting of one receiver expression that is still typed.
const MAX_EXPRESSION_DEPTH: usize = 64;
/// Nesting of one written type, one `use` tree, and inline modules.
const MAX_NESTING: usize = 32;
/// Types and bounds one lookup of a type reads. Bounds that name each other
/// (`T: A<U, U>, U: A<T, T>`) would otherwise double the work at every step.
const MAX_TYPES: usize = 128;
/// Item lists one name lookup reads, for globs that import each other.
const MAX_LISTS: usize = 256;

/// A type as written, without references, lifetimes, and pointers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RustType {
    /// A path and the types among its last segment's arguments.
    Path(Vec<String>, Vec<RustType>),
    /// `dyn A + B` or `impl A + B`.
    Bounds(Vec<RustType>),
    /// A type argument no single name stands for.
    Unnamed,
}

/// The path of a slice or array type.
pub const SLICE: &str = "[]";

/// Whether method calls see through the standard type `name` to its first
/// type argument.
pub fn hands_out_argument(name: &str) -> bool {
    matches!(
        name,
        "Box"
            | "Rc"
            | "Arc"
            | "Cow"
            | "Pin"
            | "Ref"
            | "RefMut"
            | "MutexGuard"
            | "RwLockReadGuard"
            | "RwLockWriteGuard"
            | "LazyCell"
            | "LazyLock"
    )
}

/// The class row member that names what `impl Deref` dereferences to.
pub const DEREFERENCED: &str = "*";

/// The paths `#[derive(..)]` names.
fn derived(attribute: Node<'_>, source: &[u8]) -> Vec<Vec<String>> {
    let mut cursor = attribute.walk();
    let Some(attribute) = attribute
        .named_children(&mut cursor)
        .find(|node| node.kind() == "attribute")
    else {
        return Vec::new();
    };
    let mut cursor = attribute.walk();
    let Some(name) = attribute
        .named_children(&mut cursor)
        .find(|node| !node.is_extra())
    else {
        return Vec::new();
    };
    if name.kind() != "identifier" || node_text_lossy(&name, source) != "derive" {
        return Vec::new();
    }
    let Some(args) = attribute.child_by_field_name("arguments") else {
        return Vec::new();
    };
    if args.has_error() || args.child(0).map(|node| node.kind()) != Some("(") {
        return Vec::new();
    }

    // The attribute's token tree keeps punctuation and identifiers separate,
    // even with whitespace or comments between the path segments.
    let mut paths = Vec::new();
    let mut path = Vec::new();
    let mut needs_segment = true;
    let mut valid = true;
    let mut cursor = args.walk();
    for token in args.children(&mut cursor).filter(|node| !node.is_extra()) {
        match token.kind() {
            "(" => {}
            "," | ")" => {
                if valid && !needs_segment {
                    paths.push(std::mem::take(&mut path));
                } else {
                    path.clear();
                }
                needs_segment = true;
                valid = true;
            }
            "::" if !needs_segment => needs_segment = true,
            "::" if path.is_empty() => path.push(String::new()),
            // The token tree has separate kinds for names such as `str` and
            // `default`, which are valid path segments.
            "identifier" | "crate" | "self" | "super" | "primitive_type" | "default" | "union"
            | "gen"
                if needs_segment =>
            {
                path.push(identifier(token, source));
                needs_segment = false;
            }
            _ => valid = false,
        }
    }
    paths
}

/// Reads `text`, a type as it appears in source.
pub fn parse_rust_type(text: &str) -> Option<RustType> {
    let source = format!("type T = {text};");
    let mut parser = tree_sitter::Parser::new();
    parser
        .set_language(&crate::parse::ts_language(
            codesage_protocol::Language::Rust,
        ))
        .ok()?;
    let tree = parser.parse(&source, None)?;
    if tree.root_node().has_error() {
        return None;
    }
    let item = tree.root_node().named_child(0)?;
    rust_type(item.child_by_field_name("type")?, source.as_bytes())
}

fn rust_type(node: Node<'_>, source: &[u8]) -> Option<RustType> {
    nested_type(node, source, 0)
}

fn nested_type(mut node: Node<'_>, source: &[u8], depth: usize) -> Option<RustType> {
    if depth > MAX_NESTING {
        return None;
    }
    loop {
        node = match node.kind() {
            "reference_type" | "pointer_type" | "higher_ranked_trait_bound" => {
                node.child_by_field_name("type")?
            }
            // `_` leaves the type to inference.
            "type_identifier" if node.utf8_text(source) == Ok("_") => return None,
            "primitive_type" | "type_identifier" | "identifier" => {
                return Some(RustType::Path(vec![identifier(node, source)], Vec::new()));
            }
            "scoped_type_identifier" | "scoped_identifier" => {
                let path = path_segments(node, source, true)?;
                return Some(RustType::Path(path, Vec::new()));
            }
            "generic_type" | "generic_type_with_turbofish" => {
                let RustType::Path(path, _) =
                    nested_type(node.child_by_field_name("type")?, source, depth + 1)?
                else {
                    return None;
                };
                let arguments = node.child_by_field_name("type_arguments")?;
                let arguments = arguments
                    .named_children(&mut arguments.walk())
                    .filter(|argument| argument.kind() != "lifetime")
                    .map(|argument| {
                        nested_type(argument, source, depth + 1).unwrap_or(RustType::Unnamed)
                    })
                    .collect();
                return Some(RustType::Path(path, arguments));
            }
            "array_type" => {
                let element = node.child_by_field_name("element")?;
                return Some(RustType::Path(
                    vec![SLICE.to_string()],
                    vec![nested_type(element, source, depth + 1).unwrap_or(RustType::Unnamed)],
                ));
            }
            "dynamic_type" | "abstract_type" => {
                return match nested_type(node.child_by_field_name("trait")?, source, depth + 1)? {
                    bounds @ RustType::Bounds(_) => Some(bounds),
                    path => Some(RustType::Bounds(vec![path])),
                };
            }
            "bounded_type" | "trait_bounds" => {
                let mut bounds = Vec::new();
                for bound in node.named_children(&mut node.walk()) {
                    match nested_type(bound, source, depth + 1) {
                        Some(RustType::Bounds(inner)) => bounds.extend(inner),
                        Some(path) => bounds.push(path),
                        None => {}
                    }
                }
                return Some(RustType::Bounds(bounds));
            }
            _ => return None,
        };
    }
}

fn identifier(node: Node<'_>, source: &[u8]) -> String {
    let text = node_text_lossy(&node, source);
    match text.strip_prefix("r#") {
        Some(raw) => raw.to_string(),
        None => text,
    }
}

/// The segments of a path; a leading `::` gives an empty first segment.
/// `None` for `<T as Trait>::f` and, unless `generics` drops them, for
/// segments with type arguments.
fn path_segments(node: Node<'_>, source: &[u8], generics: bool) -> Option<Vec<String>> {
    let mut segments = Vec::new();
    let mut current = node;
    loop {
        match current.kind() {
            "identifier" | "type_identifier" | "primitive_type" | "crate" | "self" | "super" => {
                segments.push(identifier(current, source));
                break;
            }
            "scoped_identifier" | "scoped_type_identifier" => {
                segments.push(identifier(current.child_by_field_name("name")?, source));
                match current.child_by_field_name("path") {
                    Some(path) => current = path,
                    None => {
                        segments.push(String::new());
                        break;
                    }
                }
            }
            "generic_type" | "generic_type_with_turbofish" if generics => {
                current = current.child_by_field_name("type")?;
            }
            _ => return None,
        }
    }
    segments.reverse();
    Some(segments)
}

fn split(path: &str) -> Vec<String> {
    path.split("::")
        .map(|segment| {
            let segment = segment.trim();
            segment.strip_prefix("r#").unwrap_or(segment).to_string()
        })
        .collect()
}

fn capitalized(segment: &str) -> bool {
    segment.starts_with(char::is_uppercase)
}

/// Whether `segment`, a value, is spelled as a type or variant is rather than
/// as a constant or function.
fn spelled_as_type(segment: &str) -> bool {
    capitalized(segment)
        && (segment.chars().count() == 1 || segment.chars().any(char::is_lowercase))
}

#[derive(Debug, Default)]
struct TypeDecl {
    /// By name or index; a variant's own by `Variant.name` or `Variant.0`.
    fields: HashMap<String, RustType>,
    parameters: Vec<(String, Vec<RustType>)>,
    alias: Option<RustType>,
    variants: HashSet<String>,
}

impl TypeDecl {
    /// Keeps what the `cfg` twin `other` declares alike.
    fn agree(&mut self, other: &Self) {
        self.fields
            .retain(|name, ty| other.fields.get(name) == Some(ty));
        if self.alias != other.alias {
            self.alias = None;
        }
        self.variants.extend(other.variants.iter().cloned());
    }
}

/// What a module or block declares and imports.
#[derive(Debug, Default)]
struct Items {
    types: HashMap<String, Rc<TypeDecl>>,
    /// Constants and statics with their type, functions without one.
    values: HashMap<String, Option<RustType>>,
    /// Modules, inline ones with their index.
    modules: HashMap<String, Option<usize>>,
    uses: HashMap<String, Vec<String>>,
    globs: Vec<String>,
    renames: Vec<(String, String)>,
}

#[derive(Debug)]
struct Module {
    items: Rc<Items>,
    parent: Option<usize>,
    path: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Named {
    /// Declared in the file (a bare name) or reached by a path.
    Item(String),
    /// Only a glob import can supply it.
    Globbed(String),
    /// A standard library path, or a name nothing in the file supplies.
    Outside(String),
    /// A local variable, type parameter, or `Self`.
    Local,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Namespace {
    Type,
    Value,
}

/// The declared type of an expression.
#[derive(Debug, Clone, Default)]
struct Typed {
    /// `(module, dotted path)` alternatives, as
    /// [`PythonBindingTarget::receiver`] takes them.
    paths: Vec<(Option<String>, String)>,
    /// The type arguments, when the type is written out.
    arguments: Vec<Option<Typed>>,
    /// The pointer around the type, when a glob may supply a project type of
    /// that name instead.
    pointer: Option<String>,
}

impl Typed {
    fn path(module: Option<String>, name: String) -> Self {
        Self {
            paths: vec![(module, name)],
            arguments: Vec::new(),
            pointer: None,
        }
    }

    /// `None` for a path longer than the walk follows, so a chain of calls
    /// costs no more to store than the walk can use.
    fn then(&self, segment: &str) -> Option<Self> {
        let fits = |path: &str| path.matches('.').count() < MAX_RECEIVER_SEGMENTS;
        (!self.paths.is_empty() && self.paths.iter().all(|(_, path)| fits(path))).then(|| Self {
            paths: self
                .paths
                .iter()
                .map(|(module, path)| (module.clone(), format!("{path}.{segment}")))
                .collect(),
            arguments: Vec::new(),
            pointer: None,
        })
    }

    fn argument(&self) -> Option<Self> {
        self.arguments.first()?.clone()
    }

    /// What `?`, `unwrap`, and `expect` leave of a `Result` or `Option`.
    fn unwrapped(&self) -> Option<Self> {
        if !self.arguments.is_empty() {
            return self.argument();
        }
        (!self.paths.is_empty() && self.paths.iter().all(|(_, path)| path.ends_with("()"))).then(
            || Self {
                paths: self
                    .paths
                    .iter()
                    .map(|(module, path)| (module.clone(), format!("{path}[0]")))
                    .collect(),
                arguments: Vec::new(),
                pointer: None,
            },
        )
    }

    /// `name` around `argument`, which may be unknown.
    fn wrapped(name: &str, argument: Option<Self>) -> Self {
        Self {
            paths: vec![(None, name.to_string())],
            arguments: vec![argument],
            pointer: None,
        }
    }

    /// `name` around the same type argument.
    fn rewrapped(&self, name: &str) -> Option<Self> {
        Some(Self::wrapped(name, self.argument()))
    }

    /// The result of a standard library method that hands out the type
    /// argument of the container `leaf` it is called on.
    fn contained(&self, leaf: &str, method: &str) -> Option<Self> {
        match (leaf, method) {
            (
                "Option" | "Result",
                "as_ref" | "as_mut" | "as_deref" | "as_deref_mut" | "take" | "cloned" | "copied"
                | "or" | "or_else" | "filter" | "map_err" | "inspect",
            ) => self.rewrapped(leaf),
            ("Result", "ok") | ("Option", "ok_or" | "ok_or_else") => self.rewrapped(leaf),
            (
                "Option" | "Result",
                "unwrap" | "expect" | "unwrap_or" | "unwrap_or_else" | "unwrap_or_default",
            )
            | ("RefCell" | "Cell", "borrow" | "borrow_mut" | "get_mut" | "into_inner") => {
                self.argument()
            }
            ("Mutex" | "RwLock", "lock" | "read" | "write" | "into_inner" | "get_mut") => {
                self.rewrapped("Result")
            }
            ("HashMap" | "BTreeMap", "get" | "get_mut" | "remove") => {
                Some(Self::wrapped("Option", self.arguments.get(1)?.clone()))
            }
            ("HashMap" | "BTreeMap", "values" | "values_mut" | "into_values") => {
                Some(Self::wrapped("Iterator", self.arguments.get(1)?.clone()))
            }
            (SLICE | "Vec" | "VecDeque", "iter" | "iter_mut" | "into_iter" | "drain")
            | (
                "Iterator",
                "cloned" | "copied" | "rev" | "skip" | "take" | "filter" | "by_ref" | "peekable",
            ) => self.rewrapped("Iterator"),
            (SLICE | "Vec" | "VecDeque", "first" | "last" | "first_mut" | "last_mut" | "pop")
            | ("VecDeque", "front" | "back" | "pop_front" | "pop_back")
            | ("Iterator", "next" | "last" | "find") => self.rewrapped("Option"),
            (_, "clone") => Some(self.clone()),
            _ => None,
        }
    }
}

/// Where a declaration's own types are read: its module, its type
/// parameters, and what they stand for.
#[derive(Clone, Copy)]
struct Declared<'a> {
    module: usize,
    declaration: &'a TypeDecl,
    arguments: &'a [Option<Typed>],
}

#[derive(Debug, Default)]
struct Scope {
    module: Option<usize>,
    block: Option<Rc<Items>>,
    /// Items written inside a function body do not see its variables and
    /// type parameters.
    barrier: bool,
    variables: HashMap<String, Option<Typed>>,
    parameters: HashMap<String, Vec<RustType>>,
    self_type: Option<Typed>,
}

struct Frame<'tree> {
    node: Node<'tree>,
    field: Option<&'tree str>,
    scoped: bool,
    pattern: bool,
}

/// Where a macro argument parsed on its own sits in the source around it.
struct Origin {
    row: u32,
    column: u32,
    prefix: u32,
    mask: u16,
}

struct Walker<'a> {
    file: &'a str,
    modules: Vec<Module>,
    scopes: Vec<Scope>,
    origins: Vec<Origin>,
    refs: Vec<Reference>,
    bindings: PythonBindings,
    fragments: RustFragments,
    /// Types by name over all modules; `None` when two declare the name.
    declared: HashMap<String, Option<(usize, Rc<TypeDecl>)>>,
    /// Constants, statics, and functions by name over all modules, with the
    /// first written type and its module.
    values: HashMap<String, Option<(usize, RustType)>>,
    /// Traits the attributes just read derive for the next item.
    derives: Vec<Vec<String>>,
    types_read: Cell<usize>,
    lists_read: Cell<usize>,
}

/// The type and value uses in `tree`, and the bindings of its method calls.
pub(crate) fn rust_uses(
    tree: &Tree,
    source: &[u8],
    file: &str,
    shadows: &RustStdMacroShadows,
) -> Result<(Vec<Reference>, PythonBindings)> {
    let mut walker = Walker {
        file,
        modules: Vec::new(),
        scopes: Vec::new(),
        origins: Vec::new(),
        refs: Vec::new(),
        bindings: PythonBindings::default(),
        fragments: RustFragments::new()?,
        declared: HashMap::new(),
        values: HashMap::new(),
        derives: Vec::new(),
        types_read: Cell::new(0),
        lists_read: Cell::new(0),
    };
    walker.add_module(tree.root_node(), source, None, Vec::new());
    walker.scopes.push(Scope {
        module: Some(0),
        ..Scope::default()
    });
    walker.exports();
    walker.walk(tree.root_node(), source, shadows, 0)?;
    let mut seen = HashSet::new();
    walker
        .bindings
        .references
        .retain(|row| seen.insert((row.to_name.clone(), row.line, row.col)));
    let mut seen = HashSet::new();
    walker.bindings.classes.retain(|row| {
        seen.insert((
            row.qualified_class.clone(),
            row.name.clone(),
            row.definition_line,
        ))
    });
    Ok((walker.refs, walker.bindings))
}

/// `crate::a::B` as `(Some("crate::a"), "B")`.
fn parent_and_leaf(path: &str) -> (Option<String>, String) {
    match path.rsplit_once("::") {
        Some((module, leaf)) => (Some(module.to_string()), leaf.to_string()),
        None => (None, path.to_string()),
    }
}

fn target(path: &str) -> PythonBindingTarget {
    let (module, name) = parent_and_leaf(path);
    PythonBindingTarget {
        module,
        name,
        ..Default::default()
    }
}

fn type_parameters(item: Node<'_>, source: &[u8]) -> Vec<(String, Vec<RustType>)> {
    let bounds = |node: Option<Node<'_>>| match node.and_then(|node| rust_type(node, source)) {
        Some(RustType::Bounds(bounds)) => bounds,
        _ => Vec::new(),
    };
    let mut parameters: Vec<(String, Vec<RustType>)> = Vec::new();
    if let Some(list) = item.child_by_field_name("type_parameters") {
        for parameter in list.named_children(&mut list.walk()) {
            if matches!(parameter.kind(), "type_parameter" | "const_parameter")
                && let Some(name) = parameter.child_by_field_name("name")
            {
                parameters.push((
                    identifier(name, source),
                    bounds(parameter.child_by_field_name("bounds")),
                ));
            }
        }
    }
    let mut cursor = item.walk();
    for clause in item
        .named_children(&mut cursor)
        .filter(|child| child.kind() == "where_clause")
    {
        for predicate in clause.named_children(&mut clause.walk()) {
            let Some(left) = predicate
                .child_by_field_name("left")
                .filter(|left| left.kind() == "type_identifier")
            else {
                continue;
            };
            let name = identifier(left, source);
            let more = bounds(predicate.child_by_field_name("bounds"));
            match parameters.iter_mut().find(|(known, _)| *known == name) {
                Some((_, known)) => known.extend(more),
                // A bound on a parameter of an enclosing item.
                None => parameters.push((name, more)),
            }
        }
    }
    parameters
}

fn type_declaration(item: Node<'_>, source: &[u8]) -> TypeDecl {
    let mut declaration = TypeDecl {
        parameters: type_parameters(item, source),
        ..TypeDecl::default()
    };
    if item.kind() == "type_item" {
        declaration.alias = item
            .child_by_field_name("type")
            .and_then(|node| rust_type(node, source));
        return declaration;
    }
    let Some(body) = item.child_by_field_name("body") else {
        return declaration;
    };
    if body.kind() != "enum_variant_list" {
        fields(body, "", source, &mut declaration.fields);
        return declaration;
    }
    for variant in body.named_children(&mut body.walk()) {
        let Some(name) = variant.child_by_field_name("name") else {
            continue;
        };
        let name = identifier(name, source);
        if let Some(body) = variant.child_by_field_name("body") {
            fields(body, &format!("{name}."), source, &mut declaration.fields);
        }
        declaration.variants.insert(name);
    }
    declaration
}

fn fields(body: Node<'_>, prefix: &str, source: &[u8], fields: &mut HashMap<String, RustType>) {
    let mut cursor = body.walk();
    match body.kind() {
        "field_declaration_list" => {
            for field in body.named_children(&mut cursor) {
                if let Some(name) = field.child_by_field_name("name")
                    && let Some(ty) = field
                        .child_by_field_name("type")
                        .and_then(|node| rust_type(node, source))
                {
                    fields.insert(format!("{prefix}{}", identifier(name, source)), ty);
                }
            }
        }
        "ordered_field_declaration_list" => {
            for (index, ty) in body.children_by_field_name("type", &mut cursor).enumerate() {
                if let Some(ty) = rust_type(ty, source) {
                    fields.insert(format!("{prefix}{index}"), ty);
                }
            }
        }
        _ => {}
    }
}

/// Records what one `use` tree below `prefix` binds.
fn use_tree(node: Node<'_>, prefix: &str, source: &[u8], items: &mut Items, depth: usize) {
    if depth > MAX_NESTING {
        return;
    }
    let join = |path: &str| {
        if prefix.is_empty() {
            path.to_string()
        } else if path == "self" {
            prefix.to_string()
        } else {
            format!("{prefix}::{path}")
        }
    };
    let text = |node: Node<'_>| split(&node_text_lossy(&node, source)).join("::");
    match node.kind() {
        "identifier" | "scoped_identifier" | "self" | "crate" | "super" => {
            let path = join(&text(node));
            let name = path.rsplit("::").next().unwrap_or_default().to_string();
            if !matches!(name.as_str(), "self" | "crate" | "super" | "") {
                if node.kind() == "self" {
                    // `use a::{self}` leaves no import row for `a`.
                    items.renames.push((name.clone(), path.clone()));
                }
                add_use(items, name, path);
            }
        }
        "use_as_clause" => {
            if let Some(path) = node.child_by_field_name("path")
                && let Some(alias) = node.child_by_field_name("alias")
            {
                let (name, path) = (identifier(alias, source), join(&text(path)));
                if name != "_" {
                    items.renames.push((name.clone(), path.clone()));
                    add_use(items, name, path);
                }
            }
        }
        "scoped_use_list" => {
            let path = node
                .child_by_field_name("path")
                .map_or_else(|| prefix.to_string(), |path| join(&text(path)));
            if let Some(list) = node.child_by_field_name("list") {
                use_tree(list, &path, source, items, depth + 1);
            }
        }
        "use_list" => {
            for child in node.named_children(&mut node.walk()) {
                use_tree(child, prefix, source, items, depth + 1);
            }
        }
        "use_wildcard" => {
            let path = node
                .named_child(0)
                .map_or_else(|| prefix.to_string(), |path| join(&text(path)));
            if !path.is_empty() {
                items.globs.push(path);
            }
        }
        _ => {}
    }
}

fn add_use(items: &mut Items, name: String, path: String) {
    let paths = items.uses.entry(name).or_default();
    if !paths.contains(&path) {
        paths.push(path);
    }
}

impl Walker<'_> {
    fn add_module(
        &mut self,
        body: Node<'_>,
        source: &[u8],
        parent: Option<usize>,
        path: Vec<String>,
    ) -> usize {
        let index = self.modules.len();
        self.modules.push(Module {
            items: Rc::new(Items::default()),
            parent,
            path,
        });
        let items = self.items(body, source, Some(index));
        for (name, declaration) in &items.types {
            self.declared
                .entry(name.clone())
                .and_modify(|declared| *declared = None)
                .or_insert_with(|| Some((index, Rc::clone(declaration))));
        }
        for (name, ty) in &items.values {
            let value = self.values.entry(name.clone()).or_default();
            if value.is_none() {
                *value = ty.clone().map(|ty| (index, ty));
            }
        }
        self.modules[index].items = Rc::new(items);
        index
    }

    /// The items directly in `body`; `module` is set when it is a module's.
    fn items(&mut self, body: Node<'_>, source: &[u8], module: Option<usize>) -> Items {
        let mut items = Items::default();
        let mut pending: Vec<Node<'_>> = body.named_children(&mut body.walk()).collect();
        pending.reverse();
        while let Some(item) = pending.pop() {
            let name = item
                .child_by_field_name("name")
                .map(|name| identifier(name, source));
            match (item.kind(), name) {
                (
                    "struct_item" | "enum_item" | "union_item" | "type_item" | "trait_item",
                    Some(name),
                ) => {
                    let mut declaration = type_declaration(item, source);
                    if let Some(twin) = items.types.get(&name) {
                        declaration.agree(twin);
                    }
                    items.types.insert(name, Rc::new(declaration));
                }
                // Anonymous constants still have their initializers visited,
                // but introduce no name in the enclosing value namespace.
                ("const_item", Some(name)) if name == "_" => {}
                ("const_item" | "static_item", Some(name)) => {
                    let ty = item
                        .child_by_field_name("type")
                        .and_then(|node| rust_type(node, source));
                    let twin = items.values.get(&name).is_none_or(|twin| *twin == ty);
                    items.values.insert(name, ty.filter(|_| twin));
                }
                ("function_item" | "function_signature_item", Some(name)) => {
                    items.values.insert(name, None);
                }
                ("mod_item", Some(name)) => {
                    let inline = match (item.child_by_field_name("body"), module) {
                        (Some(body), Some(parent))
                            if self.modules[parent].path.len() < MAX_NESTING =>
                        {
                            let mut path = self.modules[parent].path.clone();
                            path.push(name.clone());
                            Some(self.add_module(body, source, Some(parent), path))
                        }
                        _ => None,
                    };
                    items.modules.insert(name, inline);
                }
                ("extern_crate_declaration", Some(name)) => {
                    if let Some(alias) = item.child_by_field_name("alias") {
                        let alias = identifier(alias, source);
                        items.renames.push((alias.clone(), format!("::{name}")));
                        add_use(&mut items, alias, format!("::{name}"));
                    }
                }
                ("use_declaration", _) => {
                    if let Some(argument) = item.child_by_field_name("argument") {
                        use_tree(argument, "", source, &mut items, 0);
                    }
                }
                ("foreign_mod_item", _) => {
                    if let Some(body) = item.child_by_field_name("body") {
                        pending.extend(body.named_children(&mut body.walk()));
                    }
                }
                _ => {}
            }
        }
        items
    }

    /// What other files read through this one: its renamed imports, its type
    /// aliases, and the types of its structs' fields as `Type.field`.
    fn exports(&mut self) {
        let items = Rc::clone(&self.modules[0].items);
        let mut exports: Vec<(String, String)> = Vec::new();
        for (name, path) in &items.renames {
            if let Named::Item(path) = self.follow(0, &split(path), Namespace::Type, name, 0) {
                exports.push((name.clone(), path));
            }
        }
        for (name, declaration) in &items.types {
            if let Some(RustType::Path(path, _)) = &declaration.alias
                && let Named::Item(path) | Named::Globbed(path) | Named::Outside(path) =
                    self.in_module(0, path, Namespace::Type, false, 0)
            {
                exports.push((name.clone(), path));
            }
            let declared = Declared {
                module: 0,
                declaration,
                arguments: &[],
            };
            for (field, ty) in &declaration.fields {
                if let Some(ty) = self.typed(ty, Some(declared), 0)
                    && let [(module, path)] = ty.paths.as_slice()
                    && !field.contains('.')
                {
                    let path = match module {
                        Some(module) => format!("{module}::{path}"),
                        None => path.clone(),
                    };
                    exports.push((format!("{name}.{field}"), path));
                }
            }
        }
        exports.sort();
        exports.dedup();
        // Under `cfg`, one name may stand for two paths, which decides nothing.
        let mut paths: HashMap<String, usize> = HashMap::new();
        for (name, _) in &exports {
            *paths.entry(name.clone()).or_default() += 1;
        }
        self.bindings.exports = exports
            .into_iter()
            .filter(|(name, _)| paths[name] == 1)
            .map(|(name, path)| (name, target(&path)))
            .collect();
    }

    /// What `segments` names where the walk stands.
    fn lookup(&self, segments: &[String], namespace: Namespace) -> Named {
        let mut open = false;
        let mut hidden = false;
        let head = segments[0].as_str();
        if head == "Self" {
            return Named::Local;
        }
        for scope in self.scopes.iter().rev() {
            if !hidden
                && (scope.parameters.contains_key(head)
                    || namespace == Namespace::Value
                        && segments.len() == 1
                        && scope.variables.contains_key(head))
            {
                return Named::Local;
            }
            hidden |= scope.barrier;
            let module = self.enclosing_module(scope);
            if let Some(items) = &scope.block
                && !matches!(head, "" | "crate" | "self" | "super")
            {
                if let Some(named) = self.in_items(items, module, segments, namespace, "", 0) {
                    return named;
                }
                let (found, more) = self.through_globs(items, module, segments, namespace, 0);
                if let Some(named) = found {
                    return named;
                }
                open |= more;
            }
            if scope.module.is_some() {
                return self.in_module(module, segments, namespace, open, 0);
            }
        }
        Named::Outside(segments.join("::"))
    }

    fn enclosing_module(&self, scope: &Scope) -> usize {
        scope.module.unwrap_or_else(|| {
            self.scopes
                .iter()
                .rev()
                .find_map(|scope| scope.module)
                .unwrap_or(0)
        })
    }

    fn in_module(
        &self,
        module: usize,
        segments: &[String],
        namespace: Namespace,
        open: bool,
        depth: usize,
    ) -> Named {
        match segments[0].as_str() {
            "" => return self.crate_path(&segments[1..]),
            "crate" => return Named::Item(segments.join("::")),
            "self" | "super" => return self.relative(module, segments, namespace, depth),
            _ => {}
        }
        let items = Rc::clone(&self.modules[module].items);
        if let Some(named) = self.in_items(&items, module, segments, namespace, "", depth) {
            return named;
        }
        let (found, more) = self.through_globs(&items, module, segments, namespace, depth);
        if let Some(named) = found {
            return named;
        }
        if open || more {
            Named::Globbed(segments.join("::"))
        } else if segments.len() > 1 && !capitalized(&segments[0]) {
            self.crate_path(segments)
        } else {
            Named::Outside(segments.join("::"))
        }
    }

    /// A path whose first segment is a crate.
    fn crate_path(&self, segments: &[String]) -> Named {
        let path = segments.join("::");
        match segments.first() {
            Some(name) if is_std_root(name) || name == "proc_macro" => Named::Outside(path),
            Some(_) => Named::Item(path),
            None => Named::Local,
        }
    }

    /// A `self::` or `super::` path, read in the inline module it reaches.
    fn relative(
        &self,
        mut module: usize,
        segments: &[String],
        namespace: Namespace,
        depth: usize,
    ) -> Named {
        let mut rest = segments;
        while let Some(first) = rest.first() {
            match first.as_str() {
                "self" => {}
                "super" => match self.modules[module].parent {
                    Some(parent) => module = parent,
                    None => return Named::Item(rest.join("::")),
                },
                _ => break,
            }
            rest = &rest[1..];
        }
        if rest.is_empty() {
            return Named::Local;
        }
        if depth < MAX_FOLLOW {
            let items = Rc::clone(&self.modules[module].items);
            if let Some(named) = self.in_items(&items, module, rest, namespace, "", depth + 1) {
                return named;
            }
            if let (Some(named), _) = self.through_globs(&items, module, rest, namespace, depth + 1)
            {
                return named;
            }
        }
        Named::Item(self.path_in_file(module, rest))
    }

    /// `segments` below `module` as a path the whole file reads alike.
    fn path_in_file(&self, module: usize, segments: &[String]) -> String {
        std::iter::once("self")
            .chain(self.modules[module].path.iter().map(String::as_str))
            .chain(segments.iter().map(String::as_str))
            .collect::<Vec<_>>()
            .join("::")
    }

    /// `skip` names a `use` binding whose own path is being read.
    fn in_items(
        &self,
        items: &Items,
        module: usize,
        segments: &[String],
        namespace: Namespace,
        skip: &str,
        depth: usize,
    ) -> Option<Named> {
        if !Self::spend(&self.lists_read, depth, MAX_LISTS) {
            return Some(Named::Globbed(segments.join("::")));
        }
        let head = segments[0].as_str();
        if items.types.contains_key(head)
            || namespace == Namespace::Value
                && segments.len() == 1
                && items.values.contains_key(head)
        {
            return Some(Named::Item(segments.join("::")));
        }
        if segments.len() > 1
            && let Some(inline) = items.modules.get(head)
        {
            return Some(match inline {
                Some(inner) if depth < MAX_FOLLOW => {
                    let rest = &segments[1..];
                    let inner_items = Rc::clone(&self.modules[*inner].items);
                    self.in_items(&inner_items, *inner, rest, namespace, "", depth + 1)
                        .or_else(|| {
                            self.through_globs(&inner_items, *inner, rest, namespace, depth + 1)
                                .0
                        })
                        .unwrap_or_else(|| Named::Item(self.path_in_file(*inner, rest)))
                }
                _ => Named::Item(self.path_in_file(module, segments)),
            });
        }
        if head == skip {
            return None;
        }
        let paths = items.uses.get(head)?;
        let mut named: Vec<Named> = Vec::new();
        for path in paths {
            let mut path = split(path);
            path.extend_from_slice(&segments[1..]);
            let found = self.follow(module, &path, namespace, head, depth + 1);
            if !named.contains(&found) {
                named.push(found);
            }
        }
        if named.len() > 1 {
            // `cfg` variants, or one name in two namespaces.
            named.retain(|named| !matches!(named, Named::Outside(_)));
        }
        match named.len() {
            1 => named.pop(),
            _ => Some(Named::Globbed(segments.join("::"))),
        }
    }

    /// Reads the path of the `use` binding `name` in `module`.
    fn follow(
        &self,
        module: usize,
        path: &[String],
        namespace: Namespace,
        name: &str,
        depth: usize,
    ) -> Named {
        match path[0].as_str() {
            "" => return self.crate_path(&path[1..]),
            "crate" => return Named::Item(path.join("::")),
            "self" | "super" => return self.relative(module, path, namespace, depth),
            _ => {}
        }
        if depth < MAX_FOLLOW && path.len() > 1 {
            let items = Rc::clone(&self.modules[module].items);
            if let Some(named) = self.in_items(&items, module, path, namespace, name, depth) {
                return named;
            }
        }
        self.crate_path(path)
    }

    /// What the globs among `items` supply from modules and enums of this
    /// file, and whether another glob could supply it.
    fn through_globs(
        &self,
        items: &Items,
        module: usize,
        segments: &[String],
        namespace: Namespace,
        depth: usize,
    ) -> (Option<Named>, bool) {
        let mut open = false;
        if depth >= MAX_FOLLOW || !Self::spend(&self.lists_read, depth, MAX_LISTS) {
            return (None, !items.globs.is_empty());
        }
        for glob in &items.globs {
            let path = split(glob);
            match self.module_or_enum(module, &path) {
                Some(Ok(inner)) if inner != module => {
                    let inner_items = Rc::clone(&self.modules[inner].items);
                    if let Some(named) =
                        self.in_items(&inner_items, inner, segments, namespace, "", depth + 1)
                    {
                        return (Some(named), open);
                    }
                    let (found, more) =
                        self.through_globs(&inner_items, inner, segments, namespace, depth + 1);
                    if found.is_some() {
                        return (found, open);
                    }
                    open |= more;
                }
                Some(Ok(_)) => {}
                Some(Err(declaration)) => {
                    if declaration.variants.contains(&segments[0]) {
                        return (Some(Named::Local), open);
                    }
                }
                None => {
                    open |= !matches!(
                        self.follow(module, &path, Namespace::Type, "", depth + 1),
                        Named::Outside(_)
                    );
                }
            }
        }
        (None, open)
    }

    /// The inline module or same-file enum a glob's path names.
    fn module_or_enum(
        &self,
        mut module: usize,
        path: &[String],
    ) -> Option<Result<usize, Rc<TypeDecl>>> {
        for (index, segment) in path.iter().enumerate() {
            match segment.as_str() {
                "self" => {}
                "super" => module = self.modules[module].parent?,
                name => {
                    let items = &self.modules[module].items;
                    if index + 1 == path.len()
                        && let Some(declaration) = items.types.get(name)
                    {
                        return Some(Err(Rc::clone(declaration)));
                    }
                    module = (*items.modules.get(name)?)?;
                }
            }
        }
        Some(Ok(module))
    }

    /// Counts one step of a lookup that started at `depth` zero; false once
    /// it has taken `limit`.
    fn spend(steps: &Cell<usize>, depth: usize, limit: usize) -> bool {
        steps.set(if depth == 0 { 1 } else { steps.get() + 1 });
        steps.get() <= limit
    }

    fn scope(&mut self) -> &mut Scope {
        self.scopes.last_mut().expect("the file scope stays open")
    }

    fn walk(
        &mut self,
        root: Node<'_>,
        source: &[u8],
        shadows: &RustStdMacroShadows,
        depth: usize,
    ) -> Result<()> {
        let mut columns = Utf8Columns::new(source);
        let mut cursor = root.walk();
        let mut frames: Vec<Frame<'_>> = Vec::new();
        let mut visited = 0usize;
        loop {
            visited += 1;
            if visited.is_multiple_of(1024) {
                codesage_protocol::work::checkpoint()?;
            }
            let node = cursor.node();
            let field = if frames.is_empty() {
                None
            } else {
                cursor.field_name()
            };
            let open = self.scopes.len();
            if node.kind() == "macro_invocation" {
                self.macro_arguments(node, source, shadows, depth)?;
            }
            let descend = self.enter(node, field, &frames, source, &mut columns);
            let pattern = match (field, node.kind()) {
                (Some("pattern"), _) | (_, "closure_parameters") => true,
                (Some("condition" | "type" | "value"), _) => false,
                _ => frames.last().is_some_and(|frame| frame.pattern),
            };
            frames.push(Frame {
                node,
                field,
                scoped: self.scopes.len() > open,
                pattern,
            });
            if descend && cursor.goto_first_child() {
                continue;
            }
            loop {
                let Some(frame) = frames.pop() else {
                    return Ok(());
                };
                if frame.scoped {
                    self.scopes.pop();
                }
                self.leave(frame.node, source);
                if frames.is_empty() {
                    return Ok(());
                }
                if cursor.goto_next_sibling() {
                    break;
                }
                cursor.goto_parent();
            }
        }
    }

    fn macro_arguments(
        &mut self,
        invocation: Node<'_>,
        source: &[u8],
        shadows: &RustStdMacroShadows,
        depth: usize,
    ) -> Result<()> {
        // A format string names nothing by itself.
        let named = |fragment: &[u8]| {
            !fragment.starts_with(b"\"") && fragment.iter().any(u8::is_ascii_alphabetic)
        };
        for fragment in self
            .fragments
            .parse(invocation, source, shadows, depth, named)?
        {
            self.origins.push(Origin {
                row: fragment.row,
                column: fragment.column,
                prefix: fragment.prefix,
                mask: fragment.mask,
            });
            self.scopes.push(Scope::default());
            let inner = fragment.shadows(shadows);
            let result = match fragment.expression() {
                Some(expression) => self.walk(expression, &fragment.source, &inner, depth + 1),
                None => Ok(()),
            };
            self.scopes.pop();
            self.origins.pop();
            result?;
        }
        Ok(())
    }

    /// Opens `node`'s scope and records what it uses; whether to visit its
    /// children.
    fn enter<'tree>(
        &mut self,
        node: Node<'tree>,
        field: Option<&'tree str>,
        frames: &[Frame<'tree>],
        source: &[u8],
        columns: &mut Utf8Columns<'_>,
    ) -> bool {
        if field == Some("body")
            && let Some(parent) = frames.last()
            && parent.node.kind() == "for_expression"
            && let Some(pattern) = parent.node.child_by_field_name("pattern")
        {
            let ty = parent
                .node
                .child_by_field_name("value")
                .and_then(|value| self.expression(value, source, 0))
                .filter(|ty| {
                    matches!(
                        self.outside(ty),
                        Some(SLICE | "Vec" | "VecDeque" | "Iterator" | "Option")
                    )
                })
                .and_then(|ty| ty.argument());
            self.bind(pattern, ty, source);
        }
        match node.kind() {
            "attribute_item" => {
                self.derives.extend(derived(node, source));
                return false;
            }
            "macro_definition" => {
                self.macro_implementations(node, source);
                return false;
            }
            "struct_item" | "enum_item" | "union_item" => {
                let derives = std::mem::take(&mut self.derives);
                if let Some(name) = node.child_by_field_name("name") {
                    let name = identifier(name, source);
                    for path in derives {
                        let bound = RustType::Path(path, Vec::new());
                        self.implements(&name, &name, &bound, node);
                    }
                }
                self.open_item(node, source);
            }
            "use_declaration"
            | "extern_crate_declaration"
            | "inner_attribute_item"
            | "macro_invocation"
            | "visibility_modifier"
            | "line_comment"
            | "block_comment"
            | "string_literal"
            | "lifetime"
            | "label" => return false,
            "mod_item" => {
                let (Some(name), Some(body)) = (
                    node.child_by_field_name("name"),
                    node.child_by_field_name("body"),
                ) else {
                    return false;
                };
                let name = identifier(name, source);
                let parent = self.enclosing_module(&Scope::default());
                let known = self.modules[parent].items.modules.get(&name).copied();
                let module = match known.flatten() {
                    Some(module) => module,
                    None => {
                        let mut path = self.modules[parent].path.clone();
                        path.push(name);
                        self.add_module(body, source, Some(parent), path)
                    }
                };
                self.scopes.push(Scope {
                    module: Some(module),
                    ..Scope::default()
                });
            }
            "function_item" | "function_signature_item" => {
                self.open_item(node, source);
                let receiver = self.self_type();
                let Some(parameters) = node.child_by_field_name("parameters") else {
                    return true;
                };
                for parameter in parameters.named_children(&mut parameters.walk()) {
                    if parameter.kind() == "self_parameter" {
                        self.scope()
                            .variables
                            .insert("self".to_string(), receiver.clone());
                    } else if let Some(pattern) = parameter.child_by_field_name("pattern") {
                        let ty = self.annotation(parameter, source);
                        if pattern.kind() == "self" {
                            self.scope().variables.insert("self".to_string(), ty);
                        } else {
                            self.bind(pattern, ty, source);
                        }
                    }
                }
            }
            "impl_item" => {
                self.open_item(node, source);
                let ty = node
                    .child_by_field_name("type")
                    .and_then(|node| rust_type(node, source));
                if let Some(ty) = &ty {
                    self.implementation(node, ty, source);
                }
                let mut self_type = ty.as_ref().and_then(|ty| self.typed(ty, None, 0));
                if let Some(RustType::Path(path, _)) = &ty
                    && path.len() == 1
                    && self.bounds(&path[0]).is_some()
                    && let Some(implemented) = node
                        .child_by_field_name("trait")
                        .and_then(|node| rust_type(node, source))
                        .and_then(|ty| self.typed(&ty, None, 0))
                {
                    // In `impl<T: Bound> Trait for T`, `self` has both.
                    self_type
                        .get_or_insert_with(Typed::default)
                        .paths
                        .extend(implemented.paths);
                }
                self.scope().self_type = self_type;
            }
            "trait_item" => {
                self.open_item(node, source);
                if let Some(name) = node.child_by_field_name("name") {
                    let name = identifier(name, source);
                    if let Some(RustType::Bounds(bounds)) = node
                        .child_by_field_name("bounds")
                        .and_then(|bounds| rust_type(bounds, source))
                    {
                        for bound in &bounds {
                            self.implements(&name, &name, bound, node);
                        }
                    }
                    self.scope().self_type = Some(Typed::path(None, name));
                }
            }
            "type_item" | "associated_type" => {
                self.open_item(node, source);
            }
            "closure_expression" => {
                let element = self.closure_element(frames, source);
                self.scopes.push(Scope::default());
                if let Some(parameters) = node.child_by_field_name("parameters") {
                    let element = element.filter(|_| parameters.named_child_count() == 1);
                    for parameter in parameters.named_children(&mut parameters.walk()) {
                        match parameter.child_by_field_name("pattern") {
                            Some(pattern) if parameter.kind() == "parameter" => {
                                let ty = self.annotation(parameter, source);
                                self.bind(pattern, ty, source);
                            }
                            _ => self.bind(parameter, element.clone(), source),
                        }
                    }
                }
            }
            "block" => {
                let items = self.items(node, source, None);
                self.scopes.push(Scope {
                    block: Some(Rc::new(items)),
                    ..Scope::default()
                });
            }
            "if_expression" | "while_expression" | "for_expression" => {
                self.scopes.push(Scope::default());
            }
            "match_arm" => {
                self.scopes.push(Scope::default());
                if let Some(pattern) = node
                    .child_by_field_name("pattern")
                    .and_then(|pattern| pattern.named_child(0))
                {
                    let ty = frames
                        .iter()
                        .rev()
                        .nth(1)
                        .filter(|frame| frame.node.kind() == "match_expression")
                        .and_then(|frame| frame.node.child_by_field_name("value"))
                        .and_then(|value| self.expression(value, source, 0));
                    self.bind(pattern, ty, source);
                }
            }
            "call_expression" => self.method_call(node, source, columns),
            "identifier" | "type_identifier" | "scoped_identifier" | "scoped_type_identifier" => {
                self.name_use(node, field, frames, source, columns);
            }
            _ => {}
        }
        true
    }

    /// What an `Option` or iterator method passes to its closure, for the
    /// closure whose ancestors are `frames`.
    fn closure_element(&self, frames: &[Frame<'_>], source: &[u8]) -> Option<Typed> {
        let call = frames.iter().rev().nth(1)?.node;
        let function = (call.kind() == "call_expression")
            .then(|| call.child_by_field_name("function"))
            .flatten()?;
        let method = identifier(function.child_by_field_name("field")?, source);
        let passes = match method.as_str() {
            "map" | "map_or" | "map_or_else" | "and_then" | "is_some_and" | "is_ok_and"
            | "is_none_or" | "filter" | "inspect" => &["Option", "Result", "Iterator"][..],
            "any" | "all" | "find" | "position" | "for_each" | "filter_map" | "flat_map"
            | "find_map" | "take_while" | "skip_while" | "partition" | "max_by_key"
            | "min_by_key" => &["Iterator"][..],
            _ => return None,
        };
        let owner = self.expression(function.child_by_field_name("value")?, source, 0)?;
        passes
            .contains(&self.outside(&owner)?)
            .then(|| owner.argument())
            .flatten()
    }

    /// Opens the scope of an item with its type parameters.
    fn open_item(&mut self, item: Node<'_>, source: &[u8]) {
        let barrier = self
            .scopes
            .iter()
            .rev()
            .find(|scope| scope.module.is_some() || scope.block.is_some())
            .is_some_and(|scope| scope.block.is_some());
        self.scopes.push(Scope {
            barrier,
            parameters: type_parameters(item, source).into_iter().collect(),
            ..Scope::default()
        });
    }

    fn leave(&mut self, node: Node<'_>, source: &[u8]) {
        let field = |name| node.child_by_field_name(name);
        match node.kind() {
            "let_declaration" => {
                if let Some(pattern) = field("pattern") {
                    let ty = if field("type").is_some() {
                        self.annotation(node, source)
                    } else {
                        field("value").and_then(|value| self.expression(value, source, 0))
                    };
                    self.bind(pattern, ty, source);
                }
            }
            "let_condition" => {
                if let Some(pattern) = field("pattern") {
                    let ty = field("value").and_then(|value| self.expression(value, source, 0));
                    self.bind(pattern, ty, source);
                }
            }
            _ => {}
        }
    }

    fn annotation(&self, node: Node<'_>, source: &[u8]) -> Option<Typed> {
        let ty = rust_type(node.child_by_field_name("type")?, source)?;
        self.typed(&ty, None, 0)
    }

    /// Adds the variables `pattern` introduces to the innermost scope. A plain
    /// name takes the type `ty`, one inside `Some` or `Ok` its type argument,
    /// and a field of a type the file declares the field's type.
    fn bind(&mut self, pattern: Node<'_>, ty: Option<Typed>, source: &[u8]) {
        let mut pending = vec![(pattern, ty)];
        while let Some((node, ty)) = pending.pop() {
            match node.kind() {
                "identifier" | "shorthand_field_identifier" => {
                    let name = identifier(node, source);
                    if !capitalized(&name) {
                        self.scope().variables.insert(name, ty);
                    }
                }
                "mut_pattern" | "ref_pattern" | "reference_pattern" => {
                    if let Some(inner) = node
                        .named_children(&mut node.walk())
                        .find(|child| child.kind() != "mutable_specifier")
                    {
                        pending.push((inner, ty));
                    }
                }
                "tuple_struct_pattern" | "struct_pattern" => {
                    let constructor = node.child_by_field_name("type");
                    let path = constructor.and_then(|node| path_segments(node, source, true));
                    let wrapped = match path.as_deref() {
                        Some([name]) if matches!(name.as_str(), "Some" | "Ok") => {
                            ty.as_ref().and_then(Typed::unwrapped)
                        }
                        _ => None,
                    };
                    let mut cursor = node.walk();
                    let parts = node
                        .named_children(&mut cursor)
                        .filter(|child| Some(child.id()) != constructor.map(|node| node.id()));
                    for (index, part) in parts.enumerate() {
                        let name = match part.child_by_field_name("name") {
                            Some(name) if part.kind() == "field_pattern" => {
                                identifier(name, source)
                            }
                            _ => index.to_string(),
                        };
                        let inner = part.child_by_field_name("pattern").or_else(|| {
                            (part.kind() == "field_pattern")
                                .then(|| part.child_by_field_name("name"))
                                .flatten()
                        });
                        let ty = wrapped
                            .clone()
                            .or_else(|| self.payload(path.as_deref()?, &name, ty.as_ref()));
                        pending.push((inner.unwrap_or(part), ty));
                    }
                }
                "captured_pattern" | "tuple_pattern" | "slice_pattern" | "or_pattern"
                | "match_pattern" => {
                    let mut cursor = node.walk();
                    pending.extend(node.named_children(&mut cursor).map(|child| (child, None)));
                }
                _ => {}
            }
        }
    }

    /// The type of the field `name` in a pattern for the struct or enum
    /// variant `path`, matched against a value of type `ty`.
    fn payload(&self, path: &[String], name: &str, ty: Option<&Typed>) -> Option<Typed> {
        let (variant, owner) = path.split_last()?;
        let (owner, field) = if owner.last().is_some_and(|owner| capitalized(owner)) {
            (owner, format!("{variant}.{name}"))
        } else {
            (path, name.to_string())
        };
        let owner = self.typed(&RustType::Path(owner.to_vec(), Vec::new()), None, 0)?;
        self.field(&owner, &field, ty.map(|ty| ty.arguments.as_slice()))
    }

    fn field(
        &self,
        owner: &Typed,
        field: &str,
        arguments: Option<&[Option<Typed>]>,
    ) -> Option<Typed> {
        let [(None, name)] = owner.paths.as_slice() else {
            return None;
        };
        let (module, declaration) = self.declaration(name)?;
        self.typed(
            declaration.fields.get(field)?,
            Some(Declared {
                module,
                declaration: &declaration,
                arguments: arguments.unwrap_or(&owner.arguments),
            }),
            0,
        )
    }

    /// The name of `ty` when it is a type of the standard library.
    fn outside<'t>(&self, ty: &'t Typed) -> Option<&'t str> {
        let [(module, name)] = ty.paths.as_slice() else {
            return None;
        };
        let std = match module {
            Some(module) => is_std_root(module.split("::").next().unwrap_or_default()),
            None => self.declaration(name).is_none(),
        };
        // A path past the type, or the result of a function, is no such name.
        (std && !name.contains(['.', '('])).then_some(name.as_str())
    }

    fn self_type(&self) -> Option<Typed> {
        self.scopes
            .iter()
            .rev()
            .take_while(|scope| scope.module.is_none() && scope.block.is_none())
            .find_map(|scope| scope.self_type.clone())
            .or_else(|| {
                self.scopes
                    .iter()
                    .rev()
                    .take_while(|scope| scope.module.is_none())
                    .find_map(|scope| scope.self_type.clone())
            })
    }

    /// The bounds of the type parameter `name`, from the item that declares
    /// it and any inner `where` clause that adds to them.
    fn bounds(&self, name: &str) -> Option<Vec<RustType>> {
        let mut bounds = None;
        for scope in self.scopes.iter().rev() {
            if let Some(more) = scope.parameters.get(name) {
                bounds
                    .get_or_insert_with(Vec::new)
                    .extend(more.iter().cloned());
            }
            if scope.barrier || scope.module.is_some() {
                break;
            }
        }
        bounds
    }

    /// Resolves a written type, where the walk stands or among a
    /// declaration's own names.
    fn typed(&self, ty: &RustType, declared: Option<Declared<'_>>, depth: usize) -> Option<Typed> {
        if depth > MAX_FOLLOW || !Self::spend(&self.types_read, depth, MAX_TYPES) {
            return None;
        }
        let (path, arguments) = match ty {
            RustType::Bounds(bounds) => return self.any_of(bounds, declared, depth),
            RustType::Path(path, arguments) => (path, arguments),
            RustType::Unnamed => return None,
        };
        let named = if let Some(declared) = declared {
            let parameters = &declared.declaration.parameters;
            if let Some(index) = parameters.iter().position(|(name, _)| *name == path[0]) {
                if path.len() > 1 {
                    return None;
                }
                return match declared.arguments.get(index) {
                    Some(Some(argument)) => Some(argument.clone()),
                    _ => self.any_of(&parameters[index].1, Some(declared), depth),
                };
            }
            self.in_module(declared.module, path, Namespace::Type, false, 0)
        } else {
            if path.len() == 1 {
                if let Some(bounds) = self.bounds(&path[0]) {
                    return self.any_of(&bounds, None, depth);
                }
                if path[0] == "Self" {
                    return self.self_type();
                }
            }
            self.lookup(path, Namespace::Type)
        };
        let path = match named {
            Named::Local => return None,
            Named::Item(path) => path,
            Named::Outside(ref path) | Named::Globbed(ref path) => {
                let pointer = parent_and_leaf(path).1;
                if hands_out_argument(&pointer)
                    && let Some(argument) = arguments.first()
                {
                    let globbed = matches!(named, Named::Globbed(_));
                    return self.typed(argument, declared, depth + 1).map(|ty| Typed {
                        pointer: globbed.then_some(pointer),
                        ..ty
                    });
                }
                path.clone()
            }
        };
        let arguments: Vec<Option<Typed>> = arguments
            .iter()
            .map(|argument| self.typed(argument, declared, depth + 1))
            .collect();
        if let Some((module, declaration)) = self.declaration(&path)
            && let Some(alias) = &declaration.alias
        {
            let declared = Declared {
                module,
                declaration: &declaration,
                arguments: &arguments,
            };
            return self.typed(alias, Some(declared), depth + 1);
        }
        let segments: Vec<&str> = path.split("::").collect();
        if segments[..segments.len() - 1]
            .iter()
            .any(|segment| capitalized(segment))
        {
            // An associated type.
            return None;
        }
        Some(Typed {
            paths: vec![parent_and_leaf(&path)],
            arguments,
            pointer: None,
        })
    }

    fn any_of(
        &self,
        bounds: &[RustType],
        declared: Option<Declared<'_>>,
        depth: usize,
    ) -> Option<Typed> {
        if bounds.len() > MAX_RECEIVER_CANDIDATES {
            return None;
        }
        let paths: Vec<_> = bounds
            .iter()
            .filter_map(|bound| self.typed(bound, declared, depth + 1))
            .flat_map(|typed| typed.paths)
            .collect();
        (!paths.is_empty()).then_some(Typed {
            paths,
            arguments: Vec::new(),
            pointer: None,
        })
    }

    /// The same-file declaration a bare type name stands for, and its module;
    /// `None` when two modules declare the name.
    fn declaration(&self, name: &str) -> Option<(usize, Rc<TypeDecl>)> {
        if name.contains("::") {
            return None;
        }
        let block = self
            .scopes
            .iter()
            .rev()
            .filter_map(|scope| scope.block.as_ref())
            .find_map(|items| items.types.get(name));
        if let Some(declaration) = block {
            let module = self.enclosing_module(&Scope::default());
            return Some((module, Rc::clone(declaration)));
        }
        self.declared.get(name)?.clone()
    }

    /// The type of `node` where every step to it is declared.
    fn expression(&self, node: Node<'_>, source: &[u8], depth: usize) -> Option<Typed> {
        if depth > MAX_EXPRESSION_DEPTH {
            return None;
        }
        let field = |name| node.child_by_field_name(name);
        let inner = |node: Node<'_>| self.expression(node, source, depth + 1);
        match node.kind() {
            "self" => self.variable("self")?.clone(),
            "identifier" => {
                let name = identifier(node, source);
                if let Some(variable) = self.variable(&name) {
                    return variable.clone();
                }
                match self.lookup(std::slice::from_ref(&name), Namespace::Value) {
                    Named::Item(path) if !path.contains("::") => {
                        match self.values.get(&path).cloned().flatten() {
                            Some((module, ty)) => {
                                let declared = Declared {
                                    module,
                                    declaration: &TypeDecl::default(),
                                    arguments: &[],
                                };
                                self.typed(&ty, Some(declared), 0)
                            }
                            None => spelled_as_type(&path).then(|| Typed::path(None, path)),
                        }
                    }
                    // An imported unit struct.
                    Named::Item(_) | Named::Globbed(_) if spelled_as_type(&name) => {
                        self.typed(&RustType::Path(vec![name], Vec::new()), None, 0)
                    }
                    _ => None,
                }
            }
            "parenthesized_expression" => inner(node.named_child(0)?),
            "reference_expression" => inner(field("value")?),
            "unary_expression" if node.child(0)?.kind() == "*" => inner(node.named_child(0)?),
            "try_expression" => inner(node.named_child(0)?)?.unwrapped(),
            "type_cast_expression" => self.annotation(node, source),
            "string_literal" | "raw_string_literal" => Some(Typed::path(None, "str".to_string())),
            "index_expression" => {
                let items = inner(node.named_child(0)?)?;
                (matches!(self.outside(&items), Some(SLICE | "Vec" | "VecDeque"))
                    && node.named_child(1)?.kind() != "range_expression")
                    .then(|| items.argument())
                    .flatten()
            }
            "struct_expression" => {
                let RustType::Path(path, arguments) = rust_type(field("name")?, source)? else {
                    return None;
                };
                self.constructed(path, arguments)
            }
            "field_expression" => {
                let base = inner(field("value")?)?;
                let name = identifier(field("field")?, source);
                match base.paths.as_slice() {
                    [(None, owner)] if self.declaration(owner).is_some() => {
                        self.field(&base, &name, None)
                    }
                    _ if self.outside(&base).is_some() => None,
                    // A struct of another file, whose fields are looked up there.
                    _ => base.then(&name),
                }
            }
            "call_expression" => {
                let mut function = field("function")?;
                if function.kind() == "generic_function" {
                    function = function.child_by_field_name("function")?;
                }
                match function.kind() {
                    "field_expression" => {
                        let owner = inner(function.child_by_field_name("value")?)?;
                        let method = identifier(function.child_by_field_name("field")?, source);
                        if let Some(name) = self.outside(&owner) {
                            // Any other result of the standard library is unknown.
                            return owner.contained(name, &method);
                        }
                        if matches!(method.as_str(), "unwrap" | "expect")
                            && let Some(unwrapped) = owner.unwrapped()
                        {
                            return Some(unwrapped);
                        }
                        owner.then(&format!("{method}()"))
                    }
                    "identifier" | "scoped_identifier" => {
                        let path = path_segments(function, source, true)?;
                        let argument = || {
                            let arguments = field("arguments")?;
                            inner(arguments.named_child(0)?)
                        };
                        self.call_result(path, argument)
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn variable(&self, name: &str) -> Option<&Option<Typed>> {
        for scope in self.scopes.iter().rev() {
            if let Some(variable) = scope.variables.get(name) {
                return Some(variable);
            }
            if scope.barrier || scope.module.is_some() {
                return None;
            }
        }
        None
    }

    /// The type `Foo { .. }` or `Enum::Variant { .. }` builds.
    fn constructed(&self, mut path: Vec<String>, arguments: Vec<RustType>) -> Option<Typed> {
        if path[0] == "Self" {
            return self.self_type();
        }
        if path.len() > 1 && capitalized(&path[path.len() - 2]) {
            path.pop();
        }
        self.typed(&RustType::Path(path, arguments), None, 0)
    }

    /// `argument` types the first argument of the call.
    fn call_result(
        &self,
        path: Vec<String>,
        argument: impl FnOnce() -> Option<Typed>,
    ) -> Option<Typed> {
        let last = path.last()?.clone();
        if capitalized(&last) {
            if path.len() == 1 && matches!(self.lookup(&path, Namespace::Type), Named::Outside(_)) {
                return match last.as_str() {
                    "Some" => Some(Typed::wrapped("Option", argument())),
                    "Ok" => Some(Typed::wrapped("Result", argument())),
                    _ => None,
                };
            }
            return self.constructed(path, Vec::new());
        }
        if path.len() > 1 && capitalized(&path[path.len() - 2]) {
            let owner = RustType::Path(path[..path.len() - 1].to_vec(), Vec::new());
            let owner = self.typed(&owner, None, 0)?;
            let Some(name) = self.outside(&owner) else {
                return owner.then(&format!("{last}()"));
            };
            return match (name, last.as_str()) {
                // Method calls see through these three.
                ("Box" | "Rc" | "Arc", "new" | "clone" | "from" | "pin") => argument(),
                ("Cell" | "RefCell" | "Mutex" | "RwLock", "new") => Some(Typed {
                    paths: owner.paths.clone(),
                    arguments: vec![argument()],
                    pointer: None,
                }),
                (
                    "String" | "PathBuf" | "Vec" | "VecDeque" | "HashMap" | "HashSet" | "BTreeMap"
                    | "BTreeSet",
                    "new" | "with_capacity" | "default" | "from",
                ) => Some(owner.clone()),
                _ => None,
            };
        }
        match self.lookup(&path, Namespace::Value) {
            Named::Item(path) | Named::Globbed(path) => {
                let (module, name) = parent_and_leaf(&path);
                Some(Typed::path(module, format!("{name}()")))
            }
            Named::Outside(_) | Named::Local => None,
        }
    }

    fn position(&self, node: &Node<'_>, columns: &mut Utf8Columns<'_>) -> (u32, u32) {
        let (row, column) = columns.node_start(node);
        self.origins
            .iter()
            .rev()
            .fold((row, column), |(row, column), origin| {
                let column = if row == 0 {
                    origin.column + column.saturating_sub(origin.prefix)
                } else {
                    column
                };
                (row + origin.row, column)
            })
    }

    fn method_call(&mut self, call: Node<'_>, source: &[u8], columns: &mut Utf8Columns<'_>) {
        let Some(mut function) = call.child_by_field_name("function") else {
            return;
        };
        if function.kind() == "generic_function" {
            let Some(inner) = function.child_by_field_name("function") else {
                return;
            };
            function = inner;
        }
        if function.kind() == "scoped_identifier" {
            self.path_call(function, source, columns);
            return;
        }
        if function.kind() != "field_expression" {
            return;
        }
        let (Some(value), Some(name)) = (
            function.child_by_field_name("value"),
            function
                .child_by_field_name("field")
                .filter(|name| name.kind() == "field_identifier"),
        ) else {
            return;
        };
        let method = identifier(name, source);
        let Some(target) = self.expression(value, source, 0).and_then(|receiver| {
            let pointer = receiver.pointer.clone();
            let mut paths = receiver.then(&method)?.paths;
            if let Some(pointer) = pointer {
                paths.insert(0, (None, format!("{pointer}.{method}")));
            }
            PythonBindingTarget::receiver(paths)
        }) else {
            return;
        };
        let (row, col) = self.position(&name, columns);
        self.bindings.references.push(PythonReferenceBinding {
            to_name: node_text_lossy(&name, source),
            kind: ReferenceKind::Call,
            line: row + 1,
            col,
            target,
        });
    }

    /// Binds a call by path whose first segment an import, a module, or
    /// `crate`, `self`, or `super` supplies.
    fn path_call(&mut self, function: Node<'_>, source: &[u8], columns: &mut Utf8Columns<'_>) {
        let Some(segments) = path_segments(function, source, true) else {
            return;
        };
        let Named::Item(path) = self.lookup(&segments, Namespace::Value) else {
            return;
        };
        // A function under a crate's name is left to the resolver that checks
        // what the crate exports; a method follows the type the path names.
        let relative = matches!(segments[0].as_str(), "crate" | "self" | "super");
        let method = segments.len() > 2 && capitalized(&segments[segments.len() - 2]);
        if !relative && !method && path == segments.join("::") {
            return;
        }
        let (row, col) = self.position(&function, columns);
        self.bindings.references.push(PythonReferenceBinding {
            to_name: node_text_lossy(&function, source),
            kind: ReferenceKind::Call,
            line: row + 1,
            col,
            target: target(&path),
        });
    }

    /// Records `impl Trait for Type`; `*` stands for a type parameter.
    fn implementation(&mut self, item: Node<'_>, ty: &RustType, source: &[u8]) {
        let Some(bound) = item
            .child_by_field_name("trait")
            .and_then(|node| rust_type(node, source))
        else {
            return;
        };
        let RustType::Path(path, _) = ty else {
            return;
        };
        if path.len() == 1 && self.bounds(&path[0]).is_some() {
            // `impl<T: Trait> Trait for &T` adds nothing that `T` lacks.
            if item
                .child_by_field_name("type")
                .is_some_and(|node| node.kind() == "type_identifier")
            {
                let bounds = self.bounds(&path[0]).unwrap_or_default();
                if bounds.len() > MAX_RECEIVER_CANDIDATES {
                    return;
                }
                let recorded = self.bindings.classes.len();
                self.implements("*", "*", &bound, item);
                // What a type must implement for this impl to apply.
                let required = bounds.iter().filter_map(|bound| {
                    let RustType::Path(bound, _) = bound else {
                        return None;
                    };
                    match self.lookup(bound, Namespace::Type) {
                        Named::Item(bound) | Named::Globbed(bound) | Named::Outside(bound) => {
                            let bound = target(&bound);
                            Some((bound.module, bound.name))
                        }
                        Named::Local => None,
                    }
                });
                let required = PythonBindingTarget::receiver(required.collect::<Vec<_>>());
                if let Some(row) = self.bindings.classes.get_mut(recorded)
                    && let Some(any) = &mut row.target.fallback
                {
                    any.fallback = required.map(Box::new);
                }
            }
            return;
        }
        let path = match self.lookup(path, Namespace::Type) {
            Named::Item(path) | Named::Globbed(path) | Named::Outside(path) => path,
            Named::Local => return,
        };
        let name = parent_and_leaf(&path).1;
        if let RustType::Path(bound, _) = &bound
            && bound.last().is_some_and(|bound| bound == "Deref")
            && matches!(self.lookup(bound, Namespace::Type), Named::Outside(_))
        {
            self.dereference(item, &name, &path, source);
            return;
        }
        self.implements(&name, &path, &bound, item);
    }

    /// Records the type `impl Deref for Type` hands the methods of; no name
    /// when the target is not a single type.
    fn dereference(&mut self, item: Node<'_>, name: &str, path: &str, source: &[u8]) {
        let Some(body) = item.child_by_field_name("body") else {
            return;
        };
        let written = body
            .named_children(&mut body.walk())
            .find(|item| item.kind() == "type_item")
            .and_then(|item| rust_type(item.child_by_field_name("type")?, source))
            .and_then(|ty| self.typed(&ty, None, 0));
        let to = match written.as_ref().map(|ty| ty.paths.as_slice()) {
            Some([(module, name)]) => PythonBindingTarget {
                module: module.clone(),
                name: name.clone(),
                ..Default::default()
            },
            _ => PythonBindingTarget::default(),
        };
        self.bindings.classes.push(PythonClassBinding {
            qualified_class: name.to_string(),
            definition_line: item.start_position().row as u32 + 1,
            name: DEREFERENCED.to_string(),
            target: PythonBindingTarget {
                fallback: Some(Box::new(target(path))),
                ..to
            },
        });
    }

    /// Records the `impl Trait for $type` and `impl Trait for Type` a macro
    /// writes; `$` stands for the macro variable.
    fn macro_implementations(&mut self, definition: Node<'_>, source: &[u8]) {
        let mut tokens: Vec<(String, bool)> = Vec::new();
        let mut cursor = definition.walk();
        let mut depth = 0usize;
        loop {
            let node = cursor.node();
            let whole = node.kind() == "metavariable" || node.child_count() == 0;
            if whole {
                tokens.push((
                    node_text_lossy(&node, source),
                    node.kind() == "metavariable",
                ));
            }
            if !whole && cursor.goto_first_child() {
                depth += 1;
                continue;
            }
            while !cursor.goto_next_sibling() {
                if depth == 0 || !cursor.goto_parent() {
                    self.token_implementations(&tokens, definition);
                    return;
                }
                depth -= 1;
            }
        }
    }

    fn token_implementations(&mut self, tokens: &[(String, bool)], definition: Node<'_>) {
        /// The path at the start of `tokens` and what follows it, without
        /// type arguments; `None` where a macro variable or no name stands.
        fn path(mut tokens: &[(String, bool)]) -> (Option<Vec<String>>, &[(String, bool)]) {
            let mut path = Vec::new();
            while let [(text, variable), rest @ ..] = tokens {
                if *variable {
                    return (None, rest);
                }
                match text.as_str() {
                    "::" => {}
                    "<" => {
                        tokens = angles(tokens);
                        continue;
                    }
                    _ if text.starts_with(|c: char| c.is_alphabetic() || c == '_')
                        && text != "for" =>
                    {
                        path.push(text.clone());
                    }
                    _ => break,
                }
                tokens = rest;
            }
            ((!path.is_empty()).then_some(path), tokens)
        }
        /// What follows the `<..>` that `tokens` start with.
        fn angles(tokens: &[(String, bool)]) -> &[(String, bool)] {
            let mut open = 0i32;
            for (index, (text, _)) in tokens.iter().enumerate() {
                match text.as_str() {
                    "<" => open += 1,
                    ">" => open -= 1,
                    ">>" => open -= 2,
                    "{" | ";" => return &tokens[index..],
                    _ => {}
                }
                if open <= 0 {
                    return &tokens[index + 1..];
                }
            }
            &[]
        }
        for (index, (text, _)) in tokens.iter().enumerate() {
            if text != "impl" {
                continue;
            }
            let mut rest = &tokens[index + 1..];
            if rest.first().is_some_and(|(text, _)| text == "<") {
                rest = angles(rest);
            }
            let (Some(bound), rest) = path(rest) else {
                continue;
            };
            let [(word, _), rest @ ..] = rest else {
                continue;
            };
            if word != "for" {
                continue;
            }
            let bound = RustType::Path(bound, Vec::new());
            if let [(_, true), ..] = rest {
                self.implements("$", "$", &bound, definition);
            } else if let (Some(ty), _) = path(rest)
                && let Named::Item(path) | Named::Globbed(path) | Named::Outside(path) =
                    self.lookup(&ty, Namespace::Type)
            {
                let name = parent_and_leaf(&path).1;
                self.implements(&name, &path, &bound, definition);
            }
        }
    }

    fn implements(&mut self, name: &str, path: &str, bound: &RustType, item: Node<'_>) {
        let RustType::Path(bound, _) = bound else {
            return;
        };
        let (Named::Item(bound) | Named::Globbed(bound)) = self.lookup(bound, Namespace::Type)
        else {
            return;
        };
        let implemented = PythonBindingTarget {
            fallback: Some(Box::new(target(path))),
            ..target(&bound)
        };
        self.bindings.classes.push(PythonClassBinding {
            qualified_class: name.to_string(),
            definition_line: item.start_position().row as u32 + 1,
            name: implemented.name.clone(),
            target: implemented,
        });
    }

    fn name_use<'tree>(
        &mut self,
        node: Node<'tree>,
        field: Option<&'tree str>,
        frames: &[Frame<'tree>],
        source: &[u8],
        columns: &mut Utf8Columns<'_>,
    ) {
        let Some(parent) = frames.last() else {
            if node.kind() == "identifier" || node.kind() == "scoped_identifier" {
                self.record_use(node, Namespace::Value, false, source, columns);
            }
            return;
        };
        let kind = parent.node.kind();
        if matches!(kind, "scoped_identifier" | "scoped_type_identifier")
            || field == Some("name") && kind != "struct_expression"
            || kind == "impl_item" && node.kind() == "type_identifier"
        {
            return;
        }
        let written_type = matches!(node.kind(), "type_identifier" | "scoped_type_identifier")
            || matches!(kind, "generic_type" | "generic_type_with_turbofish");
        if written_type {
            self.record_use(node, Namespace::Type, false, source, columns);
            return;
        }
        let binding = field == Some("pattern") || parent.pattern && field != Some("type");
        if binding && node.kind() == "identifier" && !capitalized(&identifier(node, source)) {
            return;
        }
        let callee = field == Some("function")
            && (kind == "call_expression"
                || kind == "generic_function"
                    && parent.field == Some("function")
                    && frames.len() > 1
                    && frames[frames.len() - 2].node.kind() == "call_expression");
        if callee && node.kind() == "identifier" {
            return;
        }
        self.record_use(node, Namespace::Value, callee, source, columns);
    }

    /// Records the type and the value a path names. A callee's own name is
    /// already a call row, so only the type before it is recorded.
    fn record_use(
        &mut self,
        node: Node<'_>,
        namespace: Namespace,
        callee: bool,
        source: &[u8],
        columns: &mut Utf8Columns<'_>,
    ) {
        let Some(written) = path_segments(node, source, false) else {
            return;
        };
        let (Named::Item(path) | Named::Globbed(path)) = self.lookup(&written, namespace) else {
            return;
        };
        let segments: Vec<&str> = path.split("::").collect();
        let last = segments.len() - 1;
        let owner = segments[..last]
            .iter()
            .position(|segment| capitalized(segment));
        let in_block = |declared: fn(&Items, &str) -> bool| {
            self.scopes
                .iter()
                .filter_map(|scope| scope.block.as_ref())
                .any(|items| declared(items, segments[0]))
        };
        let names_type = if last == 0
            && (self.values.contains_key(segments[0])
                || in_block(|items, name| items.values.contains_key(name)))
        {
            false
        } else {
            last == 0
                && (self.declared.contains_key(segments[0])
                    || in_block(|items, name| items.types.contains_key(name)))
                || spelled_as_type(segments[last])
        };
        let mut record = |kind: ReferenceKind, length: usize| {
            // The written segment that names what the row records.
            let mut named = node;
            for _ in length..segments.len() {
                match named.child_by_field_name("path") {
                    Some(path) => named = path,
                    None => break,
                }
            }
            if let Some(name) = named.child_by_field_name("name") {
                named = name;
            }
            let (row, col) = self.position(&named, columns);
            self.refs.push(Reference {
                macro_mask: self
                    .origins
                    .iter()
                    .fold(0, |mask, origin| mask | origin.mask),
                from_file: self.file.to_string(),
                from_symbol: None,
                to_name: segments[..length].join("::"),
                kind,
                line: row + 1,
                col,
                lazy: false,
                type_checking: false,
                to: None,
                from_line: None,
                is_test: false,
            });
        };
        match (namespace, owner) {
            (Namespace::Type, Some(owner)) => record(ReferenceKind::TypeHint, owner + 1),
            (Namespace::Type, None) => record(ReferenceKind::TypeHint, segments.len()),
            (Namespace::Value, Some(owner)) => {
                record(ReferenceKind::TypeHint, owner + 1);
                if !callee && owner + 1 == last && !spelled_as_type(segments[last]) {
                    record(ReferenceKind::ValueUse, segments.len());
                }
            }
            (Namespace::Value, None) if callee => {}
            (Namespace::Value, None) => record(
                if names_type {
                    ReferenceKind::TypeHint
                } else {
                    ReferenceKind::ValueUse
                },
                segments.len(),
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use codesage_protocol::Language;

    fn scan(source: &str) -> (Vec<Reference>, PythonBindings) {
        let tree = crate::parse::parse_file(source.as_bytes(), Language::Rust).unwrap();
        crate::references::extract_references_and_bindings(
            &tree,
            source.as_bytes(),
            Language::Rust,
            "src/a.rs",
        )
        .unwrap()
    }

    fn uses(source: &str) -> Vec<String> {
        scan(source)
            .0
            .into_iter()
            .filter_map(|row| match row.kind {
                ReferenceKind::TypeHint => Some(format!("type {}", row.to_name)),
                ReferenceKind::ValueUse => Some(format!("value {}", row.to_name)),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn rust_type_uses_are_recorded_by_the_path_that_supplies_them() {
        for (source, expected) in [
            ("use de::Seed;\nfn f(x: Seed) {}\n", vec!["type de::Seed"]),
            (
                "use de::Seed as S;\nfn f(x: &mut S) {}\n",
                vec!["type de::Seed"],
            ),
            (
                "use de::{self, Seed};\nfn f() -> de::Error { }\n",
                vec!["type de::Error"],
            ),
            ("fn f(x: de::Seed) {}\n", vec!["type de::Seed"]),
            (
                "mod de;\nfn f(x: de::Seed) {}\n",
                vec!["type self::de::Seed"],
            ),
            (
                "use super::Seed;\nstruct S { x: Vec<Seed> }\n",
                vec!["type super::Seed"],
            ),
            (
                "use de::Seed;\nfn f<T: Seed>() where T: Seed {}\n",
                vec!["type de::Seed", "type de::Seed"],
            ),
            (
                "use de::Seed;\nfn f() { let x = Seed { a: 1 }; }\n",
                vec!["type de::Seed"],
            ),
            (
                "use de::Kind;\nfn f() { g(Kind::A); }\n",
                vec!["type de::Kind"],
            ),
            (
                "use de::Kind;\nfn f() { Kind::A(1); Kind::new(); }\n",
                vec!["type de::Kind", "type de::Kind"],
            ),
            (
                "use de::Kind;\nfn f() { match x { Kind::A => 1, Kind::B(y) => y } }\n",
                vec!["type de::Kind", "type de::Kind"],
            ),
            (
                "use de::Kind::A;\nfn f() { g(A); }\n",
                vec!["type de::Kind"],
            ),
            (
                "use de::Seed;\nfn f() { x as Seed; }\n",
                vec!["type de::Seed"],
            ),
            (
                "use de::Seed;\nfn f() { g::<Seed>(); }\n",
                vec!["type de::Seed"],
            ),
            (
                "use de::Seed;\nfn f() { Vec::<Seed>::new(); }\n",
                vec!["type de::Seed"],
            ),
            (
                "use de::Seed;\nfn f() { <Seed as X>::go(); }\n",
                vec!["type de::Seed"],
            ),
            (
                "use de::Unit;\nfn f() { g(Unit); }\n",
                vec!["type de::Unit"],
            ),
            ("use de::Seed;\nimpl Seed {}\n", vec!["type Seed"]),
            (
                "use de::Seed;\nimpl From<Seed> for u8 {}\n",
                vec!["type de::Seed"],
            ),
            ("struct S;\nfn f(x: S) {}\n", vec!["type S"]),
            (
                "struct S;\nmod tests { use super::*; fn f(x: S) {} }\n",
                vec!["type S"],
            ),
            (
                "use de::S;\nmod tests { use super::*; fn f(x: S) {} }\n",
                vec!["type de::S"],
            ),
            (
                "mod tests { use super::super::S; fn f(x: S) {} }\n",
                vec!["type super::S"],
            ),
            (
                "mod m { pub struct S; }\nfn f(x: m::S) {}\n",
                vec!["type S"],
            ),
            ("use de::*;\nfn f(x: Seed) {}\n", vec!["type Seed"]),
            (
                "fn f() { use de::Seed; let x: Seed; }\n",
                vec!["type de::Seed"],
            ),
            (
                "use de::Seed;\nfn f() { assert!(g::<Seed>() == 1); }\n",
                vec!["type de::Seed"],
            ),
            (
                "use de::Kind;\nfn f() { assert_eq!(x, Kind::A); }\n",
                vec!["type de::Kind"],
            ),
        ] {
            assert_eq!(uses(source), expected, "{source}");
        }
    }

    #[test]
    fn rust_constants_and_functions_used_as_values_are_recorded() {
        for (source, expected) in [
            (
                "use sym::RENAME;\nfn f() { g(RENAME); }\n",
                vec!["value sym::RENAME"],
            ),
            (
                "use crate::sym;\nfn f() { g(sym::RENAME); }\n",
                vec!["value crate::sym::RENAME"],
            ),
            (
                "use crate::sym::*;\nfn f() { g(RENAME); }\n",
                vec!["value RENAME"],
            ),
            ("const A: u8 = 1;\nfn f() { g(A); }\n", vec!["value A"]),
            (
                "use sym::AB;\nfn f() { match x { AB => 1, _ => 2 } }\n",
                vec!["value sym::AB"],
            ),
            ("use sym::AB;\nfn f() { [0; AB]; }\n", vec!["value sym::AB"]),
            (
                "use sym::MAX;\nfn f() { println!(\"{}\", MAX); }\n",
                vec!["value sym::MAX"],
            ),
            (
                "use sym::parse;\nfn f() { x.map(parse); }\n",
                vec!["value sym::parse"],
            ),
            (
                "use sym;\nfn f() { x.map(sym::parse); }\n",
                vec!["value sym::parse"],
            ),
            ("fn h() {}\nfn f() { g(h); h(); }\n", vec!["value h"]),
            (
                "use de::Seed;\nfn f() { g(Seed::MAX); }\n",
                vec!["type de::Seed", "value de::Seed::MAX"],
            ),
            (
                "use de::Seed;\nfn f() { x.map(Seed::new); }\n",
                vec!["type de::Seed", "value de::Seed::new"],
            ),
            ("use sym::a;\nfn f() { S { a }; }\n", vec!["value sym::a"]),
        ] {
            assert_eq!(uses(source), expected, "{source}");
        }
    }

    #[test]
    fn rust_names_the_file_does_not_supply_are_not_recorded() {
        for source in [
            "fn f(x: Option<Vec<String>>) -> Result<u8, Box<str>> { None }\n",
            "use std::fmt;\nfn f(x: fmt::Formatter) { fmt::Error; }\n",
            "use std::sync::Mutex;\nstatic X: Mutex<u8> = 1;\n",
            "fn f<T>(x: T) -> T::Item {}\n",
            "use de::T;\nfn f<T>(x: T) {}\n",
            "use de::T;\nimpl<T> A for Vec<T> { fn f(x: T) {} }\n",
            "trait Tr { fn f(&self) -> Self; }\n",
            "impl X for u8 { fn f() -> Self::Item { Self::MAX } }\n",
            "use sym::a;\nfn f(a: u8) { g(a); }\n",
            "use sym::a;\nfn f() { let a = 1; g(a); }\n",
            "use sym::a;\nfn f() { x.map(|a| a + 1); }\n",
            "use sym::a;\nfn f() { for a in y { g(a); } }\n",
            "use sym::a;\nfn f() { if let Some(a) = y { g(a); } }\n",
            "use sym::a;\nfn f() { match y { S { a, .. } => g(a) } }\n",
            "use std::io::*;\nfn f(x: Read) {}\n",
            "enum E { A }\nuse self::E::*;\nfn f() { g(A); }\n",
            "use de::parse;\nfn f() { parse(); }\n",
            "macro_rules! m { () => { Seed } }\n",
            "use de::Seed;\nfn f() { quote!(Seed); }\n",
        ] {
            assert_eq!(uses(source), [""; 0], "{source}");
        }
    }

    /// Every binding of a method named `go`, as `module|name` candidates.
    fn receivers(source: &str) -> Vec<String> {
        scan(source)
            .1
            .references
            .into_iter()
            .filter(|row| row.to_name == "go")
            .map(|row| {
                let mut candidates = Vec::new();
                let mut target = Some(&row.target);
                while let Some(candidate) = target {
                    candidates.push(match &candidate.module {
                        Some(module) => format!("{module}|{}", candidate.name),
                        None => candidate.name.clone(),
                    });
                    target = candidate.fallback.as_deref();
                }
                candidates.join(" or ")
            })
            .collect()
    }

    #[test]
    fn rust_path_calls_are_bound_where_the_file_supplies_the_first_segment() {
        for (source, expected) in [
            ("use a::S;\nfn f() { S::go(); }\n", Some("a::S::go")),
            ("use a::S as T;\nfn f() { T::go(); }\n", Some("a::S::go")),
            ("fn f() { use a::S as T; T::go(); }\n", Some("a::S::go")),
            (
                "use crate::m;\nfn f() { m::go::<u8>(); }\n",
                Some("crate::m::go"),
            ),
            ("fn f() { super::go(); }\n", Some("super::go")),
            ("mod m { fn f() { super::go(); } }\n", Some("self::go")),
            ("mod m;\nfn f() { m::go(); }\n", Some("self::m::go")),
            ("fn f() { api::m::S::go(); }\n", Some("api::m::S::go")),
            ("fn f() { api::go(); }\n", None),
            ("fn f() { api::m::go(); }\n", None),
            ("use b::*;\nfn f() { api::go(); }\n", None),
            ("fn f<T: B>() { T::go(); }\n", None),
            ("use std::fs::File;\nfn f() { File::go(); }\n", None),
            ("struct S;\nfn f() { S::go(); }\n", None),
        ] {
            let bound = scan(source).1.references;
            let paths: Vec<_> = bound
                .iter()
                .map(|row| match &row.target.module {
                    Some(module) => format!("{module}::{}", row.target.name),
                    None => row.target.name.clone(),
                })
                .collect();
            assert_eq!(paths, Vec::from_iter(expected), "{source}");
        }
    }

    #[test]
    fn rust_cfg_twins_keep_only_what_they_declare_alike() {
        let twins = |second: &str| {
            format!(
                "use a::{{S, T}};\n#[cfg(unix)]\nstruct R {{ s: S }}\n#[cfg(windows)]\nstruct R {{ s: {second} }}\n\
                 fn f(r: R) {{ r.s.go(); }}\n"
            )
        };
        assert_eq!(receivers(&twins("S")), ["a|S.go"]);
        assert!(receivers(&twins("T")).is_empty());
    }

    #[test]
    fn rust_bindings_have_one_row_per_position() {
        let (_, bindings) = scan(
            "use a::*;\nuse b::*;\nuse a::S;\nuse a::S;\n#[cfg(unix)]\ntype A = S;\n#[cfg(windows)]\ntype A = S;\n\
             impl a::T for S {} impl b::T for S {}\nimpl<X> a::T for X {} impl<X> b::T for X {}\n\
             fn f(x: S) { assert!(x.go()); x.go(); }\n",
        );
        let mut seen = HashSet::new();
        for row in &bindings.references {
            assert!(seen.insert((row.kind.as_str(), row.to_name.clone(), row.line, row.col)));
        }
        for (name, _) in &bindings.exports {
            assert!(seen.insert(("export", name.clone(), 0, 0)));
        }
        for row in &bindings.classes {
            let name = format!("{}.{}", row.qualified_class, row.name);
            assert!(seen.insert(("class_member", name, row.definition_line, 0)));
        }
    }

    #[test]
    fn rust_receiver_paths_are_stored_only_as_long_as_the_walk_follows() {
        let source = |calls: usize| {
            format!(
                "use a::S;\nfn f() {{\n    let x = S;\n{}    x.go();\n}}\n",
                "    let x = x.with(1);\n".repeat(calls)
            )
        };
        assert_eq!(receivers(&source(MAX_RECEIVER_SEGMENTS - 1)).len(), 1);
        assert!(receivers(&source(MAX_RECEIVER_SEGMENTS)).is_empty());
        let (_, bindings) = scan(&source(2_000));
        assert!(bindings.references.len() <= MAX_RECEIVER_SEGMENTS);
    }

    #[test]
    fn rust_nested_use_groups_do_not_overflow_the_stack() {
        let (open, close) = ("a::{".repeat(3_000), "}".repeat(3_000));
        let source = format!("use {open}S{close};\n");
        let tree = crate::parse::parse_file(source.as_bytes(), Language::Rust).unwrap();
        RustStdMacroShadows::scan(tree.root_node(), source.as_bytes());
    }

    #[test]
    fn rust_receivers_with_too_many_bounds_or_too_much_nesting_have_no_binding() {
        let wide = vec!["a::B"; 8_000].join(" + ");
        assert!(receivers(&format!("fn f<T: {wide}>(x: T) {{ x.go(); }}\n")).is_empty());
        assert!(receivers(&format!("fn f(x: impl {wide}) {{ x.go(); }}\n")).is_empty());
        let (open, close) = ("Vec<".repeat(5_000), ">".repeat(5_000));
        assert_eq!(
            receivers(&format!("fn f(x: {open}u8{close}) {{ x[0].go(); }}\n")),
            ["Vec.go"]
        );
        let (open, close) = ("{a::".repeat(500), "}".repeat(500));
        scan(&format!("use {open}S{close};\n"));
        let (open, close) = ("mod m {".repeat(150), "}".repeat(150));
        scan(&format!("{open} fn f() {{ go(); }} {close}\n"));
    }

    #[test]
    fn rust_types_that_name_each_other_end_quickly() {
        let started = std::time::Instant::now();
        let list = |name: &str| [name; 12].join(", ");
        let (t, u) = (list("T"), list("U"));
        receivers(&format!("fn f<T: A<{u}>, U: A<{t}>>(x: T) {{ x.go(); }}\n"));
        receivers(&format!(
            "type T = P<{u}>;\ntype U = P<{t}>;\nstruct R {{ t: T }}\nfn f(r: R) {{ r.t.go(); }}\n"
        ));
        let modules: String = (0..12)
            .map(|index| {
                let globs: String = (0..12)
                    .map(|other| format!("use super::m{other}::*; "))
                    .collect();
                format!("mod m{index} {{ {globs} fn f(x: S) {{ x.go(); }} }}\n")
            })
            .collect();
        receivers(&modules);
        assert!(started.elapsed() < std::time::Duration::from_secs(5));
    }

    #[test]
    fn rust_receivers_are_typed_by_what_the_source_declares() {
        for (source, expected) in [
            (
                "use a::S;\nfn f(x: std::sync::MutexGuard<'_, S>) { x.go(); }\n",
                "a|S.go",
            ),
            (
                "use a::S;\nfn near() -> Option<S> { None }\nfn f() { near().unwrap().go(); }\n",
                "near()[0].go",
            ),
            (
                "use a::S;\nfn near() -> S { S }\nfn f() { near().go(); }\n",
                "near().go",
            ),
            (
                "use a::S;\nuse super::*;\nfn f(x: Arc<S>) { x.go(); }\n",
                "Arc.go or a|S.go",
            ),
            (
                "use a::S;\nuse super::*;\nstruct Box<T>(T);\nfn f(x: Box<S>) { x.go(); }\n",
                "Box.go",
            ),
            (
                "use a::S;\nfn f(x: Option<&S>) { x.map_or(true, |y| y.go()); }\n",
                "a|S.go",
            ),
            (
                "use a::S;\nfn f(x: &[S]) { x.iter().any(|y| y.go()); }\n",
                "a|S.go",
            ),
            ("use a::S;\nfn f(x: S) { x.field.go(); }\n", "a|S.field.go"),
            ("struct S;\nimpl S { fn f(&self) { self.go(); } }\n", "S.go"),
            ("trait T { fn f(&self) { self.go(); } }\n", "T.go"),
            (
                "use a::S;\nimpl S { fn f(&self) { self.go(); } }\n",
                "a|S.go",
            ),
            ("use a::S;\nfn f(x: &mut S) { x.go(); }\n", "a|S.go"),
            ("use a::S;\nfn f(x: Box<S>) { x.go(); }\n", "a|S.go"),
            ("use a::S;\nfn f(x: &dyn S) { x.go(); }\n", "a|S.go"),
            ("use a::S;\nfn f(x: impl S) { x.go(); }\n", "a|S.go"),
            ("use a::S;\nfn f() { let x: S = g(); x.go(); }\n", "a|S.go"),
            (
                "use a::S;\nfn f() { let x = S { a: 1 }; x.go(); }\n",
                "a|S.go",
            ),
            (
                "use a::S;\nfn f() { let mut x = S::new(); x.go(); }\n",
                "a|S.new().go",
            ),
            (
                "use a::S;\nfn f() { S::new().run().go(); }\n",
                "a|S.new().run().go",
            ),
            (
                "use a::S;\nfn f() { S::open()?.go(); }\n",
                "a|S.open()[0].go",
            ),
            (
                "use a::S;\nfn f() { S::open().unwrap().go(); }\n",
                "a|S.open()[0].go",
            ),
            (
                "use a::S;\nfn f(x: Option<S>) { x.unwrap().go(); }\n",
                "a|S.go",
            ),
            (
                "use a::S;\nfn f(x: Option<S>) { if let Some(y) = x { y.go(); } }\n",
                "a|S.go",
            ),
            (
                "use a::open;\nfn f() { let x = open(); x.go(); }\n",
                "a|open().go",
            ),
            (
                "use a::S;\nstruct R { s: S }\nimpl R { fn f(&self) { self.s.go(); } }\n",
                "a|S.go",
            ),
            (
                "use a::S;\nstruct R(S);\nfn f(r: R) { r.0.go(); }\n",
                "a|S.go",
            ),
            (
                "use a::B;\nstruct R<T: B> { s: T }\nfn f(r: R<_>) { r.s.go(); }\n",
                "a|B.go",
            ),
            (
                "use a::{B, C};\nfn f<T: B + C>(x: T) { x.go(); }\n",
                "a|B.go or a|C.go",
            ),
            (
                "use a::{B, C};\nfn f<T: B>(x: T) where T: C { x.go(); }\n",
                "a|B.go or a|C.go",
            ),
            (
                "use a::B;\nimpl<T: B> R<T> { fn f(x: T) { x.go(); } }\n",
                "a|B.go",
            ),
            ("use a::S;\nfn f(x: S) { assert!(x.go()); }\n", "a|S.go"),
            ("fn f(x: Option<u8>) { x.go(); }\n", "Option.go"),
            ("fn f(x: &str) { x.go(); }\n", "str.go"),
            ("use a::S;\ntype A = S;\nfn f(x: A) { x.go(); }\n", "a|S.go"),
            ("use a::S;\nfn f(x: S) { x.go::<u8>(); }\n", "a|S.go"),
            (
                "use a::S;\nfn f(x: RefCell<S>) { x.borrow_mut().go(); }\n",
                "a|S.go",
            ),
            (
                "use a::S;\nfn f(x: &Mutex<S>) { x.lock().unwrap().go(); }\n",
                "a|S.go",
            ),
            (
                "use a::S;\nfn f(x: Option<S>) { x.as_ref().unwrap().go(); }\n",
                "a|S.go",
            ),
            (
                "use a::S;\nfn f(x: Option<S>) { match x { Some(ref y) => y.go(), None => {} } }\n",
                "a|S.go",
            ),
            (
                "use a::S;\nfn f(x: &[S]) { for y in x { y.go(); } }\n",
                "a|S.go",
            ),
            (
                "use a::S;\nfn f(x: Vec<S>) { for y in x.iter() { y.go(); } }\n",
                "a|S.go",
            ),
            ("use a::S;\nfn f(x: &[S]) { x[0].go(); }\n", "a|S.go"),
            (
                "use a::S;\nconst X: &[&dyn S] = &[];\nfn f() { for y in X.iter() { y.go(); } }\n",
                "a|S.go",
            ),
            (
                "use a::S;\nenum E { A(S) }\nfn f(x: E) { match x { E::A(y) => y.go() } }\n",
                "a|S.go",
            ),
            (
                "use a::S;\nstruct R { s: S }\nfn f(r: R) { let R { s } = r; s.go(); }\n",
                "a|S.go",
            ),
            (
                "use a::B;\nstruct R<T> { s: T }\nimpl<M: B> R<M> { fn f(&self) { self.s.go(); } }\n",
                "a|B.go",
            ),
        ] {
            assert_eq!(receivers(source), [expected], "{source}");
        }
    }

    #[test]
    fn rust_receivers_without_a_declared_type_have_no_binding() {
        for source in [
            "fn f(x: _) { x.go(); }\n",
            "fn f<T>(x: T) { x.go(); }\n",
            "fn f(x: T::Item) { x.go(); }\n",
            "fn f() { let x = a.b(); x.go(); }\n",
            "fn f(x: S) { let x = y; x.go(); }\n",
            "fn f(x: S) { y.map(|x| x.go()); }\n",
            "struct S;\nfn f(x: S) { x.field.go(); }\n",
            "fn f(x: S) { fn g() { x.go(); } }\n",
            "fn f(x: (S, S)) { x.0.go(); }\n",
            "fn f(x: S) { match z { y => y.go() } }\n",
            "fn f(x: S) { x[0].go(); }\n",
        ] {
            assert_eq!(receivers(source), [""; 0], "{source}");
        }
    }

    #[test]
    fn rust_implemented_traits_and_renames_are_recorded_for_lookup() {
        let (_, bindings) = scan(
            "use a::{Tr, S};\nextern crate grep_matcher as matcher;\npub use b::C as D;\n\
             type R = S;\nimpl Tr for S {}\nimpl<T> Tr for T {}\ntrait Sub: Tr {}\n\
             impl std::fmt::Debug for S {}\nstruct Q { s: Box<S>, t: (u8, S) }\n",
        );
        let classes: Vec<String> = bindings
            .classes
            .iter()
            .map(|row| {
                format!(
                    "{}:{}.{} {}",
                    row.definition_line,
                    row.qualified_class,
                    row.name,
                    row.target.module.as_deref().unwrap_or("-")
                )
            })
            .collect();
        assert_eq!(classes, ["5:S.Tr a", "6:*.Tr a", "7:Sub.Tr a"]);
        let exports: Vec<String> = bindings
            .exports
            .iter()
            .map(|(name, target)| {
                format!(
                    "{name}={}|{}",
                    target.module.as_deref().unwrap_or("-"),
                    target.name
                )
            })
            .collect();
        assert_eq!(
            exports,
            ["D=b|C", "Q.s=a|S", "R=a|S", "matcher=-|grep_matcher"]
        );
    }

    #[test]
    fn rust_derive_paths_survive_spacing_and_comments() {
        for args in [
            "de::Tr, Other",
            "de :: Tr, /* document why */ Other",
            "de/* namespace */::/* trait */Tr, Other,",
            "de::Tr, // document why\n Other",
            "de::r#Tr, Other",
        ] {
            let source = format!("use a as de; use b::Other; #[derive({args})] struct S;");
            let (_, bindings) = scan(&source);
            let actual: Vec<_> = bindings
                .classes
                .iter()
                .map(|row| (row.name.as_str(), row.target.module.as_deref()))
                .collect();
            assert_eq!(
                actual,
                [("Tr", Some("a")), ("Other", Some("b"))],
                "{source}"
            );
        }
    }

    #[test]
    fn rust_derive_paths_accept_names_with_their_own_token_kind() {
        for name in ["default", "union", "gen", "str", "u8"] {
            let source = format!("use a as {name}; #[derive({name}::Tr, {name}::r#Un)] struct S;");
            let (_, bindings) = scan(&source);
            let actual: Vec<_> = bindings
                .classes
                .iter()
                .map(|row| (row.name.as_str(), row.target.module.as_deref()))
                .collect();
            assert_eq!(actual, [("Tr", Some("a")), ("Un", Some("a"))], "{source}");
        }
    }

    #[test]
    fn rust_derive_token_paths_require_valid_segments_and_the_builtin_attribute() {
        for (attribute, declaration, expected) in [
            ("#[derive(/* comment */ Tr)]", "enum E { A }", vec!["Tr"]),
            (
                "#[derive(Tr, Other)]",
                "union E { a: u8 }",
                vec!["Tr", "Other"],
            ),
            ("#[de::derive(Tr)]", "struct E;", vec![]),
            ("#[derive(de Tr, Other)]", "struct E;", vec!["Other"]),
            ("#[derive(de(Tr), Other)]", "struct E;", vec!["Other"]),
            ("#[derive(de::, Other)]", "struct E;", vec!["Other"]),
            ("#[derive(Tr,)]", "struct E;", vec!["Tr"]),
        ] {
            let source = format!("use a::Tr; use b::Other; {attribute} {declaration}");
            let (_, bindings) = scan(&source);
            let actual: Vec<_> = bindings
                .classes
                .iter()
                .map(|row| row.name.as_str())
                .collect();
            assert_eq!(actual, expected, "{source}");
        }
    }

    #[test]
    fn rust_uses_in_macro_arguments_keep_their_position() {
        let source =
            "use de::{Kind, S};\nfn f(é: S) {\n    assert_eq!(é.go(),\n        Kind::A);\n}\n";
        let (refs, bindings) = scan(source);
        let kind = refs
            .iter()
            .find(|row| row.to_name == "de::Kind" && row.kind == ReferenceKind::TypeHint)
            .unwrap();
        assert_eq!((kind.line, kind.col), (4, 8));
        assert_ne!(kind.macro_mask, 0);
        let call = refs
            .iter()
            .find(|row| row.to_name == "go" && row.kind == ReferenceKind::Call)
            .unwrap();
        let bound = &bindings.references[0];
        assert_eq!((bound.line, bound.col), (call.line, call.col));
    }
}
