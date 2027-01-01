//! Resolves Rust paths and declared receivers from indexed rows.
//!
//! [`super::external`] proves call targets by reading sources under a read
//! budget. Type and value uses are far more numerous, and the parser already
//! records them by the path their `use` spells, so this walk needs only the
//! symbols and import rows of the modules a path passes through, and the
//! manifests that name the project's crates.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::Result;
use codesage_parser::rust_uses::{
    DEREFERENCED, RustType, SLICE, hands_out_argument, parse_rust_type,
};
use codesage_protocol::python::PythonBindingTarget;
use codesage_protocol::{Language, Reference, ReferenceKind, Symbol, SymbolKind, Visibility};
use codesage_storage::Database;

use super::{Module, module_files};
use crate::bundle::rust_crate_layout;
use crate::receiver::{Receiver, ReceiverScope, bind_method};

/// Modules one path may pass through, counting re-exports and globs.
const MAX_STEPS: usize = 256;
/// Re-exports one path may follow in a chain.
const MAX_CHAIN: usize = 32;
/// Manifests read for one request.
const MAX_MANIFESTS: usize = 256;
/// Supertraits followed for one method.
const MAX_TRAITS: usize = 32;
/// `Deref` implementations followed for one method.
const MAX_DEREFERENCES: usize = 4;

/// The items a path's last segment may name.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Want {
    Type,
    Value,
    Any,
}

impl Want {
    fn admits(self, kind: SymbolKind) -> bool {
        let is_type = matches!(
            kind,
            SymbolKind::Struct | SymbolKind::Enum | SymbolKind::Trait
        );
        match self {
            Self::Type => is_type || kind == SymbolKind::Constant,
            Self::Value => matches!(
                kind,
                SymbolKind::Function | SymbolKind::Method | SymbolKind::Constant
            ),
            Self::Any => is_type || Self::Value.admits(kind),
        }
    }
}

/// The innermost definition around a symbol.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Owner {
    File,
    Module(usize),
    /// An impl, for an associated type or constant.
    Impl,
    Body,
}

#[derive(Default)]
struct FileItems {
    symbols: Vec<(Symbol, Owner)>,
    imports: Vec<String>,
    globs: Vec<String>,
}

#[derive(Default)]
struct Package {
    /// The library root and every other target root the manifest names.
    library: Option<String>,
    roots: Vec<String>,
    name: String,
    proc_macro: bool,
    dependencies: HashMap<String, String>,
    /// Dependencies outside the project.
    external: HashSet<String>,
}

struct Implementation {
    file: String,
    /// The implementing type's path; empty for a type parameter.
    ty: String,
    /// The trait's path.
    implemented: String,
    /// Traits a type parameter has to implement.
    required: Vec<String>,
}

fn joined(target: &PythonBindingTarget) -> String {
    match &target.module {
        Some(module) => format!("{module}::{}", target.name),
        None => target.name.clone(),
    }
}

fn leaf(path: &str) -> &str {
    path.rsplit("::").next().unwrap_or(path)
}

fn capitalized(segment: &str) -> bool {
    segment.starts_with(char::is_uppercase)
}

fn is_std(segment: &str) -> bool {
    matches!(segment, "std" | "core" | "alloc" | "proc_macro")
}

/// Whether `name`, which nothing in the project supplies, is a standard type
/// or trait that a file names without a path to it.
fn is_std_type(name: &str) -> bool {
    matches!(
        name,
        "Rc" | "Arc"
            | "Option"
            | "Result"
            | "Vec"
            | "String"
            | "Box"
            | "Iterator"
            | "IntoIterator"
            | "DoubleEndedIterator"
            | "ExactSizeIterator"
            | "Clone"
            | "Copy"
            | "Send"
            | "Sync"
            | "Sized"
            | "Drop"
            | "Fn"
            | "FnMut"
            | "FnOnce"
            | "AsRef"
            | "AsMut"
            | "Into"
            | "From"
            | "TryFrom"
            | "TryInto"
            | "FromIterator"
            | "Extend"
            | "Default"
            | "Eq"
            | "PartialEq"
            | "Ord"
            | "PartialOrd"
            | "ToOwned"
            | "ToString"
            | "str"
            | "char"
            | "bool"
            | "u8"
            | "u16"
            | "u32"
            | "u64"
            | "u128"
            | "usize"
            | "i8"
            | "i16"
            | "i32"
            | "i64"
            | "i128"
            | "isize"
            | "f32"
            | "f64"
            | SLICE
    )
}

fn directory(file: &str) -> &str {
    file.rsplit_once('/').map_or("", |(directory, _)| directory)
}

fn below(directory: &str, name: &str) -> String {
    if directory.is_empty() {
        name.to_string()
    } else {
        format!("{directory}/{name}")
    }
}

/// The type name `qualified`, a method's qualified name, starts with:
/// `Foo<'a, T>::new` gives `Foo`.
fn method_owner(symbol: &Symbol) -> Option<&str> {
    let owner = symbol
        .qualified_name
        .strip_suffix(symbol.name.as_str())?
        .strip_suffix("::")?;
    let mut owner = owner.trim_start();
    loop {
        let shorter = owner
            .trim_start_matches(['&', '*'])
            .trim_start()
            .trim_start_matches("mut ")
            .trim_start_matches("const ")
            .trim_start_matches("dyn ")
            .trim_start();
        let shorter = match shorter.strip_prefix('\'') {
            Some(lifetime) => lifetime
                .split_once(char::is_whitespace)
                .map_or("", |(_, rest)| rest),
            None => shorter,
        };
        if shorter == owner {
            break;
        }
        owner = shorter;
    }
    let owner = owner.split('<').next()?.trim_end();
    (!owner.is_empty()).then_some(owner)
}

/// The file and name of a type; no file for one outside the project.
type OwnerKey = (String, String);

#[derive(Default)]
pub(super) struct RustPaths {
    root: Option<PathBuf>,
    prepared: bool,
    files: HashMap<String, Arc<FileItems>>,
    named: HashMap<String, Arc<Vec<Symbol>>>,
    packages: HashMap<String, Option<Arc<Package>>>,
    manifests: HashMap<String, Option<Arc<toml::Value>>>,
    libraries: Option<Arc<HashMap<String, String>>>,
    implementations: Option<Arc<HashMap<String, Vec<Implementation>>>>,
    traits: HashMap<OwnerKey, Arc<Vec<Symbol>>>,
    type_files: HashMap<String, Arc<HashSet<String>>>,
    /// By method name, then by the type or trait whose body defines it, so a
    /// name a thousand types define is read once and not once per receiver.
    methods: HashMap<String, Arc<HashMap<OwnerKey, Vec<Symbol>>>>,
    /// By type name, then by type, as indices into `implementations`.
    implementors: HashMap<String, Arc<HashMap<OwnerKey, Vec<usize>>>>,
    resolved: HashMap<(String, String, Want), Vec<Symbol>>,
    /// Paths by file that name something outside the project.
    outside: HashSet<(String, String)>,
    /// The `Target` of a type's `Deref`, with the file that writes it.
    dereferenced: HashMap<OwnerKey, (String, PythonBindingTarget)>,
}

/// [`RustPaths`] over one project's module map.
pub(super) struct RustScope<'a> {
    pub(super) paths: &'a mut RustPaths,
    pub(super) modules: &'a HashMap<String, Vec<Module>>,
}

struct Trail {
    visited: HashSet<(String, String)>,
    /// Globs the walk is inside of.
    globs: usize,
    /// Paths the walk is inside of.
    depth: usize,
    /// Whether an import led out of the project, which answers what the path
    /// names although the index holds no definition.
    outside: bool,
}

impl RustScope<'_> {
    /// Definitions a type use, value use, qualified call, or typed method call
    /// in a Rust file names; `None` when the row has to resolve by name instead.
    pub(super) fn declared_targets(
        &mut self,
        db: &Database,
        row: &Reference,
    ) -> Result<Option<Vec<Symbol>>> {
        let want = match row.kind {
            ReferenceKind::Call => {
                let Some(target) = db.python_reference_binding(row)? else {
                    return Ok(None);
                };
                if row.to_name.contains("::") {
                    let found = self.named(db, &row.from_file, &joined(&target), Want::Any)?;
                    return Ok((found.len() == 1).then_some(found));
                }
                return bind_method(db, self, &row.from_file, &target);
            }
            ReferenceKind::TypeHint => Want::Type,
            ReferenceKind::ValueUse => Want::Value,
            _ => return Ok(None),
        };
        let found = self.named(db, &row.from_file, &row.to_name, want)?;
        if found.is_empty()
            && want == Want::Type
            && !row.to_name.contains("::")
            && self.file(db, &row.from_file)?.globs.is_empty()
        {
            // The type of an impl block, which needs no visible binding (a
            // macro may supply it).
            return Ok(None);
        }
        Ok(Some(found))
    }

    /// Definitions the path of an import or an implemented trait reaches.
    pub(super) fn path_targets(
        &mut self,
        db: &Database,
        file: &str,
        path: &str,
    ) -> Result<Vec<Symbol>> {
        self.named(db, file, path, Want::Any)
    }

    fn named(&mut self, db: &Database, file: &str, path: &str, want: Want) -> Result<Vec<Symbol>> {
        codesage_protocol::work::checkpoint()?;
        let key = (file.to_string(), path.to_string(), want);
        if let Some(found) = self.paths.resolved.get(&key) {
            return Ok(found.clone());
        }
        let segments: Vec<&str> = path
            .split("::")
            .map(|segment| segment.trim().trim_start_matches("r#"))
            .collect();
        let mut trail = Trail {
            visited: HashSet::new(),
            globs: 0,
            depth: 0,
            outside: false,
        };
        let found = if let [name] = segments.as_slice() {
            let items = self.file(db, file)?;
            let own: Vec<Symbol> = items
                .symbols
                .iter()
                .filter(|(symbol, owner)| {
                    symbol.name == *name
                        && want.admits(symbol.kind)
                        && symbol.kind != SymbolKind::Method
                        && *owner != Owner::Impl
                })
                .map(|(symbol, _)| symbol.clone())
                .collect();
            if own.is_empty() {
                self.item(db, file, None, name, want, true, &mut trail)?
            } else {
                own
            }
        } else {
            self.path(db, file, &segments, want, &mut trail)?
        };
        let found = distinct(found);
        if found.is_empty() && (trail.outside || segments.len() == 1 && is_std_type(segments[0])) {
            self.paths
                .outside
                .insert((file.to_string(), path.to_string()));
        }
        self.paths.resolved.insert(key, found.clone());
        Ok(found)
    }

    /// Whether `head`, the first segment of a path in `file`, is a crate that
    /// is no part of the project.
    fn is_external(&mut self, db: &Database, file: &str, head: &str) -> Result<bool> {
        if is_std(head) {
            return Ok(true);
        }
        if head.is_empty() || matches!(head, "crate" | "self" | "super") || capitalized(head) {
            return Ok(false);
        }
        Ok(match self.package(db, file)? {
            Some(package) => package.external.contains(&head.replace('-', "_")),
            None => self.library(db, file, head)?.is_none(),
        })
    }

    fn file(&mut self, db: &Database, file: &str) -> Result<Arc<FileItems>> {
        if let Some(items) = self.paths.files.get(file) {
            return Ok(Arc::clone(items));
        }
        let mut items = FileItems::default();
        let mut symbols = db.symbols_for_file(file)?;
        symbols.sort_by_key(|symbol| {
            (
                (symbol.line_start, symbol.col_start),
                std::cmp::Reverse((symbol.line_end, symbol.col_end)),
            )
        });
        let mut around: Vec<(usize, (u32, u32), SymbolKind)> = Vec::new();
        for (index, symbol) in symbols.into_iter().enumerate() {
            let start = (symbol.line_start, symbol.col_start);
            while around.last().is_some_and(|(_, end, _)| *end <= start) {
                around.pop();
            }
            let owner = match around.last() {
                None if symbol.kind == SymbolKind::Constant && symbol.col_start > 0 => Owner::Impl,
                None => Owner::File,
                Some((module, _, SymbolKind::Module)) => Owner::Module(*module),
                Some(_) => Owner::Body,
            };
            around.push((index, (symbol.line_end, symbol.col_end), symbol.kind));
            items.symbols.push((symbol, owner));
        }
        if let Some(id) = db.file_id_for_path(file)? {
            for (name, kind) in db.refs_outgoing_for_file_id(id)? {
                if kind != ReferenceKind::Import || name.starts_with("./") {
                    continue;
                }
                match name.strip_suffix("::*") {
                    Some(glob) => items.globs.push(glob.to_string()),
                    None => items.imports.push(name),
                }
            }
        }
        items.imports.sort();
        items.imports.dedup();
        items.globs.sort();
        items.globs.dedup();
        let items = Arc::new(items);
        self.paths
            .files
            .insert(file.to_string(), Arc::clone(&items));
        Ok(items)
    }

    /// What `segments` names from the top of `file`.
    fn path(
        &mut self,
        db: &Database,
        file: &str,
        segments: &[&str],
        want: Want,
        trail: &mut Trail,
    ) -> Result<Vec<Symbol>> {
        if trail.depth >= MAX_CHAIN {
            return Ok(Vec::new());
        }
        trail.depth += 1;
        let found = self.path_from(db, file, segments, want, trail);
        trail.depth -= 1;
        found
    }

    fn path_from(
        &mut self,
        db: &Database,
        file: &str,
        segments: &[&str],
        want: Want,
        trail: &mut Trail,
    ) -> Result<Vec<Symbol>> {
        codesage_protocol::work::checkpoint()?;
        if trail.visited.len() >= MAX_STEPS
            || !trail
                .visited
                .insert((file.to_string(), segments.join("::")))
        {
            return Ok(Vec::new());
        }
        let Some((head, rest)) = segments.split_first() else {
            return Ok(Vec::new());
        };
        if rest.is_empty() {
            return match *head {
                "crate" | "self" | "super" => Ok(Vec::new()),
                _ => self.item(db, file, None, head, want, true, trail),
            };
        }
        match *head {
            "" => {
                trail.outside |= self.is_external(db, file, rest[0])?;
                return self.crate_item(db, file, rest, want, trail);
            }
            "crate" => {
                let mut found = Vec::new();
                for root in self.roots(db, file)? {
                    found.extend(self.below_root(db, &root, rest, want, trail)?);
                }
                return Ok(found);
            }
            "self" => return self.within(db, file, None, rest, want, true, trail),
            "super" => {
                let mut found = Vec::new();
                for parent in self.parents(db, file)? {
                    found.extend(if rest[0] == "super" {
                        self.path(db, &parent, rest, want, trail)?
                    } else {
                        self.within(db, &parent, None, rest, want, true, trail)?
                    });
                }
                return Ok(found);
            }
            _ => {}
        }
        let found = self.within(db, file, None, segments, want, false, trail)?;
        if !found.is_empty() {
            return Ok(found);
        }
        if self.is_external(db, file, head)? {
            trail.outside = true;
            return Ok(found);
        }
        let found = self.crate_item(db, file, segments, want, trail)?;
        if !found.is_empty() || self.library(db, file, head)?.is_some() {
            return Ok(found);
        }
        self.through_globs(db, file, segments, want, trail)
    }

    /// A path whose first segment is a crate `file`'s package can name.
    fn crate_item(
        &mut self,
        db: &Database,
        file: &str,
        segments: &[&str],
        want: Want,
        trail: &mut Trail,
    ) -> Result<Vec<Symbol>> {
        let Some((head, rest)) = segments.split_first() else {
            return Ok(Vec::new());
        };
        if rest.is_empty() || is_std(head) {
            return Ok(Vec::new());
        }
        let Some(library) = self.library(db, file, head)? else {
            return Ok(Vec::new());
        };
        self.below_root(db, &library, rest, want, trail)
    }

    /// What `segments` names from the crate root `root`. A module or
    /// re-export that a macro writes there leaves no row, so past it the walk
    /// goes on in the crates the package depends on, then by `hidden`.
    fn below_root(
        &mut self,
        db: &Database,
        root: &str,
        segments: &[&str],
        want: Want,
        trail: &mut Trail,
    ) -> Result<Vec<Symbol>> {
        let found = self.within(db, root, None, segments, want, true, trail)?;
        // A glob may not reach the name at all.
        let guess = trail.globs > 0 && segments.len() == 1;
        if !found.is_empty() || guess || trail.outside {
            return Ok(found);
        }
        for library in self.reexported(db, root)? {
            if trail
                .visited
                .insert((library.clone(), format!("::{}", segments.join("::"))))
            {
                let found = self.within(db, &library, None, segments, want, true, trail)?;
                if !found.is_empty() {
                    return Ok(found);
                }
            }
        }
        let found = self.hidden(db, root, segments, want, true)?;
        if !found.is_empty() {
            return Ok(found);
        }
        self.hidden(db, root, segments, want, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn within(
        &mut self,
        db: &Database,
        file: &str,
        module: Option<usize>,
        segments: &[&str],
        want: Want,
        globs: bool,
        trail: &mut Trail,
    ) -> Result<Vec<Symbol>> {
        let Some((head, rest)) = segments.split_first() else {
            return Ok(Vec::new());
        };
        if rest.is_empty() {
            return self.item(db, file, module, head, want, globs, trail);
        }
        let items = self.file(db, file)?;
        let owner = module.map_or(Owner::File, Owner::Module);
        for (index, (symbol, around)) in items.symbols.iter().enumerate() {
            if *around == owner
                && symbol.kind == SymbolKind::Module
                && symbol.name == *head
                && symbol.line_end > symbol.line_start
            {
                let found = self.within(db, file, Some(index), rest, want, globs, trail)?;
                if !found.is_empty() {
                    return Ok(found);
                }
            }
        }
        if module.is_none() {
            for child in self.children(db, file, head)? {
                let found = self.within(db, &child, None, rest, want, true, trail)?;
                if !found.is_empty() {
                    return Ok(found);
                }
            }
        }
        for (symbol, around) in &items.symbols {
            if *around == owner
                && symbol.name == *head
                && Want::Type.admits(symbol.kind)
                && capitalized(head)
            {
                if symbol.kind == SymbolKind::Constant
                    && let Some(alias) = db.python_export_binding(file, head)?
                {
                    let alias = joined(&alias);
                    let mut path: Vec<&str> = alias.split("::").collect();
                    path.extend_from_slice(rest);
                    return self.path(db, file, &path, want, trail);
                }
                return self.member(db, symbol, rest, want);
            }
        }
        let mut found = Vec::new();
        for import in &items.imports {
            if leaf(import) == *head {
                let mut path: Vec<&str> = import.split("::").collect();
                path.extend_from_slice(rest);
                if path != segments {
                    found.extend(self.path(db, file, &path, want, trail)?);
                }
            }
        }
        if found.is_empty()
            && let Some(alias) = db.python_export_binding(file, head)?
        {
            let alias = joined(&alias);
            let mut path: Vec<&str> = alias.split("::").collect();
            path.extend_from_slice(rest);
            found.extend(self.path(db, file, &path, want, trail)?);
        }
        if found.is_empty() && globs {
            found = self.through_globs(db, file, segments, want, trail)?;
        }
        Ok(found)
    }

    #[allow(clippy::too_many_arguments)]
    fn item(
        &mut self,
        db: &Database,
        file: &str,
        module: Option<usize>,
        name: &str,
        want: Want,
        globs: bool,
        trail: &mut Trail,
    ) -> Result<Vec<Symbol>> {
        let items = self.file(db, file)?;
        let owner = module.map_or(Owner::File, Owner::Module);
        let own: Vec<Symbol> = items
            .symbols
            .iter()
            .filter(|(symbol, around)| {
                *around == owner
                    && symbol.name == name
                    && symbol.kind != SymbolKind::Method
                    && want.admits(symbol.kind)
            })
            .map(|(symbol, _)| symbol.clone())
            .collect();
        if !own.is_empty() {
            return Ok(own);
        }
        let mut found = Vec::new();
        for import in &items.imports {
            if leaf(import) == name && import != name {
                let path: Vec<&str> = import.split("::").collect();
                found.extend(self.path(db, file, &path, want, trail)?);
            }
        }
        if found.is_empty()
            && let Some(alias) = db.python_export_binding(file, name)?
        {
            let alias = joined(&alias);
            if alias.contains("::") {
                let path: Vec<&str> = alias.split("::").collect();
                found.extend(self.path(db, file, &path, want, trail)?);
            } else if alias != name
                && trail
                    .visited
                    .insert((file.to_string(), format!("={alias}")))
            {
                found.extend(self.item(db, file, None, &alias, want, false, trail)?);
            }
        }
        if found.is_empty() && globs {
            found = self.through_globs(db, file, &[name], want, trail)?;
        }
        Ok(found)
    }

    fn through_globs(
        &mut self,
        db: &Database,
        file: &str,
        segments: &[&str],
        want: Want,
        trail: &mut Trail,
    ) -> Result<Vec<Symbol>> {
        let items = self.file(db, file)?;
        let mut found = Vec::new();
        for glob in &items.globs {
            let mut path: Vec<&str> = glob.split("::").collect();
            if self.is_external(db, file, path[0])? {
                continue;
            }
            path.extend_from_slice(segments);
            trail.globs += 1;
            let reached = self.path(db, file, &path, want, trail);
            trail.globs -= 1;
            found.extend(reached?);
        }
        Ok(found)
    }

    /// What `rest` names on the type `owner`: the type itself for an
    /// associated type or variant, a constant or function for a value.
    fn member(
        &mut self,
        db: &Database,
        owner: &Symbol,
        rest: &[&str],
        want: Want,
    ) -> Result<Vec<Symbol>> {
        let [name] = rest else {
            return Ok(Vec::new());
        };
        if want == Want::Type {
            return Ok(vec![owner.clone()]);
        }
        let methods = self.methods(db, &Receiver::Type(Box::new(owner.clone())), name)?;
        if !methods.is_empty() {
            return Ok(methods);
        }
        // An associated constant records no owner; it is indented in its impl.
        let constants: Vec<Symbol> = self
            .definitions(db, name)?
            .iter()
            .filter(|symbol| {
                symbol.kind == SymbolKind::Constant
                    && symbol.col_start > 0
                    && symbol.file_path == owner.file_path
            })
            .cloned()
            .collect();
        Ok(if constants.len() == 1 {
            constants
        } else {
            Vec::new()
        })
    }

    /// The project libraries whose items the crate rooted at `root` can
    /// re-export; a procedural macro crate exports none.
    fn reexported(&mut self, db: &Database, root: &str) -> Result<Vec<String>> {
        let mut libraries: Vec<String> = match self.package(db, root)? {
            Some(package) if !package.proc_macro => {
                package.dependencies.values().cloned().collect()
            }
            _ => return Ok(Vec::new()),
        };
        libraries.sort();
        let mut exporting = Vec::new();
        for library in libraries {
            if self
                .package(db, &library)?
                .is_none_or(|package| !package.proc_macro)
            {
                exporting.push(library);
            }
        }
        Ok(exporting)
    }

    /// A definition below the crate rooted at `root` that no declaration in
    /// the index leads to, because a macro writes the module or re-export: the
    /// project's only visible one of that name whose module path ends as
    /// `segments` do.
    fn hidden(
        &mut self,
        db: &Database,
        root: &str,
        segments: &[&str],
        want: Want,
        same_crate: bool,
    ) -> Result<Vec<Symbol>> {
        let Some((name, modules)) = segments.split_last() else {
            return Ok(Vec::new());
        };
        if modules.iter().any(|module| capitalized(module))
            || self
                .package(db, root)?
                .is_some_and(|package| package.proc_macro)
        {
            return Ok(Vec::new());
        }
        let mut sources = vec![directory(root).to_string()];
        if !same_crate {
            sources.extend(
                self.reexported(db, root)?
                    .iter()
                    .map(|library| directory(library).to_string()),
            );
        }
        let mut candidates = Vec::new();
        for symbol in self.definitions(db, name)?.iter() {
            if !want.admits(symbol.kind)
                || symbol.kind == SymbolKind::Method
                || symbol.is_test
                || symbol.visibility == Some(Visibility::Module)
                || !same_crate && symbol.visibility != Some(Visibility::Public)
                || !sources
                    .iter()
                    .any(|source| symbol.file_path.starts_with(&below(source, "")))
            {
                continue;
            }
            let items = self.file(db, &symbol.file_path)?;
            if !items.symbols.iter().any(|(own, owner)| {
                *owner == Owner::File
                    && own.line_start == symbol.line_start
                    && same_definition(own, symbol)
            }) {
                continue;
            }
            let path = self.module_path(&symbol.file_path);
            if path.ends_with(modules) {
                candidates.push(symbol.clone());
            }
        }
        // `cfg` variants of one item share its file.
        if candidates
            .iter()
            .any(|other| !same_definition(other, &candidates[0]))
        {
            candidates.clear();
        }
        Ok(candidates)
    }

    /// The module segments a file's location gives it below its crate root.
    fn module_path<'f>(&self, file: &'f str) -> Vec<&'f str> {
        let below = match rust_crate_layout(file) {
            Some((root, _)) => &file[root.len()..],
            None => file,
        };
        let mut path: Vec<&str> = below.trim_end_matches(".rs").split('/').collect();
        if matches!(path.last(), Some(&"mod" | &"lib" | &"main")) {
            path.pop();
        }
        path
    }

    fn definitions(&mut self, db: &Database, name: &str) -> Result<Arc<Vec<Symbol>>> {
        if let Some(symbols) = self.paths.named.get(name) {
            return Ok(Arc::clone(symbols));
        }
        let mut symbols = db.find_symbols(name, None)?;
        symbols.retain(|symbol| symbol.file_path.ends_with(".rs"));
        let symbols = Arc::new(symbols);
        self.paths
            .named
            .insert(name.to_string(), Arc::clone(&symbols));
        Ok(symbols)
    }

    fn existing(&self, db: &Database, candidates: Vec<String>) -> Result<Vec<String>> {
        let mut found = Vec::new();
        for candidate in candidates {
            if db.file_id_for_path(&candidate)?.is_some() && !found.contains(&candidate) {
                found.push(candidate);
            }
        }
        Ok(found)
    }

    fn is_root(&mut self, db: &Database, file: &str) -> Result<bool> {
        Ok(self
            .modules
            .get(file)
            .into_iter()
            .flatten()
            .any(|context| context.root_file == file)
            || rust_crate_layout(file).is_some_and(|(_, root)| root)
            || self
                .package(db, file)?
                .is_some_and(|package| package.roots.iter().any(|root| root == file)))
    }

    /// Files `mod name;` in `file` can load.
    fn children(&mut self, db: &Database, file: &str, name: &str) -> Result<Vec<String>> {
        let parent = if file.ends_with("/mod.rs") || self.is_root(db, file)? {
            directory(file).to_string()
        } else {
            file.trim_end_matches(".rs").to_string()
        };
        let mut children = self.existing(db, module_files(&below(&parent, name)))?;
        // `src/lib.rs` is no module of the binary beside it, nor of itself.
        children.retain(|child| child != file && !matches!(name, "lib" | "main"));
        Ok(children)
    }

    fn parents(&mut self, db: &Database, file: &str) -> Result<Vec<String>> {
        let contexts: Vec<Module> = self
            .modules
            .get(file)
            .into_iter()
            .flatten()
            .filter(|context| !context.path.is_empty())
            .cloned()
            .collect();
        if !contexts.is_empty() {
            let mut parents = Vec::new();
            for context in contexts {
                let above = &context.path[..context.path.len() - 1];
                parents.extend(if above.is_empty() {
                    vec![context.root_file.clone()]
                } else {
                    module_files(&format!("{}{}", context.root_dir, above.join("/")))
                });
            }
            return self.existing(db, parents);
        }
        if self.is_root(db, file)? {
            return Ok(Vec::new());
        }
        let own = directory(file);
        let above = if file.ends_with("/mod.rs") {
            directory(own)
        } else {
            own
        };
        let mut parents = vec![below(above, "mod.rs"), format!("{above}.rs")];
        let roots = self.roots(db, file)?;
        parents.extend(roots.into_iter().filter(|root| directory(root) == above));
        self.existing(db, parents)
    }

    /// The root files of the crates `file` belongs to.
    fn roots(&mut self, db: &Database, file: &str) -> Result<Vec<String>> {
        let mut roots: Vec<String> = self
            .modules
            .get(file)
            .into_iter()
            .flatten()
            .map(|context| context.root_file.clone())
            .collect();
        roots.dedup();
        if !roots.is_empty() {
            return Ok(roots);
        }
        if rust_crate_layout(file).is_some_and(|(_, root)| root) {
            return Ok(vec![file.to_string()]);
        }
        if let Some(package) = self.package(db, file)? {
            // The target whose directory holds the file most closely.
            let holding: Vec<&String> = package
                .roots
                .iter()
                .filter(|root| *root == file || file.starts_with(&below(directory(root), "")))
                .collect();
            if let Some(depth) = holding.iter().map(|root| directory(root).len()).max() {
                return Ok(holding
                    .into_iter()
                    .filter(|root| directory(root).len() == depth)
                    .cloned()
                    .collect());
            }
        }
        match rust_crate_layout(file) {
            Some((source, _)) => self.existing(
                db,
                vec![format!("{source}lib.rs"), format!("{source}main.rs")],
            ),
            None => Ok(Vec::new()),
        }
    }

    /// The library root `name` stands for in `file`'s package.
    fn library(&mut self, db: &Database, file: &str, name: &str) -> Result<Option<String>> {
        let name = name.replace('-', "_");
        if let Some(package) = self.package(db, file)? {
            if package.name == name {
                return Ok(package.library.clone());
            }
            return Ok(package.dependencies.get(&name).cloned());
        }
        // A file outside every package: go by the names of the libraries.
        if self.paths.libraries.is_none() {
            let mut libraries = HashMap::new();
            for path in db.indexed_files_with_prefix("")? {
                if let Some(package) = path.strip_suffix("/src/lib.rs") {
                    let name = match self.manifest(db, package) {
                        Some(manifest) if manifest.get("package").is_some() => {
                            library_of(package, &manifest).0
                        }
                        _ => package
                            .rsplit('/')
                            .next()
                            .unwrap_or(package)
                            .replace('-', "_"),
                    };
                    libraries.insert(name, path.clone());
                }
            }
            self.paths.libraries = Some(Arc::new(libraries));
        }
        Ok(self
            .paths
            .libraries
            .as_ref()
            .and_then(|libraries| libraries.get(&name).cloned()))
    }

    fn manifest(&mut self, db: &Database, directory: &str) -> Option<Arc<toml::Value>> {
        if let Some(manifest) = self.paths.manifests.get(directory) {
            return manifest.clone();
        }
        if !self.paths.prepared {
            self.paths.root = super::external::project_root(db);
            self.paths.prepared = true;
        }
        let read = || -> Option<toml::Value> {
            let path = below(directory, "Cargo.toml");
            let source = codesage_parser::source::read_indexable_file(
                self.paths.root.as_deref()?,
                Path::new(&path),
            )
            .ok()??;
            toml::from_str(std::str::from_utf8(&source.bytes).ok()?).ok()
        };
        // A directory without a manifest is remembered, but does not count.
        let manifest = if self.paths.manifests.values().flatten().count() < MAX_MANIFESTS {
            read().map(Arc::new)
        } else {
            None
        };
        self.paths
            .manifests
            .insert(directory.to_string(), manifest.clone());
        manifest
    }

    /// The package whose directory holds `file`.
    fn package(&mut self, db: &Database, file: &str) -> Result<Option<Arc<Package>>> {
        let own = directory(file).to_string();
        if let Some(package) = self.paths.packages.get(&own) {
            return Ok(package.clone());
        }
        let mut current = own.as_str();
        let package = loop {
            if let Some(manifest) = self.manifest(db, current)
                && manifest.get("package").is_some()
            {
                break Some(Arc::new(self.read_package(db, current, &manifest)?));
            }
            if current.is_empty() {
                break None;
            }
            current = directory(current);
        };
        self.paths.packages.insert(own, package.clone());
        Ok(package)
    }

    fn read_package(
        &mut self,
        db: &Database,
        directory: &str,
        manifest: &toml::Value,
    ) -> Result<Package> {
        let (name, library) = library_of(directory, manifest);
        let mut roots: Vec<String> = library.iter().cloned().collect();
        for table in ["bin", "test", "bench", "example"] {
            for target in manifest
                .get(table)
                .and_then(toml::Value::as_array)
                .into_iter()
                .flatten()
            {
                if let Some(path) = target.get("path").and_then(toml::Value::as_str) {
                    roots.extend(normalized(directory, path));
                }
            }
        }
        roots.push(below(directory, "src/main.rs"));
        roots.push(below(directory, "build.rs"));
        let mut package = Package {
            library: match library {
                Some(library) => self.existing(db, vec![library])?.pop(),
                None => None,
            },
            roots: self.existing(db, roots)?,
            name,
            proc_macro: manifest
                .get("lib")
                .and_then(|lib| lib.get("proc-macro"))
                .and_then(toml::Value::as_bool)
                == Some(true),
            dependencies: HashMap::new(),
            external: HashSet::new(),
        };
        let mut tables = vec![manifest];
        tables.extend(
            manifest
                .get("target")
                .and_then(toml::Value::as_table)
                .into_iter()
                .flat_map(|targets| targets.values()),
        );
        for table in tables {
            for kind in ["dependencies", "dev-dependencies", "build-dependencies"] {
                for (key, dependency) in table
                    .get(kind)
                    .and_then(toml::Value::as_table)
                    .into_iter()
                    .flatten()
                {
                    match self.dependency(db, directory, key, dependency)? {
                        Some((name, library)) => {
                            package.dependencies.entry(name).or_insert(library);
                        }
                        None => {
                            package.external.insert(key.replace('-', "_"));
                        }
                    }
                }
            }
        }
        Ok(package)
    }

    /// The name and library root of a dependency inside the project.
    fn dependency(
        &mut self,
        db: &Database,
        directory: &str,
        key: &str,
        dependency: &toml::Value,
    ) -> Result<Option<(String, String)>> {
        let mut base = directory;
        let mut dependency = dependency.clone();
        if dependency.get("workspace").and_then(toml::Value::as_bool) == Some(true) {
            let inherited = loop {
                if let Some(manifest) = self.manifest(db, base)
                    && let Some(workspace) = manifest.get("workspace")
                {
                    break workspace
                        .get("dependencies")
                        .and_then(|dependencies| dependencies.get(key))
                        .cloned();
                }
                if base.is_empty() {
                    break None;
                }
                base = self::directory(base);
            };
            let Some(inherited) = inherited else {
                return Ok(None);
            };
            dependency = inherited;
        }
        let Some(target) = dependency
            .get("path")
            .and_then(toml::Value::as_str)
            .and_then(|path| normalized(base, path))
        else {
            return Ok(None);
        };
        let Some(manifest) = self.manifest(db, &target) else {
            return Ok(None);
        };
        let (name, library) = library_of(&target, &manifest);
        let name = if dependency.get("package").is_some() {
            key.replace('-', "_")
        } else {
            name
        };
        let library = match library {
            Some(library) => self.existing(db, vec![library])?.pop(),
            None => None,
        };
        Ok(library.map(|library| (name, library)))
    }

    fn implementations(
        &mut self,
        db: &Database,
    ) -> Result<Arc<HashMap<String, Vec<Implementation>>>> {
        if let Some(implementations) = &self.paths.implementations {
            return Ok(Arc::clone(implementations));
        }
        let mut found: HashMap<String, Vec<Implementation>> = HashMap::new();
        let mut dereferenced = Vec::new();
        for (file, member, _, target) in db.class_member_bindings(Language::Rust)? {
            let Some((name, member)) = member.rsplit_once('.') else {
                continue;
            };
            let ty = target.fallback.as_deref();
            if member == DEREFERENCED {
                dereferenced.push((file, ty.map(joined).unwrap_or_default(), target));
                continue;
            }
            let mut required = Vec::new();
            let mut bound = ty.and_then(|ty| ty.fallback.as_deref());
            while let Some(target) = bound {
                required.push(joined(target));
                bound = target.fallback.as_deref();
            }
            found
                .entry(name.to_string())
                .or_default()
                .push(Implementation {
                    file,
                    ty: ty.map(joined).unwrap_or_default(),
                    implemented: joined(&target),
                    required,
                });
        }
        for (file, ty, target) in dereferenced {
            for key in self.owner_keys(db, &file, &ty)? {
                self.paths
                    .dereferenced
                    .insert(key, (file.clone(), target.clone()));
            }
        }
        let found = Arc::new(found);
        self.paths.implementations = Some(Arc::clone(&found));
        Ok(found)
    }

    /// What `owner` dereferences to: `Some(None)` when it does, to a type out
    /// of reach.
    fn dereferenced(
        &mut self,
        db: &Database,
        owner: &Receiver,
    ) -> Result<Option<Option<Receiver>>> {
        self.implementations(db)?;
        let Some((file, target)) = self.paths.dereferenced.get(&owner_key(owner)).cloned() else {
            return Ok(None);
        };
        if target.name.is_empty() {
            return Ok(Some(None));
        }
        self.named_type(db, &file, target.module.as_deref(), &target.name)
            .map(Some)
    }

    /// The keys of the type that `path`, written at an impl in `file`, names:
    /// an unresolved one may be a type of that file a macro hides, or one
    /// outside the project.
    fn owner_keys(&mut self, db: &Database, file: &str, path: &str) -> Result<Vec<OwnerKey>> {
        if path.starts_with('[') {
            return Ok(vec![(String::new(), SLICE.to_string())]);
        }
        // Most impls sit beside their type; that needs one query for the name
        // and not one for each file.
        if !path.contains("::") && self.type_files(db, path)?.contains(file) {
            return Ok(vec![(file.to_string(), path.to_string())]);
        }
        let mut keys: Vec<OwnerKey> = self
            .named(db, file, path, Want::Type)?
            .into_iter()
            .map(|symbol| (symbol.file_path, symbol.name))
            .collect();
        if keys.is_empty() {
            let name = leaf(path).to_string();
            keys.push((file.to_string(), name.clone()));
            keys.push((String::new(), name));
        }
        keys.sort();
        keys.dedup();
        Ok(keys)
    }

    /// The files that declare a type or trait `name`.
    fn type_files(&mut self, db: &Database, name: &str) -> Result<Arc<HashSet<String>>> {
        if let Some(files) = self.paths.type_files.get(name) {
            return Ok(Arc::clone(files));
        }
        let files: HashSet<String> = self
            .definitions(db, name)?
            .iter()
            .filter(|symbol| Want::Type.admits(symbol.kind) && symbol.kind != SymbolKind::Constant)
            .map(|symbol| symbol.file_path.clone())
            .collect();
        let files = Arc::new(files);
        self.paths
            .type_files
            .insert(name.to_string(), Arc::clone(&files));
        Ok(files)
    }

    /// Methods `name` written in `owner`'s own impls or trait body.
    fn own_methods(&mut self, db: &Database, owner: &Receiver, name: &str) -> Result<Vec<Symbol>> {
        if !self.paths.methods.contains_key(name) {
            let mut methods: HashMap<OwnerKey, Vec<Symbol>> = HashMap::new();
            for symbol in self.definitions(db, name)?.iter() {
                if symbol.kind == SymbolKind::Method
                    && let Some(path) = method_owner(symbol)
                {
                    for key in self.owner_keys(db, &symbol.file_path, path)? {
                        methods.entry(key).or_default().push(symbol.clone());
                    }
                }
            }
            self.paths
                .methods
                .insert(name.to_string(), Arc::new(methods));
        }
        Ok(self.paths.methods[name]
            .get(&owner_key(owner))
            .cloned()
            .unwrap_or_default())
    }

    /// Those of `found`, `owner`'s methods `name`, that stand in no file that
    /// implements a trait with that method for `owner`: Rust prefers a type's
    /// own method to a trait's. All of them when that leaves none.
    fn inherent_methods(
        &mut self,
        db: &Database,
        owner: &Receiver,
        name: &str,
        found: Vec<Symbol>,
    ) -> Result<Vec<Symbol>> {
        let implementations = self.implementations(db)?;
        let mut implementing = HashSet::new();
        for index in self.implementors(db, &implementations, owner)? {
            let implementation = &implementations[type_name(owner)][index];
            for symbol in self.trait_symbols(db, implementation)? {
                let implemented = Receiver::Type(Box::new(symbol));
                if !self.own_methods(db, &implemented, name)?.is_empty() {
                    implementing.insert(implementation.file.clone());
                }
            }
        }
        let inherent: Vec<Symbol> = found
            .iter()
            .filter(|symbol| !implementing.contains(&symbol.file_path))
            .cloned()
            .collect();
        Ok(if inherent.is_empty() { found } else { inherent })
    }

    /// Indices into the implementations of `owner`'s name that are its own.
    fn implementors(
        &mut self,
        db: &Database,
        implementations: &HashMap<String, Vec<Implementation>>,
        owner: &Receiver,
    ) -> Result<Vec<usize>> {
        let name = type_name(owner);
        if !self.paths.implementors.contains_key(name) {
            let mut found: HashMap<OwnerKey, Vec<usize>> = HashMap::new();
            for (index, implementation) in
                implementations.get(name).into_iter().flatten().enumerate()
            {
                codesage_protocol::work::checkpoint()?;
                for key in self.owner_keys(db, &implementation.file, &implementation.ty)? {
                    found.entry(key).or_default().push(index);
                }
            }
            self.paths
                .implementors
                .insert(name.to_string(), Arc::new(found));
        }
        Ok(self.paths.implementors[name]
            .get(&owner_key(owner))
            .cloned()
            .unwrap_or_default())
    }

    /// The project's traits `owner` implements or, for a trait, extends.
    fn traits(&mut self, db: &Database, owner: &Receiver) -> Result<Arc<Vec<Symbol>>> {
        let key = owner_key(owner);
        if let Some(traits) = self.paths.traits.get(&key) {
            return Ok(Arc::clone(traits));
        }
        let implementations = self.implementations(db)?;
        let mut pending = vec![owner.clone()];
        let mut found: Vec<Symbol> = Vec::new();
        while let Some(current) = pending.pop() {
            for index in self.implementors(db, &implementations, &current)? {
                if found.len() >= MAX_TRAITS {
                    break;
                }
                let implementation = &implementations[type_name(&current)][index];
                for symbol in self.trait_symbols(db, implementation)? {
                    if !found.iter().any(|known| same_definition(known, &symbol)) {
                        found.push(symbol.clone());
                        pending.push(Receiver::Type(Box::new(symbol)));
                    }
                }
            }
        }
        let found = Arc::new(found);
        self.paths.traits.insert(key, Arc::clone(&found));
        Ok(found)
    }

    fn trait_symbols(
        &mut self,
        db: &Database,
        implementation: &Implementation,
    ) -> Result<Vec<Symbol>> {
        let mut symbols = self.named(
            db,
            &implementation.file,
            &implementation.implemented,
            Want::Type,
        )?;
        symbols.retain(|symbol| symbol.kind == SymbolKind::Trait);
        Ok(symbols)
    }

    /// Methods `name` of the traits that a macro implements for a macro
    /// variable; which types it is called with is not known.
    fn macro_methods(&mut self, db: &Database, name: &str) -> Result<Vec<Symbol>> {
        let implementations = self.implementations(db)?;
        let mut found = Vec::new();
        for implementation in implementations.get("$").into_iter().flatten() {
            for symbol in self.trait_symbols(db, implementation)? {
                let owner = Receiver::Type(Box::new(symbol));
                found.extend(self.own_methods(db, &owner, name)?);
            }
        }
        Ok(found)
    }

    /// Methods `name` that reach `owner` through a trait.
    fn trait_methods(
        &mut self,
        db: &Database,
        owner: &Receiver,
        name: &str,
    ) -> Result<Vec<Symbol>> {
        let traits = self.traits(db, owner)?;
        let mut found = Vec::new();
        for symbol in traits.iter() {
            let owner = Receiver::Type(Box::new(symbol.clone()));
            found.extend(self.own_methods(db, &owner, name)?);
        }
        if !found.is_empty() {
            return Ok(distinct(found));
        }
        // `impl<T: Bound> Trait for T` reaches `owner` when it has the bounds.
        // An unknown bound does not count: what else could supply the method
        // (`Deref`, a trait outside the project) is then as likely.
        let implementations = self.implementations(db)?;
        for implementation in implementations.get("*").into_iter().flatten() {
            let mut applies = true;
            for required in &implementation.required {
                let bounds = self.named(db, &implementation.file, required, Want::Type)?;
                applies &= bounds.iter().any(|bound| {
                    matches!(owner, Receiver::Type(owner) if same_definition(bound, owner))
                        || traits.iter().any(|known| same_definition(known, bound))
                });
            }
            if applies {
                for symbol in self.trait_symbols(db, implementation)? {
                    let owner = Receiver::Type(Box::new(symbol));
                    found.extend(self.own_methods(db, &owner, name)?);
                }
            }
        }
        if found.is_empty() && matches!(owner, Receiver::Type(_)) {
            found = self.macro_methods(db, name)?;
        }
        let found = distinct(found);
        Ok(if found.len() == 1 { found } else { Vec::new() })
    }

    fn receiver_type(
        &mut self,
        db: &Database,
        callee: &Symbol,
        owner: Option<&Receiver>,
        ty: &RustType,
    ) -> Result<Option<Receiver>> {
        let mut ty = ty;
        loop {
            match ty {
                RustType::Unnamed => return Ok(None),
                RustType::Bounds(bounds) => {
                    let mut outside = None;
                    for bound in bounds {
                        match self.receiver_type(db, callee, owner, bound)? {
                            Some(found @ Receiver::Type(_)) => return Ok(Some(found)),
                            found => outside = outside.or(found),
                        }
                    }
                    return Ok(outside);
                }
                RustType::Path(path, arguments) => {
                    let name = path.last().map_or("", String::as_str);
                    if hands_out_argument(name)
                        && let Some(argument) = arguments.first()
                    {
                        ty = argument;
                        continue;
                    }
                    if path.len() == 1 && name == "Self" {
                        return Ok(owner.cloned());
                    }
                    if path[0] == "Self" || path.len() == 1 && declares_parameter(callee, name) {
                        return Ok(None);
                    }
                    let module = (path.len() > 1).then(|| path[..path.len() - 1].join("::"));
                    return self.named_type(db, &callee.file_path, module.as_deref(), name);
                }
            }
        }
    }
}

fn library_of(directory: &str, manifest: &toml::Value) -> (String, Option<String>) {
    let lib = manifest.get("lib");
    let name = lib
        .and_then(|lib| lib.get("name"))
        .or_else(|| manifest.get("package")?.get("name"))
        .and_then(toml::Value::as_str)
        .unwrap_or_default()
        .replace('-', "_");
    let path = lib
        .and_then(|lib| lib.get("path"))
        .and_then(toml::Value::as_str)
        .unwrap_or("src/lib.rs");
    (name, normalized(directory, path))
}

fn normalized(directory: &str, path: &str) -> Option<String> {
    super::external::normalize(&Path::new(directory).join(path))
}

/// `fn f<T>() -> T` declares `T`.
fn declares_parameter(callee: &Symbol, name: &str) -> bool {
    let Some(signature) = &callee.signature else {
        return false;
    };
    let head = signature.declaration.split('(').next().unwrap_or_default();
    head.split_once('<').is_some_and(|(_, generics)| {
        generics
            .split([',', '>'])
            .any(|parameter| parameter.split(':').next().unwrap_or_default().trim() == name)
    })
}

fn owner_key(receiver: &Receiver) -> OwnerKey {
    match receiver {
        Receiver::Type(symbol) => (symbol.file_path.clone(), symbol.name.clone()),
        Receiver::Outside(name) => (String::new(), name.clone()),
    }
}

fn type_name(receiver: &Receiver) -> &str {
    match receiver {
        Receiver::Type(symbol) => &symbol.name,
        Receiver::Outside(name) => name,
    }
}

fn same_definition(a: &Symbol, b: &Symbol) -> bool {
    a.file_path == b.file_path && a.name == b.name && a.kind == b.kind
}

fn distinct(symbols: Vec<Symbol>) -> Vec<Symbol> {
    let mut seen = BTreeSet::new();
    symbols
        .into_iter()
        .filter(|symbol| {
            seen.insert((
                symbol.file_path.clone(),
                symbol.line_start,
                symbol.col_start,
                symbol.qualified_name.clone(),
            ))
        })
        .collect()
}

impl ReceiverScope for RustScope<'_> {
    fn named_type(
        &mut self,
        db: &Database,
        file: &str,
        module: Option<&str>,
        name: &str,
    ) -> Result<Option<Receiver>> {
        let mut file = file.to_string();
        let mut path = match module {
            Some(module) => format!("{module}::{name}"),
            None => name.to_string(),
        };
        // A type alias stands for the type it names.
        for _ in 0..8 {
            let mut found = self.named(db, &file, &path, Want::Type)?;
            if found
                .iter()
                .any(|symbol| symbol.kind != SymbolKind::Constant)
            {
                found.retain(|symbol| symbol.kind != SymbolKind::Constant);
            }
            let Some(symbol) = found
                .iter()
                .find(|symbol| symbol.file_path == file)
                .or_else(|| found.first())
            else {
                let name = leaf(&path).to_string();
                let outside = self.paths.outside.contains(&(file, path));
                return Ok(outside.then_some(Receiver::Outside(name)));
            };
            // Imports that disagree, as under `cfg`, decide nothing.
            if symbol.file_path != file && found.iter().any(|other| !same_definition(other, symbol))
            {
                return Ok(None);
            }
            if symbol.kind != SymbolKind::Constant {
                return Ok(Some(Receiver::Type(Box::new(symbol.clone()))));
            }
            let Some(alias) = db.python_export_binding(&symbol.file_path, &symbol.name)? else {
                return Ok(None);
            };
            file = symbol.file_path.clone();
            path = joined(&alias);
        }
        Ok(None)
    }

    fn function(
        &mut self,
        db: &Database,
        file: &str,
        module: Option<&str>,
        name: &str,
    ) -> Result<Option<Symbol>> {
        let path = match module {
            Some(module) => format!("{module}::{name}"),
            None => name.to_string(),
        };
        let mut found = self.named(db, file, &path, Want::Value)?;
        found.retain(|symbol| symbol.kind == SymbolKind::Function);
        Ok((found.len() == 1).then(|| found.remove(0)))
    }

    fn field(&mut self, db: &Database, owner: &Receiver, name: &str) -> Result<Option<Receiver>> {
        let Receiver::Type(owner) = owner else {
            return Ok(None);
        };
        let field = format!("{}.{name}", owner.name);
        match db.python_export_binding(&owner.file_path, &field)? {
            Some(ty) => self.named_type(db, &owner.file_path, ty.module.as_deref(), &ty.name),
            None => Ok(None),
        }
    }

    fn methods(&mut self, db: &Database, owner: &Receiver, name: &str) -> Result<Vec<Symbol>> {
        let mut owner = owner.clone();
        for _ in 0..MAX_DEREFERENCES {
            let mut found = self.own_methods(db, &owner, name)?;
            if found.is_empty() {
                found = self.trait_methods(db, &owner, name)?;
            } else if found.len() > 1 {
                found = self.inherent_methods(db, &owner, name, found)?;
            }
            if !found.is_empty() {
                return Ok(found);
            }
            match self.dereferenced(db, &owner)? {
                Some(Some(target)) => owner = target,
                _ => break,
            }
        }
        Ok(Vec::new())
    }

    fn may_have(&mut self, db: &Database, owner: &Receiver, name: &str) -> Result<bool> {
        let mut owner = owner.clone();
        for _ in 0..MAX_DEREFERENCES {
            match self.dereferenced(db, &owner)? {
                Some(Some(target)) => owner = target,
                Some(None) => return Ok(true),
                // A type outside the project may have a method of its own that
                // hides the one a macro gives it.
                None => {
                    return Ok(matches!(owner, Receiver::Outside(_))
                        && !self.macro_methods(db, name)?.is_empty());
                }
            }
        }
        Ok(true)
    }

    fn unreached_binds_by_name(&self) -> bool {
        true
    }

    fn result_type(
        &mut self,
        db: &Database,
        callee: &Symbol,
        owner: Option<&Receiver>,
        result: Option<usize>,
    ) -> Result<Option<Receiver>> {
        let Some(ty) = callee
            .signature
            .as_ref()
            .and_then(|signature| signature.returns.as_deref())
            .and_then(parse_rust_type)
        else {
            return Ok(None);
        };
        match (result, &ty) {
            (None, ty) => self.receiver_type(db, callee, owner, ty),
            // `?` and `unwrap` take the first argument of a `Result`, an
            // `Option`, or an alias of one.
            (Some(index), RustType::Path(path, arguments))
                if path
                    .last()
                    .is_some_and(|name| name.ends_with("Result") || name == "Option") =>
            {
                match arguments.get(index) {
                    Some(ty) => self.receiver_type(db, callee, owner, ty),
                    None => Ok(None),
                }
            }
            _ => Ok(None),
        }
    }

    fn undeclared_result(&self, owner: &Receiver, name: &str) -> Option<Receiver> {
        // `#[derive(Clone, Default)]` leaves no method to read.
        matches!(name, "clone" | "default").then(|| owner.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn directories_without_a_manifest_leave_room_for_manifests() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join("late")).unwrap();
        std::fs::write(dir.path().join("late/Cargo.toml"), "[package]\n").unwrap();
        let db = Database::open_in_memory().unwrap();
        let mut paths = RustPaths {
            root: Some(dir.path().to_path_buf()),
            prepared: true,
            ..RustPaths::default()
        };
        let modules = HashMap::new();
        let mut scope = RustScope {
            paths: &mut paths,
            modules: &modules,
        };
        for empty in 0..MAX_MANIFESTS {
            assert!(scope.manifest(&db, &format!("empty{empty}")).is_none());
        }
        assert!(scope.manifest(&db, "late").is_some());
    }
}
