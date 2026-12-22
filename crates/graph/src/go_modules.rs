use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::io;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use anyhow::Result;
use codesage_parser::discover::{content_hash, discover_go_manifests};
use codesage_parser::go_imports::{
    PackageHeader, decode_import_path, package_header, package_header_excluded,
};
use codesage_parser::go_uses::{
    ALIASED, DOT_IMPORT, SUPPLIED, declared_results, import_name, is_version,
};
use codesage_parser::parse::parse_file_tolerant;
use codesage_parser::position::Utf8Columns;
use codesage_parser::references::simple_go_selector_parts;
use codesage_parser::source::{read_indexable_file_bounded, read_indexable_file_prefix};
use codesage_protocol::python::PythonBindingTarget;
use codesage_protocol::work::checkpoint;
use codesage_protocol::{Language, Reference, ReferenceKind, Symbol, SymbolKind};
use codesage_storage::Database;
use tree_sitter::Node;

use crate::impact::BudgetedMemo;
use crate::receiver::{Receiver, ReceiverScope, bind_method};

#[derive(Debug, Default)]
pub(crate) struct GoModules {
    packages: HashMap<String, Package>,
    pub(crate) capped: bool,
}

#[derive(Debug)]
struct Package {
    root: Arc<str>,
    module: Arc<str>,
    files: Vec<String>,
}

impl GoModules {
    pub(crate) fn load<'a>(
        db: &Database,
        files: impl IntoIterator<Item = &'a str>,
    ) -> Result<Self> {
        Ok(Self::load_until(db, files, None)?.unwrap_or(Self {
            capped: true,
            ..Self::default()
        }))
    }

    fn load_until<'a>(
        db: &Database,
        files: impl IntoIterator<Item = &'a str>,
        deadline: Option<Instant>,
    ) -> Result<Option<Self>> {
        let Some(root) = crate::constructor_imports::project_root(db) else {
            return Ok(Some(Self::default()));
        };
        Self::from_indexed(root, files, deadline)
    }

    fn from_indexed<'a>(
        root: &Path,
        files: impl IntoIterator<Item = &'a str>,
        deadline: Option<Instant>,
    ) -> Result<Option<Self>> {
        let mut dirs: HashMap<&str, Vec<String>> = HashMap::new();
        for file in files {
            checkpoint()?;
            if expired(deadline) {
                return Ok(None);
            }
            if let Some(dir) = package_dir(file) {
                let members = dirs.entry(dir).or_default();
                if !file.ends_with("_test.go") {
                    members.push(file.to_owned());
                }
            }
        }
        let mut manifests = HashMap::<&str, Manifest>::new();
        let mut primary = HashMap::<Arc<str>, String>::new();
        let mut packages = HashMap::new();
        for (dir, mut files) in dirs {
            checkpoint()?;
            let mut found_boundary = false;
            for ancestor in ancestors(dir) {
                checkpoint()?;
                if expired(deadline) {
                    return Ok(None);
                }
                let manifest = manifests
                    .entry(ancestor)
                    .or_insert_with(|| read_manifest(root, ancestor));
                let module = match manifest {
                    Manifest::Missing => continue,
                    Manifest::Indeterminate => return Ok(None),
                    Manifest::Boundary => {
                        found_boundary = true;
                        continue;
                    }
                    Manifest::Module(module) => module,
                };
                select_manifest(&mut primary, module, ancestor);
                if !found_boundary {
                    found_boundary = true;
                    files.sort_unstable();
                    packages.insert(
                        dir.to_owned(),
                        Package {
                            root: Arc::from(ancestor),
                            module: Arc::clone(module),
                            files: std::mem::take(&mut files),
                        },
                    );
                }
            }
        }
        if let Some(max_depth) = primary.values().map(|root| depth(root)).max()
            && max_depth > 0
        {
            let filter = crate::drift::IndexableFilter::for_project(root);
            let Some(paths) = discover_go_manifests(root, filter.excludes(), max_depth, deadline)?
            else {
                return Ok(None);
            };
            for path in paths {
                checkpoint()?;
                if expired(deadline) {
                    return Ok(None);
                }
                let dir = path.rsplit_once('/').map_or("", |(dir, _)| dir);
                if !manifests.contains_key(dir) {
                    match read_manifest(root, dir) {
                        Manifest::Indeterminate => return Ok(None),
                        Manifest::Module(module) if primary.contains_key(&module) => {
                            select_manifest(&mut primary, &module, dir);
                        }
                        _ => {}
                    }
                }
            }
        }
        packages.retain(|_, package| primary[&package.module] == package.root.as_ref());
        Ok((!expired(deadline)).then_some(Self {
            packages,
            ..Self::default()
        }))
    }

    pub(crate) fn targets(&self, caller: &str, import: &str) -> &[String] {
        let Some(source) = package_dir(caller).and_then(|dir| self.packages.get(dir)) else {
            return &[];
        };
        let target_dir = if import == source.module.as_ref() {
            source.root.to_string()
        } else if let Some(path) = import
            .strip_prefix(source.module.as_ref())
            .and_then(|rest| rest.strip_prefix('/'))
            .filter(|path| valid_import_path(path))
        {
            if source.root.is_empty() {
                path.to_owned()
            } else {
                format!("{}/{path}", source.root)
            }
        } else {
            return &[];
        };
        self.packages
            .get(&target_dir)
            .filter(|package| package.root == source.root && package.module == source.module)
            .map_or(&[], |package| package.files.as_slice())
    }
}

pub(crate) fn package_dir(file: &str) -> Option<&str> {
    let (dir, basename) = file.rsplit_once('/').unwrap_or(("", file));
    (basename.ends_with(".go")
        && !basename.starts_with(['.', '_'])
        && (dir.is_empty()
            || dir
                .split('/')
                .all(|part| !matches!(part, "" | "." | ".." | "vendor"))))
    .then_some(dir)
}

fn ancestors(dir: &str) -> impl Iterator<Item = &str> {
    std::iter::successors(Some(dir), |dir| {
        (!dir.is_empty()).then(|| dir.rsplit_once('/').map_or("", |(parent, _)| parent))
    })
}

fn depth(dir: &str) -> usize {
    dir.split('/').filter(|part| !part.is_empty()).count()
}

fn select_manifest(primary: &mut HashMap<Arc<str>, String>, module: &Arc<str>, root: &str) {
    primary
        .entry(Arc::clone(module))
        .and_modify(|selected| {
            if (depth(root), root) < (depth(selected), selected.as_str()) {
                root.clone_into(selected);
            }
        })
        .or_insert_with(|| root.to_owned());
}

enum Manifest {
    Missing,
    Boundary,
    Indeterminate,
    Module(Arc<str>),
}

fn read_manifest(root: &Path, dir: &str) -> Manifest {
    let relative = Path::new(dir).join("go.mod");
    match read_indexable_file_bounded(root, &relative, MAX_MANIFEST_BYTES) {
        Ok(Some(source)) => {
            let module = std::str::from_utf8(&source.bytes)
                .ok()
                .and_then(manifest_module);
            module
                .filter(|module| valid_import_path(module))
                .map_or(Manifest::Boundary, |module| {
                    Manifest::Module(Arc::from(module.as_ref()))
                })
        }
        Err(error)
            if error
                .downcast_ref::<io::Error>()
                .is_some_and(|err| err.kind() == io::ErrorKind::NotFound) =>
        {
            Manifest::Missing
        }
        _ => Manifest::Indeterminate,
    }
}

fn manifest_module(text: &str) -> Option<Cow<'_, str>> {
    enum Block {
        Module,
        Other,
    }
    let mut module = None;
    let mut block = None;
    for line in text.lines() {
        let line = manifest_line(line)?.trim();
        if line.is_empty() {
            continue;
        }
        match block {
            Some(Block::Module) if line == ")" && module.is_some() => block = None,
            Some(Block::Module) if module.is_none() => {
                module = Some(manifest_path(line)?);
            }
            Some(Block::Module) => return None,
            Some(Block::Other) if line == ")" => block = None,
            Some(Block::Other) => {}
            None => {
                let directive = line.strip_prefix("module").filter(|value| {
                    value.is_empty()
                        || value.starts_with(char::is_whitespace)
                        || value.starts_with('(')
                });
                if let Some(value) = directive {
                    if module.is_some() {
                        return None;
                    }
                    let value = value.trim_start();
                    if value == "(" {
                        block = Some(Block::Module);
                    } else {
                        module = Some(manifest_path(value)?);
                    }
                } else if line.ends_with('(') {
                    block = Some(Block::Other);
                }
            }
        }
    }
    if block.is_some() { None } else { module }
}

fn manifest_path(value: &str) -> Option<Cow<'_, str>> {
    let path = if value.starts_with('"') {
        decode_import_path(value)?
    } else {
        if value.contains(['(', ')', '[', ']', '{', '}', ',', '\'']) {
            return None;
        }
        Cow::Borrowed(value)
    };
    valid_import_path(&path).then_some(path)
}

fn manifest_line(line: &str) -> Option<&str> {
    let bytes = line.as_bytes();
    let mut i = 0;
    let mut quoted = false;
    while let Some(&byte) = bytes.get(i) {
        match (byte, quoted) {
            (b'"', _) => quoted = !quoted,
            (b'\\', true) => i += 1,
            (b'/', false) if bytes.get(i + 1) == Some(&b'/') => return Some(&line[..i]),
            (b'/', false) if bytes.get(i + 1) == Some(&b'*') => return None,
            _ => {}
        }
        i += 1;
    }
    (!quoted).then_some(line)
}

fn valid_import_path(path: &str) -> bool {
    !path.contains(['\\', '"', '`'])
        && !path.chars().any(char::is_whitespace)
        && path.split('/').all(|part| !matches!(part, "" | "." | ".."))
}

/// Whether `row` names something by Go's scope rules, which
/// [`GoCalls::resolve`] decides.
pub(crate) fn scoped_reference(row: &Reference) -> bool {
    row.from_file.ends_with(".go")
        && matches!(
            row.kind,
            ReferenceKind::Call | ReferenceKind::TypeHint | ReferenceKind::ValueUse
        )
}

pub(crate) fn selector_may_target(row: &Reference, symbol: &Symbol) -> bool {
    let Some((_, member)) = call_selector(row) else {
        return true;
    };
    // Go's generic resolver can only match the dotted spelling exactly.
    // Package selection can additionally match an exported package-level item.
    (row.to_name == symbol.qualified_name && same_package_directory(row, symbol))
        || (symbol.kind != SymbolKind::Method
            && symbol.file_path.ends_with(".go")
            && symbol.name == member
            && member.starts_with(char::is_uppercase))
}

fn same_package_directory(row: &Reference, symbol: &Symbol) -> bool {
    package_dir(&row.from_file).is_some_and(|dir| package_dir(&symbol.file_path) == Some(dir))
}

fn call_selector(row: &Reference) -> Option<(&str, &str)> {
    if row.kind != ReferenceKind::Call || !row.from_file.ends_with(".go") {
        return None;
    }
    selector(&row.to_name)
}

fn selector(name: &str) -> Option<(&str, &str)> {
    let (receiver, member) = name.split_once('.')?;
    let (receiver, member) = (receiver.trim(), member.trim());
    (identifier(receiver) && identifier(member)).then_some((receiver, member))
}

fn identifier(text: &str) -> bool {
    let mut chars = text.chars();
    chars.next().is_some_and(|c| c == '_' || c.is_alphabetic())
        && chars.all(|c| c == '_' || c.is_alphanumeric())
}

fn expired(deadline: Option<Instant>) -> bool {
    deadline.is_some_and(|deadline| Instant::now() >= deadline)
}

const MAX_MANIFEST_BYTES: u64 = 256 * 1024;
const MAX_SOURCE_BYTES: usize = 8 * 1024 * 1024;
const MAX_SOURCES: usize = 128;
const MAX_NODES: usize = 100_000;
const MAX_MEMBER_ENTRIES: usize = 256;
const MAX_MEMBER_BYTES: usize = 512 * 1024;
const MAX_HEADER_BYTES: usize = 8 * 1024;
const MAX_HEADER_FILES: usize = 4096;
const MAX_SCOPE_BYTES: usize = 8 * 1024 * 1024;
/// Levels of embedded structs searched for a promoted method.
const MAX_EMBEDDING: usize = 6;

#[derive(Default)]
pub(crate) struct GoFileHeaders {
    headers: HashMap<String, Option<PackageHeader>>,
    pub(crate) capped: bool,
}

impl GoFileHeaders {
    pub(crate) fn excludes(&mut self, db: &Database, path: &str) -> Result<bool> {
        Ok(self.header(db, path)?.is_some_and(|header| header.excluded))
    }

    fn package(&mut self, db: &Database, path: &str) -> Result<Option<&str>> {
        Ok(self.header(db, path)?.map(|header| header.package.as_str()))
    }

    fn header(&mut self, db: &Database, path: &str) -> Result<Option<&PackageHeader>> {
        if !self.headers.contains_key(path) {
            if self.headers.len() == MAX_HEADER_FILES {
                self.capped = true;
                return Ok(None);
            }
            let header = Self::read(db, path)?;
            self.headers.insert(path.to_owned(), header);
        }
        Ok(self.headers[path].as_ref())
    }

    fn read(db: &Database, path: &str) -> Result<Option<PackageHeader>> {
        checkpoint()?;
        Ok(match db.overlay_source(path)? {
            Some(Some(source)) => package_header(
                &source.as_bytes()[..source.len().min(MAX_HEADER_BYTES)],
                source.len() <= MAX_HEADER_BYTES,
            ),
            Some(None) => None,
            None => crate::constructor_imports::project_root(db)
                .and_then(|root| {
                    read_indexable_file_prefix(root, Path::new(path), MAX_HEADER_BYTES)
                        .ok()
                        .flatten()
                })
                .and_then(|prefix| package_header(&prefix, prefix.len() < MAX_HEADER_BYTES)),
        })
    }
}

#[derive(Default)]
pub(crate) struct GoCalls {
    modules: Option<Arc<GoModules>>,
    sources: HashMap<String, Option<Arc<Surface>>>,
    package_members: HashMap<String, HashMap<String, Vec<Symbol>>>,
    member_entries: usize,
    member_bytes: usize,
    bytes: usize,
    capped: bool,
    deadline: Option<Instant>,
    headers: GoFileHeaders,
    /// Definitions sharing a name, by directory.
    named: BudgetedMemo<String, ByDirectory, MAX_SCOPE_BYTES>,
    /// The last name read, kept whatever its size, so that adjacent rows of
    /// one name read it once.
    last_named: Option<(String, Arc<ByDirectory>)>,
    /// Package-level definitions by (package view, name).
    items: ScopeMemo<(String, String), Symbol>,
    /// Methods a receiver path reaches, by (caller, path).
    bound: ScopeMemo<(String, String), Symbol>,
    /// Spans of the functions in a file.
    functions: ScopeMemo<String, BindingScope>,
    imports: ScopeMemo<String, String>,
    /// By (file, type, line of its definition).
    members: BudgetedMemo<(String, String, u32), TypeMembers, MAX_SCOPE_BYTES>,
    /// Directories that import each package directory.
    importers: Option<HashMap<String, HashSet<String>>>,
    /// File of the call being bound.
    caller: String,
    /// A limit kept the current row from being decided.
    undecided: bool,
}

type ScopeMemo<K, V> = BudgetedMemo<K, Vec<V>, MAX_SCOPE_BYTES>;

type ByDirectory = HashMap<String, Arc<Vec<Symbol>>>;

/// What a type offers beyond the methods declared on it.
#[derive(Default)]
struct TypeMembers {
    /// Fields that may be called, or the methods of an interface.
    supplied: HashSet<String>,
    /// Its members are not all known.
    unknown: bool,
    embedded: Vec<PythonBindingTarget>,
}

#[derive(Default)]
struct Surface {
    package: String,
    imports: Vec<(Option<String>, String)>,
    shadows: HashMap<String, Vec<BindingScope>>,
    normalized_selectors: HashSet<Position>,
}

impl Surface {
    /// Whether a local declaration hides the package-level `name` at `position`.
    fn shadowed(&self, name: &str, position: Position) -> bool {
        self.shadows.get(name).is_some_and(|scopes| {
            scopes
                .iter()
                .any(|&(start, end)| start <= position && position < end)
        })
    }
}

pub(crate) enum GoResolution {
    Unrelated,
    Proven(Vec<Symbol>),
    Unknown,
}

impl GoResolution {
    pub(crate) fn into_targets(self) -> Option<Vec<Symbol>> {
        match self {
            Self::Unrelated => None,
            Self::Proven(targets) => Some(targets),
            Self::Unknown => Some(Vec::new()),
        }
    }
}

impl GoCalls {
    pub(crate) fn with_deadline(deadline: Instant) -> Self {
        Self {
            deadline: Some(deadline),
            ..Self::default()
        }
    }

    pub(crate) fn capped(&self) -> bool {
        self.capped
    }

    pub(crate) fn use_modules(&mut self, modules: &Arc<GoModules>) {
        self.modules.get_or_insert_with(|| Arc::clone(modules));
        self.capped |= modules.capped;
    }

    /// The definitions `row` names. `Unrelated` leaves the row to name-based
    /// resolution: a method call whose receiver has no declared type, or a
    /// name only a dot import can supply.
    pub(crate) fn resolve(&mut self, db: &Database, row: &Reference) -> Result<GoResolution> {
        use GoResolution::{Proven, Unknown, Unrelated};
        if !scoped_reference(row) {
            return Ok(Unrelated);
        }
        self.undecided = expired(self.deadline);
        if self.undecided {
            self.capped = true;
            return Ok(Unknown);
        }
        let Some(targets) = self.scoped_targets(db, row)? else {
            return Ok(match self.resolve_selector(db, row)? {
                // A qualified type or value is never a method of the package.
                Unrelated if row.kind != ReferenceKind::Call && row.to_name.contains('.') => {
                    Proven(Vec::new())
                }
                resolved => resolved,
            });
        };
        self.capped |= self.headers.capped | self.undecided;
        Ok(if self.undecided {
            Unknown
        } else {
            Proven(targets)
        })
    }

    /// Targets decided without parsing a source: a call bound by its declared
    /// receiver, a bare name of the caller's package, or a name qualified by
    /// an import path.
    fn scoped_targets(&mut self, db: &Database, row: &Reference) -> Result<Option<Vec<Symbol>>> {
        let file = row.from_file.as_str();
        if row.kind == ReferenceKind::Call
            && let Some(target) = db.python_reference_binding(row)?
        {
            return Ok(Some(self.bound_methods(db, file, &target)?));
        }
        let Some((path, name)) = row.to_name.rsplit_once('.') else {
            let items = self.package_items(db, file, &row.to_name)?;
            if items.is_empty() && db.python_export_binding(file, DOT_IMPORT)?.is_some() {
                return Ok(None);
            }
            return Ok(Some(items.as_ref().clone()));
        };
        // Only an import path holds a slash; a path without one can also be
        // the package name of an import whose path does not suggest it.
        if row.kind != ReferenceKind::Call
            && (path.contains('/') || self.imports(db, file)?.iter().any(|import| import == path))
        {
            return Ok(Some(self.imported_items(db, file, path, name)?));
        }
        Ok(None)
    }

    fn imports(&mut self, db: &Database, file: &str) -> Result<Arc<Vec<String>>> {
        if let Some(imports) = self.imports.rows.get(file) {
            return Ok(Arc::clone(imports));
        }
        let mut imports = Vec::new();
        if let Some(id) = db.file_id_for_path(file)? {
            for (name, kind) in db.refs_outgoing_for_file_id(id)? {
                if kind == ReferenceKind::Import {
                    imports.push(name);
                }
            }
        }
        let bytes = imports.iter().map(|path| path.len() + 24).sum::<usize>() + file.len();
        let imports = Arc::new(imports);
        self.imports.admit(file.to_owned(), &imports, bytes);
        Ok(imports)
    }

    /// The definitions of `name` in the files of `dir`.
    fn definitions(
        &mut self,
        db: &Database,
        name: &str,
        dir: &str,
    ) -> Result<Option<Arc<Vec<Symbol>>>> {
        if let Some(groups) = self.named.rows.get(name) {
            return Ok(groups.get(dir).cloned());
        }
        if let Some((last, groups)) = &self.last_named
            && last == name
        {
            return Ok(groups.get(dir).cloned());
        }
        checkpoint()?;
        let mut groups: HashMap<String, Vec<Symbol>> = HashMap::new();
        for symbol in db.find_symbols(name, None)? {
            if symbol.file_path.ends_with(".go") {
                groups
                    .entry(directory(&symbol.file_path).to_owned())
                    .or_default()
                    .push(symbol);
            }
        }
        let bytes = groups
            .iter()
            .fold(name.len() + 48, |bytes, (dir, symbols)| {
                bytes + dir.len() + 72 + codesage_protocol::symbols_heap_bytes(symbols)
            });
        let groups: Arc<ByDirectory> = Arc::new(
            groups
                .into_iter()
                .map(|(dir, symbols)| (dir, Arc::new(symbols)))
                .collect(),
        );
        self.named.admit(name.to_owned(), &groups, bytes);
        let found = groups.get(dir).cloned();
        self.last_named = Some((name.to_owned(), groups));
        Ok(found)
    }

    /// Whether two files of one directory belong to one package. A file the
    /// build ignores is a program of its own.
    fn same_package(&mut self, db: &Database, a: &str, b: &str) -> Result<bool> {
        if a == b {
            return Ok(true);
        }
        if self.headers.excludes(db, a)? || self.headers.excludes(db, b)? {
            return Ok(false);
        }
        if !(a.ends_with("_test.go") || b.ends_with("_test.go")) {
            return Ok(true);
        }
        let Some(package) = self.headers.package(db, a)?.map(str::to_owned) else {
            return Ok(false);
        };
        Ok(self.headers.package(db, b)? == Some(package.as_str()))
    }

    /// The package-level definitions of `name` that `file` sees in its own
    /// package. One in `file` itself is the only one built with it.
    fn package_items(&mut self, db: &Database, file: &str, name: &str) -> Result<Arc<Vec<Symbol>>> {
        let Some(group) = self.definitions(db, name, directory(file))? else {
            return Ok(Arc::default());
        };
        let mut own = Vec::new();
        for symbol in group.iter() {
            if symbol.file_path == file
                && symbol.kind != SymbolKind::Method
                && self.package_level(db, symbol)?
            {
                own.push(symbol.clone());
            }
        }
        if !own.is_empty() {
            return Ok(Arc::new(own));
        }
        if group
            .iter()
            .all(|symbol| symbol.kind == SymbolKind::Method || symbol.file_path == file)
            || self.headers.excludes(db, file)?
        {
            return Ok(Arc::default());
        }
        let package = if file.ends_with("_test.go") {
            let Some(package) = self.headers.package(db, file)? else {
                return Ok(Arc::default());
            };
            Some(package.to_owned())
        } else {
            None
        };
        self.visible_items(db, directory(file), package.as_deref(), name)
    }

    /// The package-level definitions of `name` in `dir` that are built with
    /// its package; with `package`, those its test files see too.
    fn visible_items(
        &mut self,
        db: &Database,
        dir: &str,
        package: Option<&str>,
        name: &str,
    ) -> Result<Arc<Vec<Symbol>>> {
        let key = (
            format!("{dir}\0{}", package.unwrap_or_default()),
            name.to_owned(),
        );
        if let Some(items) = self.items.rows.get(&key) {
            return Ok(Arc::clone(items));
        }
        let mut items = Vec::new();
        for symbol in self
            .definitions(db, name, dir)?
            .iter()
            .flat_map(|group| group.iter())
        {
            checkpoint()?;
            let path = symbol.file_path.as_str();
            if symbol.kind == SymbolKind::Method
                || (package.is_none() && path.ends_with("_test.go"))
                || self.headers.excludes(db, path)?
                || (package.is_some() && self.headers.package(db, path)? != package)
                || !self.package_level(db, symbol)?
            {
                continue;
            }
            items.push(symbol.clone());
        }
        let bytes = codesage_protocol::symbols_heap_bytes(&items) + key.0.len() + key.1.len() + 48;
        let items = Arc::new(items);
        self.items.admit(key, &items, bytes);
        Ok(items)
    }

    /// The definitions of `name` in the package `file` imports as `import`.
    fn imported_items(
        &mut self,
        db: &Database,
        file: &str,
        import: &str,
        name: &str,
    ) -> Result<Vec<Symbol>> {
        self.load_modules(db)?;
        let modules = Arc::clone(self.modules.as_ref().expect("modules loaded"));
        if modules.capped {
            self.undecided = true;
            return Ok(Vec::new());
        }
        let files = modules.targets(file, import);
        let Some(member) = files.first() else {
            return Ok(Vec::new());
        };
        // Go rejects an import named like a declaration of the package, so
        // the qualifier was that declaration and not `.../api/v1`.
        if import.rsplit('/').next().is_some_and(is_version)
            && let Some(suggested) = db.python_export_binding(file, import)?
            && !self.package_items(db, file, &suggested.name)?.is_empty()
        {
            return Ok(Vec::new());
        }
        Ok(self
            .visible_items(db, directory(member), None, name)?
            .iter()
            .filter(|symbol| files.binary_search(&symbol.file_path).is_ok())
            .cloned()
            .collect())
    }

    /// Types and constants declared inside a function are indexed too, but no
    /// other scope can name them.
    fn package_level(&mut self, db: &Database, symbol: &Symbol) -> Result<bool> {
        if symbol.kind == SymbolKind::Function {
            return Ok(true);
        }
        let file = symbol.file_path.as_str();
        let functions = match self.functions.rows.get(file) {
            Some(functions) => Arc::clone(functions),
            None => {
                let functions: Arc<Vec<BindingScope>> = Arc::new(
                    db.function_spans(file)?
                        .into_iter()
                        .map(|[line, col, end_line, end_col]| ((line, col), (end_line, end_col)))
                        .collect(),
                );
                let bytes = std::mem::size_of_val(functions.as_slice()) + file.len();
                self.functions.admit(file.to_owned(), &functions, bytes);
                functions
            }
        };
        let position = (symbol.line_start, symbol.col_start);
        Ok(!functions
            .iter()
            .any(|&(start, end)| start <= position && position < end))
    }

    fn bound_methods(
        &mut self,
        db: &Database,
        file: &str,
        target: &PythonBindingTarget,
    ) -> Result<Vec<Symbol>> {
        if target.name.is_empty() {
            return Ok(Vec::new());
        }
        let key = (
            file.to_owned(),
            std::iter::successors(Some(target), |target| target.fallback.as_deref())
                .map(|target| {
                    let module = target.module.as_deref().unwrap_or_default();
                    format!("{module}\0{}\0", target.name)
                })
                .collect::<String>(),
        );
        if let Some(methods) = self.bound.rows.get(&key) {
            return Ok(methods.as_ref().clone());
        }
        file.clone_into(&mut self.caller);
        let methods = Arc::new(bind_method(db, self, file, target)?.unwrap_or_default());
        if !self.undecided {
            let bytes =
                codesage_protocol::symbols_heap_bytes(&methods) + key.0.len() + key.1.len() + 48;
            self.bound.admit(key, &methods, bytes);
        }
        Ok(methods.as_ref().clone())
    }

    fn type_members(&mut self, db: &Database, ty: &Symbol) -> Result<Arc<TypeMembers>> {
        let key = (ty.file_path.clone(), ty.name.clone(), ty.line_start);
        if let Some(members) = self.members.rows.get(&key) {
            return Ok(Arc::clone(members));
        }
        let mut members = TypeMembers::default();
        let mut bytes = key.0.len() + key.1.len() + std::mem::size_of::<TypeMembers>();
        for (member, target) in db.class_members(&ty.file_path, &ty.name, ty.line_start)? {
            match member.as_str() {
                ALIASED => {}
                SUPPLIED => {
                    members.unknown = target.wildcard;
                    members
                        .supplied
                        .extend(target.export_names.into_iter().flatten());
                    bytes += members
                        .supplied
                        .iter()
                        .map(|name| name.len() + 32)
                        .sum::<usize>();
                }
                _ => {
                    bytes += target.name.len()
                        + target.module.as_ref().map_or(0, String::len)
                        + std::mem::size_of::<PythonBindingTarget>();
                    members.embedded.push(target);
                }
            }
        }
        let members = Arc::new(members);
        self.members.admit(key, &members, bytes);
        Ok(members)
    }

    /// The directories whose Go files can hold a value of a type `dir`
    /// declares: `dir` and every package that imports it, directly or not.
    /// `None` when the imports cannot be read.
    pub(crate) fn dependent_packages(
        &mut self,
        db: &Database,
        dir: &str,
    ) -> Result<Option<HashSet<String>>> {
        if self.importers.is_none() {
            self.load_modules(db)?;
            let modules = Arc::clone(self.modules.as_ref().expect("modules loaded"));
            if modules.capped {
                return Ok(None);
            }
            let mut importers: HashMap<String, HashSet<String>> = HashMap::new();
            for row in db.file_import_references()? {
                checkpoint()?;
                if row.from_file.ends_with(".go")
                    && let Some(member) = modules.targets(&row.from_file, &row.to_name).first()
                {
                    importers
                        .entry(directory(member).to_owned())
                        .or_default()
                        .insert(directory(&row.from_file).to_owned());
                }
            }
            self.importers = Some(importers);
        }
        let importers = self.importers.as_ref().expect("importers loaded");
        let mut found = HashSet::from([dir.to_owned()]);
        let mut pending = vec![dir];
        while let Some(dir) = pending.pop() {
            for importer in importers.get(dir).into_iter().flatten() {
                if found.insert(importer.clone()) {
                    pending.push(importer);
                }
            }
        }
        Ok(Some(found))
    }

    fn load_modules(&mut self, db: &Database) -> Result<()> {
        if self.modules.is_none() {
            let paths = db.all_file_paths()?;
            let modules =
                GoModules::load_until(db, paths.iter().map(String::as_str), self.deadline)?
                    .unwrap_or(GoModules {
                        capped: true,
                        ..GoModules::default()
                    });
            self.use_modules(&Arc::new(modules));
        }
        Ok(())
    }

    fn resolve_selector(&mut self, db: &Database, row: &Reference) -> Result<GoResolution> {
        use GoResolution::{Proven, Unknown, Unrelated};
        let Some((receiver, member)) = selector(&row.to_name) else {
            return Ok(Unrelated);
        };
        let caller = &row.from_file;
        let Some(source) = self.surface(db, caller)? else {
            return Ok(Unknown);
        };
        let without_package = if source.normalized_selectors.contains(&(row.line, row.col)) {
            Unknown
        } else {
            Unrelated
        };
        if source.imports.is_empty() {
            return Ok(without_package);
        }
        self.load_modules(db)?;
        if self.modules.as_ref().expect("modules loaded").capped {
            return Ok(Unknown);
        }
        let mut matched = None;
        for (alias, import) in &source.imports {
            checkpoint()?;
            let matches = if let Some(alias) = alias {
                alias == receiver
            } else if let Some(target) = self.package_surface(db, caller, import)? {
                target.package == receiver
            } else {
                false
            };
            if matches && matched.replace(import.as_str()).is_some() {
                return Ok(Proven(Vec::new()));
            }
        }
        let Some(import) = matched else {
            return Ok(if self.capped {
                Unknown
            } else {
                without_package
            });
        };
        if source.shadowed(receiver, (row.line, row.col)) || !member.starts_with(char::is_uppercase)
        {
            return Ok(Proven(Vec::new()));
        }
        let Some(package) = self.package_surface(db, caller, import)? else {
            return Ok(if self.capped {
                Unknown
            } else {
                Proven(Vec::new())
            });
        };
        self.resolve_member(db, caller, import, &package.package, member)
    }

    pub(crate) fn retain_fallback_targets(
        &mut self,
        db: &Database,
        row: &Reference,
        targets: &mut Vec<Symbol>,
    ) -> Result<()> {
        if targets.is_empty() {
            return Ok(());
        }
        let Some((receiver, _)) = call_selector(row) else {
            return Ok(());
        };
        let Some(caller) = self.surface(db, &row.from_file)? else {
            targets.clear();
            return Ok(());
        };
        // The dotted spelling names a method only as `Type.Method`.
        if caller.shadowed(receiver, (row.line, row.col)) {
            targets.clear();
            return Ok(());
        }
        // Without a verified package import, exact method spellings are only
        // evidence in the caller's own package. An external package's name
        // need not resemble its import path.
        for target in std::mem::take(targets) {
            checkpoint()?;
            if same_package_directory(row, &target)
                && (target.file_path == row.from_file
                    || self
                        .surface(db, &target.file_path)?
                        .is_some_and(|file| file.package == caller.package))
            {
                targets.push(target);
            }
        }
        Ok(())
    }

    fn resolve_member(
        &mut self,
        db: &Database,
        caller: &str,
        import: &str,
        package: &str,
        member: &str,
    ) -> Result<GoResolution> {
        if self.capped || expired(self.deadline) {
            self.capped = true;
            return Ok(GoResolution::Unknown);
        }
        let files = self
            .modules
            .as_ref()
            .expect("modules loaded")
            .targets(caller, import);
        let Some(dir) = files.first().and_then(|file| package_dir(file)) else {
            return Ok(GoResolution::Proven(Vec::new()));
        };
        if let Some(cached) = self
            .package_members
            .get(dir)
            .and_then(|members| members.get(member))
        {
            return Ok(GoResolution::Proven(cached.clone()));
        }
        let dir = dir.to_owned();
        let files = files.to_vec();
        let candidates = self
            .definitions(db, member, &dir)?
            .iter()
            .flat_map(|group| group.iter())
            .filter(|symbol| {
                symbol.kind != SymbolKind::Method && files.binary_search(&symbol.file_path).is_ok()
            })
            .cloned()
            .collect::<Vec<_>>();
        let mut found = Vec::new();
        for symbol in candidates {
            checkpoint()?;
            if self
                .surface(db, &symbol.file_path)?
                .is_none_or(|file| file.package != package)
                || !self.package_level(db, &symbol)?
            {
                continue;
            }
            found.push(symbol);
        }
        self.capped |= expired(self.deadline);
        if self.capped {
            return Ok(GoResolution::Unknown);
        }
        let bytes = codesage_protocol::symbols_heap_bytes(&found)
            .saturating_add(std::mem::size_of::<(String, Vec<Symbol>)>())
            .saturating_add(dir.len())
            .saturating_add(member.len());
        if self.member_entries < MAX_MEMBER_ENTRIES
            && bytes <= MAX_MEMBER_BYTES.saturating_sub(self.member_bytes)
        {
            self.member_bytes += bytes;
            self.member_entries += 1;
            self.package_members
                .entry(dir)
                .or_default()
                .insert(member.to_owned(), found.clone());
        }
        Ok(GoResolution::Proven(found))
    }

    fn package_surface(
        &mut self,
        db: &Database,
        caller: &str,
        import: &str,
    ) -> Result<Option<Arc<Surface>>> {
        for index in 0.. {
            checkpoint()?;
            let file = self
                .modules
                .as_ref()
                .expect("modules loaded")
                .targets(caller, import)
                .get(index)
                .cloned();
            let Some(file) = file else {
                break;
            };
            if let Some(surface) = self.surface(db, &file)? {
                return Ok(Some(surface));
            }
            if self.capped {
                break;
            }
        }
        Ok(None)
    }

    fn surface(&mut self, db: &Database, file: &str) -> Result<Option<Arc<Surface>>> {
        if expired(self.deadline) {
            self.capped = true;
            return Ok(None);
        }
        if let Some(known) = self.sources.get(file) {
            return Ok(known.clone());
        }
        if self.sources.len() >= MAX_SOURCES || self.bytes >= MAX_SOURCE_BYTES {
            self.capped = true;
            return Ok(None);
        }
        let parsed = self.read_surface(db, file)?.map(Arc::new);
        self.sources.insert(file.to_owned(), parsed.clone());
        Ok(parsed)
    }

    fn read_surface(&mut self, db: &Database, file: &str) -> Result<Option<Surface>> {
        let Some(root) = crate::constructor_imports::project_root(db) else {
            return Ok(None);
        };
        checkpoint()?;
        let (bytes, hash) = match db.overlay_source(file)? {
            Some(Some(text)) => {
                let bytes = text.into_bytes();
                let hash = content_hash(&bytes);
                (bytes, hash)
            }
            Some(None) => return Ok(None),
            None => {
                let limit = (MAX_SOURCE_BYTES - self.bytes) as u64;
                let source = match read_indexable_file_bounded(root, Path::new(file), limit) {
                    Ok(Some(source)) => source,
                    Ok(None) => {
                        self.capped = true;
                        return Ok(None);
                    }
                    Err(_) => return Ok(None),
                };
                (source.bytes, source.content_hash)
            }
        };
        self.bytes += bytes.len();
        if self.bytes > MAX_SOURCE_BYTES {
            self.capped = true;
            return Ok(None);
        }
        if db.get_file_hash(file)?.as_deref() != Some(hash.as_str()) {
            return Ok(None);
        }
        let parsed = parse_file_tolerant(&bytes, Language::Go)?;
        if parsed.degraded {
            return Ok(None);
        }
        let root = parsed.tree.root_node();
        let Some(package) = ordinary_package(root, &bytes) else {
            return Ok(None);
        };
        let mut result = Surface {
            package: package.to_owned(),
            ..Surface::default()
        };
        let mut columns = Utf8Columns::new(&bytes);
        let mut stack = vec![root];
        let mut count = 0;
        while let Some(node) = stack.pop() {
            if count == MAX_NODES {
                self.capped = true;
                return Ok(None);
            }
            if count % 256 == 0 {
                checkpoint()?;
                if expired(self.deadline) {
                    self.capped = true;
                    return Ok(None);
                }
            }
            count += 1;
            match node.kind() {
                "call_expression" => {
                    if let Some(callee) = node.child_by_field_name("function")
                        && let Some((operand, field)) = simple_go_selector_parts(callee)
                        && (callee.start_byte() != operand.start_byte()
                            || callee.end_byte() != field.end_byte()
                            || bytes.get(operand.end_byte()..field.start_byte()) != Some(b"."))
                    {
                        result
                            .normalized_selectors
                            .insert(start(callee, &mut columns));
                    }
                }
                "import_spec" => {
                    if let Some(path) = node
                        .child_by_field_name("path")
                        .and_then(|p| text(p, &bytes))
                        .and_then(decode_import_path)
                        .filter(|path| valid_import_path(path))
                    {
                        let alias = node
                            .child_by_field_name("name")
                            .and_then(|name| text(name, &bytes));
                        if !matches!(alias, Some("_" | ".")) {
                            result
                                .imports
                                .push((alias.map(str::to_owned), path.into_owned()));
                        }
                    }
                }
                "type_switch_statement" => {
                    record_type_switch_alias(node, &bytes, &mut columns, &mut result.shadows);
                }
                "method_declaration" => {
                    record_receiver_type_parameters(
                        node,
                        &bytes,
                        &mut columns,
                        &mut result.shadows,
                    );
                }
                "identifier" | "type_identifier" => {
                    if let Some(name) = text(node, &bytes)
                        && let Some(scope) = binding_scope(node, &mut columns)
                    {
                        result
                            .shadows
                            .entry(name.to_owned())
                            .or_default()
                            .push(scope);
                    }
                }
                _ => {}
            }
            let mut cursor = node.walk();
            stack.extend(node.named_children(&mut cursor));
        }
        Ok(Some(result))
    }
}

impl ReceiverScope for GoCalls {
    fn named_type(
        &mut self,
        db: &Database,
        file: &str,
        module: Option<&str>,
        name: &str,
    ) -> Result<Option<Receiver>> {
        let (mut file, mut module, mut name) =
            (file.to_owned(), module.map(str::to_owned), name.to_owned());
        for _ in 0..MAX_EMBEDDING {
            let Some(found) = self
                .items_in(db, &file, module.as_deref(), &name)?
                .into_iter()
                .find(|symbol| symbol.kind != SymbolKind::Function)
            else {
                return Ok(Some(Receiver::Outside(name)));
            };
            let aliased = match found.kind {
                SymbolKind::Constant => self.alias_target(db, &found)?,
                _ => None,
            };
            let Some(target) = aliased else {
                return Ok(Some(Receiver::Type(Box::new(found))));
            };
            (file, module, name) = (found.file_path, target.module, target.name);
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
        let mut found = self.items_in(db, file, module, name)?.into_iter();
        let Some(first) = found.next() else {
            return Ok(None);
        };
        let returns = |symbol: &Symbol| symbol.signature.as_ref().and_then(|s| s.returns.clone());
        Ok(found
            .all(|other| returns(&other) == returns(&first))
            .then_some(first))
    }

    fn methods(&mut self, db: &Database, owner: &Receiver, name: &str) -> Result<Vec<Symbol>> {
        let Receiver::Type(owner) = owner else {
            return Ok(Vec::new());
        };
        let mut level = vec![owner.as_ref().clone()];
        let mut seen = HashSet::from([(
            owner.file_path.clone(),
            owner.name.clone(),
            owner.line_start,
        )]);
        // An embedded type of this level whose members are not known.
        let mut unknown = false;
        for _ in 0..MAX_EMBEDDING {
            let mut providers = 0;
            let mut hidden = false;
            let mut found = Vec::new();
            let mut next = Vec::new();
            let mut unknown_below = false;
            let mut index = 0;
            while let Some(ty) = level.get(index).cloned() {
                checkpoint()?;
                index += 1;
                let before = found.len();
                let group = self.definitions(db, name, directory(&ty.file_path))?;
                for method in group.iter().flat_map(|group| group.iter()) {
                    if method.kind == SymbolKind::Method
                        && receiver_name(method) == Some(ty.name.as_str())
                        && self.same_package(db, &ty.file_path, &method.file_path)?
                    {
                        found.push(method.clone());
                    }
                }
                if found.len() > before {
                    providers += 1;
                    continue;
                }
                let members = self.type_members(db, &ty)?;
                hidden |= members.supplied.contains(name);
                unknown |= members.unknown;
                for target in &members.embedded {
                    let module = target.module.as_deref();
                    // What an interface embeds is part of its own method set.
                    let same_level = ty.kind == SymbolKind::Interface;
                    match self.named_type(db, &ty.file_path, module, &target.name)? {
                        Some(Receiver::Type(embedded)) => {
                            if seen.insert((
                                embedded.file_path.clone(),
                                embedded.name.clone(),
                                embedded.line_start,
                            )) {
                                if same_level {
                                    level.push(*embedded);
                                } else {
                                    next.push(*embedded);
                                }
                            }
                        }
                        _ if same_level => unknown = true,
                        _ => unknown_below = true,
                    }
                }
            }
            // The selector names the one member at the shallowest depth that
            // has it; Go rejects a call with two at that depth.
            if providers > 0 || hidden {
                if providers > 1 || hidden {
                    return Ok(Vec::new());
                }
                if found.iter().any(|method| method.file_path == self.caller) {
                    found.retain(|method| method.file_path == self.caller);
                }
                return Ok(found);
            }
            if unknown || next.is_empty() {
                return Ok(Vec::new());
            }
            level = next;
            unknown = unknown_below;
        }
        Ok(Vec::new())
    }

    fn result_type(
        &mut self,
        db: &Database,
        callee: &Symbol,
        _owner: Option<&Receiver>,
        result: Option<usize>,
    ) -> Result<Option<Receiver>> {
        let Some(signature) = &callee.signature else {
            // `Type(value)` spells a conversion like a call.
            return if result.is_none() && callee.kind != SymbolKind::Function {
                self.named_type(db, &callee.file_path, None, &callee.name)
            } else {
                Ok(None)
            };
        };
        let mut results = declared_results(&signature.declaration);
        let declared = match result {
            None if results.len() == 1 => results.pop(),
            Some(index) if index < results.len() => Some(results.swap_remove(index)),
            _ => None,
        };
        let Some((qualifier, name)) = declared.flatten() else {
            return Ok(None);
        };
        let Some(qualifier) = qualifier else {
            return self.named_type(db, &callee.file_path, None, &name);
        };
        let Some(module) = signature_import(db, callee, &qualifier, &name)? else {
            return Ok(None);
        };
        self.named_type(db, &callee.file_path, Some(&module), &name)
    }
}

impl GoCalls {
    fn items_in(
        &mut self,
        db: &Database,
        file: &str,
        module: Option<&str>,
        name: &str,
    ) -> Result<Vec<Symbol>> {
        match module {
            Some(module) => self.imported_items(db, file, module, name),
            None => Ok(self.package_items(db, file, name)?.as_ref().clone()),
        }
    }

    /// What the alias `symbol` stands for; `None` for any other constant.
    fn alias_target(
        &mut self,
        db: &Database,
        symbol: &Symbol,
    ) -> Result<Option<PythonBindingTarget>> {
        db.python_class_binding(&symbol.file_path, &symbol.name, symbol.line_start, ALIASED)
    }
}

/// The import path behind `qualifier` in `callee`'s result type. The type uses
/// recorded in its declaration carry the path the file's imports give it.
fn signature_import(
    db: &Database,
    callee: &Symbol,
    qualifier: &str,
    name: &str,
) -> Result<Option<String>> {
    let mut paths: Vec<String> = db
        .references_in_file_range(&callee.file_path, callee.line_start, callee.line_end)?
        .into_iter()
        .filter(|row| row.kind == ReferenceKind::TypeHint)
        .filter_map(|row| {
            let (path, tail) = row.to_name.rsplit_once('.')?;
            (tail == name).then(|| path.to_owned())
        })
        .collect();
    paths.sort_unstable();
    paths.dedup();
    if paths.len() > 1 {
        paths.retain(|path| import_name(path) == qualifier);
    }
    Ok(if paths.len() == 1 { paths.pop() } else { None })
}

pub(crate) fn directory(file: &str) -> &str {
    file.rsplit_once('/').map_or("", |(dir, _)| dir)
}

/// `List` for the method `List[T].Push`.
fn receiver_name(method: &Symbol) -> Option<&str> {
    let receiver = method
        .qualified_name
        .strip_suffix(method.name.as_str())?
        .strip_suffix('.')?;
    Some(receiver.split('[').next().unwrap_or(receiver).trim())
}

fn text<'a>(node: Node<'_>, bytes: &'a [u8]) -> Option<&'a str> {
    node.utf8_text(bytes).ok()
}

fn ordinary_package<'a>(root: Node<'_>, bytes: &'a [u8]) -> Option<&'a str> {
    if package_header_excluded(bytes, true)? {
        return None;
    }
    let package = root
        .named_children(&mut root.walk())
        .find(|node| node.kind() == "package_clause")?;
    let name = package
        .named_children(&mut package.walk())
        .find(|node| node.kind() == "package_identifier")?;
    text(name, bytes)
}

type Position = (u32, u32);
type BindingScope = (Position, Position);

fn start(node: Node<'_>, columns: &mut Utf8Columns<'_>) -> Position {
    let (line, col) = columns.node_start(&node);
    (line + 1, col)
}

fn end(node: Node<'_>, columns: &mut Utf8Columns<'_>) -> Position {
    let (line, col) = columns.node_end(&node);
    (line + 1, col)
}

fn record_type_switch_alias(
    node: Node<'_>,
    bytes: &[u8],
    columns: &mut Utf8Columns<'_>,
    shadows: &mut HashMap<String, Vec<BindingScope>>,
) {
    let Some(alias) = node
        .child_by_field_name("alias")
        .and_then(|alias| alias.named_child(0))
        .and_then(|name| text(name, bytes))
    else {
        return;
    };
    let scopes = shadows.entry(alias.to_owned()).or_default();
    for case in node.named_children(&mut node.walk()) {
        if matches!(case.kind(), "type_case" | "default_case")
            && let Some(colon) = case.children(&mut case.walk()).find(|n| n.kind() == ":")
        {
            scopes.push((end(colon, columns), end(case, columns)));
        }
    }
}

fn record_receiver_type_parameters(
    node: Node<'_>,
    bytes: &[u8],
    columns: &mut Utf8Columns<'_>,
    shadows: &mut HashMap<String, Vec<BindingScope>>,
) {
    let Some(receiver) = node
        .child_by_field_name("receiver")
        .and_then(|receiver| receiver.named_child(0))
        .and_then(|parameter| parameter.child_by_field_name("type"))
    else {
        return;
    };
    let receiver = if receiver.kind() == "pointer_type" {
        receiver.named_child(0).unwrap_or(receiver)
    } else {
        receiver
    };
    let Some(arguments) = receiver.child_by_field_name("type_arguments") else {
        return;
    };
    for argument in arguments.named_children(&mut arguments.walk()) {
        if let Some(name) = argument
            .named_child(0)
            .filter(|n| n.kind() == "type_identifier")
            && let Some(spelling) = text(name, bytes)
        {
            shadows
                .entry(spelling.to_owned())
                .or_default()
                .push((end(name, columns), end(node, columns)));
        }
    }
}

fn binding_scope(node: Node<'_>, columns: &mut Utf8Columns<'_>) -> Option<BindingScope> {
    let parent = node.parent()?;
    match parent.kind() {
        "parameter_declaration"
        | "variadic_parameter_declaration"
        | "type_parameter_declaration"
            if named_binding(parent, node) =>
        {
            let owner = parent.parent()?.parent()?;
            if parent.kind() == "type_parameter_declaration" {
                return Some((end(node, columns), end(owner, columns)));
            }
            let body = owner.child_by_field_name("body")?;
            Some((start(body, columns), end(body, columns)))
        }
        "type_spec" | "type_alias" if named_binding(parent, node) => {
            Some((end(node, columns), end(local_scope(parent)?, columns)))
        }
        "const_spec" | "var_spec" if named_binding(parent, node) => {
            Some((end(parent, columns), end(local_scope(parent)?, columns)))
        }
        "expression_list" => {
            let declaration = parent.parent()?;
            if declaration.child_by_field_name("left") != Some(parent) {
                return None;
            }
            match declaration.kind() {
                "short_var_declaration" => {}
                "range_clause" | "receive_statement" if short_declaration(declaration) => {}
                _ => return None,
            }
            Some((
                end(declaration, columns),
                end(local_scope(declaration)?, columns),
            ))
        }
        _ => None,
    }
}

fn named_binding(parent: Node<'_>, node: Node<'_>) -> bool {
    parent
        .children_by_field_name("name", &mut parent.walk())
        .any(|name| name == node)
}

fn local_scope(mut node: Node<'_>) -> Option<Node<'_>> {
    while let Some(parent) = node.parent() {
        if matches!(
            parent.kind(),
            "block"
                | "if_statement"
                | "for_statement"
                | "expression_switch_statement"
                | "type_switch_statement"
                | "expression_case"
                | "type_case"
                | "communication_case"
                | "default_case"
        ) {
            return Some(parent);
        }
        node = parent;
    }
    None
}

fn short_declaration(node: Node<'_>) -> bool {
    node.children(&mut node.walk())
        .any(|child| child.kind() == ":=")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn go_manifest_has_one_top_level_module_path() {
        for manifest in [
            "module example.com/app",
            r#"module "example.com/\x61pp""#,
            "require (\n  example.com/lib v1.0.0\n)\nmodule example.com/app\n",
            "module( // opener\n  // path\n  \"example.com/\\x61pp\" // suffix\n) // closer\n",
        ] {
            assert_eq!(
                manifest_module(manifest).as_deref(),
                Some("example.com/app")
            );
        }
        for manifest in [
            "module\n",
            "module example.com/app\nmodule example.com/again\n",
            "module (\n example.com/app\n example.com/again\n)\n",
            "module (\n example.com/app\n",
            "module (\n)\n",
            "module (\n example.com/app\n)\nmodule example.com/app",
            "module (\n example.com/app extra\n)\n",
            "module example.com/app extra\n",
        ] {
            assert!(manifest_module(manifest).is_none(), "{manifest}");
        }
    }

    #[test]
    fn nearest_duplicate_manifest_wins_in_every_discovery_order() {
        let dir = tempfile::tempdir().unwrap();
        for root in ["", "deep", "other"] {
            let path = dir.path().join(root);
            std::fs::create_dir_all(&path).unwrap();
            let name = if root == "other" {
                "example.com/other"
            } else {
                "example.com/app"
            };
            std::fs::write(path.join("go.mod"), format!("module {name}\n")).unwrap();
        }
        let root_files = ["cmd/main.go", "pkg/util.go"];
        let other_files = [
            "deep/cmd/main.go",
            "deep/pkg/util.go",
            "other/run.go",
            "other/pkg/inner.go",
        ];
        let mut files: Vec<_> = root_files.into_iter().chain(other_files).collect();
        for _ in 0..files.len() {
            let modules = GoModules::from_indexed(dir.path(), files.iter().copied(), None)
                .unwrap()
                .unwrap();
            assert_eq!(
                modules.targets("cmd/main.go", "example.com/app/pkg"),
                ["pkg/util.go"]
            );
            assert!(
                modules
                    .targets("cmd/main.go", "example.com/app/other/pkg")
                    .is_empty()
            );
            assert!(
                modules
                    .targets("deep/cmd/main.go", "example.com/app/pkg")
                    .is_empty()
            );
            assert_eq!(
                modules.targets("other/run.go", "example.com/other/pkg"),
                ["other/pkg/inner.go"]
            );
            files.rotate_left(1);
        }
        let modules = GoModules::from_indexed(dir.path(), other_files, None)
            .unwrap()
            .unwrap();
        assert!(
            modules
                .targets("deep/cmd/main.go", "example.com/app/pkg")
                .is_empty()
        );
    }

    #[test]
    fn a_shallower_manifest_without_go_files_wins_over_indexed_siblings() {
        let dir = tempfile::tempdir().unwrap();
        for path in ["nested/code", "shallow", "ignored"] {
            let path = dir.path().join(path);
            std::fs::create_dir_all(&path).unwrap();
            std::fs::write(path.join("go.mod"), "module example.com/duplicate\n").unwrap();
        }
        let config = dir.path().join(".codesage");
        std::fs::create_dir_all(&config).unwrap();
        std::fs::write(
            config.join("config.toml"),
            "[index]\nexclude_patterns = [\"ignored/**\"]\n",
        )
        .unwrap();
        let files = ["nested/code/cmd/main.go", "nested/code/pkg/util.go"];
        let targets = |files| {
            GoModules::from_indexed(dir.path(), files, None)
                .unwrap()
                .unwrap()
        };
        assert!(
            targets(files)
                .targets(files[0], "example.com/duplicate/pkg")
                .is_empty()
        );
        std::fs::remove_file(dir.path().join("shallow/go.mod")).unwrap();
        assert_eq!(
            targets([files[1], files[0]]).targets(files[0], "example.com/duplicate/pkg"),
            [files[1]]
        );
    }
}
