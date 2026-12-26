use std::collections::HashMap;
use std::sync::Arc;

use anyhow::Result;
use codesage_protocol::{Language, Reference, ReferenceKind, Symbol, SymbolKind};
use codesage_storage::Database;

#[derive(Default)]
pub(crate) struct Constructors {
    files: HashMap<String, Vec<Symbol>>,
    imports: crate::constructor_imports::ConstructorImports,
}

impl Constructors {
    pub(crate) fn capped(&self) -> bool {
        self.imports.capped()
    }

    fn symbols(&mut self, db: &Database, file: &str) -> Result<&[Symbol]> {
        if !self.files.contains_key(file) {
            let mut symbols = Vec::new();
            for symbol in db.symbols_for_file(file)? {
                if symbol.kind == SymbolKind::Method
                    && symbol.name == "constructor"
                    && !is_instance_constructor(&symbol)?
                {
                    continue;
                }
                symbols.push(symbol);
            }
            self.files.insert(file.to_owned(), symbols);
        }
        Ok(&self.files[file])
    }

    pub(crate) fn append_targets(
        &mut self,
        db: &Database,
        row: &Reference,
        candidates: &mut Vec<Symbol>,
    ) -> Result<()> {
        let language = file_language(db, &row.from_file)?;
        if !matches!(
            (language, row.kind),
            (Some(Language::Python), ReferenceKind::Call)
                | (
                    Some(Language::Php | Language::JavaScript | Language::TypeScript),
                    ReferenceKind::Instantiation
                )
        ) {
            return Ok(());
        }
        let classes: Vec<_> = candidates
            .iter()
            .filter(|s| s.kind == SymbolKind::Class)
            .collect();
        let class = match classes.as_slice() {
            [only] if candidates.len() == 1 => (*only).clone(),
            [] => return Ok(()),
            _ => match self.imports.select(db, row, candidates)? {
                Some(selected) => selected,
                None => return Ok(()),
            },
        };
        let Some((name, separator)) = constructor_name(db, &class.file_path)? else {
            return Ok(());
        };
        let matches: Vec<_> = self
            .symbols(db, &class.file_path)?
            .iter()
            .filter(|symbol| {
                symbol.kind == SymbolKind::Method
                    && constructor_name_matches(&class.file_path, &symbol.name, name)
                    && symbol.qualified_name.rsplit_once(separator).is_some_and(
                        |(owner, member)| owner == class.qualified_name && member == symbol.name,
                    )
                    && class.line_start <= symbol.line_start
                    && symbol.line_end <= class.line_end
            })
            .collect();
        if let [only] = matches.as_slice()
            && !candidates.iter().any(|s| same_symbol(s, only))
        {
            candidates.push((*only).clone());
        }
        Ok(())
    }

    pub(crate) fn owner(&mut self, db: &Database, constructor: &Symbol) -> Result<Option<Symbol>> {
        let Some((name, separator)) = constructor_name(db, &constructor.file_path)? else {
            return Ok(None);
        };
        if constructor.kind != SymbolKind::Method
            || !constructor_name_matches(&constructor.file_path, &constructor.name, name)
        {
            return Ok(None);
        }
        let Some(owner) = constructor
            .qualified_name
            .strip_suffix(&format!("{separator}{}", constructor.name))
        else {
            return Ok(None);
        };
        let symbols = self.symbols(db, &constructor.file_path)?;
        if !symbols
            .iter()
            .any(|symbol| same_symbol(symbol, constructor))
        {
            return Ok(None);
        }
        let classes: Vec<_> = symbols
            .iter()
            .filter(|symbol| {
                symbol.kind == SymbolKind::Class
                    && symbol.qualified_name == owner
                    && symbol.line_start <= constructor.line_start
                    && constructor.line_end <= symbol.line_end
            })
            .collect();
        Ok(match classes.as_slice() {
            [only] => Some((*only).clone()),
            _ => None,
        })
    }

    pub(crate) fn reference_names(
        &mut self,
        db: &Database,
        symbol: &Symbol,
    ) -> Result<Vec<String>> {
        let name = if symbol.name.starts_with('#') && !symbol.qualified_name.is_empty() {
            symbol.qualified_name.clone()
        } else {
            symbol.name.clone()
        };
        let mut names = vec![name];
        if let Some(owner) = self.owner(db, symbol)?
            && owner.name != symbol.name
        {
            names.push(owner.name);
        }
        Ok(names)
    }
}

fn is_instance_constructor(symbol: &Symbol) -> Result<bool> {
    let Some(language @ (Language::JavaScript | Language::TypeScript)) =
        codesage_parser::detect::detect_language(std::path::Path::new(&symbol.file_path))
    else {
        return Ok(true);
    };
    let Some(signature) = &symbol.signature else {
        return Ok(false);
    };
    let source = format!("class Constructor {{ {}\n{{}} }}", signature.declaration);
    let parsed = codesage_parser::parse::parse_file_tolerant(source.as_bytes(), language)?;
    if parsed.degraded {
        return Ok(false);
    }
    let Some(body) = parsed
        .tree
        .root_node()
        .named_child(0)
        .and_then(|class| class.child_by_field_name("body"))
    else {
        return Ok(false);
    };
    let Some(method) = body
        .named_children(&mut body.walk())
        .find(|child| child.kind() == "method_definition")
    else {
        return Ok(false);
    };
    Ok(method
        .child_by_field_name("name")
        .is_some_and(|name| matches!(name.kind(), "property_identifier" | "string"))
        && !method
            .children(&mut method.walk())
            .any(|child| matches!(child.kind(), "static" | "get" | "set" | "async" | "*")))
}

/// Rows that may reference `symbol`: those spelled with its source name, those
/// spelled with a Rust `use` alias of it (`modules` loads the module context
/// only when an import of the name exists), and for a constructor, the rows
/// instantiating its owner.
pub(crate) fn references_for_symbol(
    db: &Database,
    symbol: &Symbol,
    modules: &mut dyn FnMut() -> Result<Arc<crate::rust_modules::RustModules>>,
) -> Result<Vec<Reference>> {
    Ok(references_for_symbol_named(db, symbol, modules, &mut NamedReferences::default())?.into())
}

/// Candidate rows for one definition: the rows every definition of its name
/// shares and those only this one adds.
pub(crate) struct RawReferences {
    shared: Arc<Vec<Reference>>,
    own: Vec<Reference>,
}

impl RawReferences {
    pub(crate) fn iter(&self) -> impl Iterator<Item = &Reference> {
        self.shared.iter().chain(&self.own)
    }

    pub(crate) fn len(&self) -> usize {
        self.shared.len() + self.own.len()
    }
}

impl From<Vec<Reference>> for RawReferences {
    fn from(own: Vec<Reference>) -> Self {
        Self {
            shared: Arc::default(),
            own,
        }
    }
}

impl From<RawReferences> for Vec<Reference> {
    fn from(raw: RawReferences) -> Self {
        let mut rows = Arc::unwrap_or_clone(raw.shared);
        rows.extend(raw.own);
        rows
    }
}

/// Rows of [`Database::find_references`] by spelling, kept for one walk so
/// that same-named definitions (every Python `__init__`, every `get`) read
/// their candidate rows once. Retained rows are charged to a byte budget
/// equal to [`crate::impact::WalkCache::MAX_REFERENCE_BYTES`] and at most
/// [`crate::impact::WalkCache::MAX_SYMBOLS`] spellings are kept; a list that
/// does not fit is read again on each lookup.
pub(crate) struct NamedReferences {
    rows: HashMap<String, Arc<Vec<Reference>>>,
    bytes: usize,
    budget: usize,
    max_entries: usize,
    #[cfg(test)]
    loads: usize,
}

impl Default for NamedReferences {
    fn default() -> Self {
        Self::with_budget(
            crate::impact::WalkCache::MAX_REFERENCE_BYTES,
            crate::impact::WalkCache::MAX_SYMBOLS,
        )
    }
}

impl NamedReferences {
    fn with_budget(budget: usize, max_entries: usize) -> Self {
        Self {
            rows: HashMap::new(),
            bytes: 0,
            budget,
            max_entries,
            #[cfg(test)]
            loads: 0,
        }
    }

    #[cfg(test)]
    pub(crate) fn loads(&self) -> usize {
        self.loads
    }

    fn get(&mut self, db: &Database, name: &str) -> Result<Arc<Vec<Reference>>> {
        if let Some(rows) = self.rows.get(name) {
            return Ok(Arc::clone(rows));
        }
        #[cfg(test)]
        {
            self.loads += 1;
        }
        let rows = Arc::new(db.find_references(name, None)?);
        let bytes = rows.iter().fold(
            rows.capacity()
                .saturating_mul(std::mem::size_of::<Reference>())
                .saturating_add(name.len()),
            |bytes, row| {
                bytes
                    .saturating_add(row.from_file.capacity())
                    .saturating_add(row.to_name.capacity())
                    .saturating_add(row.from_symbol.as_ref().map_or(0, String::capacity))
            },
        );
        if self.rows.len() < self.max_entries && bytes <= self.budget.saturating_sub(self.bytes) {
            self.bytes += bytes;
            self.rows.insert(name.to_owned(), Arc::clone(&rows));
        }
        Ok(rows)
    }
}

/// [`references_for_symbol`] reading candidate rows through `named`.
pub(crate) fn references_for_symbol_named(
    db: &Database,
    symbol: &Symbol,
    modules: &mut dyn FnMut() -> Result<Arc<crate::rust_modules::RustModules>>,
    named: &mut NamedReferences,
) -> Result<RawReferences> {
    let name = if symbol.name.starts_with('#') && !symbol.qualified_name.is_empty() {
        symbol.qualified_name.as_str()
    } else {
        crate::bundle::c_abi_function_name(db, symbol)?.unwrap_or(&symbol.name)
    };
    let shared = named.get(db, name)?;
    let mut own = Vec::new();
    if symbol.file_path.ends_with(".rs") && rust_imports_name(&shared, &symbol.name) {
        own = modules()?.alias_references(db, &symbol.name, &shared)?;
    }
    own.extend(php_qualified_references(db, symbol, shared.iter())?);
    if let Some(owner) = Constructors::default().owner(db, symbol)? {
        own.extend(
            named
                .get(db, &owner.name)?
                .iter()
                .filter(|row| {
                    matches!(row.kind, ReferenceKind::Call | ReferenceKind::Instantiation)
                })
                .cloned(),
        );
    }
    Ok(RawReferences { shared, own })
}

/// A Rust `use` among `rows` imports something by the bare `name`.
pub(crate) fn rust_imports_name(rows: &[Reference], name: &str) -> bool {
    rows.iter().any(|row| {
        row.kind == ReferenceKind::Import
            && row.from_file.ends_with(".rs")
            && row.to_name.rsplit("::").next() == Some(name)
    })
}

/// Add the rows that spell a PHP class by its qualified name in another
/// ASCII case. PHP class names are case-insensitive and the parser stores
/// qualified spellings fully qualified, so `\lib\USER` shares no bare tail
/// with `User` but does share its qualified name.
pub(crate) fn extend_php_qualified_references(
    db: &Database,
    symbol: &Symbol,
    rows: &mut Vec<Reference>,
) -> Result<()> {
    let added = php_qualified_references(db, symbol, rows.iter())?;
    rows.extend(added);
    Ok(())
}

fn php_qualified_references<'a>(
    db: &Database,
    symbol: &Symbol,
    known: impl Iterator<Item = &'a Reference>,
) -> Result<Vec<Reference>> {
    if codesage_parser::detect::detect_language(std::path::Path::new(&symbol.file_path))
        != Some(Language::Php)
        || !matches!(
            symbol.kind,
            SymbolKind::Class | SymbolKind::Interface | SymbolKind::Trait | SymbolKind::Enum
        )
    {
        return Ok(Vec::new());
    }
    let qualified = if symbol.qualified_name.contains('\\') {
        symbol.qualified_name.clone()
    } else {
        format!("\\{}", symbol.qualified_name)
    };
    let mut added = db.find_references(&qualified, None)?;
    if !added.is_empty() {
        let seen: std::collections::HashSet<_> = known
            .map(|r| (r.from_file.as_str(), r.line, r.col, r.kind))
            .collect();
        added.retain(|r| !seen.contains(&(r.from_file.as_str(), r.line, r.col, r.kind)));
    }
    Ok(added)
}

pub(crate) fn same_symbol(left: &Symbol, right: &Symbol) -> bool {
    left.file_path == right.file_path
        && left.qualified_name == right.qualified_name
        && left.line_start == right.line_start
        && left.col_start == right.col_start
        && left.kind == right.kind
}

fn file_language(db: &Database, file: &str) -> Result<Option<Language>> {
    Ok(
        match codesage_parser::detect::detect_language(std::path::Path::new(file)) {
            Some(lang) => Some(lang),
            None if crate::python_bindings::is_python_file(db, file)? => Some(Language::Python),
            None => None,
        },
    )
}

fn constructor_name(db: &Database, file: &str) -> Result<Option<(&'static str, char)>> {
    Ok(match file_language(db, file)? {
        Some(Language::Python) => Some(("__init__", '.')),
        Some(Language::Php) => Some(("__construct", '\\')),
        Some(Language::JavaScript | Language::TypeScript) => Some(("constructor", '.')),
        _ => None,
    })
}

fn constructor_name_matches(file: &str, actual: &str, expected: &str) -> bool {
    if codesage_parser::detect::detect_language(std::path::Path::new(file)) == Some(Language::Php) {
        actual.eq_ignore_ascii_case(expected)
    } else {
        actual == expected
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Two Python classes whose `__init__` definitions share one spelling,
    /// each instantiated once from `use.py`.
    pub(crate) fn same_named_constructors() -> (tempfile::TempDir, Database, Vec<Symbol>) {
        let root = tempfile::tempdir().unwrap();
        std::fs::create_dir(root.path().join(".codesage")).unwrap();
        for (file, class) in [("a.py", "A"), ("b.py", "B")] {
            std::fs::write(
                root.path().join(file),
                format!("class {class}:\n    def __init__(self):\n        self.x = 1\n"),
            )
            .unwrap();
        }
        std::fs::write(
            root.path().join("use.py"),
            "from a import A\nfrom b import B\n\n\ndef run():\n    A()\n    B()\n",
        )
        .unwrap();
        let db = Database::open(&root.path().join(".codesage/index.db")).unwrap();
        crate::full_index(root.path(), &db, &[], false).unwrap();
        let mut inits = db.find_symbols("__init__", None).unwrap();
        inits.sort_by(|a, b| a.file_path.cmp(&b.file_path));
        assert_eq!(inits.len(), 2);
        (root, db, inits)
    }

    fn no_modules() -> Result<Arc<crate::rust_modules::RustModules>> {
        unreachable!("no Rust symbols in this fixture")
    }

    #[test]
    fn shared_named_references_read_each_spelling_once_and_match_a_cold_read() {
        let (_root, db, inits) = same_named_constructors();
        let mut named = NamedReferences::default();
        for init in inits.iter().chain(inits.iter()) {
            let cold = references_for_symbol(&db, init, &mut no_modules).unwrap();
            let warm: Vec<Reference> =
                references_for_symbol_named(&db, init, &mut no_modules, &mut named)
                    .unwrap()
                    .into();
            assert_eq!(warm, cold, "{init:?}");
            let class = if init.file_path == "a.py" { "A" } else { "B" };
            assert!(
                warm.iter().any(|row| row.to_name == class
                    && row.from_file == "use.py"
                    && row.kind == ReferenceKind::Call),
                "{init:?}: {warm:?}"
            );
            // The owner's import rows name the class but do not construct it.
            assert!(
                !warm
                    .iter()
                    .any(|row| row.to_name.ends_with(class) && row.kind != ReferenceKind::Call),
                "{init:?}: {warm:?}"
            );
        }
        // `__init__` once for both definitions, plus each owner class once.
        assert_eq!(named.loads, 3);
        assert_eq!(named.rows.len(), 3);
    }

    #[test]
    fn named_references_over_budget_are_read_again() {
        let (_root, db, _inits) = same_named_constructors();
        let mut probe = NamedReferences::default();
        probe.get(&db, "A").unwrap();
        let a = probe.bytes;
        probe.get(&db, "B").unwrap();
        let b = probe.bytes - a;
        assert!(a > 0 && b > 0);
        // The charge is the row slots, every owned string and the key.
        let rows = db.find_references("A", None).unwrap();
        let charge = rows.capacity() * std::mem::size_of::<Reference>()
            + rows
                .iter()
                .map(|row| {
                    row.from_file.capacity()
                        + row.to_name.capacity()
                        + row.from_symbol.as_ref().map_or(0, String::capacity)
                })
                .sum::<usize>()
            + "A".len();
        assert!(rows.iter().any(|row| row.from_symbol.is_some()), "{rows:?}");
        assert_eq!(a, charge);
        // A list that exactly fills the remaining budget is kept.
        let mut exact = NamedReferences::with_budget(a, 1);
        exact.get(&db, "A").unwrap();
        exact.get(&db, "A").unwrap();
        assert_eq!((exact.bytes, exact.loads, exact.rows.len()), (a, 1, 1));
        // Either list fits the budget alone, but not both.
        let mut named = NamedReferences::with_budget(a + b - 1, 2);
        let first = named.get(&db, "A").unwrap();
        assert_eq!(named.bytes, a);
        let second = named.get(&db, "B").unwrap();
        assert_eq!(named.bytes, a);
        assert_eq!(named.get(&db, "A").unwrap(), first);
        assert_eq!(named.loads, 2);
        assert_eq!(named.get(&db, "B").unwrap(), second);
        assert_eq!(named.loads, 3);
        assert_eq!(named.rows.len(), 1);
        // Both lists fit the bytes, but only one spelling fits the entry cap.
        let mut capped = NamedReferences::with_budget(a + b, 1);
        capped.get(&db, "A").unwrap();
        capped.get(&db, "B").unwrap();
        capped.get(&db, "B").unwrap();
        assert_eq!((capped.bytes, capped.loads, capped.rows.len()), (a, 3, 1));
        let mut roomy = NamedReferences::with_budget(a + b, 2);
        roomy.get(&db, "A").unwrap();
        roomy.get(&db, "B").unwrap();
        roomy.get(&db, "B").unwrap();
        assert_eq!((roomy.bytes, roomy.loads, roomy.rows.len()), (a + b, 2, 2));
    }
}
