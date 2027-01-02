//! The definitions of one name, with the part of callee resolution that does
//! not depend on the calling file kept per kind of caller. A walk resolves a
//! common method name from hundreds of files against hundreds of definitions;
//! a caller then costs one lookup per import instead of one test per
//! definition and import.

use std::sync::{Arc, Mutex};

use anyhow::Result;
use codesage_protocol::{Language, ReferenceKind, Symbol, Visibility};
use codesage_storage::Database;

use super::{
    is_header_static, is_js_private_name, is_macro_for_c_caller, is_php_class_like,
    language_admits, reference_definition_admits,
};

/// The import rows of one caller file, sorted.
#[derive(Debug, Default)]
pub(crate) struct CallerImports {
    texts: Vec<String>,
    /// Positions of the texts holding a separator that [`super::ImportRef`]
    /// gives a meaning. For importers other than Rust and Python files, any
    /// other text targets a symbol only by equalling one of its names.
    patterns: Vec<u32>,
}

impl From<Vec<String>> for CallerImports {
    fn from(texts: Vec<String>) -> Self {
        let patterns = (0u32..)
            .zip(&texts)
            .filter(|(_, text)| text.contains('/') || text.contains("::"))
            .map(|(position, _)| position)
            .collect();
        Self { texts, patterns }
    }
}

impl std::ops::Deref for CallerImports {
    type Target = [String];

    fn deref(&self) -> &[String] {
        &self.texts
    }
}

impl CallerImports {
    pub(super) fn patterns(&self) -> impl Iterator<Item = &str> {
        self.patterns
            .iter()
            .map(|position| self.texts[*position as usize].as_str())
    }

    pub(super) fn symbol_names(&self) -> impl Iterator<Item = &str> {
        let mut patterns = self.patterns.iter().copied().peekable();
        (0u32..)
            .zip(&self.texts)
            .filter_map(move |(position, text)| {
                patterns
                    .next_if_eq(&position)
                    .is_none()
                    .then_some(text.as_str())
            })
    }

    pub(crate) fn heap_bytes(&self) -> usize {
        let slots = self.texts.capacity() * std::mem::size_of::<String>()
            + self.patterns.capacity() * std::mem::size_of::<u32>();
        self.texts
            .iter()
            .fold(slots, |bytes, text| bytes.saturating_add(text.capacity()))
    }
}

/// What `db.find_symbols(name, None)` returns.
pub(crate) struct NamedDefinitions {
    pub(crate) symbols: Vec<Symbol>,
    /// None for rows read for a single resolution, where preparing costs more
    /// than it saves.
    prepared: Option<Mutex<PreparedByTraits>>,
}

type PreparedByTraits = Vec<(CallerTraits, Arc<Admitted>)>;

/// Everything about a caller that admission of a definition by language and
/// reference kind reads. `FunctionValue` rows and Rust callers compare paths
/// or module state as well and have no traits.
#[derive(Clone, Copy, PartialEq, Eq)]
struct CallerTraits {
    language: Option<Language>,
    c_source: bool,
    value_use: bool,
}

/// Positions in [`NamedDefinitions::symbols`], ascending unless sorted by a key.
#[derive(Default)]
pub(super) struct Admitted {
    pub(super) all: Vec<u32>,
    /// Class-likes a PHP caller binds by namespace; empty for other callers.
    pub(super) php_classes: Vec<u32>,
    /// `all` without `php_classes`.
    pub(super) others: Vec<u32>,
    /// No definition in `others` needs a visibility or include check.
    pub(super) visible_everywhere: bool,
    by_file: Vec<u32>,
    by_qualified_name: Vec<u32>,
    by_name: Vec<u32>,
    names: NameFilter,
}

/// Rules most strings out as a name of any definition in `Admitted::others`
/// by last byte and length. Nearly every import of a caller names something
/// else than the member being resolved.
#[derive(Default)]
struct NameFilter {
    last_bytes: [u64; 4],
    lengths: u64,
}

impl NameFilter {
    fn bits(name: &str) -> (usize, u64, u64) {
        let last = name.as_bytes().last().copied().unwrap_or(0);
        (
            usize::from(last >> 6),
            1 << (last & 63),
            1 << (name.len() & 63),
        )
    }

    fn add(&mut self, name: &str) {
        let (word, last, length) = Self::bits(name);
        self.last_bytes[word] |= last;
        self.lengths |= length;
    }

    fn may_hold(&self, name: &str) -> bool {
        let (word, last, length) = Self::bits(name);
        self.last_bytes[word] & last != 0 && self.lengths & length != 0
    }
}

impl NamedDefinitions {
    /// Upper bound of the bytes one symbol's positions take in `Admitted`,
    /// for the four trait sets a mixed-language project realistically meets.
    pub(crate) const PREPARED_BYTES_PER_SYMBOL: usize = 4 * 5 * std::mem::size_of::<u32>();

    pub(crate) fn once(symbols: Vec<Symbol>) -> Self {
        Self {
            symbols,
            prepared: None,
        }
    }

    pub(crate) fn shared(symbols: Vec<Symbol>) -> Self {
        Self {
            symbols,
            prepared: Some(Mutex::new(Vec::new())),
        }
    }

    pub(super) fn at(&self, position: u32) -> &Symbol {
        &self.symbols[position as usize]
    }

    /// The definitions callers like `caller_file` admit, or None when that
    /// has to be decided for this caller alone.
    pub(super) fn admitted(
        &self,
        db: &Database,
        caller_file: &str,
        language: Option<Language>,
        spelling: &str,
        kind: Option<ReferenceKind>,
    ) -> Result<Option<Arc<Admitted>>> {
        let Some(prepared) = &self.prepared else {
            return Ok(None);
        };
        if kind == Some(ReferenceKind::FunctionValue)
            || caller_file.ends_with(".rs")
            || is_js_private_name(spelling)
        {
            return Ok(None);
        }
        let traits = CallerTraits {
            language,
            c_source: caller_file.ends_with(".c"),
            value_use: kind == Some(ReferenceKind::ValueUse),
        };
        let mut prepared = prepared.lock().unwrap_or_else(|held| held.into_inner());
        if let Some((_, admitted)) = prepared.iter().find(|(known, _)| *known == traits) {
            return Ok(Some(Arc::clone(admitted)));
        }
        let mut admitted = Admitted {
            visible_everywhere: true,
            ..Admitted::default()
        };
        for (position, symbol) in (0u32..).zip(&self.symbols) {
            if !language_admits(caller_file, language, symbol)
                || is_macro_for_c_caller(language, symbol)
                || !reference_definition_admits(db, caller_file, spelling, kind, symbol)?
            {
                continue;
            }
            admitted.all.push(position);
            if language == Some(Language::Php) && is_php_class_like(symbol) {
                admitted.php_classes.push(position);
                continue;
            }
            admitted.others.push(position);
            admitted.names.add(&symbol.qualified_name);
            admitted.names.add(&symbol.name);
            admitted.visible_everywhere &= !is_header_static(symbol)
                && !symbol.name.starts_with('#')
                && matches!(
                    symbol.visibility,
                    None | Some(Visibility::Public | Visibility::Private | Visibility::Protected)
                );
        }
        let sorted_by = |key: fn(&Symbol) -> &str| {
            let mut positions = admitted.others.clone();
            positions.sort_by(|a, b| key(self.at(*a)).cmp(key(self.at(*b))));
            positions
        };
        let by_file = sorted_by(|symbol| &symbol.file_path);
        let by_qualified_name = sorted_by(|symbol| &symbol.qualified_name);
        let by_name = sorted_by(|symbol| &symbol.name);
        let admitted = Arc::new(Admitted {
            by_file,
            by_qualified_name,
            by_name,
            ..admitted
        });
        prepared.push((traits, Arc::clone(&admitted)));
        Ok(Some(admitted))
    }

    pub(super) fn in_file<'a>(&self, admitted: &'a Admitted, file: &str) -> &'a [u32] {
        self.equal_range(&admitted.by_file, file, |symbol| &symbol.file_path)
    }

    /// Add the definitions in `admitted.others` whose name or qualified name
    /// is one of `names`.
    pub(super) fn extend_with_named<'a>(
        &self,
        admitted: &Admitted,
        names: impl Iterator<Item = &'a str>,
        found: &mut Vec<u32>,
    ) {
        for name in names.filter(|name| admitted.names.may_hold(name)) {
            found.extend(
                self.equal_range(&admitted.by_qualified_name, name, |symbol| {
                    &symbol.qualified_name
                }),
            );
            found.extend(self.equal_range(&admitted.by_name, name, |symbol| &symbol.name));
        }
    }

    fn equal_range<'a>(
        &self,
        sorted: &'a [u32],
        wanted: &str,
        key: fn(&Symbol) -> &str,
    ) -> &'a [u32] {
        let start = sorted.partition_point(|position| key(self.at(*position)) < wanted);
        let len = sorted[start..].partition_point(|position| key(self.at(*position)) == wanted);
        &sorted[start..start + len]
    }
}

#[cfg(test)]
mod tests {
    use codesage_protocol::{FileInfo, Reference, SymbolKind};

    use super::*;
    use crate::bundle::{
        CalleeContext, HeaderIncludes, import_refs_for_file, resolve_callee_definitions_with_lookup,
    };

    fn language(path: &str) -> Language {
        codesage_parser::detect::detect_language(std::path::Path::new(path)).unwrap()
    }

    /// Prepared rows answer every caller as rows read for that caller alone.
    #[test]
    fn shared_definitions_resolve_like_definitions_read_once() {
        let db = Database::open_in_memory().unwrap();
        let files = [
            "app/A.php",
            "app/B.php",
            "app/C.php",
            "web/a.ts",
            "web/b.ts",
            "web/c.js",
            "src/a.c",
            "src/b.c",
            "src/c.h",
            "src/d.cpp",
            "src/Main.java",
            "src/lib.rs",
            "src/other.rs",
        ];
        let imports = [
            "App\\A::run",
            "App\\A",
            "run",
            "./b",
            "../web/a",
            "c.h",
            "src/c.h",
            "crate::other::run",
            "other::run",
            "web::a::run",
        ];
        let kinds = [SymbolKind::Method, SymbolKind::Function, SymbolKind::Class];
        let visibilities = [
            None,
            Some(Visibility::Public),
            Some(Visibility::Private),
            Some(Visibility::File),
        ];
        for (position, path) in files.iter().enumerate() {
            let id = db
                .upsert_file(&FileInfo {
                    path: path.to_string(),
                    language: language(path),
                    content_hash: "hash".into(),
                    is_test: false,
                })
                .unwrap();
            let owner = path.rsplit('/').next().unwrap().split('.').next().unwrap();
            let symbols: Vec<Symbol> = ["run", "Shape"]
                .iter()
                .enumerate()
                .flat_map(|(line, name)| {
                    let qualified = if path.ends_with(".php") {
                        format!("App\\{owner}::{name}")
                    } else {
                        name.to_string()
                    };
                    [qualified, name.to_string()]
                        .map(|qualified_name| (line, *name, qualified_name))
                })
                .enumerate()
                .map(|(row, (line, name, qualified_name))| Symbol {
                    name: name.to_string(),
                    qualified_name,
                    kind: kinds[if line == 1 { 2 } else { (position + row) % 2 }],
                    file_path: path.to_string(),
                    line_start: 10 * row as u32 + 1,
                    line_end: 10 * row as u32 + 5,
                    visibility: visibilities[(position + row) % visibilities.len()],
                    col_start: 0,
                    col_end: 0,
                    rationale: Vec::new(),
                    signature: None,
                    is_test: false,
                    overloaded: false,
                    same_line_overload: false,
                })
                .collect();
            db.insert_symbols(id, &symbols).unwrap();
            let refs: Vec<Reference> = imports
                .iter()
                .enumerate()
                .filter(|(ix, _)| (ix + position) % 3 != 0)
                .map(|(ix, to_name)| Reference {
                    macro_mask: 0,
                    from_file: path.to_string(),
                    from_symbol: None,
                    to_name: to_name.to_string(),
                    kind: ReferenceKind::ImportBinding,
                    line: ix as u32 + 1,
                    col: 0,
                    lazy: false,
                    type_checking: false,
                    to: None,
                    from_line: None,
                    is_test: false,
                })
                .collect();
            db.insert_references(id, &refs).unwrap();
        }
        let modules = crate::rust_modules::RustModules::default();
        let mut resolved = 0;
        for name in ["run", "Shape", "App\\A::run", "missing"] {
            let shared = Arc::new(NamedDefinitions::shared(
                db.find_symbols(name, None).unwrap(),
            ));
            for caller in files {
                for kind in [
                    None,
                    Some(ReferenceKind::Call),
                    Some(ReferenceKind::ValueUse),
                    Some(ReferenceKind::FunctionValue),
                ] {
                    let [one, all] = [false, true].map(|prepared| {
                        resolve_callee_definitions_with_lookup(
                            &db,
                            caller,
                            name,
                            &mut || Ok(Arc::new(import_refs_for_file(&db, caller)?.into())),
                            &mut |wanted| {
                                Ok(if prepared && wanted == name {
                                    Arc::clone(&shared)
                                } else {
                                    Arc::new(NamedDefinitions::once(db.find_symbols(wanted, None)?))
                                })
                            },
                            CalleeContext {
                                modules: &modules,
                                kind,
                                header_includes: &mut HeaderIncludes::default(),
                            },
                        )
                        .unwrap()
                    });
                    assert_eq!(one, all, "{caller} {name} {kind:?}");
                    resolved += all.len();
                }
            }
        }
        assert!(resolved > 100, "{resolved}");
    }
}
