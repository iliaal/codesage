//! Blood has no imports: a bare name is the item of the caller's own namespace,
//! whichever file of the package declares it (`lookup` in the compiler's
//! `resolve/names.blood`). A namespace spans files and directories, has no
//! parent lookup, and a `priv` item stops at its package, the nearest directory
//! holding a `package.blood`.

use std::collections::{HashMap, HashSet};

use anyhow::Result;
use codesage_protocol::{BLOOD_UNBOUND_NAME, Reference, ReferenceKind, Symbol, SymbolKind};
use codesage_storage::Database;

/// Whether `row` is a method on a value or a local: it has no definition to be
/// found by its spelling, so no consumer may bind it.
pub(crate) fn unbound_name(row: &Reference) -> bool {
    row.macro_mask == BLOOD_UNBOUND_NAME && row.from_file.ends_with(".blood")
}

pub(crate) fn scoped_reference(row: &Reference) -> bool {
    row.from_file.ends_with(".blood")
        && !row.to_name.contains('.')
        && !unbound_name(row)
        && matches!(
            row.kind,
            ReferenceKind::Call
                | ReferenceKind::Instantiation
                | ReferenceKind::TypeHint
                | ReferenceKind::ValueUse
                | ReferenceKind::Inheritance
        )
}

/// Whether a reference of `kind` can name a definition of `found`.
fn admits(kind: ReferenceKind, found: SymbolKind) -> bool {
    match kind {
        ReferenceKind::Call => found == SymbolKind::Function,
        ReferenceKind::Instantiation => found == SymbolKind::Struct,
        ReferenceKind::ValueUse => found == SymbolKind::Constant,
        // A layer's service.
        ReferenceKind::Inheritance => {
            matches!(found, SymbolKind::Trait | SymbolKind::Interface)
        }
        // Type aliases and bundles are indexed as constants, layers as classes.
        ReferenceKind::TypeHint => matches!(
            found,
            SymbolKind::Struct
                | SymbolKind::Enum
                | SymbolKind::Trait
                | SymbolKind::Interface
                | SymbolKind::Class
                | SymbolKind::Constant
        ),
        _ => false,
    }
}

fn package_of<'a>(packages: &HashSet<String>, file: &'a str) -> &'a str {
    let mut directory = file;
    while let Some((parent, _)) = directory.rsplit_once('/') {
        if packages.contains(parent) {
            return parent;
        }
        directory = parent;
    }
    ""
}

#[derive(Default)]
pub(crate) struct BloodNames {
    /// Directories below the project root that hold a `package.blood`.
    packages: Option<HashSet<String>>,
    /// The `namespace` lines of each caller file, in source order.
    namespaces: HashMap<String, Vec<(u32, String)>>,
    definitions: HashMap<String, Vec<Symbol>>,
}

impl BloodNames {
    /// The one definition in the caller's namespace and package that `row`
    /// names. None leaves the row to name-based resolution: it is not a bare
    /// Blood name, the file has no namespace there, or the namespace does not
    /// hold exactly one definition of that name and of a fitting kind.
    pub(crate) fn target(&mut self, db: &Database, row: &Reference) -> Result<Option<Symbol>> {
        if !scoped_reference(row) {
            return Ok(None);
        }
        if !self.namespaces.contains_key(&row.from_file) {
            let mut lines: Vec<(u32, String)> = db
                .symbols_for_file(&row.from_file)?
                .into_iter()
                .filter(|symbol| symbol.kind == SymbolKind::Namespace)
                .map(|symbol| (symbol.line_start, symbol.qualified_name))
                .collect();
            lines.sort();
            self.namespaces.insert(row.from_file.clone(), lines);
        }
        let lines = &self.namespaces[&row.from_file];
        let preceding = lines.partition_point(|(line, _)| *line <= row.line);
        let Some((_, namespace)) = preceding.checked_sub(1).map(|index| &lines[index]) else {
            return Ok(None);
        };
        let qualified = format!("{namespace}.{}", row.to_name);
        if !self.definitions.contains_key(&qualified) {
            let mut found = db.find_symbols(&qualified, None)?;
            found.retain(|symbol| {
                symbol.file_path.ends_with(".blood") && symbol.kind != SymbolKind::Namespace
            });
            self.definitions.insert(qualified.clone(), found);
        }
        if self.definitions[&qualified].is_empty() {
            return Ok(None);
        }
        if self.packages.is_none() {
            self.packages = Some(
                db.all_file_paths()?
                    .iter()
                    .filter_map(|path| path.strip_suffix("/package.blood"))
                    .map(str::to_string)
                    .collect(),
            );
        }
        let packages = self.packages.get_or_insert_default();
        let package = package_of(packages, &row.from_file);
        let mut visible = self.definitions[&qualified]
            .iter()
            .filter(|symbol| package_of(packages, &symbol.file_path) == package);
        Ok(match (visible.next(), visible.next()) {
            (Some(only), None) if admits(row.kind, only.kind) => Some(only.clone()),
            _ => None,
        })
    }
}
