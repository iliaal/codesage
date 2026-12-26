use std::collections::{HashMap, HashSet};

use anyhow::Result;
pub(crate) use codesage_protocol::python::module_candidates;
use codesage_protocol::python::{
    PythonBindingCapture, PythonBindingTarget, PythonImportSite, PythonModuleLoad,
};
use codesage_protocol::{Reference, ReferenceKind, Symbol, SymbolKind};
use codesage_storage::Database;

/// True for `.py`/`.pyi` paths and for indexed extensionless Python scripts.
/// Known non-Python extensions return false without querying the database.
pub(crate) fn is_python_file(db: &Database, path: &str) -> Result<bool> {
    if codesage_protocol::python::is_python_path(path) {
        return Ok(true);
    }
    if !codesage_parser::detect::is_extensionless(std::path::Path::new(path)) {
        return Ok(false);
    }
    db.file_language_matches(path, codesage_protocol::Language::Python)
}

pub(crate) fn resolve_reference(db: &Database, row: &Reference) -> Result<Option<Vec<Symbol>>> {
    if !is_python_file(db, &row.from_file)? {
        return Ok(None);
    }
    if !db.file_interpretation_matches(&row.from_file, crate::index::STRUCTURAL_INTERPRETATION)? {
        return Ok(Some(Vec::new()));
    }
    if row.kind == ReferenceKind::Import {
        return Ok(Some(Vec::new()));
    }
    let Some(target) = db.python_reference_binding(row)? else {
        return Ok(Some(Vec::new()));
    };
    let mut symbols = resolve_target(db, &row.from_file, &target, &mut HashSet::new())?;
    // The parser records these from syntax alone, where a function or constant
    // passed as a value can look like a class.
    if row.kind == ReferenceKind::TypeHint {
        symbols.retain(|symbol| symbol.kind == SymbolKind::Class);
    }
    Ok(Some(symbols))
}

fn resolve_target(
    db: &Database,
    from: &str,
    target: &PythonBindingTarget,
    visited: &mut HashSet<(String, String, String)>,
) -> Result<Vec<Symbol>> {
    codesage_protocol::work::checkpoint()?;
    if visited.len() >= 32 {
        return Ok(Vec::new());
    }
    if target.deleted {
        return Ok(Vec::new());
    }
    if let Some(members) = target.instance {
        if members == 0 {
            return Ok(Vec::new());
        }
        let class = resolve_target(db, from, &instance_class(target), &mut visited.clone())?;
        if class.is_empty() || class.iter().any(|symbol| symbol.kind != SymbolKind::Class) {
            return Ok(Vec::new());
        }
        return resolve_target(db, from, &class_member(target), visited);
    }
    if target.wildcard {
        let Some(module) = &target.module else {
            return Ok(Vec::new());
        };
        let Some(loaded) = db.python_loaded_module(from, module)? else {
            return Ok(Vec::new());
        };
        let head = target.name.split('.').next().unwrap_or("");
        let presence = match loaded.file {
            Some(file) => db.python_wildcard_exports_name(&file, head)?,
            None => Some(false),
        };
        match presence {
            Some(false) => {
                return match &target.fallback {
                    Some(fallback) => resolve_target(db, from, fallback, visited),
                    None => Ok(Vec::new()),
                };
            }
            Some(true) => {}
            None => return Ok(Vec::new()),
        }
    }
    if let Some(module) = &target.module {
        if !visited.insert((from.into(), module.clone(), target.name.clone())) {
            return Ok(Vec::new());
        }
        return resolve_import(db, from, target, visited);
    }
    let Some(line) = target.definition_line else {
        return Ok(Vec::new());
    };
    let symbols = db.python_file_symbols(from)?;
    let owner = symbols.iter().find(|s| s.line_start == line);
    if owner.is_some_and(|owner| {
        owner.kind == codesage_protocol::SymbolKind::Class
            && target
                .name
                .starts_with(&format!("{}.", owner.qualified_name))
    }) {
        let owner = owner.unwrap();
        let member = target
            .name
            .strip_prefix(&format!("{}.", owner.qualified_name))
            .unwrap();
        let (head, tail) = member.split_once('.').unwrap_or((member, ""));
        return match db.python_class_binding(from, &owner.qualified_name, owner.line_start, head)? {
            Some(mut binding) => {
                let prefix = capture_prefix(db, from, &binding)?;
                binding
                    .captures
                    .extend(
                        advance_captures(&target.captures)
                            .into_iter()
                            .map(|mut capture| {
                                capture.attributes += prefix;
                                capture
                            }),
                    );
                binding.import_sites.extend_from_slice(&target.import_sites);
                append_suffix(&mut binding, tail);
                resolve_target(db, from, &binding, visited)
            }
            None => Ok(
                inherited_member(db, owner, member, visited, &mut HashMap::new())?
                    .unwrap_or_default(),
            ),
        };
    }
    Ok(symbols
        .iter()
        .filter(|s| {
            s.qualified_name == target.name
                && (s.line_start == line
                    || owner.is_some_and(|owner| {
                        owner.kind == codesage_protocol::SymbolKind::Class
                            && owner.line_start <= s.line_start
                            && s.line_end <= owner.line_end
                    }))
        })
        .cloned()
        .collect())
}

/// The target naming the class an instance target was built from.
fn instance_class(target: &PythonBindingTarget) -> PythonBindingTarget {
    let mut class = target.clone();
    for _ in 0..class.instance.take().unwrap_or(0) {
        let end = class.name.rfind('.').unwrap_or(0);
        class.name.truncate(end);
    }
    class.fallback = target
        .fallback
        .as_deref()
        .map(|fallback| Box::new(instance_class(fallback)));
    class
}

/// The same target read as a member of the class itself.
fn class_member(target: &PythonBindingTarget) -> PythonBindingTarget {
    let mut member = target.clone();
    member.instance = None;
    member.fallback = target
        .fallback
        .as_deref()
        .map(|fallback| Box::new(class_member(fallback)));
    member
}

type InheritedMembers = HashMap<(String, String, u32), Option<Vec<Symbol>>>;

/// What `member` names on `class` through its base classes: `None` when no
/// base defines it, and no symbols when the bases leave it undecided.
///
/// A base's own definition wins over every later base. One found further up can
/// be overridden by a later base, so a different answer there leaves it
/// undecided, as does a base outside the index that comes first.
fn inherited_member(
    db: &Database,
    class: &Symbol,
    member: &str,
    visited: &mut HashSet<(String, String, String)>,
    seen: &mut InheritedMembers,
) -> Result<Option<Vec<Symbol>>> {
    codesage_protocol::work::checkpoint()?;
    let key = (
        class.file_path.clone(),
        class.qualified_name.clone(),
        class.line_start,
    );
    if let Some(answer) = seen.get(&key) {
        return Ok(answer.clone());
    }
    let undecided = Some(Vec::new());
    if seen.len() >= 32 {
        return Ok(undecided);
    }
    seen.insert(key.clone(), undecided.clone());
    let head = member.split('.').next().unwrap_or(member);
    let mut found: Option<Vec<Symbol>> = None;
    for row in db.python_class_bases(class)? {
        if defines_no_project_member(db, &row)? {
            continue;
        }
        let bases = resolve_reference(db, &row)?.unwrap_or_default();
        let [base] = bases.as_slice() else {
            if found.is_none() {
                return Ok(undecided);
            }
            continue;
        };
        if base.kind != SymbolKind::Class {
            return Ok(undecided);
        }
        let own = db
            .python_class_binding(&base.file_path, &base.qualified_name, base.line_start, head)?
            .is_some();
        let answer = if own {
            Some(resolve_target(
                db,
                &base.file_path,
                &PythonBindingTarget {
                    name: format!("{}.{member}", base.qualified_name),
                    definition_line: Some(base.line_start),
                    ..Default::default()
                },
                visited,
            )?)
        } else {
            inherited_member(db, base, member, visited, seen)?
        };
        match (&found, answer) {
            (None, Some(answer)) if own => {
                found = Some(answer);
                break;
            }
            (None, answer) => found = answer,
            (Some(first), Some(other)) if *first != other => return Ok(undecided),
            _ => {}
        }
    }
    seen.insert(key, found.clone());
    Ok(found)
}

/// Bases that only mark a class: `object` and those of the typing modules and `abc`.
fn defines_no_project_member(db: &Database, base: &Reference) -> Result<bool> {
    let module = db
        .python_reference_binding(base)?
        .and_then(|target| target.module);
    Ok(match module.as_deref() {
        Some(module) => matches!(module, "abc" | "typing" | "typing_extensions"),
        None => base.to_name == "object",
    })
}

fn resolve_import(
    db: &Database,
    from: &str,
    target: &PythonBindingTarget,
    visited: &mut HashSet<(String, String, String)>,
) -> Result<Vec<Symbol>> {
    let Some(module) = target.module.as_deref() else {
        return Ok(Vec::new());
    };
    let name = &target.name;
    let import_sites = target.import_sites.as_slice();
    let captures = target.captures.as_slice();
    let allow_member_import = !target.module_binding;
    let Some(loaded) = db.python_loaded_module(from, module)? else {
        return Ok(Vec::new());
    };
    if name.is_empty() {
        return Ok(Vec::new());
    }
    let module_key = module_candidates(module, from).first().map(|path| {
        path.trim_end_matches("/__init__.py")
            .trim_end_matches(".py")
            .trim_start_matches("src/")
            .replace('/', ".")
    });
    let (head, tail) = name.split_once('.').unwrap_or((name, ""));
    let lookup_modules = captures
        .first()
        .map_or(import_sites, |capture| capture.import_sites.as_slice());
    if loaded.package {
        let separator = if module.ends_with('.') { "" } else { "." };
        let child_module = format!("{module}{separator}{head}");
        if let Some(child) = db.python_loaded_module(from, &child_module)? {
            let state = match (&loaded.file, child.module_keys.last()) {
                (Some(initializer), Some(key)) => db.python_first_module_load(initializer, key)?,
                _ => PythonModuleLoad::Unloaded,
            };
            let explicit = match &module_key {
                Some(key) => {
                    db.python_import_sites_load_module(lookup_modules, &format!("{key}.{head}"))?
                }
                None => Some(false),
            };
            let export = match &loaded.file {
                Some(file) => db.python_export_binding(file, head)?,
                None => None,
            };
            let captured = match (&loaded.file, &child.file) {
                (Some(initializer), Some(child)) if !captures.is_empty() => {
                    captured_self_import_load(db, initializer, head, child, lookup_modules)?
                }
                _ => None,
            };
            let installed = match (captured, state) {
                (Some(false), _) => return Ok(Vec::new()),
                (Some(true), _) => true,
                (None, PythonModuleLoad::Loaded(order)) => export
                    .as_ref()
                    .is_none_or(|export| export.event_order <= order),
                (None, PythonModuleLoad::Unloaded) => match explicit {
                    Some(loaded) => loaded,
                    None => return Ok(Vec::new()),
                },
                (None, PythonModuleLoad::Unknown) => return Ok(Vec::new()),
            };
            if installed {
                return resolve_target(
                    db,
                    from,
                    &PythonBindingTarget {
                        module: Some(child_module),
                        name: tail.into(),
                        module_binding: true,
                        import_sites: import_sites.into(),
                        captures: advance_captures(captures),
                        ..Default::default()
                    },
                    visited,
                );
            }
        }
    }
    if let Some(file) = &loaded.file {
        match db.python_export_presence(file, head)? {
            Some(true) => {
                if let Some(mut export) = db.python_export_binding(file, head)? {
                    let prefix = capture_prefix(db, file, &export)?;
                    export
                        .captures
                        .extend(advance_captures(captures).into_iter().map(|mut capture| {
                            capture.attributes += prefix;
                            capture
                        }));
                    export.import_sites.extend_from_slice(import_sites);
                    export.import_sites.sort();
                    export.import_sites.dedup();
                    append_suffix(&mut export, tail);
                    return resolve_target(db, file, &export, visited);
                }
                if let Some(mut glob) = db.python_export_binding(file, "*")? {
                    glob.captures.extend_from_slice(captures);
                    glob.import_sites.extend_from_slice(import_sites);
                    glob.import_sites.sort();
                    glob.import_sites.dedup();
                    set_wildcard_name(&mut glob, name);
                    return resolve_target(db, file, &glob, visited);
                }
                return Ok(Vec::new());
            }
            None => return Ok(Vec::new()),
            Some(false) => {}
        }
    }
    if loaded.package && allow_member_import {
        resolve_submodule(db, from, module, name, import_sites, captures, visited)
    } else {
        Ok(Vec::new())
    }
}

fn captured_self_import_load(
    db: &Database,
    initializer: &str,
    name: &str,
    child: &str,
    sites: &[PythonImportSite],
) -> Result<Option<bool>> {
    if sites.len() > 32 {
        return Ok(Some(false));
    }
    let mut selected = None;
    for site in sites.iter().filter(|site| site.file == initializer) {
        let row = Reference {
            macro_mask: 0,
            from_file: site.file.clone(),
            from_symbol: None,
            to_name: site.to_name.clone(),
            kind: ReferenceKind::Import,
            line: site.line,
            col: site.col,
            lazy: false,
            type_checking: false,
            is_test: false,
            to: None,
            from_line: None,
        };
        let Some(target) = db.python_reference_binding(&row)? else {
            return Ok(Some(false));
        };
        let Some(namespace) = &target.namespace else {
            continue;
        };
        let own = target.module.as_ref().is_some_and(|module| {
            module_candidates(module, initializer).contains(&initializer.into())
        });
        let named = target.name == name
            || (target.wildcard
                && namespace.iter().any(|(key, value)| {
                    key == "__all__"
                        && value.bound
                        && !value.deleted
                        && value
                            .export_names
                            .as_ref()
                            .is_some_and(|names| names.iter().any(|key| key == name))
                }));
        if own
            && named
            && selected
                .as_ref()
                .is_none_or(|(order, _)| *order < target.event_order)
        {
            selected = Some((target.event_order, row));
        }
    }
    match selected {
        Some((_, row)) => Ok(Some(
            db.python_import_targets(&row)?
                .iter()
                .any(|path| path == child),
        )),
        None => Ok(None),
    }
}

fn advance_captures(captures: &[PythonBindingCapture]) -> Vec<PythonBindingCapture> {
    captures
        .iter()
        .filter(|capture| capture.attributes > 1)
        .map(|capture| PythonBindingCapture {
            attributes: capture.attributes - 1,
            import_sites: capture.import_sites.clone(),
        })
        .collect()
}

fn capture_prefix(db: &Database, from: &str, target: &PythonBindingTarget) -> Result<usize> {
    if target.module.is_some() {
        return Ok(if target.name.is_empty() {
            0
        } else {
            target.name.split('.').count()
        });
    }
    let Some(line) = target.definition_line else {
        return Ok(0);
    };
    Ok(db
        .python_file_symbols(from)?
        .iter()
        .find(|symbol| symbol.line_start == line)
        .and_then(|symbol| {
            target
                .name
                .strip_prefix(&format!("{}.", symbol.qualified_name))
        })
        .map_or(0, |suffix| suffix.split('.').count()))
}

fn append_suffix(target: &mut PythonBindingTarget, suffix: &str) {
    if suffix.is_empty() {
        return;
    }
    if let Some(members) = &mut target.instance {
        *members += suffix.split('.').count();
    }
    if !target.name.is_empty() {
        target.name.push('.');
    }
    target.name.push_str(suffix);
    if let Some(fallback) = &mut target.fallback {
        append_suffix(fallback, suffix);
    }
}

fn set_wildcard_name(target: &mut PythonBindingTarget, name: &str) {
    target.name = name.into();
    if let Some(fallback) = &mut target.fallback {
        set_wildcard_name(fallback, name);
    }
}

fn resolve_submodule(
    db: &Database,
    from: &str,
    module: &str,
    name: &str,
    import_sites: &[PythonImportSite],
    captures: &[PythonBindingCapture],
    visited: &mut HashSet<(String, String, String)>,
) -> Result<Vec<Symbol>> {
    let Some((head, tail)) = name.split_once('.') else {
        return Ok(Vec::new());
    };
    let separator = if module.ends_with('.') { "" } else { "." };
    resolve_target(
        db,
        from,
        &PythonBindingTarget {
            module: Some(format!("{module}{separator}{head}")),
            name: tail.into(),
            definition_line: None,
            module_binding: true,
            import_sites: import_sites.into(),
            captures: advance_captures(captures),
            ..Default::default()
        },
        visited,
    )
}
