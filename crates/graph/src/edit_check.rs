use std::collections::HashMap;
#[cfg(unix)]
use std::io::Read;
use std::path::{Component, Path};

use anyhow::{Context, Result, ensure};
use codesage_parser::signature::{declarator, parameter_arity};
use codesage_parser::{detect::detect_language_for_bytes, parse::parse_file};
pub use codesage_protocol::Arity;
use codesage_protocol::{Handle, Language, Symbol};
use codesage_storage::Database;
use schemars::JsonSchema;
use serde::Serialize;
use tree_sitter::Node;

const MAX_SOURCE_BYTES: usize = 1_048_576;
const MAX_CALLERS: usize = 100;

/// A request refused before or during the check. Typed so the MCP layer can
/// name the error code from the variant instead of matching message text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EditCheckRefusal {
    /// `project` is not an absolute Git worktree root.
    ProjectPath(String),
    /// A parameter is malformed.
    Param(String),
    /// A parameter or the pinned source exceeds a byte cap.
    OverCap(String),
    /// No declaration at HEAD matches `symbol` (and `line`, when given).
    NotFound(String),
    /// Several declarations at HEAD match; `lines` are their one-based start
    /// lines, sorted, so a retry can pass one, and `handles` name the same
    /// declarations in the shared target grammar (`sym:<file>#<name>@<line>`).
    Ambiguous {
        message: String,
        lines: Vec<usize>,
        handles: Vec<String>,
    },
    /// The pinned source itself cannot be analysed, so no verdict exists.
    Incomplete(String),
}

impl EditCheckRefusal {
    pub fn message(&self) -> &str {
        match self {
            Self::ProjectPath(message)
            | Self::Param(message)
            | Self::OverCap(message)
            | Self::NotFound(message)
            | Self::Incomplete(message)
            | Self::Ambiguous { message, .. } => message,
        }
    }
}

impl std::fmt::Display for EditCheckRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.message())
    }
}

impl std::error::Error for EditCheckRefusal {}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, JsonSchema)]
pub struct Signature {
    pub declaration: String,
    pub arity: Option<Arity>,
    pub visibility: Option<String>,
}

#[derive(Debug, Serialize, JsonSchema)]
pub struct IncompatibleCaller {
    pub file: String,
    pub line: usize,
    pub expression: String,
    pub reason: String,
}

#[derive(Debug, Serialize, JsonSchema)]
pub struct EditCheckReport {
    pub head: String,
    pub file: String,
    pub symbol: String,
    pub line: usize,
    pub worktree_matches_head: bool,
    pub before: Signature,
    pub after: Signature,
    pub arity_changed: bool,
    pub visibility_changed: bool,
    pub overloads_before: Vec<Signature>,
    pub overloads_after: Vec<Signature>,
    pub overloads_changed: bool,
    pub incompatible_callers: Vec<IncompatibleCaller>,
    pub callers_truncated: bool,
    pub unknown: Vec<String>,
    pub counts_floor: bool,
}

fn git(root: &Path, args: &[&str]) -> Result<Vec<u8>> {
    let output = crate::git_command(root)
        .env("GIT_OPTIONAL_LOCKS", "0")
        .args(args)
        .output()
        .context("read Git HEAD")?;
    ensure!(
        output.status.success(),
        "Git HEAD read failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    Ok(output.stdout)
}

/// Compare a proposed declaration against the one at Git HEAD.
///
/// `symbol` takes the shared target grammar's symbol spelling as well as a
/// bare declaration name: a `sym:<file>#<qualified>[@<line>]` handle from
/// `find_symbol` names the declaration outright. The handle is parsed against
/// Git HEAD rather than resolved through the optional signature cache.
pub fn edit_check(
    project: &Path,
    file: &str,
    symbol: &str,
    line: Option<usize>,
    replacement: &str,
) -> Result<EditCheckReport> {
    if !project.is_absolute() {
        return Err(EditCheckRefusal::ProjectPath("project must be absolute".into()).into());
    }
    if file.is_empty()
        || !Path::new(file)
            .components()
            .all(|c| matches!(c, Component::Normal(_)))
    {
        return Err(EditCheckRefusal::Param(
            "file must be a repository-relative path without traversal".into(),
        )
        .into());
    }
    let (symbol, line) = parse_edit_target(file, symbol, line)?;
    let symbol = symbol.as_str();
    if replacement.len() > MAX_SOURCE_BYTES {
        return Err(EditCheckRefusal::OverCap("replacement exceeds 1 MiB".into()).into());
    }
    let root = project.canonicalize()?;
    let git_root = git(&root, &["rev-parse", "--show-toplevel"])?;
    if Path::new(std::str::from_utf8(&git_root)?.trim_end()).canonicalize()? != root {
        return Err(
            EditCheckRefusal::ProjectPath("project must be the Git worktree root".into()).into(),
        );
    }
    let head = String::from_utf8(git(&root, &["rev-parse", "--verify", "HEAD^{commit}"])?)?
        .trim()
        .to_owned();
    let object = format!("{head}:{file}");
    let entry = git(&root, &["ls-tree", &head, "--", file])?;
    if entry.is_empty() {
        return Err(EditCheckRefusal::NotFound(format!("`{file}` is not at Git HEAD")).into());
    }
    if !(entry.starts_with(b"100644 ") || entry.starts_with(b"100755 ")) {
        return Err(
            EditCheckRefusal::Param("HEAD path must be a regular source file".into()).into(),
        );
    }
    let size: usize = String::from_utf8(git(&root, &["cat-file", "-s", &object])?)?
        .trim()
        .parse()?;
    if size > MAX_SOURCE_BYTES {
        return Err(EditCheckRefusal::OverCap("HEAD file exceeds 1 MiB".into()).into());
    }
    let source = String::from_utf8(git(&root, &["cat-file", "blob", &object])?)?;
    let Some(language) = detect_language_for_bytes(Path::new(file), false, source.as_bytes())
    else {
        return Err(EditCheckRefusal::Param("unsupported source language".into()).into());
    };
    if language == Language::Blood {
        return Err(EditCheckRefusal::Param("edit_check does not support Blood".into()).into());
    }
    if Path::new(file).extension().is_some_and(|ext| ext == "h") {
        return Err(EditCheckRefusal::Param(
            "ambiguous .h dialect: use an unambiguous source file".into(),
        )
        .into());
    }
    let cached = stored_signatures(&root, file, &source, language).unwrap_or_default();
    let mut report =
        check_source_cached(&source, language, file, symbol, line, replacement, &cached)?;
    report.head = head;
    report.worktree_matches_head = worktree_matches(&root.join(file), source.as_bytes());
    if !report.worktree_matches_head {
        report.unknown.push("The working file differs from HEAD or cannot be read as a regular file without following a symlink; findings describe HEAD callers only.".into());
    }
    Ok(report)
}

fn stored_signatures(
    root: &Path,
    file: &str,
    source: &str,
    language: Language,
) -> Result<Vec<Symbol>> {
    let db = Database::open_read_only(&root.join(".codesage/index.db"))?;
    let _snapshot = db.read_snapshot()?;
    if db.get_indexed_file_hash(file)?.as_deref()
        != Some(codesage_parser::discover::content_hash(source.as_bytes()).as_str())
        || !db.file_interpretation_matches(file, crate::STRUCTURAL_INTERPRETATION)?
        || !db.file_language_matches(file, language)?
    {
        return Ok(Vec::new());
    }
    db.symbols_for_file(file)
}

/// Read a `sym:` handle as `(declaration name, line)`. A bare name passes
/// through. The handle's path must be `file`: the check is pinned to one
/// blob, so a handle naming another file is a mistake, not a redirection.
fn parse_edit_target(
    file: &str,
    symbol: &str,
    line: Option<usize>,
) -> Result<(String, Option<usize>)> {
    let Some(handle) = Handle::parse(symbol) else {
        return Ok((symbol.to_string(), line));
    };
    let Handle::Symbol {
        path,
        qualified,
        line: handle_line,
    } = handle
    else {
        return Err(EditCheckRefusal::Param(
            "symbol must be a declaration name or a `sym:` handle".into(),
        )
        .into());
    };
    if path != file {
        return Err(EditCheckRefusal::Param(format!(
            "handle names `{path}`, but `file` is `{file}`"
        ))
        .into());
    }
    let name = declaration_name(&qualified).to_string();
    Ok((name, line.or(handle_line.map(|l| l as usize))))
}

/// The unqualified declaration name a qualified name ends in.
fn declaration_name(qualified: &str) -> &str {
    ["::", "\\", "."]
        .iter()
        .filter_map(|sep| qualified.rfind(sep).map(|pos| pos + sep.len()))
        .max()
        .map_or(qualified, |cut| &qualified[cut..])
}

/// `sym:<file>#<name>@<line>` for one declaration at HEAD. Minted from the
/// pinned source, independent of any optional signature cache.
fn declaration_handle(file: &str, symbol: &str, line: usize) -> Option<String> {
    Handle::try_symbol(file, symbol, u32::try_from(line).ok()).map(|h| h.to_string())
}

#[cfg(unix)]
fn worktree_matches(path: &Path, source: &[u8]) -> bool {
    use std::os::unix::fs::OpenOptionsExt;
    std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)
        .is_ok_and(|file| {
            if !file.metadata().is_ok_and(|metadata| metadata.is_file()) {
                return false;
            }
            let mut bytes = Vec::new();
            file.take((MAX_SOURCE_BYTES + 1) as u64)
                .read_to_end(&mut bytes)
                .is_ok()
                && bytes == source
        })
}

#[cfg(not(unix))]
fn worktree_matches(_path: &Path, _source: &[u8]) -> bool {
    false
}

fn text<'a>(node: Node<'_>, source: &'a str) -> &'a str {
    &source[node.byte_range()]
}

fn children(node: Node<'_>) -> Vec<Node<'_>> {
    node.named_children(&mut node.walk()).collect()
}

fn walk<'tree>(node: Node<'tree>, nodes: &mut Vec<Node<'tree>>) {
    let mut pending = vec![node];
    while let Some(node) = pending.pop() {
        nodes.push(node);
        let mut next = children(node);
        next.reverse();
        pending.extend(next);
    }
}

fn function(node: Node<'_>) -> bool {
    matches!(
        node.kind(),
        "function_item"
            | "function_definition"
            | "function_declaration"
            | "method_declaration"
            | "method_definition"
            | "function_signature"
            | "method_signature"
    ) || (matches!(node.kind(), "declaration" | "field_declaration")
        && declarator(node).kind() == "function_declarator"
        && declarator(node)
            .child_by_field_name("declarator")
            .is_some_and(|n| {
                matches!(
                    n.kind(),
                    "identifier"
                        | "field_identifier"
                        | "qualified_identifier"
                        | "scoped_identifier"
                        | "operator_name"
                        | "destructor_name"
                )
            }))
}

fn name<'a>(node: Node<'_>, source: &'a str) -> Option<&'a str> {
    node.child_by_field_name("name")
        .or_else(|| declarator(node).child_by_field_name("declarator"))
        .map(|n| text(n, source))
}

fn scope(node: Node<'_>) -> Vec<usize> {
    let mut result = Vec::new();
    let mut parent = node.parent();
    while let Some(node) = parent {
        result.push(node.start_byte());
        parent = node.parent();
    }
    result
}

fn signature(node: Node<'_>, source: &str, language: Language) -> Signature {
    signature_cached(node, source, language, &[])
}

fn signature_cached(
    node: Node<'_>,
    source: &str,
    language: Language,
    cached: &[Symbol],
) -> Signature {
    let parameters = node
        .child_by_field_name("parameters")
        .or_else(|| declarator(node).child_by_field_name("parameters"));
    let (start_row, start_col) =
        codesage_parser::position::node_start_utf8(&node, source.as_bytes());
    let (end_row, end_col) = codesage_parser::position::node_end_utf8(&node, source.as_bytes());
    let mut matches = cached.iter().filter(|symbol| {
        symbol.line_start == start_row + 1
            && symbol.col_start == start_col
            && symbol.line_end == end_row + 1
            && symbol.col_end == end_col
            && name(node, source).is_some_and(|name| symbol.name == declaration_name(name))
    });
    let stored = matches
        .next()
        .and_then(|symbol| symbol.signature.as_ref())
        .filter(|_| matches.next().is_none());
    let arity = stored
        .and_then(|signature| signature.arity.clone())
        .or_else(|| parameters.and_then(|params| parameter_arity(params, source, language)));
    let body = node.child_by_field_name("body");
    let declaration = stored
        .map_or_else(
            || &source[node.start_byte()..body.map_or(node.end_byte(), |b| b.start_byte())],
            |signature| signature.declaration.as_str(),
        )
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .trim_end_matches(';')
        .trim_end()
        .to_owned();
    let modifier = children(node)
        .into_iter()
        .find(|n| matches!(n.kind(), "visibility_modifier" | "modifiers"));
    let visibility = match language {
        Language::Rust => Some(modifier.map_or("private", |n| text(n, source)).to_owned()),
        Language::Java | Language::Php => Some(
            modifier
                .and_then(|n| {
                    text(n, source)
                        .split_whitespace()
                        .find(|word| matches!(*word, "public" | "private" | "protected"))
                })
                .unwrap_or("default")
                .to_owned(),
        ),
        Language::Go => name(node, source).map(|name| {
            if name.starts_with(char::is_uppercase) {
                "exported"
            } else {
                "unexported"
            }
            .into()
        }),
        Language::C => Some(
            if children(node)
                .iter()
                .any(|n| n.kind() == "storage_class_specifier" && text(*n, source) == "static")
            {
                "internal"
            } else {
                "external"
            }
            .into(),
        ),
        _ => None,
    };
    Signature {
        declaration,
        arity,
        visibility,
    }
}

fn deduplicate_signatures(signatures: &mut Vec<Signature>) {
    let mut seen = Vec::new();
    signatures.retain(|signature| {
        if seen.contains(signature) {
            false
        } else {
            seen.push(signature.clone());
            true
        }
    });
}

fn check_source_cached(
    source: &str,
    language: Language,
    file: &str,
    symbol: &str,
    line: Option<usize>,
    replacement: &str,
    cached: &[Symbol],
) -> Result<EditCheckReport> {
    let tree = parse_file(source.as_bytes(), language)?;
    if tree.root_node().has_error() {
        return Err(EditCheckRefusal::Incomplete(
            "HEAD source has syntax errors; compatibility is unknown".into(),
        )
        .into());
    }
    let mut nodes = Vec::new();
    walk(tree.root_node(), &mut nodes);
    let matches: Vec<_> = nodes
        .iter()
        .copied()
        .filter(|n| {
            function(*n)
                && name(*n, source) == Some(symbol)
                && line.is_none_or(|line| n.start_position().row + 1 == line)
        })
        .collect();
    let old = match matches.as_slice() {
        [old] => *old,
        [] => {
            return Err(EditCheckRefusal::NotFound(format!(
                "no declaration named '{symbol}'{} at HEAD in {file}",
                line.map_or(String::new(), |line| format!(" starting at line {line}"))
            ))
            .into());
        }
        several => {
            let lines: Vec<usize> = several.iter().map(|n| n.start_position().row + 1).collect();
            let mut line_counts: HashMap<usize, usize> = HashMap::with_capacity(lines.len());
            for &line in &lines {
                *line_counts.entry(line).or_insert(0) += 1;
            }
            let unique_lines: Vec<usize> = lines
                .iter()
                .copied()
                .filter(|line| line_counts.get(line).copied() == Some(1))
                .collect();
            let handles: Vec<String> = unique_lines
                .iter()
                .filter_map(|line| declaration_handle(file, symbol, *line))
                .collect();
            let line_list = lines
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(", ");
            let message = if unique_lines.is_empty() {
                format!(
                    "expected one declaration named '{symbol}' at HEAD; found {} starting at lines {line_list} (declarations share a line and cannot be disambiguated by `line` alone)",
                    lines.len()
                )
            } else if handles.is_empty() {
                format!(
                    "expected one declaration named '{symbol}' at HEAD; found {} starting at lines {line_list} (supply `line` to disambiguate)",
                    lines.len()
                )
            } else {
                format!(
                    "expected one declaration named '{symbol}' at HEAD; found {} starting at lines {line_list} (supply `line` or one of {} to disambiguate)",
                    lines.len(),
                    handles.join(", ")
                )
            };
            return Err(EditCheckRefusal::Ambiguous {
                message,
                lines,
                handles,
            }
            .into());
        }
    };
    let mut proposed = source.to_owned();
    proposed.replace_range(old.byte_range(), replacement);
    if proposed.len() > MAX_SOURCE_BYTES {
        return Err(EditCheckRefusal::OverCap("proposed file exceeds 1 MiB".into()).into());
    }
    let new_tree = parse_file(proposed.as_bytes(), language)?;
    if new_tree.root_node().has_error() {
        return Err(EditCheckRefusal::Param("replacement produces syntax errors".into()).into());
    }
    let mut new_nodes = Vec::new();
    walk(new_tree.root_node(), &mut new_nodes);
    let start = old.start_byte();
    let end = start + replacement.len();
    let candidates: Vec<_> = new_nodes
        .iter()
        .copied()
        .filter(|n| {
            function(*n)
                && n.start_byte() >= start
                && n.end_byte() <= end
                && scope(*n) == scope(old)
        })
        .collect();
    if candidates.len() != 1 {
        return Err(EditCheckRefusal::Param(
            "replacement must contain exactly one complete declaration in the original scope"
                .into(),
        )
        .into());
    }
    let new = candidates[0];
    if name(new, &proposed) != Some(symbol) {
        return Err(EditCheckRefusal::Param(
            "replacement must retain the selected symbol name".into(),
        )
        .into());
    }
    if !(proposed[start..new.start_byte()].trim().is_empty()
        && proposed[new.end_byte()..end].trim().is_empty())
    {
        return Err(EditCheckRefusal::Param(
            "replacement must contain only the complete declaration".into(),
        )
        .into());
    }
    let before = signature_cached(old, source, language, cached);
    let after = signature(new, &proposed, language);
    let mut overloads_before: Vec<_> = nodes
        .iter()
        .copied()
        .filter(|n| function(*n) && name(*n, source) == Some(symbol) && scope(*n) == scope(old))
        .map(|n| signature_cached(n, source, language, cached))
        .collect();
    let mut overloads_after: Vec<_> = new_nodes
        .iter()
        .copied()
        .filter(|n| function(*n) && name(*n, &proposed) == Some(symbol) && scope(*n) == scope(new))
        .map(|n| signature(n, &proposed, language))
        .collect();
    deduplicate_signatures(&mut overloads_before);
    deduplicate_signatures(&mut overloads_after);
    let mut unknown = vec!["This is syntax evidence, not a compilation or safety verdict. Only callers in the selected HEAD file are examined; external, dynamic, indirect, and generated callers remain unknown.".into()];
    if matches!(language, Language::C | Language::Cpp) {
        unknown.push("C/C++ snapshots include same-scope declarations and definitions, deduplicating identical normalized signatures. Different parameter spellings, inherited defaults, multi-declarator statements, templates, and declarations in other files require semantic resolution; this is not a complete compiler overload set.".into());
    }
    if before.arity.is_none() || after.arity.is_none() {
        unknown.push(
            "Accepted argument counts are unknown for this parameter syntax or language.".into(),
        );
    }
    if before.visibility.is_none() || after.visibility.is_none() {
        unknown.push("Visibility semantics are not modelled for this language; inspect the declaration diff.".into());
    }
    let (incompatible_callers, callers_truncated) = rust_callers(
        &nodes,
        source,
        language,
        old,
        file,
        symbol,
        &before,
        &after,
        &mut unknown,
    );
    Ok(EditCheckReport {
        head: String::new(),
        file: file.into(),
        symbol: symbol.into(),
        line: old.start_position().row + 1,
        worktree_matches_head: false,
        arity_changed: before.arity != after.arity,
        visibility_changed: before.visibility != after.visibility,
        overloads_changed: overloads_before != overloads_after,
        before,
        after,
        overloads_before,
        overloads_after,
        incompatible_callers,
        callers_truncated,
        unknown,
        counts_floor: true,
    })
}

fn rust_modules(node: Node<'_>, source: &str) -> Option<Vec<String>> {
    let mut modules = Vec::new();
    let mut parent = node.parent();
    while let Some(node) = parent {
        if matches!(
            node.kind(),
            "impl_item" | "trait_item" | "function_item" | "block"
        ) {
            return None;
        }
        if node.kind() == "mod_item" {
            modules.push(text(node.child_by_field_name("name")?, source).to_owned());
        }
        parent = node.parent();
    }
    modules.reverse();
    Some(modules)
}

#[expect(
    clippy::too_many_arguments,
    reason = "bounded private analysis over one parsed file"
)]
fn rust_callers(
    nodes: &[Node<'_>],
    source: &str,
    language: Language,
    target: Node<'_>,
    file: &str,
    symbol: &str,
    before: &Signature,
    after: &Signature,
    unknown: &mut Vec<String>,
) -> (Vec<IncompatibleCaller>, bool) {
    let mut result = Vec::new();
    if language != Language::Rust {
        unknown.push("Provable caller checks currently cover explicit self::/super:: paths to Rust free functions only; other languages receive declaration/overload diffs.".into());
        return (result, false);
    }
    if nodes.iter().any(|n| {
        matches!(
            n.kind(),
            "attribute_item"
                | "inner_attribute_item"
                | "macro_invocation"
                | "macro_definition"
                | "use_declaration"
        )
    }) {
        unknown.push("Rust attributes, macros, or imports can alter name resolution; caller compatibility is unknown.".into());
        return (result, false);
    }
    let Some(target_modules) = rust_modules(target, source) else {
        unknown.push("Rust methods and nested functions need semantic resolution; caller compatibility is unknown.".into());
        return (result, false);
    };
    'calls: for call in nodes
        .iter()
        .copied()
        .filter(|n| n.kind() == "call_expression")
    {
        if target.byte_range().contains(&call.start_byte()) {
            continue;
        }
        let Some(callee) = call.child_by_field_name("function") else {
            continue;
        };
        let path = text(callee, source);
        let mut enclosing = call.parent();
        while enclosing.is_some_and(|n| n.kind() != "function_item") {
            enclosing = enclosing.and_then(|n| n.parent());
        }
        let Some(caller_modules) = enclosing.and_then(|n| rust_modules(n, source)) else {
            continue;
        };
        let mut resolved = caller_modules.clone();
        let mut parts = path.split("::").peekable();
        match parts.next() {
            Some("self") => {}
            Some("super") => {
                if resolved.pop().is_none() {
                    continue;
                }
            }
            _ => continue,
        }
        while parts.peek() == Some(&"super") {
            parts.next();
            if resolved.pop().is_none() {
                continue 'calls;
            }
        }
        resolved.extend(parts.map(str::to_owned));
        let mut expected = target_modules.clone();
        expected.push(symbol.to_owned());
        if resolved != expected {
            continue;
        }
        let Some(args) = call.child_by_field_name("arguments") else {
            continue;
        };
        let count = children(args)
            .iter()
            .filter(|n| !matches!(n.kind(), "line_comment" | "block_comment"))
            .count();
        let accepts =
            |arity: &Arity| count >= arity.minimum && arity.maximum.is_none_or(|max| count <= max);
        let mut reasons = Vec::new();
        if let (Some(old), Some(new)) = (&before.arity, &after.arity)
            && accepts(old)
            && !accepts(new)
        {
            reasons.push(format!(
                "{count} arguments accepted at HEAD are outside the proposed argument count"
            ));
        }
        if before.visibility.as_deref() == Some("pub")
            && after.visibility.as_deref() == Some("private")
            && !caller_modules.starts_with(&target_modules)
        {
            reasons.push(
                "the caller is outside the newly private function's module and its descendants"
                    .into(),
            );
        }
        if !reasons.is_empty() {
            if result.len() == MAX_CALLERS {
                return (result, true);
            }
            result.push(IncompatibleCaller {
                file: file.into(),
                line: call.start_position().row + 1,
                expression: path.into(),
                reason: reasons.join("; "),
            });
        }
    }
    (result, false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ambiguous_refusal_omits_unparseable_handles_from_payload_and_message() {
        let source = "fn dup() {}\nfn dup(x: i32) {}\n";
        let err = check_source_cached(
            source,
            Language::Rust,
            "src/a\\b.rs",
            "dup",
            None,
            "fn dup(x: i32, y: i32) {}",
            &[],
        )
        .expect_err("duplicate declaration must be refused as ambiguous");
        let refusal = err
            .downcast_ref::<EditCheckRefusal>()
            .expect("expected EditCheckRefusal");
        match refusal {
            EditCheckRefusal::Ambiguous {
                message,
                lines,
                handles,
            } => {
                assert_eq!(lines, &vec![1, 2]);
                assert!(
                    handles.is_empty(),
                    "unsupported path must not emit unparseable handles: {handles:?}"
                );
                assert!(
                    !message.contains("sym:"),
                    "readable message must not list invalid handles: {message}"
                );
                assert!(
                    message.contains("supply `line` to disambiguate"),
                    "{message}"
                );
            }
            other => panic!("expected Ambiguous refusal, got {other:?}"),
        }

        // Declarations sharing a single line cannot be disambiguated by `line` alone, so
        // `handles` must omit non-disambiguating handles even for valid file paths.
        let same_line_err = check_source_cached(
            "fn dup() {} fn dup(x: i32) {}\n",
            Language::Rust,
            "src/ok.rs",
            "dup",
            None,
            "fn dup(x: i32, y: i32) {}",
            &[],
        )
        .expect_err("same-line duplicate declarations must be refused as ambiguous");
        match same_line_err
            .downcast_ref::<EditCheckRefusal>()
            .expect("expected EditCheckRefusal")
        {
            EditCheckRefusal::Ambiguous { lines, handles, .. } => {
                assert_eq!(lines, &vec![1, 1]);
                assert!(
                    handles.is_empty(),
                    "same-line declarations must not emit non-disambiguating handles: {handles:?}"
                );
            }
            other => panic!("expected Ambiguous refusal, got {other:?}"),
        }

        // Mixed same-line (line 1) and unique-line (line 2) declarations emit only the
        // uniquely disambiguating `@2` handle.
        let mixed_line_err = check_source_cached(
            "fn dup() {} fn dup(x: i32) {}\nfn dup(x: i32, y: i32) {}\n",
            Language::Rust,
            "src/ok.rs",
            "dup",
            None,
            "fn dup(x: i32, y: i32, z: i32) {}",
            &[],
        )
        .expect_err("mixed duplicate declarations must be refused as ambiguous");
        match mixed_line_err
            .downcast_ref::<EditCheckRefusal>()
            .expect("expected EditCheckRefusal")
        {
            EditCheckRefusal::Ambiguous { lines, handles, .. } => {
                assert_eq!(lines, &vec![1, 1, 2]);
                assert_eq!(handles, &vec!["sym:src/ok.rs#dup@2".to_string()]);
            }
            other => panic!("expected Ambiguous refusal, got {other:?}"),
        }
    }
}
