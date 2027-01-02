use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;
use std::time::Duration;

use codesage_protocol::DescribeDetail as Detail;
use rmcp::model::{CallToolResult, ContentBlock};
use serde_json::{Map, Value, json};

use super::error::{ErrorCode, McpError};

pub(super) const ROW_TOOLS: &[&str] = &[
    "describe",
    "project_overview",
    "review_rehearsal",
    "edit_check",
    "find_symbol",
    "find_references",
    "find_similar",
    "list_dependencies",
    "search",
    "trace_call_path",
    "from_trace",
    "impact_analysis",
    "bundle",
    "find_coupling",
    "assess_risk",
    "recommend_tests",
    "session",
    "features",
];

const MIN_BUDGET_TOKENS: usize = 256;

const COMPACT_OMISSIONS: &[&str] = &[
    "content",
    "snippet",
    "doc_comment",
    "churn_score",
    "churn_percentile",
    "fix_ratio",
    "total_commits",
    "fix_count",
    "dependent_files",
    "coupled_files",
    "top_coupled",
];

#[derive(Clone, Copy)]
pub(super) struct Options {
    pub detail: Detail,
    pub budget_tokens: Option<usize>,
}

pub(super) fn default_detail(tool: &str) -> Detail {
    match tool {
        "find_references" | "impact_analysis" | "list_dependencies" | "features" | "describe" => {
            Detail::Compact
        }
        _ => Detail::Standard,
    }
}

impl Options {
    pub(super) fn parse(tool: &str, arguments: &Map<String, Value>) -> Result<Self, McpError> {
        let invalid = |message: &str| McpError::new(ErrorCode::Param, format!("{tool}: {message}"));
        let explicit = match arguments.get("detail") {
            None => None,
            Some(value) => Some(
                value
                    .as_str()
                    .and_then(Detail::parse)
                    .ok_or_else(|| invalid("`detail` must be compact, standard, or full"))?,
            ),
        };
        let alias = match tool {
            "assess_risk" => arguments
                .get("verbose")
                .filter(|value| !value.is_null())
                .map(|value| {
                    value
                        .as_bool()
                        .map(|enabled| {
                            if enabled {
                                Detail::Full
                            } else {
                                Detail::Standard
                            }
                        })
                        .ok_or_else(|| invalid("`verbose` must be boolean"))
                })
                .transpose()?,
            "impact_analysis" => arguments
                .get("summary_only")
                .filter(|value| !value.is_null())
                .map(|value| {
                    value
                        .as_bool()
                        .map(|enabled| {
                            if enabled {
                                Detail::Compact
                            } else {
                                Detail::Standard
                            }
                        })
                        .ok_or_else(|| invalid("`summary_only` must be boolean"))
                })
                .transpose()?,
            _ => None,
        };
        if let (Some(explicit), Some(alias)) = (explicit, alias)
            && explicit != alias
        {
            return Err(invalid(
                "`detail` conflicts with its deprecated verbosity alias; pass one spelling or matching values",
            ));
        }
        let budget_tokens = arguments
            .get("budget_tokens")
            .map(|value| {
                value
                    .as_u64()
                    .and_then(|value| usize::try_from(value).ok())
                    .filter(|value| *value >= MIN_BUDGET_TOKENS)
                    .ok_or_else(|| invalid("`budget_tokens` must be an integer of at least 256"))
            })
            .transpose()?;
        Ok(Self {
            detail: explicit.or(alias).unwrap_or_else(|| default_detail(tool)),
            budget_tokens,
        })
    }

    pub(super) fn budget_chars(self, cap: usize) -> usize {
        self.budget_tokens
            .map_or(cap, |tokens| tokens.saturating_mul(4).min(cap))
    }
}

pub(super) fn prepare(tool: &str, arguments: &mut Map<String, Value>) -> Result<(), McpError> {
    if !ROW_TOOLS.contains(&tool) {
        return Ok(());
    }
    let options = Options::parse(tool, arguments)?;
    arguments.remove("budget_tokens");
    if tool != "describe" {
        arguments.remove("detail");
    }
    match tool {
        "assess_risk" => {
            arguments.insert("verbose".into(), json!(options.detail == Detail::Full));
        }
        "impact_analysis" => {
            arguments.insert(
                "summary_only".into(),
                json!(options.detail == Detail::Compact),
            );
        }
        _ => {}
    }
    Ok(())
}

pub(super) fn advertise(tool: &str, schema: &mut Value) {
    if !ROW_TOOLS.contains(&tool) {
        return;
    }
    schema["properties"]["detail"] = json!({
        "type": "string", "enum": ["compact", "standard", "full"],
        "default": default_detail(tool).as_str(),
        "description": "compact: handles and row facts without source content; standard: normal payload; full: available source snippets and risk decomposition. Deprecated verbose/summary_only aliases must agree when supplied with detail."
    });
    schema["properties"]["budget_tokens"] = json!({
        "type": "integer", "minimum": MIN_BUDGET_TOKENS,
        "description": "Requested response budget (4 serialized UTF-8 bytes per approximate token), capped by the server's tool budget. When rows and source alone cannot be trimmed enough, follow-ups, candidates, and retry arguments go before hits. At least one result is preserved; cost.budget_exceeded discloses an irreducible response."
    });
    for alias in ["verbose", "summary_only"] {
        if let Some(property) = schema["properties"].get_mut(alias) {
            property["deprecated"] = json!(true);
            property["description"] = json!(if alias == "verbose" {
                "Deprecated: true aliases detail=full, false aliases detail=standard. Conflicting explicit detail is E_PARAM."
            } else {
                "Deprecated: true aliases detail=compact, false aliases detail=standard. Conflicting explicit detail is E_PARAM."
            });
        }
    }
}

pub(super) fn project(value: &mut Value, detail: Detail) {
    if detail == Detail::Full {
        return;
    }
    match value {
        Value::Object(map) => {
            // Navigation, uncertainty, counts, and executable remedies remain evidence.
            map.remove("raw_imports");
            if detail == Detail::Compact {
                for key in COMPACT_OMISSIONS {
                    map.remove(*key);
                }
            }
            for (key, child) in map {
                if !matches!(
                    key.as_str(),
                    "arguments" | "recover" | "next" | "expand" | "target"
                ) {
                    project(child, detail);
                }
            }
        }
        Value::Array(items) => items.iter_mut().for_each(|item| project(item, detail)),
        _ => {}
    }
}

pub(super) fn project_search(value: &mut Value, detail: Detail) {
    if detail != Detail::Standard || value["confidence"] != "high" {
        return;
    }
    let Some(cliff) = value["cliff_at"]
        .as_u64()
        .and_then(|cliff| usize::try_from(cliff).ok())
        .filter(|cliff| *cliff > 0)
    else {
        return;
    };
    if let Some(rows) = value["results"].as_array_mut() {
        for row in rows.iter_mut().skip(cliff) {
            if let Some(row) = row.as_object_mut() {
                row.remove("content");
            }
        }
    }
}

pub(super) fn adapt_output_schema(value: &mut Value) {
    match value {
        Value::Object(map) => {
            if let Some(Value::Array(required)) = map.get_mut("required") {
                required.retain(|key| {
                    key.as_str()
                        .is_none_or(|key| !COMPACT_OMISSIONS.contains(&key))
                });
            }
            if let Some(Value::Object(properties)) = map.get_mut("properties")
                && ["file_path", "from_file", "path", "file"]
                    .iter()
                    .any(|key| properties.contains_key(*key))
            {
                properties.insert("snippet".into(), json!({"type": "string"}));
                properties.insert("snippet_source".into(), json!({"const": "working_tree"}));
            }
            for child in map.values_mut() {
                adapt_output_schema(child);
            }
        }
        Value::Array(items) => items.iter_mut().for_each(adapt_output_schema),
        _ => {}
    }
}

fn read_source(root: &Path, path: &str) -> Option<String> {
    use std::io::Read;
    let file = super::render::confined_project_path(root, path)?;
    if !std::fs::metadata(&file).ok()?.is_file() {
        return None;
    }
    let mut bytes = Vec::new();
    std::fs::File::open(file)
        .ok()?
        .take(1_048_577)
        .read_to_end(&mut bytes)
        .ok()?;
    (bytes.len() <= 1_048_576)
        .then(|| String::from_utf8(bytes).ok())
        .flatten()
}

fn source_snippet(source: &str, line: usize) -> String {
    source
        .lines()
        .skip(line - 1)
        .take(3)
        .collect::<Vec<_>>()
        .join("\n")
}

pub(super) fn add_snippets(value: &mut Value, root: &Path) {
    fn visit(value: &mut Value, root: &Path, files: &mut HashMap<String, Option<String>>) {
        match value {
            Value::Object(map) => {
                let path = ["file_path", "from_file", "path", "file"]
                    .iter()
                    .find_map(|key| map.get(*key).and_then(Value::as_str))
                    .map(str::to_owned);
                let line = ["line_start", "line"]
                    .iter()
                    .find_map(|key| map.get(*key).and_then(Value::as_u64))
                    .and_then(|line| usize::try_from(line).ok())
                    .filter(|line| *line > 0);
                if !map.contains_key("content")
                    && !map.contains_key("snippet")
                    && let (Some(path), Some(line)) = (path, line)
                    && (files.contains_key(&path) || files.len() < 20)
                {
                    let source = files
                        .entry(path.clone())
                        .or_insert_with(|| read_source(root, &path));
                    if let Some(source) = source {
                        let snippet = source_snippet(source, line);
                        if !snippet.is_empty() {
                            map.insert("snippet".into(), json!(snippet));
                            map.insert("snippet_source".into(), json!("working_tree"));
                        }
                    }
                }
                for (key, child) in map {
                    if !matches!(
                        key.as_str(),
                        "arguments" | "recover" | "next" | "expand" | "target"
                    ) {
                        visit(child, root, files);
                    }
                }
            }
            Value::Array(rows) => rows.iter_mut().for_each(|row| visit(row, root, files)),
            _ => {}
        }
    }
    visit(value, root, &mut HashMap::new());
}

fn add_reference_snippets(value: &mut Value, root: &Path, budget: usize) -> BTreeSet<String> {
    let mut files = HashMap::new();
    let mut snippets = HashMap::new();
    let mut shortened = BTreeSet::new();
    let Some(rows) = value.get_mut("results").and_then(Value::as_array_mut) else {
        return shortened;
    };
    for (index, row) in rows.iter_mut().enumerate() {
        let Some(path) = row.get("from_file").and_then(Value::as_str) else {
            continue;
        };
        let Some(line) = row
            .get("line")
            .and_then(Value::as_u64)
            .and_then(|line| usize::try_from(line).ok())
            .filter(|line| *line > 0)
        else {
            continue;
        };
        if files.len() >= 20 && !files.contains_key(path) {
            continue;
        }
        let Some(source) = files
            .entry(path.to_owned())
            .or_insert_with(|| read_source(root, path))
        else {
            continue;
        };
        let (snippet, reduced) = snippets.entry((path.to_owned(), line)).or_insert_with(|| {
            let mut snippet = source_snippet(source, line);
            let mut reduced = false;
            // A snippet larger than the entire budget must shrink before it can fit.
            while snippet.len() > 256 && encoded_source_bytes(&snippet) > budget {
                snippet = halve_source(&snippet);
                reduced = true;
            }
            (snippet, reduced)
        });
        if !snippet.is_empty() {
            row["snippet"] = json!(snippet);
            row["snippet_source"] = json!("working_tree");
            if *reduced {
                shortened.insert(format!("/results/{index}/snippet"));
            }
        }
    }
    shortened
}

#[cfg(test)]
pub(super) fn finish(
    result: CallToolResult,
    tool: &str,
    arguments: &Map<String, Value>,
    elapsed: Duration,
    cap: usize,
    envelope_enabled: bool,
) -> CallToolResult {
    finish_response(
        result,
        tool,
        arguments,
        elapsed,
        cap,
        envelope_enabled,
        FinishContext::default(),
    )
}

#[derive(Default)]
pub(super) struct FinishContext<'a> {
    pub notes: &'a [String],
    pub project: Option<&'a Path>,
}

/// How much an answer says besides its hits. The later levels are for answers
/// that would otherwise exceed the budget: notes go before hits do.
#[derive(Clone, Copy, PartialEq)]
enum Notes {
    Full,
    /// No follow-ups, retry arguments, prose, or names of omitted rows, and one
    /// candidate of an ambiguous target. The counts of what was left out stay.
    Brief,
    /// Also no candidate next to a hit, one reason per row, one count per row
    /// for the arrays inside it, and no source text.
    Bare,
}

pub(super) fn finish_response(
    mut result: CallToolResult,
    tool: &str,
    arguments: &Map<String, Value>,
    elapsed: Duration,
    cap: usize,
    envelope_enabled: bool,
    context: FinishContext<'_>,
) -> CallToolResult {
    let FinishContext { notes, project } = context;
    let rendering = std::time::Instant::now();
    let options = Options::parse(tool, arguments).unwrap_or(Options {
        detail: default_detail(tool),
        budget_tokens: None,
    });
    if result.is_error == Some(true) {
        for content in &mut result.content {
            if let Some(text) = content.as_text()
                && let Ok(mut value) = serde_json::from_str::<Value>(&text.text)
                && value.pointer("/error/code").is_some()
            {
                stamp_cost(&mut value, options, elapsed, None, notes);
                *content = ContentBlock::text(value.to_string());
            }
        }
        return result;
    }
    let Some(value) = result.structured_content.as_mut() else {
        return result;
    };
    if !ROW_TOOLS.contains(&tool) {
        stamp_cost(value, options, elapsed, None, notes);
        super::render::rerender_json_text(&mut result);
        return result;
    }
    let cap = options.budget_chars(cap);
    let budget = if tool == "find_references" && options.detail == Detail::Compact {
        cap.min(1_848)
    } else {
        cap
    };
    let mut retry_arguments = arguments.clone();
    retry_arguments.remove("verbose");
    retry_arguments.remove("summary_only");
    retry_arguments.insert(
        "detail".into(),
        json!(if options.detail == Detail::Compact {
            "standard"
        } else {
            options.detail.as_str()
        }),
    );
    retry_arguments.insert(
        "budget_tokens".into(),
        json!(cap.max(super::render::MCP_BUDGET_CHARS) / 4),
    );
    let retry = (serde_json::to_vec(&retry_arguments).map_or(usize::MAX, |value| value.len())
        <= 1024)
        .then(|| json!({"tool":tool,"arguments":retry_arguments}));
    // Reference snippets only enter the final payload, after the initial envelope.
    let shortened = if tool == "find_references"
        && options.detail == Detail::Full
        && let Some(root) = project
    {
        add_reference_snippets(value, root, budget)
    } else {
        BTreeSet::new()
    };
    stamp_cost(value, options, elapsed, Some(budget), notes);
    // The final stamp can add digits to `ms`, so an answer just under the budget counts too.
    let untrimmed =
        (value.to_string().len() + 16 > budget).then(|| (value.clone(), shortened.clone()));
    trim_to_budget(
        value,
        budget,
        retry.as_ref(),
        envelope_enabled,
        tool,
        shortened,
    );
    // Even the note about omitted names costs bytes: names never cost a fitting answer its budget.
    let mut names_cut_silently = false;
    if tool == "search"
        && value.to_string().len() > budget
        && let Some((untrimmed, shortened)) = &untrimmed
        && untrimmed.get("more_files").is_some()
    {
        let mut plain = untrimmed.clone();
        if let Some(map) = plain.as_object_mut() {
            map.remove("more_files");
        }
        stamp_cost(&mut plain, options, elapsed, Some(budget), notes);
        trim_to_budget(
            &mut plain,
            budget,
            retry.as_ref(),
            envelope_enabled,
            tool,
            shortened.clone(),
        );
        names_cut_silently = true;
        let omitted = untrimmed["more_files"].as_array().map_or(0, Vec::len);
        let mut counted = plain.clone();
        if count_omitted_names(&mut counted, omitted, envelope_enabled) {
            stamp_cost(&mut counted, options, elapsed, Some(budget), notes);
            if counted.to_string().len() + 16 <= budget {
                plain = counted;
                names_cut_silently = false;
            }
        }
        *value = plain;
    }
    let elapsed = elapsed + rendering.elapsed();
    stamp_cost(value, options, elapsed, Some(budget), notes);
    if (names_cut_silently || value.to_string().len() > budget)
        && let Some((untrimmed, shortened)) = untrimmed
    {
        for level in [Notes::Brief, Notes::Bare] {
            let mut shorter = untrimmed.clone();
            trim_with_notes(
                &mut shorter,
                budget,
                None,
                envelope_enabled,
                tool,
                shortened.clone(),
                level,
            );
            stamp_cost(&mut shorter, options, elapsed, Some(budget), notes);
            let fits = shorter.to_string().len() <= budget;
            // Nothing fits: a caller who asked for a budget gets the shortest answer.
            let shortest = level == Notes::Bare
                && options.budget_tokens.is_some()
                && value.to_string().len() > budget;
            if fits || shortest {
                *value = shorter;
                names_cut_silently = false;
                break;
            }
        }
    }
    if names_cut_silently {
        // No room for a count: the bare fact still fits unless the hits fill the budget.
        let mut marked = value.clone();
        mark_truncated(&mut marked, envelope_enabled);
        stamp_cost(&mut marked, options, elapsed, Some(budget), notes);
        if marked.to_string().len() <= budget {
            *value = marked;
        }
    }
    super::render::rerender_json_text(&mut result);
    result
}

/// Add the dropped `more_files` to the counts of an answer that already lists
/// what was trimmed. Returns false when there is no such list.
fn count_omitted_names(value: &mut Value, omitted: usize, envelope_enabled: bool) -> bool {
    let trimmed = if envelope_enabled {
        "/completeness/recover/trimmed"
    } else {
        "/_meta/trimmed"
    };
    let Some(fields) = value.pointer_mut(trimmed).and_then(Value::as_array_mut) else {
        return false;
    };
    fields.push(json!({"field": "/more_files", "returned": 0, "omitted": omitted}));
    true
}

fn mark_truncated(value: &mut Value, envelope_enabled: bool) {
    if !envelope_enabled {
        value["_meta"]["truncated"] = json!(true);
        return;
    }
    if value["completeness"]["kind"] == "truncated" {
        return;
    }
    value["completeness"]["kind"] = json!("truncated");
    if let Some(Value::Array(kinds)) = value["completeness"].get_mut("kinds") {
        kinds.insert(0, json!("truncated"));
    }
}

fn stamp_cost(
    value: &mut Value,
    options: Options,
    elapsed: Duration,
    cap: Option<usize>,
    notes: &[String],
) {
    if let Some(cost) = value.get_mut("cost").and_then(Value::as_object_mut) {
        cost.remove("budget_exceeded");
    }
    if !notes.is_empty() {
        value["cost"]["notes"] = json!(notes);
    }
    value["cost"]["ms"] = json!(elapsed.as_millis() as u64);
    value["cost"]["detail"] = json!(options.detail.as_str());
    if let Some(cap) = cap {
        value["cost"]["budget_tokens"] = json!(cap / 4);
    }
    for _ in 0..4 {
        let bytes = value.to_string().len();
        value["cost"]["bytes"] = json!(bytes);
        if let Some(cap) = cap
            && bytes > cap
        {
            value["cost"]["budget_exceeded"] = json!(true);
        }
        if value.to_string().len() == bytes {
            break;
        }
    }
}

fn prioritize_reference_rows(rows: &mut Vec<Value>, shortened: &mut BTreeSet<String>) {
    if shortened.is_empty() {
        rows.sort_by_key(super::render::reference_is_test);
        return;
    }

    // Shortened snippet pointers must follow their rows to their ranked indices.
    let mut ranked: Vec<_> = rows.drain(..).enumerate().collect();
    ranked.sort_by_key(|(_, row)| super::render::reference_is_test(row));
    let mut positions = vec![0; ranked.len()];
    for (new, (old, row)) in ranked.into_iter().enumerate() {
        positions[old] = new;
        rows.push(row);
    }
    *shortened = std::mem::take(shortened)
        .into_iter()
        .map(|path| {
            if let Some((index, field)) = path
                .strip_prefix("/results/")
                .and_then(|path| path.split_once('/'))
                && let Ok(index) = index.parse::<usize>()
                && let Some(position) = positions.get(index)
            {
                format!("/results/{position}/{field}")
            } else {
                path
            }
        })
        .collect();
}

fn halve_source(text: &str) -> String {
    let end = text.floor_char_boundary(text.len() / 2);
    format!("{}\n…[truncated by MCP budget]", &text[..end])
}

fn encoded_source_bytes(text: &str) -> usize {
    serde_json::to_vec(text)
        .expect("source text serializes")
        .len()
}

fn shorten_sources(
    value: &mut Value,
    mut path: String,
    shortened: &mut BTreeSet<String>,
    mut excess: Option<usize>,
) {
    loop {
        let source = value.pointer_mut(&path).expect("selected source");
        let text = source.as_str().expect("selected source text");
        let replacement = halve_source(text);
        if let Some(remaining) = &mut excess {
            let saved = encoded_source_bytes(text) - encoded_source_bytes(&replacement);
            *remaining = remaining.saturating_sub(saved);
        }
        *source = Value::String(replacement);
        shortened.insert(path);
        if excess.is_none_or(|remaining| remaining == 0) {
            break;
        }
        let Some(next) = largest_source(value, "", 256) else {
            break;
        };
        path = next;
    }
}

/// Cut the parts of an answer that are not hits. Returns how many entries each
/// array lost.
fn shed_notes(
    value: &mut Value,
    notes: Notes,
    shortened: &mut BTreeSet<String>,
) -> BTreeMap<String, usize> {
    let has_hit = value["results"]
        .as_array()
        .is_some_and(|rows| !rows.is_empty());
    // Without a hit the candidates are the answer.
    let candidates = usize::from(notes != Notes::Bare || !has_hit);
    let mut removed = BTreeMap::new();
    for (path, kept) in [
        ("/next", 0),
        ("/notes", 0),
        ("/target/resolved", candidates),
    ] {
        if let Some(rows) = value.pointer_mut(path).and_then(Value::as_array_mut)
            && rows.len() > kept
        {
            removed.insert(path.to_owned(), rows.len() - kept);
            rows.truncate(kept);
        }
    }
    if let Some(Value::String(note)) = value.get_mut("note")
        && note.len() > 128
    {
        let end = note.floor_char_boundary(64);
        *note = format!("{}\n…[truncated by MCP budget]", &note[..end]);
        shortened.insert("/note".into());
    }
    removed
}

fn trim_to_budget(
    value: &mut Value,
    budget: usize,
    retry: Option<&Value>,
    envelope_enabled: bool,
    tool: &str,
    shortened: BTreeSet<String>,
) {
    trim_with_notes(
        value,
        budget,
        retry,
        envelope_enabled,
        tool,
        shortened,
        Notes::Full,
    );
}

fn trim_with_notes(
    value: &mut Value,
    budget: usize,
    retry: Option<&Value>,
    envelope_enabled: bool,
    tool: &str,
    mut shortened: BTreeSet<String>,
    notes: Notes,
) {
    let brief = notes != Notes::Full;
    let mut removed = if brief {
        shed_notes(value, notes, &mut shortened)
    } else {
        BTreeMap::new()
    };
    let mut omitted_handles = BTreeMap::<String, Vec<Value>>::new();
    let mut needs_disclosure = !shortened.is_empty() || !removed.is_empty();
    let prior = value.get("completeness").cloned();
    let mut legacy_meta = value
        .get("_meta")
        .cloned()
        .or_else(|| (!envelope_enabled).then(|| json!({"truncated":true})));
    if brief && let Some(Value::Object(meta)) = &mut legacy_meta {
        meta.remove("hint");
        if let Some(Value::Array(files)) = meta.remove("dropped_files") {
            meta.entry("dropped_count").or_insert(json!(files.len()));
        }
    }
    let mut legacy_counts = legacy_meta
        .as_ref()
        .map(legacy_array_counts)
        .unwrap_or_default();
    loop {
        let excess = value.to_string().len().saturating_sub(budget);
        if excess == 0 {
            if !needs_disclosure {
                break;
            }
        } else if let Some(path) = largest_source(value, "", 256) {
            // References can share long snippets. Account for each changed JSON string
            // while batching reductions, then check the refreshed disclosure and payload.
            let batch_excess = (tool == "find_references").then_some(excess);
            shorten_sources(value, path, &mut shortened, batch_excess);
        } else if tool == "search"
            && has_nonempty_more_files(value)
            && let Some(path) = drop_last_search_content(value)
        {
            shortened.insert(path);
        } else if tool == "search" && has_nonempty_more_files(value) {
            let path = "/more_files".to_string();
            if !envelope_enabled
                && !legacy_counts
                    .iter()
                    .any(|(_, existing, _)| *existing == path)
            {
                let original = value["more_files"].as_array().map_or(0, Vec::len);
                legacy_counts.push(("more_files".into(), path.clone(), original));
            }
            let rows = value["more_files"]
                .as_array_mut()
                .expect("selected nonempty more_files");
            rows.pop();
            if rows.is_empty()
                && let Some(map) = value.as_object_mut()
            {
                map.remove("more_files");
            }
            *removed.entry(path).or_default() += 1;
        } else if let Some(path) = largest_rows(value, "", notes == Notes::Bare) {
            let rows = value
                .pointer_mut(&path)
                .and_then(Value::as_array_mut)
                .expect("selected array");
            let reference_rows = tool == "find_references" && path == "/results";
            if reference_rows && !removed.contains_key(&path) {
                prioritize_reference_rows(rows, &mut shortened);
            }
            if !envelope_enabled
                && !legacy_counts
                    .iter()
                    .any(|(_, existing, _)| *existing == path)
            {
                let label = path
                    .trim_start_matches('/')
                    .split('/')
                    .map(|part| part.replace("~1", "/").replace("~0", "~"))
                    .collect::<Vec<_>>()
                    .join(".");
                if path == "/results"
                    && legacy_meta
                        .as_ref()
                        .and_then(|meta| meta.get("field"))
                        .is_none()
                    && legacy_counts
                        .first()
                        .is_some_and(|(_, existing, _)| existing == "/more_files")
                {
                    legacy_counts.insert(0, (label, path.clone(), rows.len()));
                } else {
                    legacy_counts.push((label, path.clone(), rows.len()));
                }
            }
            let dropped = rows.pop().expect("selected nonempty array");
            if path == "/results" && !shortened.is_empty() {
                let dropped_prefix = format!("/results/{}/", rows.len());
                shortened.retain(|path| !path.starts_with(&dropped_prefix));
            }
            if protected_rows(&path) && !brief {
                let identity = ["handle", "file_path", "file", "path", "directory", "name"]
                    .iter()
                    .find_map(|key| dropped.get(*key).and_then(Value::as_str))
                    .or_else(|| dropped.as_str())
                    .map(|value| json!(value));
                if let Some(identity) = identity {
                    omitted_handles
                        .entry(path.clone())
                        .or_default()
                        .push(identity);
                }
            }
            *removed.entry(path).or_default() += 1;
        } else if notes == Notes::Bare
            && let Some(path) = largest_source(value, "", 0)
        {
            if let Some((row, field)) = path.rsplit_once('/')
                && let Some(Value::Object(row)) = value.pointer_mut(row)
            {
                row.remove(field);
            }
            shortened.insert(path);
        } else if !needs_disclosure {
            break;
        }
        needs_disclosure = false;
        if let Some(meta) = &legacy_meta {
            let mut meta = meta.clone();
            for (index, (label, path, total)) in legacy_counts.iter().enumerate() {
                let returned = value
                    .pointer(path)
                    .and_then(Value::as_array)
                    .map_or(0, Vec::len);
                if index == 0 {
                    meta["returned"] = json!(returned);
                    if !envelope_enabled {
                        meta["field"] = json!(label);
                        meta["total_results"] = json!(total);
                    }
                } else {
                    if meta.get("also_truncated_fields").is_none() {
                        meta["also_truncated_fields"] = json!([]);
                    }
                    let fields = meta["also_truncated_fields"]
                        .as_array_mut()
                        .expect("truncated fields array");
                    if fields.len() < index {
                        fields.resize(index, Value::Null);
                    }
                    meta["also_truncated_fields"][index - 1] =
                        json!(format!("{label} ({returned}/{total})"));
                }
            }
            meta["approx_tokens_budget"] = json!(budget / 4);
            let new_dropped: usize = removed
                .iter()
                .filter(|(path, _)| protected_rows(path))
                .map(|(_, count)| count)
                .sum();
            let named: Vec<_> = omitted_handles.values().flatten().cloned().collect();
            if new_dropped > 0 {
                let original = meta
                    .get("dropped_files")
                    .and_then(Value::as_array)
                    .cloned()
                    .unwrap_or_default();
                if meta.get("dropped_count").is_some() || named.len() < new_dropped {
                    let previous = meta
                        .get("dropped_count")
                        .and_then(Value::as_u64)
                        .unwrap_or(original.len() as u64);
                    meta["dropped_count"] = json!(previous + new_dropped as u64);
                }
                if !brief {
                    meta["dropped_files"] =
                        json!(original.into_iter().chain(named).collect::<Vec<_>>());
                }
            }
            value["_meta"] = meta;
        }
        if brief {
            // What was cut inside a row that was dropped later went with the row.
            let in_answer = |path: &str| {
                path.rsplit_once('/')
                    .is_some_and(|(row, _)| value.pointer(row).is_some())
            };
            removed.retain(|path, _| in_answer(path));
            shortened.retain(|path| in_answer(path));
        }
        let mut fields: Vec<_> = removed
            .iter()
            .map(|(path, omitted)| {
                let returned = value
                    .pointer(path)
                    .and_then(Value::as_array)
                    .map_or(0, Vec::len);
                let omitted = legacy_counts
                    .iter()
                    .find(|(_, original_path, _)| original_path == path)
                    .map_or(*omitted, |(_, _, total)| total.saturating_sub(returned));
                let mut field = json!({"field": path, "returned": returned, "omitted": omitted});
                if let Some(handles) = omitted_handles.get(path) {
                    field["omitted_handles"] = json!(handles);
                }
                field
            })
            .collect();
        if notes == Notes::Bare {
            fields = counts_by_row(fields);
        }
        if !envelope_enabled {
            value["_meta"]["truncated"] = json!(true);
            value["_meta"]["trimmed"] = json!(fields);
            if !shortened.is_empty() {
                value["_meta"]["shortened"] = json!(shortened);
            }
            if let Some(retry) = retry {
                value["_meta"]["recover"] = retry.clone();
            }
            continue;
        }
        value["completeness"] =
            json!({"kind": "truncated", "recover": {"detail": "standard", "trimmed": fields}});
        if !shortened.is_empty() {
            value["completeness"]["recover"]["shortened"] = json!(shortened);
        }
        if let Some(retry) = retry {
            value["completeness"]["recover"]["tool"] = retry["tool"].clone();
            value["completeness"]["recover"]["arguments"] = retry["arguments"].clone();
        }
        if let Some(prior) = &prior {
            if !brief {
                value["completeness"]["prior"] = prior.clone();
            }
            if !brief
                && prior.pointer("/recover/returned").is_some()
                && let Some(returned) = value.pointer("/_meta/returned").cloned()
            {
                if let (Some(offset), Some(previous), Some(current)) = (
                    prior
                        .pointer("/recover/arguments/offset")
                        .and_then(Value::as_u64),
                    prior.pointer("/recover/returned").and_then(Value::as_u64),
                    returned.as_u64(),
                ) {
                    value["completeness"]["prior"]["recover"]["arguments"]["offset"] =
                        json!(offset.saturating_sub(previous).saturating_add(current));
                }
                value["completeness"]["prior"]["recover"]["returned"] = returned;
            }
            let mut kinds = vec![json!("truncated")];
            if let Some(kind) = prior.get("kind").filter(|kind| *kind != "truncated") {
                kinds.push(kind.clone());
            }
            if let Some(prior_kinds) = prior.get("kinds").and_then(Value::as_array) {
                for kind in prior_kinds {
                    if !kinds.contains(kind) {
                        kinds.push(kind.clone());
                    }
                }
            }
            value["completeness"]["kinds"] = json!(kinds);
        }
    }
}

/// Add up the counts of arrays below one row or section, such as
/// `/results/0/symbols` and `/results/0/tags`, under that row's pointer.
fn counts_by_row(fields: Vec<Value>) -> Vec<Value> {
    let mut merged = BTreeMap::<String, [u64; 2]>::new();
    for field in &fields {
        let path = field["field"].as_str().unwrap_or_default();
        let row = path
            .match_indices('/')
            .nth(2)
            .map_or(path, |(end, _)| &path[..end]);
        let counts = merged.entry(row.to_owned()).or_default();
        counts[0] += field["returned"].as_u64().unwrap_or(0);
        counts[1] += field["omitted"].as_u64().unwrap_or(0);
    }
    merged
        .into_iter()
        .map(|(path, [returned, omitted])| {
            json!({"field": path, "returned": returned, "omitted": omitted})
        })
        .collect()
}

fn protected_rows(path: &str) -> bool {
    path.ends_with("/files") || path.ends_with("/clustered_directories")
}

fn has_nonempty_more_files(value: &Value) -> bool {
    value
        .get("more_files")
        .and_then(Value::as_array)
        .is_some_and(|rows| !rows.is_empty())
}

/// Remove `content` from the lowest-ranked `search` row that still carries
/// source text so `more_files` survives ahead of source text under a tight budget.
fn drop_last_search_content(value: &mut Value) -> Option<String> {
    let rows = value.get_mut("results")?.as_array_mut()?;
    for (index, row) in rows.iter_mut().enumerate().rev() {
        if let Some(map) = row.as_object_mut()
            && map.remove("content").is_some()
        {
            return Some(format!("/results/{index}/content"));
        }
    }
    None
}

fn legacy_array_counts(meta: &Value) -> Vec<(String, String, usize)> {
    fn pointer(field: &str) -> String {
        field
            .split(['.', '[', ']'])
            .filter(|part| !part.is_empty())
            .map(|part| format!("/{}", part.replace('~', "~0").replace('/', "~1")))
            .collect()
    }
    let mut fields = Vec::new();
    if let Some(total) = meta.get("total_results").and_then(Value::as_u64) {
        let field = meta
            .get("field")
            .and_then(Value::as_str)
            .unwrap_or("results");
        fields.push((field.to_owned(), pointer(field), total as usize));
    }
    if let Some(additional) = meta.get("also_truncated_fields").and_then(Value::as_array) {
        for label in additional.iter().filter_map(Value::as_str) {
            if let Some((field, counts)) = label.rsplit_once(" (")
                && let Some((_, total)) = counts.trim_end_matches(')').split_once('/')
                && let Ok(total) = total.parse()
            {
                fields.push((field.to_owned(), pointer(field), total));
            }
        }
    }
    fields
}

/// The longest source text of more than `over` bytes.
fn largest_source(value: &Value, path: &str, over: usize) -> Option<String> {
    fn candidates(value: &Value, path: &str, over: usize, best: &mut Option<(usize, String)>) {
        match value {
            Value::Object(map) => {
                for (key, child) in map {
                    if matches!(
                        key.as_str(),
                        "next"
                            | "target"
                            | "_meta"
                            | "index"
                            | "cost"
                            | "completeness"
                            | "recover"
                            | "expand"
                            | "arguments"
                            | "evidence"
                    ) {
                        continue;
                    }
                    let pointer = format!("{path}/{}", key.replace('~', "~0").replace('/', "~1"));
                    if matches!(key.as_str(), "content" | "snippet")
                        && let Some(text) = child.as_str().filter(|text| text.len() > over)
                        && best.as_ref().is_none_or(|(size, _)| *size < text.len())
                    {
                        *best = Some((text.len(), pointer));
                    } else {
                        candidates(child, &pointer, over, best);
                    }
                }
            }
            Value::Array(rows) => {
                for (i, row) in rows.iter().enumerate() {
                    candidates(row, &format!("{path}/{i}"), over, best);
                }
            }
            _ => {}
        }
    }
    let mut best = None;
    candidates(value, path, over, &mut best);
    best.map(|(_, path)| path)
}

/// The largest array that can lose a row. `row_notes` adds the explanations
/// inside a row, which otherwise count as evidence.
fn largest_rows(value: &Value, path: &str, row_notes: bool) -> Option<String> {
    fn candidates(value: &Value, path: &str, row_notes: bool, best: &mut Option<(usize, String)>) {
        match value {
            Value::Object(map) => {
                for (key, child) in map {
                    if matches!(
                        key.as_str(),
                        "next"
                            | "target"
                            | "_meta"
                            | "index"
                            | "cost"
                            | "completeness"
                            | "recover"
                            | "expand"
                            | "arguments"
                            | "warnings"
                            | "limitations"
                            | "kinds"
                            | "cycle_files"
                            | "more_files"
                            | "trace"
                            | "stages"
                    ) || (!row_notes && matches!(key.as_str(), "evidence" | "notes" | "reasons"))
                    {
                        continue;
                    }
                    let escaped = key.replace('~', "~0").replace('/', "~1");
                    candidates(child, &format!("{path}/{escaped}"), row_notes, best);
                }
            }
            Value::Array(rows)
                if rows.len() > 1
                    && (rows.iter().all(Value::is_object)
                        || rows.iter().all(Value::is_string)
                        || rows.iter().all(Value::is_array)) =>
            {
                let bytes = value.to_string().len();
                if best.as_ref().is_none_or(|(size, _)| *size < bytes) {
                    *best = Some((bytes, path.into()));
                }
            }
            Value::Array(rows) => {
                for (i, row) in rows.iter().enumerate() {
                    candidates(row, &format!("{path}/{i}"), row_notes, best);
                }
            }
            _ => {}
        }
    }
    let mut best = None;
    candidates(value, path, row_notes, &mut best);
    best.map(|(_, path)| path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn search_standard_omits_only_source_below_a_high_confidence_cliff() {
        let original = json!({
            "confidence": "high", "cliff_at": 2, "margin_pct": 60,
            "results": (0..5).map(|i| json!({
                "handle": format!("chunk:src/{i}.rs#1-3"),
                "file_path": format!("src/{i}.rs"),
                "language": "rust", "start_line": 1, "end_line": 3,
                "symbols": [{"name": format!("function_{i}")}],
                "score": 1.0 - i as f64 / 10.0,
                "content": format!("fn function_{i}() {{}}"),
                "trace": [{"stage": "final", "after": 1.0 - i as f64 / 10.0}]
            })).collect::<Vec<_>>()
        });
        let mut standard = original.clone();
        project_search(&mut standard, Detail::Standard);
        for i in 0..5 {
            let mut expected = original["results"][i].clone();
            if i >= 2 {
                expected.as_object_mut().unwrap().remove("content");
            }
            assert_eq!(standard["results"][i], expected);
        }
        assert_eq!(standard["results"].as_array().unwrap().len(), 5);
        for key in ["confidence", "cliff_at", "margin_pct"] {
            assert_eq!(standard[key], original[key]);
        }
        let mut full = original.clone();
        project_search(&mut full, Detail::Full);
        assert_eq!(full, original);

        let mut compact = original.clone();
        project_search(&mut compact, Detail::Compact);
        project(&mut compact, Detail::Compact);
        assert!(
            compact["results"]
                .as_array()
                .unwrap()
                .iter()
                .all(|row| row.get("content").is_none())
        );
    }

    #[test]
    fn search_more_files_survives_every_detail_level() {
        let more_files = json!(["src/f10.rs", "src/f11.rs", "src/f12.rs"]);
        let original = json!({
            "confidence": "high",
            "cliff_at": 2,
            "margin_pct": 60,
            "more_files": more_files,
            "results": (0..10).map(|i| json!({
                "handle": format!("chunk:src/f{i}.rs:1-3"),
                "file_path": format!("src/f{i}.rs"),
                "language": "rust",
                "start_line": 1,
                "end_line": 3,
                "score": 1.0 - i as f64 / 20.0,
                "content": format!("fn item_{i}() {{}}")
            })).collect::<Vec<_>>()
        });
        for detail in [Detail::Compact, Detail::Standard, Detail::Full] {
            let mut projected = original.clone();
            project_search(&mut projected, detail);
            project(&mut projected, detail);
            assert_eq!(
                projected["more_files"],
                more_files,
                "more_files dropped at detail={}",
                detail.as_str()
            );
        }
    }

    #[test]
    fn omitted_more_files_never_push_a_fitting_answer_over_budget() {
        for envelope in [true, false] {
            let mut fitting = 0;
            for pad in 0..900 {
                let answer = |more_files: Option<Value>| {
                    let mut value = json!({
                        "results": [{
                            "handle": format!("chunk:src/{}.rs:1-5", "f".repeat(pad)),
                            "file_path": "src/f.rs",
                            "language": "rust",
                            "start_line": 1,
                            "end_line": 5,
                            "score": 0.9
                        }, {
                            "handle": "chunk:src/g.rs:1-5",
                            "file_path": "src/g.rs",
                            "language": "rust",
                            "start_line": 1,
                            "end_line": 5,
                            "score": 0.8
                        }],
                        "confidence": "low",
                        "margin_pct": 1,
                        "cliff_at": 1,
                        "tool": "search"
                    });
                    if let Some(names) = more_files {
                        value["more_files"] = names;
                    }
                    let args = json!({"project": "/p", "query": "q", "budget_tokens": 256})
                        .as_object()
                        .unwrap()
                        .clone();
                    finish(
                        CallToolResult::structured(value),
                        "search",
                        &args,
                        Duration::from_millis(5),
                        32_000,
                        envelope,
                    )
                    .structured_content
                    .unwrap()
                    .to_string()
                    .len()
                };
                if answer(None) <= 1024 {
                    fitting += 1;
                    let bytes = answer(Some(json!(["src/a.rs", "src/b.rs"])));
                    assert!(
                        bytes <= 1024,
                        "envelope={envelope} pad={pad}: {bytes} bytes"
                    );
                }
            }
            assert!(
                (1..900).contains(&fitting),
                "sweep must cross the budget: {fitting}"
            );
        }
    }

    /// One answer per payload shape, each with more notes than a 256-token budget holds.
    fn answers_with_notes() -> Vec<(&'static str, &'static str, Value)> {
        let next = json!([{
            "tool": "bundle",
            "arguments": {"project": "/home/user/work/project", "target": "file:src/f0.rs"},
            "why": "Inspect the leading match in source context"
        }]);
        let candidates: Vec<_> = (0..20)
            .map(|i| json!({"handle": format!("sym:src/f{i}.rs#Type{i}::new"), "via": "unique"}))
            .collect();
        let files: Vec<_> = (0..40)
            .map(|i| json!({"path": format!("crates/some_crate/src/module/file_{i}.rs")}))
            .collect();
        vec![
            (
                "search",
                "results",
                json!({
                    "results": (0..10).map(|i| json!({
                        "handle": format!("chunk:src/f{i}.rs:1-40"),
                        "file_path": format!("src/f{i}.rs"),
                        "language": "rust",
                        "start_line": 1,
                        "end_line": 40,
                        "score": 0.9 - i as f64 * 0.01,
                        "symbols": [{"name": "item", "kind": "function"}, {"name": "other", "kind": "function"}],
                        "content": format!("fn item_{i}() {{ {} }}", "body(); ".repeat(60))
                    })).collect::<Vec<_>>(),
                    "more_files": ["src/g0.rs", "src/g1.rs"],
                    "confidence": "low",
                    "margin_pct": 1,
                    "cliff_at": 10,
                    "next": next
                }),
            ),
            (
                "find_references",
                "results",
                json!({
                    "results": (0..30).map(|i| json!({
                        "from": format!("sym:src/f{i}.rs#caller"), "kind": "call", "line": i
                    })).collect::<Vec<_>>(),
                    "target": {"ambiguous": true, "candidates_total": 20, "resolved": candidates},
                    "note": format!("20 definitions share the name: {}", "sym:src/f.rs#Type::new, ".repeat(30)),
                    "completeness": {"kind": "floor", "kinds": ["floor"], "recover": {"reason": "name_based_edges"}},
                    "next": next
                }),
            ),
            (
                "features",
                "results",
                json!({
                    "results": [{"feature_id": "feat_1", "files": files, "tags": ["a", "b", "c"]}],
                    "next": next
                }),
            ),
            (
                "impact_analysis",
                "results",
                json!({
                    "results": (0..30).map(|i| json!({
                        "handle": format!("file:src/f{i}.rs"),
                        "reasons": (0..14).map(|line| json!({
                            "kind": "type_hint", "line": line, "via_symbol": "SomeTypeName"
                        })).collect::<Vec<_>>()
                    })).collect::<Vec<_>>(),
                    "next": next
                }),
            ),
            (
                "recommend_tests",
                "primary",
                json!({
                    "primary": (0..40).map(|i| format!("tests/test_{i}.rs")).collect::<Vec<_>>(),
                    "notes": (0..4).map(|i| format!("{i} {}", "lower bound ".repeat(12))).collect::<Vec<_>>(),
                    "next": next
                }),
            ),
        ]
    }

    fn finish_with_budget(
        tool: &str,
        value: &Value,
        detail: &str,
        budget: usize,
        envelope: bool,
    ) -> Value {
        let arguments = json!({
            "project": "/home/user/work/project", "query": "lookup symbols",
            "detail": detail, "budget_tokens": budget
        });
        finish(
            CallToolResult::structured(value.clone()),
            tool,
            arguments.as_object().unwrap(),
            Duration::from_millis(5),
            32_000,
            envelope,
        )
        .structured_content
        .unwrap()
    }

    #[test]
    fn small_budgets_hold_by_giving_up_notes_before_hits() {
        for (tool, hits, original) in answers_with_notes() {
            for envelope in [true, false] {
                for detail in ["compact", "standard", "full"] {
                    for budget in [256, 272, 320, 400, 512, 768, 1024] {
                        let mut projected = original.clone();
                        project(&mut projected, Detail::parse(detail).unwrap());
                        let answer = finish_with_budget(tool, &projected, detail, budget, envelope);
                        let bytes = answer.to_string().len();
                        let case = format!("{tool} {detail} {budget} envelope={envelope}");
                        assert!(bytes <= budget * 4, "{case}: {bytes} bytes: {answer}");
                        assert_eq!(answer["cost"]["bytes"], bytes, "{case}");
                        assert!(answer["cost"].get("budget_exceeded").is_none(), "{case}");

                        // Hits stay in order, and everything that went missing is announced.
                        let kept = answer[hits].as_array().unwrap();
                        let all = projected[hits].as_array().unwrap();
                        assert!(!kept.is_empty(), "{case}");
                        for (kept, original) in kept.iter().zip(all) {
                            for id in ["handle", "from", "feature_id"] {
                                assert_eq!(kept.get(id), original.get(id), "{case}");
                            }
                        }
                        let recovery = if envelope {
                            &answer["completeness"]["recover"]
                        } else {
                            &answer["_meta"]
                        };
                        let announced = |field: &str| {
                            recovery["trimmed"]
                                .as_array()
                                .is_some_and(|rows| rows.iter().any(|row| row["field"] == field))
                        };
                        if kept.len() < all.len() {
                            assert!(announced(&format!("/{hits}")), "{case}: {answer}");
                        }
                        for (pointer, field) in [
                            ("/next", "/next"),
                            ("/notes", "/notes"),
                            ("/more_files", "/more_files"),
                            ("/target/resolved", "/target/resolved"),
                        ] {
                            let len = |value: &Value| {
                                value
                                    .pointer(pointer)
                                    .and_then(Value::as_array)
                                    .map_or(0, Vec::len)
                            };
                            if len(&answer) < len(&projected) {
                                assert!(announced(field), "{case}: {field}: {answer}");
                            }
                        }
                    }
                }
            }
        }
    }

    /// Cut results do not stand in for cut file names: both are counted.
    #[test]
    fn a_cut_search_counts_the_file_names_it_dropped() {
        let names: Vec<_> = (0..6)
            .map(|i| format!("crates/storage/src/db/overlay_{i}.rs"))
            .collect();
        let mut dropped = 0;
        for envelope in [true, false] {
            for pad in 0..160 {
                let rows: Vec<_> = (0..10)
                    .map(|i| {
                        let path = format!("crates/graph/src/{}{i}.rs", "f".repeat(pad));
                        let symbols: Vec<_> = (0..3)
                            .map(|j| json!({"kind": "function", "name": format!("summary_{j}")}))
                            .collect();
                        json!({
                            "handle": format!("chunk:{path}:1828-1849"),
                            "file_path": path,
                            "language": "rust",
                            "start_line": 1828,
                            "end_line": 1849,
                            "score": 0.54 - i as f64 * 0.01,
                            "symbols": symbols
                        })
                    })
                    .collect();
                let mut original = json!({
                    "results": rows,
                    "more_files": names,
                    "confidence": "low",
                    "margin_pct": 9,
                    "cliff_at": 10,
                    "tool": "search"
                });
                project(&mut original, Detail::Compact);
                let answer = finish_with_budget("search", &original, "compact", 256, envelope);
                let kept = answer["more_files"].as_array().map_or(0, Vec::len);
                if kept == names.len() {
                    continue;
                }
                dropped += 1;
                let trimmed = if envelope {
                    &answer["completeness"]["recover"]["trimmed"]
                } else {
                    &answer["_meta"]["trimmed"]
                };
                let omitted = trimmed.as_array().and_then(|rows| {
                    rows.iter()
                        .find(|row| row["field"] == "/more_files")
                        .map(|row| row["omitted"].clone())
                });
                assert_eq!(
                    omitted,
                    Some(json!(names.len() - kept)),
                    "envelope={envelope} pad={pad}: {answer}"
                );
            }
        }
        assert!(dropped > 0, "the sweep must drop names");
    }

    /// The shape of `search "lookup symbols"` in CodeSage's own index.
    #[test]
    fn a_standard_search_keeps_a_256_token_budget() {
        let rows: Vec<_> = (0..10)
            .map(|i| {
                let path = format!("crates/graph/src/impact_{i}.rs");
                let symbols: Vec<_> = (0..3)
                    .map(|j| {
                        json!({
                            "kind": "function",
                            "name": format!("build_impact_summary_{j}"),
                            "qualified_name": format!("build_impact_summary_{j}")
                        })
                    })
                    .collect();
                json!({
                    "handle": format!("chunk:{path}:1828-1849"),
                    "file_path": path,
                    "language": "rust",
                    "start_line": 1828,
                    "end_line": 1849,
                    "score": 0.54 - i as f64 * 0.01,
                    "symbols": symbols,
                    "content": "    .map(|(category, count)| CategoryCount { category, count })\n".repeat(12)
                })
            })
            .collect();
        let original = json!({
            "results": rows,
            "more_files": ["crates/storage/src/db/overlay.rs", "crates/parser/src/validate.rs"],
            "confidence": "low",
            "margin_pct": 9,
            "cliff_at": 10,
            "index": {"generation": 243191908939406u64, "head": "9a010e2872d9"},
            "next": [{
                "tool": "bundle",
                "arguments": {
                    "project": "/home/user/work/project",
                    "target": "file:crates/graph/src/impact_0.rs"
                },
                "why": "Inspect the leading match in source context"
            }],
            "tool": "search"
        });
        for envelope in [true, false] {
            let answer = finish_with_budget("search", &original, "standard", 256, envelope);
            let bytes = answer.to_string().len();
            assert!(
                bytes <= 1024,
                "envelope={envelope}: {bytes} bytes: {answer}"
            );
            assert_eq!(
                answer["results"][0]["handle"],
                original["results"][0]["handle"]
            );
            let recovery = if envelope {
                &answer["completeness"]["recover"]
            } else {
                &answer["_meta"]
            };
            for field in ["/results", "/more_files", "/next"] {
                assert!(
                    recovery["trimmed"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .any(|row| row["field"] == field),
                    "{field} went missing silently: {answer}"
                );
            }
        }
    }

    #[test]
    fn notes_stay_whole_when_trimming_rows_and_source_is_enough() {
        let (tool, hits, original) = answers_with_notes().remove(0);
        let answer = finish_with_budget(tool, &original, "standard", 640, true);
        assert_eq!(answer["next"], original["next"]);
        assert_eq!(answer["completeness"]["recover"]["tool"], tool);
        assert_eq!(
            answer["completeness"]["recover"]["arguments"]["query"],
            "lookup symbols"
        );
        assert!(answer[hits].as_array().unwrap().len() > 1);
    }

    #[test]
    fn an_irreducible_row_is_still_returned_and_disclosed() {
        let original =
            json!({"results": [{"handle": "sym:a.rs#a", "signature": "x".repeat(2000)}]});
        for envelope in [true, false] {
            let answer = finish_with_budget("find_symbol", &original, "standard", 256, envelope);
            assert_eq!(answer["results"], original["results"]);
            assert_eq!(answer["cost"]["budget_exceeded"], true);
        }
    }

    #[test]
    fn file_names_are_never_cut_from_a_search_answer_silently() {
        for envelope in [true, false] {
            for pad in 0..1000 {
                let value = json!({
                    "results": [
                        {"handle": format!("chunk:src/{}.rs:1-5", "f".repeat(pad)), "score": 0.9},
                        {"handle": "chunk:src/g.rs:1-5", "score": 0.8}
                    ],
                    "more_files": ["src/a.rs", "src/b.rs"]
                });
                let answer = finish_with_budget("search", &value, "standard", 256, envelope);
                // The shortest mark takes 40 bytes; hits that fill the budget keep them.
                if answer.to_string().len() > 1024 - 40
                    || answer["more_files"] == value["more_files"]
                {
                    continue;
                }
                let truncated = answer["completeness"]["kind"] == "truncated"
                    || answer["_meta"]["truncated"] == true;
                assert!(truncated, "envelope={envelope} pad={pad}: {answer}");
            }
        }
    }

    #[test]
    fn search_budget_keeps_more_files_over_source_and_never_exceeds_budget() {
        let more_files = json!(
            (10..20)
                .map(|i| format!("src/extra/file_{i}.rs"))
                .collect::<Vec<_>>()
        );
        let rows: Vec<_> = (0..10)
            .map(|i| {
                json!({
                    "handle": format!("chunk:src/f{i}.rs:1-40"),
                    "file_path": format!("src/f{i}.rs"),
                    "language": "rust",
                    "start_line": 1,
                    "end_line": 40,
                    "score": 0.9 - i as f64 * 0.01,
                    "content": format!("fn item_{i}() {{ {} }}", "body(); ".repeat(80))
                })
            })
            .collect();

        // Moderate budget: source text shrinks/drops so every row and more_files entry survives.
        let moderate_args = json!({"project": "/p", "query": "q", "budget_tokens": 640})
            .as_object()
            .unwrap()
            .clone();
        let moderate = finish(
            CallToolResult::structured(json!({
                "results": rows,
                "more_files": more_files,
                "confidence": "low",
                "margin_pct": 1,
                "cliff_at": 10,
                "tool": "search"
            })),
            "search",
            &moderate_args,
            Duration::from_millis(5),
            32_000,
            true,
        );
        let moderate_payload = moderate.structured_content.unwrap();
        assert!(moderate_payload.to_string().len() <= 640 * 4);
        assert!(moderate_payload["cost"].get("budget_exceeded").is_none());
        assert_eq!(moderate_payload["results"].as_array().unwrap().len(), 10);
        assert_eq!(moderate_payload["more_files"], more_files);
        assert_eq!(moderate_payload["completeness"]["kind"], "truncated");
        assert!(
            !moderate_payload["completeness"]["recover"]["shortened"]
                .as_array()
                .unwrap()
                .is_empty()
        );

        // Even when content is <= 256 bytes, source text is dropped ahead of more_files.
        let short_source_args = json!({"project": "/p", "query": "q", "budget_tokens": 256})
            .as_object()
            .unwrap()
            .clone();
        let short_source = finish(
            CallToolResult::structured(json!({
                "results": (0..2).map(|i| json!({
                    "handle": format!("chunk:src/f{i}.rs:1-5"),
                    "file_path": format!("src/f{i}.rs"),
                    "language": "rust",
                    "start_line": 1,
                    "end_line": 5,
                    "score": 0.9 - i as f64 * 0.1,
                    "content": format!("fn item_{i}() {{ {} }}", "x".repeat(200))
                })).collect::<Vec<_>>(),
                "more_files": (10..20).map(|i| format!("src/deep/module/path/file_{i}.rs")).collect::<Vec<_>>(),
                "tool": "search"
            })),
            "search",
            &short_source_args,
            Duration::from_millis(5),
            32_000,
            true,
        );
        let short_payload = short_source.structured_content.unwrap();
        assert!(short_payload.to_string().len() <= 1024, "{short_payload}");
        assert_eq!(short_payload["results"].as_array().unwrap().len(), 2);
        assert!(
            short_payload["results"]
                .as_array()
                .unwrap()
                .iter()
                .all(|row| row.get("content").is_none())
        );
        assert_eq!(short_payload["more_files"].as_array().unwrap().len(), 10);

        // Tight budget (minimum 256 tokens = 1024 bytes): more_files drops to 0 (omitted) so budget holds.
        let tight_args = json!({"project": "/p", "query": "q", "budget_tokens": 256})
            .as_object()
            .unwrap()
            .clone();
        let tight = finish(
            CallToolResult::structured(json!({
                "results": rows,
                "more_files": more_files,
                "confidence": "low",
                "margin_pct": 1,
                "cliff_at": 10,
                "tool": "search"
            })),
            "search",
            &tight_args,
            Duration::from_millis(5),
            32_000,
            true,
        );
        let tight_payload = tight.structured_content.unwrap();
        assert!(
            tight_payload.to_string().len() <= 256 * 4,
            "tight search response exceeded budget: {} > 1024: {tight_payload}",
            tight_payload.to_string().len()
        );
        assert!(tight_payload["cost"].get("budget_exceeded").is_none());
        assert!(
            tight_payload.get("more_files").is_none(),
            "more_files must be omitted completely when tight budget needs the room: {tight_payload}"
        );
        let trimmed = tight_payload["completeness"]["recover"]["trimmed"]
            .as_array()
            .unwrap();
        let more_entry = trimmed
            .iter()
            .find(|entry| entry["field"] == "/more_files")
            .expect("trimmed must disclose omitted more_files");
        assert_eq!(more_entry["returned"], 0);
        assert_eq!(more_entry["omitted"], 10);
    }

    #[test]
    fn search_projection_preserves_flat_missing_and_already_cut_pages() {
        for (confidence, cliff) in [
            (json!("low"), json!(1)),
            (json!("high"), Value::Null),
            (json!("high"), json!(0)),
            (json!("high"), json!(-1)),
            (json!("high"), json!(2)),
            (json!("high"), json!(20)),
            (Value::Null, json!(1)),
        ] {
            let original = json!({"confidence": confidence, "cliff_at": cliff,
                "results": [{"content": "first"}, {"content": "second"}]});
            let mut projected = original.clone();
            project_search(&mut projected, Detail::Standard);
            assert_eq!(projected, original);
        }
    }

    #[test]
    fn dependencies_preserve_raw_spellings_only_at_full_detail() {
        let source = json!({"imports":["file:src/util.rs"], "test_imports":["file:tests/helper.rs"],
            "externals":{"imports":4}, "unresolved_imports":[{"target":"unknown::item","candidates":[]}],
            "raw_imports":{"imports":["crate::util::item"],"test_imports":["super::*"]}});
        for detail in [Detail::Compact, Detail::Standard, Detail::Full] {
            let mut result = source.clone();
            project(&mut result, detail);
            assert_eq!(result["imports"], source["imports"]);
            assert_eq!(result["test_imports"], source["test_imports"]);
            assert_eq!(result["externals"], source["externals"]);
            assert_eq!(result["unresolved_imports"], source["unresolved_imports"]);
            assert_eq!(result.get("raw_imports").is_some(), detail == Detail::Full);
        }
    }

    #[test]
    fn aliases_have_deterministic_matching_and_conflicts() {
        for (tool, alias, enabled, detail) in [
            ("assess_risk", "verbose", true, "full"),
            ("assess_risk", "verbose", false, "standard"),
            ("impact_analysis", "summary_only", true, "compact"),
            ("impact_analysis", "summary_only", false, "standard"),
        ] {
            let mut arguments = json!({alias: enabled, "detail": detail})
                .as_object()
                .unwrap()
                .clone();
            assert_eq!(
                Options::parse(tool, &arguments).unwrap().detail.as_str(),
                detail
            );
            prepare(tool, &mut arguments).unwrap();
            assert!(arguments.get("detail").is_none());
            let conflict = if detail == "compact" {
                "full"
            } else {
                "compact"
            };
            arguments.insert("detail".into(), json!(conflict));
            assert!(Options::parse(tool, &arguments).is_err());
        }
    }

    #[test]
    fn every_advertised_row_tool_has_validated_common_controls() {
        for tool in super::super::CodeSageServer::new().advertised_tools() {
            if matches!(tool.name.as_ref(), "daemon_stats" | "help") {
                continue;
            }
            assert!(
                ROW_TOOLS.contains(&tool.name.as_ref()),
                "unclassified tool {}",
                tool.name
            );
            assert_eq!(
                tool.input_schema["properties"]["detail"]["enum"],
                json!(["compact", "standard", "full"])
            );
            assert_eq!(
                tool.input_schema["properties"]["budget_tokens"]["minimum"],
                256
            );
            for detail in ["compact", "standard", "full"] {
                let mut arguments = json!({"detail": detail, "budget_tokens": 512})
                    .as_object()
                    .unwrap()
                    .clone();
                prepare(&tool.name, &mut arguments).unwrap();
                assert!(!arguments.contains_key("budget_tokens"));
            }
            for invalid in [
                json!(0),
                json!(255),
                json!(-1),
                json!(1.5),
                json!("512"),
                Value::Null,
            ] {
                let arguments = json!({"budget_tokens": invalid})
                    .as_object()
                    .unwrap()
                    .clone();
                assert!(
                    Options::parse(&tool.name, &arguments).is_err(),
                    "{} accepted {invalid}",
                    tool.name
                );
            }
        }
    }

    #[test]
    fn budget_preserves_handles_trace_recovery_and_degradation() {
        let rows: Vec<_> = (0..30).map(|i| json!({
            "handle": format!("chunk:src/{i}.rs#1-3"),
            "content": "large source".repeat(100),
            "trace": {"stages": [{"stage":"semantic","score":0.4},{"stage":"final","score":0.6}]}
        })).collect();
        let next = json!([{"tool":"describe","arguments":{"project":"/tmp/project","target":"file:src/0.rs"}}]);
        let mut value = json!({"results": rows, "next":next,
            "lexical_fallback_reason":"lexical_lookup_failed",
            "completeness":{"kind":"partial","recover":{"reason":"lexical_lookup_failed"}}
        });
        project(&mut value, Detail::Compact);
        trim_to_budget(&mut value, 1500, None, true, "bundle", BTreeSet::new());
        assert!(value.to_string().len() <= 1500);
        assert_eq!(value["next"], next);
        assert_eq!(value["lexical_fallback_reason"], "lexical_lookup_failed");
        assert_eq!(value["completeness"]["kind"], "truncated");
        assert_eq!(
            value["completeness"]["kinds"],
            json!(["truncated", "partial"])
        );
        let retained = value["results"].as_array().unwrap();
        assert!(retained.len() > 1 && retained.len() < 30);
        for row in retained {
            assert!(row["handle"].as_str().unwrap().starts_with("chunk:"));
            assert_eq!(row["trace"]["stages"].as_array().unwrap().len(), 2);
            assert!(row.get("content").is_none());
        }
        assert_eq!(
            value["completeness"]["recover"]["trimmed"][0]["omitted"],
            30 - retained.len()
        );
    }

    #[test]
    fn requested_budgets_never_raise_the_server_cap() {
        for tokens in [256, 8_000, 12_000, usize::MAX] {
            let options = Options {
                detail: Detail::Full,
                budget_tokens: Some(tokens),
            };
            for cap in [16_000, 32_000, 48_000] {
                assert_eq!(options.budget_chars(cap), tokens.saturating_mul(4).min(cap));
            }
        }
    }

    #[test]
    fn internal_embedding_vectors_are_never_subject_to_row_budgets() {
        let vectors = vec![vec![0.5; 768]; 50];
        let result = finish(
            CallToolResult::structured(json!({"vectors": vectors})),
            "embed_texts",
            &Map::new(),
            Duration::from_millis(12),
            32_000,
            true,
        );
        let payload = result.structured_content.unwrap();
        assert_eq!(payload["vectors"], json!(vectors));
        assert!(payload["cost"]["bytes"].as_u64().unwrap() > 32_000);
        assert_eq!(payload["cost"]["bytes"], payload.to_string().len());
        assert!(payload.get("completeness").is_none());
    }

    #[test]
    fn final_trim_reconciles_prior_paging_and_protected_identities() {
        let rows: Vec<_> = (0..6)
            .map(|i| json!({"file":format!("src/{i}.rs"), "evidence":"long".repeat(120)}))
            .collect();
        let mut value = json!({
            "files":rows,
            "_meta":{"truncated":true,"field":"files","returned":6,"total_results":10,"dropped_files":["src/6.rs","src/7.rs","src/8.rs","src/9.rs"]},
            "completeness":{"kind":"truncated","recover":{"returned":6,"total":10,"arguments":{"offset":16}}}
        });
        trim_to_budget(&mut value, 1700, None, true, "search", BTreeSet::new());
        let returned = value["files"].as_array().unwrap().len();
        assert!(returned > 0 && returned < 6);
        assert_eq!(value["_meta"]["returned"], returned);
        assert_eq!(
            value["completeness"]["prior"]["recover"]["arguments"]["offset"],
            10 + returned
        );
        assert_eq!(
            value["completeness"]["recover"]["trimmed"][0]["omitted"],
            10 - returned
        );
        let mut omitted: Vec<_> = value["_meta"]["dropped_files"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_str().unwrap().to_owned())
            .collect();
        omitted.sort();
        assert_eq!(
            omitted,
            (returned..10)
                .map(|i| format!("src/{i}.rs"))
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn scalar_measurements_and_coordinate_tuples_are_atomic_under_budgeting() {
        let measurements = json!({
            "coordinates":[1,3], "scores":[0.1,0.2], "flags":[true,false],
            "nullable":[1,null,3], "mixed":["symbol",12],
            "binding":["name",{"file":"module.py"}]
        });
        let mut value = json!({
            "measurements":measurements,
            "results":[{"handle":"sym:src/lib.rs#one"},{"handle":"sym:src/lib.rs#two"}]
        });
        trim_to_budget(&mut value, 1, None, true, "describe", BTreeSet::new());
        assert_eq!(value["measurements"], measurements);
        assert_eq!(value["results"].as_array().unwrap().len(), 1);
        assert_eq!(
            value["completeness"]["recover"]["trimmed"]
                .as_array()
                .unwrap()
                .len(),
            1
        );
    }

    #[test]
    fn legacy_final_trim_accounts_for_nested_rows_source_and_prior_omissions() {
        let rows: Vec<_> = (0..6)
            .map(|i| json!({"file":format!("src/{i}.rs"), "evidence":"long".repeat(120)}))
            .collect();
        let mut value = json!({
            "files":rows,
            "card":{"sections":{"symbols":{"top":[{"handle":"sym:a"},{"handle":"sym:b"}]}}},
            "snippet":"source".repeat(300),
            "_meta":{"truncated":true,"field":"files","returned":6,"total_results":10,"dropped_files":["src/6.rs","src/7.rs","src/8.rs","src/9.rs"]}
        });
        let retry =
            json!({"tool":"describe","arguments":{"target":"file:src/lib.rs","detail":"standard"}});
        trim_to_budget(
            &mut value,
            1,
            Some(&retry),
            false,
            "bundle",
            BTreeSet::new(),
        );
        assert!(value.get("completeness").is_none());
        assert_eq!(value["_meta"]["recover"], retry);
        assert_eq!(value["_meta"]["returned"], 1);
        assert_eq!(value["_meta"]["total_results"], 10);
        assert_eq!(value["_meta"]["dropped_files"].as_array().unwrap().len(), 9);
        assert_eq!(value["_meta"]["shortened"], json!(["/snippet"]));
        assert!(
            value["snippet"]
                .as_str()
                .unwrap()
                .contains("truncated by MCP budget")
        );
        for field in value["_meta"]["trimmed"].as_array().unwrap() {
            let path = field["field"].as_str().unwrap();
            assert_eq!(
                field["returned"],
                value.pointer(path).unwrap().as_array().unwrap().len()
            );
            assert_eq!(field["omitted"], if path == "/files" { 9 } else { 1 });
        }
        let counts = legacy_array_counts(&value["_meta"]);
        assert_eq!(
            counts[1],
            (
                "card.sections.symbols.top".into(),
                "/card/sections/symbols/top".into(),
                2
            )
        );
    }
}
