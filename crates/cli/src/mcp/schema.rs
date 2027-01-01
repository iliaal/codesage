use std::sync::Arc;

/// Strict clients warn about schemars' Rust-specific numeric formats; advertise only standard formats.
fn is_standard_json_schema_format(fmt: &str) -> bool {
    matches!(
        fmt,
        "date-time"
            | "date"
            | "time"
            | "duration"
            | "email"
            | "idn-email"
            | "hostname"
            | "idn-hostname"
            | "ipv4"
            | "ipv6"
            | "uri"
            | "uri-reference"
            | "iri"
            | "iri-reference"
            | "uri-template"
            | "uuid"
            | "json-pointer"
            | "relative-json-pointer"
            | "regex"
    )
}

/// Recursively remove non-standard `format` annotations from a JSON Schema.
/// Unsigned-int formats (`uint*`) are replaced with `minimum: 0` so the
/// non-negativity constraint they encoded survives the strip.
fn strip_nonstandard_schema_formats(value: &mut serde_json::Value) {
    match value {
        serde_json::Value::Object(map) => {
            let fmt = map
                .get("format")
                .and_then(|v| v.as_str())
                .map(str::to_owned);
            if let Some(fmt) = fmt
                && !is_standard_json_schema_format(&fmt)
            {
                map.remove("format");
                if fmt.starts_with("uint") {
                    map.entry("minimum".to_string())
                        .or_insert_with(|| serde_json::Value::from(0));
                }
            }
            for child in map.values_mut() {
                strip_nonstandard_schema_formats(child);
            }
        }
        serde_json::Value::Array(items) => {
            for child in items.iter_mut() {
                strip_nonstandard_schema_formats(child);
            }
        }
        _ => {}
    }
}

/// Tools that write inside the project tree (`.codesage/sessions/<id>.json`)
/// and therefore must not advertise `readOnlyHint: true`.
const NON_READONLY_TOOLS: &[&str] = &["session"];

/// Output schema of a tool whose argument selects one of two result shapes.
/// MCP requires an object root, so the shapes merge: properties are the
/// union (a property both declare with different shapes becomes `anyOf`;
/// the first description wins when only the prose differs), `required`
/// keeps only what both require, and definitions are pooled.
pub(super) fn either_output_schema<A, B>() -> Arc<rmcp::model::JsonObject>
where
    A: rmcp::schemars::JsonSchema + std::any::Any,
    B: rmcp::schemars::JsonSchema + std::any::Any,
{
    use serde_json::Value;
    let first = rmcp::handler::server::tool::schema_for_type::<A>();
    let second = rmcp::handler::server::tool::schema_for_type::<B>();
    let mut merged = (*first).clone();
    merged.remove("title");
    let properties = merged
        .entry("properties")
        .or_insert_with(|| Value::Object(serde_json::Map::new()));
    if let (Value::Object(properties), Some(Value::Object(others))) =
        (properties, second.get("properties"))
    {
        let without_description = |value: &Value| {
            let mut value = value.clone();
            if let Some(object) = value.as_object_mut() {
                object.remove("description");
            }
            value
        };
        for (name, other) in others {
            match properties.get_mut(name) {
                Some(existing) if without_description(existing) != without_description(other) => {
                    *existing = serde_json::json!({"anyOf": [existing.clone(), other.clone()]});
                }
                Some(_) => {}
                None => {
                    properties.insert(name.clone(), other.clone());
                }
            }
        }
    }
    let required_by_second: Vec<&Value> = second
        .get("required")
        .and_then(Value::as_array)
        .map(|required| required.iter().collect())
        .unwrap_or_default();
    if let Some(Value::Array(required)) = merged.get_mut("required") {
        required.retain(|name| required_by_second.contains(&name));
    }
    for key in ["$defs", "definitions"] {
        if let Some(Value::Object(others)) = second.get(key)
            && let Value::Object(definitions) = merged
                .entry(key)
                .or_insert_with(|| Value::Object(serde_json::Map::new()))
        {
            for (name, definition) in others {
                definitions
                    .entry(name.clone())
                    .or_insert_with(|| definition.clone());
            }
        }
    }
    Arc::new(merged)
}

/// Optional render-layer annotations shared by all output schemas.
pub(super) fn meta_property_schema() -> serde_json::Value {
    serde_json::json!({
        "type": "object",
        "description": "DEPRECATED, still emitted: read the top-level \
            `completeness` and `index` keys instead. \
            Response envelope annotations, present only when the server \
            trimmed, capped, or flagged this response. `_meta.truncated` means the response \
            exceeded the per-call token budget and an array field was trimmed; it is \
            distinct from any same-named field inside a tool's own result (e.g. \
            impact_analysis's `truncated`, which reports that the tool's `limit` \
            parameter capped the result set). `_meta.clamps` lists numeric params \
            the caller over-asked (limit/offset/depth over the ceiling, min_jaccard \
            outside [0, 1]) with their requested-vs-applied values. \
            `_meta.test_override` marks a response served through the debug-only \
            test query-embedding override instead of the resident model; \
            production responses never carry it.",
        "properties": {
            "truncated": { "type": "boolean", "description": "response was trimmed to fit the token budget" },
            "kind": { "type": "string", "description": "tool that produced the truncated response" },
            "field": { "type": "string", "description": "name of the trimmed array field" },
            "also_truncated_fields": { "type": "array", "items": { "type": "string" }, "description": "further array fields trimmed to fit the budget, each as `name (kept/total)`; `field`/`total_results`/`returned` describe only the first" },
            "total_results": { "type": "integer", "minimum": 0, "description": "element count before trimming" },
            "returned": { "type": "integer", "minimum": 0, "description": "element count kept" },
            "approx_tokens_budget": { "type": "integer", "minimum": 0, "description": "approximate token budget applied" },
            "hint": { "type": "string", "description": "suggested next step (refine query, narrow scope, paginate via offset)" },
            "dropped_files": { "type": "array", "items": { "type": "string" }, "description": "identifiers of elements trimmed from a protected array (e.g. assess_risk `files`)" },
            "dropped_count": { "type": "integer", "minimum": 0, "description": "trimmed protected-array elements that had no identifier" },
            "clamps": { "type": "array", "items": { "type": "object", "properties": { "param": { "type": "string" }, "requested": {}, "applied": {} } }, "description": "numeric params adjusted from requested to applied (over-max limits capped, min_jaccard clamped to [0, 1])" },
            "stale_files": { "type": "array", "items": { "type": "string" }, "description": "referenced files that changed on disk since indexing" },
            "stale_warning": { "type": "string", "description": "human-readable staleness notice" },
            "ranking_recomputed": { "type": "boolean", "description": "cached overview or session ranking could not be reused and was recomputed for this request's read snapshot; does not imply analysis failed or that the index changed during computation" },
            "recover": {"type": "object", "description": super::help::field_description("_meta.recover"), "properties": {
                "tool": {"type": "string", "description": super::help::field_description("_meta.recover.tool")},
                "arguments": {"type": "object", "description": super::help::field_description("_meta.recover.arguments")}
            }},
            "trimmed": super::envelope::trimmed_schema("_meta.trimmed"),
            "shortened": super::envelope::shortened_schema("_meta.shortened"),
            "test_override": { "type": "boolean", "description": "response was served through the debug-only test query-embedding override (debug builds only); production responses never carry it" }
        }
    })
}

/// Merge optional envelope fields into schemars' open output objects.
fn merge_meta_property(schema: &mut serde_json::Map<String, serde_json::Value>) {
    let props = schema
        .entry("properties")
        .or_insert_with(|| serde_json::Value::Object(serde_json::Map::new()));
    if let serde_json::Value::Object(props) = props {
        props.insert("_meta".to_string(), meta_property_schema());
        props.insert("next".to_string(), super::next::schema());
        // A tool that declares its own `target` (the union tools carry the full
        // `TargetResolution`) keeps it; the envelope stub is for the rest.
        for (name, fragment) in super::envelope::schema_properties() {
            props.entry(name.to_string()).or_insert(fragment);
        }
    }
    if let Some(serde_json::Value::Array(required)) = schema.get_mut("required") {
        required.retain(|field| {
            !matches!(
                field.as_str(),
                Some("tool" | "index" | "target" | "completeness" | "cost")
            )
        });
    }
}

/// Normalize schemas and advertise query tools as read-only for gated clients.
/// Session tools write snapshots and must remain marked as writers.
pub(super) fn finalize_tools_for_listing(tools: &mut [rmcp::model::Tool]) {
    for tool in tools.iter_mut() {
        let mut input = serde_json::Value::Object((*tool.input_schema).clone());
        super::detail::advertise(&tool.name, &mut input);
        strip_nonstandard_schema_formats(&mut input);
        if let serde_json::Value::Object(map) = input {
            tool.input_schema = Arc::new(map);
        }
        if let Some(output) = tool.output_schema.take() {
            let mut out = serde_json::Value::Object((*output).clone());
            super::detail::adapt_output_schema(&mut out);
            strip_nonstandard_schema_formats(&mut out);
            if let serde_json::Value::Object(mut map) = out {
                merge_meta_property(&mut map);
                tool.output_schema = Some(Arc::new(map));
            }
        }
        let read_only = !NON_READONLY_TOOLS.contains(&tool.name.as_ref());
        tool.annotations = Some(
            rmcp::model::ToolAnnotations::new()
                .read_only(read_only)
                .open_world(false),
        );
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::mcp::CodeSageServer;

    #[test]
    fn strips_nonstandard_numeric_formats() {
        let mut schema = json!({
            "type": "object",
            "properties": {
                "limit": { "type": "integer", "format": "uint" },
                "min_jaccard": { "type": "number", "format": "float" },
                "results": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "line": { "type": "integer", "format": "uint32" },
                            "delta": { "type": "integer", "format": "int64" }
                        }
                    }
                },
                "created_at": { "type": "string", "format": "date-time" }
            }
        });
        strip_nonstandard_schema_formats(&mut schema);

        let props = &schema["properties"];
        assert!(props["limit"].get("format").is_none());
        assert_eq!(props["limit"]["minimum"], json!(0));
        assert!(props["min_jaccard"].get("format").is_none());
        assert!(props["min_jaccard"].get("minimum").is_none());
        let item = &props["results"]["items"]["properties"];
        assert!(item["line"].get("format").is_none());
        assert_eq!(item["line"]["minimum"], json!(0));
        assert!(item["delta"].get("format").is_none());
        assert!(item["delta"].get("minimum").is_none());
        assert_eq!(props["created_at"]["format"], json!("date-time"));
    }

    #[test]
    fn every_tool_output_schema_declares_optional_meta() {
        let server = CodeSageServer::new();
        let mut tools = server.tool_router.list_all();
        finalize_tools_for_listing(&mut tools);
        assert!(!tools.is_empty());
        for tool in &tools {
            let out = tool
                .output_schema
                .as_ref()
                .unwrap_or_else(|| panic!("tool `{}` is missing outputSchema", tool.name));
            let meta = out
                .get("properties")
                .and_then(|p| p.get("_meta"))
                .unwrap_or_else(|| {
                    panic!(
                        "tool `{}` outputSchema lacks the `_meta` property",
                        tool.name
                    )
                });
            for field in [
                "truncated",
                "total_results",
                "returned",
                "also_truncated_fields",
                "dropped_files",
                "dropped_count",
                "clamps",
                "stale_files",
                "stale_warning",
                "ranking_recomputed",
                "test_override",
            ] {
                assert!(
                    meta["properties"].get(field).is_some(),
                    "tool `{}` _meta fragment lacks `{field}`",
                    tool.name
                );
            }
            assert_eq!(meta["properties"]["ranking_recomputed"]["type"], "boolean");
            assert!(
                !meta
                    .get("required")
                    .and_then(|value| value.as_array())
                    .is_some_and(|fields| fields.iter().any(|field| field == "ranking_recomputed")),
                "tool `{}` must not require `_meta.ranking_recomputed`",
                tool.name
            );
            if let Some(required) = out.get("required").and_then(|r| r.as_array()) {
                assert!(
                    !required.iter().any(|v| v == "_meta"),
                    "tool `{}` must not require `_meta`",
                    tool.name
                );
                for key in ["tool", "index", "target", "completeness", "cost"] {
                    assert!(
                        !required.iter().any(|v| v == key),
                        "tool `{}` must not require `{key}`",
                        tool.name
                    );
                }
            }
            for key in ["tool", "index", "target", "completeness", "cost"] {
                assert!(
                    out.get("properties")
                        .and_then(|p| p.get(key))
                        .is_some_and(|fragment| fragment.get("description").is_some()),
                    "tool `{}` outputSchema lacks the `{key}` envelope property",
                    tool.name
                );
            }
            assert_eq!(
                out["properties"]["completeness"]["properties"]["kind"]["enum"],
                json!([
                    "truncated",
                    "bounded",
                    "partial",
                    "clamped",
                    "unscored",
                    "floor"
                ]),
                "tool `{}` advertises an unexpected completeness vocabulary",
                tool.name
            );
            assert_ne!(
                out.get("additionalProperties"),
                Some(&json!(false)),
                "tool `{}`: additionalProperties: false would reject render-injected fields",
                tool.name
            );
        }
    }

    /// The union tools declare the full `TargetResolution`; the envelope's
    /// `{ambiguous, candidates_total}` stub must not replace it.
    #[test]
    fn union_tools_keep_their_own_target_schema() {
        let server = CodeSageServer::new();
        let mut tools = server.tool_router.list_all();
        finalize_tools_for_listing(&mut tools);
        for name in ["find_symbol", "find_references", "find_similar"] {
            let tool = tools
                .iter()
                .find(|t| t.name == name)
                .unwrap_or_else(|| panic!("tool `{name}` missing"));
            let out = serde_json::Value::Object((**tool.output_schema.as_ref().unwrap()).clone());
            let target = &out["properties"]["target"];
            assert!(
                target.get("description").is_some(),
                "`{name}` target lacks a description: {target}"
            );
            let mut fragments = vec![target];
            if let Some(any_of) = target.get("anyOf").and_then(|v| v.as_array()) {
                fragments.extend(any_of.iter());
            }
            let declares_resolved = fragments.iter().any(|fragment| {
                let resolved = resolve(&out, fragment);
                resolved
                    .get("properties")
                    .is_some_and(|p| p.get("resolved").is_some() && p.get("input").is_some())
            });
            assert!(
                declares_resolved,
                "`{name}` outputSchema `target` must be the full TargetResolution: {target}"
            );
        }
        let overview = tools.iter().find(|t| t.name == "project_overview").unwrap();
        let out = serde_json::Value::Object((**overview.output_schema.as_ref().unwrap()).clone());
        let stub = &out["properties"]["target"];
        assert!(stub.is_object(), "project_overview lacks the envelope stub");
        assert!(
            stub["properties"].get("resolved").is_none(),
            "tools without their own target keep the envelope stub: {stub}"
        );
    }

    /// One target grammar means one argument name for it. Every tool that
    /// names an entity advertises `target` (or `targets` for a file set) and
    /// states the grammar in its description. Tools that survived the
    /// surface consolidation unchanged keep their legacy spelling optional
    /// and marked deprecated, so that alias window stays real on the wire.
    #[test]
    fn every_entity_naming_tool_advertises_target_and_deprecates_its_legacy_spelling() {
        let server = CodeSageServer::new();
        let mut tools = server.tool_router.list_all();
        finalize_tools_for_listing(&mut tools);
        let input = |name: &str| {
            tools
                .iter()
                .find(|t| t.name.as_ref() == name)
                .map(|t| t.input_schema.clone())
                .unwrap_or_else(|| panic!("tool `{name}` missing"))
        };
        // (tool, target argument, legacy spelling it aliases)
        let aliased = [
            ("find_symbol", "target", Some("name")),
            ("find_references", "target", Some("name")),
            ("find_similar", "target", Some("name")),
            ("edit_check", "target", Some("symbol_name")),
            ("list_dependencies", "target", Some("file_path")),
            ("find_coupling", "target", Some("file_path")),
            ("recommend_tests", "targets", Some("file_paths")),
            ("review_rehearsal", "targets", Some("file_paths")),
            // Already spelled `target`; nothing to alias.
            ("impact_analysis", "target", None),
            ("assess_risk", "targets", None),
            ("bundle", "target", None),
        ];
        for (tool, argument, legacy) in aliased {
            let schema = input(tool);
            let properties = &schema["properties"];
            let described = properties[argument]["description"]
                .as_str()
                .unwrap_or_else(|| panic!("`{tool}.{argument}` must carry a description"));
            assert!(
                described.contains("handle") || described.contains("grammar"),
                "`{tool}.{argument}` must state the target grammar: {described}"
            );
            let required = schema["required"].as_array().cloned().unwrap_or_default();
            let Some(legacy) = legacy else {
                assert!(
                    required.iter().any(|r| r == argument),
                    "`{tool}` advertises no alias, so `{argument}` stays required"
                );
                continue;
            };
            assert!(
                properties.get(legacy).is_some(),
                "`{tool}` must keep accepting `{legacy}` during the alias window"
            );
            for name in [argument, legacy] {
                assert!(
                    !required.iter().any(|r| r == name),
                    "`{tool}.{name}` must be optional while both spellings are accepted"
                );
            }
            assert!(
                properties[legacy]["description"].as_str().is_some_and(|d| d
                    .contains("DEPRECATED")
                    || d.contains("`target` is an accepted alias")),
                "`{tool}.{legacy}` must say it is deprecated or aliased: {}",
                properties[legacy]["description"]
            );
        }
        // `features` lists everything without a target, so its file scope
        // stays optional.
        let features = input("features");
        assert!(
            features["properties"]["target"]["description"]
                .as_str()
                .is_some_and(|d| d.contains("handle"))
        );
        assert!(
            !features["required"]
                .as_array()
                .is_some_and(|r| r.iter().any(|k| k == "target"))
        );
        // `trace_call_path` needs both ends of a chain, so it has no single
        // target; each end takes the grammar instead.
        let trace = input("trace_call_path");
        assert!(trace["properties"].get("target").is_none());
        for end in ["from", "to"] {
            let described = trace["properties"][end]["description"].as_str().unwrap();
            assert!(
                described.contains("grammar"),
                "`trace_call_path.{end}` must state the target grammar: {described}"
            );
        }
        for (tool, arg) in [
            ("find_references", "target"),
            ("find_similar", "target"),
            ("trace_call_path", "from"),
        ] {
            let schema = input(tool);
            let described = schema["properties"][arg]["description"].as_str().unwrap();
            assert!(
                !described.contains("path:line") && !described.contains("indexed path"),
                "`{tool}.{arg}` skips path resolution and must not advertise path targets: {described}"
            );
        }
        // Spellings retired by the consolidation are accepted for one release
        // (`crate::mcp::alias` and the params tests prove it) but no longer
        // advertised: plan section 10 removes them from the surface.
        for (tool, retired) in [
            ("impact_analysis", "is_file"),
            ("assess_risk", "target"),
            ("assess_risk", "file_path"),
            ("assess_risk", "file_paths"),
            ("bundle", "feature_id"),
            ("bundle", "is_symbol"),
            ("features", "file_path"),
        ] {
            assert!(
                input(tool)["properties"].get(retired).is_none(),
                "`{tool}.{retired}` is retired and must not be advertised"
            );
        }
    }

    #[test]
    fn every_tool_input_schema_closes_additional_properties() {
        let server = CodeSageServer::new();
        let mut tools = server.tool_router.list_all();
        finalize_tools_for_listing(&mut tools);
        assert!(!tools.is_empty());
        let open: Vec<String> = tools
            .iter()
            .filter(|t| t.input_schema.get("additionalProperties") != Some(&json!(false)))
            .map(|t| t.name.to_string())
            .collect();
        assert_eq!(
            open,
            Vec::<String>::new(),
            "these tools advertise an open inputSchema while the server refuses unknown fields"
        );
    }

    #[test]
    fn project_overview_input_schema_declares_optional_include_tests() {
        let server = CodeSageServer::new();
        let mut tools = server.tool_router.list_all();
        finalize_tools_for_listing(&mut tools);
        let overview = tools
            .iter()
            .find(|t| t.name == "project_overview")
            .expect("project_overview is listed");
        let include_tests = &overview.input_schema["properties"]["include_tests"];
        assert_eq!(
            include_tests["type"],
            json!("boolean"),
            "include_tests is a boolean: {}",
            serde_json::Value::Object((*overview.input_schema).clone())
        );
        assert!(
            !overview.input_schema["required"]
                .as_array()
                .is_some_and(|r| r.iter().any(|k| k == "include_tests")),
            "include_tests defaults to false and must not be required"
        );
    }

    #[test]
    fn offset_paged_kinds_match_tools_declaring_offset() {
        let server = CodeSageServer::new();
        let mut tools = server.tool_router.list_all();
        finalize_tools_for_listing(&mut tools);
        assert!(!tools.is_empty());
        let mut declared: Vec<String> = tools
            .iter()
            .filter(|t| {
                t.input_schema
                    .get("properties")
                    .and_then(|p| p.get("offset"))
                    .is_some()
            })
            .map(|t| t.name.to_string())
            .collect();
        declared.sort_unstable();
        let mut expected: Vec<String> = crate::mcp::render::OFFSET_PAGED_KINDS
            .iter()
            .map(|k| (*k).to_string())
            .collect();
        expected.sort_unstable();
        assert_eq!(
            declared, expected,
            "OFFSET_PAGED_KINDS must equal the tools whose inputSchema declares `offset`"
        );
    }

    #[test]
    fn output_schemas_reflect_payload_trim() {
        let server = CodeSageServer::new();
        let mut tools = server.tool_router.list_all();
        finalize_tools_for_listing(&mut tools);
        let schema = |name: &str| {
            tools
                .iter()
                .find(|t| t.name.as_ref() == name)
                .and_then(|t| t.output_schema.clone())
                .unwrap_or_else(|| panic!("tool `{name}` must advertise an outputSchema"))
        };
        let input_schema = |name: &str| {
            tools
                .iter()
                .find(|t| t.name.as_ref() == name)
                .map(|t| t.input_schema.clone())
                .unwrap_or_else(|| panic!("tool `{name}` missing"))
        };

        // Every assess_risk shape carries per-file entries under `files`.
        let risk_root = serde_json::Value::Object((*schema("assess_risk")).clone());
        let risk = resolve(&risk_root, &risk_root["properties"]["files"]["items"]).clone();
        let required = risk["required"].as_array().expect("required array");
        for key in [
            "churn_score",
            "churn_percentile",
            "fix_ratio",
            "total_commits",
            "fix_count",
            "dependent_files",
            "coupled_files",
            "test_gap",
            "in_cycle",
            "cycle_size",
            "top_coupled",
        ] {
            assert!(
                risk["properties"].get(key).is_some(),
                "assess_risk schema must still describe `{key}`"
            );
            assert!(
                !required.iter().any(|r| r == key),
                "`{key}` is verbose-only and must not be required"
            );
        }
        assert!(
            risk["properties"].get("verbose").is_none()
                && risk_root["properties"].get("verbose").is_none(),
            "the verbose switch is a request param, not a response field"
        );
        assert_eq!(
            input_schema("assess_risk")["properties"]["verbose"]["type"],
            json!(["boolean", "null"]),
            "assess_risk must accept an optional boolean `verbose`"
        );

        let search = schema("search");
        for key in ["confidence", "margin_pct", "cliff_at", "more_files"] {
            assert!(
                search["properties"].get(key).is_some(),
                "search schema must describe `{key}`"
            );
        }
        assert_eq!(search["properties"]["more_files"]["type"], json!("array"));
        assert_eq!(
            search["properties"]["more_files"]["items"]["type"],
            json!("string")
        );
        let search_required = search["required"].as_array().expect("required array");
        assert!(search_required.iter().any(|r| r == "results"));
        for key in ["confidence", "margin_pct", "cliff_at", "more_files"] {
            assert!(
                !search_required.iter().any(|r| r == key),
                "`{key}` is optional on the wire"
            );
        }
        assert_eq!(
            input_schema("search")["properties"]["adaptive_limit"]["type"],
            json!(["boolean", "null"]),
            "search must accept an optional boolean `adaptive_limit`"
        );
        assert_eq!(
            input_schema("search")["properties"]["explain"]["type"],
            json!(["boolean", "null"])
        );
        let definitions = search["$defs"].as_object().unwrap();
        let row = &definitions["SearchResult"];
        assert!(row["properties"].get("trace").is_some());
        assert!(
            !row["required"]
                .as_array()
                .unwrap()
                .iter()
                .any(|key| key == "trace")
        );
        for field in ["stage", "before", "after", "reason", "signals"] {
            assert!(
                definitions["SearchTrace"]["properties"]
                    .get(field)
                    .is_some(),
                "{field}"
            );
        }

        let symbols = serde_json::to_string(&*schema("find_symbol")).unwrap();
        assert!(!symbols.contains("col_start"), "{symbols}");
        assert!(!symbols.contains("col_end"), "{symbols}");
        let refs = serde_json::to_string(&*schema("find_references")).unwrap();
        assert!(!refs.contains("\"col\""), "{refs}");
    }

    #[test]
    fn recommend_tests_schema_describes_commands_and_inline_modules() {
        let server = CodeSageServer::new();
        let mut tools = server.tool_router.list_all();
        finalize_tools_for_listing(&mut tools);
        let schema = tools
            .iter()
            .find(|t| t.name.as_ref() == "recommend_tests")
            .and_then(|t| t.output_schema.clone())
            .expect("recommend_tests must advertise an outputSchema");
        let required = schema["required"].as_array().expect("required array");
        for key in ["commands", "inline_test_modules"] {
            assert!(
                schema["properties"].get(key).is_some(),
                "recommend_tests schema must describe `{key}`"
            );
            assert!(
                !required.iter().any(|r| r == key),
                "`{key}` is omitted when empty and must not be required"
            );
        }
        let root = serde_json::Value::Object((*schema).clone());
        let items = &schema["properties"]["commands"]["items"];
        let command = resolve(&root, items);
        for key in ["command", "covers", "framework", "source"] {
            assert!(
                command["properties"].get(key).is_some(),
                "TestCommand schema must describe `{key}`: {command}"
            );
        }
        let module = resolve(&root, &schema["properties"]["inline_test_modules"]["items"]);
        for key in ["file", "module", "test_count"] {
            assert!(
                module["properties"].get(key).is_some(),
                "InlineTestModule schema must describe `{key}`: {module}"
            );
        }
        let rehearsal = tools
            .iter()
            .find(|t| t.name.as_ref() == "review_rehearsal")
            .and_then(|t| t.output_schema.clone())
            .expect("review_rehearsal must advertise an outputSchema");
        assert!(
            rehearsal["properties"].get("summary_notes").is_some(),
            "review_rehearsal quotes test commands through `summary_notes`"
        );
    }

    #[test]
    fn resolution_reports_advertise_optional_bounds() {
        let server = CodeSageServer::new();
        let mut tools = server.tool_router.list_all();
        finalize_tools_for_listing(&mut tools);
        for name in ["impact_analysis", "bundle", "trace_call_path"] {
            let schema = tools
                .iter()
                .find(|tool| tool.name.as_ref() == name)
                .and_then(|tool| tool.output_schema.as_ref())
                .unwrap();
            assert_eq!(schema["properties"]["bounded"]["type"], "boolean", "{name}");
            assert!(
                !schema["required"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|key| key == "bounded"),
                "{name}"
            );
        }
    }

    /// Follow a `$ref` into `$defs` so nested per-file schemas can be checked.
    fn resolve<'a>(
        root: &'a serde_json::Value,
        schema: &'a serde_json::Value,
    ) -> &'a serde_json::Value {
        let Some(reference) = schema.get("$ref").and_then(|r| r.as_str()) else {
            return schema;
        };
        let name = reference
            .strip_prefix("#/$defs/")
            .unwrap_or_else(|| panic!("unexpected $ref form: {reference}"));
        root.get("$defs")
            .and_then(|defs| defs.get(name))
            .unwrap_or_else(|| panic!("`{name}` missing from $defs: {root}"))
    }

    /// Every key an actual response carries must be described by the
    /// advertised schema; otherwise an agent that reads `outputSchema` plans
    /// against a shape it will not receive.
    fn assert_response_keys_described(
        root: &serde_json::Value,
        schema: &serde_json::Value,
        response: &serde_json::Value,
        what: &str,
    ) {
        let schema = resolve(root, schema);
        let props = schema
            .get("properties")
            .and_then(|p| p.as_object())
            .unwrap_or_else(|| panic!("{what}: schema declares no properties: {schema}"));
        let object = response
            .as_object()
            .unwrap_or_else(|| panic!("{what}: response is not an object: {response}"));
        for key in object.keys() {
            assert!(
                props.contains_key(key),
                "{what}: response carries `{key}`, absent from the advertised schema \
                 (properties: {:?})",
                props.keys().collect::<Vec<_>>()
            );
        }
        // A schema that requires a field the response omits is equally wrong.
        if let Some(required) = schema.get("required").and_then(|r| r.as_array()) {
            for field in required {
                let field = field.as_str().expect("required entry is a string");
                assert!(
                    object.contains_key(field),
                    "{what}: schema requires `{field}`, missing from the response: {response}"
                );
            }
        }
    }

    /// One PHP class, indexed structurally, with git history for
    /// `Repository.php` only: `New.php` exercises the unscored branch.
    fn risk_fixture() -> (tempfile::TempDir, codesage_storage::Database) {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        for (name, class) in [("Repository.php", "Repository"), ("New.php", "New")] {
            std::fs::write(
                root.join(name),
                format!(
                    "<?php\nnamespace App;\nclass {class} {{\n  public function run() {{ return 1; }}\n}}\n"
                ),
            )
            .unwrap();
        }
        let db = codesage_storage::Database::open_in_memory().unwrap();
        codesage_graph::full_index(root, &db, &[], false).unwrap();
        db.upsert_git_file("Repository.php", 10.0, 2, 8, Some(1_700_000_000))
            .unwrap();
        (dir, db)
    }

    #[test]
    fn risk_output_schemas_match_scored_and_unscored_responses() {
        let server = CodeSageServer::new();
        let mut tools = server.tool_router.list_all();
        finalize_tools_for_listing(&mut tools);
        let schema = |name: &str| {
            serde_json::Value::Object(
                (*tools
                    .iter()
                    .find(|t| t.name.as_ref() == name)
                    .and_then(|t| t.output_schema.clone())
                    .unwrap_or_else(|| panic!("tool `{name}` must advertise an outputSchema")))
                .clone(),
            )
        };

        let (_dir, db) = risk_fixture();
        let paths = ["Repository.php".to_string(), "New.php".to_string()];

        // One advertised schema covers both the per-file and the aggregate
        // shape; each per-file entry is a RiskAssessment under `files[]`.
        let risk = schema("assess_risk");
        let single = resolve(&risk, &risk["properties"]["files"]["items"]).clone();
        for (path, expect_unscored) in [("Repository.php", false), ("New.php", true)] {
            for verbose in [false, true] {
                let mut assessment = codesage_graph::assess_risk(&db, path).unwrap();
                assert_eq!(
                    assessment.unscored,
                    expect_unscored,
                    "{path}: fixture must exercise the {} branch",
                    if expect_unscored {
                        "unscored"
                    } else {
                        "scored"
                    }
                );
                assessment.set_verbose(verbose);
                let response = serde_json::to_value(&assessment).unwrap();
                assert_eq!(
                    response.get("unscored").is_some(),
                    expect_unscored,
                    "{path}: `unscored` is emitted only when true: {response}"
                );
                assert_response_keys_described(
                    &risk,
                    &single,
                    &response,
                    &format!("assess_risk files[] ({path}, verbose={verbose})"),
                );
            }
        }

        let batch = risk.clone();
        let batch_response =
            serde_json::to_value(codesage_graph::assess_risk_batch(&db, &paths).unwrap()).unwrap();
        assert_response_keys_described(&batch, &batch, &batch_response, "assess_risk per-file");
        let item_schema = batch["properties"]["files"]["items"].clone();
        for file in batch_response["files"].as_array().expect("files array") {
            assert_response_keys_described(&batch, &item_schema, file, "assess_risk files[]");
        }

        let diff = risk.clone();
        let diff_result = codesage_graph::assess_risk_diff(&db, &paths).unwrap();
        assert_eq!(diff_result.unscored_files, vec!["New.php".to_string()]);
        assert_eq!(diff_result.scored_file_count, 1);
        let diff_response = serde_json::to_value(&diff_result).unwrap();
        for key in ["unscored_files", "scored_file_count"] {
            assert!(
                diff_response.get(key).is_some(),
                "the mixed fixture must exercise `{key}`: {diff_response}"
            );
        }
        assert_response_keys_described(&diff, &diff, &diff_response, "assess_risk aggregate");
        let diff_item = diff["properties"]["files"]["items"].clone();
        for file in diff_response["files"].as_array().expect("files array") {
            assert_response_keys_described(
                &diff,
                &diff_item,
                file,
                "assess_risk aggregate files[]",
            );
        }

        // Unmeasured state must not be verbose-gated away or made mandatory.
        let risk_props = single["properties"].clone();
        assert!(
            risk_props.get("unscored").is_some(),
            "assess_risk schema must describe `unscored`"
        );
        let required = single["required"].as_array().expect("required array");
        assert!(
            !required.iter().any(|r| r == "unscored"),
            "`unscored` is emitted only when true and must not be required"
        );
    }

    #[test]
    fn graph_tools_declare_resolution_honesty_fields() {
        let server = CodeSageServer::new();
        let mut tools = server.tool_router.list_all();
        finalize_tools_for_listing(&mut tools);
        let props = |name: &str| {
            tools
                .iter()
                .find(|t| t.name.as_ref() == name)
                .and_then(|t| t.output_schema.clone())
                .and_then(|s| s.get("properties").cloned())
                .unwrap_or_else(|| panic!("tool `{name}` must advertise outputSchema properties"))
        };
        for tool in ["find_references", "impact_analysis", "trace_call_path"] {
            assert!(
                props(tool).get("counts_floor").is_some(),
                "`{tool}` outputSchema must declare `counts_floor`"
            );
        }
        let refs = props("find_references");
        for key in ["definition_count", "ambiguous", "note"] {
            assert!(
                refs.get(key).is_some(),
                "find_references outputSchema must declare `{key}`"
            );
        }
    }

    /// Rows carry legible handles, so the advertised schemas must describe
    /// them: `handle` on symbol, chunk, sibling, and call-path rows, and
    /// `from` / `to` on reference rows.
    #[test]
    fn row_schemas_declare_handles() {
        let server = CodeSageServer::new();
        let mut tools = server.tool_router.list_all();
        finalize_tools_for_listing(&mut tools);
        let schema = |name: &str| -> serde_json::Value {
            let out = tools
                .iter()
                .find(|t| t.name.as_ref() == name)
                .and_then(|t| t.output_schema.clone())
                .unwrap_or_else(|| panic!("tool `{name}` must advertise an outputSchema"));
            serde_json::to_value(&*out).unwrap()
        };
        let items = |root: &serde_json::Value, path: &[&str]| -> serde_json::Value {
            let mut node = root.clone();
            for key in path {
                let next = resolve(root, &node)["properties"][key].clone();
                assert!(!next.is_null(), "`{key}` missing under {path:?}: {root}");
                node = next;
            }
            let node = resolve(root, &node).clone();
            let item = node.get("items").cloned().unwrap_or(node);
            resolve(root, &item).clone()
        };
        let declares_optional = |row: &serde_json::Value, key: &str, what: &str| {
            assert_eq!(
                row["properties"][key]["type"],
                json!("string"),
                "{what}: `{key}` is a string, omitted rather than null when unknown: {row}"
            );
            assert!(
                !row["required"]
                    .as_array()
                    .is_some_and(|r| r.iter().any(|k| k == key)),
                "{what}: `{key}` is omitted when unknown and must not be required: {row}"
            );
        };

        let find_symbol = schema("find_symbol");
        let symbol_row = items(&find_symbol, &["results"]);
        declares_optional(&symbol_row, "handle", "find_symbol");
        assert!(
            symbol_row["properties"].get("overloaded").is_none(),
            "the overload marker is internal: {symbol_row}"
        );
        assert!(
            symbol_row["properties"].get("same_line_overload").is_none(),
            "the same-line overload marker is internal: {symbol_row}"
        );

        let find_references = schema("find_references");
        let reference_row = items(&find_references, &["results"]);
        declares_optional(&reference_row, "from", "find_references");
        declares_optional(&reference_row, "to", "find_references");
        for (row, what) in [
            (&symbol_row, "find_symbol"),
            (&reference_row, "find_references"),
        ] {
            assert_eq!(
                row["properties"]["is_test"]["type"],
                json!("boolean"),
                "{what}: rows declare `is_test`: {row}"
            );
            assert!(
                !row["required"]
                    .as_array()
                    .is_some_and(|r| r.iter().any(|k| k == "is_test")),
                "{what}: `is_test` is omitted when false and must not be required: {row}"
            );
        }
        assert!(
            find_references["properties"].get("to_resolution").is_some(),
            "find_references must describe `to_resolution`: {find_references}"
        );

        let search = schema("search");
        declares_optional(&items(&search, &["results"]), "handle", "search");
        let bundle = schema("bundle");
        declares_optional(&items(&bundle, &["primary"]), "handle", "bundle primary");
        declares_optional(
            &items(&bundle, &["symbol_definitions"]),
            "handle",
            "bundle symbol_definitions",
        );

        let trace = schema("trace_call_path");
        declares_optional(
            &items(&trace, &["steps"]),
            "handle",
            "trace_call_path steps",
        );
        let impact = schema("impact_analysis");
        declares_optional(
            &items(&impact, &["sibling_symbols"]),
            "handle",
            "impact_analysis sibling_symbols",
        );

        // File-shaped rows carry `file:` handles (`dir:` for clusters). These
        // fields default on deserialization for stored snapshots, so they are
        // declared but not required.
        let declares = |row: &serde_json::Value, what: &str| {
            assert_eq!(
                row["properties"]["handle"]["type"],
                json!("string"),
                "{what}: row schema must declare a string `handle`: {row}"
            );
        };
        declares(&items(&impact, &["results"]), "impact_analysis results");
        let dependencies = schema("list_dependencies");
        declares(&dependencies, "list_dependencies");
        assert_eq!(
            dependencies["properties"]["test_imports"]["type"],
            json!("array"),
            "list_dependencies must declare `test_imports`: {dependencies}"
        );
        assert!(
            !dependencies["required"]
                .as_array()
                .is_some_and(|r| r.iter().any(|k| k == "test_imports")),
            "`test_imports` is omitted when empty and must not be required: {dependencies}"
        );
        declares(
            &items(&schema("find_coupling"), &["coupled"]),
            "find_coupling coupled",
        );
        let risk = schema("assess_risk");
        let risk_file = items(&risk, &["files"]);
        declares_optional(&risk_file, "handle", "assess_risk files");
        let top_coupled = resolve(&risk, &risk_file["properties"]["top_coupled"]).clone();
        let top_coupled = top_coupled.get("items").cloned().unwrap_or(top_coupled);
        declares(resolve(&risk, &top_coupled), "assess_risk top_coupled");
        declares(
            &items(&risk, &["clustered_directories"]),
            "assess_risk clustered_directories",
        );
        let tests = schema("recommend_tests");
        declares(&items(&tests, &["coupled"]), "recommend_tests coupled");
        declares(&items(&tests, &["reachable"]), "recommend_tests reachable");
        declares_optional(
            &items(&schema("from_trace"), &["frames"]),
            "handle",
            "from_trace frames",
        );
    }

    #[test]
    fn every_tool_advertises_correct_readonly_annotation() {
        let server = CodeSageServer::new();
        let mut tools = server.tool_router.list_all();
        finalize_tools_for_listing(&mut tools);
        assert!(!tools.is_empty(), "router should expose at least one tool");
        let mut read_only_count = 0;
        let mut writer_count = 0;
        for tool in &tools {
            let ann = tool
                .annotations
                .as_ref()
                .unwrap_or_else(|| panic!("tool `{}` is missing annotations", tool.name));
            let expect_read_only = tool.name != "session";
            assert_eq!(
                ann.read_only_hint,
                Some(expect_read_only),
                "tool `{}` must advertise readOnlyHint: {expect_read_only}",
                tool.name
            );
            assert_eq!(
                ann.open_world_hint,
                Some(false),
                "tool `{}` must advertise openWorldHint: false",
                tool.name
            );
            if expect_read_only {
                read_only_count += 1;
            } else {
                writer_count += 1;
            }
        }
        assert_eq!(
            writer_count, 1,
            "session (start persists a snapshot) is the only writer"
        );
        assert_eq!(
            read_only_count,
            tools.len() - 1,
            "everything else stays read-only"
        );
    }
}
