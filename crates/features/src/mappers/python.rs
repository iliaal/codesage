//! Python project, script, HTTP-route, and pytest-suite feature mapping.

use std::collections::BTreeSet;
use std::path::PathBuf;

use anyhow::Result;
use codesage_protocol::{FeatureConfidence, FeatureKind, Language};
use regex::Regex;

use crate::mappers::shared::{
    AUTH_SENSITIVE_TAG, SOURCE_FILE_CAP, collect_source_files, is_safe_dir, is_safe_file,
    route_is_auth_sensitive, strip_line_comments,
};
use crate::mappers::types::{FeatureMapper, FeatureSeed, MapperContext, SeedFile, SeedTest};

mod django;
mod prefixes;

/// Read a TOML-like section through the next header, without unsupported regex look-around.
fn extract_section(body: &str, section: &str) -> Option<String> {
    let header = format!("[{section}]");
    let mut lines = body.lines();
    let mut in_section = false;
    let mut out = String::new();
    for line in lines.by_ref() {
        let trimmed = line.trim();
        if !in_section {
            if trimmed == header {
                in_section = true;
            }
            continue;
        }
        if trimmed.starts_with('[') && trimmed.ends_with(']') {
            break;
        }
        out.push_str(line);
        out.push('\n');
    }
    if in_section { Some(out) } else { None }
}

pub struct PythonMapper;

impl FeatureMapper for PythonMapper {
    fn name(&self) -> &'static str {
        "python"
    }
    fn map(&self, ctx: &MapperContext) -> Result<Vec<FeatureSeed>> {
        let mut seeds: Vec<FeatureSeed> = Vec::new();
        let pyproject_raw = read_pyproject(ctx);
        let test_cmd = detect_python_test_command(ctx.root, pyproject_raw.as_deref());
        seeds.extend(python_project_seed(
            ctx,
            pyproject_raw.as_deref(),
            test_cmd.as_deref(),
        )?);
        seeds.extend(pyproject_scripts(ctx, pyproject_raw.as_deref())?);
        seeds.extend(pyproject_poetry_scripts(ctx, pyproject_raw.as_deref())?);
        seeds.extend(setup_py_entry_points(ctx)?);
        seeds.extend(setup_cfg_entry_points(ctx)?);
        // Share one bounded source scan across the four detectors.
        let py_files = collect_python_source_files(ctx);
        seeds.extend(main_guard_modules(&py_files)?);
        seeds.extend(flask_routes(&py_files)?);
        seeds.extend(fastapi_routes(&py_files)?);
        seeds.extend(django_routes(&py_files)?);
        seeds.extend(pytest_test_suites(ctx, test_cmd.as_deref())?);
        seeds.retain(|s| ctx.allowed(&s.entry_path));
        Ok(seeds)
    }
}

fn read_pyproject(ctx: &MapperContext) -> Option<String> {
    let path = ctx.root.join("pyproject.toml");
    if !is_safe_file(ctx.root, &path) || !ctx.allowed("pyproject.toml") {
        return None;
    }
    ctx.read_source_file(&path)
}

/// Prefer uv, Poetry, or PDM only with a lockfile; tool metadata alone is ambiguous.
/// Otherwise use pytest when a Python manifest exists.
fn detect_python_test_command(root: &std::path::Path, pyproject: Option<&str>) -> Option<String> {
    let probe_lock = |name: &str| -> bool { is_safe_file(root, &root.join(name)) };
    if probe_lock("uv.lock") {
        return Some("uv run pytest".to_string());
    }
    if probe_lock("poetry.lock") {
        return Some("poetry run pytest".to_string());
    }
    if probe_lock("pdm.lock") {
        return Some("pdm run pytest".to_string());
    }
    // Hatch has no lockfile signal; its projects use the pytest fallback.
    if pyproject.is_some()
        || is_safe_file(root, &root.join("setup.py"))
        || is_safe_file(root, &root.join("setup.cfg"))
        || is_safe_file(root, &root.join("requirements.txt"))
    {
        return Some("pytest".to_string());
    }
    None
}

/// Give Python source files a project owner even without script entrypoints.
fn python_project_seed(
    ctx: &MapperContext,
    pyproject: Option<&str>,
    test_cmd: Option<&str>,
) -> Result<Vec<FeatureSeed>> {
    let root = ctx.root;
    let manifest = [
        "pyproject.toml",
        "setup.py",
        "setup.cfg",
        "requirements.txt",
    ]
    .into_iter()
    .find(|name| is_safe_file(root, &root.join(name)));
    let Some(manifest) = manifest else {
        return Ok(Vec::new());
    };
    let project_name = pyproject_project_name(pyproject).unwrap_or_else(|| {
        root.file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("python-project")
            .to_string()
    });
    let mut context_files = vec![SeedFile {
        path: manifest.to_string(),
        reason: "package manifest".to_string(),
    }];
    for extra in ["README.md", "AGENTS.md"] {
        if is_safe_file(root, &root.join(extra)) {
            context_files.push(SeedFile {
                path: extra.to_string(),
                reason: "project context".to_string(),
            });
        }
    }
    // File-to-feature lookup matches exact paths, so attach source files explicitly.
    let project_files = python_project_source_files(ctx);
    // SeedTest paths become Test-role files. Leave tests empty for nearby discovery;
    // the manifest is not a test merely because it declares a test command.
    let mut owned_files = vec![SeedFile {
        path: manifest.to_string(),
        reason: "package manifest".to_string(),
    }];
    for path in project_files {
        if path == manifest {
            continue;
        }
        owned_files.push(SeedFile {
            path,
            reason: "project source".to_string(),
        });
    }
    Ok(vec![FeatureSeed {
        summary: match test_cmd {
            Some(cmd) => format!("Python project rooted at {manifest} (test: `{cmd}`)"),
            None => format!("Python project rooted at {manifest}"),
        },
        source: "python-project",
        entry_symbol: Some(project_name.clone()),
        // entry_command affects feature IDs; changing test runners must not change identity.
        test_command: test_cmd.map(String::from),
        tags: vec!["python".to_string(), "package".to_string()],
        owned_files,
        context_files,
        test_prefixes: vec!["tests".to_string(), "test".to_string()],
        ..FeatureSeed::new(
            FeatureKind::Library,
            Language::Python,
            format!("Python project `{project_name}`"),
            manifest,
        )
    }])
}

/// Walk the project's source roots and collect `.py` files (cap 2_000 to keep
/// the routing-only `feature_files` rows bounded). Honors `.gitignore` and
/// `[index].exclude_patterns` via `walk_files`. Skips generated stubs
/// (`*_pb2.py`, `*.gen.py`) and test/fixture files, which land on the
/// `python-test-suite` feature instead.
fn python_project_source_files(ctx: &MapperContext) -> Vec<String> {
    let root = ctx.root;
    let scan_dirs: Vec<PathBuf> = ["src", "lib"]
        .into_iter()
        .map(|d| root.join(d))
        .filter(|d| is_safe_dir(root, d))
        .collect();
    let (scan_dirs, walk_cap) = if scan_dirs.is_empty() {
        (vec![root.to_path_buf()], 10_000)
    } else {
        (scan_dirs, 5_000)
    };
    collect_source_files(
        ctx,
        &scan_dirs,
        walk_cap,
        |rel| rel.ends_with(".py"),
        |rel| {
            // Test helpers and fixtures belong to test suites, not project-owned source.
            crate::nearby_tests::is_test_file(rel, Language::Python)
                || rel.ends_with("_pb2.py")
                || rel.ends_with(".gen.py")
        },
        SOURCE_FILE_CAP,
    )
}

fn pyproject_project_name(pyproject: Option<&str>) -> Option<String> {
    let raw = pyproject?;
    let body = strip_line_comments(raw, '#');
    let project_body = extract_section(&body, "project")?;
    let re = Regex::new(r#"(?m)^\s*name\s*=\s*(?:"([^"]+)"|'([^']+)')"#).ok()?;
    re.captures(&project_body)
        .and_then(|c| c.get(1).or_else(|| c.get(2)))
        .map(|m| m.as_str().to_string())
}

fn pyproject_scripts(ctx: &MapperContext, pyproject: Option<&str>) -> Result<Vec<FeatureSeed>> {
    pyproject_scripts_section(
        ctx,
        pyproject,
        "project.scripts",
        "pyproject-script",
        |name| format!("Python script `{name}`"),
    )
}

fn pyproject_poetry_scripts(
    ctx: &MapperContext,
    pyproject: Option<&str>,
) -> Result<Vec<FeatureSeed>> {
    pyproject_scripts_section(
        ctx,
        pyproject,
        "tool.poetry.scripts",
        "pyproject-poetry-script",
        |name| format!("Python script `{name}` (poetry)"),
    )
}

fn pyproject_scripts_section(
    ctx: &MapperContext,
    pyproject: Option<&str>,
    section: &str,
    source: &'static str,
    title_for: impl Fn(&str) -> String,
) -> Result<Vec<FeatureSeed>> {
    let mut out = Vec::new();
    let Some(raw) = pyproject else {
        return Ok(out);
    };
    let body = strip_line_comments(raw, '#');
    let Some(scripts_body) = extract_section(&body, section) else {
        return Ok(out);
    };
    let line_re = Regex::new(r#"(?m)^\s*([A-Za-z_][\w\-]*)\s*=\s*(?:"([^"]+)"|'([^']+)')"#)?;
    for cap in line_re.captures_iter(&scripts_body) {
        let name = cap
            .get(1)
            .map(|m| m.as_str().to_string())
            .unwrap_or_default();
        let target = cap
            .get(2)
            .or_else(|| cap.get(3))
            .map(|m| m.as_str().to_string())
            .unwrap_or_default();
        if name.is_empty() {
            continue;
        }
        // Anchor resolved scripts to their source so file-to-feature lookup can find them.
        let module = target.split(':').next().unwrap_or(&target).to_string();
        let resolved = resolve_script_module_path(ctx, &module);
        let entry_path = resolved
            .clone()
            .unwrap_or_else(|| "pyproject.toml".to_string());
        out.push(FeatureSeed {
            summary: format!("pyproject.toml `[{section}]` entry `{name} = \"{target}\"`"),
            source,
            confidence: FeatureConfidence::High,
            entry_symbol: Some(module),
            entry_command: Some(name.clone()),
            tags: vec!["python".to_string(), "cli".to_string()],
            context_files: vec![SeedFile {
                path: "pyproject.toml".to_string(),
                reason: "package manifest".to_string(),
            }],
            test_prefixes: vec!["tests".to_string()],
            ..FeatureSeed::new(
                FeatureKind::CliCommand,
                Language::Python,
                title_for(&name),
                entry_path,
            )
        });
    }
    Ok(out)
}

fn setup_py_entry_points(ctx: &MapperContext) -> Result<Vec<FeatureSeed>> {
    let root = ctx.root;
    let mut out = Vec::new();
    let path = root.join("setup.py");
    if !is_safe_file(root, &path) || !ctx.allowed("setup.py") {
        return Ok(out);
    }
    let Some(raw) = ctx.read_source_file(&path) else {
        return Ok(out);
    };
    let console_re = Regex::new(r#"(?ms)['"]console_scripts['"]\s*:\s*\[([^\]]*)\]"#)?;
    let Some(cap) = console_re.captures(&raw) else {
        return Ok(out);
    };
    let body = cap.get(1).map(|m| m.as_str()).unwrap_or_default();
    let entry_re = Regex::new(r#"['"]([\w\-]+)\s*=\s*([\w\.\:]+)['"]"#)?;
    for cap in entry_re.captures_iter(body) {
        let name = cap
            .get(1)
            .map(|m| m.as_str().to_string())
            .unwrap_or_default();
        let target = cap
            .get(2)
            .map(|m| m.as_str().to_string())
            .unwrap_or_default();
        if name.is_empty() {
            continue;
        }
        let module = target.split(':').next().unwrap_or(&target).to_string();
        let resolved = resolve_script_module_path(ctx, &module);
        let entry_path = resolved.clone().unwrap_or_else(|| "setup.py".to_string());
        out.push(FeatureSeed {
            summary: format!("setup.py console_scripts entry `{name}={target}`"),
            source: "setup-py-script",
            confidence: FeatureConfidence::High,
            entry_symbol: Some(module),
            entry_command: Some(name.clone()),
            tags: vec!["python".to_string(), "cli".to_string()],
            context_files: vec![SeedFile {
                path: "setup.py".to_string(),
                reason: "package manifest".to_string(),
            }],
            test_prefixes: vec!["tests".to_string()],
            ..FeatureSeed::new(
                FeatureKind::CliCommand,
                Language::Python,
                format!("Python script `{name}` (setup.py)"),
                entry_path,
            )
        });
    }
    Ok(out)
}

/// setup.cfg stores console_scripts as an INI multiline `name = module:fn` value.
fn setup_cfg_entry_points(ctx: &MapperContext) -> Result<Vec<FeatureSeed>> {
    let root = ctx.root;
    let mut out = Vec::new();
    let path = root.join("setup.cfg");
    if !is_safe_file(root, &path) || !ctx.allowed("setup.cfg") {
        return Ok(out);
    }
    let Some(raw) = ctx.read_source_file(&path) else {
        return Ok(out);
    };
    let body = strip_line_comments(&raw, '#');
    let Some(entry_points) = extract_section(&body, "options.entry_points") else {
        return Ok(out);
    };
    let Some(block) = extract_ini_multiline_value(&entry_points, "console_scripts") else {
        return Ok(out);
    };
    let entry_re = Regex::new(r"(?m)^\s*([A-Za-z_][\w\-]*)\s*=\s*([^\s].*?)\s*$")?;
    for cap in entry_re.captures_iter(&block) {
        let name = cap
            .get(1)
            .map(|m| m.as_str().to_string())
            .unwrap_or_default();
        let target = cap
            .get(2)
            .map(|m| m.as_str().to_string())
            .unwrap_or_default();
        if name.is_empty() || target.is_empty() {
            continue;
        }
        let module = target.split(':').next().unwrap_or(&target).to_string();
        let resolved = resolve_script_module_path(ctx, &module);
        let entry_path = resolved.clone().unwrap_or_else(|| "setup.cfg".to_string());
        out.push(FeatureSeed {
            summary: format!(
                "setup.cfg `[options.entry_points] console_scripts` entry `{name} = {target}`"
            ),
            source: "setup-cfg-script",
            confidence: FeatureConfidence::High,
            entry_symbol: Some(module),
            entry_command: Some(name.clone()),
            tags: vec!["python".to_string(), "cli".to_string()],
            context_files: vec![SeedFile {
                path: "setup.cfg".to_string(),
                reason: "package manifest".to_string(),
            }],
            test_prefixes: vec!["tests".to_string()],
            ..FeatureSeed::new(
                FeatureKind::CliCommand,
                Language::Python,
                format!("Python script `{name}` (setup.cfg)"),
                entry_path,
            )
        });
    }
    Ok(out)
}

/// INI-style multi-line value extractor: returns the body of `<key> = …`
/// in `section_body`, joining indented continuation lines. Stops at the
/// next unindented key or section header.
fn extract_ini_multiline_value(section_body: &str, key: &str) -> Option<String> {
    let mut lines = section_body.lines();
    let mut out = String::new();
    let mut in_value = false;
    let prefix = key.to_string();
    for line in lines.by_ref() {
        let trimmed_left = line.trim_start();
        if !in_value {
            if trimmed_left.starts_with(&prefix) {
                let rest = trimmed_left.trim_start_matches(&prefix).trim_start();
                if let Some(after_eq) = rest.strip_prefix('=') {
                    in_value = true;
                    let first = after_eq.trim();
                    if !first.is_empty() {
                        out.push_str(first);
                        out.push('\n');
                    }
                }
            }
            continue;
        }
        if line.is_empty() {
            continue;
        }
        if line.starts_with([' ', '\t']) {
            out.push_str(line.trim());
            out.push('\n');
        } else {
            break;
        }
    }
    if in_value { Some(out) } else { None }
}

/// Convert a dotted module path (`acme.cli`) into a repo-relative file
/// path (`acme/cli.py` or `src/acme/cli.py` or `acme/__init__.py`).
/// Falls back to `None` when no candidate resolves to an existing file
/// or every candidate is filtered out by `[index].exclude_patterns`.
/// Callers should then record the manifest as `entry_path` so the seed
/// still emits.
fn resolve_script_module_path(ctx: &MapperContext, module: &str) -> Option<String> {
    let root = ctx.root;
    let parts: Vec<&str> = module.split('.').filter(|s| !s.is_empty()).collect();
    if parts.is_empty() {
        return None;
    }
    let joined = parts.join("/");
    // Prefer root modules over packages, then try the src layout.
    let candidates = [
        format!("{joined}.py"),
        format!("{joined}/__init__.py"),
        format!("src/{joined}.py"),
        format!("src/{joined}/__init__.py"),
    ];
    for rel in candidates {
        let abs = root.join(&rel);
        if !is_safe_file(root, &abs) {
            continue;
        }
        if !ctx.allowed(&rel) {
            continue;
        }
        return Some(rel);
    }
    None
}

/// Shared bounded source read for the main-guard and framework scanners.
struct PyFile {
    rel: String,
    contents: String,
}

fn collect_python_source_files(ctx: &MapperContext) -> Vec<PyFile> {
    let root = ctx.root;
    let mut out = Vec::new();
    for rel in ctx.walk_files_matching(root, 30_000, |rel| rel.ends_with(".py")) {
        let abs = root.join(&rel);
        if let Some(contents) = ctx.read_source_file(&abs) {
            out.push(PyFile { rel, contents });
        }
    }
    out
}

fn main_guard_modules(files: &[PyFile]) -> Result<Vec<FeatureSeed>> {
    use codesage_protocol::FileCategory;
    let mut out = Vec::new();
    let guard_re = Regex::new(r#"(?m)^if\s+__name__\s*==\s*['"]__main__['"]"#)?;
    for f in files {
        let rel = &f.rel;
        // Main guards in test files are test runners, not CLI commands.
        if matches!(FileCategory::classify(rel), FileCategory::Test) {
            continue;
        }
        if !guard_re.is_match(&f.contents) {
            continue;
        }
        let stem = rel
            .rsplit('/')
            .next()
            .and_then(|name| name.strip_suffix(".py"))
            .unwrap_or("script");
        out.push(FeatureSeed {
            summary: format!("Top-level `if __name__ == \"__main__\":` at {rel}"),
            source: "python-main-guard",
            entry_symbol: Some("__main__".to_string()),
            entry_command: Some(stem.to_string()),
            tags: vec!["python".to_string(), "cli".to_string()],
            ..FeatureSeed::new(
                FeatureKind::CliCommand,
                Language::Python,
                format!("Python module `{stem}` (__main__)"),
                rel.clone(),
            )
        });
    }
    Ok(out)
}

/// Map literal Flask/Blueprint routes, defaulting to GET when methods are absent
/// or unparseable. Blueprint registrations in other files remain unresolved.
fn flask_routes(files: &[PyFile]) -> Result<Vec<FeatureSeed>> {
    python_framework_routes(files, PythonFramework::Flask)
}

/// Map literal FastAPI/APIRouter routes; api_route needs parseable explicit methods.
/// include_router mount prefixes are not expanded.
fn fastapi_routes(files: &[PyFile]) -> Result<Vec<FeatureSeed>> {
    python_framework_routes(files, PythonFramework::FastApi)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PythonFramework {
    Flask,
    FastApi,
}

impl PythonFramework {
    fn source(self) -> &'static str {
        match self {
            Self::Flask => "flask-route",
            Self::FastApi => "fastapi-route",
        }
    }
    fn label(self) -> &'static str {
        match self {
            Self::Flask => "Flask",
            Self::FastApi => "FastAPI",
        }
    }
    fn tag(self) -> &'static str {
        match self {
            Self::Flask => "framework:flask",
            Self::FastApi => "framework:fastapi",
        }
    }
    fn import_token(self) -> &'static str {
        match self {
            Self::Flask => "flask",
            Self::FastApi => "fastapi",
        }
    }
    /// Method tokens accepted on `@<recv>.<token>(`. `api_route` and
    /// `route` are variadic and pull their methods from a `methods=`
    /// kwarg; the per-HTTP-verb tokens encode their method directly.
    fn method_tokens(self) -> &'static [&'static str] {
        match self {
            Self::Flask => &["route"],
            Self::FastApi => &[
                "api_route",
                "get",
                "post",
                "put",
                "patch",
                "delete",
                "options",
                "head",
                "trace",
            ],
        }
    }
}

fn python_framework_routes(
    files: &[PyFile],
    framework: PythonFramework,
) -> Result<Vec<FeatureSeed>> {
    let mut out = Vec::new();
    let ctor_pattern: &str = match framework {
        PythonFramework::Flask => {
            r"(?m)^[ \t]*([A-Za-z_][\w]*)\s*=\s*(?:flask\s*\.\s*)?(Flask|Blueprint)\s*\("
        }
        PythonFramework::FastApi => {
            r"(?m)^[ \t]*([A-Za-z_][\w]*)\s*=\s*(?:fastapi\s*\.\s*)?(FastAPI|APIRouter)\s*\("
        }
    };
    let ctor_re = Regex::new(ctor_pattern)?;
    let import_re = Regex::new(&format!(
        r"(?m)^\s*(?:from\s+{name}(?:\s|\.)|import\s+{name}\b)",
        name = framework.import_token()
    ))?;

    for f in files {
        let raw = &f.contents;
        if !raw.contains(framework.import_token()) {
            continue;
        }
        let source = prefixes::route_source(raw);
        if !import_re.is_match(&source) {
            continue;
        }
        let receivers = prefixes::receivers(&source, &ctor_re, framework)?;
        if receivers.is_empty() {
            continue;
        }
        let mut emitted: BTreeSet<(String, String)> = BTreeSet::new();
        for recv in &receivers {
            emit_python_routes_for(&source, &f.rel, recv, framework, &mut emitted, &mut out)?;
        }
    }
    Ok(out)
}

/// Stacked route decorators await the same handler definition.
struct PendingDecorator {
    path: String,
    methods: Vec<String>,
}

/// Accumulate multiline and stacked decorators until the handler definition.
/// Blank lines, comments, and unrelated decorators preserve pending routes.
fn emit_python_routes_for(
    source: &str,
    rel: &str,
    recv: &prefixes::Receiver,
    framework: PythonFramework,
    emitted: &mut BTreeSet<(String, String)>,
    out: &mut Vec<FeatureSeed>,
) -> Result<()> {
    let start_re = build_decorator_start_re(&recv.name, framework)?;
    let decorator_re = build_decorator_extract_re(&recv.name, framework)?;
    let def_re = python_def_re();

    let mut pending: Vec<PendingDecorator> = Vec::new();
    let mut buf: Option<(String, i32)> = None;
    // Parentheses still open in an unrelated decorator below a pending route.
    let mut other_depth = 0i32;

    for line in source.split('\n') {
        if other_depth > 0 {
            other_depth += paren_delta(line);
            continue;
        }
        if let Some((accum, depth)) = buf.as_mut() {
            accum.push(' ');
            accum.push_str(line.trim());
            *depth += paren_delta(line);
            if *depth <= 0 {
                let full = std::mem::take(accum);
                buf = None;
                if let Some(p) = parse_decorator(&full, &decorator_re, framework) {
                    pending.push(p);
                }
            }
            continue;
        }
        if start_re.is_match(line) {
            let delta = paren_delta(line);
            if delta <= 0 {
                if let Some(p) = parse_decorator(line, &decorator_re, framework) {
                    pending.push(p);
                }
            } else {
                buf = Some((line.to_string(), delta));
            }
            continue;
        }
        if let Some(fn_name) = def_re
            .captures(line)
            .and_then(|c| c.get(1).map(|m| m.as_str().to_string()))
        {
            let mut ctx = RouteEmitCtx {
                out,
                emitted,
                rel,
                recv: &recv.name,
                framework,
            };
            for p in pending.drain(..) {
                for method in &p.methods {
                    for prefix in &recv.prefixes {
                        let path = prefixes::join_route(framework, prefix, &p.path);
                        push_python_route_seed(&mut ctx, method, &path, Some(&fn_name));
                    }
                }
            }
            continue;
        }
        let trimmed = line.trim_start();
        if pending.is_empty() || trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if trimmed.starts_with('@') {
            other_depth = paren_delta(line);
        } else {
            pending.clear();
        }
    }
    Ok(())
}

fn build_decorator_start_re(recv: &str, framework: PythonFramework) -> Result<Regex> {
    let methods = framework.method_tokens().join("|");
    Ok(Regex::new(&format!(
        r"^\s*@\s*{recv}\s*\.\s*(?:{methods})\s*\(",
        recv = regex::escape(recv),
    ))?)
}

fn build_decorator_extract_re(recv: &str, framework: PythonFramework) -> Result<Regex> {
    let methods = framework.method_tokens().join("|");
    Ok(Regex::new(&format!(
        r#"@\s*{recv}\s*\.\s*({methods})\s*\((.*)"#,
        recv = regex::escape(recv),
    ))?)
}

fn python_def_re() -> Regex {
    Regex::new(r"^\s*(?:async\s+)?def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(").expect("static regex")
}

fn parse_decorator(
    full: &str,
    decorator_re: &Regex,
    framework: PythonFramework,
) -> Option<PendingDecorator> {
    let caps = decorator_re.captures(full)?;
    let method_token = caps.get(1)?.as_str().to_string();
    let tail = caps.get(2)?.as_str();
    let args = split_top_level_args(tail.trim().strip_suffix(')')?.trim());
    let first = args.first()?.trim();
    let path_arg = first
        .strip_prefix("path")
        .and_then(|s| s.trim_start().strip_prefix('='));
    let path = prefixes::string_literal(path_arg.unwrap_or(first))?;
    let rest = args.get(1..).unwrap_or_default();
    let methods = match method_token.as_str() {
        // Flask `route` defaults to GET when no `methods=` kwarg is supplied.
        "route" => parse_methods_kwarg(rest).unwrap_or_else(|| vec!["GET".to_string()]),
        // Require explicit parseable methods for api_route; do not infer a method set.
        "api_route" => parse_methods_kwarg(rest)?,
        verb => vec![verb.to_uppercase()],
    };
    if methods.is_empty() {
        return None;
    }
    let _ = framework;
    Some(PendingDecorator { path, methods })
}

/// Parse `methods=[...]`, `methods=(...)`, or `methods={...}` out of a
/// decorator's arguments. Quoted method tokens are extracted and
/// upper-cased. Returns `None` when the kwarg is absent or the literal
/// can't be matched (e.g. `methods=ALLOWED_METHODS` referencing a name).
fn parse_methods_kwarg(args: &[String]) -> Option<Vec<String>> {
    let value = prefixes::keyword(args, "methods")?;
    let end = find_balanced_close(value.as_bytes(), 0)?;
    let inner = &value[1..end];
    let token_re = Regex::new(r#"['"]\s*([A-Za-z]+)\s*['"]"#).ok()?;
    let mut methods: Vec<String> = token_re
        .captures_iter(inner)
        .filter_map(|c| c.get(1).map(|m| m.as_str().to_uppercase()))
        .collect();
    if methods.is_empty() {
        return None;
    }
    let mut seen: BTreeSet<String> = BTreeSet::new();
    methods.retain(|m| seen.insert(m.clone()));
    Some(methods)
}

/// Net parenthesis depth outside strings, for multiline decorator accumulation.
fn paren_delta(line: &str) -> i32 {
    let mut delta = 0i32;
    let mut quote: Option<char> = None;
    let mut escaped = false;
    for c in line.chars() {
        if let Some(q) = quote {
            if escaped {
                escaped = false;
            } else if c == '\\' {
                escaped = true;
            } else if c == q {
                quote = None;
            }
            continue;
        }
        if c == '"' || c == '\'' {
            quote = Some(c);
        } else if c == '(' {
            delta += 1;
        } else if c == ')' {
            delta -= 1;
        }
    }
    delta
}

struct RouteEmitCtx<'a> {
    out: &'a mut Vec<FeatureSeed>,
    emitted: &'a mut BTreeSet<(String, String)>,
    rel: &'a str,
    recv: &'a str,
    framework: PythonFramework,
}

fn push_python_route_seed(
    ctx: &mut RouteEmitCtx<'_>,
    method: &str,
    path: &str,
    fn_name: Option<&str>,
) {
    let key = (method.to_string(), path.to_string());
    if !ctx.emitted.insert(key.clone()) {
        return;
    }
    let route_label = format!("{method} {path}");
    let summary = match fn_name {
        Some(name) => format!(
            "{} route {} declared in {} (receiver `{}`, handler `{}`)",
            ctx.framework.label(),
            route_label,
            ctx.rel,
            ctx.recv,
            name,
        ),
        None => format!(
            "{} route {} declared in {} (receiver `{}`)",
            ctx.framework.label(),
            route_label,
            ctx.rel,
            ctx.recv,
        ),
    };
    let mut tags = vec![
        "python".to_string(),
        ctx.framework.tag().to_string(),
        "route".to_string(),
    ];
    if route_is_auth_sensitive(method, path) {
        tags.push(AUTH_SENSITIVE_TAG.to_string());
    }
    ctx.out.push(FeatureSeed {
        summary,
        source: ctx.framework.source(),
        confidence: FeatureConfidence::High,
        entry_symbol: fn_name.map(String::from),
        entry_route: Some(route_label.clone()),
        tags,
        test_prefixes: vec!["tests".to_string()],
        ..FeatureSeed::new(
            FeatureKind::Route,
            Language::Python,
            format!("{} route `{}`", ctx.framework.label(), route_label),
            ctx.rel,
        )
    });
}

fn django_routes(files: &[PyFile]) -> Result<Vec<FeatureSeed>> {
    django::routes(files)
}

fn push_django_route_seed(
    out: &mut Vec<FeatureSeed>,
    rel: &str,
    route: &str,
    symbol: Option<&str>,
) {
    let summary = match symbol {
        Some(s) => format!("Django route {route} handled by `{s}` declared in {rel}"),
        None => format!("Django route {route} declared in {rel}"),
    };
    let mut tags = vec![
        "python".to_string(),
        "framework:django".to_string(),
        "route".to_string(),
    ];
    if route_is_auth_sensitive("", route) {
        tags.push(AUTH_SENSITIVE_TAG.to_string());
    }
    out.push(FeatureSeed {
        summary,
        source: "django-route",
        confidence: FeatureConfidence::High,
        entry_symbol: symbol.map(String::from),
        entry_route: Some(route.to_string()),
        tags,
        test_prefixes: vec!["tests".to_string()],
        ..FeatureSeed::new(
            FeatureKind::Route,
            Language::Python,
            format!("Django route `{route}`"),
            rel,
        )
    });
}

/// Extract the inner text of every `urlpatterns = [ … ]` (or `+= [ … ]`)
/// list literal in a source file. The opening `[` must sit on the same
/// line as the assignment; the matching `]` is found with bracket balance
/// that skips string literals (so a `]` inside a regex pattern string does
/// not close the list early).
fn django_urlpatterns_bodies(source: &str) -> Vec<String> {
    let re = match Regex::new(r"(?m)^\s*urlpatterns\s*\+?=\s*\[") {
        Ok(re) => re,
        Err(_) => return Vec::new(),
    };
    let bytes = source.as_bytes();
    let mut out = Vec::new();
    for m in re.find_iter(source) {
        let open_idx = m.end() - 1;
        if bytes.get(open_idx) != Some(&b'[') {
            continue;
        }
        if let Some(close) = find_balanced_close(bytes, open_idx) {
            out.push(source[open_idx + 1..close].to_string());
        }
    }
    out
}

/// Strip Django `path()` converter prefixes: `<int:year>` → `<year>`,
/// `<slug:title>` → `<title>`, while a bare `<year>` is left intact.
fn strip_django_converters(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '<' {
            let mut inner = String::new();
            for d in chars.by_ref() {
                if d == '>' {
                    break;
                }
                inner.push(d);
            }
            let name = inner.rsplit(':').next().unwrap_or(&inner);
            out.push('<');
            out.push_str(name);
            out.push('>');
        } else {
            out.push(c);
        }
    }
    out
}

/// Normalize a `re_path()` / `url()` regex into a readable path: drop the
/// `^`/`$` anchors, rewrite named capture groups `(?P<name>…)` to `<name>`,
/// and unescape `\/` and `\.`. Best-effort: remaining regex metacharacters
/// are left as-is rather than guessed at.
fn normalize_django_regex_route(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    let no_caret = trimmed.strip_prefix('^').unwrap_or(trimmed);
    let no_anchor = no_caret.strip_suffix('$').unwrap_or(no_caret);
    let groups = convert_django_named_groups(no_anchor);
    let unescaped = groups.replace("\\/", "/").replace("\\.", ".");
    Some(ensure_leading_slash(&unescaped))
}

/// Rewrite each `(?P<name>pattern)` named capture group to `<name>`,
/// discarding the inner pattern. Matching parens are found with bracket
/// balance so nested groups collapse correctly.
fn convert_django_named_groups(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = String::new();
    let mut i = 0;
    while i < bytes.len() {
        if s[i..].starts_with("(?P<")
            && let Some(gt) = s[i + 4..].find('>')
            && let Some(close) = find_balanced_close(bytes, i)
        {
            let name = &s[i + 4..i + 4 + gt];
            out.push('<');
            out.push_str(name);
            out.push('>');
            i = close + 1;
            continue;
        }
        let len = utf8_char_len(bytes[i]);
        out.push_str(&s[i..i + len]);
        i += len;
    }
    out
}

/// Map views.foo to foo, Class.as_view() to Class and a wrapper call such as
/// login_required(views.foo) to its first argument. Invalid identifiers and
/// attribute URLconf mounts (e.g. admin.site.urls) produce no handler symbol.
fn django_view_symbol(raw: &str) -> Option<String> {
    if let Some(mut open) = raw.find('(')
        && !raw[..open].trim_end().ends_with(".as_view")
    {
        let mut close = find_balanced_close(raw.as_bytes(), open)?;
        // `cache_page(60)(views.foo)` wraps the view in the last call.
        while raw[close + 1..].trim_start().starts_with('(') {
            open = close + 1 + raw[close + 1..].find('(')?;
            close = find_balanced_close(raw.as_bytes(), open)?;
        }
        let args = split_top_level_args(&raw[open + 1..close]);
        return django_view_symbol(args.first()?);
    }
    let head = raw.split('(').next().unwrap_or(raw).trim();
    if !head.contains("()") && head.ends_with(".urls") && head.matches('.').count() >= 1 {
        return None;
    }
    let head = head.strip_suffix(".as_view").unwrap_or(head);
    let last = head.rsplit('.').next().unwrap_or(head).trim();
    if last.is_empty() {
        return None;
    }
    let mut cs = last.chars();
    let first_ok = cs.next().is_some_and(|c| c.is_alphabetic() || c == '_');
    let rest_ok = last.chars().all(|c| c.is_alphanumeric() || c == '_');
    if first_ok && rest_ok {
        Some(last.to_string())
    } else {
        None
    }
}

/// Split a call's argument string on top-level commas, respecting string
/// literals and nested `()`/`[]`/`{}`. Each returned element is trimmed.
fn split_top_level_args(args: &str) -> Vec<String> {
    let bytes = args.as_bytes();
    let mut parts = Vec::new();
    let mut depth = 0i32;
    let mut quote: Option<u8> = None;
    let mut escaped = false;
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let c = bytes[i];
        if let Some(q) = quote {
            if escaped {
                escaped = false;
            } else if c == b'\\' {
                escaped = true;
            } else if c == q {
                quote = None;
            }
        } else {
            match c {
                b'"' | b'\'' => quote = Some(c),
                b'(' | b'[' | b'{' => depth += 1,
                b')' | b']' | b'}' => depth -= 1,
                b',' if depth == 0 => {
                    parts.push(args[start..i].trim().to_string());
                    start = i + 1;
                }
                _ => {}
            }
        }
        i += 1;
    }
    let last = args[start..].trim();
    if !last.is_empty() {
        parts.push(last.to_string());
    }
    parts
}

/// Find the index of the bracket that closes the one at `open_idx`,
/// skipping `'…'` / `"…"` string literals. Works for `(`, `[`, `{`.
fn find_balanced_close(bytes: &[u8], open_idx: usize) -> Option<usize> {
    let open = *bytes.get(open_idx)?;
    let close = match open {
        b'(' => b')',
        b'[' => b']',
        b'{' => b'}',
        _ => return None,
    };
    let mut depth = 0i32;
    let mut quote: Option<u8> = None;
    let mut escaped = false;
    let mut i = open_idx;
    while i < bytes.len() {
        let c = bytes[i];
        if let Some(q) = quote {
            if escaped {
                escaped = false;
            } else if c == b'\\' {
                escaped = true;
            } else if c == q {
                quote = None;
            }
        } else if c == b'"' || c == b'\'' {
            quote = Some(c);
        } else if c == open {
            depth += 1;
        } else if c == close {
            depth -= 1;
            if depth == 0 {
                return Some(i);
            }
        }
        i += 1;
    }
    None
}

/// Width in bytes of the UTF-8 sequence starting with `b` (falls back to 1
/// for stray continuation bytes so the caller always advances).
fn utf8_char_len(b: u8) -> usize {
    if b < 0x80 {
        1
    } else if b >> 5 == 0b110 {
        2
    } else if b >> 4 == 0b1110 {
        3
    } else if b >> 3 == 0b11110 {
        4
    } else {
        1
    }
}

fn ensure_leading_slash(p: &str) -> String {
    if p.starts_with('/') {
        p.to_string()
    } else {
        format!("/{p}")
    }
}

/// Scan tests/, test/, and src/ for runnable pytest files, listing at most 200
/// per suite. Group by top-level root so nested suites remain one feature.
fn pytest_test_suites(ctx: &MapperContext, test_cmd: Option<&str>) -> Result<Vec<FeatureSeed>> {
    let root = ctx.root;
    let scan_dirs = ["tests", "test", "src"];
    const PYTEST_FILE_CAP: usize = 200;
    let mut test_files: Vec<String> = Vec::new();
    for dir in scan_dirs {
        let abs = root.join(dir);
        if !is_safe_dir(root, &abs) {
            continue;
        }
        let found = ctx.walk_files_matching(&abs, 5_000, is_pytest_file);
        // The cap bounds one suite's membership list over a sorted walk, so the
        // listed files are the same on every pass and the suite itself always
        // survives; a large suite must not make every pass partial.
        if found.len() > PYTEST_FILE_CAP {
            tracing::debug!(
                suite = dir,
                found = found.len(),
                cap = PYTEST_FILE_CAP,
                "pytest suite membership capped"
            );
        }
        test_files.extend(found.into_iter().take(PYTEST_FILE_CAP));
    }
    if test_files.is_empty() {
        return Ok(Vec::new());
    }
    test_files.sort();
    test_files.dedup();

    let mut by_root: std::collections::BTreeMap<String, Vec<String>> =
        std::collections::BTreeMap::new();
    for file in test_files {
        let suite_root = file
            .split_once('/')
            .map(|(head, _)| head.to_string())
            .unwrap_or_default();
        by_root.entry(suite_root).or_default().push(file);
    }

    let mut out = Vec::new();
    for (suite_root, files) in by_root {
        let label = if suite_root.is_empty() {
            "tests".to_string()
        } else {
            suite_root.clone()
        };
        let entry = files.first().cloned().unwrap_or_else(|| label.clone());
        let tests: Vec<SeedTest> = files
            .iter()
            .map(|p| SeedTest {
                path: p.clone(),
                command: test_cmd.map(String::from),
            })
            .collect();
        let owned: Vec<SeedFile> = files
            .iter()
            .filter(|p| **p != entry)
            .map(|p| SeedFile {
                path: p.clone(),
                reason: "pytest test file".to_string(),
            })
            .collect();
        let summary = match test_cmd {
            Some(cmd) => format!(
                "Pytest suite at `{label}` ({} files, run with `{cmd}`)",
                files.len()
            ),
            None => format!("Pytest suite at `{label}` ({} files)", files.len()),
        };
        out.push(FeatureSeed {
            summary,
            source: "python-test-suite",
            confidence: FeatureConfidence::High,
            entry_symbol: Some(label.clone()),
            // Keep the runnable test command separate from command-based feature identity.
            test_command: test_cmd.map(String::from),
            tags: vec!["python".to_string(), "tests".to_string()],
            owned_files: owned,
            tests,
            test_prefixes: if suite_root.is_empty() {
                Vec::new()
            } else {
                vec![suite_root]
            },
            ..FeatureSeed::new(
                FeatureKind::TestSuite,
                Language::Python,
                format!("Python tests `{label}`"),
                entry,
            )
        });
    }
    Ok(out)
}

/// Use canonical pytest basenames, excluding fixtures and generated files.
fn is_pytest_file(rel: &str) -> bool {
    let lower = rel.to_ascii_lowercase();
    if !lower.ends_with(".py") {
        return false;
    }
    if lower.ends_with("_pb2.py") || lower.ends_with(".gen.py") {
        return false;
    }
    for segment in rel.split('/') {
        if matches!(segment, "__fixtures__" | "fixtures" | "testdata") {
            return false;
        }
    }
    crate::nearby_tests::is_python_test_basename(rel)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;
    use tempfile::tempdir;

    fn write(root: &Path, rel: &str, content: &str) {
        let p = root.join(rel);
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(p, content).unwrap();
    }

    #[test]
    fn pyproject_scripts_emits_cli_seed() {
        let dir = tempdir().unwrap();
        write(
            dir.path(),
            "pyproject.toml",
            r#"[project]
name = "acme"

[project.scripts]
acme = "acme.cli:main"
"#,
        );
        let seeds = PythonMapper
            .map(&MapperContext::for_root(dir.path()))
            .unwrap();
        let s = seeds
            .iter()
            .find(|s| s.source == "pyproject-script")
            .expect("script seed");
        assert_eq!(s.entry_command.as_deref(), Some("acme"));
        assert_eq!(s.entry_symbol.as_deref(), Some("acme.cli"));
        assert_eq!(s.entry_path, "pyproject.toml");
    }

    #[test]
    fn pyproject_script_entry_resolves_to_module_file() {
        let dir = tempdir().unwrap();
        write(
            dir.path(),
            "pyproject.toml",
            r#"[project]
name = "acme"

[project.scripts]
acme = "acme.cli:main"
"#,
        );
        write(dir.path(), "acme/cli.py", "def main(): pass\n");
        let seeds = PythonMapper
            .map(&MapperContext::for_root(dir.path()))
            .unwrap();
        let s = seeds
            .iter()
            .find(|s| s.source == "pyproject-script")
            .expect("script seed");
        assert_eq!(s.entry_path, "acme/cli.py");
        assert_eq!(s.entry_symbol.as_deref(), Some("acme.cli"));
    }

    #[test]
    fn pyproject_script_entry_resolves_src_layout() {
        let dir = tempdir().unwrap();
        write(
            dir.path(),
            "pyproject.toml",
            r#"[project]
name = "acme"

[project.scripts]
acme = "acme.cli:main"
"#,
        );
        write(dir.path(), "src/acme/cli.py", "def main(): pass\n");
        let seeds = PythonMapper
            .map(&MapperContext::for_root(dir.path()))
            .unwrap();
        let s = seeds
            .iter()
            .find(|s| s.source == "pyproject-script")
            .expect("script seed");
        assert_eq!(s.entry_path, "src/acme/cli.py");
    }

    #[test]
    fn pyproject_script_entry_resolves_package_init() {
        let dir = tempdir().unwrap();
        write(
            dir.path(),
            "pyproject.toml",
            r#"[project]
name = "acme"

[project.scripts]
acme = "acme:main"
"#,
        );
        write(dir.path(), "acme/__init__.py", "def main(): pass\n");
        let seeds = PythonMapper
            .map(&MapperContext::for_root(dir.path()))
            .unwrap();
        let s = seeds
            .iter()
            .find(|s| s.source == "pyproject-script")
            .expect("script seed");
        assert_eq!(s.entry_path, "acme/__init__.py");
    }

    #[test]
    fn pyproject_script_entry_falls_back_when_excluded() {
        let dir = tempdir().unwrap();
        write(
            dir.path(),
            "pyproject.toml",
            r#"[project]
name = "acme"

[project.scripts]
acme = "acme.cli:main"
"#,
        );
        write(dir.path(), "acme/cli.py", "def main(): pass\n");
        let mut builder = globset::GlobSetBuilder::new();
        builder.add(globset::Glob::new("acme/**").unwrap());
        let excludes = builder.build().unwrap();
        let ctx = MapperContext::with_excludes(dir.path(), Some(&excludes));
        let seeds = PythonMapper.map(&ctx).unwrap();
        let s = seeds
            .iter()
            .find(|s| s.source == "pyproject-script")
            .expect("script seed");
        assert_eq!(s.entry_path, "pyproject.toml");
    }

    #[test]
    fn main_guard_modules_detected() {
        let dir = tempdir().unwrap();
        write(
            dir.path(),
            "run.py",
            "import sys\nif __name__ == '__main__':\n    sys.exit(0)\n",
        );
        let seeds = PythonMapper
            .map(&MapperContext::for_root(dir.path()))
            .unwrap();
        assert!(seeds.iter().any(|s| s.source == "python-main-guard"));
    }

    #[test]
    fn main_guard_skips_test_files() {
        let dir = tempdir().unwrap();
        write(
            dir.path(),
            "test_foo.py",
            "if __name__ == '__main__':\n    pass\n",
        );
        write(
            dir.path(),
            "foo_test.py",
            "if __name__ == '__main__':\n    pass\n",
        );
        write(
            dir.path(),
            "tests/something.py",
            "if __name__ == '__main__':\n    pass\n",
        );
        write(
            dir.path(),
            "real_cli.py",
            "if __name__ == '__main__':\n    pass\n",
        );
        let seeds = PythonMapper
            .map(&MapperContext::for_root(dir.path()))
            .unwrap();
        let entries: Vec<&str> = seeds
            .iter()
            .filter(|s| s.source == "python-main-guard")
            .map(|s| s.entry_path.as_str())
            .collect();
        assert_eq!(
            entries,
            vec!["real_cli.py"],
            "expected only the non-test main-guard, got {:?}",
            entries
        );
    }

    #[test]
    fn setup_py_console_scripts_extracted() {
        let dir = tempdir().unwrap();
        write(
            dir.path(),
            "setup.py",
            "from setuptools import setup\nsetup(\n  name='acme',\n  entry_points={\n    'console_scripts': [\n        'acme=acme.cli:main',\n    ],\n  }\n)\n",
        );
        write(dir.path(), "acme/cli.py", "def main(): pass\n");
        let seeds = PythonMapper
            .map(&MapperContext::for_root(dir.path()))
            .unwrap();
        let s = seeds
            .iter()
            .find(|s| s.source == "setup-py-script")
            .expect("setup-py seed");
        assert_eq!(s.entry_command.as_deref(), Some("acme"));
        assert_eq!(s.entry_path, "acme/cli.py");
    }

    #[test]
    fn python_project_seed_emitted_with_pyproject() {
        let dir = tempdir().unwrap();
        write(
            dir.path(),
            "pyproject.toml",
            r#"[project]
name = "acme"
"#,
        );
        let seeds = PythonMapper
            .map(&MapperContext::for_root(dir.path()))
            .unwrap();
        let s = seeds
            .iter()
            .find(|s| s.source == "python-project")
            .expect("python-project seed");
        assert_eq!(s.entry_symbol.as_deref(), Some("acme"));
        assert_eq!(s.entry_path, "pyproject.toml");
        assert_eq!(s.kind, FeatureKind::Library);
    }

    #[test]
    fn python_project_seed_falls_back_to_setup_py() {
        let dir = tempdir().unwrap();
        write(
            dir.path(),
            "setup.py",
            "from setuptools import setup\nsetup(name='legacy')\n",
        );
        let seeds = PythonMapper
            .map(&MapperContext::for_root(dir.path()))
            .unwrap();
        let s = seeds
            .iter()
            .find(|s| s.source == "python-project")
            .expect("python-project seed");
        assert_eq!(s.entry_path, "setup.py");
    }

    #[test]
    fn no_python_project_seed_without_any_manifest() {
        let dir = tempdir().unwrap();
        write(dir.path(), "random.py", "# nothing\n");
        let seeds = PythonMapper
            .map(&MapperContext::for_root(dir.path()))
            .unwrap();
        assert!(!seeds.iter().any(|s| s.source == "python-project"));
    }

    #[test]
    fn poetry_scripts_section_extracted() {
        let dir = tempdir().unwrap();
        write(
            dir.path(),
            "pyproject.toml",
            r#"[tool.poetry]
name = "acme"

[tool.poetry.scripts]
acme = "acme.cli:main"
"#,
        );
        write(dir.path(), "acme/cli.py", "def main(): pass\n");
        let seeds = PythonMapper
            .map(&MapperContext::for_root(dir.path()))
            .unwrap();
        let s = seeds
            .iter()
            .find(|s| s.source == "pyproject-poetry-script")
            .expect("poetry script seed");
        assert_eq!(s.entry_command.as_deref(), Some("acme"));
        assert_eq!(s.entry_path, "acme/cli.py");
    }

    #[test]
    fn pytest_test_suite_grouped_by_root() {
        let dir = tempdir().unwrap();
        write(dir.path(), "pyproject.toml", "[project]\nname = \"acme\"\n");
        write(
            dir.path(),
            "tests/api/test_users.py",
            "def test_x(): pass\n",
        );
        write(
            dir.path(),
            "tests/unit/test_helpers.py",
            "def test_y(): pass\n",
        );
        write(
            dir.path(),
            "tests/integration/something_test.py",
            "def test_z(): pass\n",
        );
        let seeds = PythonMapper
            .map(&MapperContext::for_root(dir.path()))
            .unwrap();
        let suite_seeds: Vec<&FeatureSeed> = seeds
            .iter()
            .filter(|s| s.source == "python-test-suite")
            .collect();
        assert_eq!(
            suite_seeds.len(),
            1,
            "expected 1 test-suite seed (per suite root), got {}",
            suite_seeds.len()
        );
        let s = suite_seeds[0];
        assert_eq!(s.entry_symbol.as_deref(), Some("tests"));
        assert_eq!(s.kind, FeatureKind::TestSuite);
        let test_paths: BTreeSet<&str> = s.tests.iter().map(|t| t.path.as_str()).collect();
        assert!(test_paths.contains("tests/api/test_users.py"));
        assert!(test_paths.contains("tests/unit/test_helpers.py"));
        assert!(test_paths.contains("tests/integration/something_test.py"));
    }

    #[test]
    fn pytest_test_suite_uses_uv_command_when_uv_lock_present() {
        let dir = tempdir().unwrap();
        write(dir.path(), "pyproject.toml", "[project]\nname = \"acme\"\n");
        write(dir.path(), "uv.lock", "version = 1\n");
        write(dir.path(), "tests/test_x.py", "def test_x(): pass\n");
        let seeds = PythonMapper
            .map(&MapperContext::for_root(dir.path()))
            .unwrap();
        let s = seeds
            .iter()
            .find(|s| s.source == "python-test-suite")
            .expect("test-suite seed");
        let cmd = s.tests.first().and_then(|t| t.command.as_deref());
        assert_eq!(cmd, Some("uv run pytest"));
    }

    #[test]
    fn pytest_test_suite_uses_poetry_command_when_poetry_lock_present() {
        let dir = tempdir().unwrap();
        write(dir.path(), "pyproject.toml", "[project]\nname = \"acme\"\n");
        write(dir.path(), "poetry.lock", "# poetry\n");
        write(dir.path(), "tests/test_x.py", "def test_x(): pass\n");
        let seeds = PythonMapper
            .map(&MapperContext::for_root(dir.path()))
            .unwrap();
        let s = seeds
            .iter()
            .find(|s| s.source == "python-test-suite")
            .expect("test-suite seed");
        let cmd = s.tests.first().and_then(|t| t.command.as_deref());
        assert_eq!(cmd, Some("poetry run pytest"));
    }

    #[test]
    fn pytest_test_suite_bare_pytest_when_no_pm_detected() {
        let dir = tempdir().unwrap();
        write(dir.path(), "pyproject.toml", "[project]\nname = \"acme\"\n");
        write(dir.path(), "tests/test_x.py", "def test_x(): pass\n");
        let seeds = PythonMapper
            .map(&MapperContext::for_root(dir.path()))
            .unwrap();
        let s = seeds
            .iter()
            .find(|s| s.source == "python-test-suite")
            .expect("test-suite seed");
        let cmd = s.tests.first().and_then(|t| t.command.as_deref());
        assert_eq!(cmd, Some("pytest"));
    }

    #[test]
    fn pytest_skips_fixtures_and_generated() {
        let dir = tempdir().unwrap();
        write(dir.path(), "pyproject.toml", "[project]\nname = \"acme\"\n");
        write(dir.path(), "tests/test_real.py", "def test_real(): pass\n");
        write(
            dir.path(),
            "tests/__fixtures__/test_fixture.py",
            "# fixture, not a runnable test\n",
        );
        write(dir.path(), "tests/fixtures/data.py", "# fixture\n");
        write(
            dir.path(),
            "tests/test_messages_pb2.py",
            "# generated protobuf stub\n",
        );
        let seeds = PythonMapper
            .map(&MapperContext::for_root(dir.path()))
            .unwrap();
        let s = seeds
            .iter()
            .find(|s| s.source == "python-test-suite")
            .expect("test-suite seed");
        let paths: BTreeSet<&str> = s.tests.iter().map(|t| t.path.as_str()).collect();
        assert!(paths.contains("tests/test_real.py"));
        assert!(
            !paths.iter().any(|p| p.contains("__fixtures__")),
            "fixtures leaked: {paths:?}"
        );
        assert!(
            !paths.iter().any(|p| p.contains("/fixtures/")),
            "fixtures/ leaked: {paths:?}"
        );
        assert!(
            !paths.iter().any(|p| p.ends_with("_pb2.py")),
            "generated pb2 leaked: {paths:?}"
        );
    }

    #[test]
    fn no_test_suite_seed_when_no_tests_exist() {
        let dir = tempdir().unwrap();
        write(dir.path(), "pyproject.toml", "[project]\nname = \"acme\"\n");
        write(dir.path(), "src/acme/__init__.py", "");
        let seeds = PythonMapper
            .map(&MapperContext::for_root(dir.path()))
            .unwrap();
        assert!(!seeds.iter().any(|s| s.source == "python-test-suite"));
    }

    #[test]
    fn project_seed_summary_includes_test_command() {
        let dir = tempdir().unwrap();
        write(dir.path(), "pyproject.toml", "[project]\nname = \"acme\"\n");
        write(dir.path(), "poetry.lock", "# poetry\n");
        let seeds = PythonMapper
            .map(&MapperContext::for_root(dir.path()))
            .unwrap();
        let s = seeds
            .iter()
            .find(|s| s.source == "python-project")
            .expect("python-project seed");
        assert!(
            s.summary.contains("poetry run pytest"),
            "summary should include the inferred test command: {}",
            s.summary
        );
    }

    #[test]
    fn python_project_seed_owns_source_files_for_routing() {
        let dir = tempdir().unwrap();
        write(dir.path(), "pyproject.toml", "[project]\nname = \"acme\"\n");
        write(dir.path(), "src/acme/__init__.py", "");
        write(dir.path(), "src/acme/foo.py", "def foo(): pass\n");
        write(dir.path(), "src/acme/bar.py", "def bar(): pass\n");
        write(dir.path(), "tests/test_foo.py", "def test_foo(): pass\n");
        let seeds = PythonMapper
            .map(&MapperContext::for_root(dir.path()))
            .unwrap();
        let s = seeds
            .iter()
            .find(|s| s.source == "python-project")
            .expect("python-project seed");
        let owned_paths: std::collections::BTreeSet<&str> =
            s.owned_files.iter().map(|f| f.path.as_str()).collect();
        assert!(
            owned_paths.contains("src/acme/foo.py"),
            "src/acme/foo.py must be in owned_files for routing, got {owned_paths:?}"
        );
        assert!(owned_paths.contains("src/acme/bar.py"));
        assert!(owned_paths.contains("pyproject.toml"));
        assert!(
            !owned_paths.contains("tests/test_foo.py"),
            "test files must NOT be on the project seed: got {owned_paths:?}"
        );
    }

    #[test]
    fn flask_basic_route_defaults_to_get() {
        let dir = tempdir().unwrap();
        write(dir.path(), "pyproject.toml", "[project]\nname=\"app\"\n");
        write(
            dir.path(),
            "app.py",
            r#"
from flask import Flask
app = Flask(__name__)

@app.route("/users")
def list_users():
    return []
"#,
        );
        let seeds = PythonMapper
            .map(&MapperContext::for_root(dir.path()))
            .unwrap();
        let routes: Vec<&str> = seeds
            .iter()
            .filter(|s| s.source == "flask-route")
            .filter_map(|s| s.entry_route.as_deref())
            .collect();
        assert_eq!(routes, vec!["GET /users"]);
    }

    #[test]
    fn flask_methods_kwarg_expands_to_one_route_per_method() {
        let dir = tempdir().unwrap();
        write(dir.path(), "pyproject.toml", "[project]\nname=\"app\"\n");
        write(
            dir.path(),
            "app.py",
            r#"
from flask import Flask
app = Flask(__name__)

@app.route("/users", methods=["GET", "POST"])
def users():
    return []

@app.route("/users/<id>", methods=['DELETE'])
def delete_user(id):
    return ""
"#,
        );
        let seeds = PythonMapper
            .map(&MapperContext::for_root(dir.path()))
            .unwrap();
        let routes: std::collections::BTreeSet<String> = seeds
            .iter()
            .filter(|s| s.source == "flask-route")
            .filter_map(|s| s.entry_route.clone())
            .collect();
        assert!(routes.contains("GET /users"));
        assert!(routes.contains("POST /users"));
        assert!(routes.contains("DELETE /users/<id>"));
    }

    #[test]
    fn flask_blueprint_receiver_recognized() {
        let dir = tempdir().unwrap();
        write(dir.path(), "pyproject.toml", "[project]\nname=\"app\"\n");
        write(
            dir.path(),
            "api.py",
            r#"
from flask import Blueprint
bp = Blueprint("api", __name__)

@bp.route("/ping")
def ping():
    return "ok"
"#,
        );
        let seeds = PythonMapper
            .map(&MapperContext::for_root(dir.path()))
            .unwrap();
        assert!(
            seeds
                .iter()
                .any(|s| s.source == "flask-route" && s.entry_route.as_deref() == Some("GET /ping"))
        );
    }

    #[test]
    fn flask_requires_flask_import() {
        let dir = tempdir().unwrap();
        write(dir.path(), "pyproject.toml", "[project]\nname=\"app\"\n");
        write(
            dir.path(),
            "app.py",
            r#"
class App:
    def route(self, p): return lambda f: f

app = App()

@app.route("/users")
def users():
    return []
"#,
        );
        let seeds = PythonMapper
            .map(&MapperContext::for_root(dir.path()))
            .unwrap();
        assert!(!seeds.iter().any(|s| s.source == "flask-route"));
    }

    #[test]
    fn fastapi_routes_recognized_per_method() {
        let dir = tempdir().unwrap();
        write(dir.path(), "pyproject.toml", "[project]\nname=\"app\"\n");
        write(
            dir.path(),
            "main.py",
            r#"
from fastapi import FastAPI
app = FastAPI()

@app.get("/health")
async def health():
    return {"ok": True}

@app.post("/users")
async def create_user():
    return {}

@app.delete("/users/{id}")
async def delete_user(id: int):
    return None
"#,
        );
        let seeds = PythonMapper
            .map(&MapperContext::for_root(dir.path()))
            .unwrap();
        let routes: std::collections::BTreeSet<String> = seeds
            .iter()
            .filter(|s| s.source == "fastapi-route")
            .filter_map(|s| s.entry_route.clone())
            .collect();
        for expected in ["GET /health", "POST /users", "DELETE /users/{id}"] {
            assert!(
                routes.contains(expected),
                "{expected} missing in {routes:?}"
            );
        }
    }

    #[test]
    fn fastapi_apirouter_recognized() {
        let dir = tempdir().unwrap();
        write(dir.path(), "pyproject.toml", "[project]\nname=\"app\"\n");
        write(
            dir.path(),
            "routers.py",
            r#"
from fastapi import APIRouter
router = APIRouter()

@router.get("/v1/ping")
def ping():
    return "ok"
"#,
        );
        let seeds = PythonMapper
            .map(&MapperContext::for_root(dir.path()))
            .unwrap();
        assert!(seeds.iter().any(
            |s| s.source == "fastapi-route" && s.entry_route.as_deref() == Some("GET /v1/ping")
        ));
    }

    #[test]
    fn fastapi_api_route_variadic_methods_expand() {
        let dir = tempdir().unwrap();
        write(dir.path(), "pyproject.toml", "[project]\nname=\"app\"\n");
        write(
            dir.path(),
            "main.py",
            r#"
from fastapi import FastAPI
app = FastAPI()

@app.api_route("/anything", methods=["GET", "POST"])
async def handle_any():
    return {}
"#,
        );
        let seeds = PythonMapper
            .map(&MapperContext::for_root(dir.path()))
            .unwrap();
        let routes: std::collections::BTreeSet<String> = seeds
            .iter()
            .filter(|s| s.source == "fastapi-route")
            .filter_map(|s| s.entry_route.clone())
            .collect();
        assert!(routes.contains("GET /anything"), "got: {routes:?}");
        assert!(routes.contains("POST /anything"), "got: {routes:?}");
    }

    #[test]
    fn fastapi_api_route_without_methods_kwarg_is_dropped() {
        let dir = tempdir().unwrap();
        write(dir.path(), "pyproject.toml", "[project]\nname=\"app\"\n");
        write(
            dir.path(),
            "main.py",
            r#"
from fastapi import FastAPI
app = FastAPI()

@app.api_route("/unknown")
async def handler():
    return {}
"#,
        );
        let seeds = PythonMapper
            .map(&MapperContext::for_root(dir.path()))
            .unwrap();
        assert!(
            !seeds.iter().any(|s| s.source == "fastapi-route"),
            "api_route without methods= should produce no seeds"
        );
    }

    #[test]
    fn fastapi_route_captures_handler_function_name() {
        let dir = tempdir().unwrap();
        write(dir.path(), "pyproject.toml", "[project]\nname=\"app\"\n");
        write(
            dir.path(),
            "main.py",
            r#"
from fastapi import FastAPI
app = FastAPI()

@app.get("/users/{id}")
async def fetch_user(id: int):
    return {}
"#,
        );
        let seeds = PythonMapper
            .map(&MapperContext::for_root(dir.path()))
            .unwrap();
        let seed = seeds
            .iter()
            .find(|s| {
                s.source == "fastapi-route" && s.entry_route.as_deref() == Some("GET /users/{id}")
            })
            .expect("route seed missing");
        assert_eq!(seed.entry_symbol.as_deref(), Some("fetch_user"));
    }

    #[test]
    fn flask_route_captures_handler_function_name() {
        let dir = tempdir().unwrap();
        write(dir.path(), "pyproject.toml", "[project]\nname=\"app\"\n");
        write(
            dir.path(),
            "app.py",
            r#"
from flask import Flask
app = Flask(__name__)

@app.route("/users")
def list_users():
    return []
"#,
        );
        let seeds = PythonMapper
            .map(&MapperContext::for_root(dir.path()))
            .unwrap();
        let seed = seeds
            .iter()
            .find(|s| s.source == "flask-route" && s.entry_route.as_deref() == Some("GET /users"))
            .expect("route seed missing");
        assert_eq!(seed.entry_symbol.as_deref(), Some("list_users"));
    }

    #[test]
    fn fastapi_multiline_decorator_recognized() {
        let dir = tempdir().unwrap();
        write(dir.path(), "pyproject.toml", "[project]\nname=\"app\"\n");
        write(
            dir.path(),
            "main.py",
            r#"
from fastapi import FastAPI
app = FastAPI()

@app.post(
    "/items",
    response_model=dict,
    status_code=201,
)
async def create_item(payload: dict):
    return payload
"#,
        );
        let seeds = PythonMapper
            .map(&MapperContext::for_root(dir.path()))
            .unwrap();
        let seed = seeds
            .iter()
            .find(|s| {
                s.source == "fastapi-route" && s.entry_route.as_deref() == Some("POST /items")
            })
            .expect("multi-line decorator missed");
        assert_eq!(seed.entry_symbol.as_deref(), Some("create_item"));
    }

    #[test]
    fn flask_methods_tuple_container_recognized() {
        let dir = tempdir().unwrap();
        write(dir.path(), "pyproject.toml", "[project]\nname=\"app\"\n");
        write(
            dir.path(),
            "app.py",
            r#"
from flask import Flask
app = Flask(__name__)

@app.route("/items", methods=("GET", "POST"))
def items():
    return []
"#,
        );
        let seeds = PythonMapper
            .map(&MapperContext::for_root(dir.path()))
            .unwrap();
        let routes: std::collections::BTreeSet<String> = seeds
            .iter()
            .filter(|s| s.source == "flask-route")
            .filter_map(|s| s.entry_route.clone())
            .collect();
        assert!(routes.contains("GET /items"), "got: {routes:?}");
        assert!(routes.contains("POST /items"), "got: {routes:?}");
    }

    #[test]
    fn flask_methods_set_container_recognized() {
        let dir = tempdir().unwrap();
        write(dir.path(), "pyproject.toml", "[project]\nname=\"app\"\n");
        write(
            dir.path(),
            "app.py",
            r#"
from flask import Flask
app = Flask(__name__)

@app.route("/items", methods={"GET", "PUT"})
def items():
    return []
"#,
        );
        let seeds = PythonMapper
            .map(&MapperContext::for_root(dir.path()))
            .unwrap();
        let routes: std::collections::BTreeSet<String> = seeds
            .iter()
            .filter(|s| s.source == "flask-route")
            .filter_map(|s| s.entry_route.clone())
            .collect();
        assert!(routes.contains("GET /items"), "got: {routes:?}");
        assert!(routes.contains("PUT /items"), "got: {routes:?}");
    }

    #[test]
    fn fastapi_stacked_decorators_share_handler() {
        let dir = tempdir().unwrap();
        write(dir.path(), "pyproject.toml", "[project]\nname=\"app\"\n");
        write(
            dir.path(),
            "main.py",
            r#"
from fastapi import FastAPI
app = FastAPI()

def auth_required(fn):
    return fn

@app.get("/admin")
@auth_required
async def admin_panel():
    return {}
"#,
        );
        let seeds = PythonMapper
            .map(&MapperContext::for_root(dir.path()))
            .unwrap();
        let seed = seeds
            .iter()
            .find(|s| s.source == "fastapi-route" && s.entry_route.as_deref() == Some("GET /admin"))
            .expect("stacked decorator missed");
        assert_eq!(seed.entry_symbol.as_deref(), Some("admin_panel"));
    }

    #[test]
    fn django_path_routes_recognized() {
        let dir = tempdir().unwrap();
        write(dir.path(), "pyproject.toml", "[project]\nname=\"app\"\n");
        write(
            dir.path(),
            "urls.py",
            r#"
from django.urls import path
from . import views

urlpatterns = [
    path("", views.home, name="home"),
    path("articles/<int:year>/", views.year_archive),
    path("admin/", views.admin_dashboard),
]
"#,
        );
        let seeds = PythonMapper
            .map(&MapperContext::for_root(dir.path()))
            .unwrap();
        let routes: std::collections::BTreeSet<String> = seeds
            .iter()
            .filter(|s| s.source == "django-route")
            .filter_map(|s| s.entry_route.clone())
            .collect();
        assert!(routes.contains("/"), "got: {routes:?}");
        assert!(
            routes.contains("/articles/<year>/"),
            "converter not stripped: {routes:?}"
        );
        assert!(routes.contains("/admin/"), "got: {routes:?}");
        let home = seeds
            .iter()
            .find(|s| s.source == "django-route" && s.entry_route.as_deref() == Some("/"))
            .unwrap();
        assert_eq!(home.entry_symbol.as_deref(), Some("home"));
        let admin = seeds
            .iter()
            .find(|s| s.source == "django-route" && s.entry_route.as_deref() == Some("/admin/"))
            .unwrap();
        assert!(
            admin.tags.iter().any(|t| t == "auth-sensitive"),
            "admin route should be auth-sensitive: {:?}",
            admin.tags
        );
        let archive = seeds
            .iter()
            .find(|s| {
                s.source == "django-route" && s.entry_route.as_deref() == Some("/articles/<year>/")
            })
            .unwrap();
        assert!(!archive.tags.iter().any(|t| t == "auth-sensitive"));
    }

    #[test]
    fn django_re_path_normalized() {
        let dir = tempdir().unwrap();
        write(dir.path(), "pyproject.toml", "[project]\nname=\"app\"\n");
        write(
            dir.path(),
            "urls.py",
            r#"
from django.urls import re_path
from . import views

urlpatterns = [
    re_path(r"^articles/(?P<slug>[\w-]+)/$", views.detail),
]
"#,
        );
        let seeds = PythonMapper
            .map(&MapperContext::for_root(dir.path()))
            .unwrap();
        let seed = seeds
            .iter()
            .find(|s| s.source == "django-route")
            .expect("re_path route missing");
        assert_eq!(seed.entry_route.as_deref(), Some("/articles/<slug>/"));
        assert_eq!(seed.entry_symbol.as_deref(), Some("detail"));
    }

    #[test]
    fn django_as_view_symbol_and_include_skipped() {
        let dir = tempdir().unwrap();
        write(dir.path(), "pyproject.toml", "[project]\nname=\"app\"\n");
        write(
            dir.path(),
            "urls.py",
            r#"
from django.urls import path, include
from .views import ArticleList

urlpatterns = [
    path("articles/", ArticleList.as_view(), name="articles"),
    path("blog/", include("blog.urls")),
]
"#,
        );
        let seeds = PythonMapper
            .map(&MapperContext::for_root(dir.path()))
            .unwrap();
        let routes: std::collections::BTreeSet<String> = seeds
            .iter()
            .filter(|s| s.source == "django-route")
            .filter_map(|s| s.entry_route.clone())
            .collect();
        let cbv = seeds
            .iter()
            .find(|s| s.source == "django-route" && s.entry_route.as_deref() == Some("/articles/"))
            .expect("CBV route missing");
        assert_eq!(cbv.entry_symbol.as_deref(), Some("ArticleList"));
        assert!(
            !routes.contains("/blog/"),
            "include() mount should be skipped: {routes:?}"
        );
    }

    #[test]
    fn django_admin_site_urls_mount_keeps_route_drops_symbol() {
        let dir = tempdir().unwrap();
        write(dir.path(), "pyproject.toml", "[project]\nname=\"app\"\n");
        write(
            dir.path(),
            "urls.py",
            r#"
from django.contrib import admin
from django.urls import path

urlpatterns = [
    path("admin/", admin.site.urls),
]
"#,
        );
        let seeds = PythonMapper
            .map(&MapperContext::for_root(dir.path()))
            .unwrap();
        let seed = seeds
            .iter()
            .find(|s| s.source == "django-route" && s.entry_route.as_deref() == Some("/admin/"))
            .expect("admin route missing");
        assert_eq!(
            seed.entry_symbol, None,
            "admin.site.urls mount should not yield a handler symbol, got {:?}",
            seed.entry_symbol
        );
        assert!(
            seed.tags.iter().any(|t| t == "auth-sensitive"),
            "/admin/ should still be auth-sensitive"
        );
    }

    #[test]
    fn django_ignores_urlpatterns_examples_in_docstring() {
        let dir = tempdir().unwrap();
        write(dir.path(), "pyproject.toml", "[project]\nname=\"app\"\n");
        write(
            dir.path(),
            "urls.py",
            r#"
"""
URL configuration.
Examples:
    path('', views.home, name='home')
    path('blog/', include('blog.urls'))
"""
from django.contrib import admin
from django.urls import path

urlpatterns = [
    path("admin/", admin.site.urls),
]
"#,
        );
        let seeds = PythonMapper
            .map(&MapperContext::for_root(dir.path()))
            .unwrap();
        let routes: std::collections::BTreeSet<String> = seeds
            .iter()
            .filter(|s| s.source == "django-route")
            .filter_map(|s| s.entry_route.clone())
            .collect();
        assert_eq!(
            routes,
            std::collections::BTreeSet::from(["/admin/".to_string()]),
            "docstring examples leaked as routes: {routes:?}"
        );
    }

    #[test]
    fn django_requires_django_import() {
        let dir = tempdir().unwrap();
        write(dir.path(), "pyproject.toml", "[project]\nname=\"app\"\n");
        write(
            dir.path(),
            "urls.py",
            r#"
def path(p, v): return (p, v)
urlpatterns = [
    path("/users", lambda r: r),
]
"#,
        );
        let seeds = PythonMapper
            .map(&MapperContext::for_root(dir.path()))
            .unwrap();
        assert!(!seeds.iter().any(|s| s.source == "django-route"));
    }

    #[test]
    fn single_quoted_pyproject_scripts_recognized() {
        let dir = tempdir().unwrap();
        write(
            dir.path(),
            "pyproject.toml",
            "[project.scripts]\nacme = 'acme.cli:main'\n[tool.poetry.scripts]\nother = 'acme.other:main'\n",
        );
        let seeds = PythonMapper
            .map(&MapperContext::for_root(dir.path()))
            .unwrap();
        let mut commands: Vec<_> = seeds
            .iter()
            .filter_map(|s| s.entry_command.as_deref())
            .collect();
        commands.sort_unstable();
        assert_eq!(commands, ["acme", "other"]);
    }

    #[test]
    fn setup_cfg_console_scripts_recognized() {
        let dir = tempdir().unwrap();
        write(
            dir.path(),
            "setup.cfg",
            r#"
[metadata]
name = acme

[options.entry_points]
console_scripts =
    acme = acme.cli:main
    acme-admin = acme.admin:run
"#,
        );
        write(dir.path(), "acme/__init__.py", "");
        write(dir.path(), "acme/cli.py", "def main(): pass\n");
        write(dir.path(), "acme/admin.py", "def run(): pass\n");
        let seeds = PythonMapper
            .map(&MapperContext::for_root(dir.path()))
            .unwrap();
        let scripts: Vec<&str> = seeds
            .iter()
            .filter(|s| s.source == "setup-cfg-script")
            .filter_map(|s| s.entry_command.as_deref())
            .collect();
        assert!(scripts.contains(&"acme"), "got: {scripts:?}");
        assert!(scripts.contains(&"acme-admin"), "got: {scripts:?}");
        let acme = seeds
            .iter()
            .find(|s| s.source == "setup-cfg-script" && s.entry_command.as_deref() == Some("acme"))
            .unwrap();
        assert_eq!(acme.entry_path, "acme/cli.py", "module resolution failed");
    }

    #[test]
    fn large_pytest_suites_cap_membership_without_marking_the_pass_partial() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        write(root, "pyproject.toml", "[project]\nname = \"acme\"\n");
        for i in 0..205 {
            write(
                root,
                &format!("tests/test_{i:03}.py"),
                "def test_x(): pass\n",
            );
        }
        write(root, "src/acme/test_core.py", "def test_y(): pass\n");

        let ctx = MapperContext::for_root(root);
        let seeds = PythonMapper.map(&ctx).unwrap();
        assert!(
            ctx.take_walk_issues().is_empty(),
            "a suite over the membership cap must not make the pass partial"
        );
        let suite = |label: &str| {
            seeds
                .iter()
                .find(|s| {
                    s.source == "python-test-suite" && s.entry_symbol.as_deref() == Some(label)
                })
                .unwrap_or_else(|| panic!("missing {label} suite"))
        };
        let tests = suite("tests");
        assert_eq!(tests.tests.len(), 200);
        assert_eq!(tests.tests[0].path, "tests/test_000.py");
        assert_eq!(tests.tests[199].path, "tests/test_199.py");
        assert_eq!(
            suite("src").tests.len(),
            1,
            "a later suite must not be cut off by an earlier one"
        );
    }

    #[test]
    fn non_python_files_in_src_do_not_trigger_pytest_walk_truncation() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        write(root, "pyproject.toml", "[project]\nname = \"assets-app\"\n");
        let src = root.join("src");
        std::fs::create_dir_all(&src).unwrap();
        for i in 0..5_010 {
            std::fs::write(src.join(format!("asset_{i:05}.txt")), "").unwrap();
        }
        // Sorts lexicographically after every `asset_*.txt` file.
        write(root, "src/zzz_app.py", "def run(): return 1\n");

        let ctx = MapperContext::for_root(root);
        let seeds = PythonMapper.map(&ctx).unwrap();
        assert!(
            ctx.take_walk_issues().is_empty(),
            "non-Python assets in src/ must not trigger Python walk truncation"
        );
        let project = seeds
            .iter()
            .find(|s| s.source == "python-project")
            .expect("python-project seed must exist");
        let owned: Vec<&str> = project
            .owned_files
            .iter()
            .map(|f| f.path.as_str())
            .collect();
        assert!(
            owned.contains(&"src/zzz_app.py"),
            "late-sorting Python source must not be crowded out by non-Python assets: {owned:?}"
        );
    }
}
