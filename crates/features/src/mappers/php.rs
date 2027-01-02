//! Composer, PHP-extension, and Laravel feature mapping.

use std::path::Path;
use std::sync::OnceLock;

use anyhow::Result;
use codesage_protocol::{FeatureConfidence, FeatureKind, Language, Reference, ReferenceKind};
use regex::Regex;
use serde_json::Value;

use crate::mappers::shared::{
    AUTH_SENSITIVE_TAG, CommentSyntax, SOURCE_FILE_CAP, StringMode, collect_source_files,
    is_safe_dir, is_safe_file, normalize_config_rel_path, rel_path, route_is_auth_sensitive,
    strip_comments,
};
use crate::mappers::types::{FeatureMapper, FeatureSeed, MapperContext, SeedFile, SeedTest};

mod source_groups;

pub struct PhpMapper;

impl FeatureMapper for PhpMapper {
    fn name(&self) -> &'static str {
        "php"
    }
    fn map(&self, ctx: &MapperContext) -> Result<Vec<FeatureSeed>> {
        let root = ctx.root;
        let mut seeds: Vec<FeatureSeed> = Vec::new();
        let composer = read_composer(ctx);
        if let Some(c) = &composer {
            seeds.extend(composer_seeds(ctx, c));
            seeds.extend(composer_script_seeds(c));
        }
        seeds.extend(php_src_extensions(ctx)?);
        seeds.extend(php_extension_at_root(ctx)?);
        let routes = parse_laravel_routes(ctx)?;
        seeds.extend(laravel_route_seeds(&routes));
        if is_laravel_project(root, composer.as_ref()) {
            seeds.extend(laravel_project_seed(ctx, composer.as_ref())?);
            seeds.extend(laravel_controllers(ctx, &routes)?);
            seeds.extend(laravel_form_requests(ctx)?);
            seeds.extend(laravel_artisan_commands(ctx)?);
            seeds.extend(laravel_jobs(ctx)?);
            seeds.extend(laravel_services(ctx)?);
            seeds.extend(laravel_models(ctx)?);
            seeds.extend(laravel_migrations(ctx)?);
            seeds.extend(laravel_seeders(ctx)?);
            seeds.extend(laravel_test_suites(ctx)?);
        }
        seeds.retain(|s| ctx.allowed(&s.entry_path));
        Ok(seeds)
    }
}

fn read_composer(ctx: &MapperContext) -> Option<Value> {
    let path = ctx.root.join("composer.json");
    if !is_safe_file(ctx.root, &path) || !ctx.allowed("composer.json") {
        return None;
    }
    let raw = ctx.read_source_file(&path)?;
    serde_json::from_str(&raw).ok()
}

fn composer_seeds(ctx: &MapperContext, composer: &Value) -> Vec<FeatureSeed> {
    let root = ctx.root;
    let mut out = Vec::new();
    if let Some(bins) = composer.get("bin").and_then(|v| v.as_array()) {
        for b in bins {
            let Some(rel) = b.as_str() else { continue };
            let Some(entry) = normalize_config_rel_path(rel) else {
                continue;
            };
            let abs = root.join(&entry);
            if !is_safe_file(root, &abs) || !ctx.allowed(&entry) {
                continue;
            }
            let command = entry
                .rsplit('/')
                .next()
                .unwrap_or(entry.as_str())
                .trim_end_matches(".php")
                .to_string();
            out.push(FeatureSeed {
                summary: format!("composer.json bin entry at {entry}"),
                source: "composer-bin",
                confidence: FeatureConfidence::High,
                entry_command: Some(command.clone()),
                tags: vec!["php".to_string(), "cli".to_string()],
                context_files: vec![SeedFile {
                    path: "composer.json".to_string(),
                    reason: "package manifest".to_string(),
                }],
                ..FeatureSeed::new(
                    FeatureKind::CliCommand,
                    Language::Php,
                    format!("Composer bin `{command}`"),
                    entry,
                )
            });
        }
    }
    let psr4 = composer
        .get("autoload")
        .and_then(|v| v.get("psr-4"))
        .and_then(|v| v.as_object());
    if let Some(psr4) = psr4 {
        for (ns, path_val) in psr4 {
            // A PSR-4 namespace may map to multiple directories; register each.
            let paths: Vec<String> = match path_val {
                Value::String(s) => vec![s.clone()],
                Value::Array(arr) => arr
                    .iter()
                    .filter_map(|v| v.as_str().map(|s| s.to_string()))
                    .collect(),
                _ => continue,
            };
            let ns_clean = ns.trim_end_matches('\\');
            for path in paths {
                if path.is_empty() {
                    continue;
                }
                let entry = match normalize_config_rel_path(&path) {
                    Some(norm) => norm,
                    None => {
                        let slash_norm = path.replace('\\', "/");
                        if !slash_norm.starts_with('/')
                            && slash_norm
                                .split('/')
                                .all(|seg| seg.is_empty() || seg == ".")
                        {
                            ".".to_string()
                        } else {
                            continue;
                        }
                    }
                };
                let abs = if entry == "." {
                    root.to_path_buf()
                } else {
                    root.join(&entry)
                };
                if !ctx.is_eligible_dir(&abs) {
                    continue;
                }
                out.push(FeatureSeed {
                    summary: format!("PSR-4 autoload root at {entry}/ (namespace {ns_clean})"),
                    source: "composer-psr4",
                    confidence: FeatureConfidence::High,
                    entry_symbol: Some(ns_clean.to_string()),
                    tags: vec!["php".to_string(), "library".to_string()],
                    context_files: vec![SeedFile {
                        path: "composer.json".to_string(),
                        reason: "PSR-4 autoload manifest".to_string(),
                    }],
                    test_prefixes: vec!["tests".to_string(), "test".to_string()],
                    ..FeatureSeed::new(
                        FeatureKind::Library,
                        Language::Php,
                        format!("PHP namespace `{ns_clean}`"),
                        entry.clone(),
                    )
                });
            }
        }
    }
    out
}

/// Map `ext/<name>/config.{m4,w32}` to extension features and linked `.phpt` tests.
fn php_src_extensions(ctx: &MapperContext) -> Result<Vec<FeatureSeed>> {
    let root = ctx.root;
    let mut out = Vec::new();
    let ext_dir = root.join("ext");
    for sub_rel in ctx.list_dir_subdirs(&ext_dir) {
        let p = root.join(&sub_rel);
        let has_m4 = is_safe_file(root, &p.join("config.m4"));
        let has_w32 = is_safe_file(root, &p.join("config.w32"));
        if !has_m4 && !has_w32 {
            continue;
        }
        // Prefer config.m4 for stable IDs; Windows-only extensions need config.w32.
        let config_basename = if has_m4 { "config.m4" } else { "config.w32" };
        let name = match p.file_name().and_then(|s| s.to_str()) {
            Some(s) => s.to_string(),
            None => continue,
        };
        let ext_rel = rel_path(root, &p);
        let tests_dir = p.join("tests");
        let tests: Vec<SeedTest> = if is_safe_dir(root, &tests_dir) {
            list_phpt_files(ctx, &tests_dir, 20)
                .into_iter()
                .map(|path| SeedTest {
                    path,
                    command: Some(format!("make test TESTS=ext/{name}/tests")),
                })
                .collect()
        } else {
            Vec::new()
        };
        let api_context = php_src_api_context(root, &ext_rel, &name, config_basename);
        let groups = source_groups::extension_groups(
            ctx,
            &ext_rel,
            api_context,
            vec![format!("{ext_rel}/tests")],
        )?;
        out.push(FeatureSeed {
            summary: format!("php-src internals extension at {ext_rel}/"),
            source: "php-ext",
            confidence: FeatureConfidence::High,
            tags: vec![
                "php".to_string(),
                "php-src".to_string(),
                "extension".to_string(),
            ],
            context_files: vec![SeedFile {
                path: format!("{ext_rel}/{config_basename}"),
                reason: "extension build config".to_string(),
            }],
            tests,
            test_prefixes: vec![format!("{ext_rel}/tests")],
            ..FeatureSeed::new(
                FeatureKind::Library,
                Language::Php,
                format!("PHP extension `{name}` (php-src)"),
                format!("{ext_rel}/{config_basename}"),
            )
        });
        out.extend(groups);
    }
    Ok(out)
}

#[derive(Debug, Clone)]
struct PhpApiEntry {
    source: &'static str,
    title: String,
    summary: String,
    entry_path: String,
    entry_symbol: String,
    tags: Vec<String>,
}

fn php_extension_api_seeds(
    ctx: &MapperContext,
    dir: &Path,
    context_files: Vec<SeedFile>,
    test_prefixes: Vec<String>,
) -> Vec<FeatureSeed> {
    php_extension_api_entries(ctx, dir)
        .into_iter()
        .map(|entry| FeatureSeed {
            summary: entry.summary,
            source: entry.source,
            confidence: FeatureConfidence::High,
            entry_symbol: Some(entry.entry_symbol),
            tags: entry.tags,
            context_files: context_files.clone(),
            test_prefixes: test_prefixes.clone(),
            ..FeatureSeed::new(
                FeatureKind::Library,
                Language::Php,
                entry.title,
                entry.entry_path,
            )
        })
        .collect()
}

fn php_extension_api_entries(ctx: &MapperContext, dir: &Path) -> Vec<PhpApiEntry> {
    let mut out = Vec::new();
    for source_path in php_extension_api_source_files(ctx, dir) {
        out.extend(php_api_entries_in_file(ctx, &source_path));
    }
    out
}

fn php_extension_api_source_files(ctx: &MapperContext, dir: &Path) -> Vec<String> {
    collect_source_files(
        ctx,
        &[dir.to_path_buf()],
        10_000,
        |rel| rel.ends_with(".c") || rel.ends_with(".cc") || rel.ends_with(".cpp"),
        |rel| {
            let base = rel.rsplit('/').next().unwrap_or(rel);
            let stem = base.rsplit_once('.').map(|(s, _)| s).unwrap_or(base);
            stem.ends_with("_arginfo")
        },
        SOURCE_FILE_CAP,
    )
}

fn php_api_entries_in_file(ctx: &MapperContext, entry_path: &str) -> Vec<PhpApiEntry> {
    let path = ctx.root.join(entry_path);
    let Some(raw) = ctx.read_source_file(&path) else {
        return Vec::new();
    };
    let code = strip_c_comments_and_strings(&strip_if_zero_blocks(&raw));
    let mut out = Vec::new();
    for caps in php_api_macro_re().captures_iter(&code) {
        match &caps[1] {
            "METHOD" => {
                let Some(method) = caps.get(3) else {
                    continue;
                };
                let class = caps[2].to_string();
                let method = method.as_str().to_string();
                let symbol = format!("{class}::{method}");
                out.push(PhpApiEntry {
                    source: "php-ext-method",
                    title: format!("PHP method `{symbol}`"),
                    summary: format!(
                        "PHP_METHOD({class}, {method}) implementation in {entry_path}"
                    ),
                    entry_path: entry_path.to_string(),
                    entry_symbol: symbol,
                    tags: vec![
                        "php".to_string(),
                        "php-extension".to_string(),
                        "method".to_string(),
                    ],
                });
            }
            "FUNCTION" => {
                if caps.get(3).is_some() {
                    continue;
                }
                let function = caps[2].to_string();
                out.push(PhpApiEntry {
                    source: "php-ext-function",
                    title: format!("PHP function `{function}`"),
                    summary: format!("PHP_FUNCTION({function}) implementation in {entry_path}"),
                    entry_path: entry_path.to_string(),
                    entry_symbol: function,
                    tags: vec![
                        "php".to_string(),
                        "php-extension".to_string(),
                        "function".to_string(),
                    ],
                });
            }
            _ => {}
        }
    }
    out
}

fn php_api_macro_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"\bPHP_(METHOD|FUNCTION)\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*(?:,\s*([A-Za-z_][A-Za-z0-9_]*))?\s*\)",
        )
        .expect("valid PHP extension API macro regex")
    })
}

/// Blank out `#if 0` … `#endif` regions before macro scanning. php-src
/// routinely parks removed handlers in inactive preprocessor blocks.
fn strip_if_zero_blocks(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut in_if_zero = false;
    let mut depth = 0;

    for line in input.split_inclusive('\n') {
        let trimmed = line.trim();
        if !in_if_zero {
            if is_if_zero_directive(trimmed) {
                in_if_zero = true;
                depth = 1;
                out.push_str(&blank_line_preserve_newline(line));
            } else {
                out.push_str(line);
            }
            continue;
        }

        out.push_str(&blank_line_preserve_newline(line));
        if (trimmed.starts_with("#if")
            && !trimmed.starts_with("#ifdef")
            && !trimmed.starts_with("#ifndef"))
            || trimmed.starts_with("#ifdef")
            || trimmed.starts_with("#ifndef")
        {
            depth += 1;
        } else if trimmed == "#endif" || trimmed.starts_with("#endif ") {
            depth -= 1;
            if depth == 0 {
                in_if_zero = false;
            }
        } else if depth == 1
            && (trimmed.starts_with("#elif") || trimmed == "#else" || trimmed.starts_with("#else "))
        {
            // The `#if 0` arm is dead; a top-level `#elif`/`#else` switches to
            // an active branch, so stop blanking from here.
            in_if_zero = false;
        }
    }

    out
}

fn is_if_zero_directive(trimmed: &str) -> bool {
    if !trimmed.starts_with("#if") {
        return false;
    }
    let rest = trimmed
        .trim_start_matches("#if")
        .trim_start_matches(|c: char| c.is_whitespace());
    rest.starts_with('0')
        && matches!(
            rest.chars().nth(1),
            None | Some(' ') | Some('\t') | Some('/') | Some('*')
        )
}

fn blank_line_preserve_newline(line: &str) -> String {
    line.chars()
        .map(|c| if c == '\n' { '\n' } else { ' ' })
        .collect()
}

fn strip_c_comments_and_strings(input: &str) -> String {
    strip_comments(
        input,
        CommentSyntax {
            hash_line_comments: false,
            strings: StringMode::Blank,
            template_literals: false,
        },
    )
}

/// Preserve route literals and byte offsets while blanking PHP comments.
fn strip_php_comments_preserving_strings(input: &str) -> String {
    strip_comments(
        input,
        CommentSyntax {
            hash_line_comments: true,
            strings: StringMode::Preserve,
            template_literals: false,
        },
    )
}

fn php_src_api_context(
    root: &Path,
    ext_rel: &str,
    name: &str,
    config_basename: &str,
) -> Vec<SeedFile> {
    let mut context_files = Vec::new();
    push_seed_file(
        root,
        &mut context_files,
        &format!("{ext_rel}/{config_basename}"),
        "extension build config",
    );
    push_seed_file(
        root,
        &mut context_files,
        &format!("{ext_rel}/php_{name}.h"),
        "extension public header",
    );
    push_seed_file(
        root,
        &mut context_files,
        &format!("{ext_rel}/{name}.h"),
        "extension header",
    );
    context_files
}

fn root_php_extension_api_context(
    root: &Path,
    ext_name: &str,
    entry_config: &str,
    header_path: &str,
) -> Vec<SeedFile> {
    let mut context_files = Vec::new();
    push_seed_file(
        root,
        &mut context_files,
        entry_config,
        "extension build config",
    );
    push_seed_file(
        root,
        &mut context_files,
        header_path,
        "extension public header",
    );
    push_seed_file(
        root,
        &mut context_files,
        &format!("{ext_name}.stub.php"),
        "PHP stub declarations",
    );
    push_seed_file(
        root,
        &mut context_files,
        "composer.json",
        "package manifest",
    );
    let alternate_config = if entry_config == "config.m4" {
        "config.w32"
    } else {
        "config.m4"
    };
    push_seed_file(
        root,
        &mut context_files,
        alternate_config,
        "extension build config",
    );
    context_files
}

fn push_seed_file(root: &Path, files: &mut Vec<SeedFile>, path: &str, reason: &str) {
    if files.iter().any(|f| f.path == path) {
        return;
    }
    if is_safe_file(root, &root.join(path)) {
        files.push(SeedFile {
            path: path.to_string(),
            reason: reason.to_string(),
        });
    }
}

fn list_phpt_files(ctx: &MapperContext, dir: &Path, max: usize) -> Vec<String> {
    ctx.list_dir_files(dir, |rel| rel.ends_with(".phpt"))
        .into_iter()
        .take(max)
        .collect()
}

/// Require `config.m4`/`config.w32` and `php_<name>.h` to distinguish extensions
/// from generic autotools projects. Emit an extension seed plus component seeds
/// for `<name>_<part>.{c,cpp,cc}`, with matching headers attached.
fn php_extension_at_root(ctx: &MapperContext) -> Result<Vec<FeatureSeed>> {
    let root = ctx.root;
    let has_config_m4 = is_safe_file(root, &root.join("config.m4"));
    let has_config_w32 = is_safe_file(root, &root.join("config.w32"));
    if !has_config_m4 && !has_config_w32 {
        return Ok(Vec::new());
    }
    let Some(ext_name) = detect_root_extension_name(ctx) else {
        return Ok(Vec::new());
    };
    let entry_config = if has_config_m4 {
        "config.m4"
    } else {
        "config.w32"
    };
    let header_path = format!("php_{ext_name}.h");
    let mut seeds = Vec::new();

    let mut umbrella_owned: Vec<SeedFile> = Vec::new();
    for cand in [
        format!("{ext_name}.c"),
        format!("{ext_name}.cpp"),
        format!("{ext_name}.cc"),
    ] {
        if is_safe_file(root, &root.join(&cand)) {
            umbrella_owned.push(SeedFile {
                path: cand,
                reason: "module entry source".to_string(),
            });
            break;
        }
    }
    if is_safe_file(root, &root.join(&header_path)) {
        umbrella_owned.push(SeedFile {
            path: header_path.clone(),
            reason: "extension public header".to_string(),
        });
    }
    let mut umbrella_ctx: Vec<SeedFile> = Vec::new();
    for cand in [
        "composer.json".to_string(),
        format!("{ext_name}.stub.php"),
        "config.w32".to_string(),
        "config.m4".to_string(),
    ] {
        if cand == entry_config {
            continue;
        }
        if is_safe_file(root, &root.join(&cand)) {
            umbrella_ctx.push(SeedFile {
                path: cand,
                reason: "extension metadata".to_string(),
            });
        }
    }
    seeds.push(FeatureSeed {
        summary: format!("PHP extension `{ext_name}` declared by {entry_config} (root-level)"),
        source: "php-ext-root",
        confidence: FeatureConfidence::High,
        entry_symbol: Some(ext_name.clone()),
        tags: vec![
            "php".to_string(),
            "php-extension".to_string(),
            "library".to_string(),
        ],
        owned_files: umbrella_owned,
        context_files: umbrella_ctx,
        test_prefixes: vec!["tests".to_string()],
        ..FeatureSeed::new(
            FeatureKind::Library,
            Language::Php,
            format!("PHP extension `{ext_name}`"),
            entry_config.to_string(),
        )
    });
    let api_context = root_php_extension_api_context(root, &ext_name, entry_config, &header_path);
    seeds.extend(php_extension_api_seeds(
        ctx,
        root,
        api_context,
        vec!["tests".to_string()],
    ));

    let prefix = format!("{ext_name}_");
    let mut module_files: Vec<(String, String)> = Vec::new(); // (filename, stem)
    for fname in ctx.list_dir_files(root, |rel| rel.starts_with(&prefix)) {
        let Some(stem) = fname
            .strip_suffix(".cpp")
            .or_else(|| fname.strip_suffix(".cc"))
            .or_else(|| fname.strip_suffix(".c"))
        else {
            continue;
        };
        if stem.ends_with("_arginfo") {
            continue;
        }
        let stem = stem.to_string();
        module_files.push((fname, stem));
    }
    module_files.sort();
    for (fname, stem) in module_files {
        let part = stem.strip_prefix(&prefix).unwrap_or(&stem).to_string();
        if part.is_empty() {
            continue;
        }
        let language = if fname.ends_with(".c") {
            Language::C
        } else {
            Language::Cpp
        };
        let mut owned = vec![SeedFile {
            path: fname.clone(),
            reason: "module source".to_string(),
        }];
        let sibling_header = format!("{stem}.h");
        if is_safe_file(root, &root.join(&sibling_header)) {
            owned.push(SeedFile {
                path: sibling_header,
                reason: "module header".to_string(),
            });
        }
        seeds.push(FeatureSeed {
            summary: format!("PHP extension `{ext_name}` module file {fname}"),
            source: "php-ext-module",
            confidence: FeatureConfidence::High,
            entry_symbol: Some(stem),
            tags: vec![
                "php".to_string(),
                "php-extension".to_string(),
                "module".to_string(),
            ],
            owned_files: owned,
            context_files: vec![SeedFile {
                path: header_path.clone(),
                reason: "extension public header".to_string(),
            }],
            test_prefixes: vec!["tests".to_string()],
            ..FeatureSeed::new(
                FeatureKind::Library,
                language,
                format!("`{ext_name}` extension module `{part}`"),
                fname,
            )
        });
    }
    Ok(seeds)
}

/// Find the extension's canonical short name from its `php_<name>.h`
/// header. Preference order: a header matching the directory name (the
/// dominant convention), then the first `php_*.h` in alphabetical order.
/// Skips generated `_arginfo.h` / `_internal.h` headers.
fn detect_root_extension_name(ctx: &MapperContext) -> Option<String> {
    let root = ctx.root;
    let dir_name = root
        .file_name()
        .and_then(|s| s.to_str())
        .map(|s| s.trim_start_matches("php_").to_string())
        .unwrap_or_default();
    if !dir_name.is_empty() {
        let rel = format!("php_{dir_name}.h");
        let cand = root.join(&rel);
        if is_safe_file(root, &cand) && ctx.allowed(&rel) {
            return Some(dir_name);
        }
    }
    let mut candidates: Vec<String> = Vec::new();
    for fname in ctx.list_dir_files(root, |rel| {
        rel.starts_with("php_")
            && rel.ends_with(".h")
            && !rel.contains("_arginfo")
            && !rel.contains("_internal")
    }) {
        if let Some(stem) = fname
            .strip_prefix("php_")
            .and_then(|s| s.strip_suffix(".h"))
        {
            candidates.push(stem.to_string());
        }
    }
    candidates.sort();
    candidates.into_iter().next()
}

/// One Laravel route registration extracted from `routes/*.php`.
/// `controller_class` is `None` when the route registers a closure or a
/// non-class-resolved target. Those still produce a per-registration
/// seed but can't be bridged back to a controller file.
#[derive(Debug, Clone)]
struct LaravelRoute {
    file: String,
    verb: String,
    /// Method the auth-sensitive heuristic classifies: `GET` for a
    /// `Route::match` whose declared methods are all safe, otherwise `verb`.
    auth_method: String,
    pattern: String,
    /// Normalized FQCN or unresolved short name; controllers fall back to basename.
    controller_class: Option<String>,
    action: Option<String>,
    /// One-based registration line, carried onto synthesized RouteHandler references.
    line: u32,
}

/// 1-based line number of `byte_off` within `text`.
fn line_at(text: &str, byte_off: usize) -> u32 {
    let off = byte_off.min(text.len());
    (text[..off].bytes().filter(|&b| b == b'\n').count() as u32) + 1
}

fn laravel_match_methods(registration: &str, verb_offset: usize) -> Vec<String> {
    let Some(after_name) = registration
        .get(verb_offset..)
        .filter(|tail| tail.starts_with("match"))
        .map(|_| verb_offset + "match".len())
    else {
        return Vec::new();
    };
    let Some(paren) = registration[after_name..].find('(').map(|i| after_name + i) else {
        return Vec::new();
    };
    let match_start = paren + 1;
    let Some(open) = registration[match_start..]
        .find('[')
        .map(|i| match_start + i)
    else {
        return Vec::new();
    };
    let Some(close) = registration[open..].find(']').map(|i| open + i) else {
        return Vec::new();
    };
    // Every element must be a quoted method literal; one constant or
    // variable leaves the set unknown, and the caller then fails closed.
    let mut methods = Vec::new();
    for element in registration[open + 1..close].split(',') {
        let element = element.trim();
        if element.is_empty() {
            continue;
        }
        let bytes = element.as_bytes();
        let quoted = bytes.len() > 2
            && matches!(bytes[0], b'\'' | b'"')
            && bytes[bytes.len() - 1] == bytes[0]
            && bytes[1..bytes.len() - 1]
                .iter()
                .all(u8::is_ascii_alphabetic);
        if !quoted {
            return Vec::new();
        }
        methods.push(element[1..element.len() - 1].to_ascii_uppercase());
    }
    methods
}

fn laravel_auth_method(verb: &str, registration: &str, verb_offset: usize) -> String {
    if verb != "MATCH" {
        return verb.to_string();
    }
    let methods = laravel_match_methods(registration, verb_offset);
    // An unparseable method list stays `MATCH`, which the heuristic treats as
    // state-changing: unknown fails closed.
    if !methods.is_empty()
        && methods
            .iter()
            .all(|method| matches!(method.as_str(), "GET" | "HEAD"))
    {
        "GET".to_string()
    } else {
        verb.to_string()
    }
}

fn parse_laravel_routes(ctx: &MapperContext) -> Result<Vec<LaravelRoute>> {
    let root = ctx.root;
    let mut out = Vec::new();
    let routes_dir = root.join("routes");
    if !ctx.is_eligible_dir(&routes_dir) {
        return Ok(out);
    }
    if let Err(err) = std::fs::read_dir(&routes_dir) {
        ctx.record_walk_error(format!("cannot read `routes`: {err}"));
        return Ok(out);
    }
    // Capture fluent calls before the verb so each registration inherits its prefixes.
    let route_re = Regex::new(
        r#"(?ms)Route::((?:[A-Za-z_]\w*\s*\((?:[^;{}'"]|'[^']*'|"[^"]*")*?\)\s*->\s*)*)(get|post|put|patch|delete|options|any|match|resource|apiResource)\s*\(\s*(?:\[[^\]]*\]\s*,\s*)?['"]([^'"]*)['"]"#,
    )?;
    // Match only the group opener; php_block_end handles nested braces.
    let controller_group_re = Regex::new(
        r#"(?ms)Route::((?:[A-Za-z_]\w*\s*\((?:[^;{}'"]|'[^']*'|"[^"]*")*?\)\s*->\s*)*)controller\s*\(\s*(\\?[A-Za-z_][A-Za-z0-9_\\]*)::class\s*\)\s*->\s*((?:[A-Za-z_]\w*\s*\((?:[^;{}'"]|'[^']*'|"[^"]*")*?\)\s*->\s*)*)group\s*\(\s*(?:(\[(?:[^\[\]]|\[[^\]]*\])*\])\s*,\s*)?(?:static\s+)?(?:function\s*\([^)]*\)(?:\s*use\s*\([^)]*\))?|fn\s*\([^)]*\))(?:\s*:\s*\w+)?\s*\{"#,
    )?;
    // Plain groups allow one nested options array (e.g. middleware => ['auth']).
    // Chain matches cannot cross closure bodies; php_block_end finds their extent.
    let group_re = Regex::new(
        r#"(?ms)Route::((?:[A-Za-z_]\w*\s*\((?:[^;{}'"]|'[^']*'|"[^"]*")*?\)\s*->\s*)*)group\s*\(\s*(?:(\[(?:[^\[\]]|\[[^\]]*\])*\])\s*,\s*)?(?:static\s+)?(?:function\s*\([^)]*\)(?:\s*use\s*\([^)]*\))?|fn\s*\([^)]*\))(?:\s*:\s*\w+)?\s*\{"#,
    )?;
    let providers = read_route_providers(ctx);
    for file in ["web.php", "api.php", "console.php", "channels.php"] {
        let rel = format!("routes/{file}");
        if !ctx.allowed(&rel) {
            continue;
        }
        let path = routes_dir.join(file);
        match std::fs::symlink_metadata(&path) {
            Ok(_) => {}
            Err(err)
                if matches!(
                    err.kind(),
                    std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory
                ) =>
            {
                continue;
            }
            Err(err) => {
                ctx.record_walk_error(format!("cannot inspect `routes/{file}`: {err}"));
                continue;
            }
        }
        if !is_safe_file(root, &path) {
            continue;
        }
        let rel = rel_path(root, &path);
        if !ctx.allowed(&rel) {
            continue;
        }
        let Some(raw) = ctx.read_source_file(&path) else {
            continue;
        };
        // Comments must not create routes; preserve literal paths and match offsets.
        let scanned = strip_php_comments_preserving_strings(&raw);
        let imports = parse_php_use_imports(&scanned);
        let scope = RouteScope {
            prefixes: file_default_route_prefixes(file),
            namespace: route_file_namespace(&providers, file),
            controller: None,
        };

        let scan = RouteScan {
            scanned: &scanned,
            rel: &rel,
            imports: &imports,
            route_re: &route_re,
            group_re: &group_re,
            controller_group_re: &controller_group_re,
        };
        scan_route_region(&scan, &scanned, 0, &scope, 0, &mut out);
    }
    Ok(out)
}

/// Deepest route-group nesting walked. Real apps nest a handful of
/// levels; the cap only bounds pathological or generated input.
const MAX_ROUTE_GROUP_DEPTH: usize = 8;

/// Immutable per-file context for the recursive route scan.
struct RouteScan<'a> {
    scanned: &'a str,
    rel: &'a str,
    imports: &'a std::collections::HashMap<String, String>,
    route_re: &'a Regex,
    group_re: &'a Regex,
    controller_group_re: &'a Regex,
}

/// What the routes of a region inherit from the groups around it.
struct RouteScope {
    prefixes: Vec<String>,
    /// Put before the controllers that routes name as strings; empty for none,
    /// `None` when the source doesn't spell it out.
    namespace: Option<String>,
    controller: Option<String>,
}

/// One route group awaiting descent, with the scope its inner routes inherit.
struct PendingGroup<'r> {
    start: usize,
    end: usize,
    body: &'r str,
    body_start: usize,
    scope: RouteScope,
    /// Controller groups sort ahead of the plain-group match covering the
    /// identical span, so the plain duplicate drops out as "nested".
    controller_first: u8,
}

impl RouteScope {
    /// The scope inside a group, from its fluent calls and its options array.
    fn enter(&self, chains: &[&str], options: &str, controller: Option<String>) -> RouteScope {
        let mut prefixes = self.prefixes.clone();
        let mut namespace = self.namespace.clone();
        for chain in chains {
            prefixes.extend(fluent_route_prefixes(chain));
            if let Some(m) = fluent_namespace_re().find(chain) {
                namespace = self.nested_namespace(&chain[m.end()..]);
            }
        }
        prefixes.extend(array_route_prefixes(options));
        if let Some(value) = php_array_value(options, "namespace") {
            namespace = self.nested_namespace(value);
        }
        RouteScope {
            prefixes,
            namespace,
            controller,
        }
    }

    /// `RouteGroup::formatNamespace` of Laravel 5.8 and later, for the group
    /// namespace `value` starts with: a leading `\` replaces the outer one.
    fn nested_namespace(&self, value: &str) -> Option<String> {
        if value.starts_with("null") {
            return self.namespace.clone();
        }
        let inner = php_whole_string(value)?;
        if inner.starts_with('\\') {
            return Some(inner.trim_matches('\\').to_string());
        }
        self.namespace
            .as_deref()
            .map(|outer| join_namespace(outer, &inner))
    }

    /// `Router::prependGroupNamespace` of Laravel 10 and later. Before, a name
    /// that already had the namespace got it twice.
    fn named_class(&self, class: &str) -> Option<String> {
        if let Some(absolute) = class.strip_prefix('\\') {
            return Some(absolute.to_string());
        }
        let outer = self.namespace.as_deref()?;
        Some(if class.starts_with(outer) {
            class.to_string()
        } else {
            join_namespace(outer, class)
        })
    }
}

fn join_namespace(outer: &str, inner: &str) -> String {
    let inner = inner.trim_matches('\\');
    if outer.is_empty() || inner.is_empty() {
        format!("{outer}{inner}")
    } else {
        format!("{outer}\\{inner}")
    }
}

/// The controller class and method a route names in `arguments`, the text after
/// its URI: `[X::class, 'm']`, `X::class`, `'X@m'`, one of these as the `uses`
/// of an options array, or only a method of the class its controller group
/// supplies. For a resource a bare string is a class.
fn route_handler(
    arguments: &str,
    is_resource: bool,
    imports: &std::collections::HashMap<String, String>,
    scope: &RouteScope,
) -> (Option<String>, Option<String>) {
    let Some(arguments) = arguments.trim_start().strip_prefix(',') else {
        return (None, None);
    };
    let arguments = arguments.trim_start();
    let value = php_array_value(arguments, "uses").unwrap_or(arguments);
    if let Some(cap) = class_handler_re().captures(value) {
        let method = cap.get(2).or_else(|| cap.get(3));
        return (
            Some(resolve_imported_class(imports, &cap[1])),
            method.map(|m| m.as_str().to_string()),
        );
    }
    let Some(name) = php_whole_string(value) else {
        return (None, None);
    };
    let (class, method) = match name.split_once('@') {
        Some((class, method)) => (class, Some(method)),
        None if is_resource => (name.as_str(), None),
        None => match &scope.controller {
            Some(class) => return (Some(class.clone()), Some(name)),
            None => (name.as_str(), None),
        },
    };
    if !php_class_name_re().is_match(class) {
        return (None, None);
    }
    match scope.named_class(class) {
        Some(class) => (Some(class), method.map(str::to_string)),
        None => (None, None),
    }
}

/// The string literal that is the whole PHP expression `text` starts with. One
/// that is concatenated or interpolates a variable has no fixed value.
fn php_whole_string(text: &str) -> Option<String> {
    let (value, rest) = php_string_literal(text)?;
    rest.trim_start()
        .starts_with([',', ')', ']', ';'])
        .then_some(value)
}

/// The string literal `text` starts with, and the text after it.
fn php_string_literal(text: &str) -> Option<(String, &str)> {
    let quote = text.chars().next().filter(|c| matches!(c, '\'' | '"'))?;
    let mut value = String::new();
    let mut chars = text.char_indices().skip(1).peekable();
    while let Some((i, c)) = chars.next() {
        match c {
            _ if c == quote => return Some((value, &text[i + 1..])),
            '$' if quote == '"' => return None,
            '\\' => {
                let escaped = chars.next_if(|&(_, next)| next == '\\' || next == quote);
                value.push(escaped.map_or(c, |(_, next)| next));
            }
            _ => value.push(c),
        }
    }
    None
}

/// The text after `'key' =>` in the PHP array that `text` starts with. Keys of
/// nested arrays and calls don't count.
fn php_array_value<'a>(text: &'a str, key: &str) -> Option<&'a str> {
    if !text.starts_with('[') && !text.starts_with("array(") {
        return None;
    }
    let mut depth = 0usize;
    let mut rest = text;
    while let Some(c) = rest.chars().next() {
        if matches!(c, '\'' | '"') {
            let end = rest.len() - php_skip_string(rest).len();
            let literal = rest.get(1..end - 1);
            rest = &rest[end..];
            if depth == 1
                && literal == Some(key)
                && let Some(value) = rest.trim_start().strip_prefix("=>")
            {
                return Some(value.trim_start());
            }
            continue;
        }
        match c {
            '[' | '(' | '{' => depth += 1,
            ']' | ')' | '}' => {
                depth -= 1;
                if depth == 0 {
                    return None;
                }
            }
            _ => {}
        }
        rest = &rest[c.len_utf8()..];
    }
    None
}

/// The text after the quoted string `text` starts with.
fn php_skip_string(text: &str) -> &str {
    let bytes = text.as_bytes();
    let mut i = 1;
    while i < bytes.len() && bytes[i] != bytes[0] {
        i += if bytes[i] == b'\\' { 2 } else { 1 };
    }
    text.get(i + 1..).unwrap_or("")
}

/// The `app/Providers` classes, without their comments. In apps made before
/// Laravel 11, `RouteServiceProvider` loads the route files there, often in a
/// group that has a namespace.
fn read_route_providers(ctx: &MapperContext) -> Vec<String> {
    let dir = ctx.root.join("app/Providers");
    ctx.list_dir_files(&dir, |rel| rel.ends_with(".php"))
        .iter()
        .filter_map(|rel| ctx.read_source_file(&ctx.root.join(rel)))
        .map(|raw| strip_php_comments_preserving_strings(&raw))
        .collect()
}

/// The namespace `providers` give the group that loads `routes/{file}`, in the
/// form of `RouteScope::namespace`.
fn route_file_namespace(providers: &[String], file: &str) -> Option<String> {
    let property = |provider: &str| match provider_namespace_re().find(provider) {
        Some(m) if !provider[m.end()..].starts_with("null") => {
            php_whole_string(&provider[m.end()..]).map(|ns| ns.trim_matches('\\').to_string())
        }
        _ => Some(String::new()),
    };
    let needle = format!("routes/{file}");
    let Some((provider, loaded)) = providers
        .iter()
        .find_map(|provider| Some((provider.as_str(), provider.find(&needle)?)))
    else {
        // Loaded somewhere else. A provider's own namespace may apply or not.
        return providers
            .iter()
            .all(|provider| property(provider).is_some_and(|ns| ns.is_empty()))
            .then(String::new);
    };
    // The group's own calls: after the previous route file and inside the
    // method that loads this one.
    let before = &provider[..loaded];
    let method = php_method_re().find_iter(before).last().map(|m| m.end());
    let group = &before[method.max(before.rfind("routes/")).unwrap_or(0)..];
    let Some(m) = group_namespace_re().find_iter(group).last() else {
        return Some(String::new());
    };
    let value = &provider[loaded - group.len() + m.end()..];
    let Some(rest) = value.strip_prefix("$this->namespace") else {
        return php_whole_string(value).map(|ns| ns.trim_matches('\\').to_string());
    };
    let outer = property(provider)?;
    let rest = rest.trim_start();
    match rest.strip_prefix('.') {
        Some(suffix) => {
            php_whole_string(suffix.trim_start()).map(|inner| join_namespace(&outer, &inner))
        }
        None => rest.starts_with([',', ')', ']']).then_some(outer),
    }
}

fn span_contains(outer: (usize, usize), start: usize, end: usize) -> bool {
    start >= outer.0 && end <= outer.1
}

/// Byte index of the `}` closing the block whose `{` sits at `open`, or
/// `None` when the source is unbalanced. Quoted strings are skipped so a
/// brace inside a route pattern or message can't unbalance the count.
/// Both ends are ASCII, so the returned index is a char boundary.
fn php_block_end(text: &str, open: usize) -> Option<usize> {
    let bytes = text.as_bytes();
    if bytes.get(open) != Some(&b'{') {
        return None;
    }
    let mut depth = 0usize;
    let mut quote: Option<u8> = None;
    let mut i = open;
    while i < bytes.len() {
        let b = bytes[i];
        match quote {
            Some(q) => {
                if b == b'\\' {
                    i += 2;
                    continue;
                }
                if b == q {
                    quote = None;
                }
            }
            None => match b {
                b'\'' | b'"' => quote = Some(b),
                b'{' => depth += 1,
                b'}' => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        return Some(i);
                    }
                }
                _ => {}
            },
        }
        i += 1;
    }
    None
}

/// Walk one region of a routes file, descending into each nested
/// `Route::group(...)` so an inner group's prefix composes onto its
/// ancestors' instead of replacing them. `base` is the region's byte
/// offset within the file, keeping reported line numbers absolute.
fn scan_route_region(
    scan: &RouteScan<'_>,
    region: &str,
    base: usize,
    scope: &RouteScope,
    depth: usize,
    out: &mut Vec<LaravelRoute>,
) {
    if depth > MAX_ROUTE_GROUP_DEPTH {
        return;
    }

    // Recurse only into outermost groups so nested prefixes compose once.
    let mut candidates: Vec<PendingGroup<'_>> = Vec::new();

    for cap in scan.controller_group_re.captures_iter(region) {
        let Some(whole) = cap.get(0) else { continue };
        let text = |group: usize| cap.get(group).map_or("", |m| m.as_str());
        let Some(close) = php_block_end(region, whole.end() - 1) else {
            continue;
        };
        candidates.push(PendingGroup {
            start: whole.start(),
            end: close + 1,
            body: &region[whole.end()..close],
            body_start: whole.end(),
            scope: scope.enter(
                &[text(1), text(3)],
                text(4),
                Some(resolve_imported_class(scan.imports, text(2))),
            ),
            controller_first: 0,
        });
    }

    for cap in scan.group_re.captures_iter(region) {
        let Some(whole) = cap.get(0) else { continue };
        let chain = cap.get(1).map(|m| m.as_str()).unwrap_or("");
        // A `controller(...)` group whose class did not resolve. Leave its
        // body to this level's own scan rather than claiming it.
        if chain.contains("controller(") {
            continue;
        }
        let Some(close) = php_block_end(region, whole.end() - 1) else {
            continue;
        };
        candidates.push(PendingGroup {
            start: whole.start(),
            end: close + 1,
            body: &region[whole.end()..close],
            body_start: whole.end(),
            scope: scope.enter(
                &[chain],
                cap.get(2).map_or("", |m| m.as_str()),
                scope.controller.clone(),
            ),
            controller_first: 1,
        });
    }

    // Outermost-first ordering: a container always precedes what it holds,
    // so a single sweep against the last kept span drops nested entries.
    candidates.sort_by_key(|g| (g.start, std::cmp::Reverse(g.end), g.controller_first));
    let mut owned: Vec<(usize, usize)> = Vec::new();
    for group in candidates {
        if owned
            .last()
            .is_some_and(|last| span_contains(*last, group.start, group.end))
        {
            continue;
        }
        owned.push((group.start, group.end));
        scan_route_region(
            scan,
            group.body,
            base + group.body_start,
            &group.scope,
            depth + 1,
            out,
        );
    }

    // Routes belonging to this level: everything not inside a nested group.
    for cap in scan.route_re.captures_iter(region) {
        let Some(whole) = cap.get(0) else { continue };
        if owned
            .iter()
            .any(|o| span_contains(*o, whole.start(), whole.end()))
        {
            continue;
        }
        let verb = cap
            .get(2)
            .map(|m| m.as_str().to_uppercase())
            .unwrap_or_default();
        let auth_method = laravel_auth_method(
            &verb,
            whole.as_str(),
            cap.get(2).map(|m| m.start() - whole.start()).unwrap_or(0),
        );
        let pattern = cap.get(3).map(|m| m.as_str()).unwrap_or("");
        if verb.is_empty() {
            continue;
        }
        // An empty URI is the group's own route, but only as a whole argument:
        // `'' . $path` says nothing about the URI.
        if pattern.is_empty()
            && !cap
                .get(3)
                .and_then(|m| region.get(m.end() + 1..))
                .is_some_and(|rest| rest.trim_start().starts_with([',', ')']))
        {
            continue;
        }
        let full: Vec<String> = scope
            .prefixes
            .iter()
            .cloned()
            .chain(fluent_route_prefixes(
                cap.get(1).map(|m| m.as_str()).unwrap_or(""),
            ))
            .collect();
        let arguments = cap.get(3).and_then(|m| region.get(m.end() + 1..));
        let (controller_class, action) = route_handler(
            arguments.unwrap_or(""),
            verb.ends_with("RESOURCE"),
            scan.imports,
            scope,
        );
        out.push(LaravelRoute {
            file: scan.rel.to_string(),
            verb,
            auth_method,
            pattern: route_uri_with_prefixes(&full, pattern),
            controller_class,
            action,
            line: line_at(scan.scanned, base + whole.start()),
        });
    }
}

/// Map PHP import names and aliases to the full names they stand for, for
/// single, comma-separated and grouped (`use A\{B, C as D};`) class imports.
fn parse_php_use_imports(source: &str) -> std::collections::HashMap<String, String> {
    let mut out = std::collections::HashMap::new();
    for cap in php_use_import_re().captures_iter(source) {
        let prefix = cap.get(1).map_or("", |m| m.as_str());
        let clauses = cap.get(2).or_else(|| cap.get(3)).map_or("", |m| m.as_str());
        for clause in clauses.split(',') {
            let words: Vec<&str> = clause.split_whitespace().collect();
            // Anything else is a `function` or `const` import.
            let (name, alias) = match words[..] {
                [name] => (name, name.rsplit('\\').next().unwrap_or(name)),
                [name, _as, alias] => (name, alias),
                _ => continue,
            };
            let fqcn = format!("{prefix}{name}");
            out.insert(alias.to_string(), fqcn.trim_start_matches('\\').to_string());
        }
    }
    out
}

/// Resolve a class reference written at a route call site to its fully
/// qualified name: one with a leading `\` is already complete, and in any
/// other the first segment goes through the `use` map (`Api\User` after
/// `use App\Http\Controllers\Api;`).
fn resolve_imported_class(
    imports: &std::collections::HashMap<String, String>,
    raw: &str,
) -> String {
    if let Some(absolute) = raw.strip_prefix('\\') {
        return absolute.to_string();
    }
    let first = raw.split('\\').next().unwrap_or(raw);
    // A name with no import stays as written, so `laravel_controllers` can
    // still match a short one by basename.
    match imports.get(first) {
        Some(full) => format!("{full}{}", &raw[first.len()..]),
        None => raw.to_string(),
    }
}

// These run once per route file, route or group registration, or controller
// file, so each regex is compiled once rather than on every call.
fn fluent_prefix_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r#"\bprefix\s*\(\s*['"]([^'"]*)['"]\s*\)"#).expect("prefix regex must compile")
    })
}

fn fluent_namespace_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"\bnamespace\s*\(\s*").expect("fluent namespace regex must compile")
    })
}

fn group_namespace_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r#"\bnamespace(?:\s*\(|['"]\s*=>)\s*"#)
            .expect("group namespace regex must compile")
    })
}

fn provider_namespace_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"\$namespace\s*=\s*").expect("provider namespace regex must compile")
    })
}

fn php_method_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\bfunction\s+[A-Za-z_]").expect("method regex must compile"))
}

fn class_handler_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r#"^(?:\[\s*)?(\\?[A-Za-z_][A-Za-z0-9_\\]*)::class(?:\s*,\s*['"]([^'"]+)['"]|\s*\.\s*['"]@([^'"]+)['"])?"#,
        )
        .expect("class handler regex must compile")
    })
}

fn php_class_name_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"^\\?[A-Za-z_]\w*(?:\\[A-Za-z_]\w*)*$").expect("class name regex must compile")
    })
}

fn php_use_import_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?m)^\s*use\s+(?:([\w\\]+\\)\s*\{([\w\\,\s]*)\}|([\w\\,\s]+?))\s*;")
            .expect("use regex must compile")
    })
}

fn php_namespace_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?m)^\s*namespace\s+([A-Za-z_\\][A-Za-z0-9_\\]*)\s*;")
            .expect("namespace regex must compile")
    })
}

fn php_class_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?m)^\s*(?:abstract\s+|final\s+)?class\s+([A-Za-z_][A-Za-z0-9_]*)")
            .expect("class regex must compile")
    })
}

fn fluent_route_prefixes(chain: &str) -> Vec<String> {
    fluent_prefix_re()
        .captures_iter(chain)
        .filter_map(|c| c.get(1).map(|m| m.as_str().to_string()))
        .filter(|p| !p.is_empty())
        .collect()
}

/// Prefix declared in the array-options form of a route group,
/// `Route::group(['prefix' => 'admin'], …)`. Laravel treats this as
/// equivalent to the fluent `->prefix('admin')->group(…)` chain.
fn array_route_prefixes(options: &str) -> Vec<String> {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| {
        Regex::new(r#"['"]prefix['"]\s*=>\s*['"]([^'"]*)['"]"#)
            .expect("valid route group options prefix regex")
    });
    re.captures_iter(options)
        .filter_map(|c| c.get(1).map(|m| m.as_str().to_string()))
        .filter(|p| !p.is_empty())
        .collect()
}

/// Implicit file-level prefix. Laravel's default route service provider
/// auto-prefixes routes in `routes/api.php` with `api/`; web.php and
/// the others carry no implicit prefix.
fn file_default_route_prefixes(file: &str) -> Vec<String> {
    if file == "api.php" {
        vec!["api".to_string()]
    } else {
        Vec::new()
    }
}

/// Join normalized prefixes and URI, preserving the URI's leading-slash convention.
fn route_uri_with_prefixes(prefixes: &[String], uri: &str) -> String {
    let mut parts: Vec<String> = prefixes
        .iter()
        .map(|p| p.trim_matches('/').to_string())
        .filter(|p| !p.is_empty())
        .collect();
    let cleaned = uri.trim_matches('/');
    if !cleaned.is_empty() {
        parts.push(cleaned.to_string());
    }
    let joined = parts.join("/");
    if joined.is_empty() {
        return "/".to_string();
    }
    if uri.starts_with('/') {
        format!("/{joined}")
    } else {
        joined
    }
}

/// Link route files to handler methods using the parser's Namespace\Class\method
/// naming convention. Closures and unresolved class/action pairs emit no edge.
pub(crate) fn laravel_route_handler_refs(ctx: &MapperContext) -> Result<Vec<Reference>> {
    let routes = parse_laravel_routes(ctx)?;
    let mut refs = Vec::new();
    for r in &routes {
        let (Some(class), Some(action)) = (&r.controller_class, &r.action) else {
            continue;
        };
        refs.push(Reference {
            macro_mask: 0,
            from_file: r.file.clone(),
            from_symbol: None,
            to_name: format!("{class}\\{action}"),
            kind: ReferenceKind::RouteHandler,
            line: r.line,
            col: 0,
            lazy: false,
            type_checking: false,
            to: None,
            from_line: None,
            is_test: false,
        });
    }
    Ok(refs)
}

fn laravel_route_seeds(routes: &[LaravelRoute]) -> Vec<FeatureSeed> {
    routes
        .iter()
        .map(|r| {
            let route = format!("{} {}", r.verb, r.pattern);
            FeatureSeed {
                summary: format!("Route registered in {}", r.file),
                source: "laravel-route",
                confidence: FeatureConfidence::High,
                entry_route: Some(route.clone()),
                tags: {
                    let mut tags = vec![
                        "php".to_string(),
                        "framework:laravel".to_string(),
                        "route".to_string(),
                    ];
                    if route_is_auth_sensitive(&r.auth_method, &r.pattern) {
                        tags.push(AUTH_SENSITIVE_TAG.to_string());
                    }
                    tags
                },
                test_prefixes: vec!["tests/Feature".to_string(), "tests".to_string()],
                ..FeatureSeed::new(
                    FeatureKind::Route,
                    Language::Php,
                    format!("Laravel route `{route}`"),
                    r.file.clone(),
                )
            }
        })
        .collect()
}

/// Heuristic: a project is "Laravel" if it has a `composer.json` listing
/// `laravel/framework` or it has an `artisan` script at the root. Kept
/// loose to catch real Laravel apps that don't pin the framework dep
/// directly (workspace setups, modular monoliths).
fn is_laravel_project(root: &Path, composer: Option<&Value>) -> bool {
    if is_safe_file(root, &root.join("artisan")) {
        return true;
    }
    let Some(composer) = composer else {
        return false;
    };
    for field in ["require", "require-dev"] {
        if let Some(map) = composer.get(field).and_then(|v| v.as_object())
            && map.contains_key("laravel/framework")
        {
            return true;
        }
    }
    false
}

/// Map controllers to the routes that target them.
fn laravel_controllers(ctx: &MapperContext, routes: &[LaravelRoute]) -> Result<Vec<FeatureSeed>> {
    let root = ctx.root;
    let controllers_dir = root.join("app/Http/Controllers");
    if !is_safe_dir(root, &controllers_dir) {
        return Ok(Vec::new());
    }
    let files = walk_php_files(ctx, &controllers_dir);
    let mut out = Vec::with_capacity(files.len());
    for rel in files {
        let abs = root.join(&rel);
        let raw = ctx.read_source_file(&abs).unwrap_or_default();
        let class_short = rel
            .rsplit('/')
            .next()
            .and_then(|f| f.strip_suffix(".php"))
            .unwrap_or("Controller")
            .to_string();
        let class_fqcn = php_declared_class_fqcn(&raw).unwrap_or_else(|| class_short.clone());
        // Use basename matching only when import resolution left a short class name.
        let owned_routes: Vec<&LaravelRoute> = routes
            .iter()
            .filter(|r| match &r.controller_class {
                Some(c) if c.contains('\\') => c == &class_fqcn,
                Some(c) => c == &class_short,
                None => false,
            })
            .collect();
        let route_summary = if owned_routes.is_empty() {
            format!("Laravel HTTP controller {class_short}.")
        } else {
            let rendered: Vec<String> = owned_routes
                .iter()
                .take(6)
                .map(|r| {
                    if let Some(a) = &r.action {
                        format!("{} {}#{}", r.verb, r.pattern, a)
                    } else {
                        format!("{} {}", r.verb, r.pattern)
                    }
                })
                .collect();
            format!(
                "Laravel HTTP controller for {} ({} routes).",
                rendered.join(", "),
                owned_routes.len()
            )
        };
        let context_files: Vec<SeedFile> = owned_routes
            .iter()
            .map(|r| SeedFile {
                path: r.file.clone(),
                reason: "route definition".to_string(),
            })
            .collect();
        let entry_route = owned_routes
            .first()
            .map(|r| format!("{} {}", r.verb, r.pattern));
        out.push(FeatureSeed {
            summary: route_summary,
            source: "laravel-controller",
            confidence: FeatureConfidence::High,
            entry_symbol: Some(class_short.clone()),
            entry_route,
            tags: vec![
                "php".to_string(),
                "framework:laravel".to_string(),
                "controller".to_string(),
                "http".to_string(),
            ],
            owned_files: vec![SeedFile {
                path: rel.clone(),
                reason: "controller".to_string(),
            }],
            context_files: dedup_seed_files(context_files),
            test_prefixes: vec!["tests/Feature".to_string(), "tests/Unit".to_string()],
            ..FeatureSeed::new(
                FeatureKind::Route,
                Language::Php,
                format!("Laravel controller `{class_short}`"),
                rel,
            )
        });
    }
    Ok(out)
}

fn laravel_form_requests(ctx: &MapperContext) -> Result<Vec<FeatureSeed>> {
    let root = ctx.root;
    let requests_dir = root.join("app/Http/Requests");
    if !is_safe_dir(root, &requests_dir) {
        return Ok(Vec::new());
    }
    let files = walk_php_files(ctx, &requests_dir);
    let mut out = Vec::with_capacity(files.len());
    for rel in files {
        let class_short = rel
            .rsplit('/')
            .next()
            .and_then(|f| f.strip_suffix(".php"))
            .unwrap_or("Request")
            .to_string();
        out.push(FeatureSeed {
            summary: format!("Laravel FormRequest {class_short} in {rel}"),
            source: "laravel-request",
            entry_symbol: Some(class_short.clone()),
            tags: vec![
                "php".to_string(),
                "framework:laravel".to_string(),
                "request".to_string(),
                "validation".to_string(),
            ],
            owned_files: vec![SeedFile {
                path: rel.clone(),
                reason: "form request".to_string(),
            }],
            test_prefixes: vec!["tests/Feature".to_string(), "tests/Unit".to_string()],
            ..FeatureSeed::new(
                FeatureKind::Route,
                Language::Php,
                format!("Laravel request `{class_short}`"),
                rel,
            )
        });
    }
    Ok(out)
}

/// Use the literal Artisan signature's command name, falling back to the class name.
fn laravel_artisan_commands(ctx: &MapperContext) -> Result<Vec<FeatureSeed>> {
    let root = ctx.root;
    let commands_dir = root.join("app/Console/Commands");
    if !is_safe_dir(root, &commands_dir) {
        return Ok(Vec::new());
    }
    let signature_re =
        Regex::new(r#"\$signature\s*=\s*['"]([^'"\s{]+)"#).expect("signature regex must compile");
    let files = walk_php_files(ctx, &commands_dir);
    let mut out = Vec::with_capacity(files.len());
    for rel in files {
        let abs = root.join(&rel);
        let raw = ctx.read_source_file(&abs).unwrap_or_default();
        let class_short = rel
            .rsplit('/')
            .next()
            .and_then(|f| f.strip_suffix(".php"))
            .unwrap_or("Command")
            .to_string();
        let signature = signature_re
            .captures(&raw)
            .and_then(|c| c.get(1).map(|m| m.as_str().to_string()));
        let cmd_name = signature.clone().unwrap_or_else(|| class_short.clone());
        out.push(FeatureSeed {
            summary: match &signature {
                Some(s) => format!("Laravel Artisan command '{s}' in {rel}"),
                None => format!("Laravel Artisan command {class_short}."),
            },
            source: "laravel-artisan-command",
            confidence: FeatureConfidence::High,
            entry_symbol: Some(class_short),
            entry_command: Some(cmd_name.clone()),
            tags: vec![
                "php".to_string(),
                "framework:laravel".to_string(),
                "artisan".to_string(),
                "cli".to_string(),
            ],
            owned_files: vec![SeedFile {
                path: rel.clone(),
                reason: "Artisan command".to_string(),
            }],
            test_prefixes: vec!["tests/Feature".to_string(), "tests/Unit".to_string()],
            ..FeatureSeed::new(
                FeatureKind::CliCommand,
                Language::Php,
                format!("Laravel command `{cmd_name}`"),
                rel,
            )
        });
    }
    Ok(out)
}

/// Limit Composer script features to review/build commands and deploy* entries
/// to keep one-off pipeline scripts out of feature listings.
fn composer_script_seeds(composer: &Value) -> Vec<FeatureSeed> {
    let mut out = Vec::new();
    let Some(scripts) = composer.get("scripts").and_then(|v| v.as_object()) else {
        return out;
    };
    let allow = [
        "setup",
        "dev",
        "test",
        "typecheck",
        "lint",
        "format",
        "analyse",
        "analyze",
    ];
    for (name, val) in scripts {
        if !allow.contains(&name.as_str()) && !name.starts_with("deploy") {
            continue;
        }
        let command = match val {
            Value::String(s) => s.clone(),
            Value::Array(arr) => arr
                .iter()
                .filter_map(|v| v.as_str())
                .collect::<Vec<_>>()
                .join(" && "),
            _ => continue,
        };
        let kind = if name == "test" {
            FeatureKind::TestSuite
        } else {
            FeatureKind::CliCommand
        };
        let tests = if name == "test" {
            vec![SeedTest {
                path: "composer.json".to_string(),
                command: Some("composer test".to_string()),
            }]
        } else {
            Vec::new()
        };
        out.push(FeatureSeed {
            summary: format!("Composer script '{name}': {command}"),
            source: "composer-script",
            entry_symbol: Some(name.clone()),
            entry_command: Some(name.clone()),
            tags: vec![
                "php".to_string(),
                "composer".to_string(),
                "script".to_string(),
            ],
            owned_files: vec![SeedFile {
                path: "composer.json".to_string(),
                reason: "composer script".to_string(),
            }],
            tests,
            ..FeatureSeed::new(
                kind,
                Language::Php,
                format!("Composer script `{name}`"),
                "composer.json",
            )
        });
    }
    out
}

/// Give shared Laravel metadata a project-level owner alongside narrower features.
fn laravel_project_seed(ctx: &MapperContext, composer: Option<&Value>) -> Result<Vec<FeatureSeed>> {
    let root = ctx.root;
    let mut owned: Vec<SeedFile> = Vec::new();
    for (name, reason) in [
        ("composer.json", "Laravel project metadata"),
        ("composer.lock", "Laravel project metadata"),
        ("artisan", "Artisan entrypoint"),
        ("bootstrap/app.php", "application bootstrap"),
    ] {
        if is_safe_file(root, &root.join(name)) && ctx.allowed(name) {
            owned.push(SeedFile {
                path: name.to_string(),
                reason: reason.to_string(),
            });
        }
    }
    if owned.is_empty() {
        return Ok(Vec::new());
    }
    let project_name = composer
        .and_then(|c| c.get("name").and_then(|n| n.as_str()))
        .and_then(|s| s.split('/').next_back().map(|s| s.to_string()))
        .unwrap_or_else(|| {
            root.file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("laravel-app")
                .to_string()
        });
    let mut context = Vec::new();
    for (name, reason) in [
        ("phpunit.xml", "Laravel test configuration"),
        (".env.example", "environment contract"),
        ("config/app.php", "application config"),
        ("config/database.php", "database config"),
        ("routes/web.php", "HTTP routes"),
        ("routes/api.php", "API routes"),
        ("routes/console.php", "scheduled commands"),
    ] {
        if is_safe_file(root, &root.join(name)) {
            context.push(SeedFile {
                path: name.to_string(),
                reason: reason.to_string(),
            });
        }
    }
    let entry_path = owned[0].path.clone();
    Ok(vec![FeatureSeed {
        summary: format!(
            "Laravel project metadata in {}",
            owned
                .iter()
                .map(|f| f.path.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        ),
        source: "laravel-project",
        confidence: FeatureConfidence::High,
        entry_symbol: Some(project_name.clone()),
        tags: vec![
            "php".to_string(),
            "framework:laravel".to_string(),
            "project".to_string(),
        ],
        owned_files: owned,
        context_files: context,
        test_prefixes: vec!["tests".to_string()],
        ..FeatureSeed::new(
            FeatureKind::Service,
            Language::Php,
            format!("Laravel project `{project_name}`"),
            entry_path,
        )
    }])
}

fn laravel_class_dir_seeds(
    ctx: &MapperContext,
    dir: &str,
    source: &'static str,
    kind: FeatureKind,
    title_prefix: &str,
    summary_prefix: &str,
    tags: &[&str],
) -> Result<Vec<FeatureSeed>> {
    let root = ctx.root;
    let base = root.join(dir);
    if !is_safe_dir(root, &base) {
        return Ok(Vec::new());
    }
    let files = walk_php_files(ctx, &base);
    let mut out = Vec::with_capacity(files.len());
    for rel in files {
        let class_short = rel
            .rsplit('/')
            .next()
            .and_then(|f| f.strip_suffix(".php"))
            .unwrap_or("Class")
            .to_string();
        out.push(FeatureSeed {
            summary: format!("{summary_prefix} {class_short} in {rel}"),
            source,
            entry_symbol: Some(class_short.clone()),
            tags: tags.iter().map(|s| s.to_string()).collect(),
            owned_files: vec![SeedFile {
                path: rel.clone(),
                reason: title_prefix.to_lowercase(),
            }],
            test_prefixes: vec!["tests/Feature".to_string(), "tests/Unit".to_string()],
            ..FeatureSeed::new(
                kind,
                Language::Php,
                format!("{title_prefix} `{class_short}`"),
                rel,
            )
        });
    }
    Ok(out)
}

fn laravel_jobs(ctx: &MapperContext) -> Result<Vec<FeatureSeed>> {
    laravel_class_dir_seeds(
        ctx,
        "app/Jobs",
        "laravel-job",
        FeatureKind::Job,
        "Laravel job",
        "Laravel queueable job",
        &["php", "framework:laravel", "job", "async"],
    )
}

fn laravel_services(ctx: &MapperContext) -> Result<Vec<FeatureSeed>> {
    laravel_class_dir_seeds(
        ctx,
        "app/Services",
        "laravel-service",
        FeatureKind::Service,
        "Laravel service",
        "Laravel application service",
        &["php", "framework:laravel", "service"],
    )
}

fn laravel_models(ctx: &MapperContext) -> Result<Vec<FeatureSeed>> {
    laravel_class_dir_seeds(
        ctx,
        "app/Models",
        "laravel-model",
        FeatureKind::Service,
        "Laravel model",
        "Laravel Eloquent model",
        &["php", "framework:laravel", "model", "eloquent", "database"],
    )
}

/// Group migrations into one configuration feature rather than one per file.
fn laravel_migrations(ctx: &MapperContext) -> Result<Vec<FeatureSeed>> {
    laravel_grouped_dir_seed(
        ctx,
        "database/migrations",
        "laravel-migration",
        "Laravel migrations",
        "schema migration",
        &[
            "php",
            "framework:laravel",
            "migration",
            "database",
            "schema",
        ],
    )
}

fn laravel_seeders(ctx: &MapperContext) -> Result<Vec<FeatureSeed>> {
    laravel_grouped_dir_seed(
        ctx,
        "database/seeders",
        "laravel-seeder",
        "Laravel seeders",
        "database seeder",
        &["php", "framework:laravel", "seeder", "database"],
    )
}

fn laravel_grouped_dir_seed(
    ctx: &MapperContext,
    dir: &str,
    source: &'static str,
    title: &str,
    file_reason: &str,
    tags: &[&str],
) -> Result<Vec<FeatureSeed>> {
    let root = ctx.root;
    let base = root.join(dir);
    if !is_safe_dir(root, &base) {
        return Ok(Vec::new());
    }
    let files = walk_php_group_files(ctx, &base, 500);
    if files.is_empty() {
        return Ok(Vec::new());
    }
    let owned_files: Vec<SeedFile> = files
        .iter()
        .take(50)
        .map(|p| SeedFile {
            path: p.clone(),
            reason: file_reason.to_string(),
        })
        .collect();
    Ok(vec![FeatureSeed {
        summary: format!("{title} grouped from {dir} ({} files)", files.len()),
        source,
        entry_symbol: Some(dir.to_string()),
        tags: tags.iter().map(|s| s.to_string()).collect(),
        owned_files,
        ..FeatureSeed::new(
            FeatureKind::Config,
            Language::Php,
            format!("{title} (`{dir}`)"),
            dir,
        )
    }])
}

fn laravel_test_suites(ctx: &MapperContext) -> Result<Vec<FeatureSeed>> {
    let root = ctx.root;
    let mut out = Vec::new();
    for suite in ["Unit", "Feature", "Integration", "Browser"] {
        let rel = format!("tests/{suite}");
        let base = root.join(&rel);
        if !is_safe_dir(root, &base) {
            continue;
        }
        let files = walk_php_group_files(ctx, &base, 500);
        if files.is_empty() {
            continue;
        }
        let owned_files: Vec<SeedFile> = files
            .iter()
            .take(50)
            .map(|p| SeedFile {
                path: p.clone(),
                reason: "test file".to_string(),
            })
            .collect();
        out.push(FeatureSeed {
            summary: format!("PHPUnit / Pest {suite} suite ({} files)", files.len()),
            source: "laravel-test-suite",
            confidence: FeatureConfidence::High,
            entry_symbol: Some(format!("tests/{suite}")),
            test_command: Some("composer test".to_string()),
            tags: vec![
                "php".to_string(),
                "framework:laravel".to_string(),
                "test-suite".to_string(),
                suite.to_lowercase(),
            ],
            owned_files,
            ..FeatureSeed::new(
                FeatureKind::TestSuite,
                Language::Php,
                format!("Laravel {suite} tests"),
                rel.clone(),
            )
        });
    }
    Ok(out)
}

fn php_declared_class_fqcn(source: &str) -> Option<String> {
    let ns = php_namespace_re()
        .captures(source)?
        .get(1)?
        .as_str()
        .to_string();
    let class = php_class_re()
        .captures(source)?
        .get(1)?
        .as_str()
        .to_string();
    Some(format!("{ns}\\{class}"))
}

/// PHP files under `dir` for mappers that emit one feature per file: past
/// `max` files the pass is partial, so features beyond the cap are preserved
/// rather than collected as stale.
/// PHP files under `dir` that become one feature each. A directory over the cap
/// makes every later pass partial, so the cap sits far above real applications.
fn walk_php_files(ctx: &MapperContext, dir: &Path) -> Vec<String> {
    // Unit tests overflow a directory to get a partial pass.
    const MAX_CLASS_FILES: usize = if cfg!(test) { 500 } else { 10_000 };
    ctx.walk_files_matching(dir, MAX_CLASS_FILES, |rel| rel.ends_with(".php"))
}

/// PHP files under `dir` for one grouped feature, which owns a prefix of them
/// and reports their count. The cap keeps the first `max` files of a sorted
/// walk, so the result is the same on every pass and the feature itself always
/// survives; a large migration or test directory must not make every pass
/// partial.
fn walk_php_group_files(ctx: &MapperContext, dir: &Path, max: usize) -> Vec<String> {
    let found = ctx.walk_files_matching(dir, max.saturating_mul(20), |rel| rel.ends_with(".php"));
    if found.len() > max {
        tracing::debug!(
            dir = %dir.display(),
            found = found.len(),
            cap = max,
            "PHP group membership capped"
        );
    }
    found.into_iter().take(max).collect()
}

fn dedup_seed_files(mut v: Vec<SeedFile>) -> Vec<SeedFile> {
    use std::collections::HashSet;
    let mut seen: HashSet<String> = HashSet::new();
    v.retain(|f| seen.insert(f.path.clone()));
    v
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    fn write(root: &Path, rel: &str, content: &str) {
        let p = root.join(rel);
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(p, content).unwrap();
    }

    #[test]
    fn laravel_route_regexes_compile_once() {
        // Each accessor must hand back the same compiled regex on every
        // call; compiling on each call is the cost these statics remove.
        for re in [
            fluent_prefix_re as fn() -> &'static Regex,
            php_use_import_re,
            php_namespace_re,
            php_class_re,
            fluent_namespace_re,
            group_namespace_re,
            provider_namespace_re,
            php_method_re,
            class_handler_re,
            php_class_name_re,
        ] {
            assert!(std::ptr::eq(re(), re()), "{} recompiled", re().as_str());
        }
        assert_eq!(
            fluent_route_prefixes("prefix('a')->prefix(\"b\")->prefix('')->"),
            ["a", "b"]
        );
        let imports = parse_php_use_imports("<?php\nuse App\\A;\nuse \\App\\B as C;\n");
        assert_eq!(imports.get("A").map(String::as_str), Some("App\\A"));
        assert_eq!(imports.get("C").map(String::as_str), Some("App\\B"));
        assert_eq!(
            php_declared_class_fqcn("<?php\nnamespace App\\X;\nfinal class Y {}\n").as_deref(),
            Some("App\\X\\Y")
        );
        assert_eq!(php_declared_class_fqcn("<?php\nclass Y {}\n"), None);
    }

    #[test]
    fn laravel_route_seed_tags_privileged_paths_and_methods() {
        let route = |verb: &str, pattern: &str| LaravelRoute {
            file: "routes/web.php".into(),
            verb: verb.into(),
            auth_method: verb.into(),
            pattern: pattern.into(),
            controller_class: None,
            action: None,
            line: 1,
        };
        let seeds = laravel_route_seeds(&[
            route("POST", "/api/login"),
            route("GET", "/admin/users"),
            route("GET", "/authors"),
            route("HEAD", "/token"),
        ]);
        assert!(seeds[0].tags.iter().any(|tag| tag == AUTH_SENSITIVE_TAG));
        assert!(seeds[1].tags.iter().any(|tag| tag == AUTH_SENSITIVE_TAG));
        assert!(!seeds[2].tags.iter().any(|tag| tag == AUTH_SENSITIVE_TAG));
        assert!(seeds[3].tags.iter().any(|tag| tag == AUTH_SENSITIVE_TAG));
    }

    #[test]
    fn composer_bin_emits_cli_command_seed() {
        let dir = tempdir().unwrap();
        write(
            dir.path(),
            "composer.json",
            r#"{"name":"acme/cli","bin":["bin/acme"]}"#,
        );
        write(dir.path(), "bin/acme", "#!/usr/bin/env php\n<?php\n");
        let seeds = PhpMapper.map(&MapperContext::for_root(dir.path())).unwrap();
        let s = seeds
            .iter()
            .find(|s| s.entry_command.as_deref() == Some("acme"))
            .expect("composer-bin seed");
        assert_eq!(s.kind, FeatureKind::CliCommand);
        assert_eq!(s.source, "composer-bin");
    }

    #[test]
    fn psr4_autoload_emits_library_seed() {
        let dir = tempdir().unwrap();
        write(
            dir.path(),
            "composer.json",
            r#"{"autoload":{"psr-4":{"Acme\\":"src/"}}}"#,
        );
        write(
            dir.path(),
            "src/Foo.php",
            "<?php\nnamespace Acme;\nclass Foo {}\n",
        );
        let seeds = PhpMapper.map(&MapperContext::for_root(dir.path())).unwrap();
        let s = seeds
            .iter()
            .find(|s| s.source == "composer-psr4")
            .expect("psr-4 seed");
        assert_eq!(s.kind, FeatureKind::Library);
        assert_eq!(s.entry_symbol.as_deref(), Some("Acme"));
    }

    #[test]
    fn php_src_extension_detected_by_config_m4() {
        let dir = tempdir().unwrap();
        write(dir.path(), "ext/iconv/config.m4", "PHP_ARG_WITH(iconv,,)\n");
        write(
            dir.path(),
            "ext/iconv/tests/bug001.phpt",
            "--TEST--\nbug\n--FILE--\n<?php\n?>",
        );
        let seeds = PhpMapper.map(&MapperContext::for_root(dir.path())).unwrap();
        let s = seeds
            .iter()
            .find(|s| s.source == "php-ext")
            .expect("php-ext seed");
        assert!(s.title.contains("iconv"));
        assert!(s.tests.iter().any(|t| t.path.contains("bug001.phpt")));
        assert_eq!(s.entry_path, "ext/iconv/config.m4");
    }
    #[test]
    fn laravel_match_uses_declared_methods_for_auth_classification() {
        let dir = tempdir().unwrap();
        write(
            dir.path(),
            "routes/web.php",
            "<?php\nRoute::match(['GET', 'HEAD'], '/safe', fn () => null);\n\
             Route::middleware(['auth'])->match(['POST'], '/write', fn () => null);\n\
             Route::match([Request::METHOD_GET], '/constant', fn () => null);\n\
             Route::match(['GET', $method], '/mixed', fn () => null);\n\
             Route::match(['get', \"head\",], '/lower', fn () => null);\n",
        );
        let routes = parse_laravel_routes(&MapperContext::for_root(dir.path())).unwrap();
        assert_eq!(routes[0].verb, "MATCH", "the route identity keeps its verb");
        assert_eq!(routes[1].verb, "MATCH");
        assert_eq!(routes[0].auth_method, "GET");
        assert_eq!(routes[1].auth_method, "MATCH");
        let seeds = laravel_route_seeds(&routes);
        assert!(!seeds[0].tags.iter().any(|tag| tag == AUTH_SENSITIVE_TAG));
        assert!(seeds[1].tags.iter().any(|tag| tag == AUTH_SENSITIVE_TAG));
        assert_eq!(
            routes[2].auth_method, "MATCH",
            "unparsed methods fail closed"
        );
        assert!(seeds[2].tags.iter().any(|tag| tag == AUTH_SENSITIVE_TAG));
        assert_eq!(
            routes[3].auth_method, "MATCH",
            "a partly parsed list fails closed"
        );
        assert!(seeds[3].tags.iter().any(|tag| tag == AUTH_SENSITIVE_TAG));
        assert_eq!(routes[4].auth_method, "GET");
        assert!(!seeds[4].tags.iter().any(|tag| tag == AUTH_SENSITIVE_TAG));
    }

    #[test]
    fn windows_only_php_ext_uses_config_w32_entry() {
        let dir = tempdir().unwrap();
        write(dir.path(), "ext/wincache/config.w32", "// MSBuild config\n");
        let seeds = PhpMapper.map(&MapperContext::for_root(dir.path())).unwrap();
        let s = seeds
            .iter()
            .find(|s| s.source == "php-ext")
            .expect("php-ext seed");
        assert_eq!(
            s.entry_path, "ext/wincache/config.w32",
            "windows-only ext should anchor on config.w32, got {:?}",
            s.entry_path
        );
    }

    #[test]
    fn laravel_route_extracts_verb_and_path() {
        let dir = tempdir().unwrap();
        write(
            dir.path(),
            "routes/web.php",
            r#"<?php
Route::get('/', fn() => 'home');
Route::post('/api/login', [LoginController::class, 'store']);
"#,
        );
        let seeds = PhpMapper.map(&MapperContext::for_root(dir.path())).unwrap();
        let routes: Vec<&str> = seeds
            .iter()
            .filter(|s| s.source == "laravel-route")
            .filter_map(|s| s.entry_route.as_deref())
            .collect();
        assert!(routes.iter().any(|r| r.starts_with("GET ")));
        assert!(routes.contains(&"POST /api/login"));
    }

    #[test]
    fn laravel_route_ignores_commented_out_routes() {
        let dir = tempdir().unwrap();
        write(
            dir.path(),
            "routes/web.php",
            r#"<?php
// Route::get('/old-home', fn() => 'home');
# Route::post('/old-login', [LoginController::class, 'store']);
/*
Route::delete('/never', fn() => null);
*/
Route::put('/api/profile', [ProfileController::class, 'update']);
"#,
        );
        let seeds = PhpMapper.map(&MapperContext::for_root(dir.path())).unwrap();
        let routes: Vec<&str> = seeds
            .iter()
            .filter(|s| s.source == "laravel-route")
            .filter_map(|s| s.entry_route.as_deref())
            .collect();
        assert!(
            routes.contains(&"PUT /api/profile"),
            "real route dropped after comment stripping: {routes:?}"
        );
        for ghost in ["GET /old-home", "POST /old-login", "DELETE /never"] {
            assert!(
                !routes.contains(&ghost),
                "commented-out route leaked through: {ghost} in {routes:?}"
            );
        }
    }

    #[test]
    fn laravel_controller_seed_resolves_back_to_routes() {
        let dir = tempdir().unwrap();
        write(
            dir.path(),
            "composer.json",
            r#"{"name":"acme/app","require":{"laravel/framework":"^11.0"}}"#,
        );
        write(
            dir.path(),
            "routes/web.php",
            r#"<?php
use App\Http\Controllers\UserController;
Route::get('/users', [UserController::class, 'index']);
Route::post('/users', [UserController::class, 'store']);
"#,
        );
        write(
            dir.path(),
            "app/Http/Controllers/UserController.php",
            r#"<?php
namespace App\Http\Controllers;
class UserController { public function index() {} public function store() {} }
"#,
        );
        let seeds = PhpMapper.map(&MapperContext::for_root(dir.path())).unwrap();
        let c = seeds
            .iter()
            .find(|s| s.source == "laravel-controller")
            .expect("expected laravel-controller seed");
        assert_eq!(c.entry_path, "app/Http/Controllers/UserController.php");
        assert_eq!(c.entry_symbol.as_deref(), Some("UserController"));
        assert!(
            c.summary.contains("GET /users") || c.summary.contains("POST /users"),
            "controller summary should mention bridged routes, got {}",
            c.summary
        );
        let ctx_paths: Vec<&str> = c.context_files.iter().map(|f| f.path.as_str()).collect();
        assert!(
            ctx_paths.contains(&"routes/web.php"),
            "expected routes/web.php in context, got {ctx_paths:?}"
        );
    }

    #[test]
    fn laravel_form_request_emitted() {
        let dir = tempdir().unwrap();
        write(
            dir.path(),
            "composer.json",
            r#"{"name":"acme/app","require":{"laravel/framework":"^11.0"}}"#,
        );
        write(
            dir.path(),
            "app/Http/Requests/StoreUserRequest.php",
            r#"<?php
namespace App\Http\Requests;
class StoreUserRequest { public function rules() { return []; } }
"#,
        );
        let seeds = PhpMapper.map(&MapperContext::for_root(dir.path())).unwrap();
        let r = seeds
            .iter()
            .find(|s| s.source == "laravel-request")
            .expect("expected laravel-request seed");
        assert_eq!(r.entry_path, "app/Http/Requests/StoreUserRequest.php");
        assert_eq!(r.entry_symbol.as_deref(), Some("StoreUserRequest"));
    }

    #[test]
    fn laravel_artisan_command_extracts_signature() {
        let dir = tempdir().unwrap();
        write(
            dir.path(),
            "composer.json",
            r#"{"name":"acme/app","require":{"laravel/framework":"^11.0"}}"#,
        );
        write(dir.path(), "artisan", "#!/usr/bin/env php\n");
        write(
            dir.path(),
            "app/Console/Commands/SyncUsers.php",
            r#"<?php
namespace App\Console\Commands;
use Illuminate\Console\Command;
class SyncUsers extends Command {
    protected $signature = 'users:sync {--force}';
    public function handle() {}
}
"#,
        );
        let seeds = PhpMapper.map(&MapperContext::for_root(dir.path())).unwrap();
        let c = seeds
            .iter()
            .find(|s| s.source == "laravel-artisan-command")
            .expect("expected laravel-artisan-command seed");
        assert_eq!(c.entry_command.as_deref(), Some("users:sync"));
        assert_eq!(c.entry_path, "app/Console/Commands/SyncUsers.php");
    }

    #[test]
    fn laravel_application_layer_skipped_for_non_laravel_projects() {
        let dir = tempdir().unwrap();
        write(
            dir.path(),
            "composer.json",
            r#"{"name":"acme/app","require":{"symfony/console":"^7.0"}}"#,
        );
        write(
            dir.path(),
            "app/Http/Controllers/Whatever.php",
            "<?php namespace App\\Http\\Controllers; class Whatever {}",
        );
        let seeds = PhpMapper.map(&MapperContext::for_root(dir.path())).unwrap();
        assert!(
            !seeds.iter().any(|s| s.source == "laravel-controller"),
            "non-Laravel project must not emit laravel-controller seeds"
        );
    }

    #[test]
    fn php_ext_root_emits_umbrella_and_per_module_seeds() {
        let dir = tempdir().unwrap();
        write(
            dir.path(),
            "config.m4",
            "PHP_NEW_EXTENSION(acme, acme.c, $ext_shared)\n",
        );
        write(
            dir.path(),
            "php_acme.h",
            "#ifndef PHP_ACME_H\n#define PHP_ACME_H\n#endif\n",
        );
        write(dir.path(), "acme.c", "/* main module */\n");
        write(dir.path(), "acme_pie.c", "/* pie chart */\n");
        write(dir.path(), "acme_pie.h", "/* pie header */\n");
        write(dir.path(), "acme_bar.c", "/* bar chart */\n");
        write(dir.path(), "composer.json", r#"{"name":"acme/ext"}"#);
        let seeds = PhpMapper.map(&MapperContext::for_root(dir.path())).unwrap();

        let umbrella = seeds
            .iter()
            .find(|s| s.source == "php-ext-root")
            .expect("expected php-ext-root umbrella seed");
        assert_eq!(umbrella.entry_path, "config.m4");
        assert_eq!(umbrella.entry_symbol.as_deref(), Some("acme"));
        let owned_paths: Vec<&str> = umbrella
            .owned_files
            .iter()
            .map(|f| f.path.as_str())
            .collect();
        assert!(
            owned_paths.contains(&"acme.c"),
            "umbrella should own main module .c"
        );
        assert!(
            owned_paths.contains(&"php_acme.h"),
            "umbrella should own public header"
        );

        let modules: Vec<&FeatureSeed> = seeds
            .iter()
            .filter(|s| s.source == "php-ext-module")
            .collect();
        let module_entries: Vec<&str> = modules.iter().map(|s| s.entry_path.as_str()).collect();
        assert!(
            module_entries.contains(&"acme_pie.c"),
            "expected acme_pie.c module seed"
        );
        assert!(
            module_entries.contains(&"acme_bar.c"),
            "expected acme_bar.c module seed"
        );

        let pie_seed = modules
            .iter()
            .find(|s| s.entry_path == "acme_pie.c")
            .unwrap();
        let pie_owned: Vec<&str> = pie_seed
            .owned_files
            .iter()
            .map(|f| f.path.as_str())
            .collect();
        assert!(
            pie_owned.contains(&"acme_pie.h"),
            "expected sibling header acme_pie.h owned by acme_pie.c seed, got {pie_owned:?}"
        );

        let bar_seed = modules
            .iter()
            .find(|s| s.entry_path == "acme_bar.c")
            .unwrap();
        assert_eq!(
            bar_seed.owned_files.len(),
            1,
            "no sibling header for acme_bar"
        );
    }

    #[test]
    fn php_ext_root_handles_cpp_extension() {
        let dir = tempdir().unwrap();
        write(
            dir.path(),
            "config.m4",
            "PHP_NEW_EXTENSION(clickhouse, clickhouse.cpp)\n",
        );
        write(
            dir.path(),
            "php_clickhouse.h",
            "#ifndef PHP_CLICKHOUSE_H\n#endif\n",
        );
        write(dir.path(), "clickhouse.cpp", "/* main */\n");
        let seeds = PhpMapper.map(&MapperContext::for_root(dir.path())).unwrap();
        let umbrella = seeds
            .iter()
            .find(|s| s.source == "php-ext-root")
            .expect("expected umbrella");
        let owned: Vec<&str> = umbrella
            .owned_files
            .iter()
            .map(|f| f.path.as_str())
            .collect();
        assert!(
            owned.contains(&"clickhouse.cpp"),
            "expected clickhouse.cpp owned"
        );
        assert!(
            !seeds.iter().any(|s| s.source == "php-ext-module"),
            "no per-module seeds when no <name>_*.{{c,cpp}} files exist"
        );
    }

    #[test]
    fn php_ext_root_emits_api_method_and_function_seeds() {
        let dir = tempdir().unwrap();
        write(
            dir.path(),
            "config.m4",
            "PHP_NEW_EXTENSION(clickhouse, clickhouse.cpp)\n",
        );
        write(
            dir.path(),
            "php_clickhouse.h",
            "#ifndef PHP_CLICKHOUSE_H\n#endif\n",
        );
        write(
            dir.path(),
            "clickhouse.stub.php",
            "<?php class ClickHouse { public function select(string $sql): array {} }\n",
        );
        write(
            dir.path(),
            "clickhouse.cpp",
            r#"
                PHP_METHOD(ClickHouse, __construct) {}
                PHP_METHOD(ClickHouse, select) {}
                /* PHP_METHOD(ClickHouse, commentedOut) */
                // PHP_FUNCTION(clickhouse_line_comment)
                const char *example = "PHP_FUNCTION(clickhouse_in_string)";
                PHP_FUNCTION(clickhouse_escape) {}
            "#,
        );
        let seeds = PhpMapper.map(&MapperContext::for_root(dir.path())).unwrap();

        let methods: Vec<&FeatureSeed> = seeds
            .iter()
            .filter(|s| s.source == "php-ext-method")
            .collect();
        let method_symbols: Vec<&str> = methods
            .iter()
            .filter_map(|s| s.entry_symbol.as_deref())
            .collect();
        assert_eq!(
            method_symbols,
            vec!["ClickHouse::__construct", "ClickHouse::select"]
        );
        assert!(methods.iter().all(|s| s.entry_path == "clickhouse.cpp"));
        assert!(methods.iter().all(|s| s.kind == FeatureKind::Library));
        assert!(methods.iter().all(|s| s.language == Language::Php));
        assert!(
            methods.iter().all(|s| s
                .context_files
                .iter()
                .any(|f| f.path == "clickhouse.stub.php")),
            "method seeds should carry stub context"
        );
        assert!(
            !method_symbols.contains(&"ClickHouse::commentedOut"),
            "commented PHP_METHOD must not emit a feature"
        );

        let functions: Vec<&FeatureSeed> = seeds
            .iter()
            .filter(|s| s.source == "php-ext-function")
            .collect();
        assert_eq!(functions.len(), 1);
        assert_eq!(
            functions[0].entry_symbol.as_deref(),
            Some("clickhouse_escape")
        );
        assert_eq!(functions[0].entry_path, "clickhouse.cpp");
    }

    #[test]
    fn php_ext_skips_php_function_inside_if_zero() {
        let dir = tempdir().unwrap();
        write(dir.path(), "ext/demo/config.m4", "PHP_ARG_ENABLE(demo,,)\n");
        write(
            dir.path(),
            "ext/demo/demo.c",
            r#"
                PHP_FUNCTION(demo_active) {}
                #if 0
                PHP_FUNCTION(demo_removed) {}
                #endif
                #if 0 // disabled during refactor
                PHP_FUNCTION(demo_commented) {}
                #endif
            "#,
        );
        let seeds = PhpMapper.map(&MapperContext::for_root(dir.path())).unwrap();
        let symbols: Vec<&str> = seeds
            .iter()
            .filter(|s| s.source == "php-ext-source-group")
            .flat_map(|s| s.entrypoints.iter().map(|entry| entry.symbol.as_str()))
            .collect();
        assert_eq!(symbols, vec!["demo_active"]);
    }

    #[test]
    fn php_src_ext_groups_and_preserves_api_entrypoints() {
        let dir = tempdir().unwrap();
        write(dir.path(), "ext/demo/config.m4", "PHP_ARG_ENABLE(demo,,)\n");
        write(
            dir.path(),
            "ext/demo/demo.c",
            r#"
                PHP_FUNCTION(demo_hello) {}
                PHP_METHOD(Demo, run) {}
            "#,
        );
        let seeds = PhpMapper.map(&MapperContext::for_root(dir.path())).unwrap();

        let groups: Vec<&FeatureSeed> = seeds
            .iter()
            .filter(|s| s.source == "php-ext-source-group")
            .collect();
        assert_eq!(groups.len(), 1);
        let group = groups[0];
        assert_eq!(group.entry_path, "ext/demo");
        assert_eq!(group.language, Language::Php);
        assert_eq!(
            group
                .entrypoints
                .iter()
                .map(|entry| entry.symbol.as_str())
                .collect::<Vec<_>>(),
            ["Demo::run", "demo_hello"]
        );
        assert!(
            group
                .entrypoints
                .iter()
                .all(|entry| entry.path == "ext/demo/demo.c")
        );
        assert_eq!(
            group
                .owned_files
                .iter()
                .map(|file| file.path.as_str())
                .collect::<Vec<_>>(),
            ["ext/demo/demo.c"]
        );
        assert!(
            !seeds
                .iter()
                .any(|seed| matches!(seed.source, "php-ext-function" | "php-ext-method"))
        );
    }

    #[test]
    fn php_ext_root_skips_when_no_extension_header() {
        let dir = tempdir().unwrap();
        write(dir.path(), "config.m4", "AC_INIT([foo], [1.0])\n");
        write(dir.path(), "foo.c", "int main(){return 0;}\n");
        let seeds = PhpMapper.map(&MapperContext::for_root(dir.path())).unwrap();
        assert!(
            !seeds
                .iter()
                .any(|s| matches!(s.source, "php-ext-root" | "php-ext-module")),
            "must not fire on a non-extension autotools repo"
        );
    }

    #[test]
    fn php_ext_root_skips_generated_arginfo_modules() {
        let dir = tempdir().unwrap();
        write(dir.path(), "config.m4", "PHP_NEW_EXTENSION(acme, acme.c)\n");
        write(dir.path(), "php_acme.h", "#endif\n");
        write(dir.path(), "acme.c", "/* main */\n");
        write(dir.path(), "acme_arginfo.h", "/* generated */\n");
        write(dir.path(), "acme_real.c", "/* real module */\n");
        let seeds = PhpMapper.map(&MapperContext::for_root(dir.path())).unwrap();
        let module_entries: Vec<&str> = seeds
            .iter()
            .filter(|s| s.source == "php-ext-module")
            .map(|s| s.entry_path.as_str())
            .collect();
        assert_eq!(module_entries, vec!["acme_real.c"]);
    }

    fn laravel_composer() -> &'static str {
        r#"{"name":"acme/app","require":{"laravel/framework":"^11.0"},"scripts":{"test":"phpunit","lint":"phpcs","deploy-prod":"deploy.sh","unknown":"x"}}"#
    }

    #[test]
    fn composer_scripts_emit_allowlisted_only() {
        let dir = tempdir().unwrap();
        write(dir.path(), "composer.json", laravel_composer());
        let seeds = PhpMapper.map(&MapperContext::for_root(dir.path())).unwrap();
        let scripts: Vec<&str> = seeds
            .iter()
            .filter(|s| s.source == "composer-script")
            .filter_map(|s| s.entry_command.as_deref())
            .collect();
        assert!(scripts.contains(&"test"), "test missing in {scripts:?}");
        assert!(scripts.contains(&"lint"), "lint missing");
        assert!(
            scripts.contains(&"deploy-prod"),
            "deploy-prod missing (deploy* prefix)"
        );
        assert!(
            !scripts.contains(&"unknown"),
            "non-allowlisted 'unknown' leaked"
        );
        let test_seed = seeds
            .iter()
            .find(|s| s.source == "composer-script" && s.entry_command.as_deref() == Some("test"))
            .unwrap();
        assert_eq!(test_seed.kind, FeatureKind::TestSuite);
    }

    #[test]
    fn laravel_project_seed_emits_for_laravel_app() {
        let dir = tempdir().unwrap();
        write(dir.path(), "composer.json", laravel_composer());
        write(dir.path(), "artisan", "#!/usr/bin/env php\n");
        write(dir.path(), "bootstrap/app.php", "<?php return null;");
        let seeds = PhpMapper.map(&MapperContext::for_root(dir.path())).unwrap();
        let s = seeds
            .iter()
            .find(|s| s.source == "laravel-project")
            .expect("laravel-project seed");
        assert_eq!(s.kind, FeatureKind::Service);
        let owned_paths: std::collections::BTreeSet<&str> =
            s.owned_files.iter().map(|f| f.path.as_str()).collect();
        assert!(owned_paths.contains("composer.json"));
        assert!(owned_paths.contains("artisan"));
        assert!(owned_paths.contains("bootstrap/app.php"));
        assert_eq!(s.entry_symbol.as_deref(), Some("app"));
    }

    #[test]
    fn laravel_jobs_models_services_emit_per_class() {
        let dir = tempdir().unwrap();
        write(dir.path(), "composer.json", laravel_composer());
        write(dir.path(), "artisan", "");
        write(
            dir.path(),
            "app/Jobs/SendInvoice.php",
            "<?php namespace App\\Jobs; class SendInvoice {}",
        );
        write(
            dir.path(),
            "app/Services/Billing.php",
            "<?php namespace App\\Services; class Billing {}",
        );
        write(
            dir.path(),
            "app/Models/User.php",
            "<?php namespace App\\Models; class User extends \\Illuminate\\Database\\Eloquent\\Model {}",
        );
        let seeds = PhpMapper.map(&MapperContext::for_root(dir.path())).unwrap();
        let by_source: std::collections::BTreeMap<&str, &FeatureSeed> = seeds
            .iter()
            .filter(|s| {
                matches!(
                    s.source,
                    "laravel-job" | "laravel-service" | "laravel-model"
                )
            })
            .map(|s| (s.source, s))
            .collect();
        let job = by_source.get("laravel-job").expect("job seed");
        assert_eq!(job.kind, FeatureKind::Job);
        assert_eq!(job.entry_symbol.as_deref(), Some("SendInvoice"));
        let svc = by_source.get("laravel-service").expect("service seed");
        assert_eq!(svc.entry_symbol.as_deref(), Some("Billing"));
        let model = by_source.get("laravel-model").expect("model seed");
        assert_eq!(model.entry_symbol.as_deref(), Some("User"));
    }

    #[test]
    fn laravel_migrations_grouped_into_one_config_seed() {
        let dir = tempdir().unwrap();
        write(dir.path(), "composer.json", laravel_composer());
        write(dir.path(), "artisan", "");
        write(
            dir.path(),
            "database/migrations/2024_01_01_create_users.php",
            "<?php return new class {};",
        );
        write(
            dir.path(),
            "database/migrations/2024_01_02_add_email.php",
            "<?php return new class {};",
        );
        let seeds = PhpMapper.map(&MapperContext::for_root(dir.path())).unwrap();
        let mig: Vec<&FeatureSeed> = seeds
            .iter()
            .filter(|s| s.source == "laravel-migration")
            .collect();
        assert_eq!(
            mig.len(),
            1,
            "expected one grouped migration seed, got {}",
            mig.len()
        );
        assert_eq!(mig[0].kind, FeatureKind::Config);
        assert_eq!(mig[0].owned_files.len(), 2);
    }

    #[test]
    fn laravel_test_suites_per_directory() {
        let dir = tempdir().unwrap();
        write(dir.path(), "composer.json", laravel_composer());
        write(dir.path(), "artisan", "");
        write(
            dir.path(),
            "tests/Unit/UserTest.php",
            "<?php class UserTest {}",
        );
        write(
            dir.path(),
            "tests/Feature/AuthTest.php",
            "<?php class AuthTest {}",
        );
        let seeds = PhpMapper.map(&MapperContext::for_root(dir.path())).unwrap();
        let suites: std::collections::BTreeSet<&str> = seeds
            .iter()
            .filter(|s| s.source == "laravel-test-suite")
            .map(|s| s.entry_path.as_str())
            .collect();
        assert!(suites.contains("tests/Unit"));
        assert!(suites.contains("tests/Feature"));
        for s in seeds.iter().filter(|s| s.source == "laravel-test-suite") {
            assert_eq!(s.kind, FeatureKind::TestSuite);
            assert_eq!(s.test_command.as_deref(), Some("composer test"));
        }
    }

    #[test]
    fn non_laravel_project_skips_application_layer_seeds() {
        let dir = tempdir().unwrap();
        write(
            dir.path(),
            "composer.json",
            r#"{"name":"acme/pkg","autoload":{"psr-4":{"Acme\\":"src/"}}}"#,
        );
        write(dir.path(), "src/Foo.php", "<?php class Foo {}");
        write(dir.path(), "app/Jobs/Sneaky.php", "<?php class Sneaky {}");
        let seeds = PhpMapper.map(&MapperContext::for_root(dir.path())).unwrap();
        for src in [
            "laravel-project",
            "laravel-job",
            "laravel-service",
            "laravel-model",
            "laravel-migration",
            "laravel-seeder",
            "laravel-test-suite",
        ] {
            assert!(
                !seeds.iter().any(|s| s.source == src),
                "{src} leaked into non-Laravel project"
            );
        }
    }

    fn laravel_marker(dir: &Path) {
        write(
            dir,
            "composer.json",
            r#"{"require":{"laravel/framework":"^11.0"}}"#,
        );
        write(dir, "artisan", "");
    }

    #[test]
    fn laravel_route_prefix_chain_expands_into_uri() {
        let dir = tempdir().unwrap();
        laravel_marker(dir.path());
        write(
            dir.path(),
            "routes/web.php",
            r#"<?php
use App\Http\Controllers\AdminController;
Route::prefix('admin')->get('/users', [AdminController::class, 'index']);
Route::prefix('admin')->prefix('settings')->get('/general', [AdminController::class, 'general']);
"#,
        );
        let seeds = PhpMapper.map(&MapperContext::for_root(dir.path())).unwrap();
        let routes: Vec<&str> = seeds
            .iter()
            .filter(|s| s.source == "laravel-route")
            .filter_map(|s| s.entry_route.as_deref())
            .collect();
        assert!(
            routes.iter().any(|r| r == &"GET /admin/users"),
            "prefix not expanded: {routes:?}"
        );
        assert!(
            routes.iter().any(|r| r == &"GET /admin/settings/general"),
            "nested prefix not expanded: {routes:?}"
        );
    }

    #[test]
    fn laravel_prefix_group_inherits_prefix_on_inner_routes() {
        let dir = tempdir().unwrap();
        laravel_marker(dir.path());
        write(
            dir.path(),
            "routes/web.php",
            r#"<?php
use App\Http\Controllers\UserController;
Route::prefix('admin')->group(function () {
    Route::get('/users', [UserController::class, 'index']);
    Route::post('/users', [UserController::class, 'store']);
});
"#,
        );
        let seeds = PhpMapper.map(&MapperContext::for_root(dir.path())).unwrap();
        let routes: Vec<&str> = seeds
            .iter()
            .filter(|s| s.source == "laravel-route")
            .filter_map(|s| s.entry_route.as_deref())
            .collect();
        assert!(
            routes.iter().any(|r| r == &"GET /admin/users"),
            "prefix-group prefix not inherited by inner GET: {routes:?}"
        );
        assert!(
            routes.iter().any(|r| r == &"POST /admin/users"),
            "prefix-group prefix not inherited by inner POST: {routes:?}"
        );
        assert!(
            !routes.iter().any(|r| r == &"GET /users"),
            "inner route double-emitted without prefix: {routes:?}"
        );
    }

    #[test]
    fn laravel_array_options_group_inherits_prefix_on_inner_routes() {
        let dir = tempdir().unwrap();
        laravel_marker(dir.path());
        write(
            dir.path(),
            "routes/web.php",
            r#"<?php
use App\Http\Controllers\UserController;
Route::group(['prefix' => 'billing', 'middleware' => 'throttle:60,1'], function () {
    Route::get('/ping', [UserController::class, 'ping']);
});
Route::group(['prefix' => 'admin', 'middleware' => ['auth', 'verified']], function () {
    Route::get('/dashboard', [UserController::class, 'dashboard']);
});
"#,
        );
        let seeds = PhpMapper.map(&MapperContext::for_root(dir.path())).unwrap();
        let routes: Vec<&str> = seeds
            .iter()
            .filter(|s| s.source == "laravel-route")
            .filter_map(|s| s.entry_route.as_deref())
            .collect();
        assert!(
            routes.iter().any(|r| r == &"GET /billing/ping"),
            "array-options group prefix not inherited: {routes:?}"
        );
        // Nested array in the options (middleware => [...]) must not defeat
        // the options-literal match.
        assert!(
            routes.iter().any(|r| r == &"GET /admin/dashboard"),
            "array-options group with nested array lost its prefix: {routes:?}"
        );
        assert!(
            !routes
                .iter()
                .any(|r| r == &"GET /ping" || r == &"GET /dashboard"),
            "inner route emitted without its group prefix: {routes:?}"
        );
    }

    #[test]
    fn laravel_nested_group_prefixes_compose() {
        let dir = tempdir().unwrap();
        laravel_marker(dir.path());
        write(
            dir.path(),
            "routes/web.php",
            r#"<?php
use App\Http\Controllers\UserController;
Route::prefix('admin')->group(function () {
    Route::get('/home', [UserController::class, 'home']);
    Route::prefix('deep')->group(function () {
        Route::get('/nested', [UserController::class, 'nested']);
        Route::group(['prefix' => 'inner'], function () {
            Route::delete('/purge', [UserController::class, 'purge']);
        });
    });
});
"#,
        );
        let seeds = PhpMapper.map(&MapperContext::for_root(dir.path())).unwrap();
        let routes: Vec<&str> = seeds
            .iter()
            .filter(|s| s.source == "laravel-route")
            .filter_map(|s| s.entry_route.as_deref())
            .collect();
        for want in [
            "GET /admin/home",
            "GET /admin/deep/nested",
            "DELETE /admin/deep/inner/purge",
        ] {
            assert!(
                routes.iter().any(|r| r == &want),
                "missing composed route {want}: {routes:?}"
            );
        }
        for unwanted in ["GET /nested", "GET /deep/nested", "DELETE /purge"] {
            assert!(
                !routes.iter().any(|r| r == &unwanted),
                "route emitted with truncated prefix chain {unwanted}: {routes:?}"
            );
        }
        assert_eq!(routes.len(), 3, "unexpected duplicate emission: {routes:?}");
    }

    #[test]
    fn laravel_controller_group_nested_in_prefix_group_keeps_both() {
        let dir = tempdir().unwrap();
        laravel_marker(dir.path());
        write(
            dir.path(),
            "routes/web.php",
            r#"<?php
use App\Http\Controllers\UserController;
Route::group(['prefix' => 'admin'], function () {
    Route::controller(UserController::class)->prefix('users')->group(function () {
        Route::get('/list', 'index');
    });
});
"#,
        );
        let seeds = PhpMapper.map(&MapperContext::for_root(dir.path())).unwrap();
        let routes: Vec<&str> = seeds
            .iter()
            .filter(|s| s.source == "laravel-route")
            .filter_map(|s| s.entry_route.as_deref())
            .collect();
        assert!(
            routes.iter().any(|r| r == &"GET /admin/users/list"),
            "controller group nested in a prefix group lost a prefix: {routes:?}"
        );
        assert_eq!(routes.len(), 1, "route double-emitted: {routes:?}");
    }

    #[test]
    fn laravel_group_prefix_may_carry_route_parameters_and_braces_in_strings() {
        let dir = tempdir().unwrap();
        laravel_marker(dir.path());
        write(
            dir.path(),
            "routes/web.php",
            r#"<?php
use App\Http\Controllers\UserController;
Route::prefix('tenants/{tenant}')->group(function () {
    Route::get('/reports', [UserController::class, 'reports']);
    Route::prefix('{team}')->group(function () {
        Route::get('/members', [UserController::class, 'members']);
    });
});
Route::group(['prefix' => 'legacy'], function () {
    // A brace inside a string literal must not close the group body early.
    Route::get('/render', [UserController::class, 'render']);
    Route::post('/save', [UserController::class, 'save']);
});
"#,
        );
        let seeds = PhpMapper.map(&MapperContext::for_root(dir.path())).unwrap();
        let routes: Vec<&str> = seeds
            .iter()
            .filter(|s| s.source == "laravel-route")
            .filter_map(|s| s.entry_route.as_deref())
            .collect();
        for want in [
            "GET /tenants/{tenant}/reports",
            "GET /tenants/{tenant}/{team}/members",
            "GET /legacy/render",
            "POST /legacy/save",
        ] {
            assert!(
                routes.iter().any(|r| r == &want),
                "missing {want}: {routes:?}"
            );
        }
    }

    #[test]
    fn laravel_root_route_keeps_its_slash() {
        assert_eq!(route_uri_with_prefixes(&[], "/"), "/");
        assert_eq!(
            route_uri_with_prefixes(&["admin".to_string()], "/"),
            "/admin"
        );
        assert_eq!(route_uri_with_prefixes(&[], "/users"), "/users");
        assert_eq!(
            route_uri_with_prefixes(&["admin".to_string()], "posts"),
            "admin/posts"
        );

        let dir = tempdir().unwrap();
        laravel_marker(dir.path());
        write(
            dir.path(),
            "routes/web.php",
            r#"<?php
use App\Http\Controllers\UserController;
Route::get('/', [UserController::class, 'welcome']);
"#,
        );
        let seeds = PhpMapper.map(&MapperContext::for_root(dir.path())).unwrap();
        let routes: Vec<&str> = seeds
            .iter()
            .filter(|s| s.source == "laravel-route")
            .filter_map(|s| s.entry_route.as_deref())
            .collect();
        assert!(
            routes.iter().any(|r| r == &"GET /"),
            "root route lost its URI: {routes:?}"
        );
    }

    #[test]
    fn php_block_end_skips_braces_inside_strings() {
        let src = "{ $a = '}'; $b = \"}\"; { } }";
        let end = php_block_end(src, 0).expect("balanced block");
        assert_eq!(&src[end..=end], "}");
        assert_eq!(end, src.len() - 1, "closed at the wrong brace");
        assert!(php_block_end("{ unbalanced", 0).is_none());
        assert!(php_block_end("no brace here", 0).is_none());
    }

    #[test]
    fn laravel_api_php_gets_implicit_api_prefix() {
        let dir = tempdir().unwrap();
        laravel_marker(dir.path());
        write(
            dir.path(),
            "routes/api.php",
            r#"<?php
use App\Http\Controllers\UserController;
Route::get('/users', [UserController::class, 'index']);
"#,
        );
        let seeds = PhpMapper.map(&MapperContext::for_root(dir.path())).unwrap();
        let routes: Vec<&str> = seeds
            .iter()
            .filter(|s| s.source == "laravel-route")
            .filter_map(|s| s.entry_route.as_deref())
            .collect();
        assert!(
            routes.iter().any(|r| r == &"GET /api/users"),
            "api.php route not auto-prefixed with /api: {routes:?}"
        );
    }

    #[test]
    fn laravel_use_import_resolves_short_controller_class() {
        let dir = tempdir().unwrap();
        laravel_marker(dir.path());
        write(
            dir.path(),
            "routes/web.php",
            r#"<?php
use App\Http\Controllers\UserController;
Route::get('/users', [UserController::class, 'index']);
"#,
        );
        write(
            dir.path(),
            "app/Http/Controllers/UserController.php",
            "<?php\nnamespace App\\Http\\Controllers;\nclass UserController {}",
        );
        let seeds = PhpMapper.map(&MapperContext::for_root(dir.path())).unwrap();
        let ctrl = seeds
            .iter()
            .find(|s| s.source == "laravel-controller")
            .expect("controller seed");
        assert!(
            ctrl.summary.contains("1 routes") || ctrl.entry_route.is_some(),
            "controller didn't bridge to route through use import: {}",
            ctrl.summary
        );
    }

    #[test]
    fn laravel_controller_group_body_routes_bridge_to_controller() {
        let dir = tempdir().unwrap();
        laravel_marker(dir.path());
        write(
            dir.path(),
            "routes/web.php",
            r#"<?php
use App\Http\Controllers\PostController;
Route::controller(PostController::class)->group(function () {
    Route::get('/posts', 'index');
    Route::post('/posts', 'store');
});
"#,
        );
        let seeds = PhpMapper.map(&MapperContext::for_root(dir.path())).unwrap();
        let routes: Vec<(&str, &str)> = seeds
            .iter()
            .filter(|s| s.source == "laravel-route")
            .filter_map(|s| s.entry_route.as_deref().map(|r| (r, s.summary.as_str())))
            .collect();
        assert!(
            routes.iter().any(|(r, _)| r == &"GET /posts"),
            "GET /posts from group body missing: {routes:?}"
        );
        assert!(
            routes.iter().any(|(r, _)| r == &"POST /posts"),
            "POST /posts from group body missing: {routes:?}"
        );
        let count_posts = routes.iter().filter(|(r, _)| r == &"GET /posts").count();
        assert_eq!(
            count_posts, 1,
            "GET /posts emitted twice (consumed-span tracking failed): {routes:?}"
        );
    }

    #[test]
    fn laravel_controller_group_with_prefix_chain() {
        let dir = tempdir().unwrap();
        laravel_marker(dir.path());
        write(
            dir.path(),
            "routes/api.php",
            r#"<?php
use App\Http\Controllers\PostController;
Route::prefix('v1')->controller(PostController::class)->group(function () {
    Route::get('/posts', 'index');
});
"#,
        );
        let seeds = PhpMapper.map(&MapperContext::for_root(dir.path())).unwrap();
        let routes: Vec<&str> = seeds
            .iter()
            .filter(|s| s.source == "laravel-route")
            .filter_map(|s| s.entry_route.as_deref())
            .collect();
        assert!(
            routes.iter().any(|r| r == &"GET /api/v1/posts"),
            "/api + /v1 + /posts not assembled: {routes:?}"
        );
    }

    #[test]
    fn laravel_use_alias_resolves() {
        let dir = tempdir().unwrap();
        laravel_marker(dir.path());
        write(
            dir.path(),
            "routes/web.php",
            r#"<?php
use App\Http\Controllers\UserController as Users;
Route::get('/users', [Users::class, 'index']);
"#,
        );
        write(
            dir.path(),
            "app/Http/Controllers/UserController.php",
            "<?php\nnamespace App\\Http\\Controllers;\nclass UserController {}",
        );
        let seeds = PhpMapper.map(&MapperContext::for_root(dir.path())).unwrap();
        let ctrl = seeds
            .iter()
            .find(|s| {
                s.source == "laravel-controller" && s.entry_path.ends_with("UserController.php")
            })
            .expect("UserController seed");
        assert!(
            ctrl.summary.contains("1 routes"),
            "UserController didn't get its alias-resolved route: {}",
            ctrl.summary
        );
    }

    #[test]
    fn composer_psr4_dot_slash_path_normalizes_and_respects_directory_exclude() {
        use codesage_parser::discover::build_exclude_set;

        let dir = tempdir().unwrap();
        let root = dir.path();
        write(
            root,
            "composer.json",
            r#"{"name":"acme/lib","autoload":{"psr-4":{"App\\":"./foo/","Keep\\":"./bar//"}}}"#,
        );
        write(
            root,
            "foo/Hidden.php",
            "<?php namespace App; class Hidden {}",
        );
        write(
            root,
            "bar/Visible.php",
            "<?php namespace Keep; class Visible {}",
        );

        let excludes = build_exclude_set(&["foo".to_string()]).unwrap();
        let seeds = PhpMapper
            .map(&MapperContext::with_excludes(root, Some(&excludes)))
            .unwrap();
        let psr4: Vec<&str> = seeds
            .iter()
            .filter(|s| s.source == "composer-psr4")
            .map(|s| s.entry_path.as_str())
            .collect();
        assert_eq!(
            psr4,
            vec!["bar"],
            "./foo/ must be excluded by `foo` and ./bar// must normalize to `bar`: {psr4:?}"
        );
    }

    #[test]
    fn composer_psr4_root_dot_anchors_are_preserved() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        write(
            root,
            "composer.json",
            r#"{"name":"acme/lib","autoload":{"psr-4":{"RootDot\\":".","RootDotSlash\\":"./"}}}"#,
        );
        let seeds = PhpMapper.map(&MapperContext::for_root(root)).unwrap();
        let psr4: Vec<(&str, &str)> = seeds
            .iter()
            .filter(|s| s.source == "composer-psr4")
            .map(|s| {
                (
                    s.entry_symbol.as_deref().unwrap_or(""),
                    s.entry_path.as_str(),
                )
            })
            .collect();
        assert!(
            psr4.contains(&("RootDot", ".")),
            "`.` PSR-4 root must remain anchored at `.`: {psr4:?}"
        );
        assert!(
            psr4.contains(&("RootDotSlash", ".")),
            "`./` PSR-4 root must remain anchored at `.`: {psr4:?}"
        );
    }

    #[test]
    fn composer_psr4_preserves_literal_leading_space_directory() {
        use codesage_parser::discover::build_exclude_set;

        let dir = tempdir().unwrap();
        let root = dir.path();
        std::fs::create_dir_all(root.join(" foo")).unwrap();
        write(root, " foo/Bar.php", "<?php namespace App; class Bar {}\n");
        write(
            root,
            "composer.json",
            r#"{"name":"acme/lib","autoload":{"psr-4":{"App\\":" foo/"}}}"#,
        );

        let excludes = build_exclude_set(&["foo/".to_string()]).unwrap();
        let seeds = PhpMapper
            .map(&MapperContext::with_excludes(root, Some(&excludes)))
            .unwrap();
        let psr4: Vec<&str> = seeds
            .iter()
            .filter(|s| s.source == "composer-psr4")
            .map(|s| s.entry_path.as_str())
            .collect();
        assert_eq!(
            psr4,
            vec![" foo"],
            "PSR-4 path ` foo/` must stay distinct from excluded `foo/`: {psr4:?}"
        );
    }

    /// The routes of `routes/web.php` as `VERB uri Class@action` lines.
    fn web_routes(source: &str) -> Vec<String> {
        let dir = tempdir().unwrap();
        write(dir.path(), "routes/web.php", source);
        route_lines(&MapperContext::for_root(dir.path()))
    }

    fn route_lines(ctx: &MapperContext) -> Vec<String> {
        parse_laravel_routes(ctx)
            .unwrap()
            .into_iter()
            .map(|r| {
                let class = r.controller_class.unwrap_or_else(|| "-".into());
                let action = r.action.unwrap_or_else(|| "-".into());
                format!("{} {} {class}@{action}", r.verb, r.pattern)
            })
            .collect()
    }

    #[test]
    fn laravel_group_closures_may_be_static_or_declare_a_return_type() {
        for closure in [
            "function ()",
            "static function ()",
            "function (): void",
            "function () : void",
            "static function () use ($guard): void",
        ] {
            let source = format!(
                r#"<?php
Route::prefix('admin')->group({closure} {{
    Route::group(['middleware' => ['auth'], 'prefix' => 'team'], {closure} {{
        Route::get('/users', [App\UserController::class, 'index']);
    }});
    Route::controller(App\PostController::class)->prefix('posts')->group({closure} {{
        Route::get('/{{post}}', 'show');
    }});
}});
"#
            );
            assert_eq!(
                web_routes(&source),
                [
                    "GET /admin/team/users App\\UserController@index",
                    "GET /admin/posts/{post} App\\PostController@show",
                ],
                "{closure}"
            );
        }
    }

    #[test]
    fn laravel_empty_uri_is_the_route_of_its_group() {
        assert_eq!(
            web_routes(
                r#"<?php
Route::get('', [App\HomeController::class, 'index']);
Route::prefix('bills')->group(function () {
    Route::get('', [App\BillController::class, 'index']);
    Route::match(['post', 'put'], "" , [App\BillController::class, 'store']);
    Route::delete('');
    Route::get('' . $path, [App\BillController::class, 'unknown']);
});
Route::controller(App\TagController::class)->prefix('tags')->group(function () {
    Route::get('', 'index');
});
"#
            ),
            [
                "GET bills App\\BillController@index",
                "MATCH bills App\\BillController@store",
                "DELETE bills -@-",
                "GET tags App\\TagController@index",
                "GET / App\\HomeController@index",
            ]
        );
    }

    #[test]
    fn laravel_controller_names_resolve_through_every_class_import_form() {
        assert_eq!(
            web_routes(
                r#"<?php
use App\Http\Controllers\{
    AController,
    BController as Renamed, // not CController
    Sub\DController,
};
use App\Http\Controllers\Api, App\Admin\Controllers as Admin;
use function App\Http\{Ghost};
use function App\OneController;
/*
use App\Old\TwoController;
*/
Route::get('a', [AController::class, 'x']);
Route::get('b', [Renamed::class, 'x']);
Route::get('d', DController::class);
Route::get('e', [Api\V1\EController::class, 'x']);
Route::get('f', [Admin\FController::class, 'x']);
Route::get('g', [\Api\GController::class, 'x']);
Route::get('h', [Other\HController::class, 'x']);
Route::get('i', [Ghost::class, 'x']);
Route::get('j', [OneController::class, 'x']);
Route::get('k', [TwoController::class, 'x']);
Route::get('l', [BController::class, 'x']);
"#
            ),
            [
                "GET a App\\Http\\Controllers\\AController@x",
                "GET b App\\Http\\Controllers\\BController@x",
                "GET d App\\Http\\Controllers\\Sub\\DController@-",
                "GET e App\\Http\\Controllers\\Api\\V1\\EController@x",
                "GET f App\\Admin\\Controllers\\FController@x",
                "GET g Api\\GController@x",
                "GET h Other\\HController@x",
                "GET i Ghost@x",
                "GET j OneController@x",
                "GET k TwoController@x",
                "GET l BController@x",
            ]
        );
    }

    #[test]
    fn laravel_controller_group_keeps_handlers_its_routes_name() {
        assert_eq!(
            web_routes(
                r#"<?php
Route::controller(App\PostController::class)->group(function (): void {
    Route::get('own', 'index');
    Route::get('other', [App\TagController::class, 'show']);
    Route::get('invokable', App\PingController::class);
    Route::resource('photos', App\PhotoController::class);
    Route::resource('old', 'OldController');
    Route::match(['get', 'post'], 'both', 'save');
    Route::get('closure', function () { return 1; });
    Route::get('legacy', 'App\LegacyController@show');
});
Route::get('alone', 'index');
"#
            ),
            [
                "GET own App\\PostController@index",
                "GET other App\\TagController@show",
                "GET invokable App\\PingController@-",
                "RESOURCE photos App\\PhotoController@-",
                "RESOURCE old OldController@-",
                "MATCH both App\\PostController@save",
                "GET closure -@-",
                "GET legacy App\\LegacyController@show",
                "GET alone index@-",
            ]
        );
    }

    /// What `protected $namespace` and the two default groups look like in a
    /// Laravel 5 to 7 app.
    const ROUTE_PROVIDER: &str = r#"<?php
namespace App\Providers;
class RouteServiceProvider extends ServiceProvider
{
    protected $namespace = 'App\Http\Controllers';

    protected function mapWebRoutes()
    {
        Route::middleware('web')
             ->namespace($this->namespace)
             ->group(base_path('routes/web.php'));
    }

    protected function mapApiRoutes()
    {
        Route::prefix('api')->namespace($this->namespace . '\Api')
             ->group(base_path('routes/api.php'));
    }
}
"#;

    #[test]
    fn laravel_string_actions_lead_to_their_controller() {
        let dir = tempdir().unwrap();
        laravel_marker(dir.path());
        write(
            dir.path(),
            "app/Providers/RouteServiceProvider.php",
            ROUTE_PROVIDER,
        );
        write(
            dir.path(),
            "app/Http/Controllers/BillController.php",
            "<?php\nnamespace App\\Http\\Controllers;\nclass BillController {}\n",
        );
        write(
            dir.path(),
            "routes/web.php",
            r#"<?php
Route::get('a', 'BillController@index')->name('a');
Route::get('b/{x?}', ['uses' => 'BillController@show', 'as' => 'b']);
Route::get('c', array('as' => 'uses', 'uses' => "Admin\\BillController@list"));
Route::get('d', ['middleware' => ['uses' => 'No@no', 'auth'], 'uses' => [BillController::class, 'edit']]);
Route::get('e', BillController::class . '@export');
Route::get('f', '\Vendor\Pkg\LogController@index');
Route::get('g', 'App\Http\Controllers\BillController@full');
Route::get('h', 'PingController');
Route::resource('i', 'BillController', ['only' => ['index']]);
Route::match(['get', 'post'], 'j', 'BillController@save');
Route::get('k', ['as' => 'k', function () { return ['uses' => 'No@no']; }]);
Route::get('l', $class . '@show');
Route::get('m', "{$area}Controller@show");
Route::get('n', 'Bill' . 'Controller@show');
Route::get('o', 'not a class@show');
Route::get('p', ['as' => 'é"#,
        );
        write(
            dir.path(),
            "routes/api.php",
            "<?php\nRoute::get('q', 'BillController@index');\n",
        );
        let ctx = MapperContext::for_root(dir.path());
        assert_eq!(
            route_lines(&ctx),
            [
                "GET a App\\Http\\Controllers\\BillController@index",
                "GET b/{x?} App\\Http\\Controllers\\BillController@show",
                "GET c App\\Http\\Controllers\\Admin\\BillController@list",
                "GET d BillController@edit",
                "GET e BillController@export",
                "GET f Vendor\\Pkg\\LogController@index",
                "GET g App\\Http\\Controllers\\BillController@full",
                "GET h App\\Http\\Controllers\\PingController@-",
                "RESOURCE i App\\Http\\Controllers\\BillController@-",
                "MATCH j App\\Http\\Controllers\\BillController@save",
                "GET k -@-",
                "GET l -@-",
                "GET m -@-",
                "GET n -@-",
                "GET o -@-",
                "GET p -@-",
                "GET api/q App\\Http\\Controllers\\Api\\BillController@index",
            ]
        );
        let handlers: Vec<String> = laravel_route_handler_refs(&ctx)
            .unwrap()
            .into_iter()
            .map(|r| r.to_name)
            .collect();
        assert_eq!(handlers[0], "App\\Http\\Controllers\\BillController\\index");
        let seeds = PhpMapper.map(&ctx).unwrap();
        let controller = seeds
            .iter()
            .find(|s| s.source == "laravel-controller")
            .unwrap();
        assert!(
            controller.summary.contains("GET a#index"),
            "{}",
            controller.summary
        );
    }

    #[test]
    fn laravel_group_namespaces_compose_as_in_laravel() {
        assert_eq!(
            web_routes(
                r#"<?php
Route::get('a', 'AController@x');
Route::group(['namespace' => 'App\Http', 'prefix' => 'p'], function () {
    Route::get('b', 'BController@x');
    Route::namespace('Admin')->prefix('q')->group(function () {
        Route::get('c', 'CController@x');
        Route::get('d', 'App\Http\DController@x');
        Route::get('e', 'App\Http\Admin\EController@x');
        Route::group(['namespace' => '\Other\\'], function () {
            Route::get('f', 'FController@x');
        });
        Route::group(['namespace' => null, 'where' => ['namespace' => 'No']], function () {
            Route::get('g', 'GController@x');
        });
        Route::namespace("Area\\$area")->group(function () {
            Route::get('h', 'HController@x');
            Route::get('i', '\IController@x');
            Route::get('j', [App\JController::class, 'x']);
            Route::namespace('Inner')->group(function () {
                Route::get('k', 'KController@x');
            });
            Route::namespace('\Known')->group(function () {
                Route::get('l', 'LController@x');
            });
        });
    });
    Route::controller(App\MController::class)->namespace('N')->group(function () {
        Route::get('m', 'x');
        Route::get('n', 'NController@x');
    });
    Route::namespace('')->group(function () {
        Route::get('o', 'OController@x');
    });
});
"#
            ),
            [
                // A level's groups come before its own routes.
                "GET p/q/f Other\\FController@x",
                "GET p/q/g App\\Http\\Admin\\GController@x",
                "GET p/q/k -@-",
                "GET p/q/l Known\\LController@x",
                "GET p/q/h -@-",
                "GET p/q/i IController@x",
                "GET p/q/j App\\JController@x",
                "GET p/q/c App\\Http\\Admin\\CController@x",
                "GET p/q/d App\\Http\\Admin\\App\\Http\\DController@x",
                "GET p/q/e App\\Http\\Admin\\EController@x",
                "GET p/m App\\MController@x",
                "GET p/n App\\Http\\N\\NController@x",
                "GET p/o App\\Http\\OController@x",
                "GET p/b App\\Http\\BController@x",
                "GET a AController@x",
            ]
        );
    }

    #[test]
    fn laravel_8_provider_with_its_namespace_commented_out_adds_none() {
        let dir = tempdir().unwrap();
        write(
            dir.path(),
            "app/Providers/RouteServiceProvider.php",
            &ROUTE_PROVIDER.replace("protected $namespace", "// protected $namespace"),
        );
        write(
            dir.path(),
            "routes/web.php",
            "<?php\nRoute::get('a', 'App\\Admin\\AController@x');\n",
        );
        assert_eq!(
            route_lines(&MapperContext::for_root(dir.path())),
            ["GET a App\\Admin\\AController@x"]
        );
    }

    #[test]
    fn laravel_route_provider_sets_each_files_namespace() {
        let web = |source: &str| route_file_namespace(&[source.to_string()], "web.php");
        let some = |s: &str| Some(s.to_string());
        assert_eq!(route_file_namespace(&[], "web.php"), some(""));
        assert_eq!(web(ROUTE_PROVIDER), some("App\\Http\\Controllers"));
        assert_eq!(
            route_file_namespace(&[ROUTE_PROVIDER.to_string()], "api.php"),
            some("App\\Http\\Controllers\\Api")
        );
        // Any provider may load a file.
        let broadcast = "function boot() { require base_path('routes/channels.php'); }";
        assert_eq!(
            route_file_namespace(
                &[broadcast.to_string(), ROUTE_PROVIDER.to_string()],
                "web.php"
            ),
            some("App\\Http\\Controllers")
        );
        assert_eq!(
            route_file_namespace(
                &[broadcast.to_string(), ROUTE_PROVIDER.to_string()],
                "channels.php"
            ),
            some("")
        );
        assert_eq!(
            route_file_namespace(&[broadcast.to_string()], "x.php"),
            some("")
        );
        // The property alone says nothing about a file loaded elsewhere.
        assert_eq!(
            route_file_namespace(&[ROUTE_PROVIDER.to_string()], "x.php"),
            None
        );

        let load = "->group(base_path('routes/web.php'));";
        for (property, call, want) in [
            (
                "$namespace = 'App\\\\C';",
                "->namespace($this->namespace)",
                some("App\\C"),
            ),
            (
                "$namespace = '';",
                "->namespace($this->namespace)",
                some(""),
            ),
            (
                "$namespace = null;",
                "->namespace($this->namespace)",
                some(""),
            ),
            ("$namespace;", "->namespace($this->namespace)", some("")),
            ("$other;", "->namespace($this->namespace)", some("")),
            (
                "$namespace = self::NS;",
                "->namespace($this->namespace)",
                None,
            ),
            ("$namespace = self::NS;", "", some("")),
            ("$namespace = 'App\\C';", "", some("")),
            ("", "->namespace('\\App\\C')", some("App\\C")),
            ("", "->namespace($other)", None),
            (
                "$namespace = 'App';",
                "->namespace($this->namespace . $x)",
                None,
            ),
            (
                "$namespace = 'App';",
                "->namespace($this->namespaces())",
                None,
            ),
        ] {
            let source =
                format!("protected {property} function map() {{ Route::a(){call}{load} }}");
            assert_eq!(web(&source), want, "{source}");
        }
        // Laravel 5.3 passes options and a closure.
        assert_eq!(
            web("protected $namespace = 'App\\C';
                function boot() { Route::namespace('No'); }
                function mapWebRoutes() {
                    Route::group(['middleware' => 'web', 'namespace' => $this->namespace],
                        function ($router) { require base_path('routes/web.php'); });
                }"),
            some("App\\C")
        );
        // Neither another file's group nor another method's counts.
        assert_eq!(
            web(
                "function boot() { Route::namespace('A')->group(base_path('routes/api.php'));
                    Route::middleware('web')->group(base_path('routes/web.php')); }"
            ),
            some("")
        );
        assert_eq!(
            web("function boot() { Route::namespace('A'); }
                function map() { Route::middleware('web')->group(base_path('routes/web.php')); }"),
            some("")
        );
    }
}
