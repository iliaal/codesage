//! Go mapper: filesystem-only package discovery + per-package slices.
//!
//! Each directory containing `.go` files maps to one feature seed:
//! - `package main` in `cmd/<name>/` → `go-cmd` cli-command (entry = `main.go`)
//! - `package main` at the repo root → `go-root-package` cli-command
//! - any other package → `go-package` library (`go-internal-package` if under
//!   `internal/`)
//!
//! Per-package tests (`*_test.go`) attach to the feature with a scoped command
//! (`go test ./<dir>/...`); generated files (`*.pb.go`, `*_gen.go`,
//! `*_generated.go`, `*.sql.go`, `*_sqlc.go`, plus `Code generated ... DO NOT
//! EDIT` headers) get segregated into context with a `"generated go file"`
//! reason so an agent skips editing them; same-repo imports up to 24 refs
//! attach as context with reason `"imported package <import_path>"`.
//!

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;
use std::sync::LazyLock;

use anyhow::Result;
use codesage_protocol::{FeatureKind, Language};
use regex::Regex;

use crate::mappers::shared::{is_safe_file, rel_path, should_skip};
use crate::mappers::types::{FeatureMapper, FeatureSeed, MapperContext, SeedFile, SeedTest};

pub struct GoMapper;

/// One Go package discovered on the filesystem. `dir_rel` is the repo-
/// relative directory (`""` for the repo root); `import_path` is the module
/// path concatenated with `dir_rel`; `name` is the `package <name>` declaration.
#[derive(Debug, Clone)]
struct GoPackage {
    dir_rel: String,
    import_path: String,
    name: String,
}

#[derive(Debug, Default)]
struct GoPackageFiles {
    owned: Vec<String>,
    tests: Vec<String>,
    generated: Vec<String>,
}

impl FeatureMapper for GoMapper {
    fn name(&self) -> &'static str {
        "go"
    }

    fn map(&self, ctx: &MapperContext) -> Result<Vec<FeatureSeed>> {
        let root = ctx.root;
        let go_mod = root.join("go.mod");
        if !is_safe_file(root, &go_mod) {
            return Ok(Vec::new());
        }
        let module_path = read_module_path(ctx, &go_mod);
        let packages = discover_packages(ctx, module_path.as_deref())?;
        let by_import: HashMap<String, GoPackage> = packages
            .iter()
            .map(|p| (p.import_path.clone(), p.clone()))
            .collect();

        let mut seeds = Vec::new();
        for pkg in &packages {
            let files = collect_package_files(ctx, &pkg.dir_rel)?;
            if files.owned.is_empty() {
                continue;
            }
            let imported_context =
                collect_import_context(ctx, module_path.as_deref(), &by_import, &files.owned)?;
            seeds.push(make_seed(pkg, files, imported_context));
        }
        seeds.retain(|s| !ctx.excluded(&s.entry_path));
        Ok(seeds)
    }
}

// Compiled once rather than on each call.
static MODULE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?m)^\s*module\s+(\S+)").expect("static regex"));
static PACKAGE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?m)^\s*package\s+([A-Za-z_][A-Za-z0-9_]*)").expect("static regex")
});
static GENERATED_SUFFIX_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\.pb\.go$|_gen\.go$|_generated\.go$|\.sql\.go$|_sqlc\.go$").expect("static regex")
});
static GENERATED_HEADER_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)Code generated .* DO NOT EDIT\.|DO NOT EDIT: generated").expect("static regex")
});
static IMPORT_SINGLE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"(?m)^\s*import\s+(?:[._A-Za-z][A-Za-z0-9_.]*\s+)?"([^"]+)""#)
        .expect("static regex")
});
static IMPORT_BLOCK_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?s)import\s*\(([^)]*)\)").expect("static regex"));
static QUOTED_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#""([^"]+)""#).expect("static regex"));

fn read_module_path(ctx: &MapperContext, go_mod: &Path) -> Option<String> {
    if !ctx.allowed("go.mod") {
        return None;
    }
    let raw = ctx.read_source_file(go_mod)?;
    MODULE_RE
        .captures(&raw)
        .and_then(|c| c.get(1).map(|m| m.as_str().to_string()))
}

fn discover_packages(ctx: &MapperContext, module_path: Option<&str>) -> Result<Vec<GoPackage>> {
    let root = ctx.root;
    let mut by_dir: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for rel in ctx.walk_files_matching(root, 20_000, |rel| rel.ends_with(".go")) {
        let (dir, _) = rel.rsplit_once('/').unwrap_or(("", rel.as_str()));
        if is_skipped_go_dir(root, dir) {
            continue;
        }
        by_dir.entry(dir.to_string()).or_default().push(rel.clone());
    }

    let mut packages: Vec<GoPackage> = Vec::new();
    for dir_rel in by_dir.keys() {
        let pkg_name = match read_go_package_name(ctx, dir_rel) {
            Some(name) => name,
            None => continue,
        };
        let import_path = match module_path {
            Some(mp) if !dir_rel.is_empty() => format!("{mp}/{dir_rel}"),
            Some(mp) => mp.to_string(),
            None => String::new(),
        };
        packages.push(GoPackage {
            dir_rel: dir_rel.clone(),
            import_path,
            name: pkg_name,
        });
    }
    Ok(packages)
}

/// Skip dirs that are not part of the module: any `vendor/`, `testdata/`,
/// dot-prefixed, or underscore-prefixed segment, plus any descendant of a
/// nested `go.mod` (which is its own module, not ours).
fn is_skipped_go_dir(root: &Path, dir_rel: &str) -> bool {
    if should_skip(dir_rel) {
        return true;
    }
    for part in dir_rel.split('/').filter(|p| !p.is_empty()) {
        if part == "vendor" || part == "testdata" {
            return true;
        }
        if part.starts_with('.') || part.starts_with('_') {
            return true;
        }
    }
    // A nested go.mod excludes its entire subtree from the parent module.
    let parts: Vec<&str> = dir_rel.split('/').filter(|p| !p.is_empty()).collect();
    for i in 1..=parts.len() {
        let candidate: String = parts[..i].join("/");
        if is_safe_file(root, &root.join(&candidate).join("go.mod")) {
            return true;
        }
    }
    false
}

fn read_go_package_name(ctx: &MapperContext, dir_rel: &str) -> Option<String> {
    // Mixed-package directories use the first visible file's clause.
    for rel in ctx.list_dir_files(&ctx.root.join(dir_rel), |name| {
        name.ends_with(".go") && !name.ends_with("_test.go")
    }) {
        let path = ctx.root.join(&rel);
        if !is_safe_file(ctx.root, &path) {
            continue;
        }
        let name = rel.rsplit('/').next().unwrap_or(&rel);
        if is_generated_go_file(ctx, &path, name) {
            continue;
        }
        let Some(raw) = ctx.read_source_file(&path) else {
            continue;
        };
        if let Some(cap) = PACKAGE_RE.captures(&raw)
            && let Some(m) = cap.get(1)
        {
            return Some(m.as_str().to_string());
        }
    }
    None
}

fn collect_package_files(ctx: &MapperContext, dir_rel: &str) -> Result<GoPackageFiles> {
    let mut files = GoPackageFiles::default();
    for rel in ctx.list_dir_files(&ctx.root.join(dir_rel), |name| name.ends_with(".go")) {
        let path = ctx.root.join(&rel);
        if !is_safe_file(ctx.root, &path) {
            continue;
        }
        let name = rel.rsplit('/').next().unwrap_or(&rel);
        if name.ends_with("_test.go") {
            files.tests.push(rel);
            continue;
        }
        if is_generated_go_file(ctx, &path, name) {
            files.generated.push(rel);
            continue;
        }
        files.owned.push(rel);
    }
    files.owned.sort();
    files.tests.sort();
    files.generated.sort();
    Ok(files)
}

fn is_generated_go_file(ctx: &MapperContext, abs: &Path, file_name: &str) -> bool {
    if GENERATED_SUFFIX_RE.is_match(file_name) {
        return true;
    }
    // Generated files can be huge; read only the header and discard an incomplete
    // UTF-8 suffix so a split character cannot hide an earlier marker.
    let mut head_bytes = Vec::with_capacity(2_000);
    {
        use std::io::Read;
        let file = match std::fs::File::open(abs) {
            Ok(file) => file,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return false,
            Err(err) => {
                ctx.record_read_error(format!("cannot read `{}`: {err}", rel_path(ctx.root, abs)));
                return false;
            }
        };
        let mut take = file.take(2_000);
        if let Err(err) = take.read_to_end(&mut head_bytes) {
            ctx.record_read_error(format!("cannot read `{}`: {err}", rel_path(ctx.root, abs)));
            return false;
        }
    }
    let mut end = head_bytes.len();
    let head = loop {
        match std::str::from_utf8(&head_bytes[..end]) {
            Ok(s) => break s,
            Err(e) => {
                end = e.valid_up_to();
                if end == 0 {
                    return false;
                }
            }
        }
    };
    GENERATED_HEADER_RE.is_match(head)
}

const IMPORT_CONTEXT_CAP_DEFAULT: usize = 24;

// Read each call so an earlier mapping cannot freeze another project's setting.
fn import_context_cap() -> usize {
    std::env::var("CODESAGE_GO_IMPORT_CONTEXT_CAP")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&n| n >= 1)
        .unwrap_or(IMPORT_CONTEXT_CAP_DEFAULT)
}

fn collect_import_context(
    ctx: &MapperContext,
    module_path: Option<&str>,
    by_import: &HashMap<String, GoPackage>,
    owned_files: &[String],
) -> Result<Vec<SeedFile>> {
    let Some(module) = module_path else {
        return Ok(Vec::new());
    };
    let root = ctx.root;
    let module_prefix = format!("{module}/");
    let mut refs: Vec<SeedFile> = Vec::new();
    let mut seen: BTreeSet<String> = BTreeSet::new();
    for file in owned_files {
        let Some(raw) = ctx.read_source_file(&root.join(file)) else {
            continue;
        };
        for imported in extract_go_imports(&raw) {
            if imported != module && !imported.starts_with(&module_prefix) {
                continue;
            }
            let Some(pkg) = by_import.get(&imported) else {
                continue;
            };
            let pkg_files = collect_package_files(ctx, &pkg.dir_rel)?;
            for ctx_file in pkg_files.owned {
                if seen.contains(&ctx_file) {
                    continue;
                }
                seen.insert(ctx_file.clone());
                refs.push(SeedFile {
                    path: ctx_file,
                    reason: format!("imported package {imported}"),
                });
                if refs.len() >= import_context_cap() {
                    return Ok(refs);
                }
            }
        }
    }
    Ok(refs)
}

fn extract_go_imports(source: &str) -> Vec<String> {
    let mut imports: BTreeSet<String> = BTreeSet::new();
    // Single-line: `import "<path>"` and `import _ "<path>"`.
    for cap in IMPORT_SINGLE_RE.captures_iter(source) {
        if let Some(m) = cap.get(1) {
            imports.insert(m.as_str().to_string());
        }
    }
    // Block form: `import ( "<path>"; "<other>" )`. Capture the block body
    // then extract every quoted path inside.
    for cap in IMPORT_BLOCK_RE.captures_iter(source) {
        let Some(body) = cap.get(1) else {
            continue;
        };
        for inner_cap in QUOTED_RE.captures_iter(body.as_str()) {
            if let Some(m) = inner_cap.get(1) {
                imports.insert(m.as_str().to_string());
            }
        }
    }
    imports.into_iter().collect()
}

fn make_seed(
    pkg: &GoPackage,
    files: GoPackageFiles,
    imported_context: Vec<SeedFile>,
) -> FeatureSeed {
    let is_main = pkg.name == "main";
    let command_name = if is_main {
        command_name_for_dir(&pkg.dir_rel)
    } else {
        None
    };
    let display_name = command_name
        .clone()
        .unwrap_or_else(|| display_name_for_package(pkg));

    let entry_path = files
        .owned
        .iter()
        .find(|f| *f == "main.go" || f.ends_with("/main.go"))
        .cloned()
        .or_else(|| files.owned.first().cloned())
        .unwrap_or_else(|| pkg.dir_rel.clone());

    let test_command = scoped_test_command(&pkg.dir_rel);
    let tests: Vec<SeedTest> = files
        .tests
        .iter()
        .map(|path| SeedTest {
            path: path.clone(),
            command: Some(test_command.clone()),
        })
        .collect();

    let mut context_files = Vec::new();
    for f in files.generated {
        context_files.push(SeedFile {
            path: f,
            reason: "generated go file".to_string(),
        });
    }
    context_files.extend(imported_context);

    let owned_files: Vec<SeedFile> = files
        .owned
        .iter()
        .filter(|f| **f != entry_path)
        .map(|f| SeedFile {
            path: f.clone(),
            reason: "go package source".to_string(),
        })
        .collect();

    let source = if command_name.is_some() {
        "go-cmd"
    } else if pkg.dir_rel.is_empty() {
        "go-root-package"
    } else if pkg.dir_rel.starts_with("internal/") {
        "go-internal-package"
    } else {
        "go-package"
    };

    let kind = if is_main {
        FeatureKind::CliCommand
    } else {
        FeatureKind::Library
    };

    let mut tags = vec!["go".to_string()];
    tags.push(if is_main { "cli" } else { "package" }.to_string());

    let title = if is_main {
        format!("Go binary `{display_name}`")
    } else {
        format!("Go package `{display_name}`")
    };
    let summary = if is_main {
        format!(
            "Go {} package at {} with {} source file(s)",
            display_name,
            if pkg.dir_rel.is_empty() {
                ".".to_string()
            } else {
                pkg.dir_rel.clone()
            },
            files.owned.len()
        )
    } else {
        format!(
            "Go package {} ({}) with {} source file(s)",
            pkg.import_path,
            pkg.name,
            files.owned.len()
        )
    };

    FeatureSeed {
        summary,
        source,
        entry_symbol: if is_main {
            Some("main".to_string())
        } else {
            None
        },
        entry_command: command_name,
        // Test commands do not affect feature IDs; file refs cannot store commands.
        test_command: if files.tests.is_empty() {
            None
        } else {
            Some(test_command.clone())
        },
        tags,
        owned_files,
        context_files,
        tests,
        test_prefixes: if pkg.dir_rel.is_empty() {
            Vec::new()
        } else {
            vec![pkg.dir_rel.clone()]
        },
        ..FeatureSeed::new(kind, Language::Go, title, entry_path)
    }
}

/// Run tests within the package subtree (the whole module for its root).
fn scoped_test_command(dir_rel: &str) -> String {
    if dir_rel.is_empty() {
        "go test ./...".to_string()
    } else {
        format!("go test ./{dir_rel}/...")
    }
}

fn command_name_for_dir(dir_rel: &str) -> Option<String> {
    let parts: Vec<&str> = dir_rel.split('/').filter(|p| !p.is_empty()).collect();
    if parts.len() == 2 && parts[0] == "cmd" {
        return Some(parts[1].to_string());
    }
    None
}

fn display_name_for_package(pkg: &GoPackage) -> String {
    if pkg.dir_rel.is_empty() {
        return pkg.name.clone();
    }
    pkg.dir_rel
        .rsplit_once('/')
        .map(|(_, tail)| tail.to_string())
        .unwrap_or_else(|| pkg.dir_rel.clone())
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
    fn cmd_subdir_main_yields_go_cmd_seed() {
        let dir = tempdir().unwrap();
        write(dir.path(), "go.mod", "module example.com/acme\n");
        write(
            dir.path(),
            "cmd/server/main.go",
            "package main\nfunc main() {}\n",
        );
        let seeds = GoMapper.map(&MapperContext::for_root(dir.path())).unwrap();
        let s = seeds
            .iter()
            .find(|s| s.source == "go-cmd")
            .expect("go-cmd seed");
        assert_eq!(s.entry_command.as_deref(), Some("server"));
        assert_eq!(s.kind, FeatureKind::CliCommand);
    }

    #[test]
    fn root_main_go_only_when_package_main() {
        let dir = tempdir().unwrap();
        write(dir.path(), "go.mod", "module example.com/app\n");
        write(dir.path(), "main.go", "package main\nfunc main() {}\n");
        let seeds = GoMapper.map(&MapperContext::for_root(dir.path())).unwrap();
        assert!(seeds.iter().any(|s| s.source == "go-root-package"));
    }

    #[test]
    fn root_main_go_skipped_when_not_package_main() {
        let dir = tempdir().unwrap();
        write(dir.path(), "go.mod", "module example.com/lib\n");
        write(dir.path(), "foo.go", "package lib\n");
        let seeds = GoMapper.map(&MapperContext::for_root(dir.path())).unwrap();
        assert!(!seeds.iter().any(|s| s.kind == FeatureKind::CliCommand));
        assert!(seeds.iter().any(|s| s.kind == FeatureKind::Library));
    }

    #[test]
    fn no_seeds_without_go_mod() {
        let dir = tempdir().unwrap();
        write(dir.path(), "stray.go", "package stray\n");
        let seeds = GoMapper.map(&MapperContext::for_root(dir.path())).unwrap();
        assert!(seeds.is_empty());
    }

    #[test]
    fn library_package_emits_library_seed() {
        let dir = tempdir().unwrap();
        write(dir.path(), "go.mod", "module example.com/acme\n");
        write(
            dir.path(),
            "pkg/util/util.go",
            "package util\nfunc Helper() {}\n",
        );
        let seeds = GoMapper.map(&MapperContext::for_root(dir.path())).unwrap();
        let s = seeds
            .iter()
            .find(|s| s.source == "go-package")
            .expect("go-package seed");
        assert_eq!(s.kind, FeatureKind::Library);
        assert_eq!(s.entry_path, "pkg/util/util.go");
    }

    #[test]
    fn ignored_package_members_cannot_determine_identity_or_attach() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        write(root, "go.mod", "module example.com/acme\n");
        write(
            root,
            ".gitignore",
            "pkg/util/a_ignored.go\npkg/util/main.go\npkg/util/ignored_test.go\npkg/util/ignored.pb.go\n",
        );
        write(root, "pkg/util/a_ignored.go", "package main\n");
        write(root, "pkg/util/main.go", "package main\nfunc main() {}\n");
        write(root, "pkg/util/ignored_test.go", "package util\n");
        write(root, "pkg/util/ignored.pb.go", "package util\n");
        write(root, "pkg/util/util.go", "package util\n");
        write(root, "pkg/util/visible.go", "package util\n");
        write(root, "pkg/util/util_test.go", "package util\n");
        let seeds = GoMapper.map(&MapperContext::for_root(root)).unwrap();
        assert_eq!(seeds.len(), 1);
        let seed = &seeds[0];
        assert_eq!(seed.kind, FeatureKind::Library);
        assert_eq!(seed.entry_path, "pkg/util/util.go");
        assert_eq!(
            seed.owned_files
                .iter()
                .map(|f| f.path.as_str())
                .collect::<Vec<_>>(),
            vec!["pkg/util/visible.go"]
        );
        assert_eq!(
            seed.tests
                .iter()
                .map(|t| t.path.as_str())
                .collect::<Vec<_>>(),
            vec!["pkg/util/util_test.go"]
        );
        assert!(seed.context_files.is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn nonregular_go_paths_cannot_name_or_join_package() {
        use std::os::unix::net::UnixListener;

        let dir = tempdir().unwrap();
        let root = dir.path();
        write(root, "go.mod", "module example.com/acme\n");
        write(root, "util.go", "package util\n");
        let _source_socket = UnixListener::bind(root.join("a_socket.go")).unwrap();
        let _test_socket = UnixListener::bind(root.join("socket_test.go")).unwrap();
        let seeds = GoMapper.map(&MapperContext::for_root(root)).unwrap();
        assert_eq!(seeds.len(), 1);
        assert_eq!(seeds[0].kind, FeatureKind::Library);
        assert_eq!(seeds[0].entry_path, "util.go");
        assert!(seeds[0].owned_files.is_empty());
        assert!(seeds[0].tests.is_empty());
    }

    #[test]
    fn internal_package_tagged_separately() {
        let dir = tempdir().unwrap();
        write(dir.path(), "go.mod", "module example.com/acme\n");
        write(
            dir.path(),
            "internal/auth/auth.go",
            "package auth\nfunc Login() {}\n",
        );
        let seeds = GoMapper.map(&MapperContext::for_root(dir.path())).unwrap();
        assert!(seeds.iter().any(|s| s.source == "go-internal-package"));
    }

    #[test]
    fn tests_attach_with_scoped_command() {
        let dir = tempdir().unwrap();
        write(dir.path(), "go.mod", "module example.com/acme\n");
        write(
            dir.path(),
            "pkg/util/util.go",
            "package util\nfunc Helper() {}\n",
        );
        write(
            dir.path(),
            "pkg/util/util_test.go",
            "package util\nimport \"testing\"\nfunc TestHelper(t *testing.T) {}\n",
        );
        let seeds = GoMapper.map(&MapperContext::for_root(dir.path())).unwrap();
        let s = seeds
            .iter()
            .find(|s| s.entry_path == "pkg/util/util.go")
            .expect("util package seed");
        assert_eq!(s.tests.len(), 1);
        assert_eq!(s.tests[0].path, "pkg/util/util_test.go");
        assert_eq!(
            s.tests[0].command.as_deref(),
            Some("go test ./pkg/util/..."),
            "test command must be package-scoped, not unscoped ./..."
        );
    }

    #[test]
    fn generated_files_segregated_into_context() {
        let dir = tempdir().unwrap();
        write(dir.path(), "go.mod", "module example.com/acme\n");
        write(
            dir.path(),
            "pkg/api/api.go",
            "package api\nfunc Real() {}\n",
        );
        write(
            dir.path(),
            "pkg/api/messages.pb.go",
            "package api\n// generated grpc\n",
        );
        write(
            dir.path(),
            "pkg/api/header_marker.go",
            "// Code generated by hand-edit-me-not. DO NOT EDIT.\npackage api\nfunc Marker() {}\n",
        );
        let seeds = GoMapper.map(&MapperContext::for_root(dir.path())).unwrap();
        let s = seeds
            .iter()
            .find(|s| s.entry_path == "pkg/api/api.go")
            .expect("api package seed");
        let context_paths: Vec<&str> = s.context_files.iter().map(|f| f.path.as_str()).collect();
        assert!(
            context_paths.contains(&"pkg/api/messages.pb.go"),
            "messages.pb.go should be in context, got {context_paths:?}"
        );
        assert!(
            context_paths.contains(&"pkg/api/header_marker.go"),
            "header-marked generated file should be in context, got {context_paths:?}"
        );
        let owned_paths: Vec<&str> = s.owned_files.iter().map(|f| f.path.as_str()).collect();
        assert!(
            !owned_paths.iter().any(|p| p.ends_with(".pb.go")),
            ".pb.go should not be owned, got {owned_paths:?}"
        );
    }

    #[test]
    fn vendor_and_testdata_dirs_skipped() {
        let dir = tempdir().unwrap();
        write(dir.path(), "go.mod", "module example.com/acme\n");
        write(
            dir.path(),
            "vendor/dep/thing.go",
            "package dep\nfunc Vendored() {}\n",
        );
        write(
            dir.path(),
            "pkg/util/testdata/fixture.go",
            "package util\nfunc Fixture() {}\n",
        );
        write(
            dir.path(),
            "pkg/util/util.go",
            "package util\nfunc Real() {}\n",
        );
        let seeds = GoMapper.map(&MapperContext::for_root(dir.path())).unwrap();
        let entry_paths: Vec<&str> = seeds.iter().map(|s| s.entry_path.as_str()).collect();
        assert!(
            !entry_paths
                .iter()
                .any(|p| p.starts_with("vendor/") || p.contains("/testdata/")),
            "vendor/ or testdata/ leaked, got {entry_paths:?}"
        );
        assert!(
            entry_paths.contains(&"pkg/util/util.go"),
            "expected pkg/util/util.go seed, got {entry_paths:?}"
        );
    }

    #[test]
    fn nested_go_mod_subtree_skipped() {
        let dir = tempdir().unwrap();
        write(dir.path(), "go.mod", "module example.com/acme\n");
        write(
            dir.path(),
            "pkg/util/util.go",
            "package util\nfunc Real() {}\n",
        );
        write(
            dir.path(),
            "tools/go.mod",
            "module example.com/acme/tools\n",
        );
        write(
            dir.path(),
            "tools/gen/main.go",
            "package main\nfunc main() {}\n",
        );
        let seeds = GoMapper.map(&MapperContext::for_root(dir.path())).unwrap();
        let entry_paths: Vec<&str> = seeds.iter().map(|s| s.entry_path.as_str()).collect();
        assert!(
            !entry_paths.iter().any(|p| p.starts_with("tools/")),
            "nested-module tools/ leaked, got {entry_paths:?}"
        );
        assert!(entry_paths.contains(&"pkg/util/util.go"));
    }

    #[test]
    fn same_repo_import_attaches_context_files() {
        let dir = tempdir().unwrap();
        write(dir.path(), "go.mod", "module example.com/acme\n");
        write(
            dir.path(),
            "internal/auth/auth.go",
            "package auth\n\nfunc Login() {}\n",
        );
        write(
            dir.path(),
            "cmd/server/main.go",
            "package main\n\nimport (\n  \"example.com/acme/internal/auth\"\n)\n\nfunc main() { auth.Login() }\n",
        );
        let seeds = GoMapper.map(&MapperContext::for_root(dir.path())).unwrap();
        let server = seeds
            .iter()
            .find(|s| s.source == "go-cmd")
            .expect("server seed");
        let imported: Vec<&str> = server
            .context_files
            .iter()
            .filter(|f| f.reason.starts_with("imported package "))
            .map(|f| f.path.as_str())
            .collect();
        assert!(
            imported.contains(&"internal/auth/auth.go"),
            "expected auth.go in import context, got {imported:?}"
        );
    }

    #[test]
    fn single_line_imports_attach_context_files() {
        let dir = tempdir().unwrap();
        write(dir.path(), "go.mod", "module example.com/acme\n");
        write(dir.path(), "internal/auth/auth.go", "package auth\n");
        write(dir.path(), "internal/db/db.go", "package db\n");
        write(
            dir.path(),
            "cmd/server/main.go",
            "package main\n\nimport \"example.com/acme/internal/auth\"\nimport _ \"example.com/acme/internal/db\"\n\nfunc main() {}\n",
        );
        let seeds = GoMapper.map(&MapperContext::for_root(dir.path())).unwrap();
        let server = seeds
            .iter()
            .find(|s| s.source == "go-cmd")
            .expect("server seed");
        let imported: Vec<&str> = server
            .context_files
            .iter()
            .filter(|f| f.reason.starts_with("imported package "))
            .map(|f| f.path.as_str())
            .collect();
        assert_eq!(
            imported,
            ["internal/auth/auth.go", "internal/db/db.go"],
            "single-line imports must attach context"
        );
    }

    #[test]
    fn import_context_bounded_at_24() {
        let dir = tempdir().unwrap();
        write(dir.path(), "go.mod", "module example.com/acme\n");
        let mut imports = String::new();
        for i in 0..30 {
            write(
                dir.path(),
                &format!("internal/pkg{i}/pkg{i}.go"),
                &format!("package pkg{i}\n\nfunc F() {{}}\n"),
            );
            imports.push_str(&format!("  \"example.com/acme/internal/pkg{i}\"\n"));
        }
        let main_src = format!("package main\n\nimport (\n{imports})\n\nfunc main() {{}}\n");
        write(dir.path(), "cmd/server/main.go", &main_src);
        let seeds = GoMapper.map(&MapperContext::for_root(dir.path())).unwrap();
        let server = seeds
            .iter()
            .find(|s| s.source == "go-cmd")
            .expect("server seed");
        let imported_count = server
            .context_files
            .iter()
            .filter(|f| f.reason.starts_with("imported package "))
            .count();
        assert_eq!(
            imported_count, 24,
            "import context must be capped at 24, got {imported_count}"
        );
    }

    #[test]
    fn excluded_file_does_not_drop_whole_package() {
        use globset::{Glob, GlobSetBuilder};
        let dir = tempdir().unwrap();
        write(dir.path(), "go.mod", "module example.com/acme\n");
        write(
            dir.path(),
            "pkg/util/a_excluded.go",
            "package util\nfunc Excluded() {}\n",
        );
        write(
            dir.path(),
            "pkg/util/z_kept.go",
            "package util\nfunc Kept() {}\n",
        );
        let mut builder = GlobSetBuilder::new();
        builder.add(Glob::new("**/a_excluded.go").unwrap());
        let excludes = builder.build().unwrap();
        let ctx = MapperContext::with_excludes(dir.path(), Some(&excludes));
        let seeds = GoMapper.map(&ctx).unwrap();
        let entry_paths: Vec<&str> = seeds.iter().map(|s| s.entry_path.as_str()).collect();
        assert!(
            entry_paths.contains(&"pkg/util/z_kept.go"),
            "package was dropped when excluded file sorted first: got {entry_paths:?}"
        );
        assert!(
            !entry_paths.contains(&"pkg/util/a_excluded.go"),
            "excluded file leaked into seed: {entry_paths:?}"
        );
    }

    #[test]
    fn map_is_deterministic_across_runs() {
        let dir = tempdir().unwrap();
        write(dir.path(), "go.mod", "module example.com/acme\n");
        write(
            dir.path(),
            "cmd/server/main.go",
            "package main\nfunc main() {}\n",
        );
        write(
            dir.path(),
            "pkg/util/zebra.go",
            "package util\nfunc Zebra() {}\n",
        );
        write(
            dir.path(),
            "pkg/util/alpha.go",
            "package util\nfunc Alpha() {}\n",
        );
        let ctx = MapperContext::for_root(dir.path());
        let first = GoMapper.map(&ctx).unwrap();
        let second = GoMapper.map(&ctx).unwrap();
        assert_eq!(format!("{first:?}"), format!("{second:?}"));
    }

    #[test]
    fn mixed_package_dir_has_lexicographic_winner() {
        // Invalid Go can occur during edits; mapping must still be deterministic.
        let dir = tempdir().unwrap();
        write(dir.path(), "go.mod", "module example.com/acme\n");
        write(dir.path(), "pkg/m/a_lib.go", "package lib\nfunc Lib() {}\n");
        write(
            dir.path(),
            "pkg/m/z_main.go",
            "package main\nfunc main() {}\n",
        );
        let ctx = MapperContext::for_root(dir.path());
        let first = GoMapper.map(&ctx).unwrap();
        let second = GoMapper.map(&ctx).unwrap();
        assert_eq!(format!("{first:?}"), format!("{second:?}"));
        assert_eq!(first.len(), 1, "one package, one seed: {first:?}");
        assert_eq!(first[0].kind, FeatureKind::Library);
        assert_eq!(first[0].entry_path, "pkg/m/a_lib.go");
    }
}
