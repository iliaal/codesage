# CodeSage

[![CI](https://github.com/iliaal/codesage/actions/workflows/ci.yml/badge.svg)](https://github.com/iliaal/codesage/actions/workflows/ci.yml)
[![Tests](https://github.com/iliaal/codesage/actions/workflows/tests.yml/badge.svg)](https://github.com/iliaal/codesage/actions/workflows/tests.yml)
[![Secret scan](https://github.com/iliaal/codesage/actions/workflows/secret-scan.yml/badge.svg)](https://github.com/iliaal/codesage/actions/workflows/secret-scan.yml)
[![Version](https://img.shields.io/github/v/release/iliaal/codesage)](https://github.com/iliaal/codesage/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Follow @iliaa](https://img.shields.io/badge/Follow-@iliaa-000000?style=flat&logo=x&logoColor=white)](https://x.com/intent/follow?screen_name=iliaa)

![CodeSage: structural and semantic code intelligence for AI agents](images/codesage-hero.jpg)

CodeSage is a code intelligence engine for AI coding agents. It combines structural graph queries (symbols, references, dependencies) and semantic search (embedding retrieval with cross-encoder reranking) in a single Rust binary, usable as a CLI or over MCP. Ten languages today (PHP, Python, C, C++, Java, Rust, JavaScript, TypeScript, Go, Blood). A [controlled run on 20 public Requests queries](bench/public-corpus-results/requests-controls-2026-10-03/README.md) measured recall@10 of 1.00 versus 0.45 for a random-file placebo at the same byte budget. This bounded result does not establish quality across languages.

## 🔍 What you can do with it

- Find code by natural-language query: "where does auth happen?", "error handling in the GC".
- Look up symbol definitions by name across a codebase.
- Trace imports, calls, and inheritance for any symbol.
- Map import and include relationships between files.
- Estimate which files a change breaks (change impact analysis).
- Build curated code bundles for LLM consumption in JSON, markdown, or flat-text (gitingest-style) form.
- Read per-file git history: churn, fix ratio, historical co-change, risk score.
- Browse the project as **behavior-keyed feature slices**: each slice bundles an entrypoint + owned files + context files + tests + crossed trust boundaries, mapped deterministically from build manifests and framework routing (Cargo bins, Laravel routes, Flask/FastAPI/Django routes, Express/Fastify/Hono routes, php-src `ext/*`, Next.js `app/**`, CMake/CUDA targets, Python `__main__`, Go `cmd/*`, etc.).
- Inspect **trust boundaries** per file (`network`, `filesystem`, `process-exec`, `secrets`, `database`, `user-input`, `external-api`, `serialization`, `auth`, `concurrency`) derived from imports/includes/calls; same signal folds into `assess_risk` and surfaces as security-review notes when ≥3 boundaries are crossed.
- Expose all of the above over MCP so Claude Code, Codex, or Cursor can call them.

## Capability summary

The rows follow the capabilities that GitNexus, SocratiCode, code-review-graph, claude-context, and repowise commonly advertise. The right-hand column is what CodeSage ships.

| Capability | CodeSage |
|---|---|
| First-call project orientation (languages, freshness, features, top risk, conventions, next calls) | ✓ via `project_overview`, one bounded response |
| Tool, field, and error help; task recipes | ✓ via MCP `help`, including before indexing |
| Natural-language semantic search | ✓ Jina code embeddings + optional cross-encoder reranker |
| Symbol-level lookup (definitions, references, callers/callees, inheritance) | ✓ tree-sitter, 9 languages, exact line/column ranges |
| File-level dependency mapping (imports / imported-by) | ✓ via `list_dependencies` |
| One entity card (file, symbol, feature, or directory) | ✓ via `describe` and `codesage describe`, with section expansion calls and open review findings |
| Response size and follow-up navigation | ✓ `detail`, `budget_tokens`, and ranked `next[]` MCP calls |
| Change impact / blast-radius analysis | ✓ via `impact_analysis`, configurable depth, symbol or file target |
| Call-flow / "who-touches-X" tracing | ✓ via `find_references` + `impact_analysis` composition |
| Per-file risk score (churn, fix ratio, blast radius, coupling, test gap, cycles, trust boundaries) | ✓ via `assess_risk`, seven-signal blend |
| Patch-level risk aggregation (max/mean, hotspots, test-gap files) | ✓ via `assess_risk` with `aggregate: true`; per-file scores for a set via `assess_risk` `targets` |
| Historical co-change / coupling | ✓ via `find_coupling`, decay-weighted with τ=180d |
| Near-clone / structural-similarity detection | ✓ via `find_similar` / `codesage similar`, MinHash over AST shape, identifiers ignored |
| Test-recommendation for a changed file set | ✓ via `recommend_tests`, sibling conventions for 7 frameworks + co-change |
| Pre-commit review prediction (severity-ranked objections for a patch) | ✓ via `review_rehearsal`, composes risk-diff + recommend-tests + drift + feature mapping |
| Curated context bundle for downstream LLM | ✓ via `bundle`, callers + callees optional |
| Session-baseline diff (did this session decay the index?) | ✓ via `session` (`action: start` / `end`), cycle + risk regressions |
| Cycle / SCC detection in the import graph | ✓ folded into `assess_risk` and its aggregate `cycles_touching_patch` |
| Feature-slice mapping (behavior-keyed bundles) | ✓ via `codesage map` / `features-list` / `feature-show` / `feature-for`, MCP `features` (with `target` for one file) |
| Curated feature bundle (entry + owned + tests + context for one slice) | ✓ via `codesage feature-bundle <id>` and MCP `bundle` with a `feat_` target |
| Trust-boundary derivation (network / fs / secrets / process-exec / db / etc.) | ✓ per-file table from imports/includes/calls and Java framework roles, aggregated per feature, feeds `assess_risk` |
| Local deployment (no Docker, no managed services) | ✓ one application binary + one SQLite file per project; Linux inference needs ONNX Runtime |
| Auto-refresh on commit/merge/checkout/rebase | ✓ git hooks installed by `codesage install-hooks` |
| Symbol-level edits (rename, move, replace_symbol_body) | Not supported: read-only by design; pair with Serena or your editor |
| Multimodal ingest (images / audio / video / PDFs) | Not supported: out of scope, code-intel only |
| Cross-repo queries | Not yet: single-project routing today; on the roadmap, not shipped |

## Supported languages

PHP, Python, C, C++, Java, Rust, JavaScript, TypeScript, Go, Blood.

For Rust workspace packages on editions 2018, 2021, or 2024, call resolution follows local Cargo path dependencies, package aliases, library names, and named public re-exports. The source must match the index, and libraries must use `src/lib.rs`. Build scripts, custom library paths, optional or target-specific dependencies, and glob re-exports remain unresolved. Macro expansion is not modeled.

## Why a single Rust binary

CodeSage ships as one application binary plus a local SQLite database under `.codesage/` per project. Linux inference loads an ONNX Runtime shared library; Apple builds link ONNX Runtime at build time. No Docker container, no external vector DB server, no embedding service, and no service manager. CLI commands run directly. MCP clients use `codesage mcp`, a stdio shim that starts or reuses a user-local Unix-socket daemon so concurrent agent sessions share one project cache, embedding model pool, reranker pool, and CUDA context. CodeSage provides no HTTP listener or remote MCP transport.

CLI `search` and `export` also reuse the running daemon's reranker. Without a daemon, they load a private session; inputs exceeding the daemon's per-text byte cap explicitly use private inference.

Use `codesage daemon stats --json --recent 20` to inspect the current daemon's request outcomes, cache reuse, queues, and outstanding executions. It connects only to an existing daemon from the same build and does not start one. `--recent` accepts 0 through 256; retained diagnostics exclude query text, source, and response bodies.

The `project_cache` gauges report cached canonical roots and raw paths, capped at 64 and 256 respectively, plus watcher and lifecycle lock counts. Cache eviction preserves live watchers; when every candidate is watched, new paths resolve without cache admission. Active watchers have no hard count limit.

For comparison or troubleshooting, set `CODESAGE_OVERVIEW_CACHE=0` to disable ranking reuse or `CODESAGE_DIAGNOSTICS=0` to disable diagnostic collection. Set these before starting the daemon; an existing daemon keeps its original environment. Diagnostics-disabled mode still reports scheduler limits and outstanding work. Neither switch disables admission limits or cancellation.

The daemon shares the indexed risk ranking across `project_overview` and `session` start, while refreshing Git and working-file annotations for each call. It bounds requests and physical work separately. Cancelling one caller does not cancel a shared ranking needed by another caller. Timeout, cancellation, saturation, shutdown, database contention, and incomplete analysis produce explicit tool errors. A client timeout alone does not prove work stopped: native inference or a download can continue until its worker exits. Check `work_continuing` and the execution diagnostics before interpreting a timeout as reclaimed capacity.

The daemon is a same-UID co-trust boundary, not a same-UID isolation boundary. Its socket is private to the Unix user and checks peer credentials, but any process running as that user can ask the daemon to open any onboarded project index. Run untrusted agents under a separate Unix user when project isolation matters. MCP calls are agent-safety capped; CLI commands remain operator tools and can request larger limits or file lists.

MCP input frames are limited to 16 MiB (16,777,216 bytes) before parsing, default-project injection, or forwarding. This applies to direct stdio, the stdio shim, and daemon sockets. The LF delimiter is excluded; CR and JSON escape bytes count. EOF also enforces the limit; daemon socket EOF retains its existing session-cancellation behavior. Default-project injection must also produce a frame within the limit. On the first excess byte, the connection closes without draining the rest or dispatching that frame; stdio exits with status 1 and logs the limit to stderr, while the daemon logs the error and continues serving other clients. Split large requests into smaller calls. Built-in indexing and reranking batches fit even with maximum JSON escaping. Response sizes are governed by their existing tool budgets, independently of this input limit.

For Linux CPU inference, install the runtime described in [CPU setup](#cpu-setup-linux). CUDA also needs the `nvidia-*-cu12` pip packages on the host (see [CUDA setup](#cuda-setup)); on Apple Silicon, set `device = "coreml"` instead (see [CoreML setup](#coreml-setup-macos)). Each host needs its matching build and runtime dependencies.

## 📊 Benchmarks

Retrieval quality is measured against semble's published corpus. The current controlled measurement covers its 20 Requests queries; the broader per-language table below is historical and has no measured placebo delta.

The git-mined ripgrep and nest figures were removed on 2026-08-04. They were measured at codesage 0.4.5, 16 tagged releases earlier (`git tag --sort=v:refname`), and describe a ranker that has since been largely rewritten. Neither corpus is present in `CODESAGE_BENCH_CORPUS_DIR`, so they cannot be re-measured at all. The same applies to the code-review-graph head-to-head that shared those corpora.

CodeSage embeds chunks (~50-line regions) rather than individual function bodies, which should suit a commit-style query describing behavior spread across several functions. Treat that as a hypothesis: the measurement behind it is one of the withdrawn figures, so it is untested at the current release.

### External-corpus benchmark (semble)

On 2026-10-03, installed CodeSage 0.38.0 ran all 20 corrected Requests queries against a freshly built CUDA index at the pinned repository revision. Each query used private inference in a fresh runtime directory, with no daemon reuse. The measured ranking override was `CODESAGE_QUALIFIED_NAME_BOOST=1`. The runner executed a seeded random-file placebo, a real `rg --sort path` floor, and rg cut at the CodeSage byte budget over the same 18 eligible files.

| Arm | Recall@10 | NDCG@10 | Mean path/content bytes |
|---|--:|--:|--:|
| CodeSage | 1.0000 | 0.9262 | 15,414.75 |
| Matched-byte placebo | 0.4500 | 0.2246 | 15,414.75 |
| rg floor | 0.6500 | 0.3313 | 34,207.40 |
| rg at matched budget | 0.6500 | 0.3313 | 11,466.95 |

CodeSage minus placebo recall@10 was **+0.5500**, with 11/20 strict case wins. The [scorecard and provenance](bench/public-corpus-results/requests-controls-2026-10-03/README.md) define the byte unit, random sampling, literal-token rg query policy, and limits of this single-repository, single-seed measurement. All 20 placebo pages consumed exactly the CodeSage budget; rg can exhaust its matches before that budget. This measures current-state file retrieval, not agent completion, indexing speed, or prospective change prediction.

The following 2026-09-08 figures are retained as historical observations from a modified 0.27.0 binary. Their placebo deltas are **unknown**: the original runs did not execute controls. They are withdrawn as current-release quality or ranking-advantage claims. A controlled rerun across all 663 queries is still needed for those claims.

[semble](https://github.com/MinishLab/semble) publishes 1,251 queries over 63 repositories and 19 languages. This 2026-09-08 run uses its corrected annotations at [a772a37](https://github.com/MinishLab/semble/commit/a772a37d558c11bffbd99b18141705df3f2982be) and each repository's pinned revision and `benchmark_root`.

CodeSage uses Jina v2 base-code embeddings and the MiniLM cross-encoder reranker on CUDA. Results are deduplicated by file; each language's NDCG@10 is the mean over its queries.

| Language | Historical CodeSage NDCG@10 | Placebo delta | Repositories | Queries |
|---|--:|--:|--:|--:|
| JavaScript | 0.9434 | unknown | 3 | 60 |
| C++ | 0.9007 | unknown | 3 | 60 |
| Go | 0.8805 | unknown | 3 | 58 |
| Python | 0.8686 | unknown | 9 | 184 |
| PHP | 0.8539 | unknown | 3 | 60 |
| Java | 0.8441 | unknown | 3 | 61 |
| Rust | 0.7653 | unknown | 3 | 60 |
| TypeScript | 0.7493 | unknown | 3 | 60 |
| C | 0.7455 | unknown | 3 | 60 |

[Run artifact](bench/public-corpus-results/semble-per-language-2026-09-08-corrected.json): 33 repositories, 663 queries, nine languages, zero skipped repositories, and zero degraded queries. It records per-query stderr and fallback classification, annotation and source hashes, the CUDA binary hash, and fresh fingerprint attestations for all indexes. The binary reports 0.27.0 and includes the recorded uncommitted changes; it is not the stock 0.27.0 release. Parser syntax-error diagnostics remain in the artifact, separately from read failures and query degradation.

The [historical upstream comparison at d899d610](https://github.com/MinishLab/semble/blob/d899d610039d6e84de0bb2f236c5e8d75c5c5049/README.md) retains its published competitor figures. Those tools were not rerun against the corrected annotations. Upstream also scores chunk positions and weights repositories equally, so those figures are not a direct comparison with this file-level, query-weighted table.

No pooled score is reported: 588 of the corpus's 1,251 queries (47%) target the ten languages CodeSage does not parse. That coverage gap is separate from retrieval quality. C and TypeScript are the lowest-scoring supported languages in this run.

### Why the previously published numbers were withdrawn

This section used to claim `recall@10 = 0.932 / NDCG@10 = 0.788` over 602 queries. Those figures were withdrawn on 2026-08-04 and are not comparable to the table above:

- They were measured across **whole repositories**. semble's `repos.json` carries a `benchmark_root` per repo (29 of the 33 supported repos point at a subdirectory: `monolog` to `src/Monolog`, `curl` to `lib`), and that subdirectory is what their harness indexes. Scoring the whole repo makes the ranker compete against tests, docs and sibling packages the other arms never see.
- The harness scored a **crashed query as 0.000**. `codesage search` could write a complete result set and then abort at teardown; those queries were silently counted as total misses. That alone moved `monolog` from a true 0.8888 to a published 0.8388, and propagated into the PHP row.

The harness retains usable results from nonzero exits and reports degradation per repository and language. It also records stderr and flags inference fallbacks even when a query exits successfully. Runs with skipped repositories or classified degradation are withheld from the published table.

The table measures codesage against semble's published ground truth. It does not compare codesage with semble: a head-to-head would require running semble end-to-end on the same 63 repos under matched conditions, which is out of scope here.

To reproduce the historical instrument, use the annotation and repository revisions and embedding configurations recorded in its artifact. This command does not execute placebo or rg controls; use `bench/codesage-bench-runner` for controlled ranking claims. Clear experimental `CODESAGE_*` overrides and fully rebuild the indexes with the matching CUDA binary before scoring:

```sh
python3 bench/semble-ndcg-runner \
  --corpus ~/.cache/semble-bench \
  --annotations <semble>/benchmarks/annotations \
  --repos <semble>/benchmarks/repos.json \
  --codesage-bin "$PWD/target/release/codesage" \
  --json results.json
```

Index each repo inside its `benchmark_root`, not at the repo root, and pass `--codesage-bin` as an absolute path: each search runs with its cwd set to the corpus repo.

For your own codebase, `bench/codesage-bench-runner <corpus.yaml>` takes a `project_root` plus a `cases` list of `{id, query, expected_files}`. It always executes placebo and rg controls, ignores ambient rg configuration with `--no-config`, refuses stale semantic indexes, and pins source, chunk, config, binary, ranking settings, and model artifact provenance. Executable paths resolve once from your caller directory and `PATH`; every child uses that absolute identity. Each query runs private inference in a fresh runtime directory; initialization logs and directory checks enforce no daemon reuse. If you configure a reranker, repeat `--reranker-artifact` for its tokenizer and selected ONNX graph. When you compare several input files, each paired case must agree on its originating provenance; compatible projects may use different file orders and partitions. Private corpora are not bundled.

## 🚀 Getting started

First follow the build and runtime dependency steps for [Linux CPU](#cpu-setup-linux),
[CUDA](#cuda-setup), or [macOS CoreML](#coreml-setup-macos). Put the built `codesage`
binary on `PATH` before changing to your project directory; `cargo build` does
not add it to `PATH`. `codesage init` writes `device = "gpu"`, so select the
matching `[embedding].device` in `.codesage/config.toml` before indexing.

```bash
# Initialize and index a project after platform setup
cd /path/to/your/project
codesage init
# Set [embedding].device for your CPU, CUDA, or CoreML setup first
codesage index

# Search
codesage search "authentication handler"
codesage search --json --limit 20 "database connection pooling"
codesage search --json --explain "database connection pooling"

# Structural queries
codesage find-symbol MyClass
codesage find-references some_function --kind call
codesage dependencies src/main.py

# Change impact analysis (who breaks if you touch this?)
codesage impact DocumentRepository --depth 2 --source-only
codesage impact src/auth/session.ts --json

# Context bundle for LLM consumption
codesage export "authentication flow" --limit 5 --callers
codesage export MyClass --format md
codesage export src/auth/session.ts --format json
codesage export "auth flow" --format ingest    # gitingest-style flat-text bundle

# Git history: churn, fix ratio, co-change, risk score
codesage git-index                                          # initial populate; hooks keep it fresh
codesage git-index --full                                   # force full rescan (weekly hygiene)
codesage coupling src/auth/session.ts --limit 5             # files that historically change with this
codesage risk src/auth/session.ts                           # score with decomposition

# MCP for Claude Code / Codex / Cursor (stdio shim starts/reuses one local daemon)
claude mcp add --scope user codesage -- codesage mcp

# Auto-reindex on git operations (--strict: exit 1 if any requested hook is skipped)
codesage install-hooks

# Diagnose installation
codesage doctor
```

## ⚙️ Recipes

### Navigate with MCP

Call `help` with an absolute existing `project` directory to inspect a tool, field, or error code, even before you index the project. For a task recipe, pass `intent`: `review`, `fix_bug`, `rename`, `add_feature`, `before_commit`, or `debug_failure`. Recipes give you ordered calls, argument bindings, and stopping conditions. The latency price list reports observations from the running daemon; tools without measurements read `unknown`.

Use `detail: "compact"` for short rows, `"standard"` for the normal payload, or `"full"` for available source snippets and risk detail. Row-returning tools accept `budget_tokens` of at least 256, approximated as four serialized UTF-8 bytes per token and capped by the tool's server limit. Read `completeness` for omissions and recovery calls; `cost.bytes` counts the final JSON payload, including its envelope. A response that cannot fit while retaining required evidence reports `cost.budget_exceeded`.

Follow `next[]` for up to three ranked calls with a short `why`. The list is empty when the response offers no further step. For stale-index recovery, run the command in `index.recover` from its `cwd`. A `describe` card also shows the count, IDs, and top summaries of open plugin review findings when a findings store exists; an unreadable store reports an unscored section.

### Inspect declarations and history

Before applying a proposed declaration, you can call MCP `edit_check` with `project`, `file_path`, `target`, and `replacement` (the complete declaration, including its signature and body). It compares against Git HEAD and reports signature and overload changes without modifying source or the index. Proven caller breakage is currently limited to same-file Rust free functions called through explicit `self::` or `super::` paths without imports, macros, or attributes. Other callers remain unknown; run the compiler and tests after applying the edit.

`codesage risk FILE --json` also reports `author_concentration` after `codesage git-index --full`. Contributions have a 180-day half-life within a 730-day window. `bus_factor` is the smallest number of author identities accounting for at least half the weighted commits; identities use normalized email, falling back to name, and need not represent distinct people. This information does not change the risk score. Missing history remains unknown.

Common pipelines using `codesage` with `git`. Each is one shell line and how to read the output.

### Risk check before committing

```bash
git diff --cached --name-only | codesage risk-diff
```

Pipes the staged file list through the patch risk rollup (MCP `assess_risk` with `aggregate: true`). Output shows the max risk score, files in each risk bucket (hotspot, fix-heavy, test-gap, wide blast radius), and paste-ready summary notes for the commit message or PR description. If `max_score >= 0.6` or `test_gap_files` is non-empty, add tests, split the patch, or call it out in the PR description. Check `unscored_files` too: those files have no indexed git history, so `max_score` did not evaluate them at all.

### Tests to run after editing

```bash
git diff --cached --name-only | codesage tests-for
```

Returns sibling tests (resolved by language convention) plus tests that historically change with the edited files (from co-change history).

### Audit a feature branch before opening a PR

```bash
git diff origin/main...HEAD --name-only | codesage risk-diff
```

Same as the pre-commit check, scoped to everything on the branch instead of the staged diff. Run it as the last step before `gh pr create`.

Use `codesage brief FILE --json` or `codesage rehearse FILE --json` to check whether other local or remote-tracking branches edit the same file. The scan uses merge-base diffs, excludes stacked branches and dependency manifests, and considers at most the newest 50 refs under a time budget. Read the scanned/total counts before interpreting an empty result. Branch evidence works without an index; rehearsal names the indexed checks it could not run.

### Inspect review objections in CI

```bash
# Prereq: the index must exist in CI; run `codesage index && codesage git-index`
# in an earlier step, or cache .codesage/ between runs.
set -o pipefail
git diff --name-only "origin/${GITHUB_BASE_REF:-main}...HEAD" \
  | codesage rehearse --json > review.json
jq '{objections, summary_notes}' review.json
```

Use the report as advisory evidence by default. Missing-test objections are `medium` and include the limits of the test discovery check. Even a complete index walk does not measure runtime coverage or establish whether a patch has adequate tests. High file risk likewise describes the file, not whether a particular patch is wrong.

If your patch includes files without indexed git history, `unscored-risk` names them. Its severity is `low` for mixed patches and `medium` when every file lacks history. Run `codesage git-index` and repeat the rehearsal before relying on history-based risk signals. Structural warnings still apply, and their risk bands identify structural-only scores.

If your team chooses a conservative merge policy, explicitly add a gate after printing the report:

```bash
jq -e '[.objections[] | select(.severity == "high")] | length == 0' review.json
```

This opt-in policy can reject patches based on heuristic risk. Read each objection's `evidence` and the report's `summary_notes`, including incomplete-check disclosures, before deciding how to handle a failure.

### What changed in the last week, ranked by risk

```bash
git log --since='1 week ago' --name-only --pretty='' | sort -u | codesage risk-diff --json | jq '.files[] | select(.score >= 0.5) | .file'
```

Lists high-risk files touched in recent history, for example when deciding where to focus refactoring.

### Which feature slices a branch touched

```bash
codesage features-list --since main --json | jq '.results[] | {id: .feature_id, title}'
```

`--since <ref>` (also on MCP `features`) keeps only slices whose entry, owned, or context files changed since the ref, via `git diff <ref>...HEAD`. Scopes a review to the features a branch actually moved instead of the whole map.

### Three checks for one file

```bash
codesage risk path/to/file.rs
codesage tests-for path/to/file.rs
codesage coupling path/to/file.rs --limit 5
```

Run these before you edit one specific file: the risk score, suggested tests, and historical co-change partners tell you how careful to be.

### Browse the project as feature slices

```bash
codesage map                                 # populate feature tables
codesage features-list --kind route --json   # all HTTP/router routes
codesage feature-for app/Http/Controllers/UserController.php
codesage feature-show feat_<id> --json       # one slice + its file refs + trust boundaries
codesage feature-bundle feat_<id> --json     # bundle the slice's code for an LLM
```

Use when answering "what slice owns this file?" or "give me the whole flow behind /users". The bundle is the same shape as any MCP `bundle` but anchored on the feature's curated file list instead of semantic search results.

Python route slices include literal Flask Blueprint prefixes from constructors and same-file registrations, FastAPI `APIRouter` constructor prefixes, and Django include chains resolved within the project. Repeated mounts produce separate route slices. Dynamic prefixes, cross-file Blueprint registrations, and FastAPI `include_router` expansion remain unresolved.

After upgrading, run `codesage map` in an existing project to refresh its route slices, then inspect them with `codesage features-list --kind route --json`. Remapping applies the new prefix rules even when source files have not changed.

### Trust-boundary inspection

```bash
codesage trust-boundaries crates/cli/src/main.rs --json
```

Per-file capability tags (network, filesystem, process-exec, secrets, database, user-input, external-api, serialization, auth, concurrency) derived from imports / includes / calls and source-evidenced Java framework roles. The same signal contributes to `assess_risk` and surfaces a "crosses N trust boundaries, security review recommended" note when a file touches three or more. These tags prioritize inspection; they do not trace untrusted values from sources to sinks or establish exploitability.

For Maven projects, `codesage map` groups conventional `src/main/java/` sources per module into web-entrypoint, application-service, persistence-boundary, external-client, configuration, and framework-component slices. Qualified or imported Spring, JAX-RS, servlet, and persistence annotations, repository inheritance, and HTTP client fields supply role evidence; file names and directory names alone do not. Imported types respect lexical shadowing, type parameters, and same-package declarations within the source root; supported client builders also accept static type imports. Source-declared single static member types take precedence over wildcard imports; same-named methods and fields do not shadow types. Web entrypoints add network, user-input, and serialization; persistence boundaries add database and serialization; external clients add network, external-api, and serialization. Role and import tags merge without duplicates. Custom Maven source roots and custom meta-annotations remain unclassified. Sources over 1 MB skip role inference while retaining current import tags within the structural reader's 10 MiB limit. An unavailable source or a 50,000-file discovery cap reports partial mapping and retains existing slices. If Java declaration context is unavailable, indexing preserves prior Java facts, reports incomplete work, and marks interpretation stale for retry. Run `codesage index --no-semantic` after upgrading to populate existing Java files and their slices; adding, changing, or removing Java source also refreshes unchanged Java dependents on the next index.

If a conflicting single static import's member kind is unavailable, wildcard role inference for that name remains unclassified. Java declaration context requires UTF-8 source; failed reads retain prior facts until a successful retry.

Qualified framework spellings also respect lexical, imported, and same-package types at the start of the name. Conventional Maven test sources can see declarations from the same module's main source root; main sources do not see test-only declarations, and modules remain isolated. Comments and type-use annotations inside qualified names preserve their type identity. HTTP client array fields supply the same role evidence as scalar fields, including multidimensional arrays and dimensions written after the variable name. Generic containers of clients supply no direct client role.

Accessible source-declared member types imported with ordinary or static wildcards participate in type precedence; static wildcards include only static member types, and imported methods and values do not shadow types. Import lookup respects public, package, and private declaration access. Interface and annotation-type client fields supply the same role evidence as class fields.

## 🔌 Agent plugins

`plugins/codesage-tools/` supports Claude Code and Codex from the same package. Both hosts ship the `codesage-retrieval` skill for reading results and building patch file sets; Claude additionally ships the task commands. CodeSage keeps MCP registration global, so install that server first with `codesage install codex --global`.

### Claude Code

```bash
claude plugin marketplace add /path/to/codesage
claude plugin install codesage-tools@codesage
/codesage-onboard /path/to/project
```

Slash commands: `/codesage-onboard`, `/codesage-reset`, `/codesage-reindex`, `/codesage-bench`, `/codesage-eval`, and `/codesage-prompt-override`, plus the four feature-slice review commands documented below (`/codesage-review`, `/codesage-triage`, `/codesage-revalidate`, `/codesage-report`). The plugin handles global MCP registration, per-project init, indexing, git hook install (Husky-aware), and writes a `.claude/CLAUDE.md` hint teaching the agent how to route MCP calls. `/codesage-prompt-override` prints a system-prompt fragment that steers Claude Code to prefer CodeSage's MCP tools over Grep for retrieval-shape tasks.

### Codex

Register this repository as a local marketplace, then install the plugin:

```bash
codex plugin marketplace add /path/to/codesage
codex plugin add codesage-tools@codesage
```

To use the task workflows as Codex skills, run `python3 scripts/install-codex-skills.py` from this checkout. It installs 9 thin adapters in `${CODEX_HOME:-$HOME/.codex}/skills`, replacing the CodeSage task skills and feature reviewer there, and writes the `codesage-bench` and `codesage-eval` adapters to this checkout's `.agents/skills/`, so Codex offers them only inside this repository. It removes earlier global bench and eval adapters that point at this checkout and leaves any other skill with those names in place. Keep the checkout available: each adapter reads the maintained command or agent file when invoked. Start a new Codex thread after installation. The eval workflow still reads Claude Code transcripts; it does not convert Codex sessions.

When a release is approved for push, `scripts/release.sh` bumps the plugin to the CodeSage release version and reinstalls it before pushing when `codex` is on `PATH`. During local plugin development between releases, update its manifest cachebuster and reinstall it from the same marketplace:

```bash
python3 "${CODEX_HOME:-$HOME/.codex}/skills/.system/plugin-creator/scripts/update_plugin_cachebuster.py" \
  /path/to/codesage/plugins/codesage-tools
codex plugin add codesage-tools@codesage
```

Start a new Codex thread after installation or reinstall so Codex loads the updated skill metadata and instructions.

## 🔍 Feature-slice review

CodeSage maps a project into behavior-keyed feature slices (routes, CLIs, libraries, test suites, jobs). The `codesage-tools` plugin ships a four-command workflow that dispatches read-only subagent reviews (one per slice, in parallel batches) and persists findings to gitignored JSON under `.codesage/findings/`. Each finding gets a stable `fnd_<hex>` ID so it can be referenced in commit messages and PR comments. Re-running keeps prior triage (`status` + audit-trail `history`) intact and merges new defects into the same per-feature file.

The subagent only gets `Read`, `Grep`, and read-only CodeSage MCP tools. The orchestrator batches risk across every owned file and computes a deterministic must-read plan: entry first, changed files next, then the highest-risk owned files. The plan covers at most five files for a normal slice and ten for a risky, trust-heavy, large, or broadly changed slice. The helper rejects responses that don't declare every required path as inspected. CodeSage's core stays read-only; findings are output that other tooling can consume.

The plugin runs evidence validation, identity matching, content-freshness checks, and findings merges through `bin/codesage-review-state`. It accepts exact short two-line code blocks while keeping strict single-line evidence rules, requires both block lines to stay inside the citation window, and reuses a prior ID only when evidence or nearby title and location identify the same defect. Reviewers still handle the code judgment.

### `/codesage-review`

Dispatches subagents in parallel batches over the project's mapped feature slices.

```
/codesage-review <project> [--limit N] [--jobs N] [--feature <id>]
                           [--kind <k>] [--focus all|product]
                           [--severity <s>] [--categories <c,c,...>]
                           [--deep] [--no-verify] [--max-verify-findings N]
                           [--model <m>] [--verify-model <m>]
```

- `<project>`: absolute path to an onboarded codesage project (must contain `.codesage/index.db`)
- `--limit N`: cap the number of features reviewed in one run (default `50`)
- `--jobs N`: parallel subagents per batch (default `4`, hard ceiling `8`)
- `--feature <id>`: review one specific `feat_<hex>`, skipping discovery
- `--kind <k>`: filter features by kind: `route`, `cli-command`, `service`, `library`, `test-suite`, `config`, `job`
- `--focus <all|product>`: default `all`; `product` excludes test-suite slices plus `bench/` and `scripts/` entries for a smaller product-code sweep
- `--severity <s>`: minimum severity to report: `low` / `medium` / `high` (default `medium`)
- `--categories <c,c,...>`: comma-separated list (default `bug,security`); other values include `perf`, `maintainability`
- `--deep`: use correctness, security, and lifecycle lenses on risky or large slices
- `--no-verify`: skip adversarial verification of new findings
- `--max-verify-findings <N>`: cap new findings checked by a feature's single batched verifier (default `5`, maximum `10`)
- `--model <m>` / `--verify-model <m>`: reviewer and verifier model overrides

Each findings document stores a content fingerprint over the feature's entry, owned, context, and test files plus the run's category/severity/focus scope, captured at dispatch time. Review skips a slice only when that fingerprint still matches, so triage edits can't make changed code appear fresh and a widened scope re-reviews unchanged slices; an explicit `--feature` request always re-reviews. Capped runs sort product paths and maximum owned-file risk first; full coverage remains the default.

### `/codesage-triage`

Pure local state edit. Appends a history entry on the named finding and updates its status. No LLM call, no re-review.

```
/codesage-triage <project> --finding <fnd_id> --status <open|false-positive|wont-fix|fixed> [--note <text>]
```

- `--finding <fnd_id>`: the `fnd_<hex>` ID from `.codesage/findings/<feature_id>.json`
- `--status <s>`: new status: `open`, `false-positive`, `wont-fix`, or `fixed`
- `--note <text>`: optional free-form note stored alongside the history entry

### `/codesage-revalidate`

Re-runs the subagent against a specific feature slice (or a single finding's owning slice) and reconciles through the same evidence gate. A missing `open` finding stays open as `needs-confirmation`; omission alone never proves a fix. Current evidence can reopen a user-marked `fixed` finding. `false-positive` and `wont-fix` remain user-owned.

```
/codesage-revalidate <project> --finding <fnd_id> | --feature <feat_id> | --all
                               [--status open|fixed|false-positive|wont-fix]
                               [--max-verify-findings N]
```

- `--feature <id>`: re-review one feature slice
- `--finding <fnd_id>`: re-review the slice that owns this finding (and check whether it's still present)

### `/codesage-report`

Deterministic Markdown render of the findings JSON. No LLM call.

```
/codesage-report <project> [--status <s>] [--severity <s>] [--category <c>] [--feature <id>]
```

- `--status <s,s>`: comma-separated statuses to include (default `open,wont-fix`; `false-positive` and `fixed` excluded unless named)
- `--severity <s>`: minimum severity to render
- `--category <c>`: filter to one category
- `--feature <id>`: render findings for a single feature

### State paths

| Path | Content |
|---|---|
| `.codesage/findings/<feature_id>.json` | Feature metadata + content fingerprint + findings + transition-only audit-trail `history[]` |
| `.codesage/findings/history/<feature_id>-<run_id>.json` | Per-run snapshot of the feature's findings, never modified after write |
| `.codesage/reviews/<run_id>.json` | Run record: filters used, features planned, completion stats by severity/category, top features by finding count, severity-high list |

Both directories are gitignored automatically. `codesage init` (run during `/codesage-onboard`) writes `.codesage/.gitignore` containing `*`, so the whole `.codesage/` tree stays out of version control.

### Example workflow

```bash
# Initial sweep over every mapped feature
/codesage-review /path/to/project

# Smaller sweep over product code only
/codesage-review /path/to/project --focus product

# Look at the result
/codesage-report /path/to/project

# Triage a false positive
/codesage-triage /path/to/project --finding fnd_b3a1c4e7 --status false-positive --note "regex is anchored, not exploitable"

# Fix a real bug, then re-check
$EDITOR src/server.ts
/codesage-revalidate /path/to/project --finding fnd_9c80fa62
```

## Indexing pipeline

`codesage index` walks the project, parses every supported file, extracts structural data and embeddings, and writes both into the same SQLite database.

```mermaid
flowchart LR
    A[Project files] --> B[Discover<br/>walk + excludes]
    B --> C[Tree-sitter parse]
    C --> D[Extract symbols<br/>and references]
    C --> E[Chunk text<br/>recursive splitter]
    D --> F[(SQLite<br/>files, symbols, refs)]
    E --> G[Embed via ONNX<br/>Jina code v2]
    G --> H[(sqlite-vec<br/>chunks_jina_768)]
```

Parsing happens in parallel via Rayon; SQLite writes are batched. Re-running `codesage index` is incremental: changes to file contents, detected language, or the parser's interpretation identity trigger structural parsing. After an extraction upgrade, run `codesage index` to refresh unchanged files automatically. Structural updates also invalidate semantic reuse so symbol-derived chunk headers are refreshed. Use `codesage status` to see stored interpretation versions and files awaiting refresh. After a complete pass, `codesage index` also compacts the database once enough rows have been rewritten that cold queries would read most of the file; see `docs/reference.md` for the trigger and `CODESAGE_INDEX_COMPACT=0`.

## Search pipeline

```mermaid
flowchart LR
    Q[Query] --> E[Embed + dense retrieval]
    E --> F[Optional BM25 fusion]
    F --> S[Symbol boost + annotation<br/>declaration adjustments]
    S --> R[Optional rerank]
    R --> P[Path/version adjustments<br/>file/directory saturation]
    P --> A[Mention anchoring]
    A --> T[Offset + limit]
    T --> C[Page cliff<br/>optional adaptive cut]
```

The ranking stages run in this order. Eligibility and tuning flags can skip a
stage; this is an overview, not a claim that every query uses every adjustment.
The implementation is in [`search_page`](crates/graph/src/search.rs).

1. **Embed and retrieve**: embed the query, then retrieve bounded dense candidates from sqlite-vec. Overfetch is 5× with a reranker, 3× without one when the query matches known symbols, otherwise 1×; language and path constraints apply to candidate selection.
2. **Lexical fusion**: the default code-literal gate can add BM25 candidates via reciprocal-rank fusion, rescaled onto the dense score span. An empty lexical result does not count as fusion. When the reranker follows, the best dense candidates keep half of the fused pool, so a full BM25 list cannot remove them before the reranker sees them. `CODESAGE_HYBRID=always` / `never` override the gate.
3. **Symbol and declaration adjustments**: add 0.1 for each known query symbol that matches a whole token in a candidate. When the query is one name, admit up to five of its indexed definitions that retrieval left out; a plain word such as `delay` counts as a name while the index defines it in at most five places. `CODESAGE_DEFINITION_BOOST=0` disables this and the declaration boost below. Then annotate overlapping indexed symbols and apply the opt-in qualified-name boost.
4. **Cross-encoder rerank**: when configured, scale the existing and the cross-encoder scores to 0-1 within the candidate set and blend them, with weight 0.7 on the cross-encoder. An order-preserving floor keeps the weakest candidate above zero. Nonempty BM25 fusion normally skips this stage; `CODESAGE_FUSED_RERANK=1` enables it. Ordinary reranker errors retain the prior ranking; a stopped request remains an error.
5. **Post-rerank adjustments**: apply declaration boosting (by declaration keyword and, when the query is one name, by the definition's place in the index, which covers C functions), path penalties, version demotion, optional stem-match boosting, then file and directory saturation. These run after blending so that neither the reranker nor the score scaling dilutes them.
6. **Query-mention anchoring**: explicit paths, dotted modules, or `Type::method` mentions can lift matching candidates after saturation, on the first page only. The scan is limited to the first `limit × overfetch` candidates; an ambiguous path suffix is rejected only when it matches several files in that window. It does not fetch missing files or establish uniqueness across the whole index. In original-rank order, selected candidates receive a score floor of `top × 0.95^(slot + 1)` (`slot` starts at zero; `top` is the window maximum); existing higher scores are unchanged. Shared caps allow at most five anchored rows, four files, and three chunks per file. Disable with `CODESAGE_MENTION_ANCHOR=0`.
7. **Pagination**: apply `offset` and `limit` to the ranked candidates.
8. **Relevance-cliff disclosure**: compute `confidence`, `margin_pct`, and `cliff_at` on that page. Opt-in `adaptive_limit` cuts at the largest adjacent relative score drop when it rounds to at least 20%; otherwise the page stays intact. This is score separation, not answer correctness. Because cutting happens after pagination, advancing `offset` by the requested `limit` can skip the cut rows; leave `adaptive_limit` off when paging through all results.

The reranker is optional. Without it, the other stages still run when eligible,
with the smaller retrieval overfetch described above. For per-result score
transitions and skipped-stage explanations, use `search --explain` (MCP
`explain: true`); see [the diagnosis guide](bench/search-explain.md).

If an attempted BM25 lookup fails, search returns the available dense results with `lexical_fallback_reason`, including on empty pages. MCP marks the result partial and recommends `codesage index --full`; human CLI output prints a warning to stderr. A successful lexical lookup with no matches does not report a failure.

Search responses retain the `confidence` field for compatibility. It describes score separation only: `high` means the largest adjacent relative score drop rounds to at least 20%, not that an answer is correct or exists. Ranking penalties and saturation can create that separation. Read `margin_pct` and `cliff_at` as properties of the returned page; `adaptive_limit` uses the same page-local drop. The name remains unchanged because consumer misinterpretation has not been measured and renaming it would break existing clients.

`CODESAGE_QUALIFIED_GROUPS=1` opts into experimental BM25 conjunctions for qualified names. Default-on adoption failed the existing benchmark gate: the 130-query validation retained 129 top-10 hits in both arms, with six rank improvements and two regressions. Default search therefore keeps its previous behavior. See the [experiment and adoption decision](bench/qualified-name/README.md).

`CODESAGE_PHP_DECLARATION_DEMOTE=1` and `CODESAGE_PLATFORM_DEMOTE=1` enable separate path-ranking experiments. Both remain off by default: the 32-query evaluation found 31 targets in both arms with no first-hit improvement, and platform demotion changed no pages. See the [scope, controls, and evidence limits](bench/php-declaration/README.md).

## Configuration

`codesage init` generates `.codesage/config.toml`:

```toml
[project]
name = "my-project"

[embedding]
model = "IA0x00/codesage-embed-jina-v2-6l"
device = "gpu"                                        # "cpu", "gpu", or "coreml" (macOS)
reranker = "IA0x00/codesage-reranker-modernbert-l22-header" # optional, remove to disable; needs device = "gpu"
# reranker = "IA0x00/codesage-reranker-minilm-l6-header"   # for "cpu" and "coreml"
# batch_size = 64                                    # optional; defaults to 64, or 10 on Apple

[index]
exclude_patterns = []
```

To use another embedding model for every new project, write its name into `~/.config/codesage/init-model` (or `$XDG_CONFIG_HOME/codesage/init-model`), for example `IA0x00/codesage-embed-jina-v2-12l`. That model takes about 1.7 times as long to embed a project as the 6-layer default. The two find equally much on public test projects and php-src, but on one PHP application with over 40,000 chunks the 12-layer model found clearly more, so compare both on a large application. Existing projects keep their model.

To change the embedding model of an indexed project, run `codesage index --switch-model MODEL`, for example with `IA0x00/codesage-embed-jina-v2-6l`, the default since 0.64. It embeds the project with the new model and then updates `[embedding] model`; searches use the current model until that is done. `codesage cleanup` drops the old model's vectors afterwards. Changing `reranker` needs no indexing.

Models download from Hugging Face the first time you use them, through the
system's `curl` (7.68 or newer). Proxies work as curl reads them
(`HTTPS_PROXY`, `ALL_PROXY`, `NO_PROXY`, and lowercase `http_proxy`), as do
the system's CA certificates and `CURL_CA_BUNDLE`; `~/.curlrc` is ignored.
`HF_ENDPOINT` selects a mirror, and `HF_TOKEN` or the `token` file in
`HF_HOME` gives access to private repositories. Without a usable `curl`, the
error prints an `hf download` command that fills the cache. A cached model needs
no `curl`.
`CODESAGE_HF_DOWNLOAD_TIMEOUT_SECS` sets how long CodeSage waits for each
model artifact fetch or repository file-listing operation. Set it to a positive
whole number of seconds. The default is 120 seconds per operation; an unset or
blank value uses that default, and invalid text or zero logs a warning and falls
back to it. Set it in the environment of the process that loads the model
(before starting the daemon, if you use one). This bounds the caller's wait,
not the whole indexing run or request: separate request deadlines can end the
wait sooner, and a background download can continue after the caller times out.

Built-in exclusions already cover vendored dependencies, build outputs, and caches. Your `exclude_patterns` add to those defaults. Tests are indexed structurally and semantically, then demoted during search. If you explicitly exclude tests, graph-based test recommendations and test-gap evidence lose those files.

## CPU setup (Linux)

Linux CPU inference needs the ONNX Runtime shared library even when you build without CUDA. Use Python with `venv` support (on Debian/Ubuntu, install the matching `python3-venv` package). Install the tested runtime in a virtual environment and keep it active when running CodeSage:

```bash
python3 -m venv ~/.local/share/codesage-cpu
source ~/.local/share/codesage-cpu/bin/activate
python -m pip install 'onnxruntime==1.24.4'
cargo build --release -p codesage
export PATH="$PWD/target/release:$PATH"
```

Set `device = "cpu"` in `.codesage/config.toml`, then run `codesage index`. The loader discovers the library through Python's site-packages. If you keep the runtime elsewhere, set `ORT_DYLIB_PATH` to the full path of its `libonnxruntime.so` file. Structural-only indexing (`codesage index --no-semantic`) does not load an inference model.

## CUDA setup

ONNX Runtime loads dynamically. CUDA libraries come from pip-installed `nvidia-*` packages matching the CUDA major of the installed `onnxruntime-gpu` (`nvidia-*-cu12` for 1.24); the binary preloads the CUDA libraries that ONNX Runtime's CUDA provider links against. At first use, the binary discovers them via `CODESAGE_NVIDIA_LIBS`, Python `site-packages`, or standard system paths. `ORT_DYLIB_PATH` can override the ONNX Runtime library location.

Build with GPU support: `cargo build --release -p codesage --features cuda`. Set `device = "gpu"` in config. `codesage doctor` reports how many nvidia lib dirs were discovered.

If CUDA is requested but fails to register, the process errors out instead of falling back to CPU.

CUDA sessions accumulate FP16 GEMMs in FP16 (`ORT_CUDA_GEMM_OPTIONS=1`, set at startup unless already set), which runs at full tensor-core rate on GeForce cards. Set `ORT_CUDA_GEMM_OPTIONS=0` to keep FP32 accumulation. The value is part of the GPU index fingerprint: after changing it, semantic search is refused until `codesage index` re-embeds the project.

Required pip packages: `onnxruntime-gpu`, `nvidia-cudnn-cu12`, `nvidia-cublas-cu12`, `nvidia-cuda-runtime-cu12`, `nvidia-cufft-cu12`, `nvidia-curand-cu12`, `nvidia-cuda-nvrtc-cu12`.

## CoreML setup (macOS)

On Apple Silicon, set `device = "coreml"` in `.codesage/config.toml`. macOS builds statically link ONNX Runtime with the CoreML execution provider at compile time (no pip `onnxruntime` dylib, no extra Cargo feature). Linux/CUDA builds keep the `load-dynamic` path.

```bash
cargo build --release -p codesage
codesage doctor    # includes a coreml readiness check
codesage index
```

First session creation compiles CoreML submodels and can take a few minutes; subsequent inference in the same process is faster. Large models (such as `IA0x00/codesage-embed-jina-v2-6l` and `jinaai/jina-embeddings-v2-base-code`) may need smaller batches under memory pressure. Apple targets default to batch size 10; set `[embedding].batch_size`, `CODESAGE_BATCH_SIZE`, or run `codesage index --batch-size <N>` to lower it further for one index run.

For verbose progress during a long first index: `RUST_LOG=codesage=info codesage index --verbose`.

If CoreML registration fails, the process errors out instead of silently falling back to CPU.

## 🏗️ Architecture

A Rust workspace with seven crates:

```mermaid
flowchart TD
    cli[cli<br/>binary + CLI + MCP shim]
    daemon[MCP daemon<br/>shared project/model pools]
    gr[graph<br/>indexing + query pipeline]
    parser[parser<br/>tree-sitter + discovery]
    storage[storage<br/>SQLite + sqlite-vec + FTS5]
    embed[embed<br/>ONNX + reranker + chunking]
    feat[features<br/>feature slices + trust boundaries]
    protocol[protocol<br/>shared types]

    cli --> daemon
    cli --> gr
    daemon --> gr
    gr --> parser
    gr --> storage
    gr --> embed
    gr --> feat
    feat --> parser
    feat --> storage
    parser --> protocol
    storage --> protocol
    embed --> protocol
    feat --> protocol
    gr --> protocol
```

| Crate | Role |
|-------|------|
| `protocol` | Shared types (Symbol, Reference, SearchResult) |
| `parser` | File discovery, tree-sitter parsing, symbol and reference extraction |
| `storage` | SQLite with sqlite-vec KNN and FTS5 |
| `embed` | ONNX embedding inference, cross-encoder reranking, chunking |
| `features` | Feature-slice mapping and trust-boundary derivation |
| `graph` | Indexing orchestration and search pipeline |
| `cli` | Binary with CLI subcommands, stdio MCP shim, and Unix-socket MCP daemon |

Storage is a single SQLite database per project at `.codesage/index.db`: structural tables (symbols, refs, files) plus model-specific vector tables for embeddings.

## Retrieval benchmarks

`bench/` holds the harness:

- `codesage-bench-runner` reports CodeSage, matched-byte placebo, and executed rg scores and byte costs for a pinned YAML corpus with private inference per query. `compare-runs.py` requires recorded text queries, complete supported semantic fingerprints and runtime artifact evidence, consistent file metrics, and compatible source/index/model/device/artifact/settings/instrument provenance in controlled results.
- `extract-eval-cases.py` mines eval cases from Claude Code session transcripts and git commit history.

Corpora aren't bundled. Bring your own, or point the plugin at `$CODESAGE_BENCH_CORPUS_DIR`.

## ⚠️ Known limitations

The session-log measurements below are historical. `bench/analyze-codesage-quality.py` analyzes your local transcripts selected by file modification time within `--window-days` (default 7). It includes their full history, without filtering event timestamps; a resumed session can include older calls. Running it on different local logs does not reproduce the historical figures. The usage scorecard (`bench/analyze-codesage-usage.py`) uses the same selection rule.

**Language surface is narrower than competitors'.** Ten languages today (Java added after C++ in 0.4.5). Graphify ships 25, SocratiCode 18+, and code-review-graph more than CodeSage (its README no longer states an exact count). The gap matters most if your stack is Ruby, Kotlin, Swift, or Scala. Measured cost: on the semble retrieval corpus (1,251 queries × 63 repos × 19 languages), 47% of queries target a language codesage does not parse (588 of 1,251), with zero recall on those. To extend coverage, contribute tree-sitter query files under `crates/parser/src/queries/`.

**Retrieval misses on cross-file refactor queries.** The failure mode is a commit subject like *printer: drop dependency on serde_derive* that describes a rename spanning several files with no distinctive literal to match on. Single-identifier lookups (`find_symbol`, `find_references`) and focused semantic searches (`search`) are reliable.

**`impact_analysis` reports a lower bound on dependencies.** The tool walks resolved reference and import edges up to a configurable depth. Name ambiguity can add false positives, while dynamic calls, unsupported syntax, unresolved imports, and traversal limits can omit real dependencies even in a fresh index. Read `counts_floor` and boundedness disclosures before interpreting an empty result. Reducing `--depth` to 1 and adding `--source-only` narrows the report further.

**Historical MCP tool-selection rate was low.** When CodeSage MCP tools are available in a Claude Code session alongside `Grep`, the agent picks `Grep` on code-identifier queries: 1.1% CodeSage-pick rate in the historical session-log sample described as 30 days, 0/10 on a controlled active harness (measured 2026-04-24, not re-measured since). Tool descriptions and per-project CLAUDE.md guidance have since been sharpened; that change has not been measured. For a hook-level workaround, see the LSP enforcement kit in the [Complementary tools](#complementary-tools) section.

**`find_coupling` returns empty on young files.** Each empty result now carries a `note` field (`"no commits tracked"`, `"below min-count=3 threshold"`, `"path shape mismatch"`) so the agent can tell the cause. Recently added files have no co-change history to report.

## 🔗 Pairs with

- **[whetstone](https://github.com/iliaal/whetstone)**: agents, commands, and skills that tell coding agents *how* to work. CodeSage tells agents what the code is; whetstone covers how to investigate, review, and ship. They work well together.

## Complementary tools

These work at different layers and pair well with CodeSage:

- **[rtk](https://github.com/rtk-ai/rtk)**: static compression proxy for noisy CLI output (`git diff`, `pytest`, `cargo build`). CodeSage narrows *what the agent reads* for code questions; rtk compresses *how much it reads* for command output. Their token savings add up, so measure them separately when quoting.
- **[claude-code-lsp-enforcement-kit](https://github.com/nesaminua/claude-code-lsp-enforcement-kit)**: hook pack that blocks `Grep` on code-symbol patterns and steers agents toward LSP / MCP tool calls. Provider-agnostic; auto-detects CodeSage's MCP alongside cclsp and Serena. Consider it if your tool-selection-rate numbers (see `bench/analyze-codesage-quality.py`) stay low after description-level interventions.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). In short: file an issue first, add a test, update `CHANGELOG.md` under `[Unreleased]` for user-visible changes.

## License

MIT

---

[Follow @iliaa on X](https://x.com/iliaa) • [Blog](https://ilia.ws) • If this gave your AI agent a real model of your code, ⭐ star it!
