## [Unreleased]

### Changed

- MCP `search` and `codesage search` with offset 0 and limit 10 to 19 rank to 20 rows and list the further file paths in `more_files` (`Also ranked (files only): ...` in CLI output). Coverage on 160 questions rose from 134 to 146, median time from about 250 to 440 ms on a GPU. With a reranker on CPU pages still rank to `limit`, without `more_files`.
- The daemon keeps the content hash of files that did not change on disk instead of hashing every file an MCP answer names each time. Median time of a warm `search` without a reranker fell from 27.8 to 19.7 ms on a 2-core CPU without SHA instructions, with unchanged answers.
- On CPU the reranker scores candidates one at a time instead of padding them in batches of 32, with the same scores. A warm `search` that scores 100 candidates fell from 13.3 to 10.5 s on a 2-core CPU, and peak daemon memory from 2.2 GB to 370 MB.
- `codesage index`: chunking a 10 MiB file that is one long line fell from 1.94 s to 41 ms, with unchanged chunks. The time grew with the square of the file size.
- `codesage index` and the watcher keep embedding vectors in one cache per user and reuse them after a branch switch, in a new worktree or clone, and for a moved Rust or C file. Switching ripgrep back over 16 commits fell from 79.8 to 1.9 s on CPU (median of 10). `CODESAGE_EMBEDDING_CACHE_MB` sets its size (default 1024, 0 is off); `--full` does not read it.
- Older CodeSage versions reject `index`, `find-symbol`, `dependencies` and other commands on indexes written by this release with an “upgrade codesage or rebuild the index” error. `describe` still runs.
- The daemon keeps what it parsed of Rust source files between requests, up to 64 MB. On the CodeSage repository, the median of repeated `impact_analysis` for one function fell from 2.12 to 0.55 s (10 interleaved runs on a busy 20-thread machine).
- `codesage doctor`: compiles each embedded tree-sitter query once instead of twice, with unchanged results and diagnostics. Outside a project, median time fell from 485.1 to 261.2 ms (-46.2% time, 11 interleaved runs).

### Fixed

- MCP answers with a small `budget_tokens` keep to it where only notes were too much: follow-up calls, retry arguments and candidate lists are cut before hits, and `completeness` says so. A `search` with 256 tokens could answer with 1,341 bytes instead of at most 1,024. A single row or card larger than the budget is still returned whole with `cost.budget_exceeded`.
- A model or ONNX Runtime file replaced while CodeSage hashes it is no longer recorded as verified under the new file's size and time.
- Two runs that open a new embedding cache at the same moment no longer leave one of them without it (`database is locked`).
- `scripts/leak-check.sh` reads `.git/info/leak-patterns.txt` in a linked worktree too, and scans a staged text file that replaces a binary one or is marked `-diff` or `binary`; `--all` no longer aborts when a new file is staged or when run from a subdirectory; a file with many matches or a `|` in its name no longer stops the report before the remaining files.
- `recommend_tests` and `review_rehearsal` recognize inline Rust modules with indexed test-only cfg marks, including inner `#![cfg(test)]` and test-only `all(...)`, even when the module has no conventional test name. Local modules inside functions and out-of-line declarations do not become new inline targets; existing name and outer-attribute fallbacks remain.
- Rust Cargo test filters retain enclosing inline module names. Supplemental indexed-only targets follow established commands instead of displacing the first suggestion, since additional cfg flags may be required.
- `codesage dependencies`, file `impact`, `tests-for` and import cycles follow a JavaScript/TypeScript subpath import (`import { x } from '#utils/x'`) through the `imports` of the nearest `package.json`. They were left unresolved: 152 imports in Svelte and 85 in Vite. `import` and `require` follow their own conditions, as in Node, and separate `types` lead to the declaration file and the code.
- The same queries follow a JavaScript/TypeScript import of a workspace package by name (`@acme/ui`, `@acme/ui/button`) when its `package.json` leads to an indexed file, by the same rules, for npm, Yarn, Bun and pnpm workspaces. A package named like one of Node's own modules (`path`) is passed over, as in Node. They were left unresolved: 8,970 imports in Cal.com and 7,398 in Documenso.
- Feature mapping reads a `pnpm-workspace.yaml` whose `packages` list isn't indented, instead of guessing `packages/`, `apps/`, `extensions/` and `plugins/`.
- `codesage map` keeps Flask and FastAPI routes when a call passes the application object as a keyword on its own line, an unrelated multi-line decorator sits above the handler, or another argument contains `methods`; a Django view wrapped in a decorator is named after the view. Single-quoted `pyproject.toml` names and scripts are read.
- `codesage map` finds Rust binary modules and MCP servers when the project path is relative or goes through a symlinked parent directory, and reads single-quoted `Cargo.toml` package names and workspace members.
- `codesage map` keeps a Laravel group's prefix when its closure is `static` or declares a return type (`function (): void {`): `Route::prefix('v1')->group(...)` gave `users` instead of `v1/users`. In Monica, Firefly III and Solidtime 1,061 routes were affected.
- `codesage map` lists Laravel routes with an empty URI (`Route::get('', ...)`), and routes of `Route::controller(...)` groups that name their own class or use `match` or `resource`.
- Laravel routes lead to controllers imported in a group (`use App\Http\Controllers\{UserController};`) or through a namespace (`Api\UserController::class` after `use App\Http\Controllers\Api;`), 476 routes in BookStack and Snipe-IT.
- `codesage map` no longer loses JavaScript and TypeScript code after a quote inside a regex literal such as `/'/g`, or after an apostrophe in JSX text.
- Rust import resolution no longer reports an answer as capped because of time the request spent elsewhere, or ignores a `Cargo.toml` after looking through 256 directories without one.
- `codesage index` waits once for a stopped daemon instead of 15 seconds before every later batch.
- `codesage mcp` keeps waiting for a daemon that another session is starting after a crash, and two sessions can no longer both take over a dead start lock. `codesage daemon stop` no longer cuts off a reply that is still being sent.
- `codesage index` and `git-index` no longer panic on a very large `--lock-wait`.
- `codesage doctor` recognizes the plugin's MCP registration, reports a model as cached only when its files are there, and lists a non-UTF-8 hook as foreign instead of missing.
- `codesage index` records C and C++ macros with parameters (`#define Z_TYPE_P(zv) ...`), and `find-symbol`, `impact`, `trace` and `find-references` lead to them and their callers. They had no definition: 208,899 of the 363,091 calls in php-src name one. The next `codesage index` reparses existing files.
- A C or C++ function keeps its callers when a macro has the same name. In Redis, `impact` on `sdsfree` in `src/sds.c` found no callers because of a compatibility `#define`, and now lists 53 files.
- A C or C++ macro with definitions in several files, or in a `.c` or `.cpp` file, gets only the callers whose includes lead to it.
- `overview` no longer ranks C and C++ macros among the hot symbols by how often their name occurs.

## [0.68.1] - 2026-12-29

### Changed

- `codesage dependencies`, `describe` and `impact --forward` filter reverse references to import, import-binding and include kinds before joining their files, with unchanged output. On ripgrep `crates/core/flags/defs.rs`, median `dependencies` time fell from 143.09 to 94.23 ms (-34.1% time, 11 interleaved runs).

### Fixed

- Rust items with a test-only inner cfg attribute in their module, function, impl, trait or extern block, and items in a test-gated extern block, are marked as test code. The next index reparses unchanged files.
- `codesage dependencies`, file `impact`, `tests-for` and import cycles follow a JavaScript/TypeScript `.` or `..` import (`import { x } from '..'`), and `../` that reaches the project root, to the directory's `index` file. In Hono 56 of 980 import edges were missing.
- A JavaScript/TypeScript import with a trailing slash, such as `./` or `../sub/`, resolves to the directory's `index` file only, not to a file with the directory's name.
- A `tsconfig` or `jsconfig` `paths` alias for the project root, such as `"~": ["."]`, resolves to the root `index` file. It stayed unresolved.
- The file watcher no longer re-checks a large project in a loop after it loses change events. On a tree with 159,000 directories, CPU time fell from 412 to 47 seconds for the same 8 minutes of writes. Saved files are still indexed one by one while a re-check waits, at most 5 minutes after the previous one.
- The watcher's event-loss warning names the project, the cause, and the seconds until the repair.

## [0.68.0] - 2026-12-28

### Added

- Blood (`.blood`) is indexed: definitions, `test` blocks, calls, constructions and type references. A bare name binds across files to the only definition of it in the same namespace and package.

### Changed

- `find_references` reuses Python binding reads within one request. On two Python symbols with 92 and 108 references, median CPU time fell from 176 to 28 ms and from 107 to 34 ms (12 alternating pairs each).
- `codesage map` skips writes for unchanged features and avoids rechecking parent directories for every file in a walk. On a TypeScript project with 3,023 indexed files, a repeat map fell from 1,435 to 949 ms (34%, median of 15 interleaved runs under build load).
- `codesage map` and the feature pass in `codesage index` share one complete repository walk across language mappers. Median `codesage map` wall time fell from 1,415 to 1,030 ms on 7,334 PHP project files (27%) and from 1,146 to 774 ms on 3,013 TypeScript project files (32%, six alternating pairs each).

### Fixed

- `codesage from-trace` reads the line that threw and each exception of a Laravel or Monolog line-format log entry, with its line breaks kept or written as `\n`: one stack per exception, the last `[previous exception]` first. It skipped that line and joined the exceptions into one stack.
- `codesage from-trace` finds where a PHP exception was thrown when the line has a log timestamp or Apache fields, comes from printing the exception, or ends a message with line breaks. It left that frame out, and read nothing from an Apache log.
- `codesage from-trace` keeps PHP and Xdebug frames whose path has a space or a parenthesis, and frames in `eval()`'d code, reported at the `eval()` call. It skipped them.
- `codesage from-trace` maps a PHP 8.4 closure, `{closure:App\Foo::bar():12}`, to the function that declares it. It cut the name at the first parenthesis and listed functions named `bar` as candidates.
- A commit that arrives while `codesage index` runs no longer fails the pass or marks symbols of the older commit as fresh. If HEAD moves during the structural pass, the pass runs once more.
- `codesage impact --limit 0` reports truncation when it hides affected files and still prints the requested summary.
- `codesage status` reports drift as unknown if it cannot read the structural index stamp.
- Drift checks recommend reindexing after a committed `.gitignore` or `.ignore` change, which can change the set of indexed files without changing their contents.
- `find_references` keeps a qualified PHP class query within its namespace when the query changes case.
- JS/TS test marks no longer let a local `describe`, `it` or `test` hide other test names; local function/arrow callbacks in product files stay product. The next index reparses unchanged files.
- Extensionless Python scripts using `env -S` with inline comments or escaped argument separators are recognized, and escaped separators no longer hide a non-Python command after an assignment. The next `codesage index` reparses unchanged files.
- `codesage from-trace` names Go methods from gdb backtraces in full: `main.(*T).Method`, not `main.`. Type arguments read `[...]`, as in Go's own tracebacks: `main.(*List[...]).Push`.
- `codesage from-trace` keeps Go frames from gdb whose type arguments hold a channel arrow, such as `main.Box[go.shape.chan<- int].Get`. They were dropped.

## [0.67.0] - 2026-12-26

### Added

- Python scripts without a file extension, such as `bin/tool` with `#!/usr/bin/env python3`, are indexed. `codesage status`, drift checks and the watcher follow when the shebang line is added or removed.

### Fixed

- `codesage brief` and `rehearse` no longer count a skipped ref as compared. `brief` prints `branch overlap: not checked.` when it compared none.
- `codesage from-trace` reads Python `faulthandler` dumps, as printed on a crash or by pytest's `faulthandler_timeout`: innermost frame first, one stack per thread, `Current thread` ahead of the other threads. It listed them outermost first, as one stack, without function names.
- `codesage from-trace` starts a new stack at the one `logging` prints for `stack_info=True` and at each asyncio `Task.print_stack()`. It joined them to the traceback or stack before them.
- `codesage from-trace` reads gdb's `py-bt` innermost frame first. It reversed the frames.
- Private methods of JavaScript and TypeScript classes (`#save() {}`) and their calls (`this.#save()`) are indexed and found by `find-symbol`, `find-references` and `search`. In one TypeScript project 5,709 methods and 15,954 calls were missing. The next `codesage index` reparses every file once.

## [0.66.0] - 2026-12-26

### Changed

- Model downloads use the system's `curl`, 7.68 or newer, and the first download of a model needs it. Without it, the error prints the `hf download` command that fills the cache. Cached models need no `curl`.
- Model downloads trust the system's CA certificates instead of a built-in list, work through SOCKS and HTTPS proxies, and no longer refuse redirects to private network addresses. An `http://` endpoint ignores uppercase `HTTP_PROXY`, as curl does.
- A model outside the built-in list is not downloaded from a server that reports neither size nor digest for its files.

### Fixed

- `find-references` and impact analysis include awaited TypeScript calls with type arguments, such as `await svc.verify<string>("x")`. In one frontend project 243 of 231,682 calls were missing. The next `codesage index` reparses every file once.
- Rust test detection and MCP service mapping read `test` in `cfg(all(...))` as a predicate, not as text inside a string literal, and find test gates that a comment or a literal parenthesis hid.
- Git hooks index a commit or branch switch that happens while an earlier hook run is still indexing. They skipped it, and the index stayed behind until the next hook: after 9 of 60 bursts of two to five quick commits, now after none of 200. Rerun `codesage install-hooks` in each project to update its hooks.
- Two git hooks that start at the same moment no longer index at the same time on Ubuntu 25.10 and later, whose `mkdir` can report success to both.
- Git hooks started by Husky update the git history also when the index pass fails.
- Model downloads work behind an HTTP proxy on a machine that cannot resolve outside names. CodeSage resolved the host itself and asked the proxy to connect to an IP address.
- `codesage from-trace` reads Python exception groups, such as those of `asyncio.TaskGroup`: one stack per traceback, sub-exceptions before their group. It skipped their frames, and reported none when the trace held no other.

### Security

- Git hooks no longer write through a symlink that a branch checked out during a hook run puts at `.codesage` or a file in it. They checked for links only at the start.

## [0.65.8] - 2026-12-25

### Changed

- `codesage-onboard --refresh-hint` replaces only the marked CodeSage block in `.claude/CLAUDE.md` and keeps your own text. It overwrote the whole file. A file without the block keeps its text and gets the block appended.

### Fixed

- `codesage-onboard` stops when a hint block in `.claude/CLAUDE.md` or a gitignored `AGENTS.md` has no end marker. In `AGENTS.md` it deleted everything after the begin marker.
- Rust anonymous constants (`const _`) no longer appear as named symbols or targets of discard assignments; references in their types and initializers remain indexed. The next `codesage index` reparses every file once.
- `codesage from-trace` keeps gdb and sanitizer frames of C++ `const` methods, templates, lambdas, operators, and anonymous namespaces, and of source paths with spaces. It dropped them, and gave `operator()` the name `operator`.
- `codesage from-trace` names a gdb or sanitizer frame's function without template arguments or ABI tags: `Cart::add`, not `Cart::add<int>`.
- `find-references` and MCP `find_references` with a full PHP class name such as `App\Models\User` also list the uses after a plain `use` and in the class's own namespace. For 60 classes of a Laravel project they returned 9 of 683 uses besides the `use` lines, now all of them. A method's full name returned no rows; it now gives the rows of its `sym:` handle.
- `find-references` fills `to` when a PHP class is used from its own namespace without a `use` line.

## [0.65.7] - 2026-12-25

### Removed

- `CODESAGE_STEM_SCAN`. `search` takes the definitions of a name from the index instead of scanning files with a matching name.

### Fixed

- `search` for a single name returns the name's definition when its callers fill the candidate list. Of 869 names in 32 projects, 853 instead of 834 now have their definition in the first ten results.
- `search` treats a plain word such as `delay` as a name when the index defines it in at most five places.
- C and C++ functions behind an inlining macro, such as `zend_always_inline`, `pg_noinline`, or `simdjson_inline`, are indexed under their own name, also with PHP's parameter macros such as `EXECUTE_DATA_DC`. In php-src, 99 of 1,019 such functions were missing, among them `add_next_index_zval`. The next `codesage index` reparses every file once.
- PHP `const A = B;` no longer counts as a definition of `B`. In php-src, 4,768 of 65,209 symbols were such entries.
- When one name has more than five definitions, `search` puts those in `bench`, `scripts`, and C headers after the others.

## [0.65.6] - 2026-12-24

### Fixed

- `codesage mcp` keeps working for clients on MCP 2026-07-28, such as current Claude Code, after the daemon stops or the client has been idle for 4 hours. It exited, and the session had no CodeSage tools until it was restarted.
- A running `codesage mcp` continues on the new build after an upgrade replaces its binary. It exited at the next request.
- `codesage daemon stop` no longer waits 5 seconds for connected clients that have nothing running. It still waits up to 5 seconds for running requests.

## [0.65.5] - 2026-12-24

### Changed

- `review-inputs` and `rehearse` take less time on uncommitted patches, on average 2.5 seconds instead of 3.2 for 24 patches in a PHP project of 7,300 files.

### Fixed

- `review-inputs` and `rehearse` check every patch file they can parse for removed definitions. A long array or expression in a language other than Java could get its file reported as unreadable and skipped.

## [0.65.4] - 2026-12-24

### Changed

- `review-inputs`, `rehearse`, `risk-diff`, `risk-batch`, `tests-for`, and file impact take less time where many definitions share a name, with the same results. For a 16-file patch in a PHP project of 7,300 files, `review-inputs` takes 5 seconds instead of 22.

### Fixed

- `codesage index` started without the shell's `CODESAGE_DAEMON_RUNTIME_DIR`, for example by a Git hook under a systemd timer, uses the model of a daemon running in any default runtime directory. It loaded a second copy, about 1.1 GB, and failed when the GPU refused it.
- The Go blank name `_` is no longer indexed as a function, method, or type, or as a callable fingerprint. References inside blank callable bodies remain indexed after reindexing.

## [0.65.3] - 2026-12-23

### Changed

- The `codesage-retrieval` skill is 4 KB instead of 18 KB, and the project hint asks agents to load it only for patch queries and for answers that report gaps, not before every call. `/codesage-onboard --hint-only --refresh-hint` updates a project's hint.
- When one name has more than five definitions, search puts those outside tests, examples, and compatibility code first.

### Fixed

- C functions whose declaration starts with a `ZEND_ATTRIBUTE_*` macro, such as `zend_hash_find` in php-src, now appear in symbol lookup, references, and impact analysis after reindexing.
- The `find_references` note for same-named definitions names `impact_analysis` as the tool that a handle scopes to one definition; it read as if `find_references` did.

## [0.65.2] - 2026-12-23

### Changed

- Search for one name, such as `read_block` or `Reader::open`, puts its definition first in C and C++ too, where no keyword marks a function definition. A name that is a plain lowercase word, such as `init`, still searches as text. On 210 names from eight projects, the defining file comes first for 89.5% instead of 81.9%.

### Fixed

- Go package variables declared in a parenthesized `var (...)` block now appear in symbol lookup, references, and impact analysis after reindexing. The blank name `_` is no longer indexed as a Go constant or variable.
- `codesage from-trace` keeps Node frames from ES modules (`file://` URLs), from absolute paths with spaces or parentheses such as `app/(shop)/page.js`, and of functions printed with a space, such as `get total`.
- `codesage from-trace` keeps Go frames of generic code, range-over-func bodies, packages with a dot in their last path element, and paths with spaces, and reads the `fp=`, `sp=`, and `pc=` values that `GOTRACEBACK=system` adds. Assembly (`.s`) frames are still skipped.
- `codesage from-trace` keeps Java frames that Logback or Log4j ends with the jar, such as `(Shop.java:4) ~[shop.jar:1.0]`.
- `codesage from-trace` reports one stack per panicking thread for Rust 1.91 and later, which print a thread id after the thread name.

## [0.65.1] - 2026-12-23

### Fixed

- Search with a code reranker no longer loses every passage found only by meaning when the word search fills the candidate list. On 752 questions over 16 public projects, recall@10 rises from 0.884 to 0.899.

## [0.65.0] - 2026-12-23

### Added

- `codesage init` configures the embedding model named in `~/.config/codesage/init-model`, if that file exists.

### Changed

- MCP semantic searches of large projects are faster, with the same results: median 251 instead of 374 ms on php-src (41,197 chunks). The daemon keeps the vectors of recently searched projects in memory; `CODESAGE_VECTOR_CACHE_MB` limits them over all projects (default 400, 0 turns it off).

## [0.64.0] - 2026-12-23

### Added

- `codesage index --switch-model MODEL` embeds a project with another model and changes `[embedding] model` once that is complete. Searches use the current model until then; editing the setting by hand makes them fail until the next `codesage index` finishes.

### Changed

- `codesage init` configures `IA0x00/codesage-embed-jina-v2-6l`, a 6-layer embedder. Existing projects keep their model until you switch it.
- Projects embed about 1.7 times as fast with it as with the 12-layer model (nushell: 32.5 instead of 55.2 s on an NVIDIA L4), and its CUDA graph is 207 instead of 321 MB. On 752 queries over 16 public repositories, recall@10 stayed at 0.887 and MRR went from 0.769 to 0.762, within measurement error.

## [0.63.0] - 2026-12-23

### Changed

- `codesage init` configures `IA0x00/codesage-reranker-modernbert-l22-header`, a 22-layer reranker for `device = "gpu"`, in builds with the `cuda` feature. Existing projects keep their reranker; setting `[embedding] reranker` to the new one needs no reindexing.
- With the new reranker, the right file came first for 68.6% instead of 64.9% of 752 queries over 16 public repositories. Recall@10 rose from 0.869 to 0.887 and MRR from 0.734 to 0.769. The median search on the CodeSage repository took 295 instead of 213 ms on an RTX 4080 Laptop GPU.

### Fixed

- Concurrent `codesage` commands on one project no longer fail now and then with `failed to open index database: No such file or directory` when another process closes the index and SQLite deletes its `-wal` and `-shm` files.
- Rust receiver-method links recognize derive paths containing whitespace, comments, or raw identifiers. The next `codesage index` reparses existing files.
- `codesage index` no longer fails with `index incomplete` on every run once a project outgrows a file limit of the feature map. It warns, keeps the stored features, and removes those of deleted files.
- The feature map covers up to 10,000 PHP files per Laravel class directory, such as `app/Services` or `app/Http/Controllers`. The limit was 1,000 or 500.

## [0.62.0] - 2026-12-22

### Changed

- `search` ranks better when a reranker is configured. On 752 queries over 16 public repositories, the right file came first for 64.5% instead of 62.1%, and MRR rose from 0.712 to 0.730 with recall@10 unchanged (0.870 and 0.869). Displayed scores, `confidence`, `margin_pct`, and `cliff_at` shift, and `CODESAGE_ADAPTIVE_RERANK` no longer has any effect. No reindexing is needed.
- `impact` and `tests-for` run faster on Python projects. On Django, `impact --depth 2` fell from 29,870 to 1,466 ms for `functional.py` and from 10,805 to 1,491 ms for `http/request.py`, with identical results. `tests-for functional.py` fell from 28,594 to 1,410 ms and lists 84 instead of 75 test files, because the search gets further before it stops. All times are medians of five runs.
- `codesage brief` and `rehearse` look for parallel work on the 200 newest branches instead of 50. In `brief`, this check used to stop after 100 ms, too short for repositories with hundreds of branches, and then printed nothing. It now has 2 seconds and says when it could not check everything.
- When an MCP tool cannot find a target because edited files could not be read in time, the error says so and suggests repeating the call or running `codesage index`. A repeated call continues where the last one stopped. With 20 edited files, it finished by the third call; 0.61.0 did not in 12 calls.

### Fixed

- Searching and indexing work in containers whose overlay filesystem made CodeSage reject its own ONNX Runtime as already resident.

## [0.61.0] - 2026-12-22

### Added

- `find-references`, `impact`, and MCP `find_references` report Rust and Go constants, statics, variables, and functions used without a call as `value_use` references. Older versions cannot read those rows until you reindex with the older binary.

### Changed

- Indexes of Rust and Go projects grow with the added references: without embeddings, from 32 to 51 MB on prometheus and from 24 to 31 MB on tgrep.

### Fixed

- After reindexing, `find-references` and `impact` include Rust and Go types, constants, functions used as values, and method calls on receivers with a declared type. Against compiler-based indexes, `impact` finds 913 instead of 158 of the 934 files that use 300 sampled caddy definitions, and 1,500 instead of 625 of 1,686 for ripgrep. Ten repositories gained 462,262 references.
- Rust method calls no longer link to a project method when the receiver's type is known and has no such method, such as `x.is_none()` on an `Option`. On ripgrep, `impact` lists 40 instead of 78 wrong files.
- A bare Go name links only to a definition in its own package.
- Indexing a Rust file with thousands of nested `use` groups no longer overflows the stack and ends the daemon.
- After reindexing, `find-references`, `impact`, and `trace` follow Python method calls on parameters and variables with a declared or constructed class (`def f(x: Box)`, `x = Box()`), and calls to methods inherited from indexed base classes.
- After reindexing, `find-references` and `impact` include Python classes named in annotations, `except` clauses, and arguments such as `isinstance(x, core.Box)`.

## [0.60.0] - 2026-12-19

### Added

- After reindexing, `find-references` and MCP `find_references` report same-file static C callbacks in initializers, assignments, and arguments as `function_value` references. Older versions cannot read those rows until you reindex with the older binary.

### Changed

- `codesage map` and `codesage index` run faster on Rust binaries and Laravel routes with unchanged results. After a one-file edit, `codesage index --no-semantic` on CodeSage fell from 3,248 to 2,082 ms (36%, seven interleaved runs under build load). `codesage map` fell from 697 to 475 ms on pixelfed (32%) and 787 to 587 ms on monica (25%, 21 runs each). All times are medians.
- Four concurrent MCP `review_rehearsal` calls across php-src worktrees took 31% less time, down from 9.39 to 6.46 s, with identical reports (medians of eight alternating runs under load).

### Fixed

- After reindexing, `find-references` and `impact` include PHP class uses through renamed imports such as `use App\Factory as Maker`.

## [0.59.0] - 2026-12-17

### Added

- CodeSage supports `IA0x00/codesage-embed-jina-v2-12l`, a distilled 12-layer JinaBERT code embedder with fp32 and fused fp16 CUDA ONNX graphs. Paired with `IA0x00/codesage-reranker-minilm-l6-header` on a sealed holdout of 160 queries across 8 languages, it improved recall@10 by 0.0229 and MRR by 0.0127 and reduced the miss rate by 0.0312.

### Changed

- `codesage init` now sets `[embedding].model` to `IA0x00/codesage-embed-jina-v2-12l`. Existing projects can keep using `jinaai/jina-embeddings-v2-base-code`.
- `codesage map` and the feature pass of `codesage index` run faster with unchanged results. Mapping Hugo (966 Go files) fell from 1,239 to 421 ms (66%, median of 41 runs). On php-src (2,514 files), `codesage map` fell from 3,948 to 3,494 ms (11.5%, median of 40 runs). Both benchmarks ran on Linux x86-64 with an Intel Xeon at 2.30 GHz.
- For Rust projects with `use … as` aliases, `overview` took less time on serde (697 to 596 ms median, 14.4%) and clap (1,240 to 1,080 ms, 12.9%). Peak RSS rose by at most 2.6 MB. Each importing file is read once per request while it fits the remaining 16 MiB budget. Results are unchanged unless a Rust file changes during the request.
- `overview` took 855 instead of 1,305 ms on caddy (34.5% less time) and 303 instead of 410 ms on express (26.2% less time), medians of 11 runs on Linux x86-64. Peak RSS rose by at most 8.7 MB. `overview` and `session-start` read each caller file’s symbols once per risk ranking while its rows fit the remaining 32 MiB budget. Results are unchanged unless the index changes during the request.
- Model downloads now use AWS-LC for TLS.

## [0.58.0] - 2026-12-13

### Added

- Pin `IA0x00/codesage-reranker-minilm-l6-header` (fp32 plus fused fp16 CUDA graph) on the allowlist; configuring it enables document headers and fused-query reranking by default (`+0.0320` MRR, `+0.0115` recall@10 on an 8-language 160-query holdout; `8.50 ms` vs `9.29 ms` GPU latency).
- Add `CODESAGE_RERANK_HEADERS=0|1` to override cross-encoder document header prepending (default on for `IA0x00/codesage-reranker-minilm-l6-header`, off for other rerankers).

### Changed

- `codesage init` and out-of-project `codesage doctor` default `[embedding].reranker` to `IA0x00/codesage-reranker-minilm-l6-header`; existing projects using `cross-encoder/ms-marco-MiniLM-L6-v2` keep their current behavior.
- Call resolution through relative JavaScript/TypeScript imports finds each import path's extension once instead of once per candidate file: on outline (2,498 files), `impact app/stores/DocumentsStore.ts` went from 179 ms to 150 ms median (-16.4% time) and `risk server/models/Document.ts` from 385 ms to 341 ms (-11.4%). Output is unchanged.
- `session-start`, `overview`, `risk-batch`, and `review-inputs` walk a reference list shared by same-named definitions once per impact depth instead of once per definition: on express, `session-start --json` went from 2,095 ms to 394 ms median (-81.2% time). Output is unchanged.
- `codesage index` checks each file's text as UTF-8 once during symbol extraction instead of once per symbol: extracting symbols from php-src's 2.3 MB `Zend/zend_vm_execute.h` (1,117 symbols) took 142 ms instead of 270 ms (-47% time, median of 11 runs, Linux x86-64, Intel Xeon @ 2.30GHz). Output is unchanged.
- Model downloads through an HTTP proxy percent-decode the user name and password from `HTTPS_PROXY`/`HTTP_PROXY`; write a literal `%` in proxy credentials as `%25`.
- `codesage index` is faster and uses less disk on Python projects. On Django (2,980 files), compact import sites cut median structural indexing from 18.2 s to 16.2 s (-11.2%) and disk use from 1.54 GB to 1.15 GB. Separately, per-file deduplication cut indexing from 19.5 s to 10.9 s (-43.9%) and disk use from 1.15 GB to 213 MB. Query output is unchanged. The next index reparses every file.
- Older CodeSage versions reject `index`, `find-symbol`, and `dependencies` on indexes written by this release with an “upgrade codesage or rebuild the index” error. Read-only commands such as `describe` still run and omit Python import edges.
- PHP parsing uses tree-sitter-php 0.25.2, which parses `match` expressions as cast and `clone` operands, such as `(int) match ($x) {...}`; the next `codesage index` reparses every file.
- Python reverse-dependency queries answer each import-site load once per request instead of once per reference: on Django (2,980 files), `overview --json` went from 36.1 s to 18.8 s median (-47.8% time) and `session-start --json` from 38.3 s to 21.7 s (-43.4%). Output is unchanged.
- Structural indexing commits every 200 files instead of 50: `codesage index --full --no-semantic` on outline (2,498 files) went from 2,129 ms to 1,826 ms median (-14.2% time); on Django (2,980 files) from 16,740 ms to 14,806 ms (-11.6% time) with peak RSS from 960 MB to 1,131 MB (+17.8%). Small projects slow down: hono (454 files) from 697 ms to 736 ms (+5.6% time). Indexed rows are unchanged.
- `codesage index` no longer rescans a long line from its start for each symbol and reference column: `codesage index --full --no-semantic` of Prettier's 895 KB `plugins/typescript.js` (one 529 KB minified line) took 572 ms instead of 1,106 ms (-48% time, median of 7 runs, Linux x86-64, Intel Xeon @ 2.30GHz). Output is unchanged.
- The Rust feature mapper seeds a `crates/*` package once when `members` also names it: on codesage's own repo (416 files), `codesage map` took 604 ms instead of 1,070 ms (-43.6%, median of 15 runs) and a fresh `codesage index --no-semantic` 4,200 ms instead of 4,652 ms (-9.7%, median of 7), Linux x86-64 (Intel Xeon @ 2.10GHz). Mapped features are unchanged.

### Fixed

- `codesage describe` and the MCP `describe` tool no longer report an import cycle on a symbol card just because its file has a one-way import. Real multi-file cycles still appear.
- `codesage features-list --tag` and the MCP `features` tag filter match literal substrings within individual tags instead of matching JSON escapes and separators.
- `codesage tests-for` and MCP `recommend_tests` find `.test` and `.spec` siblings ending in `.mjs`, `.cjs`, or `.jsx` for JavaScript and TypeScript sources. The next index reparses files to mark the new test suffixes.
- `codesage rehearse` and MCP `review_rehearsal` now report broken JavaScript/TypeScript named imports when a removed export shares a name with a private definition behind a glob re-export.

- `codesage watch` starts when a directory below a top-level project directory is unreadable instead of exiting with `Permission denied`, no longer re-registers watches in a loop when such a directory appears while it runs, and watches the directory after a permission change makes it readable.
- `codesage watch` honors the shared Git `info/exclude` rules in linked worktrees, matching initial discovery.
- C reference queries attribute calls to PHP methods declared through a same-file, unconditional uppercase two-argument `PHP_METHOD` or `ZEND_METHOD` wrapper, including wrappers that prepend a fixed class-name token as PHP Excel does. The wrapper must precede its uses without an intervening include or redefinition. The next index reparses every file.
- Rust turbofish calls such as `parse::<T>()` appear in reference and impact results after reindexing.
- `trace`, `impact`, and resolved `find-references` handles bind C/C++ header statics across files only through indexed direct or transitive quoted includes relative to the including file. Reindex to record header linkage.

### Security

- Update `serde_json` to 1.0.157 for RUSTSEC-2026-0649, RUSTSEC-2026-0650, and RUSTSEC-2026-0659.

## [0.57.1] - 2026-11-30

### Fixed

- `codesage index` no longer fails on Laravel apps with more than 500 files in `database/migrations`, `database/seeders`, or a `tests/` suite.
- `codesage status` and model loading no longer abort inside sandboxes that block signal-handler writes, such as Codex's `workspace-write` sandbox.

## [0.57.0] - 2026-11-29

### Changed

- CLI `search` and `export` open the index read-only: they no longer take write locks, apply migrations, repair full-text tables, or change `.codesage` permissions. `codesage doctor` checks the index the same way.
- Model downloads run under hard deadlines. An HTTP proxy from `HTTPS_PROXY` receives `CONNECT` for the resolved IP address, SOCKS and `https://` proxies are refused, and `HF_TOKEN` is read before the cached token file.
- Files whose paths a handle cannot represent (control characters, `\` in names, non-UTF-8 names) are no longer indexed and are counted in `coverage` `unsupported_paths`. Definitions that share a name and start on the same line carry no handle.
- The daemon verifies the loaded ONNX Runtime library and needs `codesage daemon stop` after a verification failure; dynamic-loading builds outside Linux and macOS refuse to load models.
- Feature-mapping walk errors, unreadable files, and mapper file-cap overflows now fail `codesage index` and keep existing features.

### Fixed

- CLI `search` and `export` reuse the daemon's reranker instead of loading a second model.
- `codesage index --batch-size` and `CODESAGE_BATCH_SIZE` apply when indexing runs through the daemon.
- Foreground `codesage watch` keeps its embedding model loaded between saves.
- `codesage doctor` reports database, disk, semantic-freshness, and MCP check errors instead of passing.
- Feature mapping honors directory-shaped `[index].exclude_patterns` and `.gitignore`/`.ignore` rules in every mapper, and no longer deletes valid features after a truncated walk. Oversized and non-UTF-8 sources are skipped.
- C++ includes under `boost/asio/`, `asio/`, and `pqxx/` produce trust boundaries; the next `codesage index` reparses every file once.
- A stalled Hugging Face download times out and frees the daemon's model-loading slot instead of blocking it.
- Unpinned models (`CODESAGE_ALLOW_ANY_MODEL=1`) load every artifact from one cached commit and reject malformed cached refs.
- Malformed or non-finite model outputs return an error instead of padding reranker scores, panicking, or storing `NaN` embeddings.
- Bare-identifier `search` reports a corrupt or missing full-text index in `lexical_fallback_reason` (MCP `partial`) instead of dropping lexical results silently.
- `search` with empty `paths` or `languages` returns nothing on every retrieval path, and path patterns filter BM25 and stem results like dense results.
- `session` risk candidates fall back to trust-boundary ranking on repositories over 400 files without Git history instead of coming back empty.
- `project_overview` keeps counting lines after unreadable files instead of exhausting its read budget.
- `rehearse` and MCP `review_rehearsal` say when the removed-definition check could not read Git `HEAD` instead of passing.
- Plugin review commands keep rename matching when a repository contains submodules or symlinks out of the project.
- `/codesage-eval` reports `recall@10` correctly and verifies reranker artifacts; `/codesage-eval` and `/codesage-bench` fail when the runner prints no valid `METRICS` line.
- `/codesage-onboard` accepts `--device coreml` and fails when `claude mcp add`, `codesage git-index`, or full-mode `codesage doctor` fails.

## [0.56.0] - 2026-11-28

### Added

- `dependencies`, `trace`, and `impact` resolve imports and package-qualified calls within the same Go module.

### Changed

- MCP `find_references` lists production references before test references when its response budget omits rows.

### Fixed

- C indexing recognizes `PHP_METHOD`, `ZEND_METHOD`, and `ZEND_FRAMELESS_FUNCTION` definitions and attributes body calls to them. Reindex to pick up the new definitions.
- File discovery and the watcher honor Git ignore rules after malformed UTF-8 lines and preserve escaped trailing spaces.
- Rust calls through explicit standard-library or external type imports no longer appear as callers of unrelated local methods.
- `CODESAGE_ALLOW_CPU_FALLBACK=1` always reloads the verified portable `onnx/model.onnx` graph on CPU (including when a derived fp16 graph commits on CPU) and fingerprints the graph the session runs rather than the configured CUDA graph.
- MCP daemon idle arena shrinkage measures the 30-second idle window from inference completion rather than slot lookup, includes single-row 1,024-token batches at the threshold, and disables retries for the session after three consecutive failures with one warning.
- MCP daemon idle model eviction measures inactivity from inference completion rather than slot lookup, avoiding eviction immediately after a long indexing pass.

### Security

- Updated `cookie` to 0.18.3 and `url` to 2.5.9 in the lockfile, clearing RUSTSEC-2026-0594 and RUSTSEC-2026-0592 from `cargo audit`.

## [0.55.0] - 2026-11-22

### Changed

- `jinaai/jina-embeddings-v2-base-code` and `sentence-transformers/all-MiniLM-L6-v2` load updated pinned derived graphs (`IA0x00/jina-embeddings-v2-base-code-codesage`, `IA0x00/all-MiniLM-L6-v2-codesage`): on an RTX 4080 (325 Rust files, 7,663 chunks), full indexing dropped from 30.36 s / 5,317 MiB VRAM to 19.56 s / 1,215 MiB on Jina and 24.43 s / 7,629 MiB to 7.21 s / 885 MiB on MiniLM.
- `sentence-transformers/all-MiniLM-L6-v2` now emits mean-pooled vectors directly from its pinned derived graphs (configuring `pooling = "cls"` for it is an error); the next `codesage index` re-embeds existing Jina and MiniLM indexes.
- The MCP daemon releases unused CUDA embedding workspace memory back to the GPU after 30 seconds of idle time without unloading the resident model.
- `CODESAGE_ALLOW_CPU_FALLBACK=1` loads the verified portable `onnx/model.onnx` graph on CPU when a CUDA-only fused graph fails to initialize without CUDA libraries.

### Fixed

- The MCP daemon shares one resident embedding session across projects using the same allowlisted pinned model, pooling strategy, and execution provider (`gpu`/`cuda` normalized, independent of `[embedding].batch_size`), instead of loading a duplicate model per repository, while keeping per-project unpinned bypasses isolated.

## [0.54.0] - 2026-11-21

### Changed

- `codesage index` passes that parse more than 50 files take less time: a full structural pass over a 723-file project went from 4.80 s to 3.74 s median (-22% time) on 8 cores and from 6.07 s to 5.38 s (-11% time) on 2. Indexed rows are unchanged.
- Schema migration `0035_php_names` adds a table of each PHP file's namespaces and `use` clauses; the first command that opens the index for writing creates it, and the next `codesage index` fills it.
- Schema migration `0036_refs_macro_mask` adds a nullable `refs.macro_mask` column and index; `codesage index` fills it when it reparses Rust files.

### Fixed

- `impact` and `find_references` bind a bare PHP class name only to the class a class `use` with that alias, or the caller's namespace, names, not to a same-named class elsewhere because it is the only one indexed; a renamed `use X\Foo as F;` and `use function` no longer bind a bare `Foo`.
- A single-segment PHP `use Name;` is recorded as an import of the global `\Name`, resolved by `dependencies` to an indexed global class (builtins such as `\Closure` and `\Exception` now appear under unresolved imports) and matched by trust-boundary rules.
- Python imports under `if TYPE_CHECKING:` or `if typing.TYPE_CHECKING:` are marked `lazy` and no longer form import cycles in `risk`, `risk-diff`, `rehearse`, and `session-end` or reach tests in `tests-for`, MCP `recommend_tests`, and the `risk` test gap; `dependencies` and `impact` still list them.
- Rust calls inside the arguments of std expression macros (`assert_eq!`, `format!`, `println!`, `vec!`, the `matches!` scrutinee, and the rest of the `format`/`write`/`print`/`assert`/`panic` family) produce reference rows that bind in `find-references`, `impact`, and `tests-for`, and no longer leave external-crate calls in the same block unresolved; reindex to pick them up.
- C/C++ macro invocations (trailing lock annotations, attribute macros, semicolonless `Z_PARAM_*` and file-scope runs, brace-initialized registrations) no longer index as phantom functions that drop or swallow the real definition, and C heads such as `ZEND_API ZEND_INI_MH(OnUpdate) {` are named by their argument.

## [0.53.0] - 2026-11-14

### Added

- `codesage rehearse`, `codesage review-inputs`, and MCP `review_rehearsal` raise a `removed-symbol-callers` objection when a patch removes, renames, or moves a definition that indexed files outside the patch still reference, naming each definition and its callers; it is high severity, or medium when every caller matches by name alone.
- JavaScript/TypeScript imports through `tsconfig`/`jsconfig` `paths` and `baseUrl` aliases (`@/routes`), including `extends` chains, `${configDir}`, and solution-style `references`, resolve to indexed files in `dependencies`, `impact`, `find_references`, `trace`, and import cycles (schema migration `0033_js_aliases`).

### Changed

- Schema migration `0034_php_nocase_lookups` adds case-insensitive indexes for PHP name lookups; the first command that opens the index for writing, such as `codesage index`, builds them once.

### Fixed

- Calls and type uses through renamed JavaScript/TypeScript imports (`import { x as y }`, `const { x: y } = require(..)`) bind to the imported item in `trace`, `impact`, and `find_references`.
- Rust calls and macros through renamed or in-crate imports (`use crate::f as g`, `self::`/`super::`, grouped lists, `pub use … as`, binary crate roots) and dependency `#[macro_export]` macros (`dep::name!()`) bind in `trace`, `impact`, and `find-references`.
- A renamed Rust function import no longer hides a same-named macro, and `find-references` reports `to_resolution.capped` when it stops screening alias callers early.
- `find-references`, `impact`, `tests-for`, and MCP `recommend_tests` include PHP class references written with a namespace (`new \A\B()`, `A\B::m()`, `\A\B::class`, `extends`/`implements` on classes, interfaces, enums, and anonymous classes, trait `use`, and type hints), bound case-insensitively to the class PHP resolves.
- PHP trust-boundary rules match fully qualified global names such as `\PDO`.

## [0.52.0] - 2026-11-12

### Added

- `codesage review-inputs [FILE...] [--json]` returns the `risk-diff`, `rehearse`, and `risk-batch` reports for one file set from a single scoring pass; `--json` carries each report's text and JSON forms.

### Changed

- `codesage risk-diff`, `risk-batch`, `rehearse`, and MCP `assess_risk` are faster on Python projects: a 690-file Python index went from 15-34 seconds per command to under 1 second. Schema migration `0032_refs_import_edges` adds an index that the first command opening the index for writing after upgrading, such as `codesage index`, builds once. Results are unchanged.
- `codesage index` compacts the index after a complete pass when no compaction is recorded or the reference rows written since the last one reach 35% of the index, and prints a `Compacted:` line. It needs free space for two copies of the index and is skipped with a note otherwise; `CODESAGE_INDEX_COMPACT=0` disables it.

### Fixed

- `risk-diff`, `risk-batch`, `find-symbol`, and other commands that open a current index no longer wait 5 seconds and fail with `database is locked` while another process holds a write transaction, such as a hook-driven `codesage index`.

## [0.51.0] - 2026-11-12

### Changed

- `codesage risk-diff`, `risk-batch`, and `rehearse` run 40-60x faster on large indexes, and `risk-batch --json` and `rehearse` return complete results that repeat across runs: work budgets (20,000 reference rows per file and 200,000 per request for `top_symbols`; step and ref caps for rehearsal) replace the 750 ms, 3 s, 1.5 s, and 250 ms cutoffs.

## [0.50.0] - 2026-11-10

### Added

- `codesage doctor` `git_history` check and `project_overview` `freshness.history_rebuild` report a saved `git-index` rebuild: target, commits saved and total, next slice size, cause, and whether its runs progress, stall, or keep discarding.

### Changed

- MCP transport dependency rmcp requires 3.9.0 or newer, clearing RUSTSEC-2026-0462 from dependency audits.
- `git-index` history walks ignore inherited `GIT_*_PATHSPECS`, `GIT_CONFIG`, and `GIT_TRACE*` variables.
- Git hooks record `.codesage/hook-state` after every successful `index` pass and track `git-index` separately in `.codesage/hook-git-state`; a failed `git-index` no longer forces a full `index` on every checkout. Rerun `codesage install-hooks` to update existing hooks.

### Fixed

- `git-index` no longer fails forever when a full rebuild or an incremental range exceeds `CODESAGE_GIT_HISTORY_TIMEOUT_MS`: it saves progress per run (schema migration `0031_git_history_build_v2`), keeps it across branch switches and environment changes, and keeps the previous history until the rebuild completes. A rebuild forced by an off-branch stored head names that cause and the recovery.
- Deleting a file's chunks no longer removes another file's vectors in an index whose chunk table an older binary dropped and repopulated.
- `codesage edit-check`, `codesage rehearse`, the brief hook, MCP `edit_check` and `review_rehearsal`, and the MCP `index` block ignore a stray `.git` entry such as an empty directory, instead of treating it as the project root.
- The MCP daemon removes its socket and pid file when SIGTERM arrives during startup.

## [0.49.0] - 2026-11-07

### Changed

- MCP servers answer a JSON-RPC message whose fields conflict, such as a request that also carries `result` or `error`, with `-32600 Invalid request` instead of handling it (rmcp 3.8.0).

### Fixed

- MCP shims reconnect completed sessions after daemon loss without replaying written requests.
- CLI output no longer panics when a Unix stdout pipe closes early.
- Live watcher ignore rules retain their directory scope and honor `.ignore` and global Git excludes.
- `git-index` avoids lazy blob downloads in partial clones, discloses unavailable churn in risk results, and bounds history walks.
- Shallow-clone boundary commits add no churn, fixes, authorship, or co-change pairs; risk omits unobserved churn and discloses truncation in human and JSON output.
- Rust macro invocations resolve to indexed macros without binding to same-named functions.
- Constructor calls reach initializers declared by their own class in Python, PHP, JavaScript, and TypeScript while retaining class references.
- C statement macros without semicolons retain their call references and following calls.
- C/C++ quoted includes resolve through conventional include roots and leave ambiguous matches unresolved.
- `codesage-bench` resolves cached reranker artifacts, accepts non-UTF-8 `rg` matches, and keeps control recall out of the CodeSage summary.
- The Codex adapter installer preserves legacy bench and eval skills reached through symlinked directories.
- Repository refreshes handle onboarded repositories whose paths contain newlines instead of running `codesage index` in an unrelated directory.
- Repository hint refreshes preserve the configured device and no longer repeat indexing or bypass `--no-index` and `--no-semantic`.

## [0.48.0] - 2026-11-03

### Changed

- CUDA embedding and reranking accumulate FP16 GEMMs in FP16 by default (`ORT_CUDA_GEMM_OPTIONS=1` unless already set), cutting GPU embedding time by 11-18% on an RTX 4080 Laptop.
- CUDA embedding fingerprints record a nonzero `ORT_CUDA_GEMM_OPTIONS`. After upgrading, semantic search on an existing GPU index is refused as stale until `codesage index` re-embeds it; `ORT_CUDA_GEMM_OPTIONS=0` keeps FP32 accumulation and the existing index.

## [0.47.1] - 2026-11-01

### Fixed

- 0.47.1 publishes the 0.47.0 changes as a GitHub Release; the v0.47.0 tag has none because its source failed the release workflow's Rust 1.99 clippy gate.

## [0.47.0] - 2026-11-01

### Added

- MCP `session` end and `codesage session-end` report `acted_on`: indexed files served on the session's MCP connection, from a handle-only `.codesage/sessions/<id>.calls.jsonl` ledger, against files edited since start; post-edit checks (`review_rehearsal`, `recommend_tests`, `edit_check`, multi-target or aggregate `assess_risk`) count as `checked`. `CODESAGE_SESSION_LEDGER=0` disables it.

### Changed

- MCP tools consolidate to one noun per tool: `assess_risk {targets, aggregate}`, `features`, `bundle`, and `session {action}`; `impact_analysis` no longer advertises `is_file`. `tools/list` advertises 19 tools.
- MCP `assess_risk` returns its assessment under `files[0]` for a single file, including the retired `target` and `file_path` spellings; `codesage risk --json` still returns the bare assessment.
- GPU sessions preload the CUDA and cuDNN libraries that the installed onnxruntime-gpu CUDA provider links against, from the directory matching its CUDA major, instead of a fixed CUDA 12 list.
- `codesage doctor` names the per-project opt-in file and the reindex remedy when a configured model is not allowlisted.

### Deprecated

- MCP tools `assess_risk_batch`, `assess_risk_diff`, `list_features`, `find_feature`, `export_context`, `feature_bundle`, `session_start`, and `session_end`, and their old argument spellings, still dispatch for one release without being listed; each call carries a `cost.notes` deprecation note naming its replacement.

### Removed

- `nomic-ai/nomic-embed-text-v1.5` is no longer an allowlisted embedding model, because it needs task prefixes CodeSage does not supply; projects configured with it fail at load unless the unpinned-model bypass is enabled.

### Fixed

- Repository refreshes keep using the selected CodeSage executable when PATH contains a relative directory.
- C and C++ functions whose loop, switch, or `else` header is split across `#if`/`#else` arms are indexed with their calls instead of being dropped; existing indexes re-extract on the next `codesage index`.
- Python scripts outside a package resolve absolute imports of modules in their own directory; standard-library names, self-imports, and directories an indexed import names as a package stay unresolved.

### Security

- `codesage rehearse` with no paths, the installed indexing hooks' worktree digest, the review-state plugin, `codesage-onboard`, and `session` worktree snapshots no longer run a repository-configured `core.fsmonitor` command; rerun `codesage install-hooks` to refresh existing hooks.

## [0.46.0] - 2026-10-31

### Changed

- Embedding and reranking run on `ort` 2.0.0-rc.14; macOS builds bundle ONNX Runtime 1.31 and re-embed existing semantic indexes once.

### Fixed

- `/codesage-bench` and `/codesage-eval` report the actual runner exit status in failure diagnostics.
- C and C++ indexing no longer creates functions named `if`, `switch`, `catch`, or a loop macro from statements split across preprocessor arms, and calls in those arms belong to the enclosing function. Existing indexes re-extract on the next `codesage index`.
- `recommend_tests` and `codesage tests-for` emit JS/TS commands that run the intended files for paths such as `app/[slug]/` or `app/(group)/`; paths a runner cannot take literally get a note instead of a command.
- Feature mapping honors a linked Git worktree's shared `info/exclude`.

## [0.45.0] - 2026-10-24

### Added

- `find-symbol`, MCP `find_symbol`, and `describe` expose persisted callable declarations across all nine supported languages, with parameters, return declarations, and arity where supported; file cards include a bounded `public_api` section.

### Changed

- Symbol visibility includes external C function definitions and PHP/Java method access modifiers, including implicit public PHP methods.
- php-src feature mapping groups extension sources into slices of at most 40 files and retains their PHP callable entrypoints.

### Fixed

- MCP structural queries return current C and C++ header symbols on cold requests.

### Security

- Model downloads use patched TLS certificate verification and root certificates, fixing RUSTSEC-2026-0381, RUSTSEC-2026-0382, and RUSTSEC-2026-0383.

## [0.44.1] - 2026-10-20

### Fixed

- Shared MCP daemons survive termination of the spawning client's process group or session.
- Indexing reconnects after daemon shutdown or a broken connection before falling back to private embedding.

## [0.44.0] - 2026-10-19

### Added

- `codesage edit-check` compares a proposed replacement declaration from a file or stdin against pinned Git HEAD, with the same analysis as MCP `edit_check` and optional JSON output.
- `project_overview` includes a module map, product symbol handles ranked by fan-in, separate test risk, and evidence-derived CLI recovery commands.
- `codesage index` reports syntax-degraded files by parser language.

### Changed

- MCP tool schemas and `help` no longer promise removal of the arguments and response fields deprecated in 0.35.0 in the next minor; they stay deprecated and accepted (request arguments) or emitted (response fields).
- `project_overview` ranks product entrypoints first and diversifies their kinds; Rust MCP server implementations appear as service entrypoints.
- `list_dependencies` and `codesage dependencies` resolve internal imports to file handles, summarize proven external packages, retain unresolved evidence, and recover raw import spellings at full detail.
- MCP `search` omits source content below a high-confidence relevance cliff at standard detail, preserving every result and restoring content with `detail: full`.
- Search demotes `bench/` and `scripts/` results unless the query matches the path or platform-intent heuristic.

### Removed

- `project_overview.suggested_next_calls`; use evidence-derived MCP `next[]` and CLI `recovery[]` instead.

### Fixed

- C/C++ definitions with locally proven identity macros around their names retain lexical names, source ranges, and body-call ownership.
- C parsing retains named union definitions and excludes bodyless struct and enum references from definition results.
- Header routing uses local C++ evidence and unambiguous clean C parses, retaining the project dialect for degraded or ambiguous headers; indexing, watcher updates, and overlays use the same policy.

### Security

- Plugin onboard, eval, and bench commands pass argument values through a JSON argv dispatcher instead of embedding them in shell commands.

## [0.43.0] - 2026-10-15

### Changed

- PHP parsing uses tree-sitter-php 0.25.1, which parses asymmetric-visibility constructor promotion, `clone()` with arguments, partial-application placeholders, and leading-backslash group `use`, and no longer degrades files with sequential heredocs; the next `codesage index` reparses every file and recomputes PHP `find_similar` fingerprints.

### Fixed

- The CodeSage edit-context hook displays its name in Codex.
- The MCP usage scorecard reports zero directory or reference compression savings when no rows are grouped.

### Security

- Bumped `rustls` to 0.23.46 for model downloads, fixing RUSTSEC-2026-0346, -0347, -0348, and -0349.

## [0.42.0] - 2026-10-11

### Added

- Structural MCP queries include bounded working-tree edits to indexed files before reindexing, with explicit overlay or stale-index evidence.

### Changed

- MCP tool descriptions use at most 60 words; `help` retains detailed field semantics, limitations, and recovery guidance.
- The retrieval skill and MCP help share routing, freshness, recovery, and cost guidance; onboarding hints and the prompt override point to the skill.

### Fixed

- Call paths, impact, and test reachability exclude unrelated language namesakes and C calls attributed to C++ methods while retaining C/C++ and JavaScript/TypeScript interoperability.
- Local release installation preserves executable identity so Linux daemons from older versions stop successfully during upgrade.
- `codesage daemon stop` succeeds when a macOS daemon exits immediately after acknowledging shutdown.
- Java parsing rejects syntax nesting beyond 128 levels before recursive analysis can overflow the worker stack.

### Security

- MCP closes input connections when a JSONL frame exceeds 16 MiB, including unterminated frames, across direct stdio, the shim, and daemon sockets.
- `codesage daemon stop` authenticates new Unix daemons with a per-start nonce before shutdown, preventing replaced PID files from signalling unrelated processes.

## [0.41.0] - 2026-10-06

### Added

- Non-empty `embed_texts` executions log the project, model, text count, bytes, batch and token counts, wait time, elapsed time, and outcome to the daemon log.

### Fixed

- A cancelled or timed-out daemon search, `embed_texts`, or `rerank_pairs` request stops between batches and terminates its in-flight ONNX run instead of holding the shared model.
- Index runs of different projects alternate on the daemon's embedding model; `codesage index` sends at most 256 texts or 2 MiB per daemon embedding call instead of up to 4,096 texts.
- The file watcher holds the daemon's shared embedding model only while each embedding batch runs, not for a whole reindex pass.
- `codesage index` retries a daemon embedding call that timed out, was cancelled, or found the daemon saturated up to twice within 240 s before embedding that batch privately; once a batch keeps timing out, or two consecutive batches stay saturated through their retries, the rest of the run embeds privately.

## [0.40.0] - 2026-10-03

### Added

- `help` explains MCP tools, fields, recovery, investigation recipes, and measured daemon latency.
- `describe` includes open finding IDs and ranked severity, title, and line summaries from saved plugin reviews.

### Changed

- MCP row tools accept `detail` and `budget_tokens`, with compact defaults for references, impact, dependencies, features, and entity cards.
- MCP responses provide up to three ranked `next[]` calls with rationales, and stale indexes include executable recovery metadata.
- MCP `cost.bytes` measures the final result object; every response reports cost, including legacy mode.

### Fixed

- Rust caller resolution follows local Cargo dependency aliases and public library re-exports across workspace crates.
- Search reports failed lexical lookups while retaining semantic results; MCP recovery requests `codesage index --full`.

## [0.39.0] - 2026-10-03

### Added

- `describe` and `codesage describe` return compact file, symbol, feature, and directory cards with executable section expansions and bounded risk disclosure.
- `codesage map` groups Maven Java sources by framework role; Java role and import boundaries feed `trust-boundaries`, feature slices, and `assess_risk` after the next `codesage index`.

### Changed

- The first `codesage git-index` after upgrading rescans history in full, including `--incremental` runs.

### Fixed

- Python imports and calls no longer resolve to unrelated project definitions that share their name; the next `codesage index` refreshes Python binding evidence.
- C functions with export macros and typedef return types are indexed under their declared names, including `PHPAPI`, `ZEND_API`, and Zend calling-convention modifiers; the next `codesage index` reparses unchanged files.
- Git history indexing and project Git queries use the selected project's repository despite inherited Git repository variables.
- `codesage rehearse` discovers project-relative tracked and nonignored untracked changes, including sources before the first commit.
- `codesage export` and `export_context` resolve entity targets before semantic search and report ambiguous targets with candidate handles.
- Directory handles and exports use indexed directories with matching letter case and path components.

### Security

- `codesage index` and watcher indexing bound source reads to 10 MiB, refuse symlinks and nonregular files, and record structural and semantic hashes from the source bytes each pass reads.
- `codesage install-hooks` refuses symlinked directories and nonregular hook files and verifies each staged hook before reporting installation.

## [0.38.0] - 2026-10-01

### Changed

- `jinaai/jina-embeddings-v2-base-code` loads pinned graphs from `IA0x00/jina-embeddings-v2-base-code-codesage`, embeds about 4x faster with `device = "gpu"`, and embeds up to 1024 tokens of each chunk instead of 512 (other models keep 512); the next `codesage index` re-embeds every Jina-indexed file.
- Chunks that are mostly digits and commas (lookup tables, timezone and Unicode data) are no longer embedded or returned by `search`; the next `codesage index` re-embeds every file for every model.
- With `device = "gpu"`, the `cross-encoder/ms-marco-MiniLM-L6-v2` reranker loads a pinned fp16 graph from `IA0x00/ms-marco-MiniLM-L6-v2-codesage` and reranks about 5x faster; scores can move by up to about 0.02.

## [0.37.0] - 2026-09-27

### Changed

- Next.js App Router features under route groups, parallel slots, or interception folders take the public URL as their route (`app/(admin)/users` is `/users`) and get new feature ids; `route:` targets naming the old folder path stop resolving, and an interception or slot page shares its target's route.
- The first `codesage git-index` after upgrading rescans history in full, and the first `codesage index` re-runs feature mapping even when no file changed.

### Fixed

- `codesage git-index` drops history for paths newly matched by `[index] exclude_patterns`, whether or not HEAD moved, without `--full`.
- Drift checks behind the MCP `index` envelope, `project_overview`, `codesage status`, `rehearse`, and `doctor` no longer hang on a stalled `git`; each git call stops at a deadline and freshness reads `unknown` or bounded.
- `project_overview` and `codesage overview` report `freshness.semantic_unavailable` instead of zero semantic files when the semantic table cannot be read.
- `codesage index` recreates a malformed `semantic_files` table and re-embeds instead of failing every semantic write.
- BM25 fusion no longer returns deleted chunks from an FTS sidecar whose row count and highest rowid match the chunk table but whose rows differ; the next write-path open rebuilds it.
- `list_features` and `feature_bundle` no longer return an empty feature after its entry file is deleted, and the next `codesage index` remaps it if the file comes back.
- `codesage map` drops Laravel route-handler references from files matched by `[index] exclude_patterns`, and mapper exclusions match whole directories as discovery does.
- Laravel route features carry the `auth-sensitive` tag for state-changing methods and `admin` / `auth` / `login` / `token` paths; Next.js route features carry it for those paths.
- An oversized `CODESAGE_BATCH_SIZE` fails before any model file is resolved or downloaded.

## [0.36.0] - 2026-09-26

### Changed

- `find_references` marks TypeScript type-only directives (`import type`, `export type { .. } from`, `import type X = require(..)`, clauses whose every specifier is `type`) `lazy: true`, and import-cycle detection skips them.
- Import-cycle detection (`assess_risk`, `assess_risk_diff`, `review_rehearsal`, `session_start` / `session_end`) counts JavaScript/TypeScript relative specifiers and C/C++ quoted includes resolved to the one indexed file their resolver loads, ignoring `.d.ts` files.
- JavaScript/TypeScript and C/C++ projects can gain import cycles and risk, TypeScript and Go projects can lose false ones, and a `session_start` snapshot taken before upgrading reports both at `session_end`.
- `recommend_tests` / `codesage tests-for` pick the JavaScript/TypeScript runner from the test's runner import or the nearest `package.json` and vitest config, run nested packages as `(cd -- ./<dir> && ...)`, and note tests with no runner evidence instead of guessing `npx jest`.
- The next `codesage index` reparses existing files under `parser-queries=4;extraction=7`, which the TypeScript, PHP, and C++ extraction changes need.

### Fixed

- `codesage git-index` indexes the same history when `log.showSignature=true` or `log.showRoot=false`, and fails instead of reporting success when it cannot parse HEAD's commit date or recognize a `git log` record.
- `codesage git-index` keeps a file's churn, fix count, author events, and co-change pairs across `git mv`, including branch edits merged across the rename; copies start their own history.
- `find_coupling`, `assess_risk`, and `recommend_tests` name a renamed file's live path after `codesage git-index --full` re-keys existing history.
- A Go `import` or a bare JavaScript/TypeScript import specifier (`'debounce'`) no longer itself resolves to a same-named project symbol in `find_references` `to`, `impact_analysis`, `recommend_tests` reachability, `list_dependencies` `imported_by`, or import-cycle detection; a same-named import binding or call can still link the file.
- `list_dependencies`, `impact_analysis`, `find_references` `to`, call resolution, and import-cycle detection no longer link a `.h` include to a same-named `.hpp` or resolve a bare JavaScript package specifier to a project file.
- The same tools no longer link an extensionless JavaScript import to a `.py` or `.h` file, `./logo.svg` or `./x.json` to a sibling `.tsx` / `.js`, or `.mjs` / `.jsx` specifiers to a `.ts` file.
- PHP class names in nullable, union, intersection, and DNF type hints, typed properties, variadic parameters, and closure and arrow-function return types produce `type_hint` references; `self`, `static`, and `parent` no longer do.
- C++ classes, structs, and functions declared with an export macro (`class MYLIB_API Widget`, `class Q_DECL_EXPORT Alpha`, `MYLIB_API int f() {}`) are indexed with their members.
- `recommend_tests` no longer blocks or reads unbounded input when a changed file or named test path is a FIFO, a device, or a symlink to one.

## [0.35.0] - 2026-09-22

### Added

- `find_symbol` and `find_references` rows carry `is_test: true` for test code (omitted when false); a reference is test code when its enclosing definition or its file is.
- Test-like paths, a JavaScript/TypeScript top-level `describe` / `it` / `test` call, and a Rust `#![cfg(test)]` file header each mark the file and every symbol in it.
- The parser also marks Rust `#[cfg(test)]` module contents and `#[test]`-family functions, Python `test_*` / `Test*` / `pytest`-decorated definitions, JavaScript/TypeScript `describe` / `it` / `test` bodies, and Java `@Test` / `@ParameterizedTest` methods.
- `list_dependencies` and `codesage dependencies` report import targets named only from test code under `test_imports` (omitted when empty).
- `project_overview` accepts `include_tests` (default false) to rank test files in `top_risk_files`.
- Schema migration `0024_is_test` (`files.is_test`, `symbols.is_test`); the next `codesage index` reparses existing files under `extraction=6`.
- Every successful MCP response carries `tool`, `index`, and `cost`, plus `completeness {kind, kinds, recover}` and `target` when the answer is not exact; `index` reports the index generation, indexed SHA, structural/semantic freshness, and `dirty_paths`.
- `index.structural` is `behind` when an indexed file's HEAD content differs from the index, `unknown` when drift could not be determined, and omitted when fresh.
- `CODESAGE_ENVELOPE=legacy` in the daemon's environment suppresses every envelope key for that daemon's lifetime.
- `find_coupling` and `assess_risk` `top_coupled` rows carry `p_cochange` and `p_reverse`.
- `project_overview` `freshness` and `codesage status --json` report `indexed_files_behind`, the indexed files a reindex would actually change, alongside `commits_behind`.
- The MCP response envelope carries `index.files_behind` when indexed files differ from HEAD and `index.files_behind_bounded` when that count is a lower bound.
- `assess_risk` `top_symbols` rows carry `shared: true` when same-named definitions in one file share a count, `bounded: true` when the per-file resolution cap, the 3 s `assess_risk_diff` / `assess_risk_batch` request budget, or a name whose own row count exceeds the row budget left a name-based upper bound.
- `find_symbol`, `find_references`, and `find_similar` carry `target`: one candidate handle per definition, `ambiguous`, `candidates_total`, and `overloads`.
- `find_symbol`, `find_references`, `find_similar`, `impact_analysis`, `trace_call_path`, `export_context`, and `feature_bundle` accept the shared target grammar: a `sym:` / `file:` / `dir:` / `chunk:` / `feat_` handle, an indexed path (with or without a leading `./`), `path:line`, a qualified or bare name, `route:METHOD path`, or `cmd:name`. `edit_check` accepts a `sym:` handle as `target`.
- Every MCP tool that names an entity takes `target`, or `targets` on the file-set tools, as one argument name for the shared grammar; the legacy spelling stays accepted, and the two naming different things is `E_PARAM` quoting both.
- The file-taking tools resolve a `file:`, `sym:`, or `chunk:` handle, an indexed path, or `path:line` to the file it names. A single-file tool refuses a spelling that matches no indexed path and no working-tree file with `E_NOT_FOUND` and the nearest candidates; a file-set tool passes it through to its own not-indexed disclosure.
- MCP `next` follow-ups name their subject with `target`, carrying the row's own handle when it has one.
- `codesage find-symbol --include-modules` returns module declarations.

### Changed

- `project_overview.top_risk_files` skips test files unless `include_tests: true`, the `session_start` / `session_end` top-50 baseline always skips them, and `assess_risk` `top_symbols` skips test symbols; rows indexed before `0024_is_test` fall back to the test-path heuristic until reindexed.
- `search` demotes test chunks from the stored `is_test` flag instead of re-matching path globs per query; rows indexed before `0024_is_test` keep the glob result.
- MCP staleness annotation reads the handles rows already carry, and now also covers `edit_check`, `entry_path`, and reachable-test `via` paths.
- `find_symbol` excludes module declarations (`mod x;`) unless `kind` is `module`/`namespace` or `--include-modules` is passed, adds `target` to its existing `{results}` envelope, and applies `kind` before judging ambiguity.
- `impact_analysis`, `trace_call_path`, `export_context` on a symbol, `feature_bundle`, and `edit_check` return `E_AMBIGUOUS` with a `candidates` handle list and a retry remedy when a target names several definitions, replacing the prose refusal and the case that silently answered for all of them.
- `impact_analysis` on a symbol or file target that names nothing returns `E_NOT_FOUND` with the nearest candidates instead of an empty result, and refuses `dir:`, `chunk:`, and `feat_` handles with `E_PARAM` naming the accepted target kinds; `trace_call_path` and the bundles name nearest candidates in their existing not-found reports.
- CLI `impact`, `trace`, `export --symbol`, and `feature-bundle` print the candidate handles (or the structured error under `--json`) and exit nonzero on an ambiguous target.

### Deprecated

- `_meta` and the per-tool incompleteness fields (`counts_floor`, `bounded`, `truncated`, `callers_truncated`, `reachable_capped`, `reach_walk_capped`, `unmodelled`, `unscored`, `unscored_files`, `unwalked_files`, `partial_files`, `unindexed_files`, `no_symbol_files`): read `completeness` and `index` instead; removed in the next minor.
- `find_coupling` `confidence` and `reverse_confidence`: read `p_cochange` and `p_reverse` instead; removed in the next minor.
- `impact_analysis` `is_file` and `export_context` `is_symbol`: the target grammar names its own kind and a handle already overrides both; removed in the next minor.
- The legacy entity-naming arguments `name`, `symbol_name`, `file_path`, `file_paths`, and `feature_id`: pass `target` / `targets` instead; removed in the next minor. `find_references` keeps `name` as its primary spelling.

### Fixed

- `codesage rehearse` without explicit paths, `codesage features-list --since`, and MCP `list_features` `since` now report both endpoints of a Git rename instead of only the destination.
- `codesage rehearse` without explicit paths no longer mangles non-ASCII, quoted, or whitespace-padded file names.
- Drift reporting no longer advises `codesage index` for commits that touched no indexed file, counts supported source files committed since indexing, and treats a comparison that stopped before finding a difference as unmeasured rather than fresh; `codesage status`, `codesage doctor`, `project_overview`, and `review_rehearsal` name the affected indexed files alongside the commit count.
- `assess_risk` `top_symbols` counts resolved product callers per definition instead of every callsite spelling its short name; same-named definitions in other files contribute nothing and test callsites never count toward `top_symbols`. Resolved counts are lower bounds: Rust `extern_crate::item` spellings from other workspace crates do not resolve yet.

## [0.34.0] - 2026-09-17

### Changed

- CMake library and test targets now retain distinct feature IDs when they share an entry file; existing IDs for these targets change after remapping.

### Fixed

- CLI and MCP semantic search and query-based context export keep one database snapshot from the final provenance check through retrieval, preventing concurrent reindexing from mixing embedding generations.
- Partial indexing now retains successful writes, returns failure, and retries incomplete structural, semantic, and feature-mapping work without stamping hook success.
- Read-only database access now preserves SQLite errors and literal filesystem paths instead of falling back to unsafe immutable reads.
- Runtime loading no longer mutates the process environment from safe library APIs; configured and discovered ONNX Runtime paths load directly.
- Method fingerprints now match indexed symbol kinds, and generic Go pointer receivers share value-receiver qualification; the next index refreshes unchanged files under `extraction=5`.
- JavaScript generator creation no longer makes deferred imports eager; direct iterator advancement still counts as execution.
- Test recommendations and feature associations now preserve dotted basenames, and Go feature mapping excludes ignored and nonregular package members.
- Benchmark scoring now preserves project identity, literal Git filenames, isolated ranking settings, and declared language limits; query generation rejects assignment-defined constant leaks.
- Benchmark commands now reject duplicate project names and override inherited permission bypass. Impact-oracle interpolation handles quoted, commented, regex, and nested-template braces.
- Contributor fixtures now disable inherited Git signing and hooks; release-profile handle tests no longer depend on debug-only embedding overrides.

## [0.33.1] - 2026-09-17

### Fixed

- `recommend_tests` discovers PHPT siblings on disk, and test-gap reports recognize their coverage; Cargo directory-binary recommendations run the intended target instead of selecting zero tests.
- Go grouped declarations retain individual kinds and source spans, PHP global namespace blocks no longer inherit preceding namespaces, and Rust grouped aliases produce import references; the next `codesage index` refreshes unchanged files under `parser-queries=3;extraction=4`.
- The watcher retries failed structural files and failed files within semantic batches without requiring another filesystem event.
- `search` applies path and language restrictions to symbol-stem candidates, and semantic coverage counts only the requested model.
- Import-cycle and similarity caches refresh after structural changes, including same-shape function renames and changes committed through another database connection.
- Git-history indexing preserves Unicode and delimiter-containing filenames and rename destinations.
- Feature mapping makes progress over literal CMake brackets, records Go test files as tests, and keeps Rust integration tests within their crate scope.
- Onboarding resolves relative binary overrides before changing directories, and repository refresh recognizes linked Git worktrees.
- `/codesage-eval --no-extract` no longer requires the extractor executable.

### Security

- Model loading and shared session reuse enforce the requested project's authorization, including revocation, instead of inheriting the daemon's startup directory.
- Leak-check gates fail when file enumeration fails and scan rename and type-change destinations.

## [0.33.0] - 2026-09-16

### Added

- `search` accepts `explain: true` (CLI `--explain`) to show score transitions and dense, BM25, and reranker signals without changing ranking.
- Symbol rationale covers marked leading and same-line trailing comments in all nine languages; the next `codesage index` refreshes unchanged files under `extraction=3`.

### Fixed

- Python class bases yield inheritance references, and TypeScript annotations and generic type uses yield type-hint references after reindexing.
- Generated indexing hooks pass ShellCheck 0.9 and 0.10 without false unreachable-code warnings for EXIT cleanup.
- The daemon bounds project routing caches to 64 canonical roots and 256 raw paths, preserves live watchers under cache pressure, and reports cache sizes in `codesage daemon stats`.
- Rust import resolution follows external `mod` declarations within conventional Cargo targets without importing their functions; graph reports disclose resolution bounds, and `list_dependencies` / `codesage dependencies` disclose when an included file may also be a standalone target.

### Security

- Model downloads use rustls 0.23.45, which rejects TLS 1.3 handshake messages sent at the wrong encryption level (RUSTSEC-2026-0285).

## [0.32.0] - 2026-09-16

### Added

- Symbol rows (`find_symbol`, bundles, `trace_call_path`, `impact_analysis` siblings) carry `handle`: `sym:<path>#<qualified>`, with `@<line>` only for same-file overloads; search and bundle chunks carry `chunk:<path>:<start>-<end>`.
- File-shaped rows (`impact_analysis`, `list_dependencies`, `find_coupling`, `assess_risk*`, `recommend_tests`, resolved `from_trace` frames) carry `file:<path>`; `assess_risk_diff` clustered directories carry `dir:<path>`.
- `find_references` rows carry `from` (enclosing symbol handle) and `to` (the definition the callsite resolves to with qualified, same-file, import, or owning-type evidence); `to_resolution` discloses when `to` resolution hit its bound.
- `find_symbol` rows carry `visibility` (`public`, `crate`, `module`, `file`) for C, C++, and Rust.
- `recommend_tests` returns `commands` (runnable cargo, pytest, phpunit/artisan, run-tests.php, go test, vitest/jest, maven/gradle commands plus a mapped feature's `test_command`) and `inline_test_modules` (Rust `#[cfg(test)]` modules and Python `test_*` functions in the changed files); `review_rehearsal` quotes up to five commands.
- `codesage doctor` reports `hook_health` (installed indexing hooks, last hook run and exit, `hook-index.lock` state) and reaps a lock held by a dead pid; `project_overview` reports `hook_health` without reaping.
- Reference rows carry `lazy: true` for imports inside a Python function or a JavaScript/TypeScript function body not invoked in place; `assess_risk`, `assess_risk_diff`, `review_rehearsal`, and session snapshots disclose `lazy_edges` when such imports were excluded from cycle detection.

### Changed

- Every failed MCP `tools/call` carries one JSON block with `tool`, `error.code`, `error.message`, `error.remedy` (a tool call, a shell command with optional `cwd`, or null), and the legacy `status` / `complete` / `next` fields; parameter validation, project routing, `daemon_stats`, and internal-tool failures included, and the trailing `{"next":null}` block is gone.
- Error codes: `E_PARAM`, `E_PROJECT_PATH`, `E_NOT_ONBOARDED`, `E_SCHEMA_TOO_NEW`, `E_NOT_FOUND`, `E_AMBIGUOUS`, `E_EMPTY_INPUT`, `E_OVER_CAP`, `E_MODEL`, `E_DB_BUSY`, `E_SATURATED`, `E_TIMEOUT`, `E_CANCELLED`, `E_SHUTDOWN`, `E_INCOMPLETE`, `E_INTERNAL`.
- `impact_analysis` on an ambiguous symbol returns `E_AMBIGUOUS` with a retry naming the first qualified candidate.
- `edit_check` refusals carry typed codes: `E_PROJECT_PATH`, `E_PARAM` (traversal or empty `file_path`), `E_OVER_CAP` (1 MiB source or replacement), `E_NOT_FOUND`, `E_INCOMPLETE` (HEAD source does not parse), and `E_AMBIGUOUS` with a retry naming the first matching `line`; `review_rehearsal` and `edit_check` project preflight failures are `E_PROJECT_PATH`.
- Schema migrations `0022_refs_lazy` and `0023_symbols_visibility`; the next `codesage index` reparses existing files under `extraction=2`.

### Fixed

- Import-cycle detection no longer counts imports written inside a function body; a file pair connected only by such lazy imports is excluded from `assess_risk`, `assess_risk_diff`, `review_rehearsal`, and `session_end` cycle checks while `list_dependencies` and `impact_analysis` keep the edge.
- `impact_analysis`, `trace_call_path`, `export_context`, the `to` handle on `find_references` rows, and the `reachable` walk behind `recommend_tests` / `review_rehearsal` no longer resolve a C/C++ `static` function or a non-`pub` Rust item as a callee from a file that cannot name it; a lone survivor of the visibility gate still needs import evidence.
- The indexing hook records its pid in `.codesage/hook-index.lock/pid`, logs `hook start` and `hook exit` lines on every path including signals, and reaps a lock whose pid is dead or belongs to a non-hook process on the next fire regardless of age; a run launched through Husky's `.husky/_/<hook>` wrapper counts as a hook.
- Concurrent hook fires against an orphaned lock start exactly one indexing pass; a killed run no longer blocks indexing for 30 minutes, while a live run's lock is never reaped and pre-upgrade pidless locks age out after 30 minutes.

## [0.31.0] - 2026-09-14

### Added

- Python route slices include literal Flask Blueprint and FastAPI router prefixes and recursively mounted Django URL routes.

### Fixed

- `/codesage-review` and `/codesage-revalidate` retain changed context and test files in nested Git projects.

## [0.30.1] - 2026-09-13

### Added

- `codesage install-hooks` reports installed and skipped hook counts; `--strict` exits 1 if any requested hook is skipped.

## [0.30.0] - 2026-09-12

### Changed

- `codesage index` refreshes unchanged files after parser, extraction, or trust-boundary rule upgrades; `codesage status` reports stored interpretation versions.
- Hugging Face artifact downloads use ureq with rustls instead of reqwest.

### Fixed

- `review_rehearsal` and `codesage rehearse` disclose missing git history and qualify partial risk scores while retaining structural warnings.
- `risk` and `coupling` use recorded history-window provenance; legacy indexes require `git-index --full` to establish it.
- `risk` distinguishes absent author history from commits outside the evaluation window and names that window's anchor.

## [0.29.0] - 2026-09-10

### Added

- `CODESAGE_OVERVIEW_CACHE=0` disables daemon ranking reuse for comparison or troubleshooting; set it before starting the daemon.
- `codesage daemon stats` reports bounded request and execution diagnostics, cache reuse, and outstanding work without starting a daemon.
- `codesage-report` renders filtered findings through a deterministic formatter with acknowledgement diagnostics.
- C++ `const` / `constexpr` / `constinit` declarations with an initializer index as constants at file, namespace, and class scope, and C `const` / `constexpr` declarations at file scope; run `codesage index --full` to populate existing indexes. Enumerators, mutable variables, function-local declarations, and pointer declarators stay unindexed.

### Changed

- `project_overview` and `session_start` reuse a generation-validated risk ranking in the daemon and share concurrent ranking computations, reducing repeated analysis while keeping freshness annotations per request.
- MCP tools bound queued and running work and report timeout, cancellation, saturation, shutdown, database-busy, and incomplete-analysis errors with physical continuation status.
- `codesage doctor --docs` also checks Google-style `kCamelCase` constant values, not only `UPPER_SNAKE`.
- `assess_risk` and `assess_risk_batch` report `unscored` for a file with no indexed git history. `assess_risk_diff` excludes unscored files from `max_score` / `mean_score`, names them in `unscored_files`, and adds `scored_file_count`; they remain in `files`.

### Fixed

- `project_overview` and `session_start` recompute cycle risk for their read snapshot after same-shape index updates.
- MCP cancellation and disconnects stop cooperative analysis; native inference and nested download workers remain accounted until they exit.
- C and C++ extraction skips a literal `#if 0` body and the dead arm of a literal `#if 1`; that code yields no references, symbols, or clone fingerprints. `#ifdef` / `#ifndef` / `#if EXPR` arms stay live. Run `codesage index --full` for existing indexes.
- `codesage git-index` measures its history window and decay reference from HEAD's committer date, not the wall clock; a pinned or archived checkout now indexes its history. The window is stamped `730d@HEAD` or `730d@now`. Run `codesage git-index --full` to rebaseline.
- Opening an index tolerates a WAL journal-mode switch that loses a race with a concurrent reader.
- The watcher bounds queued filesystem events and retains reconciliation work after event loss or failed recovery.

## [0.28.0] - 2026-09-08

### Added

- `brief` and `review_rehearsal` report other branches editing the same files, with scan limits disclosed; branch evidence works without a structural index.

### Changed

- CLI `search` and `export` reuse the running daemon's reranker session instead of loading a private model.

### Fixed

- The watcher reconciles live `.gitignore` changes and reports pending or parked reconciliation in `watch status`.
- `codesage mcp` and `codesage daemon` reject overlong Unix socket paths before startup and identify runtime-directory remedies.
- Preserve watcher status, session snapshots, and valid brief-fire and drift log records during concurrent or interrupted writes.

## [0.27.0] - 2026-09-08

### Added

- `edit_check` compares a proposed declaration with Git HEAD and reports signature changes and provably incompatible same-file Rust callers without writing the file.
- `CODESAGE_PHP_DECLARATION_DEMOTE=1` enables experimental PHP declaration-path demotion with query-intent guards.
- `assess_risk` reports informational author concentration and bus factor with a 180-day half-life over 730 days of history; run `git-index --full` to populate existing indexes.
- `CODESAGE_QUALIFIED_GROUPS=1` enables experimental grouped qualified-name BM25 retrieval; default search remains unchanged.
- MCP responses include an evidence-derived `next` call, or `null` when no follow-up is supported by the result.
- Finding acknowledgments support explicit magnitude thresholds, unique-content rename transfer, and stale-acknowledgment diagnostics.
- `find_references` reports `counts_floor: true`, `definition_count`, `ambiguous`, and a `note` when the name matches several or no indexed definitions; `impact_analysis` and `trace_call_path` carry `counts_floor: true`, and a not-found trace says it searched resolved name-based edges only.
- `search` reports `confidence` (`high` / `low`), `margin_pct`, and `cliff_at` from the largest relative score drop in the returned page; `adaptive_limit: true` (CLI `codesage search --adaptive-limit`) truncates at that cliff instead of returning exactly `limit` rows when the drop rates `confidence: high` (rounds to ≥20%); a flat page is returned in full.
- `search` anchors query mentions: a path, dotted module, or `Type::method` named in the query lifts its matching rows directly under the top result on the first page; a suffix shared by several indexed files anchors nothing. `CODESAGE_MENTION_ANCHOR=0` disables it.
- `recommend_tests` (CLI `codesage tests-for`, `review_rehearsal`) adds a `reachable` bucket: test files with a resolved call/import path into the changed set within two hops, with `reachable_total`, `unmodelled`, and lower-bound disclosure (`reach_walk_capped`, `unwalked_files`, `partial_files`, `unindexed_files`, `no_symbol_files`, `unsupported_files`).
- `recommend_tests` walks changed tests too: a base test class or helper under `tests/` lists the tests that extend or call it in `reachable`; a `.phpt` input lands in `primary` without capping the walk.
- The reachability walk spends one pool of resolution steps in request order under a wall-clock deadline; `CODESAGE_REACH_BUDGET` / `CODESAGE_REACH_DEADLINE_MS` override the defaults (1,500,000 steps, 5 s; `review_rehearsal` uses 1.5 s).
- `from_trace` MCP tool and `codesage from-trace` CLI command map a pasted stack trace or sanitizer report (Python, PHP incl. Xdebug, Rust, Java, Go, Node/JS, gdb/ASan/UBSan; chained stacks split, deepest cause first) onto indexed symbols and `file:line`, innermost-first; frames outside the index or matching several definitions are `unresolved` / `ambiguous` with candidates, never guessed.
- `find_coupling` / `codesage coupling` rows carry `recurrence` (distinct 90-day windows), `span_days`, `recurring` (span ≥ 30 days), `confidence` = P(other | this), and `reverse_confidence`; non-recurring pairs rank at half weight (`CODESAGE_COUPLING_RECURRENCE=0` restores raw order), a page with no recurring pair carries a `note`, and `assess_risk` `top_coupled` rows carry the same fields.
- `codesage doctor --docs [PATH...]` checks markdown paths, links, `path:line` anchors, `Owner::member` symbols, and `UPPER_SNAKE` values against the index and working tree; `<!-- codesage-docs: skip-file -->` or `[docs] exclude_patterns` skips a file, `--strict` exits 1 on drift, failed files, or no documents checked, `--json` output.

### Changed

- Experimental platform demotion supports Windows hosts and preserves pages containing only foreign-platform paths.
- Incremental indexing caches file hashes by size, modification time, and change time with a timestamp-race guard; `index --full` rereads every file.
- The pre-edit brief hook requires `CODESAGE_BRIEF_CANARY=1` and a valid session; concurrent fires share the session budget and corrupt gate state suppresses output.
- `review_rehearsal` treats missing-test objections as advisory and includes the test-discovery limits in each objection's evidence.
- MCP tools refuse a call carrying an undeclared argument, naming the field and the valid set, instead of silently ignoring it; every tool's `inputSchema` advertises `additionalProperties: false`.
- `recommend_tests` / `codesage tests-for` `coupled` entries carry `span_days` and `recurring`, are ordered by the `find_coupling` key (one-offs at half weight, `CODESAGE_COUPLING_RECURRENCE=0` for raw), and a note names inputs whose co-change partners exceeded the 20 consulted; `assess_risk` `top_coupled` uses the same order and `codesage risk` prints count, span, and a one-off marker.
- `assess_risk` notes name a coupled test that keeps `test_gap` false but ranks below the listed `top_coupled` rows.
- Schema migration `0017_git_co_changes_recurrence` adds `git_co_changes.first_observed_at`, `window_mask`, and `windows`; run `codesage git-index --full` once to populate them. Rows indexed before 0017 read `span_known: false` / `span_days: 0` with a `span unknown` note in `find_coupling`, `assess_risk`, and `recommend_tests`, and incremental passes leave them unbaselined, until that `--full`.

### Fixed

- Indexing preserves prior structural and semantic rows when discovery cannot read a file and reports the failed paths.
- Incremental indexing reinterprets unchanged headers when adding or removing C++ sources changes their detected language.
- Call references on the same line use source columns to identify their enclosing function.
- File impact and reverse dependencies include import-only Python facades and JavaScript barrels.
- Rust binary feature slices include declared implementation modules and shared modules.
- Rust and Python glob imports retain module references for dependency and caller resolution.
- `git-index --incremental` retains co-change observations across passes until pairs reach the display threshold.
- Watchers reconcile edits made before startup or restart and apply live enablement and exclusion changes on project resolution.
- `codesage tests-for` and `recommend_tests` handle more than 250 distinct input files without exceeding SQLite's compound-query limit.
- Opening the index while another process applies the same schema migration no longer fails with a duplicate-migration error.

## [0.26.1] - 2026-09-06

### Fixed

- `codesage install-hooks` and `doctor` recognize husky 9's `core.hooksPath = .husky/_` before the generated dir exists and install into `.husky/<hook>`; previously the layout was rejected as unrecognized while hooks sat unused in `.git/hooks`. `doctor` warns when hooks are installed but husky's runtime dir has not been generated, since git runs no hooks until then.

## [0.26.0] - 2026-09-06

### Changed

- `impact_analysis` / `find_references` on JS/TS follow member access off an imported module (`axios.CancelToken`, `typeof mod.X`, TS `ns.Type`) and the `import x = require()` / `require().default` binding forms; unbound receivers (`response.data`) are still ignored.

### Fixed

- `codesage index` no longer drops a file whose parse contains error nodes (unknown function-like macros such as php-src's `ZEND_*` / `PHP_FUNCTION`); symbols outside the damaged regions are indexed and the summary reports the count as `parsed with syntax errors`.
- A duplicate symbol row within one file (tree-sitter error recovery on a typedef with an unknown calling-convention macro) no longer aborts `codesage index` with `UNIQUE constraint failed: symbols…`; per-file failures are logged with path and cause, named in the summary, and a `--full` pass purges their stale structural rows.
- Two same-named functions on one line (minified bundles, macro-generated C) no longer abort `codesage index` with `UNIQUE constraint failed: symbol_fingerprints…`; a file whose rows the schema rejects is failed and named on its own while the rest of the batch is written.
- Semantic indexing reads non-UTF-8 sources lossily, as the structural parser does, instead of failing the file (php-src's Latin-1 `ext/gd/libgd/gdtestft.c` now gets vectors).
- A file that fails to read during a whole-table semantic pass (`codesage index --full`, or `codesage index` over an unrecorded or stale table) no longer blocks the semantic fingerprint; the summary names the failed paths.
- `codesage brief --session` writes `brief-fires.jsonl` to `$XDG_STATE_HOME/codesage` (else `~/.local/state/codesage`, mode 0700) instead of the tmpfs runtime dir; the fire ledger no longer disappears at reboot. Session gate state stays in the runtime dir.

## [0.25.0] - 2026-09-03

### Added

- MCP responses report silently adjusted limits under `_meta.clamps` as requested-vs-applied (search, export, find_similar, list_features, review_rehearsal, trace).
- The empty-result coverage annotation now covers `find_references` and `find_similar`, not just search and `find_symbol`.
- `co_changes_for_many` batch query backs `recommend_tests`, replacing the per-file N+1 lookup.
- `list_dependencies_batch` answers multi-file dependency sweeps with one pass over the import table.

### Changed

- CLI `search --language` errors on unknown values instead of searching unfiltered; `cmd_similar` normalizes `min_jaccard` into `[0, 1]` and prints the applied value.
- `list_features` limit 0 is now unbounded (was silently reset to 100); other tools keep prior zero semantics, documented in descriptions.
- `review_rehearsal` over MCP rejects empty file lists with the CLI's "no file paths provided" sentence.
- Daemon embed batch timeout is 120s per sub-batch with private fallback on generic failure; hook index runs single-flight under a lock.
- `watch` and `daemon` metadata subcommands (status/stop/start) skip the ORT/CUDA preload.
- `install`/`uninstall --global` work outside onboarded projects and register the running binary instead of PATH lookup.
- MCP project resolution walks ancestors like the CLI; subdirectories resolve instead of forking nested indexes.
- Reranker failures warn instead of degrading silently; symbol boost matches token boundaries; definition patterns compile once.
- `recommend_tests` covers Java Maven mirrors and C/C++ affix siblings; sibling stems split at the first dot.
- Chunking budgets are character-based (`CHUNKER_VERSION` 1 → 2 triggers one automatic re-embed); pooling detection is case-insensitive.
- Semantic compatibility is deny-by-default on fingerprint mismatch in storage and `doctor` (which names `index --full`).
- Migration runner uses `BEGIN IMMEDIATE`; `scale_git_decay` is atomic; co-change pairs normalize at runtime.
- `CODESAGE_ALLOW_ANY_MODEL` is now env-eligibility plus a per-project allowlist (`~/.config/codesage/allowed-models`), with a loud warning naming unpinned model and revision.
- `release.sh` commits by pathspec instead of `git commit -am`; release prompts are EOF-safe; `leak-check.sh` runs under `pipefail`.

### Fixed

- HuggingFace resolution in HOME-less environments returns an error naming `HOME`/`HF_HOME` instead of panicking; downloads honor `HF_HOME` so custom cache dirs get `CachedOnly` hits.
- Malformed files fail the parse with a degraded-file mark instead of indexing partial symbols; non-UTF8 sources extract lossily instead of vanishing.
- `.mts`/`.cts` files are indexed; Python decorators, `module.exports` forms, and C++ forward declarations are captured; JS destructuring off non-imports no longer records bogus bindings.
- `project_overview` test conventions match what `recommend_tests` enforces (Java/C/C++ claims scoped).
- `doctor` diagnostics open the index read-only; unparseable hook bodies warn instead of passing silently.
- `brief_gate` accepts `.` with the documented 128-char cap; daemon proxy exits nonzero on copy errors; wedged watcher slots detach after 15 minutes; debounce floors at 1s with a warning; SQLite errors classify by code; abandoned paths park with revival instead of vanishing.
- Bench harness survives hung arms, live-DB restores, malformed costs, and unreadable transcripts; backup copies live in the system temp dir.
- Plugin scripts validate flag values instead of dying on `unbound variable`; the brief hook falls back to session-less brief instead of silent no-op.

### Security

- The test-only query-embedding override fires only in debug builds, is marked `_meta.test_override`, and still enforces fingerprint and dimension checks.
- The leak gate covers GitHub OAuth/App/refresh tokens (including JWT-format `ghs_`), AWS secret keys, and Azure keys.

## [0.24.0] - 2026-09-03

### Changed

- The external-weights sidecar (`onnx/model.onnx_data`) comes from the model pin instead of a fetch on every resolution. A warm MCP semantic query makes no HuggingFace request, and a `model.onnx_data` next to the graph that the pin does not declare is refused as unverified.

### Fixed

- A model's HuggingFace artifact paths resolve once per process instead of on every hf-hub lookup in every MCP semantic query. (cs-u0e)
- `codesage status` and the daemon's per-tool-call cache probe no longer panic when neither `HF_HOME` nor `HOME` resolves a home directory.

## [0.23.0] - 2026-09-02

### Added

- Hidden daemon tool `embed_texts`: `index` and `search` embed through the running daemon's resident session instead of opening a private CUDA context, falling back to a private session when no daemon answers.

### Changed

- The live statewatcher re-embeds only chunks whose text changed, waits for 30 s of quiet, batches dirty paths into one pass, and defers while `.git/index.lock`, high load, or a cargo/rustc/pytest tree is present. It starts on the first semantic query, not on session start, and stops with the last client. An 8-save burst: 90 chunks → 1 embedded. (cs-r23)
- `codesage index` constructs the embedder only when a pass has files to embed; a no-change incremental run never loads the model or maps CUDA (2.7–4.5 s and 1.16 GB → 0.08 s and 150 MB). `init_for_main` keeps only the env writes at startup; the CUDA/cuDNN preload moves to the first ONNX session. (cs-ox8)
- The semantic fingerprint is format v4 and covers the ONNX Runtime: on Linux the loaded `libonnxruntime.so` joins the model artifacts (digest and stat key), on macOS the statically linked runtime's build info is digested; every existing chunk table re-embeds once on its next `index`, and a Linux host where no runtime is located refuses to fingerprint instead of attesting without it.
- Git hooks skip the binary when HEAD and the worktree content digest are unchanged (`.codesage/hook-state`, written only after both passes succeed). The `index` pass names no device: it embeds through the daemon's resident session or on the configured device.

### Fixed

- Stored chunk vectors are reused only when the chunk table records a matching semantic fingerprint (model, pinned revision and ONNX digest, dimension, pooling, chunker version); `codesage index --full` re-embeds every chunk and records the fingerprint on completion. The daemon's embedder pool key includes the pooling strategy.
- The git hook's skip stamp digests worktree content (`git diff HEAD --binary` plus a checksum of every untracked file) instead of `git status` output, checks every stage's exit status, and is never written when a stage fails or a pass exits nonzero.
- `codesage index`, `map`, `cleanup`, and `git-index` exit 75 when another indexer holds the project lock for the whole `--lock-wait` window; the hook records no skip stamp for that run.
- The live watcher re-queues paths whose semantic pass failed (embedder load, DB open, embedding) with a doubling delay for up to five retries, logged at WARN, instead of dropping them until the next filesystem event; a bulk pass whose embedder fails to load reports `Failed` and keeps its paths for that retry instead of clearing them as done.
- Daemon watcher stop joins each watcher thread before freeing its registry slot, and a start request for a root whose watcher is still stopping waits for it (5 s per call) instead of spawning a second watcher.
- `embed_texts` refuses a text over 48,000 bytes and a call over 24 MiB in total; the CLI client batches under the same caps and embeds refused texts with a private session.
- The semantic fingerprint's model component is a SHA-256 over the model files on disk (tokenizer, ONNX graph, external-weights sidecar), cached per process by path, size, and mtime; the pin table is the loader's separate gate. An unpinned model or one loaded under `CODESAGE_ALLOW_ANY_MODEL=1` no longer fingerprints as `unpinned`.
- A chunk table whose fingerprint is absent or differs is stale end to end: `codesage status` reports `stale` with a `fingerprint` field, `search` and `export` and the MCP semantic tools refuse with exit 65 naming `codesage index --full`, and an incremental `index` re-embeds every file instead of only content-changed ones.
- `codesage index --full` clears the table fingerprint at start and records the new one only when no file failed; a partial rebuild leaves the table unattested.
- The daemon's watcher restart key and embedder pool key include pooling, batch size, and the model-file digest; a pooling change or a same-name model edit replaces the watcher and the session.
- The git hook's untracked-file digest is NUL-delimited end to end (`git ls-files -z` into `xargs -0`); a name with a newline is hashed by content instead of recorded as special. Files over 8 MB, or past a 256 MB read budget, contribute size and mtime.
- `scripts/refresh-onboarded-repos.sh` reports an index exit 75 (lock held) as retry-later, still refreshes that repo's hooks and hint, and exits 75 itself when nothing else failed.
- `codesage index`, `status`, `search`, the MCP semantic tools, and the daemon watcher derive the semantic fingerprint from the table's recorded attestation (digest plus model-file paths, sizes, mtimes) and read the model files only when that stat key differs; a no-change `index` reads none. `status` never downloads a model and reports fingerprint `unknown` when the files are not cached. (cs-ox8)
- An incremental or per-file semantic pass over a table whose fingerprint is absent or differs clears the old record before its first write; a pass interrupted midway leaves the table unattested under every setup, and `search` refuses it until `codesage index --full` completes.
- The semantic fingerprint covers the execution provider (`cpu`, `cuda`, `coreml`; CPU- and CUDA-produced vectors never share a table), `EMBEDDING_PIPELINE_VERSION`, the 512-token truncation, and the L2 normalisation; every existing chunk table re-embeds once on its next `index`.
- The git hook's worktree digest lists tracked changes and untracked files NUL-delimited into one list, checksums each under a single 256 MB budget carried across `xargs` batches through a file, digests the name list (a deleted tracked file changes the stamp), and no longer runs `git diff --binary`; a `readlink` failure fails the digest, and the temp files are removed on `EXIT`, `INT`, and `TERM`.
- `embed_texts` carries the caller's full semantic fingerprint on every request and returns the daemon's own; the daemon refuses a mismatch or an unbound non-empty request with a distinct error, and the CLI client aborts the pass unattested instead of embedding privately when the daemon's fingerprint differs at bind or moves between batches.
- The semantic fingerprint's device component is the execution provider the session actually initialised on; a `device = "cuda"` load that falls back to the CPU under `CODESAGE_ALLOW_CPU_FALLBACK=1` logs a WARN, fingerprints as `cpu`, and every semantic pass refuses an embedder whose provider differs from the fingerprint it attests before writing a row.
- The model-artifact stat key records canonical paths (absolute, symlinks resolved); a relative `HF_HOME` keys the same as its absolute spelling and a relocated cache directory keys differently.
- The daemon's last-client watcher stop re-reads the client count under the watcher registry lock immediately before signalling and aborts when a client has connected since the disconnect that scheduled it.
- The daemon client's private fallback for texts the daemon refuses as over cap is bound to the pass fingerprint before it embeds; a session producing another identity is an error, never a silently embedded batch.
- `codesage search` and query `export` bind the daemon-backed embedder to the table's fingerprint before embedding (an unbound request was refused with no private fallback), and the MCP semantic tools refuse a resident session whose fingerprint differs from the table's, naming `codesage index --full`.

## [0.22.0] - 2026-08-30

### Security

- Writers under a project's `.codesage/` no longer follow a symlink a cloned repo planted there, at the leaf or at `.codesage` itself: the drift log and its rotation, session snapshots, `watch.status`, `watch.disabled`, `indexing.lock`, `feature-map.state`, the index database's open and hardening, the generated git hooks, and the plugin's onboard and review-state writers.
- Reads of `.codesage/` state (`config.toml`, `watch.status`, `feature-map.state`, the drift log, plugin findings) require a regular file and a size cap.
- `codesage mcp` on non-Unix targets now fails with an explicit error when it would touch project state, instead of falling back to unguarded file access.

## [0.21.0] - 2026-08-29

### Added

- `codesage init` refuses to initialize in the filesystem root, the home directory, or credential directories (`~/.ssh`, `~/.gnupg`, `~/.aws`, `~/.kube`, `~/.docker`, `~/.password-store`); `--force` overrides with a warning.
- The Claude Code plugin ships a PreToolUse hook that serves `codesage brief` inline before an Edit/Write in an onboarded project (session-gated, silent when there is nothing to say, never blocks the tool call).

### Changed

- `assess_risk` notes state what was measured: a file with zero indexed symbols gets a "0 dependents means unknown, not zero" note (legend `NS`), and a capped reverse-dependency walk marks the dependent count as a lower bound and the test-gap check as incomplete (`TU`).
- `assess_risk` reports a failed cycle-detection pass as "cycle membership is unknown" (`CF`) instead of silently dropping the term.
- `assess_risk_diff` summary notes claim the 2-hop test check only for files where it actually completed, splitting verified from unmeasured gap counts.
- `recommend_tests` reports a `.phpt` test directory omitted for size as "run that directory's suite" instead of "no test files found", and `assess_risk` counts those withheld tests as existing siblings rather than opening a false test gap.
- `review_rehearsal` propagates trust-boundary, feature, and test-recommendation query failures instead of rendering a clean rehearsal over a broken engine.
- Upgrade the `rmcp` MCP SDK to 3.x (MCP 2026-07-28 spec model types). Clients negotiating 2026-07-28 now receive the spec's `resultType` field on `tools/list` and `tools/call`; wire output for 2024-11-05 / 2025-06-18 / 2025-11-25 is unchanged.
- `assess_risk`, `assess_risk_batch`, and `assess_risk_diff` take a `verbose` param (default false); the per-signal decomposition scalars (`churn_score` through `cycle_size`) and `top_coupled` are returned only when it is true. `score`, `notes`, `trust_boundaries`, `top_symbols`, and `cycle_files` are unchanged. The `codesage risk` / `risk-batch` / `risk-diff` CLI output is unchanged.
- Symbol rows (`find_symbol`, `export_context`, `feature_bundle`, `impact_analysis` siblings) no longer carry `col_start` / `col_end`, and `qualified_name` is omitted when it equals `name`; reference rows (`find_references`) no longer carry `col`.

### Fixed

- MCP budget truncation trims every oversized array largest-first until the response fits, instead of only the single largest one; `session_end`, `export_context`, `feature_bundle`, `impact_analysis`, `list_dependencies`, and `recommend_tests` could previously exceed the budget through their second and third arrays. Extra trims are reported in `_meta.also_truncated_fields` as `name (kept/total)`.
- MCP budget truncation reaches one level into a surviving oversized element and trims its largest nested array, after an oversized `content` field absorbs what it can. An `assess_risk_batch` file in a large import cycle no longer carries its whole `cycle_files` list past the budget; the nested trim is reported as `files[0].cycle_files (kept/total)` in `_meta.also_truncated_fields`.
- Watcher: an inotify queue overflow or an FSEvents rescan request now triggers the catch-up reindex; both previously arrived as flagged events the error-path catch-up never saw.
- Watcher: a directory moved or renamed out of the tree purges every indexed file beneath it; one renamed or moved in is adopted with its pre-existing files, and oversized adoptions route to a single bulk pass.
- Watcher: a symlinked project root is canonicalized so macOS FSEvents path spellings match, and no removal path recreates a deleted `index.db`.
- `list_dependencies` `imported_by` now resolves imports that name a file or module rather than a symbol: JS/TS relative specifiers (`./util.js`), C/C++ includes relative to the includer, and Rust `use crate::…` module paths (including workspace members). These previously returned an empty list even though `impact_analysis` resolved them.

### Security

- Bump transitive `h2` to 0.4.16 (from 0.4.13), clearing RUSTSEC-2026-0258 (unbounded empty DATA frames). Pulled via `reqwest` → `hyper` on the Hugging Face model-download path.

## [0.20.0] - 2026-08-04

### Added
- `codesage brief <file>` prints what is worth knowing before editing a file: whether it is a churn hotspot, the tests named after it, and the files that historically change with it. A test that only co-changes is listed under `changes with` rather than `tests`. Prints nothing when there is nothing to say; `--json` always prints. Reads the index without writing to it or to the project.
- `codesage brief --session <id>` suppresses repeats within a session: a payload already served for that path, a path served in the last 15 minutes, or anything past a 1500-token session budget. A suppressed invocation prints nothing, `--json` included. Session state lives in the runtime dir and expires after a day.
- `codesage brief --session` appends one line per invocation to `brief-fires.jsonl` in the runtime dir, naming why each one was served or suppressed (`served`, `empty`, `repeat`, `cooldown`, `budget`, `error`, `unavailable`) plus a digest of what was served. Rotates at 4 MiB, keeping one previous generation.
- `CODESAGE_BRIEF_DEBUG=1` prints on stderr why `codesage brief` said nothing. Silent without it.

## [0.19.0] - 2026-08-04

### Added
- `codesage coverage` reports what a project contains that indexing cannot see: indexable files per language, and files skipped because no supported language matched, per extension. `--json` for machine output, `--top N` to cap the extension list.
- `trace_call_path` MCP tool and `codesage trace <from> <to>` CLI: shortest call chain between two symbols, with the call site of each hop. Walks call, instantiation and route-handler edges only: a type hint or an import is not a call. `--max-depth` bounds the search (capped at 6 over MCP); an unfound result reports whether it stopped at that bound.
- `search` and `find_symbol` annotate an empty result with `_meta.coverage`: indexed file count and per-language breakdown. A language missing from the breakdown was never indexed, which an empty result alone cannot tell you.
- `find_references` rows can carry kind `import_binding`: the symbol an import introduces (`Foo`), alongside the `import` row naming the module (`./foo.js`). Covers re-exports, CommonJS destructuring with aliases, and a barrel unwrapping symbols off a value (`const { Foo } = axios`). Needs `codesage index --full`.

### Changed
- `search` drops the leading namespace components of a `::`- or `\`-qualified query name instead of OR-joining them. `Illuminate\Routing\Router` no longer lets two namespace terms outvote the class. A lowercase tail (`ModuleRef::create`) keeps its prefix. Dotted names are unchanged.
- `search` ranks the current major-version tree above older ones when a package ships several side by side (`v3/` next to `v4/`), unless the query itself names a version. Disable with `CODESAGE_VERSION_DEMOTE=0`.
- `search` demotes declaration headers in C projects so the implementing `.c` file outranks them; C++ headers, which are frequently the implementation, are untouched, and `-inl.h` headers are exempt.
- `search` demotes test and benchmark files that C and C++ keep as siblings (`*_test.cc`, `*_benchmark.cc`, `*_test.h`), which previously escaped the test penalty and took rank 1 on library queries. They also stop skewing git co-change coupling.
- `search` applies path penalties after cross-encoder reranking rather than before. Blending previously restored about 60% of every penalty on natural-language queries.
- `CODESAGE_HYBRID=always|never` forces or disables BM25+RRF fusion for ablation. Default keeps the rare-literal gate.
- `CODESAGE_STEM_MATCH_BOOST=1` boosts a result whose filename stem is named by an identifier-shaped query token. Off by default; it measured as noise overall (+0.001), though Rust gained 0.008.
- `CODESAGE_FUSED_RERANK=1` reranks BM25-fused queries at a reduced blend weight instead of skipping the cross-encoder. Off by default; it measured net-negative on the semble corpus.
- The daemon log reports the connected count, silence duration, and per-connection idle ceiling when it stays alive only for connected but silent clients.
- `assess_risk` no longer reports a test gap when a test file reaches the file within two reverse-dependency hops; the note names the three checks that ran (sibling convention, co-change history, dependency hops) instead of asserting the file is untested, and a file reached only indirectly gets a note naming the test and its hop distance.

### Fixed
- `codesage search` no longer aborts with exit 134 after printing results. Teardown ran ONNX Runtime's C++ static destructors, which intermittently corrupt the heap; the process now exits without walking the atexit table. Reproduced at 2/100 under concurrent load before the fix, 0/100 after.
- `impact_analysis` reports dependents for symbols referenced by their short name, such as a PHP base class inherited within its own namespace; one with 30 subclasses previously reported zero. `assess_risk` blast-radius and test-gap terms read the same traversal.
- `impact_analysis` finds JavaScript and TypeScript dependents that import a symbol and use it as `Foo.staticMethod()`, `x instanceof Foo`, or `obj.Foo = Foo`. Previously only the module specifier was recorded and those files dropped out. On axios, mean recall rose from 0.37 to 0.66 at precision 0.85.
- `impact_analysis` resolves JavaScript, TypeScript and C/C++ imports written as file paths (`./headers.js`, `dir/foo.h`). Previously only Rust-style `::` paths matched: in axios, `AxiosError` reported 0 dependents instead of 23. `assess_risk` blast radius and `export_context` callers read the same resolution.
- `impact_analysis --symbol` accepts a bare name whose definitions all share one qualified name, instead of failing with `qualify with one of: Foo, Foo`. Distinct qualified names still require disambiguation.
- Capped ranked results break ties on a stable secondary key and repeat identically for an unchanged query: `impact_analysis`, `find_similar`, hybrid `search` fusion, co-changers, top-churn candidates, BM25 candidates, and paginated full-scan search.
- A client that connects to the daemon but never completes the MCP `initialize` handshake is dropped after `CODESAGE_CLIENT_IDLE_MAX_SECS` instead of holding an active-client slot indefinitely and suppressing the daemon idle backstop.
- The staleness banner now covers file paths it previously skipped: `review_rehearsal` patch lists, `list_dependencies` `imported_by`, `recommend_tests` `primary`, and the nested cycle arrays in `session_end`.
- Laravel route URIs: array-options group prefixes (`Route::group(['prefix' => 'admin'], ...)`) are applied, nested group prefixes compose, and a root route maps to `/` instead of an empty URI.

## [0.18.0] - 2026-07-20

### Added
- `codesage index --no-features` skips the feature-mapping stage.
- `codesage status --json` and `codesage export --json`.
- `codesage doctor` warns when installed git hooks invoke a codesage binary that is missing or not executable, and distinguishes a foreign (non-codesage) hook from a missing one.
- Schema migration 0013 removes duplicate symbol, reference, and fingerprint rows and adds unique indexes that reject future duplicates.
- `codesage cleanup` checks free disk space before VACUUM and fails up front with a clear message instead of mid-operation.

### Changed
- `codesage index` skips feature mapping when an incremental pass changed no source files or build manifests. Full indexes and `codesage map` always remap, and a partial mapper failure leaves the next run to remap.
- Git hooks append to `.codesage/hooks.log` (truncated past 1 MiB) instead of discarding output, and run the index and git-index passes independently instead of short-circuiting.
- Every MCP tool's outputSchema declares the optional `_meta` envelope (truncation, staleness); `find_coupling`, `export_context`, and `feature_bundle` descriptions document the structured `found` field.
- Daemon shutdown waits up to 5 seconds for in-flight MCP requests to finish before exiting.
- `search` applies every requested language filter to BM25-fused candidates, and near-tied results keep their ranking instead of being reshuffled by symbol boosts.
- Feature mappers honor gitignore and exclude patterns in directory scans, cap file reads at 1 MiB, and share one test-file definition across languages.
- Pre-commit leak patterns cover Anthropic, OpenAI, Google, Hugging Face, npm, PyPI, and GitLab token shapes.

### Fixed
- Watcher: edited `.h` headers track the project's C/C++ dialect in both directions; renamed or deleted files are purged from the index instead of stranded; edit bursts and filesystem-event overflows trigger one cooldown-respecting catch-up reindex instead of repeated full passes; a malformed `config.toml` skips the watcher with a warning instead of silently dropping `exclude_patterns`.
- The daemon no longer recreates a deleted `.codesage/index.db` as an empty index; reads report the project as not onboarded.
- `codesage mcp` waits for a slow daemon cold-start (up to 15 seconds while the child process is alive) instead of failing at 5 seconds and orphaning it.
- `.phpt` files under a feature's declared test directory attach to C/C++ PHP-extension feature slices, and when the per-feature test cap fills, the slice's own language wins.
- `session_end` tolerates small backwards clock steps instead of failing until wall time catches up.
- A corrupted cached model artifact is evicted and re-downloaded once before failing closed.

### Security
- Git hooks refuse to write through a symlinked or non-regular `.codesage/hooks.log`.
- Model-cache eviction deletes blob targets only inside the Hugging Face cache; an escaping symlink loses just the link.

## [0.17.0] - 2026-07-17

### Added
- `/codesage-review` adds `--focus all|product` and `--max-verify-findings`; product focus skips test-suite, `bench/`, and `scripts/` slices while full coverage remains the default. `/codesage-revalidate` gains `--max-verify-findings` and runs new regression findings through the same adversarial verifier.

### Changed
- `feature_bundle` reserves up to two existing `related` slots for requested caller/callee chunks before backfilling tests and context, keeping the response limit unchanged.
- `/codesage-review` ranks slices by maximum owned-file risk, sends slim feature-local priors and precomputed batch risk to reviewers, targets large files by hot symbols, and verifies new findings once per feature.
- Required `/codesage-review` and `/codesage-revalidate` responses to cover a deterministic entry/changed/risk-ranked file set before findings merge.

### Fixed
- Review findings now use deterministic evidence validation, identity matching, content-based freshness, feature metadata persistence, atomic merges, and transition-only history; revalidation no longer marks an omitted open finding fixed.
- Fixed review evidence validation for short exact two-line code blocks, full ±15-line block bounds, and unrelated returned finding IDs; evidence blocks now also match across blank source lines.
- Review-mode merges reopen an evidence-matched `fixed` finding instead of silently absorbing it; revalidation drops rediscovered untargeted findings as `out_of_scope` instead of failing the whole feature, and no longer advances slice freshness.
- Review freshness fingerprints bind to the run's category/severity/focus scope and dispatch-time content; coverage plans drop deleted files and include changed context/test files; findings documents persist `trust_boundaries`.
- `/codesage-review` anchors all state paths at the project root, exempts an explicit `--feature` from the freshness skip, raises feature discovery to 500 slices with a truncation warning, and fails a deep-mode feature when a lens response reports an error.
- Release automation keeps the Codex plugin, Claude plugin, and Claude marketplace versions aligned with the workspace version, and refreshes both local plugin installs before pushing.

## [0.16.0] - 2026-07-12

### Added
- Added a `codesage-retrieval` skill (loaded by both Claude Code and Codex) that routes retrieval, risk, and test-selection queries through CodeSage, packaged as a repo-local Codex marketplace that reuses the global MCP registration.

### Changed
- Rationale-comment extraction (`WHY:` / `NOTE:` / `IMPORTANT:` / `TODO` markers surfaced on `find_symbol` / `export_context`) now covers C, C++, Go, and PHP in addition to Rust and Python; PHP `/** */` docblocks (marker on an interior line), `#` line comments, and `#[...]` attributes between docblock and definition are handled.

## [0.15.0] - 2026-07-09

### Added
- `/codesage-review` gains `--deep` (multi-lens reviewers on high-risk slices), `--no-verify`, `--model`, and `--verify-model`; new findings pass an adversarial verification stage (new `codesage-finding-verifier` agent) by default.
- `CODESAGE_HF_DOWNLOAD_TIMEOUT_SECS` bounds Hugging Face artifact downloads during model load.

### Changed
- Upgrade the `rmcp` MCP SDK to 2.x (MCP 2025-11-25 spec model types).
- `/codesage-review` / `/codesage-revalidate` drop findings whose quoted evidence doesn't match the cited file, compute `finding_id`s orchestrator-side with fuzzy prior-matching (IDs survive model/wording changes and small code motion), repair unparseable reviewer JSON before erroring a feature, and pass a last-reviewed base SHA so re-reviews focus on the diff.
- `codesage-feature-reviewer` agent: explicit review procedure (trust-boundary tracing, error-path walks, self-audit), contract lookups via `find_symbol` outside the slice, risk-scaled read depth, lens mode, and severity calibration anchors.
- `assess_risk` returns `found: false` for paths absent from both the structural and git-history indexes; `assess_risk_diff` returns `empty_input: true` with a note for empty file lists.
- MCP tools cap large limits, depth, and file-path lists instead of accepting unbounded request sizes.
- MCP `session_start` returns a compact summary plus `snapshot_path`; the full file list remains persisted in `.codesage/sessions/<session_id>.json`.
- `find-symbol --kind` and `find-references --kind` reject unknown values instead of running unfiltered.

### Fixed
- The filesystem watcher retries structural/semantic reindexes and removals on a transient busy/locked database instead of dropping the edit, gives up on removals after repeated hard failures so it can still idle out, removes stale rows for empty files, and no longer deletes semantic chunks before a replacement embedding succeeds.
- `review_rehearsal` includes high-risk files preserved inside `assess_risk_diff.clustered_directories[].top_files`.
- `list_dependencies` reports `found: false` with a note for paths absent from the structural index.
- `find_similar` MCP params accept `min_jaccard` as a JSON string number, rejecting non-finite values (`nan`/`inf`) that would silently zero results.
- `assess_risk_diff`, `assess_risk_batch`, and `recommend_tests` MCP calls reject empty `file_paths` instead of returning successful empty payloads.
- `search` no longer creates a table on the query path when the BM25 FTS sidecar is missing, so it works against a read-only index.
- `impact_analysis` deduplicates traversal by file, qualified name, and line instead of qualified name alone.
- `search` applies every requested language filter to BM25-fused rows.
- Feature mapping and upserts no longer leave partial feature, route-handler, or trust-boundary state when a run fails mid-pass.
- A failed vec-table drop or schema migration rolls back cleanly instead of leaving a half-migrated database.

### Security
- `.codesage` directories and `index.db` sidecars are created with private Unix permissions; MCP stale-file checks refuse indexed paths that escape the project root.
- File discovery skips paths that cannot be made project-relative instead of storing absolute/out-of-root paths.
- Allowlisted embedding and reranker model artifacts are pinned by Hugging Face revision and sha256 before loading tokenizer or ONNX bytes.
- Embedding batch size is capped at 256 from config, environment, and CLI overrides.
- Bump `crossbeam-epoch` to 0.9.20, clearing RUSTSEC-2026-0204 (invalid pointer dereference in `fmt::Pointer`).

## [0.14.0] - 2026-07-02

### Added
- MCP tools advertise `readOnlyHint` / `openWorldHint: false`; `session_start` / `session_end` set `readOnlyHint: false`.
- `--lock-wait <secs>` on `codesage index` and `git-index`; installed hooks pass `--lock-wait 60`. Rerun `codesage install-hooks` to refresh existing hooks.
- `found` boolean on `export_context`, `feature_bundle`, and `find_coupling` results.
- Migration runner refuses to open an index carrying an unknown `breaking_`-prefixed migration.

### Changed
- Parser captures Rust grouped/glob/renamed `use`, PHP group-use, and Python relative imports as import edges; import-cycle detection, `assess_risk`, and trust boundaries now see them.
- Parser captures TypeScript abstract classes, JS/TS generators and top-level `var`, JS/TS re-exports / `extends` / `new`, Rust trait method signatures, Go package-level `var`, C double-pointer returns, and Java enum constants.
- `assess_risk` / `codesage risk` give structure-aware cycle-breaking guidance (ring: lowest-weight break edge; hub: top decoupling targets).
- CLI `--json` for `find-symbol` / `find-references` / `search` / `similar` wraps results in `{"results": [...]}`.
- MCP `kind` / `language` filter params are typed enums; an unknown value errors instead of returning unfiltered results.
- The daemon reloads `.codesage/config.toml` per project on change without `codesage daemon stop`.
- Search: BM25-fused scores rescale onto the semantic span; reranking skipped only when fusion contributed; single English words don't take the identifier rerank weight.
- MCP budget truncation preserves `assess_risk_diff.files` and records dropped entries in `_meta.dropped_files`.
- `codesage doctor` fails a non-allowlisted model or reranker, naming `CODESAGE_ALLOW_ANY_MODEL`.
- `codesage export --format` rejects an unknown value instead of rendering markdown.
- `codesage cleanup` reports failed vec-table drops and exits non-zero when any drop fails.
- `codesage watch run` resolves the project root by walking up, matching `watch status` / `stop` / `start`.

### Fixed
- Chunk `end_line` no longer counts the chunk's trailing newline, fixing symbol misattribution at chunk boundaries.
- The filesystem watcher retains and retries reindex / removal work under index-lock contention, cancels a pending removal when a file is re-created, respawns after a panic, avoids duplicate spawns, and no longer pins pooled models against idle eviction.
- A structural-only reindex no longer leaves a deleted file's chunks, FTS rows, or feature refs in the index; `remove_file` purges them.
- Non-Linux daemon startup no longer SIGTERMs a recycled pid; siblings are validated against their own socket.
- `assess_risk` / `review_rehearsal` flag Python `os.system` / `os.popen` / `os.exec` / `os.spawn` / `pty.spawn` as process-exec; `<system_error>` no longer tags C++ as process-exec.
- Feature mapper: Laravel `prefix()->group()` inner routes inherit the prefix; `#` in a CMake string no longer truncates targets; Rust workspace-member bins stay out of library slices; Next.js pages-router skips `_app` / `_document` / `middleware`; crates monorepo members don't cross-attach sibling tests.
- `codesage overview` / `project_overview` surface a query error instead of a false zero-risk result.
- Drift detection classifies a commit-less repository as never-indexed, not "not a git repository".

### Security
- Embedding/reranker model names from repo config are allowlisted before download or load; `CODESAGE_ALLOW_ANY_MODEL=1` overrides.
- The leak-check pre-commit hook is opt-in via `codesage install-hooks --with-leak-check`, not auto-installed.
- `scripts/leak-check.sh` scans staged files with non-ASCII names instead of reading them as empty.
- `codesage install` writes agent MCP configs atomically (temp file + rename).
- The release workflow passes tag values through the environment, not shell interpolation.

## [0.13.0] - 2026-06-22

### Added
- `find_similar` MCP tool and `codesage similar <name>` CLI command: near-clone detection for functions/methods via MinHash over AST structure (identifiers and literals ignored), ranked by Jaccard similarity. Test files are excluded; tune `--min-jaccard`. Requires a reindex (`codesage index`) to populate fingerprints (schema migration `0012_symbol_fingerprints`).
- Rust `find_references` now captures method calls (`obj.method()`) and `impl Trait for Type` edges (trait as inheritance, type as type_hint).
- PHP `find_references` now emits `type_hint` references for parameter, constructor-promoted-property, and return type hints; the same signal feeds `assess_risk` trust-boundary derivation.
- PHP `find_symbol` now resolves enum cases (PHP 8.1 `case Hearts;`) as constants.

### Changed
- `codesage init` writes a committed `.codesage/.gitignore` (instead of a per-clone `.git/info/exclude` entry) so index/session/review state stays out of version control for every teammate, including plugin-onboarded ones.
- `search` caps the KNN + reranker candidate pool on deep pagination, so a large `offset` no longer balloons cross-encoder work (pages past the cap return fewer results).

### Fixed
- `impact_analysis` / `assess_risk` reverse-dependency resolution is now import-aware: a reference to an unqualified name is attributed only to the definition the caller imports, not to every same-named definition. Deflates inflated `dependent_files` blast radius for common names (framework lifecycle methods, shared utilities, trait-method implementations).
- Import-aware resolution now also keeps same-file callers: a call to a name defined both locally and elsewhere resolves to the local definition (which has no import edge) instead of being dropped, so same-file callers are no longer lost from `impact_analysis` / `find_references`.
- `find_similar` fingerprinting no longer recurses per AST depth; a pathologically deep source file can't overflow an indexer worker stack and abort `codesage index`.
- PHP `find_references` no longer double-counts in-class trait uses (`use SomeTrait;`) as both an import and a trait_use.
- `session_start` / `project_overview` top-risk scoring no longer runs a reverse-dependency BFS over every file; on large repos it scores the highest-churn candidates, bounding session-start latency.
- `impact_analysis` bounds per-level fan-out, so a symbol referenced by hundreds of files can no longer make traversal unbounded.
- Feature mapper: PSR-4 namespaces mapping to multiple directories now register every directory; Rust workspace glob members (`libs/*`) outside `crates/` are mapped instead of dropped; php-src `#elif`/`#else` branches under `#if 0` are no longer blanked (their symbols were lost).
- `FileCategory::classify` recognizes `./`-prefixed relative paths, so test/config files passed with a leading `./` are categorized correctly.
- MCP tool schemas no longer advertise schemars' non-standard numeric `format` values (`uint32`, `uint`, `float`, …), so strict clients (e.g. opencode) stop logging "unknown format" warnings; unsigned params keep their `minimum: 0` constraint.

## [0.12.0] - 2026-06-13

### Added
- The MCP daemon evicts pooled embedder/reranker models after they sit unused (default 15 min, `CODESAGE_MODEL_IDLE_SECS`, `0` disables), freeing their GPU VRAM and (via `malloc_trim`) some host memory while keeping the daemon and its client connections alive; the next query reloads them. The daemon now also spawns with `MALLOC_ARENA_MAX=2` unless overridden.

### Fixed
- The MCP daemon now reaps stale-version daemons sharing its runtime dir on startup, so a rebuilt or upgraded binary no longer leaves the old daemon pinning a second copy of the embedder + reranker in memory until the idle backstop fires.
- Structural/metadata commands (`status`, `risk`, `find-symbol`, …) no longer preload the ORT + CUDA stack at startup; only `search`/`index`/`export` and the `watch`/`daemon`/`mcp --direct` servers do. Avoids a CUDA-dlopen abort (exit 134) under restricted sandboxes and the wasted python probe on every structural command.

## [0.11.0] - 2026-06-12

### Added
- `project_overview` MCP tool and `codesage overview` CLI command: one-call project orientation (languages, structural+semantic freshness, feature summary by kind, top-risk files, trust-boundary clusters, per-language test conventions, sample entrypoints, suggested next calls).
- `review_rehearsal` MCP tool and `codesage rehearse` CLI command: predict severity-ranked review objections for a patch (missing tests, high-risk/blast-radius/fix-prone/hotspot files, import cycles, trust-boundary expansion, feature-test gaps, and `scope-spread` when a patch touches ≥4 unrelated feature areas) from `assess_risk_diff` + `recommend_tests` + drift + feature mapping. High-risk objections list the file's hottest symbols. CLI falls back to working-tree changes vs HEAD when no files are given.

### Changed
- `impact_analysis` gains opt-in `include_forward` (forward dependencies), `include_siblings` (same-file symbols), `limit`, and `summary_only` controls; the result is now an object with `results` plus the requested extras (`codesage impact --forward --siblings --limit --summary-only`). Reading `.results` is unchanged.
- `find_references` now populates each reference's `from_symbol` with the enclosing caller symbol (null at file scope), and `impact_analysis` walks the call graph at symbol precision via that field instead of re-deriving callers from line numbers. Requires a reindex (`codesage index --full`) to backfill existing projects.
- Live filesystem watcher: the daemon auto-starts a per-project watcher on first tool call that reindexes (structural + semantic) on edit, debounced (default 1s, `REINDEX_DEBOUNCE`), reusing the daemon's pooled embedder. Honors `.gitignore` and `[index].exclude_patterns` and skips ignored top-level trees (`target/`, `.git/`, `node_modules/`) from the watch set. On by default; disable with `[index] watch = false` or `CODESAGE_WATCH=0`. Self-exits after idle (`CODESAGE_WATCH_IDLE_SECS`, default 1800; `0` disables).
- `codesage watch run|status|stop|start [project]` to manually control the live watcher (`run` is a foreground instance with its own embedder).

### Fixed
- CUDA verification now fails when neither cuDNN nor cuBLAS is loaded after GPU session creation.
- `recommend_tests` now finds primary sibling tests from the structural file index, independent of git-history rows.
- CMake `target_sources` feature mapping no longer records later `PUBLIC` / `INTERFACE` scope keywords as owned files.
- CMake `add_executable` / `add_library` feature mapping no longer records option keywords (`WIN32`, `MACOSX_BUNDLE`, `EXCLUDE_FROM_ALL`) as owned files.
- The live watcher now applies nested `.gitignore` files consistently with indexing discovery.

## [0.10.0] - 2026-06-11

### Added
- Add `codesage index --batch-size <N>` to override embedding batch size.
- Add target, acceleration, and embedding-device details to `codesage --version`.
- Add CoreML embedding and reranker support on Apple Silicon via `device = "coreml"`.
- Add `codesage index --verbose` for per-phase indexing progress.
- Add stale-file metadata to MCP responses via `_meta.stale_files`.
- Add tree-sitter query validation to `codesage doctor`.
- Add `codesage install` / `codesage uninstall` support for Codex and opencode.
- Add default project injection with `codesage mcp --project <root>`.
- Add optional line numbers to `export_context` and `feature_bundle`.
- Add repo-size-based token budgets for `export_context` and `feature_bundle`.
- Add Laravel route-handler references for `impact_analysis` and `find_references`.

### Changed
- Default Apple embedding batch size is now 10.
- macOS builds now link ONNX Runtime with CoreML support at compile time.
- The MCP daemon now exits after 30 minutes without clients; set `CODESAGE_DAEMON_IDLE_TIMEOUT_SECS=0` to keep it alive.
- Semantic indexing now writes changed files in bounded batches and reports structural and semantic failures separately.
- MCP tool handlers now run off the async runtime worker threads.

### Fixed
- `codesage cleanup` no longer treats every vec table as orphaned when the active semantic table is missing.
- `codesage cleanup --dry-run` no longer loads the embedder.
- `codesage mcp --project`, `codesage install`, and `codesage install-hooks` reject non-UTF-8 paths instead of writing lossy values.
- `codesage index` now prunes excluded directories, skips unreadable or deleted files, and fails when trust-boundary backfill fails.
- Chunk merging and overlap now respect `chunk_size`.
- `impact_analysis` rejects ambiguous bare symbols; callee export prefers imported symbols over homonyms.
- Parser extraction now handles PHP multi-namespace files, Java nested types, and nested functions with correct qualified names and kinds.
- Feature mapping now drops excluded files before trust-boundary aggregation, deduplicates entry files, includes Rust library files under `src/`, and ignores disabled PHP extension macros.
- `list_features` tag filters now escape SQL `LIKE` metacharacters.
- `serde_json` imports now map to the `serialization` trust boundary.
- `list_dependencies` now reports reverse file importers.
- `ReferenceKind` JSON now uses snake_case names and still accepts the legacy spellings.
- `--version` handling no longer intercepts subcommand arguments or panics on non-UTF-8 argv.
- `codesage init` rejects a non-directory `.codesage` path.
- `CODESAGE_NVIDIA_LIBS` can point directly at CUDA library directories.
- Unknown `device` values are rejected instead of falling back to CPU.
- Search ranking no longer promotes weak matches with negative KNN scores.
- Reranker score extraction handles rank-1 logits and malformed tensor lengths without panicking.
- Custom embedding models with already-pooled ONNX output now fail with an actionable error.
- MCP tool panics now return errors instead of hanging clients.
- MCP semantic tools now fail on malformed project config instead of creating a default semantic table.
- The MCP daemon survives transient `accept()` errors.
- `codesage daemon status` and `codesage daemon stop` can find daemons from previous builds.
- `codesage daemon status` and `codesage daemon stop` use a stable `/tmp/codesage-$UID` fallback across `TMPDIR` changes.
- `session-start` and `session-end` validate snapshot paths and loaded session IDs.
- `session-end` flushes its report before exiting nonzero.
- `codesage map` now takes the project index lock.
- Generated git hooks shell-quote the `codesage` binary path.

### Security
- `codesage daemon status` and `codesage daemon stop` validate runtime dirs and pid identity before trusting pid files.
- `codesage daemon` refuses a symlinked or foreign-owned `/tmp/codesage-$UID` runtime dir.
- Non-Linux `codesage daemon status` / `stop` no longer trust a stale pid unless the daemon socket is reachable.
- `list_features --since` and MCP `since` reject option-like git refs.

## [0.9.0] - 2026-06-01

### Added
- **Django URL route feature slices.** New `django-route` / `FeatureKind::Route` seed source. The Python mapper now scans `.py` files that import from `django.urls` / `django.conf.urls` and declare a `urlpatterns = [...]` list for `path()`, `re_path()`, and legacy `url()` entries, emitting one `route` feature per distinct normalized URL. `path()` converter prefixes are stripped (`<int:year>` → `<year>`); `re_path()` / `url()` regexes are normalized (drop `^`/`$` anchors, rewrite `(?P<name>…)` named groups to `<name>`, unescape `\/` and `\.`). The view symbol is resolved onto `entry_symbol` where possible (`views.home` → `home`, `ArticleList.as_view()` → `ArticleList`). Tags are `[python, framework:django, route]`. Consistent with the existing Flask / FastAPI conservatism: `include(...)` mounts are NOT expanded (the child URLConf contributes its own routes without the parent prefix) and non-literal route patterns are skipped. Ports clawpatch's Django route mapping (`python.ts` `djangoRouteSeeds`). Closes the most common Python web framework gap, since Flask + FastAPI shipped in 0.7.x. Four regression tests cover `path()` routes with converter stripping, `re_path()` regex normalization, class-based `as_view()` symbols with `include()` skipped, and the django-import gate.
- **`auth-sensitive` tag on shape-flagged route slices.** Route seeds whose shape suggests a privileged or state-changing surface now carry an `auth-sensitive` tag: the HTTP method is anything other than `GET`/`HEAD`, or a path segment is exactly `admin` / `auth` / `login` / `token` (segment-exact and case-insensitive, so `/authors` does not match). Applied across all route mappers: Flask, FastAPI, Django (path-shape only, no verb at the URL layer), and the Node Express/Fastify/Hono server routes. Surfaces a route-shape heuristic for humans and agents reviewing a slice; filter with `list_features --tag auth-sensitive`. Ported from clawpatch's per-route trust-boundary heuristic, but deliberately demoted to a free-form tag: CodeSage's trust-boundary model stays single-sourced from parsed imports/references (`trust_boundary_rules.rs`), so a file never shows a boundary it didn't earn from a real include/call. `route_is_auth_sensitive` lives in the shared mapper module with three unit tests (method, path-segment, empty-method path-only).
- **CUDA support: `.cu` / `.cuh` indexing, target detection, and concurrency boundary.** `.cu` / `.cuh` files are now recognized by language detection (mapped to C++, parsed with the tree-sitter-cpp grammar), so they enter the structural index and show up in `search` / `find_symbol` / `find_references`, where previously they were skipped entirely. They're deliberately kept out of the C++ `.h`-dialect signal, so a C project carrying a stray `.cu` file doesn't have its `.h` headers re-routed to C++. In the C/C++ mapper, CMake `cuda_add_executable` / `cuda_add_library` (legacy FindCUDA macros) are parsed alongside `add_executable` / `add_library`, and any target, however declared, that pulls in a `.cu` / `.cuh` source is tagged `cuda`; standalone `.cu` files with a top-level `main()` get the tag too. Filter with `list_features --tag cuda`. The security signal is reference-derived, not seed-set: CUDA headers (`cuda.h`, `cuda_runtime.h`, `cuda_runtime_api.h`, `device_launch_parameters.h`) are added to the C trust-boundary rules as a `concurrency` boundary (inherited by C++), so any indexed file that includes them (now including `.cu`/`.cuh` themselves) surfaces `concurrency` in `assess_risk` through the normal per-file derivation. Ports clawpatch's CUDA mapper support (`c-cpp.ts`, commit `35497e9`). Eight regression tests: four in the mapper (`cuda_add_executable`, plain `add_executable` with a `.cu` source, standalone `.cu` main, non-CUDA negative), two in language detection (`.cu`/`.cuh` → C++, and the no-`.h`-reroute guard), and one each for the CUDA-header→concurrency derivation and the boundary-rule table.
- **`--since <ref>` on `features-list` (CLI) and `since` on `list_features` (MCP).** Restricts the feature list to slices whose entry, owned, or context files changed since a git ref, via `git diff --name-only --relative <ref>...HEAD` (three-dot merge-base form: "what HEAD changed since it branched from <ref>"). Lets an agent scope the feature surface to a diff (e.g. review only the slices a branch touched). The entry file counts because for many slices (Rust crates, route handlers, C `main()` binaries) the entrypoint is itself the source file, recorded only with the `Entry` role; test-role siblings are excluded so an unchanged slice doesn't surface on a neighbouring test edit. Unknown refs error out rather than silently returning nothing. When combined with a result limit, the diff intersection runs before the cap so the limit isn't consumed by features the filter would have dropped. New `codesage_graph::changed_files_since` helper wraps the git call, mirroring clawpatch's `changedFilesSince`.
- **Qualified-name boost on `search`, opt-in via `CODESAGE_QUALIFIED_NAME_BOOST=1`.** New `apply_qualified_name_boost` stage runs after symbol annotation and applies a ×2.0 multiplicative boost to chunks whose annotated symbol qualified-name matches a query-derived identifier token. Different from the existing additive `apply_symbol_boost` (which matches tokens against raw chunk content) in two ways: this one matches against the chunk's overlapping *symbols'* qualified-names, and the boost is multiplicative rather than additive. An anti-trigger filter (39 tokens covering Rust trait methods, common accessors, common verbs that double as method names) suppresses the boost when the matching segment is the qualified-name's leaf (e.g. query `default` matching `Mode::default` doesn't fire). Validated across three rounds: a 15-case smoke (1 win / 0 losses after the anti-trigger filter) and a 138-query / 7-repo semble subset (net wash on miss rate and recall@10, modest mean-first-hit improvement, strong corpus-dependent split: wins on heavily-typed framework code like monolog and laravel-framework, losses on lighter library code where NL query tokens false-positive on unrelated qualified-names). Default-off because the lift isn't reliable enough across corpora to be everyone's default; opt-in for users whose corpus profile aligns with the wins. Full validation reports at `notes/20260526-search-lift-ab-report-round2.md` and `notes/20260527-search-lift-ab-report-round3.md`. Ports half of code-review-graph commit `c04af36`; the companion change (identifier word-split injected into embedded text at index time, requiring a re-embed pass) is deferred to a future session with GPU time budgeted.

### Fixed
- **CMake test-target classification respects target-name precedence.** `is_cmake_test_executable` was using pure OR logic (`target name matches test pattern OR any source matches test path`), so a regular binary like `add_executable(app src/main.c src/test_mode.c)` flipped to `cmake-test` / TestSuite because the helper source `test_mode.c` matched the test-path heuristic, even though the target name "app" is clearly not a test. Now target-name match wins outright; source-pattern match alone (with a neutral target name) only flips the classification when *every* compilable source matches the test heuristic. Header-only target lists fall through to the regular binary path. Mirrors clawpatch commit `de82d0a` and the §2.13 audit memo. Four regression tests cover the test-helper-doesn't-flip case, name-takes-precedence, all-sources-test-shaped, and the header-only no-compilable-sources guard.
- **Automake `$(srcdir)` source-directory variable expansion.** `bin_PROGRAMS` / `lib_LTLIBRARIES` source lists containing `$(srcdir)/foo.c` or `${srcdir}/bar.cpp` previously fell through to `prefix_dir` verbatim, producing broken paths like `subdir/$(srcdir)/foo.c` in `entry_path` and `owned_files`. New `expand_automake_vars` helper strips `$(srcdir)/` and `${srcdir}/` to the empty prefix (the value the makefile's own directory implicitly contributes, which the existing `prefix_dir(makefile_dir, ...)` pipeline already adds). `$(top_srcdir)` and `$(top_builddir)` references are left verbatim; handling them correctly would require subtracting the makefile-dir prefix that gets re-added downstream, work not worth doing until a real user case demands it. User-defined macros (`$(SOURCES)/foo.c`) also stay verbatim. Mirrors clawpatch commit `39a2545`. Five new regression tests cover the strip, the top-srcdir leave-alone, unknown-vars passthrough, plain-path passthrough, and a Makefile.am-in-subdir integration test that verifies `$(srcdir)/thing.c` lands at `subdir/thing.c` end-to-end.
- **CMake `${PROJECT_NAME}` target-name resolution.** `add_executable(${PROJECT_NAME} src/main.c)` / `add_library(${PROJECT_NAME} ...)` were previously skipped because the literal `${PROJECT_NAME}` failed `is_valid_target_name` (which rejects any token containing `$`). New `cmake_project_name` helper pre-scans the CMakeLists.txt body for `project(NAME ...)` calls (last call wins per CMake semantics) and `resolve_cmake_target_name` substitutes `${PROJECT_NAME}` and `${CMAKE_PROJECT_NAME}` with the captured name before the validity check. When no `project()` call exists, the unresolved variable still fails validity and the target is dropped (the existing behavior, but no longer false-dropping the common case. Applied to `add_executable`, `add_library`, and `target_sources` so late-bound sources attach to the resolved target. Mirrors clawpatch commit `8550604`. Four new regression tests cover last-project-wins, absent-project-stays-unresolved, canonical+CMake-namespaced variants, and an integration test that exercises the full mapper pipeline on `project(myapp)` + `add_executable(${PROJECT_NAME} src/main.c)`.
- **MCP daemon runtime-dir fallback treats empty env vars as unset.** The wiki-documented WSL2 workaround for the set-but-unusable `/run/user/$UID` trap injects `XDG_RUNTIME_DIR=""` in the client's MCP env so the shim falls through to `/tmp/codesage-$UID`. The fallback in `default_runtime_dir` was reading both `CODESAGE_DAEMON_RUNTIME_DIR` and `XDG_RUNTIME_DIR` via `std::env::var_os`, which returns `Some("")` for set-but-empty vars rather than `None`. The empty string then collapsed to a relative `codesage/` runtime dir that the daemon tried to create next to whatever the shim's cwd happened to be at spawn, silently littering arbitrary directories with `codesage/mcp-<version>-<hash>.{sock,pid,lock,log}` when cwd was writable, and surfacing `Failed to connect` for directories where it wasn't. Both env reads now treat an empty value as unset so the documented workaround behaves the way the wiki promised; the `/tmp/codesage-$UID` fallback also kicks in for any client that explicitly blanks the var. Regression test in `crates/cli/src/daemon.rs` asserts the resolved path is absolute and rooted under `std::env::temp_dir()` when both vars are empty.
- **Reranker model loading matches the embedder's path.** `Reranker::new` and `Embedder::new` now share one `load_onnx_session` loader (an internal dedup), which closes two reranker-only gaps: the reranker now fetches the optional `onnx/model.onnx_data` external-weights sidecar, so a >2 GB cross-encoder no longer fails at session commit, and, when `device = "gpu"` is configured on a binary built without the `cuda` feature, it fails fast *before* downloading the model instead of after. No config or API change.

## [0.8.1] - 2026-05-20

### Added
- **React component feature slices.** New `react-component` / `FeatureKind::Library` seed source, one feature per `.tsx` / `.jsx` file under conventional component dirs (`src/pages`, `src/components`, top-level `components/`) of every package that declares a React dependency. Capped at 100 components per package. Stories / `.storybook/` / fixtures / `testdata/` / `.d.ts` / `.test.tsx` / `.spec.tsx` files are excluded. Files already owned by a `react-router-route`, `next-app-route`, `next-app-page`, or `next-pages-route` seed are skipped so a route declaration file doesn't double-emit. Gives `find_feature("src/components/Button.tsx")` an answer (previously returned nothing for unrouted components) and `feature_bundle` a single-component target for review. Ports clawpatch react.ts `componentSeeds` (commit af0ad0e). Component name is derived from the basename stem; tags are `[language, "react", "react-component"]`. Five new regression tests cover: per-file emission across both `src/pages` and `src/components`; stories / tests / .d.ts / __stories__ / fixtures exclusion; route-owned file deduplication via the shared exclusion set; the no-React-dependency gate; and the 100-per-package cap enforced at the file walker.

### Changed
- **CMake test-executable classification.** `add_executable(target …)` where the target name matches `(^|[_-])tests?$` (case-insensitive) OR any source path matches the conventional C/C++ test pattern now emits a `cmake-test` / `FeatureKind::TestSuite` seed instead of `cmake-bin` / `CliCommand`. So `add_executable(foo_tests test_main.cpp)` lands in `recommend_tests` (and stays out of `list_features --kind cli-command`) rather than being recorded as a shippable binary. Ported from clawpatch commit f21b76c. Test-path detection uses a self-contained `is_c_or_cpp_test_path` helper mirroring upstream's `isCOrCppTestPath`: under `tests/` / `test/` / `__tests__/`, basename prefix `test_` / `test-`, stem suffix `_tests` / `-test` (and plural), or `FooTest.cpp` / `BarTests.cc`. Four new regression tests cover name-based classification, source-path-only classification, the non-test negative case, and the helper's full pattern set.
- **Diagnostic on upstream C/C++ fix-storm (~25 commits since 2026-05-16):** audited the rest of clawpatch's C/C++ mapper churn against our Rust port. The headline rewrite (`cmakeCommandArgs` paren-depth scanner, clawpatch 162a6fe) is now ported (see the Fixed section below). Two categories remain not ported because they don't apply: (1) regex anchoring fixes (06a7f4a, 5eea752). Our Rust port already uses `(?m)^\s*` line anchors and is not vulnerable to the mid-line false-match the TS regex hit. (2) catastrophic-backtracking fixes (496232f). The Rust `regex` crate uses NFA-based matching with linear time guarantees and isn't subject to the backtracking pathology these commits address in the JS engine. Remaining upstream commits (deferred sources, Makefile.in comments, bracket comments, header-only drop, build-tree exclusion, c-main test-path skip) were already in our 0.8.0 port of clawpatch PR #26 and didn't need re-porting.
- **Flask / FastAPI route detection matured to upstream parity.** Both mappers (existing since 0.7.x) now handle four cases that previously silently dropped routes or attached the wrong metadata: (1) `@app.api_route('/x', methods=[…])` variadic decorators on FastAPI; (2) multi-line decorators whose argument list wraps across newlines, via paren-depth tracking instead of the prior single-line regex; (3) `methods=(…)` tuple and `methods={…}` set literals as alternatives to the previously-only-supported `methods=[…]` list; (4) stacked decorators between the route decorator and the handler `def` (e.g. `@app.get('/admin') / @auth_required / def admin_panel():`). The handler function name now lands on the seed's `entry_symbol`, so `find_feature` and `feature_bundle` return the actual handler in addition to the route; previously the field was `None` for every Python route. `api_route` without an explicit `methods=` kwarg is dropped rather than guessed at, since the method set is undeterminable. The regex-driven matcher is replaced with a line-based scanner. Eight new regression tests cover `api_route` expansion, multi-line decorators, tuple/set method containers, function-name capture for both frameworks, stacked decorators, and the `api_route`-without-`methods=` drop. `include_router(prefix=…)` mount prefixes are still NOT expanded. Upstream clawpatch's commit message claims this work, but the implementation doesn't.

### Fixed
- **CMake parser respects quoted args and bracket comments around `)`.** The previous regex used `[^)]*` to capture the source list, which terminated at the first `)` it saw, including `)` characters that legitimately live inside `"..."` quoted args (e.g., a vendored source named `"src/foo(v1).cpp"`) or inside `message("add_executable(...)")` / `message([[add_library(...)]])` documentation calls. Those bugs produced two failure modes: (a) truncated source lists where everything after the first stray `)` was silently lost, leaving `owned_files` with a half-token like `"src/foo(v1`; (b) phantom features when command-like text inside a string literal got picked up as a real declaration. Replaced the three `add_executable` / `add_library` / `target_sources` regexes with `cmake_command_args`, an explicit walker that tracks paren depth and skips over quoted strings (`"..."`, including `\X` escapes) and bracket arguments (`[[...]]`, `[=[...]=]`) so a `)` inside a string is treated as ordinary content. Word-splitting moved into `cmake_split_args`, which preserves quoted tokens as single words (so `"src/main file.cpp"` survives as one source path instead of splitting on the space) and applies CMake's `;` list-split rule only to unquoted words. Ports clawpatch commit 162a6fe. Six new regression tests cover string-embedded commands, bracket-arg-embedded commands, quoted paths with spaces, quoted paths containing `)`, library-type-keyword stripping (`SHARED` / `STATIC` etc. no longer leak as phantom sources), and direct unit tests for the walker primitives. The existing 23 C-mapper tests still pass unchanged.
- `install-hooks` and `doctor` no longer refuse repos where `core.hooksPath` is set to a path that already resolves to the default `<git_common>/hooks`. The redundant setting (seen on PHP-extension repos that share a config template) is treated as if unset instead of erroring out.

## [0.8.0] - 2026-05-17

### Added

- **Java as a supported language.** `.java` files now parse class, interface, enum, record, method, constructor, field, and `@interface` (annotation type) symbols plus method-call, `new` expression, inheritance, import, and annotation-usage references (`@Override`, `@Test`, `@Component`, including `@pkg.Foo` scoped forms). Multi-declarator fields (`String x, y, z;`) emit one symbol per declarator. Bumps the supported-language count from eight to nine.
- **Python rationale extraction.** `find_symbol` and `export_context` now populate `Symbol.rationale[]` for Python definitions whose attached `#` comment or leading docstring begins with one of the recognized markers (`WHY:`, `NOTE:`, `IMPORTANT:`, `FIXME:`, `HACK:`, `XXX:`, `TODO:`). Covers two attachment shapes: contiguous `#` line comments immediately above a `def` / `class` (one-line gap allowed, breaks on the first non-comment node) and the first `(string)` child of the body when it's a triple-quoted `"""..."""` / `'''...'''` docstring. Decorated defs are handled by anchoring the prev-sibling walk at the `decorated_definition` wrapper so `# TODO:` above `@app.route(...)` / `@property` / `@dataclass` / `@lru_cache` etc. still attaches; the walker also climbs from a class body's first method into the class header so comments tree-sitter parks at `class_definition` level still attach. Markers inside string literals (e.g., `s = "# TODO not a comment"`) do not trigger because the extractor reads tree-sitter `comment` nodes, not raw source.
- **Shared MCP daemon for `codesage mcp`.** The configured MCP entrypoint now starts as a stdio shim and proxies MCP JSON-RPC over a per-user Unix socket to one long-lived CodeSage daemon. Main sessions and subagents therefore share the same project cache plus embedding/reranker model pools instead of each `codesage mcp` process loading its own copy. The socket lives under `$CODESAGE_DAEMON_RUNTIME_DIR`, `$XDG_RUNTIME_DIR/codesage`, or `/tmp/codesage-$UID` with private permissions; the socket name includes the running binary's version and executable metadata so a freshly rebuilt binary does not attach to an older daemon. `codesage mcp --direct` preserves the previous in-process stdio server path for debugging, and `codesage daemon` runs the foreground daemon explicitly. HTTP/SSE remains intentionally out of scope.

- **Daemon management subcommands.** `codesage daemon status` prints the running daemon's pid, socket path, reachability, and log path (exit 1 when not running). `codesage daemon stop` sends SIGTERM and waits up to 10 s for clean shutdown. Both commands operate against the same per-binary daemon key the shim uses, so they apply to the right daemon without manual pid wrangling.

### Changed

- **MCP daemon hardening (review pass).** Concurrency, lifecycle, and operational fixes after the daemon's initial review. **Concurrency:** `search` / `export_context` no longer hold the embedder + reranker locks across SQL retrieval. Embedding runs under a tight lock, reranking acquires its own lock only when invoked, so concurrent agents on the same project interleave SQL work instead of serializing. Cold model loads serialize per model key (per-key `Mutex<Option<...>>`) so two concurrent first-callers can't both construct separate ORT / CUDA sessions. **Startup races:** daemon startup uses a bounded retry loop with PID-based lock liveness, so a dying spawner no longer strands subsequent shims, and the misleading "another starter still holds" error is replaced with explicit "did not become ready (lock holder alive) — see <log>" or transparent recovery when the holder is genuinely dead. `wait_for_socket` polls the spawned daemon's PID; if it exits before binding (model load failure, etc.) the shim fails fast instead of spinning the full 5 s timeout. **Security:** socket bind tightens the process umask to 0o077 so the socket is born with restricted permissions; on accept, the daemon verifies peer-credentials via `SO_PEERCRED` and refuses connections from foreign UIDs (defense in depth for the `$CODESAGE_DAEMON_RUNTIME_DIR` override). **Lifecycle:** SIGTERM / SIGINT trigger graceful shutdown that removes socket + pid files; `serve_client` enforces a 1-hour per-connection ceiling so a deadlocked tool call can't pin an MCP session indefinitely; daemon log rotates at 4 MiB and keeps three generations (`.log`, `.log.1`, `.log.2`). **Shim:** `proxy_stdio` selects on first-direction-to-complete instead of waiting for both, so when the daemon closes its write half the shim exits immediately instead of blocking on stdin forever (pre-fix MCP-session hang). Daemon key derivation uses a stable FNV-1a hash instead of `DefaultHasher`; on non-Unix, `--runtime-dir` is now rejected with an explicit error.
- **PHP extension API feature slices.** The PHP mapper now scans native extension implementation files for `PHP_METHOD(Class, method)` and `PHP_FUNCTION(name)` definitions and emits one `php-ext-method` / `php-ext-function` library feature per public API entrypoint. This applies to both repo-root Composer/PIE extensions (`config.m4` / `config.w32` + `php_<name>.h`) and php-src-style `ext/<name>/` directories. Macro examples inside C/C++ comments and strings are stripped before matching so commented-out methods do not become feature records. API slices keep PHP language semantics so `.phpt` tests under `tests/` or `ext/<name>/tests` attach through the existing nearby-test logic, while the coarser extension/module slices remain available for whole-extension navigation.
- **Node.js server route mapping** (`express-route`, `fastify-route`, `hono-route` seed sources). Ports clawpatch PR #47's deterministic route detection for Express, Fastify, and Hono servers. Two-pass scan per source file: first identify route receivers from local variable declarations matching framework constructors (`const app = express()`, `const router = Router()`, `const router = express.Router()`, `const fastify = Fastify(…)`, `const app = new Hono(…)`); then match `<receiver>.(get|post|put|patch|delete|options|head|all)('/path', handler)` calls against those receivers and emit one `route` feature per match. The walker pre-strips `//` / `/* */` comments and `` ` ` `` template-literal bodies so doc-comment examples and `\`app.get(…)\`` templates don't false-match. Constructor scan additionally blanks regular `"…"` / `'…'` string contents so `"const app = express()"` written inside a string doesn't fabricate a receiver. Gated on the root `package.json` declaring `express`, `fastify`, `hono`, or `@hono/*` in deps/devDeps, so the per-file scan cost stays off non-server JS repos. `entry_route` encodes `"METHOD path"` (matching the existing laravel-route shape) so two methods on the same path don't collapse to a single feature_id. Conservative on purpose: cross-file mount prefixes (Express `app.use('/api', router)`, Fastify `register`, Hono `route`) are NOT resolved; emitting the inferred path would mislead more than it'd inform. Non-literal route paths are skipped. Eight regression tests cover Express direct + Router patterns, Fastify, Hono, comment/string/template false-match avoidance, receiver-must-be-framework-constructor, no-server-dep gate, and test-file exclusion. Smoke-tested on a 3-framework fixture: 6 declared routes → 6 features emitted with correct method+path encoding.
- **Python web route mapping** (`flask-route`, `fastapi-route` seed sources) and **`setup.cfg` console-script support** (`setup-cfg-script`). Ports clawpatch PRs #11 (Flask), #15 (FastAPI), and #28 (setup.cfg). Flask: scans `.py` files that `import flask` for `@<receiver>.route('/path', methods=[…])` decorators where `receiver` is a local variable initialized from `Flask(…)` or `Blueprint(…)`. Defaults to `GET` when `methods=` is absent. Emits one route feature per (method, path), so `methods=["GET","POST"]` produces two seeds with `entry_route` `"GET /users"` and `"POST /users"` rather than collapsing to a single feature_id. FastAPI: same pattern against `@<receiver>.METHOD('/path')` for `app = FastAPI()` and `router = APIRouter()`. Both walkers require an `import flask` / `from flask import …` (or fastapi equivalent) so a string literal that happens to mention the framework doesn't false-trigger. Known limitations matching clawpatch: blueprint `url_prefix` and `include_router(prefix=…)` mount prefixes are NOT expanded; non-literal paths/methods are intentionally skipped. setup.cfg `[options.entry_points]` `console_scripts = name = module:fn` (INI-style multi-line value) is now parsed into the same shape as `pyproject.toml [project.scripts]`. Module path resolves through `resolve_script_module_path` so `entry_path` lands on the real `.py` file (e.g. `acme/cli.py`) rather than the manifest. Seven new regression tests cover Flask GET-default, methods-kwarg expansion, Blueprint receivers, the no-flask-import gate, FastAPI METHOD/APIRouter recognition, and setup.cfg console-scripts with module resolution. Smoke-tested on a 3-file fixture: 2 Flask + 2 FastAPI + 1 setup.cfg → 5 expected features emitted alongside the python-project seed.
- **Laravel slice expansion**: eight new application-layer surfaces ported from clawpatch PR #5, complementing the existing controller / form-request / Artisan-command coverage. New seed sources: `laravel-project` (composer.json + artisan + bootstrap/app.php as a single `Service` anchor with `framework:laravel` tag, plus phpunit.xml / .env.example / config/app.php / config/database.php / routes/{web,api,console}.php as context_files), `laravel-job` (per-class under `app/Jobs/**`, `FeatureKind::Job`, tagged `job` + `async`), `laravel-service` (`app/Services/**`, `FeatureKind::Service`), `laravel-model` (`app/Models/**`, tagged `eloquent` + `database`), `laravel-migration` (grouped `Config` slice over `database/migrations/**`, owning up to 50 files because migrations rarely make sense one-at-a-time), `laravel-seeder` (same grouped shape for `database/seeders/**`), `laravel-test-suite` (one TestSuite per existing `tests/{Unit,Feature,Integration,Browser}` directory, owning up to 50 files each, `test_command = "composer test"`), and `composer-script` (composer.json `scripts` entries restricted to an allowlist of `setup`, `dev`, `test`, `typecheck`, `lint`, `format`, `analyse`, `analyze`, `deploy*` to keep `list_features` from filling with one-off pipeline scripts; the `test` script lands as `FeatureKind::TestSuite` with the composer-test command attached). Smoke-tested on a real 1670-file Laravel application: 326 newly-created features atop the existing 182 (208 services, 94 models, 19 jobs, 2 composer scripts, plus one each of project / migration / seeder). Six new regression tests cover composer-script allowlisting, the project seed shape, per-class job/service/model emission, migration grouping, per-directory test suites, and the non-Laravel-project gate.
- **JS monorepo Next.js routes + nested-frontend discovery + Turbo `test_command`** (three related improvements to the JavaScript / TypeScript mapper ported from clawpatch PRs #18 (monorepo Next), #4 (nested frontend roots), and #37 (Turbo task graph)). (1) **Per-package Next.js routes.** `next_app_routes` / `next_pages_routes` previously only scanned the repo root's `app/` and `pages/`, so a monorepo with `apps/web/app/...` or `apps/marketing/pages/...` emitted zero Next route features. Both now run relative to each discovered workspace package root and emit per-route seeds with the `workspace` tag and a summary that names the owning package. (2) **Nested frontend root discovery.** When the repo root has no `app/` or `pages/` AND no workspace package covers them, the mapper additionally probes the conventional dirs `frontend/`, `client/`, `web/`, `ui/` for a nested Next/Vite app one level down. Lets a Rust-or-Go-backed repo with a React frontend in `frontend/` get its routes mapped without declaring an npm workspace. (3) **Turbo-aware `test_command` rewrite.** When `turbo.json` exists at the repo root AND declares a `test` task (in either Turbo 1.x `pipeline` or 2.x `tasks` shape), every workspace package's `test_command` flips from the bare `<pm> --dir <pkg> test` shape to `turbo run test --filter=<package-name>`, so agents get dependency-aware orchestration with cached output reuse instead of running the bare test runner. Repo-root seeds keep their plain command (root-level tests don't filter to a package). Four new regression tests cover per-package Next route emission, nested-frontend discovery when the root has no `app/`, the Turbo rewrite when a `test` task is declared, and the negative case where `turbo.json` exists but only declares `build`. Smoke-tested on a synthetic monorepo: 3 packages + 3 routes (2 from `apps/web` app-router, 1 from `apps/marketing` pages-router) all mapped, all three packages got `turbo run test --filter=@m/<pkg>`.

### Fixed

- **C/C++ CMake mapper hardening.** Eleven gaps surfaced by porting clawpatch PR #26's test fixtures: (1) uppercase keywords (`ADD_EXECUTABLE`, `ADD_LIBRARY`) now match; the regex is case-insensitive. (2) Numeric-prefix target names (`7zip`) and dotted names (`foo.bar`) are accepted; the name regex was previously anchored to `[A-Za-z_]` start with no `.` allowed. (3) Late-bound `target_sources(name PRIVATE|PUBLIC|INTERFACE src…)` declarations are now parsed and merged into the matching `add_executable` / `add_library` target; previously a target declared with `add_executable(name)` and sources attached separately became an empty seed. (4) CMake bracket comments (`#[[ … ]]` and `#[=[ … ]=]` with any equals count) are stripped before regex matching, so commented-out targets no longer leak through as real features. (5) Sources containing variable substitutions (`${APP_SOURCES}`) cause the target to be skipped rather than emitted with a phantom owned-file entry. (6) Absolute-path sources (`/src/main.cpp`) are similarly skipped. (7) Header-only executables (sources all `.h`/`.hpp`/`.hh`/`.hxx`) are dropped, since these can't link as binaries. (8) Targets whose `owned_files` is empty after exclude filtering (e.g., a vendored INTERFACE library whose only file lives under `vendor/`) are dropped rather than emitted as phantom seeds. (9) `INTERFACE` libraries with only header sources still surface so reviewers can see the API. (10) `**/CMakeFiles/**` added to `HARD_EXCLUDE_PATTERNS` (joining the existing `**/cmake-build-*/**`) so the CMake build-tree state directory stays out of every index. (11) The `c-main` walker now skips files under `tests/`, `test/`, `__tests__/`, `Tests/` or with `_test`/`Test` stem suffixes, so googletest/catch2/custom harness `main()` files no longer surface as CLI features when the project hasn't configured `[index].exclude_patterns`. Smoke-tested on libharu (3 features incl. one `cmake-bin` from a literal target name) and lexbor (81 features, 0 test-path c-main leakage, 0 panics on variable-heavy CMake).
- **Laravel route parser hardening**: four longstanding gaps that left real routes mis-attributed or under-prefixed, ported from clawpatch PR #5's route extractor. (1) **`prefix()` fluent chain expansion.** `Route::prefix('admin')->get('/users', …)` now resolves to `/admin/users`; nested chains like `Route::prefix('a')->prefix('b')->get('/c', …)` resolve to `/a/b/c`. (2) **`routes/api.php` implicit `/api` prefix.** Laravel's default route service provider auto-prefixes API routes; the mapper now applies the same default so the recorded URIs match what the framework actually serves. (3) **`use`-import resolution.** `Route::get('/x', [UserController::class, 'show'])` paired with `use App\Http\Controllers\UserController;` (or an `as Alias` rename) now bridges the route back to the controller file via the fully-qualified class name, instead of failing to match because the route stored only the short class name. (4) **`Route::controller(X::class)->group(fn () => { … })` body expansion.** Inner routes inside a controller-group closure now surface as individual route features attributed to the outer controller, with any outer/inner `prefix()` chains applied. A consumed-spans tracker prevents the same registration from emitting twice (once from the group pass, once from the top-level scan). Internal: `parse_laravel_routes` collapsed from two regexes-plus-by-key-map to one route regex + one controller-group regex; new helpers `parse_php_use_imports`, `resolve_imported_class`, `fluent_route_prefixes`, `file_default_route_prefixes`, `route_uri_with_prefixes`. Six new regression tests cover each pattern, plus alias-form imports. Smoke-tested on a real 1670-file Laravel application: 86 routes now carry the previously-missing `/api/` prefix, 89 routes got new feature_ids (URI changed because prefix expansion or controller-group bridging filled in).
- **Non-ASCII route paths preserved through JS strip pass.** The `strip_js_impl` helper that pre-strips comments / strings / template literals before the Express/Fastify/Hono route regex iterated bytes and emitted `b as char`, mangling every non-ASCII UTF-8 byte into its Latin-1 codepoint (`é` `C3 A9` → `Ã©` `C3 83 C2 A9`). Any internationalized URL (`/café`, `/привет`, `/ürün`) was stored corrupted in `entry_route`, and because that field feeds the `feature_id` hash, `find_feature("/café")` from an agent never matched. Rewritten to walk by `char` instead of bytes, so non-ASCII runs round-trip verbatim. Two new regression tests cover Latin and Cyrillic route paths.
- **Parser worker no longer panics on 1-byte string captures.** `extract_references` previously did `to_name[1..to_name.len() - 1]` with no length guard, panicking with `slice index starts at 1 but ends at 0` whenever tree-sitter emitted a `(string)` node containing just one quote character (possible on malformed/truncated C/C++/JS/TS source). The panic propagated out of the rayon-parallel worker and aborted the whole index run. Extracted into `strip_surrounding_quotes` with `len >= 2` guard plus six unit tests covering balanced quotes, single bare quotes, empty input, and mismatched quotes.
- **Workspace-only React/server deps now trigger route mapping.** The React Router and Express / Fastify / Hono route walkers gated only on the root `package.json`'s deps. A monorepo declaring `react` in `apps/web/package.json` (root has no React dep) missed every React Router slice; same for Express in `apps/api/package.json`. New `any_package_has_dep` helper ORs the root package with every discovered workspace package. `react_router_routes` also now scans `src/`+`app/` relative to each discovered package root, so the regex actually has files to walk in monorepos. Two new regression tests cover workspace-only React and Express deps.
- **React `<Route>` regex now matches any prop order, including nested JSX.** Previous regex required `path=` before `element=` AND broke on `element={<UsersPage />}` because the nested `/>` ended the `[^>]*` capture early. Replaced with `extract_route_tag_bodies`, a `{}`-depth-aware byte scanner that captures the full attribute body, followed by independent `path=` / `element=` regex passes. Matches `<Route element={<X />} path="/users" />` (element-first) and `<Route path="/users" element={<X />} />` symmetrically.
- **`list_features` tag filter now matches substrings as documented.** The SQL bound `%"{tag}"%` (literal quote anchors around the tag), so `tag="framework"` missed compound tags like `framework:react-router` despite the docstring promising "tag substring" semantics. Changed to `%{tag}%`. New `crates/storage/tests/features_test.rs` integration test covers substring matching across compound tags, full-tag exact match, and the non-matching-substring negative case.
- **Post-commit / post-merge / post-checkout / post-rewrite git hooks no longer race their two passes.** The generated hook body launched `codesage index` and `codesage git-index --incremental` in parallel with `&`. Both take the same project lock and exit 0 on contention, and the hook redirects stdout/stderr to `/dev/null`, so whichever lost the race silently skipped after every commit with no visibility. Now sequenced inside one background subshell: `( cd "$root" && bin index && bin git-index --incremental ) >/dev/null 2>&1 &`. Existing installations re-run `codesage install-hooks` to pick up the new body. Hook-body generation extracted into `generate_post_commit_hook_body` with two regression tests asserting `&&` chaining and a single top-level `&`.
- **`bench/concurrency-audit.py` backups now snapshot the full database.** `backup_db` copied `index.db` without checkpointing; `restore_db` deleted the live `-wal`/`-shm` siblings and overwrote `index.db` with the un-checkpointed snapshot, silently dropping any committed-but-not-yet-checkpointed transactions. Common after a fresh `codesage index` because WAL checkpoints are lazy. Now runs `PRAGMA wal_checkpoint(TRUNCATE)` before `shutil.copy2`, so the `.db` snapshot is a self-contained image of the database.
- **`bench/concurrency-audit.py` aborts when the checkpoint is contested.** `PRAGMA wal_checkpoint(TRUNCATE)` returns `(busy, log, checkpointed)`; a `busy=1` row means WAL frames remain on disk and the `.db` snapshot is stale. The earlier fix issued the pragma without reading the result, so when the per-user codesage daemon held a read transaction on the project's `index.db` (the common developer setup) the audit silently regressed to the pre-fix data-loss state. The script now reads the row and exits with a "stop the daemon and re-run" message when busy ≠ 0.
- **`bench/agent-tool-selection-harness.py` `--append-system-prompt-file` works.** The harness was passing `--append-system-prompt-file <path>` to `claude -p`, which is not a real flag. `claude` accepts only `--append-system-prompt <prompt>`. Every task in a run using the option silently exited with rc!=0 and an empty tool-call list, invalidating the §2.3 prompt-steering measurement. The flag now reads the file and inlines its contents; subprocess stderr is also echoed when `claude` exits non-zero so a future flag rename doesn't nuke another run unobserved.
- **`bench/extract-eval-cases.py` no longer leaks sibling-directory paths into the corpus.** `normalize_path` did a raw `startswith(project_root)` followed by a length-based slice, so files under sibling directories whose name extends the project root's path (`<root>-test/`, `<root>_ref/...`) were accepted past the prefix check and emitted with malformed relative paths starting in `-` or `_`. Rewritten with `Path.resolve()` + `is_relative_to` so the comparison is on path segments, not character offsets.
- **`bench/generate-llm-corpus.py` survives a hung `codex exec` call.** A single 180s `subprocess.TimeoutExpired` used to propagate out of the per-file loop and discard every successful codex response collected so far. Now caught with the same "log and skip" treatment as `rc!=0`, so a flaky case costs one wasted invocation instead of the whole run. Missing `codex` binary surfaces an explicit error instead of an opaque `FileNotFoundError`.
- **Reranker score extraction respects the output tensor's shape.** `score_batch` was reading the first `batch_size` entries of the flat logits tensor, which is correct only when `num_labels == 1` (the `ms-marco-MiniLM-L6-v2` default). For any reranker with `num_labels > 1` (binary-classifier or NLI-style cross-encoders configured via `[embedding].reranker` in `.codesage/config.toml`) every score after the first came from the wrong row, silently scrambling the rerank order. Now extracts the positive-relevance column at the correct stride and softmax-normalizes for multi-class heads; one-time `tracing::info!` of the detected shape lands in the daemon log. Three new unit tests cover the single-label, binary-classifier, and three-class shapes.
- **CMake comment stripper preserves UTF-8 paths.** `strip_cmake_comments` walked the source byte-by-byte and emitted `byte as char`, mangling every multibyte sequence into its Latin-1 codepoint (so `add_executable(app src/café.c)` produced a feature whose `entry_path` could not be matched back to the real file). Now copies non-comment runs as full Unicode scalars; the bracket-close marker scan still uses byte offsets because `]`, `=`, `#`, `[` are pure ASCII and can never collide with a UTF-8 continuation byte. Same bug class as the JS strip-pass fix that landed in this Unreleased section.
- **Laravel route parser ignores commented-out `Route::*` calls.** `parse_laravel_routes` ran its route regexes directly against `routes/{web,api,console,channels}.php`'s raw text, so `// Route::get(...)`, `# Route::post(...)`, and `/* Route::delete(...) */` all matched and emitted phantom route features. Routes are now passed through `strip_php_comments_preserving_strings` first, a new helper that blanks `//`/`#`/`/* */` comments while keeping string literals (route paths are string literals) and byte offsets intact so the cross-pass `consumed_spans` dedupe still works.
- **`impact_analysis` on `.java` targets resolves as a file.** `looks_like_file_target` was missed when Java was added to the supported-language set, so a bare target like `UserService.java` got classified as a symbol, hit symbol lookup, found nothing, and returned an empty result silently. `.java` is now in the file-extension allow-list.
- **`FileCategory::classify` no longer flags `Latest.java` / `Manifests.java` / `Latest.php` as tests.** The Java and PHPUnit arms lowercased the path and then matched `test.java`, `tests.java`, and `test.php` without a separator, so any source file whose name happens to end in those substrings got dropped from `impact_analysis` with `source_only=true`. Tightened to require the standard uppercase-`T` convention (`*Test.java`, `*Tests.java`, `*Test.php`) on the original path.
- **`codesage daemon` startup test no longer races.** The integration test's wait loop in `crates/cli/tests/mcp_daemon.rs` exited as soon as the `.sock` file appeared, but the daemon writes the `.pid` file a few statements later. A `read_dir` scan landing in that window left `pid_file = None` and `expect(...)` panicked spuriously on busy CI runners. The loop now waits for both files.
- **`codesage mcp` stdio shim no longer preloads the CUDA/cuDNN stack.** `main()` unconditionally ran `init_for_main()` before clap parsed argv, so every invocation (including the per-agent stdio shim) `dlopen`'d `libonnxruntime.so` plus the full NVIDIA dylib set (`libcublasLt`, `libcudnn_*`, `libcufft`, `libnvrtc`, `libcurand`, etc.) before falling through to a `tokio::io::copy` loop between stdin and the daemon's Unix socket. Per-shim RSS measured at ~238 MB / ~4.3 GB virtual on the previous build despite the shim never constructing an Embedder or Reranker. The constraint behind the eager call (`std::env::set_var` is unsafe under Rust 2024 and must run before any thread spawns) only applies when an env var actually needs to be set, which the shim never does. `main()` now skips `init_for_main()` when argv resolves to `mcp` without `--direct`; all other commands (including `codesage daemon`, `codesage mcp --direct`, and every model-loading subcommand) continue to preload eagerly. Measured shim RSS after the change: **9.2 MB** (26× drop), with zero CUDA/cuDNN libraries mapped into the process. Five regression tests lock in the argv detector's positive and negative cases.

## [0.7.5] - 2026-05-16

### Added

- **Subagent-driven review workflow in the `codesage-tools` plugin.** Four new slash commands plus one subagent definition: `/codesage-review` (orchestrator: fans out feature-slice reviews in parallel via the new `codesage-feature-reviewer` subagent, persists findings to `.codesage/findings/<feature_id>.json` with run records under `.codesage/reviews/`), `/codesage-triage` (pure local state edit: mark a finding `open` / `false-positive` / `wont-fix` / `fixed` with an audit-trail history), `/codesage-revalidate` (re-runs the subagent against the slice to confirm a finding is fixed or still applies; auto-flips `open` → `fixed` when the defect no longer surfaces), `/codesage-report` (deterministic Markdown render of the findings JSON; no LLM call). Subagent runs read-only (`autoApprove: read`), consumes the existing codesage MCP surface (`feature_bundle`, `assess_risk`, `find_references`, `find_coupling`), inherits the host session's model, and returns JSON findings the orchestrator parses out of a fenced code block. Architectural choice: codesage's core remains read-only; the review workflow lives in the plugin and writes findings to gitignored JSON files that other tooling can consume. Plugin version bumped 0.1.0 → 0.2.0.

## [0.7.0] - 2026-05-16

### Added

- `assess_risk` (and `assess_risk_batch` / `assess_risk_diff` by extension) now returns an optional `top_symbols` field on each `RiskAssessment`: up to five symbols inside the file ranked by `ln(1 + line_count) + ref_count + (in_cycle ? 1.0 : 0.0)`, each carrying a one-line `why` ("hot: 142 lines, 38 refs, in 7-file cycle"). Closes the agent's natural follow-up to a high score ("which symbols inside the file drive it?") without a second tool call, so PR descriptions can quote the contributing symbols by name. Empty (and omitted from JSON) when the file has no indexed symbols. CLI `codesage risk <file>` renders a `Top symbols:` block when present. Adopted from repowise's hotspot drill-down via the 2026-05-16 reference-tool sweep.
- Every MCP tool now advertises an `outputSchema` (MCP spec field). Tool definitions in `crates/cli/src/mcp.rs` pass `output_schema = schema_for_type::<T>()` to the `#[tool(...)]` macro; protocol return types (`Symbol`, `Reference`, `SearchResult`, `DependencyEntry`, `ImpactEntry`, `ContextBundle`, `CouplingReport`, `RiskAssessment`, `RiskDiffAssessment`, `RiskBatchAssessment`, `TestRecommendations`, `SessionSnapshot`, `SessionDiff`, and their nested types) derive `schemars::JsonSchema`. Schema derives respect existing `#[serde(rename_all = "lowercase")]` attributes automatically. Three explicit wrapper structs (`FindSymbolResults`, `FindReferencesResults`, `SearchResults`, `ImpactAnalysisResults`) describe the `{"results": [...]}` envelope that `render_with_kind` produces for the four tools whose graph functions return bare arrays; agents see the wrapped shape, so the schema must too. A new `every_tool_advertises_an_output_schema` test asserts every router tool carries a valid object-shaped schema; catches the regression where a tool ships without one and agents have to guess the response shape.
- Laravel facade rules added to the PHP trust-boundary table. Real Laravel apps abstract auth/storage/queue/env behind facades rather than calling `getenv` / `exec` / `openssl_*` directly, so the original rule set under-counted boundaries on framework code. New rules cover `Illuminate\Support\Facades\{Hash, Crypt, Config, Session, Auth, Gate, Storage, File, Process, Artisan, Queue, Bus, Http, Mail, Notification, Broadcast, DB, Schema, Cache, Redis, Request, Input, Route}`, `Illuminate\{Auth, Encryption, Hashing, Mail, Notifications, Filesystem, Foundation\Http\FormRequest, Console\Command, Database\Eloquent, Http\UploadedFile}`, `Symfony\Component\{Mailer, Security, HttpFoundation\File}`, plus the bare `env()` / `config()` helpers. Measured on a 1670-file Laravel app: total `file_trust_boundaries` rows grew 977 → 1296 (+33%); the previously-zero `secrets`, `process-exec`, and `auth` categories now register real signal (0 → 76, 0 → 13, 0 → 21 respectively). One concrete catch: a 5-boundary file (filesystem + secrets + database + user-input + auth) that scored 0.92 (`DocumentStorageService.php`, a hotspot + fix-heavy file with 29 dependents in a 142-file import cycle) now flags every facet the security-review note line cares about.
- `feature_bundle` MCP tool + matching `codesage feature-bundle <id>` CLI. Returns the same `ContextBundle` shape as `export_context` but anchored on a feature's already-curated file list instead of semantic search results: `primary[]` carries chunks from owned + entry files, `related[]` carries tests then context files, `symbol_definitions[]` includes the entry symbol's definition (preferring matches in the entry file when the entry symbol name is ambiguous: `main` resolves to the Rust crate's `main`, not a Python module's `__main__`). Supports `--include-callers` / `--include-callees` to expand the entry symbol's callers/callees into `related[]`. Use after `list_features` / `find_feature` to get all the code an agent needs to review a slice in one MCP call instead of fan-out Read calls per file. Empty bundle with `not found` marker in `target_description` when the feature_id doesn't exist; empty `primary`/`related` with valid metadata when the feature is mapped but its files haven't been semantically indexed yet.
- **Feature mapping.** New behavior-keyed slice surface: each feature bundles an entrypoint + owned files + context files + tests + aggregated trust boundaries + tags. Per-language mappers run deterministically (no LLM) over PHP, C, C++, Rust, Python, JavaScript, TypeScript, and Go. Sources include Cargo workspace members + `src/main.rs` + `src/bin/*.rs` + integration tests, Composer bins + PSR-4 autoload roots, php-src `ext/<name>/config.{m4,w32}` extension slices, Laravel `routes/{web,api,console,channels}.php` route registrations, autotools `bin_PROGRAMS`/`lib_LTLIBRARIES` and CMake `add_executable`/`add_library` declarations, tree-sitter `main()` detection in C/C++ source, `pyproject.toml [project.scripts]` + `setup.py entry_points` + Python `if __name__ == "__main__":` modules, `package.json` `bin`/scripts + Next.js app-router and pages-router files, and Go `cmd/<name>/main.go` + root `main.go`. Feature ids are stable blake3-derived (`feat_<16-hex>`) across re-runs as long as the entrypoint and kind don't change. Nearby tests get attached by language convention (sibling `*_test.go`, `*.test.ts`, `tests/*.rs`, `tests/test_*.py`, `tests/*Test.php`, etc.). Schema migration `0009_feature_tables` adds three new tables (`features`, `feature_files`, `feature_trust_boundaries`); `codesage index` runs the mapper between structural and semantic indexing on every full or incremental pass. Stale features (whose seed disappeared) are garbage-collected on every map. New CLI: `codesage map`, `codesage features-list [--kind --lang --tag --limit --json]`, `codesage feature-show <id>`, `codesage feature-for <file>`. New MCP tools: `list_features` and `find_feature`, both with `outputSchema`.
- Trust-boundary signal feeds `assess_risk`. New `crates/features` crate derives per-file boundary tags (`network`, `filesystem`, `process-exec`, `secrets`, `database`, `user-input`, `external-api`, `serialization`, `auth`, `concurrency`) from the file's already-extracted imports / includes / calls / type-hints by matching against per-language rule tables for all 8 supported languages (Rust, PHP, C, C++, Python, JavaScript, TypeScript, Go). Rules cover the major HTTP clients, filesystem APIs, process-exec primitives, crypto/env access, database drivers, CLI/arg parsers, untrusted-deserializer libraries, and concurrency primitives in each ecosystem. Derivation runs inline during `codesage index`, with no extra parser pass, no DB round-trip; in-memory refs feed straight into the new `file_trust_boundaries` table. `RiskAssessment` gains a `trust_boundaries: Vec<TrustBoundary>` field and contributes a `0.10 * min(count/5, 1.0)` term to the score (capped at 5 distinct boundaries so legitimately broad infra glue files don't get pinned at the top). A note line fires when ≥3 boundaries are crossed: `"crosses N trust boundaries (X, Y, Z) — security review recommended"`, paste-ready for PR descriptions. New CLI: `codesage trust-boundaries <file>` (debugging surface; `--json` for machine-readable output). Schema migration `0008_file_trust_boundaries` adds the table to existing indexes idempotently; the next `codesage index` after upgrade backfills boundaries file-by-file.
- **Laravel application-layer mapping** (`laravel-controller`, `laravel-request`, `laravel-artisan-command` seed sources). Ports the controller / form-request / Artisan-command coverage from clawpatch PR #5. The PHP mapper now walks `app/Http/Controllers/**/*.php`, `app/Http/Requests/**/*.php`, and `app/Console/Commands/**/*.php` and emits one feature per class. Controllers are bridged back to their routes via a per-route table parsed from `routes/{web,api,console,channels}.php`; the regex captures `Route::<verb>('/path', [Controller::class, 'action'])` shape and matches by FQCN (preferring `namespace X; class Y` resolved fully) or by short name when the route used a `use`-imported class. Artisan commands extract their `$signature` field so `entry_command` resolves to the real CLI name (`users:sync`) rather than the class name. Smoke-tested on a 1670-file Laravel app: feature count 39 → 182 (+86 controllers, +32 form requests, +8 Artisan commands); controller→route bridging hit on 37/86 controllers (the rest use closures or group-prefix patterns this regex doesn't follow yet).
- **React Router route mapping** (`react-router-route` seed source). Ports the `<Route path element>` detection from clawpatch PR #4. Scans `src/**/*.{ts,tsx,js,jsx}` and `app/**/*.{ts,tsx,js,jsx}` for `<Route path="..." element={<Component/>}>` declarations, emits one feature per route keyed by path. Only runs when the root `package.json` declares a `react` dependency to keep the walk cost off non-React repos. Skips test files and framework components (`<Outlet>`, `<Navigate>`, `<Fragment>`, `<Suspense>`). Fills a real gap: prior to this, CodeSage only mapped Next.js routes; plain React-Router SPAs (Vite + RR, CRA + RR) produced zero route features.
- **PHP extensions distributed at the repo root** now map to features (`php-ext-root` umbrella + `php-ext-module` per-module). The php-src extension mapper handled the `ext/<name>/config.m4` layout but not the Composer/PIE convention where a single extension lives at the repo root (`fastchart`, `php_clickhouse`, `mdparser`, etc.). Detection requires `config.m4`/`config.w32` AND a `php_<name>.h` header at the root so generic autotools projects (and the PHP interpreter itself) don't false-positive. One umbrella seed anchors at the build config with the public header + main `<name>.c|.cpp|.cc` as owned files. Per-module seeds fire for each `<name>_<part>.{c,cpp,cc}` at the root with the sibling `<name>_<part>.h` attached when present: fastchart's 37 per-chart-type files (`fastchart_pie.c`, `fastchart_bar.c`, …) become 37 reviewable slices instead of one opaque blob. Generated `<name>_arginfo.h`/`<name>_arginfo.c` are filtered out. Smoke-tested on fastchart (0 → 38 features) and php_clickhouse (0 → 1 umbrella; no per-module split since the C++ lives in a single `clickhouse.cpp`).

- **Python project-level seed, pytest test-suite seeds, and test-command inference** in the Python mapper. Previously the mapper only emitted `cli-command` seeds for `[project.scripts]` / `setup.py` `entry_points` / `if __name__ == "__main__":` files, so a project with no script entry produced no features at all. Three new surfaces: (1) `python-project` library seed off any of `pyproject.toml` / `setup.py` / `setup.cfg` / `requirements.txt`, so `find_feature("src/foo.py")` resolves to the project itself; (2) `pyproject-poetry-script` cli-command seeds for `[tool.poetry.scripts]` (separate from `[project.scripts]`); (3) `python-test-suite` seeds, one per top-level suite root (a project with `tests/api/`, `tests/unit/`, and `tests/integration/` produces ONE `tests` seed, not three), capped at 200 files, filtered against `__fixtures__`/`fixtures`/`testdata` dirs and generated stubs (`*_pb2.py`, `*.gen.py`). The test command is inferred from the lockfile or pyproject `[tool.X]` section in priority order uv → poetry → pdm → hatch → bare `pytest`, then plumbed onto each test entry's `command` field, so agents get a runnable string (`uv run pytest`, `poetry run pytest`, etc.) instead of guessing. The inferred command also lands on the `python-project` seed's summary so it's visible in `list_features --kind=library`. Eleven new regression tests cover the project-seed manifest fallback chain, poetry-scripts section, suite-root bucketing, every supported test driver, fixture/generated filtering, and the no-tests-no-seed case. Ported from clawpatch's `python.ts` minus source-group partitioning (browse-only) and package-name-derived trust boundaries (would conflict with codesage's per-file derivation).
- **Go package-level feature mapping**, replacing the previous shallow `cmd/*/main.go` + repo-root `main.go` surface. The mapper now walks the module's `.go` files filesystem-only (no `go list` toolchain dependency, keeping the mapper hermetic), buckets files by directory, parses each directory's `package <name>` declaration, and emits one feature per package: `cli-command` (`go-cmd` source) for `cmd/<name>/` mains, `go-root-package` for repo-root mains, `go-internal-package` for anything under `internal/`, and `go-package` library otherwise. Per-package `*_test.go` files attach to the feature with a **scoped** `go test ./<dir>/...` command (not the unscoped `go test ./...` literal, which conveys no more than the default). Generated files (`*.pb.go`, `*_gen.go`, `*_generated.go`, `*.sql.go`, `*_sqlc.go`, plus first-2 KB header scan for `Code generated ... DO NOT EDIT`) get segregated from `owned_files` into `context_files` with reason `"generated go file"` so agents skip editing them. Same-repo imports (parsed from both single-line and block-form `import` statements) attach the imported package's owned files as context with reason `"imported package <import_path>"`, capped at 24 refs per seed. `vendor/`, `testdata/`, dot/underscore-prefixed dirs, and any descendant of a nested `go.mod` are skipped. Ten new regression tests cover the cmd/library/internal split, scoped test command, generated-file detection (both suffix and header forms), vendor/testdata skip, nested go.mod skip, same-repo import resolution, and the 24-ref cap. Ported from clawpatch's `go.ts` minus three anti-patterns: `go list` (toolchain dep), hardcoded `["user-input","filesystem","process-exec","network"]` boundaries on every binary (would override codesage's per-file derivation), and the unscoped test-command literal.
- **Node/TypeScript workspace decomposition** in the feature mapper. The JS mapper previously parsed only the root `package.json`; in a monorepo (Turborepo, Nx, pnpm, yarn workspaces), every workspace package was invisible to `find_feature` and `feature_bundle`. The mapper now reads `package.json` `workspaces` (array form and `{packages: [...]}` object form), parses `pnpm-workspace.yaml` (hand-rolled YAML, no new dep), supports glob expansion (`*`, `**`, `?`) with `!` negation, and falls back to conventional prefixes (`packages/`, `apps/`, `extensions/`, `plugins/`) when no explicit declaration exists. Each discovered workspace emits a `node-package` library seed (so `find_feature("packages/api/src/auth.ts")` resolves to the package manifest + per-package `testCommand`), plus per-package `package-json-bin` seeds. The package manager is detected from the lockfile / workspace file (`pnpm-lock.yaml` → pnpm, `yarn.lock` → yarn, `bun.lockb` → bun, else npm) and the test command is formatted accordingly (`pnpm --dir packages/api test`, `yarn --cwd ...`, `bun --cwd ...`, `npm --prefix ...`). Common scripts (`start`/`build`/`test`/...) stay root-only to keep `list_features` from filling with N copies of the same script seed. Bin source-back resolution maps `dist/foo.js` → `src/foo.ts` when the source exists, so agents edit the source rather than the build artifact. Eight regression tests cover the array/object workspace forms, pnpm-workspace.yaml, fallback prefixes, glob negation, source-back, and the workspace-vs-root common-script gate. Ported from clawpatch's `node.ts` workspace branch; source-group partitioning is intentionally not ported (browse-only, dilutes `list_features`).
- **Directory-saturation signal** in the search pipeline. Existing `file_saturation` (already shipped, default-on) penalizes multiple chunks of the *same file* in top-10. The the semble-corpus benchmark surfaced the orthogonal failure mode: many chunks from the *same directory, different files* flooding top-10: laravel-framework's `Queue/Connectors/*Connector.php` returning 10 distinct sibling files in the top-10 while pushing the conceptual target `QueueManager.php` (a different dir) off the page. New `apply_directory_saturation` runs after `apply_file_saturation`: per-parent-dir count, threshold 2, decay `0.75^excess` per excess chunk. The two signals stack: a chunk from an oversaturated dir whose file is itself oversaturated gets hit twice. Default-on; opt-out via `CODESAGE_DIR_SATURATION=0`. Three regression tests including a reproduction of the laravel-framework failure mode.

- **`FeatureRecord.test_command` field.** New optional free-form shell command on the public protocol surface (`pnpm --dir packages/api test`, `go test ./pkg/util/...`, `uv run pytest`). Distinct from `entry_command`, which is documented as the argv[0]-shape token and contributes to the feature-id hash; test commands change as a project's package manager / lockfile / runner evolves, and putting them in `entry_command` destabilized feature IDs across sessions. Schema migration `0011_features_test_command` adds a nullable `test_command` column to the `features` table; idempotent on existing indexes. The mapper orchestrator now copies `FeatureSeed.test_command` straight through. CLI `feature-show` renders it on its own line. New regression test `feature_id_stable_when_test_command_changes` asserts the invariant by swapping a project's lockfile (npm → pnpm) and verifying the `node-package` feature_id is unchanged while `test_command` flips correctly.

### Changed

- Rebalanced `assess_risk` weights to make room for the new trust-boundary term: churn 0.35 → 0.32, fix ratio 0.20 → 0.18, dep pressure 0.10 → 0.09, coupled pressure 0.10 → 0.09, test gap 0.15 → 0.13, cycle 0.10 → 0.09, trust boundary +0.10 (new). All seven weights sum to 1.00 so the maximum possible score remains ≤ 1.0. The relative shape of existing signals is preserved; absolute numbers on the same file may shift by up to ±0.12 depending on how many trust boundaries it crosses. The `assess_risk_diff` summary-notes threshold for "max risk score" dropped from 0.60 to 0.50 to track this deflation (a 0.50 max under new weights signals roughly the same calibrated concern as 0.60 did under prior weights). Existing indexes pick up real `trust_boundaries` values on the next `codesage index` pass; until then, the field reports an empty Vec and the term contributes 0, so the score stays defined.
- README + AGENTS.md now describe the 0.7.0 surface: feature mapping, trust-boundary derivation, `list_features` / `find_feature` / `feature_bundle` MCP tools, and the matching `map` / `features-list` / `feature-show` / `feature-for` / `feature-bundle` / `trust-boundaries` CLI commands. The capability table gains three rows for feature-slice mapping, curated feature bundles, and trust-boundary derivation; new recipes show the `codesage map` → `features-list` → `feature-for` → `feature-bundle` flow.
- Tightened MCP tool descriptions on `list_dependencies`, `impact_analysis`, and `export_context` so an agent reading the description-only listing can disambiguate adjacent tools without falling back to trial-and-error: `list_dependencies` is now explicit about single-hop scope and points at `impact_analysis` (multi-hop) and `find_references` (per-symbol) as the right neighbors; `impact_analysis` mirrors the bridge in reverse; `export_context` notes that `feature_bundle` is the right call when the anchor is an already-mapped feature, not a free-form query. Pattern adopted from Serena's two-commit description audit this sweep (`5b9600bc` "Make tool descriptions more amenable to tool search mechanisms" + `1767a259` `ReplaceSymbolBodyTool` docstring fix).
- `impact_analysis` description tightened again to name **reverse direction** explicitly (callers/importers of the target, transitively), call out that the result is empty for leaf files nothing imports, and clarify that same-file symbols and the target's own forward dependencies are NOT included (point at `list_dependencies` for the latter). Surfaced by the head-to-head benchmark against code-review-graph: their tool is bidirectional and 4× wider in recall, and our existing description didn't say we made the opposite product choice. An agent reading the old description would reasonably assume bidirectional and be confused by leaf-file empties.

- **Adaptive rerank-weight by query type.** `RERANK_WEIGHT` was a fixed `0.5` blend between semantic and cross-encoder scores. semble's adaptive-α signal (varies the BM25/dense blend per query type) ports to codesage's pipeline as varying the rerank/semantic blend. Short-identifier queries (single token, identifier-shaped: `FooBar`, `parse_config`, `Middleware`) now use weight `0.35` (trust semantic + symbol-boost more, cross-encoder less, since bare identifiers are already promoted well by symbol-boost and definition-boost). Natural-language queries (≥3 alphabetic words: "queue connection resolution and connectors") use `0.6` (trust the cross-encoder more, since semantic-only retrieval over-clusters on sibling files; cross-encoder untangles them). Mixed/fallback queries keep `0.5`. Default-on; opt-out via `CODESAGE_ADAPTIVE_RERANK=0`. Motivated by the semble-corpus benchmark finding that laravel-framework's 5-word natural-language queries were over-trusting semantic similarity and over-clustering on sibling files (e.g. `Queue/Connectors/*Connector.php` flooding top-10 instead of surfacing `QueueManager.php`).
- **Query-aware test-file demote.** Previously test-like paths got a fixed `0.3x` `path_penalty` regardless of query intent. Two problems with that: production-intent queries like "request and response interceptors" still got 9 test files flooding top-10 because `0.3 * strong_similarity` beat `1.0 * weaker_similarity` for the actual target; and legitimate "find the test for X" queries surfaced the production file above its own test. New behavior: queries containing test-intent tokens (`test`, `tests`, `testing`, `spec`, `specs`, `fixture`, `fixtures`, `phpt`) lift the test-like demote entirely; non-test queries get a harder `0.15x` demote (= 0.3 × 0.5). Default-on; opt-out via `CODESAGE_TEST_QUERY_AWARE=0`. Measured on the semble corpus: axios NDCG@10 0.741 → 0.791 (recall 0.900 → 0.950), flask 0.823 → 0.906 (recall 0.905 → 1.000), laravel-framework 0.723 → 0.773 (recall 0.900 → 0.950). Net +0.17 NDCG summed across 7 spot-checked repos; tiny -0.012 swing on vitest (recall unchanged).
- **Directory-saturation defaults retuned to threshold=2, decay=0.75** (was threshold=3, decay=0.85). A/B harness across laravel-framework + redux + flask: laravel NDCG@10 0.773 → 0.779, flask 0.906 → 0.909, redux unchanged at 0.957, no recall regressions. The original 0.85 decay was a guess; the follow-up corpus measurement (laravel still surfaced `QueueManager.php` only at rank 5) suggested room for a steeper decay. Both parameters are now env-overridable for per-project tuning: `CODESAGE_DIR_SATURATION_THRESHOLD` (positive integer, default 2) and `CODESAGE_DIR_SATURATION_DECAY` (float in `(0.0, 1.0]`, default 0.75; 1.0 effectively disables the signal).
- **README headline updated to the semble-corpus number** (recall@10 = 0.932, NDCG@10 = 0.788 on 602 queries across 8 supported languages; 0.448 / 0.379 on the full 1,251-query corpus with the parser-coverage gap accounted for). The pre-existing git-mined-corpus benchmark stays as-is.

### Fixed

- **Feature mapper bypassed `.gitignore`.** `crates/features/src/mappers/shared.rs::walk_files` was a hand-rolled walker that ignored gitignore entirely and only matched a small hardcoded directory-name list. `codesage map` against this repo was indexing `.worktrees/<branch>/...` as separate features even though `git check-ignore` reports the directory as ignored. Rewrote to delegate to `ignore::WalkBuilder` (same gitignore-aware walker the structural indexer uses) plus added `.worktrees` / `worktrees` to the belt-and-suspenders hard-exclude list. Two regression tests cover the .gitignore-honored walk and the explicit `should_skip` predicate.
- **`feature_bundle` returned imports instead of the entrypoint body.** The bundle picked the file's first chunk for entry files; on a Rust binary with 400+ lines of `use` statements before `fn main()`, an agent reviewing the feature got the import preamble, not the function body. `feature_bundle` now looks up the entry symbol's `line_start` in the symbols table and selects the chunk that covers that line, falling back to first-chunk when the symbol can't be located. Regression test seeds an entry file where main sits at line 101 with imports at 1-50.
- **Trust-boundary upgrade-path gap.** The 0.7.0 indexer derives boundaries inline only for parsed files, so an incremental run after upgrade left existing entries empty. The first pass used a global `boundary_count == 0` row-count check; review caught that a *partially* populated state (some files got inline derivation, others didn't) would never trigger backfill because the row count is nonzero. Switched to a per-file marker: schema migration `0010_files_boundaries_derived_at` adds a `boundaries_derived_at` column to `files`, `replace_file_trust_boundaries` stamps it on every write (including when the derived set is empty, so a rule-clean file is distinguishable from a never-derived one), and `cmd_index` queries `files_pending_boundary_derivation()` to target the actual stragglers. Verified end-to-end on a partial-state simulation: clearing one file's boundaries + its marker, while keeping 156 boundary rows on other files, ran a targeted backfill that restored exactly the missing file. Re-run on a fully-marked DB is a clean no-op.
- **Ghost features from files the structural indexer never sees.** The feature mapper crate didn't read the project's `[index].exclude_patterns`, so mappers walked the filesystem with only `.gitignore` + a small hardcoded skip list. On a Python repo with test runners, that produced 36/85 features pointing at `test_*.py` paths absent from the `files` table. First pass shipped a Python `FileCategory::Test` skip; the broader fix now plumbs `[index].exclude_patterns` through a new `MapperContext` carried into every `FeatureMapper::map` call. The orchestrator compiles the patterns into a `GlobSet` once and threads it through the seed-collection walk plus a per-mapper output filter, so every mapper honors the same file-filter contract as the structural indexer. New regression test (`map_features_respects_index_exclude_patterns`) covers the contract end-to-end. Verified on the same Python repo: 49 features, zero ghost paths.
- **Mapper errors could delete valid features.** The mapper orchestrator warned-and-continued on per-mapper errors, then garbage-collected anything not in the partial seed set. A transient PHP-mapper failure on corrupted composer.json could wipe every previously-mapped PHP feature. Now: any mapper error sets an `any_mapper_errored` flag, the orchestrator skips the stale-feature GC pass (trading small amounts of stale debt for never nuking valid rows), and `codesage index` propagates the error instead of silently succeeding with `eprintln!`.
- **C/C++ mapper double-emitted features for build targets that also define `main()`.** A binary declared in `CMakeLists.txt` (or `Makefile.am`) AND containing `int main()` produced two features (one `cmake-bin`/`autotools-bin`, one `c-main`), because the `already_seeded_paths` set was constructed empty and the dedup key included `source`. Populate the seen-set from build-target seeds before main()-detection runs, and dedup on `(entry_path, kind)` only so build-target seeds win over generic main()-detection seeds. Two regression tests cover the CMake and autotools paths.
- **php-src extension mapper used wrong entry on Windows-only extensions.** The detector accepted either `config.m4` or `config.w32` but always recorded `entry_path = .../config.m4`. Windows-only extensions ended up with a feature whose entry file didn't exist. Pick whichever config actually exists (prefer `config.m4` when both are present to keep IDs stable for the dominant POSIX case). Regression test covers the config.w32-only case.
- **Ghost features from build-system targets and per-bin Rust crates that the structural indexer never sees**. The plumbed `[index].exclude_patterns` plumbing applied at the orchestrator level but the per-mapper `seeds.retain` filter was missing in `crates/features/src/mappers/rust.rs` and `crates/features/src/mappers/c.rs`: `src/bin/<name>.rs` matching an exclude still produced a `cargo-bin` feature, and a CMake `add_executable(... excluded.c)` still emitted a feature whose entry_path was filtered out of the structural index. Added a `MapperContext::allowed(rel)` helper applied to every seed emission, every owned-file source from CMake / autotools, every Rust binary / library / integration-test candidate, and every Python script entry. Orchestrator now also retains per-file refs (entry/owned/context/test) by `ctx.allowed` as a safety net so no `FeatureFileRef` references a path the structural indexer ignored. Four new regression tests (`rust_bin_under_exclude_is_dropped`, `rust_integration_test_under_exclude_is_dropped`, `cmake_target_under_exclude_is_dropped`, `cmake_owned_files_under_exclude_are_dropped`).
- **Python console-script `entry_path` pointed at the manifest, not the resolved module**. `[project.scripts] acme = "acme.cli:main"` produced a feature whose only file was `pyproject.toml`; `codesage feature-for acme/cli.py` returned nothing. Added `resolve_script_module_path` which probes `<module>.py`, `<module>/__init__.py`, `src/<module>.py`, and `src/<module>/__init__.py` for the dotted module target. When one of those exists (and isn't excluded), it becomes `entry_path`; the manifest falls back as `entry_path` only when no candidate resolves (preserves prior behavior on unparseable layouts). Four new regression tests cover the flat layout, `src/` layout, package `__init__.py`, and the exclude-fallback path. Same fix applies to `setup.py` `entry_points`.

- **Workspace and project routing was a no-op.** `node-package` and `python-project` seeds only persisted the manifest in `feature_files`, while `storage::features_for_file` does an exact `feature_files.path = ?1` lookup. So `feature-for packages/api/src/auth.ts` and `feature-for src/acme/foo.py` returned empty; the routing advertised when the mapper landed didn't actually work. Fixed by walking the workspace/project source roots (`packages/<name>/`, `src/`, `lib/`, or the repo root when no source layout exists), filtering to `.py` / `.ts` / `.tsx` / `.js` / `.jsx` / `.mts` / `.cts` / `.mjs` / `.cjs`, excluding tests / specs / `.d.ts` / fixture dirs / generated stubs, and attaching as `owned_files` with reason `"workspace source"` or `"project source"`. Capped at 2,000 files per seed to keep the `feature_files` table bounded on monolithic repos. Two regression tests cover the routing contract directly.
- **Go's per-package file classifier ignored project excludes.** `collect_package_files` used raw `fs::read_dir` and skipped the `ctx.excludes` check that `discover_packages` had applied. If an excluded file sorted alphabetically before an included sibling, it became `entry_path`; the post-map `seeds.retain(|s| !ctx.excluded(&s.entry_path))` then dropped the entire package, losing every other file in the dir. Threaded `MapperContext` into `collect_package_files` (and `collect_import_context`) and filter each candidate via `ctx.allowed`.
- **JS fallback workspace prefixes were always added.** `packages/`, `apps/`, `extensions/`, `plugins/` got picked up even when the root `package.json` declared explicit `workspaces`. A repo with `workspaces: ["apps/*"]` plus an incidental `packages/stray/package.json` produced features for both. Now the fallback only enumerates when no explicit declaration produced any include patterns.
- **Go's generated-file header sniff read the whole file.** `is_generated_go_file` called `fs::read_to_string` then truncated to 2 KB, so a multi-MB `go-bindata` output without a recognized suffix allocated the full file just to inspect 2 KB. Replaced with `File::open` + `take(2_000)` + UTF-8 `valid_up_to` truncation. Earlier draft used `String::truncate(2_000)` which panics on a UTF-8 char boundary (BOM or multibyte comment near the cap); that's fixed by the same `valid_up_to` walk-back.
- **Python pytest cap didn't cap.** `pytest_test_suites` documented a 200-file cap but the inner `break` only exited the per-scan-dir loop, so a project with 200 tests in `tests/` plus more under `src/` exceeded the cap. Added a labeled `break 'outer` so the cap is global.
- **Manifest files were marked as test files.** `python-project` and `node-package` workspace seeds populated `tests: vec![SeedTest { path: manifest, command: ... }]` to surface the inferred test command. The orchestrator inserts every `seed.tests[]` row as `role: Test` in the feature-file table, so `pyproject.toml` / `package.json` showed up as test files in `feature_bundle` output. The test command now surfaces via `entry_command` only; `tests[]` is empty for nearby-test discovery to populate.
- **JS workspace discovery ignored `.gitignore`.** The `packages/*` enumeration step used raw `fs::read_dir`. A gitignored `packages/internal-only/` would emit a `node-package` seed pointing at files the structural indexer had skipped. Switched to `ignore::WalkBuilder` with `max_depth(1)`.
- **Python test-driver detection had false positives.** A `[tool.uv]` / `[tool.poetry]` / `[tool.pdm]` section was treated as evidence the project used that runner, but projects routinely declare uv/poetry/pdm metadata for dev-deps while running plain `pytest`. The section probe is gone; lockfile (`uv.lock`, `poetry.lock`, `pdm.lock`) is the only signal. Hatch falls back to bare `pytest`.
- **Go same-repo import context cap is now env-overridable.** `IMPORT_CONTEXT_CAP` was hardcoded `24`. Now configurable via `CODESAGE_GO_IMPORT_CONTEXT_CAP` (positive integer, default 24), matching the precedent set for the directory-saturation tuning.
- **JS bin source-back also handles `lib/`.** `dist/foo.js` → `src/foo.ts` already worked; older Babel / TS-library packages publish via `lib/foo.js`. The same source-back resolution now applies there too.
- **Internal cleanups in the mapper port.** Factored `pyproject_scripts` + `pyproject_poetry_scripts` into a shared `pyproject_scripts_section` helper (both share `name = "module:fn"` syntax; only header / source-tag / title differ). Dropped an unused `roots_seen` BTreeSet in `python.rs`. Moved `package_display_name`'s unreachable root-fallback into `debug_assert!`.
- **Intermittent SIGABRT at process exit** ("corrupted double-linked list" via glibc heap-corruption diagnostic). Surfaced in the semble-corpus benchmark at ~1.1% rate (2 SIGABRT in 177 `codesage search` runs). The query results were always correct; the abort happened during Drop-glue at exit, after stdout had been flushed. Root cause is the interaction of ORT Session destructors with sqlite-vec's extension destructors at process teardown, a known class of double-free race in destructor chains that share allocator state across FFI boundaries. Mitigated by refactoring `main()` to explicitly `std::process::exit(code)` after stdio flush, skipping Drop glue. Safe for codesage's CLI commands: all writes commit explicitly via `execute_batch` (SQLite WAL is on disk before main returns), all stdio is flushed, the OS reclaims process memory on exit. The MCP server path loops indefinitely and never reaches the exit; signal-terminated MCP processes get the same skip via OS-level cleanup. Documented inline in `crates/cli/src/main.rs::main` so the next dev sees the rationale.
- `codesage-onboard` plugin script gains `--refresh-hint` and writes a 0.7.0-aware `.claude/CLAUDE.md` template. The hint now teaches `list_features` / `find_feature` / `feature_bundle` / `trust-boundaries` by the question shape they answer alongside the prior tools, mentions feature mapping + trust boundaries in the operations section, and lists the new `map` / `features-list` / `feature-show` / `feature-for` / `feature-bundle` / `trust-boundaries` CLI commands. Without `--refresh-hint`, existing hint files are preserved (the prior behavior). A version sentinel comment is embedded so future upgrade sweeps can detect a stale hint without parsing the body.
- New `scripts/refresh-onboarded-repos.sh` automates the post-upgrade flow across every onboarded repo on the machine: re-runs `codesage index` (applies migrations 0008/0009/0010, populates feature tables, backfills `file_trust_boundaries`), re-installs git hooks (idempotent; protects against `current_exe` path moves), and re-runs `codesage-onboard --refresh-hint` to update the per-repo `.claude/CLAUDE.md`. Skips `~/ai/bench-repos/*` and `~/ai/codesage_ref/*` per the bench-repos study-only rule. `--dry-run` to preview, `--no-index` to refresh hints only.

## [0.6.0] - 2026-05-09

### Changed

- Raised `MAX_SEQ_LENGTH` from 256 to 512 tokens and `DEFAULT_CHUNK_SIZE` from 1000 to 1500 chars (`DEFAULT_MIN_CHUNK_SIZE` 250 → 350, `DEFAULT_CHUNK_OVERLAP` 150 → 200). The previous pair caused silent embed-time truncation on dense chunks: char-1000 chunks averaged 250–330 tokens for code, so the long tail of the distribution had its right edge dropped before pooling. Raising both together closes the truncation gap and lets each chunk carry more cross-cutting context. Measured on 30 ground-truth cases across webpack + prometheus + home-assistant-core: aggregate miss rate 6.7% → 3.3%, mean recall@10 0.89 → 0.93, recall@5 0.86 → 0.89; webpack alone went miss% 20% → 0% and r@10 0.60 → 0.83. Existing indexes continue to work but get the truncation benefit only after a full re-index (`codesage index --full`); incremental hooks pick it up file-by-file as edits land. Indexing wall-clock rises moderately (per-file token count drops, per-token compute rises with longer sequences). Full A/B at `bench/history/cap512-1500-2026-05-04.md`. Validates the "raise the cap, not shrink the chunk" thesis from the prior null-result attempt at this same fix (token-200 chunking, reverted).
- `discover_files_with_excludes` now uses `WalkParallel` with worker-local SHA-256 hashing and an mpsc drain. The previous serial walk hashed every file in series and was the dominant indexer bottleneck on monorepos. Measured on a 2867-file Laravel checkout (no semantic): wall time ≈ 1.5 s with ~6.5× core utilization (9.8 s user / 1.5 s wall), versus the prior serial walk's near-1× ratio. Behavior is preserved: errors still bubble (first error wins via a shared slot, walk quits early), `.h` files still get C/C++ project-aware classification, and the result is sorted by path so callers that depend on stable ordering keep working.

### Added

- `Symbol.rationale[]` field on `find_symbol` and `export_context` MCP responses, populated for Rust definitions whose attached doc-comments start with `WHY:`, `NOTE:`, `IMPORTANT:`, `FIXME:`, `HACK:`, `XXX:`, or `TODO:`. Each entry carries the marker kind, the comment body with the marker stripped, and the comment's source-line span. The field is omitted from JSON when empty, so existing consumers see no diff for symbols without rationale comments. Marker-based filtering keeps the table small and high-signal: plain "describes what this function does" doc-comments are not stored; agents recover those from the symbol name and signature anyway. Two limitations the field's doc-comment also calls out: rationale rots when code changes (we extract whatever the source says at index time, can't verify it's still accurate); and rationale is a property of definitions only, not callsites or references. Currently extracted for Rust; other languages return empty `rationale[]` until per-language extractors land. Schema migration `0007_symbols_rationale` adds a `rationale` column to the `symbols` table; existing indexes pick up real values on the next file-touch + reindex (no global re-index required).
- `[embedding].pooling` config field (`"mean"` or `"cls"`) overrides the model-name heuristic that previously decided pooling strategy from a substring match on `bge-`. The heuristic is silent and wrong for any non-`bge-` CLS model (intfloat/e5-*, etc.) and any `bge-` mean-pooling variant, both of which produce semantically wrong vectors with no error message. Existing configs keep working: when the field is omitted, the heuristic still applies. Set explicitly when picking a model the heuristic doesn't know about.

### Changed

- Tightened protocol types: `SearchResult.language` is now a `Language` enum (was a free-form `String`) and `SymbolSummary.kind` is a `SymbolKind` enum (was `String`). JSON serialization is unchanged (both serialize as the same lowercase strings), but Rust consumers that build `SearchResult` / `SymbolSummary` literals or `match` on the fields directly will need to swap string literals for the enum values. Closes the silent-typo class of bug where a hand-written `"functon"` would compile.
- Added `PartialEq` / `Eq` derives to `Symbol`, `Reference`, and `FileInfo`, and `Hash` to `FileCategory`. Lets consumers dedup, assert against, and key hash maps on these types, previously blocked by missing trait derives.
- `codesage git-index` now passes `--since=@<2-years-ago>` to `git log`, capping the history walk to the window where decay weight stays meaningfully above zero. With τ=180d half-life, commits older than 2 years contribute ≤ 0.017 per commit (≤ 0.0025 by 3 years, ~zero by 5 years), so a longer walk just inflates first-onboard time without moving churn or coupling scores. Trims walk by ~7× on long-history projects (php-src: 146k → ~10k commits, ~90s → ~10s on a fresh `--full`). Slow-coupling pairs that co-change once every 8-12 months still accumulate `count >= 3` within the window. Constant `HISTORY_WINDOW_DAYS = 730` in `crates/graph/src/git_history/indexer.rs`.
- `codesage install-hooks` now wraps the background indexer invocations in `nice -n 19` and (Linux-only, gated on `command -v ionice`) `ionice -c 3` so a hook-triggered indexer can't soak foreground CPU or block disk I/O. Existing installs need to re-run `codesage install-hooks` to pick up the niced template; new installs get it automatically.

### Fixed

- Symbol and reference column numbers (`col_start`, `col_end`, `col`) are now UTF-8 character columns instead of tree-sitter's default byte columns. Tree-sitter's `Point.column` is bytes from the start of the line, so a single CJK ideograph or emoji ahead of a node would shift the byte column past where any editor renders the cursor; goto-definition and editor-jump landed in the wrong place on multi-byte source. The 0.26 Rust binding doesn't expose `ts_node_*_point_utf8`, so the conversion (walk back to line start, count UTF-8 codepoints in the prefix) is implemented in `crates/parser/src/position.rs` and used by both `extract.rs` (symbols) and `references.rs` (references). ASCII columns are unchanged. Covered by unit tests for ASCII, CJK, emoji, line-reset, and invalid-UTF-8 fallback cases.
- Bounded the Python `site-packages` probe used for ONNX Runtime / NVIDIA library discovery with a 10 s timeout. Without it, a wedged Python interpreter inside `OnceLock::get_or_init` would block every thread waiting on `Embedder::new` / `Reranker::new` indefinitely. On timeout the child is killed and the probe falls back to the next interpreter or to system paths.
- Moved ONNX Runtime + NVIDIA library discovery into `fn main()` (`codesage_embed::model::init_for_main`) before any thread or tokio runtime spawns. The two underlying `std::env::set_var` calls (`LD_LIBRARY_PATH`, `ORT_DYLIB_PATH`) are `unsafe` under Rust 2024 because concurrent `getenv` from another thread is UB; pinning them to single-threaded startup eliminates the race. The original `Once::call_once`-guarded calls inside `Embedder::new` / `Reranker::new` remain as a defensive fallback for direct library users.
- Hardened the indexer + MCP output paths against three latent OOM / silent-corruption failure modes. (1) `discover_files_with_excludes` now skips files larger than 10MB (`MAX_INDEXABLE_FILE_BYTES`) at metadata time, before `fs::read`, so a stray large generated SQL dump or vendored data file slipping past `HARD_EXCLUDE_PATTERNS` no longer fills the indexer's heap. Skipped files emit a `tracing::warn`. (2) `Embedder::detect_dim` now bails with a clear error when a model's output shape has no static last-dimension, instead of silently falling back to the 384-dim default; a model with a different real dimension would otherwise store wrong-dimension vectors and turn `search_knn` into noise. (3) `truncate_array` in the MCP layer now shrinks an oversized first item's `content` field instead of returning it unchanged: a single 50KB chunk no longer blows past the 32KB token budget.
- Tightened SQLite transaction boundaries on three semantic-write paths so a SQLITE_BUSY or I/O failure on COMMIT can no longer poison the long-lived MCP DB connection. (1) `Database::execute_batch` now issues an explicit ROLLBACK when COMMIT itself fails, instead of leaving the connection inside an open tx where every subsequent statement errors with "cannot start a transaction within a transaction". (2) `repair_fts_sidecar` now wraps its DELETE + INSERT…SELECT in BEGIN / COMMIT inside the same `execute_batch` call, so a crash between the two statements no longer leaves the FTS sidecar empty while the chunk table has data. (3) `insert_chunks` now wraps each call in a `SAVEPOINT` so the vec0 + FTS5 inserts stay atomic even when the function is called outside an outer `execute_batch`. None of these were observed live, but the failure modes are real (per-connection corruption, BM25 returning zero results until next process start, orphaned vec0 rows).
- Fixed `codesage index` losing all in-flight progress when killed mid-pass. The semantic indexer previously wrapped the entire write pass in one SQLite transaction, so a SIGKILL / OOM / terminal close between embedding and final commit rolled back every file's hash, even files whose embeddings had already been computed. `select_semantic_files` then reselected those files on the next run, so the same backlog was re-embedded indefinitely. Observed on `~/php-src` with Jina v2 base: a 572-file hole persisted across many post-merge hook fires (~10 min/run) until one uninterrupted run was allowed to finish. Writes are now committed in batches of 50 files; an aborted run preserves all files committed up to the last batch boundary.
- Fixed `codesage status` and `codesage doctor` to report semantic index freshness for the configured model, including stale or missing semantic-file hashes that structural HEAD drift alone cannot detect.
- Fixed `export_context` / `codesage export` callee handling so `include_callees` returns referenced callee/dependency code instead of being ignored for symbol targets or duplicating the definition chunk for query targets.
- Fixed `codesage export --symbol --limit` to cap returned symbol definitions and primary chunks, preventing common names from exceeding the requested context budget.
- Fixed `scripts/leak-check.sh` invalid-regex diagnostics so the underlying `grep` error is shown instead of an empty detail block.
- Fixed `impact_analysis` target handling and precision: dotted symbols such as `Repository.find` now stay symbol targets by default, `codesage impact --symbol` can force symbol interpretation from the CLI, and qualified-symbol impact/export caller lookup now uses exact qualified references instead of broad same-tail matches.
- Fixed PHP structural references so instance (`$object->method()`), nullsafe (`$object?->method()`), and static method names are indexed as call references.
- Fixed `scripts/leak-check.sh --range A..B` to scan file content at the range endpoint instead of the current `HEAD`.
- Fixed `scripts/leak-check.sh` to fail closed on invalid forbidden-pattern regexes, and added CI coverage for shell linting plus maintenance-script regressions.
- Fixed `scripts/release.sh` to refresh the `[Unreleased]` changelog compare link when cutting a release.
- Fixed structural lookup and context export edge cases: Rust/C++ `::` qualified symbols now resolve through `find_symbol`, dotted call references such as Go `fmt.Println` can be found by their bare tail, Python attribute calls are indexed as call references, and `export_context` binds symbol summaries back to exact qualified definitions instead of the first matching short name.
- Fixed git-history indexing to honor project `exclude_patterns` from `.codesage/config.toml` and to decay existing churn/co-change weights even when an incremental run finds HEAD unchanged.
- Fixed `codesage init` TOML generation for project directory names containing quotes, backslashes, or control characters.

## [0.5.0] - 2026-05-02

### Added

- `assess_risk_batch` MCP tool (and matching `codesage risk-batch <files...>` CLI subcommand). Takes a list of repo-relative file paths and returns one `RiskAssessment` per path in the request order, with no patch-level aggregation. Use when you have N files (e.g. from impact analysis or coupling) and want each individual score; cuts N MCP round-trips down to one. Retrospective session analysis (recommendations doc §1.7) found 230 individual `assess_risk` calls per 30-day window vs 13 `assess_risk_diff`: per-file scoring is the agent's dominant pattern, and this is the matching batch primitive. For patch-level aggregation (max/mean, rollups, summary_notes, cycles) keep using `assess_risk_diff`; the two answer different questions. CLI accepts stdin too: `git diff --name-only | codesage risk-batch`. Response includes a top-level `_legend` short-code map (same shape as the new field on `RiskDiffAssessment` below). Three integration tests cover input ordering, empty input, and the legend behaviour at threshold.
- `session_start` and `session_end` MCP tools (and matching `codesage session-start` / `codesage session-end` CLI subcommands). `session_start` snapshots the current structural state of the index (file count, symbol count, full file list, all import cycles, and the top-50 highest-risk files with their scores) to `.codesage/sessions/<session_id>.json`. `session_end` reloads that snapshot, recomputes current state, and returns a `SessionDiff`: `pass: bool` (true when no new cycles were introduced AND no top-risk file regressed by ≥ 0.10), `new_cycles` / `resolved_cycles` (each as sorted member lists), `risk_regressions` (per-file before/after/delta for files in the snapshot's top-risk baseline that moved by ≥ 0.05), `new_files` / `removed_files`, file/symbol counts before-and-after, best-effort `git_head_before` / `git_head_after`, and `summary_notes` ready to paste into a PR description. CLI exits non-zero on FAIL so the workflow composes with shell pipelines and `&&`. Session ids are validated (alphanumerics, `-`, `_`, `.`; max 128 chars) so they can't escape the sessions/ directory. Re-running `session_start` overwrites the prior snapshot for that id (resets the baseline mid-session). Pattern borrowed from sentrux's `session_start` / `session_end` tools, reimplemented around CodeSage's existing risk + cycle infrastructure. 6 integration tests cover clean pass, new-cycle fail, resolved-cycle pass, missing-snapshot error, baseline overwrite, and id-validation rejection.

### Changed

- `assess_risk_diff` and `assess_risk_batch` now emit a top-level `_legend` map that aliases categorical notes to short codes when ≥3 files in a single response share the same note string. Two notes are eligible for aliasing today: `"test gap: no obvious test file (sibling or co-changer)"` becomes `"T"`; `"no git history for this file (file too new, or `codesage git-index` hasn't been run)"` becomes `"NG"`. Templated notes (`"hotspot: churn percentile 80%"`, `"in import cycle of 4 files: …"`, etc.) are not aliased; they collide across files and wouldn't dedupe cleanly. Threshold reasoning: each `_legend` entry costs ~75-95 bytes overhead; below 3 occurrences the dedup is net loss. Patches that touch many files in similar states (refactor where every touched file lacks a co-located test, fresh module not yet in git history) see ~10% byte reduction on the response. Schema is additive and back-compatible: agents that don't read `_legend` see short codes inline; the existing rollup arrays (`test_gap_files`, etc.) still list every file by name, so semantic information isn't lost. Recommendations doc §1.5 part 2.
- SQLite `busy_timeout=5000` is now set on every database connection in `init_db`. A second MCP session reading mid-index waits up to 5 s for the lock instead of failing instantly with `SQLITE_BUSY`. Concurrent writers were already serialized by the advisory lockfile from §2.4; this closes the brief WAL-checkpoint windows that affected readers. Perf-neutral: it's a wait threshold, not a throughput knob, and a no-op when there's no contention. Matches repowise's hardening (recommendations doc §1.8). `journal_mode=WAL` and `foreign_keys=ON` were already set.
- The MCP server no longer fails every tool call when a project's `.codesage/config.toml` is malformed. `load_embedding_config` now logs a warning and falls back to `EmbeddingConfig::default()` on read or parse error, so structural tools (`assess_risk`, `find_coupling`, `find_symbol`, `find_references`, `list_dependencies`, `impact_analysis`, `export_context`) keep serving the project. `search` will fail at vec-table lookup if the indexed model differs from the defaults, a narrower, clearer failure than a TOML parse error on every tool call. The CLI path (`codesage index`, `codesage search`, etc.) keeps its loud-fail behavior on purpose: an interactive user wants to know their config is broken. Pattern from Serena #1424 + repowise #94 (recommendations doc §1.9).
- `bench/generate-llm-corpus.py` generates LLM-as-judge eval cases by sampling source files in a project, asking `codex exec` to invent a natural-language search query for each one, and emitting CodeSage's existing corpus YAML. Produces queries that read like an engineer's search-box phrasing rather than the git-commit subjects of the existing corpora, which is much harder for retrieval. Demo on ripgrep (5 cases, `bench/corpora/ripgrep-llm-eval.yaml`): r@5 0.40 vs 0.80 on the commit-subject corpus, median first-hit 6 vs 2. Commit-subject corpora top out near ceiling and don't differentiate retrieval improvements; LLM-judged queries expose the headroom. Sampling skips tests, vendor, generated, lockfiles, and files outside the 30-500 line band; deterministic via `--seed`. Verify-step (separate codex call to filter false-positive labels) and category labels (semantic / architecture / symbol) are noted in the docstring as a follow-up. Pattern from Semble's `benchmarks/data.py`.
- `bench/codesage-bench-runner` now reports `mean tokens to first relevant hit` per Semble's headline metric. Counts cl100k_base tokens (via `tiktoken`) of every chunk an agent would have consumed in rank order before hitting an expected file. Misses are charged a fixed 32k-token penalty so a single MISS doesn't make the average unbounded. Per-case scorecard adds a `tokens→hit` column; the `<!-- METRICS: ... -->` line gains `mean_tokens_to_hit=<int>` when tiktoken is installed (the runner falls back gracefully without it). On the bundled corpora today: nest 267 tokens/query (5/5 hit), ripgrep 6,753 (4/5 hit, the MISS adds the 32k penalty). For comparison, Semble's published baseline of "ripgrep + read file" is 45,692 tokens.
- `search` now runs a non-candidate stem scan on bare-symbol queries: if no chunk in the top-50 candidate pool matches the file whose stem is the queried symbol (snake_case or kebab_case-normalized: `ModuleRef` matches `module_ref.py`, `module-ref.ts`, or `ModuleRef.java`), we fetch that file's chunks directly and inject any whose content contains a definition of the symbol. The injected chunk enters the pipeline with score 0; downstream `apply_definition_boost` lifts it by `3 * max_score * 1.5` (file-stem bonus), then path-penalty / cross-encoder / saturation judge it normally. Backstop for embedding misses on small / oddly-chunked files. Default-on; opt-out with `CODESAGE_STEM_SCAN=0`. Validated on the nest index: `ModuleRef` query went from "definition not in top-5" to rank 1 (score 1.61, def chunk at `module-ref.ts:20`); `InstanceWrapper` unchanged because its definition file was already in the candidate pool. Symbol length floor at 3 chars to keep short identifiers from triggering N file scans. Pattern from Semble's `_scan_non_candidates`.
- `apply_definition_boost` (default-on, opt-out via `CODESAGE_DEFINITION_BOOST=0`) now also fires on NL queries that contain embedded CamelCase / camelCase tokens with an internal capital (e.g. "how does StateManager initialize?", "feat: add MulterOptions and MulterField interfaces"). Half-strength boost (1.5× max_score additive vs 3× for bare-symbol queries), since the user is asking *about* the symbol but may want explanatory context too. Pure acronyms (HTTP, XML) and single-capital words (Dockerfile, Default) are intentionally excluded; the regex requires an internal capital after a lowercase run, so only PascalCase / camelCase shapes match. Validated on the nest bench: `feat: add MulterOptions and MulterField interfaces for express platform configuration` moved its expected file from rank 2 → 1 (the only bench query containing a qualifying embedded symbol). Pattern from Semble's `boosting.py _boost_embedded_symbols`.
- `search` now boosts candidate chunks that contain a language-keyword definition of a queried bare symbol (`fn foo`, `class FooBar`, `defmodule Phoenix.Router`, etc.). Triggered only when `is_symbol_query` accepts the query: namespace-qualified, snake_case, CamelCase, leading-underscore, or starts-with-uppercase. NL queries (commit subjects, "how does X work" prose) are provably inert, so the bundled bench corpora (all NL git-commit subjects) showed all 10 cases identical with vs without. Manual A/B against the nest index on bare-symbol queries: `ApplicationConfig` definition chunk surfaced from off-top-5 to rank 1 (0.76 → 1.45); `MicroservicesModule` similarly (0.65 → 2.57). Boost is additive `3 * max_score`, with a 1.5× multiplier when the file stem matches the symbol name (snake_case-normalized: `login_controller.rs` matches `LoginController`). `typedef` is intentionally not in the keyword list (its `keyword TYPE NAME` shape can't be expressed in the namespace-prefix regex; `find_symbol` covers it). 17 keywords from Rust/Python/JS/TS/Go/PHP/Elixir/Kotlin/Scala/Swift/C#/Java. Default-on; disable with `CODESAGE_DEFINITION_BOOST=0`. Pattern from Semble's `boosting.py _boost_symbol_definitions`. 13 unit tests cover the symbol-vs-NL gate, namespace stripping, definition-vs-reference matching, and the file-stem bonus.
- `search` now applies file-saturation decay after the cross-encoder reranker so a single file can't monopolize the top-K. Walks results in score order; the Nth chunk from a file (N≥2) gets its score multiplied by 0.5^(N-1). Then re-sorts. Threshold and decay match Semble's `ranking/penalties.py` (THRESHOLD=1, DECAY=0.5). Default-on; disable with `CODESAGE_FILE_SATURATION=0`. Validated on bundled corpora: nest aggregate unchanged (each expected file already had only 1 chunk in top-10), ripgrep aggregate unchanged but the diversity mechanism is observable on a pre-existing MISS case where noise jumped 1→9 distinct files in the top-10 (saturation pulled 8 single-chunk files in to replace 8 redundant chunks of the same file). Zero regressions on either corpus. 5 unit tests cover the no-op (one-chunk-per-file), 2nd/3rd chunk decay arithmetic, the diversity-promotes-distinct-file case, and empty input.
- `search` now applies multiplicative path-based penalties to results before reranker blending. Test/bench files (`TEST_LIKE_EXCLUDE_PATTERNS`), `compat`/`_compat`/`legacy`/`_legacy` directory segments, and `examples`/`_examples` directory segments get 0.3×; re-export barrels (`__init__.py`, `package-info.java`) get 0.5×; TypeScript declaration files (`*.d.ts`) get 0.7×. Penalties stack multiplicatively (a test in `compat/` gets 0.09×). Singular `example` is intentionally NOT a trigger so the `com.example.*` Java/Kotlin namespace is unaffected. Default-on; disable with `CODESAGE_PATH_PENALTY=0` if a real-world corpus regresses. Validated on the bundled nest and ripgrep eval corpora: nest median first-hit improved from rank 2 → 1 across 4 of 5 cases (the previously-#2 production code climbs over previously-#1 test/example chunks); ripgrep saw zero rank changes (no test files in top-10 candidates for those queries) and one demoted noise unit on an existing miss. No regressions on either corpus. Pattern ported from Semble's `ranking/penalties.py`. Companion to the test-inclusive indexing change above; without that, tests wouldn't be in the candidate pool to demote in the first place.
- Test and bench files are now indexed structurally and semantically. Previously `DEFAULT_EXCLUDE_PATTERNS` dropped them at file discovery, so `find_references` could not see callsites in tests, `find_symbol` could not find test fixtures, and `search` had no test code to demote even when the user wanted it. The list is now split: `HARD_EXCLUDE_PATTERNS` (vendored deps, build outputs, lockfiles, docs, IDE state) is applied at discovery; `TEST_LIKE_EXCLUDE_PATTERNS` (the existing test/bench glob set, already used by the git-history layer) is no longer subtracted from `DEFAULT_EXCLUDE_PATTERNS` and stays available for the search ranker to demote at rank time. Index size grows ~25–100% on real codebases (measured: nest +67%, ripgrep +25%, codesage +99%) and `find_references` accuracy improves substantially (nest reference count +217%, 12,555 → 39,804). The git-history `compile_excludes` filter that subtracted `TEST_LIKE` from `DEFAULT` is now redundant and removed. The `codesage init` config template comment updated accordingly.
- `assess_risk` score now includes import-cycle membership as a sixth signal. New fields on `RiskAssessment`: `in_cycle: bool`, `cycle_size: u32`, `cycle_files: Vec<String>` (other members of the SCC, excluding the file itself). The score blend rebalances to make room for the new term: churn 0.35 (unchanged), fix 0.20 (unchanged), dependents 0.10 (was 0.15), coupling 0.10 (was 0.15), test_gap 0.15 (unchanged), cycle 0.10 (new). Cycle term value: `(cycle_size - 1) / 4` clamped to 1.0, so a 2-file cycle contributes 0.025, a 3-file 0.05, a 4-file 0.075, and 5+ file 0.10. When `in_cycle` is true, a new note like `"in import cycle of 4 files: B.php, C.php, D.php"` joins the existing decomposition notes. Reuses the iterative Tarjan SCC machinery already powering `assess_risk_diff.cycles_touching_patch`, so no new graph code. Donor pattern from sentrux's structural acyclicity metric, reimplemented per-file. Three new tests cover the cycle signal, the no-cycle case, and the score-lift on a quiet file in a cycle; all 34 prior risk tests pass with the rebalanced weights.

### Fixed

- `codesage init` now writes `model = "jinaai/jina-embeddings-v2-base-code"` and `device = "gpu"` as the default. Validated 2026-05-02 against four codebases (one PHP, one C, one Rust, one TypeScript) using LLM-judged corpora generated by `bench/generate-llm-corpus.py`: Jina-code-v2 wins on every aggregate on every project (−6 to −18pp miss rate, +6 to +18pp recall@10, −9 to −26% mean tokens to first hit). Indexing is ~5× slower per chunk and the DB ~2× larger (768d vs 384d), but the new GPU-fallback hard-fail check (below) prevents the silent CPU degradation that motivated the prior conservative `device = "cpu"` default. Users without CUDA can edit two lines back to MiniLM/cpu. The commit-subject corpora that previously drove the "MiniLM beats Jina" conclusion were vocabulary-saturated at ceiling and didn't expose Jina's lift on paraphrased natural-language queries.
- `Reranker::new` now applies the same silent-CUDA-fallback hard-fail check shipped for `Embedder::new` last commit. Previously the reranker session would register CUDA "successfully" and quietly run on CPU when libcuda failed to bind, just like the embedder did before. Same `/proc/self/maps` probe, same `CODESAGE_ALLOW_CPU_FALLBACK=1` bypass. The shared helper `model::require_cuda_libs_mapped` is now `pub(crate)` so both call sites use one implementation.
- `Embedder::new` now hard-fails with an actionable error when `device = "gpu"` was requested but ORT silently fell back to CPU. Detected by inspecting `/proc/self/maps` after session commit (Linux only): if `libcuda.so` and `libcudart.so` aren't both mapped into the process, refuses to continue. Caught a real failure mode where a flip-all script reindexed one project on CPU for 11+ minutes despite a `Successfully registered CUDAExecutionProvider` log line, `/proc/self/maps` had zero CUDA entries. Bypass for tests / mixed-mode setups: set `CODESAGE_ALLOW_CPU_FALLBACK=1`. Missing-only-cuDNN-or-cuBLAS produces a `WARN` (per-op fallback is normal for some attention shapes); both libcuda and libcudart missing is a hard error.
- `codesage cleanup` now treats only actual vec0 chunk tables as vector tables, so the active `{chunk_table}_fts` sidecar is preserved. When cleanup drops an orphan vec table, it drops that table's matching FTS and FTS vocab sidecars too.
- MCP structural tools (`find_symbol`, `find_references`, `list_dependencies`, `impact_analysis`, `export_context`, `find_coupling`, `assess_risk`, `assess_risk_batch`, `assess_risk_diff`, `recommend_tests`, `session_start`, `session_end`) no longer load the embedding model or require CUDA just to open the project database. Symbol-based `export_context` still uses existing semantic chunks when the configured model table is already present, without constructing the embedder.
- `codesage export --symbol` now avoids loading the embedding model too, matching MCP symbol export. No-embedder symbol export now selects chunk tables through exact persisted model metadata, so sanitized model-name collisions do not read chunks from the wrong model; case-only SQLite table-name collisions are rejected before they can bind a colliding model to the wrong chunks. Legacy pre-metadata table detection requires the exact sanitized model prefix followed by a numeric dimension suffix, so prefix-adjacent models do not trigger false rebuild errors. Multiple recorded tables for the same model are reported as ambiguous. Upgraded databases with populated pre-metadata chunk tables now get a clear `codesage index --full` rebuild instruction instead of silently dropping semantic context.
- `codesage index` now fails loudly when semantic model setup fails, unless `--no-semantic` was explicitly requested. A GPU-configured project run by a non-CUDA binary no longer reports a successful semantic index after silently skipping embeddings.
- Semantic incremental indexing now tracks semantic-file hashes separately from structural-file hashes and scopes them to the active chunk table. This avoids stale chunks when a previous `--no-semantic` structural index refreshed file hashes, when a changed file becomes unchunkable, or when switching embedding models. Opening a chunk table now also repairs a missing or empty FTS sidecar from existing vec chunks, so upgraded/pre-FTS indexes and databases affected by an older cleanup run regain BM25 coverage without requiring a full semantic reindex. Full semantic reindexing rebuilds legacy chunk tables that predate exact model metadata, and semantic removal stats now include metadata-only orphan cleanup.
- Hybrid BM25+semantic search now applies requested path filters to BM25 candidates before RRF fusion, preventing exact literal matches outside the requested path set from leaking into filtered results.
- Search pagination now returns an empty result page when `offset` is at or beyond the result count instead of falling back to the first page, and applies pagination after BM25 fusion, symbol boosts, and reranking so pages reflect the final ranked order.
- `codesage doctor` now verifies the `post-rewrite` hook in addition to `post-commit`, `post-merge`, and `post-checkout`, matching the hook set installed by `codesage install-hooks`.

[0.5.0]: https://github.com/iliaal/codesage/releases/tag/v0.5.0

## [0.4.5] - 2026-04-25

### Added

- C++ as a supported language. New `Language::Cpp` variant, `tree-sitter-cpp` dependency, `cpp.scm` symbol query, and `cpp_refs.scm` reference query. Symbol coverage: free functions, in-class methods (declared and defined), out-of-line method definitions (`void Foo::bar() {}` resolved to `Foo::bar`), constructors / destructors, operator overloads (including reference-return forms like `Foo& operator=`), classes / structs / unions, plain enums + `enum class`, typedefs, `using` aliases, C++20 concepts, and `#define` macros. Template-wrapped definitions are captured automatically (the inner definition node still matches its pattern regardless of the `template_declaration` wrapper). Reference coverage: `#include`, bare / qualified / member / template-function calls, `new T` / `new ns::T` / `new T<U>` instantiations, base-class clauses (bare, qualified, and template-typed), and `using` declarations. Qualified names walk enclosing namespaces (including the C++17 `namespace A::B` form). Honest caveat: tree-sitter does not expand macros, so libraries that hide `class`/`namespace` behind project-specific macros (e.g. nlohmann/json's `NLOHMANN_BASIC_JSON_TPL_DECLARATION` and `NLOHMANN_JSON_NAMESPACE_BEGIN`) lose those symbols. The macro turns the surrounding declaration into an `ERROR` node and the structural query finds nothing. File source recognition: `.cpp`, `.cc`, `.cxx`, `.c++`, `.cppm`, `.ixx`, `.hpp`, `.hh`, `.hxx`, `.h++`, `.tpp`, `.ipp` are always C++. `.h` defaults to C; the discovery layer auto-flips it to C++ for any project that also contains an unambiguous C++ extension (no config knob). `.c` always stays C, even in a C++ project.
- `assess_risk_diff` now reports import cycles that involve patch files. New `cycles_touching_patch[]` field on `RiskDiffAssessment` lists each strongly-connected component of size ≥2 in the file-level import graph where at least one member is in the patch's file list. Each entry carries `members` (sorted repo-relative paths), `size`, and `max_churn_file` (highest-churn member, used as a "most likely refactor site" heuristic; often the right place to break the cycle). When non-empty, a summary note like `"2 import cycle(s) involve patch files (largest: 3 files)"` lands in `summary_notes` for PR-description inclusion. Edges are derived from the existing `refs` table (kind = import / include / inheritance / trait_use resolving through `symbols.name` or `symbols.qualified_name`), so no new data collection. Uses an iterative Tarjan's SCC so deep include chains (php-src-scale) don't blow the stack. Honest caveat documented in the MCP tool description: we detect cycles the patch *touches*, not cycles the patch *introduced*. We don't have a pre-patch index to diff against, so pre-existing cycles involving patched files get reported too. Recommendations doc §1.1 (source: SocratiCode `codebase_graph_circular`, GitNexus cycle detection). 4 new tests cover two-file cycles, three-file diamonds, patches outside the cycle (not reported), and linear acyclic graphs.
- Advisory file-lock coordination for concurrent `codesage` writers. `index`, `git-index`, and `cleanup` now take an exclusive `flock` on `.codesage/indexing.lock` at startup (stdlib `File::try_lock`, no new dep). If another writer already holds it, the second process exits 0 with `another codesage indexer is running on <path> — skipping` instead of colliding at the SQLite layer and emitting a scary `Error: database is locked`. Matters most for `install-hooks`-registered background hooks (`post-commit`, `post-merge`, `post-checkout`, `post-rewrite`), where rapid commits or a `git pull` during a manual index used to spam hook logs with SQLite contention errors. The concurrency-audit finding from recommendations doc §2.4 confirmed no data was at risk, but the UX looked like a bug; this eliminates the class of error. Re-run `bench/concurrency-audit.py` on any onboarded project to verify.
- Gated hybrid BM25+semantic retrieval (recommendations doc §2.1 accepted). New FTS5 sidecar tables `{chunk_table}_fts` are created alongside each vec0 chunk table and populated in lockstep during `insert_chunks`. On `search`, a gate function (`query_has_rare_literal`) decides whether the query contains a distinctive literal: backticked identifiers, `::` scope resolution, `*.ext` globs, dotted-identifier pairs like `moduleref.create`, or long (≥8 char) code-shaped tokens with <1% corpus DF. When the gate fires, BM25 results are fetched from the FTS5 sidecar and fused with the semantic ranking via weighted Reciprocal Rank Fusion (BM25 weighted 2x). The cross-encoder reranker is skipped in the gated path because it consistently demotes literal-match wins (the exact failure mode the original `project_hybrid_bm25_rrf.md` memo warned about). Rare-literal-shaped queries that miss from plain semantic retrieval (the memo's predicted failure mode on mechanism-heavy external corpora) are the specific target; everything else keeps the semantic-only path unchanged. Measured on canary corpora: ripgrep miss@10 20% → 13% (−7pp), nest miss@10 10% → 3% (−7pp), zero regressions.
- `find_coupling` (MCP and CLI) now returns `CouplingReport { coupled, file_indexed, file_commits, note? }` instead of a bare `Vec<CoChangeEntry>`. Agents should read `response.coupled` for the ranked list. Motivation: retrospective session analysis showed 59% of `find_coupling` calls returned `[]` with no context, leaving the agent unable to tell apart the three causes: file never indexed, file has history but no co-change pair crosses the min-count=3 threshold, or path shape doesn't match the index. The new `note` field disambiguates each case with a concrete hint (run `codesage git-index`, verify path shape, or accept that this file changes in isolation). `file_indexed` and `file_commits` are always present, so even non-empty results carry enough context for the agent to judge a thin response.
- `assess_risk_diff` now clusters per-file detail when a patch touches ≥5 files from one directory. The crowded directory's entries move from `files[]` into a new top-level `clustered_directories[]` field (top-3 files by score preserved in full detail, the rest listed by name as `omitted_files`). Rollup arrays (`test_gap_files`, `wide_blast_files`, `fix_heavy_files`, `hotspot_files`) still list every clustered file, so cross-referencing a cluster back to a specific concern still works. Small patches (≤4 files per directory) keep the original flat shape, so agent prompts written against the prior schema keep working without changes. Addresses recommendations doc §1.5 after retrospective session-log analysis measured this as the real cost center (p95 24 KB responses on this tool alone).
- Stronger MCP tool descriptions for `find_symbol`, `find_references`, and `search` that explicitly say "prefer over Grep for code-symbol lookups" and call out the specific disambiguation failure modes (grep mixing definitions, comments, and string literals). Session-log analysis showed agents reach for Grep on patterns codesage answers in one call; sharper descriptions are the first intervention.
- Drift instrumentation for the structural/semantic index. New `structural_index_state` table (migration `0002`) records the HEAD SHA each successful `codesage index` run built against. `codesage status` and `codesage doctor` now show an `index-drift` indicator (`fresh`, `N commits behind HEAD`, `not an ancestor of HEAD` for rebases, or `never indexed`). The MCP server appends one JSON line to `<project>/.codesage/drift.log` the first time it resolves a project in a session, bounded to the last 10,000 lines. No auto-reindex behavior: this is pure measurement so we can characterize how often git-hook drift happens in real usage before deciding whether to build the content-hash backstop (recommendations doc §1.3).

### Changed

- `bench/codesage-bench-runner` scorecard output now includes a full metadata header: project HEAD SHA, repo size (file + LoC counts), corpus + case count + top-N, codesage version, embedding model + device, reranker, explicit baseline-for-comparison slot, and ISO run timestamp. Adds a "measured quantities" / "NOT measured" block so the honesty gap (no agent tool-call counts, no wall-clock-vs-grep) is visible in the output itself. New trailing "Quotable one-liner" copies all metadata into a single sentence suitable for external communication; the machine-parseable `METRICS` HTML comment gains the new fields for downstream tooling. Optional `--baseline "ripgrep 14.1.0 (grep -rn)"` flag (or `CODESAGE_BENCH_BASELINE` env) fills the baseline slot. Informational only, does not run a comparison tool. Template shape follows landscape-sweep item 1.6 in `notes/20260424-reference-tool-recommendations.md`.

### Fixed

- MCP tool params now accept integer fields encoded as JSON strings (`"limit": "5"` alongside `"limit": 5`). Strict `Option<usize>` deserialization was failing with `invalid type: string "5", expected usize` on ~10% of `find_coupling` calls; retrospective session-log analysis (`bench/analyze-codesage-quality.py`) found agents occasionally emit stringy numbers, which is standard LLM JSON behavior and not something the protocol should reject. Applies uniformly to `limit`, `offset`, and `depth` across `CouplingParams`, `ImpactParams`, `ExportContextParams`, and `SearchParams`. Genuinely non-numeric strings still error, and the error now quotes the offending value for diagnosability instead of a generic type-mismatch message.
- `codesage status` no longer errors with `no such table:` on projects opened without a selected embedding model. Root cause: `cmd_status` opened the DB via `Database::open()` (which leaves `chunk_table` empty) and then called `chunk_count()`, which interpolated the empty table name into its SQL. Status now calls a new `total_chunk_count()` that sums across every vec0 chunk table in the DB, a more useful number anyway, since DBs that have been benchmarked across multiple models carry orphan chunk tables cleanup hasn't dropped. Zero vec tables returns 0 instead of failing.

### Security

- Bumped transitive `openssl` crate to 0.10.78 (from 0.10.77) to pick up fixes for CVE-2026-41676, CVE-2026-41677, CVE-2026-41678, CVE-2026-41681, and GHSA-hppc-g8h3-xhp3. Four of the five are high-severity memory-safety bugs in rust-openssl callbacks and AES key wrap. CodeSage pulls `openssl` transitively via `native-tls` (used by `hf-hub` for model downloads and `ort-sys` at build time), so the exposure is limited to TLS paths exercised during model fetches, but the bump is cheap and closes the Dependabot alerts.
- Bumped transitive `rustls-webpki` to 0.103.13 (from 0.103.12) for RUSTSEC-2026-0104 (reachable panic in CRL parsing). Pulled via `rustls` → `ureq` / `hyper-rustls` / `tokio-rustls` on the same model-download and reqwest paths. Clears the scheduled `cargo audit` workflow failure.

[0.4.5]: https://github.com/iliaal/codesage/releases/tag/v0.4.5

## [0.4.0] - 2026-04-16

### Added

- Go language support. Parses functions, methods (with pointer and value receivers), structs, interfaces, type aliases, and constants. Qualified names use `ReceiverType.MethodName` convention. References track imports and function/method calls. Test discovery already recognized `_test.go` convention from v0.3.0; now the parser can index Go source files.

### Fixed

- MCP server no longer dies on mutex poisoning. The per-server caches and per-instance Embedder/Reranker locks use `parking_lot::Mutex`, which has no poison state, so a panicked handler can no longer take the whole stdio transport with it.
- MCP `search` and `export_context` no longer silently degrade when the configured reranker fails to load. Reranker init errors now propagate to the agent as structured errors with model/device context instead of being swallowed.
- `Reranker::new` now bails when GPU is requested but the binary was built without the `cuda` feature, matching `Embedder::new`. Previously fell through to CPU silently.
- MCP error responses now include the full anyhow cause chain (`{:#}`) so root causes survive across tool boundaries.
- DB row decoders no longer silently drop rows on schema drift or type mismatch. All 15 `filter_map(|r| r.ok())` / `flatten()` sites in `storage::Database` now propagate `rusqlite::Error`; unknown `SymbolKind` / `ReferenceKind` values surface as typed conversion errors instead of being relabelled as `Function` / `Call`.
- Malformed `.codesage/config.toml` is now a hard error instead of a silent revert to defaults (MiniLM/CPU/empty excludes). `load_project_config` and MCP `load_embedding_config` return `Result` and surface parse errors with path context.
- `parse_log` drops commits with unparseable timestamps and changes with unparseable add/delete counts instead of fabricating zeros that were indistinguishable from legitimate `ts=0` or zero-line changes. Reports a one-line summary when any lines were dropped.
- `is_ancestor` now distinguishes spawn failure (propagated) from exit-1 / exit-128 (fall back to full rescan with a warning). A broken `git` install is no longer silently hidden as "rebased history".
- `install-hooks` now propagates `current_exe()` failures instead of silently writing a hook that embeds the literal `codesage` path.
- `assess_risk` no longer swallows errors from internal `impact_analysis` and `test_sibling_exists`. A DB failure during risk computation surfaces with context instead of silently lowering the score.
- Graph query pipeline (`extract_known_symbols`, `annotate_with_symbols`, `impact_analysis`, `export_context`, `export_context_for_symbol`, `add_related_from_file`) propagates internal DB errors instead of converting them into "no matches" / "no symbols".
- `churn_percentile` now distinguishes "no git row" (Ok(0.0)) from DB error (Err), so a broken git-index doesn't silently lower risk scores.

### Changed

- Orphan-file cleanup (structural + semantic indexers) now runs inside a single transaction instead of one autocommit per deleted file. On a post-rename or mass-delete index this removes N fsyncs.
- Incremental indexing (structural + semantic) replaces its N+1 `get_file_hash` pattern with a single-query `all_file_hashes` preload. On 25k-file repos this cuts thousands of SQL round-trips to one sequential scan.
- Incremental git-history indexing preloads `git_co_changes` pair keys once (`all_co_change_pairs`) instead of running `SELECT COUNT(*)` per delta pair inside the write transaction. Uses `HashMap<String, HashSet<String>>` so membership probes are alloc-free.
- Search boost path now calls `symbol_exists` (LIMIT 1 probe) instead of `find_symbols` when all it needs is non-emptiness for a token.
- `annotate_with_symbols` batches its per-file symbol lookup via `symbols_for_files`, replacing N queries with one multi-path query. Same batching applied to semantic chunk augmentation during indexing.
- Tree-sitter symbol and reference queries now compile once per language into `LazyLock<QuerySpec>` statics (with cached capture indices) instead of being recompiled on every file parse. On a 25k-file repo this removes 50k `Query::new` invocations and their `capture_index_for_name` scans.
- `Database::insert_chunks` takes `&[(&str, u32, u32, &[f32])]` instead of `&[(String, u32, u32, Vec<f32>)]`. Semantic indexing stops cloning chunk text and embedding vectors just to satisfy the API; on repo-sized batches this saves hundreds of megabytes of redundant allocation.
- `embedding_to_bytes` uses a single memcpy on little-endian targets instead of per-element `to_le_bytes`. The function is hit once per chunk write and once per search query.
- Reranker `score_batch` stops building an intermediate `Vec<(String, String)>` for tokenizer pairs; it now borrows query + doc refs directly.
- `Database::remove_file` now cascades the deletion to `git_files` and `git_co_changes`. Deleted files no longer linger in `find_coupling` / `assess_risk` output after an index refresh.
- Schema migrations now live in a registry (`MIGRATIONS` + `schema_migrations` table) rather than as hand-wired function calls inside `init_db`. Adding migration `0002`, `0003`, ... is now a one-line addition. The first migration (`0001_refs_name_tail`) is recorded on both fresh and legacy databases so subsequent init calls are no-ops.
- `crates/graph/src/git_history.rs` (1149 lines) split into `git_history/{mod.rs, indexer.rs, risk.rs, tests_rec.rs}`. Public API unchanged.
- `crates/storage/src/db.rs` (1230 lines) split into `db/{mod.rs, structural.rs, semantic.rs, git_hist.rs}` via `impl Database` blocks per concern. Public API unchanged.
- MCP tool responses now use the structured `CallToolResult` shape (`isError: true` on failure per MCP spec, `structured_content` on success alongside the pretty-printed text). MCP clients can programmatically distinguish errors from successful results instead of regexing "Error: " strings.
- `ImpactTarget::from_hint` and `ExportRequest::from_target` in the protocol crate centralize the CLI↔MCP classification/construction helpers. Previously duplicated (with slight shape differences) between `cli::main` and `cli::mcp`.
- CLI + library crates now log via the `tracing` crate instead of raw `eprintln!`. `tracing_subscriber` initializes at binary startup writing to stderr (keeps stdout clean for the MCP transport and CLI JSON output). Log level follows `RUST_LOG`, defaults to `info`.
- Hand-rolled `DistRow` newtype + BinaryHeap in the multi-language search merge path replaced by a `sort_by` on the merged vec. No behavior change.
- Duplicated `format_bytes` / `git_common_dir` helpers in `cli::main` and `cli::doctor` pulled into `cli::util`. `format_bytes` now uses GiB/MiB/KiB consistently (doctor previously reported GB/MB/KB powers-of-1024 with different labels).

[0.4.0]: https://github.com/iliaal/codesage/releases/tag/v0.4.0

## [0.3.3] - 2026-04-15

Test discovery for Laravel/Symfony mirror-tree projects + test backfill.

### Added

- `recommend_tests` now finds tests for Laravel mirror-tree layouts. Source at `app/<rest>/<file>.php` resolves to tests at `tests/{Unit,Feature,Integration,Browser}/<rest>/<file>Test.php`. Previously only flat `tests/Unit/FooTest.php` was checked, missing tests like `tests/Integration/Actions/CredentialingApplication/ExportZipActionTest.php`.
- `recommend_tests` now finds tests for Symfony mirror-tree layouts. Source at `src/<rest>/<file>.php` resolves to test at `tests/<rest>/<file>Test.php` (no Unit/Feature subdir; tests/ mirrors src/ directly).

### Fixed

- Inline unit tests for `accumulate()` cover the v0.3.1 source↔test pair filter (previously verified only via integration). Pins down the rule: source-test pairs are kept; test-test pairs are skipped.

[0.3.3]: https://github.com/iliaal/codesage/releases/tag/v0.3.3

## [0.3.2] - 2026-04-15

Performance fix.

### Fixed

- `codesage git-index` was issuing one fsync per upserted row. On large repos like php-src (~25k files + ~10k pairs per worktree) this burned multi-minute disk waits in `jbd2_log_wait_commit`, visible as ~1% CPU per process. Now wraps clear + every upsert in a single SQLite transaction (one fsync per indexer instead of N). Estimated 10-20x speed-up on large repos with the same disk; bigger when multiple indexers share the same disk journal.

[0.3.2]: https://github.com/iliaal/codesage/releases/tag/v0.3.2

## [0.3.1] - 2026-04-15

Bug-fix release for two issues exposed by dogfooding 0.3.0 against php-src.

### Fixed

- `codesage git-index` was dropping test-like files from co-change pair generation entirely, which made `recommend_tests`'s `coupled` section empty for codebases where tests are the primary partner of source changes (e.g., php-src `.c` ↔ `.phpt`). Now only test↔test pairs are skipped (which is the actual noise); source↔test pairs are kept (which is the signal `recommend_tests` needs).
- `recommend_tests` for `.c` / `.h` source files now lists `.phpt` tests in `<dir>/tests/` as primary (php-src convention). Skips when the `tests/` directory has more than 50 files (typical of `ext/standard/tests/`), which is too noisy for "primary" and the agent should rely on coupling history instead.

### Required action

Re-run `codesage git-index --full` in any repo that was indexed under 0.3.0 to repopulate co-change pairs with the corrected logic.

[0.3.1]: https://github.com/iliaal/codesage/releases/tag/v0.3.1

## [0.3.0] - 2026-04-15

V2b slice 2: tools that change agent behavior per-task instead of just informing it.

### Added

- **`assess_risk_diff(project, file_paths[])`** MCP tool and `codesage risk-diff` CLI command. Aggregate risk for a set of files (the file list of a patch). Returns per-file decomposition plus rollups: `max_score`, `mean_score`, `max_risk_file`, and lists of files in each risk category (hotspot, fix-heavy, test-gap, wide blast radius). Output includes paste-ready `summary_notes` for PR descriptions. Use BEFORE submitting a patch to decide whether to add tests, split the change, or flag concerns.
- **`recommend_tests(project, file_paths[])`** MCP tool and `codesage tests-for` CLI command. Returns the tests an agent should run after editing a set of files. Two layers: `primary` (sibling tests resolved by language convention: `FooTest.php`, `foo.test.ts`, `test_foo.py`, `foo_test.go`, plus Rust integration tests under `crates/<name>/tests/*.rs`) and `coupled` (tests that historically change with the input files via git co-change history). Coupled entries are deduped against primary so each test appears once. Empty result means no test files in the index for these paths.
- Both new CLI commands accept positional file args or read newline-separated paths from stdin, so they compose with `git diff --name-only | codesage risk-diff` and similar pipelines.
- `discover::TEST_LIKE_EXCLUDE_PATTERNS`: subset of the default exclude list covering test and bench files. Exposed so `git_history` can split test files from hard-excluded files.

### Changed

- `codesage git-index` now keeps test and bench files in `git_files` so `recommend_tests` and `assess_risk` test-gap detection can find them. Test files remain dropped from co-change pair generation, so coupling rankings stay focused on production code. Re-run `codesage git-index --full` after upgrading to populate test files.

[0.3.0]: https://github.com/iliaal/codesage/releases/tag/v0.3.0

## [0.2.1] - 2026-04-15

Hardening release. New defensive mechanisms around accidentally committing private data plus the public-release CI surface (CI, secret scan, automated release notes from CHANGELOG).

### Added

- `codesage install-hooks` now installs a `pre-commit` hook when the repo contains `scripts/leak-check.sh`. The hook greps staged content against extended-regex patterns from `scripts/leak-patterns.txt` (tracked, shared) and `.git/info/leak-patterns.txt` (local-only, per-developer) and blocks the commit on a match. Bypass with `git commit --no-verify` when a false positive is intentional.
- `scripts/leak-patterns.txt` with default patterns for private-key material and common token formats (AWS, GitHub PATs, Slack, Stripe live keys).
- Pre-commit filename policy. The hook blocks any staged file whose name matches a secret/credential pattern: `.env*` (except `.example`, `.template`, `.sample`), `.secret`, `.secrets/`, `*.pem`, `*.p12`, `*.pfx`, `id_rsa*` / `id_dsa*` / `id_ecdsa*` / `id_ed25519*` (except `.pub` public-key variants), `credentials.json`, `service-account*.json`.
- `scripts/leak-check.sh` supports `--range A..B` and `--all` modes so the same script powers both the pre-commit hook and CI.

### Changed

- `.gitignore` excludes benchmark artifacts under `bench/` (results, corpora, history, scorecards) and common secret filenames (`.env*`, `*.pem`, `id_rsa*`, `credentials.json`, etc.) so local data never enters a commit by default. Template files (`.env.example`, `.env.template`, `.env.sample`) remain committable.

## [0.2.0] - 2026-04-15

Initial public release.

### Added

- Semantic search via MiniLM-L6-v2 embeddings (384d) with optional cross-encoder reranking (ms-marco-MiniLM-L6-v2). Query-token symbol boost runs before rerank; final scores blend 50/50.
- Structural graph: symbol definitions, references (imports, calls, inheritance), and file-level dependencies. Tree-sitter queries cover PHP, Python, C, Rust, JavaScript, and TypeScript.
- Change impact analysis via `codesage impact <symbol|file>` and the `impact_analysis` MCP tool. Walks reverse dependencies to a configurable depth and annotates each hop with distance and reason.
- Context export to JSON, markdown, or flat-text (gitingest-style) via `codesage export` and the `export_context` MCP tool. Optionally includes callers and callees.
- Git history intelligence. `codesage git-index` populates per-file churn (180-day exponential decay), fix ratio, total commits, last commit, and pairwise co-change weights. Two MCP tools consume it:
  - `find_coupling(project, file_path, limit)`: top files that historically change together (CLI: `codesage coupling <file>`).
  - `assess_risk(project, file_path)`: composite score from churn percentile, fix ratio, depth-2 dependent pressure, coupling pressure, and test gap. Emits notes you can paste into a PR description (CLI: `codesage risk <file>`).
- Incremental git history indexing with auto-refresh via git hooks. `codesage git-index` takes `--full` or `--incremental`; the default is auto (incremental when prior state is valid, else full). Rebased or force-pushed history falls back to full when the stored commit is no longer an ancestor of HEAD. Re-running against an unchanged HEAD returns in ~5 ms.
- `codesage doctor` health checks: binary, config, database, disk space, hooks, CUDA, models, MCP registration. Supports `--json`.
- `codesage-tools` Claude Code plugin. Slash commands: `/codesage-onboard`, `/codesage-reset`, `/codesage-reindex`, `/codesage-bench`, `/codesage-eval`. One global MCP server, routed per call by an absolute `project` argument.
- Husky-aware `codesage install-hooks`. Detects `core.hooksPath` and Husky markers, writes to `.husky/<name>`, and adds installed paths to `.git/info/exclude`. Installs `post-commit`, `post-merge`, `post-checkout`, and `post-rewrite`.
- Worktree-aware hooks. Each hook body uses `git rev-parse --show-toplevel` at runtime, so a single hook serves every worktree under a shared `.git/` common dir.
- Expanded default ignore patterns (~85 entries) covering tests, vendored dependencies, build outputs, and language caches. User `exclude_patterns` in `config.toml` extend the defaults instead of replacing them. Changelog files (NEWS, UPGRADING, CHANGELOG, HISTORY, RELEASE_NOTES) are excluded because they touch every commit and pollute co-change.
- MCP responses cap at ~8000 tokens with truncation metadata. Large outputs degrade gracefully instead of overflowing downstream contexts.
- Parallel indexing via Rayon with batched SQLite writes.
- Portable CUDA and ONNX Runtime discovery. The binary checks `CODESAGE_NVIDIA_LIBS`, then Python `site.getsitepackages()` and user site-packages, then standard system paths (`/usr/lib/x86_64-linux-gnu/nvidia`, `/usr/local/lib/nvidia`, `/opt/nvidia`). `ORT_DYLIB_PATH` overrides the ONNX Runtime location. `codesage doctor` reports how many NVIDIA lib directories it found.
- Bench plugin commands honor `CODESAGE_BENCH_CORPUS_DIR` (default: `./bench-corpora`). No hardcoded personal paths.
- Workspace-level versioning. `[workspace.package]` owns the version; every crate inherits via `version.workspace = true`, so releases bump in one line.

[0.2.1]: https://github.com/iliaal/codesage/releases/tag/v0.2.1
[0.2.0]: https://github.com/iliaal/codesage/releases/tag/v0.2.0

[0.6.0]: https://github.com/iliaal/codesage/releases/tag/v0.6.0

[0.7.0]: https://github.com/iliaal/codesage/releases/tag/v0.7.0

[0.7.5]: https://github.com/iliaal/codesage/releases/tag/v0.7.5

[0.8.0]: https://github.com/iliaal/codesage/releases/tag/v0.8.0

[0.8.1]: https://github.com/iliaal/codesage/releases/tag/v0.8.1

[0.9.0]: https://github.com/iliaal/codesage/releases/tag/v0.9.0

[0.10.0]: https://github.com/iliaal/codesage/releases/tag/v0.10.0

[0.11.0]: https://github.com/iliaal/codesage/releases/tag/v0.11.0

[0.12.0]: https://github.com/iliaal/codesage/releases/tag/v0.12.0

[0.13.0]: https://github.com/iliaal/codesage/releases/tag/v0.13.0

[0.14.0]: https://github.com/iliaal/codesage/releases/tag/v0.14.0

[0.15.0]: https://github.com/iliaal/codesage/releases/tag/v0.15.0

[0.16.0]: https://github.com/iliaal/codesage/releases/tag/v0.16.0

[0.17.0]: https://github.com/iliaal/codesage/releases/tag/v0.17.0

[0.18.0]: https://github.com/iliaal/codesage/releases/tag/v0.18.0

[0.19.0]: https://github.com/iliaal/codesage/releases/tag/v0.19.0

[0.20.0]: https://github.com/iliaal/codesage/releases/tag/v0.20.0

[0.21.0]: https://github.com/iliaal/codesage/releases/tag/v0.21.0

[0.22.0]: https://github.com/iliaal/codesage/releases/tag/v0.22.0

[0.23.0]: https://github.com/iliaal/codesage/releases/tag/v0.23.0

[0.24.0]: https://github.com/iliaal/codesage/releases/tag/v0.24.0

[0.25.0]: https://github.com/iliaal/codesage/releases/tag/v0.25.0

[0.26.0]: https://github.com/iliaal/codesage/releases/tag/v0.26.0

[0.26.1]: https://github.com/iliaal/codesage/releases/tag/v0.26.1

[0.27.0]: https://github.com/iliaal/codesage/releases/tag/v0.27.0

[0.28.0]: https://github.com/iliaal/codesage/releases/tag/v0.28.0

[0.29.0]: https://github.com/iliaal/codesage/releases/tag/v0.29.0

[0.30.0]: https://github.com/iliaal/codesage/releases/tag/v0.30.0

[0.30.1]: https://github.com/iliaal/codesage/releases/tag/v0.30.1

[0.31.0]: https://github.com/iliaal/codesage/releases/tag/v0.31.0

[0.32.0]: https://github.com/iliaal/codesage/releases/tag/v0.32.0

[0.33.0]: https://github.com/iliaal/codesage/releases/tag/v0.33.0

[0.33.1]: https://github.com/iliaal/codesage/releases/tag/v0.33.1

[0.34.0]: https://github.com/iliaal/codesage/releases/tag/v0.34.0

[0.35.0]: https://github.com/iliaal/codesage/releases/tag/v0.35.0

[0.36.0]: https://github.com/iliaal/codesage/releases/tag/v0.36.0

[0.37.0]: https://github.com/iliaal/codesage/releases/tag/v0.37.0

[0.38.0]: https://github.com/iliaal/codesage/releases/tag/v0.38.0

[0.39.0]: https://github.com/iliaal/codesage/releases/tag/v0.39.0

[0.40.0]: https://github.com/iliaal/codesage/releases/tag/v0.40.0

[0.41.0]: https://github.com/iliaal/codesage/releases/tag/v0.41.0

[0.42.0]: https://github.com/iliaal/codesage/releases/tag/v0.42.0

[0.43.0]: https://github.com/iliaal/codesage/releases/tag/v0.43.0

[0.44.0]: https://github.com/iliaal/codesage/releases/tag/v0.44.0

[0.44.1]: https://github.com/iliaal/codesage/releases/tag/v0.44.1

[0.45.0]: https://github.com/iliaal/codesage/releases/tag/v0.45.0

[0.46.0]: https://github.com/iliaal/codesage/releases/tag/v0.46.0

[0.47.0]: https://github.com/iliaal/codesage/releases/tag/v0.47.0

[0.47.1]: https://github.com/iliaal/codesage/releases/tag/v0.47.1

[0.48.0]: https://github.com/iliaal/codesage/releases/tag/v0.48.0

[0.49.0]: https://github.com/iliaal/codesage/releases/tag/v0.49.0

[0.50.0]: https://github.com/iliaal/codesage/releases/tag/v0.50.0

[0.51.0]: https://github.com/iliaal/codesage/releases/tag/v0.51.0

[0.52.0]: https://github.com/iliaal/codesage/releases/tag/v0.52.0

[0.53.0]: https://github.com/iliaal/codesage/releases/tag/v0.53.0

[0.54.0]: https://github.com/iliaal/codesage/releases/tag/v0.54.0

[0.55.0]: https://github.com/iliaal/codesage/releases/tag/v0.55.0

[0.56.0]: https://github.com/iliaal/codesage/releases/tag/v0.56.0

[0.57.0]: https://github.com/iliaal/codesage/releases/tag/v0.57.0

[0.57.1]: https://github.com/iliaal/codesage/releases/tag/v0.57.1

[0.58.0]: https://github.com/iliaal/codesage/releases/tag/v0.58.0

[0.59.0]: https://github.com/iliaal/codesage/releases/tag/v0.59.0

[0.60.0]: https://github.com/iliaal/codesage/releases/tag/v0.60.0

[0.61.0]: https://github.com/iliaal/codesage/releases/tag/v0.61.0

[0.62.0]: https://github.com/iliaal/codesage/releases/tag/v0.62.0

[0.63.0]: https://github.com/iliaal/codesage/releases/tag/v0.63.0

[0.64.0]: https://github.com/iliaal/codesage/releases/tag/v0.64.0

[0.65.0]: https://github.com/iliaal/codesage/releases/tag/v0.65.0

[0.65.1]: https://github.com/iliaal/codesage/releases/tag/v0.65.1

[0.65.2]: https://github.com/iliaal/codesage/releases/tag/v0.65.2

[0.65.3]: https://github.com/iliaal/codesage/releases/tag/v0.65.3

[0.65.4]: https://github.com/iliaal/codesage/releases/tag/v0.65.4

[0.65.5]: https://github.com/iliaal/codesage/releases/tag/v0.65.5

[0.65.6]: https://github.com/iliaal/codesage/releases/tag/v0.65.6

[0.65.7]: https://github.com/iliaal/codesage/releases/tag/v0.65.7

[0.65.8]: https://github.com/iliaal/codesage/releases/tag/v0.65.8

[0.66.0]: https://github.com/iliaal/codesage/releases/tag/v0.66.0

[0.67.0]: https://github.com/iliaal/codesage/releases/tag/v0.67.0

[0.68.0]: https://github.com/iliaal/codesage/releases/tag/v0.68.0

[Unreleased]: https://github.com/iliaal/codesage/compare/v0.68.1...HEAD
[0.68.1]: https://github.com/iliaal/codesage/releases/tag/v0.68.1
