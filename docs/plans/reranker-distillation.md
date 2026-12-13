# Code-Specialized Reranker Distillation & Sealed Holdout Plan

Date: 2026-12-12
Status: Completed; `IA0x00/codesage-reranker-minilm-l6-header` published and integrated into `MODEL_PINS` and default `codesage init` config. See `docs/plans/embedder-optimization.md` for Step 3.

## Objective

Improve CodeSage search ranking quality across all 9 supported languages without increasing GPU reranking latency or requiring users to re-index embeddings, verified against a fresh, sealed, repository-disjoint benchmark.

## Acceptance Criteria

Evaluated with `bench/compare-runs.py --cluster-key repo --gate` on the **one-time sealed holdout** (8 public repositories, 1 per target language, ~160 queries) plus the **local-only daily workload suite** (`~/ai/codesage-model-opt/local-eval-manifest.yaml`, outside git and never uploaded to Colab/HF) comparing baseline (`cross-encoder/ms-marco-MiniLM-L6-v2`) against the selected candidate:

- Mean `recall@10` delta `>= +0.02` (at least +2 percentage points)
- Seeded 95% cluster-bootstrap lower bound of `recall@10` delta `> 0`
- Mean MRR delta `>= -0.005`
- Miss-rate delta `<= +0.005`
- No repository cluster (`n >= 5`) with `recall@10` delta `< -0.02`
- Inference latency parity: 22.7M `MiniLM-L6` ONNX fused FP16 CUDA graph matches `cross-encoder/ms-marco-MiniLM-L6-v2` runtime shape and throughput
- Licensing: Apache-2.0 student (`cross-encoder/ms-marco-MiniLM-L6-v2`) distilled strictly from Apache-2.0 teachers (`Qwen/Qwen3-Reranker-4B` or `8B`) over permissively licensed repositories

## Scope & Architecture

### Strict 3-Way Repository Disjointness (`bench/reranker_distill/manifest.yaml`)

32 pinned public repositories (4 per target language: C, C++, Go, JavaScript, PHP, Python, Rust, TypeScript; Java excluded by preference), strictly disjoint from all 63 Semble repositories and all standing CodeSage corpora. Includes real PHP C/C++ extensions (`phpredis/phpredis`, `swoole/swoole-src`) in `train` so the distilled reranker learns Zend/PHP-API macros without exposing proprietary repositories:

- **Holdout (8 repos, 1/lang, ~160 queries):** Sealed evaluation only. Never used for training, teacher scoring, or model selection. Locked by `SEAL.json` with SHA-256 hashes of every YAML and commit SHA.
- **Dev (8 repos, 1/lang, ~160 queries):** Public unseen repos used to run zero-training control arms (baseline, header-augmented reranker input, `CODESAGE_FUSED_RERANK=1`) and compare candidate student checkpoints before unsealing Holdout.
- **Train (16 repos, 2/lang):** Mined for ~4,500-6,500 queries x up to 50 CodeSage-retrieved candidates (225k-325k pairs; ~150 sampled files/repo).
- **Local-only Workload Overlay (`~/ai/codesage-model-opt/local-eval-manifest.yaml`, outside git):** Evaluates daily working repos (private app repos, `php-src`, `codesage`, and local PHP extensions) strictly on-prem without committing private names/paths or uploading code externally.

### Query Diversity & Anti-Phrasing-Leak Split

- **Holdout & Dev:** ~50% real git-commit bug/feature queries (`source: git`) + ~50% natural-language behavior queries generated locally via `codex exec` (`source: codex-llm`), using `bench/generate-llm-corpus.py`'s leak filter (no filenames, paths, or declared symbols).
- **Train:** Real git-commit queries + bulk Colab-generated queries (Apache-2.0 `Qwen2.5-Coder-32B-Instruct` via vLLM) spanning three shapes: intent/behavior, bug-symptom, and identifier/API queries. Using distinct LLM families between training and holdout prevents phrasing-style overfitting.

### Reranker Header Observation

`crates/graph/src/semantic.rs` prepends `# <file_path>\n# <symbol> (<kind>)` to chunks stored in `vec0` for 7 languages, but skips C and Rust (`should_augment`). Adding an opt-in `CODESAGE_RERANK_HEADERS=1` flag (default off) in `crates/graph/src/search.rs` passes normalized `# <file_path>` + overlapping symbol headers to the reranker without double-prepending on already-augmented chunks. Both raw-content (`student-raw`) and header-aware (`student-header`) students are trained from the same privileged teacher scores and compared on Dev.

## Phases & Checkpoints

| Phase | Owner / Where | Deliverable | Exit Check |
|---|---|---|---|
| 1. Tooling & Manifest | Local (`bench/reranker_distill/`) | Manifest, disjointness validator, repo setup, eval builder, miner, eval runner, `CODESAGE_RERANK_HEADERS` opt-in, unit tests | `pytest scripts/tests/test_reranker_distill.py` + `bash scripts/sanity-check.sh --fast` pass |
| 2. Colab Notebooks | Local (`bench/reranker_distill/colab/`) | `01_generate_train_queries.ipynb` and `02_teacher_score_and_distill.ipynb` | Valid nbformat JSON, syntax-checked Python cells, resumable HF/Drive checkpointing |
| 3. Local Eval Setup | Local (`~/ai/codesage-model-opt/`) | Clone + index 9 Dev + 18 Holdout repos; generate Dev & sealed Holdout YAMLs + `SEAL.json` | All 27 repos clean in `codesage status --json`; Holdout sealed (`consumed: false`) |
| 4. Dev Baselines & Train Export | Local + HF confirm | Run Dev control arms (`baseline`, `headers`, `fused`); clone + index 27 Train repos; export `train_sources.jsonl.gz` + `train_git_queries.jsonl.gz` | Dev baseline JSONs valid under `compare-runs.py`; train export ready for approved upload to `IA0x00/codesage-reranker-distill-data` |
| 5. Colab Query Gen | Google Colab A100 (~$1) | Run `01_generate_train_queries.ipynb` -> `train_llm_queries.jsonl.gz` | ~6,000+ validated queries uploaded to private HF dataset |
| 6. Local Hard-Negative Mining | Local RTX 4080 (~3-5 min) | Pull `train_llm_queries.jsonl.gz`; run `mine_training_data.py --stage mine-candidates` -> `train_candidates.jsonl.gz` | 300k-450k `(query, chunk)` pairs (semantic + hybrid pools) ready for approved HF upload |
| 7. Colab Teacher Scoring & Distillation | Google Colab A100 (~$3-$10) | Run `02_teacher_score_and_distill.ipynb` -> `student-raw` & `student-header` ONNX FP32 + CUDA FP16 | Parity check passes; checkpoints in `IA0x00/codesage-reranker-minilm-l6-staging` |
| 8. Dev Selection & One-Time Holdout Gate | Local RTX 4080 | Select winner on Dev; run **one** sealed comparison on Holdout via `eval_suite.py` + `compare-runs.py --cluster-key repo --gate` | Record verdict, mark `SEAL.json` consumed; decide whether to integrate into `MODEL_PINS` and whether Phase 3 (embedder distillation) is needed |

## External Actions Requiring Explicit Approval

- Creating or pushing datasets/checkpoints to Hugging Face (`IA0x00/codesage-reranker-distill-data`, `IA0x00/codesage-reranker-minilm-l6-staging`, or public release repos).
- Running Colab notebooks (executed by the user in Google Colab with $200/month credits).
- Changing default shipped `MODEL_PINS` or default `CODESAGE_RERANK_HEADERS` / `CODESAGE_FUSED_RERANK` behavior in CodeSage.
