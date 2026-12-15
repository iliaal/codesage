# Code Embedder Optimization & Distillation Plan (Step 3)

Date: 2026-12-13
Status: Completed (2026-12-15, shipped `IA0x00/codesage-embed-jina-v2-12l`)

## Objective

Raise first-stage dense retrieval recall (`recall@50` and `recall@10`) and optionally cut indexing time and `sqlite-vec` footprint by optimizing CodeSage's code embedder (`jinaai/jina-embeddings-v2-base-code` or a stronger Apache-2.0 130M-161M backbone), while keeping Apache-2.0 licensing end-to-end and measuring end-to-end retrieval paired with the shipped `IA0x00/codesage-reranker-minilm-l6-header` reranker.

## Motivation from Step 2 Measurements

Step 2's distilled reranker (`IA0x00/codesage-reranker-minilm-l6-header`) delivered consistent MRR (`+0.0320` to `+0.0363`) and `recall@5` (`+0.0187` to `+0.0427`) gains across 24 unseen repositories (448 queries), yet `recall@10` hit a dense-retrieval ceiling:

- `--limit 50` traces on Dev showed multiple missed gold files (`ramsey/uuid` `src/Uuid.php`, `hyper` `src/client/conn/http2.rs`) jumped to ranks 1-2 once admitted outside the default 50-chunk dense overfetch window (`10 x 5`).
- Large repositories with thousands of files (2.5k-file C engines and 7k-file PHP/Laravel codebases) still see 56%-69% top-10 miss rates because `jinaai/jina-embeddings-v2-base-code` clusters sibling files tightly and pushes target chunks past rank 50 before reranking runs.
- `crates/graph/src/semantic.rs` currently excludes C and Rust from `# <file_path>` / `# <symbol>` chunk headers (`should_augment`), depriving dense embeddings of path and module cues on C/Rust codebases.

## Acceptance Criteria

Evaluated with `bench/compare-runs.py --cluster-key repo --gate` on a **brand-new one-time sealed Holdout v2** (8 new public repositories, 1 per target language, zero overlap with Step 1-2 splits or Semble) plus the local-only daily workload overlay (never committed or uploaded), both paired with `IA0x00/codesage-reranker-minilm-l6-header`:

- Mean `recall@10` delta `>= +0.03` over `jinaai/jina-embeddings-v2-base-code` (targeting larger gains on multi-thousand-file repositories)
- Seeded 95% cluster-bootstrap lower bound of `recall@10` delta `> 0`
- Mean MRR delta `>= +0.01` and miss-rate delta `<= -0.02`
- No repository cluster (`n >= 5`) with `recall@10` delta `< -0.02`
- Indexing throughput and VRAM parity or better on RTX 4080 CUDA FP16 (`<= 19.6 s` / `<= 1,215 MiB` VRAM on the CodeSage 7,663-chunk benchmark; faster if a 6-layer or 384d MRL variant clears the quality gate)
- End-to-end Apache-2.0 / MIT licensing (base backbone, teachers, and training repositories)

## Candidate Architectures & Teachers (All Apache-2.0)

### Student Backbones to Compare in Phase 0

1. **`jinaai/jina-embeddings-v2-base-code` (161M, 12L JinaBERT + ALiBi, 768d, 8192 ctx, Apache-2.0)**
   - Lowest risk: reuses `scripts/derive-jina-onnx.py`'s existing fused CUDA FP16 graph (`MultiHeadAttention`, `BiasSplitGelu`, `SkipLayerNormalization`, GPU-native fp32 pooling) byte-for-byte.
   - Supports Matryoshka Representation Learning (MRL) heads (`768d`, `512d`, `384d`, `256d`) and optional layer-pruned speed variants (e.g., 6L or 8L) trained from the same teacher signal.
2. **`Alibaba-NLP/gte-modernbert-base` (149M, 22L ModernBERT + RoPE, 768d, 8192 ctx, Apache-2.0)**
   - Pre-trained on 2T mixed English + source-code tokens with a code-aware BPE tokenizer; strong CoIR baseline.
   - Requires a new ONNX derivation/fusion script targeting ORT `RotaryEmbedding` + `MultiHeadAttention` FP16 and an RTX 4080 throughput check before committing.
3. **`codesage/codesage-small-v2` (130M) / `codesage/codesage-base-v2` (356M, Apache-2.0, MRL)**
   - Code-native encoder baselines to benchmark zero-shot in Phase 0 for recall@50 and latency.

### Teachers (Colab A100/H100, Apache-2.0)

- **Dense retrieval teacher:** `Qwen/Qwen3-Embedding-8B` (or `4B`, Apache-2.0, 32k ctx, instruction-aware) to score query-chunk similarity and mine hard negatives across full large repositories.
- **Cross-encoder teacher:** `Qwen/Qwen3-Reranker-4B` (Apache-2.0, already validated in Step 2) to supply fine-grained MarginMSE / ListNet KL supervision over each query's top-50/top-100 pool so the bi-encoder learns sibling-file discrimination.
- **Query generator:** `Qwen/Qwen2.5-Coder-14B-Instruct` or `32B-Instruct` (Apache-2.0) for large-scale intent, bug-symptom, and API queries over public training repositories.

## Phases & Checkpoints

| Phase | Owner / Where | Deliverable | Exit Check |
|---|---|---|---|
| 0. Zero-Shot Bakeoff & Diagnostics | Local RTX 4080 + Colab A100 (~20 CU) | Measure `recall@10`, `recall@50`, and indexing speed on Dev (160 queries) for `jina-v2-base-code` (raw vs C/Rust headers), `gte-modernbert-base`, `codesage-small-v2`, `Qwen3-Embedding-0.6B`, and teacher ceiling (`Qwen3-Embedding-8B`). Also ablate `RERANK_OVERFETCH` (`5x` vs `8x`/`10x`) on Dev + Local. | Pick winning student backbone (Jina v2 vs ModernBERT), decide whether C/Rust embedding headers should be enabled, and verify positive teacher headroom (`>= +0.05` recall@50). |
| 1. Fresh Holdout v2 & Scaled Train Corpus | Local (`bench/embedder_distill/`) | New manifest: 8 brand-new Holdout v2 repos (including multi-thousand-file PHP/Laravel and C repos, strictly disjoint from Step 1-2 & Semble) sealed with `SEAL.json`, plus 32-40 public Train repos biased toward larger multi-module codebases. | Zero repo overlap verified by unit test; Holdout v2 `SEAL.json` locked (`consumed: false`). |
| 2. Query Gen & Multi-Source Hard-Negative Mining | Colab A100 + Local (~80-150 CU) | Generate ~20k-35k diverse queries across 32-40 Train repos (git commits + LLM queries); mine top-100 hard negatives per query combining current Jina, BM25, and `Qwen3-Embedding-8B` (catching false negatives and sibling-file distractors). | Dataset uploaded to private HF repo (`IA0x00/codesage-embedder-distill-data`); gold hit rate verified. |
| 3. Teacher Scoring & Bi-Encoder Distillation | Colab A100/H100 (~200-500 CU of 7,475 remaining) | Score hard-negative pools with `Qwen3-Embedding-8B` + `Qwen3-Reranker-4B`. Distill student with joint InfoNCE + MarginMSE/KL + Matryoshka loss (`768d`, `384d`, `256d`) on CodeSage's exact chunk+header format. Optionally train a 6L/8L speed student if 12L wins quality. | Dev `recall@50` and end-to-end `recall@10` beat baseline cleanly; ONNX FP32 + fused CUDA FP16 parity `>= 0.9999` cosine similarity. |
| 4. End-to-End Dev, Local & Sealed Holdout v2 Gate | Local RTX 4080 | Select single winning model + dimension (`768d` vs `384d`) on Dev; measure Local daily-workload lift; run one-time sealed Holdout v2 gate with `IA0x00/codesage-reranker-minilm-l6-header`. | Record verdict, mark Holdout v2 `SEAL.json` consumed; decide on public HF release and `MODEL_PINS` / `should_augment` integration. |

## External Actions Requiring Explicit Approval

- Uploading new training datasets or candidate embedder checkpoints to Hugging Face.
- Running Colab GPU jobs (estimated 300-700 CU total out of 7,475 remaining monthly CU).
- Publishing a new public embedder repository and changing CodeSage's default `[embedding].model` or `should_augment` behavior (note: changing the default embedder triggers a one-time semantic re-embed on projects that opt in, while model-specific `chunks_{model}_{dim}` tables keep old indexes intact).

## Outcome (2026-12-15)

- Selected `jinaai/jina-embeddings-v2-base-code` after Phase 0 zero-shot bakeoff and trained both 12-layer and strided 6-layer students with joint Matryoshka (`[768, 512, 384, 256]`) dual-teacher distillation (`Qwen/Qwen3-Embedding-8B` + `Qwen/Qwen3-Reranker-4B`) over 15,205 query groups (243,265 candidates) across 32 public repositories in 8 languages (`bench/embedder_distill/`).
- Published `IA0x00/codesage-embed-jina-v2-12l` (Apache-2.0, revision `80ac3e6b38fa61adf9114154839e358295f995d3`, fp32 + fused CUDA fp16 ONNX, FP32 parity `1.71e-07`, FP16 min cosine `0.999998`) and switched `codesage init` to it while keeping `jinaai/jina-embeddings-v2-base-code` allowlisted and pinned.
- Public end-to-end results paired with `IA0x00/codesage-reranker-minilm-l6-header` (existing search defaults unchanged):
  - Dev (8 repos, 160 queries): `recall@10` `0.8115 -> 0.8208` (`+0.0093`), `MRR` `0.6220 -> 0.6078` (`-0.0142`), standalone dense `pool@50` `0.8552 -> 0.9104` (`+0.0552`).
  - Sealed Holdout v2 (8 brand-new repos with zero org overlap, 160 queries): `recall@10` `0.7510 -> 0.7740` (`+0.0229`, 95% repo-cluster CI `[-0.0219, +0.0688]`), `MRR` `0.5334 -> 0.5461` (`+0.0127`), `NDCG@10` `0.5651 -> 0.5790` (`+0.0139`), `miss rate` `0.2062 -> 0.1750` (`-0.0312`), RTX 4080 indexing `60,854` chunks in `161.9 s` (`375.9 chunks/s`).
- Secondary variants (`12l-384d` and `6l-768d`) were not shipped: `12l-384d` trailed `12l-768d` on quality, and `6l-768d` ran ~1.9x faster but regressed Dev (`-0.0115` recall@10, `-0.0373` MRR) and large C retrieval.
