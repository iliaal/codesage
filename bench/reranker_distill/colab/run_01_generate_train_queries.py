#!/usr/bin/env python3
"""Colab CLI script (Step 1): generate bulk training queries on Colab A100/L4.

Expects `/content/work/train_sources.jsonl.gz` uploaded via `colab upload`.
Writes `/content/work/train_llm_queries.jsonl.gz` for `colab download`.
Uses Apache-2.0 Qwen2.5-Coder via vLLM offline batching (no HF token needed).
"""

from __future__ import annotations

import gzip
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

WORK_DIR = Path("/content/work")
SOURCES_PATH = WORK_DIR / "train_sources.jsonl.gz"
OUT_PATH = WORK_DIR / "train_llm_queries.jsonl.gz"
SEED = 20261212
MAX_MODEL_LEN = 8192
MAX_NEW_TOKENS = 220

SYSTEM_PROMPT = (
    "You create realistic developer code-search queries for training a code reranker. "
    "Return ONLY valid JSON with keys `intent`, `bug`, and `api`."
)

USER_TEMPLATE = """Given this {language} source file, write 3 distinct realistic search queries a developer would type to find this code:

1. `intent` (5-15 words): Natural-language query describing WHAT this code does or its responsibility.
   STRICT RULES for `intent`: Do NOT include the filename, path, or any verbatim class/function/constant name from the file.
2. `bug` (5-16 words): Troubleshooting or edge-case symptom query a developer types when debugging a bug in this logic.
   STRICT RULES for `bug`: Do NOT include the filename or path.
3. `api` (3-12 words): Concrete developer query mixing plain words with 1-2 real symbol/type/concept names from this file (tests identifier-heavy & hybrid BM25+semantic search).

Return ONLY one JSON object: {{"intent": "...", "bug": "...", "api": "..."}}

File: {rel_path}
Symbols: {symbols}
```{language}
{content}
```"""

DECLARED_SYMBOL_RE = re.compile(
    r"^[ \t]*(?:(?:pub(?:\([^)]*\))?|export|default|async|static|extern|typedef|"
    r"abstract|final|private|protected|public|inline|constexpr|const|unsafe)\s+)*"
    r"(?:class|def|enum|fn|function|interface|struct|trait|type)\s+([A-Za-z_][A-Za-z0-9_]*)",
    re.M,
)


def ensure_deps() -> None:
    try:
        import vllm  # noqa: F401
    except ImportError:
        print("Installing vllm...", flush=True)
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q", "vllm", "transformers", "tqdm"]
        )


def build_messages(row: dict) -> list[dict]:
    syms = ", ".join((row.get("symbols") or [])[:15]) or "(none)"
    content = (row.get("content") or "")[:9000]
    user = USER_TEMPLATE.format(
        language=row["language"],
        rel_path=row["rel_path"],
        symbols=syms,
        content=content,
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def validate_query(qtype: str, query: str, rel_path: str, content: str) -> str | None:
    if not isinstance(query, str):
        return None
    q = re.sub(r"\s+", " ", query).strip().strip('"').strip("'").rstrip(".")
    if not q or "\n" in q or "/" in q or "\\" in q:
        return None
    words = q.split()
    min_w = 3 if qtype == "api" else 4
    if not (min_w <= len(words) <= 18):
        return None

    q_lc = q.lower()
    p = Path(rel_path)
    if qtype in ("intent", "bug"):
        for term in (rel_path.lower(), p.name.lower(), p.stem.lower()):
            if len(term) >= 3 and re.search(rf"(?<!\w){re.escape(term)}(?!\w)", q_lc):
                return None

    if qtype == "intent":
        for m in DECLARED_SYMBOL_RE.finditer(content):
            sym = m.group(1).lower()
            if len(sym) >= 3 and re.search(
                rf"(?<![A-Za-z0-9_]){re.escape(sym)}(?![A-Za-z0-9_])", q_lc
            ):
                return None

    return q


def extract_json_obj(text: str) -> dict | None:
    text = text.strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        obj = json.loads(text[start : end + 1])
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def main() -> int:
    import torch

    if not torch.cuda.is_available():
        sys.exit("CUDA GPU required")
    if not SOURCES_PATH.is_file():
        sys.exit(f"missing {SOURCES_PATH}; upload train_sources.jsonl.gz first")

    ensure_deps()
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    gpu_name = torch.cuda.get_device_name(0)
    model_id = (
        "Qwen/Qwen2.5-Coder-32B-Instruct"
        if vram_gb >= 65.0
        else "Qwen/Qwen2.5-Coder-14B-Instruct"
    )
    print(f"GPU: {gpu_name} ({vram_gb:.1f} GiB) -> {model_id}", flush=True)

    sources = []
    with gzip.open(SOURCES_PATH, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                sources.append(json.loads(line))
    print(f"Loaded {len(sources)} source files", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    prompts = [
        tokenizer.apply_chat_template(
            build_messages(row), tokenize=False, add_generation_prompt=True
        )
        for row in sources
    ]

    llm = LLM(
        model=model_id,
        dtype="bfloat16",
        max_model_len=MAX_MODEL_LEN,
        gpu_memory_utilization=0.90,
        seed=SEED,
    )
    sampling = SamplingParams(
        temperature=0.4, top_p=0.9, max_tokens=MAX_NEW_TOKENS, seed=SEED
    )
    outputs = llm.generate(prompts, sampling)

    queries = []
    seen = set()
    rejected = Counter()
    by_type = Counter()
    by_lang = Counter()

    for idx, (row, out) in enumerate(zip(sources, outputs)):
        raw_text = out.outputs[0].text if out.outputs else ""
        parsed = extract_json_obj(raw_text)
        if not parsed:
            rejected["json_parse"] += 1
            continue
        for qtype in ("intent", "bug", "api"):
            cleaned = validate_query(
                qtype, parsed.get(qtype, ""), row["rel_path"], row["content"]
            )
            if not cleaned:
                rejected[f"filter_{qtype}"] += 1
                continue
            key = (row["repo_slug"], cleaned.lower())
            if key in seen:
                rejected["duplicate"] += 1
                continue
            seen.add(key)
            queries.append(
                {
                    "query_id": f"{row['repo_id']}__qwen_{qtype}_{idx:05d}",
                    "repo_slug": row["repo_slug"],
                    "repo_id": row["repo_id"],
                    "language": row["language"],
                    "query": cleaned,
                    "query_type": f"llm_{qtype}",
                    "expected_files": [row["rel_path"]],
                }
            )
            by_type[qtype] += 1
            by_lang[row["language"]] += 1

    with gzip.open(OUT_PATH, "wt", encoding="utf-8") as fh:
        for rec in queries:
            fh.write(json.dumps(rec, ensure_ascii=True) + "\n")

    print(f"Wrote {len(queries)} queries to {OUT_PATH}", flush=True)
    print("By type:", dict(by_type), flush=True)
    print("By lang:", dict(sorted(by_lang.items())), flush=True)
    print("Rejected:", dict(rejected), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
