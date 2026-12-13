"""Unit tests for the reranker distillation & sealed holdout pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "bench"))

from reranker_distill.build_eval_corpora import (  # noqa: E402
    clean_commit_subject,
    commit_query_rejection_reason,
    indexed_semantic_files,
    is_eligible_eval_path,
)
from reranker_distill.common import (  # noqa: E402
    SUPPORTED_LANGUAGES,
    RepoEntry,
    format_rerank_header_text,
    load_local_eval_manifest,
    load_manifest,
    sha256_file,
    validate_manifest,
)
from reranker_distill.eval_suite import (  # noqa: E402
    record_holdout_consumption,
    replace_reranker_in_config,
    summarize_results,
    verify_holdout_seal,
)
from reranker_distill.mine_training_data import assert_train_only  # noqa: E402
from reranker_distill.prepare_repos import extract_semantic_counts  # noqa: E402


def test_committed_manifest_is_balanced_and_disjoint():
    entries = load_manifest()
    target_langs = tuple(l for l in SUPPORTED_LANGUAGES if l != "java")
    assert len(entries) == 32
    by_split = {s: [e for e in entries if e.split == s] for s in ("train", "dev", "holdout")}
    assert len(by_split["train"]) == 16
    assert len(by_split["dev"]) == 8
    assert len(by_split["holdout"]) == 8

    for lang in target_langs:
        lang_entries = [e for e in entries if e.language == lang]
        assert len(lang_entries) == 4, f"expected 4 repos for {lang}"
        assert sum(1 for e in lang_entries if e.split == "train") == 2
        assert sum(1 for e in lang_entries if e.split == "dev") == 1
        assert sum(1 for e in lang_entries if e.split == "holdout") == 1

    assert not any(e.language == "java" for e in entries)
    train_slugs = {e.slug for e in by_split["train"]}
    assert "phpredis/phpredis" in train_slugs
    assert "swoole/swoole-src" in train_slugs


def test_validate_manifest_rejects_exposed_duplicate_and_invalid_entries(tmp_path: Path):
    base = RepoEntry(
        slug="example/fresh-lib",
        language="rust",
        split="holdout",
        commit="a" * 40,
        license="MIT",
    )
    validate_manifest([base], extra_semble_manifest=tmp_path / "missing.json")

    with pytest.raises(ValueError, match="overlaps an exposed"):
        validate_manifest(
            [
                RepoEntry(
                    slug="tokio-rs/axum",
                    language="rust",
                    split="holdout",
                    commit="a" * 40,
                    license="MIT",
                )
            ],
            extra_semble_manifest=tmp_path / "missing.json",
        )

    with pytest.raises(ValueError, match="duplicate repository basename"):
        validate_manifest(
            [
                base,
                RepoEntry(
                    slug="other/fresh-lib",
                    language="rust",
                    split="train",
                    commit="b" * 40,
                    license="MIT",
                ),
            ],
            extra_semble_manifest=tmp_path / "missing.json",
        )

    with pytest.raises(ValueError, match="non-allowlisted license"):
        validate_manifest(
            [
                RepoEntry(
                    slug="example/gpl-lib",
                    language="c",
                    split="train",
                    commit="c" * 40,
                    license="GPL-3.0",
                )
            ],
            extra_semble_manifest=tmp_path / "missing.json",
        )

    with pytest.raises(ValueError, match="40-char lowercase SHA"):
        validate_manifest(
            [
                RepoEntry(
                    slug="example/bad-sha",
                    language="go",
                    split="dev",
                    commit="deadbeef",
                    license="MIT",
                )
            ],
            extra_semble_manifest=tmp_path / "missing.json",
        )


def test_format_rerank_header_text_matches_semantic_rs_and_avoids_double_header():
    raw_c = "static int evbuffer_add(void) { return 0; }"
    formatted = format_rerank_header_text(
        "buffer.c", [("evbuffer_add", "function")], raw_c
    )
    assert formatted == "# buffer.c\n# evbuffer_add (function)\n" + raw_c

    already_augmented = "# src/app.py\n# App.run (method)\ndef run(self): pass"
    assert (
        format_rerank_header_text("src/app.py", [("App.run", "method")], already_augmented)
        == already_augmented
    )


def test_commit_subject_cleaning_and_leak_rejection():
    assert (
        clean_commit_subject("fix(http): retry connection reset on idle keepalive (#412)")
        == "retry connection reset on idle keepalive"
    )
    assert (
        commit_query_rejection_reason(
            "retry connection reset on idle keepalive", ["src/pool.rs"]
        )
        is None
    )
    assert (
        commit_query_rejection_reason(
            "fix pool connection timeout handling", ["src/pool.rs"]
        )
        is not None
    )
    assert (
        commit_query_rejection_reason(
            "bump dependencies for release changelog", ["src/http.rs"]
        )
        is not None
    )
    assert (
        commit_query_rejection_reason("fix src/http.rs timeout handling", ["src/http.rs"])
        is not None
    )
    assert commit_query_rejection_reason("short fix", ["src/http.rs"]) is not None
    # Short 2-char stem `io` must not trigger false-positive rejection.
    assert (
        commit_query_rejection_reason(
            "handle buffered stream flush error gracefully", ["src/io.rs"]
        )
        is None
    )


def test_eval_path_eligibility_filters_tests_and_wrong_languages():
    assert is_eligible_eval_path("src/client/connection.rs", "rust")
    assert not is_eligible_eval_path("tests/connection.rs", "rust")
    assert not is_eligible_eval_path("src/connection_test.go", "go")
    assert not is_eligible_eval_path("src/ConnectionTest.java", "java")
    assert not is_eligible_eval_path("src/connection.py", "rust")


def test_training_miner_refuses_dev_or_holdout_entries():
    train_entry = RepoEntry("a/b", "python", "train", "1" * 40, "MIT")
    dev_entry = RepoEntry("c/d", "python", "dev", "2" * 40, "MIT")
    holdout_entry = RepoEntry("e/f", "python", "holdout", "3" * 40, "MIT")

    assert_train_only([train_entry])
    with pytest.raises(ValueError, match="leakage guard"):
        assert_train_only([train_entry, dev_entry])
    with pytest.raises(ValueError, match="leakage guard"):
        assert_train_only([holdout_entry])


def test_holdout_seal_verification_and_consumption(tmp_path: Path):
    corpora = tmp_path / "holdout"
    corpora.mkdir()
    y = corpora / "rust__reqwest.yaml"
    y.write_text("project_root: '/tmp/r'\ncases: []\n", encoding="utf-8")

    seal = {
        "split": "holdout",
        "sealed": True,
        "consumed": False,
        "consumption_records": [],
        "repositories": [
            {
                "slug": "seanmonstar/reqwest",
                "yaml_path": str(y),
                "yaml_sha256": sha256_file(y),
            }
        ],
    }
    (corpora / "SEAL.json").write_text(json.dumps(seal), encoding="utf-8")

    verified = verify_holdout_seal(corpora)
    assert verified["consumed"] is False

    # Recording baseline does not consume the holdout; recording a candidate does.
    record_holdout_consumption(corpora, "baseline", tmp_path / "run-base")
    assert verify_holdout_seal(corpora)["consumed"] is False

    record_holdout_consumption(corpora, "candidate-v1", tmp_path / "run-cand")
    with pytest.raises(RuntimeError, match="already consumed"):
        verify_holdout_seal(corpora)
    assert verify_holdout_seal(corpora, allow_reconsume=True)["consumed"] is True

    # Tampering with a sealed YAML fails closed even with allow_reconsume.
    y.write_text("project_root: '/tmp/r'\ncases: [tampered]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="modified"):
        verify_holdout_seal(corpora, allow_reconsume=True)


def test_summarize_results_computes_per_language_and_overall_metrics(tmp_path: Path):
    rust_file = tmp_path / "rust__hyper.json"
    rust_file.write_text(
        json.dumps(
            {
                "complete": True,
                "records": [
                    {
                        "expected_files": ["src/a.rs"],
                        "hits": ["src/a.rs", "src/b.rs"],
                        "first_hit_rank": 1,
                    },
                    {
                        "expected_files": ["src/c.rs"],
                        "hits": ["src/x.rs"],
                        "first_hit_rank": None,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    summary = summarize_results([rust_file])
    assert summary["overall"] == {"n": 2, "recall@10": 0.5, "mrr": 0.5, "miss_rate": 0.5}
    assert summary["by_language"]["rust"] == summary["overall"]


def test_colab_notebooks_are_valid_nbformat_and_syntax_clean():
    import ast

    colab_dir = REPO_ROOT / "bench" / "reranker_distill" / "colab"
    notebooks = sorted(colab_dir.glob("*.ipynb"))
    assert [p.name for p in notebooks] == [
        "01_generate_train_queries.ipynb",
        "02_teacher_score_and_distill.ipynb",
    ]
    for nb_path in notebooks:
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert nb.get("nbformat") == 4
        code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
        assert len(code_cells) >= 5
        for cell in code_cells:
            src = "".join(
                ln
                for ln in cell.get("source", [])
                if not ln.lstrip().startswith(("!", "%"))
            )
            ast.parse(src, filename=f"{nb_path.name}:{cell.get('id')}")


def test_extract_semantic_counts_parses_real_status_json():
    fresh_payload = {
        "semantic": {
            "model": "jinaai/jina-embeddings-v2-base-code",
            "state": "fresh",
            "fingerprint": "current",
            "indexed_files": 133,
            "stale_files": 0,
            "missing_files": 0,
        }
    }
    assert extract_semantic_counts(fresh_payload) == (133, True)

    stale_payload = {
        "semantic": {
            "state": "stale",
            "indexed_files": 133,
            "stale_files": 2,
            "missing_files": 0,
        }
    }
    assert extract_semantic_counts(stale_payload) == (133, False)
    assert extract_semantic_counts({}) == (0, False)


def test_local_eval_manifest_and_config_reranker_swap(tmp_path: Path):
    m = tmp_path / "local.yaml"
    m.write_text(
        "repositories:\n"
        "  - name: sample-app\n"
        "    language: php\n"
        f"    path: {tmp_path}\n",
        encoding="utf-8",
    )
    entries = load_local_eval_manifest(m)
    assert len(entries) == 1
    assert entries[0].slug == "local/sample-app"
    assert entries[0].local_dir(tmp_path) == tmp_path.resolve()

    orig = (
        '[project]\nname = "x"\n\n[embedding]\n'
        'model = "jinaai/jina-embeddings-v2-base-code"\n'
        'device = "gpu"\n'
        'reranker = "cross-encoder/ms-marco-MiniLM-L6-v2"\n'
        '\n[index]\nexclude_patterns = ["vendor/**"]\n'
    )
    swapped = replace_reranker_in_config(orig, "IA0x00/codesage-reranker-minilm-l6-raw")
    assert 'reranker = "IA0x00/codesage-reranker-minilm-l6-raw"' in swapped
    assert 'exclude_patterns = ["vendor/**"]' in swapped
    assert 'model = "jinaai/jina-embeddings-v2-base-code"' in swapped


def test_indexed_semantic_files_excludes_zero_chunk_data_tables(tmp_path: Path):
    import sqlite3

    db_dir = tmp_path / ".codesage"
    db_dir.mkdir()
    con = sqlite3.connect(db_dir / "index.db")
    con.execute("CREATE TABLE semantic_models (chunk_table TEXT, model TEXT)")
    con.execute("INSERT INTO semantic_models VALUES ('chunks_test', 'jina')")
    con.execute("CREATE TABLE semantic_files (chunk_table TEXT, path TEXT)")
    con.execute("INSERT INTO semantic_files VALUES ('chunks_test', 'src/real.c')")
    con.execute("INSERT INTO semantic_files VALUES ('chunks_test', 'src/utf8_tables.h')")
    con.execute("CREATE TABLE chunks_test_fts (file_path TEXT, content TEXT)")
    con.execute("INSERT INTO chunks_test_fts VALUES ('src/real.c', 'int main(){}')")
    con.commit()
    con.close()

    assert indexed_semantic_files(tmp_path) == {"src/real.c"}

