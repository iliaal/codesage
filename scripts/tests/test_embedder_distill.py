"""Unit tests for Step 3 embedder distillation manifest, chunker, and ONNX exporter."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "bench"))

from embedder_distill.chunker import (  # noqa: E402
    augment_chunk_text,
    chunk_text,
    should_augment,
)
from embedder_distill.manifest import (  # noqa: E402
    load_manifest_v3,
    validate_manifest_v3,
)
from reranker_distill.common import SUPPORTED_LANGUAGES, RepoEntry  # noqa: E402


def test_manifest_v3_is_balanced_disjoint_and_org_clean():
    entries = load_manifest_v3()
    target_langs = tuple(l for l in SUPPORTED_LANGUAGES if l != "java")
    assert len(entries) == 56
    assert not any(e.language == "java" for e in entries)

    by_split = {
        s: [e for e in entries if e.split == s]
        for s in ("train", "dev", "holdout", "holdout_v2")
    }
    assert len(by_split["train"]) == 32
    assert len(by_split["dev"]) == 8
    assert len(by_split["holdout"]) == 8
    assert len(by_split["holdout_v2"]) == 8

    for lang in target_langs:
        lang_entries = [e for e in entries if e.language == lang]
        assert len(lang_entries) == 7, f"expected 7 repos for {lang}"
        assert sum(1 for e in lang_entries if e.split == "train") == 4
        assert sum(1 for e in lang_entries if e.split == "dev") == 1
        assert sum(1 for e in lang_entries if e.split == "holdout") == 1
        assert sum(1 for e in lang_entries if e.split == "holdout_v2") == 1


def test_validate_manifest_v3_rejects_org_overlap_and_bad_splits(tmp_path: Path):
    good = [
        RepoEntry("org-a/repo-train", "php", "train", "a" * 40, "MIT"),
        RepoEntry("org-b/repo-holdout", "php", "holdout_v2", "b" * 40, "MIT"),
    ]
    validate_manifest_v3(good, extra_semble_manifest=tmp_path / "missing.json")

    with pytest.raises(ValueError, match="shares GitHub org"):
        validate_manifest_v3(
            [
                RepoEntry("doctrine/dbal", "php", "train", "a" * 40, "MIT"),
                RepoEntry("doctrine/orm", "php", "holdout_v2", "b" * 40, "MIT"),
            ],
            extra_semble_manifest=tmp_path / "missing.json",
        )

    with pytest.raises(ValueError, match="overlaps an exposed"):
        validate_manifest_v3(
            [RepoEntry("php/php-src", "c", "holdout_v2", "c" * 40, "PHP-3.01")],
            extra_semble_manifest=tmp_path / "missing.json",
        )

    with pytest.raises(ValueError, match="invalid split"):
        validate_manifest_v3(
            [RepoEntry("org-x/repo-z", "rust", "test_bad", "d" * 40, "MIT")],
            extra_semble_manifest=tmp_path / "missing.json",
        )


def test_chunker_overlap_literal_filter_and_augmentation():
    block = "\n".join(f"def fn_{i}(x): return x + {i}" for i in range(80)) + "\n"
    chunks = chunk_text(block, chunk_size=500, min_chunk_size=150, overlap=80)
    assert len(chunks) >= 3
    assert chunks[0].start_line == 1
    assert chunks[1].start_line <= chunks[0].end_line

    # Numeric lookup tables (>35% digits/commas) must be skipped just like chunk.rs.
    numeric_table = ",".join(str(i) for i in range(400))
    assert chunk_text(numeric_table) == []

    assert not should_augment("c")
    assert not should_augment("rust")
    assert should_augment("python")
    assert should_augment("php")

    c0 = chunks[0]
    syms = [
        {"name": "fn_0", "qualified_name": "Mod::fn_0", "kind": "function", "line_start": 1, "line_end": 2},
        {"name": "far", "qualified_name": "far", "kind": "function", "line_start": 999, "line_end": 1000},
    ]
    assert augment_chunk_text("src/foo.c", "c", c0, syms) == c0.text
    aug_py = augment_chunk_text("src/foo.py", "python", c0, syms)
    assert aug_py.startswith("# src/foo.py\n# Mod::fn_0 (function)\n")
    assert "far" not in aug_py


def _build_synthetic_two_layer_jina(hidden: int = 8):
    """Build a minimal 2-layer ONNX graph with Jina's exact MatMul and layer output naming."""
    import numpy as np
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(7)
    inits = []
    nodes = []
    cur = "x"
    mat_idx = 0
    for i in range(2):
        p = f"/encoder/layer.{i}"
        for suffix in (
            "/attention/self/query/MatMul",
            "/attention/self/key/MatMul",
            "/attention/self/value/MatMul",
            "/attention/output/dense/MatMul",
            "/mlp/up_gated_layer/MatMul",
            "/mlp/down_layer/MatMul",
        ):
            w_name = f"onnx::MatMul_{mat_idx}"
            mat_idx += 1
            inits.append(
                numpy_helper.from_array(rng.standard_normal((hidden, hidden)).astype(np.float32), w_name)
            )
            out_name = f"{p}{suffix}_out"
            nodes.append(helper.make_node("MatMul", [cur, w_name], [out_name], name=f"{p}{suffix}"))
            cur = out_name
        bias_name = f"encoder.layer.{i}.layer_norm_2.bias"
        inits.append(numpy_helper.from_array(np.zeros((hidden,), dtype=np.float32), bias_name))
        ln_out = f"{p}/layer_norm_2/Add_1_output_0" if i == 0 else "last_hidden_state"
        nodes.append(
            helper.make_node("Add", [cur, bias_name], [ln_out], name=f"{p}/layer_norm_2/Add_1")
        )
        cur = ln_out

    graph = helper.make_graph(
        nodes,
        "mini_jina",
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, ["batch", "seq", hidden]),
            helper.make_tensor_value_info("attention_mask", TensorProto.INT64, ["batch", "seq"]),
        ],
        [helper.make_tensor_value_info("last_hidden_state", TensorProto.FLOAT, ["batch", "seq", hidden])],
        initializer=inits,
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)])


def test_transplant_truncation_and_mrl_pooling_slicing():
    try:
        import numpy as np
        import onnxruntime as ort
        from embedder_distill.export_jina_onnx import (
            fold_pooling,
            prune_and_sort,
            transplant_weights,
        )
    except ImportError as exc:
        pytest.skip(f"optional ONNX test dependency unavailable: {exc}")

    hidden = 8
    model = _build_synthetic_two_layer_jina(hidden=hidden)

    # Build a 1-layer PyTorch-shaped state_dict (transposed MatMul weights + direct bias)
    sd = {
        "encoder.layer.0.attention.self.query.weight": np.eye(hidden, dtype=np.float32) * 2.0,
        "encoder.layer.0.attention.self.key.weight": np.eye(hidden, dtype=np.float32),
        "encoder.layer.0.attention.self.value.weight": np.eye(hidden, dtype=np.float32),
        "encoder.layer.0.attention.output.dense.weight": np.eye(hidden, dtype=np.float32),
        "encoder.layer.0.mlp.up_gated_layer.weight": np.eye(hidden, dtype=np.float32),
        "encoder.layer.0.mlp.down_layer.weight": np.eye(hidden, dtype=np.float32),
        "encoder.layer.0.layer_norm_2.bias": np.arange(hidden, dtype=np.float32),
    }

    stats = transplant_weights(model, sd, layers=1)
    assert stats == {"total_initializers": 7, "direct_copied": 1, "transposed_matmul": 6}
    # Layer 1 must have been pruned away completely.
    assert not any("layer.1" in n.name for n in model.graph.node)

    # Fold MRL 4-dim sliced pooling and verify numerical output with ORT CPU.
    fold_pooling(model, output_dim=4, cast_hidden_fp32=False)
    prune_and_sort(model)
    sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    x = np.ones((1, 3, hidden), dtype=np.float32)
    mask = np.array([[1, 1, 0]], dtype=np.int64)
    out = sess.run(None, {"x": x, "attention_mask": mask})[0]
    assert out.shape == (1, 4)
    # After 2x scale + bias arange(8), active tokens are [2+0, 2+1, 2+2, 2+3, ...];
    # first 4 dims = [2, 3, 4, 5], L2-normalized.
    expected = np.array([[2.0, 3.0, 4.0, 5.0]], dtype=np.float32)
    expected /= np.linalg.norm(expected, axis=1, keepdims=True)
    np.testing.assert_allclose(out, expected, atol=1e-6)


def test_eval_step3_config_swap_and_seal_v2_guard(tmp_path: Path):
    import json

    from embedder_distill.eval_step3 import (
        record_holdout_v2_consumption,
        replace_embed_model_in_config,
        verify_holdout_v2_seal,
    )
    from reranker_distill.common import sha256_file

    cfg = (
        '[project]\nname = "demo"\n\n[embedding]\n'
        'model = "jinaai/jina-embeddings-v2-base-code"\n'
        'device = "gpu"\n'
        'reranker = "IA0x00/codesage-reranker-minilm-l6-header"\n'
    )
    swapped = replace_embed_model_in_config(cfg, "IA0x00/codesage-embed-jina-v2-12l-staging")
    assert 'model = "IA0x00/codesage-embed-jina-v2-12l-staging"' in swapped
    assert 'reranker = "IA0x00/codesage-reranker-minilm-l6-header"' in swapped

    corp = tmp_path / "holdout_v2"
    corp.mkdir()
    y = corp / "rust__nushell.yaml"
    y.write_text("project_root: '/tmp/n'\ncases: []\n", encoding="utf-8")
    seal = {
        "split": "holdout_v2",
        "sealed": True,
        "consumed": False,
        "consumption_records": [],
        "repositories": [{"slug": "nushell/nushell", "yaml_path": str(y), "yaml_sha256": sha256_file(y)}],
    }
    (corp / "SEAL_V2.json").write_text(json.dumps(seal), encoding="utf-8")

    assert verify_holdout_v2_seal(corp)["consumed"] is False
    record_holdout_v2_consumption(corp, "baseline", tmp_path / "b")
    assert verify_holdout_v2_seal(corp)["consumed"] is False
    record_holdout_v2_consumption(corp, "cand-12l", tmp_path / "c")
    with pytest.raises(RuntimeError, match="already consumed"):
        verify_holdout_v2_seal(corp)

