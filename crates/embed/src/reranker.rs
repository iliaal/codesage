use anyhow::{Context, Result};
use ort::session::Session;
use std::sync::atomic::{AtomicBool, Ordering};
use tokenizers::Tokenizer;

use crate::config::{wants_coreml, wants_cuda};
use crate::model::{load_onnx_session, max_seq_length};

const RERANK_BATCH: usize = 32;
/// The CPU gains nothing from a batch and pays for padding every pair to the
/// longest one. Its scores are the same bits for any batch size.
const CPU_RERANK_BATCH: usize = 1;
/// Upper bound of a pin's token cap: the MiniLM cross-encoders have position
/// embeddings for this many tokens.
const RERANK_MAX_SEQ_LENGTH: usize = 512;

pub struct Reranker {
    session: Session,
    tokenizer: Tokenizer,
    has_token_type_ids: bool,
    batch_size: usize,
    shape_logged: AtomicBool,
}

impl Reranker {
    pub fn new(model: &str, device: &str) -> Result<Self> {
        tracing::info!(%model, "loading reranker model");
        let (session, mut tokenizer, has_token_type_ids) = load_onnx_session(model, device)?;
        tokenizer
            .with_truncation(Some(tokenizers::TruncationParams {
                max_length: max_seq_length(model).min(RERANK_MAX_SEQ_LENGTH),
                ..Default::default()
            }))
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        tracing::info!(token_type_ids = has_token_type_ids, "reranker loaded");

        Ok(Self {
            session,
            tokenizer,
            has_token_type_ids,
            batch_size: rerank_batch_size(device),
            shape_logged: AtomicBool::new(false),
        })
    }

    pub fn score_pairs(&mut self, query: &str, documents: &[&str]) -> Result<Vec<f32>> {
        crate::model::ensure_ort_runtime_unpoisoned()?;
        score_in_batches(documents, self.batch_size, |batch| {
            self.score_batch(query, batch)
        })
    }

    fn score_batch(&mut self, query: &str, documents: &[&str]) -> Result<Vec<f32>> {
        crate::model::ensure_ort_runtime_unpoisoned()?;
        let pair_refs: Vec<(&str, &str)> = documents.iter().map(|doc| (query, *doc)).collect();

        let encodings = self
            .tokenizer
            .encode_batch(pair_refs, true)
            .map_err(|e| anyhow::anyhow!("tokenization failed: {e}"))?;

        let batch_size = encodings.len();
        let seq_len = encodings
            .first()
            .context("reranker tokenizer produced no encodings")?
            .get_ids()
            .len();

        let mut input_ids = Vec::with_capacity(batch_size * seq_len);
        let mut attention_mask = Vec::with_capacity(batch_size * seq_len);
        let mut token_type_ids_vec = Vec::with_capacity(batch_size * seq_len);

        for enc in &encodings {
            input_ids.extend(enc.get_ids().iter().map(|&id| id as i64));
            attention_mask.extend(enc.get_attention_mask().iter().map(|&m| m as i64));
            token_type_ids_vec.extend(enc.get_type_ids().iter().map(|&t| t as i64));
        }

        let ids_tensor = ort::value::Tensor::from_array(([batch_size, seq_len], input_ids))?;
        let mask_tensor = ort::value::Tensor::from_array(([batch_size, seq_len], attention_mask))?;

        let inputs = if self.has_token_type_ids {
            let type_tensor =
                ort::value::Tensor::from_array(([batch_size, seq_len], token_type_ids_vec))?;
            ort::inputs![
                "input_ids" => ids_tensor,
                "token_type_ids" => type_tensor,
                "attention_mask" => mask_tensor,
            ]
        } else {
            ort::inputs![
                "input_ids" => ids_tensor,
                "attention_mask" => mask_tensor,
            ]
        };

        let shape_logged = &self.shape_logged;
        crate::run_control::run_session(&mut self.session, inputs, |outputs| {
            let first = first_session_output(outputs)?;
            validate_reranker_output_metadata(first.dtype(), batch_size)?;
            let (shape, logits) = first.try_extract_tensor::<f32>()?;
            if !shape_logged.swap(true, Ordering::Relaxed) {
                tracing::info!(output_shape = ?&shape[..], "reranker output shape detected");
            }
            extract_relevance_scores(&shape[..], logits, batch_size)
        })
    }
}

fn rerank_batch_size(device: &str) -> usize {
    if wants_cuda(device) || wants_coreml(device) {
        RERANK_BATCH
    } else {
        CPU_RERANK_BATCH
    }
}

fn first_session_output<'a, 'r>(
    outputs: &'a ort::session::SessionOutputs<'r>,
) -> Result<ort::value::ValueRef<'a>> {
    outputs
        .values()
        .next()
        .context("reranker model produced no outputs")
}

/// Validate the runtime tensor dtype, rank, dimensions, and byte length BEFORE
/// calling `ort`'s `try_extract_tensor`, which computes `shape.num_elements()`
/// with unchecked multiplication before constructing a slice.
fn validate_reranker_output_metadata(
    dtype: &ort::value::ValueType,
    batch_size: usize,
) -> Result<(usize, usize)> {
    match dtype {
        ort::value::ValueType::Tensor { ty, shape, .. } => {
            anyhow::ensure!(
                *ty == ort::value::TensorElementType::Float32,
                "reranker output tensor has dtype {ty:?}, expected Float32"
            );
            validate_reranker_shape(&shape[..], batch_size)
        }
        other => anyhow::bail!("reranker output is {other:?}, expected a Float32 tensor"),
    }
}

fn validate_reranker_shape(shape: &[i64], batch_size: usize) -> Result<(usize, usize)> {
    let expected_batch =
        i64::try_from(batch_size).context("reranker batch size exceeds i64 range")?;
    // A squeezed `[batch]` regression head has one label; rank-0 and rank>=3 tensors are rejected.
    let num_labels = match shape {
        [rows] => {
            anyhow::ensure!(
                *rows == expected_batch,
                "reranker output shape {shape:?} does not match batch size {batch_size}"
            );
            1usize
        }
        [rows, cols] => {
            anyhow::ensure!(
                *rows == expected_batch,
                "reranker output shape {shape:?} does not match batch size {batch_size}"
            );
            anyhow::ensure!(
                *cols > 0,
                "reranker output shape {shape:?} has non-positive label count"
            );
            usize::try_from(*cols).context("reranker label count exceeds usize range")?
        }
        _ => anyhow::bail!(
            "unexpected reranker output shape {shape:?} (rank {}); expected [batch] or [batch, labels]",
            shape.len()
        ),
    };
    let expected = batch_size
        .checked_mul(num_labels)
        .context("reranker output tensor element count overflow")?;
    let byte_len = expected
        .checked_mul(std::mem::size_of::<f32>())
        .context("reranker output tensor byte length overflow")?;
    anyhow::ensure!(
        byte_len <= isize::MAX as usize,
        "reranker output tensor byte length ({byte_len}) exceeds Rust slice limit"
    );
    Ok((num_labels, expected))
}

/// Preserve input order; reject length mismatches that would misassign scores.
fn score_in_batches<F>(
    documents: &[&str],
    batch_size: usize,
    mut score_batch: F,
) -> Result<Vec<f32>>
where
    F: FnMut(&[&str]) -> Result<Vec<f32>>,
{
    if documents.is_empty() {
        return Ok(Vec::new());
    }

    let mut all_scores = Vec::with_capacity(documents.len());

    for batch in documents.chunks(batch_size) {
        codesage_protocol::work::checkpoint()?;
        let scores = score_batch(batch)?;
        anyhow::ensure!(
            scores.len() == batch.len(),
            "reranker returned {} scores for a batch of {} documents",
            scores.len(),
            batch.len()
        );
        all_scores.extend(scores);
    }

    Ok(all_scores)
}

/// Regression heads return raw scores; multi-label heads use the last
/// column's softmax probability as the positive-relevant class.
fn extract_relevance_scores(shape: &[i64], logits: &[f32], batch_size: usize) -> Result<Vec<f32>> {
    if batch_size == 0 {
        anyhow::ensure!(
            logits.is_empty(),
            "reranker emitted {} logits for an empty batch",
            logits.len()
        );
        return Ok(Vec::new());
    }
    let (num_labels, expected) = validate_reranker_shape(shape, batch_size)?;
    anyhow::ensure!(
        logits.len() == expected,
        "reranker output tensor has {} elements, expected {expected} for shape {shape:?} and batch size {batch_size}",
        logits.len()
    );
    if num_labels == 1 {
        for (i, &score) in logits.iter().enumerate() {
            anyhow::ensure!(
                score.is_finite(),
                "reranker emitted non-finite score {score} at index {i}"
            );
        }
        return Ok(logits.to_vec());
    }
    let mut out = Vec::with_capacity(batch_size);
    for (i, row) in logits.chunks_exact(num_labels).enumerate() {
        anyhow::ensure!(
            row.iter().all(|x| x.is_finite()),
            "reranker emitted non-finite logits in row {i}: {row:?}"
        );
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f32;
        for &x in row {
            sum += (x - max).exp();
        }
        let pos = row[num_labels - 1] - max;
        let score = pos.exp() / sum;
        anyhow::ensure!(
            score.is_finite(),
            "reranker emitted non-finite softmax score {score} at index {i}"
        );
        out.push(score);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::{
        extract_relevance_scores, rerank_batch_size, score_in_batches,
        validate_reranker_output_metadata,
    };
    use ort::value::{Shape, SymbolicDimensions, TensorElementType, ValueType};

    fn tensor_type(ty: TensorElementType, dims: &[i64]) -> ValueType {
        ValueType::Tensor {
            ty,
            shape: Shape::new(dims.iter().copied()),
            dimension_symbols: SymbolicDimensions::empty(dims.len()),
        }
    }

    #[test]
    fn pre_extraction_metadata_guard_rejects_bad_dtype_rank_dims_and_byte_overflow() {
        assert_eq!(
            validate_reranker_output_metadata(&tensor_type(TensorElementType::Float32, &[3]), 3)
                .unwrap(),
            (1, 3)
        );
        assert_eq!(
            validate_reranker_output_metadata(&tensor_type(TensorElementType::Float32, &[3, 2]), 3)
                .unwrap(),
            (2, 6)
        );

        // Non-tensor and wrong element dtype must fail before try_extract_tensor.
        let seq = ValueType::Sequence(Box::new(tensor_type(TensorElementType::Float32, &[1])));
        assert!(validate_reranker_output_metadata(&seq, 1).is_err());
        assert!(
            validate_reranker_output_metadata(&tensor_type(TensorElementType::Float16, &[1, 2]), 1)
                .is_err()
        );
        assert!(
            validate_reranker_output_metadata(&tensor_type(TensorElementType::Int64, &[1]), 1)
                .is_err()
        );

        // Rank 0, rank 3, negative dimensions, element overflow, and byte-length overflow.
        assert!(
            validate_reranker_output_metadata(&tensor_type(TensorElementType::Float32, &[]), 1)
                .is_err()
        );
        assert!(
            validate_reranker_output_metadata(
                &tensor_type(TensorElementType::Float32, &[1, 2, 2]),
                1
            )
            .is_err()
        );
        assert!(
            validate_reranker_output_metadata(
                &tensor_type(TensorElementType::Float32, &[1, -1]),
                1
            )
            .is_err()
        );
        assert!(
            validate_reranker_output_metadata(
                &tensor_type(TensorElementType::Float32, &[3, i64::MAX]),
                3
            )
            .is_err()
        );
        let too_many_f32s = (isize::MAX as usize / std::mem::size_of::<f32>()) as i64 + 1;
        let err = validate_reranker_output_metadata(
            &tensor_type(TensorElementType::Float32, &[1, too_many_f32s]),
            1,
        )
        .expect_err("byte length exceeding isize::MAX must fail before slice construction");
        assert!(
            err.to_string().contains("byte length") || err.to_string().contains("overflow"),
            "{err:#}"
        );
    }

    #[test]
    fn only_the_cpu_scores_pairs_one_by_one() {
        for (device, expected) in [
            ("cpu", 1),
            ("CPU", 1),
            ("gpu", 32),
            ("cuda", 32),
            ("coreml", 32),
        ] {
            assert_eq!(rerank_batch_size(device), expected, "{device}");
        }
        let mut sizes = Vec::new();
        let scores = score_in_batches(&["a", "bb", "ccc"], rerank_batch_size("cpu"), |batch| {
            sizes.push(batch.len());
            Ok(batch.iter().map(|doc| doc.len() as f32).collect())
        })
        .unwrap();
        assert_eq!(sizes, [1, 1, 1]);
        assert_eq!(scores, [1.0, 2.0, 3.0]);
    }

    #[test]
    fn single_label_head_returns_raw_logits() {
        let logits = vec![0.9, -0.2, 1.3];
        let scores = extract_relevance_scores(&[3, 1], &logits, 3).unwrap();
        assert_eq!(scores, vec![0.9, -0.2, 1.3]);
    }

    #[test]
    fn rank1_batch_output_returns_raw_logits_without_panicking() {
        let logits = vec![0.9, -0.2, 1.3];
        let scores = extract_relevance_scores(&[3], &logits, 3).unwrap();
        assert_eq!(scores, vec![0.9, -0.2, 1.3]);
    }

    #[test]
    fn malformed_short_tensor_does_not_panic() {
        let logits = vec![0.5]; // shape claims [2,2] = 4 elements, only 1 present
        let err = extract_relevance_scores(&[2, 2], &logits, 2)
            .expect_err("short tensor must return an error instead of zero-padding");
        assert!(err.to_string().contains("expected 4"), "{err:#}");
    }

    #[test]
    fn oversized_rank3_and_rank0_tensors_are_rejected() {
        let err = extract_relevance_scores(&[2, 3, 2], &[0.0; 12], 2)
            .expect_err("rank-3 tensor must be rejected");
        assert!(err.to_string().contains("rank 3"), "{err:#}");

        let err = extract_relevance_scores(&[], &[0.5], 1)
            .expect_err("rank-0 scalar tensor must be rejected");
        assert!(err.to_string().contains("rank 0"), "{err:#}");

        let err = extract_relevance_scores(&[2, 2], &[0.0; 6], 2)
            .expect_err("oversized flat tensor must be rejected");
        assert!(err.to_string().contains("expected 4"), "{err:#}");
    }

    #[test]
    fn shape_overflow_and_mismatched_dimensions_are_rejected() {
        let err = extract_relevance_scores(&[3, i64::MAX], &[0.0], 3)
            .expect_err("overflowing shape must not wrap or panic");
        assert!(err.to_string().contains("overflow"), "{err:#}");

        let err = extract_relevance_scores(&[2, i64::MAX], &[0.0], 2)
            .expect_err("huge label dimension must be rejected");
        assert!(
            err.to_string().contains("overflow") || err.to_string().contains("byte length"),
            "{err:#}"
        );

        let err = extract_relevance_scores(&[2, 0], &[], 2)
            .expect_err("zero-label dimension must be rejected");
        assert!(err.to_string().contains("non-positive"), "{err:#}");

        let err = extract_relevance_scores(&[1, 2], &[0.0, 1.0], 2)
            .expect_err("batch mismatch must be rejected");
        assert!(err.to_string().contains("batch size"), "{err:#}");
    }

    #[test]
    fn non_finite_logits_are_rejected_for_single_and_multi_label_heads() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let err = extract_relevance_scores(&[2, 1], &[0.5, bad], 2)
                .expect_err("non-finite single-label score must fail");
            assert!(err.to_string().contains("non-finite"), "{err:#}");

            let err = extract_relevance_scores(&[1], &[bad], 1)
                .expect_err("non-finite rank-1 score must fail");
            assert!(err.to_string().contains("non-finite"), "{err:#}");
        }

        let err = extract_relevance_scores(&[1, 2], &[f32::INFINITY, f32::INFINITY], 1)
            .expect_err("INF - INF softmax must fail instead of emitting NaN");
        assert!(err.to_string().contains("non-finite"), "{err:#}");

        let err = extract_relevance_scores(&[1, 2], &[0.0, f32::NAN], 1)
            .expect_err("NaN binary logit must fail");
        assert!(err.to_string().contains("non-finite"), "{err:#}");

        let err = extract_relevance_scores(&[1, 2], &[0.0, f32::NEG_INFINITY], 1)
            .expect_err("-Inf binary logit must fail");
        assert!(err.to_string().contains("non-finite"), "{err:#}");
    }

    #[test]
    fn binary_classifier_head_returns_positive_class_softmax() {
        // Rows are [negative, positive].
        let logits = vec![2.0, 0.0, 0.0, 2.0];
        let scores = extract_relevance_scores(&[2, 2], &logits, 2).unwrap();
        assert!(scores[0] < 0.15, "expected low pos prob, got {}", scores[0]);
        assert!(
            scores[1] > 0.85,
            "expected high pos prob, got {}",
            scores[1]
        );
    }

    #[test]
    fn three_class_head_takes_last_column_softmax() {
        // [contradict=0, neutral=0, entail=3]: the entail column is last by
        // NLI convention; softmax over the row should dominate.
        let logits = vec![0.0, 0.0, 3.0];
        let scores = extract_relevance_scores(&[1, 3], &logits, 1).unwrap();
        assert!(scores[0] > 0.85);
    }

    #[test]
    fn score_in_batches_splits_at_batch_size_and_preserves_order() {
        let docs: Vec<String> = (0..33).map(|i| format!("doc{i}")).collect();
        let doc_refs: Vec<&str> = docs.iter().map(String::as_str).collect();

        let mut batch_lens = Vec::new();
        let scores = score_in_batches(&doc_refs, 32, |batch| {
            batch_lens.push(batch.len());
            batch
                .iter()
                .map(|d| Ok(d.trim_start_matches("doc").parse::<f32>().unwrap()))
                .collect()
        })
        .unwrap();

        assert_eq!(batch_lens, vec![32, 1]);
        let expected: Vec<f32> = (0..33).map(|i| i as f32).collect();
        assert_eq!(scores, expected);
    }

    #[test]
    fn score_in_batches_empty_input_never_calls_closure() {
        let scores = score_in_batches(&[], 32, |_| -> anyhow::Result<Vec<f32>> {
            panic!("closure must not run on empty input")
        })
        .unwrap();
        assert!(scores.is_empty());
    }

    #[test]
    fn score_in_batches_wrong_length_batch_is_an_error() {
        let docs = ["a", "b", "c"];
        let err = score_in_batches(&docs, 2, |batch| Ok(vec![0.0; batch.len() + 1]))
            .expect_err("a wrong-length batch result must not be concatenated");
        assert!(
            err.to_string().contains("scores"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn zero_output_session_outputs_are_rejected_without_panicking() {
        let dir = tempfile::tempdir().unwrap();
        let env = crate::model::ort_environment().unwrap();

        let zero_path = dir.path().join("zero_outputs.onnx");
        std::fs::write(
            &zero_path,
            crate::model::test_support::zero_output_onnx_bytes(),
        )
        .unwrap();
        if let Ok(mut session) = ort::session::Session::builder(&env)
            .unwrap()
            .commit_from_file(&zero_path)
        {
            let ids = ort::value::Tensor::from_array(([1usize, 1], vec![1i64])).unwrap();
            let mask = ort::value::Tensor::from_array(([1usize, 1], vec![1i64])).unwrap();
            let outputs = session
                .run(ort::inputs!["input_ids" => ids, "attention_mask" => mask])
                .unwrap();
            let err = super::first_session_output(&outputs)
                .expect_err("0-output reranker run must fail cleanly");
            assert!(err.to_string().contains("no outputs"), "{err:#}");
        }

        let tiny_path = dir.path().join("tiny.onnx");
        std::fs::write(
            &tiny_path,
            crate::model::test_support::tiny_onnx_bytes(2, false, None),
        )
        .unwrap();
        let mut session = ort::session::Session::builder(&env)
            .unwrap()
            .commit_from_file(&tiny_path)
            .unwrap();
        let ids = ort::value::Tensor::from_array(([1usize, 1], vec![1i64])).unwrap();
        let mask = ort::value::Tensor::from_array(([1usize, 1], vec![1i64])).unwrap();
        let mut outputs = session
            .run(ort::inputs!["input_ids" => ids, "attention_mask" => mask])
            .unwrap();
        assert!(outputs.remove("embeddings").is_some());
        assert_eq!(outputs.len(), 0);
        let err = super::first_session_output(&outputs)
            .expect_err("empty SessionOutputs must fail without panicking");
        assert!(err.to_string().contains("no outputs"), "{err:#}");
    }
}
