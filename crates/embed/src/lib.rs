pub mod chunk;
pub mod config;
pub mod cuda_gemm;
#[cfg(any(feature = "cuda", test))]
mod cuda_preload;
pub mod fingerprint;
mod hf_cache;
mod hf_client;
pub mod model;
pub mod reranker;
mod run_control;

/// Expose the NVIDIA library-directory discovery result to the doctor command without
/// leaking the internal cache type.
pub fn nvidia_lib_dirs() -> Vec<std::path::PathBuf> {
    model::public_nvidia_lib_dirs()
}
