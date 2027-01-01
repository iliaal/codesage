pub mod db;
pub mod embedding_cache;
pub mod schema;

pub use embedding_cache::EmbeddingCache;

pub use db::{
    Database, JsPathProbe, PathSidecarVerdicts, RawSearchRow, SemanticAttestation,
    StaleSemanticFingerprint, embedding_to_bytes, is_unique_violation,
};
