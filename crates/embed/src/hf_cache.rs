//! Path names inside the local Hugging Face cache, byte for byte as the
//! `hf-hub` crate (0.5) builds them, because other programs share that cache.

use std::path::{Path, PathBuf};

/// The `hub` directory of a Hugging Face home.
#[derive(Clone, Debug)]
pub(crate) struct Cache {
    path: PathBuf,
}

impl Cache {
    pub(crate) fn new(path: PathBuf) -> Self {
        Self { path }
    }

    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    /// The trimmed content of the `token` file beside `hub`.
    pub(crate) fn token(&self) -> Option<String> {
        let mut path = self.path.clone();
        path.pop();
        path.push("token");
        if path.exists() {
            tracing::info!("Using token file found {path:?}");
        }
        let content = std::fs::read_to_string(path).ok()?;
        let token = content.trim();
        (!token.is_empty()).then(|| token.to_string())
    }

    pub(crate) fn repo(&self, repo: Repo) -> CacheRepo {
        CacheRepo {
            path: self.path.join(repo.folder_name()),
        }
    }
}

/// The directory of one repository inside a [`Cache`].
#[derive(Debug)]
pub(crate) struct CacheRepo {
    path: PathBuf,
}

impl CacheRepo {
    pub(crate) fn blob_path(&self, etag: &str) -> PathBuf {
        self.path.join("blobs").join(etag)
    }

    /// The snapshot directory of one commit, holding links into `blobs`.
    pub(crate) fn pointer_path(&self, commit_hash: &str) -> PathBuf {
        self.path.join("snapshots").join(commit_hash)
    }
}

/// A model repository at one revision.
#[derive(Clone, Debug)]
pub(crate) struct Repo {
    repo_id: String,
    revision: String,
}

impl Repo {
    pub(crate) fn model(repo_id: String) -> Self {
        Self::with_revision(repo_id, "main".to_string())
    }

    pub(crate) fn with_revision(repo_id: String, revision: String) -> Self {
        Self { repo_id, revision }
    }

    pub(crate) fn folder_name(&self) -> String {
        format!("models--{}", self.repo_id).replace('/', "--")
    }

    pub(crate) fn revision(&self) -> &str {
        &self.revision
    }

    pub(crate) fn url(&self) -> String {
        self.repo_id.clone()
    }

    pub(crate) fn url_revision(&self) -> String {
        self.revision.replace('/', "%2F")
    }

    pub(crate) fn api_url(&self) -> String {
        format!("models/{}/revision/{}", self.repo_id, self.url_revision())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_keep_the_hf_hub_layout() {
        let repo = Repo::with_revision("org/group/name".into(), "refs/pr/1".into());
        assert_eq!(repo.folder_name(), "models--org--group--name");
        assert_eq!(repo.url(), "org/group/name");
        assert_eq!(repo.url_revision(), "refs%2Fpr%2F1");
        assert_eq!(
            repo.api_url(),
            "models/org/group/name/revision/refs%2Fpr%2F1"
        );
        let cached = Cache::new("/hf/hub".into()).repo(repo);
        assert_eq!(
            cached.pointer_path("0123abc").join("onnx/model.onnx"),
            Path::new("/hf/hub/models--org--group--name/snapshots/0123abc/onnx/model.onnx")
        );
        assert_eq!(
            cached.blob_path("etag"),
            Path::new("/hf/hub/models--org--group--name/blobs/etag")
        );
        assert_eq!(Repo::model("gpt2".into()).revision(), "main");
    }
}
