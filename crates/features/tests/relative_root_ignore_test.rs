use std::fs;
use std::path::Path;

use codesage_features::mappers::shared::{list_dir_files, walk_files_bounded};
use tempfile::tempdir;

/// Runs in its own integration-test process so switching cwd to `repo` and
/// passing relative `Path::new(".")` cannot race with parallel unit tests.
#[test]
fn relative_dot_root_matches_walker_with_parent_ignore_whitelist() {
    let outer = tempdir().unwrap();
    let repo = outer.path().join("repo");
    fs::create_dir_all(repo.join(".hidden")).unwrap();
    fs::write(
        repo.join(".hidden/route.js"),
        "// allowed by parent .ignore\n",
    )
    .unwrap();
    fs::write(outer.path().join(".ignore"), "!repo/.hidden/\n").unwrap();

    let prev_cwd = std::env::current_dir().unwrap();
    std::env::set_current_dir(&repo).unwrap();
    let root_walk = walk_files_bounded(Path::new("."), Path::new("."), 100, None);
    let explicit_walk = walk_files_bounded(Path::new("."), Path::new("./.hidden"), 100, None);
    let explicit_list = list_dir_files(Path::new("."), Path::new("./.hidden"), None, |_| true);
    let _ = std::env::set_current_dir(&prev_cwd);

    assert!(root_walk.errors.is_empty(), "{:?}", root_walk.errors);
    assert!(
        explicit_walk.errors.is_empty(),
        "{:?}",
        explicit_walk.errors
    );
    assert_eq!(root_walk.files, vec![".hidden/route.js".to_string()]);
    assert_eq!(
        explicit_walk.files, root_walk.files,
        "explicit subtree walk under relative `.` root must honor parent `.ignore` identically to root walk"
    );
    assert_eq!(
        explicit_list, root_walk.files,
        "explicit subtree listing under relative `.` root must honor parent `.ignore` identically to root walk"
    );
}
