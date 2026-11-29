#[cfg(unix)]
#[test]
fn symlinked_parent_alias_matches_global_ignore_identically_to_walker() {
    use std::fs;
    use std::os::unix::fs::symlink;

    use codesage_features::mappers::shared::{list_dir_files, walk_files_bounded};
    use tempfile::tempdir;

    let outer = tempdir().unwrap();
    let outer_path = outer.path().canonicalize().unwrap();
    let real_parent = outer_path.join("real");
    let alias_parent = outer_path.join("alias");
    let real_repo = real_parent.join("repo");
    fs::create_dir_all(real_repo.join("sub")).unwrap();
    fs::write(real_repo.join("sub/hidden.rs"), "fn h() {}\n").unwrap();
    fs::create_dir_all(real_repo.join("kept")).unwrap();
    fs::write(real_repo.join("kept/ok.rs"), "fn ok() {}\n").unwrap();
    symlink(&real_parent, &alias_parent).unwrap();

    let global_excludes = outer_path.join("global_ignore");
    fs::write(&global_excludes, "/alias/repo/sub/\n").unwrap();
    let global_gitconfig = outer_path.join("gitconfig");
    fs::write(
        &global_gitconfig,
        format!("[core]\n\texcludesFile = {}\n", global_excludes.display()),
    )
    .unwrap();

    let prev_cwd = std::env::current_dir().unwrap();
    let prev_cfg = std::env::var_os("GIT_CONFIG_GLOBAL");
    std::env::set_current_dir(&outer_path).unwrap();
    // Safe: this integration test runs in its own single-test OS process.
    unsafe {
        std::env::set_var("GIT_CONFIG_GLOBAL", &global_gitconfig);
    }

    let alias_repo = alias_parent.join("repo");
    let rel_alias_repo = std::path::Path::new("././alias/repo");
    let root_walk = walk_files_bounded(&alias_repo, &alias_repo, 100, None);
    let explicit_walk = walk_files_bounded(&alias_repo, &alias_repo.join("sub"), 100, None);
    let explicit_list = list_dir_files(&alias_repo, &alias_repo.join("sub"), None, |_| true);
    let rel_root_walk = walk_files_bounded(rel_alias_repo, rel_alias_repo, 100, None);
    let rel_explicit_walk =
        walk_files_bounded(rel_alias_repo, &rel_alias_repo.join("sub"), 100, None);
    let rel_explicit_list =
        list_dir_files(rel_alias_repo, &rel_alias_repo.join("sub"), None, |_| true);

    let _ = std::env::set_current_dir(&prev_cwd);
    unsafe {
        match prev_cfg {
            Some(v) => std::env::set_var("GIT_CONFIG_GLOBAL", v),
            None => std::env::remove_var("GIT_CONFIG_GLOBAL"),
        }
    }

    assert!(root_walk.errors.is_empty(), "{:?}", root_walk.errors);
    assert!(
        explicit_walk.errors.is_empty(),
        "{:?}",
        explicit_walk.errors
    );
    assert_eq!(root_walk.files, vec!["kept/ok.rs".to_string()]);
    assert!(
        explicit_walk.files.is_empty(),
        "explicit subtree walk must match global ignore against original alias path: {:?}",
        explicit_walk.files
    );
    assert!(
        explicit_list.is_empty(),
        "explicit subtree listing must match global ignore against original alias path: {:?}",
        explicit_list
    );

    assert!(
        rel_root_walk.errors.is_empty(),
        "{:?}",
        rel_root_walk.errors
    );
    assert!(
        rel_explicit_walk.errors.is_empty(),
        "{:?}",
        rel_explicit_walk.errors
    );
    assert_eq!(rel_root_walk.files, vec!["kept/ok.rs".to_string()]);
    assert!(
        rel_explicit_walk.files.is_empty(),
        "explicit subtree walk under `././alias/repo` must match global ignore identically to root walk: {:?}",
        rel_explicit_walk.files
    );
    assert!(
        rel_explicit_list.is_empty(),
        "explicit subtree listing under `././alias/repo` must match global ignore identically to root walk: {:?}",
        rel_explicit_list
    );

    // Local anchored ignore parity for `././local_repo` with `/sub/` and `/sub/a.rs`
    // in `local_repo/.gitignore`: both directory and descendant file rules must
    // match the root walk identically on explicit subtree walks and listings.
    let local_repo = outer_path.join("local_repo");
    fs::create_dir_all(local_repo.join("sub")).unwrap();
    fs::write(local_repo.join("sub/a.rs"), "fn a() {}\n").unwrap();

    for rule in ["/sub/\n", "/sub/a.rs\n"] {
        fs::write(local_repo.join(".gitignore"), rule).unwrap();

        std::env::set_current_dir(&outer_path).unwrap();
        let dotdot_local = std::path::Path::new("././local_repo");
        let local_root_walk = walk_files_bounded(dotdot_local, dotdot_local, 100, None);
        let local_explicit_walk =
            walk_files_bounded(dotdot_local, &dotdot_local.join("sub"), 100, None);
        let local_explicit_list =
            list_dir_files(dotdot_local, &dotdot_local.join("sub"), None, |_| true);
        let _ = std::env::set_current_dir(&prev_cwd);

        assert!(
            local_root_walk.errors.is_empty(),
            "rule {rule:?}: {:?}",
            local_root_walk.errors
        );
        assert!(
            local_explicit_walk.errors.is_empty(),
            "rule {rule:?}: {:?}",
            local_explicit_walk.errors
        );
        assert_eq!(
            local_root_walk.files,
            vec!["sub/a.rs".to_string()],
            "WalkBuilder under `././local_repo` with rule {rule:?} uses lexical root matching and includes sub/a.rs"
        );
        assert_eq!(
            local_explicit_walk.files, local_root_walk.files,
            "explicit subtree walk under `././local_repo` must match root walk for anchored local rule {rule:?}"
        );
        assert_eq!(
            local_explicit_list, local_root_walk.files,
            "explicit subtree listing under `././local_repo` must match root walk for anchored local rule {rule:?}"
        );
    }
}
