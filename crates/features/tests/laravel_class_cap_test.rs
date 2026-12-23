use codesage_features::map_features_detailed;
use codesage_storage::Database;

#[test]
fn large_laravel_class_directories_do_not_fail_the_pass() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let write = |rel: String, content: &str| {
        let path = root.join(rel);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, content).unwrap();
    };
    write("artisan".into(), "#!/usr/bin/env php\n");
    write(
        "composer.json".into(),
        r#"{"name":"acme/app","require":{"laravel/framework":"^11.0"}}"#,
    );
    for (class_dir, files) in [
        ("app/Services", 4_000),
        ("app/Http/Controllers", 501),
        ("app/Http/Requests", 501),
        ("app/Console/Commands", 501),
    ] {
        for i in 0..files {
            write(format!("{class_dir}/C{i:04}.php"), "<?php\n");
        }
    }

    let db = Database::open_in_memory().unwrap();
    let outcome = map_features_detailed(root, &db, &[]).unwrap();

    assert!(
        outcome.mapper_errors.is_empty() && outcome.reached_limits.is_empty(),
        "{outcome:?}"
    );
    assert!(outcome.stats.total_features >= 5_503, "{:?}", outcome.stats);
}
