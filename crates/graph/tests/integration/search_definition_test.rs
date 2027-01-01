use codesage_graph::search;
use codesage_protocol::{FileInfo, Language, SearchRequest, Symbol, SymbolKind};
use codesage_storage::{Database, db::DEFAULT_EMBEDDING_DIM};

#[test]
fn admitted_definitions_respect_restrictions_and_pagination() {
    let db = Database::open_in_memory().unwrap();
    let near = vec![0.0; DEFAULT_EMBEDDING_DIM];
    let mut far = near.clone();
    far[0] = 1.0;
    for (path, language, name, content, embedding) in [
        (
            "src/a.rs",
            Language::Rust,
            "entry_a",
            "fn entry_a() {}",
            &near,
        ),
        (
            "src/b.rs",
            Language::Rust,
            "entry_b",
            "fn entry_b() {}",
            &near,
        ),
        (
            "src/c.rs",
            Language::Rust,
            "entry_c",
            "fn entry_c() {}",
            &near,
        ),
        (
            "src/one.rs",
            Language::Rust,
            "FooBar",
            "struct FooBar;",
            &far,
        ),
        (
            "src/nested/two.ts",
            Language::TypeScript,
            "FooBar",
            "class FooBar {}",
            &far,
        ),
        (
            "vendor/three.rs",
            Language::Rust,
            "FooBar",
            "struct FooBar;",
            &far,
        ),
        (
            "foreign/four.py",
            Language::Python,
            "FooBar",
            "class FooBar: pass",
            &far,
        ),
    ] {
        let file = db
            .upsert_file(&FileInfo {
                path: path.into(),
                language,
                content_hash: path.into(),
                is_test: false,
            })
            .unwrap();
        let symbol = Symbol {
            name: name.into(),
            qualified_name: name.into(),
            kind: SymbolKind::Struct,
            file_path: path.into(),
            line_start: 1,
            line_end: 1,
            col_start: 0,
            col_end: 0,
            rationale: Vec::new(),
            visibility: None,
            is_test: false,
            signature: None,
            overloaded: false,
            same_line_overload: false,
        };
        db.insert_symbols(file, &[symbol]).unwrap();
        db.insert_chunks(
            path,
            language.as_str(),
            &[(content, 1, 1, embedding.as_slice())],
        )
        .unwrap();
    }
    // A short symbol avoids the rare-token BM25 gate. With limit=1 only the three
    // near entries are retrieved, so a definition can come only from the index.
    let mut request = SearchRequest {
        query: "FooBar".into(),
        limit: Some(1),
        offset: None,
        languages: None,
        paths: None,
        adaptive_limit: false,
        explain: true,
        name_more_files: false,
    };
    let unrestricted = search(&db, &near, None, &request).unwrap();
    assert_eq!(unrestricted.len(), 1);
    assert!(unrestricted[0].content.contains("FooBar"));
    assert_eq!(
        unrestricted[0].trace.as_ref().unwrap()[0].stage,
        "indexed_definition"
    );

    for (filter_language, filter_path, expected_count) in
        [(true, false, 5), (false, true, 5), (true, true, 4)]
    {
        request.languages = filter_language.then(|| vec![Language::Rust]);
        // '*' must retain the existing separator-crossing glob semantics.
        request.paths = filter_path.then(|| vec!["src/*".into()]);
        for (limit, offset) in [(1, 0), (1, 1), (10, 0)] {
            request.limit = Some(limit);
            request.offset = Some(offset);
            let results = search(&db, &near, None, &request).unwrap();
            assert_eq!(results.len(), if limit == 10 { expected_count } else { 1 });
            for result in results {
                assert!(
                    !filter_language || result.language == Language::Rust,
                    "excluded language in {result:?}"
                );
                assert!(
                    !filter_path || result.file_path.starts_with("src/"),
                    "excluded path in {result:?}"
                );
            }
        }
    }

    request.limit = Some(10);
    request.offset = None;
    request.languages = None;
    request.paths = Some(vec![]);
    assert!(search(&db, &near, None, &request).unwrap().is_empty());
    request.paths = None;
    request.languages = Some(vec![]);
    assert!(search(&db, &near, None, &request).unwrap().is_empty());
}
