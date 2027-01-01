use codesage_graph::{
    find_references, find_symbol, full_index, impact_analysis, search_page, trace_call_path,
};
use codesage_protocol::{
    CallPathRequest, FileInfo, FindReferencesRequest, FindSymbolRequest, Handle, ImpactRequest,
    ImpactTarget, Language, ReferenceKind, SearchRequest, SymbolKind,
};
use codesage_storage::{Database, db::DEFAULT_EMBEDDING_DIM};

fn index_files(files: &[(&str, &str)]) -> (tempfile::TempDir, Database) {
    let dir = tempfile::tempdir().unwrap();
    for (rel, content) in files {
        let path = dir.path().join(rel);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, content).unwrap();
    }
    let db = Database::open_in_memory().unwrap();
    full_index(dir.path(), &db, &[], false).unwrap();
    (dir, db)
}

#[test]
fn js_and_ts_private_methods_bind_only_within_their_own_class() {
    for (ext, typed, jsx) in [
        ("js", false, false),
        ("jsx", false, true),
        ("ts", true, false),
        ("tsx", true, true),
    ] {
        let param_alpha = if typed { "other: Alpha" } else { "other" };
        let param_beta = if typed { "other: Beta" } else { "other" };
        let param_sub = if typed { "other: Sub" } else { "other" };
        let view = if jsx {
            "  render() { return <div />; }\n"
        } else {
            ""
        };
        let store_path = format!("src/store.{ext}");
        let other_path = format!("src/other.{ext}");
        let store = format!(
            "function helper() {{}}\n\
             export class Alpha {{\n\
               #save() {{ helper(); }}\n\
               static #flush() {{}}\n\
               save() {{}}\n\
               run({param_alpha}) {{\n\
                 this.#save();\n\
                 other.#save();\n\
                 Alpha.#flush();\n\
                 this.save();\n\
               }}\n\
             {view}}}\n\
             class Beta {{\n\
               #save() {{}}\n\
               run({param_beta}) {{\n\
                 this.#save();\n\
                 other.#save();\n\
               }}\n\
             }}\n\
             class Sub extends Alpha {{\n\
               #save() {{}}\n\
               subRun({param_sub}) {{\n\
                 this.#save();\n\
                 other.#save();\n\
               }}\n\
             }}\n\
             class PlainSub extends Alpha {{\n\
               plainRun({param_alpha}) {{\n\
                 other.#save();\n\
               }}\n\
             }}\n\
             class ArrowHolder {{\n\
               #save = () => {{}};\n\
               save = () => {{}};\n\
               callField() {{\n\
                 this.#save();\n\
                 this.save();\n\
               }}\n\
             }}\n"
        );
        let other = "import { Alpha as ImportedAlpha } from \"./store\";\n\
             export class Alpha {\n\
               #save() {}\n\
               run() {\n\
                 this.#save();\n\
                 return ImportedAlpha;\n\
               }\n\
             }\n";
        let (_dir, db) = index_files(&[(&store_path, &store), (&other_path, other)]);

        let store_alpha_handle = Handle::symbol(&store_path, "Alpha.#save", None).to_string();
        let store_beta_handle = Handle::symbol(&store_path, "Beta.#save", None).to_string();
        let store_sub_handle = Handle::symbol(&store_path, "Sub.#save", None).to_string();
        let store_flush_handle = Handle::symbol(&store_path, "Alpha.#flush", None).to_string();
        let other_alpha_handle = Handle::symbol(&other_path, "Alpha.#save", None).to_string();
        assert_eq!(
            store_alpha_handle,
            format!("sym:{store_path}#Alpha.%23save")
        );

        // find_symbol accepts bare #save, qualified Alpha.#save, and escaped sym: handle.
        let bare = find_symbol(
            &db,
            &FindSymbolRequest {
                name: "#save".into(),
                kind: None,
            },
        )
        .unwrap();
        let mut bare_handles: Vec<String> = bare
            .results
            .iter()
            .map(|s| s.handle().to_string())
            .collect();
        bare_handles.sort();
        let mut expected_handles = vec![
            store_alpha_handle.clone(),
            store_beta_handle.clone(),
            store_sub_handle.clone(),
            other_alpha_handle.clone(),
        ];
        expected_handles.sort();
        assert_eq!(bare_handles, expected_handles, "{ext}");

        let by_handle = find_symbol(
            &db,
            &FindSymbolRequest {
                name: store_alpha_handle.clone(),
                kind: None,
            },
        )
        .unwrap();
        assert_eq!(by_handle.results.len(), 1, "{ext}: {by_handle:?}");
        assert_eq!(by_handle.results[0].name, "#save");
        assert_eq!(by_handle.results[0].qualified_name, "Alpha.#save");
        assert_eq!(by_handle.results[0].kind, SymbolKind::Method);

        // Calls inside Alpha.#save belong to Alpha.#save, not Alpha.
        let helper_refs = find_references(
            &db,
            &FindReferencesRequest {
                symbol_name: "helper".into(),
                kind: Some(ReferenceKind::Call),
            },
        )
        .unwrap();
        assert_eq!(helper_refs.results.len(), 1, "{ext}: {helper_refs:?}");
        assert_eq!(
            helper_refs.results[0].from_symbol.as_deref(),
            Some("Alpha.#save"),
            "{ext}"
        );
        assert_eq!(
            helper_refs.results[0]
                .from_handle()
                .map(|h| h.to_string())
                .as_deref(),
            Some(store_alpha_handle.as_str()),
            "{ext}"
        );

        // find_references("#save") returns every private call with exact per-class `to`.
        let all_private = find_references(
            &db,
            &FindReferencesRequest {
                symbol_name: "#save".into(),
                kind: Some(ReferenceKind::Call),
            },
        )
        .unwrap();
        let to_for = |file: &str, caller: &str| -> Vec<Option<String>> {
            all_private
                .results
                .iter()
                .filter(|r| r.from_file == file && r.from_symbol.as_deref() == Some(caller))
                .map(|r| r.to.clone())
                .collect()
        };
        assert_eq!(
            to_for(&store_path, "Alpha.run"),
            vec![
                Some(store_alpha_handle.clone()),
                Some(store_alpha_handle.clone()),
            ],
            "{ext}: {all_private:?}"
        );
        assert_eq!(
            to_for(&store_path, "Beta.run"),
            vec![
                Some(store_beta_handle.clone()),
                Some(store_beta_handle.clone()),
            ],
            "{ext}"
        );
        assert_eq!(
            to_for(&store_path, "Sub.subRun"),
            vec![
                Some(store_sub_handle.clone()),
                Some(store_sub_handle.clone()),
            ],
            "{ext}"
        );
        assert_eq!(
            to_for(&other_path, "Alpha.run"),
            vec![Some(other_alpha_handle.clone())],
            "{ext}"
        );
        assert_eq!(
            to_for(&store_path, "PlainSub.plainRun"),
            vec![None],
            "{ext}"
        );
        assert_eq!(
            to_for(&store_path, "ArrowHolder.callField"),
            vec![None],
            "{ext}"
        );

        // Qualified and handle queries never return Beta or Sub calls.
        for query in ["Alpha.#save", store_alpha_handle.as_str()] {
            let refs = find_references(
                &db,
                &FindReferencesRequest {
                    symbol_name: query.into(),
                    kind: Some(ReferenceKind::Call),
                },
            )
            .unwrap();
            assert!(
                refs.results.iter().all(|r| {
                    r.from_symbol.as_deref() == Some("Alpha.run")
                        && r.to.as_deref()
                            == Some(if r.from_file == store_path {
                                store_alpha_handle.as_str()
                            } else {
                                other_alpha_handle.as_str()
                            })
                }),
                "{ext} query {query}: {refs:?}"
            );
            assert_eq!(refs.results.len(), 3, "{ext} query {query}: {refs:?}");
        }

        // Static Class.#flush() binds to Alpha.#flush.
        let flush_refs = find_references(
            &db,
            &FindReferencesRequest {
                symbol_name: "Alpha.#flush".into(),
                kind: Some(ReferenceKind::Call),
            },
        )
        .unwrap();
        assert_eq!(flush_refs.results.len(), 1, "{ext}: {flush_refs:?}");
        assert_eq!(
            flush_refs.results[0].to.as_deref(),
            Some(store_flush_handle.as_str()),
            "{ext}"
        );

        // Public save() calls never bind to any #save method.
        let public_refs = find_references(
            &db,
            &FindReferencesRequest {
                symbol_name: "save".into(),
                kind: Some(ReferenceKind::Call),
            },
        )
        .unwrap();
        assert_eq!(public_refs.results.len(), 2, "{ext}: {public_refs:?}");
        assert!(
            public_refs
                .results
                .iter()
                .all(|r| r.to_name == "save" && !r.to.as_deref().unwrap_or("").contains("%23")),
            "{ext}: {public_refs:?}"
        );

        // Call paths stay strictly within the declaring class and reach body callees.
        let alpha_run = Handle::symbol(&store_path, "Alpha.run", None).to_string();
        let sub_run = Handle::symbol(&store_path, "Sub.subRun", None).to_string();
        let plain_run = Handle::symbol(&store_path, "PlainSub.plainRun", None).to_string();
        let arrow_run = Handle::symbol(&store_path, "ArrowHolder.callField", None).to_string();

        let trace = |from: &str, to: &str| {
            trace_call_path(
                &db,
                &CallPathRequest {
                    from: from.into(),
                    to: to.into(),
                    max_depth: 4,
                },
            )
            .unwrap()
        };
        assert!(trace(&alpha_run, &store_alpha_handle).found, "{ext}");
        let through_private = trace(&alpha_run, "helper");
        assert!(through_private.found, "{ext}: {through_private:?}");
        assert_eq!(
            through_private
                .steps
                .iter()
                .map(|s| s.qualified_name.as_str())
                .collect::<Vec<_>>(),
            ["Alpha.run", "Alpha.#save", "helper"],
            "{ext}"
        );
        assert!(!trace(&alpha_run, &store_beta_handle).found, "{ext}");
        assert!(!trace(&alpha_run, &store_sub_handle).found, "{ext}");
        assert!(!trace(&alpha_run, &other_alpha_handle).found, "{ext}");
        assert!(trace(&sub_run, &store_sub_handle).found, "{ext}");
        assert!(!trace(&sub_run, &store_alpha_handle).found, "{ext}");
        assert!(!trace(&plain_run, &store_alpha_handle).found, "{ext}");
        assert!(!trace(&arrow_run, &store_alpha_handle).found, "{ext}");

        // Impact on store's Alpha.#save never crosses into other.ts's Alpha.
        let impacted = impact_analysis(
            &db,
            &ImpactRequest {
                target: ImpactTarget::Symbol {
                    name: store_alpha_handle.clone(),
                },
                depth: 2,
                source_only: false,
            },
        )
        .unwrap();
        assert!(
            impacted.is_empty(),
            "{ext} private method must have no cross-file impact: {impacted:?}"
        );
    }
}

#[test]
fn js_and_ts_private_methods_respect_lexical_nesting_and_duplicate_class_names() {
    let source = r#"class Outer {
  #save() {}
  makeInner() {
    return class Inner {
      run(o) { o.#save(); }
    };
  }
  makeShadow() {
    return class Shadow {
      #save() {}
      run() { this.#save(); }
    };
  }
  makeField() {
    return class Field {
      #save = () => {};
      run() { this.#save(); }
    };
  }
}

function first() {
  class Box {
    #save() { return 1; }
    run() { return this.#save(); }
  }
  return new Box();
}

function second() {
  class Box {
    #save() { return 2; }
    run() { return this.#save(); }
  }
  return new Box();
}
"#;
    let (_dir, db) = index_files(&[("src/nested.js", source)]);

    let outer_handle = Handle::symbol("src/nested.js", "Outer.#save", None).to_string();
    let shadow_handle = Handle::symbol("src/nested.js", "Shadow.#save", None).to_string();

    let all_refs = find_references(
        &db,
        &FindReferencesRequest {
            symbol_name: "#save".into(),
            kind: Some(ReferenceKind::Call),
        },
    )
    .unwrap();
    let by_caller = |caller: &str| -> Vec<Option<String>> {
        all_refs
            .results
            .iter()
            .filter(|r| r.from_symbol.as_deref() == Some(caller))
            .map(|r| r.to.clone())
            .collect()
    };
    assert_eq!(by_caller("Inner.run"), vec![Some(outer_handle)]);
    assert_eq!(by_caller("Shadow.run"), vec![Some(shadow_handle)]);
    assert_eq!(by_caller("Field.run"), vec![None]);

    let mut box_saves = find_symbol(
        &db,
        &FindSymbolRequest {
            name: "Box.#save".into(),
            kind: None,
        },
    )
    .unwrap()
    .results;
    box_saves.sort_by_key(|s| s.line_start);
    assert_eq!(box_saves.len(), 2, "{box_saves:?}");
    let first_save = box_saves[0].handle().to_string();
    let second_save = box_saves[1].handle().to_string();

    let mut box_runs = find_symbol(
        &db,
        &FindSymbolRequest {
            name: "Box.run".into(),
            kind: None,
        },
    )
    .unwrap()
    .results;
    box_runs.sort_by_key(|s| s.line_start);
    assert_eq!(box_runs.len(), 2, "{box_runs:?}");
    let first_run = box_runs[0].handle().to_string();
    let second_run = box_runs[1].handle().to_string();

    let trace = |from: &str, to: &str| {
        trace_call_path(
            &db,
            &CallPathRequest {
                from: from.into(),
                to: to.into(),
                max_depth: 2,
            },
        )
        .unwrap()
        .found
    };
    assert!(trace(&first_run, &first_save));
    assert!(!trace(&first_run, &second_save));
    assert!(trace(&second_run, &second_save));
    assert!(!trace(&second_run, &first_save));
}

#[test]
fn search_handles_private_method_names_with_hash() {
    let dir = tempfile::tempdir().unwrap();
    let source = "export class Store {\n  #save() {\n    return 1;\n  }\n  run() {\n    this.#save();\n  }\n}\n";
    let store = dir.path().join("src/store.ts");
    std::fs::create_dir_all(store.parent().unwrap()).unwrap();
    std::fs::write(&store, source).unwrap();

    let db = Database::open_in_memory().unwrap();
    full_index(dir.path(), &db, &[], false).unwrap();

    let near = vec![0.0; DEFAULT_EMBEDDING_DIM];
    let mut far = near.clone();
    far[0] = 1.0;

    for (path, content) in [
        ("src/other_a.ts", "export function otherA() { return 1; }"),
        ("src/other_b.ts", "export function otherB() { return 2; }"),
        ("src/other_c.ts", "export function otherC() { return 3; }"),
    ] {
        db.upsert_file(&FileInfo {
            path: path.into(),
            language: Language::TypeScript,
            content_hash: path.into(),
            is_test: false,
        })
        .unwrap();
        db.insert_chunks(
            path,
            Language::TypeScript.as_str(),
            &[(content, 1, 1, near.as_slice())],
        )
        .unwrap();
    }
    db.insert_chunks(
        "src/store.ts",
        Language::TypeScript.as_str(),
        &[(source, 1, 8, far.as_slice())],
    )
    .unwrap();

    for query in ["#save", "Store.#save"] {
        let page = search_page(
            &db,
            &near,
            None,
            &SearchRequest {
                query: query.into(),
                limit: Some(1),
                offset: None,
                languages: None,
                paths: None,
                adaptive_limit: false,
                explain: true,
                name_more_files: false,
            },
        )
        .unwrap();
        assert_eq!(page.lexical_fallback_reason, None, "{query}");
        assert_eq!(page.results.len(), 1, "{query}: {:?}", page.results);
        assert_eq!(
            page.results[0].file_path, "src/store.ts",
            "{query}: {:?}",
            page.results
        );
    }

    for prose in ["how does Store.#save work", "call #save() safely", "#"] {
        let page = search_page(
            &db,
            &near,
            None,
            &SearchRequest {
                query: prose.into(),
                limit: Some(5),
                offset: None,
                languages: None,
                paths: None,
                adaptive_limit: false,
                explain: false,
                name_more_files: false,
            },
        )
        .unwrap();
        assert_eq!(page.lexical_fallback_reason, None, "{prose}");
        assert!(!page.results.is_empty(), "{prose}");
    }
}

#[test]
fn js_and_ts_same_line_private_methods_stay_unresolved_without_false_call_path() {
    let source = "function wrong(){} const A=class { #f(){} run(){this.#f()} }, B=class { #f(){wrong()} };\n";
    for ext in ["js", "ts"] {
        let path = format!("src/one_line.{ext}");
        let (_dir, db) = index_files(&[(&path, source)]);
        let run_handle = Handle::symbol(&path, "run", None).to_string();
        let path_to_wrong = trace_call_path(
            &db,
            &CallPathRequest {
                from: run_handle,
                to: "wrong".into(),
                max_depth: 4,
            },
        )
        .unwrap();
        assert!(
            !path_to_wrong.found,
            "{ext}: same-line anonymous #f collision must not invent a call path to wrong: {path_to_wrong:?}"
        );

        let refs = find_references(
            &db,
            &FindReferencesRequest {
                symbol_name: "#f".into(),
                kind: Some(ReferenceKind::Call),
            },
        )
        .unwrap();
        assert_eq!(refs.results.len(), 1, "{ext}: {refs:?}");
        assert_eq!(
            refs.results[0].to, None,
            "{ext}: ambiguous same-line #f call must stay unresolved"
        );
    }
}
