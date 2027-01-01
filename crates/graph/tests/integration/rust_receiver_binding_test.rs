use codesage_graph::{find_references, full_index, impact_analysis};
use codesage_protocol::{FindReferencesRequest, ImpactRequest, ImpactTarget, ReferenceKind};
use codesage_storage::Database;

/// A workspace whose binary depends on `box-core` through the facade
/// `boxes`, which renames and re-exports it.
const WORKSPACE: &[(&str, &str)] = &[
    (
        "Cargo.toml",
        "[workspace]\nmembers = [\"crates/*\"]\n[workspace.package]\nedition = \"2021\"\n",
    ),
    (
        "crates/core/Cargo.toml",
        "[package]\nname = \"box-core\"\nversion = \"0.0.0\"\nedition = \"2021\"\n",
    ),
    (
        "crates/core/src/lib.rs",
        "pub mod shape;\nmod wire;\npub use crate::shape::Lid;\npub use crate::wire::*;\n",
    ),
    (
        "crates/core/src/shape.rs",
        "pub trait Open {\n    fn open(&self);\n    fn twice(&self) {}\n}\n\
         pub trait Shut: Open {}\n\
         pub struct Box2;\n\
         impl Box2 {\n    pub const MAX: u8 = 1;\n    pub fn new() -> Self { Box2 }\n    pub fn try_new() -> Result<Self, ()> { Ok(Box2) }\n    pub fn lid(&self) -> &Lid { todo!() }\n    pub fn run(&self) {}\n}\n\
         impl Open for Box2 {\n    fn open(&self) {}\n}\n\
         pub struct Lid;\n\
         impl Lid {\n    pub fn run(&self) {}\n}\n\
         pub enum Kind { A, B }\n\
         pub type Alias = Box2;\n\
         pub struct Option;\n\
         #[derive(Default)]\npub struct Tray;\n\
         impl Tray {\n    pub fn put(&self) {}\n}\n\
         pub struct Rack {\n    pub tray: std::sync::Mutex<Tray>,\n}\n\
         pub struct Guard;\n\
         impl std::ops::Deref for Guard {\n    type Target = Box2;\n    fn deref(&self) -> &Box2 { todo!() }\n}\n\
         pub fn held() -> Result<std::sync::MutexGuard<'static, Box2>, ()> { todo!() }\n\
         pub struct Twin;\n\
         impl Twin {\n    pub fn plan(&self) {}\n}\n\
         pub trait Planned {\n    fn plan(&self);\n}\n\
         pub trait Size {\n    fn size(&self);\n}\n\
         macro_rules! sizes { ($($t:ty),*) => { $(impl Size for $t { fn size(&self) {} })* } }\nsizes!(u8, Lid);\n\
         #[derive(Tint)]\npub struct Dyed;\n\
         pub trait Tint {\n    fn tint(&self) {}\n}\n\
         impl<T: Open> Tint for T {}\n\
         pub trait Shown {\n    fn shown(&self) {}\n}\n\
         impl<T: std::fmt::Display> Shown for T {}\n\
         impl Option {\n    pub fn is_none(&self) {}\n}\n",
    ),
    (
        "crates/core/src/wire.rs",
        "pub const LIMIT: u8 = 2;\npub fn make() -> crate::shape::Box2 { todo!() }\npub fn parse(x: u8) {}\n",
    ),
    (
        "crates/facade/Cargo.toml",
        "[package]\nname = \"boxes\"\nversion = \"0.0.0\"\nedition = \"2021\"\n[dependencies]\nbox-core = { path = \"../core\" }\n",
    ),
    (
        "crates/facade/src/lib.rs",
        "pub extern crate box_core as inner;\npub use box_core::shape::Box2 as Renamed;\n",
    ),
    (
        "crates/app/Cargo.toml",
        "[package]\nname = \"app\"\nversion = \"0.0.0\"\nedition = \"2021\"\n[[bin]]\nname = \"app\"\npath = \"code/main.rs\"\n[dependencies]\nbox-core = { path = \"../core\" }\nboxes = { path = \"../facade\" }\n",
    ),
    (
        "crates/app/code/main.rs",
        "mod caller;\nmod local;\nfn main() {}\n",
    ),
    (
        "crates/app/code/local.rs",
        "pub struct Here;\nimpl Here {\n    pub fn run(&self) {}\n}\n\
         use box_core::shape::{Planned, Twin};\nimpl Planned for Twin {\n    fn plan(&self) {}\n}\n",
    ),
];

const CALLER: &str = "crates/app/code/caller.rs";
const SHAPE: &str = "crates/core/src/shape.rs";

fn project(caller: &str) -> (tempfile::TempDir, Database) {
    let root = tempfile::tempdir().unwrap();
    for (path, source) in WORKSPACE.iter().copied().chain([(CALLER, caller)]) {
        let path = root.path().join(path);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, source).unwrap();
    }
    std::fs::create_dir(root.path().join(".codesage")).unwrap();
    let db = Database::open(&root.path().join(".codesage/index.db")).unwrap();
    let stats = full_index(root.path(), &db, &[], false).unwrap();
    assert_eq!(stats.files_failed, 0);
    (root, db)
}

/// The `to` handles of the caller's rows for `name` of `kind`.
fn targets(db: &Database, name: &str, kind: ReferenceKind) -> Vec<Option<String>> {
    let mut rows = find_references(
        db,
        &FindReferencesRequest {
            symbol_name: name.into(),
            kind: Some(kind),
        },
    )
    .unwrap()
    .results;
    rows.retain(|row| row.from_file == CALLER);
    rows.sort_by_key(|row| (row.line, row.col));
    rows.into_iter().map(|row| row.to).collect()
}

fn dependents(db: &Database, target: &str) -> Vec<String> {
    impact_analysis(
        db,
        &ImpactRequest {
            target: ImpactTarget::Symbol {
                name: target.into(),
            },
            depth: 1,
            source_only: false,
        },
    )
    .unwrap()
    .into_iter()
    .map(|entry| entry.file_path)
    .collect()
}

#[test]
fn rust_type_and_value_uses_bind_through_the_path_that_supplies_them() {
    for (source, name, kind, expected) in [
        (
            "use box_core::shape::Box2;\nfn f(x: &Box2) {}\n",
            "Box2",
            ReferenceKind::TypeHint,
            "Box2",
        ),
        (
            "fn f(x: box_core::shape::Box2) {}\n",
            "Box2",
            ReferenceKind::TypeHint,
            "Box2",
        ),
        (
            "use box_core::shape;\nfn f(x: shape::Box2) {}\n",
            "Box2",
            ReferenceKind::TypeHint,
            "Box2",
        ),
        (
            "use boxes::inner::shape::Box2;\nfn f(x: Box2) {}\n",
            "Box2",
            ReferenceKind::TypeHint,
            "Box2",
        ),
        (
            "use box_core::Lid;\nfn f(x: Lid) {}\n",
            "Lid",
            ReferenceKind::TypeHint,
            "Lid",
        ),
        (
            "use box_core::shape::*;\nfn f(x: Lid) {}\n",
            "Lid",
            ReferenceKind::TypeHint,
            "Lid",
        ),
        (
            "use box_core::shape::Kind;\nfn f() { g(Kind::A); }\n",
            "Kind",
            ReferenceKind::TypeHint,
            "Kind",
        ),
        (
            "use box_core::shape::Open;\nfn f<T: Open>(x: T) {}\n",
            "Open",
            ReferenceKind::TypeHint,
            "Open",
        ),
    ] {
        let (_root, db) = project(source);
        assert_eq!(
            targets(&db, name, kind),
            [Some(format!("sym:{SHAPE}#{expected}"))],
            "{source}"
        );
        assert!(
            dependents(&db, &format!("sym:{SHAPE}#{expected}")).contains(&CALLER.to_string()),
            "{source}"
        );
    }
    for (source, name) in [
        ("use box_core::LIMIT;\nfn f() { g(LIMIT); }\n", "LIMIT"),
        ("fn f() { g(box_core::LIMIT); }\n", "LIMIT"),
        ("use box_core::*;\nfn f() { g(LIMIT); }\n", "LIMIT"),
        ("use box_core::parse;\nfn f() { x.map(parse); }\n", "parse"),
    ] {
        let (_root, db) = project(source);
        assert_eq!(
            targets(&db, name, ReferenceKind::ValueUse),
            [Some(format!("sym:crates/core/src/wire.rs#{name}"))],
            "{source}"
        );
    }
    let (_root, db) = project("use boxes::Renamed;\nfn f(x: Renamed) {}\n");
    assert_eq!(
        targets(&db, "Renamed", ReferenceKind::TypeHint),
        [Some(format!("sym:{SHAPE}#Box2"))]
    );
}

#[test]
fn rust_std_names_never_bind_to_a_project_type_without_an_import() {
    for source in [
        "fn f(x: Option<u8>) {}\n",
        "use std::option::Option;\nfn f(x: Option<u8>) {}\n",
        "use crate::local::*;\nfn f(x: Option<u8>) {}\n",
        "use serde::*;\nfn f(x: Option<u8>) {}\n",
    ] {
        let (_root, db) = project(source);
        assert!(
            targets(&db, "Option", ReferenceKind::TypeHint)
                .iter()
                .all(Option::is_none),
            "{source}"
        );
        assert!(
            !dependents(&db, &format!("sym:{SHAPE}#Option")).contains(&CALLER.to_string()),
            "{source}"
        );
    }
    let (_root, db) = project("use box_core::shape::*;\nfn f(x: Option) {}\n");
    assert_eq!(
        targets(&db, "Option", ReferenceKind::TypeHint),
        [Some(format!("sym:{SHAPE}#Option"))]
    );
}

#[test]
fn rust_derive_path_trivia_preserves_method_targets_and_impact() {
    let source = "use box_core::shape;\n#[derive(shape /* qualified */ :: Tint)] struct DyedLocal;\nfn f(x: &DyedLocal) { x.tint(); }";
    let (_root, db) = project(source);
    assert_eq!(
        targets(&db, "tint", ReferenceKind::Call),
        [Some(format!("sym:{SHAPE}#Tint::tint"))]
    );
    assert!(dependents(&db, &format!("sym:{SHAPE}#Tint::tint")).contains(&CALLER.to_string()));
}

#[test]
fn rust_method_calls_bind_to_the_declared_type_of_the_receiver() {
    for (source, name, expected) in [
        (
            "use box_core::shape::Twin;\nfn f(x: &Twin) { x.plan(); }\n",
            "plan",
            "Twin::plan",
        ),
        (
            "use box_core::shape::held;\nfn f() { let x = held()?; x.run(); }\n",
            "run",
            "Box2::run",
        ),
        (
            "use box_core::shape::Box2;\nuse std::sync::Arc;\nfn f() { let x = Arc::new(Box2::new()); x.run(); }\n",
            "run",
            "Box2::run",
        ),
        (
            "use box_core::shape::Box2;\nuse std::sync::Arc;\nfn f() { let x = Arc::new(Box2); let y = Arc::clone(&x); y.run(); }\n",
            "run",
            "Box2::run",
        ),
        (
            "use box_core::shape::Box2;\nfn f() { let x = std::rc::Rc::new(std::cell::RefCell::new(Box2)); x.borrow_mut().run(); }\n",
            "run",
            "Box2::run",
        ),
        (
            "use box_core::shape::Box2;\nuse std::sync::Mutex;\nfn f() { let x = Mutex::new(Box2); x.lock().unwrap().run(); }\n",
            "run",
            "Box2::run",
        ),
        (
            "use box_core::shape::Box2;\nuse std::collections::HashMap;\nfn f(x: HashMap<u8, Box2>) { x.get(&1).unwrap().run(); }\n",
            "run",
            "Box2::run",
        ),
        (
            "use box_core::shape::Box2;\nfn f() { let x = Some(Box2); if let Some(y) = x { y.run(); } }\n",
            "run",
            "Box2::run",
        ),
        (
            "use box_core::shape::Guard;\nfn f(x: &Guard) { x.run(); }\n",
            "run",
            "Box2::run",
        ),
        (
            "use box_core::shape::Dyed;\nfn f(x: &Dyed) { x.tint(); }\n",
            "tint",
            "Tint::tint",
        ),
        (
            "use box_core::shape::Size;\nfn f(x: u8) { x.size(); }\n",
            "size",
            "Size::size",
        ),
        (
            "use box_core::shape::{Lid, Size};\nfn f(x: &Lid) { x.size(); }\n",
            "size",
            "Size::size",
        ),
        (
            "use box_core::shape::Tray;\nfn f() { let x = Tray::default(); x.put(); }\n",
            "put",
            "Tray::put",
        ),
        (
            "use box_core::shape::{self, Kind};\nfn f(x: &shape::Box2) { x.tint(); }\n",
            "tint",
            "Tint::tint",
        ),
        (
            "use box_core::shape::{self, Kind};\nfn f() { shape::Box2::new(); }\n",
            "new",
            "Box2::new",
        ),
        (
            "use box_core::shape::Alias;\nfn f() { Alias::new(); }\n",
            "new",
            "Box2::new",
        ),
        (
            "use box_core::shape::Box2;\nfn f(x: &Box2) { x.run(); }\n",
            "run",
            "Box2::run",
        ),
        (
            "use box_core::Lid;\nfn f(x: &Lid) { x.run(); }\n",
            "run",
            "Lid::run",
        ),
        (
            "use box_core::shape::Box2;\nfn f(x: Box<Box2>) { x.run(); }\n",
            "run",
            "Box2::run",
        ),
        (
            "use box_core::shape::Box2;\nfn f() { let x = Box2; x.run(); }\n",
            "run",
            "Box2::run",
        ),
        (
            "use box_core::shape::Box2;\nfn f() { let x = Box2::new(); x.run(); }\n",
            "run",
            "Box2::run",
        ),
        (
            "use box_core::shape::Box2;\nfn f() { let x = Box2::try_new()?; x.run(); }\n",
            "run",
            "Box2::run",
        ),
        (
            "use box_core::shape::Box2;\nfn f() { Box2::try_new().unwrap().lid().run(); }\n",
            "run",
            "Lid::run",
        ),
        (
            "use box_core::shape::Box2;\nfn f(x: Box2) { x.clone().run(); }\n",
            "run",
            "Box2::run",
        ),
        (
            "use box_core::shape::Box2;\nstruct S { b: Box2 }\nimpl S { fn f(&self) { self.b.run(); } }\n",
            "run",
            "Box2::run",
        ),
        (
            "fn f() { let x = box_core::make(); x.run(); }\n",
            "run",
            "Box2::run",
        ),
        (
            "use box_core::shape::Alias;\nfn f(x: Alias) { x.run(); }\n",
            "run",
            "Box2::run",
        ),
        (
            "use box_core::shape::Box2;\nfn f(x: Box2) { x.open(); }\n",
            "open",
            "Box2::open",
        ),
        (
            "use box_core::shape::Box2;\nfn f(x: Box2) { x.twice(); }\n",
            "twice",
            "Open::twice",
        ),
        (
            "use box_core::shape::Open;\nfn f<T: Open>(x: T) { x.open(); }\n",
            "open",
            "Open::open",
        ),
        (
            "use box_core::shape::Open;\nfn f<T>(x: T) where T: Copy + Open { x.open(); }\n",
            "open",
            "Open::open",
        ),
        (
            "use box_core::shape::Shut;\nfn f(x: &dyn Shut) { x.open(); }\n",
            "open",
            "Open::open",
        ),
        (
            "use box_core::shape::Box2;\nfn f(x: Box2) { assert!(x.run()); }\n",
            "run",
            "Box2::run",
        ),
    ] {
        let (_root, db) = project(source);
        assert_eq!(
            targets(&db, name, ReferenceKind::Call),
            [Some(format!("sym:{SHAPE}#{expected}"))],
            "{source}"
        );
        assert!(
            dependents(&db, &format!("sym:{SHAPE}#{expected}")).contains(&CALLER.to_string()),
            "{source}"
        );
    }
}

#[test]
fn rust_method_calls_on_other_types_stay_unbound() {
    for (source, name) in [
        (
            "use box_core::shape::Tint;\nfn f(x: &str) { x.tint(); }\n",
            "tint",
        ),
        (
            "use box_core::shape::Lid;\nfn f(x: &Lid) { x.shown(); }\n",
            "shown",
        ),
        (
            "use box_core::shape::Lid;\nfn f(x: &Lid) { x.tint(); }\n",
            "tint",
        ),
        ("fn f(x: Option<u8>) { x.is_none(); }\n", "is_none"),
        (
            "use std::fmt::Formatter;\nfn f(x: Formatter) { x.is_none(); }\n",
            "is_none",
        ),
        (
            "use box_core::shape::Box2;\nfn f(x: Box2) { x.is_none(); }\n",
            "is_none",
        ),
        (
            "use box_core::shape::Kind;\nfn f(x: Kind) { x.is_none(); }\n",
            "is_none",
        ),
        ("fn f<T: Copy>(x: T) { x.is_none(); }\n", "is_none"),
        (
            "use box_core::shape::Box2;\nfn f() { Box2::try_new().is_none(); }\n",
            "is_none",
        ),
    ] {
        let (_root, db) = project(source);
        assert_eq!(targets(&db, name, ReferenceKind::Call), [None], "{source}");
        assert!(
            !dependents(&db, &format!("sym:{SHAPE}#Option::is_none")).contains(&CALLER.to_string()),
            "{source}"
        );
    }
}

#[test]
fn rust_qualified_calls_bind_through_a_glob_re_export() {
    let (_root, db) = project("use boxes::inner;\nfn f() { inner::parse(1); }\n");
    assert!(dependents(&db, "sym:crates/core/src/wire.rs#parse").contains(&CALLER.to_string()));
}

#[test]
fn rust_import_aliases_that_name_each_other_end_unbound() {
    let (_root, db) = project(
        "use self::a as b;\nuse self::b as a;\nuse crate::caller::a as c;\n\
         fn f(x: a) { x.run(); g(b); a::make(); }\nfn g(x: c) {}\n",
    );
    assert!(dependents(&db, &format!("sym:{SHAPE}#Box2::run")).is_empty());
    for (name, kind) in [
        ("a", ReferenceKind::TypeHint),
        ("make", ReferenceKind::Call),
    ] {
        assert!(targets(&db, name, kind).iter().all(Option::is_none));
    }
}

#[test]
fn rust_definitions_in_the_callers_file_win_over_the_same_name_elsewhere() {
    let (_root, db) = project(
        "#[cfg(unix)]\nuse box_core::shape::Lid;\n#[cfg(windows)]\npub struct Lid;\n\
         #[cfg(windows)]\nimpl Lid { pub fn run(&self) {} }\n\
         #[cfg(any())]\nimpl Lid { pub fn run(&self) {} }\n\
         fn f(x: &Lid) { x.run(); }\n",
    );
    assert!(!dependents(&db, &format!("sym:{SHAPE}#Lid::run")).contains(&CALLER.to_string()));
    let (_root, db) = project(
        "#[cfg(unix)]\nuse box_core::shape::Lid as It;\n#[cfg(windows)]\nuse crate::local::Here as It;\n\
         fn f(x: &It) { x.run(); }\n",
    );
    assert_eq!(targets(&db, "run", ReferenceKind::Call), [None]);
}

#[test]
fn rust_files_with_repeated_globs_impls_and_twins_index() {
    let (_root, db) = project(
        "use box_core::shape::*;\nuse box_core::*;\nuse box_core::shape::*;\n\
         #[cfg(unix)]\ntype A = Box2;\n#[cfg(windows)]\ntype A = Lid;\n\
         impl Open for u8 { fn open(&self) {} } impl Shut for u8 {} impl Open for u8 { fn open(&self) {} }\n\
         fn f(x: &Box2) { assert!(x.run()); x.run(); }\n",
    );
    assert_eq!(targets(&db, "run", ReferenceKind::Call).len(), 2);
}

#[test]
fn rust_long_re_export_chains_and_type_cycles_end() {
    let root = tempfile::tempdir().unwrap();
    let write = |path: String, source: String| {
        let path = root.path().join(path);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, source).unwrap();
    };
    write(
        "Cargo.toml".into(),
        "[package]\nname = \"app\"\nversion = \"0.0.0\"\nedition = \"2021\"\n".into(),
    );
    let mut lib =
        String::from("mod caller;\npub struct A { pub b: B }\npub struct B { pub a: A }\n");
    for index in 0..300 {
        lib.push_str(&format!("mod m{index};\n"));
        write(
            format!("src/m{index}.rs"),
            format!(
                "pub use crate::m{}::S;\npub use crate::m{}::*;\n",
                index + 1,
                (index * 7) % 300
            ),
        );
    }
    write("src/lib.rs".into(), lib);
    let fields = ["b", "a"].repeat(20).join(".");
    write(
        "src/caller.rs".into(),
        format!("use crate::{{A, m0::S}};\nfn f(x: S, y: A) {{ x.go(); y.{fields}.go(); }}\n"),
    );
    std::fs::create_dir(root.path().join(".codesage")).unwrap();
    let db = Database::open(&root.path().join(".codesage/index.db")).unwrap();
    assert_eq!(
        full_index(root.path(), &db, &[], false)
            .unwrap()
            .files_failed,
        0
    );
    let started = std::time::Instant::now();
    let rows = find_references(
        &db,
        &FindReferencesRequest {
            symbol_name: "S".into(),
            kind: None,
        },
    )
    .unwrap();
    assert!(!rows.results.is_empty());
    assert!(started.elapsed() < std::time::Duration::from_secs(20));
}

#[test]
fn rust_receivers_of_unknown_type_still_bind_by_name() {
    for source in [
        "fn f() { let x = std::iter::empty().map(|x| x).nth(1); x.unwrap().put(); }\n",
        "use serde::Seed;\nfn f(x: Seed) { x.load().put(); }\n",
        "use box_core::shape::Rack;\nfn f(x: &Rack) { x.tray.lock().unwrap().put(); }\n",
        "use box_core::shape::Rack;\nfn f(x: &Rack) { x.missing.put(); }\n",
        "use std::sync::Arc;\nfn f() { let x = Arc::new(g()); x.put(); }\nfn g() -> (u8, u8) { (1, 2) }\n",
        "use crate::local::Written;\nfn f(x: Written) { x.put(); }\n",
    ] {
        let (_root, db) = project(&format!("use box_core::shape::Tray;\n{source}"));
        assert_eq!(
            targets(&db, "put", ReferenceKind::Call),
            [Some(format!("sym:{SHAPE}#Tray::put"))],
            "{source}"
        );
    }
    for source in [
        "use box_core::shape::Lid;\nfn f(x: &Lid) { x.put(); }\n",
        "fn f(x: Vec<u8>) { x.put(); }\n",
        "use std::path::Path;\nfn f(x: &Path) { x.put(); }\n",
    ] {
        let (_root, db) = project(&format!("use box_core::shape::Tray;\n{source}"));
        assert_eq!(targets(&db, "put", ReferenceKind::Call), [None], "{source}");
    }
}

#[test]
fn a_re_export_from_outside_the_project_is_no_project_type() {
    let root = tempfile::tempdir().unwrap();
    for (path, source) in [
        ("Cargo.toml", "[workspace]\nmembers = [\"app\", \"core\"]\n"),
        (
            "app/Cargo.toml",
            "[package]\nname = \"app\"\nversion = \"0.0.0\"\nedition = \"2021\"\n[dependencies]\nanyhow = \"1\"\ncore-types = { path = \"../core\" }\n",
        ),
        (
            "app/src/lib.rs",
            "mod caller;\nmod inner;\npub use anyhow::Report;\npub use inner::Error;\n",
        ),
        ("app/src/inner.rs", "pub use anyhow::Error;\n"),
        (
            "app/src/caller.rs",
            "use crate::{Error, Report};\nfn f(x: Report, y: Error) { x.show(); y.show(); }\n",
        ),
        (
            "core/Cargo.toml",
            "[package]\nname = \"core-types\"\nversion = \"0.0.0\"\nedition = \"2021\"\n",
        ),
        ("core/src/lib.rs", "pub mod kinds;\n"),
        (
            "core/src/kinds.rs",
            "pub struct Report;\nimpl Report { pub fn show(&self) {} }\npub struct Error;\n",
        ),
    ] {
        let path = root.path().join(path);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, source).unwrap();
    }
    std::fs::create_dir(root.path().join(".codesage")).unwrap();
    let db = Database::open(&root.path().join(".codesage/index.db")).unwrap();
    full_index(root.path(), &db, &[], false).unwrap();
    for name in ["Report", "Error"] {
        assert!(dependents(&db, &format!("sym:core/src/kinds.rs#{name}")).is_empty());
    }
    assert!(dependents(&db, "sym:core/src/kinds.rs#Report::show").is_empty());
}
