fn main() {
    println!("cargo:rerun-if-changed=sqlite-vec.c");
    println!("cargo:rerun-if-changed=sqlite-vec.h");
    println!("cargo:rerun-if-changed=sqlite_vec_distance.c");
    cc::Build::new()
        .file("sqlite_vec_distance.c")
        .define("SQLITE_CORE", None)
        .define("SQLITE_VEC_ENABLE_DISKANN", "0")
        .define("SQLITE_VEC_ENABLE_RESCORE", "0")
        .define("SQLITE_VEC_EXPERIMENTAL_IVF_ENABLE", "0")
        .warnings(false)
        .compile("sqlite_vec0");

    if std::env::var_os("CARGO_CFG_UNIX").is_some() {
        println!("cargo:rerun-if-changed=sqlite_identity.c");
        let mut build = cc::Build::new();
        build.file("sqlite_identity.c").std("c11");
        if let Ok(inc) = std::env::var("DEP_SQLITE3_INCLUDE") {
            build.include(inc);
        }
        build.compile("sqlite_identity");
    }
}
