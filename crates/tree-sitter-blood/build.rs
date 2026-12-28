fn main() {
    let dir = std::path::Path::new("vendor");
    let mut build = cc::Build::new();
    build.std("c11").include(dir).warnings(false);
    #[cfg(target_env = "msvc")]
    build.flag("-utf-8");
    for file in ["parser.c", "scanner.c"] {
        build.file(dir.join(file));
    }
    build.compile("tree-sitter-blood");
    println!("cargo:rerun-if-changed=vendor");
}
