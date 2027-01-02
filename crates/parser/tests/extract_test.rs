use codesage_parser::extract::extract_symbols;
use codesage_parser::parse::parse_file;
use codesage_protocol::{Language, SymbolKind};

fn symbols_for(fixture: &str, language: Language) -> Vec<codesage_protocol::Symbol> {
    let path = format!("{}/tests/fixtures/{fixture}", env!("CARGO_MANIFEST_DIR"));
    let source = std::fs::read(&path).unwrap();
    let tree = parse_file(&source, language).unwrap();
    extract_symbols(&tree, &source, language, fixture).unwrap()
}

fn has_symbol(symbols: &[codesage_protocol::Symbol], name: &str, kind: SymbolKind) -> bool {
    symbols.iter().any(|s| s.name == name && s.kind == kind)
}

#[test]
fn php_extracts_all_symbol_types() {
    let syms = symbols_for("sample.php", Language::Php);

    assert!(has_symbol(&syms, "helper", SymbolKind::Function));
    assert!(has_symbol(&syms, "UserController", SymbolKind::Class));
    assert!(has_symbol(&syms, "index", SymbolKind::Method));
    assert!(has_symbol(&syms, "show", SymbolKind::Method));
    assert!(has_symbol(&syms, "Loggable", SymbolKind::Interface));
    assert!(has_symbol(&syms, "Cacheable", SymbolKind::Trait));
    assert!(has_symbol(&syms, "cacheKey", SymbolKind::Method));
    assert!(has_symbol(&syms, "Status", SymbolKind::Enum));
    assert!(has_symbol(&syms, "MAX_USERS", SymbolKind::Constant));
}

#[test]
fn php_constant_values_are_not_definitions() {
    let source = b"<?php
const TOP = PHP_INT_MAX;
class Limits {
    const FIRST = OTHER, SECOND = 2;
    public const int TYPED = UNKNOWN;
}
";
    let tree = parse_file(source, Language::Php).unwrap();
    let syms = extract_symbols(&tree, source, Language::Php, "limits.php").unwrap();
    let names: Vec<_> = syms.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(names, ["TOP", "Limits", "FIRST", "SECOND", "TYPED"]);
}

#[test]
fn php_multi_namespace_blocks_use_enclosing_namespace() {
    let source = br#"<?php
namespace A;
class First {}

namespace B;
class Second {}
"#;
    let tree = parse_file(source, Language::Php).unwrap();
    let syms = extract_symbols(&tree, source, Language::Php, "multi.php").unwrap();
    let second = syms.iter().find(|s| s.name == "Second").unwrap();
    assert_eq!(second.qualified_name, "B\\Second");
    let first = syms.iter().find(|s| s.name == "First").unwrap();
    assert_eq!(first.qualified_name, "A\\First");
}

#[test]
fn php_qualified_names() {
    let syms = symbols_for("sample.php", Language::Php);

    let index_method = syms.iter().find(|s| s.name == "index").unwrap();
    assert_eq!(
        index_method.qualified_name,
        "App\\Http\\Controllers\\UserController\\index"
    );

    let helper = syms.iter().find(|s| s.name == "helper").unwrap();
    assert_eq!(helper.qualified_name, "App\\Http\\Controllers\\helper");

    let class = syms.iter().find(|s| s.name == "UserController").unwrap();
    assert_eq!(
        class.qualified_name,
        "App\\Http\\Controllers\\UserController"
    );
}

#[test]
fn php_line_numbers_are_positive() {
    let syms = symbols_for("sample.php", Language::Php);
    for s in &syms {
        assert!(s.line_start > 0, "symbol {} has line_start 0", s.name);
        assert!(
            s.line_end >= s.line_start,
            "symbol {} has bad line range",
            s.name
        );
    }
}

#[test]
fn python_extracts_functions_and_classes() {
    let syms = symbols_for("sample.py", Language::Python);

    assert!(has_symbol(&syms, "helper", SymbolKind::Function));
    assert!(has_symbol(&syms, "standalone", SymbolKind::Function));
    assert!(has_symbol(&syms, "UserService", SymbolKind::Class));
    assert!(has_symbol(&syms, "__init__", SymbolKind::Method));
    assert!(has_symbol(&syms, "get_user", SymbolKind::Method));
    assert!(has_symbol(&syms, "delete_user", SymbolKind::Method));
}

#[test]
fn python_qualified_names() {
    let syms = symbols_for("sample.py", Language::Python);

    let get_user = syms.iter().find(|s| s.name == "get_user").unwrap();
    assert_eq!(get_user.qualified_name, "UserService.get_user");

    let helper = syms.iter().find(|s| s.name == "helper").unwrap();
    assert_eq!(helper.qualified_name, "helper");
}

#[test]
fn c_extracts_all_symbol_types() {
    let syms = symbols_for("sample.c", Language::C);

    assert!(has_symbol(&syms, "add", SymbolKind::Function));
    assert!(has_symbol(&syms, "config", SymbolKind::Struct));
    assert!(has_symbol(&syms, "log_level", SymbolKind::Enum));
    assert!(has_symbol(&syms, "MAX_BUFFER", SymbolKind::Macro));
    assert!(has_symbol(&syms, "VERSION", SymbolKind::Macro));
    assert!(has_symbol(&syms, "ulong", SymbolKind::Constant)); // typedef
    assert!(has_symbol(&syms, "parse_url", SymbolKind::Function)); // macro-wrapped
}

#[test]
fn c_and_cpp_extract_function_like_macros() {
    let source = b"\
/* NOTE: evaluates twice */
#define MAXOF(a, b) ((a) > (b) ? (a) : (b))
#define SWAP(a, b) \\
    do { int t = (a); (a) = (b); (b) = t; } while (0)
#define EMPTY()
#define OBJECT (1)
#define LOGF(fmt, ...) printf(fmt, __VA_ARGS__) // TODO: drop
#ifdef WIDE
#define ARM(x) (x)
#else
#define ARM(x) ((long)(x))
#endif
#if 0
#define DEAD(x) (x)
#endif
int run(int v) {
#define LOCAL(x) ((x) + 1)
    return LOCAL(v);
}
";
    for (language, path) in [(Language::C, "m.h"), (Language::Cpp, "m.hpp")] {
        let tree = parse_file(source, language).unwrap();
        let syms = extract_symbols(&tree, source, language, path).unwrap();
        let found: Vec<_> = syms
            .iter()
            .map(|s| (s.name.as_str(), s.kind, s.line_start))
            .collect();
        assert_eq!(
            found,
            [
                ("MAXOF", SymbolKind::Macro, 2),
                ("SWAP", SymbolKind::Macro, 3),
                ("EMPTY", SymbolKind::Macro, 5),
                ("OBJECT", SymbolKind::Macro, 6),
                ("LOGF", SymbolKind::Macro, 7),
                ("ARM", SymbolKind::Macro, 9),
                ("ARM", SymbolKind::Macro, 11),
                ("run", SymbolKind::Function, 16),
                ("LOCAL", SymbolKind::Macro, 17),
            ],
            "{language:?}"
        );
        let notes: Vec<_> = syms
            .iter()
            .flat_map(|s| {
                s.rationale
                    .iter()
                    .map(|r| (s.name.as_str(), r.text.as_str()))
            })
            .collect();
        assert_eq!(
            notes,
            [("MAXOF", "evaluates twice"), ("LOGF", "drop")],
            "{language:?}"
        );
    }
}

#[test]
fn c_pointer_return_function() {
    let syms = symbols_for("sample.c", Language::C);
    assert!(has_symbol(&syms, "get_name", SymbolKind::Function));
}

#[test]
fn c_qualified_names_are_plain() {
    let syms = symbols_for("sample.c", Language::C);
    let add = syms.iter().find(|s| s.name == "add").unwrap();
    assert_eq!(add.qualified_name, "add");
}

#[test]
fn cpp_extracts_all_symbol_types() {
    let syms = symbols_for("sample.cpp", Language::Cpp);

    assert!(has_symbol(&syms, "free_function", SymbolKind::Function));
    assert!(has_symbol(&syms, "Connection", SymbolKind::Class));
    assert!(has_symbol(&syms, "Endpoint", SymbolKind::Struct));
    assert!(has_symbol(&syms, "Tag", SymbolKind::Struct)); // union -> Struct
    assert!(has_symbol(&syms, "State", SymbolKind::Enum));
    assert!(has_symbol(&syms, "ulong", SymbolKind::Constant)); // typedef
    assert!(has_symbol(&syms, "Bytes", SymbolKind::Constant)); // using-alias
    assert!(has_symbol(&syms, "Hashable", SymbolKind::Constant)); // concept
    assert!(has_symbol(&syms, "CPP_MAX", SymbolKind::Macro));
    assert!(has_symbol(&syms, "Buffer", SymbolKind::Class)); // template-wrapped class
}

#[test]
fn cpp_methods_inside_class() {
    let syms = symbols_for("sample.cpp", Language::Cpp);

    assert!(has_symbol(&syms, "send", SymbolKind::Method));
    assert!(has_symbol(&syms, "push", SymbolKind::Method));
    assert!(has_symbol(&syms, "open", SymbolKind::Method));
    assert!(has_symbol(&syms, "close", SymbolKind::Method));
    assert!(has_symbol(&syms, "pop", SymbolKind::Method));
}

#[test]
fn cpp_constructor_destructor_operator() {
    let syms = symbols_for("sample.cpp", Language::Cpp);

    let ctors: Vec<_> = syms.iter().filter(|s| s.name == "Connection").collect();
    assert!(ctors.iter().any(|s| s.kind == SymbolKind::Method));
    assert!(has_symbol(&syms, "~Connection", SymbolKind::Method));
    let op = syms
        .iter()
        .find(|s| s.name == "operator=")
        .expect("operator= should be captured");
    assert_eq!(op.kind, SymbolKind::Method);
}

#[test]
fn cpp_qualified_names_with_namespace() {
    let syms = symbols_for("sample.cpp", Language::Cpp);

    let ff = syms
        .iter()
        .find(|s| s.name == "free_function")
        .expect("free_function symbol");
    assert_eq!(ff.qualified_name, "app::net::free_function");

    let send = syms.iter().find(|s| s.name == "send").expect("send symbol");
    assert_eq!(send.qualified_name, "app::net::Connection::send");

    let conn_class = syms
        .iter()
        .find(|s| s.name == "Connection" && s.kind == SymbolKind::Class)
        .expect("Connection class");
    assert_eq!(conn_class.qualified_name, "app::net::Connection");

    let open = syms.iter().find(|s| s.name == "open").expect("open method");
    assert_eq!(open.qualified_name, "app::net::Connection::open");
}

#[test]
fn cpp_line_numbers_are_positive() {
    let syms = symbols_for("sample.cpp", Language::Cpp);
    for s in &syms {
        assert!(s.line_start > 0, "symbol {} has line_start 0", s.name);
        assert!(
            s.line_end >= s.line_start,
            "symbol {} has bad line range",
            s.name
        );
    }
}

#[test]
fn rust_extracts_all_symbol_types() {
    let syms = symbols_for("sample.rs", Language::Rust);

    assert!(has_symbol(&syms, "process", SymbolKind::Function));
    assert!(has_symbol(&syms, "helper", SymbolKind::Function));
    assert!(has_symbol(&syms, "Config", SymbolKind::Struct));
    assert!(has_symbol(&syms, "LogLevel", SymbolKind::Enum));
    assert!(has_symbol(&syms, "Serializable", SymbolKind::Trait));
    assert!(has_symbol(&syms, "MAX_SIZE", SymbolKind::Constant));
    assert!(has_symbol(&syms, "GLOBAL_NAME", SymbolKind::Constant));
    assert!(has_symbol(&syms, "Result", SymbolKind::Constant)); // type alias
    assert!(has_symbol(&syms, "utils", SymbolKind::Module));
    assert!(has_symbol(&syms, "log_msg", SymbolKind::Macro));
}

#[test]
fn rust_methods_inside_impl() {
    let syms = symbols_for("sample.rs", Language::Rust);

    assert!(has_symbol(&syms, "new", SymbolKind::Method));
    assert!(has_symbol(&syms, "with_debug", SymbolKind::Method));
    assert!(has_symbol(&syms, "serialize", SymbolKind::Method));
}

#[test]
fn rust_qualified_names() {
    let syms = symbols_for("sample.rs", Language::Rust);

    let new_method = syms.iter().find(|s| s.name == "new").unwrap();
    assert_eq!(new_method.qualified_name, "Config::new");

    let impl_serialize = syms
        .iter()
        .find(|s| s.name == "serialize" && s.qualified_name == "Config::serialize")
        .expect("impl serialize resolves to Config::serialize");
    assert_eq!(impl_serialize.kind, SymbolKind::Method);
    let trait_serialize = syms
        .iter()
        .find(|s| s.name == "serialize" && s.qualified_name == "Serializable::serialize")
        .expect("trait signature serialize resolves to Serializable::serialize");
    assert_eq!(trait_serialize.kind, SymbolKind::Method);

    let process = syms.iter().find(|s| s.name == "process").unwrap();
    assert_eq!(process.qualified_name, "process");
}

#[test]
fn typescript_extracts_all_symbol_types() {
    let syms = symbols_for("sample.ts", Language::TypeScript);

    assert!(has_symbol(&syms, "createLogger", SymbolKind::Function));
    assert!(has_symbol(&syms, "UserService", SymbolKind::Class));
    assert!(has_symbol(&syms, "constructor", SymbolKind::Method));
    assert!(has_symbol(&syms, "findAll", SymbolKind::Method));
    assert!(has_symbol(&syms, "findById", SymbolKind::Method));
    assert!(has_symbol(&syms, "delete", SymbolKind::Method));
    assert!(has_symbol(&syms, "Identifiable", SymbolKind::Interface));
    assert!(has_symbol(&syms, "UserRole", SymbolKind::Constant)); // type alias
    assert!(has_symbol(&syms, "Status", SymbolKind::Enum));
    assert!(has_symbol(&syms, "DEFAULT_TIMEOUT", SymbolKind::Constant)); // exported const
}

#[test]
fn typescript_qualified_names() {
    let syms = symbols_for("sample.ts", Language::TypeScript);

    let find_all = syms.iter().find(|s| s.name == "findAll").unwrap();
    assert_eq!(find_all.qualified_name, "UserService.findAll");

    let create_logger = syms.iter().find(|s| s.name == "createLogger").unwrap();
    assert_eq!(create_logger.qualified_name, "createLogger");
}

#[test]
fn javascript_extracts_all_symbol_types() {
    let syms = symbols_for("sample.js", Language::JavaScript);

    assert!(has_symbol(&syms, "createApp", SymbolKind::Function));
    assert!(has_symbol(&syms, "middleware", SymbolKind::Function));
    assert!(has_symbol(&syms, "Router", SymbolKind::Class));
    assert!(has_symbol(&syms, "constructor", SymbolKind::Method));
    assert!(has_symbol(&syms, "get", SymbolKind::Method));
    assert!(has_symbol(&syms, "post", SymbolKind::Method));
    assert!(has_symbol(&syms, "express", SymbolKind::Constant)); // top-level const
    assert!(has_symbol(&syms, "DEFAULT_PORT", SymbolKind::Constant)); // top-level const
}

#[test]
fn javascript_qualified_names() {
    let syms = symbols_for("sample.js", Language::JavaScript);

    let get_method = syms.iter().find(|s| s.name == "get").unwrap();
    assert_eq!(get_method.qualified_name, "Router.get");

    let create_app = syms.iter().find(|s| s.name == "createApp").unwrap();
    assert_eq!(create_app.qualified_name, "createApp");
}

#[test]
fn javascript_does_not_capture_local_consts() {
    let syms = symbols_for("sample.js", Language::JavaScript);

    let apps: Vec<_> = syms.iter().filter(|s| s.name == "app").collect();
    assert!(apps.is_empty(), "local const 'app' should not be extracted");
}

#[test]
fn go_extracts_all_symbol_types() {
    let syms = symbols_for("sample.go", Language::Go);

    assert!(has_symbol(&syms, "NewConfig", SymbolKind::Function));
    assert!(has_symbol(&syms, "process", SymbolKind::Function));
    assert!(has_symbol(&syms, "Config", SymbolKind::Struct));
    assert!(has_symbol(&syms, "Server", SymbolKind::Struct));
    assert!(has_symbol(&syms, "Handler", SymbolKind::Interface));
    assert!(has_symbol(&syms, "Duration", SymbolKind::Constant)); // type alias
    assert!(has_symbol(&syms, "MaxRetries", SymbolKind::Constant));
    assert!(has_symbol(&syms, "DefaultPort", SymbolKind::Constant));
    assert!(has_symbol(&syms, "DefaultHost", SymbolKind::Constant));
}

#[test]
fn go_extracts_methods() {
    let syms = symbols_for("sample.go", Language::Go);

    assert!(has_symbol(&syms, "String", SymbolKind::Method));
    assert!(has_symbol(&syms, "WithDebug", SymbolKind::Method));
    assert!(has_symbol(&syms, "Start", SymbolKind::Method));
}

#[test]
fn go_qualified_names_pointer_receiver() {
    let syms = symbols_for("sample.go", Language::Go);

    let string_method = syms.iter().find(|s| s.name == "String").unwrap();
    assert_eq!(string_method.qualified_name, "Config.String");

    let with_debug = syms.iter().find(|s| s.name == "WithDebug").unwrap();
    assert_eq!(with_debug.qualified_name, "Config.WithDebug");
}

#[test]
fn go_qualified_names_value_receiver() {
    let syms = symbols_for("sample.go", Language::Go);

    let start = syms.iter().find(|s| s.name == "Start").unwrap();
    assert_eq!(start.qualified_name, "Server.Start");
}

#[test]
fn go_qualified_names_functions_are_plain() {
    let syms = symbols_for("sample.go", Language::Go);

    let new_config = syms.iter().find(|s| s.name == "NewConfig").unwrap();
    assert_eq!(new_config.qualified_name, "NewConfig");

    let process_fn = syms.iter().find(|s| s.name == "process").unwrap();
    assert_eq!(process_fn.qualified_name, "process");
}

#[test]
fn go_line_numbers_are_positive() {
    let syms = symbols_for("sample.go", Language::Go);
    for s in &syms {
        assert!(s.line_start > 0, "symbol {} has line_start 0", s.name);
        assert!(
            s.line_end >= s.line_start,
            "symbol {} has bad line range",
            s.name
        );
    }
}

fn symbols_from_source(source: &str, language: Language) -> Vec<codesage_protocol::Symbol> {
    let bytes = source.as_bytes();
    let tree = parse_file(bytes, language).unwrap();
    extract_symbols(&tree, bytes, language, "inline").unwrap()
}

#[test]
fn nested_function_in_python_method_is_not_a_method() {
    let src = "class A:\n    def m(self):\n        def helper():\n            return 1\n        return helper()\n";
    let syms = symbols_from_source(src, Language::Python);
    let helper = syms
        .iter()
        .find(|s| s.name == "helper")
        .expect("helper extracted");
    assert_eq!(
        helper.kind,
        SymbolKind::Function,
        "nested def must stay Function"
    );
    assert_eq!(
        helper.qualified_name, "helper",
        "nested def must not get a class prefix"
    );
    let m = syms
        .iter()
        .find(|s| s.name == "m")
        .expect("method m extracted");
    assert_eq!(m.kind, SymbolKind::Method);
    assert_eq!(m.qualified_name, "A.m");
}

#[test]
fn rust_trait_method_signature_is_captured() {
    let src = "trait Store {\n    fn get(&self, k: &str) -> u8;\n}\n";
    let syms = symbols_from_source(src, Language::Rust);
    let get = syms
        .iter()
        .find(|s| s.name == "get")
        .expect("trait signature get extracted");
    assert_eq!(get.kind, SymbolKind::Method);
    assert_eq!(get.qualified_name, "Store::get");
}

#[test]
fn rust_default_trait_method_is_a_method() {
    let src = "trait Store {\n    fn touch(&self) { let _ = self; }\n}\n";
    let syms = symbols_from_source(src, Language::Rust);
    let touch = syms.iter().find(|s| s.name == "touch").unwrap();
    assert_eq!(touch.kind, SymbolKind::Method);
    assert_eq!(touch.qualified_name, "Store::touch");
}

#[test]
fn typescript_abstract_class_and_methods() {
    let src = "abstract class Repo {\n  abstract find(id: number): string;\n  save(): void {}\n}\nexport default abstract class Base {}\n";
    let syms = symbols_from_source(src, Language::TypeScript);
    assert!(has_symbol(&syms, "Repo", SymbolKind::Class));
    assert!(has_symbol(&syms, "Base", SymbolKind::Class));
    let find = syms.iter().find(|s| s.name == "find").unwrap();
    assert_eq!(find.kind, SymbolKind::Method);
    assert_eq!(find.qualified_name, "Repo.find");
    let save = syms.iter().find(|s| s.name == "save").unwrap();
    assert_eq!(save.qualified_name, "Repo.save");
}

#[test]
fn go_package_level_var_is_captured_but_not_locals() {
    let src =
        "package main\nvar Registry = 1\nvar A, B int\nfunc f() { var local = 2; _ = local }\n";
    let syms = symbols_from_source(src, Language::Go);
    assert!(has_symbol(&syms, "Registry", SymbolKind::Constant));
    assert!(has_symbol(&syms, "A", SymbolKind::Constant));
    assert!(has_symbol(&syms, "B", SymbolKind::Constant));
    assert!(
        !syms.iter().any(|s| s.name == "local"),
        "function-local var must not be captured as a package symbol"
    );
}

#[test]
fn generator_functions_are_captured() {
    let js = symbols_from_source("function* gen() { yield 1; }\n", Language::JavaScript);
    assert!(has_symbol(&js, "gen", SymbolKind::Function));
    let ts = symbols_from_source("function* gen() { yield 1; }\n", Language::TypeScript);
    assert!(has_symbol(&ts, "gen", SymbolKind::Function));
}

#[test]
fn top_level_var_is_captured_js_and_ts() {
    let js = symbols_from_source("var legacy = 1;\n", Language::JavaScript);
    assert!(has_symbol(&js, "legacy", SymbolKind::Constant));
    let ts = symbols_from_source("var legacy = 1;\n", Language::TypeScript);
    assert!(has_symbol(&ts, "legacy", SymbolKind::Constant));
}

#[test]
fn c_double_pointer_return_function_is_captured() {
    // `char **f()` nests two pointer_declarator levels.
    let syms = symbols_from_source("char **get_names(void) { return 0; }\n", Language::C);
    assert!(has_symbol(&syms, "get_names", SymbolKind::Function));
}

#[test]
fn nested_function_in_rust_method_is_not_a_method() {
    let src = "struct Foo;\nimpl Foo {\n    fn method(&self) {\n        fn local() {}\n        local();\n    }\n}\n";
    let syms = symbols_from_source(src, Language::Rust);
    let local = syms
        .iter()
        .find(|s| s.name == "local")
        .expect("local extracted");
    assert_eq!(
        local.kind,
        SymbolKind::Function,
        "nested fn must stay Function"
    );
    assert_eq!(
        local.qualified_name, "local",
        "nested fn must not get an impl prefix"
    );
    let method = syms
        .iter()
        .find(|s| s.name == "method")
        .expect("method extracted");
    assert_eq!(method.kind, SymbolKind::Method);
    assert_eq!(method.qualified_name, "Foo::method");
}
#[test]
fn cpp_forward_declarations_emit_no_symbols() {
    let src = "class Fwd;\n\
               struct Pod;\n\
               union U;\n\
               enum E : int;\n\
               enum class EC;\n\
               class Real { void bar(); };\n\
               template<class T> class Box { T v; };\n\
               enum Color { Red, Green };\n";
    let syms = symbols_from_source(src, Language::Cpp);
    for phantom in ["Fwd", "Pod", "U", "E", "EC"] {
        assert!(
            !syms.iter().any(|s| s.name == phantom),
            "forward declaration {phantom} must not emit a symbol, got {syms:?}"
        );
    }
    assert!(has_symbol(&syms, "Real", SymbolKind::Class));
    assert!(has_symbol(&syms, "Box", SymbolKind::Class));
    assert!(has_symbol(&syms, "Color", SymbolKind::Enum));
}

#[test]
fn javascript_module_exports_forms_are_captured() {
    // CJS entry points: `module.exports = ...` names the entry "exports",
    // `module.exports.X = ...` names X, matching the `exports.X` arm.
    let src = "module.exports = { start };\n\
               module.exports.stop = function () {};\n";
    let syms = symbols_from_source(src, Language::JavaScript);
    assert!(has_symbol(&syms, "exports", SymbolKind::Constant));
    assert!(has_symbol(&syms, "stop", SymbolKind::Constant));
}

// Error recovery in the C grammar. Tree-sitter keeps producing a tree around
// syntax it cannot parse; the extractor must neither drop the file nor emit
// one stored row twice.

const NTAPI_TYPEDEF_C: &[u8] = b"typedef NTSTATUS (NTAPI *nt_create_file_fn)(\n\
    \tPHANDLE, ACCESS_MASK, ULONG, ULONG, ULONG, ULONG, PVOID, ULONG);\n\
    int after(void) { return 0; }\n";

const UNKNOWN_TOPLEVEL_MACROS_C: &[u8] = b"ZEND_BEGIN_ARG_INFO_EX(arginfo_add, 0, 0, 2)\n\
    \tZEND_ARG_INFO(0, a)\n\
    ZEND_END_ARG_INFO()\n\
    \n\
    int add(int a, int b) {\n\
    \treturn a + b;\n\
    }\n\
    \n\
    PHP_FUNCTION(fastchart_add)\n\
    {\n\
    \tRETURN_LONG(add(1, 2));\n\
    }\n";

#[test]
fn parse_file_tolerant_flags_a_tree_with_error_nodes_as_degraded() {
    let parsed = codesage_parser::parse::parse_file_tolerant(NTAPI_TYPEDEF_C, Language::C).unwrap();
    assert!(parsed.degraded);
    assert!(parsed.tree.root_node().has_error());
}

#[test]
fn semicolonless_top_level_macros_parse_without_degradation() {
    let parsed =
        codesage_parser::parse::parse_file_tolerant(UNKNOWN_TOPLEVEL_MACROS_C, Language::C)
            .unwrap();
    assert!(!parsed.degraded);
    assert!(!parsed.tree.root_node().has_error());
}

#[test]
fn parse_file_tolerant_leaves_clean_source_undegraded() {
    let parsed = codesage_parser::parse::parse_file_tolerant(
        b"int add(int a, int b) { return a + b; }\n",
        Language::C,
    )
    .unwrap();
    assert!(!parsed.degraded);
}

#[test]
fn c_unknown_toplevel_macros_do_not_hide_the_functions_around_them() {
    let tree = parse_file(UNKNOWN_TOPLEVEL_MACROS_C, Language::C)
        .expect("a tree with error nodes is still a tree");
    let syms = extract_symbols(&tree, UNKNOWN_TOPLEVEL_MACROS_C, Language::C, "ext.c").unwrap();
    assert!(has_symbol(&syms, "add", SymbolKind::Function), "{syms:?}");
    assert!(
        has_symbol(&syms, "fastchart_add", SymbolKind::Function),
        "{syms:?}"
    );
}

#[test]
fn c_recovered_typedef_emits_each_symbol_row_once() {
    // Unknown `NTAPI` makes recovery capture `ULONG` five times on one definition.
    let tree = parse_file(NTAPI_TYPEDEF_C, Language::C).unwrap();
    assert!(
        tree.root_node().has_error(),
        "fixture must exercise recovery"
    );
    let syms = extract_symbols(&tree, NTAPI_TYPEDEF_C, Language::C, "nt.c").unwrap();

    let mut rows: Vec<(&str, &str, &str, u32, u32, u32, u32)> = syms
        .iter()
        .map(|s| {
            (
                s.name.as_str(),
                s.qualified_name.as_str(),
                s.kind.as_str(),
                s.line_start,
                s.line_end,
                s.col_start,
                s.col_end,
            )
        })
        .collect();
    let emitted = rows.len();
    rows.sort();
    rows.dedup();
    assert_eq!(emitted, rows.len(), "duplicate symbol rows: {syms:?}");
    assert_eq!(
        syms.iter().filter(|s| s.name == "ULONG").count(),
        1,
        "{syms:?}"
    );
    assert!(has_symbol(&syms, "after", SymbolKind::Function), "{syms:?}");
}

const C_CONSTS: &str = "#define kLegacyLimit 7
const int kBatchSize = 32;
static const int kFlushEvery = 4;

int plain_var = 5;
volatile int volatile_var = 6;

enum log_level { LOG_DEBUG, LOG_INFO };

const char *k_name = \"x\";

void f(void) {
    const int k_local = 7;
}
";

const CPP_CONSTS: &str = "constexpr int kMaxRetries = 3;
const int kBatchSize = 32;

namespace n {
constexpr int kTimeoutMs = 500;
}

class C {
    static constexpr int kMaxDepth = 9;
    static const int kFlushEvery = 4;
    const int ctor_initialised;
    int mutable_field;
    int size() const;
};

int plain_var = 5;
volatile int volatile_var = 6;

enum class Color { kRed, kBlue };

void f() {
    const int k_local = 7;
}
";

/// A header valid as both C and C++, so one fixture exercises both `.scm` files.
const HEADER_CONSTS: &str = "#pragma once
constexpr int kHeaderLimit = 11;
";

/// Exactly one `Constant` row named `name`, returned for line and
/// qualified-name assertions.
fn only_constant<'a>(
    syms: &'a [codesage_protocol::Symbol],
    name: &str,
) -> &'a codesage_protocol::Symbol {
    let found: Vec<_> = syms
        .iter()
        .filter(|s| s.name == name && s.kind == SymbolKind::Constant)
        .collect();
    assert_eq!(
        found.len(),
        1,
        "expected exactly one Constant named {name}, got {found:?}"
    );
    found[0]
}

fn constant_names(syms: &[codesage_protocol::Symbol]) -> Vec<&str> {
    syms.iter()
        .filter(|s| s.kind == SymbolKind::Constant)
        .map(|s| s.name.as_str())
        .collect()
}

#[test]
fn c_file_scope_const_declarations_are_constants() {
    let syms = symbols_from_source(C_CONSTS, Language::C);

    let batch = only_constant(&syms, "kBatchSize");
    assert_eq!((batch.line_start, batch.line_end), (2, 2));
    assert_eq!(batch.qualified_name, "kBatchSize");

    let flush = only_constant(&syms, "kFlushEvery");
    assert_eq!((flush.line_start, flush.line_end), (3, 3));
}

#[test]
fn c_constexpr_file_scope_declaration_is_a_constant() {
    let syms = symbols_from_source("constexpr int kRetries = 3;\n", Language::C);
    let retries = only_constant(&syms, "kRetries");
    assert_eq!((retries.line_start, retries.line_end), (1, 1));
}

#[test]
fn c_mutable_variables_are_not_constants() {
    let syms = symbols_from_source(C_CONSTS, Language::C);
    assert!(
        !has_symbol(&syms, "plain_var", SymbolKind::Constant),
        "plain `int plain_var = 5;` must not be a Constant: {syms:?}"
    );
    assert!(
        !syms.iter().any(|s| s.name == "plain_var"),
        "plain `int plain_var = 5;` must not be indexed at all: {syms:?}"
    );
    assert!(
        !syms.iter().any(|s| s.name == "volatile_var"),
        "`volatile` is a type_qualifier but not a constant: {syms:?}"
    );
}

#[test]
fn c_enumerators_are_not_indexed() {
    let syms = symbols_from_source(C_CONSTS, Language::C);
    assert!(has_symbol(&syms, "log_level", SymbolKind::Enum));
    for enumerator in ["LOG_DEBUG", "LOG_INFO"] {
        assert!(
            !syms.iter().any(|s| s.name == enumerator),
            "enum variants stay unindexed: {syms:?}"
        );
    }
}

#[test]
fn c_function_local_const_is_not_indexed() {
    let syms = symbols_from_source(C_CONSTS, Language::C);
    assert!(
        !syms.iter().any(|s| s.name == "k_local"),
        "function-local consts stay out of the index: {syms:?}"
    );
}

#[test]
fn c_pointer_to_const_declarator_is_not_a_constant() {
    let syms = symbols_from_source(C_CONSTS, Language::C);
    assert!(
        !syms.iter().any(|s| s.name == "k_name"),
        "`const char *p` leaves the pointer mutable: {syms:?}"
    );
}

#[test]
fn c_define_still_maps_to_macro() {
    let syms = symbols_from_source(C_CONSTS, Language::C);
    assert!(has_symbol(&syms, "kLegacyLimit", SymbolKind::Macro));
    assert!(!has_symbol(&syms, "kLegacyLimit", SymbolKind::Constant));
}

#[test]
fn cpp_const_declaration_forms_are_constants() {
    let syms = symbols_from_source(CPP_CONSTS, Language::Cpp);

    let retries = only_constant(&syms, "kMaxRetries");
    assert_eq!((retries.line_start, retries.line_end), (1, 1));
    assert_eq!(retries.qualified_name, "kMaxRetries");

    let batch = only_constant(&syms, "kBatchSize");
    assert_eq!((batch.line_start, batch.line_end), (2, 2));

    let timeout = only_constant(&syms, "kTimeoutMs");
    assert_eq!((timeout.line_start, timeout.line_end), (5, 5));
    assert_eq!(timeout.qualified_name, "n::kTimeoutMs");

    let depth = only_constant(&syms, "kMaxDepth");
    assert_eq!((depth.line_start, depth.line_end), (9, 9));
    assert_eq!(depth.qualified_name, "C::kMaxDepth");

    let flush = only_constant(&syms, "kFlushEvery");
    assert_eq!((flush.line_start, flush.line_end), (10, 10));
    assert_eq!(flush.qualified_name, "C::kFlushEvery");
}

#[test]
fn cpp_constinit_declaration_is_a_constant() {
    let syms = symbols_from_source("constinit int kInit = 4;\n", Language::Cpp);
    assert_eq!(only_constant(&syms, "kInit").line_start, 1);
}

#[test]
fn cpp_mutable_variables_are_not_constants() {
    let syms = symbols_from_source(CPP_CONSTS, Language::Cpp);
    assert!(
        !syms.iter().any(|s| s.name == "plain_var"),
        "plain `int plain_var = 5;` must not be indexed: {syms:?}"
    );
    assert!(
        !syms.iter().any(|s| s.name == "volatile_var"),
        "`volatile` is a type_qualifier but not a constant: {syms:?}"
    );
    assert!(
        !syms.iter().any(|s| s.name == "mutable_field"),
        "an unqualified member is not a constant: {syms:?}"
    );
}

#[test]
fn cpp_mutable_keyword_declaration_is_not_a_constant() {
    let syms = symbols_from_source("class C { mutable int cached = 1; };\n", Language::Cpp);
    assert_eq!(
        constant_names(&syms),
        Vec::<&str>::new(),
        "`mutable` parses as a type_qualifier and must stay gated out: {syms:?}"
    );
}

#[test]
fn cpp_enumerators_are_not_indexed() {
    let syms = symbols_from_source(CPP_CONSTS, Language::Cpp);
    assert!(has_symbol(&syms, "Color", SymbolKind::Enum));
    for enumerator in ["kRed", "kBlue"] {
        assert!(
            !syms.iter().any(|s| s.name == enumerator),
            "enum class variants stay unindexed: {syms:?}"
        );
    }
}

#[test]
fn cpp_function_local_const_is_not_indexed() {
    let syms = symbols_from_source(CPP_CONSTS, Language::Cpp);
    assert!(
        !syms.iter().any(|s| s.name == "k_local"),
        "function-local consts stay out of the index: {syms:?}"
    );
}

#[test]
fn cpp_const_member_without_an_initializer_is_not_a_constant() {
    let syms = symbols_from_source(CPP_CONSTS, Language::Cpp);
    assert!(
        !syms.iter().any(|s| s.name == "ctor_initialised"),
        "a const member initialized by a constructor carries no literal: {syms:?}"
    );
}

#[test]
fn cpp_const_qualified_member_function_stays_a_method() {
    let syms = symbols_from_source(CPP_CONSTS, Language::Cpp);
    let size = syms.iter().find(|s| s.name == "size").expect("size method");
    assert_eq!(size.kind, SymbolKind::Method);
    assert!(!has_symbol(&syms, "size", SymbolKind::Constant));
}

#[test]
fn cpp_repeated_qualifiers_emit_one_constant_row() {
    let syms = symbols_from_source("static const volatile int kMixed = 8;\n", Language::Cpp);
    let mixed = only_constant(&syms, "kMixed");
    assert_eq!(mixed.line_start, 1);
}

#[test]
fn header_constants_extract_under_both_dialects() {
    for language in [Language::C, Language::Cpp] {
        let syms = symbols_from_source(HEADER_CONSTS, language);
        let limit = only_constant(&syms, "kHeaderLimit");
        assert_eq!(
            (limit.line_start, limit.line_end),
            (2, 2),
            "{language:?} header constant"
        );
        assert_eq!(limit.qualified_name, "kHeaderLimit", "{language:?}");
    }
}

#[test]
fn cpp_header_in_class_constant_extracts_from_header_shaped_source() {
    let src = "#pragma once
namespace hdr {
class Limits {
    static constexpr int kHeaderLimit = 11;
};
}
";
    let syms = symbols_from_source(src, Language::Cpp);
    let limit = only_constant(&syms, "kHeaderLimit");
    assert_eq!((limit.line_start, limit.line_end), (4, 4));
    assert_eq!(limit.qualified_name, "hdr::Limits::kHeaderLimit");
}

#[test]
fn c_definitions_inside_an_if_zero_arm_are_not_symbols() {
    // A definition parked in `#if 0` exists in no build, so symbol extraction
    // drops it for the same reason reference extraction does.
    let src = "#if 0\n\
               void deadfn(void){}\n\
               struct DeadS { int x; };\n\
               enum dead_e { DEAD_A };\n\
               typedef int dead_t;\n\
               #define DEADM 1\n\
               #endif\n\
               void livefn(void){}\n\
               #define LIVEM 1\n";
    let syms = symbols_from_source(src, Language::C);
    for name in ["deadfn", "DeadS", "dead_e", "dead_t", "DEADM"] {
        assert!(
            !syms.iter().any(|s| s.name == name),
            "{name} should be masked: {syms:?}"
        );
    }
    assert!(has_symbol(&syms, "livefn", SymbolKind::Function));
    assert!(has_symbol(&syms, "LIVEM", SymbolKind::Macro));
}

#[test]
fn c_definitions_under_configuration_guards_remain_symbols() {
    let src = "#ifdef X\n\
               void ifdef_fn(void){}\n\
               #else\n\
               void ifdef_else_fn(void){}\n\
               #endif\n\
               #ifndef Y\n\
               void ifndef_fn(void){}\n\
               #endif\n\
               #if N > 1\n\
               void expr_fn(void){}\n\
               #endif\n\
               #if 1\n\
               void if_one_fn(void){}\n\
               #endif\n";
    let syms = symbols_from_source(src, Language::C);
    for name in [
        "ifdef_fn",
        "ifdef_else_fn",
        "ifndef_fn",
        "expr_fn",
        "if_one_fn",
    ] {
        assert!(has_symbol(&syms, name, SymbolKind::Function), "{name}");
    }
}

#[test]
fn c_function_enclosing_an_if_zero_block_is_still_a_symbol() {
    // Only the dead arm is masked; the live function that contains it is not.
    let src = "void dead_caller(void) {\n#if 0\n  real_target();\n#endif\n}\n";
    let syms = symbols_from_source(src, Language::C);
    assert!(has_symbol(&syms, "dead_caller", SymbolKind::Function));
}

#[test]
fn cpp_definitions_inside_an_if_zero_arm_are_not_symbols() {
    let src = "#if 0\n\
               class DeadC { void dead_m(){} };\n\
               void dead_fn(){}\n\
               #else\n\
               class ElseC { void else_m(){} };\n\
               #endif\n\
               class LiveC { void live_m(){} };\n";
    let syms = symbols_from_source(src, Language::Cpp);
    for name in ["DeadC", "dead_m", "dead_fn"] {
        assert!(
            !syms.iter().any(|s| s.name == name),
            "{name} should be masked: {syms:?}"
        );
    }
    assert!(has_symbol(&syms, "ElseC", SymbolKind::Class));
    assert!(has_symbol(&syms, "else_m", SymbolKind::Method));
    assert!(has_symbol(&syms, "LiveC", SymbolKind::Class));
    assert!(has_symbol(&syms, "live_m", SymbolKind::Method));
}

#[test]
fn c_if_zero_left_unterminated_by_a_brace_keeps_later_symbols() {
    // Error recovery consumes the real `#endif` into the unclosed struct and
    // inserts a zero-width MISSING one at EOF, so the group node reaches the
    // end of the file. An unconfirmed terminator must mask nothing.
    let src = "#if 0\n\
               struct S {\n\
               #endif\n\
                 int x;\n\
               };\n\
               void live(void){ live_t(); }\n";
    let syms = symbols_from_source(src, Language::C);
    assert!(has_symbol(&syms, "S", SymbolKind::Struct), "{syms:?}");
    assert!(has_symbol(&syms, "live", SymbolKind::Function), "{syms:?}");
}

#[test]
fn c_if_zero_with_no_endif_keeps_later_symbols() {
    let src = "#if 0\n\
               struct Kept { int x; };\n\
               void kept(void){ kept_t(); }\n";
    let syms = symbols_from_source(src, Language::C);
    assert!(has_symbol(&syms, "Kept", SymbolKind::Struct), "{syms:?}");
    assert!(has_symbol(&syms, "kept", SymbolKind::Function), "{syms:?}");
}

#[test]
fn cpp_if_zero_left_unterminated_by_a_brace_keeps_later_symbols() {
    let src = "#if 0\n\
               class C {\n\
               #endif\n\
                 int x;\n\
               };\n\
               void live(){ live_t(); }\n";
    let syms = symbols_from_source(src, Language::Cpp);
    assert!(has_symbol(&syms, "C", SymbolKind::Class), "{syms:?}");
    assert!(has_symbol(&syms, "live", SymbolKind::Function), "{syms:?}");
}

#[test]
fn cpp_if_zero_with_no_endif_keeps_later_symbols() {
    let src = "#if 0\n\
               class Kept { int x; };\n\
               void kept(){ kept_t(); }\n";
    let syms = symbols_from_source(src, Language::Cpp);
    assert!(has_symbol(&syms, "Kept", SymbolKind::Class), "{syms:?}");
    assert!(has_symbol(&syms, "kept", SymbolKind::Function), "{syms:?}");
}

#[test]
fn js_and_ts_private_methods_extract_for_all_modifiers_and_skip_arrow_fields() {
    let js = r#"class Store {
  #save() {}
  static #load() {}
  async #sync() {}
  *#items() {}
  async *#stream() {}
  static async *#all() {}
  get #value() { return 1; }
  set #value(v) {}
  static get #version() { return 1; }
  static set #version(v) {}
  save() {}
  #arrow = () => {};
  pubArrow = () => {};
}
export default class DefaultStore {
  #save() {}
}
class Card {
  #render() { return <div />; }
}
"#;
    let ts = r#"class Store {
  #save(): void {}
  static #load(): void {}
  async #sync(): Promise<void> {}
  *#items(): Generator<number> { yield 1; }
  async *#stream(): AsyncGenerator<number> { yield 1; }
  static async *#all(): AsyncGenerator<number> { yield 1; }
  get #value(): number { return 1; }
  set #value(v: number) {}
  static get #version(): number { return 1; }
  static set #version(v: number) {}
  save(): void {}
  #arrow = (): number => 1;
  pubArrow = (): number => 1;
}
export default class DefaultStore {
  #save(): void {}
}
class Card {
  #render() { return <div />; }
}
"#;
    for (lang, src) in [(Language::JavaScript, js), (Language::TypeScript, ts)] {
        let parsed = codesage_parser::parse::parse_file_tolerant(src.as_bytes(), lang).unwrap();
        assert!(!parsed.degraded, "{lang:?} fixture had syntax errors");
        let syms = extract_symbols(&parsed.tree, src.as_bytes(), lang, "store").unwrap();

        for name in [
            "#save", "#load", "#sync", "#items", "#stream", "#all", "#value", "#version",
        ] {
            let expected_qn = format!("Store.{name}");
            let matched: Vec<_> = syms
                .iter()
                .filter(|s| s.qualified_name == expected_qn)
                .collect();
            let expected_count = if matches!(name, "#value" | "#version") {
                2
            } else {
                1
            };
            assert_eq!(
                matched.len(),
                expected_count,
                "{lang:?} {expected_qn}: {syms:?}"
            );
            for sym in matched {
                assert_eq!(sym.name, name, "{lang:?}: {sym:?}");
                assert_eq!(sym.kind, SymbolKind::Method, "{lang:?}: {sym:?}");
                assert_eq!(
                    sym.visibility,
                    Some(codesage_protocol::Visibility::Private),
                    "{lang:?}: {sym:?}"
                );
            }
        }
        assert!(
            syms.iter().any(|s| {
                s.name == "#save"
                    && s.qualified_name == "DefaultStore.#save"
                    && s.kind == SymbolKind::Method
            }),
            "{lang:?} DefaultStore.#save missing: {syms:?}"
        );
        assert!(
            syms.iter().any(|s| {
                s.name == "#render"
                    && s.qualified_name == "Card.#render"
                    && s.kind == SymbolKind::Method
            }),
            "{lang:?} Card.#render missing: {syms:?}"
        );
        assert!(
            syms.iter().any(|s| {
                s.name == "save" && s.qualified_name == "Store.save" && s.kind == SymbolKind::Method
            }),
            "{lang:?} public Store.save control missing: {syms:?}"
        );
        for field in ["#arrow", "pubArrow"] {
            assert!(
                !syms.iter().any(|s| s.name == field),
                "{lang:?} field {field} must not be indexed: {syms:?}"
            );
        }
    }
}
