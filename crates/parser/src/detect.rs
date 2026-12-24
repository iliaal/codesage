use std::path::Path;

use codesage_protocol::Language;

/// Path-based detection; `.h` and `.c` map to C. Discovery uses
/// [`detect_language_with_dialect`] for project-aware header routing.
pub fn detect_language(path: &Path) -> Option<Language> {
    detect_language_with_dialect(path, false)
}

/// With `header_is_cpp`, `.h` maps to C++; `.c` always maps to C.
pub fn detect_language_with_dialect(path: &Path, header_is_cpp: bool) -> Option<Language> {
    let ext = extension(path)?;
    match ext {
        "php" => Some(Language::Php),
        "py" | "pyi" => Some(Language::Python),
        "c" => Some(Language::C),
        "h" => Some(if header_is_cpp {
            Language::Cpp
        } else {
            Language::C
        }),
        // C++ error recovery tolerates CUDA qualifiers. CUDA alone must not
        // switch the project's C headers to C++.
        "cu" | "cuh" => Some(Language::Cpp),
        _ if is_unambiguous_cpp_extension(ext) => Some(Language::Cpp),
        "java" => Some(Language::Java),
        "rs" => Some(Language::Rust),
        "js" | "mjs" | "cjs" | "jsx" => Some(Language::JavaScript),
        "ts" | "tsx" | "mts" | "cts" => Some(Language::TypeScript),
        "go" => Some(Language::Go),
        _ => None,
    }
}

/// [`Path::extension`] as text. Candidate filters ask for the language of
/// every same-named definition, so the usual `dir/name.ext` is read from the
/// end of the string instead of through path components.
fn extension(path: &Path) -> Option<&str> {
    if let Some((stem, ext)) = path.to_str().and_then(|text| text.rsplit_once('.'))
        && !ext.is_empty()
        && !ext.contains(['/', '\\'])
        && !stem.is_empty()
        && !stem.ends_with(['/', '\\'])
    {
        return Some(ext);
    }
    path.extension()?.to_str()
}

/// Header extensions indexed as C or C++. Internal linkage in these files
/// can be visible in a different file through a textual include.
pub fn is_c_header_extension(ext: &str) -> bool {
    matches!(
        ext,
        "h" | "hh" | "hpp" | "hxx" | "h++" | "cuh" | "tpp" | "ipp"
    )
}

/// Extensions that provide local C++ header-routing evidence.
pub fn is_unambiguous_cpp_extension(ext: &str) -> bool {
    matches!(
        ext,
        "cpp"
            | "cc"
            | "cxx"
            | "c++"
            | "cppm"
            | "ixx"
            | "hpp"
            | "hh"
            | "hxx"
            | "h++"
            | "tpp"
            | "ipp"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every extension the router sends to C or C++, so a routing change that
    /// adds or drops a header shape must revisit the header table.
    const C_FAMILY_EXTENSIONS: &[&str] = &[
        "c", "h", "cu", "cuh", "cpp", "cc", "cxx", "c++", "cppm", "ixx", "hpp", "hh", "hxx", "h++",
        "tpp", "ipp",
    ];
    const HEADER_EXTENSIONS: &[&str] = &["h", "cuh", "hpp", "hh", "hxx", "h++", "tpp", "ipp"];

    #[test]
    fn header_table_matches_c_family_routing() {
        for ext in C_FAMILY_EXTENSIONS {
            let lang = detect_language_with_dialect(Path::new(&format!("x.{ext}")), false);
            assert!(
                matches!(lang, Some(Language::C | Language::Cpp)),
                "{ext} routes to {lang:?}"
            );
            assert_eq!(
                is_c_header_extension(ext),
                HEADER_EXTENSIONS.contains(ext),
                "{ext}"
            );
        }
        for ext in ["inl", "tcc", "rs", "py", "hs"] {
            assert!(!is_c_header_extension(ext), "{ext}");
            assert!(!matches!(
                detect_language_with_dialect(Path::new(&format!("x.{ext}")), false),
                Some(Language::C | Language::Cpp)
            ));
        }
    }

    #[test]
    fn extension_equals_the_path_component_rule() {
        for path in [
            "app/a.php",
            "a.php",
            ".php",
            "app/.php",
            "app/a",
            "app.d/a",
            "app.d/a.b.rs",
            "a..rs",
            "..rs",
            "..",
            "app/..",
            "app/a.",
            "a.php/",
            "app/a.php/.",
            "a\\b.php",
            "a.x\\b",
            "",
            "/",
            ".",
            "é.c",
        ] {
            let path = Path::new(path);
            assert_eq!(
                extension(path),
                path.extension().and_then(|ext| ext.to_str()),
                "{}",
                path.display()
            );
        }
    }

    #[test]
    fn php_extension() {
        assert_eq!(detect_language(Path::new("foo.php")), Some(Language::Php));
    }

    #[test]
    fn python_extensions() {
        assert_eq!(detect_language(Path::new("bar.py")), Some(Language::Python));
        assert_eq!(
            detect_language(Path::new("types.pyi")),
            Some(Language::Python)
        );
    }

    #[test]
    fn c_extensions_default_to_c() {
        assert_eq!(detect_language(Path::new("main.c")), Some(Language::C));
        assert_eq!(detect_language(Path::new("header.h")), Some(Language::C));
    }

    #[test]
    fn h_routes_to_cpp_when_dialect_is_cpp() {
        assert_eq!(
            detect_language_with_dialect(Path::new("header.h"), true),
            Some(Language::Cpp)
        );
        assert_eq!(
            detect_language_with_dialect(Path::new("main.c"), true),
            Some(Language::C)
        );
    }

    #[test]
    fn cpp_source_extensions() {
        for ext in [
            "main.cpp",
            "main.cc",
            "main.cxx",
            "main.c++",
            "module.cppm",
            "module.ixx",
        ] {
            assert_eq!(
                detect_language(Path::new(ext)),
                Some(Language::Cpp),
                "{ext} should be C++"
            );
        }
    }

    #[test]
    fn cpp_header_extensions() {
        for ext in ["h.hpp", "h.hh", "h.hxx", "h.h++", "tpl.tpp", "tpl.ipp"] {
            assert_eq!(
                detect_language(Path::new(ext)),
                Some(Language::Cpp),
                "{ext} should be C++"
            );
        }
    }

    #[test]
    fn cuda_extensions_are_cpp() {
        assert_eq!(detect_language(Path::new("kernel.cu")), Some(Language::Cpp));
        assert_eq!(
            detect_language(Path::new("kernel.cuh")),
            Some(Language::Cpp)
        );
    }

    #[test]
    fn cuda_extension_does_not_route_c_headers_to_cpp() {
        assert!(!is_unambiguous_cpp_extension("cu"));
        assert!(!is_unambiguous_cpp_extension("cuh"));
    }

    #[test]
    fn rust_extension() {
        assert_eq!(detect_language(Path::new("lib.rs")), Some(Language::Rust));
        assert_eq!(detect_language(Path::new("main.rs")), Some(Language::Rust));
    }

    #[test]
    fn java_extension() {
        assert_eq!(
            detect_language(Path::new("Example.java")),
            Some(Language::Java)
        );
    }

    #[test]
    fn javascript_extensions() {
        assert_eq!(
            detect_language(Path::new("app.js")),
            Some(Language::JavaScript)
        );
        assert_eq!(
            detect_language(Path::new("index.mjs")),
            Some(Language::JavaScript)
        );
        assert_eq!(
            detect_language(Path::new("lib.cjs")),
            Some(Language::JavaScript)
        );
        assert_eq!(
            detect_language(Path::new("App.jsx")),
            Some(Language::JavaScript)
        );
    }

    #[test]
    fn typescript_extensions() {
        assert_eq!(
            detect_language(Path::new("app.ts")),
            Some(Language::TypeScript)
        );
        assert_eq!(
            detect_language(Path::new("App.tsx")),
            Some(Language::TypeScript)
        );
        assert_eq!(
            detect_language(Path::new("mod.mts")),
            Some(Language::TypeScript)
        );
        assert_eq!(
            detect_language(Path::new("mod.cts")),
            Some(Language::TypeScript)
        );
    }

    #[test]
    fn go_extension() {
        assert_eq!(detect_language(Path::new("main.go")), Some(Language::Go));
        assert_eq!(
            detect_language(Path::new("handler_test.go")),
            Some(Language::Go)
        );
    }

    #[test]
    fn unrecognized_extensions() {
        assert_eq!(detect_language(Path::new("readme.txt")), None);
        assert_eq!(detect_language(Path::new("Makefile")), None);
    }

    #[test]
    fn unambiguous_cpp_extension_classifier() {
        assert!(is_unambiguous_cpp_extension("cpp"));
        assert!(is_unambiguous_cpp_extension("hpp"));
        assert!(is_unambiguous_cpp_extension("h++"));
        assert!(!is_unambiguous_cpp_extension("h"));
        assert!(!is_unambiguous_cpp_extension("c"));
        assert!(!is_unambiguous_cpp_extension("rs"));
    }
}
