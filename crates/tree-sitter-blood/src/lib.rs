//! The [Blood](https://blood-lang.org) grammar from
//! <https://github.com/anomalyco/tree-sitter-blood> (MIT, `vendor/LICENSE`),
//! pinned to the commit in `vendor/COMMIT`. Update it with
//! `scripts/update-tree-sitter-blood.sh`.

use tree_sitter_language::LanguageFn;

unsafe extern "C" {
    fn tree_sitter_blood() -> *const ();
}

/// The tree-sitter [`LanguageFn`] for Blood.
// SAFETY: `vendor/parser.c`, which `build.rs` compiles into this crate, defines
// `tree_sitter_blood` as returning a pointer to a static `TSLanguage`.
pub const LANGUAGE: LanguageFn = unsafe { LanguageFn::from_raw(tree_sitter_blood) };
