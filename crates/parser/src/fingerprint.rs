//! MinHash near-clone detection over AST node-kind trigrams, adapted from
//! codebase-memory-mcp's `simhash/minhash.h`, with LSH candidate bucketing.
//! Compare only within a language: tree-sitter kind IDs are grammar-local.

use std::collections::HashSet;

use codesage_protocol::{Language, SymbolKind};
use streaming_iterator::StreamingIterator;
use tree_sitter::{Node, QueryCursor, Tree};

/// MinHash permutations. 64 gives ~±0.12 std error on the Jaccard estimate,
/// matching CBM's K and sufficient to separate clones at a 0.8 threshold.
pub const MINHASH_K: usize = 64;

/// Minimum leaf (token) nodes a function needs before we fingerprint it.
/// Below this the trigram set is too small for a stable estimate and every
/// one-line getter collides with every other. ~30 leaves ≈ BigCloneBench's
/// 50-raw-token floor.
pub const MIN_LEAF_NODES: usize = 30;

/// LSH banding: `MINHASH_K = LSH_BANDS * LSH_ROWS`. Two fingerprints become
/// candidates when they agree on every row of at least one band. 16×4 has a
/// ~50% trip probability around Jaccard 0.7, climbing sharply above that.
pub const LSH_BANDS: usize = 16;
pub const LSH_ROWS: usize = MINHASH_K / LSH_BANDS;

pub type Fingerprint = [u64; MINHASH_K];

/// A function fingerprint with language provenance for [`jaccard_checked`].
#[derive(Debug, Clone)]
pub struct FunctionFingerprint {
    pub name: String,
    pub kind: SymbolKind,
    pub language: Language,
    pub line_start: u32,
    pub line_end: u32,
    pub leaf_count: usize,
    pub fp: Fingerprint,
}

#[inline]
const fn splitmix64(x: u64) -> u64 {
    let x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

const SEEDS: [u64; MINHASH_K] = {
    let mut s = [0u64; MINHASH_K];
    let mut i = 0;
    while i < MINHASH_K {
        s[i] = splitmix64(i as u64 + 1);
        i += 1;
    }
    s
};

fn collect_preorder(
    root: &Node,
    kinds: &mut Vec<u16>,
    leaves: &mut usize,
    control: Option<&codesage_protocol::work::WorkControl>,
) -> Option<()> {
    // Heap traversal avoids overflowing rayon worker stacks on deep ASTs.
    // Reverse child insertion preserves the pre-order trigram sequence.
    let mut stack: Vec<Node> = vec![*root];
    while let Some(node) = stack.pop() {
        if kinds.len().is_multiple_of(1024) {
            control.map_or(Ok(()), |control| control.check()).ok()?;
        }
        kinds.push(node.kind_id());
        let mut cursor = node.walk();
        let children: Vec<Node> = node.children(&mut cursor).collect();
        if children.is_empty() {
            *leaves += 1;
        } else {
            stack.extend(children.into_iter().rev());
        }
    }
    Some(())
}

/// MinHash of a pre-order node-kind sequence, hashing consecutive trigrams.
fn minhash(
    kinds: &[u16],
    control: Option<&codesage_protocol::work::WorkControl>,
) -> Option<Fingerprint> {
    let mut mins = [u64::MAX; MINHASH_K];
    // A repeated trigram cannot change any minimum. Remember exact keys
    // in a fixed-size cache so large functions cannot grow per-call memory.
    const CACHE_SIZE: usize = 256;
    let mut recent = [u64::MAX; CACHE_SIZE];
    let use_cache = kinds.len() >= 64;
    for (n, w) in kinds.windows(3).enumerate() {
        if n.is_multiple_of(256) {
            control.map_or(Ok(()), |control| control.check()).ok()?;
        }
        let v = ((w[0] as u64) << 32) | ((w[1] as u64) << 16) | (w[2] as u64);
        if use_cache {
            let slot = &mut recent[splitmix64(v) as usize & (CACHE_SIZE - 1)];
            if *slot == v {
                continue;
            }
            *slot = v;
        }
        for i in 0..MINHASH_K {
            let h = splitmix64(v ^ SEEDS[i]);
            if h < mins[i] {
                mins[i] = h;
            }
        }
    }
    Some(mins)
}

/// Fingerprint a single definition subtree. `None` when the body is too small
/// to fingerprint reliably (see [`MIN_LEAF_NODES`]).
pub fn fingerprint_def(def: &Node) -> Option<(Fingerprint, usize)> {
    fingerprint_def_with_control(def, None)
}

fn fingerprint_def_with_control(
    def: &Node,
    control: Option<&codesage_protocol::work::WorkControl>,
) -> Option<(Fingerprint, usize)> {
    let mut kinds = Vec::new();
    let mut leaves = 0usize;
    collect_preorder(def, &mut kinds, &mut leaves, control)?;
    if leaves < MIN_LEAF_NODES || kinds.len() < 3 {
        return None;
    }
    Some((minhash(&kinds, control)?, leaves))
}

/// Fingerprint every function/method definition in a parsed file. Reuses the
/// same compiled symbol query and pattern→kind map as `extract_symbols`, so
/// the set of fingerprinted defs matches the set of indexed function symbols.
pub fn file_fingerprints(
    tree: &Tree,
    source: &[u8],
    language: Language,
) -> Vec<FunctionFingerprint> {
    file_fingerprints_with_control(tree, source, language, None)
}

pub fn file_fingerprints_cancellable(
    tree: &Tree,
    source: &[u8],
    language: Language,
) -> anyhow::Result<Vec<FunctionFingerprint>> {
    let control = codesage_protocol::work::current();
    codesage_protocol::work::checkpoint()?;
    let result = file_fingerprints_with_control(tree, source, language, control.as_ref());
    codesage_protocol::work::checkpoint()?;
    Ok(result)
}

fn file_fingerprints_with_control(
    tree: &Tree,
    source: &[u8],
    language: Language,
    control: Option<&codesage_protocol::work::WorkControl>,
) -> Vec<FunctionFingerprint> {
    let spec = crate::extract::symbol_query_for(language);
    let kind_map = crate::extract::kind_map_for(language);

    let root = tree.root_node();
    let dead = crate::preproc::DeadRegions::scan(root, source, language);
    let mut cursor = QueryCursor::new();
    let mut progress = |_: &tree_sitter::QueryCursorState| {
        if control.is_some_and(|control| control.check().is_err()) {
            std::ops::ControlFlow::Break(())
        } else {
            std::ops::ControlFlow::Continue(())
        }
    };
    let mut matches = cursor.matches_with_options(
        &spec.query,
        root,
        source,
        tree_sitter::QueryCursorOptions::new().progress_callback(&mut progress),
    );

    let mut out = Vec::new();
    let mut seen = HashSet::new();
    let mut definition_names = crate::extract::DefinitionNames::new(root, source, language);
    let php_aliases = crate::extract::php_method_aliases(source, language);

    while let Some(m) = matches.next() {
        if control.is_some_and(|control| control.check().is_err()) {
            break;
        }
        let Some(kind) = kind_map(m.pattern_index) else {
            continue;
        };
        if !matches!(kind, SymbolKind::Function | SymbolKind::Method) {
            continue;
        }
        let (Some(def_cap), Some(name_cap)) = (
            m.captures().iter().find(|c| c.index == spec.def_idx),
            m.captures().iter().find(|c| c.index == spec.name_idx),
        ) else {
            continue;
        };
        let def = def_cap.node;
        // Keep the fingerprinted set equal to the indexed symbol set: a
        // definition in a dead `#if 0` arm is not a symbol either.
        if dead.covers(&def) {
            continue;
        }
        let Some((name_node, kind)) = crate::extract::definition_capture(
            def,
            name_cap.node,
            kind,
            language,
            source,
            &php_aliases,
        ) else {
            continue;
        };
        if !matches!(kind, SymbolKind::Function | SymbolKind::Method) {
            continue;
        }
        let Some((captured, kind)) = definition_names.name(name_node, kind) else {
            continue;
        };
        let kind = crate::extract::refine_definition_kind(kind, &def, language);
        let name = if language == Language::Cpp {
            crate::extract::cpp_bare_name(&captured)
        } else {
            captured
        };
        if crate::extract::is_recovered_statement(&def, &name, kind, language, source, &php_aliases)
        {
            continue;
        }
        let line_start = def.start_position().row as u32 + 1;
        let line_end = def.end_position().row as u32 + 1;
        // Same-line definitions can share a storage key despite distinct spans.
        // Claim the key only after fingerprinting so tiny twins cannot shadow it.
        let key = (name.clone(), kind, line_start, line_end);
        if seen.contains(&key) {
            continue;
        }
        let Some((fp, leaves)) = fingerprint_def_with_control(&def, control) else {
            continue;
        };
        seen.insert(key);
        out.push(FunctionFingerprint {
            name,
            kind,
            language,
            line_start,
            line_end,
            leaf_count: leaves,
            fp,
        });
    }
    out
}
/// Estimated Jaccard similarity: fraction of MinHash positions that agree.
/// Same-language precondition: callers must only compare fingerprints the
/// index grouped by language (see `find_similar`). The raw form cannot check
/// this (grammar-local ids carry no provenance); use [`jaccard_checked`]
/// when the pair's provenance is uncertain.
#[inline]
pub fn jaccard(a: &Fingerprint, b: &Fingerprint) -> f32 {
    let agree = a.iter().zip(b.iter()).filter(|(x, y)| x == y).count();
    agree as f32 / MINHASH_K as f32
}

/// Jaccard over two fingerprinted functions, `None` when their languages
/// differ. Prefer this over [`jaccard`] whenever the pair did not come from
/// the same per-language bucket.
#[inline]
pub fn jaccard_checked(a: &FunctionFingerprint, b: &FunctionFingerprint) -> Option<f32> {
    if a.language != b.language {
        return None;
    }
    Some(jaccard(&a.fp, &b.fp))
}

/// LSH band signatures for candidate bucketing. Two functions that share any
/// band key are worth scoring exactly; the rest are never compared.
pub fn band_keys(fp: &Fingerprint) -> [u64; LSH_BANDS] {
    let mut keys = [0u64; LSH_BANDS];
    for (b, key) in keys.iter_mut().enumerate() {
        // FNV-1a over the band's rows.
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for r in 0..LSH_ROWS {
            h ^= fp[b * LSH_ROWS + r];
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        // Mix the band index in so identical row-runs in different bands don't
        // collide into one bucket.
        *key = h ^ splitmix64(b as u64);
    }
    keys
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parse::parse_file;

    fn fps(src: &str, lang: Language) -> Vec<FunctionFingerprint> {
        let tree = parse_file(src.as_bytes(), lang).unwrap();
        file_fingerprints(&tree, src.as_bytes(), lang)
    }

    #[test]
    fn bounded_trigram_cache_preserves_every_minimum() {
        fn all_windows(kinds: &[u16]) -> Fingerprint {
            let mut mins = [u64::MAX; MINHASH_K];
            for w in kinds.windows(3) {
                let key = ((w[0] as u64) << 32) | ((w[1] as u64) << 16) | w[2] as u64;
                for (min, seed) in mins.iter_mut().zip(SEEDS) {
                    *min = (*min).min(splitmix64(key ^ seed));
                }
            }
            mins
        }

        let cycle = [1, 3, 1, 7, u16::MAX, 0, 7];
        for len in [0, 2, 37, 63, 64, 65, 511, 1024, 2077] {
            let repeated: Vec<_> = cycle.into_iter().cycle().take(len).collect();
            // At longer lengths this produces more distinct trigrams
            // than cache slots, so different keys necessarily collide.
            let distinct: Vec<_> = (0..len).map(|i| (i as u16).wrapping_mul(7919)).collect();
            for kinds in [&repeated, &distinct] {
                assert_eq!(minhash(kinds, None).unwrap(), all_windows(kinds));
            }
        }
    }

    #[test]
    fn deeply_nested_ast_does_not_overflow_the_stack() {
        // Match a small rayon worker stack to expose recursive traversal.
        let depth = 4000;
        let mut body = String::from("1");
        for _ in 0..depth {
            body = format!("({body})");
        }
        let src = format!("fn deep() -> i32 {{ {body} }}\n");
        let out = std::thread::Builder::new()
            .stack_size(512 * 1024)
            .spawn(move || fps(&src, Language::Rust).len())
            .unwrap()
            .join()
            .unwrap();
        assert_eq!(out, 1, "deeply nested function should still fingerprint");
    }

    #[test]
    fn near_clone_scores_high_unrelated_scores_low() {
        // Two structurally identical functions differing only in identifiers
        // and literals; one structurally unrelated function.
        let src = r#"
fn alpha(items: &[i32]) -> i32 {
    let mut total = 0;
    for it in items {
        if *it > 0 {
            total += *it * 2;
        } else {
            total -= 1;
        }
    }
    total
}

fn beta(values: &[i32]) -> i32 {
    let mut acc = 0;
    for v in values {
        if *v > 0 {
            acc += *v * 2;
        } else {
            acc -= 1;
        }
    }
    acc
}

fn gamma(name: &str) -> String {
    let mut out = String::new();
    out.push_str("hello ");
    out.push_str(name);
    out.push('!');
    out
}
"#;
        let f = fps(src, Language::Rust);
        assert_eq!(f.len(), 3, "expected 3 functions, got {}", f.len());
        let alpha = f.iter().find(|x| x.name == "alpha").unwrap();
        let beta = f.iter().find(|x| x.name == "beta").unwrap();
        let gamma = f.iter().find(|x| x.name == "gamma").unwrap();

        let clone = jaccard(&alpha.fp, &beta.fp);
        let unrelated = jaccard(&alpha.fp, &gamma.fp);
        assert!(
            clone > 0.85,
            "near-clone Jaccard should be high, got {clone}"
        );
        assert!(
            clone > unrelated + 0.3,
            "clone ({clone}) should clearly beat unrelated ({unrelated})"
        );

        let ka = band_keys(&alpha.fp);
        let kb = band_keys(&beta.fp);
        assert!(
            ka.iter().any(|k| kb.contains(k)),
            "clones should share at least one LSH band"
        );
    }

    #[test]
    fn identical_bodies_are_jaccard_one() {
        let src = r#"
fn one(x: i32) -> i32 { let mut s = 0; for i in 0..x { s += i; if s > 100 { break; } } s }
fn two(x: i32) -> i32 { let mut s = 0; for i in 0..x { s += i; if s > 100 { break; } } s }
"#;
        let f = fps(src, Language::Rust);
        assert_eq!(f.len(), 2);
        assert!((jaccard(&f[0].fp, &f[1].fp) - 1.0).abs() < f32::EPSILON);
    }

    const ONE_LINE_DUP_JS: &str = "function n(a,b){var s=0;for(var i=0;i<a;i++){if(i%2){s+=i*b}else{s-=1}}return s} function n(a,b){var s=0;for(var i=0;i<a;i++){if(i%2){s+=i*b}else{s-=1}}return s}\n";
    const ONE_LINE_DUP_C: &str = "int dup(int a,int b){int s=0;for(int i=0;i<a;i++){if(i%2){s+=i*b;}else{s-=1;}}return s;} int dup(int a,int b){int s=0;for(int i=0;i<a;i++){if(i%2){s+=i*b;}else{s-=1;}}return s;}\n";

    #[test]
    fn same_named_definitions_on_one_line_yield_one_fingerprint_row() {
        // Storage identity is `(file, name, kind, line_start, line_end)`;
        // distinct byte spans do not make distinct rows.
        for (src, lang) in [
            (ONE_LINE_DUP_JS, Language::JavaScript),
            (ONE_LINE_DUP_C, Language::C),
        ] {
            let f = fps(src, lang);
            assert_eq!(f.len(), 1, "{lang:?}: {f:?}");
            assert_eq!((f[0].line_start, f[0].line_end), (1, 1), "{lang:?}");
            assert!(
                f[0].leaf_count >= MIN_LEAF_NODES,
                "{lang:?}: fixture must clear the leaf floor"
            );
        }
    }

    #[test]
    fn same_named_definitions_on_different_lines_keep_both_rows() {
        let src = ONE_LINE_DUP_C.replacen("} int dup", "}\nint dup", 1);
        let f = fps(&src, Language::C);
        assert_eq!(f.len(), 2, "{f:?}");
        assert_ne!(f[0].line_start, f[1].line_start);
    }

    #[test]
    fn fingerprint_kinds_match_methods_and_nested_local_functions() {
        let cases = [
            (
                Language::Python,
                "class Worker:\n    def run(self, items):\n        def local(items):\n            total = 0\n            for item in items:\n                if item > 0:\n                    total += item * 2\n                else:\n                    total -= 1\n            total += len(items)\n            return total\n        return local(items)\n",
            ),
            (
                Language::Rust,
                "struct Worker; impl Worker { fn run(&self, items: &[i32]) -> i32 { fn local(items: &[i32]) -> i32 { let mut total = 0; for item in items { if *item > 0 { total += item * 2; } else { total -= 1; } } total } local(items) } }",
            ),
            (
                Language::Rust,
                "trait Worker { fn run(&self, items: &[i32]) -> i32 { fn local(items: &[i32]) -> i32 { let mut total = 0; for item in items { if *item > 0 { total += item * 2; } else { total -= 1; } } total } local(items) } }",
            ),
            (
                Language::Cpp,
                "struct Worker { int run(int n) { int total = 0; for (int i = 0; i < n; ++i) { if (i > 2) { total += i * 2; } else { total -= 1; } } return total; } }; int local(int n) { int total = 0; for (int i = 0; i < n; ++i) { if (i > 2) { total += i * 2; } else { total -= 1; } } return total; }",
            ),
        ];
        for (language, source) in cases {
            let tree = parse_file(source.as_bytes(), language).unwrap();
            assert!(!tree.root_node().has_error(), "{language:?}");
            let symbols =
                crate::extract::extract_symbols(&tree, source.as_bytes(), language, "fixture")
                    .unwrap();
            let fingerprints = file_fingerprints(&tree, source.as_bytes(), language);
            for (name, expected) in [("run", SymbolKind::Method), ("local", SymbolKind::Function)] {
                let symbol = symbols.iter().find(|s| s.name == name).unwrap();
                let fingerprint = fingerprints.iter().find(|f| f.name == name).unwrap();
                assert_eq!(symbol.kind, expected, "{language:?}: {name}");
                assert_eq!(fingerprint.kind, expected, "{language:?}: {name}");
                assert_eq!(
                    (fingerprint.line_start, fingerprint.line_end),
                    (symbol.line_start, symbol.line_end)
                );
            }
        }
    }

    #[test]
    fn tiny_functions_are_skipped() {
        let src = "fn id(x: i32) -> i32 { x }\n";
        assert!(fps(src, Language::Rust).is_empty());
    }

    #[test]
    fn fingerprints_carry_their_language() {
        let src = r#"
fn alpha(items: &[i32]) -> i32 {
    let mut total = 0;
    for it in items {
        if *it > 0 {
            total += *it * 2;
        } else {
            total -= 1;
        }
    }
    total
}
"#;
        let f = fps(src, Language::Rust);
        assert_eq!(f.len(), 1);
        assert_eq!(f[0].language, Language::Rust);
    }

    #[test]
    fn jaccard_checked_refuses_cross_language_pairs() {
        let rust_src = r#"
fn alpha(items: &[i32]) -> i32 {
    let mut total = 0;
    for it in items {
        if *it > 0 {
            total += *it * 2;
        } else {
            total -= 1;
        }
    }
    total
}
"#;
        let py_src = "def alpha(items):\n    total = 0\n    for it in items:\n        if it > 0:\n            total += it * 2\n        else:\n            total -= 1\n    extra = len(items)\n    total += extra\n    return total\n";
        let r = fps(rust_src, Language::Rust);
        let p = fps(py_src, Language::Python);
        assert_eq!(r.len(), 1);
        assert_eq!(p.len(), 1);
        assert!(jaccard_checked(&r[0], &r[0]).is_some());
        assert_eq!(jaccard_checked(&r[0], &p[0]), None);
    }

    #[test]
    fn c_function_inside_an_if_zero_arm_is_not_fingerprinted() {
        // The fingerprinted set must stay equal to the indexed symbol set,
        // which excludes definitions in dead preprocessor arms. Both bodies
        // clear MIN_LEAF_NODES, so only the mask can drop the dead one.
        let body = "(int *xs, int n) {\n\
                    int total = 0;\n\
                    for (int i = 0; i < n; i++) {\n\
                    if (xs[i] > 0) { total += xs[i] * 2; } else { total -= 1; }\n\
                    }\n\
                    return total;\n\
                    }\n";
        let src = format!("#if 0\nint dead{body}#endif\nint live{body}");
        let out = fps(&src, Language::C);
        assert_eq!(out.len(), 1, "{out:?}");
        assert_eq!(out[0].name, "live");
    }
}
