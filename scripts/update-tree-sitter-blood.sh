#!/usr/bin/env bash
# scripts/update-tree-sitter-blood.sh [commit]
# Re-vendor the Blood grammar into crates/tree-sitter-blood/vendor at the given
# upstream commit (default: the upstream default branch). The generated
# parser.c is copied as published, so no tree-sitter CLI or node is needed.
# TREE_SITTER_BLOOD_REPO overrides the clone source.

set -euo pipefail

repo="${TREE_SITTER_BLOOD_REPO:-https://github.com/anomalyco/tree-sitter-blood}"
root="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
dest="$root/crates/tree-sitter-blood/vendor"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

git clone --quiet "$repo" "$tmp/src"
git -C "$tmp/src" checkout --quiet "${1:-HEAD}"

mkdir -p "$dest/tree_sitter"
cp "$tmp/src/LICENSE" "$dest/LICENSE"
cp "$tmp/src/src/parser.c" "$tmp/src/src/scanner.c" "$dest/"
cp "$tmp/src/src/tree_sitter/"{alloc,array,parser}.h "$dest/tree_sitter/"
git -C "$tmp/src" rev-parse HEAD >"$dest/COMMIT"

echo "vendored $repo at $(cat "$dest/COMMIT")"
echo "next: cargo test -p codesage-parser (queries compile against the new grammar),"
echo "then bump STRUCTURAL_INTERPRETATION if extraction of existing files changes."
