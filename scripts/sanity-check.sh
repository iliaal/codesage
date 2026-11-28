#!/usr/bin/env bash
# Local run of the gates CI enforces on push, including the fmt check that
# catches edits made after the last `cargo fmt` (commit a43c51d).
#
# Not installed as a git hook. Exits nonzero on the first failure, so it can
# be chained from a pre-push hook or alias.
#
# Usage:
#   bash scripts/sanity-check.sh          # fmt + clippy + tests + script regressions
#   bash scripts/sanity-check.sh --fast   # validation/lint gates only (skip tests)
#   bash scripts/sanity-check.sh --cuda   # also lint CUDA paths (release gate)

set -euo pipefail

cd "$(git rev-parse --show-toplevel)"

FAST=0
CUDA=0
for arg in "$@"; do
	case "$arg" in
	--fast) FAST=1 ;;
	--cuda) CUDA=1 ;;
	-h | --help)
		sed -n '2,16p' "$0"
		exit 0
		;;
	*)
		echo "unknown flag: $arg" >&2
		exit 2
		;;
	esac
done

step() { printf '\n── %s ──\n' "$1"; }

step "python3 scripts/check-changelog.py"
python3 scripts/check-changelog.py

step "python3 scripts/check-plugin-versions.py --root ."
python3 scripts/check-plugin-versions.py --root .

step "cargo fmt --all -- --check"
cargo fmt --all -- --check

step "cargo clippy --workspace --all-targets -- -D warnings"
cargo clippy --workspace --all-targets -- -D warnings

if [[ $CUDA -eq 1 ]]; then
	step "cargo clippy --workspace --all-targets --features codesage/cuda -- -D warnings"
	cargo clippy --workspace --all-targets --features codesage/cuda -- -D warnings
fi

SHELL_SCRIPTS=(
	scripts/*.sh
	scripts/leak-check-tests/*.sh
	plugins/codesage-tools/hooks/brief-hook.sh
	plugins/codesage-tools/bin/codesage-onboard
	plugins/codesage-tools/bin/codesage-bench
	plugins/codesage-tools/bin/codesage-eval
	plugins/codesage-tools/bin/codesage-prompt-override
	bench/cleanup-orphan-models.sh
)

step "shellcheck (${#SHELL_SCRIPTS[@]} scripts)"
shellcheck "${SHELL_SCRIPTS[@]}"

step "shfmt -d (${#SHELL_SCRIPTS[@]} scripts)"
shfmt -d "${SHELL_SCRIPTS[@]}"

if [[ $FAST -eq 0 ]]; then
	step "cargo test --workspace"
	cargo test --workspace

	if [[ $CUDA -eq 1 ]]; then
		step "cargo test -p codesage-embed --lib --features cuda"
		cargo test -p codesage-embed --lib --features cuda
	fi

	step "bash scripts/regression-tests.sh"
	bash scripts/regression-tests.sh
else
	echo
	echo "skipping tests (--fast); CI will run them"
fi

echo
echo "✓ sanity checks passed"
