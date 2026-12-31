#!/bin/bash
# Leak check.
#
# Three modes:
#   (no args)         - scan staged content (pre-commit hook use)
#   --range A..B      - scan files changed in the git range A..B (CI use)
#   --all             - scan every tracked file (CI baseline / full audit)
#
# Patterns come from:
#   - scripts/leak-patterns.txt (tracked, shared)
#   - .git/info/leak-patterns.txt (local-only, per-developer)
#
# Reports every file that hits a pattern or the filename policy, then exits 1
# (stops the commit / fails the CI job). Usage, pattern, enumeration, and read
# errors exit 2 at once.
# Bypass deliberately with: git commit --no-verify

set -euo pipefail

mode="staged"
range=""
range_tip=""

while [ $# -gt 0 ]; do
	case "$1" in
	--range)
		shift
		[ $# -gt 0 ] || {
			echo "leak-check: --range needs an argument" >&2
			exit 2
		}
		range="$1"
		mode="range"
		;;
	--all)
		mode="all"
		;;
	-h | --help)
		sed -n '2,16p' "$0" >&2
		exit 0
		;;
	*)
		echo "leak-check: unknown option: $1" >&2
		exit 2
		;;
	esac
	shift
done

repo_root="$(git rev-parse --show-toplevel)" || {
	echo "leak-check: not inside a git work tree" >&2
	exit 2
}
# info/ is shared by all worktrees, so it lives in the common git directory.
if ! { git_dir="$(git rev-parse --git-common-dir)" && git_dir="$(cd -- "$git_dir" && pwd -P)"; }; then
	echo "leak-check: cannot locate the git directory" >&2
	exit 2
fi

shared_patterns="$repo_root/scripts/leak-patterns.txt"
local_patterns="$git_dir/info/leak-patterns.txt"

# Filenames that should never be committed regardless of their content.
# Allowlist takes precedence so templates (.env.example etc.) stay committable.
FILENAME_BLOCK_RE='(^|/)\.env$|(^|/)\.env\..+|(^|/)\.secret$|(^|/)\.secrets$|(^|/)\.secrets/|\.pem$|\.p12$|\.pfx$|(^|/)id_(rsa|dsa|ecdsa|ed25519)$|(^|/)id_(rsa|dsa|ecdsa|ed25519)\.|(^|/)credentials\.json$|(^|/)service-account.*\.json$'
FILENAME_ALLOW_RE='(^|/)\.env\.(example|template|sample)$|(^|/)id_(rsa|dsa|ecdsa|ed25519)\.pub$'

# An unreadable pattern file must fail closed, not scan with fewer patterns.
collect_patterns() {
	local file="$1" contents
	[ -f "$file" ] || return 0
	if ! contents="$(sed -E 's/[[:space:]]*#.*$//; s/^[[:space:]]+//; s/[[:space:]]+$//' "$file")"; then
		echo "leak-check: cannot read pattern file $file" >&2
		return 2
	fi
	printf '%s\n' "$contents" | grep -v '^$' || true
}

patterns="$(
	{
		collect_patterns "$shared_patterns" &&
			collect_patterns "$local_patterns"
	} |
		paste -sd '|' -
)" || exit 2

if [ -z "$patterns" ]; then
	exit 0
fi

set +e
regex_error="$(grep -E -e "$patterns" </dev/null 2>&1 >/dev/null)"
regex_status=$?
set -e
if [ "$regex_status" -gt 1 ]; then
	echo "leak-check: invalid forbidden pattern regex in $shared_patterns or $local_patterns:" >&2
	printf '%s\n' "$regex_error" | sed 's/^/  /' >&2
	exit 2
fi

case "$mode" in
staged)
	content_ref="" # ":FILE" syntax for staged content
	;;
range)
	range_tip="${range##*..}"
	if [ -z "$range_tip" ] || [ "$range_tip" = "$range" ]; then
		echo "leak-check: --range must be A..B or A...B (got: $range)" >&2
		exit 2
	fi
	content_ref="$(git rev-parse --quiet --verify "${range_tip}^{commit}")" || {
		echo "leak-check: --range endpoint is not a commit: $range_tip" >&2
		exit 2
	}
	;;
all)
	content_ref="HEAD"
	;;
esac

# Preserve raw filenames so `git show` reads the intended blobs.
list_files() {
	case "$mode" in
	staged)
		git -c core.quotepath=false diff -z --cached --name-only --no-renames --diff-filter=AMT
		;;
	range)
		git -c core.quotepath=false diff -z --name-only --no-renames --diff-filter=AMT "$range"
		;;
	all)
		git -c core.quotepath=false ls-tree -r -z --name-only --full-tree "$content_ref"
		;;
	esac
}

read_content() {
	local file="$1"
	if [ "$mode" = "staged" ]; then
		git show ":$file" >"$content_file" 2>/dev/null
	else
		git show "$content_ref:$file" >"$content_file" 2>/dev/null
	fi
}

# Classify the materialized blob itself. git's numstat also reports binary for
# the replaced blob and for the -diff attribute.
is_binary() {
	! grep -Iq . "$content_file"
}

scan_dir="$(mktemp -d)"
trap 'rm -rf -- "$scan_dir"' EXIT
content_file="$scan_dir/content"
files_file="$scan_dir/files"

# Process substitution hides producer failures. Finish enumeration successfully
# before scanning any paths, retaining NUL separators in the temporary file.
if list_files >"$files_file"; then
	:
else
	list_status=$?
	echo "leak-check: failed to enumerate files (git exit $list_status); refusing to scan an incomplete list" >&2
	exit 2
fi

found=0
while IFS= read -r -d '' file; do
	[ -z "$file" ] && continue

	if printf '%s\n' "$file" | grep -qE -- "$FILENAME_ALLOW_RE"; then
		: # explicitly allowed, fall through to content scan
	elif printf '%s\n' "$file" | grep -qE -- "$FILENAME_BLOCK_RE"; then
		echo "leak-check: $file is denied by filename policy (secret/credential pattern)" >&2
		found=1
		continue
	fi

	# Unreadable blobs must not bypass the scan.
	set +e
	read_content "$file"
	show_status=$?
	set -e
	if [ "$show_status" -ne 0 ]; then
		echo "leak-check: failed to read content for $file (git show exit $show_status); refusing to skip it" >&2
		exit 2
	fi

	if is_binary; then
		continue
	fi

	set +e
	matches="$(grep -nI -E -e "$patterns" "$content_file")"
	grep_status=$?
	set -e
	if [ "$grep_status" -gt 1 ]; then
		echo "leak-check: grep failed while scanning $file" >&2
		exit 2
	fi
	if [ -n "$matches" ]; then
		echo "leak-check: $file contains a forbidden pattern:" >&2
		# No pipe: head closing early, or a | in a sed expression, would end
		# the script here under set -e and leave later files unreported.
		shown=0
		while IFS= read -r line && [ "$shown" -lt 5 ]; do
			printf '  %s:%s\n' "$file" "$line" >&2
			shown=$((shown + 1))
		done <<<"$matches"
		found=1
	fi
done <"$files_file"

if [ "$found" -eq 1 ]; then
	echo >&2
	case "$mode" in
	staged)
		echo "leak-check: commit blocked. Options:" >&2
		echo "  1. Remove the flagged content from the staged files." >&2
		echo "  2. Refine the pattern in .git/info/leak-patterns.txt if it's a false positive." >&2
		echo "  3. Bypass with 'git commit --no-verify' (use with intent)." >&2
		;;
	range | all)
		echo "leak-check: scan failed in $mode mode." >&2
		echo "Either remove the flagged content, or refine the pattern in scripts/leak-patterns.txt." >&2
		;;
	esac
	exit 1
fi

exit 0
