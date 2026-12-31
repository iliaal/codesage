#!/usr/bin/env bash
# Isolated enumeration and rename regression fixtures; no workspace changes.
set -euo pipefail

script_dir="$(cd -- "${BASH_SOURCE[0]%/*}" && pwd -P)"
checker="$script_dir/../leak-check.sh"
tmp="$(mktemp -d)"
trap 'rm -rf -- "$tmp"' EXIT
real_git="$(command -v git)"
real_sed="$(command -v sed)"
base_path="$PATH"
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1
unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE GIT_COMMON_DIR

new_repo() {
	mkdir "$tmp/$1"
	cd "$tmp/$1"
	git init -q
	git config user.email fixture@example.invalid
	git config user.name Fixture
	git config core.hooksPath /dev/null
	git config commit.gpgSign false
	git config diff.renames true
	mkdir scripts
	printf 'FORBIDDEN_TOKEN\n' >scripts/leak-patterns.txt
	# Keep the pattern itself out of --all while retaining the real policy loader.
	printf 'clean\n' >clean.txt
	git add clean.txt
	git commit -qm base
}

expect_scan() {
	local expected="$1" diagnostic="$2" status=0
	shift 2
	scan_output="$(bash "$checker" "$@" 2>&1)" || status=$?
	if [[ "$status" != "$expected" || "$scan_output" != *"$diagnostic"* ]]; then
		printf 'FAIL %s: expected status %s / %q, got %s\n%s\n' "${PWD##*/}" "$expected" "$diagnostic" "$status" "$scan_output" >&2
		exit 1
	fi
}

scan_change() {
	local mode="$1" base="$2" expected="$3" diagnostic="$4"
	if [[ "$mode" == staged ]]; then
		expect_scan "$expected" "$diagnostic"
	else
		git commit -qm change
		expect_scan "$expected" "$diagnostic" --range "$base..HEAD"
	fi
}

# Both early gates must scan exact and modified rename destinations, despite
# rename detection being enabled in repository configuration.
for mode in staged range; do
	for kind in filename content modified; do
		(
			new_repo "rename-$mode-$kind"
			printf 'unchanged filler line %s\n' {1..40} >source.txt
			if [[ "$kind" == content ]]; then
				printf 'FORBIDDEN_TOKEN\n' >>source.txt
			fi
			git add source.txt
			git commit -qm source
			base="$(git rev-parse HEAD)"
			destination=$'renamed file\t"quoted"\nname.txt'
			diagnostic='contains a forbidden pattern'
			if [[ "$kind" == filename ]]; then
				destination='.env'
				diagnostic='is denied by filename policy'
			fi
			git mv source.txt "$destination"
			if [[ "$kind" == modified ]]; then
				printf 'FORBIDDEN_TOKEN\n' >>"$destination"
				git add -- "$destination"
			fi
			scan_change "$mode" "$base" 1 "$destination $diagnostic"
		)
	done
	for kind in addition modification type-change; do
		(
			new_repo "$kind-$mode"
			file=$'file with\tspace\nand newline.txt'
			if [[ "$kind" == modification ]]; then
				printf 'clean\n' >"$file"
			elif [[ "$kind" == type-change ]]; then
				ln -s clean.txt "$file"
			fi
			if [[ "$kind" != addition ]]; then
				git add -- "$file"
				git commit -qm source
				rm -- "$file"
			fi
			base="$(git rev-parse HEAD)"
			printf 'FORBIDDEN_TOKEN\n' >"$file"
			git add -- "$file"
			scan_change "$mode" "$base" 1 "$file contains a forbidden pattern"
		)
	done
done

# Each mode must inspect its selected blob, not a clean working-tree version,
# with NUL-delimited paths; valid empty/clean enumerations must still succeed.
for mode in staged range all; do
	(
		new_repo "blobs-$mode"
		base="$(git rev-parse HEAD)"
		file=$'blob\twith\nwhitespace.txt'
		printf 'FORBIDDEN_TOKEN\n' >"$file"
		git add -- "$file"
		args=()
		if [[ "$mode" != staged ]]; then
			git commit -qm leak
			if [[ "$mode" == range ]]; then
				args=(--range "$base..HEAD")
			else
				args=(--all)
			fi
		fi
		printf 'clean\n' >"$file"
		expect_scan 1 "$file contains a forbidden pattern" "${args[@]}"
		git add -- "$file"
		if [[ "$mode" != staged ]]; then
			git commit -qm clean
		fi
		expect_scan 0 '' "${args[@]}"
	)
done

(
	new_repo invalid-range
	expect_scan 2 'failed to enumerate files' --range 'missing-start..HEAD'
)

# Inject a producer failure after partial NUL-delimited output. No partial
# scan may run, even when the already-emitted path contains a policy violation.
mkdir "$tmp/bin"
cat >"$tmp/bin/git" <<'WRAPPER'
#!/usr/bin/env bash
for argument in "$@"; do
	case "$argument" in
	--name-only | ls-files)
		printf 'leaking.txt\0'
		printf 'fixture enumeration failure\n' >&2
		exit 73
		;;
	esac
done
exec "$REAL_GIT" "$@"
WRAPPER
chmod +x "$tmp/bin/git"
for mode in staged range all; do
	(
		new_repo "failed-enumeration-$mode"
		printf 'FORBIDDEN_TOKEN\n' >leaking.txt
		git add leaking.txt
		git commit -qm leak
		args=()
		case "$mode" in
		range) args=(--range 'HEAD~1..HEAD') ;;
		all) args=(--all) ;;
		esac
		export REAL_GIT="$real_git" PATH="$tmp/bin:$PATH"
		expect_scan 2 'failed to enumerate files (git exit 73)' "${args[@]}"
		if [[ "$scan_output" == *'contains a forbidden pattern'* ]]; then
			printf 'FAIL: scanned partial enumeration before aborting\n%s\n' "$scan_output" >&2
			exit 1
		fi
	)
done
# Every matching file is reported before the scan fails, and --help shows
# the exit-status and bypass lines of the header.
(
	new_repo multiple-matches
	printf 'FORBIDDEN_TOKEN\n' >first.txt
	printf 'FORBIDDEN_TOKEN\n' >second.txt
	git add first.txt second.txt
	git commit -qm leak
	expect_scan 1 'first.txt contains a forbidden pattern' --all
	if [[ "$scan_output" != *'second.txt contains a forbidden pattern'* ]]; then
		printf 'FAIL: scan stopped before reporting every match\n%s\n' "$scan_output" >&2
		exit 1
	fi
	expect_scan 0 'Bypass deliberately with: git commit --no-verify' --help
)
# Every error class the header lists exits 2: usage (including a bad --range
# endpoint and running outside a repository), pattern, and read errors.
# Enumeration errors are covered above.
(
	new_repo usage-errors
	expect_scan 2 'unknown option: --bogus' --bogus
	expect_scan 2 '--range needs an argument' --range
	expect_scan 2 '--range must be A..B' --range HEAD
	expect_scan 2 '--range endpoint is not a commit: missing-end' --range 'HEAD..missing-end'
)
(
	mkdir "$tmp/not-a-repo"
	cd "$tmp/not-a-repo"
	export GIT_CEILING_DIRECTORIES="$tmp"
	expect_scan 2 'not inside a git work tree' --all
)
(
	new_repo invalid-pattern
	printf '(\n' >scripts/leak-patterns.txt
	expect_scan 2 'invalid forbidden pattern regex' --all
)
# Wrapped tools fail on demand, so these cases also hold when run as root.
mkdir "$tmp/sed-bin" "$tmp/show-bin"
cat >"$tmp/sed-bin/sed" <<'WRAPPER'
#!/usr/bin/env bash
if [[ "${!#}" == "$FAIL_PATTERN_FILE" ]]; then
	printf 'sed: fixture read failure\n' >&2
	exit 4
fi
exec "$REAL_SED" "$@"
WRAPPER
cat >"$tmp/show-bin/git" <<'WRAPPER'
#!/usr/bin/env bash
if [[ "${1-}" == show ]]; then
	printf 'fixture read failure\n' >&2
	exit 73
fi
exec "$REAL_GIT" "$@"
WRAPPER
chmod +x "$tmp/sed-bin/sed" "$tmp/show-bin/git"
# Each pattern file fails closed on its own: the shared one alone, and the
# local one while the shared one still reads and matches.
for source in shared local; do
	(
		new_repo "unreadable-pattern-$source"
		printf 'FORBIDDEN_TOKEN\n' >leaking.txt
		git add leaking.txt
		git commit -qm leak
		top="$(git rev-parse --show-toplevel)"
		if [[ "$source" == shared ]]; then
			file="$top/scripts/leak-patterns.txt"
		else
			file="$top/.git/info/leak-patterns.txt"
			printf 'LOCAL_ONLY_TOKEN\n' >"$file"
		fi
		REAL_SED="$real_sed" FAIL_PATTERN_FILE="$file" PATH="$tmp/sed-bin:$base_path" \
			expect_scan 2 "cannot read pattern file $file" --all
	)
done
for mode in staged all; do
	(
		new_repo "read-error-$mode"
		printf 'clean\n' >other.txt
		git add other.txt
		args=()
		if [[ "$mode" == all ]]; then
			git commit -qm other
			args=(--all)
		fi
		REAL_GIT="$real_git" PATH="$tmp/show-bin:$base_path" \
			expect_scan 2 'failed to read content for' "${args[@]}"
	)
done
# Local patterns live in the common git directory, which a linked worktree
# does not have as its own.
(
	new_repo linked-worktree
	printf 'LOCAL_ONLY_TOKEN\n' >.git/info/leak-patterns.txt
	git worktree add -q "$tmp/linked-worktree-wt" 2>/dev/null
	cd "$tmp/linked-worktree-wt"
	printf 'LOCAL_ONLY_TOKEN\n' >leaking.txt
	git add leaking.txt
	expect_scan 1 'leaking.txt contains a forbidden pattern'
)
# A staged file is classified by its own blob: neither the binary blob it
# replaces nor a -diff attribute exempts its text.
(
	new_repo replaced-binary
	printf '\0\1' >blob
	git add blob
	git commit -qm binary
	printf 'FORBIDDEN_TOKEN\n' >blob
	git add blob
	expect_scan 1 'blob contains a forbidden pattern'
)
(
	new_repo no-diff-attribute
	printf '*.dat -diff\n' >.gitattributes
	printf 'FORBIDDEN_TOKEN\n' >text.dat
	git add .gitattributes text.dat
	expect_scan 1 'text.dat contains a forbidden pattern'
)
(
	new_repo staged-binary
	printf '\0FORBIDDEN_TOKEN\n' >blob
	git add blob
	expect_scan 0 ''
)
# --all lists the tree it reads, from any directory: a file that is only staged
# must not abort the audit of committed content.
(
	new_repo all-with-staged-addition
	printf 'FORBIDDEN_TOKEN\n' >leaking.txt
	git add leaking.txt
	git commit -qm leak
	printf 'clean\n' >added.txt
	git add added.txt
	expect_scan 1 'leaking.txt contains a forbidden pattern' --all
	cd scripts
	expect_scan 1 'leaking.txt contains a forbidden pattern' --all
)
# Reporting one file must not end the scan: neither output larger than a pipe
# buffer nor a | in a file name.
(
	new_repo long-report
	printf 'FORBIDDEN_TOKEN %s\n' {1..10000} >big.txt
	printf 'FORBIDDEN_TOKEN\n' >z-later.txt
	git add big.txt z-later.txt
	expect_scan 1 'z-later.txt contains a forbidden pattern'
	if [[ "$scan_output" != *'  big.txt:5:FORBIDDEN_TOKEN 5'* || "$scan_output" == *'  big.txt:6:'* ]]; then
		printf 'FAIL: expected the first five matches only\n%s\n' "$scan_output" >&2
		exit 1
	fi
)
(
	new_repo pipe-in-name
	printf 'FORBIDDEN_TOKEN\n' >'a|b'
	printf 'FORBIDDEN_TOKEN\n' >z-later.txt
	git add 'a|b' z-later.txt
	expect_scan 1 'z-later.txt contains a forbidden pattern'
	if [[ "$scan_output" != *'  a|b:1:FORBIDDEN_TOKEN'* ]]; then
		printf 'FAIL: match of a|b not shown\n%s\n' "$scan_output" >&2
		exit 1
	fi
)
printf 'PASS: leak-check enumeration, rename, type-change, blob, multi-match, and exit-code fixtures\n'
