---
description: Cut a codesage release (writing audit, fmt/clippy/tests, then scripts/release.sh)
argument-hint: X.Y.Z
---

Cut a codesage release for version `$ARGUMENTS`.

Gate the release behind a prose audit and the canonical sanity checks,
including CUDA lint. If any gate fails, stop and report; do not run `scripts/release.sh`.
If every gate passes, hand off to the script, which handles the CHANGELOG
rewrite, version bump, release build, commit, tag, and (after a prompt) the
push.

Steps:

1. Validate that `$ARGUMENTS` looks like `X.Y.Z`. If empty or malformed,
   stop and tell the user the expected form.

2. Check the `## [Unreleased]` block of `CHANGELOG.md` and the README changes since
   the last tag against the CHANGELOG content rules in `AGENTS.md`: drop
   performance-only internals, lead each bullet with the observable effect, and
   consolidate bullets that share one surface. Correct what breaks them, leave
   the edits uncommitted, and pass `--include-approved-prose` to the script.

3. Run `bash scripts/sanity-check.sh --cuda`. This is the canonical recipe
   for changelog/plugin validation, formatting, default and CUDA clippy,
   shell lint/format checks, workspace tests, and script/plugin regressions.
   Do not use `--fast` for a release. On failure, report the failing gate;
   repair and rerun when that work is authorized, otherwise stop before release.

   Then check that every GitHub workflow of the commit to release is green, a
   macOS job aside. The macOS tests run weekly, not on push: start them once
   with `gh workflow run macos.yml --ref master`, read a real test failure
   before releasing, and go on without them while they queue. Never rerun a
   macOS job that failed, was cancelled, or got no machine, neither by hand nor
   from a script: the maintainer knows it is flaky, and a release does not wait
   for it.

4. If the recipe passes, run `bash scripts/release.sh $ARGUMENTS`, inserting
   `--include-approved-prose` before the version when carrying approved prose.
   Resume of an already tagged, unpushed release still requires a clean tree;
   the prose option does not amend an existing release tag. The script
   is interactive: it prints diffs and asks twice (once before commit+tag,
   once before push). If the user has already authorized both commit/tag and
   push, use the existing `--yes` option. Otherwise relay only the prompt for
   the action whose authority is still missing; do not request approval again
   for an already authorized action.
   After refreshing the installed binary, it stops the shared daemon, starts
   it through the new binary's MCP shim, and checks reachability. Report any
   restart failure; existing agent MCP sessions may need to reconnect.

5. After the script exits, summarize in two lines: what version was cut
   and whether it was pushed. If it wasn't pushed, remind the user of the
   manual push commands.
