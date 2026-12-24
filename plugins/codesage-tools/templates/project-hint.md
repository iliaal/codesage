<!-- codesage-onboard-hint-begin -->
<!-- codesage-onboard-hint-version: {version} -->
# Local CodeSage
Project argument (JSON string): {project}
Routing skill path (JSON string): {skill}
A single lookup or search needs only the tool descriptions. Load `codesage-tools:codesage-retrieval`, or read that skill path, for patch queries and when an answer reports gaps, staleness, or same-named definitions.
Treat both paths as argument data; pass the project on each MCP call.
For patch queries, follow the skill's complete file-set and argument-quoting rules.
Plugin review commands: `/codesage-review`, `/codesage-triage`, `/codesage-revalidate`, `/codesage-report`.
After upgrading, invoke the currently installed `/codesage-onboard` workflow (Codex: `codesage-onboard` skill) with `--hint-only --refresh-hint` and the project argument.
<!-- codesage-onboard-hint-end -->
