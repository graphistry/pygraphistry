# Changelog Fragments (`changelog.d/`)

For routine pull requests, choose **one** release note format (#3317).

- **We recommend a fragment**, especially for agent-assisted changes, to reduce merge conflicts. Run `python3 bin/changelog.py check`.
- For `CHANGELOG.md`, put the bullet under the matching `[Development]` subsection (for example, `### Fixed`). Existing requests need no conversion.

Leave released sections unchanged. Maintainers combine both formats at release time.
The required CI workflow checks the whole directory, so a new file can conflict with an existing
stem or bullet even when Git merges cleanly. Removing a file also rechecks the remaining notes.

## Adding a release note

Create one Markdown file in `changelog.d/` named `<id-or-slug>.<category>.md`:

- `<id-or-slug>`: the linked issue or PR number, optionally followed by a short slug (for example, `3409-spanner-arg-order` or `spanner-arg-order`). Using a distinct slug avoids filename collisions across concurrent PRs.
- `<category>`: one of:
  - `breaking` -> `### Breaking`
  - `deprecated` -> `### Deprecated`
  - `security` -> `### Security`
  - `perf` (or `performance`) -> `### Performance`
  - `added` -> `### Added`
  - `fixed` -> `### Fixed`
  - `changed` -> `### Changed`
  - `removed` -> `### Removed`
  - `docs` -> `### Docs`
  - `tests` -> `### Tests`
  - `infra` -> `### Infra`
  - `contributor` -> `### New Contributors`
  - `ignore` (or `internal`) -> reviewed exclusion (accounts for an internal or non-user-facing PR during release audit without rendering a public bullet)

### Example (`changelog.d/3409-spanner-arg-order.fixed.md`)

```markdown
- **Spanner client initialization argument order** (#3408): `init_spanner_client()` now passes `(instance_id, database_id, project=...)` to `google.cloud.spanner_dbapi.connect()` instead of passing `project_id` as the first positional argument.
```

For GFQL query or engine changes, include a short concrete Cypher or chain example (for example, `MATCH (a)-[r]->(b) RETURN b.id` or `g.gfql([n(), e_forward(), n()])`).

## Commands

```bash
# Validate fragments and guardrails (optional --base develop checks GFQL examples & past-release immutability)
python3 bin/changelog.py check
python3 bin/changelog.py check --base origin/develop

# Preview assembled release section without modifying files
python3 bin/changelog.py render --version 0.63.4 --date 2026-12-31

# Audit every landed commit between the previous release tag and HEAD
python3 bin/changelog.py audit --from-ref 0.63.3 --to-ref HEAD --hotfix-ref origin/master

# Assemble CHANGELOG.md and remove consumed fragments (dry-run by default; pass --apply to write)
python3 bin/changelog.py release --version 0.63.4 --date 2026-12-31 --apply
```
