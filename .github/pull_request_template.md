## Summary

- [ ] Linked issue(s): `Closes #...` (or `Refs #...`)
- [ ] Checked for existing issues, active contributor notes (~7 days), and open PRs on this topic before starting (or explained why picking up a stalled/incomplete item or proposing an alternate approach)
- [ ] Scope is explicit (non-goals included when relevant); core code is focused, with larger tests, infrastructure, or documentation explained where needed
- [ ] Tooling changes use existing configuration or direct APIs where possible. For new process execution in tooling, explain why it is needed, list side effects and show both failure and success cases.
- [ ] Base branch: `develop` for features and fixes; `master` only for a maintainer hotfix, with a `Hotfix: <reason>` line in this description; docs-only is fine on `develop`
- [ ] AI assistance: this pull request was written with the help of an AI coding agent (yes / no, and which)
- [ ] In English, our shared working language (machine translation is fine)

## Validation

Paste the commands you ran and the last lines of their output (not just a tick).

- [ ] `./bin/lint.sh` passes
- [ ] `./bin/typecheck.sh` passes
- [ ] Proof that the named test (`path::test_name`) failed before and passes after this change; and the tests for the touched area still pass: `./bin/pytest.sh <path>` or `./bin/check-gfql.sh` for GFQL
- [ ] `CHANGELOG.md` has a line for this change
- [ ] For GFQL query changes: PR description and `CHANGELOG.md` include a short concrete query example showing the impacted shape

## Engines tested (GFQL changes: `graphistry/compute/`, `graphistry/tests/compute/gfql/`)

- [ ] pandas
- [ ] Polars (CPU)
- [ ] cuDF (`./bin/check-gfql.sh --cudf`)
- [ ] polars-gpu (`./bin/check-gfql.sh --polars-gpu`)
- [ ] For GPU-specific work, include focused before/after results on each affected GPU engine, device, versions, commands and skips. List any untested engines separately.
- [ ] New tests run on every engine the change can affect
- [ ] Cross-platform / version matrix noted (Python versions; RAPIDS 25.02 / 26.02 if GPU-tested)
- [ ] Conformance (`tck-gfql`): xfail-flip count stated and any missing TCK scenario noted (or "n/a")

## Performance (required for hot-path changes or added per-row/per-edge work; otherwise write "n/a")

Include before and after results for the changed case and unaffected paths. For GFQL, see the recipe in `benchmarks/gfql/README.md`. For plugins and conversions, include tiny and increasing graph sizes, warm timing spread, backend and output checks per the [plugin guide](https://github.com/graphistry/pygraphistry/blob/develop/CONTRIBUTING.md#graph-algorithm-plugins-and-conversions).

```
(paste the table here)
```

If you added a performance test that is disabled or skipped in ordinary CI, include it in this pull request so maintainers can selectively port it to the performance suite.

## Cypher Frontend CI Evidence (only when the PR touches `graphistry/compute/gfql/cypher/` or the IR; otherwise leave unchecked)

- [ ] `cypher-frontend-strict-typing (py3.12)` passed (strict typing gate)
- [ ] `cypher-frontend-differential-parity (py3.12)` passed (trust-but-verify gate)
- [ ] `cypher-frontend-ci-gates` passed (includes `test-minimal-python` sentinel)
- [ ] PR body includes links/screenshots/log snippets for any non-obvious gate evidence
