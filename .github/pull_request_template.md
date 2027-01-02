## Summary

- [ ] Linked issue(s): `Closes #...` (or `Refs #...`)
- [ ] Checked for existing issues, active contributor notes (~7 days), and open PRs on this topic before starting (or explained why picking up a stalled/incomplete item or proposing an alternate approach)
- [ ] Scope is explicit (non-goals included when relevant); core code is focused, with larger tests, infrastructure, or documentation explained where needed
- [ ] Tooling changes use existing configuration or direct APIs where possible. For new process execution in tooling, explain why it is needed, list side effects and show both failure and success cases.
- [ ] Base branch: `develop` for features and fixes; `master` only for a maintainer hotfix, with a `Hotfix: <reason>` line in this description; docs-only is fine on `develop`
- [ ] AI assistance: this pull request was written with the help of an AI coding agent (yes / no, and which)
- [ ] In English, our shared working language (machine translation is fine)

Why are you contributing? A sentence is plenty, for example using GFQL in a project or trying out agentic coding.

> _your answer (optional)_

**Standalone Lean proofs** — Under Validation, give the tested commit, Lean version, files, commands, results, warnings, elapsed time and main theorem axiom output. Explain which runtime checks are inapplicable. Leave unrun boxes unchecked.

## GPU scope (including plugins)

- [ ] CPU-only or shared change without GPU-specific behavior, or
- [ ] I ran the changed GPU path on hardware and included [evidence](https://github.com/graphistry/pygraphistry/blob/develop/docs/contributing/gfql-gpu-colab.md).

For GPU work include base and head SHAs, GPU, CUDA and package versions, commands, expected and actual results, an unaffected control, pass and skip counts, and timings for hot paths. Include how you excluded CPU fallback. Without this evidence, submit only a separate CPU fixture or reference.

## Database / connector scope (only when touching DB/connector plugins; otherwise leave unchecked)

- [ ] Does not modify database/connector plugins, or
- [ ] I ran the changed connector path end-to-end against a real database instance or official local Docker emulator and pasted the server/image version, query, and before/after output below (mocked unit tests alone are not sufficient).
- [ ] If adding a local Docker harness under `test/db/<db>/`: scoped strictly to `Dockerfile` + `README.md` only (no `.sh` scripts or `.github/workflows/**` automations).

## Validation

Paste the commands you ran and the last lines of their output (not just a tick).

- [ ] `./bin/lint.sh` passes
- [ ] `./bin/typecheck.sh` passes
- [ ] Proof that the named test (`path::test_name`) failed before and passes after this change; and the tests for the touched area still pass: `./bin/pytest.sh <path>` or `./bin/check-gfql.sh` for GFQL
- [ ] One release note in a [fragment](https://github.com/graphistry/pygraphistry/blob/develop/changelog.d/README.md) (recommended, especially for agent-assisted changes) or under `[Development]` in `CHANGELOG.md`. Released sections are unchanged.
- [ ] For GFQL query changes: PR description and release note include a short concrete query example showing the impacted shape

## Engines tested (GFQL changes: `graphistry/compute/`, `graphistry/tests/compute/gfql/`)

- [ ] pandas
- [ ] Polars (CPU)
- [ ] cuDF (`./bin/check-gfql.sh --cudf`)
- [ ] polars-gpu (`./bin/check-gfql.sh --polars-gpu`)
- [ ] New tests run on every engine the change can affect
- [ ] Cross-platform / version matrix noted (Python versions; RAPIDS 25.02 / 26.02 if GPU-tested)
- [ ] Conformance (`tck-gfql`): xfail-flip count stated and any missing TCK scenario noted (or "n/a")

## Performance (required for hot-path changes or added per-row/per-edge work; otherwise write "n/a")

Before and after on the changed case and on two paths you did not change, from the recipe in `benchmarks/gfql/README.md`:

```
(paste the table here)
```

If you added a performance test that is disabled or skipped in ordinary CI, include it in this pull request so maintainers can selectively port it to the performance suite.

## Cypher Frontend CI Evidence (only when the PR touches `graphistry/compute/gfql/cypher/` or the IR; otherwise leave unchecked)

- [ ] `cypher-frontend-strict-typing (py3.12)` passed (strict typing gate)
- [ ] `cypher-frontend-differential-parity (py3.12)` passed (trust-but-verify gate)
- [ ] `cypher-frontend-ci-gates` passed (includes `test-minimal-python` sentinel)
- [ ] PR body includes links/screenshots/log snippets for any non-obvious gate evidence
