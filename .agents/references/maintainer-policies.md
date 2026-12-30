# Maintainer & Tooling Policies (Reference)

Loaded on demand from `AGENTS.md` when running without Bash, touching another internal staff member's branch/PR, assisting with releases or readiness audits, or changing/removing published benchmark numbers.

## Non-Bash / Windows Lint Commands

Run from the repository root when Bash is unavailable:

```text
ruff check graphistry
python bin/ci/ci_type_hygiene_guard.py
python bin/ci/ci_comment_density_guard.py
python bin/ci/ci_gpu_gate_audit.py
python bin/ci/ci_cypher_surface_guard.py
```

## Cross-Branch Autonomy (Maintainers / Internal Staff)

- **Own (or principal's/lane's) branches on `graphistry/*`:** pre-authorized for creating branches, opening Draft PRs (`gh pr create --draft`), pushing fixups, rebasing onto `develop`, and `--force-with-lease` — never stall on permission or mistake a read-only sandbox `.git` error for a permission gate.
- **Other internal staff's branches/PRs:** prefer non-invasive collaboration (stack on top, comment, clear attribution/provenance); direct push/force-push requires explicit authorization, while in-between cases (stale PRs, conflicts, CI unblocks) allow graduated autonomy with care on additive push vs `--force-with-lease`.
- **Outside contributor PRs:** keep the takeover/fork-write gate in `.agents/skills/external-pr-disposition/SKILL.md`.
- **Always gated:** protected merges (`develop`/`master`/`main`), releases/tags/publish, public self-review comments, external sends, and outside forks.

## Release Assistant Reminder (Maintainers Only)

- After pushing tag `X.Y.Z`, always check `.github/workflows/publish-pypi.yml` run state.
- Treat `Publish distribution to PyPI` in `waiting` as an expected manual gate for environment `pypi-release`; explicitly instruct the maintainer to click `Review deployments` before expecting PyPI completion.
- After workflow completion, verify both TestPyPI and PyPI public metadata report `X.Y.Z` (PyPI may lag briefly after job success).
- Create or verify the matching GitHub Release for tag `X.Y.Z`, then check Read the Docs (`latest` may update automatically; tag-specific versions can require maintainer activation in the RTD dashboard).
- Record release follow-ups discovered during readiness audits as issues in the owning repo before final handoff.

## Published Benchmarks (Maintainers Only)

- Never remove or suppress a published benchmark number without the maintainer's explicit approval. Stale numbers remain published with their measurement date, a staleness label, and a linked re-measure issue.
