# GFQL vs PyGraphistry Repository Boundary (Reference)

Loaded on demand from `.agents/skills/review/SKILL.md` when a PR touches `graphistry/gfql` or cross-repo GFQL packaging/docs.

Audit repository placement before approving:

| Contribution type | Canonical repo | Acceptance rule |
| --- | --- | --- |
| Thin wrapper API (`Graph`, `from_graphistry`/`to_graphistry`, `gfql()`, `get_degrees()`, re-exported AST constructors), frame/binding validation, strict `py.typed` contract | `graphistry/gfql` | Must stay a thin delegation layer with zero leaked PyGraphistry server/viz methods. |
| Exact `graphistry==V` pairing, forwarded `graphistry[<extra>]==V` extras (`polars`, `graphblas`, `igraph`, `networkx`, `networkit`), packaging/release workflows, installed-package / example / plugin / GPU smoke tests | `graphistry/gfql` | Must verify installed wheel/sdist metadata and pass `bin/check_paired_distributions.py` against `pygraphistry`. |
| Package front-door docs (`README.md`, `docs/quickstart.rst`, `DEVELOP.md`, `MAINTAINERS.md`, `CHANGELOG.md`) | `graphistry/gfql` | Keep lean and package-focused; link to shared guides on `gfql.readthedocs.io` instead of duplicating upstream prose. |
| Query semantics, Cypher parser/planner/lowering, chain/hop execution, engine adapters (`pandas`, `Polars`, `cuDF`, `polars-gpu`), indexes, algorithm plugins (`graphblas`, `igraph`, `networkx`, `networkit`, `cugraph`), `Plottable`/viz/server APIs | `graphistry/pygraphistry` | **Flag as `[BLOCKER]`** if implemented or worked around in `graphistry/gfql`; route upstream to `pygraphistry`, then add only a thin regression test or version/pin bump in `gfql`. |
| Deep GFQL user guides, language reference, algorithm docs, notebooks, connector tutorials (`docs/source/gfql/**`) | `graphistry/pygraphistry` | **Flag as `[BLOCKER]`** if forked or duplicated inside `graphistry/gfql`; edit upstream in `pygraphistry` and refresh the pinned commit in `gfql/docs/prepare.sh`. |

When a change spans both repositories, require a linked upstream `pygraphistry` PR/commit and explicit paired-distribution compatibility evidence.
