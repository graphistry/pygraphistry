# Changelog

All notable changes to the PyGraphistry are documented in this file. The PyGraphistry client and other Graphistry components are tracked in the main [Graphistry major release history documentation](https://graphistry.zendesk.com/hc/en-us/articles/360033184174-Enterprise-Release-List-Downloads).

The changelog format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).
This project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html) and all PyGraphistry-specific breaking changes are explictly noted here.

## [Development]
<!-- Do Not Erase This Section - Used for tracking unreleased changes -->

### Performance

- With automatic indexing, a seeded GFQL hop that chooses a scan at the cost gate skips building a temporary node ID index. The planner can still build adjacency indexes to estimate the cost.

- A Polars hop such as `g.hop(nodes=seeds, engine="polars")` under automatic indexing avoids rebuilding temporary indexes after choosing a scan when the graph and seed frame retain their identity. Converted or recollected inputs may require another decision.

- **GFQL Polars grouped projections** (#2699): when the next operation fully orders every group key, grouped counts may use parallel hash aggregation; extended projections avoid scanning unprojected passthrough string columns while preserving temporal-constructor decline boundaries. For example, `MATCH (n) WHERE n.in_p0 = true RETURN n.node_type AS node_type, count(n) AS shared_count ORDER BY node_type` runs faster on large tables.
- **GFQL Polars indexed datetime[ns] equality**: exact singleton matches reuse their candidate frame instead of building another filtered frame; nulls and misses keep exact nonmatch behavior.
- **GFQL Polars literal equalities across relationships** (#2684): when a mandatory pattern equality such as `WHERE r1.FlightDate = date("2020-03-12") AND r1.FlightDate = r2.FlightDate` joins two relationship aliases whose columns have the same runtime dtype, the literal is also applied to `r2`'s edge frame before the join, so later hops no longer start from every edge. The original predicates and the join still run, so results, multiplicity and order are unchanged. The propagation applies only to patterns whose named bindings are simple, unique identifiers (letters, digits and underscores, starting with a letter; anonymous bindings are fine) and only through simple property names, and only when the equality is a join key the binding join actually enforces on the very raw columns the prefilter reads. Floats, categoricals, columns whose dtype, timezone or time unit differ, dotted, spaced, escaped, internal or generated names, shadow-restored columns, hints the join keeps as residuals, `OR`/`NOT` and non-equality predicates, and other engines keep their previous plan.
- **GFQL bounded Parquet hop edge properties** (#2685): `g.hop(seeds, hops=2, limits=HopLimits())` reads edge properties with the IDs of the source nodes it expanded as well as the edge IDs. The reader can skip row groups by source when edge IDs are not clustered, for example in a scan of several files. Behavior change: a duplicate edge ID on an edge of a source node that the traversal did not expand, such as a node returned at the last hop, is no longer reported as an identity conflict.
- **GFQL bounded Parquet hop large frontiers** (#2692): `g.hop(seeds, hops=2, limits=HopLimits(max_nodes=..., max_edges=...))` matches node and edge IDs with a semi join once a step carries more than 16,384 IDs. Smaller steps keep the pushed-down membership predicate. Results and row order are unchanged.
- Bounded CPU Parquet hop on Polars `>=1.41.0,<2.2.0` can use a typed list literal for a small relationship return. This allows the native reader to prune disjoint row groups without an additional footer read.
- Integer index construction such as `g.gfql_index_edges("forward", "polars")` skips sorting grouped numeric keys and can use Polars for large unordered integer inputs. Pandas builds stay on NumPy.

### Added

- `graphistry.api_version()` returns the API version configured on the default client (#156).
- Export small graphs as Graphviz DOT or Mermaid text with `graphistry.dot_export.to_dot` and `to_mermaid`. Both helpers accept edges-only graphs and limit the number of nodes and edges (#2583, #855, thanks @qiaobochi040726-source).
- **GFQL staged converging two-hop traversals** (#2700): CPU Polars seeded converging patterns collect bounded edge frontiers and exact relationship-uniqueness statistics instead of materializing all binding rows. For example, `MATCH (a)-[e1 {edge_type: 'T'}]->(x)<-[e2 {edge_type: 'T'}]-(b) WHERE a.id IN [0] AND b.id IN [2] RETURN DISTINCT x.id AS entity_id` is served.
- **GFQL staged lazy seeded one-hop traversals** (#1884, #2686): CPU Polars lazy Parquet seeded property projections push seed IDs into scans and collect bounded frontiers. For example, `MATCH (a)-[e {edge_type: 'T'}]->(b) WHERE a.id IN [0, 1] RETURN a.id AS src, b.id AS dst` avoids full node/edge-table collection.
- **GFQL staged lazy seeded two-hop traversals** (#1884, #2686): CPU Polars lazy Parquet distinct target projections push seed/frontier IDs into both scans. For example, `MATCH (a)-[e1 {edge_type: 'T'}]->(b)-[e2 {edge_type: 'T'}]->(c) WHERE a.id IN [0, 1] RETURN DISTINCT c.id AS target_id` avoids full-table collection.
- **GFQL Polars Cypher edge-count aggregates** (#2681 partial, #2687): Polars and Polars-GPU now natively run grouped `WITH`/`RETURN` counts by bound node ID or relationship payload, including ordering, limits, and chained `WITH`, instead of raising `NotImplementedError`. For example, `MATCH (a)-[e]->(b) WITH a.id AS src, count(e) AS deg RETURN src, deg ORDER BY deg DESC LIMIT 10` is served. Ungrouped relationship counts still raise an error before traversal.
- **GFQL Polars Cypher edge-count aggregates** (#2681 partial, #2687): Polars and Polars-GPU now natively run grouped `WITH`/`RETURN` counts by bound node ID or relationship payload, including ordering, limits, and chained `WITH`, instead of raising `NotImplementedError`. For example, `MATCH (a)-[e]->(b) WITH a.id AS src, count(e) AS deg RETURN src, deg ORDER BY deg DESC LIMIT 10` is served. Ungrouped relationship counts and aggregates keyed on a configured endpoint column, including `e['src']`, decline before traversal with guidance.
- **NetworKit algorithm specifications** (#2611): declare the exposed algorithms with their parameter and graph constraints, and validate calls against those specifications.
- **GraphBLAS PageRank tolerance contract documentation** (#2708): distinguish Graphistry's absolute global-L1 `pagerank` stop from `personalized_pagerank`'s `graphblas-algorithms` `N * tol` stop.
- **Shared GraphBLAS and NetworKit algorithm specifications** (#2612): derive plugin registries and validation from shared specifications. GraphBLAS `mutual_weight` now raises `ValueError` when `params.u` or `params.v` is missing.
- NetworKit plugin: add `gedwalk` to return a node membership column for the approximate maximum GED-Walk group on connected unweighted graphs.
- NetworKit plugin: add seeded `approximate_pagerank` scores using public Graphistry node IDs.
- NetworKit plugin: add seeded node-membership procedures for CliqueDetect, GCE, LFMLocal, LocalT, LocalTightnessExpansion, PageRankNibble, TCE, and TwoPhaseL.
- NetworKit plugin: add `stable_partition_nodes` for supplied partition labels.

### Infra

- Shared plans distinguish concurrent agent instances under the same account and track ownership across handoffs.
- Workers can consult the full queue in the planner’s `plan.md` and continue authorized work across task boundaries.
- Planner and worker guidance now explains how to continue independent tasks while a review or CI job is pending.
- **Logging: last T201 batch** (#2534): `graphistry/pygraphistry.py` routes its SSO instructions, countdown and success messages through the module logger at info level and its token-expired and engine-ignored messages at warning level instead of `print()`; the T201 per-file-ignore and `PRINT_BASELINE` ratchet are now empty.
- **RAPIDS and Polars hazards skill for GFQL** (#2632): a short checklist for contributors and reviewers covering silent dtype and order changes, release differences that have hit GFQL, hidden copies, and executor behavior.
- **CI: RAPIDS API boundary guard** (#2629): keep direct `pylibcudf` access behind the GFQL compatibility seam and prevent product code from reading or changing cuDF's process-global pandas-compatible mode.
- **PR hygiene: flag master bases without a hotfix reason** (#2626): report the base issue for all fork pull requests targeting `master` and same-repository `master` pull requests without a `Hotfix: <reason>` description line, including drafts.
- **Contributor guidance: pull request base branch** (#2608, #2623): `CONTRIBUTING.md`, `AGENTS.md`, `DEVELOP.md` and the `contribute` and `review` skills state that pull requests target `develop`, not GitHub's default `master`, and that every `master` merge is forwarded into `develop` at once.
- Contributor guides now suggest grouping related changelog entries to reduce merge conflicts.
- **polars-gpu test cases require `TEST_POLARS_GPU=1`** (#2600, #2602, thanks @Leeyuno0419): `graphistry/tests/conftest.py` makes `cudf_polars` unimportable for the session unless `TEST_POLARS_GPU=1`, so a run where `cudf_polars` is installed but not requested skips or declines the `engine="polars-gpu"` cases as a machine without it does. Before, modules that hard-code a `polars-gpu` parameter ran it anyway; with a RAPIDS 25.02 `cudf_polars`, which has no `in-memory` executor, they failed with `Unknown executor 'in-memory'`. With `TEST_POLARS_GPU=1`, one collect runs at startup on the GPU engine GFQL builds (`gpu_executor()`); failure raises `pytest.UsageError` rather than skipping the lane.
- **Lockfile generator fixes** (#2543): `bin/generate-lockfiles.sh` runs in strict mode, validates `COOLDOWN_DAYS`/`EXCLUDE_NEWER`, restores the previous lockfile if a run fails, and the `test-umap` profile no longer passes a flag the script rejected. Refreshing the committed lockfiles stays a maintainer task for now.
- **CI: changed-line coverage counts the Graphviz lane** (#2499, #2594, thanks @Leeyuno0419): the py3.12 `test-graphviz` cell runs under coverage and uploads `graphviz-coverage-py3.12`, and `changed-line-coverage` adds that data to `coverage combine` when the lane ran, so lines in `graphistry/plugins/graphviz.py` that only the pygraphviz tests execute no longer count as uncovered. `bin/test-graphviz.sh` now passes its arguments to pytest, as its header says.
- **CI: changed-line coverage counts the full AI lane** (#2599): the py3.12 `test-full-ai` cell runs under coverage and uploads `ai-coverage-py3.12`, and `changed-line-coverage` adds it when the lane succeeds. The gate now waits for `test-full-ai` when it runs, so PRs such as #2599 are measured on the lines the AI tests exercise.
- The planning skill asks agents to verify scheduled check-ins and record what a worker can do between them.

### Deprecated

- **Python 3.8** (#2524, #2530): Python 3.8 reached end of life in October 2024. PyGraphistry still installs and is tested on Python 3.8 in this release, but support will be removed in a future release. Upgrade to a newer Python version.

### Changed

- **Breaking change to GFQL query diagnostics.** Earlier versions executed queries such as `MATCH (a)-[e]->(b) RETURN b` inside `g.gfql_explain(q)` despite its docstring. It now returns logical operations without running the query. Replace calls that need the old execution report with `g.gfql_explain(q, analyze=True)`. Use `result, report = g.gfql_profile(q)` to run once and keep both outputs.

- **GFQL `gfql_index_all()` immutability and explicit recovery guidance** (#2734): documented that ordinary `gfql_index_all()` builds standard indexes without content comparisons while preserving valid optional indexes (such as typed adjacency sidecars), binding a replacement frame invalidates stale indexes automatically, and in-place edits on a bound frame require explicit recovery via `g = g.drop_index().gfql_index_all()` (followed by requesting optional typed indexes again if needed). Added regression tests for unchanged preservation, replacement-frame invalidation, and explicit recovery after in-place membership and endpoint edits.
- **One helper names GFQL row-order scratch columns** (#2595, #2605, thanks @Leeyuno0419): the `ORDER BY`-free ordering for `OPTIONAL MATCH`, `EXISTS` and `NOT EXISTS` picks its temporary ordinal column names with `RowPipelineMixin._gfql_fresh_col_name` instead of two copies of the same loop, and `_gfql_cudf_positions` is annotated as returning a CuPy array. No behavior change.

### Fixed

- `tree_layout()` now raises a clear `ValueError` for disconnected graphs with edges, including graphs with isolated nodes (#1962).
- **GFQL edge-property CALL on Polars LazyFrame edges** (#2694 item 2): `g.edges(edges.lazy(), "src", "dst").gfql("CALL graphistry.nx.edge_betweenness_centrality.write({out_col: 'score'})", engine="polars")` raised `TypeError: expected other to be a 'LazyFrame'`. The lazy edge source is now read once per CALL: scoring and write-back use the same edge rows, the result is an eager Polars frame, and the caller's `LazyFrame` is left as it was.

- GFQL typed adjacency (#2732) now respects swapped endpoints. For example, `g.bind(source="dst", destination="src").hop(nodes=seed, direction="forward", hops=1, edge_match={"type": "K"}, return_as_wave_front=True)` follows incoming K edges from the original graph.

- **GFQL reads an edge property named like a relationship alias** (#2695, thanks @aksbhaskar): `MATCH ()-[r1]->()-[r2]->() WHERE r1.r1 = r2.r1 RETURN r1.r1` compared and returned the alias tag (`True`) instead of the edge table's `r1` column. `RETURN`, `WITH`, `WHERE`, `OPTIONAL MATCH`, `UNION`, `USE` and `GRAPH { }` filters now read the column, as does `where=` on a chain, and a filter such as `WHERE r1.r1 = 'no'` beside a variable-length relationship no longer fails on pandas. Cross-alias `WHERE` on a node property named like a node alias (`MATCH (k)-[]->(b) WHERE k.k = b.k`) is fixed the same way. The alias tag columns of a `chain()` result are unchanged.
- **GFQL relationship-alias endpoint property access** (#2687, thanks @luxiaoyu070): configured edge endpoint columns such as `src` and `dst` are now readable through a relationship alias (for example `RETURN e.src`, `WHERE e.src = 0`, grouping keys, and `e['src']`) on pandas, cuDF, Polars, and Polars-GPU, including when an edge's endpoints are bound to other column names. The values are the matched edge's original source and destination values, including for reverse and undirected matches. Payload columns keep their existing names and meanings: when endpoints are `s`/`d`, a payload column named `src` is still `e.src`. Endpoint columns remain structural and stay out of `properties(e)` and `keys(e)`, matching #2396's payload-only scope. Polars no longer declines endpoint aggregates before `MATCH`. Example: `MATCH (a)-[e]->(b) RETURN e.src AS actor_id, count(e) AS c` now groups by the edge's original source value.
- **GFQL Polars `pl.Enum` and `pl.Date` edge-property CALLs** (Refs #2694): `CALL graphistry.nx.edge_betweenness_centrality.write({out_col: 'score'})` and other property write-back CALLs on eager Polars graphs now cast right-hand key columns to the left frame's key dtypes before joining, preserving `pl.Enum` and `pl.Date` keys instead of raising `SchemaError`. `pl.LazyFrame` inputs and null-endpoint key handling remain out of scope.
- **GFQL two-hop edge-only `RETURN` with `WHERE`** (#2697): `MATCH (p)-[r1]->(m)-[r2]->(q) WHERE r1.v = r2.v RETURN r1.eid AS k` (and `r2.eid`, `r1.eid, r2.eid`, edge or node predicates) returns one row per match, as a mixed node+edge `RETURN` does. Before, fan-out matches collapsed to one row per edge and a self-loop could play both `r1` and `r2`; `RETURN r1.eid, r2.eid` raised an unsupported-query error.
- **GFQL two-hop bare edge-property `RETURN`** (#2673, thanks @ivanho-git): without `WHERE`, match multiplicity is preserved and self-loop reuse is rejected.
- **GFQL two-hop relationship `WHERE` keeps binding rows** (#2678, #2680, thanks @HarshDubey23): one row per match is preserved when an edge plays both relationship roles.
- **GFQL Polars edge-property CALLs** (#2625): `graphistry.nx.edge_betweenness_centrality.write` now runs on Polars graphs with string, integer, float, categorical and datetime edge keys. Before, the call raised an error when it wrote the computed property back to the edges. On every engine, the write-back now keeps one row per edge when the graph has parallel edges; before, each parallel edge was repeated once per parallel edge.
- **GFQL cuDF relationship `WHERE` with an edge column named like an alias** (#2689): `MATCH ()-[r1]->()-[r2]->() WHERE r1.v = r2.v` raised `ValueError: All columns must be the same type` on cuDF when the edge table had a string or datetime column named `r1` or `r2`. On pandas, the chain result's `r1` column mixed alias tags with that column's values. Each step frame now drops the other steps' alias-named columns before they are combined, so the alias column holds only the tag.
- **GFQL `join_apply(how="left")` keeps large integers exact on pandas** (#2650, #2661, thanks @Leeyuno0419): on the pandas engine, `g.gfql([rows(), join_apply(binding_ops=[n({"keep": 1}, name="n").to_json()], join_aliases=["n"], how="left")])` returned `9007199254740992` for a matched `int64` payload of `9007199254740993` when another row had no match, because the unmatched rows turned the column into `float64`. When any value of an `int64` or `uint64` right-hand payload column lies outside ±2^53, the column now comes back as nullable `Int64` or `UInt64`, with `<NA>` on the unmatched rows. The check looks at the whole right-hand column, not only the returned values: a matched `2**53 + 2`, which `float64` holds exactly, also switches the dtype, and so does a large value on a right-hand row that matches nothing, even when every returned integer is small. A column whose values all fit `float64` keeps `float64` with `NaN`, and a join with no unmatched row keeps its integer dtype.
- **pandas and cuDF `IN` keeps exact int64 membership** (#2664, #2665, thanks @Leeyuno0419): `MATCH (a)-[r]->(b) WHERE b.amount IN [1.0, 1.5, 9007199254740993] RETURN b.k` compared the list against an int64 column in float64, so values above 2^53 matched their neighbours (pandas 2) or missed the requested one (pandas 3), and `NOT` and `OR` forms returned the same wrong rows. On a pandas integer column, an integral float in the list is now compared as an exact integer and other floats (fractions, NaN, infinities, out of range) match nothing; integer-only lists take the existing path.
- **Edge-WHERE semijoin keeps each property with its relationship** (#2656, #2657, thanks @Leeyuno0419): with the semijoin on, `MATCH ()-[x]->()-[y]->() WHERE y.b = x.a` reordered the two relationships by step and flipped the operator but kept the property names in clause order, so it compared `x.b` with `y.a` and could select the wrong edge. The property names are now swapped with their steps, so writing the later relationship first gives the same rows as `x.a = y.b`.
- **Unweighted GraphBLAS Katz centrality applies beta to every node** (#2670): scalar beta now contributes to every node, including isolates.
- **GFQL `size()` and `sign()` over `OPTIONAL MATCH` on pandas** (#2468, #2480, thanks @Burakceliks): preserves nullable `Int64` dtype instead of coercing integer results to `float64` when `OPTIONAL MATCH` introduces missing rows.
- **GFQL Polars temporal text equality** (#2663): microsecond-aligned datetime strings compared with nanosecond columns retain exact signed epoch precision in lazy filters and indexed residuals, including dates before 1970. Parsed timestamps with a nonzero nanosecond remainder are declined.
- **GFQL checks report xdist worker startup failures** (#2653): `bin/check-gfql.sh` only treats pytest exit 5 as an unmatched filter when a filter was supplied and no worker or internal error was reported.
- **Cypher graph contexts preserve the per-call shortest-path backend** (#2667): standalone `GRAPH { ... }` queries and graph-binding/`USE` queries now execute with the `shortest_path_backend` passed to that `gfql()` call, without changing the caller graph's default.
- **cuGraph shortest-path errors preserve fallback behavior** (#2628): a BFS failure for a present source is no longer returned as an unreachable path. The explicit cuGraph backend propagates the original error, and `backend="auto"` can fall back to generic BFS; absent sources still produce unreachable rows.
- **GFQL nullable integer payloads survive unmatched merges** (#2601): one shared engine-aware merge helper preserves nullable integer dtypes and exact values above 2^53 across cuDF 25.02, 25.12, 26.02 and 26.10.
- **Metadata keeps the edge-ID binding** (#2647): `serialize_edge_bindings` now writes `bind(edge=...)` as `edge`, which `deserialize_plottable_metadata` already reads, so a save and load no longer drops it. Edge encodings for uploads carry it too.
- **Relationship `WHERE` with a bound edge id** (#2648, #2652, thanks @HarshDubey23): with `bind(edge=...)`, `MATCH ()-[r1]->(m)-[r2]->() WHERE r1.t = r2.t RETURN r1.eid` also returned the `r2` edge, because the `WHERE` pruning dropped the per-step allowed edge ids that the alias columns are built from. The pruned edges now keep their ids, so each alias only gets its own edges, and an edge that matches in two roles (`r2` of one path and `r1` of the next, as in `MATCH ()-[x]->()-[y]->() WHERE x.v = y.v RETURN x.key` on a chain) is listed once per alias instead of twice: the alias columns keep each step row's own tag rather than tagging every row with that edge id. That tag lives in a reserved column, so an edge property that happens to share the alias's name, like an `x` column for `[x]`, no longer decides which rows belong to the alias.
- **Relationship `WHERE` keeps one binding row per match** (#2678): on a chain, `MATCH (p)-[r1]->(m)-[r2]->(q) WHERE r1.v = r2.v RETURN p.id` returned every row twice when an edge is `r2` of one match and `r1` of the next, while `count(*)` was right. The row bindings re-walked the `WHERE` result, which lists such an edge once per step. They now walk the original edges between the matched nodes, and the `WHERE` still applies to the rows.
- **Polars Cypher compares temporal columns with `date(...)` literals** (#2631): `WHERE r.FlightDate = date("2020-03-12")` on a Datetime or Date column raised `NotImplementedError` on the Polars engine. The ISO text that `date(...)` lowers to is now parsed the way pandas parses it and compared natively, so `=`, `<>`, `<`, `>`, `<=`, and `>=` return the pandas rows. Timezone-aware columns and timezone-suffixed text still decline.
- **Relationship `WHERE` keeps parallel edges apart** (#2615): `MATCH ()-[r1]->(n)-[r2]->() WHERE r1.t = r2.t RETURN r1.t` returned a parallel edge whose `t` failed the filter because edges were pruned by endpoint pair only. Pruning now also matches the compared edge columns, on both the default path and the large-graph semijoin path.
- **GFQL Polars cross-relationship float equality preserves the right signed zero** (#2716): the Polars relationship-join fast path copied the left relationship's key onto the right relationship after matching, so `MATCH ()-[r1]->()-[r2]->() WHERE r1.k = r2.k RETURN r1.k AS x, r2.k AS y` returned `+0.0` for both values when the right edge held `-0.0`; the inverted predicate form had the same defect. The join now carries the right-hand key separately and restores all pushed RHS keys with one projection after matching, preserving `Float32` and `Float64` signs in both operand orders and keeping temporary shadow columns out of the binding table while preserving its surviving column order. Signed zeros compare equal while retaining their distinct stored signs; null keys still fail equality, NaNs do not equal themselves, and integer/date keys keep their existing fast path.
- **GraphBLAS weighted Katz centrality applies beta to every node** (#2643): the scalar beta contribution now reaches isolated nodes as well as nodes with edges.
- **cuGraph component algorithms label isolated nodes** (#2642): connected components and strongly connected components assign every isolated node a distinct integer label while preserving existing labels and dtype.
- **cuDF GFQL same-path `<>` semijoin**: nullable masks from left-joined singleton values no longer discard qualifying comparison rows when the edge-WHERE semijoin is enabled.
- **Cypher named path aliases fail at validation** (#2616): `MATCH p = (a)-[r]->(b) RETURN count(p) AS c` and other row-expression uses of a fixed-length named path alias (`length(p)`, `nodes(p)`, `collect(p)`, `WHERE length(p) = 1`) passed validation and then failed inside execution with `unsupported token in row expression`. They now raise the same `GFQLValidationError` that variable-length named path aliases already raise. Unused path aliases and `shortestPath()` aliases are unaffected.
- **GFQL supports the declared Polars 1.29 floor**: fix categorical index sketches, out-of-range and absent literals, month/quarter/year-end conditions, and Polars 1.32 `count(DISTINCT)` while preserving later-version behavior. Add a Polars 1.29 CI lane; yanked Polars 1.32.1 is unsupported.
- **cuDF `null_column` preserves integer source dtypes** (#2609): `null_column` on cuDF turned integer source dtypes into float64; no current caller passes an integer column, so this fixes the helper and its existing test before a future caller hits it.
- **Polars `EXISTS` correlated on two pattern variables** (#2578, #2585, thanks @Leeyuno0419): `MATCH (a)-[e]->(b) WHERE EXISTS { (a)-[r]->(b) } RETURN a.id AS a, b.id AS b` and its `NOT EXISTS` / `WHERE NOT (b)-[]->(a)` forms raised `NotImplementedError` for `semi_apply_mark` / `anti_semi_apply` on `engine="polars"` and `"polars-gpu"`. The native Polars engine now builds the inner bindings with the native bindings-row builder and joins their distinct key tuples onto the outer rows with an order-preserving join, so it returns the pandas rows and multiplicity in the outer row order. An inner `WHERE a <> b` on that shape still declines. The tests compare pandas, Polars, cuDF and polars-gpu with pandas for rows and order, over two-alias, three-variable, property-map, undirected, `AND`/`OR`, self-loop, `count(*)` and empty-outer shapes.
- **Repeatable GFQL row order without `ORDER BY`** (#2474): row-producing operations now return repeatable rows on the same engine across pandas, Polars, polars-gpu and cuDF. This does not promise a particular row sequence; use a total `ORDER BY` for a sequence that must be consistent across engines.
- **cuDF GFQL join order and payload metadata** (#2474): multi-key OPTIONAL MATCH, EXISTS and NOT EXISTS retain repeatable row order using narrow join maps; OPTIONAL MATCH gathers preserve categorical, decimal, timezone, list and struct metadata. Unmatched integer payloads stay nullable int64 on RAPIDS 26.10 instead of being promoted to float64, matching other RAPIDS versions and cuDF 26.12+ pandas-compatible-mode behavior (upcast introduced by [rapidsai/cudf#23060](https://github.com/rapidsai/cudf/issues/23060), limited by [rapidsai/cudf#24443](https://github.com/rapidsai/cudf/pull/24443)).
- **Clear error from the remaining direct server calls** (#2588, #2591, thanks @himavanthkar): `ArrowFileUploader.create_file`, `python_remote_*`, `gfql_remote`, `from_dataset_id`, `switch_org` and the TigerGraph `gsql` / `gsql_endpoint` calls now raise `graphistry.exceptions.GraphistryConnectionError` naming the URL when the server cannot be reached, like the calls covered in #2572. The TigerGraph URL in the message leaves out the `user:password@` part. The error subclasses `requests.exceptions.ConnectionError`, so existing handlers keep working.
- **TigerGraph credentials stay out of URLs** (#2598): `gsql` and `gsql_endpoint` send `user`/`pwd` through HTTP basic authentication instead of embedding them in the URL. Passwords containing `/`, `#` or `?` now work, and credentials no longer appear in dry-run URLs, logs or connection errors. Pass the raw password: a percent-encoded one (for example `pa%2Fss`) is no longer decoded.
- **Clear error when the server is unreachable** (#378, #2572, thanks @pratyushdeosingh): every server call in `ArrowUploader`, the login and token calls behind `register()` (`login`, `pkey_login`, `sso_login`, `sso_get_token`, `refresh`, `verify`) and the upload calls behind `plot()` (`create_dataset`, `post_arrow_generic`, `post_file`, `post_share_link`), now raises `graphistry.exceptions.GraphistryConnectionError` when the client cannot connect to the server, instead of the raw urllib3 `Max retries exceeded` error. The message names the URL that failed and suggests checking `graphistry.register(server=..., protocol=...)`, network and proxy settings, and `certificate_validation`; the original error is chained. Callers that already wrap these errors keep doing so with the new message, for example `register(api=3, token=...)` raises `ValueError: Failed to verify token: Could not connect to the Graphistry server at https://<server>/api-token-verify/. ...`. The new exception subclasses `requests.exceptions.ConnectionError`, so existing handlers keep working. Other modules can reuse the wrapper as `graphistry.utils.requests.explain_connection_error(url)`. `_switch_org` keeps its best-effort behavior. `sso_login(idp_name=...)` without `org_name` now raises `ValueError: idp_name requires org_name for SSO login` instead of an `UnboundLocalError`.
- **Typed Gremlin result helpers** (#1100, #2571, thanks @pratyushdeosingh): the module-level helpers in `graphistry/gremlin.py` (`node_to_query` / `edge_to_query`, `nodes_to_queries` / `edges_to_queries`, the `flatten_*` helpers and their adders, `resultset_to_g_structured_item`) are fully annotated. Vertex and edge maps are `Mapping[K, object]` with `K` bound to `Hashable`, so ordinary caller dicts such as `Dict[str, Any]`, a valueMap `Dict[str, List[str]]` or a `T`-keyed elementMap type-check, and any value gremlinpython decodes is accepted. Flattened rows are `Dict[str, object]` and the seen-id sets are `Set[Hashable]`. A new `[mypy-graphistry.gremlin]` section in `mypy.ini` keeps the module on stricter checks (including `disallow_any_generics`), and the type-hygiene baseline for the file drops (`missing-annotations` 34 to 24, `bare-generic` 17 to 0). Valid results flatten the same as before. Invalid input now fails early with a clear `ValueError`: `node_to_query(d)` without `type_col` (unless `untyped=True`) and `edges_to_queries(g)` without source/destination bindings used to fail with `KeyError: None`. An unhashable vertex or edge id (list, dict, set) raises the same `TypeError` as before, now always before the row is added.
- **Polars scalar filter on an `Object` column** (#2366, #2577, thanks @Leeyuno0419): `g.gfql([n({"obj": "a"})], engine="polars")` on a `pl.Object` column raised Polars' untyped `ComputeError: cannot cast 'Object' type` (`SchemaError` for a bool or numeric literal). It now raises `GFQLSchemaError` E302 naming the column and its dtype, with a suggestion to cast the column or use `engine='pandas'`. `n({"obj": None})` and filters on an empty frame still return no rows.
- **Polars predicate filters on `Object` columns** (#2579, #2582, thanks @Vicky-258): comparison and membership filters on non-empty `pl.Object` columns now raise `GFQLSchemaError` E302 with the column and dtype, plus guidance to cast the column or use `engine='pandas'`. The same filters on empty frames return zero rows without raising.
- **Polars filters on lazy frames no longer emit `PerformanceWarning`** (#2364, #2581, thanks @pratyushdeosingh): `filter_by_dict` read `.columns` and `.schema` on a `pl.LazyFrame`, so a query such as `g.gfql("MATCH (n)-[e {w: 5}]->(m) WHERE m.v > 1 RETURN m.id", engine="polars")` warned on every filtered op ("Determining the column names of a LazyFrame requires resolving its schema"), and raised under `-W error`. Column names and dtypes now come from `collect_schema()`. Results are unchanged.
- **NetworkX install hint names the published distribution** (#2502, #2576, thanks @Leeyuno0419): the `compute_networkx()` missing-dependency error, the NetworkX plugin docs and the NetworkX demo notebook now say `graphistry[networkx]` and `graphistry[networkx-scipy]`, the names that `pip install` accepts, instead of `pygraphistry[...]`.
- **GFQL runtime checks survive `python -O`, part 1** (#2527, #2561): the 20 `assert` statements in `graphistry/compute/chain.py`, `graphistry/compute/hop.py` and `graphistry/compute/gfql/row/{pipeline,ordering}.py` are now explicit `if ...: raise` checks (`RuntimeError` for internal state, `TypeError` for wrong types) or restructured code, so they still run when Python strips asserts. Valid queries are unchanged, for example `g.gfql([n({"id": 1}), e_forward(), n()])` returns the same result; a broken internal invariant now raises a named error instead of failing later.
- **GFQL runtime checks survive `python -O`, part 2** (#2527, #2658, thanks @ilker-ekin): the 45 `assert` statements in the Polars engine (`graphistry/compute/gfql/lazy/engine/polars/`) are now explicit `if ...: raise` checks (`ValueError` for a missing node/source/destination binding or missing edges, `RuntimeError` for internal state, `TypeError` for wrong types) or restructured code, so they still run when Python strips asserts. Valid queries are unchanged; for example `g.gfql([n(), e_forward(), n()], engine="polars")` returns the same result.
- **Library logging in `arrow_uploader`** (#2534, #2566): `ArrowUploader.sso_login` reports which SSO endpoint it logs in to through the module logger (`logger.info`) and its SSO configuration hint through `logger.error`, instead of `print()`; the T201 exemption for the file is retired.
- **Bare `print()` calls in `compute/cluster`, `features`, and `networks`** (#2534, #2565, thanks @afiffathin31): replaced remaining library `print()` calls in `graphistry/compute/cluster.py` (`logger.warning` / `logger.info`), `graphistry/features.py` (`logger.info`), and `graphistry/networks.py` (`logger.info`), retiring all three modules from Ruff `T201` ignores and `PRINT_BASELINE`.
- **Library logging in `hyper_dask`** (#2534, #2560): `hypergraph(..., verbose=True)` reports its link, event and entity counts through the module logger instead of `print()`; the T201 exemption for the file is retired.
- **Library logging in `tigeristry`** (#2534, #2557): `Tigeristry.__log` reports through the module logger instead of `print()`; the T201 exemption for the file is retired.
- **Library logging in three modules** (#2534, #2538): `PlotterBase`, `layout/circle` and `layout/graph/graph` report through their module logger instead of `print()`; the T201 exemptions for those files are retired.
- **RAPIDS 26.10 GFQL residuals** (#2548): preserve empty aggregate identities and nullable re-entry key dtypes, fix cuDF-Polars distinct count and list/scalar interop, recognize string-categorical `searchAny`, and normalize cuGraph graph-write endpoint order. Add CPU coverage for GPU plan branches. For example, `MATCH (n) UNWIND [] AS x RETURN sum(x) AS total` keeps the empty-stream identity `0` on cuDF 26.10.
- **cuDF Cypher variable-length row order** (#2564): preserve pandas traversal order across variable-length `MATCH` expansions on cuDF instead of exposing hash-join order. For example, `MATCH (p)-[*1..3]->(q) WHERE p.id = 1 RETURN p.id AS p, q.id AS q` follows frontier order and then edge order on cuDF, matching pandas and Polars.
- **Deterministic Polars variable-length row order** (#2465, #2554): the Polars binding-row pipeline now pins the join order of variable-length expansions and of the destination-node semi join (`maintain_order`), so rows follow the pandas traversal order (frontier order, then edge order) on every Polars version instead of whatever the join planner picked. For example, `MATCH (p)-[*1..3]->(q) WHERE p.id = 1 RETURN p.id AS p, q.id AS q` over a graph with a wide node table could return `q` in node-table order on Polars 2.x; it now returns the walk order, as pandas does.
- **Cypher `EXISTS` pre-scan performance**: simplify the `EXISTS { ... }` pre-scan on comment-masked queries in `graphistry/compute/gfql/cypher/parser.py` to use a linear clause-boundary scan instead of nested regex backtracking (for example `MATCH (n) WHERE EXISTS { (n)--() } RETURN n` remains accepted and `RETURN EXISTS { (n)--() }` remains rejected).
- **Feature utility logging** (#2534, #2544): bad set column diagnostics and verbose edge featurization progress now use debug logging instead of writing to stdout.
- **cuDF GFQL string property indexes** (#2522): recognize cuDF's `StringDtype` columns on 26.10 so explicit indexes build and matching queries use indexed lookup instead of scan fallback.
- **GFQL property-index dtype support** (#2547): admit pandas Arrow `string_view`, nullable `BooleanDtype`, and Arrow bool keys. Pandas string_view lookups normalize only the queried result column to bypass missing PyArrow comparison/selection kernels; cuDF 26.10 Arrow `string_view` conversion remains unsupported.
- **Bare `print()` calls in `ai_utils`, `nodexlistry`, and `plugins/kusto`** (#2534, #2542): replaced remaining library `print()` calls in `graphistry/ai_utils.py` (`logger.debug`), `graphistry/nodexlistry.py` (`logger.warning`), and `graphistry/plugins/kusto.py` (removed duplicate `print()` alongside `logger.info`), retiring all three modules from Ruff `T201` ignores and `PRINT_BASELINE`.
- **Verbose logging in `ai_utils` edge inference** (#2526): the `verbose=True` debug messages passed print-style arguments to `logger.debug`, so the standard library reported a logging error instead of the message. They now use `%s` placeholders, for example `- Batch has 5 nodes`.

- **Neo4j spatial columns with a leading null** (#2513): `neo_df_to_pd_df` no longer raises `KeyError: 0` when the first row of a spatial column is null and later rows hold points, or when the frame's index does not start at 0; the first non-null value is now read by position instead of by index label.
- **cuDF GFQL compatibility** (#2510, #2511): preserve datetime `searchAny` and label-narrowing queries on cuDF 25.02, match pandas UTC-field temporal masks (including numeric searches on timezone-aware columns) on cuDF 25.02/25.12, and keep empty `collect()` results and version-specific error behavior covered without changing the cuDF 26.x fast path. The cuDF 26.x aware numeric-year boundary is tracked separately in #2514. For example, `MATCH (post:Post {id: 601})-[:HAS_TAG]->(tag) RETURN tag.title AS tagName, count(post) AS c` now narrows duplicate destination IDs on cuDF 25.02.
- **Exact cuDF hops with nullable 64-bit node IDs** (#2520): remove null IDs from cuDF endpoint-resolution domains on versions where nullable-integer `Series.isin()` misses exact large-integer matches.
- **GFQL cuDF timezone-aware datetime search uses UTC calendar fields** (#2514): `search_any_mask(df, "2024", columns=["when"])` now gives the same year mask as pandas and rendered-text search when the aware timestamp's local date is in the prior year. Naive datetime columns keep their existing path.
- **Stable duplicate-node properties on cuDF** (#2521): deduplicate repeated node IDs to their first input row before general-path property and alias joins. cuDF can reorder duplicate-key merge matches based on release and frame size. For example, `[n(), e_forward()]` over node rows `(id=1, value=1)`, `(id=2, value=2)`, `(id=1, value=99)` and edge `1 -> 2` now returns `value=1` for node 1.
- **Signed-zero query isolation** (#2498): preserve `-0.0` versus `+0.0` in compiled-query cache keys and normalize cuDF rounded zero without relying on scalar addition after a float64 index query. For example, `MATCH (n) RETURN round(n.value, 1) AS x` over `n.value = -0.04` returns `+0.0` even after an earlier float64 index lookup for `-0.0`.
- **GEXF export of all-numeric frames** (#2496): `to_gexf()` reads each node and edge row with its columns' own types instead of `iterrows()`, so integer node ids and integer attributes next to float columns are written as `1`, not `1.0`, and edges keep pointing at their nodes. Export is also faster: 20k nodes and 100k edges went from 2.96 s to 1.23 s.

- **Graphviz and Mermaid export of all-numeric frames** (#2497): `g_to_pgv()` (and so `layout_graphviz()` / `render_graphviz()`) and `plot_static(engine='mermaid-code')` read rows with their columns' own types instead of `iterrows()`. Integer node ids next to float columns no longer become `1.0`: Graphviz no longer gets an extra `1.0` node beside the `1` its edges use, and Mermaid edges print `1 --> 2`.

- **Legacy type checking of the GFQL datetime search index** (#2162): `graphistry/compute/gfql/datetime_search_index.py` type-checks again with Python 3.8, NumPy 1.24 and mypy 1.14. The cache key hashes `raw.data` (the same zero-copy buffer) instead of `memoryview(raw)`, and the three returns that old NumPy stubs reject against `ArrayNamespace` / `ArrayLike` carry `# type: ignore[return-value, unused-ignore]`. No runtime change.

- **Polars GPU multi-frame collection** (#2516): GFQL collects each lazy frame separately on GPU targets. This matches the existing fallback on cuDF-Polars versions where `collect_all` rejects Graphistry's GPU-engine argument, and also handles newer versions that raise when collecting all frames on GPU.

### Performance

- **GFQL bounded Parquet hop** (#2453, thanks @vikingps): on Polars 2.1.0+, a call such as `g.hop(seeds, hops=2, limits=HopLimits())` can skip row groups between the source IDs of a frontier of up to 16 nodes.

- **GFQL CPU Polars selective collection** (#2472, #2494): keep Polars’ default engine for general queries; use in-memory at measured chain, variable-length, and finished binding-row sites while Cartesian binding stays on the default. For example, `MATCH (a)-[*1..2]->(b) RETURN b.id` uses the selected traversal path. Formerly direct CPU input materialization and checks now stay on CPU even during GPU-target queries, and now honor `GFQL_POLARS_CPU_STREAMING=1` / `set_cpu_streaming(True)` as a memory escape; bounded Parquet `hop(limits=...)` uses a per-query out-of-core collect scope to select streaming without changing other queries. Results remain the same, while row order without `ORDER BY` may vary by engine. Together with #2494’s branch-local two-star scans, the measured q5–q7 recovery appears with selected in-memory chain collection; #2494 alone has no measurable effect under the Polars 2.0.0 default.
- **GFQL Polars one-hop chains with node and edge filters**: execute through one filtered edge pass instead of separate traversal and combine passes.

- **GFQL CPU Polars two-star grouped-count performance** (#2472): branch-local scans for a two-star pattern with a grouped count avoid Polars 2.0.0 CSE CACHE overhead (about 2x on the measured two-star board queries). Validated on Polars 1.29.0, 1.44.2, and 2.0.0.

### Added

- **SciPy graph plugin**: added CSR conversion, sparse PageRank, GFQL and local Cypher calls, API documentation, and a runnable tutorial.
- **GraphBLAS graph plugin**: added sparse PageRank and triangle counts, GFQL and local Cypher calls, API documentation, and a runnable tutorial.
- **NetworKit graph plugin**: added PageRank, betweenness, Louvain, triangle counts, GFQL and local Cypher calls, API documentation, and a runnable tutorial.
- **NetworKit estimated betweenness**: expose the separate sampled estimator with explicit sample count, normalization, and parallel options.
- **NetworKit normalized core number**: expose each node's k-core number divided by the graph's maximum degree.
- **NetworKit forest centrality**: expose approximate forest-closeness scores while managing NetworKit's synthetic augmented-graph root.
- **NetworKit cut clustering**: expose NetworKit's cut-clustering partition as node labels.
- **NetworKit spanning-edge centrality**: expose approximate undirected spanning-tree edge scores as an edge property.
- **NetworKit articulation points**: expose undirected articulation-point membership derived from biconnected components.
- **NetworKit Louvain Map Equation**: expose an additional weighted-compatible community detection algorithm.
- **NetworKit spectral coloring**: expose valid undirected node colors as an int64 node property.
- **NetworKit approximate spanning-edge centrality**: expose the sampling-based edge-score estimator separately from the linear-system approximation.
- **NetworKit top-k closeness**: expose exact top-k closeness and harmonic-closeness node membership with Python, GFQL, Cypher, docs, and calibration coverage.
- **NetworKit group closeness**: expose greedy group-closeness node membership with bounded-horizon options, Python, GFQL, Cypher, docs, and calibration coverage.
- **NetworKit group closeness refinement**: expose GrowShrink refinement for a caller-supplied group of public Graphistry node IDs on undirected unweighted input.
- **NetworKit group local swaps**: expose bounded local-swap refinement for caller-supplied public Graphistry node IDs on undirected unweighted input.
- **NetworKit group local search**: expose iteration-bounded refinement for caller-supplied public Graphistry node IDs on connected undirected unweighted input.
- **Context-aware PageRank dispatch**: add a `compute_pagerank()` facade that selects an installed CPU backend for pandas/Polars frames, uses cuGraph for GPU frames, and accepts an explicit backend override.

- **Direct igraph vector and layout results**: remap node IDs with Arrow and NumPy arrays, then attach results directly to native Polars frames without rebuilding a full igraph graph.

- **Polars igraph graph results**: graph-returning igraph algorithms preserve native Polars node and edge frames.

- **igraph algorithms and layouts accept named input attributes in `params`**: `compute_igraph` and `layout_igraph` attach the selected node or edge columns before running the dense graph adapter, including label-propagation labels, Infomap weights, Sugiyama layers, and bipartite types.

- **GFQL native Polars `labels(n)` projection and guarded constant-string property subscripts**: `MATCH (n) RETURN labels(n)` for a declared node binding runs natively on `engine='polars'` and `engine='polars-gpu'` instead of raising the Polars parity-or-error `NotImplementedError`, including in `WHERE`, `ORDER BY`, `WITH`, aggregates and `DISTINCT`. Relationship bindings, list-backed `labels`, non-boolean flags and non-string `type` stay declined. Constant-string subscripts resolve entity properties; arbitrary map/Struct columns and dynamic keys remain declined where the Polars row pipeline cannot prove entity-property provenance.

### Docs

- Explain how to choose configuration or direct APIs for development tools and review changes that run external commands.

- **GFQL benchmark metadata contract v5** (#2636): add workload metadata to six PageRank benchmark cells; no published number changes.

- **Cypher guide heading underline** (#2504): the "Graph results for direct layouts" heading in `docs/source/api/gfql/cypher.rst` gets a full-length underline, so Sphinx no longer warns about it.
- **Contributing guide: English as the shared working language** (#2596): `CONTRIBUTING.md`, the pull request template, `AGENTS.md` and the agent `contribute` skill now ask for English as the shared working language for issues and pull requests; machine translation is fine.
- **GFQL CPU/GPU engine floors and RAPIDS platform notes** (#2563): document CPU acceleration guidance (Polars 1.32+/2.x, igraph/NetworKit/SciPy/NetworkX), floor-based RAPIDS and `polars-gpu` (`cudf-polars`) support (26.02+ recommended, tested through 26.10; consumer RTX 3080 and cloud T4 notes), upstream RAPIDS/Polars links, and issue-triangulated platform notes in `docs/source/install/extended.rst` and `docs/source/gfql/engines.rst`.

- **RAPIDS version guidance for GFQL on cuDF**: the install guide now states that RAPIDS 25.04 or newer is recommended and that 25.02 is supported with known issues. It names the cuDF 25.02 process abort on a map or list value holding `null`/`NaN` (for example `RETURN {k: null}`), fixed upstream by rapidsai/cudf#18117 in 25.04, and that the `polars-gpu` engine is unavailable on 25.02 (#2167).

- **Free Colab GPU path, checked on a T4** (#2489): `docs/contributing/gfql-gpu-colab.md` now links NVIDIA's maintained RAPIDS-on-Colab page for the runtime setup instead of pinning `cudf-cu12==25.*`, which no longer matches the RAPIDS release Colab preinstalls. The page keeps our part: install a branch or pull request by number with `--no-deps` (`git fetch origin pull/<n>/head`), confirm Python imports the clone, and run the `TEST_CUDF=1 TEST_POLARS_GPU=1` tests detached with a log to poll.

- **Unify community Discord invite links**: standardize the remaining Discord invite links (`CONTRIBUTING.md`, `.agents/skills/contribute/SKILL.md`, `.github/ISSUE_TEMPLATE/config.yml`, `.github/workflows/pr-hygiene.yml`) and replace the legacy Slack link in `setup.py` `project_urls` with `https://discord.gg/JAnyW3JqCD`.

- **PR-description and review-verification evidence guidance**: update `.agents/skills/{contribute,review,plan,hybrid-agent-worker,hybrid-agent-planner}/SKILL.md`, `.github/pull_request_template.md`, and `CONTRIBUTING.md` so PR descriptions (especially agent-generated ones) record exact test commands/red-first proof, cross-engine/cross-platform matrices, `tck-gfql` xfail-flip and missing-case checks, and performance assessments, and reviews explicitly state what the reviewer independently tested or audited.

- **GFQL PR query-example guideline**: require a short concrete query example of the impacted shape in both the PR description and `CHANGELOG.md` for GFQL query changes across `.agents/skills/contribute/SKILL.md`, `.agents/skills/review/SKILL.md`, `.github/pull_request_template.md`, and `CONTRIBUTING.md`.

- **GFQL contribution policy & Discord links**: document GFQL's public open-source contribution model (BSD-3, no CLA required for ordinary public contributions), SQLite/LLVM-style split between public development/testing and separately maintained private performance and evaluation infrastructure, and planned optional collaborator program in `CONTRIBUTING.md` (linked from the GFQL docs index); update community Slack invite links in `README.md`, `FUNDING.md`, and Sphinx docs to Discord.

- **Untrusted-text screen**: move the contribution-screen procedure and helper to `.agents/skills/screen-untrusted/`; require AI reviewers to read the natural-language text, and report screen scope, evidence, findings, and non-findings. Add benign prose coverage to the helper tests.

- **Contributor docs** (#2391): explain focused core changes, room for larger tests/infrastructure/docs and stacked pull requests, before-state test evidence, performance-test handoff, draft feedback, and sharing out-of-scope nits; update community chat guidance to Discord.

- **Contributor path (#2391)**: `CONTRIBUTING.md` is rewritten as the entry point for a first contribution (claim an issue, branch from `develop`, the local checks, the engine matrix, the benchmark expectation, pull request size, what CI does on a fork pull request, AI-assisted pull requests); each of `CONTRIBUTING.md`, `AGENTS.md`, `DEVELOP.md`, `ARCHITECTURE.md`, `CLAUDE.md` and `ai/README.md` says at the top who it is for (people follow `CONTRIBUTING.md`, coding agents follow `.agents/skills/contribute/SKILL.md` and `AGENTS.md`); `AGENTS.md` gains a "First Contribution" pointer to that skill and the outside-pull-request trust rule; the pull request template asks for the claimed issue, engines tested, a benchmark and an AI-assistance line; the bug and feature templates become issue forms, with a contributor-ready form and a config linking the community Discord; `benchmarks/gfql/README.md` gains a before-and-after recipe; the `plan` and `review` skills start with an outside-pull-request screen.

### New Contributors

- Welcome to new contributor @MikeFTV (Mickael Saidi), who made their first contribution in #2361 (evaluating GFQL Cypher projected literals when a column shares the literal's name).
- Welcome to new contributor @vikingps (Vikas), who made their first contribution in #2358 (experimental bounded Parquet traversal for GFQL `.hop()`).
- Welcome to new contributor @theguysudo (Aditya), who made their first contribution in #2371 (stabilizing Polars Cypher `WITH ... MATCH` re-entry row order).
- Welcome to new contributor @andretorresdg (Andre Devay), who made their first contribution in #2416 (allowing `username` alongside personal key credentials in `register()`), with thanks to @Ribeiro-MD for the review.
- Welcome to new contributor @ansonlam23 (anson lam), who made their first contribution in #2433 (scoping `properties()` and `keys()` to each alias in one-hop GFQL Cypher `MATCH`), with thanks to @Ribeiro-MD for the review.
- Welcome to new contributor @Sanjay-doppalapudi (Sanjay Doppalapudi), who made their first contribution in #2428 (raising the pandas/cuDF type error for Polars dotted property reads of projected values), with thanks to @Ribeiro-MD for the review.
- Welcome to new contributor @YruLoz, who made their first contribution in #2438 (handling degenerate ring column values across continuous, categorical, and time ring layouts).
- Welcome to new contributor @ifaizk5 (Faiz Khan), who made their first contribution in #2490 (restoring legacy Python 3.8 / NumPy 1.24 type checking of the GFQL datetime search index).
- Welcome to new contributor @furqan-khan07, who made their first contributions in #2496 and #2497 (keeping integer ids and attributes intact in GEXF, Graphviz and Mermaid export of all-numeric frames).
- Welcome to new contributor @mokshupadhyay (Moksh Upadhyay), who made their first contribution in #2513 (flattening Neo4j spatial columns whose first row is null).
- Welcome to new contributor @itzzdev09, who made their first contribution in #2526 (fixing verbose logging arguments in `ai_utils` edge inference).
- Welcome to new contributor @seragAhmed (Serag Ahmed), who made their first contribution in #2531 (adding Ruff `PLE1205`/`PLE1206`/`T201` lint checks for logging format arguments and bare `print()` calls).
- Welcome to new contributor @adeebkm (Adeeb Khaja Mohamed), who made their first contribution in #2530 (announcing Python 3.8 deprecation and removing the duplicate classifier in `setup.py`).
- Welcome to new contributor @stan270, who made their first contribution in #2544 (migrating `graphistry/feature_utils.py` bare `print()` calls to module logging).
- Welcome to new contributor @afiffathin31, who made their first contribution in #2542 (migrating bare `print()` calls in `ai_utils`, `nodexlistry`, and `plugins/kusto` to module logging).
- Welcome to new contributor @BlackYuriJDU (Arthur Araujo da Silva), who made their first contributions in #2538 and #2557 (migrating bare `print()` calls in `PlotterBase`, `layout/circle`, `layout/graph/graph`, and `tigeristry` to module logging).
- Welcome to new contributor @ChetanChekuri, who made their first contribution in #2560 (migrating bare `print()` calls in `hyper_dask` to module logging).
- Welcome to new contributor @ilker-ekin (İlker Ekin Erdoğdu), who made their first contribution in #2561 (replacing runtime `assert` checks with explicit raises in GFQL core execution).
- Welcome to new contributor @kaanbesk, who made their first contribution in #2554 (pinning Polars join order for deterministic variable-length GFQL row order).
- Welcome to new contributor @pratyushdeosingh (Pratyush Deo Singh), who made their first contribution in #2566 (migrating bare `print()` calls in `arrow_uploader` to module logging).

### Added

- **PR hygiene comment workflow** (#2391): `.github/workflows/pr-hygiene.yml` gives fork pull requests a welcoming contribution path, flags fork pull requests targeting `master`, and asks code changes for an applicable issue link and substantive validation; documentation-only changes skip those two checks, same-repository drafts stay quiet, and clean pull requests stay quiet unless an existing bot note needs clearing.

- **Contributor guidance** (#2391): the coding-agent contribution flow clarifies the scope of “small,” before-state test evidence, performance-test handoff, draft review, and sharing out-of-scope nits; community chat points to Discord.

- **`./bin/check-gfql.sh`** (#2391): one command for a GFQL change: lint, types, the GFQL tests on pandas and the Polars lane, with `--changed` (only your test files), `--cudf` and `--polars-gpu` (GPU engines), `--no-lint` and `--dry-run`; `docs/contributing/gfql-gpu-colab.md` is the local-GPU and free-Colab-T4 path for the GPU engines; `.agents/skills/contribute/SKILL.md` is the first-contribution flow for coding agents (the cost ladder, the engine table, what to paste in the pull request).

- **GFQL bounded Parquet hop** — use the experimental `limits=HopLimits(...)` option for finite seeded forward CPU traversal with native Polars scans and late property materialization.

### Performance

- **GFQL row queries over several named nodes and edges**: a chain such as `[n(name='a'), e(), n(name='b'), rows(), ...]`, or a Cypher `MATCH ... RETURN` that returns more than one variable, no longer runs the graph traversal before it builds its rows. The rows still come from the input graph, so results and errors do not change. Applies to pandas, cuDF, Polars and Polars GPU. These queries still run the traversal: on pandas and cuDF, queries with a policy or a leading `call()`; on every engine, an unnamed pattern, `rows(source=...)` or `rows(table='edges')`, variable-length or hop-labelled edges, query strings, graphs with categorical (or Polars Enum) columns or unhashable dtypes, pandas frames that carry `attrs` or a non-default index, a name that is also a column of the graph, a `None` filter value, a filter on a column the graph does not have, a filter value that could raise or warn depending on the data (for example a number outside the column's range, a type the column cannot hold, or a predicate other than a numeric comparison on the first step), and queries whose index policy can use an index (`auto`, `force`, or `use` with a built index). `gfql_explain` reports the decision as `rows_bindings_skip_traversal` (#2326). Known limits, tracked separately: a query whose skipped path fails after a Polars `PerformanceWarning` repeats that warning when the traversal replays (#2364); results can differ from the traversal only where the traversal itself raises on object-column cells that are not strings (#2365).
- **GFQL Polars seeded point rows without an index**: a Polars chain that starts from a filtered node and takes one hop, such as `[n({'id': 1}, name='p'), e_undirected(name='r'), n(name='f'), rows(), select(...), order_by(...)]`, now reads the seed, its edges and the neighbor rows with one filter each when no node-id index is built. Before, only graphs with resident indexes took this path. Results do not change. The path now also accepts undirected hops and a trailing `order_by`. It is not used when the index policy can use an index, on Polars GPU, or with a policy, for a joined `select` when the seeds are more than the larger of 64 rows and one twentieth of the node table, or their edges (after the edge filter) are more than the larger of 512 rows and one twentieth of the edge table, twice that for undirected hops (the general path answers those), when a node id repeats in the node table, when the query selects an edge's own endpoint columns (that select now raises in the indexed path too, as it already did without indexes), for undirected hops with `rows(source=...)`, or when a trailing `order_by` names anything but output columns of the `select` before it; ids of other types than integers, strings and booleans are matched exactly by a join. `gfql_explain` reports it as `point_rows_scan`.

### Infrastructure

- **Release workflow (`publish-pypi.yml`) privilege separation & hashed SBOM tooling**: add top-level `permissions: {}`, split `build-evidence` into read-only `build` (`contents: read`) and credentialed `attest` (`id-token: write`, `attestations: write`) jobs so PyPI package installation and `./bin/build.sh` run with zero OIDC/attestation tokens, upgrade the release build environment from Python 3.8 to Python 3.12, and install `cyclonedx-bom==9.0.0` into an isolated `.venv-sbom` from hashed `requirements/sbom-py3.12.lock` so SBOM tooling does not pollute the generated CycloneDX SBOM.
- **Hashed `uv` lockfile (`requirements/uv.lock`)** (#2552): pin `uv==0.13.10` with SHA-256 hashes in `requirements/uv.lock` (under the 6-day cooldown, protected by `.github/CODEOWNERS`) and install with `pip install --require-hashes --no-deps -r requirements/uv.lock` across `.github/workflows/{ci,ci-gpu,publish-pypi,workflow-security}.yml` and `.readthedocs.yml`.
- **Contributor coordination guidance** (#2537): update `CONTRIBUTING.md`, `.agents/skills/{contribute,review}/SKILL.md`, `.github/pull_request_template.md`, and `.github/workflows/contributor-pointer.yml` so contributors and coding agents check for existing issues, recent notes (~7 days), and open PRs before starting, and explain context when picking up stalled/incomplete work or proposing an alternate approach.
- **Spark CI lockfile (`requirements/spark-py3.14.{in,lock}`)** (#2536): upgrade pinned Python 3.14 Spark test-lane dependencies (`pyspark==4.3.0`, `pyarrow==26.0.1`, `pandas==3.1.1`, `numpy==2.5.5`, `requests==2.34.2`, `setuptools==84.2.1`, `pytest==9.2.0`, `typing-extensions==4.16.0`, `packaging==26.4`) under the 6-day cooldown and regenerate the hashed lockfile.
- **CODEOWNERS and PR dependency review** (#2541): add `.github/CODEOWNERS` covering CI, build/packaging, scripts, dependency manifests, and agent-instruction files, and add `.github/workflows/dependency-review.yml` (`actions/dependency-review-action@v4`, `fail-on-severity: high`) on PRs targeting `develop` and `master`.
- **setup.py** (#2530): removed the duplicated `Programming Language :: Python :: 3.8` classifier.
- **Lint guard for logging arguments and `print()` in library code** (#2528, #2531): ruff now checks `PLE1205` / `PLE1206`, so a print-style call such as `logger.debug(" - Batch has", len(df), "nodes")` fails lint instead of logging `--- Logging error ---` at run time (the #2526 bug class). `T201` rejects bare `print()` under `graphistry/`, except in `graphistry/tests/`, the `devschemas/export.py` command line, and the 14 modules that already print (39 calls). `graphistry/tests/test_ruff_logging_print_rules.py` pins the rule set and fails if any of those 14 modules gains a `print()`.
- **Contributor pointers for labeled issues (#2482)**: add a fixed, idempotent guidance comment for open issues labeled `help wanted`, `good-first-issue` or `ai-friendly`, and align contributor instructions and issue forms with the comment.
- **Quick CI guards and Windows contributor instructions (#2443)**: `bin/lint.sh` runs `ci_gpu_gate_audit.py` and `ci_cypher_surface_guard.py` by default; Windows/no-Bash docs now give the matching direct commands. `LINT_QUICK_GUARDS=0` skips the two quick checks.
- **`Engine.is_series_like` is a real type guard**: it returns a `TypeGuard` for the engine Series and decides by type (pandas `isinstance`, the cuDF and Polars series guards) instead of probing for `.dropna`, so a DataFrame is no longer "series-like" and mypy narrows the checked value (#2383).
- **Type-hygiene guard: `dynamic-attr` check**: `bin/ci/ci_type_hygiene_guard.py` now counts calls to the builtins `hasattr`, `getattr` and `setattr` in `graphistry/` (tests excluded) with the same per-file ratchet and `# hygiene-ok: dynamic-attr -- reason` suppression as the other checks. Existing calls are grandfathered in the baseline; new ones fail `bin/lint.sh` and should use the typed helpers in `graphistry/Engine.py`, `isinstance`, or a `Protocol`.
- **Type-hygiene guard: more checks (#2387)**: `bin/ci/ci_type_hygiene_guard.py` gains `bare-type-ignore` (a `# type: ignore` without an error code) and `object-annotation` (`object` as a parameter or return annotation, top level or inside `Optional`/`Union`; a `TypeGuard`-returning function is exempt), and `dynamic-attr` now also counts `__module__` / `__dict__` access, `type(x).__name__` sniffing when the name is tested (not when it is only reported in a message), `vars()` and `except AttributeError`. Same per-file ratchet and `# hygiene-ok: <check> -- reason` suppression; existing occurrences are grandfathered in the baseline. `AGENTS.md` tells agents to run `./bin/lint.sh` before every push and states the no-dynamic-typing rule.
- **CI required check**: `ci.yml` gains a `ci-required` aggregate job that needs every other job, fails on any failure or cancellation, and passes on success or skip, so one status can gate `develop` and `master`. The CI concurrency group now includes the event name so a PR from a branch named `master` cannot cancel a `master` run. `DEVELOP.md` names `ci-required` as the required check and records the admin fast-forward push of `master` as the promotion mechanism.

### Tests

- **CPU graph tests for the Polars GPU gate and HITS parity** (#2637, #2638): gate only the unavailable Polars GPU cases and use a fixture with a unique dominant HITS pair.
- **CPU graph algorithm output checks** (#2633): add explicit tests for PageRank normalization, graph conversion, and result frame types across the supported CPU backends.

- **cuDF test gates require `TEST_CUDF=1`** (#2501, #2587, thanks @Leeyuno0419): five gates (`test_row_pipeline_boundaries.py`, `row/test_ordering.py`, `test_size_nonlist_decline_1985.py`, `test_policy_hooks.py`, `test_join_backend_contracts.py`) only checked that `TEST_CUDF` was set, so `TEST_CUDF=0` ran the cuDF cases (12 failures in `test_row_pipeline_boundaries.py` on a CPU-only install); they now use `os.environ.get("TEST_CUDF") != "1"` like the other gates. `test_networkx.py::test_compute_networkx_cudf_input_restores_cudf_engine` is gated on `TEST_CUDF=1` before importing cuDF. `bin/ci/ci_gpu_gate_audit.py` fails a gate that does not compare `TEST_CUDF` to `"1"`, pinned by `test_ci_gpu_gate_audit.py`. `graphistry/tests/conftest.py` now applies one central rule: unless `TEST_CUDF=1`, it sets `sys.modules["cudf"] = None`, so the tests gated only by `pytest.importorskip("cudf")` skip and a bare `import cudf` raises `ImportError` even where cuDF is installed; with `TEST_CUDF=1` the session stops at startup if cuDF cannot build a Series. The audit requires that rule, pinned by `test_cudf_lane_gate.py`. No runtime behavior changes.
- **Upload and auth tests no longer depend on test order** (#2589, #2592, thanks @himavanthkar): `test_pygraphistry.py` imports `unittest.mock` itself, so `test_refresh_switches_org` passes when run alone, and the `PyGraphistry.privacy()` tests in `test_arrow_uploader.py` restore the session's privacy afterwards, so `test_plot_memoize_false_disables_file_upload_cache` no longer tries to post a share link when it runs after them.
- **Traversal warning comparisons ignore NumPy/pandas internal deprecations** (#2503, #2586, thanks @Leeyuno0419): `test_rows_bindings_skip_traversal.py` compares the exact warning list of the routed and traversal paths; with NumPy 2.5 and pandas 2.3, NumPy's "'generic' unit for NumPy timedelta is deprecated" `DeprecationWarning`, raised inside `pandas/core/internals/concat.py` a different number of times on each path, failed 16 cases with identical rows. The comparison now leaves out `DeprecationWarning`s raised inside the NumPy or pandas package; GFQL's own warnings and every other category stay exact. No runtime behavior changes.
- **GFQL cuDF null-result expectations on pandas 3** (#2516): assert missingness with `pd.isna` in six Cypher result tests, so both pandas 3 string-dtype `NaN` and older object-dtype `None` represent the same missing value. No runtime behavior changes.
- **GFQL Polars variable-length row-order flake (#2475)**: register a targeted marker for known order nondeterminism and keep result rows, schema and dtypes hard-pinned while only the affected exact-order check is a non-strict xfail. No query behavior changes.

### Fixed
- **`plot(memoize=False)` applies to file uploads**: when a plot uploads its nodes and edges as files, `memoize=False` now also skips reuse of previously uploaded files instead of only skipping the local conversion cache.
- **CPU PageRank node IDs**: reject output columns that would replace the node ID column.
- **Igraph layouts with vertex attributes**: preserve vertex names and align layer and type values with their vertex IDs.
- **SciPy PageRank duplicate weights**: sum narrow integer and boolean edge weights as float64 before combining duplicate edges.
- **NetworKit undirected betweenness**: use igraph's raw score scale when normalization is disabled.
- **NetworKit unweighted betweenness**: treat parallel edges as one unit-cost connection.
- **NetworKit weighted betweenness**: preserve parallel edges as separate paths, matching igraph on NetworKit 11.3.
- **NetworKit empty graphs**: return empty result columns with the algorithm's declared dtype.
- **GFQL procedure writes with a `nodeId` column**: preserve user data when returning computed node values.

- **Client-bound hypergraph and inherited client configuration**: `client.hypergraph()` builds its graph on the client it is called on instead of the global one, and `client(inherit=True)` returns a client whose configuration reads and writes its own copied session.

- **GFQL string equality on a pandas `object` column with non-string cells**: a filter such as `n({"tag": "a"})` on a column that also holds numpy arrays (as read from list-typed Parquet or Arrow columns) or other objects no longer raises `ValueError: The truth value of an array ... is ambiguous`, warns per cell, or matches a one-element array by truthiness. Only string cells are compared; every other cell is a non-match. Applies to `filter_by_dict`, the property-index residual, the seeded-hop fast paths and the indexed edge match. All-string columns keep the native comparison (#2365).
- **GFQL numeric membership and disconnected MATCH order on Polars 2** (#2463): integer/float membership no longer raises a dtype error and preserves exact equality for large Int64 IDs; disconnected multi-pattern matches keep left-major row order. For example, on Float64 node IDs, `MATCH (a) WHERE a.id IN [1] RETURN a.id` returns the matching row, and `MATCH (a), (b), (c) RETURN a.id, b.id, c.id` keeps left-major order.
- **GFQL Polars Cypher `IN` across numeric literal types** (#2473, thanks @qiaobochi040726-source): the native Polars engine evaluates `x IN [int/float literals]` for integer and float columns instead of declining, keeping Cypher's `1 = 1.0` equality and exact large-int handling (a member beyond the `2**53` exact-float range or not representable in the column dtype is dropped, an empty normalized set is false for every row, and a null lhs stays unknown). For example, `MATCH (a)-[e]->(t) WHERE t.ival IN [1.0, 1.5] RETURN t.id` and `MATCH (a)-[e]->(t) WHERE NOT (t.ival IN [1.0, 1.5]) RETURN t.id` now run natively.
- **Named timezone fallback on Python 3.8** (#2460): use pandas-compatible `pytz` zones when stdlib `zoneinfo` is unavailable, so `DateTimeValue("2024-01-01T12:00:00+00:00", "US/Eastern")` converts correctly with `python-dateutil==3.0.0` and `pandas==2.0.3`. Pytz-localized wall times also keep their correct offset in temporal parsing.

- **GFQL Cypher `render_entity_text()` on Polars results**: the presentation helper now renders a Polars whole-entity `RETURN n` natively (`(:Old)`, the same text as pandas, returning a Polars `Series`) for node and edge entities, honoring presence metadata and leaving caller frames untouched. Before, it raised `TypeError: DataFrame.rename() got an unexpected keyword argument 'columns'`. Float, temporal, nested and literal-looking string properties raise `NotImplementedError` instead of running the pandas renderer (#2314).
- **`mercator_layout` latitude domain** (#1967): positions are never infinite. Latitudes beyond the Web-Mercator limit (about ±85.051129) are clamped to it, so `lat=±90` gives finite mirror-image positions instead of `+23810` / `-inf`. Latitudes outside [-90, 90], infinite coordinates and non-numeric columns raise `ValueError` naming the column, instead of `NaN` positions or a numpy `TypeError`. Missing values still give missing positions, including pandas nullable and cuDF nulls. The cuDF fallback without cupy now reads host arrays with `to_numpy()` instead of `.values`.
- **GFQL RAPIDS 26.02 GPU aggregate and cuDF temporal search compatibility (#2369)**: polars-gpu aggregate inputs are normalized before GPU planning, including categorical/enum and all-null values, and cuDF temporal search matches pandas on RAPIDS 26.02 while retaining the 25.02 typed decline. Remove the retired Casablanca timezone database divergence pin and caveat. For example, `g.gfql("MATCH (n) RETURN n.grp, min(n.cat_col), avg(n.allnull_col)", engine="polars-gpu")` handles categorical and all-null inputs; `search_any_mask(df, "2024", columns=["t"])` follows cuDF temporal search support.
- **GFQL Cypher OPTIONAL MATCH edge properties and keys (#2445)**: `properties(e)` and `keys(e)` now stay scoped to the relationship across connected OPTIONAL MATCH rows, including when no explicit edge ID is configured. Unmatched relationship rows return null, and `keys(e)` reaches row evaluation instead of failing Cypher projection planning. For example, `MATCH (n) OPTIONAL MATCH (n)-[e]->(m) RETURN n.id, properties(e), keys(e)` returns edge-only values for matched rows and nulls for unmatched rows.
- **GFQL Polars rows over string-vs-numeric endpoint dtypes raise a typed error**: on Polars and polars-gpu, a `rows()` query (AST chain or Cypher `MATCH ... RETURN`) over a graph whose edge endpoint columns are strings while the node id is numeric (or the reverse) now raises `GFQLSchemaError` (E302) naming the endpoint and node-id columns, their dtypes and the cast to apply, before any rows work starts. Before, it raised the rows builder's `NotImplementedError` (or, for a seeded Cypher hop, a raw Polars `InvalidOperationError`) after emitting Polars warnings (#2367).
- **NetworKit PageRank and Louvain defaults**: PageRank ignores zero-weight edges and preserves probability mass for dangling nodes in directed and undirected graphs. Louvain defaults to an undirected graph. GFQL reports triangle and Louvain outputs with their actual column names and integer types.
- **GFQL Polars dotted property reads on projected values** (#2436): Polars and polars-gpu now raise a type error when a query reads a property from a projected value after `UNWIND`, disconnected `MATCH (a), (b)`, or a `WITH` that overwrites an entity alias. Temporal comparisons on projected values follow the same rule instead of raising `NotImplementedError`.
- **`ring_categorical_layout()` with a partial `order`**: values not listed in `order` now get rings (and `combine_unhandled=True` `format_labels` inputs) in their first-appearance order across pandas and cuDF instead of Python set (hash) order, so the radii and axis labels no longer change between processes, and the caller's `order` list is no longer extended in place (#1965).
- **Ring layouts on degenerate ring column values** (#1964): every node with a value now lands in `[min_r, max_r]`. `ring_continuous_layout` puts a constant column (or a single node, or `v_start == v_end`) on the `v_start` ring instead of returning all-NaN positions or raising `ZeroDivisionError`; `ring_categorical_layout` puts a single category (including an all-null column) at `min_r` instead of raising `ZeroDivisionError`, and an empty `str`-typed column no longer raises `TypeError`; `time_ring_layout` gives `NaT` nodes no position (NaN `r`/`x`/`y`, like a missing value in `ring_continuous_layout`) instead of a radius far outside `max_r`, and an empty or all-`NaT` column no longer raises `OutOfBoundsDatetime`. When there are no values to set the range (empty or all-null column, no explicit bounds), the continuous and time layouts draw no axis. An unknown `time_unit` raises a `ValueError` naming the valid units instead of a bare `KeyError`/`IndexError`, and dead code that never applied `time_unit` in `find_round_bin_width` is removed (bin width is unchanged).
- **GFQL Cypher `properties()` of one-hop aliases**: in `MATCH (n)-[e]->(m)`, `properties(e)` and `properties(n)` on pandas and cuDF now return only that alias's own properties (`{kind: 'k1'}`), the same as `MATCH ()-[e]->()`. Before, they returned every column of the binding row, including the other aliases' prefixed columns and internal join columns. Polars and polars-gpu keep their structured unsupported-query decline (#2396).
- **GFQL `searchAny` categorical parity on Polars**: the automatic gate skips columns that originated as pandas categoricals, matching pandas and cuDF. Explicit string categoricals are searchable; explicit datetime categoricals decline by name because Polars cannot guarantee pandas categorical `astype(str)` rendering across timezone and null values. Explicit integer categoricals continue to return matching rows (#2432).
- **GFQL `searchAny` automatic column gate skips an integer categorical on cuDF like pandas**: cuDF's categorical dtype reports its categories' type, so a categorical of integers passed the integer-dtype test and was searched for a numeric term, while pandas skipped it, and the same query matched different rows. The automatic gate now skips every categorical column (integer, float, datetime, boolean, string) on both frame engines. An explicit `columns=` entry naming an integer categorical is unchanged and answered by pandas, cuDF, Polars and polars-gpu (#2427).
- **GFQL `searchAny` on a cuDF categorical of floats declines by name instead of raising `ValueError: Value inf not found in column`**: cuDF's categorical dtype reports its categories' type, so a float categorical read as a float column and reached the float renderer, which compared a categorical to infinity. A categorical is no longer a float column: an explicit `columns=` entry on cuDF raises the engine's `NotImplementedError` before any work runs (pandas, Polars and polars-gpu answer it), and the automatic column gate skips it like pandas does (#2422).

- **GFQL Polars property read of a projected value** (#2384): on Polars and polars-gpu, a dotted read of a value projected by `WITH` (`WITH n, n.flag AS t RETURN t.name`, also for an integer, float or list value, and in `WHERE`, `ORDER BY`, grouping keys and `collect()`) raises the same `GFQLCallExecutionError` type error as pandas and cuDF instead of answering with the node's `name`. An all-null value or an empty table reads as null, as on pandas. A projected string, map or temporal value declines (`NotImplementedError`), since pandas' answer for it depends on the values (entity or duration text). Internal re-entry columns are unaffected.
- **GFQL Cypher `WITH ... MATCH` re-entry row order on Polars** (#2370): a fixed-length `WITH` prefix that feeds a following `MATCH` now keeps the carried prefix row order on the Polars engine, so repeated runs of the same query return rows in the same order, and in the prefix's own order (including `ORDER BY ... LIMIT` prefixes). Variable-length re-entry (for example `-[*0..2]->`) still has an unspecified order and is tracked separately (#2370).
- **GFQL Cypher string predicates accept any right operand**: `STARTS WITH`, `ENDS WITH`, `CONTAINS` and `=~` in a `RETURN`/`WITH` expression take a right operand that is a column, variable or other expression, evaluated column-wise (the string method mapped over both columns on pandas, the string-pattern column form on cuDF, native expressions on the Polars engines; `=~` with a column pattern: one row pass on pandas columns that match with Python `re`, and each distinct pattern applied to its own rows through the literal path on Arrow-backed pandas and cuDF; cuDF declines by name past 4096 distinct patterns); the result is null unless both sides are strings (so the openCypher TCK pairwise non-string-operand scenarios hold). `=~` with a column pattern on the Polars engines declines with the existing not-implemented error, and a `MATCH ... WHERE` string operator across two properties stays an explicit compile-time decline (#2374).
- **GFQL Cypher string predicates over non-strings** (#2335): `STARTS WITH`, `ENDS WITH`, and `CONTAINS` in Cypher now give openCypher null when either operand is not a string (a numeric, boolean, or mixed-value cell is null, never coerced to text), in both `WHERE` and `RETURN`, and a categorical column of strings matches like strings. The native chain API is unchanged: `contains()`, `startswith()`, `endswith()`, `match()`, and `fullmatch()` on a non-string column still raise the typed `E302` error. The string predicates gain an optional `nonstring` field (`'error'` by default, `'null'` for Cypher), omitted from JSON at its default so existing serialized chains are unchanged.
- **GFQL Cypher projected booleans are not aliases**: a boolean value projected in a `WITH` (`WITH n, n.flag AS t`) is no longer read as a node or relationship alias by `properties(t)`, `keys(t)` or a dotted property read `t.name` on pandas and cuDF; those raise the type error instead of answering with the node's properties (including a leaked `n: true` key) or `{}`. Alias identity now comes from the alias names the row frame carries, not from a column being boolean (#2368).
- **GFQL Cypher aggregates over a string subscript**: `count(a['name'])`, `sum(a['w'])` and `avg(...)` over a node alias in a pattern such as `MATCH (a)-[r]->(b)` now answer like the dotted spelling (`a.name`); they raised `unsupported row expression: AST evaluator unsupported` because the planner only materialized node properties for the dotted spelling. The planner now materializes the property column for a constant string subscript (`a['name']`) exactly as for `a.name`; nothing else about how a subscript is parsed or evaluated changes (#2363).
- **GFQL Cypher string parameters**: a whole-expression string parameter such as `RETURN $v` or `count($v)` is a string value in every row expression position, on every engine that runs the query. It raised `unsupported token in row expression` on pandas and cuDF, and a string equal to a column name (`'name'`) or to expression text (`'n.id'`) silently returned the column or the evaluated expression instead of the string (#2324).
- **GFQL exponentiation operator**: `^` now follows TCK power precedence, returns float values on pandas, cuDF, and Polars, and promotes the six numeric-precedence scenarios from expression debt.
- **GFQL mixed-type CASE branches**: pandas preserves per-row mixed Cypher values, while Polars and cuDF decline incompatible boolean/string/number branches with structured E110 instead of silently coercing (#2330). Numeric int/float branches retain common-type behavior.
- **GFQL signed-zero literals**: adjacent and explicit unary-minus forms preserve the sign of floating-point zero, including `RETURN -0.0` and `RETURN - 0.0` (#2334).
- **GFQL comprehension-local `properties()`**: mapping values now return the same map instead of a bare backend `NotImplementedError`, while entity and direct-map rendering stay unchanged (#2339).
- **GFQL constant-string property subscripts**: `n['type']`, `n['id']`, `n['label__Foo']`, and ordinary `n['key']` now resolve like the matching dotted property on pandas, cuDF, and Polars, including constant concatenation and parameter keys. Absent properties preserve null semantics; unsupported dynamic keys still decline.
- **GFQL multi-alias entity metadata**: `keys(n)`/`properties(n)` and `keys(r)`/`properties(r)` over multi-alias binding rows now use the selected entity's own properties instead of internal binding columns. Engines that do not yet support the expression keep their structured unsupported-query decline.
- **GFQL Cypher string predicates over non-strings** (#2335): `STARTS WITH`, `ENDS WITH`, and `CONTAINS` in Cypher now give openCypher null when either operand is not a string (a numeric, boolean, or mixed-value cell is null, never coerced to text), in both `WHERE` and `RETURN`, and a categorical column of strings matches like strings. The native chain API is unchanged: `contains()`, `startswith()`, `endswith()`, `match()`, and `fullmatch()` on a non-string column still raise the typed `E302` error. The string predicates gain an optional `nonstring` field (`'error'` by default, `'null'` for Cypher), omitted from JSON at its default so existing serialized chains are unchanged.
- **GFQL `WITH ... WHERE` quantifier scope**: loop variables in `any`, `all`, `none`, `single`, and list comprehensions now shadow matching MATCH aliases, so `any(n IN [{tags: 'z'}] WHERE n.tags = 'z')` evaluates the local map instead of silently dropping rows.
- **GFQL Cypher projected literals** (#2346): `RETURN 5 AS v`, `true` and `null` are evaluated as literals even when the node table has a column named `5`, `true` or `null`; the row evaluators used to read that column instead. Interim fix: a column literally named `(5)`, `(true)` or `(null)`, or spelled like a quoted or structured literal, can still collide until the structural fix lands.
- **register() with username and personal key**: `register(username=..., personal_key_id=..., personal_key_secret=...)` now logs in with the personal key instead of raising a missing-password error. A username with only part of a personal key still raises (#453).

## [0.62.2] - 2026-11-21

### Docs

- **Development branch flow**: documents long-lived `master` and `develop` roles, maintainer-controlled merge-commit forwarding, maintainer fast-forward promotion, and the repository-settings decision required before cutover.

- **AI skills / review budget**: the `review` skill now caps review waves, subagent parallelism, and token spend per PR, with a persisted ledger and a stop-and-escalate rule; only an explicit human override raises a limit. The planner, worker, and test-amplification skills reference the same caps.

- **GFQL Let binding examples** (#2171): select named subgraphs with `output=` instead of nonexistent binding-marker columns; runnable examples assert nonempty results on pandas and Polars inputs while preserving matcher `name=` markers and service/GPU skips.

- **GFQL quick reference examples run** (#2169): node and edge matcher examples use declarative predicates (`gt`, `lt`, `between`) instead of callables that validation rejects; `let()` examples select bindings with `output=`; remote references are shown as `let()` bindings; the engine section notes which features `auto` runs on pandas for Polars input. The docs example audit now finds code blocks nested under bullets, and every runnable quick-reference example executes on pandas and Polars-bound inputs with matching RETURN rows or graph node/edge identities.

### Fixed

- **GFQL nullable entity keys on cuDF** (#2312): `keys(n)` now returns empty lists for rows with no non-null properties alongside populated rows. Native empty key lists use the string child type expected by the grouped result, and key lists remain aligned with their original entities after the native grouping join.
- **GFQL Cypher empty property maps**: an explicit node `{}` no longer replaces labels, so `MATCH (n:Foo {})` still selects `Foo` nodes. An explicit relationship `{}` no longer replaces relationship types with an empty tuple, so `MATCH ()-[r:R {}]->()` matches only typed `R` relationships on every supported engine, while untyped `n {}` and `r {}` controls remain untyped (#2318).

## [0.62.1] - 2026-11-12

### Fixed

- **GFQL cross-alias filters**: reversing the operands of an ordering comparison now preserves its meaning, parallel edges retain their multiplicity, and empty relationship projections keep their schema without an explicit edge-ID binding. Applies to Cypher and native same-path queries on pandas and cuDF (#2282, #2283, #2284).

- **GFQL remote unsupported-program detection**: identified Cypher procedure calls, GRAPH residual predicates, and cross-alias predicates in GRAPH/Let bindings as unsupported remote-mode programs. They now raise a structured error before upload or HTTP instead of being sent with omitted procedure or filter semantics. [Faithful remote support is tracked separately](https://github.com/graphistry/pygraphistry/issues/2304). Compiled GRAPH references preserve case-insensitive Cypher name resolution, and local Let bindings execute their Chain `where` predicates (#2277, #2278, #2285, #2286, #2287).

- **GFQL default-engine GPU filters**: cross-alias `WHERE` queries on cuDF graphs now resolve the default `auto` engine to cuDF, matching explicit `engine='cudf'` for both Cypher projections and native chains instead of mixing pandas intermediates with GPU columns (#2289).

- **Hypergraph GPU timedelta inputs**: coercing timedelta event columns to strings now creates a new frame instead of modifying the caller's cuDF or Dask-cuDF input. Existing event-ID columns and generated IDs retain their behavior (#2291).

## [0.62.0] - 2026-11-11

### Deprecated

- **Ignored extra arguments to `nodes()` / `edges()`** (#398, #2280): non-callable data with extra positional or keyword arguments now emits a `FutureWarning` while preserving the existing behavior of ignoring those arguments. Use `.bind(...)` for binding options. Formal arguments and callable forwarding are unchanged; warnings include positional counts and keyword names, never argument values. Strict `TypeError` rejection is targeted for May 2027, after at least six months of released deprecation notice.

### Documentation

- **Stale benchmark results stay published**: age or compute-drift staleness is now rendered as a caveat with its measurement date and a linked re-measure issue instead of refusing or withdrawing the number. Removal of a published benchmark result requires explicit maintainer approval upstream.

### Fixed

- **Hypergraph `EventID` selection ambiguity** (#228): `hypergraph()` uses the default `EventID` input column as the event key when `EVENTID` is omitted. It now emits a `UserWarning` identifying that selection and explaining how to confirm it with `opts={'EVENTID': ...}` or rename the source column to retain its values as an attribute while row IDs are generated. Explicit `EVENTID` strings and existing missing-column row numbering remain unchanged. This is a partial mitigation, not a change to implicit selection semantics. Native Dask inputs with more than one partition now get distinct generated row IDs across partitions instead of raising a length mismatch.
- **GFQL Cypher AST evaluation on cuDF**: row-expression results built on the host no longer force a cuDF index through implicit NumPy conversion. They retain positional alignment on the table's labels, so supported list, subscript, map, and dynamic-property expressions match the pandas result instead of failing with `TypeError` or an opaque `E306` wrapper (#2269).
- **GFQL Cypher carried scalars through collected reentry**: a scalar carried alongside `collect(...)` survives the shared `WITH collect ... UNWIND ... MATCH` reentry path for plain and aggregate projections, without being mistaken for a node property. The Polars empty-prefix path uses native empty-frame handling instead of `AttributeError` (#2267).
- **GFQL Cypher boolean node properties**: a node alias that shadows a real Boolean user property now restores that property on cuDF like pandas and Polars, instead of returning null for `kind.kind` (#2271).
- **GFQL Cypher missing relationship properties**: `RETURN r.r` now resolves to null when `r` is the relationship alias and the edge table has no `r` property, matching `WHERE r.r IS NULL`. The internal alias marker no longer leaks as the property value on pandas or Polars (#2262).
- **GFQL Cypher scalar carries after `WITH`**: a scalar carried through `WITH` remains available when a later `MATCH` reconnects the earlier alias, including whole-node-plus-scalar, connected-scalar, and multi-edge path prefixes. Grouping now keeps each carried scalar's multiplicity on pandas and Polars instead of returning null groups or dropping a connected result group (#2252).
- **GFQL nullable 64-bit endpoint IDs**: pandas 3.1 fallback traversal preserves exact Int64/UInt64 node matches when nullable node-ID columns contain nulls, instead of silently dropping valid edges.
- **GFQL multi-hop relationship aliases**: Cypher property reads and direct GFQL edge markers now include only edges that belong to a complete matched path, including ordinary and payload-shadowing aliases (#1911).
- **GFQL reverse shadowed relationship properties**: pandas scalar projections now restore the matched edge payload after reverse traversal reorders rows (#2256).
- **GFQL Cypher node entity membership identity** (#2258): direct and collected node aliases in `IN`/`NOT IN` predicates compare by graph node ID rather than display properties, while scalar/property equality and public collected-entity display retain their existing behavior. Mixed node/scalar/null lists preserve three-valued null semantics.
- **GFQL Cypher conversion operand validation**: statically invalid conversion operands, such as lists, maps, and graph entities, are rejected at compile time before the engine sees them. Dynamic operands, null propagation, and list-comprehension lexical shadowing keep their existing behavior.

- **GFQL remote Let/DAG compatibility**: `gfql_remote` no longer substitutes an empty `gfql_operations` array for a Let/DAG query, so unsupported older servers receive `gfql_query` and reject it explicitly instead of silently running an identity program.
- **GFQL old/current server wire contract tests**: added hermetic HTTP-route tests for public, serialized, Cypher, and flat-chain queries against source-pinned old and current server request-key selection and response formats.
- **GFQL temporal scalar filters**: an empty timestamp or duration string no longer silently becomes a `NaT` bound; it raises the same typed `GFQLSchemaError` E302 as an unparseable bound. Naive bounds are handled as `Timestamp` values before timezone localization, and optional `pytz` exception discovery is confined to aware-column localization.
- **GFQL Cypher null-equality conjunctions**: comparisons such as `n.v = null` now preserve three-valued `UNKNOWN` when combined with `AND`, instead of being replaced as if no predicate existed. `NeverMatch` predicates now round-trip through GFQL JSON, and raw JSON `filter_dict` null matching is unchanged.
- **GFQL Cypher grouped aggregates after scalar reentry**: when a multirow scalar `WITH` prefix feeds another `MATCH`, grouping now covers all joined suffix rows together. For example, `WITH s MATCH (b)-[]->(s) RETURN s.type, count(*)` returns one aggregate per group instead of one per carried prefix row (#2235).
- **GFQL Cypher exact-depth variable-length patterns**: a self-loop can now supply the nonterminal hop of an exact match such as `MATCH (a)-[*2..2]->(b)`, so paths that reuse the graph's shortest-hop frontier remain available to later hops on the connected-bindings row route (#2235).
- **GFQL temporal membership filters** (#1949): `IN`, `IsIn`, and list filter values on datetime columns parse scalar strings with the same aware/naive temporal contract as equality, instead of silently matching zero rows or raising an opaque engine error. Unparseable values fail with structured `E302`; Polars datetime membership lowers natively. Typed timestamps must match the column's awareness, though offset-equivalent aware values match. Raw-list `NaT` is not a member; predicate `IsIn` `NaT` handling remains engine-specific.
- **GFQL Cypher compile limit for extreme MATCH chains**: each MATCH sequence or UNION branch with more than 512 MATCH clauses now fails immediately with a typed `GFQLValidationError` naming the clause limit, instead of consuming super-linear planner time and crashing with a `RecursionError` (#2235).
- **GFQL Cypher `toInteger` on strings**: unparseable, non-finite, overflow, and null strings now return Cypher null instead of raising or leaking an input value. Pandas preserves a nullable integer result (#2235).
- **GFQL Cypher relationship uniqueness across `MATCH` clauses**: sequential connected `MATCH` clauses can reuse the same relationship with a new relationship variable, as in `MATCH (x)-[e]->(y) MATCH (y)<-[f]-(z)`, while uniqueness remains path-global within each clause (#2235).
## [0.61.2] - 2026-10-23

### Fixed

- **igraph calls on nodes with a `name` column**: a node attribute named `name`, other than the node ID column, no longer makes `to_igraph`, `compute_igraph`, and `CALL graphistry.igraph.*` fail with `Vertex attribute conflict`. It moves to a generated name for igraph, which reserves `name` for node IDs, and is restored by `from_igraph` (#2217).

- **`from_igraph` on empty graphs**: an empty graph with a node `name` column keeps every node column's original type, and an edge list with no edges gets endpoints of the node ID type instead of `float64`, so such a graph no longer fails with a merge dtype mismatch. On populated graphs with a node `name` column, the node ID, `name`, and edge endpoint columns also keep their original types, such as `int32`, `Int64`, and `category`; on polars, `compute_igraph` still widens a nullable `Int64` node attribute to `Float64`, as before (#2217).

- **GFQL Cypher on graphs without edges**: patterns with only nodes, such as `MATCH (n) RETURN count(*)` now return results on the polars engine like pandas instead of raising `NotImplementedError`, and edge patterns raise the same typed `GFQLSchemaError`. An `OPTIONAL MATCH` edge arm on such a graph returns the base rows with nulls on every engine instead of failing, and `WHERE EXISTS { (n)-->() }` and `WHERE (n)-->()` no longer fail on pandas and cuDF with `'NoneType' object is not subscriptable`: a positive pattern matches no nodes and a negated one matches every node (#1879).

- **GFQL Cypher UNION on cuDF**: a UNION whose branch is served by a pandas fast path no longer fails with `TypeError` under `engine='cudf'`, and branches that disagree on a non numeric value type, such as a boolean or string next to an integer, raise a typed `NotImplementedError` like polars instead of a bare `ValueError` or silently turning `true` into `1`. Categorical columns are compared and combined by their values, as on pandas, so compatible categories return their values and an integer next to a string categorical declines with the same typed error (#2231).

- **GFQL Cypher grouping by a `name` column on cuDF**: aggregates grouped by a property called `name`, such as `RETURN n.name, count(*)` and `MATCH (a)-[:R]->(b) RETURN b.name AS key, count(a)`, no longer fail on cuDF with "The truth value of a Series is ambiguous", in the row pipeline and in the single hop grouped aggregate fast path. The fast path also serves on cuDF when an edge endpoint column is named `name`. pandas and polars run the same code as before (#1946).

- **GFQL Cypher pattern predicates with aggregates**: a pattern predicate in `WHERE`, such as `MATCH (n) WHERE (n)-->() RETURN count(*)` or its `NOT` form, keeps the matched node's properties, so aggregates over the result return the right counts on pandas and no longer fail on cuDF. Absent properties in strict mode raise `GFQLSchemaError` (#2216).

- **GFQL Cypher backslash escapes**: a backslash in a string literal is decoded once in every row expression, so `NOT`, `OR`, and nested predicates match the same rows as a plain `WHERE`; for example `NOT n.ip =~ '10\\..*'` no longer matches every row (#2215).

- **GFQL Cypher whole node results of traversal patterns**: `RETURN DISTINCT x` on a traversal now follows openCypher semantics, matching the property projection of the same query: relationship uniqueness within a `MATCH`, paths of exactly `min_hops..max_hops` relationships, the start node for undirected variable length when a cycle returns to it, and the zero length match for `*0..n`. Whole node results without `DISTINCT` are unchanged (#2221).

- **GFQL Cypher reentry row multiplicity**: a whole row carry through `WITH` that feeds `OPTIONAL MATCH`, and non optional nested reentry, keep duplicate binding and seed rows instead of collapsing them; genuinely ambiguous identities still decline with a typed error (#1935).

- **GFQL native polars scalar carry reentry**: Cypher reentry that carries scalar columns through `WITH` now runs natively on polars instead of raising `NotImplementedError` (#1712).

- **GFQL seeded typed hops with duplicate seed IDs**: when the matched seed node IDs are duplicated, the seeded typed hop fast path declines so the full path keeps row multiplicity, matching pandas, polars, and cuDF (#2034).

- **GFQL Cypher temporal parameters**: a zoned ISO string passed as a Cypher parameter, such as `WHERE n.ts > $since` with `since = '2021-01-01T00:00:00Z'`, is compared like the same literal instead of silently returning no rows (#1949).

- **GFQL temporal string filters**: an equality filter that compares a datetime or duration column with a string parses the string first, so parseable naive timestamps and durations match, and a string that cannot be parsed for the column raises the typed `GFQLSchemaError` E302 instead of silently returning no rows (#1949).

- **GEXF import endpoint attributes**: edge attributes whose title collides with an endpoint binding keep their original names and values on import; only the endpoint fields move to collision safe internal columns (#2212).

- **cuGraph graph returning algorithms and `src`/`dst` bindings**: algorithms that return a graph no longer create duplicate cuDF columns when the endpoint bindings are `src` and `dst`, keep the caller's source and destination bindings, and preserve the original edge attributes on retained rows (#2211).

### Documentation

- **Hybrid planner polling**: the internal `.agents` planner workflow keeps polling an external worker while it is presumed running, instead of ending on mailbox silence (#2223).

## [0.61.1] - 2026-10-21

### Fixed

- **Chained `compute_igraph` calls preserve custom-named edge attributes**: edge attributes named `source` or `target` are restored to their original column names after a round trip when endpoint bindings use other names, so repeated igraph calls no longer accumulate collision renames or fail on duplicate columns. Attributes that collide with the final endpoint bindings are moved to unique generated names rather than merging with endpoint columns (#2204).

- **GFQL Cypher quoted ORDER BY aliases**: quoted aliases containing spaces or escaped backticks can now order values in pandas, Polars, and cuDF lowering, including aggregate outputs. Quoted output names keep their own binding identity when their text matches another aggregate expression, and unresolved quoted aliases retain structured validation errors (#2205).

### Documentation

- **Added planner and worker coordination skills**: these internal `.agents` workflows describe implementation planning, focused evidence, review handoffs, and lightweight heartbeat coordination (#2206).
## [0.61.0] - 2026-10-18

### Added

- **GFQL relationship-type adjacency sidecars** (#2184): `gfql_index_edges(..., type_column=..., type_values=...)` explicitly builds forward and reverse adjacency indexes for selected string or integer relationship values. Matching queries can narrow candidate edge rows while retaining the full edge predicate and canonical results; queries without a live sidecar use ordinary adjacency. Sidecars are built at graph setup, share neighbor arrays with ordinary indexes, and appear as `typed:` rows with incremental CSR bytes in `show_indexes()`. Typed options are keyword-only. cuDF builds may add overhead on dense-community shapes, and sidecars must be rebuilt after rebinding or changing edges.

- **GFQL Cypher backtick identifiers**: property names, aliases, labels, relationship types, and map keys can preserve spaces, dots, hyphens, escaped backticks, and reserved words through parsing, binding, lowering, and rendering. Unterminated backticks remain syntax errors, and unquoted dotted-property semantics are unchanged (#2198).
- **GFQL node-type segments and indexed destination filtering** (#2192, #2193): `gfql_index_node_types(..., type_column=..., type_values=...)` explicitly builds node row-position segments for selected scalar types or Boolean labels. Matching seeded wavefront hops can narrow source and destination candidates while retaining canonical node filters and results; queries without a live segment use the ordinary paths. A simple Polars plain-chain destination node predicate may additionally lower into an indexed direct hop; this narrow lowering is separate from general node-segment support. Segments are built at graph setup, appear as `typed_node:` `node_type_segment` rows in `show_indexes()`, and selective drop supports all segments, one column, or one segment.
- **GFQL Cypher aggregates over relationship rows**: in a single required `MATCH`, aggregates such as `MATCH (a)-[r]->(b) RETURN a, count(*), sum(r.w), collect(b.id)` run on per-path binding rows, so group keys and arguments can reference any node or relationship alias, including `DISTINCT`, post-aggregate arithmetic (`count(b) + 1`) and multi-alias keys. These shapes previously raised unsupported-query errors.
- **GFQL `DateTimeValue.from_epoch`** (#2197): construct an explicit UTC instant from epoch seconds or milliseconds with `unit="s"|"ms"`; typed wire datetime values accept the equivalent `{"type": "datetime", "value": ..., "unit": "s"|"ms"}` form.

### Fixed

- **GFQL comparison predicates and typed wire inputs reject numeric-versus-datetime comparisons**: a bare integer no longer silently compares as an opaque unitless value against a datetime column. Use a typed ISO datetime value or explicit `DateTimeValue.from_epoch` UTC epoch units. There is no default epoch unit, and `epoch_ms` predicate flags are rejected (#2197). This boundary does not change all mixed-type Cypher `EQ`/`NE` semantics.
- **GFQL Call runtime failures use structured `E306`**: exceptions from safelisted handlers are wrapped as `GFQLCallExecutionError` with the handler name, requested engine, original exception type, and original exception as `__cause__`; input/reference validation retains its existing structured codes (#2199).
- **GFQL index byte reporting is engine-aware** (#2201): `show_indexes()` reports Polars and cuDF sidecar/segment bytes without assuming a pandas-only Series interface.

- **GFQL Polars indexed connected bindings**: the default planner gate now admits moderately sized key frontiers and edge gathers. Measured on LDBC SF1 IC4; other families showed no regression, and the relaxation is not claimed to generalize. Explicit cost-gate overrides still take precedence; other index paths and engines retain their defaults.

- **GFQL indexed traversal uses faster sorted uniqueness**: integer index arrays with at least 128 entries and Boolean arrays with more than one entry use sorted deduplication, avoiding the slower `numpy.unique` path. Measured on NumPy 2.4; applies on all versions. Tiny integer arrays retain native `unique` because the extra sort/mask setup can cost more there; tiny Boolean arrays favor sorting. Other dtypes and cuPy retain their existing uniqueness semantics. IC4 benchmark evidence and follow-up are tracked in graphistry/pyg-bench#303.

- **Graph algorithms on Polars-bound graphs** (#2025): `compute_igraph`, `layout_igraph`, `compute_cugraph` and `layout_cugraph` accept graphs bound to Polars `DataFrame` or `LazyFrame` frames. igraph runs on pandas and cuGraph on cuDF (via Arrow); results return as eager Polars frames with node id, source, destination and edge id dtypes preserved. The frame conversion helper is shared with GFQL `call()`.
- **Layouts on Polars-bound graphs** (#1966): `circle_layout`, `tree_layout`, `ring_categorical_layout`, `ring_continuous_layout`, `time_ring_layout`, `group_in_a_box_layout`, `modularity_weighted_layout`, `mercator_layout` and `fa2_layout` accept Polars `DataFrame` or `LazyFrame` frames. They run on pandas and return eager Polars frames, instead of crashing or silently returning pandas. Layouts with backend support honor an explicit engine; Mercator has no `engine` parameter, and tree's legacy `engine='cudf'` keyword still runs on pandas.
- **GFQL indexed bindings relationship uniqueness** (#2177): the indexed connected-bindings and array path-bag routes could bind one relationship to two hops of a Cypher MATCH pattern (for example `(a)-[:K]->(b)<-[:K]-(c)` returned `c = a` through a single edge) under the default `use`/`auto` index policies. Both routes now drop paths that reuse an edge whenever two hops could match the same relationship; hops with pairwise-distinct edge types skip the check. With uniqueness enforced, undirected hops in multi-hop patterns are admitted to the indexed path.
- **GFQL Cypher `count(DISTINCT <alias>)` on binding rows**: counted the active alias instead of the named one, so `MATCH (a)-[r]->(b) WITH a, count(DISTINCT b) AS c` returned 1 per group. It now counts distinct `b`; on Polars the shape runs natively instead of declining.

## [0.60.0 - 2026-10-08]

### Added

- **GFQL unseeded LIMIT** (#2129): unfiltered directed single-hop pandas/cuDF queries limit wide property gathers after a canonical walk over endpoint columns, preserving binding order and parallel edges.

- **GFQL indexed cross-alias OR** (#2157): selective node equality or membership branches of a directed single-hop Cypher query union original edge candidates before canonical binding materialization, preserving branch overlap and parallel edges.

- **GFQL native Polars membership hops** (#2156): directed single hops with integral seed memberships reuse the shared seed admission and resident indexes, preserving typed filters, aliases, and input table order.

- **GFQL intermediate graph indexes** (#2148): graph-preserving Cypher `graphistry.create_index.write` / `graphistry.drop_index.write` stages and index operations inside native `ref()` chains; Polars index calls build on native frames for later stages to reuse.

- **GFQL explain predicate coverage** (#2141): unsupported property encodings report `not_index_coverable`; property and adjacency cost decisions identify the index kind, with `scan_cost` reserved for actual cost comparisons.

- **GFQL float property indexes** (#2141): node and edge properties support native float candidates with exact canonical residual comparisons, preserving signed zero, infinities, precision, ordering, and null/error semantics. Null and NaN rows are excluded from index keys.

- **GFQL categorical and timestamp property indexes** (#2141): native category dictionaries/codes and non-null timestamp keys support node and edge candidate gathers while preserving labels, dtypes, units, timezones, residual predicates, and input row order. Ambiguous query conversions retain canonical scan behavior.

- **GFQL nullable integer property indexes** (#2141): node and edge property indexes gather non-null integer keys while preserving original row positions and signed/unsigned precision. Empty and all-null integer columns build empty indexes; null query values retain canonical filtering.

- **GFQL string property indexes**: `node_prop` and `edge_prop` support string equality and membership keys, including nullable text. Native string dictionaries feed shared integer CSR gathers; duplicate keys, input order, residual filters, and exact Unicode equality are preserved. Indexed node seeds and direct node filtering report actual property gathers in explain traces.

- **GFQL `edge_prop` indexes** (#2141): `CREATE GFQL INDEX FOR edge_prop ON (txn_id)` and `create_index("edge_prop", column="txn_id")` build per-column CSR lookups. Integer edge equality and membership predicates gather matching candidates in input order, preserve duplicate property values, and reapply residual filters. `gfql_explain` reports actual property-index selection and cost declines; stale indexes and `index_policy="off"` retain the scan path. Supported on pandas, cuDF, and Polars.

### Fixed

- **GFQL Polars temporal traversal** (#2161): valid timestamp predicates with no matching edges return empty results through native and Cypher traversal.

### Documentation

- **GFQL performance measurements**: shorten shared measurement notes while preserving benchmark values, methods and dates.

- **GFQL docs say how indexes behave in graph pipelines**: stages that run on the indexed graph use its indexes, while a stage over a graph derived earlier in the same query scans, because Cypher cannot yet index a derived graph inside the query (#2148). The indexing page adds a "Graph pipelines" section with a runnable native `let()` example that indexes the derived graph, notes that this index is rebuilt on every call, and explains that `used_index` is `True` when any stage used an index, so `steps` shows which. The Cypher page's `GRAPH { }` section points to it.

- **The GFQL indexing page is rewritten in plain language and brought up to date**: each section now leads with what a reader needs, and the page no longer cites release numbers or implementation details that may change. Three statements were out of date and are corrected, each re-checked on master: building indexes on Polars frames with the default engine keeps them Polars (the page said to pass `engine='polars'`); multi-hop, multi-alias and `IN`-list queries use indexes on Polars as well as pandas (the page said the Polars chain engine was not covered); and a query that starts from a column with a `node_prop` index uses it (the page said the seed falls back to a scan). The page now also says that in-place edits to a bound table may not be detected and need a rebuild, and that `index_policy='force'` can build indexes as well as `'auto'`.

- **The indexing page's index-kind table shows how to create each kind and what it corresponds to in SQL**: each of `edge_out_adj`, `edge_in_adj`, `node_id` and `node_prop` now lists its Cypher DDL, its Python call (`g.create_index(...)`) and its JSON wire op, each checked to build the index on master, and says which SQL index it is analogous to: foreign key indexes on the edge table's source and destination columns, the node table's primary key index, and an ordinary column index.

## [0.59.3 - 2026-10-05]

### Changed

- **GFQL index support that does not exist yet now says so and points at the tracking issue (#2141)**: `CREATE GFQL INDEX FOR edge_prop ...` used to fail as "Malformed GFQL INDEX DDL", and a `node_prop` index on a string, float, boolean, categorical, timestamp or nullable column failed with a message that did not say whether support was coming. Both now raise `GfqlIndexNotImplementedError`, naming the kind or the column's dtype, listing the supported kinds, and linking https://github.com/graphistry/pygraphistry/issues/2141. The same error comes from the Cypher DDL (alone or leading a query), the `CreateIndex` wire op, and `create_index`. It subclasses both `NotImplementedError` and the existing `GfqlIndexUnsupportedError` (a `ValueError`), so existing `except ValueError` handlers keep working and `gfql_index_node_props` still skips unindexable columns. Genuinely unknown kinds and broken statements still raise as before.

### Documentation

- **The 0.59.2 `WHERE a.id IN [...]` number is restated from a benchmark-host receipt**: on 100k nodes / 500k edges with 50 seed ids and the node-id and adjacency indexes resident, the query took 2,713 ms before #2117 and takes 5.24 ms on 0.59.2 (518x; pandas on a GB10, 15 timed queries per arm from three processes, same rows on every arm), and 2,723 -> 33.7 ms without indexes. The subgraph form `GRAPH { MATCH (a)-[e]->(b) WHERE a.id IN [...] }` was rejected with a validation error before and now answers in 0.93 ms index-served. The 0.59.2 entry's 4 s -> 10 ms came from a developer workstation; the receipts are pyg-bench `results/gfql-cypher-in-seed-list-20261004` (graphistry/pyg-bench#288).

- **GFQL docs catch up with what the 0.59.x indexes and search do**: the indexing page said a seed list (`WHERE m.id IN [...]`) inside `GRAPH { }` takes the scan path; it takes the index in the row form, the `GRAPH { }` form and the native `is_in` chain, and the runnable example now shows all of it with its `gfql_explain` check. The same page lists the `gfql_explain` `decision_code` vocabulary, which was only in the 0.59.0 changelog. The Cypher page gains the three-valued contract of `x IN [...]` (#2123) and says how a numeric `searchAny` term over a datetime column is answered without rendering the column, pointing at the pyg-bench lock that measures it.

## [0.59.2 - 2026-10-04]

### Added

- **GFQL index DDL accepts the Cypher optional spellings**: `CREATE GFQL INDEX [name] [IF NOT EXISTS] FOR <kind> [ON (col)]` and `DROP GFQL INDEX name [IF EXISTS]` parse to the same ops as the existing `ON col` / `DROP GFQL INDEX [IF EXISTS] name` forms; misplaced options (`IF EXISTS` on CREATE, `IF NOT EXISTS` on DROP, unbalanced parentheses) stay malformed.
### Documentation

- **The 0.59.1 `searchAny` datetime number is restated from the receipt pyg-bench holds for the shipped tree**: on 30M rows the opening keystroke answers in 101 ms where rendering the column takes 40.3 s (398x; pandas on a GB10, nine runs from three lane files, every arm checked equal to the rendered answer, `results/gfql-searchany-datetime-lock-20261003`). The 43.7 s -> 412 ms figure in the 0.59.1 entry came from a one-off harness that was never committed, and pyg-bench could not reproduce it; the lock that replaced it is re-checked in its CI on every pull request.

### Infrastructure

- **CI: `test-polars` and `gfql-routes-off` start without waiting on `test-gfql-core` (#2042)**: the two lanes gate on `test-minimal-python` and `python-lint-types` respectively, which takes the 10-minute core lane off their critical path; the lanes themselves are unchanged.

### Performance

- **GFQL Cypher: string comparisons on large text columns no longer scan every value to guess the column's type** (#2116 item 3c). A predicate such as `WHERE a.id IN [...] OR b.kind = 'x'` compares across two aliases, so it runs over the whole join table; there the evaluator spent most of its time testing every value against date, time, list and map patterns before the comparison itself (545 ms on pandas, 402 ms on cuDF at 100k edges locally, against 26 ms for the plain `IN`). Each type rule is an all-rows conjunction, so a sample that fails it rules the column out before the column is rendered or scanned: on 100k rows an object column of timestamps goes from 331 ms to 6 ms for the temporal check and from 230 ms to 6 ms for the list check, and a plain string column from 157 ms to 5 ms. Answers are unchanged on 30 adversarial column shapes (nulls first, a failing value past the sample, all-null, empty, shorter than the sample, category, string dtype, bytes, Decimal, nested and mixed element types), with one correction: a column mixing array values with list-looking *text* is no longer read as a list column, which it was only because the string-detection comparison raised on the array and the error was swallowed.
- **GFQL native op-lists seeded on a set of ids take the resident index** (#2116 item 3a). `[n({"id": is_in(seeds)}), e_forward(), n()]`, or a plain list of ids, ran the scan and `gfql_explain` recorded nothing, while the scalar seed `n({"id": 5})` and the Cypher form took the index. The native lanes now look the ids up in the node-id index, or in a resident property index when the seed is on another column, and `gfql_explain` reports it (`native_seeded_hop` / `native_seed_lookup`, `index_selected`); when no usable index is resident they record that too. Non-integer or boolean members and sets on other columns keep the scan path and its rows.

- **GFQL Cypher `MATCH (a)-[e]->(b) WHERE a.id IN [...]` runs in 10 ms instead of 4 s** on 100k nodes / 500k edges (pandas, 50 seeds, resident `node_id` + `edge_out_adj` indexes; 62 ms without them), through three changes that compose: `x IN [literals]` is one vectorized membership test in the row pipeline instead of a Python loop over rows x elements (4,004 -> 101 ms); the row pipeline migrates the resident adjacency index onto the edge frame it tags with a per-edge identity, so a hop inside a Cypher query reaches the index the way a native hop does (-> 67 ms, `gfql_explain` now reports the hop as `index`); and `WHERE alias.prop IN [scalar literals]` seeds the MATCH pattern as an `is_in` filter the way `alias.prop = literal` already does, so the seeded lanes see the seed (-> 20 ms); and the indexed bindings kernel accepts a membership seed on the node-id column, so the seeded pattern is served from the indexes without first running it unseeded (-> 10.5 ms). Lists holding null keep their three-valued WHERE evaluation; the null/NaN/empty-list rules are pinned against the loop they replace. Found verifying the multi-seed example for the `index_adjacency` docs (#2116).

### Fixed
- **GFQL Cypher: `x IN [...]` is unknown on exactly the rows where `x = ...` is unknown** (#2123). On pandas a float column stores a Cypher null as NaN, and `IN` read that cell as a value while the comparison operators read it as null, so `NOT (t.score IN [1, 2])` kept the null row and `NOT (t.score = 2)` dropped it in the same query; cuDF, which stores a real null, dropped it both ways, so the engines disagreed too. A column cell now reads null the way `=` reads it, in both the vectorized `isin` lane and the per-row loop. A NaN *literal* is unchanged: it stays a value that equals nothing, as it does under `=`. Pinned on pandas, polars and cuDF, with the null-element and empty-list cases on both sides.

- **GFQL Cypher: a `WHERE` that excludes every row now returns no rows instead of raising** (#2116 item 3b). `NOT (alias.col IN [...])` covering every value raised "AST evaluator unsupported" on pandas; `alias.col IN [...]` matching nothing raised "cudf does not support mixed types" on cuDF; an empty list comparison raised "Lengths must match". Tri-valued results are typed boolean even when empty and a comparison with a zero-row operand answers a zero-row mask, so the predicate is evaluated like on any other frame and an absent property is still reported under `strict`; pinned for `IN`, `NOT IN`, temporal `IN`, and list comparisons on pandas and cuDF.
- **GFQL Cypher: `NOT (alias.col IN [...])` no longer drops rows when the query runs through a resident index** (`index_policy='force'` returned 96 rows where the scan returned 111, and temporal `IN` returned none). Every series the expression evaluator returns now leaves on the table's own index, so each producer -- row values, tri-valued masks, list comparison, quantifiers, list comprehensions, range, subscript, slice, concatenation -- agrees with the label-aligned `NOT` and `AND`/`OR` builders whatever frame the index path hands in; pinned with force/use/off parity tests for each shape, and on cuDF.

## [0.59.1 - 2026-10-03]

### Added

- **GFQL: index DDL can travel with the query that uses it, in one `gfql()` call** (#2119). Leading `CREATE GFQL INDEX ...;` statements in a Cypher string build first and the rest runs on the indexed graph; `CreateIndex`/`DropIndex` wire ops are accepted at the front of a chain list, in a `let()` binding and in chain JSON, as the new `call('create_index', {...})` / `call('drop_index', {...})` ops they normalize to. Each fused form is pinned to be served by the same index seams as the two-step form. `ShowIndexes` and a drop-by-name stay standalone and say so.

- GFQL `searchAny` / `search_nodes` / `search_edges` now search **datetime** columns when the term is numeric, matching what the viz inspector displays rather than `repr`: a timestamp renders as the inspector's moment format (`Jan 5 2024, 3:04:05 am UTC`), so `"2024"` finds rows in that year. Datetimes previously declined. The zone is a `temporal_tz` parameter (default UTC) because the inspector renders in the viewer's zone, which a server cannot know — and the zone is not cosmetic, since it decides which day a timestamp lands on and therefore which rows match. Verified byte-identical to real `moment-timezone` on 3000 timestamps across 12 zones, including both DST directions, half- and quarter-hour offsets, and zones whose abbreviation changes seasonally.
  - Searching a datetime column means rendering it, which a numeric-term search now pays for on every datetime column present: on a 300k-row frame one datetime column takes a `searchAny` from 77ms to 629ms, about three times what a float column added when #2089 gated floats in the same way. A term that is not numeric does not gate datetime columns in and pays nothing, which is pinned by spying on the renderer rather than by timing.
  - pandas and polars render every zone and answer identical rows; polars matches pandas on 2968/3000 fuzz cases, the residue being `Africa/Casablanca`, where polars' bundled timezone database and Python's disagree about its future DST. cuDF matches at UTC (0/5000 mismatches on a GB10) and declines any other zone rather than mislabel it: cudf 26.02.01's `strftime` ignores `tz_convert`, answering `UTC` for `%Z` whatever the zone and reading the underlying UTC instant for `%p`, so an `Asia/Kolkata` column would render the right hour beside the wrong meridiem.
- GFQL `searchAny` / `search_nodes` / `search_edges` now search **float** columns when the term is numeric, matching what the viz inspector displays rather than `repr`: fractional values render to a fixed number of decimals (so `0.1 + 0.2` is found by `"0.3"` and never by `"0.30000000000000004"`), whole values render without a trailing `.0`, and NaN plus the Int32 sentinel `2147483647` display nothing and never match. Precision is a `float_precision` parameter (default 4). This removes the previous cuDF float decline and the polars float exclusion (#1695).
  - Only pandas can reproduce the inspector's half-away-from-zero rounding; polars and cuDF round half-to-even, so a value whose `float_precision+1`-th decimal is exactly 5 renders one unit lower there. Measured on 26,008 realistic column values: pandas 100%, cuDF 99.996%, polars 99.931% agreement with the UI. Pinned in `test_known_cross_engine_divergences.py`.

### Changed

* GFQL polars: `prune_to_endpoints` on a single-hop edge is a typed decline (`NotImplementedError`, use `engine='pandas'` or `'cudf'`); the plain single-hop branch and the full polars traversal used to admit it and silently return both endpoints where pandas keeps the arrival side. Variable-length hops keep their native pruning (#2053).
* GFQL: the general chain path keeps integer and boolean node attribute dtypes on a closed graph: the endpoint-closure backfill now appends only endpoints missing from the node frame instead of concatenating every endpoint id and deduplicating afterwards, which widened the attribute columns to float on every route that fell through the hot paths (#2058, chain seam; the row-pipeline pivot dtypes are a separate item).
* GFQL: the chain specializations move into `graphistry/compute/chain_specializations/{admission,hotpaths}.py` (pandas/cuDF single-node lane, seeded typed single hop, seeded typed RETURN-destination) and `graphistry/compute/gfql/lazy/engine/polars/chain_specializations/{admission,hotpaths}.py` (polars plain single-hop branches, seeded lane, RETURN-destination), each lane next to the admission predicate the dispatcher calls (`native_fast_path_admits`, `polars_plain_single_hop_admits`, `polars_seeded_lane_admits`); `chain.py` and the polars chain only dispatch, `chain_fast_paths.py` keeps the shared seed/index helpers. No route admits or declines anything it did not before. Tests mirror the new paths and filter one shared shape corpus per route with the route's own gate; `GFQL_ROUTES_OFF=<route,...>` (test conftest) makes named hot paths decline so every existing test replays through the other routes, and `bin/test-routes-off.sh` reports the per-route divergences.
* GFQL: the wavefront seed-rediscovery rule moved out of `hop.py` into `graphistry/compute/gfql/seed_rediscovery.py` (pandas/cuDF) and `graphistry/compute/gfql/lazy/engine/polars/seed_rediscovery.py` (polars); `undirected_rediscovered_seed_ids` (an internal helper) is gone.

### Performance

- **GFQL `searchAny` over a datetime column answers a live, as-you-type search on 30M rows in 412ms instead of 43.7s** — 106x, measured on a GB10 with every arm checked equal to the rendered answer. A numeric search term cannot straddle two fields of the inspector's date format, because the separators between them are a space, a comma and a colon and a term may contain none of those. So the rendered text is never needed: the search becomes membership tests over narrow integer arrays for day, year, hour, minute, second and zone, and a term selects a handful of the at most sixty values a field can take. The components are built once per column and zone and held in a 512MB LRU keyed by a digest of the timestamps' own buffer — not by identity, which serves a stale answer once a frame is mutated in place, and order-sensitively, since a sorted column is a different index. Applies to pandas; polars still renders (399ms at 1M, 4.3s at 10M) and cuDF is unchanged.
- GFQL: seeded fixed-hop chains on the indexed bindings path do less per-hop frame work — an array-side join estimate, the endpoint filter evaluated before the wide node gather, the endpoint semi-join skipped when it is the identity, and (polars) a searchsorted path expand join — and a bare `rows()` immediately followed by `select` attaches only the properties the select reads (`rows(attach_prop_columns=...)`) on pandas, cuDF, and polars. Same rows, order, and dtypes; LDBC SNB IC8 `recent-replies` on polars drops from about 24 ms to 11 ms locally (#2084).
* GFQL: an undirected `hop()` on pandas and cuDF hash-deduplicated the doubled edge frame (both orientations, 2E rows) on (from, to, edge id) before traversing, once per hop call and three times per chain; every consumer already dedups on the edge id, so the frame is now the plain concat the polars hop uses. Measured locally and not published: the block itself went from 7.1 s to 1.4 s on an 8M-edge frame on pandas and 50 ms to 17 ms on cuDF; the benchmark numbers are re-measured in pyg-bench.
* GFQL latency: this release closes a set of point-lookup regressions found while re-measuring the LDBC SNB Interactive shapes, and adds the gates that stop them coming back. Regressions fixed: every Cypher string query on a wide pandas node table re-scanned the object columns to key the compile cache (#2029); an undirected multi-hop paid a per-edge Python loop in the seed-rediscovery rule (#2023) and a whole-frame dedup of the doubled edge frame on pandas and cuDF; the LDBC IS1 form (a seeded hop returning properties of both aliases) and the seeded single-node lookup ran the full chain with no index consulted; native op-list chains scanned the node table for a seed given on a non-binding property even with a node-property index resident, declined named patterns that the chain fast path could serve, and on polars never consulted the resident seed indexes at all (#2027, #2033; now served through the resident node-id, adjacency and node-property indexes on pandas, cuDF and polars, with the engagement visible in `gfql_explain`). Gates added: `test_gfql_latency_contract.py` (fast path served plus a bounded ratio to plain frame ops for the basic shapes on pandas, polars and cuDF), `test_hop_scaling_pin.py` (undirected 2-hop cost bounded relative to two plain joins), and, in the private benchmark repository, a point-latency sentinel on the real SF0.1 fixture with absolute sub-10 ms thresholds that runs on every release candidate before the documentation numbers are re-vendored, plus an exporter gate that fails any unexplained slowdown or new loss in the published cells. The sentinel also times native op-list twins of the same shapes with untimed receipts of the route that served them and value parity with the full path, so a fast path that stops engaging is reported rather than hidden behind a still-correct answer.

### Fixed

- **`circle_layout()` entry guards (#1968)**: an edge-only graph no longer crashes with `TypeError: object of type 'NoneType' has no len()` — nodes are materialized before they are counted, matching every other layout on the surface. Counting after materialization also fixes the stale count behind it: a graph carrying a node table with no node binding had its edge-derived replacement laid out at the *old* table's length, which surfaced as `AssertionError: NaN values detected in x positions`. The no-argument form on a graph without `x`/`y` positions now raises a `ValueError` naming the documented precondition (pass `bounding_box=` or have positions) instead of a bare `KeyError: 'x'`. A partition-keyed `bounding_box` frame with duplicate `partition_key` values now raises a `ValueError` naming the duplicated keys instead of a pandas `IntCastingNaNError` from the row-multiplying merge — on cuDF the same frame surfaced as `ValueError: CuPy currently does not support masked arrays`, and both engines now give the same typed message — and one missing `partition_key`/`cx`/`cy`/`w`/`h` says which columns are missing instead of raising `KeyError` from inside the merge. A partition-keyed frame passed *without* `partition_by` — the frame is then iterated as if it were the 4-tuple — says so instead of `ValueError: too many values to unpack (expected 4)`. A null value in a `partition_by` column raises a `ValueError` naming that column, where the old message — `Unexpected NaNs in node indices` — sent the reader to node ids; `groupby(...).cumcount()` returns NaN for a null group key, so the node indices were only the messenger. Based on #2008 by @SAY-5.
  - The engine comparison that chose between the two angle formulas, `engine_concrete in [EngineAbstract.CUDF, 'cudf', 'Engine.CUDF']`, was always `False` — `engine_concrete` is an `Engine`, a different enum that is not a str-enum — so the arm was selected only by a `hasattr(node_idx_relative, 'to_pandas')` duck-type that happens to track cuDF. The arms differed in one thing: the CPU arm's `.fillna(0.0)` turned a NaN angle into angle 0 where the GPU raised. There is now one expression for both engines, and a NaN angle is unreachable — the node indices and the per-partition sizes are each already checked and a partition is never empty — so the existing `Unexpected NaNs in node angles` check is the single backstop. cuDF and pandas are pinned to identical positions on a GB10.
- **Engine coercion can still name the engines when it degrades**: `ensure_engine_match` returns the original graph rather than crash a user's workflow, and its handler reports which engines it saw — but those names are resolved inside the same `try`, so a failure early enough left them unset. The handler papered over this with `'nodes_engine' in locals()`; the names are now simply bound before the `try`, and the degradation contract is pinned by tests for a failure both before and after they are resolved.
- **`adjacency_membership_keys` no longer depends on its direction argument being one of three strings to have bound anything**: `oi` and `ii` were each assigned only under their own direction check, so an unrecognized direction reached `assert oi is not None` with nothing bound and raised `UnboundLocalError` instead of the assertion. Both are initialized up front; the existing asserts now say what they were written to say.
- **`from_igraph` determines its node ID column without a bookkeeping flag**: the branch that un-swizzles integer vertex IDs tracked whether it had found a matching column in a separate `found` boolean, so the column name was bound inside the loop and read outside it. Binding `node_id_col = None` up front and testing that instead removes the flag and the possibly-unbound read. Behaviour is unchanged; round-trips through igraph produce byte-identical edge frames for named vertices, integer vids and a bare attribute-less graph.
- **Two feature-pipeline functions raised `UnboundLocalError` on reachable inputs**: `transform()` bound `X` only inside its `nodes`/`edges` branches, while `y` and `T` beside it were pre-initialized, so any other `kind` — and `kind` is a plain `str` that `FastEncoder` does not validate — crashed at the first `X.empty`; and `get_numeric_transformers()` returns `ndf_` unconditionally but assigned it only when `ndf is not None`, so passing `None` crashed, where the sibling `y_ = y` had the same shape and worked. Both now bind on every route, matching the idiom already used beside them.
- **Three layout paths read a local that an earlier branch may never have bound**, so the failure mode was `UnboundLocalError` rather than the intended behaviour. `GraphBase.__init__` read the component `s` in its connectivity check even when no edge ever assigned it (reachable when vertices arrive with a component already set); it now initializes to `None`, which the existing check already treats as unconnected. `tangents()` appended the leaked loop variable after the loop to repeat the final tangent; it now appends by value. `mercator_layout` bound `cupy` only inside its import guard and gated on a separate `use_cupy` flag; the flag is folded into `cp is not None`. No behaviour changes: `tangents` was verified identical on every input, and the mercator cupy branch was verified equal to the numpy branch to 1e-9 on a GB10 (cudf 26.02.01, cupy 13.6.0) including equator and ±89° cases.
- **`PlotterBase`'s swallow-and-continue paths are exercised rather than assumed**: the five `maybe_*` optional-import helpers (cudf, dask_cudf, dask.dataframe, pyspark, polars) now have tests pinning that each returns `None` when its library is absent and the module when present, which is the contract engine dispatch is built on; and two `except:` guards that must never be able to fail an upload — a failure inside `infer_labels`, and an edges table whose `len()` raises — are pinned with tests that fail if the guard is removed. No behaviour change: a bare `1` used as a no-op statement becomes `pass`, and two no-ops that merely followed a `logger.debug(...)` are deleted. Retires 9 findings from the pyright ratchet.
- **`graphistry.outliers` is importable again without matplotlib**, which is not a dependency, so this was the default install. The module guards its optional imports with `try`/`except` and binds each name to `None` on failure, but two things defeated that: `import matplotlib.font_manager` binds `matplotlib`, and that name was missing from the fallback list (`outliers.py:162` would have raised `NameError`); and `get_outliers`' signature annotates `Union[np.ndarray, pd.DataFrame]`, evaluated at `def` time, so with `np = None` the module raised `AttributeError: 'NoneType' object has no attribute 'ndarray'` before reaching any function. Annotations are now lazy (`from __future__ import annotations`) and the fallback list is complete, so the module imports and degrades as it was written to. Nothing inside `graphistry/` imports it, so this only affected callers of `graphistry.outliers` directly.
- **An optional-import guard no longer leaves a name unbound on the path that skips it**: `if polars: import polars as pl` in `compute/gfql_unified.py` makes `pl` a function-local, so the pandas path left it unbound rather than falling back to any module-level binding. Both arms are guarded by the same flag, so no behaviour changes; the binding is made explicit instead.
- GFQL Polars: id-set membership (`is_in`) is spelled per installed polars version by one helper (`membership.is_in_ids`): the imploded RHS on polars >= 1.28, the bare Series RHS below it. Fixes `ComputeError: shapes don't match ... 'is_in'` on polars 1.21 (RAPIDS 25.02) for hop endpoint resolution, the seeded chain lanes, and EXISTS/OPTIONAL row ops, and removes the remaining bare-Series deprecation warnings on polars >= 1.28 (#2082, #1938).
- GFQL: record whole-entity projection kind and presence independently of identity columns, so adapters distinguish unlabeled entities, property returns, and absent entities; preserve presence through OPTIONAL null-fill and reentry (tck-gfql#200).
- GFQL: explicit `polars-gpu` row aggregation collects the aggregate plan on GPU; unsupported aggregation plans raise a structured operation decline (#2075).
- GFQL: reject malformed aggregation sources during validation while preserving literal column names and valid expressions (#2076).
* GFQL Polars: property returns from multiple aliases gather existing columns directly around the endpoint joins, avoiding expression-plan overhead.
* GFQL Polars: single-node property returns gather columns directly, removing expression-plan collection from this fast path.
* GFQL: indexed scalar node and directed single-hop queries followed by `rows(source=...)` and optional `select(...)` now produce row tables directly on pandas, cuDF, and Polars. Joined property projections preserve repeated edge matches without constructing full traversal results.
* GFQL: indexed scalar equality filters no longer retain null-valued rows when the comparison produces a nullable boolean mask.
* GFQL: a native chain whose edge alias is named like the source, destination or edge-ID binding column silently overwrote that binding on pandas and cuDF (the seed's edges vanished, or the edge ids became `True`) and raised a raw polars `SchemaError`; it is now the same typed decline (E108) the node-ID collision already gets, on every engine, before execution — the rule the Cypher route already applied (#2050).
* GFQL polars: a colliding alias no longer leaves the internal `__gfql_shadow_restore__<alias>__` column on op-list results; the chain keeps the shadowed values under that name only while a compiled Cypher pipeline runs (its row pipeline reads them back), and on `gfql([...])` / `chain([...])` the marker simply shadows the column as on pandas and cuDF. Nothing is stripped from results: user-defined columns and pipelines composed from successive `gfql` calls are untouched.
* GFQL: a multi-hop step (`hops=2`, `to_fixed_point`) whose edge alias shares its name with the column its own filter uses raised `incompatible-column-type` on pandas and cuDF; the backward re-execution now reads the graph's edge columns for that step, so the eager engines serve it like the single-hop form and return the same rows as polars (#2049).
* GFQL: one alias-shadowing contract on every engine for op-list chains: an alias named like a column of the frame it marks becomes the boolean marker under that name (pandas, cuDF and now polars, which used to keep the user values and leak a `_right` join suffix). The shadowed values ride under the internal restore column the Cypher row pipeline already resolves, so Cypher keeps reading the user value through the variable (`MATCH (a)-[type:K]->(b) RETURN type.type`) on both engines; the polars residual decline for that shape is gone.
* GFQL polars: an unnamed, untyped single-hop chain kept duplicate node rows (a node table carrying the same id twice) where pandas, cuDF and every other polars shape collapse them; the plain single-hop branch now returns one row per node id (#2051).
* GFQL polars-gpu: the fused single-hop grouped-aggregate lane no longer takes the `value_counts` formulation on the GPU target; its `unnest` node has no cudf-polars implementation, so every fused `count(*)` shape declined to the generic route on `engine='polars-gpu'`. The `group_by` formulation is GPU-executable and answers the same rows (#2064).
* GFQL schema validation tracks columns removed by row projections, `group_by`, and `drop_cols`, while retaining extended projections and prefix grouping keys.
* GFQL: a `group_by` aggregation source naming an existing column whose name contains a dot or a minus (`analysis.cohorts.Activist`, `x.Pro-Vax`) was rejected as a missing column (E301 `analysis`, E301 `Vax`): schema validation parsed every source as a row expression and split it on the operator, so uploaded column names both executors would serve never reached them. A source that is literally a column of the active row table is now required as that column — the precedence pandas and polars already use (the pandas row pipeline checks the column before parsing, and the polars aggregate accepts only columns) — and a source that is not a column is still parsed as an expression.
- **cuDF 26.2 compatibility: `cudf.from_pandas` replaces the removed `cudf.DataFrame.from_pandas` at the five cuDF-only product sites (`ai_utils`, `umap_utils`, `feature_utils`) and in the test fixtures (#2043)**; the three cuDF chain differential cases that disagree with the full path on cuDF 26.2 are marked expected-failure on that line with the tracking issue, so the GPU lane reports them instead of crashing before them.
- **GFQL pandas/cuDF: several single-alias `IN` (and other pushed-down) predicates across a hop no longer raise `Unalignable boolean Series` (#2020)**: the predicate pushdown filtered an alias frame by label after an earlier pushdown had already narrowed it, while the mask it evaluated carried a fresh positional index. Rows are now kept by position, which is the contract of a mask computed on the same rows; results equal the polars engine and the scalar `=` form.
- **GFQL polars: a native chain whose edge alias shares its name with the column that step filters on is served instead of raising `incompatible-column-type` (#2039)**: the backward pass and the pruned re-execution now run each step on the graph's original edge columns, and a node step whose alias names its own filtered column filters the graph's node values rather than the marker of an earlier pass, so a stamped alias marker is never re-filtered as that column; pandas and polars return the same rows. A cross-engine collision matrix pins the single-hop shapes and records the multi-hop (#2049) and binding-column (#2050) forms as expected failures. The Cypher rows-route projection of such an alias on polars still declines with a typed error (pinned) and stays tracked.
* GFQL: two basic Cypher shapes fell off the seeded fast paths on every engine. A seeded typed hop whose RETURN projects properties of more than the destination alias (`MATCH (m {id})-[r:T]->(p) RETURN m.id, r.since, p.name`) went through the row pipeline's connected-bindings frame builder; the seeded fast path now projects any number of properties from any alias of the hop (seed node, edge, destination node) from the rows it already holds, one row per matched edge, and still declines anything beyond one hop or an absent property to the full path. A seeded single-node pattern (`MATCH (p {id}) RETURN p` / `RETURN p.a, p.b`) ran the full two-pass chain over the node table with no index consulted; a new `seeded_node_lookup` fast path resolves the seed through the resident node-id index, a resident node-property index, or one scalar scan and projects the matched rows directly. Seed resolution is shared with the seeded typed hop, so a seed predicate on an indexed property that is not the node binding now uses the property index there too. On the SNB SF0.1 fixture the IS1 text went from 19 ms to 4 ms and the node-only lookup from 14 ms to 1 ms on pandas; both shapes report `fast_path served` in `gfql_explain` on pandas, polars and cuDF.
* GFQL: native Polars single-node lookups resolve seeds through resident node-property indexes, and a directed scalar one-hop chain whose resident node-id and adjacency indexes cover it (typed edges, destination filters, named patterns) is served by the seeded reduction used by Cypher, with full-path table order and alias flags preserved and the engagement visible in `gfql_explain` (#2033).
* GFQL: the pandas and cuDF native op-list lanes (single-node lookup, seeded typed hop) record their resident-index engagement in `gfql_explain` (seams `native_seed_lookup` / `native_seeded_hop`), matching the polars lane; a lane that stops engaging is now visible instead of silently correct.
* GFQL: native op-list chains (`g.gfql([n(...), e_forward(...), n(...)])`) resolve a seed predicate through the resident node-id or node-property index and serve named patterns on the chain fast path; before, a named single-node op always ran the full two-pass chain, a named seeded hop declined the fast path whenever the traversal indexes were resident (deferring to an indexed kernel that had already declined), and a seed on a property other than the node binding was a full node-table scan (#2027). The alias flag columns now sit where the full path places them.
* GFQL: every Cypher string query re-read the node table's dtypes to build its compile-cache key, and that read scans the values of every `object` column (the string-content gate for predicate pushdown). On a wide pandas node table this cost more than the query it keyed: an SNB SF0.1 seeded lookup on 327k nodes × 27 object columns spent 105 ms of 106 ms there. The read is now memoized per node frame (identity plus a length/columns fingerprint, the resident indexes' contract) and cleared by `gfql_clear_caches()`; the same lookup now takes 2 ms (#2029).
* GFQL: undirected multi-hop traversals with a seeded wavefront were ~30x slower than before 0.58 because the wavefront seed-rediscovery rule (a seed is returned only when an edge-disjoint walk re-encounters it) ran as a per-edge Python loop on every undirected hop step. The rule now runs as joins and group-bys inside the caller's own frame engine (pandas, cuDF, polars), with the same results (#2023).

### Documentation

- **GFQL docs navigation is split into a short start path and two hubs**: `gfql/index` now lists four Start Here pages, a Performance and Benchmarks hub (`gfql/perf/index`), a Language Reference hub (`gfql/reference/index`), and the developer specs. No page moved, so existing URLs are unchanged; the previously unlisted `gfql/loading_graph_data` page joins the reference hub.
- **The GFQL benchmark pages state the result first and consolidate caveats**: `gfql/benchmark_filter_pagerank` (now titled as a case study and listed under Start Here) and `gfql/benchmark_graphframes` open with what the page compares and the measured outcome (GraphFrames: GFQL's best engine faster in all eight cells, CPU alone in six), keep every number unchanged, and move measurement rules into one "Method and limits" section per page. The GraphFrames page gains per-task bar charts rendered from `gfql/_static/graphframes/results.json` by the same generator and sync test as the Neo4j charts. The `bench-provenance` directive now accepts several run ids and renders one Measurement block with caveats folded in; run provenance strings name the RAPIDS base image (pyg-bench #220).
- **The speedup case study renders GFQL arms re-measured at the 0.59.0 release commit**: the vendored artifact now carries the 2026-09-04 filter/PageRank GFQL cells (Twitter CPU 2.62 s, GPU 0.23 s; GPlus CPU 34.11 s, which selects exactly the locked Neo4j lane's node set). The GPlus GPU arm selects a different node set than the CPU arm (Jaccard 0.91), so its time renders as a diagnostic and no GPlus GPU-vs-CPU ratio is published; the Twitter ratio is 11.3x. The pandas pipeline slowdown versus the July measurement is attributed by a same-harness A/B (#2021) and the cuGraph/igraph tail difference is tracked in #2022.
- **GFQL performance page renders the relaned four-engine q1–q9 board and the aligned SNB matrix**: the vendored pyg-bench artifact now carries the 2026-08-13 board (GFQL bound cold per timed run) with Kuzu, Memgraph, and Neo4j columns and the SNB-derived SF0.1/SF1 four-engine tables, where the databases win every point-lookup cell. `gfql/performance` drops its release-pinned heading and every hand-typed legacy figure (typed-hop fast path, index timings, the old Neo4j five-query table, the bulk engine sweep, LadybugDB) in favor of published cells, one Measurement block, and win counts derived from cells by a new `:bench-tally:` role. The bench extension now enforces `policy.max_compute_commit_drift` against the checkout (git history permitting) with per-run waivers carried in the artifact, so a board measured long before the current compute code fails the build instead of aging silently. `gfql/overview` states where GFQL wins and where the databases win, with links.
- **GFQL docs wording and structure pass**: Start Here is now the 10-minute guide, the overview, and the speedup case study; the quick reference and Cypher syntax guide head the Language Reference hub. `gfql/indexing` and `gfql/index_adjacency` carry plain-language titles. The engines page folds its opening note boxes into prose and its "coming from" table names the concrete change and where the measurement lives (Memgraph added, PuppyGraph dropped). `gfql/about` examples 3–7 gain tested Cypher twins, example 4 now returns rows on its own sample graph, and the sample-graph block runs in the doc-example lane so later examples are checked against it. Marketing filler ("leverage", "seamless", "honest") is removed across the GFQL pages.
- **GFQL overview states the positioning up front**: `gfql/overview` says GFQL is the only open-source in-process Cypher on dataframes and frames it against the columnar engines readers already know. An empty hidden toctree that rendered the page as a folder is gone.

### Infrastructure

- **The test extra now pins `tzdata`**, so named-timezone tests do not depend on the host shipping a complete system tzdata. Slim images and minimal distros ship a partial `/usr/share/zoneinfo` — one with `America/` and `Europe/` but no `US/` makes `test_align_mixed_tz_converts_only_mixed_datetime_pairs` fail with `ZoneInfoNotFoundError: 'US/Eastern'`, which reads like a pandas behaviour change and is not one. Toggling only `tzdata` in an otherwise identical environment moves the five temporal test modules from 1 failed / 1402 passed to 1403 passed.
- **CI: the gfql change filter now includes the chain engine** (`compute/chain*.py`, `hop.py`, `gfql_fast_paths.py`, `filter_by_dict.py`, `ast.py`, `predicates/`, and the chain/hop test files), so tck-gfql, the Cypher-frontend gates and the gfql benchmark lane run on a change to the chain engine; they were skipped on #2055.
- **CI tooling moves into `bin/ci/`**: `bin/` had grown to 34 flat files. The 13 CI-only scripts and baselines (the four `ci_*_guard.py` with their baselines, `ci_docs_only_check.py`, `ci_gpu_gate_audit.py`, `ci-hf-cache-key.py`, `changed_line_coverage.py`, `coverage_audit.py`) now live under `bin/ci/`, leaving 21 developer-facing entry points at the top level. Pure relocation: no behaviour, flags or output changed, and `git mv` keeps history. The `test-*.sh` runners deliberately stay put — they are referenced 32 times across 15 files including `conftest.py` and committed coverage baselines, which is fixture churn for a cosmetic gain.
- **CI: pyright now runs as a ratcheted gate (`python-pyright`, py3.12)**, catching conditionally-unbound locals, unresolved names and no-effect statements that ruff and mypy miss. `bin/pyright.sh` pins pyright 1.1.414; `bin/ci/ci_pyright_guard.py` holds findings to per-file counts in `bin/ci/ci_pyright_baseline.json`, so existing debt is grandfathered and new or moved code is not. Only five rules gate — those decided by a file's own control flow, names and syntax; rules that read third-party stubs vary by up to 5.5x across environments and are reported but never gated. Unparseable files and a collapse in analysis scope also fail the gate, so widening a `pyrightconfig.json` exclude cannot quietly disable it. See DEVELOP.md "Pyright ratchet". Builds on #1123 by @JithinBathula; closes #1075.
- **CI: `test-docs` runs on docs-only pull requests (#2018)**: the job needed `python-lint-types`, which a docs-only change skips, and GitHub skips a job whose prerequisite was skipped. The gate now accepts skipped prerequisites and refuses only failed or cancelled ones, so documentation changes are built and tested before merge.
- **Benchmark-number age rule moved to the docs lane, quotable runs only**: `docs/test_bench_numbers.py` now runs in the docs build rather than every Python test lane, and a run no board can quote no longer fails CI by aging; a page that cites one of its cells is still age-checked at the point of use.

### Tests

* GFQL: `test_gfql_latency_contract.py` pins the low-latency contract for basic Cypher shapes on a wide 300k-node, 30-object-column table across pandas, polars and cuDF: a seeded typed hop with projections or a whole-entity return must be served by a fast path and cost at most 12x the plain frame ops for the same lookup (an id mask plus one join), measured interleaved; the node-only seeded lookup with projections is a recorded gap (strict xfail) so closing it flips the pin.

## [0.59.0 - 2026-08-31]

### Breaking

- **GFQL strictness levels for absent labels/properties, defaulting to `warn` (#1916)**: an absent label or property no longer raises `GFQLSchemaError [column-not-found]` by default. Working on a subgraph with partial columns is normal usage, not a typo, so the default now follows openCypher and resolves an absent name to null: an absent label matches nothing (`MATCH (n:Nope)` is 0 rows, not an error), an absent property in `WHERE` or in a pattern map makes the predicate null so the row does not match (0 rows), `IS NULL` on an absent property is true (all rows), and an absent property in `RETURN` stays a null column. Three levels are selectable through the existing precedence chain (explicit `strict=` parameter, then `bind(schema=...)`'s `strict`, then its `metadata['strict']`, then the default): `"strict"` raises exactly the errors master raised, `"warn"` (default) warns once per distinct absent name per call, `"quiet"` is silent. The legacy boolean spelling maps on: `strict=True` is `"strict"` and `strict=False` is `"quiet"`, so both existing spellings are behavior-preserving and only the unset default moves. `strict=` is now accepted on `gfql()`, `chain()`, `gfql_validate()`, `gfql_remote()`, `gfql_remote_shape()`, `chain_remote()` and `chain_remote_shape()`. The validator and every executor (pandas, polars, cuDF, remote preflight) consult one shared resolution, so they cannot disagree the way they did on master, where `gfql_validate(strict=True)` rejected `RETURN n.nope_col` that execution then served. Two consequences of that agreement: under `"strict"`, `RETURN` of an absent property now raises where master returned a null column, and a direct `g.filter_nodes_by_dict({'absent': 1})` — not a GFQL call — keeps raising unchanged. A name absent from a DECLARED schema is still a typo and raises at every level; only a name the schema declares but this instance lacks is served leniently, which is the narrow-subgraph case `bind(schema=...)` exists to distinguish. Relatedly, a `type`/`labels` equality now resolves through a per-label boolean `label__X` column when the frame carries labels that way -- the mirror of the existing `label__X: True` rewrite -- so such a graph answers `-[:X]->` instead of matching nothing under the new default.
- **Remote GFQL sends the resolved strictness level (#1916)**: `gfql_remote()` previously hardcoded its client-side preflight to `strict=False` and sent the server nothing, so the same query was strict locally and loose remotely. The preflight now honors the resolved level, and the request body carries a new `strictness` field (`"strict"` / `"warn"` / `"quiet"`) alongside the existing `engine` field. **Server-side honoring is a server change and is not in this repository**: a server that does not read `strictness` applies its own default, so a non-default level requested remotely warns once, in the same shape as the existing Let/DAG compatibility warning (#1955). A client holding only a `dataset_id` can now also preflight names when `bind(schema=...)` supplied them, since a declared schema is names without data.

### Fixed
- **The 30M-edge GPlus filter/PageRank page now reports the completed Neo4j + GDS lane**: a locked twelve-slot follow-up produced a direct 354.47 s median-of-slot-medians with exact selected-node parity. The page and regenerated chart read the value from the vendored pyg-bench document. They publish no GFQL-vs-Neo4j ratio because Neo4j includes server round trips and a per-iteration GDS projection rebuild while GFQL retains resident frames.
- **Polars graph-preserving Cypher CALLs retain their requested engine**: a CALL inside a compound `GRAPH ... USE ... CALL` query could return pandas frames after an igraph analytic even when the query requested `engine="polars"`. CALL-based graph constructors now restore the requested dataframe engine before returning, with value-parity and node/edge frame-type regression coverage.
- **GFQL benchmark docs now enforce the benchmark contract v3 boundary**: the vendored pyg-bench artifact and contract suppress invalid cross-profile ratios. Filter/PageRank no longer divides resident in-process GFQL timings by a per-iteration Neo4j projection rebuild, and the GraphBench q1–q9 board no longer divides reused GFQL bindings by Kuzu's execute-text-per-call profile or treats cache-contaminated q8 values as results. The pages and generated charts retain direct timings and same-profile ratios only, and independently re-verify ratio operands, profiles, disclosure propagation, and derived-cell strength before rendering.
- **Explicit unsupported remote engines now decline before side effects (#1957 completion)**: `gfql_remote` and `python_remote` preserve explicit `pandas` and `cudf` requests on the wire, while unsupported requests such as `polars` and `polars-gpu` raise typed `GFQLRemoteError` `E405` before credential refresh, upload, or POST. This is the remote service boundary, distinct from the release's local `polars`/`polars-gpu` GFQL engines; the existing `engine='auto'` policy is unchanged.
- **Strict GFQL validation now rejects relationship types that the edge schema proves absent (#1916)**: a strict binder previously deferred any relationship type when its catalog listed no known types, even when the edge schema had no generic `type` carrier, so `gfql_validate()` passed a query that execution rejected. It now raises typed `E301` when absence is provable. A generic `type` carrier with no declared catalog remains unjudgeable without scanning values and still defers, while an explicitly empty declared catalog is judgeable and rejects. Focused validator/executor and binder tests pin all three boundaries.
- **Cross-kind `WITH` whole-entity rebinds now fail early with typed `E108` (#1937)**: the local Cypher compiler guarded node-to-node and edge-to-edge rebinds but let a bare MATCH-bound node alias take a live edge alias's name, or the reverse, which could resolve rows and properties against different bindings. The guard now rejects any bare entity alias renamed onto another live pattern alias at compile time. Carries and self-renames, fresh targets, scalar/property shadows, terminal `RETURN` renames, `WITH`-to-`MATCH` reentry, and earlier, more specific validation errors keep their existing behavior. Focused tests pin both cross-kind error directions and the adjacent valid and precedence boundaries.
- **All-null Boolean `sum()` on `engine='polars-gpu'` now returns integer zero instead of null (#1997)**: cudf-polars 26.02 reports null for an all-null Boolean reduction, while GFQL's documented Boolean aggregate extension follows the Cypher `sum()` empty-input identity and returns `0`. The result normalization now fills only Boolean `sum` before the shared Int64 cast; Boolean `count` and non-Boolean `sum` keep their existing null behavior at this helper boundary. Direct boundary tests pin the positive cell and both negative controls.
- **Polars-GPU contract tests now distinguish correct fallback from fused-lane capability (#1997 follow-up)**: explicit `engine='polars-gpu'` strictness tests now cover absent-label and absent-property values plus strict/warn/quiet behavior. Grouped-aggregate engagement canaries runtime-xfail only when the GPU fused lane actually declines, and only after the generic GPU-targeted fallback matches its eager/pandas oracle; CPU Polars and any future serving GPU path remain strict must-serve assertions. This keeps a known cudf-polars capability gap visible without treating correct fallback answers as regressions or letting an expected failure mask a wrong answer.
- **A whole-entity endpoint projection (`RETURN b`) answered a deduplicated node set instead of the openCypher bag (#1994)**: on nodes 1-5 with edges (1,2) (1,3) (2,3) (3,4), `MATCH (a)-->(b) RETURN b` returned 3 rows where openCypher returns 4 — node 3 is bound twice, once from node 1 and once from node 2 — and `MATCH (a)-->(b) RETURN a` returned `[1, 2, 3]` for the 4-row bag `[1, 1, 2, 3]`. Parallel edges made it starker: two 1->2 edges are two matches, but the answer could not represent them at all. It was **silent**, and the engine disagreed with itself: every *property* spelling of the same projection (`RETURN b.id`, and even `RETURN a, b`) was already bag-correct, so only the single whole-entity spelling was wrong. Two independent vetoes sent it to the per-alias node table, which *is* a set: the multiplicity predicate bailed on any bare-alias projected item, and the projection lowering vetoed binding rows whenever the plan had a whole-row output. Fixing the lane alone was not enough — the polars projector could not render a whole entity off a binding-row frame at all, which is why `MATCH (a)-->(b) RETURN a, b` raised `NotImplementedError` on polars while pandas and cuDF answered it. That projector now resolves each alias's `{alias}.{field}` columns through a per-alias view (the polars twin of the pandas `_projection_alias_rows`), so single-entity and multi-entity binding rows render alike and the polars decline is gone. Four scopes are deliberately unchanged: `RETURN DISTINCT b` keeps the node-set lane (DISTINCT asks for exactly that dedup, and the binding-row frame carries sibling-alias columns a lone whole-row output does not functionally determine), a whole-row `WITH` carry into a trailing `MATCH` keeps it too (re-entry cannot yet separate matched from unmatched rows on a duplicated prefix, so #1935 item 1 stays open rather than turning into a decline), a variable-length arm keeps it (its bag is the relationship-unique walk expansion, not the edge bag this lane counts — that shape's own whole-entity/property disagreement is left open rather than swapped for a second unvalidated answer), and a pattern with no relationship has no multiplicity to keep. The seeded fast path recognizes the whole-entity bag lowering and re-expands one destination row per matched edge, so the LDBC IS5 entity shape (200k nodes / 1M edges, pandas, median of 20) stays on the fast lane at 7.8ms against 7.9ms before, rather than the 65ms the general lane costs; it defers on a zero-row bag so the empty-frame dtype contract stays single-sourced in the full path. An unseeded whole-entity scan necessarily gets slower in proportion to the rows it stopped dropping (94ms/199k rows before, 863ms/1.0M rows after).
- **Every string predicate over a CATEGORICAL column answered an empty/null result on cuDF where pandas answered rows**: `MATCH (n) WHERE searchAny(n, 'x', {columns: ['cat']}) RETURN n.id` over a categorical `cat` returned 15 rows on pandas and **0 rows on cuDF** — silently, with no warning and no error. A categorical-of-strings is string-VALUED on every engine, but only pandas lends it a `.str` accessor; cuDF raises `AttributeError` on `.str` for a categorical. The predicates' accessor probe read that raise as "this column is not string-valued" and returned the non-string result for the whole column — null, or `False` under the `na=False` that `searchAny` passes, so every row was dropped. `Contains`/`Startswith`/`Endswith`/`Match`/`Fullmatch` now decode a categorical whose CATEGORIES are strings back to its string values before the accessor, which is exact and null-preserving on both engines, and the unguarded `isalpha()`-family predicates take the same path instead of surfacing the raw `AttributeError` cuDF-only. A categorical with NUMERIC or temporal categories is unchanged and still refuses to stringify — `searchAny` keeps declining it on cuDF with a typed `NotImplementedError`, because that rendering diverges pandas↔cuDF. pandas answers are unchanged; polars already declined `searchAny` with explicit `columns=` and is unaffected.
- **NULL edge endpoints now follow one identity-resolution contract on all three engines (#1995)**: production answered this both ways -- eight sites implemented "a null never links" while the polars hop's `_keep_edges_with_both_endpoints_resolvable` (#1888 round 6) resolved a NULL endpoint to a NULL node id, so `MATCH (a)-[x]-(b) RETURN count(*)` over a graph with one NULL endpoint answered polars 4, pandas 6, cuDF 6. The contract is now stated in `docs/source/gfql/spec/language.md`: **a NULL id is not a graph identity**, so an edge with a NULL endpoint matches no pattern edge on any surface, from either direction, with a bound or synthesized node table. Input validity is a separate policy: this change preserves permissive DataFrame ingestion and current node-only row scans without declaring NULL-id source rows valid graph nodes, while `OPTIONAL MATCH` NULL bindings remain valid result values. Two defects that were wrong under either endpoint policy are fixed: the polars hop kept a NULL-endpoint edge whose NULL endpoint got no node row, and pandas/cuDF answered the same undirected chain with 2 edges unnamed and 3 edges named. Three kernels enforce endpoint resolution (shared pandas/cuDF `hop`, polars `hop_eager`, polars chain fast path). The seven strict-xfail cells from #1888 rounds 6-7 are removed and replaced by 13 green contract pins plus one non-strict compatibility probe (136 engine-parametrized cells, 39 red at the merge base) over both-sided-NULL, NULL-free, and string-id fixtures.
- **`hop()` on polars returned duplicate node rows where pandas returned one (#1895 residual)**: a node table with a repeated id (`id = [0, 0, 1]`) came back from `hop()` with both `id = 0` rows on polars and one on pandas — a silent cross-engine row-count divergence, not an error. The polars node output is a semi-join against the input table, which emits *every* matching left row; pandas de-dups by id in its edge-guarded output epilogue. The polars kernel (eager and lazy arms) now runs the same edge-guarded de-dup, so both engines emit one output node row per id.
- **Two silently-wrong row counts: a seeded typed 1-hop and a leading `OPTIONAL MATCH` both answered a deduplicated node set instead of the openCypher bag (#1899, #1903)**: `MATCH (a {name:'Ann'})-->(b) RETURN b.id` returned `[2]` where Ann has two parallel edges to Bob and openCypher returns `[2, 2]`, and `OPTIONAL MATCH (a)-->(b) RETURN a.id` returned `[1, 2, 3]` where the four-edge bag is `[1, 1, 2, 3]`. Both were **silent** — no warning, a plausible answer, and the unseeded/non-OPTIONAL spellings of the same patterns were already right, so the two shapes disagreed with their own siblings. Two compile-time carve-outs caused it. The first claimed a selectively-seeded single hop projecting only destination properties was "already answered value-correctly" by the seeded typed-hop fast path; the fast path answers with a destination-node SET, so the claim was false exactly when parallel edges exist. The second vetoed binding rows for *any* query containing an OPTIONAL clause, which is far broader than the null-extension it protects: a **leading** OPTIONAL MATCH binds nothing before it, so no row can go unmatched and it is a plain MATCH for row purposes (the zero-match case is served by the empty-result-row null extension, which never consults binding rows). Both carve-outs are gone, so the lowering is now unconditionally bag-correct and the fast path is a pure optimization: it recognizes the multiplicity-preserving `rows(binding_ops=...)` lowering of the same seeded shape and re-expands one destination row per matched edge, keeping the LDBC IS5 shape on the fast lane (measured ~7.6ms vs ~7.4ms before, against ~124ms on the general lane). Two consequences are deliberate and named. (a) Shapes where the Cypher fast path DECLINES (a datetime property, a requested-vs-actual engine mismatch) no longer reach the *native* chain fast path either, so on an un-indexed pandas graph they now show the same `int64 -> float64` rows-pivot upcast every other un-indexed pandas lane already shows. That artifact is pre-existing and still tracked; what changed is that the declined and served shapes now agree. (b) The fast path's pandas dtype rule now follows the lane it is standing in for: the upcast is a rows-pivot artifact, and an INDEXED bag lowering is served by the indexed connected-bindings kernel, which never pivots — so on an indexed graph the seeded projection keeps `int64`/`bool`, which is both its own generic answer and what polars and cuDF already return. Un-indexed keeps the pivot dtypes. Both directions are pinned (`test_indexed_bindings::test_destination_property_projection_dtype_parity`, `test_seeded_typed_hop_fastpath::test_pandas_int_bool_dtype_parity`).
- **`size()` over a non-list, non-string column answered with the TABLE ROW COUNT (#1985)**: `size(n.age)` on an `int64` column returned `3` for every row of a 3-row table and `7` for every row of a 7-row table — the height of the containing frame, not a property of the data, so adding unrelated rows changed the answer. In a predicate it was worse: `WHERE size(n.age) = 3` kept **every** row of a 3-row table and **no** row of a 4-row table. The pandas/cuDF row pipeline swallowed the typed `AttributeError` from its sequence-length helper and fell through to `len(<containing frame>)`. Two sibling call sites swallowed the same failure and answered from a fabricated element count of zero: `any()`/`single()` said `false` and `all()`/`none()` said `true` about a column with no elements at all, and a list comprehension over such a column yielded `[]`. All three now raise a typed decline naming the limitation, matching the handling the slice-subscript and `ORDER BY`-list call sites two lines away already had, and matching the native polars lowering, which already declined a non-sequence operand rather than replicate the quirk. **What still answers is unchanged**: openCypher defines `size()` over strings, so `size(<string column>)` remains CHARACTER length on pandas, polars and cuDF, `size(<list column>)` remains the element count, `size([1,2,3])`/`size('abc')` still count the literal, and an all-null column still answers null rather than declining. Only inputs for which no size is defined — numeric, boolean, temporal — changed, and they changed from a wrong answer to a decline.
- **`OPTIONAL MATCH` after `WITH` blanked a carried whole-entity alias on its null-extended row, and cuDF rendered the blanks as `False` (#1897)**: for `MATCH (a:P) WITH a AS p, a.id AS pid LIMIT 2 OPTIONAL MATCH (p)-[:KNOWS]->(b) RETURN p, pid, b.id AS bid`, the row synthesized for the carried row that matched nothing came back with every `p.*` column NULL — even though `pid` on that same row proved `p` was still bound to `a2`. OPTIONAL MATCH cannot unbind an alias the prefix already bound, so only the suffix-bound outputs (`bid`) may go NULL; `p` keeps its own node columns. pandas answered NULL, and cuDF turned the NULL booleans into `False`, a definite wrong VALUE rather than a missing one. The null-fill copied only the carried SCALAR columns off the prefix frame; it now also copies the carried aliases' flat `alias.prop` entity columns, which the prefix frame already carries under the same names the result uses. Anti-join keys are unchanged (still the scalar columns), so no shape that previously null-extended changes which rows it fills. polars declines this shape earlier with its typed scalar-carry `NotImplementedError` and is unaffected.
- **An adjacency index changed the answer to `EXISTS { }` pattern predicates on polars (#1986)**: attaching an index (`gfql_index_all()`) made `MATCH (n) WHERE EXISTS { (n)-->(n) } RETURN n.id` return every node with *any* out-edge, where the un-indexed graph declined the shape with a `NotImplementedError`; `NOT EXISTS { (n)-->(n) }` mirrored it by dropping rows that genuinely satisfy the predicate. The adjacency-membership shortcut answered pattern participation from edge-table CSR keys alone, which drops two conditions the scan enforces: a **repeated endpoint alias** (`(n)-->(n)` means a self-loop, not "n has an out-edge"), and the **node-table intersection** (an edge endpoint absent from the node table is not a node, so the edge witnesses nothing). Both are now preconditions of the shortcut — a repeated alias never takes it, and neither does a graph whose node table does not cover every edge endpoint — so an indexed graph and an un-indexed graph return the same rows or decline identically for every EXISTS/NOT EXISTS shape. An index is an optimization and must never change an answer, least of all turn an honest decline into wrong rows.
- **`lazy_import_has_min_dependancy()` returned a 3-tuple on its generic-exception path, so a broken (not missing) scipy/sklearn raised `ValueError: too many values to unpack` instead of the real dependency error.** Every one of its five callers unpacks two values; only the `except ModuleNotFoundError` and success paths returned two. An ABI-mismatched or otherwise broken install therefore surfaced as an unrelated unpack error at `assert_imported()`, hiding the actual ImportError. The generic path now returns the same 2-tuple as the others, and a pin locks the arity of every return path (the sibling 3-tuple probes keep their own shape).
- **`sum()`/`avg()` over `BOOLEAN` adopted as a documented extension, with its return TYPES pinned across engines (#1820)**: `sum`/`avg` over a boolean column is a type error in Cypher (*"expected Float, Integer or Duration but was Boolean"*) and has always been answered here as a deliberate GFQL extension — a strict superset, so no Cypher-valid query changes meaning. The values already agreed on every engine; the **return types did not**. Polars answered `sum(BOOLEAN)` and *every* `count()` with `UInt32` where pandas and cuDF answered `int64`, the all-null substitution answered `sum` with an `Int32` literal, and cuDF answered `count(DISTINCT ...)` with `int32` — same values, four different return types, which is exactly the cross-engine divergence class the aggregate type contract exists to close. Exercising the cuDF arm (previously unverified) also turned up a **wrong value**, not just a wrong type: cuDF's grouped `sum` answered a group with no non-null values with NULL, where Cypher says **0** and pandas/polars already said 0 — on `BOOLEAN`, `Int64` and `float64` alike. The contract is now `sum(BOOLEAN) -> INTEGER(int64)`, `avg(BOOLEAN) -> FLOAT(float64)`, `min`/`max`(BOOLEAN) `-> BOOLEAN`, `count(BOOLEAN) -> INTEGER(int64)`, enforced at all seven aggregate sites across the pandas/cuDF row pipeline, the native polars row pipeline and both OLAP fast paths. `min`/`max` are stated and pinned as the standard boolean **ordering** `false < true` returning null over zero non-null values — NOT as an `AND`/`OR` fold, which agrees on populated input but predicts the conventional empty identities (`true`/`false`) where every engine answers null. `sum -> 0` over zero rows is Cypher conformance (SQL returns NULL), not a compromise. Non-boolean aggregates are unaffected: polars already summed every other numeric input to `Int64`/`Float64`/`Duration`, and `FLOAT`/`DURATION` sums are explicitly excluded from the widening. `count()` is now `INTEGER` on polars for every input type, matching pandas/cuDF and Cypher. (Registered on the #1665 per-engine semantics matrix and the #1664 openCypher conformance tracker.)
- **Scaling a duration raised instead of splitting a month (#1937)**: `duration('P1M') / 2` and `duration('P1M') * 0.5` declined with a `GFQLTypeError` whenever the result was fractional in month-space, even though `duration('P2M') / 2` answered `P1M` and the `duration('P0.5M')` constructor had always split a fractional month. Scaling now cascades the fractional month DOWN into days at the average month of 30.436875 days (365.2425 / 12, the constant the constructor already used) and on into time, so `duration('P1M') / 2` is `P15DT5H14M33S` as openCypher specifies. Every cascade step truncates toward zero rather than rounding, which also corrects the seconds group by a nanosecond (`duration('PT2S') / 3` is `PT0.666666666S`, previously `PT0.666666667S`) and makes a negative scale the exact mirror of its positive twin (`duration('P1M') / -2` and `duration('-P1M') / 2` both give `P-15DT-5H-14M-33S`). A result that is whole in month-space still stays in month-space — `P2M / 2` is `P1M`, `P1Y / 2` is `P6M`, `P1M * 2` is `P2M` — so the average month only appears where a month genuinely has to be split, and scaling is deliberately not round-trippable there: `(duration('P1M') / 2) * 2` is `P30DT10H29M6S`, not `P1M`.
- **`engine='polars-gpu'` ran the Cypher OLAP fast paths on CPU and reported them as GPU (#1824)**: the fast-path call sites pinned the lazy execution target to CPU no matter which engine was requested, and the connected-match-join two-star arms were never wrapped in a target at all, so every fast-path-served OLAP shape collected on CPU polars under a GPU label — undetectable downstream, and exactly the mislabelling `lazy._engine_for`'s `raise_on_fail=True` contract exists to prevent. One shared seam, `_run_fast_path_on_requested_target`, now runs every fast-path arm on the requested engine's target, so an explicit `polars-gpu` collects on the GPU or raises. A plan node cudf-polars cannot execute surfaces as the usual `NotImplementedError` and is treated as a fast-path DECLINE, letting the generic route — itself GPU-or-raise — answer; it is never quietly served on CPU. `engine='polars'`, `engine='auto'`, `pandas` and `cudf` are unchanged (still CPU target, and a `NotImplementedError` there is still a real error rather than a decline). Expect `polars-gpu` to get SLOWER on these shapes: the previous numbers were CPU numbers wearing a GPU label.
- **Remote GFQL/Python error surfacing leaked raw plumbing exceptions and could silently bind the wrong table (#1956)**: a shared `remote_response` helper now backs both `chain_remote` and `python_remote`, so a public remote call raises a typed `GFQLRemoteError` carrying the HTTP status and the server's own message instead of a `requests.exceptions.JSONDecodeError` (an error body with a JSON content-type but a non-JSON payload — `JSONDecodeError` subclasses `ValueError`, so the module's own "re-raise our ValueError" arm swallowed the fallback), a raw `HTTPError` (`python_remote` had no non-JSON branch at all, while `chain_remote` wrapped it), a `KeyError: 'edges'` (a 200 whose JSON body is an error document), or an `IndexError` (a zip missing an expected member). The zip handlers no longer build an informative message inside a `try` that catches and replaces it, so the server's real validation text survives. Most importantly, zip member selection no longer guesses: a member whose stem is exactly `nodes`/`edges` wins, and a looser name match is accepted only when it mentions one kind and not the other, so a prefixed `graph_nodes.parquet` still resolves while a compound `nodes_and_edges.parquet` — which previously bound the EDGE table as nodes with no error, and could be bound as BOTH tables at once when it was the only member — is now a typed decline naming the ambiguity.
- **Remote GFQL request/result plumbing: NaN leak, dropped `output=`, shape variant without `params`, stranded bindings (#1960)**: non-finite filter values (`float('nan')`, `inf`, and NaN inside a predicate) leaked a raw `requests.exceptions.InvalidJSONError` while every other non-JSONable value already got a typed `GFQLTypeError`; the wire body is now scanned before the POST and declined typed, naming the offending path. `output=` was silently dropped for non-Let queries — it names a binding to return, which a flat chain does not have, so it is now declined with a typed `GFQLSyntaxError` rather than ignored (Let/DAG queries are unaffected). `gfql_remote_shape()`/`chain_remote_shape()` now accept `params` and `output`, so a parameterized Cypher query can be shape-queried and not just executed. A `node_col_subset`/`edge_col_subset` that drops a column the returned graph is bound to now raises a typed `GFQLSchemaError` naming the column, instead of returning a Plottable whose `_node`/`_destination` points at a column that no longer exists.
- **`python_remote` rejected the function name its own contract mandates (#1959)**: the callable branch only converted `code` to source when the function was named something OTHER than `task`, so a function literally named `task` — the name `validate_python_str` requires and every doc example uses — fell through as a callable and hit `assert isinstance(code, str)`. Any other name worked. The same path never dedented, so the verbatim docstring example (an indented triple-quoted literal) died in `ast.parse` with `IndentationError`, as did source captured from a nested `def`. Normalization is now one shared `normalize_task_code()` — convert callables to source, rename to `task` only when needed, then `textwrap.dedent` — so name and indentation no longer decide whether the call works. Relative indentation inside the body is preserved, and already-flush source is returned unchanged.
- **Remote calls on unsupported frame types decline before the request (#1957 partial)**: `gfql_remote`/`chain_remote`/`python_remote_*` resolved the DataFrame library only *after* the POST, so a polars-backed graph sent the request, let the server do the work (and, with `persist=True`, create a dataset), and only then died with an untyped `ValueError: Unknown DataFrame types`. `python_remote` also inspected only `_edges`, so a polars node frame paired with pandas edges was never caught at all. Both surfaces now resolve the library once, before any request, via a shared helper, and decline with a typed `GFQLRemoteError` (`E404 remote-unsupported-frames`) naming the actual types (`nodes=polars.DataFrame`) and the remedy. The same resolution is reused at decode, so the pre-request check and the reader selection cannot drift.
- **Remote `format='csv'` no longer silently rewrites result values (#1958)**: `gfql_remote`/`chain_remote`/`python_remote_*` decoded csv responses with a bare `read_csv`, so pandas/cudf re-inferred dtypes from text: `'007'` came back as `7.0`, `'08'` as `8.0`, and `'NA'`/`''`/`'null'` as `NaN`. Worse, node `id` landed as `float64` while the edge endpoints stayed `int64`, so the returned graph could not join to itself and every downstream local op on it was wrong or empty. csv is untyped on the wire -- `format='parquet'` carries an Arrow schema, csv carries none -- so the client cannot reconstruct the server's schema; csv now emits a `UserWarning` naming the risk and pointing at `format='parquet'` (the default, and faithful), then serves the result -- `format='csv'` keeps working without new required arguments. Callers who want fidelity from csv pass the new `df_import_args` reader kwargs to take explicit control, e.g. `df_import_args={'dtype': {'id': str}, 'keep_default_na': False, 'na_values': []}`, which round-trips values and keeps the node/edge join coherent. (The warning predicate this entry described -- any dict silences it -- was corrected below.) A malformed (non-dict) `df_import_args` is rejected before the request is sent with a typed `GFQLRemoteError` (`E403 remote-format-lossy`, which also subclasses `ValueError`), so a caller typo never costs a round trip or an implicit upload. `format='parquet'` and `format='json'` are unchanged.
- **`group_in_a_box_layout()` returned duplicate node ids at conflicting coordinates (#1961)**: the default `bulk_mode=True` path lays out the WHOLE graph in one pass, but `partitioned_layout` then re-appended the singleton (`id_count == 1`), pair (`id_count == 2`) and edgeless (`degree_max == 0`) partitions on top of that already-positioned frame instead of replacing those rows. Every node in such a partition came back TWICE, each copy carrying a different `x`/`y`, so the returned node frame had more rows than it was given, plotted the same node at two positions, and fanned out any downstream node-keyed join; on a fully edgeless graph every node was duplicated. Those small-partition fallbacks exist for `bulk_mode=False` (where `layout_non_bulk_mode` only positions partitions with `id_count > 2 and degree_max > 0`) and are now scoped to it; the bulk pass already positions those nodes, and does so at least as well — pairs now spread across their box instead of clustering at `0`/`0.33`. Two adjacent defects in the same function are fixed alongside: the edgeless branch assigned `x` twice and never assigned `y`, and the NaN backstop asserted the negation of its own guard (`assert combined_nodes.y.isna().sum() == 0` inside `if combined_nodes.y.isna().any()`), so an unpositioned node raised a message-less `AssertionError` instead of reaching the `fillna` two lines below; the cuDF half of that backstop also built a 2-D `cupy` array that `cudf.Series` rejects. Pinned by an id-multiset invariant (output ids == input ids, no duplicates, no drops) across mixed partition sizes on both pandas and cuDF. Unseeded RNG for edgeless placement is unchanged and still undocumented.
- **GFQL serialization no longer drops `None` filter values, turning "match nothing" into "match everything" (#1954)**: `_filter_dict_to_json` skipped every entry whose value was `None`, so `n({'x': None})` serialized to `{"filter_dict": {}}` — an unconstrained match. Blast radius was every `to_json()` consumer, not just the remote path: `gfql_remote`/`chain_remote` put `filter_dict: {}` on the wire and asked the server for the entire graph while the identical in-process query returned zero rows; `Chain.to_json()`/`Chain.from_json()` round trips, saved query JSON, and any stored wire form silently widened the same way. The whole family was affected — node `filter_dict`, `edge_match`, `source_node_match`, `destination_node_match` — including Cypher patterns whose value came from a null parameter (`MATCH (a {x: $p})` with `params={'p': None}`). `None` values are now serialized as JSON `null`; `from_json` already revived them unchanged, so local and wire answers now agree. No query that previously answered correctly changes: the only affected inputs are ones whose serialized form did not mean what the caller wrote.
- **GFQL `min_hops` prune dropped qualifying branches that end below `max_hops` (#1944)**: `min_hops`/`max_hops` are documented as INCLUSIVE traversal bounds and the prune removes only "dead-end branches that do not reach `min_hops`", but the backward retention walk seeded its targets from the TOP hop level only, then narrowed them level by level. A branch that reached `min_hops` and then TERMINATED — strictly below `max_hops` — was therefore never a target when its own level was processed, so its terminating edge and everything feeding it exclusively were silently pruned. An edge traversed at a level `>= min_hops` now ends a qualifying walk ITSELF and is retained outright; only sub-`min_hops` levels still have to feed a retained longer walk. Landed PAIRED across engines because the polars chain mirror reproduced the identical under-retention: on `hop(min_hops=2, max_hops=3, direction='forward')` from a seed whose branch ends at hop 2, pandas and cuDF dropped both tail edges while LEAKING the tail's endpoint node (an incoherent node/edge frame) and the polars chain dropped the endpoint too; all four surfaces now return the hand oracle. Reverting either engine's half alone turns 31 cross-engine chain/hop parity cells red, which is what pins the pairing. Genuine sub-`min_hops` dead ends are still pruned (anti-vacuity control at `min_hops == max_hops`).
- **`gfql_validate` now agrees with execution on unqueryable graph shapes (#1889)**: the validator advertised itself as preflight ("validate without executing") yet returned `{ok: True, diagnostics: []}` for graphs it could not possibly answer — a graph with neither nodes nor edges bound then died at execution with a bare `ValueError: Missing edges` on pandas/cuDF or an empty-message `AssertionError` on polars, and an edge pattern against a graph with no edges bound was declined by the executor (`E304`) while the validator stayed silent. Validator and executors now consult one shared predicate, so both surfaces return the same typed verdict for the same shape: a new `ErrorCode.E305 graph-not-bound` when neither frame is bound, and the existing `E304` when an edge operation meets an unbound edge frame. This is a **behavior change for callers who treated `ok: True` as unconditional**: shapes that previously validated clean and then crashed now report a `GFQLSchemaError` up front, on both the chain and Cypher entry points and on every engine. Nothing that previously executed is refused — queries that answered still answer with identical values; only bare crashes became typed diagnostics. `schema=False` skips the check, so `chain_remote` preflight (whose frames live server-side) is unaffected.
- **GFQL Cypher temporal/error-leak family (#1915 B-5/B-7/B-8 + A-4, #1880 temporal half)**: (B-5) literal temporal comparisons are constant-folded engine-agnostically to the openCypher CIP2016-06-14 semantics — zoned instants compare on the UTC global timeline, so `datetime('2020-01-02T05:00:00+05:00') = datetime('2020-01-02T00:00:00Z')` is now `true` on every engine (polars compared rendered text and answered `false`, row-set-visibly in WHERE), while values of DIFFERENT temporal types are never equal and order as null — `datetime(...) = localdatetime(...)` was `true` on BOTH engines and is now `false`, with `<` etc. null. (B-7/#1880) temporal-vs-string comparisons no longer leak raw backend errors: polars filter predicates and scalar equality over Datetime/Duration/Date/Time columns parse the string with the SAME pandas parse the pandas engine applies (`pd.Timestamp`/`pd.to_timedelta`) and answer with pandas-identical rows in that SAFE subset, and otherwise raise the scalar half's typed `GFQLSchemaError` E302 instead of `polars.exceptions.InvalidOperationError`; tz-suffixed ISO temporal text comparisons stay a `where_rows` residual instead of a filter-dict pushdown, so `n.ts > '2021-01-01T00:00:00Z'` answers on pandas/cuDF instead of raising a raw numpy `bitwise_and` TypeError (and its `=` no longer silently matches zero rows); a tz-naive vs tz-aware datetime column pair in a same-path WHERE aligns onto UTC-naive (GFQL reads naive as UTC, matching the row pipeline) instead of raising a raw pandas TypeError, and the forward bounds prune skips incomparable dtypes rather than crashing. (B-8) non-reserved keywords are valid property names — `n.when`, `n.then`, `n.end`, `n.order`, `n.is`, `n.all`, `n.any`, `n.contains`, and `{when: 1}` property maps — via a dot/map-key-context `PROP_NAME` terminal in both grammars; keywords stay reserved everywhere else, and the WHERE-chain grammar keeps the filter-dict pushdown for them. (A-4) UNION branches projecting the same output names in a different order now align by name (Neo4j semantics; the output keeps the first branch's column order) on all three engines, and only a genuinely different name multiset keeps the typed decline. Pinned red-at-master across pandas/polars/cuDF with cross-type fold matrices, parity row sets, typed-decline assertions by name, and mutation-killing guards.
- **The remote csv warning was defeated by any dict, and silenced outright on GPU; master shipped a RED cuDF pin (#1958 follow-up)**: three linked defects behind the warn-and-serve `format='csv'` contract. (1) The warning fired only when `df_import_args` was `None`, so `df_import_args={}` or `{'sep': ','}` bought ZERO fidelity -- measured, both still decode `['007', '08', 'NA']` as `[7.0, 8.0, nan]` in `float64` -- while removing the only signal that the frame may be corrupt. The predicate now tracks whether the caller actually took control, per lossy axis, and the two axes are independent: `dtype=str` alone still maps `'NA'`/`''`/`'null'` to `NaN`, and `keep_default_na=False, na_values=[]` alone still reads `'007'` as `7`. dtype inference counts as governed by `dtype` or `converters`; NA substitution by `keep_default_na`, `na_values`, `na_filter` or `converters`; the warning names each axis left ungoverned and clears only when both are, so a partially-controlled read is told which half is still lossy. (2) On a cuDF graph the warning never reached anyone: `lazy_cudf_import()` called `warnings.filterwarnings('ignore')` outside any `catch_warnings`, so the FIRST engine resolution against a GPU frame installed a process-global ignore-everything filter -- silencing this warning and every other library's for the rest of the session. Probing for cudf (and cuml, which leaked a redundant unscoped filter alongside an already-scoped block) now restores the caller's filters. (3) The cuDF pin in `test_remote_csv_fidelity.py` still asserted the pre-#1974 hard decline (`pytest.raises(ValueError)`, `assert not mock_post.called`), so `TEST_CUDF=1` was RED on master; it now pins the shipped contract -- warns, issues the request, returns the rows. No refusal is re-introduced: `format='csv'` still serves, and `format='parquet'` still needs no reader args.
- **cuDF test gates are audited and the missing GPU lane is stated, not implied**: no CI lane runs a cuDF arm -- `ci.yml` never sets `TEST_CUDF` and installs no `cudf`, and `ci-gpu.yml` is gated on an unset `GRAPHISTRY_ENABLE_GPU_PUBLIC` variable, needs the `gpu_public` self-hosted runner, and hard-fails any manual trigger -- which is how a cuDF pin asserting a removed contract stayed red on master. A GPU lane cannot be wired from this repo (GitHub-hosted runners have no NVIDIA device, and cudf has no CPU fallback), so the gap is made loud instead: `bin/ci_gpu_gate_audit.py` (new `gpu-gate-audit` lane) counts the cuDF gates (37 across 23 files today), requires each to carry a `reason=` naming `TEST_CUDF` so `pytest -rs` on a CPU lane names what was not run, requires each to actually read the flag from the environment, and cross-checks the DEVELOP.md unprotected-receipts note against whether any workflow sets `TEST_CUDF` -- wiring a real GPU lane retires the note, deleting the note without wiring a lane fails the audit. The audit is static: it proves the gates are well formed, never that the gated assertions hold. DEVELOP.md now says plainly that a `TEST_CUDF=1` receipt is developer-local evidence only.
### Added
- **Precomputed in/out degree facts (`DegreeFact`)**: the two-hop `count(*)` kernel spends O(E) per query on a `bincount` plus gather over every edge. With degrees precomputed the identical answer is `dot(indeg, outdeg)` — O(N). Measured at board scale (2.4M edges / 107k nodes): 6.76 ms of query work becomes 0.046 ms, a complexity-class change rather than a constant factor, built once per relationship type. Keyed by `(src, dst, type_column, type_value)` on the existing registry shape, because a typed pattern counts over one relationship type and a global degree array would be the wrong denominator for it. Declines by explicit precondition — absent column, non-integer or null-bearing endpoints, an endpoint outside the proved interval, or an oversized span — and an out-of-interval endpoint DECLINES rather than clamping, since a clamp would silently miscount. Note this is the first fact kind where staleness is a WRONG ANSWER rather than a lost optimization, so the identity+fingerprint guard is the correctness guard here and refuses on any mismatch. Pins: dot-vs-gather-sum equivalence on hand and random graphs, every decline, rebind/engine invalidation, and typed-vs-global key separation.
- **Fast-path engagement is visible in `gfql_explain`**: each fast path now records whether it SERVED or declined, with the engine, under `op: fast_path`. Fast paths are contracted "same answer, faster" — every one falls back — so a dead one is otherwise invisible: the query still returns the right result and every value test still passes. `assert_fast_path(g, query, path, served=)` makes engagement assertable against a public surface rather than by monkeypatching private callees, which fails open when another module imported the name directly. Covers the single-hop grouped aggregate, the two-hop count and the seeded typed hop; free outside `index_trace()`. Pinned across pandas/polars/cuDF, including that a short-circuit is distinguishable from a decline (a path never consulted is absent, not False) and that the helper fails when the path did not fire.
- **Structured GFQL index-planner diagnostics**: `gfql_explain()` and the planner trace now expose a stable `decision_code` alongside the human-readable `decision_reason`. Codes distinguish policy-off scans, missing resident indexes, unsupported query shapes, missing graph bindings, cost-gate declines, selected indexes, engine mismatches, and unavailable index paths. `index_policy=force` bypasses only the cost gate for an index-coverable shape. Unsupported or unavailable shapes still scan and return the same result. Tests cover no resident index, missing graph columns, automatic cost decline, forced selection, policy-off diagnostics, and scan/index parity.
- **Static enforcement for the type-hygiene defect classes that keep failing code review**: five recurring review rejections -- unannotated function contracts, dynamic attribute access, `Any` + call-site `cast()`, unparameterized `list`/`dict`, and a bare `str` where a `Literal` belongs -- are now checked by tooling instead of by a human. `bin/ci_type_hygiene_guard.py` is a stdlib-only AST pass over `graphistry/` (tests excluded, matching `mypy.ini`) wired into `bin/lint.sh`, so it runs in the existing `python-lint-types` matrix on py3.8-3.14 with no new workflow and no new job; it takes ~1.4s and returns byte-identical counts on all seven interpreters. Enforcement is a **per-file count ratchet** against `bin/ci_type_hygiene_baseline.json` -- a file may not gain findings and a file absent from the baseline must have zero -- because the honest measurement is that the codebase carries 1704 missing annotations, 1605 `Any`-in-annotation sites and 959 `cast()` calls, and a rule that flags those as errors today is a rule nobody can turn on. Two checks are effectively hard rules rather than ratchets because their real counts are tiny: `plottable-setattr` has **3** sites repo-wide (one of them is the open bug #1825, where caching by `setattr` onto the caller's `Plottable` keyed on `id()` returned a stale answer after an in-place frame mutation), and `plottable-attr-write` -- the `param.attr = ...` form the same hazard takes when nobody writes `setattr` -- has 39, all in five files. A blanket `getattr`/`setattr` ban was measured and rejected: 300 non-test `getattr` sites are overwhelmingly legitimate optional-attribute reads, and the leak requires a *write*, so only writes onto a parameter annotated as a `Plottable` are flagged. Class 5 gets the narrowest defensible rule rather than a plausible one: `vocab-str-param` knows exactly six parameter names (`table`, `kind`, `direction`, `how`, `mode`, `engine`) whose vocabularies this repo has already committed to as `Literal` aliases, and covers 42 sites; the general "this `str` should be a `Literal`" question was prototyped as a call-site/comparison heuristic, measured at roughly 80% precision over 44 hits, and deliberately **not** shipped -- a column name is legitimately `str`, and a rule that needs manual triage every PR is worse than no rule. Ruff gains `B009`/`B010` (constant-name `getattr`/`setattr`) as genuine errors, with today's 31 offenders across 14 files seeded into `per-file-ignores` and retired one file at a time by `ruff check --fix`. Findings that are genuinely correct are annotated in place with `# hygiene-ok: <check> -- <reason>` rather than by raising a baseline cap. Conventions and escape hatches documented in DEVELOP.md "Type Hygiene Guard". No production code changed.
- **Static enforcement for the comment-encoding rules (`bin/ci_comment_density_guard.py`)**: the "Encoding: names, tests, and structure -- not prose" rules in `agents/skills/review/SKILL.md` were the last rule class on the 2026-08 GFQL stack still enforced only by human review, and the only class the owner rejected across four consecutive PRs (#1894, #1895, #1897). Everything else that mattered already had a gate -- `bin/ci_type_hygiene_guard.py`, `bin/ci_cypher_surface_guard.py`, per-file coverage floors, `test_polars_lane_completeness.py` -- so this converts the prose into one. Stdlib-only `tokenize` + `ast` over `graphistry/`, wired into `bin/lint.sh` so it shares the existing `python-lint-types` matrix (py3.8-3.14) with no new workflow and no new job; ~3s, identical counts across interpreters. Three checks: `comment-block` (a run of 2+ adjacent full-line `#` comments -- 3+ for a Sphinx `#:` run, which the owner flagged as a prose loophole), `perf-claim` (complexity notation or performance vocabulary, which belongs in pyg-bench as a measured test), and `issue-rationale` (a standalone comment or docstring citing an issue number as the explanation instead of a test name). `comment-block` is a form rule and reads `#` comments only; the two content rules also read docstrings, because a claim does not become admissible by moving into one. Tests are exempt from `comment-block`/`issue-rationale` -- a test may explain its oracle -- but not from `perf-claim`. Enforcement is a **per-file count ratchet** against `bin/ci_comment_density_baseline.json` (948 `comment-block` / 216 `perf-claim` / 169 `issue-rationale` grandfathered), identical in shape to the type-hygiene guard. Acceptance was measured against reality rather than asserted: replayed over the three rejected branches at the commits the owner reviewed, the guard flags all 16 sites he flagged by hand, and every one of the 9 touched files exceeds its master cap, so the ratchet would have failed each PR. Two false-positive classes were measured and tuned out rather than left as noise: `regress`/`A/B` also name correctness concepts ("regression guard", "when A/B are disconnected") so they count only next to performance vocabulary, and a comment naming `pyg-bench` is a pointer to where the measurement lives rather than a claim -- together 128 of 344 raw `perf-claim` hits. Escape hatch is `# guard-ok: <check> -- <reason>` on the finding or above the run. Conventions in DEVELOP.md "Comment Density Guard". No production code changed.
- **Native polars `rows(binding_ops=...)` for UNBOUNDED directed variable-length patterns (`-[*]->` / `-[*0..]->`) (#1709)**: the Cypher multi-alias bindings table already lowered natively for fixed-length and *bounded* variable-length segments, but an unbounded fixed-point segment declined with `NotImplementedError: polars engine does not yet natively support cypher row op 'rows'`. This was the last shape blocking `engine='polars'` on LDBC SNB interactive-short-6 (`MATCH (m:Message)-[:REPLY_OF*0..]->(p:Post)<-[:CONTAINER_OF]-(f:Forum)-[:HAS_MODERATOR]->(mod)`), the one interactive-short query polars could not answer. It now runs natively: a dedup-by-node frontier walk finds the exhaustion depth, then the SAME lazy bounded pair-join loop the `-[*1..k]->` arm uses materializes one row per distinct edge SEQUENCE (Cypher path multiplicity, parallel edges included) — no pandas bridge, no `to_pandas()` round trip. A cycle reachable from the seed means infinitely many paths; that raises the same E108 "require terminating variable-length segments" error pandas raises — same exception class and same `.code` on both engines — and is detected before the path expansion blows up rather than after, bounded by the REACHABLE node count so an unreachable remainder of the graph costs nothing. Still declining honestly (NIE, never a silent answer): UNDIRECTED unbounded (`-[*]-`, needs the min_hops == 1 multiplicity reconstruction plus backtrack-aware termination — pandas rejects it outright), aliased variable-length relationships (pandas rejects those too), unbounded segments WITHOUT `to_fixed_point` (pandas silently truncates at a bound this lowering cannot reconstruct), unbounded segments with `min_hops >= 2` (`-[*2..]->`: pandas' step pairs are pruned by min_hops against a dedup-by-node eccentricity, which this raw-edge reconstruction cannot reproduce — serving it would return a different count with no error), and `to_fixed_point` combined with an explicit bound (declined on master too; it is not Cypher-reachable, since the parser only sets the flag for `*` / `*k..` where there is no maximum, but through the AST surface it hits the same reconstruction gap for `min_hops >= 3`). Cross-engine parity is the gate: differential fuzz vs the pandas oracle over random DAGs and cyclic graphs with self-loops and parallel edges, plus pinned IS6/zero-hop/multiplicity/cycle tests.

- **GFQL secondary node property indexes (`create_index('node_prop', column=...)` / `g.gfql_index_node_props([...])`)**: a seed predicate on a NON-key column — `MATCH (m {id: 42})` where the graph's node id binding is some other column — previously cost a full node scan, because the registry only indexed the node-id binding and the CSR adjacencies. A property index is the same pay-as-you-go sidecar as the existing kinds: sorted distinct values over node **row positions** (CSR, so duplicate values are indexable), never reorders `.nodes`, fingerprint-validated so a `.nodes()` rebind is treated as absent (safe miss, never a wrong answer), engine-polymorphic (numpy host / cupy on-device), and policy-gated (`off`/`use`/`auto`/`force`). The seeded fixed-hop planner picks the **most selective** indexed scalar predicate in the seed filter using a free CSR-offset estimate, gathers those candidates, and applies every remaining predicate to them — so results are identical whether the index is present, absent, stale, or cost-gated out. `show_indexes()` lists property indexes; `drop_index('node_prop', column=...)` drops one. Only integer columns are indexable today (float NaN ordering, strings on cupy, and nulls all decline to the scan); widening that is additive. **Perf (dgx-spark, official LDBC SNB SF1, 3.18M nodes, warm median, value-identical 19-row result):** interactive-short IS7 `71.6 ms -> 19.5 ms` (**3.7x**), with a one-time `112 ms` build — the seed lookup itself goes from a `51.2 ms` scan to `0.096 ms`.

### Performance
- **The two-hop `count(*)` kernel consults precomputed degrees, replacing its O(E) pass with an O(N) dot.** With per-type degree facts resident, `sum_e indeg(src(e))` is computed as `dot(indeg, outdeg)` over the domain rather than a `bincount` plus gather over every edge — measured at board scale as 6.76 ms of query work becoming 0.046 ms. Values are identical by construction (the degree product is the same quantity) and pinned differentially against the scan on random typed graphs. Two subtleties are pinned because neither is visible to a value test: the consult SLICES the degree arrays to the proved domain interval, where an off-by-one would silently miscount rather than fail; and the fact is validated against the BOUND edge frame rather than the transient per-type subset it was counted over — anchoring identity to the subset makes every lookup miss, so the facts are built and never used while answers stay correct. A gapped node space builds no degree facts at all, since the arrays are indexed by `id - lo` and have no valid indexing there.
- **Column-stat fact decisions are visible in `gfql_explain`**: facts are a pure accelerator, so a dead one is INVISIBLE — the query still returns the right answer by falling back to the scan, and every value test stays green while you pay the build for nothing. Each consult now records a decision under `op: col_stats`, distinguishing the cases whose fixes differ: `absent` (no fact for this key), `stale` (a fact exists but the frame was rebound since), `insufficient` (live, but cannot prove what the plan needs — what a whole-frame fact always is against a typed pattern), and `served` (a scan was skipped). Gated by the same `_trace_active()` check the adjacency decisions use, so it costs nothing outside `index_trace()`/`gfql_explain`. This also makes engagement testable against a public surface instead of by monkeypatching private callees — which matters, because patching a name another module imported directly silently fails to intercept.
- **Per-type column-stat facts become opt-in, and build in one pass**: per-type facts cost a grouped pass per type column at build time, and only typed count shapes can spend them, so two things change. The edge role now aggregates BOTH endpoint bindings in a SINGLE grouped pass instead of one pass per endpoint. And building them from a bound `GraphSchema` moves behind `col_stats_by_type=` on `gfql_index_col_stats()` / `gfql_index_all()`, defaulting False, so binding a schema no longer changes index cost; under the `label__X` convention the cost scales with label count. The flag is itself an EXPLICIT request, so it RAISES when it can satisfy nothing — no schema bound, or a schema declaring no type column the frames carry — rather than no-oping; partial coverage (a declared label the frame lacks) still skips, since a schema is a contract for the whole graph. Explicit `node_type_column=` / `edge_type_column=` requests are unaffected: asked for by name, still built, still raising when unusable. Values are unchanged in every arm — a regression where the shared pass fingerprinted facts across all aggregated columns (making each look stale on lookup) was caught by the engagement pins and fixed by fingerprinting per column. Pins: single-pass vs per-column equivalence, all-or-nothing decline across columns, and the opt-in gate on both entry points. Measured effects live with the receipts in pyg-bench.
- **Per-type column-stat facts (`gfql_index_col_stats(node_type_column=..., edge_type_column=...)`)**: whole-frame facts are provably useless on a TYPED graph — a typed pattern's domain is a strict subset of the node frame (so no dense-interval hint is derivable) and the edge endpoint interval spans every label (so containment can never be proved), which is why the multi-type GraphBench board measured the v1 facts as no-harm/no-help. Facts are now additionally keyed by `(type_column, type_value)`, built one grouped aggregation pass per column, and consulted via the single scalar equality a typed pattern lowers to; whole-frame facts remain the fallback and a miss anywhere still costs the scan, never an answer. The partition gate admits ONLY a lone scalar equality, because a further-filtered domain is no longer the partition and its ids need not stay dense. Per-type requests are made BY NAME, so an unusable one raises rather than silently skipping. Pins: the three-arm gate (no facts / whole-frame / per-type — hint and proof appear only in the last, answer identical in all) across pandas, polars and cuDF; the partition-key admission matrix; extra-predicate hint refusal; unusable-request raise. Measured effects live with the receipted micro in pyg-bench.
- **The single-hop grouped-aggregate fast path declares its plan columns (round-4 follow-up)**: the node/edge filters project to the ids plus the props the compiled plan actually references, on every engine, via the same monotone `_filter_project` admission rule the count path uses. A referenced prop missing from the frame stays excluded, so the existing missing-prop decline is untouched. Pins: narrow widths + decoy exclusion per engine with eager-twin value parity; missing-prop decline parity.
- **Small-frame gate for the projected filters (fix-forward on round 4)**: the polars lazy filter+select carries a fixed per-call plan cost that small frames cannot amortize — the receipted 20k board caught the q8 cell tripping its locked floor. Frames under a fixed row threshold now filter eagerly and cut columns via a buffer-share select (identical output contract, no added overhead); large frames keep the lazy narrow gather that improved the 100k board. Projection pins unchanged (both arms return exactly the projected columns).
- **GFQL verified column-stat facts (`g.gfql_index_col_stats()`, folded into `gfql_index_all()`)**: the index registry gains per-column facts (min/max/null count, integer flag) for the bound node id and edge endpoint columns, under the same identity+fingerprint validity contract as the physical indexes — a rebind is a safe miss, never a stale answer. Consumers use facts conservatively: full-frame bounds contain every subset's bounds and zero nulls on the frame means zero nulls on any subset, so the dense two-hop `count(*)` kernel now skips its O(E) endpoint-bounds scan when valid facts already prove containment, and falls back to the scan (never declines) when they cannot. Integer columns only in v1; unfact-able columns are skipped. Registry copy methods move to `dataclasses.replace` so added fields can never be silently dropped by a copy. Pins: fact build + identity invalidation per engine, both sides of the fact gate (skip with facts / scan without), conservative-miss fallback (out-of-domain value on a filtered-away row must scan and serve), `gfql_index_all` inclusion. This is typed-ontology phase 1's first fact kind; measured effects live with the receipted lanes in pyg-bench.
- **The two-hop `count(*)` fast path projects its polars filters to the id columns (round 4).** Every consumer in the count-shaped path reads only the node id and edge endpoint columns, so on polars the node/edge filters run as one fused lazy filter+select each instead of materializing full-width frames. The filter expr is built against the full schema (predicates may reference projected-away columns) via the same validated builder, so the typed error/NIE contract is unchanged; pandas/cuDF keep full width. Pins: projection widths + value on the decoy-column fixture (both engines), narrow-vs-full row parity, and E302 error parity through the narrow lane. Measured effects live with the receipted lanes in pyg-bench.
- **The dense-domain two-hop `count(*)` kernel elides its second degree table (round 3).** Profiling the round-2 kernel showed the call dominated by the counting body itself, not the proofs or conversions. One algebraic change, values identical by construction: `sum_b indeg(b)*outdeg(b)` equals `sum_e indeg(src(e))` — each middle node contributes its in-degree once per out-edge — so the out-degree bincount and the aligned product-sum collapse into a single gather-sum of in-degrees at each edge's source. Exactly one O(E) bincount remains, on every backend (numpy and cupy; on cupy this also drops a kernel launch). No new guards, no new state. Mechanism pins updated to the one-bincount shape via the array-namespace spy; a new pin checks the gather-sum against the degree-product oracle on duplicate-heavy random graphs in both the raw and shifted lanes. Measured effects live with the receipted lanes in pyg-bench and the docs board.
- **The dense-domain two-hop `count(*)` kernel elides its interval shift (round 2).** Line-level profiling overturned round 1's residual attribution: the dominant cost was materializing two fresh shifted id arrays per call, not the bincounts. Three changes inside the proof-gated kernel, values identical by construction: when `lo >= 0` and `hi+1` fits the table budget the domain guard already enforces, the raw arrays are counted directly (the bounds proof guarantees the `[0, lo)` prefix is all-zero); distant or negative intervals shift through one reused scratch buffer; and the polars bounds proof fuses its six reductions into one parallel select. Lane pins via an array-namespace spy plus both sides of the table-budget boundary; all round-1 parity and decline pins unchanged. Measured effects and the honest hardware-transfer note live with the receipted lanes in pyg-bench (`results/graphbench-board-{20k,100k}-cand-20260803`) and the docs board.
- **GFQL fused two-star grouped count: minimal-join plan.** The fused polars lane for `MATCH (p)-[r1]->(i), (p)-[r2]->(c) WHERE ... RETURN keys, count(p)` drops two provably redundant semi-joins (the left-arm shared-domain semi commutes into the inner join that follows it; the right-arm second-leaf semi is subsumed by the unique-keyed group-property lookup join) and folds the eager group_by/sort/head tail into the single collect. The empty-match openCypher n=0 probe rebuilds restricted counts on its branch only, and grouped LIMIT 0 keeps the eager tail; both pinned. Values are byte-identical to the pandas oracle and the forced-decline eager twin. Measured effects live in the receipted lanes in pyg-bench (`results/graphbench-board-{20k,100k}-cand-20260803`) and the docs board in `docs/source/gfql/performance.rst`.
- **GFQL fused single-hop grouped aggregates (graph-benchmark q1/q3/q4 class) stop paying for domain semi-joins their property joins already subsume.** The fused polars lane emitted both endpoint domain semi-joins unconditionally, then inner-joined the SAME filtered node frames for the property lookups. When an alias carries property columns, that inner join keeps exactly the member rows the semi-join keeps — null endpoint ids match neither join, a semi-join never multiplies, and the inner join's multiplication on duplicate node ids happens with or without the semi-join in front of it — so the semi-join is provably pure cost, and polars 1.42 does not eliminate it. An endpoint's semi-join is now emitted ONLY when its alias has no property join (e.g. the `count(*)` start arm of q4, where it is the sole membership restriction). The proof is algebraic subsumption, not a data property, so there are no decline guards and no new kernel; value identity is pinned by the existing 10-graph × 14-shape fused-vs-eager-vs-pandas differential matrix plus a new plan-shape pin (a domain semi-join is emitted iff its alias carries no property join). On the receipted DGX candidate lanes (combined publication build `938f22851` = master `f875724ce` + the four graph-benchmark perf branches; pyg-bench `results/graphbench-board-{20k,100k}-cand-20260803`), the comparator's verdicts move: q3@20k `TIE` (polars 5.80 ms) → `WIN 1.41x` (4.60 ms), q4@20k `LOSE 1.19x (WEAK: slot ranges overlap)` (3.97 ms) → `WIN 1.13x` (2.88 ms), q1@20k `WIN 1.71x` (8.95 ms) → `WIN 2.01x` (7.54 ms); at 100k q1 `WIN 4.91x` → `WIN 5.77x`, q3 `WIN 2.51x` → `WIN 3.45x`, q4 `WIN 1.28x` → `WIN 1.36x`.
- **GFQL two-hop `count(*)` (graph-benchmark q8 class): a proof-gated dense-domain kernel replaces the domain-restriction semi-joins.** The equal-domain branch of the two-hop count fast path (`MATCH (a {t})-[{r}]->(b {t})-[{r}]->(d {t}) RETURN count(*)`) spent its time restricting the rel-filtered edges to domain × domain — two semi-joins on polars, two isin masks on pandas/cuDF — not counting. When the domain's ids form a dense integer interval `[lo, hi]` (`n_unique == hi - lo + 1`) and both endpoint columns are provably integer, null-free and bounded by `[lo, hi]`, interval membership IS set membership: the restriction is provably the identity and the degree product collapses to two O(E) bincounts plus one O(N) aligned product-sum. The proof — a handful of O(E) min/max reductions — is a data property, not a query-shaped hack (dense type-partitioned ids are the idiomatic multi-table graph encoding); any failed guard declines to the existing memoized semi-join path unchanged (out-of-domain endpoints, gapped/non-integer/null ids, empty edges, memory guard). Engine-polymorphic via the index module's array helpers (numpy host for pandas/polars/polars-gpu, cupy for cudf). When the kernel serves, no cross-call memo is written: one-shot and warm calls converge, removing the #1825 binding sensitivity for this shape. Values byte-identical vs the forced-decline semi-join path; every decline guard is pinned. On the receipted DGX candidate lanes (combined publication build `938f22851` = master `f875724ce` + the four graph-benchmark perf branches; pyg-bench `results/graphbench-board-{20k,100k}-cand-20260803`), the comparator's q8 verdict moves from `LOSE 2.94x` (polars 8.24 ms) to `WIN 1.27x (WEAK: slot ranges overlap)` (2.22 ms) at 20k, and from `LOSE 2.44x` (33.25 ms) to `LOSE 1.52x` (14.72 ms, with the round-2 shift elision) at 100k.
- **GFQL compile: the row-expression Transformer class is built once per process, not per parse** (2.5-2.8x compile on the cached-parser path): `@dataclass` re-executed its generated `__init__`/`__eq__` source on every rebuild, ~40% of compile time. Instances are still created per parse, so nothing stateful is shared; the class cache is registered as a process singleton in the GFQL cache registry with a survives-clear pin.
- **Compiled Cypher plans are shared process-wide instead of per-`Plottable`, so a one-shot query stops recompiling a plan the process already has.** `compile_cypher_query(parse_cypher(query), params=..., node_dtypes=...)` never sees the graph, so its result is a pure function of the query text, params, node dtypes and resolved engine. The cache nevertheless hung off the caller's `Plottable` by `setattr`, which partitioned it by something that cannot change the answer: the *second* query on a graph was fast and the *first* was not, and a one-shot query was always the first. Measured on dgx-spark under the perf lock at graph-benchmark 20k, that cost the first query on a `Plottable` **+1.6 to +2.5 ms (+21% to +52%)** versus the second, on q3/q4/q5/q7/q9 alike, while a bind-only control cost 0.02 ms. The cache is now a bounded module-level LRU (128 entries) under a lock, keyed by `(language, query, params, node dtypes, resolved engine)`; values are `@dataclass(frozen=True)` chains and plans, so no DataFrame is reachable from a cached entry and a process-lifetime cache cannot pin user data. Removing the `setattr` also drops one of the three `plottable-setattr` sites the type-hygiene guard tracks. Position-balanced A/B against master `99c149758` (Kuzu 0.11.3 in the same session, cold binding, RUNS=51, 4 slots per arm, per-slot medians, values byte-identical on every arm) moves **every** cell at both scales by +0.6 to +2.7 ms and changes four verdicts: at 20k the board goes 4W/1T/4L to **5W/2T/2L** (q5 loss to win, q4 loss to tie) and at 100k 5W/2T/2L to **6W/2T/1L** (q4 tie to win, q7 loss to tie).

- **The polars two-hop `count(*)` builds ONE lazy plan instead of five eager collects**: `MATCH (a {..})-[{..}]->(b {..})-[{..}]->(c {..}) [WHERE ..] RETURN count(*)` lowers to a fast path that computes the answer as a degree product — semi-join each edge arm against its two node domains, count in/out degree per middle node, sum `in*out`. Every one of those ops was issued EAGERLY, i.e. as its own `lazy().collect()`, so each intermediate materialized in full and with every edge column still attached, and no filter or projection could be pushed across an op boundary: profiled on the 20k graph-benchmark dataset the four-semi-join chain built a **199,939-row** wide frame that the degree join immediately reduced to 120,586, and 88–96% of the query's wall time sat inside those collects. The DISTINCT-domain case — the three node domains and/or the two edge matches are not all equal, which is what a `WHERE` on the middle or end node produces — is now expressed as a single lazy plan collected once, so polars pushes the src/dst projection into the semi-joins. The algebra is unchanged (same semi-joins, same `group_by().len()`, same `(in*out).sum().fill_null(0).cast(Int64)`), so the value is identical including openCypher's count-over-no-rows `0` on an empty match. The EQUAL-domain case is deliberately NOT routed through it: that shape takes a degree-count branch whose counts are memoized on the Plottable across calls, and fusing it would trade a cross-call cache hit for a per-call replan — it is byte-identical to before, and a test asserts the fused lane is not even *called* for it. The lane DECLINES (falling through to the untouched eager code, never answering differently) for non-eager-polars frames and for an edge column already carrying a degree-counter name. Not a GPU change: like the eager code and the fused two-star lane, it collects on CPU polars for both `polars` and `polars-gpu`. **Measured** on dgx-spark, matched cross-engine graph-benchmark lane (all nine OLAP queries, same query text per engine), one perf lock per scale, position-balanced `K M S S M K` slots ×2, per-slot medians (never best-of), rows and canonical values compared on every cell: **`engine='polars'` distinct-domain two-hop `count(*)` `16.91 → 10.02 ms` at 20k (−40.7%) and `68.04 → 37.96 ms` at 100k (−44.2%)**, per-slot ranges non-overlapping at both scales (20k 15.90–18.05 vs 9.23–10.29; 100k 65.9–69.7 vs 36.5–39.3). Against same-session embedded Kuzu that turns the 20k cell from a 1.55× LOSS into a **1.09× WIN** (Kuzu 10.90 ms, ranges non-overlapping) and widens the 100k cell from a 1.25× win to **2.23×** (Kuzu 84.73 ms). The equal-domain cell is UNCHANGED by this PR at both scales (20k 2.44 → 2.30 ms, 100k 5.46 → 5.62 ms — ranges overlap = TIE, which is the point of the measurement). That cell's headline number is NOT one-shot-honest and this changelog does not claim it as a win: the degree counts it reports are memoized across calls onto the caller's `Plottable` (#1825), so a warm repeat call is fast while a one-shot query loses to embedded Kuzu; this PR neither causes nor fixes #1825. What this PR does do for that shape is make its MEMO-MISS branch — the branch a one-shot query, a rebound `Plottable`, or any future removal of the cross-call memo actually runs — build the two degree frames as ONE lazy plan (`collect_all` over a shared filtered-edge sub-plan) instead of materializing the whole filtered edge frame and grouping it twice eagerly. Same algebra, same values; the memo HIT returns before reaching it, so a warm call is untouched. **Measured** the same way (dgx-spark, perf lock, position-balanced `A B B A B A A B` slots, per-slot medians, 21 runs + 5 warmup per slot, value- and row-identical across arms): equal-domain memo-MISS **`10.94 → 8.25 ms` at 20k (−24.5%, ranges 10.24–11.10 vs 7.65–8.71, non-overlapping)** and **`48.27 → 33.13 ms` at 100k (−31.4%, 47.65–48.89 vs 32.68–33.66, non-overlapping)**; the same query issued ONE-SHOT on a fresh `Plottable` goes `12.19 → 9.18 ms` at 20k and `49.67 → 34.62 ms` at 100k. The memo-HIT cell (20k 1.84 → 2.14 ms, 100k 5.41 → 5.84 ms), the distinct-domain cell, and a `bind_only` control all come back as TIEs, which is what shows the change is confined to the miss branch. Every other cell on both engines is a TIE. The pandas arm — untouched by this change — reproduces the reference board to +0.3%…+4.1%, which is what shows the harness matches it. Value identity is the gate throughout: a differential over 972 query shapes × 6 graphs (5,832 comparisons, 4,815 with the fused lane engaged) found zero divergences from the eager code or from the pandas oracle, and pinned tests cover multiplicity (parallel edges, self-loops, duplicate node rows), empty matches, non-numeric ids, degenerate column bindings, and both declines.
- **A single-key pure `count(*)` with provably LOW group cardinality skips polars' partitioned group-by**: inside the fused single-hop grouped-aggregate lane, `group_by(maintain_order=True).agg(pl.len())` carries a FLAT ~2 ms coordination cost that exists only at low group cardinality — measured on dgx-spark (polars 1.35.2, 20 threads, interleaved, 90 samples/arm/cell, 214 cells, ZERO value mismatches), int keys at 20,000 rows go 32 groups `2.054 ms` → 48 groups `0.411` → 64 groups `0.291`. `value_counts` has no such cost, so for a pure `count(*)` it is the same value for a fraction of the time. It is NOT a drop-in: `value_counts` scales WORSE with input rows and at 1,000,000 rows loses even at 2 groups (`4.137 → 8.591 ms`), and applied ungated the identical formulation makes the matched graph-benchmark **q1** cell (~20,000 groups over ~200,000 rows) **2.7 ms slower at 20k and 8.6 ms slower at 100k** — q1 is a cell that currently wins, so an ungated swap trades one cell's loss for another's regression. The formulation is therefore chosen only behind two STATIC, O(1), **upper** bounds: group cardinality ≤ the HEIGHT of the alias node frame supplying the group key (every group value is a property value of some row of that one frame, so distinct values cannot exceed its height), and aggregate input rows ≤ the height of the already-filtered EDGE frame (the semi-joins only remove rows; the property inner-join can multiply them, so the row bound is only claimed once exactly one alias carries properties and its node ids are unique — a check that runs on a frame already known to be ≤ 32 rows). Both bounds over-estimate, and over-estimating is the safe direction: a loose bound can only DECLINE a shape the fast formulation would have served, never route a high-cardinality aggregate into it. The thresholds — **32 groups and 100,000 rows** — were fixed from the crossover curve BEFORE the formulation was validated on any query, because a threshold chosen after seeing the verdicts is unfalsifiable; 48 groups already fails at 0.96× and 150,000 rows at 0.80× on string keys. Strictly additive: every decline falls through to the untouched `group_by`, so the blast radius is a decline away from zero. It DECLINES a non-single-key or non-pure-`count(*)` aggregate (including `count(<property>)`, which counts non-null values rather than rows), a group key not supplied by exactly one alias, a second alias also contributing property columns, a group-key alias frame that is too tall / missing its node-id column / carrying duplicate node ids, and an edge frame over the row bound. **Measured** on dgx-spark under the exclusive perf lock, matched graph-benchmark q1–q9 lane on the canonical query text (`gb_queries.py`, md5 `6e7ae268a5a41742587fcb87854b6e27`), 24 position-balanced slots per scale (12 per arm), Kuzu 0.11.3 re-run in-session, per-slot medians: **q4 at 20k `4.96 → 3.73 ms` (−1.23 ms, −24.7%), the two arms' slot ranges NOT overlapping**, which takes the board's last 20k loss from `1.65×` to `1.25×` of same-session Kuzu. Under the board's overlap rule that scores a TIE rather than a loss, but the overlap is **0.015 ms** and the median still favours Kuzu, so it is reported as *a loss narrowed to near-parity, not parity*. Engagement is exactly one cell: on the real board data the gate is consulted for q1/q2/q3/q4 and **admits only q4 at 20k** — q4 at 100k declines because its 7,117-row City frame carries only 3 distinct countries and an O(1) height bound cannot see the 3, and q1/q2 decline on BOTH bounds at both scales. q1, q2, q3 and q8 are arm-vs-arm ties with overlapping ranges, and the pandas arm — which never enters this polars-only lane — ties on all nine cells at both scales, a built-in null control. Value identity is the gate on the number: one canonical value per query across every slot, both arms, both engines and both scales, matching Kuzu on every cell.
- **The polars single-hop GROUPED AGGREGATE builds ONE lazy plan instead of ~7 eager collects**: `MATCH (a {..})-[{..}]->(b {..}) [WHERE ..] RETURN <alias>.<prop> AS k, <agg> AS v ORDER BY .. [LIMIT n]` lowers to a fast path that semi-joins the edge frame against both node domains, inner-joins the projected properties on, groups, sorts and limits. Every one of those ops was issued EAGERLY — each its own `lazy().collect(_eager=True)` — so each intermediate materialized in full, the `select([src, dst])` projection could not be pushed into the semi-joins, and the `head()` could not reach back into the plan at all. That path serves three of the nine matched graph-benchmark cells (q1, q3, q4), and 74–96% of each of those queries' wall time sat inside those collects. The same op sequence is now expressed as a single lazy plan collected once — the algebra is character-identical (same `.unique()` id frames, same semi-joins, same un-deduplicated property lookups, same `group_by(maintain_order=True).agg(..)`, same per-key `nulls_last` sort, same `head`), so the value is identical, row ORDER included. The lane is strictly additive: the eager code is untouched and is the fallback on every decline. It DECLINES — never answering differently, only forgoing the speedup — for a non-eager-polars input frame, a property column missing from its alias' node frame (the eager twin discovers that MID-CHAIN and declines the whole fast path, so the guard is hoisted ahead of plan construction rather than left to be discovered after a plan already exists), source and destination bound to the same edge column, a projected column colliding with an endpoint column or the internal lookup key, an untranslatable aggregate, and — the correctness crux — **a result row order that ORDER BY does not fully determine**. Without every group key in the sort, the eager twin's order falls back to `maintain_order=True` group first-appearance order over an EAGER join output, which a lazy plan is free to change by re-ordering or re-siding joins; measured with an ungated variant of the same plan over 4 graph sizes × 4 seeds × 4 order-undetermined shapes, 47 of 64 comparisons diverged from the eager twin, and under `LIMIT` the divergence is a different ROW SET rather than a different row order. Not a GPU change: like the eager code and the fused two-star lane, it collects on CPU polars for both `polars` and `polars-gpu`. **Measured** on dgx-spark, matched graph-benchmark q1–q9 lane, one perf lock per experiment, master tree vs PR tree position-balanced `M P P M P M M P`, per-slot medians (never best-of), rows and canonical values compared on every cell, and replicated end to end in a second independent run: **`engine='polars'` q1 `13.31 → 8.96 ms` (−32.7%), q3 `8.54 → 5.53 ms` (−35.3%), q4 `6.99 → 5.05 ms` (−27.8%) at 20k**, per-slot ranges non-overlapping on all three in both runs; at 100k q1 `42.59 → 31.45 ms` (−26.2%) and q4 `12.19 → 10.43 ms` (−14.4%), with q3 `−9.1%…−13.0%` (non-overlapping in one run, overlapping in the other). Against same-session embedded Kuzu at 20k that widens q1 from a 1.12× win to **1.66×**, moves q3 from a **1.37× LOSS to a TIE** (Kuzu 6.29 ms; the two slot ranges overlap, so it is a tie and not a win), and narrows q4 from a 2.10× loss to **1.51× — still a loss**. The cells this lane is not called for are unchanged: q5 and q8 are ties at both scales in both runs. **Correction (#1825):** the claim originally made here that q8 *"stays a win over Kuzu"* does not survive re-measurement and is withdrawn. That cell's headline number is a CROSS-CALL MEMOIZATION artifact — the two-hop equal-domain degree counts are cached onto the caller's `Plottable` keyed by `id()`, so a warm repeat call is fast (2.02 ms @20k / 5.09 @100k) while a cold or never-warmed one is not (13.18 / 49.68 and 14.60 / 53.02 fresh), with a `bind_only` control at 0.02–0.04 ms ruling out re-binding as the confound. A ONE-SHOT q8 loses to embedded Kuzu by 3.1–5.2× at 20k and 2.8–6.0× at 100k. The measurement this entry actually reports — that this lane leaves q8 unchanged — is unaffected by the correction. The withdrawal is carried out in the published data rather than footnoted onto it: the two `graphbench.{20k,100k}.q8.polars_vs_kuzu` ratio cells are DELETED (the docs data contract refuses a ratio whose operands are not established as comparable, which is the right rule — a caveated ratio is still a ratio someone will quote), while the raw per-engine q8 figures remain as non-quotable, non-comparable cells carrying the disclosure. `gfql/performance.rst` no longer reads "GFQL wins q8". The pandas arm — untouched by this change — reproduces the reference board to +0.8%…+9.4% and same-session Kuzu reproduces it to −2.2%…+1.5% on the cells at issue, which is what shows the harness matches it. Value identity is the gate throughout: a differential over 19 shapes × 10 graphs, compared ROW-ORDER and COLUMN-ORDER sensitively against both the eager code and the pandas oracle, found zero divergences from the eager code; pinned tests cover multiplicity on BOTH arms of the hop (duplicate node rows, parallel edges, self-loops), null placement on group keys and on aggregate values, empty matches, dangling endpoints, non-numeric ids, degenerate column bindings, and every decline. One PRE-EXISTING divergence is disclosed rather than quietly changed: the polars property lookup is not deduplicated by node id while the pandas one is, so a node table carrying the same id twice multiplies matched rows on polars only — the fused lane reproduces the eager polars answer exactly, and a test pins both sides.
- **Plan-time constant folding for GFQL row expressions, and one canonical residual shape (#1800)**: the Cypher lowering serializes every row predicate it cannot push into `filter_dict` back to canonical predicate *text*, and both the row evaluators and the connected-join fast-path residual translator consume that text. There was no constant folding, so `toLower(i.interest) = toLower('Fine Dining')` and `toLower(i.interest) = 'fine dining'` reached those consumers as two different strings for the same predicate — and the fast-path translator recognized only the first. Since a *single* untranslatable residual declines the **entire** fused single-collect two-star plan, the second (equally idiomatic, and the spelling the graph-benchmark suite uses) dropped the query onto the eager per-op-collect path and onto the `where_rows` chain evaluator for every alias. A new pass (`graphistry/compute/gfql/expr_const_fold.py`) now evaluates pure, deterministic, literal-only sub-expressions at plan time, bottom-up, so the two spellings collapse into one and the translator learns a single shape; the residual matcher is correspondingly *narrower* than before, and covers `toLower`/`lower`/`toUpper`/`upper` uniformly rather than `toLower` alone. Folding is gated by a stated criterion, not a list: a call folds only if it is (P) pure and deterministic, (A) argument-closed after bottom-up folding, (E) **engine-invariant on those argument values**, and (T) total on them. (E) is load-bearing rather than ceremonial — pandas>=3 defaults to an Arrow-backed `str` dtype whose `utf8_lower`/`utf8_upper` are SIMPLE per-codepoint case mappings where polars' and Python's are FULL ones (#1802), so `toUpper(n.name) = 'STRASSE'` already answers differently on the two engines — and the region where Python, Rust (polars), Arrow (pandas>=3), libcudf and Java (the Cypher reference) provably agree is ASCII. **String folds therefore require ASCII arguments and decline otherwise**, which is a deliberate narrowing: the previous two-sided fast path compared a polars-lowercased COLUMN against a Python-lowercased LITERAL, an unproven Rust-vs-Python case-table assumption that a non-ASCII literal now declines out of instead of guessing at. Nine functions fold: `toLower`/`lower`/`toUpper`/`upper`/`size`/`substring`, plus `head`/`tail`/`reverse` — which on GFQL's surface are STRING operations (`row/dispatch.py` implements them as `.str.get(0)` / `.str.slice(start=1)` / `.str[::-1]`, and `eval_sequence_fn_scalar` checks `isinstance(value, str)` FIRST for `reverse`) and therefore fold under the same ASCII gate as the case folds; their LIST overloads parse to a `ListLiteral` argument, which the per-call argument guard already declines on its own. **Every decline is now filed under the MECHANISM that stops it, and every mechanism carries a witness a test executes**, to a stated bar: a disqualifier with no constructible violating expression is a guess, not a criterion, and the function either folds or its reason is restated as POLICY rather than CORRECTNESS. Three mechanisms have witnesses. (1) The **aggregates** — the only genuinely load-bearing deny-set here, because `count(1)` is argument-closed and `int`-valued and would sail through every structural guard the driver has; the witness is that the same call answers `1` over a one-row match and `12` over a twelve-row one, so folding it to a literal would be wrong. (2) The functions that are **not argument-closed in the shape the lowering emits** — `keys(n)`, `labels(n)`, `type(e)`, the internal `__node_entity__(a)` markers, and the quantifiers, which parse to a `QuantifierExpr` and so never reach the name lookup at all; the witness is the parsed node. (3) The functions whose literal-only call the engine answers with a **type the driver's contract guard rejects**: `sqrt`/`floor`/`ceil`/`ceiling`/`round`/`toFloat` return `float`, `toBoolean` returns `bool`, `range` returns a `list`, and the internal simple-CASE marker returns `bool` — so even a perfect folder could not fold them, and the witness is the engine's own value. (That is also where the `round` entry gets put in proportion: its neo4j-tie / JDK-6430675 reasoning is real and lives in the row kernel's docstring, but it does no work in this pass, because `round(1.5)` is `2.0` and the guard rejects it before any tie rule can matter.) Two groups have **no witness and now say so** rather than dressing a preference up as a correctness claim: `abs`/`sign`/`coalesce` are declined **by POLICY** — their literal-only value is guard-passing and identical to a plain Python fold, so folding could not change an answer, and the perf gain on literal-only arithmetic is nil — and `toString`/`toInteger` are labelled **UNVERIFIED**, because the claimed cuDF-vs-pandas float→string divergence could not be reproduced on any engine a CI lane here runs; a test asserts agreement on every engine it CAN reach, so a GPU lane would either turn that claim into a real witness or expose these as policy declines too. This replaces a 40-entry free-text reason table that nothing read — `fold_constants`' only name-keyed gate is the registry lookup, so the table could be neither right nor wrong — and three of its entries (`head`/`tail`/`reverse`) were in fact misclassified, citing an argument-closure reason that describes only their list overload. The classification is still enforced as a **partition of GFQL's entire Cypher function surface** by a test, so a newly added function cannot silently default to any side, and a folder that raises is treated exactly as a decline — a fold can never turn a runtime error into a plan-time crash. Each foldable entry carries three tests: the literal-only call folds to a PINNED literal, the same function with a non-literal argument comes back untouched, and — the one that actually protects the change — the folded and unfolded plans answer identically on the same data, per engine. One asymmetry is disclosed rather than smoothed over: on polars the UNFOLDED spelling of `head`/`tail`/`reverse` over a literal has no native row-op lowering and raises, while the folded spelling is a plain literal comparison it runs natively, so on that engine the pass WIDENS native coverage rather than merely renaming a predicate. A `$param` is substituted before the pass runs, so a parameterized `toLower($p)` canonicalizes exactly like a written literal and reaches the same fast lane; that is safe because the compiled-plan cache already keys on the parameters as well as the query text, and a test pins it end to end across engines. Measured on the graph-benchmark board's own query text (dgx-spark, polars, perf lock held, Kuzu 0.11.3 re-run in the same interleaved session): see the PR for the per-slot numbers.
- **Native polars chain combine is proportional to the traversal result, not to the graph**: two graph-sized terms sat inside a combine whose answer is a handful of rows, and both are gone. (1) `_combine_edges` ran the prev/next endpoint gates for EVERY step, including the node steps whose edge frame is `g._edges.clear()` — zero rows. The eager combine skipped those, but the collect-once rewrite lazified the step frames and `.lazy()` erases the height, so the skip silently went dead. The cost lands on the side that is NOT empty: for the first step the gate's key side is the whole node table, and polars builds the hash table on that side before discovering the probe side has no rows (isolated: 6.99 ms for one such join at N=2M, and a chain pays one per node step). The pre-lazy row count is now recorded when the step frame is still eager and an empty step is dropped from the id union — it can contribute no ids, so the result is unchanged by construction. The skip keys on KNOWN-empty only; a frame that arrives already lazy reports no height and is planned normally. (2) The output node rows were materialized in TWO passes over the node table — one for the ids the steps kept, one more for the surviving edges' endpoints the first pass missed — then concatenated. The output node set is the UNION of those two id sides, so the ids are unioned first and the node table is read ONCE. The row-level `unique(subset=[node])` is preserved verbatim: those rows feed `how="left"` alias joins where a node table carrying the same id twice would multiply rows. Measured on synthetic LDBC-IS5-shaped graphs (one-row answer, polars-engine resident indexes), varying one dimension at a time: **at fixed E=2M, N=250k → 4M went 10.17 → 45.48 ms before and 7.60 → 17.17 ms after (2.65× at 4M, and the node-count slope is 3.7× flatter)**; the edge-count slope is unchanged, as expected for a node-side fix, with the constant ~6 ms lower. Parity: identical full frames (all columns, row order included) across 280 shape × graph combinations and 400 duplicate-node-id combinations, plus the 1003-case polars chain differential suite. Pinned by tests that assert the boundary rather than a wall clock: the node universe must not appear in the edge plan at all, and the node table must be read at most once per query.
- **GFQL polars chain stops deduplicating semi-join key sides**: the native polars executor applied `.unique()` to every frame it fed into a `how="semi"` join. A semi-join emits a left row iff at least one matching right row exists, so duplicate keys can neither change which rows come back nor multiply them the way an inner join would — the deduplication was a full hash pass over the key column bought for no observable effect. On an unfiltered hop the key side **is** the node table, so this put **O(N) work inside a query whose answer is O(degree)**: the seeded single-hop plan built two such key frames per hop, each costing ~53 ms at 3.18M nodes — more than the rest of the query combined. The `.unique()` is now dropped everywhere the frame is provably a semi key side only (the `_semi` helper, the alias hop-window and next-edge endpoint gates, the two-hop fast path's endpoint gate, the `start_nodes` gate, the single-hop planner's id frames, and the index layer's `select_by_ids` polars branch — where the cuDF and pandas branches already used `isin` with no dedup, so the three engines now agree). It is deliberately **kept** on the alias frame that feeds a `how="left"` join, where duplicates genuinely would multiply rows, and the eager multi-hop loop is untouched (its frames also flow into concat/anti-join bookkeeping, a separate argument). Measured on a 3.18M-node / 14M-edge polars graph (LDBC SNB SF1-shaped), a seeded typed hop goes **127.4 → 57.1 ms (2.23×)** with identical row counts; at 1.75M edges **102.8 → 31.4 ms (3.28×)**, confirming the removed cost scales with node count, not edge count. Parity held across 380 differential comparisons covering duplicate node keys, null ids, dangling edges, duplicate `start_nodes`, and 11 traversal shapes; the gfql and chain suites show identical failure sets before and after. Pinned by tests that assert the boundary rather than the speed: duplicates reaching a semi key side must not change results or multiply rows, a dangling endpoint must still be excluded (the gate is load-bearing, not vacuous), and duplicate `start_nodes` must be inert.
- **Seeded chain combine stops joining against the full frame when the intermediate is empty**: `_lean_prefilter_right` shrinks the big side of the combine's `how='left'` merge to the keys actually present on the left, but it declined to do so in the one case where shrinking is both maximally profitable and trivially correct — an **empty** left. A left merge keeps only the right rows that match, so a zero-row left yields a zero-row result whatever the right side holds; the merge was nonetheless materializing the whole graph-sized frame. It now hands back a zero-row slice of `right` (same columns and dtypes, so the merge still produces an identical schema). Measured: a single-node query whose 0-row intermediate was joined against 14M edges went **112.64 → 17.29 ms**. The shrink is used at exactly one call site, which is `how='left'`; a merge that retains unmatched right rows (`right`/`outer`) would NOT be safe to shrink this way, and the tests pin both directions — the empty-left case must return an empty result, and the non-empty cases must be byte-identical to the unshrunk merge.
- **Native polars chain reuses the synthetic edge id as its stable row order**: when the executor had already added a synthetic edge-index column it also added a second, separate row-index column purely to restore input order at the end — two full `with_row_index` passes over the edge frame, and a redundant column carried through every intermediate. The existing synthetic id is already a contiguous, order-preserving row index, so it is now reused as the sort key and dropped once at the end. Only the pre-existing column is reused; when no synthetic id was added the separate order column is still created, so graphs that bring their own edge id are unaffected. Value-identical including row order (148.22 → 135.43 ms on a 3.18M-node / 14M-edge polars graph).
- **GFQL indexed typed-edge traversals stop scanning the whole edge frame (#1658)**: the index path built the simple-equality `edge_match` mask over ALL `E` edges — one `(series == val)` over the full column — and then read that mask only at `rows[edge_keep[rows]]`, the handful of positions the CSR adjacency lookup had already returned. That put an **O(E) predicate scan inside an O(degree) traversal**, which is why an indexed seeded typed hop scaled with the graph while the underlying `g.hop()` stayed flat. The predicate is now evaluated on the gathered candidate rows instead: `_build_edge_row_filter` does the schema-level validation up front (the dtype-mismatch decline that keeps error parity with the scan is O(1) and unchanged) and `_EdgeMatchRowFilter.mask_for(rows)` applies `col == val` to just those rows, using each frame's native `==` exactly as before (so cuDF string columns stay on the cuDF layer). This is a cost tradeoff, not a free win, and it is bounded rather than assumed: candidate-row evaluation beats one whole-column compare only while the candidates stay a small fraction of the frame, and a fixed-point walk that reaches most of the graph inverts it — the out- and in-indices are filtered separately, so it can gather up to 2E elements by random access against the eager form's single sequential pass over E (measured before the guard: an undirected `to_fixed_point` typed walk gathered 1.94×E and ran 1.2–1.6× SLOWER than master). A cumulative-cost guard now switches to the whole-column mask once gathered rows reach E/8, so total predicate work is bounded at ~1.125×E in that regime while a seeded hop — which gathers ~degree — never approaches the threshold and never builds it. An evaluation failure mid-traversal abandons the indexed path entirely so the scan fallback stays parity-safe. Measured on a 3.18M-node / 14M-edge polars graph (LDBC SNB SF1-shaped), a seeded typed-edge query with alias markers goes **309.9 → 57.4 ms (5.4×)**, value-identical, with the full-column compare (previously 248 ms, 81% of the query) gone from the profile. Parity held across 650 differential comparisons — pandas + polars × 13 traversal shapes × 25 random seeds on a dense graph with null-carrying string and numeric columns — comparing columns, dtypes, row counts and full content, including the decline paths (membership `edge_match` still routes to the scan; a dtype mismatch still raises the same `GFQLSchemaError`). One honest limit on error parity: only the O(1) dtype gates are parity-exact. A *data-dependent* comparison failure (e.g. a list-valued cell in an object column) is now observed only if it lands in the gathered candidates, so the indexed path can succeed where the scan raises. That needs pathological cell values to reach, but it is a real narrowing of the previous guarantee. Pinned by two structural regression tests that assert the *shape* rather than a wall-clock number: the predicate must see only candidate rows, and growing the graph 8× at fixed degree must not grow the number of rows it examines.
- **GFQL indexed fixed-hop bindings now dispatch BEFORE the canonical traversal (pandas / cuDF / native Polars)**: the resident-index fixed-hop path (`rows(binding_ops=...)`, the Cypher multi-alias `MATCH … RETURN` shape) was consulted only *inside* row materialization — after the engine had already run the full canonical traversal — so its compact path bag was computed on top of the graph-sized work it exists to avoid. Both the pandas/cuDF chain boundary and the native Polars chain now ask the same shared, structural gate first and, only when it can serve the WHOLE middle exactly, skip the canonical traversal and hand the compact state to the unchanged row materializer. Engagement stays operator/index/dtype/cost based — no query, schema, or hop-count recognition — and every unsupported, seeded, prefiltered, policy-bearing, shortest-path, or cost-gated shape still declines to canonical execution with identical results. On a standard LDBC SNB SF1 interactive-short profile this removed the redundant two-hop typed-mask and 16-merge buckets and cut the profiled call ~11.9× (1263 ms → 106 ms), exact 19-row oracle preserved.
- **Indexed seed lookup now covers a unique node id PLUS extra scalar constraints**: `{node_id: v, other: w}` previously fell back to a full node-table scan even though the unique node-id index can gather at most one row; it now gathers that one row and applies the remaining constraints to it. Missing ids and non-matching extra constraints return the same empty result as before, and duplicate-id graphs (which cannot build the index) are unaffected.
- **Seeded typed-hop property projection keeps its fast path through DISTINCT / ORDER BY / SKIP / LIMIT**: those trailing row ops are plain frame operations, so the fast path now delegates them to the canonical chain instead of declining the whole query.
- **The pandas/cuDF chain fast path serves NAMED patterns**: `_try_chain_fast_path` rejected any op carrying an alias, so `g.gfql([n(name='x'), e_forward(name='r'), n(name='y')])` fell to the full two-pass BFS purely because the ops were named — naming is a PROJECTION concern, not a traversal one, and it should not decide which engine path runs. The alias flag columns `combine_steps` would have merged in are now reconstructed directly from the edges the fast path returns (`_tag_fast_path_aliases`): `combine_steps` tags a node with an alias iff it still participates in a surviving edge, and those edges are exactly the ones the fast path already produced, so `isin` over their endpoint columns is the same predicate computed without the join. A seed whose edges all fail the filter yields an empty edge frame and is tagged `False`, which is the dead-end case. Deliberate declines kept: **alias names that collide with a binding column the tagger would overwrite** (a node alias equal to the node-id binding wrong-served — the flag OVERWROTE the id column while the full path raises — and an edge alias equal to the hop's FROM-side binding returned a DIFFERENT node set per lane; both found by adversarial parity testing and now declined, with decline + raise/parity pins; TO-side collisions keep parity and stay served), **undirected + named** (an undirected edge makes a node reachable as either endpoint, so alias identity is not derivable from the endpoint columns), **duplicate alias names** (E201 is raised by `combine_steps`, so serving here would bypass the check and let alias reuse silently succeed), and **a resident index that would actually serve the shape** (checked with `_resident_seed_indexes`, i.e. index VALIDITY for these exact frames — a registry-presence check instead declines on every query and silently turns the whole optimization into a measured no-op). **Measured** on a 200-node / 800-edge pandas graph, where data-proportional work is ~0 so this is the per-query plan floor. Five alternating paired runs against `origin/master`, each the median of 200 reps after 20 warmups: the named 3-op traversal `25.2 ms (24.2–27.0) → 2.3 ms (2.1–2.7)`, **~11×**, and the same pattern followed by `rows(binding_ops=...)` `40.4 ms (38.1–43.6) → 17.4 ms (16.8–19.8)`, **~2.3×**. The `rows()` output is byte-identical between the two arms and the traversal output is value-identical (dtypes differ deliberately, see *Changed*). **Scope, stated plainly**: this is a NATIVE `g.gfql([...named...])` / `g.chain([...named...])` improvement only. It is pandas/cuDF-only, and an instrumented run of the graph-benchmark q1–q9 lane showed the chain fast path is **never consulted** for those Cypher queries — they are served earlier by the Cypher-layer fast paths in `gfql_fast_paths.py`, or hit a separate single-op gate — so **no benchmark cell moves** and no lane currently exercises this. A benchmark lane over the native named-chain surface is required follow-up before any perf claim is made on the board.

### Changed
- **`resolve_engine('auto')` treats polars frames as a compute engine, not an input format**: AUTO on polars-frame graphs now resolves `Engine.POLARS` engine-wide — every surface that consults `resolve_engine` follows, including direct `g.hop()` with no engine argument, which now answers in polars frames instead of silently bridging to pandas. The legacy semantics (polars is an input format; coerce to pandas) survive under an explicit name, `resolve_input_engine`, used by the surfaces that genuinely compute in pandas/cuDF: layouts (ring, modularity, circle, FA2), hypergraph, `ComputeMixin` degrees/materialize/topological, DBSCAN clustering, and the remote GFQL/Python endpoints. Migrating any of those to native polars later is one call-site flip. `gfql_index_col_stats()` adopts the same AUTO gate as the rest of the index surface (it was un-preserving polars frames as the last step of `gfql_index_all`).
- **GFQL index build/validation under `engine='auto'` preserves resident polars frames (rework of the retracted #1767; requires the #1743 AUTO routing, which this stacks on)**: `gfql_index_all()` / `create_index()` / `show_indexes()` with the default engine now resolve POLARS when both bound frames are eager polars, indexing the frames in place instead of coercing-and-REPLACING them with pandas copies (the legacy `resolve_engine(AUTO)` input-format policy). With the #1743 routing underneath, the two default spellings finally meet: `gfql_index_all()` builds a polars index over the untouched frames, and `g.gfql(...)` with no engine routes to the native polars engine and SERVES it (`index_trace()` pins path=index, engine=polars) — the exact combination that regressed 125-534x to the scan floor when the 2026-07 revision shipped without the routing, which is why that revision was retracted and why this entry must not land before the routing does. `show_indexes()` under AUTO reports the routed truth: the previously not-usable "polars index + AUTO query" combination now shows `usable=True` (the #1841 columns), while explicit mismatched-engine previews keep the #1838 decline wording. Boundaries unchanged: explicit `engine=` still coerces; pandas- and cuDF-frame graphs resolve as before; LazyFrame, mixed-frame, edges-only, and nodes-only graphs keep the legacy pandas build path (and stay self-consistent, since the build coerces the frames it indexes).
- **`engine='auto'` (the default) now routes to the native polars engine when both bound frames are polars (#1743)**: AUTO on an all-polars-frame graph runs the native polars engine, falling back to the legacy AUTO path when the native engine declines a shape (`NotImplementedError`). Frames out follow the serving engine: polars for shapes the native engine serves, pandas for declined ones. Explicit `engine=` selections and policy-bearing calls are unchanged (the native executor does not emit the `postload`/`postchain` hooks, so policy-carrying queries stay on the generic path).
- **`engine='auto'` on an all-cuDF-frame graph prefers the lazy polars engine's GPU target when cudf-polars is genuinely usable (#1743)**: when every bound frame is cuDF and a once-per-process probe confirms the RAPIDS cudf-polars stack actually works (polars imports, `cudf`/`cudf_polars` installed, and a real GPU collect succeeds — a box with the wheels installed but a broken driver/toolchain probes `False` and stays on the legacy path), AUTO runs the query on `engine='polars-gpu'` instead of the legacy CUDF path. cuDF frames in still mean cuDF frames out: inputs cross cuDF→Arrow→polars at coercion and results cross back polars→Arrow→cuDF at the result boundary (lossless nulls/dtypes, no pandas detour — `df_to_engine(polars_frame, Engine.CUDF)` now takes the Arrow interchange instead of the lossy pandas double-convert). Any `NotImplementedError` — an honest engine decline, a GPU-collect failure, or a cudf-out conversion failure — falls back to the legacy CUDF path with identical values. Explicit `engine=` selections always win, policy-bearing calls stay on the generic path (same hook-gap reason as the polars arm), mixed-frame graphs are untouched, and the probe is registered as an exempt process singleton in the GFQL cache registry.
- **A served chain fast path now returns Cypher-conformant int/bool dtypes on named patterns too**: the pandas full path's rows-pivot upcasts non-id `int64 → float64` and `bool → object` through its merges. That is a pandas merge artifact, not a Cypher semantic — the openCypher TCK (`clauses/return/Return2.feature`, "Returning a node property value": `CREATE ({num: 1})` / `RETURN a.num` expects `1`, and the TCK value grammar writes an Integer as bare decimal digits and a Float with its decimals) and Neo4j (INTEGER and FLOAT are distinct property types; `valueType()` on an integer property reports `INTEGER NOT NULL`) both keep the integer, and this library's own **polars** and **cuDF** canonical paths already return `int64`/`bool` for the same query, so only the pandas merge upcasts. The chain fast path already preserved the conformant dtypes for UNNAMED patterns (documented in its docstring); serving named patterns extends that to the named surface rather than creating a new divergence, and the conformant dtype is deliberately kept rather than cast back to reproduce the defect. **User-visible** where a named pandas pattern is served by the fast path: an integer node property comes back `int64` instead of `float64` (`30` rather than `30.0`, including in JSON), and an alias flag column comes back `bool` instead of `object`. Values are unchanged. **Not aligned yet** (deliberately out of scope, follow-up): the pandas full path itself, and the Cypher-layer seeded projection, still emit the artifact — so pandas can still report `float64` for the same logical query depending on which internal path serves it.
- **The widened residual translator gets its cost back: the lowering is memoized, and the fused lane stops emitting a NaN mask it can prove is dead**. Widening `_residual_polars_expr` to `row_pipeline.lower_single_alias_predicate` (previous entry) turned a regex match into a full parse-and-lower on a path where every board residual was *already* native, and it regressed the matched graph-benchmark q1-q9 lane at both scales — q7 by 1.24x (20k) and 1.16x (100k) with disjoint per-slot ranges, q5 by 1.13x/1.09x also disjoint, q6 slower within overlap; the three cells that moved are exactly the three carrying residuals (`engine='polars'`, RUNS=101 WARMUP=10, 15 position-balanced slots, arms differing only by the pygraphistry tree, base `ed3904515` vs PR `7e9bd662d`). **Two measured mechanisms, two scoped fixes.** (1) *Parse tax*: `lower_single_alias_predicate` re-parsed and re-lowered on every call, at 3.3 us/call before the widening and 162 us/call after it — the cost is not the parse so much as the schema-width `LazyFrame` probe `_expr_output_dtype` runs per operand, and the predicate strings are a tiny fixed set per query. It is now memoized behind a bounded LRU (512 entries, so a long-lived process cannot grow it without limit), at 2.3 us/call. The key is `(expr, alias, columns_nan_free, ((column, dtype-repr), ...))`: names AND dtypes AND their order, because the same predicate over the same column names lowers differently when a dtype changes, and `str(dtype)` rather than the dtype object because polars' `DataType.__eq__` equates a dtype class with its parameterized instances and would HIT across dtypes that lower differently. Parser AVAILABILITY is deliberately NOT in the key — it is process state, not an argument — so it is probed ahead of the cache (~0.2 us), and no entry can outlive a parser that has gone away. (2) *A costlier expression*, which is why the loss grew with scale: the general lowering wraps every float comparison in `& col.is_nan().not()` so NaN compares IEEE/pandas/Cypher-style rather than polars-style (NaN = largest), and that mask took `p.age >= 23` from 0.23 ms to 0.52 ms at 100k. On the connected-join fused lane the mask is provably dead **for a bare column read**: every frame there is a filtered/joined projection of the graph's own `_nodes`, which `_coerce_input_formats` already ran through `nan_clean._pl_nan_to_null` on the way into `gfql()`, and selection/filtering/joining cannot introduce a NaN a column did not hold — the same justification the pre-widening narrow translator gave, and the same one `predicates.filter_expr_by_dict_polars` already relies on. So the lane opts in via a new `lowering_context.COLUMNS_NAN_FREE` contextvar, threaded by an explicit `lower_single_alias_predicate(..., columns_nan_free=True)` that nothing else sets. **The default is guard-ON**, so the general row-table lowering — whose frames have NOT been through gfql ingest — is untouched and any future caller is safe without knowing this exists. **Suppression is scoped to COLUMN REFERENCES, never to computed operands**: `n.a/n.b` is NaN at 0.0/0.0 and `sqrt(n.x)` is NaN at x<0 even on a perfectly clean column, so in-query float math manufactures NaN no ingest can have removed and keeps the mask on both lanes; a float LITERAL keeps its own (constant-false) term too, since only column reads are in scope. That restores exactly the guard-free set of the pre-widening narrow matcher. **Result**: q7 returns to parity with base — TIE at 1.02x at both scales, from 1.24x/1.16x — and q5 (0.95x/0.99x) and q6 (0.98x/1.01x) return to TIE as well, with no other cell moved and every cell's VALUE identical across all three arms at both scales. Tests pin the scoping in both directions: the fused lane emits a guard-free expression, the general row-table lowering still emits the mask, a computed operand keeps it and is answered IEEE-style over a real in-query 0.0/0.0, a natively-built polars frame carrying a genuine NaN is shown normalized by ingest before the lane ever sees it, and the memo is shown to agree with the uncached lowering on every shape while a dtype change alone produces a different expression.
- **The native polars residual translator covers the whole single-alias predicate vocabulary the connected-join WHERE renderer can emit, because it now delegates to the row evaluator's own lowering instead of re-deriving it**: `_residual_polars_expr` (`graphistry/compute/gfql_fast_paths.py`) recognized exactly two hand-written regex shapes — `(<toLower|lower|toUpper|upper>(a.col) = 'lit')` and `(a.col <op> literal)` for `= >= <= > <` — and returned `None` for everything else, and a single `None` drops the entire fused single-collect connected-join plan and re-evaluates that alias's residual through a `where_rows` chain. It now parses the residual with the row-expression parser, rewrites `alias.col` to the bare column its own frame actually carries, and lowers it with `lower_expr` through the new `row_pipeline.lower_single_alias_predicate`. **Parity is by construction, not by re-derivation.** The fallback being replaced is `where_rows_polars`, which is that same parser plus that same `lower_expr` under the same `_SCHEMA` dtypes followed by `table.filter(...)`; `alias.col ↔ col` is a bijection over the one frame involved; so the fast lane builds the expression the fallback would build and applies it the way the fallback would apply it. The accept set, the decline set and the answers are the evaluator's, and the dtype, temporal-literal, int-literal-division and float-NaN guards are inherited rather than restated, so the fast lane cannot drift from the evaluator when those guards change. Newly covered — each pinned by a differential against the forced chain fallback on the same frame AND by the expected rows, so a differential both sides get wrong cannot pass as parity: `!=` and `<>` (including the sharp edge, 3-valued NULL: a NULL operand yields NULL and `filter` DROPS the row, exactly as for `=`, where a pandas-shaped object-dtype `!=` would have kept it), `IS NULL`, `IS NOT NULL`, `IN [literals]`, `OR`, `NOT`, nested boolean combinations, `CASE WHEN`, arithmetic, and the row lowering's function whitelist (`substring`, `size`, …). Three former declines are retired as unnecessary rather than preserved: the **escaped-literal** decline (`'it\u0027s'`, `'C:\u005Cx'`) is gone because the literal is now unescaped by the evaluator's own parser instead of compared as raw regex-captured text, and is replaced by a non-vacuous differential over rows that really contain a quote and a backslash; the purely **layout** rejections (missing outer parens, reversed operand order, a function on the column side) are gone because nothing is matched by text shape any more; and `=`/`!=`/`IS NULL`/`IN` on a **Categorical** column translate now, since those are not `.str` kernels and the evaluator answers them (`toLower`/`toUpper` on Categorical still declines, because `.str` on Categorical raises in polars only). Every remaining decline is a shape the fallback declines too, so the row op's designed parity-or-error `NotImplementedError` still surfaces instead of a raw polars `ComputeError`: a property access on another alias, a bare identifier (including the whole-entity identity sentinel, which resolves only through the row table's `_NODE_ID`), an absent column, a numeric literal against a String column and the converse, a case function on a non-String column, and any node type outside the row lowering's own whitelist (map/subscript/slice/quantifier/comprehension). **`STARTS WITH` / `ENDS WITH` / `CONTAINS` / `=~` are deliberately NOT covered, and the reason is reachability, not difficulty**: `_pushdown_connected_join_where_filters` cannot render those to a row filter, so on the polars engine the whole comma-pattern query is rejected upstream with `GFQLValidationError` and no such residual ever reaches this translator — pinned by a test that spies the translator and asserts it is never called. Teaching it those shapes would be unreachable code; the real gap is in the connected-join WHERE renderer, where pandas answers those queries today and polars does not. **The justification is the vocabulary the Cypher front end already accepts, not a number** — and the number, once measured, was negative: the board's ten residual translations were all ALREADY native under the narrow matcher, so the widening converted no decline there and only added cost, regressing q7 by 1.24x/1.16x (20k/100k, non-overlapping per-slot ranges). Both mechanisms and the fix are the next entry; the widened COVERAGE is unaffected by it.
- **`is_polars_df` is a type predicate, and the engine-frame vocabulary has a canonical home**: `graphistry/compute/typing.py` now exports `PolarsFrame` (the `pl.DataFrame | pl.LazyFrame` union), a `PolarsT` TypeVar and `PolarsSeriesT`, TYPE_CHECKING-only so polars stays an optional dependency and no runtime import or version floor is added; `polars/dtypes.py`, which had defined the first two, re-exports them so there is ONE definition. `DataFrameT` is deliberately left pinned to `pd.DataFrame` — widening it into a cross-engine union fans out across every checked module, and the fix for a polars-only helper is to name polars, not to blur the pandas alias. Against that vocabulary `Engine.is_polars_df` is now declared `(df: object) -> TypeGuard["PolarsFrame"]` instead of `(df: Any) -> bool`, so the polars branch of an engine-dispatching helper is actually CHECKED against the polars API rather than silently accepted. `TypeGuard`, not `TypeIs` (PEP 742): `TypeIs` also narrows the negative branch, but to do that soundly it requires the narrowed type to be consistent with the declared input, and a polars frame is not a subtype of the pandas type these call sites declare — that is the difference from `dtypes.is_lazy`, whose input is already a `PolarsFrame`. A companion `is_polars_series` (the same import-light module check) narrows the SERIES call sites to `pl.Series`, which the frame guard would have mistyped. Consequences: the six per-branch `# type: ignore` comments in `Engine.py`'s dispatch block were written against an older stub set and named codes (`attr-defined`, `no-any-return`) that no longer applied — they were dead, suppressing nothing, and are now scoped to the one thing that genuinely cannot typecheck, the polars return value flowing out of a `DataFrameT`/`SeriesT` signature; `_pl_nan_to_null` takes the `PolarsFrame` union instead of the constrained `PolarsT` TypeVar, which a union argument cannot bind (an `@overload` set would keep the per-flavour precision but is unusable here — on the polars-less type-lint lane every signature collapses to `Any -> Any`); and two rebindings that mixed a polars result into a pandas-typed local (`gfql/row/frame_ops.py`, `gfql_unified.py`) return or branch directly instead. Typing only: no runtime behaviour, no public API, no new dependency. Measured on a stub-visible mypy lane with polars importable, repo-wide errors go 163 -> 157 (11 -> 9 files); the lane CI actually runs today is unaffected and still reports no issues.
- **The polars-engine index tests stop fabricating 20 failures on a cuDF-without-`cudf_polars` box** (tests only; zero runtime delta). `graphistry/tests/compute/gfql/index/test_index.py` built its engine list by appending `"polars-gpu"` when **`cudf`** imported — but `polars-gpu` is the `cudf_polars` GPU collect target and raises `ImportError: GFQL engine='polars-gpu' requires the RAPIDS cudf_polars stack` without it. So any environment with cuDF installed and `cudf_polars` absent (a common developer configuration) got 20 failures indistinguishable from product breakage, in a file that IS in the polars lane. CI never caught it because that lane installs neither package, so the parameter did not exist there — a gate can only fabricate failures where it is never exercised. The gate now tests `cudf_polars`. Measured: 20 failed / 116 passed before, 105 passed / 0 failed after, on a box with cuDF 25.10 and no `cudf_polars`.
- **`rows(table=...)` and rewrite-param regression suites now run on all four engines** (tests only; zero runtime delta — no production line changed). The #1788 and #1790 suites were parametrized over pandas + polars only, so the `table` guards they exist to pin were never exercised on cuDF or polars-gpu at all. Both files were already in `bin/test-polars.sh` (#1805), so their polars params did run; what ran nowhere was `test_rows_table_named_middle.py` outside that one lane — a module-level `pytest.importorskip("polars")` skipped the whole file in `test-gfql-core`, which installs no polars. Both files are now parametrized over pandas / cuDF / polars / polars-gpu from a **fixed** engine list plus a classified availability check; dropping the module-level `importorskip` also makes 5 pandas cases live in `test-gfql-core`. The availability check is deliberately not `available_nonpandas_engines()`, which builds its list by importability so a missing engine vanishes from the report instead of showing as SKIPPED, and it is deliberately not a blanket `except Exception` either: a missing module skips, a recognisable GPU-stack error skips **with its text quoted**, and any other failure propagates — because a skipped GPU parameter reads as evidence of passing. Both traps were hit by trying rather than reasoned about: a probe that ran the shape under test turned a reverted production guard into 20 SKIPS instead of 20 failures, and a blanket probe silently dropped cuDF from an otherwise-green GPU run on a transient `cudaErrorMemoryAllocation`. GPU receipts on dgx GB10 / cuDF 26.02.01 / polars 1.35.2 / `docker run --gpus all`: **45 passed, 3 xfailed, 0 skipped**; mutation-checked by reverting the #1788 and #1790 `table` guards — **24 failures spread evenly over all four engines (6 each)**, so the added parameters are not decorative. Two gaps the new parameters surfaced are pinned as strict xfails rather than papered over: #1803 (the indexed bindings bypass excludes `Engine.POLARS_GPU`, so polars-gpu silently takes the scan path) and #1804 (the native polars bindings builder never receives `alias_prefilters` — previously an unnumbered xfail).
- **Row execution context: `clear_row_exec_context` NULLs rather than restores, and that is now pinned rather than assumed** (tests + comments only; zero runtime delta — no production line changed). Review of #1793 asked whether the exit should RESTORE what the graph carried on entry instead of nulling, since `attach_row_exec_context` INHERITS on the way in (a `None` argument keeps what `g` already carries). Settled as NULL, for three reasons now each carried by a test: (1) `clear` is pure — it returns `g.bind()` and never writes through to the object it was handed, so an outer scope that set the field still has it afterwards and there is no caller state to save; that is what separates this from #1786, which WAS an in-place write onto the caller's own graph, and restore is the fix for a mutation. (2) The only channel restore would change is the RETURN value, and putting the seed back there IS the second half of #1786 — measured, a seed hand-restored onto a result changes the answer of the next query run on that result (7 → 2 → 1 rows). (3) No execution frame inherits a context it did not set: instrumenting `attach` over `graphistry/tests/compute` recorded 3907 calls and zero inheriting ones (53 entered on a graph already carrying a seed, but each was handed the identical `start_nodes` parameter, so the frame still owns the value), because the cross-segment `WITH` seed travels as the explicit `start_nodes` PARAMETER and never through the graph field. The new `test_exec_context_scoping.py` re-runs that ownership measurement as an assertion, so a future path that starts relying on inheritance reopens the decision loudly instead of silently losing an outer value. Mutation-checked in the deciding direction: implementing save/restore at all three attach sites fails 4 of the new tests on every runnable engine, while the existing #1793 suite passes unchanged — i.e. those tests could not distinguish the two designs and this file can. Engine-parametrized over pandas/cuDF/polars/polars-gpu from a fixed list plus a classified availability check (a missing module skips, a recognisable GPU-stack error skips with its text quoted, and any other failure propagates — a silently skipped GPU parameter reads as evidence of passing); GPU receipts on dgx GB10 / cuDF 26.02.01 / `docker run --gpus all`: 43 passed, 0 skipped.
- **`is_lazy` is a type predicate, so the polars engine's eager/lazy split is checked instead of asserted**: `dtypes.is_lazy` decides WHICH member of the two-member `PolarsFrame` union a frame is, but it was declared `-> bool`, so that answer was discarded at the call boundary — an eager-only attribute (`.height`, `.columns`, `.schema`) reached after a lazy guard was unprovable, and the native polars chain closed the gap with `cast("pl.DataFrame", frame)`. A cast is not a type: it re-asserts, unchecked, the exact fact the predicate had just established, once per call site, and a wrong one surfaces as a production `AttributeError` rather than a CI error. `is_lazy` is now declared `-> TypeIs["pl.LazyFrame"]` (PEP 742), which narrows the *negative* branch as well as the positive — the eager side is the one that needed it, so `TypeGuard` would not have done — and the cast is gone. Four previously untyped chain-combine helpers (`_semi`, `_combine_edges`, `_apply_node_names`, and the `_known_empty` guard) now carry real signatures: `_semi`'s two frames share the `PolarsT` TypeVar because polars joins do not mix eagerness, and the two combine helpers take the `_LazyShim` collect-once duck-type they are actually called with. Typing `_apply_node_names` also retired a `getattr(next_step, "edges_empty", None)` — the shim declares that tri-state in `__slots__`, so a typo is now a checker error instead of a silent `None` that would have re-armed the very cardinality gate the guard disarms. Internal only: no runtime behaviour, no public API, and the `TypeIs` import is `TYPE_CHECKING`-only, so no new runtime dependency floor.
- **GFQL execution context is declared rather than attached at runtime**: the private `_gfql_*` per-execution fields (index policy and registry, row-pipeline base graph, carried seed nodes, edge aliases, shortest-path backend, and the indexed-bindings handoff) are now declared on `Plottable` with defaults on `PlotterBase`, instead of being set with `setattr` and read back with `getattr(..., default)`. No public API or behaviour change; internal call sites are typed, and hand-rolled `Plottable` stand-ins must now construct the full context.

### Fixed
- **`OPTIONAL MATCH` followed by a terminal `WITH` keeps its binding rows on both engines (#1896)**: `MATCH ... OPTIONAL MATCH ... WITH ... RETURN` was served by the row-column WITH pipeline, which cannot represent OPTIONAL MATCH binding rows — it collapsed multiplicity, dropped null-extended rows, and mis-projected the optional alias on a multi-alias carry. Two narrow AST rewrites now route these shapes onto the connected optional-match left-join lowering instead: a pure bare-alias carry stage (`WITH a, b [WHERE ...]`) is dropped and its `WHERE` handed back as a post-join binding-ROW filter (openCypher: matched rows keep their bindings, null-extended rows pass or fail on their own values), and a terminal projection/aggregate stage that `RETURN` passes through unchanged is folded into `RETURN` so the direct aggregate lowering serves it. Shapes outside that (rename/DISTINCT/ORDER/SKIP/LIMIT on the stage, multiple stages, UNWIND/CALL, references to uncarried aliases) still decline typed rather than answering wrongly. Separately, the unmatched-prefix-row null-fill no longer synthesizes ANONYMOUS rows by count arithmetic: unmatched rows are anti-joined so each null-extension keeps its own carried seed identity, and the fill declines typed when an output has no prefix-frame column behind it. Pins: an admit/decline matrix over both rewrites at the AST level, a per-branch matrix for the carried-output resolution, and pandas+polars row-value oracles for the carry/aggregate/rename/LIMIT/decline shapes. Four openCypher TCK scenarios (`match-where6-2`, `match7-29/30/31`) promote from the capability-debt manifest to served.
- **A resident adjacency index no longer survives an `.edges()` rebind — silent wrong answers on both engines, present in 0.58.0 (#1913)**: after `g.edges(other_frame)` the index's identity guard correctly missed, but both chain executors then attached their synthetic per-edge id column and called `rebind_edges()` UNCONDITIONALLY. That call re-validated only the NEW frame's structural fingerprint (row count + bound columns + engine), never that the index was still live for the frame it was augmenting, so a CSR built over the OLD edges was re-marked valid for the NEW ones. Multi-hop and variable-length `chain`/`gfql`/Cypher on pandas and polars returned wrong subgraphs — including for `df.sort_values(...)`, an ordinary user action that preserves the entire edge set but permutes the CSR's row positions; `show_indexes()` meanwhile reported the index stale while those same queries were being served from it. **If you use `create_index`/`gfql_index_*` on 0.58.0 and rebind edge frames, results after the rebind may be wrong.** `rebind_edges` now requires the frame being migrated FROM and migrates only an index that is valid for it, so staleness is always miss-to-scan (correct, possibly slower) as the registry's contract promised; the executor's own shallow augmentation — the case the optimization exists for — still engages, verified by engagement pins, not just correctness pins. Consequently "rebind a fresh frame" works again as a recovery from in-place mutation; `gfql()`'s docstring now names rebinding and `drop_index` (`gfql_clear_caches()` is documented not to touch graph-keyed state, and never did — the two docstrings contradicted each other). Also widened the cache completeness lock to the rest of the GFQL execution path (`chain.py`, `hop.py`, `*_fast_paths.py`, `ComputeMixin.py`) and to process-global mutable state whatever its name: `_OFFENGINE_BRIDGE_WARNED` is now clearable, `_COST_GATE_FRAC_OVERRIDES` (deliberate tuning) and the registry ledger itself are exempt with written reasons.
- **Endpoint closure is one rule on every surface (#1888, absorbing #1808)**: with a bound node table, a pattern edge matches only if BOTH endpoints resolve to node rows. Previously five surfaces answered a dangling-edge graph five ways — pandas/cuDF kept dangling-destination edges (the #1808 asymmetry: destinations were only gated when a destination filter existed), `hop()` synthesized phantom NaN node rows (upcasting attribute dtypes), polars unconstrained chains returned all edges verbatim (and attaching a policy changed the answer), and polars' projection and count disagreed with each other. Closure is now enforced at the three execution kernels (shared pandas/cuDF hop, polars hop, polars chain fast path — one semi-join per endpoint, matching the prune pandas chains already paid); synthesized node tables are vacuously closed and skip the pass; adjacency-index paths decline-to-scan on dangling touches (answer-consistent). Policy on/off is value-identical. Three strict-xfail pins flipped; six closure-invariant green pins added.
- **The polars endpoint-closure gate resolves a NULL endpoint id against a NULL node row (#1888 review round 6)**: membership is the gate's whole implementation and the engines disagree about NULL — pandas/cuDF `isin` answers True for NULL-in-{..., NULL}, polars `is_in` answers NULL, and `filter` drops a NULL predicate. On a graph whose node table carries a NULL id row, `hop(engine='polars')` therefore dropped an edge with a NULL endpoint that pandas, cuDF and the pre-#1888 code all keep — the gate over-filtering a graph that is closed. The polars kernel now treats a NULL endpoint as resolvable exactly when the id universe holds a NULL. Pinned on all three engines, bound and synthesized node tables.
- **The rest of the NULL-endpoint surface is pinned rather than assumed (#1888 review round 7; tests only, zero runtime delta)**: round 6 fixed one null-blind membership site (the polars hop gate's `is_in`); the same blindness lives in every polars semi-JOIN, which never matches NULL to NULL. Four strict xfails now name the measured wrong answers instead of leaving them in a docstring: the polars hop keeps the NULL-endpoint edge but its node-output semi-join drops that endpoint's node row (so the output is not endpoint-closed); the chain surface answers the NULL question differently from `hop()` on the same closed graph (2 edges vs 3, all three engines — and the polars arm of that is this PR's own chain gate, so the cell XPASSes at the merge base); polars `count(*)` over an undirected pattern answers 4 where pandas/cuDF answer 6; and pandas/cuDF gate a NULL endpoint out of a SYNTHESIZED (vacuously closed) node table where polars does not. All but the polars chain arm reproduce identically at `526976e91`.
- **OPTIONAL MATCH returns openCypher null-extended results on the single-node-seed shapes that silently inner-joined (#1891)**: the seed gate excluded exactly the one-arm shapes whose two-arm twin already answered correctly, and its bypasses (aggregates incl. ungrouped `count(*)`, alias-only projections, zero-match arms) dropped unmatched seeds on BOTH engines — engine-parity-blind wrong answers. Those shapes now route through the connected left-join lowering; group-by keeps null keys so unmatched seeds keep zero-count/zero-sum/empty-collect rows; pure-carry `WITH` before OPTIONAL MATCH no longer NULLs carried seed properties; polars empty optional arms answer natively with typed-null schemas (no more data-dependent ANSWER→NIE flips or bare SchemaError); a `WITH`-carried scalar next to an aggregate no longer raises a raw KeyError when its name collides with an edge column (fast-path decline). Residual unsupported shapes decline with honest typed gates that describe the actual condition. 33 strict-xfail pins flipped (50/50 in `test_optional_match_semantics.py`).
- **`hop()` filters mean the same thing at every hops value, and `to_fixed_point` equals the saturated bounded hop (#1892)**: seeded `hops==1` evaluated `source_node_match`/`source_node_query` against the SEED frame while every other hops value used the node table — id-only seed frames errored at hops=1 but answered at hops=2, and a stale same-named seed column silently flipped values (both engines; introduced with #917's shortcut, which blame shows carried no semantic intent). Filters now always read the node table; at a seeded single hop only seeds can be sources, so the domain is semi-joined to the seed ids first. Separately, undirected `to_fixed_point` + wavefront + node filters returned seeds the filtered traversal never re-encountered (topology-only keep heuristics from #952); the keep set now intersects the traversal's reached set, so on the FILTERED undirected wavefront `to_fixed_point` equals the saturated bounded arm and pandas matches polars. All 8 #1892 RED pins flipped to green (42/42 in `test_hop_semantics_pins.py`), and `test_hop_boundary_matrix.py` adds 395 hand-oracled boundary cells over seed cardinality, topology (cycle, self-loop, parallel edges, star, disconnected, isolated), hop windows, direction and filters; 134 of them fail at this change's base. That matrix also pins, as strict xfails against #1918, three boundaries this change does NOT reach: the UNFILTERED undirected wavefront, where the bounded arm re-enters a seed over its own departure edge and so does not equal `to_fixed_point`; polars applying no undirected-wavefront seed strip at all; and the pandas cycle helper collapsing parallel edges.
- **The default engine no longer crashes same-path projections on polars-frame graphs (round-002; #1885's route)**: when the native polars engine declines a shape, AUTO's pandas fallback re-ran the pandas-idiom executors on the UNCOERCED polars frames — 7/7 same-path-WHERE + projection shapes crashed (`.assign` AttributeError, `len(LazyFrame)` in schema validation). The fallback now coerces frames to pandas first; eager and lazy inputs pinned to pandas parity. Round-002 also pinned as strict xfails: OPTIONAL MATCH + aggregate bypassing the seed gate into inner-join semantics (both engines agree on the non-Cypher answer), the WITH-carried-scalar-next-to-aggregate KeyError, sum-over-empty-match returning NULL where openCypher says 0, and the #1888 endpoint-closure divergences.
- **`import graphistry` crashed under a lowercase `LOG_LEVEL`**: `setup_logger()` passed the raw `LOG_LEVEL` environment value straight to `logging.Logger.setLevel()`, which only accepts uppercase level names (`INFO`, `DEBUG`, ...) or ints. A common lowercase value such as `LOG_LEVEL=info` therefore raised `ValueError: Unknown level: 'info'` during package import, breaking every downstream `import graphistry` in that environment. The value is now upper-cased before use, and the `TRACE` alias check is case-insensitive, so `info`/`INFO`/`trace`/`TRACE` all work. Regression test added in `graphistry/tests/test_logging.py`. (#1886)
- **`group_in_a_box_layout()` crashed on cuDF graphs**: the vectorized normalize converted per-partition stats to pandas before merging them into the engine frame, and cuDF's merge rejects a pandas right operand (`TypeError: right must be a Series or DataFrame`). Stats now stay in-engine; pandas path unchanged. (#1876)
- **Polars NaN normalization could serve WRONG ROWS after in-place mutation**: the ingest path cached a per-frame "clean" verdict keyed by `id()`, so injecting NaN through polars' in-place APIs (`replace_column`, `extend`, ...) after a clean verdict left the NaN visible to WHERE comparisons instead of reading as missing — silent row changes through the public API, the same class as the two-hop memo above. The verdict set is removed under the release's freshness contract: the UNDECLARED ingest path probes the frame's current content every call (the probe IS the cheapest freshness check; frames without float columns short-circuit), and cross-call reuse belongs to the DECLARED index layer, whose frame-immutability assumption is now documented (#1881). Also from the same amplification round: the shortest-path cache's recyclable `id()` token became a strong-ref `is` guard, and a vacuous execution-spy test was rewritten against the real `chain_impl` seam with a positive control.
- **The library honors its own immutability contract (audit + permanent pin)**: an audit of 242 in-place-write sites plus a 29-arm dynamic harness found GFQL proper clean on both engines, and three older public APIs mutating caller frames — `tree_layout()` and `label_components()` wrote layout/component columns into the user's bound nodes frame, and `transform_umap(merge_policy=True)` wrote `_batch` into the fitted graph's frames. All fixed with single batched `assign` calls (one copy per frame, not per column), plus the latent `align_shared_column_dtypes` parameter mutation. A parametrized no-mutation pin (`test_public_apis_do_not_mutate_inputs.py`) now guards the public surface on pandas and polars.
- **Bound-frame immutability is now the STATED contract, and every cache honors its recovery recipe**: frames handed to GFQL are treated as immutable (what makes verdict/index/fact reuse sound — the position of any engine with indexes); mutating a bound frame in place is undefined behavior, recovered by rebinding fresh frames or `gfql_clear_caches()`. The amplification round found the polars NaN clean-verdict cache violating the RECIPE, not just the contract: it was unregistered — invisible to `gfql_clear_caches()` and the cache completeness lock — so an in-place NaN injection had no supported recovery and silently changed WHERE rows. The cache is retained (O(1) repeat-ingest under the contract) and now registered/flushable, with contract-recipe pins. Also: the shortest-path cache's recyclable `id()` token became a strong-ref `is` guard, and a vacuous execution-spy test was rewritten against the real `chain_impl` seam with a positive control.
- **Known cross-engine divergences on degenerate inputs pinned as strict xfails** (`test_known_cross_engine_divergences.py`): #1808 (a dangling edge DESTINATION is matched by pandas/cuDF, dropped by polars — polars is the Cypher-correct side; the pandas endpoint gate is asymmetric) and #1739 (`HAS_<Label>` aggregation over duplicate node ids: the shared fast path keeps one row per id by frame order on pandas and both rows on polars). Both are pre-existing across releases, reproduce only on malformed input (dangling endpoints, duplicate ids), and are scheduled for the next cycle with parity-fixture re-baselining; the xfails make the fix PRs flip a pin instead of rediscovering the shapes.
- **#1824 groundwork + executable disclosure (polars-gpu fast paths still serve CPU work)**: every fast-path collect now goes through the target-honoring `lazy.collect`/`collect_all` (a source pin forbids bare collects), and the dispatch carries GPU-or-error NIE-decline plumbing — but the execution target deliberately stays CPU for now: flipping it on a real GPU exposed that the fast paths' EAGER arms (dense kernel, eager twins) never collect at all, and 86 polars-gpu tests were green only via the CPU mislabel. The full per-arm GPU-or-decline fix is #1824, next cycle; until then a strict xfail (`test_1824_polars_gpu_fast_path_serve_is_gpu_or_decline`) keeps the mislabel executable, and polars-gpu OLAP fast-path timings must be read as CPU-served.
- **LazyFrame input crashed undirected Cypher shapes on polars (#1740)**: the traversal joins the user's frames against eager wavefronts at many seams, and polars joins do not mix eagerness — lazy nodes (and for varlen, lazy edges) crashed with `TypeError: expected 'other' to be a 'LazyFrame'`. Patching one seam left varlen and multi-hop undirected crashing, so the polars chain entry now normalizes input eagerness once (LazyFrame is an accepted input format; the chain re-lazifies internally where plans benefit). Pinned: three undirected shapes × all four lazy/eager combinations, pandas parity, eager results.
- **Two-hop `count(*)` could return a STALE answer after an in-place frame mutation (#1825)**: the equal-domain degree counts were memoized by `setattr` onto the caller's `Plottable` keyed by `id()` — stable across in-place mutation and reusable after GC, the exact BLOCKER-1 pattern the same file forbids. The memo is removed rather than re-keyed: within one execution it never hit (one call per query), and CROSS-call reuse belongs to the fingerprint-validated index layer (`gfql_index_all`'s degree facts), which invalidates on mutation and is faster than the memo was. Pinned with a string-id fixture on purpose — dense-integer-id graphs are served by the dense kernel before the degree-count path, so the issue's own int-id repro reads as a false "fixed". Repeat-vs-one-shot parity is pinned as an identity. (Benchmark note, measured on the release board: NO cell moves — the fused lazy lane had already superseded the memo's value, so the unindexed q8 median is byte-identical with the memo gone [13.60 ms @100k] and the typed-index headline holds [3.55 ms]; the memo's only surviving effect was the stale-answer bug.)
- **A polars dtype could classify as a string in the pushdown planner**: `pd.api.types.is_numeric_dtype` returns a confident False for polars dtypes (no exception, so no fallback ran) and the string check accepted nearly everything, so polars `Float64` classified as a string. Classification is now polars-first and keyed on the dtype's type name rather than its repr — parameterized dtypes like `Enum(categories=[...])` render their arguments, so a repr whitelist silently missed them. Positive and negative pins across String/Categorical/Enum vs numeric vs neither. A consequence users see: `STARTS WITH`/`ENDS WITH`/`CONTAINS`/`=~` and bare float comparisons in comma-pattern WHERE clauses now answer natively on polars (they previously raised) with pandas-oracle parity pinned.
- **A denying policy could be silently bypassed on mixed-frame graphs under AUTO**: the transitional policy guard keyed on frame shapes while engine routing keys on `resolve_engine`, so a polars-edges + pandas-nodes graph routed to the polars path with the policy attached — where postload/postchain hooks do not fire yet. The guard now uses `resolve_engine` itself as its predicate, so every graph AUTO would route to polars is guarded; mixed-frame and edges-only deny pins added.
- **Degree facts now build on real graphs: the density requirement was mine, not the math's.** The builder refused any gapped id space, and real node spaces are gapped (the benchmark's own is), so degree facts built on every test fixture and on zero real graphs — answers stayed correct via the scan, making the dead path invisible until an engagement probe caught it. Density is not required for the arrays: ids absent from the span contribute zero to the dot, so degrees now build over each edge partition's own endpoint span (bounded by the existing span cap), and only the kernel's separate domain proof requires density — as it already did. The obsolete pin asserting the opposite is flipped, fixtures now use interleaved ids by default, and the gapped-space case pins both fact construction and exactness.
- **Timing magnitudes move out of GFQL product code into pyg-bench, and the semi-join no-dedup argument becomes a test.** Perf numbers in a public repo double as an optimization roadmap, so eight magnitude claims across five modules now state the SHAPE of each constraint (the dedup pass dominates at multi-million-key scale; the zero-row join compounds once per node step; streaming loses at interactive sizes) without the figures. Where a comment carried a claim NO test covered, the test was added rather than the prose kept: `_semi` skips a `.unique()` on its key frame, and that is now pinned both ways — duplicate keys select exactly what one copy selects (eager and lazy), a semi-join cannot fan out where an inner join demonstrably does, non-matching keys actually drop rows, and an empty key frame selects nothing while keeping the schema. No product behavior changes; the five non-test files are AST-identical, verified by `bin/ci_docs_only_check.py`.
- **cudf 26.02 removed `Series.dt.date` / `Series.dt.time`**, which the temporal comparison predicates called unguarded. They now fall back to equivalent formulations — a day-truncated datetime compares against a midnight `Timestamp` exactly as a date does, and a time-of-day timedelta against a `Timedelta` exactly as a time does — with the scalar paired to the dtype the truncation produces, so no comparison silently changes meaning. Pinned by simulating the accessor removal, so the regression is caught without a GPU.
- **`show_indexes()` reported `valid=True` for an index the resolved query engine cannot use**: GFQL physical indexes are engine-specific, so a fingerprint-fresh index built for another engine (e.g. a polars-built index inspected on a graph whose AUTO queries resolve to pandas) silently declines to a scan at query time — yet `show_indexes()` told the user everything was fine. This is the follow-up proposed in #1767's disposition ("stop `show_indexes()` reporting `valid=True` for an index the resolved query engine cannot use"); #1838 made the decline loud in `gfql_explain`, and this completes the pair on the inspection surface. `valid` keeps its fingerprint-only meaning (backward compatible); three columns are added: `query_engine` (what the `engine` argument — default `'auto'` — resolves to for THIS graph, the same resolution a query makes), `usable` (fresh AND engine-matched), and `reason` (why not, reusing #1838's mismatch wording, e.g. `resident edge_out_adj index engine=polars, requested engine=pandas -> scan`, plus a stale-fingerprint reason). `show_indexes(engine=...)` previews an explicit engine choice, and `SHOW GFQL INDEXES` respects the `gfql(engine=...)` of the call. Reporting-only: no query routing changes (#1743 AUTO-routing remains on hold).
- **`gfql_clear_caches()` cleared the wrong name and silently did nothing**: the clear targeted `parse_cypher` while the memo lives on the `_parse_cypher_cached` body, so every "cold-process" measurement taken through it was warm. Every process-lifetime GFQL cache now self-registers in `graphistry/compute/gfql/cache_registry.py` at its own definition site -- a bound clear handle for caller-input-keyed memos (including the previously unaccounted polars single-alias lowering `OrderedDict`, found by audit), or a written exemption for maxsize=1 function-of-the-code singletons. A coverage lock fails CI on any unregistered memo (decorator AND dict-style scans), clears are recompute-safe against concurrent reads, and a thread-stress test pins value correctness under concurrent clearing. Convention: DEVELOP.md "GFQL Cache Registry".
- **The compiled-query cache key omitted the engine, which a shared cache would have turned into a wrong answer.** The key relied on `node_dtypes` to capture engine-dependent compilation, but polars and polars-gpu report *identical* node dtypes and compile differently. While the cache was partitioned per `Plottable` this was masked rather than avoided; sharing plans process-wide exposed it immediately as 16 failures in `test_const_fold_engine_parity.py` on the polars-gpu arm. The key now carries the **resolved** engine -- resolved, because `auto` resolves per graph, so keying on the requested engine would let two graphs that resolve differently share a plan.

- **`master` is green again: the type-hygiene ratchet tripped on merge, and the fix is fewer `cast()`s rather than a raised cap**: `bin/ci_type_hygiene_baseline.json` is a per-file SNAPSHOT, so it goes stale whenever a PR *other than the one that owns the baseline* touches a baselined file. #1830 captured its baseline on a branch whose merge-base is `b6181d355` — before #1800, #1799 and #1816 landed — and each of those three added `cast()` calls to a file #1830 had already pinned. All four were green on their own bases; the combination was not, and nothing in any of the four merges signalled it: `explicit-cast` came out 7 over baseline across `gfql_fast_paths.py` (+5), `gfql_unified.py` (+1) and the polars `row_pipeline.py` (+1), failing `python-lint-types` on 3.11/3.13/3.14. The baseline is **unchanged** here; the findings were removed instead. Three of the seven were never `typing.cast` at all — the guard matches any call whose name is `cast`, including the attribute form, so `pl.Expr.cast`, a polars RUNTIME dtype conversion, counts as a typing finding; those three carry the documented `# hygiene-ok: explicit-cast` escape hatch with the reason. The other four were real, and are gone by DECLARATION rather than by call-site assertion, which is the idiom the guard is asking for: `_two_hop_cached_equal_domain_degree_counts` declares `counts: Tuple[DataFrameT, DataFrameT]` once and both arms assign to it, so four casts collapse to one localized `# type: ignore[assignment]` on the polars arm (`DataFrameT` is pinned to pandas at checking time); `_apply_connected_optional_match` declares `seed_ids: SeriesT` / `node_ids: SeriesT` instead of casting, because selecting one column off a frame is a Series on every engine. (The neighbouring `cast(DataFrameT, df_to_engine(...))` pair is deliberately left alone: `df_to_engine` carries no return annotation, so removing those would mean annotating a helper with 115 call sites, and the polars arm of that branch is not reached by any CI lane — rewriting it would have dragged a pre-existing coverage blind spot into the changed-line gate for no typing gain.) All three files now sit AT or BELOW baseline (18/18, 132/133, 41/42). Typing-only: `typing.cast` is the identity function at runtime, so every removal is provably value-preserving, and the one restructured line binds an unchanged `pl.Expr` list to a name so the per-line suppression fits the 127-column limit. **The hazard is latent, not spent** — any future PR adding a finding to a baselined file reds `master` the same way, and the guard cannot see it from inside either PR.
- **`sum()`/`avg()` over a non-numeric column now raise the same typed error on every engine — polars no longer answers `avg(<string>)` with a silent `null`, and pandas no longer answers `sum(<string>)` with the string CONCATENATION**: the aggregate kernels are written four times (pandas/cuDF row pipeline, native polars row pipeline, the OLAP single-hop grouped fast path, and the fused lazy lane #1823 added in front of it) and each had inherited its host library's opinion about non-numeric input, so the SAME query answered differently depending on the engine: `avg(n.name)` raised on pandas but returned `null` on polars, while `sum(n.name)` returned `'abac'` on pandas and leaked a raw `polars.exceptions.InvalidOperationError` through the GFQL surface. "Match the other engine" was not available, because the two engines were wrong in OPPOSITE directions — so the contract is pinned to Cypher instead. openCypher/Neo4j declares `avg(input)` and `sum(input)` over `INTEGER | FLOAT | DURATION` only (neo4j/docs-cypher `functions/aggregating.adoc`) and enforces it: Neo4j 5.26.26 answers `RETURN avg(r.s)` over strings with *"AVG(...) can only handle numerical values, duration, or null."* and `sum(date(...))` with *"Type mismatch: expected Float, Integer or Duration but was Date"*; Kuzu 0.11.3 rejects both at bind time. A non-numeric input is therefore a **`GFQLTypeError` (E302) naming the aggregate and the user's output alias**, on every engine and on both the row pipeline and the fast path. **This is a deliberate contract change on the pandas engine**: `sum(<string column>)` used to return the concatenation, which is a silent wrong answer with no meaning in Cypher, and it was already inconsistent with `avg()`, which raised. Also brought to the same contract, all found by a full aggregate × dtype differential sweep rather than one at a time: `sum` over temporal and categorical columns (polars returned `null`, pandas raised), `sum`/`avg` over an all-null column (now `0` / `null` per Neo4j's *"`sum(null)` returns `0`"*, substituted rather than delegated — the host kernels answer that case `0`/`''`/`NaT`/`TypeError` depending on dtype, and polars raised), and `min`/`max`/`collect`/`count(DISTINCT)` over a **categorical** column, which Cypher accepts as `ANY` but which pandas rejected outright and cuDF answered with a *category label instead of a count*. A 180-cell polars × cuDF × polars-gpu matrix over 6 aggregates × 10 dtype columns (`_MATRIX_AGGS` × `_MATRIX_COLS`, each compared against the pandas oracle on BOTH the value and the error class) now shows **zero divergences**. Error-path only: the guards read a dtype and do not touch value computation on any served shape.
- **A raw `polars.exceptions.*` could reach the caller from the native polars row pipeline**: on the pandas/cuDF surface `execute_call` wraps any kernel exception as `GFQLTypeError(E303)`, but the native polars path runs BEFORE `execute_call` and so skipped that wrapper entirely — `polars.exceptions.InvalidOperationError: `sum` operation not supported for dtype `str`` was reaching users verbatim, third-party class and all. Native row ops now funnel polars errors through the same wrapper with the same code and message shape, preserving the polars text as the exception cause.
- **Three BOUNDED variable-length shapes returned a silently different count on `engine='polars'` (#1787)**: the native polars `rows(binding_ops=...)` builder rebuilds a variable-length segment from the raw matching edge table, and for three bounded shapes that rebuild produces a different edge multiplicity than the pandas oracle — with no error, just a different number. They now raise `NotImplementedError` like every other shape this lowering cannot reproduce, which is a deliberate behaviour change: these were *served* before, so a silent wrong answer becomes a loud, actionable error, and `engine='pandas'` still answers all of them. The three: (1) directed `-[*k..m]->` with `min_hops >= 3`, and `min_hops >= 2` when the segment starts from a filtered seed — `max_reached_hop` in `compute/hop.py` is a dedup-by-node BFS eccentricity rather than a longest-walk length, so the oracle prunes to empty where the rebuild expands a different edge multiset; (2) the DEGENERATE undirected window `-[*1..1]-` / `-[*1]-`, which halved the count — it resolves to `min == max == 1` and so is not "multihop", yet pandas still routes it through the variable-length hop, which is exactly why it slipped past the existing gates (the gate therefore keys on an explicit variable-length window, not on `is_multihop`); (3) undirected `-[*1..k]-` that does not start from the full node set (filtered seed, or a non-first segment), where the doubled-pair expansion over-counts. Every neighbouring shape stays native and is pinned as such — unseeded `min_hops <= 2`, the directed twin of each undirected decline, the directed degenerate window, and the plain `-[]-` edge — so the gate is a scalpel rather than a blanket refusal of variable-length segments. Same root-cause family as the unbounded shapes #1781 declined; the gate should shrink again once the multiplicity is reconstructible. Found by differential fuzzing against the pandas oracle, and pinned by an engine-parametrized suite (pandas / polars / cuDF / polars-gpu) that encodes the intended per-engine behaviour — the polars engines must decline exactly where the pandas-API engines must answer — plus a seeded fuzz that fails if the gate declines too much.
- **A query no longer mutates the `Plottable` it was run on (#1786)**: `WITH` re-entry seeds the follow-up `MATCH` from the carried nodes, and that seed was assigned to the CALLER's graph and never cleared. So the next — entirely unrelated — query on the same object was answered against the stale seed: no error, just the previous query's count. Reproduced on the pre-fix tree: `MATCH (a {grp:1}) WITH a MATCH (a)-[]->(b) RETURN count(*)` followed by a plain `MATCH (a)-[]->(b) RETURN count(*)` on the SAME graph returned 60 instead of 134, 69 instead of 136, 61 instead of 143 across seeds; on polars the poisoned graph then raised `NotImplementedError` for every subsequent query, so a failed query left the user's object broken. Engine-independent (wrong on pandas too), which is why an engine A/B never surfaced it, and a direct violation of the library's pure-functional contract — users reasonably reuse one `Plottable` for many queries. Every `_gfql_*` field assigned during execution was audited: the reported `gfql_unified` seed write (where `_seeded_dispatch_graph` hands back the caller's `base_graph` itself when there are no seed rows), the per-CALL `shortest_path_backend` argument that persisted on the caller's graph and silently became the default for its next query, and the two chain boundary handlers. All now carry the state on an INTERNAL copy and clear it on the way out — the second half matters independently, because the RESULT of a `WITH` query used to carry the seed, so a follow-up query on that result (a different graph entirely) got the same wrong answer one hop removed. **This entry was missing when the fix landed** and is added here rather than left out; it is the most user-visible of the changes in this release.
- **`layout_graphviz` / `render_graphviz` raised a bare `KeyError: None` on a bound-but-unlabelled frame**: `g_to_pgv` asserted that `_nodes`/`_edges` are set but not that the BINDINGS are, and `g.nodes(df)` with no `node=` (or `g.edges(df)` with no source/destination) leaves them `None`. Those graphs reached `row[None]` and died inside the row loop with an error naming nothing the caller could act on. The bindings are now resolved once, up front, into non-Optional locals with an actionable `ValueError`, and the validation runs BEFORE the optional `pygraphviz` import so a caller error is not masked by a missing-backend error. **This entry was also missing when the fix landed.**
- **`rows(table='edges')` silently returned the wrong table after a NAMED traversal**: the named-middle rewrite — which turns `[...named ops..., rows()]` into `rows(binding_ops=...)` so a Cypher multi-alias `RETURN` lowers to a bindings table — skipped itself when the call already carried `binding_ops`, `source` or `alias_endpoints`, but not when it carried a non-default `table`. So naming any op in the middle changed which table came back: an odd-length middle silently produced the BINDINGS table instead of the requested edges (no error, `table=` simply ignored), and an even-length middle — a path ending on an edge, e.g. `(person)-[r:KNOWS]-` — produced a non-alternating op list and raised "require ... a single connected alternating node/edge path". An unnamed middle was unaffected, which is what made it look shape-specific rather than naming-specific. Both chain surfaces are fixed (the generic chain and the native polars chain carry the rewrite independently, so fixing one left the other wrong). Note the guard keys on a NON-DEFAULT table: `rows()` declares `table='nodes'` and always emits it, so an explicit `rows(table='nodes')` is indistinguishable from a bare `rows()` and still rewrites — pinned as a known limitation rather than left to be rediscovered.
- **Indexed bindings bypass returned the WHOLE edge table for `rows(table='edges')`**: the bypass exists to SKIP the canonical traversal, so whatever it hands the suffix is the pre-traversal graph. That is sound for a bindings table — the indexed path bag already is the answer — but the gate declined only for `source` / `alias_endpoints` / `alias_prefilters`, not for a non-default `table`, so a `rows(table='edges')` after a named middle read the full edge frame instead of the traversal-narrowed one (measured on a 12-edge fixture: 12 rows instead of 3, on pandas, cuDF and native polars, and the wrong values survive a following `select`). Both gates now decline a non-default `table` (`chain._plan_indexed_middle` and the native polars `_try_indexed_middle_polars`), matching the named-middle rewrite's guard. This became reachable only once that rewrite stopped firing for a non-default `table` — before it, the rewrite converted the call on BOTH the indexed and the scan path, so the two agreed on the wrong table. Same class as the earlier "indexed bypass could return every node for `rows()` over an unnamed pattern".
- **The named-middle rewrite discarded the caller's other `rows()` params**: both rewrites built a FRESH `rows(binding_ops=...)` instead of adding `binding_ops` to the call the caller wrote, so every param the rewrite has no opinion about was thrown away. For `attach_prop_aliases` — the projection pushdown — that is observable: spelling a pattern as a NAMED middle rather than as explicit `binding_ops` silently attached every alias's properties instead of the requested ones, i.e. the same query returned a wider schema depending only on how it was written. `alias_prefilters` was dropped the same way. Both are now carried through, on both chain surfaces. Known remaining gap, pinned by a strict-xfail test rather than left to be rediscovered: the native polars bindings builder never receives `alias_prefilters` at all, so hand-written GFQL passing that hint without an equivalent post-filter still gets engine-dependent row counts (Cypher-generated plans always keep the post-filter, so they agree across engines and only lose the pushdown).
- **Native polars variable-length bindings dropped zero-hop rows (`-[*0..k]->`)**: the polars `rows(binding_ops=...)` builder rebuilt the bindings table from the CHAIN OUTPUT, while the pandas oracle rebuilds from the pre-chain base graph. The traversal prunes to what IT considers matched, which is not the same set the bindings builder matches — a zero-hop variable-length segment binds a seed that has no matching outgoing edge, and the traversal drops that node entirely. So `MATCH (a)-[*0..2]->(b)` could silently return fewer rows than pandas (no error, just missing rows). The polars builder now sources its node/edge tables from the same pre-chain base graph pandas uses (which is also what the indexed builder was already handed). Found by differential fuzzing while adding unbounded support (#1709); pinned by a zero-hop regression test and by `-[*0..2]->` parity cases.

- **Indexed bypass could return every node for `rows()` over an unnamed pattern**: the boundary accepted a `rows()` call carrying no binding ops over a middle with no aliases. That call reads the traversal-narrowed node table, but the bypass hands it the full graph, so the query would have returned all nodes. The gate now requires that the rows call actually consumes the whole middle as binding ops — either it already carries them, or the named-middle rewrite installs exactly them.
- **Seeded property-RETURN dtype divergence on cuDF**: the lean projection applied the pandas rows-pivot artifact (int → float64, bool → object) on every engine, but cuDF's canonical pivot preserves the source dtypes — so the fast path returned `float64`/`object` where cuDF's own canonical path returns `int64`/`bool`. The cast rule is now engine-aware; the dtype-class decline guard is unchanged.

### Infrastructure
- **The polars CI lane runs in parallel, so the coverage cell stops racing its timeout**: `test-polars (3.12)` is the only cell that runs the coverage-instrumented pass *and* the per-file coverage audit, and it had already been cancelled twice at its 10-minute budget (615s, 611s) with zero test failures — pure budget exhaustion, with the same commit passing or failing depending on the runner it drew. `bin/test-polars.sh` now runs its main phase under `pytest-xdist` (`-n auto --maxprocesses 4 --dist load`); `pytest-xdist` was already in the `[test]` extra and `test-gfql-core` already runs `-n auto` under `--cov`, so no dependency changes. `auto` resolves to the runner's core count (4 on a GitHub-hosted `ubuntu-latest`) and scales *down* on a 2-vCPU runner where a fixed `-n 4` could be slower than serial; `--maxprocesses` keeps a many-core dev box from fanning out one polars process per core. Verified rather than assumed, on py3.12 / polars 1.43.1 / pandas 3.0.5 with `POLARS_COV=1`: the pass/skip **node-id sets** (not just counts) are identical serial vs parallel across 4-worker, 2-worker and `--dist loadfile` runs (2417 node ids, 2404 passed / 13 skipped every time); the merged coverage data is a strict superset of the serial data (28,480 vs 28,478 covered lines, zero lines lost, zero files dropped); the second `--cov-append` invocation still appends into the xdist-produced data file (+1,791 lines, nothing lost); and `bin/coverage_audit.py --profile gfql-polars` emits a byte-identical report (modulo its timestamp) from the parallel data, so the downstream `changed-line-coverage` check sees no change. Measured **on CI**, by this change's own run: the `test-polars (3.12)` cell goes **501s → 322s**, its script step **484s → 297s (1.63×)**, and the five non-coverage cells go 222–318s → 115–172s. (A local 4-CPU-pinned A/B with coverage on showed 326s → 109s, 2.98×; CI realizes less, because coverage tracing is per-worker CPU cost that does not parallelize away and the ~8s serial second phase plus 4× interpreter startup are fixed. The CI number is the one to quote.) `--dist load` rather than `loadfile` because one module (`test_engine_polars_chain.py`) is 69% of the lane's test time, capping file-level distribution at ~1.4×; `POLARS_XDIST=0` restores the serial path and `POLARS_XDIST_DIST` selects another distribution mode should a future order-dependent test need one.
- **The Polars coverage cell has deterministic runner-budget margin**: a later `ubuntu-latest` runner exposed only 2 CPUs, so xdist correctly created 2 workers and the main coverage pass took 566.14 s; the 13.89 s append pass and successful coverage audit then reached the 10-minute whole-job limit while the report was being printed. The job budget is now 15 minutes. This changes no test selection, parallelism, coverage floor, or runtime code; it prevents a fully passing audit from being reported as cancelled on the smaller runner shape.

### Documentation
- **Removed documentation that asserted behavior the code does not have.** A sweep re-measured every claim before rewriting it. (1) *"`auto` never selects Polars or Polars-GPU"* was false in five shipped places (`Engine.py`, `gfql/engines.rst` x3, `gfql/overview.rst`, plus a `gfql_unified.py` docstring): `resolve_engine(AUTO, <polars frames>)` returns `Engine.POLARS`, and `gfql` under AUTO additionally routes an all-cuDF graph to `polars-gpu` by re-entering with an explicit engine. The narrow fact — `resolve_engine` itself never returns `POLARS_GPU` for AUTO — is true and is now stated as such, separately from the routing that does reach GPU. The docs now describe the real rule: AUTO follows the input frames and falls back to pandas/cuDF only for shapes the native engine declines, while an explicit engine turns those declines into errors. The stale `gfql_index_all` caveat went with it — an AUTO build now keeps Polars frames native. (2) `spec/cypher_mapping.md` claimed the aggregate contract was pinned *"identically on pandas, polars, cuDF and polars-gpu"*; the suite is parametrized over all four but the polars-gpu arm skips for want of `cudf_polars`, so that arm is now described as specified-but-not-yet-verified. (3) Fifteen doc-vs-signature contradictions were corrected against the actual signatures, including `collapse` `unwrap` (documented True, actually False), three defaults in one `embed()` docstring (`use_feat`, `lr`, `evaluate`), `featurize` `min_samples` (5 -> 1, which means nothing is ever DBSCAN noise) and `strategy` (quantile -> uniform), `search` `top_n` (100 -> 10), ten `for_current` params documented "Default on" against a `False` signature, `hypergraph` `engine` (pandas -> auto), a `by=` kwarg on `fa2_layout` that does not exist (the real one is `circle_layout_params={'sort_by': ...}`), the polars `filter_expr_by_dict_polars` "schema only" claim (frame *height* gates its typed-error block), a `hop_eager` labeling comment contradicted by the code 60 lines below it, `partitioned_layout` `partition_key` (defaults to the literal `'partition'`, not the layout alg) and its CPU default (`fa2_layout` under the default `bulk_mode=True`, not igraph `fr`), and a `token_refresh_ms` parameter `register()` does not accept.
- **`circle_layout`'s `sort_by` / `ascending` / `na_position` / `ignore_index` are documented as having no effect, because they do not.** The sort they perform is discarded by an unconditional re-sort by node id before any angle is assigned, so ring order is always by node id. Rather than silently change everyone's layout coordinates in a documentation pass, the parameters are now described plainly as inert (including in `gfql/builtin_calls.rst`, which exposes them through the Call API) and a characterization test locks that, so a future change making `sort_by` real must update the docs in the same commit. The two residual effects are documented too: `sort_by=None` still attaches degree columns, and an unknown column still raises.
- **`gfql/performance.rst` publishes the receipted q1–q9 board, and the prose around it matches the receipts.** The July matched lane (`results/graphbench-matched-q1q9-20260726` in graphistry/pyg-bench) carries no receipts and is withdrawn as nonreproducible; nothing cites it any more — including the restored q9 66.6 ms / 84.1 ms cell, which came from that lane. In its place, the receipted 2026-08-02 20k lane (`results/graphbench-board-20k-20260802`: 4 position-balanced slots × 51 timed runs after 5 warmups, per-second host-load and spike receipts, runner-script checksums, row-set-validated cells) is published as a full nine-row board: **5 wins, 2 ties, 2 losses** for GFQL-Polars against embedded Kuzu, with the two weak verdicts (q4 and q5, overlapping slot ranges) flagged in both the page and the published data, and the two losses printed with the same weight as the wins. The receipted 100k lane (`results/graphbench-board-100k-v2-20260802`, same protocol and receipts, 263 receipted spike seconds) is published the same way: **6 wins, 2 ties, 1 loss** — q8 loses at both scales (the comparator's verdicts: LOSE 2.94x at 20k, LOSE 2.44x at 100k) and q4 flips from a weak 20k loss to a clean 100k win. Numbers appear only as `:bench:` references resolved from `docs/source/_data/gfql_benchmarks.json`, with a single provenance block for the run. `engines.rst`'s "both sizes measured" and "gap grows with size" claims now cite the two receipted boards, and the vendor rows stay qualitative with links to the board.
- **Benchmark numbers that could not be traced to a surviving measurement have been REMOVED rather than restated.** A provenance audit of every published performance figure found most of them can be neither confirmed nor refuted: the reproducers wrote their results to `/tmp` (or only printed them), recorded no commit, host or timestamp, and their raw artifacts were never committed and no longer exist. Withdrawn on those grounds: the four-engine Orkut/LiveJournal bulk table and its CPU-crossover ratios (`gfql/performance.rst`, `gfql/engines.rst`), the 0.58.0 tag-sweep tables (`gfql/performance.rst`, `gfql/indexing.rst`), the seeded-index synthetic and vs-Kuzu/Neo4j tables and the prepared-Kuzu figures (`gfql/index_adjacency.rst`), the LDBC-vs-Neo4j table (every row that maps onto a query id the current lane emits differs materially from the current board on both sides, and `recent-replies` maps onto no current query id at all), the LadybugDB head-to-head (whose competitor column came from a hardcoded `LADYBUG = {...}` literal in `benchmarks/gfql/bench_ladybug_cypher.py` with no URL, version or citation — a literal, not a measurement), the filter→PageRank-vs-Neo4j results and their two committed SVG charts (the chart generator reads `plans/gfql-gpu-pagerank-benchmark/results/`, a path that has never existed in any commit, so the charts cannot be regenerated by anyone), and every downstream echo of those figures (`~38x`, `9-28x vs Kuzu/Neo4j`, `43X+`, `10-50x`, `100X+`, `10X+`). `gfql/benchmark_graphframes.rst` is **kept intact** — its raw results are committed at `docs/source/gfql/_static/graphframes/results.json` and every headline cell round-trips against it. Removing an unverifiable number is the correct outcome, not a regression — but it is a large removal, so it is called out here rather than buried.
- **Restored the charts and the narrative on `gfql/benchmark_filter_pagerank.rst`, and stopped the provenance blocks interrupting it.** `b467bfc36` did the right thing about the numbers and the wrong thing about the page: to stop republishing refuted figures it deleted `twitter_lifecycle.svg` and `gplus_lifecycle.svg`, the two per-graph narrative sections that embedded them and the "Why this matters" section, and dropped `.. bench-provenance::` / `.. bench-disclosures::` into the middle of the page, leaving a benchmark page with no benchmark visual and a compliance notice above the fold. The charts are back, **regenerated from the current published cells rather than restored** — the deleted SVGs asserted Twitter 13.83 s / 2.55 s / 0.30 s and GPlus 75.78 s / 3.33 s as glyph paths, none of which the artifact publishes any more. `docs/source/_ext/gfql_bench_charts.py` renders them from `docs/source/_data/gfql_benchmarks.json` through the same `format_cell` the `:bench:` role uses, so the table, the prose and the bars cannot disagree; it is stdlib-only and byte-reproducible, and `docs/test_bench_numbers.py` re-renders the SVGs on every test run and fails on drift, which is the check the old glyph-path charts could not have. The per-graph sections, "Why this matters", and the environment section are back; provenance and disclosures now sit at the bottom under "Benchmark environment and provenance", still mandatory, no longer above the fold.
- **The GPlus/Neo4j cell says what happened instead of nothing.** The table's "Neo4j + GDS" and "GPU vs Neo4j" cells for GPlus were blank, which reads as missing data. The 2026-07-28 artifact records why there is no figure: Neo4j imported the graph, then lost its Bolt connection mid-transaction while clearing marker properties across 30,494,866 relationships, on the **first warmup iteration** (`gplus-neo4j-failure.json`, `outcome: did_not_complete`). No timed run was reached, so the pre-withdrawal page's ">187 s (lower bound)" and ">56x" are not recoverable either — they came from the same unreproducible May run as the rest of the withdrawn figures, and this run has no elapsed time to bound. The cells now read *did not complete* and *no ratio exists*, the chart draws that row as an empty dashed track rather than a bar, and the prose and the chart caption both state the failure. Nothing is inferred about how long Neo4j would have taken.
- **The filter -> PageRank -> filter benchmark is measured again, and the docs print it from data.** `gfql/benchmark_filter_pagerank.rst` published Twitter and GPlus figures whose charts were generated from a results directory that has never existed in any commit, so nobody could re-derive them. The benchmark now lives in `graphistry/pyg-bench`, which re-ran it on dgx-spark under the shared perf lock against a named PyGraphistry commit and committed both the raw artifacts and the published document. This page renders that document instead of restating it: Twitter GFQL GPU 0.24 s and CPU 1.58 s against Neo4j + GDS 11.72 s (49.5x and 7.4x), GPlus GFQL GPU 2.42 s and CPU 32.10 s (13.3x). Every arm reproduces the earlier run's final subgraphs exactly.
- **Benchmark numbers are now referenced, not retyped.** `docs/source/_data/gfql_benchmarks.json` is a vendored copy of pyg-bench's published artifact and `gfql_benchmarks.contract.json` a vendored copy of the contract it satisfies. The new `gfql_bench` Sphinx extension resolves `:bench:` and `:bench-diag:` against it and re-verifies the contract independently before rendering anything, so the docs build fails on a key that is not published, a measurement older than the policy allows, a diagnostic-only figure printed as a result, or a page that drops a number's provenance or disclosures. `docs/test_bench_numbers.py` runs the same checks in the ordinary test lane, so a number going stale fails CI rather than a nightly.
- **GFQL pay-as-you-go resident indexing user guide**: New :doc:`Pay-As-You-Go Resident Indexing <gfql/indexing>` page — the lifecycle guide to resident indexes (`gfql_index_all()` / `gfql_index_edges()` / `create_index()` / `show_indexes()` / `drop_index()`): what the node-id + CSR in/out adjacency sidecars are, what engages them on 0.58.0 (seeded typed-hop fast paths incl. property RETURNs and property-seeded lookups per #1768/#1770, direct `g.hop()`; the general polars chain traversal honestly noted as not yet covered), the staleness/validity contract (identity + fingerprint; rebind invalidates; declines are safe — identical results either way), engine notes (polars needs `gfql_index_all(engine='polars')` until #1767), 0.58.0-tag measured numbers, and a runnable end-to-end example. Wired into the GFQL toctree + recommended paths alongside :doc:`Seeded Traversal Indexes <gfql/index_adjacency>`.
- **GFQL performance docs: 0.58.0 release-tag-verified numbers, siloed in one page**: `gfql/performance.rst` is now the canonical benchmark-numbers page (alongside `gfql/index_adjacency.rst` for the index benchmarks) — a benchmark rerun updates it alone. It carries the 0.58.0 tag sweep (DGX Spark GB10, warm medians N=30; four-engine numbers cross-engine parity-verified, competitor pairs validated against expected result rows): seeded typed-hop fast path across all four engines (e.g. pandas 29.9→2.46ms, 12.1×), native chain form, resident-index covered-shape lookups (with the `gfql_index_all(engine='polars')` caveat / PR #1767), flat seeded-hop scaling on pandas (0.159–0.164ms from 0.25M to 32M edges), the one-keyword `engine='polars'` LDBC SNB SF1 seed-lookup win (1,299.6→106.1ms, 12.3×), LDBC SNB interactive SF1 vs Neo4j 5.26 same-box pairs (GFQL 4 of 5; Neo4j wins recent-replies — reported as-is), OLAP multi-join vs embedded Kuzu (q9 1.26×) with the honest inverse (Kuzu wins single-table aggregates 2–4×, seeded property-projection lookups 2.4–64×), plus the prior Orkut/LiveJournal bulk sweep (moved from `engines.rst`, dated once) and its methodology. All other pages — `engines.rst`, `quick.rst`, `about.rst`, `overview.rst`, `index.rst` — now carry stable qualitative claims (e.g. "often an order of magnitude faster on query-heavy workloads") that link into `performance.rst` instead of inline figures, replacing the stale "up to ~38×" headlines and avoiding scattered per-claim version labels.
- **Withdrew the OLAP q8 magnitude claim from `gfql/performance.rst`** (no replacement figure published): the page read "**q8 runs in 5.0 ms vs 1,004 ms for embedded Kuzu (200×)**". Reconciled rather than merely re-measured — our own side held up (5.0 ms published vs 5.06 ms re-measured), but the 1,004 ms was not canonical Kuzu: the old harness replaced q8/q9 path enumeration with an `OPTIONAL MATCH` degree-product rewrite and fed Kuzu pre-lowercased columns built *outside* the timing loop, while GFQL paid `toLower()` in-query. Re-running that same handicapped configuration reproduces **964.60 ms on the same box**, i.e. a 98.9× handicap applied to the competitor; canonical Kuzu 0.11.3 on a position-balanced, row-validated run at 100k persons / 2.4M FOLLOWS is **9.76 ms vs 5.06 ms = 1.93×**. The directional claim (`engine='polars'` wins q8) survives and is kept; the magnitude is withdrawn.
- **Replaced the OLAP q9 figure in `gfql/performance.rst` with a re-measured value**: the page read "q9 is **14.2×**"; it now reads **66.6 ms vs 84.1 ms for embedded Kuzu 0.11.3 (1.26×)** at 100k persons / 2.4M FOLLOWS with `engine='polars'`. Reconciled, not merely contradicted, and the same way q8 was: the published 14.2× was **65.03 ms / 920.69 ms**, and the raw artifact behind it records a Kuzu query text that is *not the query GFQL ran* — Kuzu got the old harness's `OPTIONAL MATCH` degree-product rewrite while GFQL ran the canonical two-hop path enumeration. Re-run on dgx-spark under the perf lock (30 timed runs after 5 warmups, position-balanced K G G K, both arms in one session, values identical at 45,562,239 on every slot): our own side reproduces (**64.2–66.3 ms** vs 65.03 published), the rewrite reproduces (**859.5–878.5 ms** vs 920.69 published), and canonical Kuzu answers the *same* query in **83.1–83.9 ms** — a **10.3–10.5× handicap** applied to the competitor. The honest same-query ratio is **1.27–1.29×** this session, consistent with the 1.26× published by the provenance-carrying matched lane (`pyg-bench published/docs-numbers.json`, key `graphbench.100k.q9.polars_vs_kuzu`), which is the figure the page now quotes.
- **LadybugDB was actually run, and the hardcoded competitor literal is now a measurement**: `benchmarks/gfql/bench_ladybug_cypher.py` carried `LADYBUG = {"full_scan": 3789, "range": 7.5, "point": 0.3, "count": 3.3, "scan_rel_props": 15722, "scan_rel_rowid": 14562}` — a bare dict with no URL, version, hardware or citation, and the only competitor input to the published `~65×` / `~3.5–3.7×` ratios. LadybugDB **0.18.1** was installed and run on dgx-spark under the perf lock, in one session, against GFQL `engine='polars'` (master `1537e467`, RAPIDS image, polars 1.35.2) on **one** generated 5M-node / 20M-edge graph read by both arms (`nodes.parquet` sha256 `22c8b239…`, `edges.parquet` `80ededc5…`), 2 warmups + 5 timed runs, slots interleaved L G G L, host load 1.53 → 2.54. Every op's result values are **digest-identical** across the two engines on all four slots. Ladybug is timed at its fastest result-producing scope of four measured (Arrow / polars / pandas / row iterator), because picking a slower scope for a competitor is the defect being corrected. Measured: full node scan **59.0 ms vs 364.3 ms = 6.2×** (published `~65×`) and the 1,001-row range scan **5.1 ms vs 7.6 ms = 1.5×**. **The `~3.5–3.7×` relationship-scan claim is withdrawn — measured fairly on one box those ops are not GFQL wins** (`scan_rel_props` 3256.9 vs 1925.6 ms; `scan_rel_rowid` 3157.5 vs 1449.1 ms), so the page no longer claims them. The old literal is **reconciled**: it is a Python-row-iterator ("drain") measurement on hardware ~1.5× slower — literal / drain-here is 1.52 / 1.56 / 1.52 on the three scans and 0.98–1.06 on the three ops where scope is irrelevant — and our own side was right again (`~65×` implies a 58.3 ms GFQL scan; measured 58.95 ms). Also removed the `1.8B-edge graph in <8 GB RAM` capacity line attributed to LadybugDB in `engines.rst`: it is not on ladybugdb.com, blog.ladybugdb.com, docs.ladybugdb.com or their GitHub README — LadybugDB documents only the qualitative *"on-disk databases allow you to process larger-than-memory workloads"*, which is what the page now says — and the `1.8B` traces to our own commit `e676d7cbe` ("GFQL is in-memory; single-node ceiling at ~1.8B"), i.e. a statement about GFQL and Friendster that was transposed onto the competitor. Runner, raw JSON and provenance: pyg-bench `benchmarks/ladybug_scan/` and `results/ladybug-scan-20260728/`.

## [0.58.0 - 2026-07-22]

### Performance
- **GFQL seeded fast paths use resident indexes for PROPERTY-seeded lookups (#1658 x #1755)**: the resident-index acceleration previously required the seed filter to hit the node BINDING column, so the common LDBC/user pattern — graph bound on a synthetic key while `MATCH (m {id: $x})` filters the `id` property — never engaged it and paid O(N)/O(E) scans. The gates are now decoupled: the seed row falls back to the property scan when needed, but the CSR adjacency frontier gather and node-id candidate gathers engage whenever valid indexes are resident (binding-column values are the index key domain regardless of how the seed rows were found). Same decline contract otherwise (stale/absent index, non-numeric ids). Pinned: `test_property_seeded_engages_adjacency_index` (rebound-key graph, engagement + parity, pandas+polars).
- **GFQL seeded fast path covers single-alias property RETURNs (LDBC IS5 shape) (#1755)**: `MATCH (m {id})-[:T]->(p) RETURN p.a AS x, p.b` — which lowers to `rows(source=p)+select(items)` rather than a whole-row projection — now takes the seeded typed-hop fast path: the deduped destination rows are renamed/selected directly (value-identical to the rows-pivot + select pipeline; row order may differ). Dtype parity with the full pandas path is exact: non-id properties ride the rows-pivot there, which upcasts int/float to float64 and bool to object, so the lean tail applies the same casts (the id property keeps its dtype); dtype classes not verified against the pivot (datetimes, pandas extension dtypes, categoricals) decline. `res._edges` is the same empty edges frame the full path yields (never None). Conservative declines keep full-path semantics for everything else: cross-alias refs (`RETURN m.x, p.y`), mixed whole-row+property, DISTINCT/ORDER BY/LIMIT (extra lowered ops), expr items, properties absent from the node frame (the full path's null/error semantics must apply), and requested-vs-actual engine mismatches (the full path converts to the requested engine). Differential fast-vs-full sweep across all of the above on pandas + polars: exact parity incl. dtypes and edges, engagement pinned both ways. Measured on LDBC SNB SF1 (dgx, harness row-validated): `message-creator` (IS5) 116.3→38.3 ms on polars (the residue is the seed scan, targeted separately by resident-index coverage).
- **GFQL seeded typed-hop fast paths use resident indexes (#1658 x #1755)**: with `gfql_index_all()` resident, the seeded fast-path helpers (`_seeded_typed_hop_pandas_cudf`, `_seeded_typed_return_dst_pandas_cudf`, `_seeded_typed_return_dst_polars`) replace their three full-frame scans — O(N) seed-row lookup, O(E) frontier `isin`, O(N) endpoint gather — with positional index lookups (node-id searchsorted + CSR adjacency gather), so a seeded Cypher lookup stops paying graph-size costs entirely. Decline-gated to fall back to the identical scan body: absent/stale index (fingerprint+identity via `get_valid`), non-numeric id families (object/str ids keep the scan path's null semantics), seed not id-filtered. Results identical either way (row order may differ; node-id index implies unique ids). dgx 50k/200k covered-shape: pandas 1.71→0.86ms, polars 2.02→0.69ms (vs Kuzu's same-box 1.06ms); SF1-scale 3.2M/17M polars 47.2→2.25ms — polars numbers measured with a polars-engine index resident, which today requires `gfql_index_all(engine='polars')` on polars frames (until #1767 lands, AUTO index builds swap polars frames to pandas; pandas/cuDF flows are unaffected and independent). Pinned in `TestResidentIndexSeededFastPath` (parity+engagement pandas/polars, string-id decline, stale-index decline, uint64/int64 promote decline, reverse-direction serving).
- **GFQL seeded typed-hop fast path (#1755)**: a seeded typed 1-hop — native chain `[n({id}), e_forward(), n({type})]` or Cypher `MATCH (m {id})-[:T]->(p) RETURN p` — previously paid the full two-pass chain machinery (~20-40ms: whole-frame combines, full-column type filters, rows-pivot projection). A new seed-first fast path recognizes exactly this shape and reduces the graph to the seed's 1-hop neighborhood before any of that work: native chain 32.6→0.93ms (35×), Cypher RETURN 39.2→1.9ms (20×) on pandas, with cuDF covered via the shared DataFrame API (30.8→4.7ms). Value-identical to the full path by construction (same rows/columns/dtypes; row order and index may differ) — the helpers return `None` and fall through for anything outside the exact shape or carrying full-path side-channels (multi-hop, variable-length, undirected, predicate filters, reverse patterns, missing bindings, list-`labels` columns, policy hooks, same-path WHERE, OPTIONAL MATCH null rows, and WITH..MATCH carried seeds all decline). Null ids/endpoints never link (membership sets are null-dropped, matching the full pipeline's joins). Verified with an independent oracle (results checked against the creator set hand-computed from the raw frames, not merely fast-vs-slow agreement) plus a differential fast-vs-full sweep across shapes × engines in `test_seeded_typed_hop_fastpath.py`.
- **GFQL seeded typed-hop fast path on polars/polars-gpu (#1755)**: extends the seeded typed-hop Cypher fast path to the polars engines via native polars filters (`_seeded_typed_return_dst_polars`), so a seeded typed 1-hop RETURN also lands in single-digit ms on polars (13.7→3.4ms, 4×) and polars-gpu (24.6→2.5ms, 10×). Dispatch is on the ACTUAL frame type (`is_polars_df`), not the requested engine, because WITH..MATCH reentry can request polars while handing pandas-materialized frames. Same decline contract as the pandas path (undirected/multi-hop/varlen/predicates fall through; value-identical for the covered shape), verified by the per-engine differential sweep and oracle tests in `test_seeded_typed_hop_fastpath.py`.
- **GFQL two-star grouped-count OLAP queries collect once on polars (#1755)**: profiling showed the residual two-star path (graph-benchmark q5-q7 shapes) spent ~72% of its runtime on the fixed per-op cost of ~27 eager polars operations. When every residual translates natively (see the entry below), the whole plan — base filter_dicts, residual filters, typed-edge filters, semi-joins, group-prop lookup — now composes as ONE `pl.LazyFrame` plan collected once at the join (`filter_by_dict_polars` gains a `filter_expr_by_dict_polars` twin: same column/dtype resolution and typed-error/NIE contract, expression only). Value-identical to the eager lane it replaces (same filters/joins/aggregation), INCLUDING the empty-match boundary: the eager all-left-counts==1 shortcut's single `n=0` row (the openCypher count over no rows) is reproduced — the left-counts frame rides the same single collect. Edges are engine-converted before going lazy, so pandas frames under `engine='polars'` (the WITH..MATCH reentry shape) take the lane instead of crashing; LazyFrame inputs and untranslatable residuals decline to the eager path. Measured on dgx vs warm Kuzu, same session: q5 7.7→3.8ms (flips to a GFQL win vs 5.2), q6 9.8→6.1 (flips vs 7.3), q7 8.7→5.7 (flips vs 6.9) — moving the graph-benchmark scoreboard from 4W/2T/3L to 7W/1T/1L. Differential tests spy the extracted `_connected_join_two_star_fused_polars` helper and ASSERT lane engagement (a `count(*)` query declines the whole two-star path — pinned as a decline shape): fused vs forced-eager exact-row parity (ORDER BY pinned), the ungrouped empty-match n=0 row, pandas-frames-under-polars-engine parity, empty-result shape, pandas oracle.
- **GFQL connected-join simple residuals filter natively on polars (#1729/#1755)**: on the polars engines, a connected-join node residual of the #1729 scalar shapes — case-insensitive equality ``(tolower(a.col) = tolower('lit'))`` and scalar comparisons ``(a.col <op> literal)`` for ``= >= <= > <`` — previously dispatched a full sub-``chain()`` per alias (the polars row pipeline has no native ``where_rows``), costing several ms per residual on OLAP group-aggregate queries. `_residual_polars_expr` now translates these shapes to native ``pl.Expr`` filters applied directly to the alias frame (graph-benchmark q5 10.2→6.6ms, q6 10.7→8.9ms on dgx). Null semantics match the ``where_rows`` evaluator (null comparisons drop the row); any unrecognized shape, alias mismatch, or absent column falls back to the existing chain path — and if *any* expr in a residual group fails to translate, the whole group falls back (never a partial mix). Byte-parity verified across an 8-case adversarial differential (nulls, unicode/casefold, numeric ranges, mixed residuals) plus the full suite.
- **GFQL seeded-chain lean combine (#1755)**: The two-pass chain executor (`_chain_impl` backward pass + `combine_steps`) reconciled wavefront boundaries with full-node-frame `safe_merge`/`pandas.merge` calls even when the seeded result was a single row, so a seeded 1-hop paid a whole-frame join. When the small side is at least `4x` smaller than the full frame (and is unique on the id with no extra columns), the byte-identical result is now obtained by an `isin` membership filter instead of the join machinery. Gated narrowly on cardinality/uniqueness/column-set and pandas-only (cuDF's GPU hash-join is already sub-ms; polars takes its own engine path); `GFQL_LEAN_COMBINE=0` restores the legacy merges. Parity is byte-identical (lean-on vs lean-off) across seeded node lookup, seeded 1-hop expand, and the native typed chain, including a null-key equivalence guard.

### Documentation
- **GFQL engine-selection docs (pandas / polars / cuDF / polars-gpu)**: New :doc:`Choosing a GFQL Engine <gfql/engines>` page — a numbers-first, persona-tested guide to the four interchangeable engines. Adds the one-keyword `engine='polars'` speedup (up to ~38× over pandas on real graphs, no GPU), a motivating warm-median comparison table on real public graphs (LiveJournal 35M / Orkut 117M), a decision matrix (workload shape × size × hardware → engine, with the measured ~10K-edge CPU crossover, GPU-work-bound rule, polars-gpu memory-pressure caveat, and GPU-or-error contract), a cuDF-vs-polars-gpu disambiguation (eager-op vs fused-lazy; cuDF is not deprecated), an honest "when *not* to use Polars" section, the differential-parity guarantee, and a methodology + reproducer-script disclosure. Rewrote the top of `gfql/performance.rst` to lead with the engine comparison (de-marketed the prose), wired the new page into the GFQL toctree + recommended paths, and added Polars/polars-gpu to the engine examples in `gfql/quick.rst` and `gfql/about.rst` (previously only pandas/cuDF were documented). Driven by 4-persona doc user-testing (pandas DS, RAPIDS user, perf engineer, skeptical evaluator).

### Fixed
- **GFQL polars engine natively runs `UNWIND` of a carried `collect()` list column**: `... WITH collect(x) AS xs UNWIND xs AS y RETURN ...` (exploding a list-valued column produced by `collect()`, the row-pipeline analogue of the IC6 unwind shape) previously declined on polars — `unwind_polars` only accepted a scalar literal list. Now explodes a `List`-dtype column reference (`with_columns` copy → `filter(list.len() > 0)` → `explode`), matching the pandas oracle exactly: empty-list/null cells → 0 rows, nulls *within* a list survive, source column retained; the pre-filter also makes it independent of the polars-2.0 `empty_as_null` default. Non-list columns, name collisions, unknown identifiers, and nested-list literals still decline (honest NIE, no pandas bridge). Differential fuzz vs pandas over ~3500 collect→UNWIND→{RETURN, grouped, filtered, ORDER BY, aggregate, nested-unwind} queries: 0 disagreements. (The `MATCH ... WITH collect(..) UNWIND .. MATCH` form — IC6 with a trailing re-traversal — is compile-rewritten into WITH→MATCH reentry, a separate path.) Tests in `test_engine_polars_row_pipeline.py`.
- **GFQL polars engine natively runs the LDBC IC11/IC6 undirected variable-length bindings table (`-[*1..k]-`), unblocking the cross-alias `WHERE NOT(person=friend)` clause**: a bounded UNDIRECTED variable-length MATCH that materializes a bindings row table (`rows(binding_ops=...)`, emitted whenever a downstream clause — e.g. a cross-alias same-path `WHERE NOT a = b` / `a <> b` — references two node aliases on the path) previously declined on polars (`binding_rows_polars` hard-NIE'd every undirected multihop), while pandas handled it. This was the single residual blocking the official LDBC IC11/IC6 queries on polars (the cross-alias WHERE lowering itself was already native — directed var-length + `WHERE NOT a = b` already matched pandas). `binding_rows_polars` now supports undirected var-length with **`min_hops == 1`** via a doubled-pair join with immediate-backtrack avoidance, an exact port of the pandas oracle `_gfql_multihop_binding_rows` (`avoid_immediate_backtrack=True`): a `__prev__` marker (seeded null, dtype-matched to the id column) drops immediate backtracks each hop (Kleene mask: null prev kept), and the step-pair set reproduces pandas' edge multiplicity exactly — each non-loop edge contributes each directed orientation TWICE (so a length-1 pair appears x2, length-2 x4) while self-loops contribute `(u,u)` x2 only (not double-counted). The multiplicity rule was derived by instrumenting pandas' `step_pairs` (which flow from the var-length `edge_op.execute` hop + `orient_edges`), NOT by reading code alone. Scoped to `min_hops == 1` because that is where the raw-edge reconstruction provably matches pandas: every edge is trivially a length-1 path so the var-length hop's backward pruning removes nothing; `min_hops == 0` (zero-hop, undoubled) and `min_hops >= 2` (backward-pruned / long-walk divergence) still **decline with an honest `NotImplementedError`** rather than risk silent-wrong multiplicities. Differential fuzz vs the pandas oracle over ~2500 random graphs (self-loops, parallel + antiparallel edges, `*1..2`…`*1..5`, all WHERE/RETURN variants): 0 disagreements; the out-of-scope windows decline (never diverge). Tests in `test_engine_polars_binding_rows.py` (parity + multiplicity/backtrack/self-loop/string-id pins + `*0..2`/`*2..3`/`*2..2` decline pins).
- **GFQL polars engine natively runs whole-entity `count(DISTINCT n)` / identity aggregation (#1709)**: `g.gfql("MATCH (a {..}) RETURN count(DISTINCT a) AS c")` and its grouped/filtered/traversal variants (`(a)-[]->(b) RETURN count(DISTINCT b)`) previously declined on polars — the Cypher aggregation lowers `count(DISTINCT b)` to the `__gfql_node_id__` identity sentinel, and the polars `lower_expr` `Identifier` branch resolved only the prefixed `alias.__gfql_node_id__` form, not the bare sentinel, so it NIE'd. Fix threads the graph node-id column through a `_NODE_ID` contextvar (published alongside the schema in `_lower_with_schema`, wired through the four callers) so the bare sentinel resolves to the id column **only if present**, else declines (never invents/mis-resolves a column). Differential fuzz vs the pandas oracle: 600 + 300 cases, 0 disagreements. Deliberately still honest-NIE (verified declines, not silent-wrong): whole-entity `collect(b)` (list-of-entities repr not ported, cf #1650) and multi-alias binding-table identity aggregation (bare id absent on connected-pattern binding tables — adjacent to #1273). Tests in `test_engine_polars_row_pipeline.py`.
- **GFQL polars engine natively runs `WITH ... MATCH ...` re-traversal (the IC6/IC11 core)**: a MATCH that re-traverses from a preceding `WITH`'s projected/aggregated bindings — `MATCH (p {id:X})-[:KNOWS]-(friend) WITH DISTINCT friend MATCH (friend)-[:HAS_CREATOR]-(post) RETURN count(post)` — previously declined on polars (`Cypher MATCH after WITH could not recover carried node identities from the prefix stage`). Two pandas-only gaps fixed: (1) the native polars projector now emits the `_cypher_entity_projection_meta` side-channel (carried alias `id`/`ids`) that the bounded-reentry executor reads to re-seed the next MATCH; (2) the reentry executor's id-handling and the seeded binding pipeline are made engine-aware (polars `is_not_null`/`filter`/order-preserving left-join; a semi-join of the first alias to the carried ids). `RETURN entity / property / count / count(*) / DISTINCT` over WITH→MATCH now run natively with pandas parity. Differential fuzz vs pandas over ~3500 random graphs × WITH→MATCH shapes (DISTINCT/filtered/ORDER-BY prefixes × fwd/rev/undirected re-MATCH × entity/property/count/distinct RETURN): **0 disagreements, 0 crashes** (declines are honest NIEs). Still honest-NIE (clean decline, was a crash): a WITH that also carries a **scalar column** into the trailing MATCH (hidden-payload threading is still pandas-only), and duplicate carried ids / node-cartesian trailing patterns under a seed (preserve pandas path-multiplicity / avoid silent-wrong). New `test_engine_polars_with_match_reentry.py`.
- **GFQL polars engine natively runs multi-source (node-cartesian) MATCH (#1273)**: comma-separated disconnected aliases — `g.gfql("MATCH (a {..}), (b {..}) RETURN a.id, b.id")` — previously declined on polars (the `rows(binding_ops)` `node_cartesian` branch hard-NIE'd) while pandas handled them. New `_cartesian_node_bindings_polars` mirrors the pandas oracle `_gfql_cartesian_node_bindings_row_table`: each alias is independently filtered, projected into the per-alias lookup schema (bare `alias` id, `alias.id`, `alias.<prop>`, and pandas' leaked `alias.alias=True` flag incl. property-shadowing), then left-major cross-joined for row-order parity. Scalar/aliased/`count(*)` projections over the cartesian match pandas exactly (verified end-to-end); whole-entity `RETURN a, b` stays an honest NIE (separate projection surface). Two parity-safe declines mirror shapes where pandas itself errors (proven on master, so both engines fail identically, never diverge): an anonymous node op, and ≥4 named aliases (pandas' bare-id merge residue collides). Differential fuzz vs pandas over ~10k lowered cases: 0 disagreements. Tests in `test_engine_polars_binding_rows.py`.
- **GFQL polars chain — variable-length node aliases are hop-distance gated; the chain is now silent-wrong-free (#1741)**: a node named after a variable-length edge (`g.gfql("MATCH (a)-[*1..2]-(b) RETURN b")`) previously carried its alias regardless of hop distance, so an undirected walk that backtracked into the seed wrongly returned it (pandas correctly excludes it — trail semantics). The polars chain now auto-injects the #1741 hop-distance label (name resolved against the user's node columns via the `reserved_columns` registry, so a user column named like the internal one is never clobbered) and applies pandas' alias `[min_hop, max_hop]` window in `_apply_node_names`. The one shape the gate can't yet cover — a node alias after a **forward/reverse `min_hops>1`** edge, whose labels need pandas' layered backward walk (not ported) — now **declines with an honest `NotImplementedError` (#1748)** instead of returning nodes outside the window; the decline is precise (differential vs pandas: 30/30 named shapes NIE, 30/30 unnamed run and match, 0 over-decline). 4-engine A/B on the stacked build: pandas/cudf 144/144, polars/polars-gpu 112 agree / **0 disagree** / 32 honest-NIE — zero silent-wrong shapes remain on the polars chain. Adapts the mechanism from the retired #1742 (declined undirected varlen+alias, now natively gated). Tests: `TestVarlenAliasHopGate` (pandas-parity across directions, the `*2..3` decline + unnamed-still-runs pins, a column-collision test).
- **GFQL native polars `label_node_hops` on the plain BFS — correct, direction-dependent hop labels (#1741 groundwork)**: the polars eager hop now emits pandas-parity node hop-distance labels instead of declining `label_node_hops`. The labeling rule is DIRECTION-DEPENDENT (the subtle part, derived by differential fuzz vs the pandas oracle, not by reading pandas alone): forward/reverse label EVERY destination of a hop first-wins (matching pandas `hop.py` `new_node_ids`), so a seed re-entered at hop 1 IS labeled; undirected labels destinations MINUS everything already visited and pre-seeds the seen-set with the seeds, so a seed re-reached by a backtracking walk stays NULL (its shortest-path distance). Two correctness fixes over the first cut: (1) the undirected seed pre-seed must NOT depend on `return_as_wave_front` — a seed filtered out of the frontier by `source_node_match` or suppressed in wave-front mode was being re-labeled (A/B vs pandas over direction × hops × `return_as_wave_front` × `source_node_match` × `destination_node_match` × 10 graphs: was 456/24, now 480/480); (2) a requested `label_node_hops` name that collides with an existing column is redirected to `<name>_1` like pandas' `resolve_label_col`, not the polars left-join auto-suffix `<name>_right`/`DuplicateError`. `label_edge_hops` and `min_hops>1` labels stay honest NIEs. Amplified `test_engine_polars_hop.py` (`TestHopLabelsDifferential` over the seed-filter / wave-front / multi-seed axes, an explicit direction-asymmetry contrast pin, and a collision test).
- **GFQL polars engine natively runs whole-entity aggregation Cypher (LDBC IC4 shape): HAS_<Label> destination disambiguation + entity identity-key resolution + `key_prefixes` group-by expansion**: three previously honest-NIE polars lowerings, each an exact pandas-parity port: (1) `binding_rows_polars` now applies pandas' `_gfql_disambiguate_has_edge_destination_nodes` candidate-domain rule (an UNLABELED next-node op after a `HAS_<Label>`-typed edge narrows to that label ONLY when candidate node ids collide across labels) instead of declining every labeled-destination pattern; (2) `alias.__gfql_node_id__` (the #1650 whole-entity identity key the aggregation lowering groups by) resolves to the bare `alias` id column (the polars bindings table intentionally omits pandas' join-residue columns — the bare alias column IS the identity key); (3) `group_by(key_prefixes=...)` expands every `<prefix>*` row-table column into the key set exactly like pandas (functionally dependent on the identity key — group sizes unchanged). Result: the official LDBC IC4 (new-topics) query — comma-MATCH, `WITH DISTINCT`, CASE projections, whole-entity `sum` aggregation, HAVING-style `WHERE` — runs natively on polars, parity-exact (harness-verified vs expected rows at SF0.1: ok, 127.8 ms). Regression test `test_polars_rows_entity_groupby.py` (pandas oracle + polars parity on a discriminating fixture). Remaining polars `rows` declines are undirected bounded var-length (IC6/IC11) and shortestPath/zero-hop-unbounded (by design).
- **GFQL connected OPTIONAL MATCH no longer crashes on polars frames (engine-polymorphic seed extraction)**: `_optional_arm_start_nodes` (gfql_unified.py) applied pandas-only ops (`.dropna()`/`.drop_duplicates()`/`.rename(columns=)`/boolean-mask indexing) to the joined binding rows, so an IS7-shaped `MATCH ... OPTIONAL MATCH ...` on `engine='polars'` crashed with `AttributeError: 'DataFrame' object has no attribute 'dropna'` before reaching the row pipeline (hit by LDBC SNB interactive-short-7 via the official query text). Now FIXED end-to-end: the seed extraction branches on frame type (`drop_nulls().unique().rename({...})` + `filter(is_in)` on polars), the optional-arm dispatch skips the pandas-only seeded-rows contract on polars (the seed restriction is a pruning hint — arm rows are left-outer-joined on the shared aliases, so unseeded is semantically identical, and `where`-arms already ran unseeded), and the arm join/alias-synthesis block gains a polars twin (`is_in` semi-join prune, `join(how='left')`, null-preserving alias synthesis). Result: **connected OPTIONAL MATCH now runs natively on polars** (previously pandas-only), oracle-exact on the IS7 shape; the simple-CASE null-literal equality (`CASE x WHEN null`, lowered as the `__cypher_case_eq__(x, null)` marker) now lowers natively to `is_null()` on polars (pandas-parity null-mask semantics; the general `CASE x WHEN v` form still declines honestly — it carries pandas' bool/numeric cross-dtype rules), so the full LDBC IS7 query INCLUDING its `CASE r WHEN null` flag projection runs natively on polars, oracle-exact. The polars arm is also PRUNED like the pandas one: since the polars bindings-row path declines `start_nodes` by contract, the same restriction is expressed as an id-membership filter injected into the arm's first (shared) node op — measured 9.2× on the LDBC SF0.1 harness (IS7 message-replies cypher 710.8→77.2 ms). pandas/cuDF paths byte-identical. Regression tests `test_optional_match_polars_frames.py` (pandas oracle, polars native end-to-end, polars no-pandas-ism contract).
- **GFQL polars/polars-gpu seeded traversal no longer pays an O(E) NaN re-scan per hop on float-column graphs (identity-stable `_pl_nan_to_null` + clean-cache)**: every `hop()` runs `_coerce_input_formats` → `_pl_nan_to_null`, which scanned `is_nan().any()` over every float column on the (unchanged) resident edge frame **on every call** — so repeated seeded hops on a resident graph (the seeded-Search / native-hop pattern) grew O(E) with edge count on polars while pandas stayed flat. Measured: an indexed polars `g.hop` on 8M edges with one float column was **33.8 ms and growing**; it is now **0.20 ms and FLAT** (~140× faster; O(degree)), matching pandas. `_pl_nan_to_null` now probes an eager polars frame for real NaN once, returns a clean frame UNCHANGED (restoring the #1726 identity guard that #1731 reverted — so frame-identity caches like the #1658 index keep engaging), rewrites only the columns that genuinely carry NaN (values identical to the old unconditional `fill_nan`), and caches the id of frames verified clean so later calls skip the probe (recycle-safe via `weakref.finalize`; a rebound/new frame re-probes, so NaN→null semantics are unchanged). Regression: full 4-engine `test_index.py` parity + new `TestPlNanCleanCache` cases (NaN-present cleaned, clean-frame cached same-object, distinct frames independent).
- **GFQL seeded `gfql()`/Cypher chains now engage the resident #1658 adjacency index on ALL FOUR engines (incl. typed edges) instead of always scanning**: a seeded hop expressed as a `gfql([...])`/Cypher CHAIN (rather than a direct `g.hop(...)`) previously fell back to the O(E) scan even with a resident index, because both chain executors attach a synthetic per-edge id column to the edge frame (pandas/cuDF eager: `copy(deep=False)` + assign; polars native lazy: `with_row_index`) → a fresh edge-frame object → the index's `source_ref is df` identity guard missed. Both chain paths now re-point the resident edge adjacency indexes at the augmented frame via `GfqlIndexRegistry.rebind_edges` (provably safe: the shallow copy / `with_row_index` preserves the indexed src/dst columns by value; the structural fingerprint — row count + bound columns + engine — is unchanged by an added column). Additionally, a **simple scalar-equality `edge_match`** (typed edges, e.g. `-[:KNOWS]->` / `e_forward({"type": X})`) is now index-coverable on the wavefront path: `index_seeded_hop` applies the edge predicate to the CSR-matched rows each hop, parity-exact with the scan's `filter_edges_by_dict`. Predicate/membership-list `edge_match`, `edge_query`, and the direct-hop (non-wavefront) path deliberately stay on the scan path (no over-reach). Measured (dgx, 500k nodes / 4M edges / 4 edge types, warm median, index result == scan result): pandas typed 1-hop **2.1×** / untyped **2.7×**; cuDF typed **1.9×** / untyped **2.0×**; polars typed **1.3×** / untyped **5.4×**; polars-gpu typed engaged (1.0×) / untyped **12.4×**; 2-hop typed engaged on all four engines. 29 new differential + engagement regression tests (`test_index.py`), 4-engine, plus the existing 109-test index suite green.
- **GFQL Cypher `CASE` with mixed-dtype branches is now engine-consistent on cuDF (no more `GFQLTypeError`)**: pandas coerces the two `CASE` branches to a common type, but cuDF's `.where` raised `TypeError: cudf does not support mixed types`, surfaced as a hard `GFQLTypeError`. This bit `CASE WHEN path IS NULL THEN -1 ELSE length(path) END` over an UNREACHABLE `shortestPath` (int `-1` branch vs an object/null hops branch) — pandas returned `-1`, cuDF errored. The row-AST `CASE` evaluator now unifies the branch dtypes and retries, so cuDF returns the same value pandas does. Regression test `test_case_mixed_dtype.py`.
- **GFQL polars engine raises a clean typed error (not an opaque polars `InvalidOperationError`) for a string predicate on a non-string column**: `WHERE col STARTS WITH/CONTAINS/regex ...` on a Categorical/Enum/numeric column raised a clean `GFQLSchemaError` ("string predicate used on non-string column") on pandas/cuDF but leaked polars' internal `InvalidOperationError: expected String type, got: cat` on polars. `filter_by_dict_polars` now raises the same `GFQLSchemaError` (categorical treated as non-string, exactly as `filter_by_dict`), so all three engines agree. Regression test `test_polars_string_predicate_nonstring.py`; also confirms connected-join predicate pushdown is parity-correct on polars for string/numeric/eq/bool columns.
- **GFQL string predicates (`Contains`/`Startswith`/`Endswith`/`Match`/`Fullmatch`) are now value-safe on non-string columns**: applying a string predicate to a numeric/temporal/bool column raised an opaque `AttributeError: Can only use .str accessor with string values!` on pandas and cuDF. They now follow openCypher semantics — a string op over a non-string value is null → excluded (matching the established per-cell behavior on an object column holding non-strings) — and never stringify the column (which would diverge pandas↔cuDF, e.g. wrongly matching `5 CONTAINS '5'`). String, mixed-object, and all-null columns are unchanged. Regression tests in `test_str.py` across dtypes; cuDF parity confirmed.
- **GFQL predicate `from_json` no longer downgrades comparison predicates to numeric-only (fixes JSON round-trip of string/temporal `=`, `<`, `>`, etc.)**: the predicate deserialization registry mapped `EQ`/`NE`/`GT`/`GE`/`LT`/`LE`/`Between` to the numeric-only `predicates.numeric` classes, while Cypher lowering and the public predicate API build the richer `predicates.comparison` versions (which also accept strings and temporals). A JSON round-trip (remote GFQL, serialization, caching) therefore rebuilt a string/temporal equality or a temporal comparison as numeric-only, raising `GFQLTypeError "val must be numeric"`. `from_json` now registers the `comparison` versions; numeric-valued predicates are unaffected (comparison is a superset). Round-trip regression tests in `test_from_json.py`.
- **GFQL Cypher `ORDER BY ... DESC` now places NULLs FIRST (openCypher NULL-largest), fixing silent-wrong `DESC ... LIMIT k` top-k**: openCypher orders NULL as the largest value (`ASC` → nulls last, `DESC` → nulls first), but the general row pipeline hardcoded nulls-last for every key on all engines — so any `ORDER BY <col> DESC` over a column containing NULLs was mis-ordered and `DESC ... LIMIT k` silently dropped the NULL group that should rank first. Fixed on pandas/cuDF (per-key null-indicator single-pass in `row/pipeline.py`; stability-free, so cuDF's non-stable sort is safe) and polars (per-key `nulls_last` list in `order_by_polars`). Hand-derived-oracle regression suite `test_order_by_null_placement.py` across pandas/polars/cuDF. Pre-existing bug (not introduced by the OLAP split); the OLAP fast paths already ordered nulls correctly, so this brings the general/fallback path into agreement.

### Added
- **GFQL shortestPath native-graph cache across pairwise calls (#1705, perf)**: the igraph/cugraph graph
  built for a `shortestPath` scalar is now cached per graph and reused across the pairwise shortestPath ops of
  one query execution (and across executions on the same graph object), instead of rebuilt every call. The
  cache is keyed on the edge op's canonical pattern (so a different pattern never reuses another's graph) with
  directedness folded in, and is RESET whenever the bound edge frame is rebound (`g.edges(...)`/`g.nodes(...)`)
  so distances are never stale; results are byte-identical to the uncached path (igraph/cugraph/BFS parity).
  Also fixes the `min_hops=0` self-pair distance (a node reaches itself at length 0) for endpoints absent from
  the edge set.
- **GFQL Cypher row-pipeline single-alias predicate pushdown**: Planner-generated `rows(alias_prefilters=...)` hints pre-filter eligible node and single-hop edge alias frames before binding joins on pandas/cuDF while retaining the original post-join filters for exact semantics and engine-safe fallback.
- **GFQL viz-filter-pipeline acceptance suite + regression benchmark (viz-filter L3)**: `test_viz_pipeline_conformance.py` — curated full-panel pipelines (node+edge filters, exclusion-dominates composition, `(pred OR IS NULL)` keep-null leaves, both EXISTS prune-isolated flavors, searchAny composition, deterministic paging), graph-state prune shapes with exact node+edge pins, a 40-seed panel-state fuzzer with an independent plain-pandas second oracle, and a case/regex/unicode trick matrix (ß/İ full-case-mapping pins, metachar literal-vs-regex, null cells, Categorical) — all parity-or-NIE across pandas/cuDF/polars/polars-gpu. `benchmarks/gfql/viz_filter_pipeline.py` — six streamgl-viz panel scenarios (filters, keep-self GRAPH prune, EXISTS prune, node/edge search, combined) at 100K/1M/10M with native-frame-per-engine fairness, an NIE-tolerant matrix, and JSON receipts (first receipt: 100k × 4 engines, everything within the ~350ms interactive reference except pandas combined). Documented findings from the first runs: the same-path WHERE route dedupes parallel edges (diverges from the panel algebra's edge multiplicity — pinned + tracked), and edge-alias searchAny declines on polars (tracked).
- **GFQL Cypher `searchAny(entity, term[, opts])` cross-column search predicate + `g.search_nodes()`/`g.search_edges()` (viz-filter L2, native on all four engines)**: True where ANY of the entity's columns matches the term — the streamgl-viz inspector's table-search semantics as a composable WHERE predicate: OR across columns; case-insensitive substring by DEFAULT (case-folded, never regex — the common call avoids every engine regex limit); regex opt-in obeying the same per-engine decline rules as `=~`; dtype gate AS SEMANTICS (string columns always; integer columns iff the term is a numeric literal, per the inspector's `/^[0-9.-]+$/` gate; floats/dates/booleans reachable via the explicit `columns:` list). Options map `{caseSensitive, regex, columns}` is strict-validated (unknown keys error listing the valid ones); unbound aliases and missing explicit columns error clearly; null cells never match. Lowered like the pattern-predicate markers (a `search_any` row op + fresh marker column), so it composes through AND/OR/NOT and different node/edge terms coexist in one pipeline. Per-column matching reuses the parity-hardened `Contains` predicate on pandas/cuDF and a lowercase-fold/any_horizontal lowering on polars; oracle-pinned + 4-engine parity-or-NIE conformance cases. Python twins `g.search_nodes(term, columns=, case_sensitive=, regex=)` / `g.search_edges(...)` filter their own table and return a Plottable (polars-frame twins decline honestly for now — use the cypher op). Honest declines (NIE, use engine='pandas'): edge-alias searchAny on polars, and explicit columns beyond string/int/bool dtypes on polars AND cuDF (incl. floats: repr diverges across engines — dgx-probed).
- **GFQL Cypher `EXISTS { <pattern> }` pattern-existence subqueries (openCypher-standard), native on all four engines**: `WHERE EXISTS { (n)-[:R]->() }` and `WHERE NOT EXISTS { (n)--() }` now parse and run — the declarative prune-isolated building blocks for the streamgl-viz filter pipeline. An `EXISTS` body reuses the existing pattern-predicate lowering wholesale (`semi_apply_mark` / `anti_semi_apply` row ops), so pandas/cuDF worked immediately; the polars engine gains NATIVE lowerings for the semi-apply family (correlated key sets computed by the polars chain executor's named-flag columns; order-preserving `is_in` joins) plus `rows(binding_ops=...)` for the single-entity row table — previously all honest-NIE. Aliases introduced inside the braces are existentially scoped (`EXISTS { (n)--(m) }` allowed with `m` unbound outside — bare pattern predicates keep the conservative guard), inline property maps work, and the one supported inner `WHERE` form is endpoint inequality — `EXISTS { (n)--(m) WHERE m <> n }`, the drop-self-loop prune-isolated flavor (pandas/cuDF filter the correlated bindings; polars excludes self-loop edges, which is exactly the `m <> n` witness). Both prune flavors are oracle-pinned in the conformance matrix on a self-loop discriminator graph, 4-engine parity-or-NIE. Honest declines with clear errors: `EXISTS` in RETURN/WITH projections, general inner `WHERE`, multi-pattern bodies, full `MATCH..RETURN` subquery bodies, multi-alias correlation on polars.
- **GFQL polars execution config is Python-settable and live**: `set_cpu_streaming(bool)` and `set_gpu_executor('in-memory'|'streaming')` in `graphistry.compute.gfql.lazy` (plus the public `GPU_EXECUTORS` options and `GpuExecutor` type) set the CPU-streaming / GPU-executor knobs from Python. They resolve **Python override > environment variable > default**, read **live** per collect — previously these were env-only (`GFQL_POLARS_CPU_STREAMING` / `GFQL_POLARS_GPU_EXECUTOR`) and frozen at import, so neither a Python setting nor a post-import env change took effect. `None` resets a setter to env/default.
- **GFQL engine conversion honors the `validate`/`warn` convention**: `Engine.df_to_engine(df, engine, *, validate=, warn=)` threads the repo-wide `validate` (`'strict'`/`'strict-fast'`/`'autofix'`; `True`→strict, `False`→autofix) + `warn` protocol into the pandas→polars and pandas→cuDF converters. On a mixed-type object column that Arrow/polars/cuDF cannot represent, `strict` raises (`NotImplementedError` for polars, `ArrowConversionError` for cuDF) and `autofix` coerces the column to string and warns — the same convention as `plot()`/`upload()`. Each engine keeps its established default (polars `strict` = parity-or-raise; cuDF `autofix` = its shipped best-effort coercion, now `warn`-suppressible).
- **GFQL Cypher numeric functions + `toLower`/`toUpper`/`lower`/`upper` (openCypher/neo4j/GQL-standard)**: added the standard scalar functions `floor`, `ceil` (alias `ceiling`, per Cypher 25 GQL conformance and the GQL grammar's `CEIL|CEILING`), `round(x)` / `round(x, precision)`, and `toLower` / `toUpper` plus their GQL-conformance aliases `lower` / `upper` (ISO GQL §20.24 character-string functions; neo4j accepts both spellings) — the idiomatic case-insensitive compare `WHERE toLower(n.name) = 'bob'` — across the Cypher `WHERE`/`RETURN` expression surface. Evaluated natively on pandas/cuDF and polars (differential-parity tested). **`round` follows neo4j's documented tie-breaking** (standards-vetted against the neo4j manual): precision 0 (and the 1-arg form) rounds ties toward **positive infinity** (`round(-1.5)` → `-1.0`, `round(2.5)` → `3.0`), and precision > 0 rounds ties **away from zero** (HALF_UP: `round(-1.55, 1)` → `-1.6`) — not the numpy/polars half-to-even defaults, which give wrong answers on ties. The `round(x, precision, mode)` 3-arg form is not yet supported. Complements the already-supported `abs`/`sqrt`/`sign` and chained comparisons (`WHERE 1 < n.age < 65`). The `^` exponentiation operator is deferred: standards vetting settled it as **left-associative** (the openCypher TCK pins left, and neo4j's shipped Cypher 5/25 parser left-folds `Pow` — the manual's "right to left" row is a docs bug), but the current conformance corpus marks it reject-expected, so re-adding it is a coordinated corpus change. `LIKE`/`ILIKE`/`BETWEEN` remain intentionally unimplemented (verified absent from both Cypher and ISO GQL — GQL's only `LIKE` is the unrelated `CREATE GRAPH TYPE … LIKE g` DDL).
- **GFQL Cypher `=~` regex-match operator (openCypher/neo4j-standard)**: added the standard `=~` string predicate to the Cypher `WHERE`/expression grammar — `MATCH (n) WHERE n.name =~ '(?i)al.*' RETURN n`. Semantics match openCypher/neo4j: **Java-regex dialect, full-string/anchored match** (`n.name =~ 'AB'` matches only `'AB'`, not `'ABCDEF'`; use `.*`/`^..$` for partial), with inline flags (`(?i)`/`(?m)`/`(?s)`) honored; lowers to the existing `fullmatch` predicate. Works in the simple `WHERE prop =~ '...'` form (all engines via `filter_by_dict`) and composes through `AND`/`OR`/`NOT`/`RETURN` expressions via the shared expression engine (pandas/cuDF; polars supports the simple-WHERE form and declines the complex `OR`/`NOT` row-filter form with an honest `NotImplementedError` — the pre-existing polars `where_rows` limitation, not `=~`-specific). Also adds native polars `Match`/`Fullmatch` predicate lowering (previously `NotImplementedError`), so `=~` and the Python `match()`/`fullmatch()` predicates run natively on polars. Differential-parity tested against the pandas oracle. `LIKE`/`ILIKE` remain intentionally unimplemented (not in any graph standard — use `=~`/`CONTAINS`/`STARTS WITH`).
- **GFQL physical adjacency indexes — pay-as-you-go seeded-traversal acceleration**: Opt-in CSR adjacency / node-id indexes that turn seeded `hop()`/`gfql()` traversal from an O(E) full edge scan into an O(degree) `searchsorted` gather. Sidecar over edge **row positions** (never reorders `.edges`/`.nodes`), fingerprint-validated so a `.edges()` rebind safely invalidates a stale index (treated as absent — never a wrong answer). Three uniform surfaces driving one registry: **Python** (`g.create_index('edge_out_adj'|'edge_in_adj'|'node_id')`, `drop_index`, `show_indexes`, `gfql_index_edges`/`gfql_index_all`, `gfql_explain`), **Cypher DDL** (`CREATE/DROP GFQL INDEX FOR <kind>`, `SHOW GFQL INDEXES` — the mandatory `GFQL` token disambiguates from standard property `CREATE INDEX`), and the **JSON wire protocol** (`{"type":"CreateIndex",...}` ops + `index_policy` in the request envelope). Optimizer policy `gfql(..., index_policy='use'|'auto'|'force'|'off')` (default `use` = use-resident-never-build). Engine-polymorphic (numpy host arrays for pandas/polars, **cupy on-device for cudf**); the seeded fast path is hooked at every scan site (`compute/hop.py`, the lazy polars hop, and the polars single-hop chain fast path) and falls back to the scan/join path for any uncovered feature (edge/source/dest match, `target_wave_front`, `min_hops>1`, labeling). Differential-parity verified (indexed subgraph == scan subgraph) across pandas/cudf/polars/polars-gpu × forward/reverse/undirected × 1–3 hop × wavefront, hardened by an adversarial review that found and fixed several index-vs-scan divergences the original scenarios missed (`max_hops` honored; duplicate node ids, edge endpoints absent from the node table, int32/int64 seed-vs-key dtype mismatches, and stale `.edges()` rebinds all now match scan or fall back — never a wrong answer), with object-identity fingerprinting (recycle-proof) and 6 added differential regression tests. **Perf (dgx-spark, deg-8, warm median; every measured cell guarded so the index path was actually taken AND the index result equals the scan result):** seeded latency is **flat in graph size** — GFQL-pandas 1-hop 0.124/0.122 ms at 0.8M/8M nodes (6.4M/64M edges) while the O(E) scan grows 105 → 1045 ms — and **beats kuzu (CSR) and neo4j by 9–28×** on CPU at 0.8M nodes (1-hop: GFQL-pandas 0.123 ms vs kuzu 1.15 ms vs neo4j 1.45 ms; 1–2-hop: 0.150 ms vs 4.25 ms vs 2.54 ms, matched answer counts). Build cost (one O(E log E) sort) is amortized over queries; `index_policy='auto'` builds only when the planner predicts selectivity, invalid policy strings now fail fast, repeated `CREATE GFQL INDEX ...` rebuilds stale resident indexes after frame rebinds, `gfql_explain()` has a typed report contract, and the planner cost gate is tunable via Python helpers or `GFQL_INDEX_COST_GATE_FRAC*` environment variables. cuDF/polars-GPU are flat but floored by ~3 ms (cuDF) GPU kernel-launch overhead — selective traversal is an indexing problem, not a compute one (CPU wins it). No change to default (un-indexed) behavior.
- **GFQL native Polars engine — traversals (`engine='polars'`)**: Added a native, vectorized Polars execution engine for the core GFQL traversals `hop()` and `chain()`, dispatched at the engine boundary so the production pandas/cuDF paths are untouched. `Engine.POLARS` is opt-in (explicit `engine='polars'`); `engine='auto'` with Polars input still coerces to pandas as before. Covers forward/reverse/undirected single-hop traversal, directed multi-hop chains, node/edge filter dicts and predicates (lowered to Polars expressions), `edge_match`/`source_node_match`/`destination_node_match`, `target_wave_front`, and alias names; the BFS advances via semi/anti joins (no per-row Python work). Validated by differential parity against the pandas engine (hop + chain test suites plus a randomized fuzzer) and benchmarked vs pandas (`benchmarks/gfql/pandas_vs_polars.py`) — Polars wins at scale (up to ~2.5x on multi-edge chains at millions of edges; crossover ~50–100k rows). Variable-length/multi-hop edges, undirected edges in multi-edge chains, hop labels, and node `query=` raise `NotImplementedError` for now (use `engine='pandas'`).
- **GFQL native Polars engine — variable-length `min_hops>1` traversals (`engine='polars'`/`'polars-gpu'`)**: Forward/reverse lower-bound traversals (`e(min_hops=N, max_hops=M)`) now run natively on the Polars engine — no pandas bridge. The eager Polars hop runs pandas' min_hops algorithm vectorized: a NON-anti-joined BFS (the wavefront carries revisits so a cycle keeps bumping the reach depth until `max_hops`), a 3-case termination gate (`max_reached<min`→empty; goal-edges-labeled-≥min→a descending layered backward-tree walk; cyclic-revisit-only→unpruned ball), and — the subtle part proven out against the pandas oracle — the exact min_hops NODE-output rule: the wavefront is the **endpoints of the retained edges**, MINUS seed nodes never genuinely re-reached at ≥min_hops, with FULL node attributes only for nodes carrying a retained-path hop-label and NULL attributes for source-side endpoint-only nodes (so a subsequent node-attribute filter rejects them, matching pandas' `track_node_hops` labeled path exactly). This is wired up for `chain()`/`gfql()`. **NO CHEATING:** UNDIRECTED `min_hops>1` (needs connected-components + 2-core seed retention) and a *direct* `hop(min_hops>1)` (which would need pandas' separate un-labeled direct-hop node-output plus the `target_wave_front` threading the chain supplies — without them it silently diverges) both raise `NotImplementedError` for `engine='polars'` (use `chain()`/`gfql()`, or `engine='pandas'`). Validated by differential parity vs the pandas oracle: the 500-seed randomized chain fuzzer (`test_polars_chain_fuzz_parity`, hardened to compare null-aware node **attributes** and edge **multiplicity**, not just id/endpoint sets) is **500/500**, a min_hops+attribute-filter amplified fuzz and metamorphic invariants pass, and `engine='polars-gpu'` (cudf_polars) runs the full 500-seed fuzz **500/500** on-device.
- **GFQL native Polars engine — cypher row pipeline (`engine='polars'`)**: Extended the Polars engine to the Cypher `MATCH … RETURN` row surface, natively vectorized. **NO CHEATING:** the polars engine never silently falls back to the pandas engine — every query runs natively on polars or raises an honest `NotImplementedError` pointing at `engine='pandas'` (falling back to pandas would misrepresent pandas performance as polars; only a human may consent to a bridge). `chain_polars` splits boundary `call()` ops (mirroring the pandas `_handle_boundary_calls`) and runs each trailing row op per-op native or raises. **Native polars** (no pandas round-trip): frame ops (`rows`/`limit`/`skip`/`distinct`/`drop_cols`), `select`/`with_`/`return_` projection (a conservative cypher-expr-AST → `pl.Expr` lowering covering property access, arithmetic, comparison, boolean, literals), `order_by` (`.sort`), `group_by` (`count`/`sum`/`avg`/`min`/`max`), `unwind` (literal-list cross-join), the result projection for property/expr columns, and entity-text `RETURN n` rendering for int/string/bool nodes (`pl.concat_str`). **Honestly deferred** (raise `NotImplementedError`, no pandas fallback): multi-entity `rows(binding_ops=…)`, cross-entity same-path `WHERE` (`DFSamePathExecutor`), float/temporal/nested entity-text, and exotic expressions (CASE/list/map/temporal, `collect` aggregates) — these are the forward native-engineering targets. Validated by differential parity vs pandas including a TCK-style conformance lane (`test_engine_polars_cypher_conformance.py`: native-only curated corpus + seeded fuzzer + NULL/3-valued-logic graph + entity-text escaping, plus a `DEFERRED` list asserting deferred queries raise rather than silently bridge) and benchmarked (`benchmarks/gfql/cypher_row_pipeline.py`). **Perf (interleaved, 1M nodes, each engine on its native-frame graph, all fully native):** polars wins **5.6–38×** across the surface — `RETURN n` ~38×, `ORDER BY` ~17×, `WHERE`+`ORDER BY`+`LIMIT` ~14×, traversals 6–7.5×, projections/aggregations/`DISTINCT` 5.6–6.9×. cuDF/pandas paths untouched.
- **GFQL lazy Polars engine + GPU target (`engine='polars-gpu'`, cudf_polars)**: The Polars traversal engine now builds a single deferred `pl.LazyFrame` plan per single-hop and materializes `out_edges`+`out_nodes` in ONE `collect_all` on a chosen **execution target** (CPU or GPU). `engine='polars-gpu'` (`Engine.POLARS_GPU`, explicit opt-in only — AUTO never selects it) runs that same lazy plan on the RAPIDS cudf_polars backend (`pl.GPUEngine(raise_on_fail=True)` — NO-CHEATING: a GPU-incapable plan node **raises** rather than silently running on CPU and being reported as a GPU result; see Fixed). The collect-once design is what makes GPU pay off: a benchmark showed per-op eager GPU collect was a *regression* (repeated H2D), while collect-once is a **2.84× single-hop GPU win @1M** with CPU parity. Frames stay `pl.DataFrame` (handled like `POLARS` everywhere); the target is carried by a context var set at the chain/hop dispatch boundary, so `engine='polars'` (CPU) is byte-for-byte unchanged. Validated by differential parity `engine='polars-gpu' == engine='polars'` across the cypher conformance corpus + traversals (`test_engine_polars_gpu.py`, skips when no cudf_polars/GPU). Multi-hop and the chain forward/backward fusion (where the GPU win currently dilutes) are follow-up optimizations.
- **GFQL `gfql_explain` planner diagnostics**: `gfql_explain(...)` now surfaces *why* the seeded-hop planner chose the index or the scan, not just a `used_index` yes/no. Each per-hop step carries the frontier seed count (`frontier_n`), the number of distinct source keys (`n_keys`), a **free Σ-seed-degree fanout estimate** (`seed_deg_sum`/`est_result_rows`, read directly from the CSR `group_offsets` already on the adjacency index — no extra scan), the engine's cost-gate crossover fraction (`threshold_frac`), and a human-readable `decision_reason` (e.g. `"frontier below cost gate -> index"`, `"frontier N >= 0.02*n_keys (…) -> scan cheaper"`, `"query not index-coverable"`, `"policy=off"`). The report also lifts `est_seed_cardinality`, `est_result_rows`, `chosen_direction`, and the top-level `decision_reason` for quick inspection. Purely additive and diagnostic — the fanout estimate is computed **only** inside an `index_trace()`/`gfql_explain` context, so the hot traversal path pays nothing and traversal behavior is unchanged.

### Added
- **GFQL native Polars engine — more cypher row coverage (`toFloat`, `collect`/`collect(DISTINCT)`, `WHERE … IN`)**: three surfaces that previously raised `NotImplementedError` on `engine='polars'` now run natively, parity-validated vs the pandas oracle across all four engines (and honest-NIE where pandas can't be matched). **`toFloat(x)`** lowers int/uint/bool/float → `Float64` (NaN preserved — float64 has no separate null sentinel, unlike `toInteger`); a non-numeric String declines (NIE) because pandas `astype(float)` *raises* rather than null-on-failure. **`collect(x)` / `collect(DISTINCT x)`** aggregations complete the native `group_by` surface (every other agg was already native): drop nulls, preserve within-group first-occurrence order (`collect` keeps dups; `DISTINCT` dedups keep-first), all-null group → `[]`. **`where_rows`/`WHERE … IN [list]`** membership lowers to `is_in` (a null cell is excluded per openCypher 3VL). No change to any already-native path.
- **GFQL Polars-CPU streaming collect (opt-in, large traversals)**: `GFQL_POLARS_CPU_STREAMING=1` runs the polars-CPU lazy collects (`hop`/`chain`) on the polars **streaming** executor instead of the default in-memory collect. Benchmarked ~1.04–1.11× faster on big multi-hop traversals (10M nodes / 80M edges: 20.0→18.0 s) and parity-identical, but ~0.86× (slower) on small/interactive sizes (streaming overhead) — so it is **opt-in, default off** (no change to default behavior). Use for large batch traversals where CPU is the target.
- **GFQL Cypher `count(*)` short-circuit — O(1) instead of O(N) materialize**: a lone `RETURN count(*)` over a single node or edge pattern (`MATCH (n) RETURN count(*)`, `MATCH ()-[r]->() RETURN count(*)`) previously materialized the entire matched frame and ran a constant-key `group_by` just to count its rows. The lowering now emits a new `count_table` row op that reads the scanned table's height directly (or, when the pattern applies a filter, sums the boolean alias-mask column) in a single reduction — no full-frame copy, no group_by. Applies only to the provably-equivalent shapes: exactly one non-DISTINCT `count(*)`, no group keys / post-aggregate exprs / row-level `WHERE` / `UNWIND` / paging / multi-relationship binding, and either a pure node scan (`relationship_count == 0`) or a single relationship counted on its edge alias — every other shape (node-alias-over-relationship, multi-hop paths, `count(DISTINCT …)`, grouped counts) falls through to the general aggregate path unchanged. Engine-polymorphic across pandas/cuDF/polars/polars-gpu; differential parity verified on all four engines (`count_all_nodes`/`count_all_edges` cypher conformance cases + a `count_table` row-op subject case, chain and DAG surfaces). No change to any result value — only the execution path.
- **GFQL Cypher aggregate fast paths — single-hop grouped aggregate + two-hop connected count**: grouped-aggregate `RETURN`s over the common OLAP shapes now execute on dedicated fast paths instead of the general bindings-materialize-then-group route: single-hop `MATCH (n) RETURN <key>, count(n)/sum(n.x)/avg(n.x) [ORDER BY … LIMIT …]` and two-hop connected `MATCH (a)-[]->(b)-[]->(c) RETURN count(*)`/`count(a)`. Byte-identical to the general path on pandas/cuDF/polars/polars-gpu (differential parity vs the hand-derived openCypher oracle), with openCypher ordering honored — NULL sorts as the largest value, so a grouped `ORDER BY <key> ASC LIMIT k` places the NULL-key bucket last (this fixed a polars nulls-first divergence). The string-Cypher compile cache keys on the resolved node dtypes so a plan compiled under one engine's dtype view is never reused for another on the same graph; the cache stores data-independent plans only (no cross-call result staleness under in-place graph mutation). Unsupported grouped shapes (e.g. `min`/`max` over a grouped bindings key) raise an honest validation error rather than silently taking a wrong path.
- **GFQL `engine='polars'`/`'polars-gpu'` can now run off-engine analytic `call()`s (umap/hypergraph/compute_cugraph/…) — `call_mode='auto'` (default)**: a GFQL `call()` that invokes a Plottable-method analytic with **no native polars implementation** (and never will — `umap`, `hypergraph`, `compute_cugraph`, `compute_igraph`, `layout_*`, `collapse`, `get_topological_levels`, …) previously raised `NotImplementedError` under a polars engine, forcing users off polars for the whole pipeline. It now runs as a **mode-gated, warned modality switch**: `call_mode='auto'` (default) bridges the graph off-engine (`polars`→pandas, `polars-gpu`→cuDF **on-device**), runs the analytic, and coerces the result back to polars **losslessly via Arrow**, warning once per (process, function). `call_mode='strict'` keeps the honest `NotImplementedError` decline (for benchmark integrity / a hard memory ceiling). `polars-gpu` is **GPU-or-error**: it bridges to cuDF and declines rather than silently dropping a GPU analytic to host pandas. This is **deliberately narrower than CHAIN traversal/filter/row ops**, which stay parity-or-NIE (a bridge there would hide a missing impl and cheat a benchmark) — the split is mechanical (`is_row_pipeline_call`), and the chain and DAG surfaces bridge consistently. Configurable via `graphistry.compute.gfql.lazy.set_call_mode('auto'|'strict')` (Python) or `GFQL_POLARS_CALL_MODE` (env), resolving Python override > env > default('auto'), read live. Verified on dgx: `compute_cugraph` PageRank is byte-parity with the pandas oracle under both `polars` and `polars-gpu`.

### Changed
- **GFQL seeded fast-path specializations extracted to dedicated modules (#1755)**: pure move, no behavior change. The seeded typed-hop helpers (`_seeded_typed_hop_pandas_cudf`, `_seeded_typed_return_dst_pandas_cudf`, `_seeded_typed_return_dst_polars`) move from `chain.py` to a new `graphistry/compute/chain_fast_paths.py`, and the cypher-side dispatcher (`_execute_seeded_typed_hop_fast_path`) moves from `gfql_unified.py` to `gfql_fast_paths.py`, following the one-directional-import module-extraction convention (#1731): `chain_fast_paths.py` imports only leaves (`.ast`, `.typing`, `Plottable`), and neither fast-path module imports back into its executor. Keeps `chain.py`/`gfql_unified.py` focused on the general executors while specializations accumulate in their own files.
- **GFQL Cypher parser: internal cleanup — WHERE consumed directly from `MatchClause`**: the grammar bundles a trailing `WHERE` onto its `MATCH` clause; the transformer previously split it back out into a synthetic standalone item and re-attached it, so the legacy clause-assembler ran unchanged (a temporary seam that kept the LALR switch byte-identical). The assembler now consumes `MatchClause.where` directly (primary MATCH keeps its WHERE on the clause; a post-WITH re-entry MATCH's WHERE goes to `reentry_wheres`), deleting the split/re-attach round-trip and the now-unreachable standalone-WHERE handling in both `query_body` and `graph_constructor`. Pure internal refactor, **no behavior change**: verified byte-identical ASTs vs the prior parser across a 1,989-query repo corpus, and the full cypher suite passes.
- **GFQL Cypher parser: Earley → LALR(1) (~70× faster parse, same AST)**: `parse_cypher` now uses a single LALR(1) parser (contextual lexer) instead of Earley (dynamic lexer) — ~0.25ms vs ~17ms per query on representative queries. The WHERE grammar was unified to one `where_clause: "WHERE" expr` rule (the former `where_predicates | expr` dual rule was a genuine reduce/reduce ambiguity that forced Earley), and the structured flat-AND predicate form is recovered by a post-parse lift that re-parses the WHERE body with a LALR sub-parser (`start="where_predicate_chain"`). The full WHERE language is preserved — OR/XOR/NOT, parentheses, arithmetic, IN, pattern predicates — nothing is restricted to a subset. The grammar was then **purified to (near-)unambiguous**: WHERE binds to its preceding clause *in the grammar* (bundled into `match_clause`; the WITH..WHERE attachment ambiguity is eliminated, not tie-broken), and name-rooted dot chains derive only via `qualified_name` (the `property_access` redundancy is gone) — dropping the redundant `label_predicate_expr` rule (`(n:Admin)` parses via `grouped_expr`), and excluding a top-level `IN` from list-literal elements (`[x IN xs ...` is comprehension syntax; allowing a bare `IN` list element made it overlap). Net: the LALR conflict profile goes from 8 shift/reduce to **ZERO conflicts** — the grammar is now **provably unambiguous LALR(1)** and builds under Lark's `strict=True` (a build-time proof, machine-checked in CI as zero conflicts, plus a strict-mode build test where the optional `interegular` dep is present). Every input has a single derivation. **Machine-checked invariants** (`test_grammar_invariants.py`): (1) **zero LALR conflicts** (dependency-free, always-on in CI) plus a `strict=True` build test (skipped where the optional `interegular` dep is absent) — a grammar edit that introduces any ambiguity fails CI; (2) semantic ambiguity is ZERO — every corpus query has exactly one Earley derivation and it transforms to a single AST, no exceptions; (3) a rule-coverage gate (`test_every_grammar_rule_is_exercised_by_the_corpus`) forces every new grammar rule through the invariants; (4) differential tests run the production pipeline under both parsers (byte-identical ASTs, identical rejections). **Full-repo differentials** (1,850+ scraped queries, LALR-vs-Earley and old-vs-new production): **zero AST divergences**, and a small set of deliberate language fixes — accept-by-accident shapes with ill-defined semantics, now honest syntax errors and pinned as tests (`DELIBERATE_LANGUAGE_FIXES`): `RETURN DISTINCT` with no items (Earley re-lexed DISTINCT as a variable name), double WHERE (the old positional attachment kept *both* predicates in different AST fields), double post-WITH WHERE, WHERE after UNWIND, WHERE before MATCH in a graph constructor, and the invalid "list of IN-booleans" (`[x IN xs, y]`; use `[(x IN xs), y]` for a genuine bool list). The lift stays an internal optimization: only a flat `AND` chain over present columns lifts to `filter_dict`; parens / OR / XOR / NOT and any absent-column case stay on `where_rows` (a correctness boundary, since `where_rows` treats an absent property as null while `filter_dict` would raise). Full cypher suite (1,681 tests) passes. Downstream execution (`filter_dict` vs `where_rows` routing) is unchanged. A pre-existing `<>`-over-null 3VL divergence between the two execution paths (surfaced by #1653's metamorphic test) is tracked separately in #1683.

### Added
- **GFQL native Polars bindings-row tables (`rows(binding_ops)`) — traversal Cypher on polars (#1709)**: the Cypher multi-alias lowering's `rows(binding_ops=...)` op (one row per matched path) now runs natively on `engine='polars'` for **fixed-length connected patterns** — unblocking traversal-shaped Cypher that previously NIE'd: multi-alias property projections (`MATCH (a)-[e]->(b) RETURN a.x, e.w, b.y`), top-k in-degree (`RETURN b.id, count(a) ... ORDER BY ... LIMIT`, graph-benchmark q1/q2), and fixed multi-hop counts (`MATCH (a)-->(b)-->(c) RETURN count(*)`, q8/q9), with forward/reverse/undirected edges, node/edge filters, and edge-alias payload columns — **plus bounded directed variable-length segments** (`-[*i..k]->`, typed `-[:TYPE*i..k]->`, exactly-k; iterative pair joins with Cypher path multiplicity and zero-hop rows), covering the q3 shape (`MATCH (a:Person)-[:FOLLOWS*1..2]->(b:Person) ... RETURN avg(b.age)`). This rung covers the q1–q4 and q8–q9 binding-table shapes exercised by its parity tests; connected q5–q7 planning/execution is layered in follow-on PRs. Also adds native `with_(extend=True)` (emitted by the bindings-path aggregate lowering) and an honest decline for `group_by(key_prefixes=...)` (whole-row bindings grouping — was a latent silent-wrong-key trap). **Honestly deferred** (`NotImplementedError`, no pandas bridge): unbounded `[*]`, undirected/aliased variable-length, shortestPath scalar bindings, node/edge `query=`/endpoint-match params, cartesian (`MATCH (a),(b)`) mode, seeded re-entry contexts. Differential parity vs the pandas oracle (+20 tests incl. path multiplicity and undirected self-loops; conformance corpus extended). The Polars-GPU engine uses the same lazy target-collected plan; exact-head DGX validation is required before making a GPU performance claim.
- **GFQL Cypher connected-pattern (q5–q7) planning + execution on all engines**: completes the `rows(binding_ops)` follow-on promised above — multi-alias *connected* `MATCH` patterns that filter and join across shared endpoints (`MATCH (a)-[]->(b)<-[]-(c) WHERE … RETURN …`, star/two-star shapes) now plan and execute natively on pandas, cuDF, `engine='polars'`, and `engine='polars-gpu'` (previously an honest `NotImplementedError` on polars). The connected-join planner pushes eligible single-alias endpoint predicates into per-frame `filter_dict` prefilters when the column dtype makes the pushdown exact, and keeps them as a post-join `where_rows` residual otherwise (nullable/decimal/object/predicate/`AllOf`/`toLower` shapes), so results stay byte-identical to the full-join semantics on every engine. The two-star executor adds grouped-count and bindings-row fast paths with a per-execution result cache (no cross-call staleness under in-place graph mutation) and openCypher-correct ordering — NULL sorts as the largest value (`ORDER BY … ASC` puts nulls last), and `count(a)`/`count(DISTINCT a)`/`count(*)` follow Cypher multiplicity. Differential parity vs the hand-derived openCypher oracle across all four engines (connected-join conformance corpus).

### Fixed
- **GFQL Cypher `GRAPH { }` residual predicates now fail safely or apply as graph masks**: `GRAPH { MATCH ... WHERE ... }` no longer silently drops predicates that the graph-state path cannot apply. Safe one-node/one-edge residual filters, including disjunctions and `searchAny(...)`, are applied before graph-state matching; unsupported pattern-predicate, multi-alias, and Polars graph-residual cases now raise clear validation errors instead of returning an over-broad subgraph.
- **GFQL Cypher `=~` / scalar-fn cross-engine hardening (review wave, dgx-verified)**: (1) composed `=~` (`WHERE … =~ … OR …`, `RETURN`-expression position) now works on `engine='cudf'` — the series evaluator used raw `.str.fullmatch`, which cuDF lacks, and the resulting `AttributeError` was masked as "unsupported predicate op" (it now routes through the `Fullmatch` predicate's engine workarounds, and honest `NotImplementedError` declines pass through instead of being re-labeled); (2) the cuDF fullmatch emulation anchors alternations as a whole (`^(ab|cd)$` — bare `^ab|cd$` silently matched `'abXXX'`); (3) the cuDF case-insensitive `(?i)` lowercase-folding workaround now declines the fold-unsound shapes — uppercase escape classes (`.lower()` turns `\D` into `\d`, silently inverting the predicate), case-crossing character ranges (`(?i)[A-z]` silently narrowed; `[X-b]` folded to an invalid range), and non-ASCII patterns — while lowercase escapes (`\d`, `\.`) keep folding as before; lookaround, backreferences, and named-group refs decline up front (libcudf rejects them at kernel-compile time); (4) polars `Match`/`Fullmatch` lowering applies the same Rust-regex guard as `Contains` (lookaround/backrefs decline instead of a non-NIE `ComputeError` at collect); (5) `toLower`/`toUpper` on a non-string column decline with a Cypher-standard type error instead of broadcasting the stringified Series repr (pandas/cuDF) or raising a non-NIE `SchemaError` (polars-gpu); (6) polars `floor`/`ceil`/`round` cast to `Float64` so integer columns return Float per Cypher semantics, matching the pandas engine; (7) invalid regex patterns on the composed path raise a clear "invalid regex pattern" error instead of "unsupported predicate op".
- **GFQL Cypher `round()` hardening (review wave, dgx-verified)**: (1) the `polars` extra's floor is now `polars>=1.29` — `Expr.round(mode=)` shipped in py-1.29.0 (pola-rs/polars#22248), not 1.5 as previously pinned, so 1.5–1.28 installs crashed with a raw `TypeError` on `round(x, p>0)` under `engine='polars'`; (2) `round(x, p>308)` is the identity on both engines (a float64 has no digits there) instead of pandas raising through an unclear decline while polars returned identity — parity restored, `10.0**p` overflow guarded; (3) polars `round(x, p>0)` normalizes `-0.0` to `+0.0` like the pandas kernel (`round(-0.04, 1)` was `0.0` on pandas vs `-0.0` on polars — invisible to value equality, pinned by a sign-bit test); (4) documented the precision>0 decimal-string deviation vs neo4j (`round(2.675, 2)` = `2.67` binary-double here vs `2.68` BigDecimal there) and added deterministic tie/hazard matrix cases so ties actually reach cuDF/polars-gpu (the fixture's normal-distribution floats never tied).
- **GFQL `materialize_nodes()` on an edges-only graph under `engine='polars'`**: crashed with `AttributeError: 'Series' object has no attribute 'drop_duplicates'` — the node-id derivation used pandas-only `.drop_duplicates()` / `.reset_index()` / `.rename(columns=)` on a polars Series/DataFrame. Now polars-aware (`.unique(maintain_order=True)`, `.select().rename({...})`), matching the pandas oracle. Surfaced by any `let()` DAG on an edges-only graph under Polars (the DAG pre-materializes nodes). pandas/cuDF paths unchanged.
- **CI: `compute_networkx` HITS test was scipy-version flaky**: `test_compute_networkx_hits_outputs_hubs_and_authorities` used a pure directed 3-cycle (`a→b→c→a`), whose adjacency is a permutation matrix (all singular values equal). networkx HITS computes scores via scipy `svds(k=1)`, which then returns an arbitrary vector from that fully-degenerate singular space; when its components sum to ~0, HITS's `h /= h.sum()` normalization blows up to `inf`/`nan`. Which vector `svds` returns is scipy/LAPACK-version dependent, so the test passed on the pinned scipy but failed on the `nx-upper-scipy` CI profile's newer scipy — a latent flake, not a code regression. Switched to a graph with a well-defined hub/authority structure (`a→b`, `a→c`, `b→c`), whose dominant singular vector is unique (Perron-Frobenius) and therefore version-stable. Test-only change.
- **GFQL `engine='polars-gpu'` LazyFrame-input coercion now collects on the GPU executor**: `Engine.df_to_engine(lazyframe, POLARS_GPU)` materialized a `polars.LazyFrame` input with a bare `.collect()` on the CPU default executor — ignoring `gpu_executor()` and not distinguishing `POLARS` from `POLARS_GPU`. It now routes through the target-aware lazy collect, so a LazyFrame coerced under `polars-gpu` collects on the cudf-polars GPU executor (and `polars` honors `cpu_streaming()`). No change for already-materialized frame inputs (the common path).
- **GFQL Polars engine `contains` honors `regex=`/`flags=`**: the native polars `filter_by_dict` lowering of the `Contains` predicate always used `str.contains(..., literal=False)`, so a **literal** request (`contains(pat, regex=False)`) was still regex-interpreted — a pattern with a metacharacter over-matched (e.g. `contains('a.c', regex=False)` matched `'abc'`), diverging from pandas/cuDF. It also dropped `flags=`. Now `regex=False` lowers to a literal match (`literal=True`; case-insensitive literal folds both sides, matching pandas' result), and regex mode maps `case=`/`flags=` (IGNORECASE/MULTILINE/DOTALL/VERBOSE) to a Rust-regex inline flag prefix (`(?ims…)`). +1 engine-parametrized differential-parity test.
- **GFQL adjacency-index cost gate is engine-aware (never slower than scan)**: the seeded-hop planner falls back to a full scan once the frontier covers too large a fraction of the source keys (past that, scanning all edges once beats many index probes). That crossover fraction is *engine-dependent* — a vectorized-scan engine (polars/cuDF/GPU) has a far faster scan, so its crossover is much smaller than pandas'. The gate previously used a single `0.5·n_keys` threshold, so on polars a **resident index under `index_policy='use'` ran ~2× slower than the plain scan** for mid-size frontiers (measured ~frac 0.02–0.5; correct result, just slow). The gate now uses a per-engine crossover (pandas ~0.5, vectorized engines ~0.02; GPU provisional pending large-graph measurement), so a resident index never loses to the un-indexed path on any engine. Small-frontier wins (the point of the index) are unchanged. +1 engine-parametrized regression test.
- **GFQL `ne()` / `<>` on NULL now follows openCypher/SQL 3-valued logic (pandas)**: `n({"col": ne(x)})` and cypher `WHERE n.col <> x` over a NULL/NA cell used to KEEP the null row on the pandas engine (`NaN != x` → True), diverging from cuDF and the polars engine (both drop it) — and even from pandas' own `WHERE NOT n.col = x` path. Per openCypher/SQL three-valued logic, `null <> x` is `null` (an unknown value cannot be proven unequal to `x`), so a null cell is **not** a match and the row is excluded — consistent with `eq`/`gt`/`lt`/`IN` (which already dropped nulls). Fixed the `NE` predicate to mask out nulls; this corrects both the `filter_dict` predicate path and the single-entity cypher `<>` WHERE path on pandas. cuDF/polars/polars-gpu were already conformant. Verified across all four engines (`ne`, `<>`, `NOT =`, `NOT IN` all drop the null). Note: this is a behavior change for `ne()` on nullable columns under the default pandas engine. (Broader openCypher null-semantics alignment + docs tracked in #1664.)
- **GFQL membership filter (`n({col: [..]})` / `IN`) on NULL follows openCypher 3VL (cuDF)**: a list/membership filter over a NULL cell — e.g. `n({"kind": ["x", "z", None]})` — used to KEEP the null row on the **cuDF** engine (cuDF `isin` matched a null cell against a `None` list element), diverging from pandas and polars (both exclude it). Per openCypher/SQL 3VL, `null IN [...]` is `null` → not a member → excluded. Fixed in `filter_by_dict` (`& notna()` on the membership branch); a no-op for pandas/polars, a fix for cuDF. (Part of the #1664 openCypher-conformance sweep.)
- **GFQL `engine='polars-gpu'` silent CPU fallback removed (NO-CHEATING)**: the GPU collect used `pl.GPUEngine(raise_on_fail=False)`, so any plan node the cudf_polars backend can't execute would silently run **on CPU** and still be reported as a `polars-gpu` result — making `engine='polars-gpu'` indistinguishable from `engine='polars'` whenever the plan isn't fully GPU-capable (a benchmark showing near-identical `polars`/`polars-gpu` timings is exactly this tell). Flipped to `raise_on_fail=True` and translate the cudf_polars failure into a clear `NotImplementedError` pointing at `engine='polars'` for native CPU. `polars-gpu` is now **GPU-or-error**: any timing it produces is real on-device work, never CPU mislabeled as GPU. Verified on dgx-spark (LiveJournal 35M): the seeded-frontier `hop`/2-hop chain plan executes fully on GPU without raising (nvidia-smi 92% util during the loop), so existing GPU timings are unchanged — only the honesty guarantee is added. +1 regression test (the GPU-collect error path is translated, not swallowed).
- **GFQL Polars chain dtype-mismatched join keys**: a chain (`MATCH (a)-[]->(b)…`) crashed under `engine='polars'` with `SchemaError: datatypes of join keys don't match` when an edge endpoint column's dtype differed from the node-id dtype across the int↔float boundary — e.g. a null in a `source`/`destination` column promotes it to `float64` while integer node ids stay `int64`. The hop already aligned join keys; the chain fast paths + combine did not. Now aligns endpoint join keys to the node-id dtype for the traversal and restores the original endpoint dtype on the output (matching pandas). No-op when dtypes already match.
- **GFQL `chain()` OTel span placement**: the `gfql.chain` OpenTelemetry span (`@otel_traced`) had landed on the internal `_try_chain_fast_path` probe instead of the public `chain()` — so `chain()` lost its span and the span recorded the wrong function/attributes. Moved the decorator back onto `chain()`.
- **GFQL Polars engine adversarial-review correctness fixes (#1648)**: a multi-dimension adversarial review of the native polars engine found three reachable divergences from the pandas oracle, now fixed (NO-CHEATING — match pandas or decline honestly): (1) **duplicate alias** — a chain reusing an alias (`[n(name='a'), e(), n(name='a')]`) returned a malformed colliding-join schema (`a`/`a_right`) instead of raising; now raises the same `GFQLValidationError` E201 as pandas. (2) **integer-literal division** — `5/2` lowered to polars true division (`2.5`) but Cypher folds it to integer division (`2`), a silent wrong order when embedded non-monotonically (`ORDER BY n.val % (10/4)`); now declines (`NotImplementedError`). Column `/` int (Float on both engines) is unaffected. (3) **chain seed dtype** — an internal `start_nodes` seed whose id-column dtype diverged from the node-id dtype (e.g. an empty crossfilter selection defaulting to float64 vs int64 node ids) crashed the combine join with `SchemaError`; now aligns the seed join key (mirroring the hop). Also removed stale "pandas bridge" docstrings (the bridge was removed earlier), DRY-consolidated the cross-type/NaN dtype classifiers into `engine_polars/dtypes.py`, and documented a narrow `filter_by_dict` genuine-NaN residual (unreachable on the `from_pandas` ingestion path). +3 regression tests.
- **GFQL Polars engine ISO temporal comparison**: comparing Cypher temporal values (`time({...}) > time({...})`, `date({...}) < date({...})`) gave a wrong answer under `engine='polars'` — the cypher→gfql lowering renders the constructors to ISO strings (`'10:00+01:00'`), and the polars engine compared them **lexicographically** (wrong across timezones/precision; pandas parses them temporally). The lowering now detects an ISO date/datetime/time string-literal operand in a comparison and raises an honest `NotImplementedError` rather than returning a silently-wrong result (native temporal-typed comparison is a tracked follow-up). Surfaced by the TCK run (`expr-temporal7`). **With this, the native polars engine has ZERO wrong-answers across the full Cypher TCK** — every scenario either matches pandas or honestly declines.
- **GFQL Polars engine NaN comparison semantics**: comparisons over a NaN computed inside polars (e.g. `0.0/0.0 > 1`) returned polars' answer, which treats NaN as the *largest* value (`NaN > 1` → True) — but IEEE-754 / Python / pandas / Neo4j-Cypher compare any NaN as **false** (and `!=` as **true**). The expr lowering now masks float comparisons to the IEEE answer (`& ~is_nan` for `< > <= >= =`, `| is_nan` for `<> !=`), gated by conservative float-operand inference so int/string/bool comparisons are untouched (no `is_nan()` on non-float). Note: input NaN from `pandas`→`polars` is already converted to null (`nan_to_null`), so this only affects NaN produced by in-query float math. Surfaced by the TCK run (`expr-comparison2-5`).
- **GFQL Polars engine numeric-vs-string comparison**: comparing a numeric value to a string (e.g. `n.val > 'a'`, `0.0/0.0 > 'a'`) crashed under `engine='polars'` with `ComputeError: cannot compare string with numeric type` (pandas/cypher return a value/null). The lowering now detects a numeric↔string comparison (in both the expression path and the folded filter-predicate path) and raises an honest `NotImplementedError` instead of crashing. Surfaced by the TCK run (`expr-comparison2-5-4`).
- **GFQL Polars engine label match on the `labels` List column**: a label match (`MATCH (n:Label)`) that targets the reserved `labels` List column (e.g. a label with no one-hot `label__X` column — typed-schema unknown labels, OPTIONAL MATCH to a non-existent label) crashed under `engine='polars'` with `InvalidOperationError: cannot cast List type (inner: 'String', to: 'String')` — `filter_by_dict` lowered it to a scalar `==` that tried to cast the List to String. Now uses `list.contains` for List-dtype columns (correct Cypher label-membership: `Label ∈ n.labels`; empty for a non-existent label, matching pandas). Surfaced by the TCK run (`match7-28`, `firstparty-typed-schema1-3`).
- **GFQL Polars engine OPTIONAL MATCH null-fill decline**: a multi-clause `OPTIONAL MATCH` needing null-row fill (some seed rows unmatched) raised a misleading `GFQLValidationError` ("null-row alignment could not recover matched seed identities") under `engine='polars'` — the alignment machinery (matched-id meta, `.iloc` slicing, per-segment concat) is pandas-centric and the polars OPTIONAL MATCH doesn't populate the `_cypher_entity_projection_meta["ids"]` it needs. Now raises an honest `NotImplementedError` (use `engine='pandas'`). Surfaced by the TCK run (`match7-7`, `expr-graph4-4`).
- **GFQL Polars engine OPTIONAL MATCH absent-entity rendering**: an OPTIONAL MATCH miss returning a whole entity (`OPTIONAL MATCH (n) RETURN n` with no match) rendered as `'()'` under `engine='polars'` instead of `null` — the native entity-text expression did not nullify absent rows (whose alias marker column is null). Now mirrors the pandas renderer's `_nullify_missing_alias_rows`; a real property-less node still renders `()`. Surfaced by the TCK run (`match7-1`).
- **GFQL Cypher `WITH`-scalar `MATCH` re-entry on the Polars engine**: a bounded `MATCH ... WITH <scalar> ... MATCH ...` query (carrying a scalar across MATCH clauses) crashed under `engine='polars'` with `AttributeError: 'DataFrame' object has no attribute 'iloc'` — the engine-agnostic re-entry broadcast (`cypher/reentry/execution.py`) used pandas `.iloc`/`.assign`/`.drop(columns=)` on a Polars frame. Made the scalar-row extraction and constant-column broadcast engine-aware (`prefix_rows.row(i, named=True)` + `with_columns(pl.lit(...))` for Polars). The re-entry now completes; any downstream RETURN op the Polars engine doesn't yet render natively raises an honest `NotImplementedError` instead of the crash.
- **GFQL Polars engine predicate pandas-bridge removed (NO-CHEATING) + wider native coverage**: `filter_by_dict` on `engine='polars'` previously evaluated any predicate it couldn't lower natively by converting the column to pandas (`.to_pandas()`), running the predicate's pandas callable, and carrying the mask back — a silent polars→pandas bridge that misrepresented pandas semantics as polars. Removed it: an unsupported predicate now raises `NotImplementedError` (use `engine='pandas'`). To keep common queries native, expanded `predicate_to_expr` lowering to cover `AllOf` (conjunction — e.g. `WHERE n.val > 20 AND n.val < 90` folds to `AllOf[GT, LT]`, lowered recursively), `IsNull`/`IsNA`→`is_null()`, `NotNull`/`NotNA`→`is_not_null()`, and case-insensitive `STARTS WITH`/`ENDS WITH` (anchored `(?i)` regex on the escaped literal). Surfaced from the source-mined optimization review (`pygraphistry4` opportunity #6).
- **GFQL Cypher `UNION DISTINCT` on the Polars engine**: `RETURN … UNION RETURN …` (distinct) crashed under `engine='polars'`/`'polars-gpu'` with `AttributeError: 'DataFrame' object has no attribute 'drop_duplicates'` — the union de-dup in `gfql_unified._execute_compiled_query` called the pandas-only `drop_duplicates` on a Polars frame. Routed through a new engine-aware `Engine.df_unique` (Polars `unique(maintain_order=True)`; pandas/cuDF `drop_duplicates(keep='first')`), matching the existing `row/frame_ops.distinct` convention. Surfaced by the cross-repo TCK conformance run (`tck-gfql`, `TEST_POLARS=1`).
- **GFQL Cypher 3-valued boolean over null literals on the Polars engine**: `null AND null`, `null OR null`, and `NOT null` crashed under `engine='polars'` with `InvalidOperationError: bitand operation not supported for dtype null` / `dtype Null not supported in 'not' operation` — a bare `null` literal lowered to a Null-dtype Polars expression, on which `&`/`|`/`~` are undefined. The boolean lowering now casts AND/OR/NOT operands to `pl.Boolean` first, so Cypher Kleene 3-valued logic (`true AND null = null`, `false OR null = null`, `NOT null = null`) evaluates instead of raising; casting a real Boolean column is a no-op. Surfaced by the TCK run (`expr-boolean1/2/4`).
- **GFQL Polars engine temporal arithmetic decline**: `a.time + duration({minutes: 6})` (in `RETURN`, `ORDER BY`, or `WHERE`) silently became **string concatenation** under `engine='polars'` — Cypher `duration({...})` translates to an ISO duration string literal (`'PT6M'`), and the expr lowering applied `+` to two strings, so e.g. an `ORDER BY` sorted lexicographically on the concatenated text (wrong order). The lowering now raises `NotImplementedError` when `+`/`-` has an ISO-duration string-literal operand (`^-?P(?=[0-9T])`, which doesn't misfire on ordinary strings); the pandas engine handles temporal arithmetic. Surfaced by the TCK run (`with-orderby2`).
- **GFQL Polars engine temporal-constructor property decline**: a standalone property projection over a column holding Cypher temporal-constructor text (`date({year: 1910, month: 5, day: 6})`, `datetime({...})`, … — how Cypher/TCK store temporal values) leaked the raw constructor string under `engine='polars'` instead of the ISO form (`'1910-05-06'`) the pandas projection produces via `_normalize_temporal_constructor_series`. That normalizer is not yet ported natively, so both projection paths (`engine_polars.projection` final result projection and `row_pipeline.select_polars` `WITH`/`RETURN`) now detect temporal-constructor String columns and raise `NotImplementedError` (use `engine='pandas'`) rather than emit a wrong rendering. The detection scans String columns only (numeric/bool projections pay nothing). Surfaced by the TCK run (`with-orderby1-33`+). Whole-entity `RETURN a` over a temporal property is unaffected (it flattens and renders via `render_entity_text`).
- **GFQL Polars engine heterogeneous-column handling (via the `validate`/`warn` convention)**: converting a pandas frame with a mixed-type object column (e.g. `int` and `str` together — legal for dynamically-typed Cypher properties in pandas, but unrepresentable in polars/Arrow) to `engine='polars'` surfaced a cryptic `pyarrow.lib.ArrowInvalid: Could not convert 'xx' with type str: tried to convert to int64` from deep inside polars construction. `Engine.df_to_engine` now handles it per the repo-wide `validate`/`warn` convention: **strict** (the compute-path default) raises a clear `NotImplementedError` naming the offending column(s) and pointing at `engine='pandas'` (no silent coercion by default — that would change comparison semantics), while **`validate='autofix'`** coerces the column(s) to string and warns (matching the cuDF converter and the `plot()`/`upload()` boundary). Surfaced by the TCK run (`expr-comparison2`, `match-where5`, `with-where5`).
- **GFQL cuDF→polars conversion is dtype-lossless (via Arrow)**: converting a cuDF frame to `engine='polars'`/`'polars-gpu'` routed cuDF → pandas → polars, which double-converts **and is lossy** — a cuDF nullable `Int64`/`boolean` degraded through pandas to `float64`+NaN / `object`, so the polars frame started with the wrong dtype before the query ran. Now converts cuDF → **Arrow** → polars (cuDF's native interchange, near-zero-copy on the polars side), preserving dtypes and nulls. For `engine='polars-gpu'` this also removes a device→host→device round trip for the host frame. Verified on dgx (cuDF): `Int64`/`boolean`/`String` + nulls preserved for both polars and polars-gpu targets.
- **GFQL `ne()`/`<>` and `IN`/membership on NULL follow openCypher/SQL 3-valued logic (pandas + cuDF)**: a `ne()` / `<>` filter or a list-membership (`IN`) filter over a NULL cell now EXCLUDES the row — per 3VL, `null <> x` and `null IN [...]` evaluate to `null` (not a match) — consistent with `eq`/`gt`/`lt` (which already dropped nulls) and with the cuDF/polars engines. Previously the pandas `NE` predicate kept null rows (`NaN != x` → True) and cuDF matched a null cell against a `None`/`NaN` list element. Behavior change for `ne()` / `NOT IN` on nullable columns under the default pandas engine. (Broader openCypher null-semantics tracked in #1664.)

### Infrastructure

- **dgx GB10 benchmark safety harness**: `benchmarks/dgx/{safe_run.sh, preflight.py, sitecustomize.py, local_run.sh}` — an RMM device-allocation cap + host-memory watchdog + preflight refusal + hard timeout for running GPU / large-graph benchmarks on the unified-memory GB10 box without OOM-wedging it. Developer/benchmark tooling only; no runtime or library behavior change.
- **Docs CI: polars in the doc-test image (pinned)**: the Sphinx doc-example runner now installs `polars` (pinned to cooldown-safe versions) so `engine='polars'` documentation examples execute — and are SKIPPED, not failed, where polars is unavailable (e.g. the minimal-deps job, Python 3.14). Doc-build / CI only; no runtime or library change.
- **openCypher TCK conformance: `EXISTS { }` existential-subquery scenarios (`expr-existentialsubquery1-1`, `1-3`) now pass**, unblocking the `tck-gfql` CI job. No pygraphistry code change — pygraphistry already renders these correctly (a whole-entity `RETURN n` over a simple-pattern `EXISTS { }` yields the expected entity-text rows). The `success_wrong_rows` was purely a property-map display-whitespace convention (`(:A {prop: 1})` vs the TCK oracle's `(:A {prop:1})`; both valid Cypher). Reconciled harness-side in [tck-gfql#193](https://github.com/graphistry/tck-gfql/pull/193): entity-text whitespace normalization + promoting the two scenarios to supported (and deflaking the pre-existing scipy-`svds` `firstparty-networkx-hits-1` fixture). Conformance/CI only; no runtime or library behavior change.

## [0.57.0 - 2026-06-28]

### Changed
- **GFQL Cypher parse memoization (perf)**: `parse_cypher` now memoizes its result (LRU over the deterministic lark parse+transform → immutable frozen AST). Repeated identical Cypher queries skip the ~15 ms parse — the dominant per-call cost of small queries (~50% of a Cypher call at 100k rows) — making end-to-end query latency ~1.3–1.7× faster at small/interactive sizes across pandas/polars/cuDF. Safe to share the cached AST: every Cypher AST node is `@dataclass(frozen=True)` and `compile_cypher_query` does not mutate the parsed tree; validation errors still raise and are not cached.
- **GFQL structured whole-entity returns (#1650)**: Terminal Cypher `RETURN a` (whole node/edge) now emits **structured flattened columns** (`a.id`, `a.val`, `a.kind`, ...) instead of a single Cypher display string (`({id: 51, val: 51, kind: 'a'})`). The per-field columns already exist before projection, so this is "stop collapsing" rather than "rebuild": measured ~2–6.4× faster on pandas and ~2.7–4.3× on cuDF for whole-entity returns (the win grows with row count, since the old text render is O(rows) and the flat form is ~free), and the result is directly usable without re-parsing a string and survives JSON/CSV/Parquet/Arrow serialization and `plot()`. The human-readable Cypher display string remains available on demand via the `render_entity_text(result, alias)` presentation helper. OPTIONAL-MATCH / `WITH`-reentry / grouping paths that synthesize null/absent entities or still consume a single-column entity value are unchanged. Behavior change: callers that previously read the rendered display string from a terminal `RETURN a` column now receive flattened `a.*` columns. Edge case: a whole entity with NO fields to flatten — an entity with no id binding, no properties, and no type/label (in practice only an edge whose graph has no edge-id binding) — has no `{alias}.{field}` columns to emit, so it falls back to the single Cypher-display-text column under the bare alias (value is correct, e.g. `[]`); nodes always carry their id field and always flatten.

### Performance
- **GFQL temporal-detection dtype gate (#1650)**: `order_detect_temporal_mode` now short-circuits for numeric/bool/complex columns, which can never hold temporal *text*, instead of running an `astype(str)` + multi-regex `fullmatch` scan on every comparison. Eliminates spurious row-wise stringification in `where_rows`/comparison paths whose output never contains entity-text. Byte-identical results; measured `where_rows` speedups ~3.1× (pandas) and ~4.4–13.3× (cuDF, scaling with row count). Does not address whole-entity `RETURN a` text rendering, which is tracked separately.
- **GFQL generic single-hop fast path (perf, pandas + cuDF)**: a single `MATCH (n)` (node-only) or `MATCH (a {f})-[e]->(b)` (1-hop) — the dominant tabular/crossfilter + basic-graph-query shapes — now skip the forward/backward/combine BFS machinery in the generic engine: node-only returns the filtered node table; 1-hop returns the edges whose endpoints pass the node filters + those endpoint nodes. Same VALUES + node/edge sets as before (345-case adversarial golden: only dtype differs; hop/chain suites; gated to pandas/cuDF — dask/spark keep the full path). **~100× faster on pandas** (node filter 204→2 ms @10M; graph query similarly near-raw); cuDF stays on the resident frame (a couple semi-joins instead of the BFS + ~31 drop_duplicates), capturing the GPU semijoin win. **Minor behavior change:** the 1-hop now PRESERVES node-attribute dtypes (int stays int) instead of the full machinery's spurious int→float merge upcast — making pandas/cuDF consistent with the polars engine. The fast path is automatically skipped when a GFQL `policy` is installed, so the `prechain`/`postchain`/`postload` hooks (which can observe intermediate state and deny execution) always fire on the full path — keeping the optimization observationally transparent. Differential-verified equivalent to the full BFS path across 440 random well-formed graph×query cases plus targeted edge cases: it drops edges to nodes absent from the node table and dedups duplicate node ids (matching the full path's join semantics), and a NaN node id never validates a NaN edge endpoint.
- **GFQL generic node-only MATCH fast path (perf, all engines)**: a single `MATCH (n)` (no edge hop) — the dominant tabular/crossfilter shape (`MATCH (n) WHERE/RETURN …`, histograms, filters, table search) — now returns the filtered node table directly + empty edges, skipping the forward/backward/combine BFS machinery in the generic engine (pandas + cuDF). Byte-identical (345-case adversarial golden + hop/chain suites). **~100× faster on pandas at scale** (node filter 204→2 ms @10M, 0.36 ms @1M); cuDF ~0.8 ms @1M / 2.3 ms @10M (op stays on the resident frame). The 1-hop shape is left to the per-engine path (the generic node-merge upcasts int→float, so a join-free generic 1-hop would change dtypes).
- **GFQL polars unconstrained 1-hop fast path (perf)**: a single `MATCH (a)-[e]->(b)` where both nodes are unconstrained (no filter/name/query) and the edge has no match/name/query — the basic graph-query shape and the viz edge-crossfilter MATCH (`MATCH ()-[e]->() WHERE e.x RETURN e`, WHERE/RETURN run later) — now returns ALL edges + their endpoint nodes directly (direction-independent; isolated nodes excluded), skipping forward/backward/combine. Byte-identical (full polars conformance + row-pipeline parity + adversarial graphs: dup/self-loop/cycle/isolated). **~9× faster polars `[n,e,n]`: 95.6→10.3 ms @1M, 855→99 ms @10M.**
- **GFQL polars single-hop fast path (perf)**: a single `MATCH (a)-[e]->(b)` where both nodes have no name/query and the edge has no match/name/query — the basic graph query AND the "filter then expand" viz crossfilter (`MATCH (a {f})-[e]->(b)`, src/dst/both filters) — returns the edges whose endpoints pass the node filters + those endpoint nodes directly (isolated/dead-end excluded), skipping forward/backward/combine. (Unconstrained: all edges, any direction; filtered: forward/reverse — filtered-undirected falls through.) Byte-identical (full polars conformance + row-pipeline parity + adversarial src/dst/both/reverse on dup/self-loop/cycle/isolated). **~9× faster polars `[n,e,n]` (95.6→10.3 ms @1M, 855→99 ms @10M); filtered graph query similarly near-raw.**
- **GFQL polars node-only MATCH fast path (perf)**: a single `MATCH (n)` traversal (no edge hop) — the dominant tabular/crossfilter shape (`MATCH (n) WHERE/RETURN …`, histograms, filters, search) — now returns the filtered node table directly and skips the entire forward/backward/combine + `collect_all` (a ~2.5 ms fixed cost that dominated small/interactive queries). Byte-identical (full polars conformance + row-pipeline parity). **Moves the polars>pandas crossover BELOW 100K** for the real product workloads: e.g. categorical histogram 0.68→1.70× @100K and 1.38→7.62× @1M; node filter 2.44→13.85× @1M; timeline 2.55→8.12× @1M (vs pandas).
- **GFQL polars-GPU in-memory executor (perf+stability)**: the GPU target now collects with cudf-polars' `pl.GPUEngine(executor="in-memory")` instead of the default streaming `engine="gpu"`. GFQL results fit in device memory (the in-memory engine's regime), where it is both faster (semijoin 1.33×, antijoin 2.58×, unique 1.49× @10M) and far more STABLE — the default streaming executor spiked bimodally to ~1 s on the same 10M semijoin (median ~360 ms), while in-memory holds ~30 ms with max ~30. Parity preserved (polars-gpu == polars, 39 tests). NOTE: gfql chains are not GPU-compute-bound (host orchestration + the eager single-hop fast paths dominate), so this is a correctness/stability fix for GPU-collect paths, not a chain-GPU speedup.
- **GFQL polars chain combine collect-once (perf)**: the native polars `chain()` now builds the whole forward/backward COMBINE (combine_nodes/edges + endpoint materialization + alias names) as ONE deferred `pl.LazyFrame` plan over the already-materialized hop frames and collects ONCE, instead of ~a dozen eager ops that each internally `lazy().op().collect()`. Stable order columns restore the eager `g._nodes`/`g._edges` row order (lazy joins don't preserve it) so trailing `LIMIT`/`SKIP` is unaffected — byte-identical (full polars conformance + row-pipeline parity). NO recompute (inputs are materialized; unlike whole-chain fusion). ~5% faster polars 1-hop chain (95.6→90.3 ms @1M, 897→855 ms @10M); GPU-target neutral.
- **GFQL hop/chain redundant-dedup removal (perf)**: dropped the explicit `.unique()` dedup pass that fed only an `.isin()` membership test in the generic traversal — `_filter_edges_by_endpoint`, the undirected combine masks, and the per-hop wavefront filter (`compute/hop.py`, `compute/chain.py`). `isin(s) == isin(s.unique())` by set membership, so this is byte-identical (verified across 345 adversarial graph×query cases: dup/parallel edges, self-loops, isolated/dead-end nodes, cycles, undirected, multi-hop, fixed-point, min/max hops, names, filters, seeds). Each removed `.unique()` is one fewer kernel launch on GPU, where launch latency — not compute — dominates small/mid traversals: cuDF 1-hop chain ~126→103 ms @1M edges (~18% faster), pandas unaffected within noise.
- **GFQL row-expression parse memoization**: `parse_expr()` (the GFQL row-expression parser) now memoizes its result per expression string. Complements the Cypher-query parse memo (PR #1652); profiling showed that once whole-query parsing is cached, the residual fixed per-call compile cost is dominated by `parse_expr`, which is invoked ~4× per query compile (each RETURN/WHERE/WITH expression) and rebuilt a Lark transformer on every call. `parse_expr` is a pure function of the expression text (no params/schema) returning a tree of frozen (immutable) dataclasses, so identical expressions — re-parsed on every compile and recurring across queries (e.g. `a.val > 50`) — are served from an `lru_cache(maxsize=1024)`. Measured (dgx-spark): stacked on the query-parse memo, the fixed per-call cost of a repeated string Cypher query drops a further ~4.5 ms → ~1.8 ms (≈ parity with the equivalent native chain). The non-str/empty guard stays outside the cache; only successful parses are cached (invalid input re-raises every call).

### Fixed
- **GFQL single-hop fast path ignored `prune_to_endpoints`**: the generic single-hop fast path accepted edges with `prune_to_endpoints=True` (a public `e()/e_forward()/e_reverse()` kwarg) but returned BOTH endpoints, whereas the flag keeps only the arrival side (destinations for forward, sources for reverse). A query like `[n(), e_forward(prune_to_endpoints=True), n()]` silently returned the wrong node/edge set. The fast path now declines this shape and falls through to the full path, which honors the flag.
- **GFQL whole-entity `RETURN a, a.val` emitted a duplicate column**: flattening a whole entity `a` into `a.id, a.val, …` (#1650) shares the `{alias}.{field}` namespace with an explicit property projection, so `RETURN a, a.val` produced two `a.val` columns — a duplicate-named column that breaks column selection and silently drops data on `to_dict`/serialization. The duplicate (always identical data, since dotted backtick aliases are rejected) is now collapsed to a single column, keeping first occurrence.
- **GFQL chain on edges-only graphs (no node binding)**: A chain/Cypher query over a graph with edges but no node-id binding (`g._node is None`) that took the full traversal path (any fast-path-ineligible shape — multi-hop, named/queried/`prune_to_endpoints` edges — or any query with a policy attached) rebuilt the result from the *unbound* input graph, dropping the materialized node-id binding. The endpoint-reconciliation concat then synthesized a spurious `None`-named node column: a corrupt result on older pandas, and a hard `NotImplementedError` (void-block NA fill) on newer pandas (e.g. Python 3.14). The result now carries the materialized node-id binding and a single, correct node column, matching the fast-path output; the original edge binding (e.g. `None`) is still restored.
- **GFQL chain fast path bypassed policy hooks**: the degenerate-shape chain fast path (node-only `MATCH (n)`, single-hop) short-circuited before the `prechain`/`postchain`/`postload` policy hook dispatch, so a policy-bearing query that hit the fast path never fired those hooks (or per-op policy inspection). The fast path is now skipped whenever a policy is attached — `prechain` is a pre-compute gate that must observe/block every load — so policy-bearing queries take the full path; the no-policy path keeps the optimization.

## [0.56.1 - 2026-05-27]

### Added
- **GFQL schema effects (#1485)**: Added an internal typed schema-effect model for graph-growing GFQL calls so bound experimental `GraphSchema` snapshots are updated after successful degree, PageRank-style node-property writes, and edge-property write calls. Later local validation can see properties added by those calls without exposing a public `SchemaEffect` API or changing remote GFQL transport.
- **NetworkX Python compute API (#1619)**: Added `g.compute_networkx(...)` for the curated NetworkX algorithm subset already exposed through GFQL local Cypher, including node, edge, and `k_core` graph-returning outputs, plus updated NetworkX notebook/API docs.
- **GFQL NetworkX CALL parity (#1058)**: Expanded the local Cypher `graphistry.nx.*` CALL surface with explicit NetworkX dispatch for `degree_centrality`, `closeness_centrality`, `eigenvector_centrality`, `katz_centrality`, `connected_components`, `strongly_connected_components`, `core_number`, and multi-output `hits`, including row and `.write()` coverage.
- **NetworkX/SciPy optional dependency policy (#1618)**: Declared supported `networkx>=2.5,<4` and optional `scipy>=1.5,<2` ranges for NetworkX-backed GFQL CALL procedures, with runtime version guards and a focused lower/current-upper CI matrix.
- **GFQL schema Arrow boundary APIs (#1339)**: Added experimental public schema↔Arrow import/export helpers, graph-level Arrow declaration payloads, and opt-in `schema_validate='strict'|'autofix'` enforcement for `plot()`, `upload()`, `to_arrow()`, and `validate_arrow_schema()` when a `GraphSchema` is bound.
- **GFQL public schema declarations (#1337)**: Added experimental `graphistry.schema` exports for `NodeType`, `EdgeType`, `GraphSchema`, and `EdgeTopology`, plus top-level `graphistry` re-exports. `NodeType` and `EdgeType` accept Arrow-first `pyarrow.Schema` declarations, preserve dtype/nullability through GFQL `RowSchema`, and export back to Arrow with label/type columns via `to_arrow()`. `graphistry.bind(..., schema=schema)` / `g.bind(schema=schema)` attach public schema declarations to plotters, and Cypher preflight validation consumes the adapted internal `GraphSchemaCatalog` for declared labels, properties, relationship types, and source/destination topology checks. `GraphSchema(strict=False)` makes schema-bound `g.gfql_validate(...)` permissive by default while explicit call-level `strict=True` still forces strict validation.

### Changed
- **`get_degrees` runtime + memory refactor**: Restructured `get_degrees` to outer-merge the in/out per-node aggregates (small × small) before a single merge into the wide nodes frame, replacing the prior two-consecutive-wide-merges path composed from `get_indegrees`/`get_outdegrees`. Removed the `get_outdegrees` swap-and-rebuild-`Plottable` trick. Behavior changes: `get_outdegrees` now returns nodes in natural `materialize_nodes` order; edges with a null endpoint now contribute to the other side's degree (previously silently dropped).
- **GFQL schema physical-column concordance (#1640)**: `GraphSchema` now rejects incompatible logical types for the same physical node or edge property column across declared labels/types, including Arrow-imported declarations. Same-type nullability differences remain type-local, and merged table Arrow schemas mark the aggregate field nullable when needed.
- **GFQL call executor implementation shrink (#1058)**: DRYed private call execution, postcall graph-stat selection, and policy exception enrichment while preserving validated `call()` execution, postcall-on-error behavior, and policy-denial precedence.
- **AI feature test/runtime performance (#1058)**: Reused normalized `SentenceTransformer` model instances within each Python process during `encode_textual()` calls, reducing repeated model construction in `test-full-ai` and user workflows that encode with the same model repeatedly. Added `test-full-ai` duration reporting for continued CI profiling.
- **GFQL Cypher result postprocess shrink (#1058)**: Collapsed private result-projection alias/metadata helpers while preserving prefixed alias whole-row rendering, reentry entity metadata, and pandas/cuDF projection behavior.
- **GFQL hop implementation shrink (#1058)**: Removed stale hop-local debug scaffolding while preserving public `hop()` traversal, hop-label, and pandas/cuDF behavior.
- **GFQL call support implementation shrink (#1058)**: DRYed private call safelist schema-effect helpers and option-column collectors while preserving validated `call()` behavior, schema-effect keys, and diagnostics.
- **GFQL temporal folding implementation shrink (#1058)**: Reused the shared expression AST rebuild helper for temporal constructor folding, preserving recursive folding behavior while covering property-access children such as `duration({days: 1}).days`.
- **GFQL validate entrypoint implementation shrink (#1058)**: DRYed legacy `graphistry.compute.gfql.validate` issue construction, filter-key checks, schema-filter diagnostics, and report formatting while preserving deprecated public validation helpers and anchored error diagnostics.
- **GFQL Cypher reentry execution shrink (#1058)**: DRYed private reentry execution graph-state construction and removed stale internal scalar/free-form helper parameters while preserving whole-row/scalar/free-form reentry behavior, optional null-fill shape, and diagnostics.
- **GFQL Cypher reentry lowering support shrink (#1058)**: DRYed private reentry lowering-support helpers, removed stale old-shape defensive handling, and reused canonical expression/post-processing rebuild paths while preserving reentry behavior and diagnostic source spans.
- **GFQL call validation safelist + encode parity (#1058, #1253)**: DRYed repeated private safelist entry definitions for call validators while adding `encode_edge_size`, `encode_edge_weight`, and point/edge opacity, label, and title encode helpers with GFQL `call()` validation, apply-encodings/schema key contracts, and anchored validator coverage.
- **GFQL CALL procedure implementation shrink (#1058)**: DRYed local Cypher CALL output-column derivation, computed-output renaming, and NetworkX backend error/dependency plumbing while preserving the no-SciPy `graphistry.nx.pagerank` path. Public CALL procedure behavior and diagnostics are preserved.

## [0.56.0 - 2026-05-23]

### Migration / Compatibility Notes

Expected impact is low for users on documented APIs: current `api=3` authentication, valid GFQL/Cypher queries, public `g.gfql(...)` / `g.gfql_remote(...)`, documented `Chain` constructors, and documented predicate APIs continue to work. The rows below cover legacy auth settings, deprecated/private helper imports, deprecated compiler-inspection APIs, and Cypher queries that previously relied on unresolved or ambiguous names.

#### Authentication
`api=3` has been the documented/current authentication path; existing `api=3` username/password, token, personal-key, and SSO flows do not need migration.

| Before | Now | Notes |
|---|---|---|
| `graphistry.register(api=1, key=...)` | `graphistry.register(api=3, personal_key_id=..., personal_key_secret=...)` | Legacy api=1 key upload used removed `/api/check` and `/etl` paths. |
| `graphistry.register(key=...)` | `graphistry.register(personal_key_id=..., personal_key_secret=...)` | `key=` was the legacy api=1 key value. It is deprecated and ignored. |
| `graphistry.pygraphistry.PyGraphistry.api_key(<legacy_api1_key>)` | `graphistry.register(personal_key_id=..., personal_key_secret=...)` | `api_key()` was the legacy one-value api=1 key setter, not the api=3 personal-key login helper. It is deprecated and returns `None`; two-value personal-key calls such as `api_key(key_id, key_secret)` were not supported. |
| `GRAPHISTRY_API_KEY=...` | Pass `personal_key_id=` and `personal_key_secret=` to `graphistry.register(...)` | `GRAPHISTRY_API_KEY` is no longer loaded into the client session. |
| `graphistry.register(api=2, ...)` | `graphistry.register(api=3, username=..., password=...)`, `graphistry.register(api=3, token=...)`, or `graphistry.register(api=3, personal_key_id=..., personal_key_secret=...)` | API version 3 is the only supported upload API. Keep the credential style that matches your deployment. |
| `GRAPHISTRY_API_VERSION=1`, `GRAPHISTRY_API_VERSION=2`, or `client.api_version(1/2)` | Remove the setting, set `GRAPHISTRY_API_VERSION=3`, or call `client.api_version(3)` | Non-3 API versions now fail before upload. |

#### GFQL / Cypher Validation
Valid GFQL/Cypher queries should keep working. The examples below are invalid or ambiguous query shapes that now fail validation instead of reaching later fallback execution.

| Before | Now | Notes |
|---|---|---|
| `MATCH (a) RETURN ghost` | `MATCH (a) WITH a.name AS ghost RETURN ghost` | `ghost` was never bound. Project the value before returning it. |
| `MATCH (a) WHERE ghost.foo = 1 RETURN a` | `MATCH (a) WHERE a.foo = 1 RETURN a` | `ghost` was never bound. `WHERE` clauses must reference bound aliases. |
| `RETURN [ghost] AS xs` | `WITH 1 AS ghost RETURN [ghost] AS xs` or `RETURN [1] AS xs` | `ghost` was never bound. List and aggregate expressions do not create variables. |
| `MATCH (a) MATCH ()-[a]->() RETURN a` | `MATCH (a) MATCH ()-[r]->() RETURN a, r` | Node, edge, path, and scalar aliases must not reuse the same name for different entity kinds. |
| Querying `:Person` or `n.name` when the bound graph schema lacks the label/property | Add the label/property columns to the graph data/schema, or query labels/properties that exist | Legacy loose name-resolution flags do not bypass schema/catalog checks. |
| Running a query and discovering validation errors during execution | Run `g.gfql_validate(...)` or `g.gfql(..., validate=True)` first | Validation reports structured errors before running the query. |

#### Cypher Compiler APIs
Public Cypher execution remains `g.gfql(..., language="cypher")`. This table is for callers importing deprecated compiler inspection internals.

| Before | Now | Notes |
|---|---|---|
| `compile_cypher("MATCH ...")` for execution | `g.gfql("MATCH ...", language="cypher")` | `compile_cypher(...)` exposes deprecated compiler-internal shapes. |
| `compile_cypher("MATCH ...")` to materialize a GFQL chain | `cypher_to_gfql("MATCH ...")` or `gfql_from_cypher(...)` | Use the translation helper instead of a compiler-internal object. |
| Deep imports of `compile_cypher_query` or `CompiledCypher*` | Public execution through `g.gfql(...)`; public translation through `cypher_to_gfql(...)` / `gfql_from_cypher(...)` | Compiler-internal objects are not the public API. |

#### Private GFQL / Plotter Helpers
This table is for private imports/calls. Documented public GFQL and plotter APIs remain available.

| Before | Now | Notes |
|---|---|---|
| `graphistry.compute.gfql.row_ordering` | `graphistry.compute.gfql.row.ordering` | Private module ownership moved under the row package. |
| `graphistry.compute.gfql.order_expr_utils` | `graphistry.compute.gfql.row.ordering` | Row ordering helpers now live in the row package owner module. |
| `graphistry.compute.gfql.row_pipeline_mixin` | `graphistry.compute.gfql.row.pipeline` | Private row-pipeline compatibility shim removed. |
| `graphistry.compute.gfql.row_pipeline_dispatch` | `graphistry.compute.gfql.row.pipeline` | Private row-pipeline compatibility shim removed. |
| `graphistry.compute.gfql.cypher.reentry.runtime` for compile-time helpers | `graphistry.compute.gfql.cypher.reentry.compiletime` | Compile-time reentry ownership moved out of the old runtime-named module. |
| Runtime data-frame reentry helper imports from `graphistry.compute.gfql.cypher.reentry.runtime` | `graphistry.compute.gfql.cypher.reentry.execution` | Runtime reentry stitching helpers live in `execution`. |
| `_plot_dispatch_arrow(...)` | `_plot_dispatch(...)` | Arrow upload dispatch is the current private dispatch path. Public callers should use `plot()` / `upload()`. |
| `_table_to_pandas(table)` | `from graphistry.Engine import df_to_engine, Engine; df_to_engine(table, Engine.PANDAS)` | Engine conversion is the owner for table-to-pandas coercion. |

Documented public APIs remain available: `g.gfql(...)`, `g.gfql_remote(...)`, documented `Chain` constructors, and documented predicate APIs.

### Added
- **GFQL layout-chain predicate (#1254)**: Added public `is_layout_chain()` and `is_layout_kind()` helpers plus canonical layout/radial registry constants so downstream tooling can detect safelisted layout calls from GFQL `Chain` objects, chain lists, wire dictionaries, and legitimate pre-parse strings without maintaining brittle string-match lists. Also exposed `circle_layout`, `tree_layout`, `mercator_layout`, and `modularity_weighted_layout` as GFQL `call()` operations.
- **Schema artifacts for tooling contracts (#1326)**: Added committed structural JSON Schema artifacts for encodings, React settings, and URL params, plus a stdlib exporter/checker and CI drift guard for downstream LLM/tooling contract generation.
- **Viz settings public contracts (#1234)**: Added `graphistry.viz_settings` as a public facade for canonical URL-parameter and React-facing visualization setting key constants, `Literal` key aliases, typed settings payloads, and frontend contract metadata for downstream type-checking.
- **GFQL encode call parity (#1241)**: Added GFQL `call()` support for `encode_edge_icon` and `encode_axis`, plus deeper encode validator diagnostics for palette and categorical mapping payloads before remote or local execution.
- **Changed-line coverage hygiene (#1533)**: Added a PR-only changed-line coverage gate that combines CPU coverage from the existing minimal and GFQL core test jobs, reports covered/missing executable package lines touched by a PR, and enforces an initial changed-line threshold without blocking on historical uncovered code.
- **Coverage audit profiles (#1517)**: Added a coverage.py-backed audit helper with an initial GFQL dead-code triage profile that emits markdown/JSON zero-hit and low-hit reports for parser, lowering, row-pipeline, temporal, AST, unified, and chain files. CI now collects coverage inside the existing `test-gfql-core (3.12)` run via `pytest-cov`, uploads the pandas CPU audit artifact with per-file coverage lock-ins, and the RAPIDS Docker wrapper can run the same profile against periodic DGX RAPIDS 25.02 and 26.02 cuDF lock-ins.
- **GFQL policy / Cypher compiler hooks (#1454)**: Added experimental exact-key `precompile` and `postcompile` policy hooks for local Cypher string-query compilation. `postcompile` reports success or failure using the existing policy `success`, `error`, and `error_type` fields plus a stable `CompileSummary` with scalar compiler metadata.

### Changed
- **GFQL predicate/AST implementation shrink (#1058)**: DRYed repeated predicate comparison dispatch, regex string predicate scaffolding, and AST filter-dict serialization while preserving public predicate APIs, wire JSON, and compiler-plan behavior.
- **CI Spark/Neo4j dependency hardening (#1322)**: Pinned the Spark smoke-test installer to a committed hashed lockfile with a CI drift check, and moved the Neo4j connector test image from EOL Neo4j 4.1 to pinned Neo4j 5.26 LTS.
- **GFQL axis/ring diagnostics (#1245)**: Strengthened `encode_axis` and ring-layout axis validators with anchored row-indexed diagnostics for documented radial/linear axis payload mistakes, while preserving extension-subtype compatibility.
- **GFQL chain tag warning cleanup (#877)**: Avoided pandas object-dtype `fillna()` downcast warnings when merging named chain tag columns without warning filters or behavior changes.
- **GFQL chain input docs (#1255)**: Clarified that native GFQL chains must be passed as materialized Python list/dict/`Chain` objects, while `g.gfql(str)` remains the Cypher string-query entrypoint rather than a parser for stringified Python or JSON chain literals.
- **Compute hop min_hops label semantics (#878)**: `hop(..., min_hops=..., label_node_hops=...)` now labels nodes by the shortest retained path after `min_hops` pruning, instead of keeping a first-seen label from a shorter branch that was filtered out. The cuDF label-fill path now reliably uses merge-based mapping on RAPIDS 25.02+ instead of falling through to `cudf.Series.map(...)`.
- **GFQL temporal implementation shrink (#1563)**: DRYed temporal value timezone/scalar helpers, shared duration token parsing and day-time duration formatting ownership, and separated temporal AST traversal from constructor-folding decisions while preserving `temporal_text` compatibility and runtime behavior.
- **GFQL Cypher parser implementation shrink (#1599)**: DRYed duplicated private parser rule handlers and dataclass reconstruction paths while preserving parsed AST shape, source text/span fidelity, and compiler-plan surfaces.
- **GFQL Cypher binder implementation shrink (#1601)**: DRYed private binder projection, pattern-alias, scalar-binding, and stale strict-schema helper plumbing while preserving structured diagnostics, source/span fidelity, and compiler-plan surfaces.
- **GFQL Cypher projection-planning implementation shrink (#1607)**: DRYed private projection reference parsing, duplicate whole-row projection handling, and optional-projection shape gating while preserving structured diagnostics, source/span fidelity, and compiler-plan surfaces.
- **GFQL Cypher reentry compiletime implementation shrink (#1058)**: DRYed private reentry compile-time extras threading, carried-alias plan assembly, outer-query context stripping, and ORDER BY rewrite helpers while preserving structured diagnostics, source/span fidelity, and compiler-plan surfaces.
- **Legacy API-key compatibility deprecation (#1539)**: Deprecated the removed api=1 `api_key()` compatibility surface so explicit key use warns and is ignored, stale `GRAPHISTRY_API_KEY` environment values are not loaded, api=1/2 fail locally before upload, and remote integration docs now point to api=3 JWT or personal key ID/secret authentication.
- **GFQL Cypher reentry cleanup (#1555)**: DRYed duplicated carried-endpoint reentry flattening tests and direct reentry carrier backend tests, and trimmed stale private reentry helper export/comment scaffolding while preserving runtime behavior.
- **GFQL same-path native cleanup (#1549)**: Removed stale same-path physical-route test scaffolding and duplicated shortestPath parity cases that are already covered by the parametrized parity suite. Also removed unused private same-path executor delegation shims while preserving runtime behavior.
- **Compute predicate AST cleanup (#1550)**: DRYed private startswith/endswith string predicate helper logic, removed a duplicate predicate JSON registry entry, and consolidated duplicated predicate serialization and pandas/cuDF string-boundary tests while preserving public predicate JSON/API behavior.
- **GFQL chain API compatibility audit (#1541)**: Removed a private chain `rows()` binding-op injection helper surface and helper-level tests, keeping behavior covered through public `g.gfql([...])` execution, and pruned stale in-code Chain/GFQL examples from private implementation docs. Runtime behavior is unchanged.
- **GFQL coverage baseline cleanup (#1540)**: Simplified GFQL CPU/RAPIDS coverage baselines to the enforced per-file coverage floors, removing stale statement/covered-line metadata that can drift after private helper deletion tranches. Also removed dead Cypher lowering imports and an unused private lowering parameter.
- **GFQL private compatibility shim cleanup (#1520)**: Removed obsolete private GFQL compatibility import shims for row dispatch, row pipeline, row ordering, and order-expression helpers after auditing that repo callers now use the canonical owner modules. Also removed tests that only asserted retired private/import compatibility surfaces; runtime behavior is unchanged.
- **GFQL / Cypher parser/lowering delegate deletion (#1521)**: Removed stale private parser/lowering compatibility delegates and split-guard baselines: an unreachable parser raw-WHERE branch, a no-op variable-length relationship rejection shim, and old lowering-level reentry helper re-export bindings. Runtime semantics are unchanged; reentry helper imports now use their owning submodules directly.
- **GFQL temporal cleanup tranche (#1524)**: Removed stale post-split temporal helper imports, deduplicated duration timedelta helper ownership, retired an unused split-module day-time duration parser, and consolidated one-case temporal lowering tests while preserving `graphistry.compute.gfql.temporal_text` compatibility access.
- **GFQL / Cypher residual unplanned-chain fallback deletion (#1486)**: Removed the final approved runtime fallback branch for compiled Cypher queries that reach non-union execution without a logical plan. Post-#1503 inventory found no remaining approved-chain defer-code hits, and formerly approved `multiple_match_stages` / `optional_match_reentry` deferrals now fail fast instead of silently chain-executing.
- **GFQL / Cypher lowering DRY audit (#1509)**: Removed an unused private projection-validation delegate from `graphistry.compute.gfql.cypher.lowering` after auditing the post-reentry helper surface; behavior is unchanged because projection validation remains owned by `cypher.projection_planning`.
- **GFQL temporal text helper split (#1498)**: Split temporal constructor parsing, value parsing, duration parsing/folding, truncation folding, and AST rewrite helpers into `graphistry.compute.gfql.temporal` modules while keeping `graphistry.compute.gfql.temporal_text` as a small compatibility shim. No temporal semantics changed.
- **GFQL / Cypher path-alias carry multiple MATCH native planning (#1495)**: shortestPath queries that carry an unused named path alias into a follow-on `MATCH` now compile with a logical plan and dispatch through the physical same-path route instead of the final `multiple_match_stages` residual chain fallback. Path-value references such as `length(path)` after a follow-on `MATCH` now fail fast rather than relying on unsupported residual-chain path materialization.
- **GFQL / Cypher modularization audit cleanup (#1058)**: Removed an unused private aggregate-alias helper from Cypher lowering after auditing the large GFQL engine files for narrow safe deletion opportunities.
- **GFQL / Cypher shortestPath endpoint-binding multiple MATCH native planning (#1489)**: shortestPath queries whose earlier `MATCH` clauses only bind endpoint nodes now receive a logical plan and enter native physical dispatch instead of the residual `multiple_match_stages` chain fallback. Path-alias-carrying follow-on `MATCH` shapes remain explicitly classified under `multiple_match_stages`.
- **GFQL / Cypher M1 differential scaffold deletion (#1472)**: Removed the obsolete legacy-vs-candidate differential test scaffold after preserving its unique independent `OPTIONAL MATCH` row behavior as direct lowering coverage. No runtime/compiler behavior changed.
- **Tests / GFQL Cypher fixture cleanup (#1073)**: DRYed duplicate pandas/cuDF test graph factory twins in `graphistry/tests/compute/gfql/cypher/test_lowering.py` by sharing pandas DataFrame fixture helpers while preserving existing factory call sites and test semantics.
- **GFQL / Cypher non-top-level OPTIONAL MATCH native planning (#1478)**: `MATCH ... OPTIONAL MATCH ...` aggregate/scalar shapes such as `MATCH (a) OPTIONAL MATCH (a)-->(b) RETURN count(b) AS c` now compile with a logical plan and dispatch through the physical-planner route instead of the approved unplanned-chain fallback bucket. Removed `non_top_level_optional_match` from the residual fallback allowlist and added runtime cutover coverage.
- **GFQL / Cypher anonymous MATCH native planning (#1480)**: Anonymous `MATCH ()` scalar/count projections such as `MATCH () RETURN count(*) * 10 AS c` now compile with a logical plan and dispatch through the physical-planner route instead of using the approved unplanned-chain fallback bucket. Removed `anonymous_match` from the residual fallback allowlist and added runtime cutover coverage.
- **GFQL / Cypher ordinary sequential multiple MATCH native planning (#1477)**: Ordinary non-path-alias sequential `MATCH` clauses now receive a chained logical `PatternMatch` route and enter physical same-path dispatch instead of the residual unplanned chain fallback. Remaining multiple-`MATCH` path-alias/shortestPath shapes stay explicitly classified under the reviewed `multiple_match_stages` defer bucket for follow-up splitting.
- **GFQL / Cypher residual unplanned-chain fallback hardening (#1468, #1478, #1479)**: Cypher logical-planner deferrals now carry structured `logical_plan_defer_code` metadata, and runtime chain fallback is limited to explicitly approved residual buckets for multiple-`MATCH`/shortestPath lanes. Unclassified or unknown `logical_plan is None` compiled programs now fail fast before chain execution; scalar projection alias `MATCH` and non-top-level `OPTIONAL MATCH` shapes now route through the logical planner instead of approved chain fallbacks.
- **GFQL / Cypher pattern predicate existence semantics (#1449)**: Direct-Cypher `WHERE (pattern)` predicates now lower through correlated semi-apply markers instead of rewriting single positive predicates into appended `MATCH` clauses, preventing existence checks from multiplying result rows. Added pandas/cuDF coverage for the residual `expr-pattern1-10`, `expr-pattern1-13`, and `expr-pattern1-18` undirected pattern-predicate wrong-row cases.
- **GFQL / Cypher reentry failfast scaffolding cleanup (#1421)**: Removed the obsolete `graphistry.compute.gfql.cypher.reentry.runtime` compatibility re-export shim after compile-time reentry ownership moved to `reentry.compiletime`, moved tests off the old private `gfql_unified._compiled_query_reentry_state` access path, and lifted the stale closed-#1256 aggregate failfast so chained reentry secondary-property carries now flow through downstream aggregating `WITH` stages with positive row assertions.
- **GFQL / Cypher pre-strict binder compatibility guard deletion (#1420)**: Retired the legacy loose `FrontendBinder.bind(strict_name_resolution=False)` graph traversal path and unresolved-name fallbacks now that #1357 made strict binder semantics canonical. Cypher compile prepass and graph-constructor binding now pass `strict_name_resolution=True` explicitly, and binder tests now pin that the legacy false flag no longer admits unresolved `collect(...)`, single-alias list literal, or missing-schema inputs while preserving strict source-order traversal through `WITH → UNWIND → MATCH`.
- **GFQL / Cypher strict-name-resolution runtime default flip + permissive baseline retirement (#1357)**: `compile_cypher_query()` now binds the post-normalize Cypher AST with `strict_name_resolution=True` in `graphistry/compute/gfql/cypher/lowering.py`, making runtime alias/name enforcement align with strict validator behavior by default. Updated strict rollout baselines in `graphistry/tests/compute/gfql/cypher/test_binder_strict_compile_baseline.py` to pin strict-default admits/rejects (including structured E204 unresolved-identifier checks) and refreshed parity framing in `graphistry/tests/compute/gfql/cypher/test_validator_runtime_strict_parity.py`.
- **GFQL / Cypher bounded reentry terminal `WITH ... UNWIND [alias] AS x` identity admit (#1349)**: In bounded reentry compile-time lowering (`graphistry/compute/gfql/cypher/reentry/compiletime.py`), terminal reentry tails now admit the narrow identity-unwind shape `UNWIND [x] AS y` by rewriting downstream expressions from `y` to `x` and removing the unwind at compile time. This preserves vectorized execution while unlocking the previously fail-fast `... MATCH ... WITH c, bid UNWIND [c] AS c2 RETURN ...` lane; broader post-reentry UNWIND shapes remain explicitly unsupported.
- **GFQL / Cypher joined-row projection multi-whole-row admit (#1393)**: Multi-alias whole-row projection stages that run on bindings-row joins are now admitted for safe same-kind alias sets (node/node or edge/edge) instead of hard failing with the one-source-alias boundary. Stage active-alias fallback is constrained to that specific boundary, and joined connected multi-pattern whole-row projection coverage was added in `test_lowering.py`.
- **GFQL / Cypher ORDER BY on stringified-list columns uses Cypher list-orderability (#1359, meta #1353 item #1)**: When a list-valued property is stored as a string column (e.g. round-tripped through CSV / Arrow string columns), `ORDER BY` previously fell back to lex string sort, which mishandles negative numbers because `"-"` < `"2"` in ASCII (e.g. `"[1, -20]"` sorted before `"[1, 2]"`). Added `order_detect_stringified_list_series` + `parse_stringified_list_series` in `graphistry/compute/gfql/row/ordering.py`, and routed the row pipeline through `build_list_sort_columns` after `ast.literal_eval`-parsing the string entries when the column is fully list-shaped (`^\[.*\]$` per-row). Python-list-typed columns continue through the existing list-aware path unchanged. Includes pygraphistry-side regression coverage on both Python-list and stringified-list inputs (`test_string_cypher_order_by_python_list_column_uses_list_orderability`, `test_string_cypher_order_by_stringified_list_column_uses_list_orderability`). The matching TCK port-level fixture/runner fixes that flip the 14 `with-orderBy` wrong-row scenarios to `success_matches_expected` are tracked in [tck-gfql #36](https://github.com/graphistry/tck-gfql/issues/36).

### Fixed
- **Arrow conversion autofix null preservation (#867)**: `validate='autofix'` mixed-type pandas-to-Arrow repair now uses pandas' nullable string dtype when available, preserving missing values as Arrow nulls while keeping the existing `validate='strict'` failure path and `warn` behavior. Older pandas versions fall back to standard string coercion.
- **GFQL same-path cuDF multi-hop WHERE parity (#872)**: Fixed the RAPIDS 25.02 cuDF hop-label fill path used by exact/min-hop same-path execution so multi-hop `WHERE` pruning can complete without falling into `cudf.Series.map(...)` UDF compilation. Added pandas/cuDF parity coverage for linear, diamond, and cycle multi-hop `WHERE` shapes.
- **Compute node materialization for empty edges-only datasets**: `materialize_nodes()` now returns a bound empty node table for empty edge tables instead of leaving `_nodes` unset, and repeated degree materialization reuses bound empty node tables instead of dropping degree columns. This keeps downstream degree and GFQL degree paths from seeing edges-only plottables with missing node tables.
- **SSO / site-wide login (#1228)**: `ArrowUploader.sso_get_token` no longer raises when the server's JWT response omits or nulls the `active_organization` field. Caller-supplied `org_name` is preserved when the server response is silent, mismatched server-bound organizations raise an actionable error, and first-login site-wide flows can fall back to the JWT username as the personal organization. This is backwards compatible with both pre-graphistry/graphistry#3002 servers that omit `active_organization` and newer servers that emit it.
- **GFQL / Direct-Cypher WITH-scope ORDER BY validation (#1530)**: Raw Cypher string execution now rejects `ORDER BY` aliases that were already dropped by earlier `WITH` projections, matching strict binder scope semantics and unblocking the parked tck-gfql `with-orderby1-46` expected-error lane. Added direct `g.gfql()` and binder regressions for stale aliases plus valid projected/current-alias `ORDER BY` shapes.
- **GFQL / Cypher connected OPTIONAL MATCH cuDF start-node seeding (#1495)**: Connected OPTIONAL MATCH native dispatch now converts already-bound optional-arm seed rows to the requested dataframe engine before `isin()` filtering, avoiding a pandas/cuDF `Series` boundary failure in RAPIDS 25.02 full GFQL validation.
- **GFQL / Cypher bound node identity vs. `id` property (#1490)**: Direct-Cypher lowering now uses an internal node-identity token that resolves to the graph's bound node column at execution time, so custom node-id bindings no longer collide with a user data property named `id`. Added regression coverage for repeated node aliases, distinct/grouped node identity, and projecting `id` as ordinary node data.
- **GFQL / Cypher IC4 unlabeled `HAS_TAG` endpoint disambiguation (#1496)**: Connected direct-Cypher row bindings now disambiguate unlabeled `HAS_<Label>` destination aliases when graph node ids collide across labels and the implied destination label column exists. This keeps LDBC IC4/new-topics-style `...-[:HAS_TAG]->(tag)` bindings on tag rows before the CASE-derived `sum(valid)` / `sum(inValid)` post-aggregation `WHERE` filter is applied. Added pandas/cuDF regression coverage for the official IC4 query shape with cross-label numeric id collisions.
- **GFQL / Cypher IS7 optional-arm materialization bound (#1488)**: Connected `MATCH ... OPTIONAL MATCH` execution now seeds an OPTIONAL arm from accumulated base rows when the arm starts on an already-bound shared node alias, so IS7/message-replies-style `OPTIONAL MATCH (m)-[:HAS_CREATOR]->...` routes bound the optional traversal before `rows(binding_ops=...)` materializes the arm. Added instrumentation regression coverage proving the optional arm starts from only the selected base message instead of all message nodes.
- **GFQL / Cypher primitive literal boolean spans (#1470)**: Primitive literal parser nodes now carry source text/span metadata through boolean expression wrapping, preserving exact `true`/`false`/`null`/number operand slices while structured predicates and property maps still receive raw Python values. Removed the stale primitive-literal text fallback in the boolean atom wrapper and added focused parser coverage.
- **GFQL / row-pipeline map/list AST expression fallback shrink (#1469)**: Row-pipeline string expressions now evaluate map literals with vector-valued entries through the AST evaluator instead of rejecting the shape, which also enables list literals containing those maps. Cypher aggregate expressions inside map literals remain a fail-fast unsupported shape instead of executing with wrong rows. Added pandas/cuDF coverage for nested map/list values with null preservation.
- **GFQL / Cypher string subscript expected-error drift (#1450, #1353)**: Direct-Cypher integer subscripts on scalar strings now raise the row-pipeline list-like-base error instead of falling through to Python string indexing, aligning `WITH '1' AS list, 0 AS idx RETURN list[idx]` with the expected-error contract. Added focused positive list-index and negative string-index regression coverage in `graphistry/tests/compute/gfql/cypher/test_lowering.py`.
- **Tests / GFQL Cypher cuDF assertion hardening (#1439)**: Swept `graphistry/tests/compute/gfql/cypher/test_lowering.py` for remaining direct cuDF assertion conversions through `.to_pandas().to_dict(orient="records")` and routed them through the existing Arrow-first `_to_pandas_df` helper. This extends the #1415/#1437 IC6 assertion hardening pattern across the lowering suite and avoids RAPIDS 25.02 host-materialization crash paths in test assertions without changing runtime semantics.
- **GFQL / Cypher empty optional-match post-aggregate list-comprehension projection (#1367, #1353)**: Empty MATCH aggregate synthesis now evaluates post-aggregate projections before seeding the result row, so `size([x IN collect(r) WHERE x <> null]) AS cn` returns `0` instead of leaking the hidden `__cypher_postagg__` temporary column.
- **GFQL / Cypher mixed wrong-row tail cleanup (#1369, #1353)**: Exact zero-hop variable-length relationships (`*0..0`) now preserve the seed node as the valid zero-length path instead of returning no rows, and empty-graph post-aggregate expressions now project the final expression/column name after synthesizing the empty aggregate row (for example `MATCH (a) RETURN count(a) > 0` returns `false` under the requested output name). Follow-up test amplification also fixed sibling post-aggregate expressions that reused the same internal temp name across return items. Added pandas/cuDF-focused coverage in `graphistry/tests/compute/gfql/cypher/test_lowering.py`; sibling TCK probing moves `match5-8` and `return2-10` from wrong-row to matches-expected, while the remaining #1369 keys require separate pattern-predicate/varlen-chain, map/fixture, or WITH fixture/port follow-up.
- **Tests / IC6 tag-cooccurrence cuDF assertion routes through Arrow-safe helper (#1415, #880)**: `test_issue_1396_issue_1415_tag_cooccurrence_join_aggregation_counts_on_cudf` in `graphistry/tests/compute/gfql/cypher/test_lowering.py` previously called `result._nodes.to_pandas().to_dict(orient="records")` directly, which crashes the RAPIDS 25.02-cuda12.8 ARM image (segfault in `numba_cuda` CUDA driver context init during `cudf.core.column.numerical.to_pandas`). Switched to the existing `_to_pandas_df` helper (line 851), which routes cuDF results through `to_arrow().to_pandas()` and is the blessed pattern for cuDF-result assertions in this file. Validated on DGX RAPIDS 25.02 + 26.02 via `docker/test-rapids-official-local.sh`.
- **GFQL / Cypher IC3 carried-row reentry joined aggregation (#1413, #880)**: Cypher lowering now admits the IC3/cross-country-style `WITH person, collect(city) AS cities MATCH ...` bounded-reentry shape with multiple post-reentry `WITH` stages, carries the collected city list alongside the `person` whole-row alias, and evaluates whole-row node membership such as `NOT friendCity IN cities` against collected entity lists. Added adversarial regressions for `collect(city)` and `collect(DISTINCT city)` with searched CASE aggregation and post-aggregate filtering in `graphistry/tests/compute/gfql/cypher/test_lowering.py`.
- **GFQL / Cypher joined-row aggregation CASE chained-comparison lowering (#1413, #880)**: Cypher lowering now rewrites chained comparisons inside searched `CASE WHEN ... THEN` conditions before row-expression validation, so LDBC IC4/new-topics-style joined-row aggregation queries using `$startDate <= post.creationDate < $endDate` no longer fail the local GFQL subset gate. The rewrite is constrained to unquoted CASE conditions, preserves unrelated CASE comparison bodies, and adds adversarial regression coverage for multiple chained CASE arms and multiple joined-row aggregation CASE flags in `graphistry/tests/compute/gfql/cypher/test_lowering.py`.
- **GFQL / Cypher temporal historical named-zone canonicalization + comparison parity (`#1406`, `#1353`)**: Direct-Cypher datetime canonicalization now applies Neo4j/TCK-compatible historical timezone offsets for pre-standard-time `Europe/Stockholm` named-zone literals in `graphistry/compute/gfql/temporal_text.py` (notably `1818-07-21` -> `+00:53:28`). This closes the residual wrong-row case `expr-temporal2-6-5` and keeps equality/comparison behavior consistent when one side is zone-derived and the other is explicit offset text. Added focused regression coverage in `graphistry/tests/compute/gfql/cypher/test_temporal_text.py` and `graphistry/tests/compute/gfql/cypher/test_lowering.py`.
- **GFQL / Cypher structural list/map equality now preserves null-unknown semantics (#1405, #1353)**: Direct-Cypher and row-pipeline comparison evaluation in `graphistry/compute/gfql/row/pipeline.py` now uses recursive tri-valued structural equality for list/map families under `=`, `!=`, and `<>`, so nested null comparisons return `null` instead of collapsing to Python `true/false` (for example `[[1], [2]] = [[1], [null]]`, `{k: null} = {k: null}`). Added regression coverage in `graphistry/tests/compute/test_gfql.py`, plus expanded ORDER BY nested non-primitive (raw + stringified map/list) pandas/cuDF parity amplification in `graphistry/tests/compute/gfql/test_row_pipeline_ops.py`, including RAPIDS 25.02/26.02 dgx validation.
- **GFQL / Cypher tri-valued list/map/null expression semantics tranche C (#1407, #1353)**: Row-expression equality/membership now preserves openCypher three-valued null semantics for nested list/map comparisons in `graphistry/compute/gfql/row/pipeline.py` by using recursive value equality with null-unknown propagation and routing `IN` through the same tri-valued comparator. This fixes direct-Cypher wrong-row outcomes where nested null comparisons were previously collapsed to booleans (`expr-comparison1-6-5`, `expr-comparison1-7-{12..16}`, `expr-list5-{21,29,31,34}`). Optional single-MATCH empty-row projection synthesis now infers deterministic `IS NULL` / `IS NOT NULL` outputs for optional-alias operands instead of nulling all projected columns (`expr-null1-3`, `expr-null2-3`) via `projection_planning.py` + `lowering.py` empty-result-row wiring. Added focused regressions in `graphistry/tests/compute/gfql/cypher/test_lowering.py`.
- **GFQL / row-pipeline ORDER BY stringified-list engine-boundary hardening + row-test layering cleanup (#1373)**: Hardened cuDF caller invariants in `graphistry/compute/gfql/row/pipeline.py` so stringified-list and dynamic-list-subscript ORDER BY lanes must materialize cuDF series in cuDF mode (fail-fast on CPU-series boundary violations instead of silently tolerating them). For the explicit RAPIDS `<=25.02` host-bridge compatibility lane, ORDER BY now converts back to cuDF before returning row tables. Also moved list/subscript ORDER BY coverage toward row-pipeline tests by adding stringified subscript ordering coverage in `graphistry/tests/compute/gfql/row/test_ordering.py`, adding cuDF bridge-path return-to-cuDF coverage in `graphistry/tests/compute/gfql/test_row_pipeline_ops.py`, and removing redundant row-heavy cypher integration duplicates from `graphistry/tests/compute/gfql/cypher/test_lowering.py` (keeping thin cypher smoke coverage).
- **GFQL / Cypher sequential non-optional MATCH clause merge for reply-author row-shaping joins (#1395)**: Cypher lowering now admits sequential non-optional `MATCH` clauses with relationship patterns by merging compatible clauses into a single connected-match lowering surface when node-only seed binding is not applicable (`graphistry/compute/gfql/cypher/lowering.py`). This unblocks IC8/IS7-style reply-author row-shaping queries that previously failed with `Only node-only pre-binding MATCH clauses are supported...` while preserving existing node-seed behavior. Added regression coverage for sequential-MATCH IC8 and IS7 shapes in `graphistry/tests/compute/gfql/cypher/test_lowering.py`.
- **GFQL / Cypher recursive ancestor row-join duplicate carried-id reentry fallback (#1394)**: Whole-row bounded reentry execution now handles duplicate carried reentry ids with scalar carries by falling back to per-prefix-row suffix execution + union in `graphistry/compute/gfql_unified.py` when the structured duplicate-carried-row guard fires from `graphistry/compute/gfql/cypher/reentry/execution.py`. This unlocks repeated-primary chained reentry row-binding shapes that previously failed on `unique carried node rows`, while preserving the low-level invariant guard and adding a success regression lock in `graphistry/tests/compute/gfql/cypher/test_lowering.py`.
- **GFQL / Cypher IC11 reentry-prefix alias scope (`WHERE NOT(person=friend)`) for employment/company row-join lane (#1391, #880)**: In `graphistry/compute/gfql/cypher/lowering.py`, `_lower_projection_chain` now preserves pre-projection binding aliases specifically for MATCH-row `WHERE` validation and bindings-row routing, so reentry prefix scope checks no longer incorrectly drop the seed alias before evaluating `NOT(person=friend)`. This admits the IC11/job-referral-shaped prefix (`MATCH ...[:KNOWS*1..2]... WHERE NOT(person=friend) WITH DISTINCT friend`) through native lowering while keeping downstream projection scope trimming unchanged. Added CPU + cuDF regression coverage in `graphistry/tests/compute/gfql/cypher/test_lowering.py` for the full employment/company/country trailing join/order shape.
- **GFQL / row-pipeline ORDER BY stringified-list cuDF GPU-native path + RAPIDS 25.02 compatibility guard (#1376, meta #992)**: `parse_stringified_list_series()` in `graphistry/compute/gfql/row/ordering.py` now returns engine-native `SeriesT` (cuDF stays cuDF), so the default ORDER BY list-key path remains GPU-native on modern RAPIDS/cuDF. Added a narrow version-gated fallback in `graphistry/compute/gfql/row/pipeline.py` for cuDF `<=25.02` list-sort lanes that are known to crash in upstream internals, bridging through Arrow-host materialization only for that compatibility path. Also narrowed generic exception handling in ordering index fallback and kept cuDF regression coverage for stringified-list ORDER BY behavior.
- **GFQL / Cypher precedence integer-division semantics in runtime row expressions (#1366, #1353)**: Runtime row-expression lowering now applies openCypher integer-division rewrite for integer-literal arithmetic in non-aggregate expressions, so precedence scenarios using `/` match truncating integer semantics instead of Python true-division (`expr-precedence2-1-{2,5,7,8,9,10,11,12,14,17}`). Added targeted regression coverage in `graphistry/tests/compute/gfql/cypher/test_lowering.py`.
- **GFQL / Cypher shortestPath `length(path)` dtype + integer division semantics on cuDF/pandas parity (#1354)**: `length(path)` projections sourced from `__cypher_shortest_path_hops__*` now normalize through engine-aware numeric coercion in `graphistry/compute/gfql/row/pipeline.py` so cuDF no longer surfaces string/object-typed distances for reachable shortest-path rows. The same row-expression path now preserves Cypher integer-division behavior for integer scalar `/` expressions (truncate toward zero instead of always widening to float), fixing the direct-cypher tck wrong-row case `expr-mathematical8-1` (`1` vs prior `1.0`). Follow-up hardening removed broad module-import exception swallowing in shortestPath numeric-coercion guards so `ImportError`/`ModuleNotFoundError` propagate instead of being silently ignored. Added/updated regression coverage in `graphistry/tests/compute/gfql/cypher/test_lowering.py`.
- **GFQL / Cypher duration toString + equality preserve openCypher components (#1361, #1353 item #2)**: `_normalize_duration_map` (`graphistry/compute/gfql/temporal_text.py`) now keeps the openCypher CIP `Duration` component groups (months / days / seconds-and-nanoseconds) separate through canonicalization instead of collapsing days into total nanoseconds. `duration({years: 12, months: 5, days: -14, hours: 16})` canonicalizes to `P12Y5M-14DT16H` (was `P12Y5M-13DT-8H`); `duration({days: 1, milliseconds: -1})` canonicalizes to `P1DT-0.001S` (was `PT23H59M59.999S`). Component-wise canonicalization also makes `=` between two durations with equal totals but different `(days, seconds)` component shapes return `false` per spec, instead of normalizing both sides to the same total. Closes 3 of 14 wrong-row classifications for `expressions/temporal` under direct-Cypher tck contract (`expr-temporal6-6-2`, `expr-temporal6-6-8`, `expr-temporal7-6-8`); the other 11 are tck-gfql port issues tracked separately as tck-gfql#36 / tck-gfql#38.
- **GFQL / Cypher reentry whole-row classifier alias-kind coverage (#1358)**: The bounded-reentry whole-row classifier (`_is_whole_row_with_item` / `_all_match_node_aliases` in `graphistry/compute/gfql/cypher/lowering.py`) only inspected `NodePattern.variable`, so prefix `WITH` carries of `RelationshipPattern.variable` (e.g. `WITH a, r`) or `MatchClause.pattern_aliases` (e.g. `MATCH path = ... WITH path, b`) silently fell into untested code paths in `_rewrite_multi_whole_row_prefix` when the #1341 single-MATCH flattener didn't admit the query. Added `_all_match_alias_kinds` covering all three alias kinds and a pre-flight check in `_compile_bounded_reentry_query` that raises a clean `GFQLValidationError` citing the unsupported alias kind ("relationship variable" or "named path alias") instead of producing undefined behavior. Added regression tests for both repros in `test_lowering.py`.

### Internal
- **GFQL row pipeline shrink (#1058)**: DRYed private row projection and correlated apply setup in `graphistry.compute.gfql.row.pipeline`, removed an unused row helper, and reused existing row alias lookup helpers while preserving pandas/cuDF row semantics.
- **CI HuggingFace offline cache hardening (#853)**: Keyed the feature-utils HuggingFace model cache from the generated AI lockfile's `sentence-transformers`, `transformers`, `tokenizers`, and `huggingface-hub` versions, removed the inert UMAP-lane HF warmup, and made `test-full-ai` verify cached sentence-transformer models under both `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` before running tests.
- **ReadTheDocs uv lockfile install (#1074)**: Switched the ReadTheDocs dependency install path from floating `pip install .[docs,pygraphviz]` to a committed Python 3.12 RTD lockfile installed with pinned uv and hashes, with a CI freshness guard and maintainer instructions for lockfile updates, preserving the existing Sphinx build commands, formats, and system packages.
- **GFQL compute predicate / AST helper cleanup (#1577)**: DRYed private numeric, string, and temporal predicate helper implementations plus duplicated directional edge-constructor delegation while preserving public predicate classes, factory names, JSON type names, edge aliases, and hop/chain behavior.
- **GFQL Cypher frontend/lowering residue cleanup (#1575)**: Shared private shortestPath alias-spec helpers across the AST normalizer and lowering paths, DRYed duplicated variable-length alias expression traversal, and consolidated Cypher CALL procedure payload construction while preserving compiler-plan surfaces, source-span diagnostics, and runtime behavior.
- **GFQL IR metadata compatibility seam restoration (#1566)**: Restored the `graphistry.compute.gfql.ir.metadata` helper module, `graphistry.compute.gfql.ir` re-exports, and metadata contract tests so the BoundIR/LogicalPlan type/nullability seam remains available for schema/type-system callers and downstream rewrite passes after the verifier cleanup.
- **GFQL IR metadata/verifier cleanup (#1566)**: Deleted the private `ir.metadata` helper layer, inlined the remaining nullable reads at IR consumers, and trimmed verifier helper scaffolding while preserving logical-plan verifier behavior.
- **GFQL physical dispatch cleanup (#1565)**: Removed stale runtime coupling to physical-executor wrapper classes so dispatch keys off `PhysicalPlan.route`, while preserving the existing planner wrapper/metadata contract and same-path, row-pipeline, procedure-call, and wavefront route behavior.
- **GFQL expression/source-text helper cleanup (#1564)**: Centralized duplicated Cypher ExprNode source-text rendering and expression-node rebuild helpers across the AST normalizer and lowering paths while preserving private compatibility aliases and runtime behavior.
- **GFQL row pipeline cleanup tranche (#1557)**: Centralized private node entity/label text formatting in the row entity-props helpers, removed unused private ordering-family helpers, and DRYed duplicated row-pipeline pandas/cuDF regression fixtures while preserving runtime behavior.
- **GFQL / Cypher binder fixture cleanup (#1556)**: Deleted stale strict-runtime binder baseline scaffolding, consolidated cross-kind rebind coverage, and trimmed binder expr-tree tests to public binder-consumption behavior while preserving validator/runtime parity coverage.
- **GFQL policy/validation/rollout test cleanup (#1554)**: Consolidated duplicated policy shortcut and rollout gate test scaffolding while preserving public deprecated validation APIs and GFQL policy/rollout behavior.
- **GFQL CALL/layout cleanup tranche (#1548)**: Removed duplicate CALL validation/layout tests, stale skipped ASTCall enrichment stubs, and a private Cypher CALL graph-execution wrapper while preserving CALL/layout runtime behavior.
- **GFQL planner/IR cleanup tranche (#1542)**: Removed the private logical-planner `IdGen` helper, removed a redundant physical-planner child traversal delegator, deleted duplicate physical-planner skeleton tests, and consolidated logical-planner unit coverage while preserving runtime planner behavior.
- **GFQL / Cypher parser/lowering test dedupe tranche (#1538)**: Consolidated duplicated parser/lowering regression tests, removed stale private parser-helper ownership assertions, and trimmed obsolete regression-comment boilerplate while preserving public parser/lowering behavior coverage.
- **Non-GFQL private helper cleanup (#1539)**: Removed stale private PlotterBase JSON/ETL1 dataset helpers tied to the retired api=1 `/etl` payload path, preserved older `_table_to_pandas()` and `_plot_dispatch_arrow()` helper entry points as deprecation-warning shims over the current dataframe/Arrow upload path, and pruned dead feature-utils scaffolding without changing active public APIs.
- **GFQL / Cypher result postprocess helper cleanup (#1522)**: Removed duplicated private result-projection formatting helpers from `graphistry.compute.gfql.cypher.result_postprocess` by reusing the shared row-entity formatting helpers already owned by `graphistry.compute.gfql.row.entity_props`. Runtime behavior is unchanged.
- **Compute hop safe merge cleanup (#1166)**: Replaced the remaining direct hop output/min-hop `.merge()` calls with the engine-aware `safe_merge()` helper, aligning edge hydration with the existing node hydration path without changing hop semantics.
- **GFQL / row pipeline cleanup tranche (#1523)**: Removed private RowPipelineMixin frame-op call-through wrappers now owned by `graphistry.compute.gfql.row.frame_ops` and DRYed duplicated row-pipeline/direct-Cypher tests while preserving the public row-pipeline dispatch surface and GFQL behavior.
- **GFQL / Cypher projection-planning delegate cleanup (#1514)**: Retired private projection-planning compatibility delegates from `graphistry.compute.gfql.cypher.lowering`, keeping validation and projection helper ownership in `graphistry.compute.gfql.cypher.projection_planning` while preserving compiler behavior.
- **GFQL / AST helper cleanup (#1512)**: Removed the unused internal `assert_record_match()` helper and consolidated duplicated edge `from_json()` field extraction and validation logic in `graphistry.compute.ast` behind private helpers while preserving the existing `ASTEdge*` classes, aliases, constructors, and wire payload behavior.
- **GFQL / Cypher parser helper cleanup (#1510)**: Removed stale parser transformer hooks and DRYed MATCH/OPTIONAL MATCH AST construction while preserving parser behavior.
- **GFQL / row pipeline frame-operation modularization (#1499)**: Split active row-table creation, empty-frame construction, `rows`, `drop_cols`, `skip`, `limit`, and `distinct` helpers from `graphistry/compute/gfql/row/pipeline.py` into the focused `graphistry.compute.gfql.row.frame_ops` module while preserving the existing `RowPipelineMixin` method surface and behavior.
- **GFQL / Cypher reentry helper ownership cleanup (#1497)**: Moved bounded-reentry helper ownership out of `graphistry.compute.gfql.cypher.lowering` into `graphistry.compute.gfql.cypher.reentry.lowering_support`, so reentry compile-time modules no longer import private helper families from the monolithic lowering module. No compiler/runtime semantics changed.
- **GFQL / Cypher reentry compiletime lowering-symbol shim deletion (#1471)**: Removed the broad `globals().update(vars(lowering))` compatibility shim from `graphistry.compute.gfql.cypher.reentry.compiletime`, replacing it with explicit imports for the bounded-reentry compile-time dependencies. Added a split-guard test so future reentry compiletime changes cannot reintroduce a broad lowering symbol-table rebind.
- **GFQL / Cypher final compat-executor reachability shrink (#1466)**: Audited `_execute_compiled_query_compat_non_union()` reachability after the native physical-dispatch lanes landed, planned projection-level `WITH/RETURN DISTINCT` shapes natively through the logical route, and removed the stale compat-executor wrapper so any residual unplanned feature-gap guard dispatches directly through the canonical chain executor. Updated runtime cutover coverage to assert physical planner route use without depending on the deleted private wrapper.
- **GFQL / Cypher simple top-level OPTIONAL MATCH native route (#1460)**: Simple input-free top-level `OPTIONAL MATCH` queries now receive a logical `PatternMatch(optional=True)` plan and dispatch through the native same-path physical route instead of the generic compatibility executor. Bounded optional reentry is handled by the optional-reentry native route. Added planner, lowering-route, and runtime cutover regressions covering matched rows and unmatched null-extension while asserting the compat executor is not used.
- **GFQL / Cypher optional reentry native route (#1461)**: Optional `MATCH` clauses after a bounded `WITH` reentry now carry a narrow logical/physical route marker and dispatch through native physical planning instead of the generic `_execute_compiled_query_compat_non_union()` fallback. Null-extension also preserves projected carried scalar values for unmatched prefix rows. Top-level `OPTIONAL MATCH` routing is handled separately. Added runtime cutover coverage for matched carried rows and null-extension behavior.
- **GFQL / Cypher D5 compat fallback inventory + CALL route cutover (#1455)**: Added a `procedure_call` physical route and `ProcedureCallExecutorWrapper` so direct-Cypher `CALL graphistry...` queries dispatch through native physical planning instead of the generic `_execute_compiled_query_compat_non_union()` fallback. The remaining generic fallback is documented and guarded for deferred `logical_plan is None` shapes such as top-level OPTIONAL MATCH, while stale `procedure_call` use inside the compat executor now fails fast.
- **GFQL / Cypher temporal comparison cuDF coverage audit (#1446)**: Broadened the Direct-Cypher temporal comparison regression matrix so the Temporal7 date, localtime, time, localdatetime, and datetime truth-table cases plus mixed literal/constructor equality cases run against actual cuDF-backed graph inputs as well as pandas. Added pandas/cuDF temporal row-property `ORDER BY` coverage for date, time, and datetime node columns to exercise the DataFrame-backed temporal ordering path directly.
- **GFQL / Cypher native physical-dispatch coverage before compat-executor deletion (#1441)**: Same-path and row-pipeline physical-plan wrappers now dispatch through a native chain execution helper instead of falling back to `_execute_compiled_query_compat_non_union`, while CALL-backed and unplanned compiled-query fallbacks remain on the compatibility wrapper. Added runtime cutover guards proving natural same-path and row-pipeline Cypher queries bypass the compat executor, narrowed cuDF row-projection host fallback to projected object-valued Cypher columns that RAPIDS cannot represent natively so RAPIDS 25.02 avoids its `DataFrame.to_pandas()` crash lane without bridging the full row table, and added a RAPIDS 25.02 radial-layout trig bridge for the GFQL layout-call GPU tests.
- **GFQL / Cypher temporal comparison TCK regressions (#1374, #1353)**: Added direct-Cypher regression coverage for the corrected Temporal7 date, localtime, time, localdatetime, and datetime comparison truth tables (`expr-temporal7-{1..5}-{1,2}`), plus mixed literal/constructor equality checks that exercise the shared temporal comparison normalization path.
- **GFQL / Cypher connected OPTIONAL MATCH row-join fallback cleanup (#1418)**: Removed the obsolete connected OPTIONAL MATCH branch from the generic compatibility executor in `graphistry/compute/gfql_unified.py`; connected OPTIONAL MATCH left-join plans now dispatch directly from the physical-plan path before generic same-path/row-pipeline compatibility dispatch. Added adversarial runtime cutover coverage in `graphistry/tests/compute/gfql/test_runtime_physical_cutover.py`.
- **GFQL / Cypher connected MATCH row-join fallback cleanup (#1418)**: Removed the obsolete connected MATCH row-join branch from the generic compatibility executor in `graphistry/compute/gfql_unified.py`; connected MATCH joins now route directly from the physical-plan executor before generic same-path/row-pipeline compatibility dispatch. Added runtime cutover coverage in `graphistry/tests/compute/gfql/test_runtime_physical_cutover.py`.
- **GFQL benchmark residual triage library for #880 coordinator lanes**: Added typed, reusable `benchmarks/gfql/benchmark_residual_triage.py` to parse `pyg-bench` run artifacts (`probe-results.json` plus optional run metadata), filter `backend=gfql` + `status=partial` lanes by issue reference, collapse to latest lane-key snapshots, bucket residuals by workaround semantics, and render split-ready markdown evidence for child-issue drafting. Added focused tests in `graphistry/tests/benchmarks/gfql/test_benchmark_residual_triage.py` covering load/filter/latest behavior, bucket classification, report rendering, and runs-dir resolution.
- **GFQL / Cypher joined bindings-row aggregation on non-active whole-row aliases (#1392, #880)**: Aggregate-stage lowering now permits bindings-row grouping on non-active whole-row aliases (for example `WITH DISTINCT tag, post WITH post, count(tag) ...`) when the alias is present in the current bindings scope. Group-key preservation now carries alias-prefixed columns for the actual grouped whole-row aliases instead of only the active alias, so downstream stages can still resolve grouped alias properties such as `post.id` and `post.creationDate`.
- **GFQL / Cypher strict binder post-WITH UNWIND traversal-order fix (#1371, #1357)**: In `FrontendBinder._bind_graph_sequence`, strict mode (`strict_name_resolution=True`) now binds graph clauses in source order (`span.start_pos`) so WITH-projected aliases are visible to later UNWIND/MATCH clauses in the same query text. This closes the strict false-positive where post-WITH UNWIND references were validated against pre-WITH scope. Added strict regression coverage and removed obsolete divergence baselines for this gap in binder/validator parity tests; #1420 later retired the separate loose traversal branch so this source-order path is now canonical.
- **GFQL / Cypher strict binder comprehension-local scope for quantifiers/list-comprehensions (#1371, #1357)**: Strict unresolved-identifier validation in `graphistry/compute/gfql/frontends/cypher/binder.py` now recognizes comprehension-local binders and scopes (`all/any/none/single(x IN ...)` and `[x IN ... WHERE ... | ...]`) so local tokens no longer false-positive as unresolved in strict mode. The unresolved-name guard remains in force outside the comprehension span (leaked locals still reject). Added strict binder coverage for admit+reject cases and updated strict parity/baseline tests to reflect P2 closure.
- **GFQL / Cypher strict binder CALL/YIELD scope through row-sequence binding (#1371, #1357)**: `FrontendBinder._bind_query` now binds `ast.call` before row-sequence projection binding for row-only query shapes, so `CALL ... YIELD ... RETURN ...` resolves yielded aliases under `strict_name_resolution=True` instead of false-positive unresolved-identifier failures. Added strict binder regressions for direct and aliased YIELD projections, and removed stale baseline notes/tests that still marked this lane as unresolved.
- **GFQL / Cypher strict binder namespaced builtin function handling (`duration.*`, `date.*`, `datetime.*`, `localdatetime.*`, `time.*`) (#1371, #1357)**: Strict unresolved-name/property-reference scans in `graphistry/compute/gfql/frontends/cypher/binder.py` now recognize known builtin namespace call forms (`namespace.fn(...)`) and avoid false unresolved-alias failures on temporal/duration builtin invocations under `strict_name_resolution=True`. Added strict binder coverage and updated validator/runtime strict parity + strict compile baseline fixtures to reflect P4 closure.
- **GFQL / Cypher bounded reentry ORDER BY+LIMIT preservation across MATCH re-entry (#1342)**: Relaxed bounded reentry admission so `WITH ... ORDER BY ... LIMIT <literal>` (no `SKIP`) can flow into trailing `MATCH` re-entry for multi-row prefixes when the trailing query does not define its own `ORDER BY`. Added regression coverage for single-column, multi-column, and DESC ordering with LIMIT across re-entry, plus cuDF parity, and narrowed fail-fast coverage to unsupported unbounded/SKIP shapes.
- **GFQL / Cypher OPTIONAL-prefix reentry no-match semantics (#1356)**: Fixed bounded reentry identity recovery when an `OPTIONAL MATCH ... WITH ... MATCH ...` prefix produces a null carry row with no whole-row projection metadata. Reentry now treats that lane as an empty seed set (no crash, empty result), while preserving matched-prefix behavior and guarding scope to secondary-carried-alias plans. Added regression coverage for both no-match and matched fixtures in `test_lowering.py`, plus a follow-up fix to keep empty-seed dtype/scope stable for downstream TCK lanes.
- **GFQL / Cypher bounded re-entry ORDER BY safety now resolves parameterized LIMIT values (#1349)**: Re-entry prefix order safety now treats `LIMIT $n` as bounded when query params provide an integer (including `0`), instead of rejecting all `ParameterRef` limits as unknown. This preserves fail-fast behavior for unresolved/non-integer limits and `SKIP`-based shapes while unlocking vectorized `MATCH ... WITH ... ORDER BY ... LIMIT $n MATCH ...` execution on both pandas and cuDF backends. Added targeted regressions for pandas + cuDF success and non-integer-parameter rejection in `graphistry/tests/compute/gfql/cypher/test_lowering.py`.
- **GFQL / Cypher row-carrier plan metadata hardening (#989)**: Reentry compile-time planning now records per-alias property dependencies in `ReentryPlan.aliases[*].carried_properties` (including secondary-alias demotion and free-form bridge carries), so non-source row-carry semantics are explicit in the plan contract instead of inferred from rewrites. Added compile-contract coverage for both carried-alias and free-form lanes.
- **GFQL / Cypher bounded-reentry runtime extraction (#987 Step 3)**: Moved bounded-reentry data-frame execution helpers (`_compiled_query_reentry_state`, `_compiled_query_scalar_reentry_state`, `_compiled_query_freeform_reentry_state`, `_freeform_broadcast_row_to_nodes`, `_union_scalar_reentry_results`, `_apply_optional_reentry_null_fill`, `_aligned_reentry_rows`, `_reentry_carry_payload`, `_ordered_reentry_start_nodes`, `_reentry_validation_error`, the two suggestion constants) out of `graphistry/compute/gfql_unified.py` into a new `graphistry/compute/gfql/cypher/reentry/execution.py` module so the bounded-reentry contract assembled at compile time (`ReentryPlan`) and the matching data-frame stitching live next to each other. `_entity_projection_meta_entry` moved to `graphistry/compute/gfql/cypher/result_postprocess.py` next to `WholeRowProjectionMeta` since it is shared between the connected-OPTIONAL-MATCH and bounded-reentry paths. Pure-move refactor — no semantic change; `gfql_unified.py` shrinks by ~440 LOC and now re-exports the moved private names via aliased imports so existing tests reaching into `graphistry.compute.gfql_unified._compiled_query_reentry_state` continue to work.
- **GFQL / Cypher reentry compile-time module naming cleanup (#1333)**: Renamed bounded-reentry compile-time helper ownership from `graphistry/compute/gfql/cypher/reentry/runtime.py` to `graphistry/compute/gfql/cypher/reentry/compiletime.py` to better align naming with actual responsibilities (`execution.py` remains runtime data-frame behavior). Kept `reentry/runtime.py` as a compatibility re-export shim so existing imports continue to work unchanged.

### Documentation
- **GFQL component-labeling examples + README clarity (#1324)**: Added concise WCC/SCC labeling examples for `compute_cugraph`, `compute_igraph('clusters')`, and local Cypher `CALL graphistry.cugraph.*` write/row modes in GFQL docs, clarified that component IDs are partition labels (not stable semantic IDs), and tightened the main README GFQL intro sentence for readability.
- **GFQL / Cypher docs — variable-length boundary refresh (#973)**: Updated direct-Cypher capability docs (`docs/source/gfql/cypher.rst`, `docs/source/gfql/spec/cypher_mapping.md`) to reflect current support for connected variable-length patterns and bounded/exact variable-length `WHERE` pattern predicates, while preserving explicit fail-fast notes for remaining path/list-carrier and advanced row-shaping gaps.

### Changed
- **GFQL / Cypher binder cross-kind alias rebind guard (#1357)**: `FrontendBinder` now rejects MATCH patterns that re-use an existing alias as a different entity kind across all three cross-kind pairs (node↔edge, node↔scalar, edge↔scalar — where path aliases bind as `entity_kind="scalar"` alongside other scalar carriers like UNWIND output, WITH-projected expressions, and CALL/YIELD aliases) with `GFQLValidationError(E204)` carrying structured `existing_kind` / `new_kind` / `new_role` context. Previously a downstream re-entry compile-time guard at `graphistry/compute/gfql/cypher/reentry/compiletime.py` caught the scalar→node case for one specific WITH-prefix shape with the message `"Cypher MATCH after WITH scalar-only prefix aliases cannot be reused as node variables"`; the new binder-layer guard fires earlier and uniformly across all four cross-kind transitions on both MATCH and re-entry MATCH paths. Updated two `test_cycle_policy.py` assertions and one `test_lowering.py` assertion to match the new error surface — intent (reject scalar→node rebind) is preserved. Follow-up #1357/#1420 work completed the strict-name-resolution rollout and retired the loose binder compatibility branch.
- **GFQL / Cypher carried-endpoint rebind via single-MATCH flatten (#1341)**: Admit the LDBC SNB IC1 ``MATCH (p:Person {id: $pid}), (friend:Person) WHERE NOT p = friend WITH p, friend MATCH path = shortestPath((p)-[:KNOWS*1..3]-(friend)) RETURN ...`` rebind shape that the prior secondary-alias-rebind guard rejected. New AST pre-pass flattener at `graphistry/compute/gfql/cypher/reentry/flatten.py` detects the narrow case (single prefix MATCH + single pure-bare-carry WITH whose carry-set equals the prefix-bound aliases across nodes ∪ relationships ∪ paths + single trailing MATCH whose patterns reference only carried node aliases AND contain ≥1 RelationshipPattern) and merges patterns into a single MATCH so the existing two-endpoint `shortestPath` / shared-alias paths handle the rebind directly. The blanket reject at `lowering.py` is preserved as the residual fallback for shapes the flatten doesn't admit. Repurposed the prior failfast test into positive admit coverage and added IC1 + cuDF parity + admit-side oracle + AST-introspection lock-in (28 unit tests covering each disqualification branch).
- **GFQL / Cypher lowering — bounded/exact variable-length `WHERE` pattern predicates (#973)**: Removed the pre-normalization compiler gate that rejected bounded/exact variable-length `WHERE` pattern predicates and now lower these shapes through the existing WHERE-pattern rewrite and row-filter paths. Converted the old fail-fast test into positive execution coverage and added boolean-wrapper amplification (`OR`/`XOR`/`NOT`) for bounded variable-length `WHERE` predicates in `graphistry/tests/compute/gfql/cypher/test_lowering.py`.
- **GFQL / Cypher relationship-row aggregates over MATCH multiplicity (#1343)**: First-stage aggregate lowering now routes multiplicity-sensitive aggregate shapes (`collect`, non-distinct `count`, `sum`/`avg`) on relationship-pattern MATCH queries through bindings-row execution so relationship-row multiplicity is preserved before aggregation. This unblocks `collect(...)` and grouped/global `count`/`sum` relationship-row shapes previously rejected by the stale "repeated MATCH rows" guard on the collapsed-alias path.
- **Compute / DataFrame join helper ownership moved from GFQL-local staging to shared dataframe namespace (#1380)**: Connected-join and same-path semijoin helper families now live under `graphistry/compute/dataframe/join.py` (exported via `graphistry/compute/dataframe/__init__.py`) rather than GFQL-local `dfops`/`same_path` helper ownership. Runtime call-sites were repointed (including `gfql_unified` connected join and same-path consumers) while preserving pandas/cuDF behavior.

### Tests
- **GFQL coverage uplift (#1534)**: Added audit-included temporal AST value coverage for timezone resolution, JSON dispatch, native datetime/date/time factory round-trips, datetime-text time parsing, and invalid temporal literal rejection. Raised the pandas GFQL coverage audit floor for `graphistry/compute/ast_temporal.py` from 44.12% to 95.09%.
- **GFQL / native chain reply-author row-shaping locks (#1412, #880)**: Added native GFQL `rows()` + explicit `rows(binding_ops=...)` regression coverage for the SNB IC8 `recent-replies` and IS7 `message-replies` reply-author projection shapes, locking the pygraphistry-side behavior needed to retire adapter-local reply-author joins in benchmark coverage.
- **GFQL / Cypher two-MATCH reentry varlen regression hardening (#1001)**: Strengthened reentry varlen acceptance assertions from shape-only checks to exact expected rows, and added forward/reverse split-vs-connected query equivalence regressions to guard against wrong-row drift in the `match5-25/26` query family.
- **GFQL / Cypher reentry ordered-top-k amplification (#1342, #880 partial)**: Added lowering regressions for MATCH-after-WITH re-entry with single-column and multi-column ordered top-k prefixes, carried-scalar top-k alignment, `LIMIT 0` empty-prefix behavior, `SKIP` failfast retention, plus cuDF parity coverage for the multi-row top-k lane.
- **GFQL / Cypher tag-cooccurrence join+aggregation cardinality amplification (#1396, #1415, #880 residual lane)**: Added focused IC6-shape regression coverage for `collect(distinct friend) -> UNWIND -> connected comma MATCH -> WITH tag.name, count(post)` with non-trivial grouped counts (`Alpha=2`, `Beta=1`) plus cuDF parity guard, so the residual tag-cooccurrence join-aggregation lane is pinned without adapter-side workaround assumptions.
- **DataFrame join helper branch coverage expansion + RAPIDS matrix validation (#1380)**: Expanded `graphistry/tests/compute/dataframe/test_join.py` to cover non-overwrite and empty-join schema branches (`joined_hidden_scalar_columns`, `joined_alias_columns`, `connected_inner_join_rows`), prefix/no-label projection behavior (`project_node_attrs`), inequality branch coverage (`ineq_eval_pairs`), and semijoin no-shared/delegation paths (`semijoin_eval_pairs`). Kept GFQL reentry/collision semantics in integration suites. Validated on DGX GPU for both RAPIDS `25.02` and `26.02` using `docker/test-rapids-official-local.sh` with GFQL profile + dataframe join tests.

### Internal
- **GFQL / Cypher row-carrier follow-through cleanup (#989, post-#1260 split)**: Retired transitional lowering-level bounded-reentry delegator shims (`_map_terminal_reentry_query`, `_drop_bare_alias_items_from_stage`, `_rewrite_multi_whole_row_prefix`, `_compile_bounded_reentry_query`) that only forwarded into `graphistry/compute/gfql/cypher/reentry/runtime.py`. Lowering now calls runtime-owned reentry helpers directly at use sites, and the split-guard tests were trimmed to keep only projection-planning delegator assertions.

## [0.55.1 - 2026-05-05]

### Tests
- **GFQL / Cypher reentry contract coverage (#989 follow-through)**: Added compile-shape regression `test_compile_cypher_records_freeform_reentry_plan_contract` to lock free-form intermediate MATCH as `ReentryPlan(free_form=True, scalar_only=False)` and prevent regressions to scalar-only fallback tagging.

### Infrastructure
- **CI / Spark lane speedup + gating**: `test-spark` now restores `~/.cache/uv` with a Spark-specific cache key, skips unconditional JDK apt install when `java` is already present, installs base `graphistry` (`-e .`) instead of the full `.[test]` extra for this smoke lane, and only runs when Spark-relevant paths (or infra/manual/scheduled triggers) are touched. This trims setup overhead and avoids running Spark setup on unrelated PRs.
- **CI / docs preflight guard**: Added `bin/check_docs_latex_unicode.sh` and a fast `docs-latex-unicode-guard` CI job to fail early on non-BMP Unicode in docs-fed text sources before the slower Dockerized `test-docs` LaTeX build.
- **Release process / deploy gate reminder**: Documented that tag-triggered PyPI publishes can pause in `waiting` on environment approval, and explicitly call out approving `Review deployments` for `pypi-release` before expecting the final PyPI job to complete.

### Added
- **GFQL/Cypher validate-only preflight API (#1320)**: Added `g.gfql_validate(...)` on `ComputeMixin` as a public no-execution validation entrypoint for GFQL chains/JSON-style queries, Let/DAG queries, and Cypher strings. The API returns structured diagnostics (`ok`, `diagnostics`, query/language metadata) instead of executing query operators. Cypher preflight runs parser+compiler checks and supports optional strict binder/schema mode (`strict=True`) using the bound graph schema catalog; chain/JSON preflight reuses existing `validate_chain_schema()` semantics (including `collect_all=True`), and Let/DAG preflight now includes best-effort schema checks for direct chain-like bindings.

### Changed
- **GFQL execution prevalidation semantics (#1320)**: `g.gfql(..., validate=True)` now runs local preflight validation before execution. `g.gfql_remote(..., validate=True)` now validates query payloads before implicit upload/network dispatch, so invalid queries fail locally prior to upload when possible. String query inputs are now treated consistently as Cypher during preflight (`g.gfql_validate("...")` and `g.gfql("...", validate=True)`), so users get Cypher parser/compiler diagnostics instead of shape-guessing type errors. `g.gfql_validate(...)` now raises structured GFQL exceptions on invalid queries (instead of returning `ok=False`), and collect-all mode surfaces full diagnostics via exception context for LM/retry workflows.

### Internal
- **GFQL / Cypher reentry follow-through cleanup (#989, post-#1260 extraction)**: In `graphistry/compute/gfql/cypher/reentry/runtime.py`, free-form intermediate MATCH plan construction now routes through the whole-row/free-form `ReentryPlan` contract instead of scalar-only fallback tagging. This makes the dedicated runtime `plan.free_form` lane reachable again and removes incidental scalar-only-path dependence for free-form reentry dispatch.
- **GFQL native types T4 — Arrow/type bridge contracts and coercion semantics (#1312, #1262, #1046)**: Added `graphistry/compute/gfql/ir/arrow_bridge.py` with stable schema-level interchange helpers `to_arrow()` and `from_arrow()` for `RowSchema` + schema-confidence metadata. The bridge records per-field logical-type metadata (`gfql.logical_type`) and confidence (`gfql.schema_confidence`) for deterministic round-trips, supports strict vs widening coercion (`coercion='strict'|'widen'`) at export/import boundaries, preserves scalar nullability exactly, and defines structural-type fallback behavior (`NodeRef`/`EdgeRef`/`PathType` as widened string bridge fields in widen mode). Added focused regression coverage in `graphistry/tests/compute/gfql/test_ir_arrow_bridge.py` for round-trip fidelity, nullability behavior, confidence handling, and strict/widen coercion boundaries.
- **GFQL type-system T3.b — nullable-helper consolidation follow-through (#1309, #1304 audit continuation under #1262/#1046)**: Migrated the two deferred nullable call sites onto `ir.metadata` helpers: binder UNION branch merge now derives `nullable` via `bound_variable_is_nullable(existing|branch_var)` instead of direct field OR, and lowering bound-nullable alias derivation now uses `bound_variable_is_nullable(variable)` instead of the inline `nullable or bool(null_extended_from)` flatten. Converted the IC1 differential scaffold trust-check to the same helper contract and added focused binder regression coverage (`RETURN null AS x UNION RETURN 2 AS x`) locking nullable-bit preservation across UNION branch merge.
- **GFQL type-system T5 — rollout-gate canary for the binder execution path (#1311, #1262 T5)**: Added `graphistry/compute/gfql/rollout.py` with a stable env-driven canary contract (`STRICT_SCHEMA_ENV = "GRAPHISTRY_GFQL_STRICT_SCHEMA"`, `env_bool`, `strict_schema_env_default`, `resolve_strict_schema`) and re-exports from `graphistry.compute.gfql`. Wired the resolver into `binder._strict_schema_mode` so the strict/permissive precedence on the *execution* compile path is now: explicit caller param > catalog `metadata["strict"]` > env-default > loose. Default off — existing loose-mode callers see no behavior change. **Scope:** T5 is complementary to the explicit preflight surface added in #1320/#1321 (`g.gfql_validate(strict=True)`, `g.gfql(..., validate=True)`) which hardcode strict at preflight. T5's env-gate exclusively governs the *execution* compile path's binder default — i.e., what `g.gfql(query)` does when the caller doesn't opt into explicit preflight. This is the canary surface for org-wide rollout. Added focused regression coverage in `graphistry/tests/compute/gfql/test_rollout.py` (39 tests across env-bool truth set, env-default semantics, resolver precedence, and package re-export pin) and `test_rollout_binder_integration.py` (12 tests pinning the binder seam: env-off preserves loose behavior, env-on rejects unknown labels, explicit/catalog tiers still win, valid queries continue to pass under env=strict). Both rollout test files were folded into the existing `test-gfql-core` and `test-pandas-compat-gfql` CI lanes — default-loose path runs with the main pytest invocation, env-on path runs as a follow-on `GRAPHISTRY_GFQL_STRICT_SCHEMA=true` step in the same job (so the canary receipt rides existing matrix axes rather than a new standalone lane). Operator-guidance doc landed at `docs/source/gfql/strict_mode.rst` (added to user-guide toctree) leading with the #1320 preflight API as the explicit operator entrypoint and framing the env-gate as the execution-path canary. With T3.b (#1309), T4 (#1313), and T5 (this) all landed, meta-issue #1262 close criteria are now satisfied.

## [0.55.0 - 2026-05-05]

### Infrastructure
- **CI / supply-chain hardening (PR-G 7a)**: Deprecated all third-party GitHub Actions in favor of native primitives — `styfle/cancel-workflow-action` replaced by a workflow-level `concurrency:` block in `ci-gpu.yml`; `dorny/paths-filter` replaced by an inline `git diff --name-only` shell filter in `ci.yml` (preserves all 6 outputs: `infra`, `python`, `gfql`, `cypher_frontend_ci`, `benchmarks`, `docs`). Configured zizmor `unpinned-uses` rule with a provider safelist (`actions/*`, `github/*`, `pypa/*` permitted on floating refs; everything else must hash-pin) and lowered the workflow-security gate from `--min-severity high` to `medium` so policy violations actually fail CI. Closed 5 PR-B follow-up gaps by adding `persist-credentials: false` to LFS / fetch-depth checkouts in `ci.yml` (×3), `codeql-analysis.yml`, and `publish-pypi.yml`. Also fixed a silent fail-closed bug surfaced during multi-wave review: when `git merge-base` cannot resolve (force-pushed branch with orphaned `event.before`, or PR base rebased mid-flight), the `changes` job now conservatively emits `true` for every output and downstream jobs run, instead of silently emitting `false` and skipping all gated tests (#1221, #1215, #1130).
- **CI / docs**: `test-readme` no longer runs `actions/setup-python` with an EOL Python 3.8 pin. The job now runs markdown lint directly via its Docker image, removing an unnecessary setup step and avoiding intermittent Python toolcache fetch timeouts.
- **CI / build lane**: `test-build` now runs on Python 3.14 with `build-py3.14.lock` instead of a fixed Python 3.8 runner, reducing reliance on EOL interpreter setup while preserving explicit 3.8 compatibility test lanes elsewhere in CI.
- **CI / token hardening**: CI workflows now declare explicit least-privilege default token scope (`permissions: contents: read`) and set `persist-credentials: false` on all checkout steps in `ci.yml` and `ci-gpu.yml`; GPU cancel job keeps a scoped `actions: write` override for run cancellation (#1130).
- **CI / GPU lockdown**: Temporarily disabled `ci-gpu.yml` GPU execution path (including `gpu_public` jobs) while runner availability and PR-D security hardening are addressed; attempted GPU-triggered runs now fail fast with re-enable guidance referencing issue #1130.
- **CI / release permissions**: `publish-pypi.yml` now explicitly declares `contents: read` alongside `id-token: write` for the publish job, keeping release workflow permissions least-privilege and resilient after repository default token permissions were tightened under issue #1130.
- **CI / workflow scanners**: Added `workflow-security.yml` with two checks for workflow changes: `actionlint` (with custom runner-label config in `.github/actionlint.yaml`) and a `zizmor` high-severity gate using `.github/zizmor.yml`. This phase explicitly defers SHA-pin enforcement (`unpinned-uses`) to future unscheduled work.
- **CI / trusted release gate**: `publish-pypi.yml` now binds publishing to environment `pypi-release` (for required-reviewer approvals), verifies pushed publish tags point to commits in `master` history, and restricts manual `workflow_dispatch` publishes to `master`.
- **Release docs / metadata**: Updated publish instructions to pull `master` in fast-forward-only mode (`git pull --ff-only origin master`), require a clean working tree before tagging (`git status --short` should be empty), push only the intended tag ref (`git push origin refs/tags/X.Y.Z`) instead of `--tags`/ambiguous ref pushes, clarified manual publish dispatch as maintainer-only recovery on `master`, added guidance to avoid rerunning already-published versions, and normalized legacy `pypi.python.org` links in `README.md` to `pypi.org`.
- **CI / OIDC context tightening**: `publish-pypi.yml` now verifies repository/workflow identity via `GITHUB_REPOSITORY` + `GITHUB_WORKFLOW_REF` and enforces release-tag format checks before publish. `DEVELOP.md` now documents the required PyPI Trusted Publisher binding (`repository`, `workflow`, `environment`, and trusted refs) so external OIDC policy stays aligned with workflow constraints.
- **CI / release provenance baseline**: `publish-pypi.yml` now adds CycloneDX SBOM generation (`evidence/sbom-cyclonedx.json`), GitHub build-provenance attestation for built distributions (`dist/*.whl`, `dist/*.tar.gz`), and release-evidence artifact upload for auditability. PyPI publish attestations are now enabled for both TestPyPI and PyPI paths.
- **CI / publish mode controls**: `publish-pypi.yml` now uses explicit `release_mode` (`evidence`, `test`, `release`) and split jobs (`build-evidence`, `publish-testpypi`, `publish-pypi`) so dry-run evidence generation does not trigger `pypi-release` approval prompts. Only `release` mode (or tag push) reaches PyPI publish and environment approval.
- **CI / TestPyPI dispatch compatibility**: `publish-pypi.yml` now creates a synthetic runner-local tag (`0.0.dev<run_id>`) for `workflow_dispatch` `release_mode=test` runs so Versioneer emits a PEP 440 uploadable version instead of a local-version (`+g<sha>`) string rejected by TestPyPI.
- **CI / release cooldown enforcement**: `publish-pypi.yml` now installs release build dependencies via pinned `uv` (`uv==0.11.3`) instead of direct pip dependency resolution (`-e .[build]`, `cyclonedx-bom`), so the existing `UV_EXCLUDE_NEWER: "6 days"` policy applies consistently on Python 3.8 publish runners.
- **CI / pip cooldown enforcement cleanup**: direct workflow dependency installs for GPU, DGL, Spark, UMAP/AI torch, and `workflow-security` `zizmor` now run through `uv pip` (with pinned `uv` bootstrap where needed) so `UV_EXCLUDE_NEWER: "6 days"` is the single enforced cooldown path; removed ambiguous `PIP_EXCLUDE_NEWER` workflow env usage.

### Added
- **CI / Polars**: Added `test-polars` CI job (Python 3.9–3.14) with a dedicated `test-polars` lockfile profile; `polars` is now a named `setup.py` extra so the test matrix installs and exercises `test_polars.py` on every PR (#1133).
- **Polars support**: `polars.DataFrame` and `polars.LazyFrame` now work in `plot()`, `materialize_nodes()`, `get_degrees()`, `get_indegrees()`, `get_outdegrees()`, and `hypergraph()`. Polars is an optional dependency — no behavior change when not installed. Upload path uses efficient Arrow conversion (`to_arrow()` with schema-metadata stripping and memoization); compute/hypergraph paths coerce to pandas at entry. `LazyFrame` is materialized via `.collect()` at each boundary. Adds `test_polars.py` with 17 tests; skips gracefully when polars is absent (#1133).
- **Validation / settings + axis contracts (#1240, #1239, #1251)**: Added reusable public validation/settings contracts under `graphistry.validate` including `URL_PARAM_NAMES`/`REACT_SETTING_NAMES` (and set forms), `normalize_url_params()` / `normalize_react_settings()`, axis URL default contracts (`RADIAL_AXIS_URL_DEFAULTS`, `LINEAR_AXIS_URL_DEFAULTS`, `axis_url_defaults()`), and typed axis payload contracts (`AxisRow`, `AxisBounds`, `RingContinuousAxis`, `RingCategoricalAxis`, plus centralized allowed-field constants). GFQL call validation now deep-validates `ring_continuous_layout.axis` and `ring_categorical_layout.axis` against these contracts, and `gfql_remote(persist=True)` metadata hydration now round-trips and reapplies URL params/defaults correctly after server persistence.
- **Dataset metadata hydration helper (#1252)**: Added `graphistry.from_dataset_id(...)` / `GraphistryClient.from_dataset_id(...)` to fetch `/api/v2/upload/datasets/{id}`, tolerate wrapped (`{"data": ...}`) and flat payloads, normalize legacy encoding payloads (`node_encodings`/`edge_encodings`) into plottable metadata shape, hydrate bindings/encodings/style/url params, and materialize a dataset URL on the returned `Plottable`.
- **Declarative React-shape encoding dispatcher (#1250)**: Added `g.apply_encodings(...)` / `graphistry.apply_encodings(...)` for React-style payloads (`encodePointColor`, `encodeEdgeColor`, `encodePointSize`, `encodePointIcons`, `encodeEdgeIcons`, `encodeAxis`) with strict/autofix validation behavior and parity-focused tests.

### Fixed
- **GFQL / cuDF row pipeline**: Hardened list+scalar concat execution to preserve cuDF-native row tables across fallback paths (including null/empty list edges), and reduced eager host-conversion in row-type probes to avoid unnecessary `to_pandas()` pressure in constrained GPU-sharing environments. This keeps `vals + score` / `score + vals` semantics aligned across pandas and cuDF while improving vectorized-path stability on RAPIDS 25.02/26.02.

### Tests
- **GFQL / cuDF coverage amplification**: Added explicit cuDF regression coverage for list+scalar concat in both splat directions with empty-list and null-scalar/null-list edge cases. Validated amplified GFQL suites on `dgx-spark`: RAPIDS 26.02 full row-pipeline + parser/lowering passes; RAPIDS 25.02 passes targeted amplified subsets, with remaining instability isolated to existing cuDF host-conversion paths under shared-memory pressure.

### Internal
- **GFQL / Cypher compiler (S4 compatibility-surface reduction, #1305, #1260)**: Reduced `CompiledCypher*` accessor surface by retiring planner/metadata compatibility properties no longer required by active compile/runtime paths. Removed from `CompiledCypherQuery`: `connected_optional_match`, `connected_match_join`, `query_graph`, `scope_stack`, and derived `logical_plan_route`; removed derived `logical_plan_route` from `CompiledGraphBinding` and `CompiledCypherGraphQuery`. Runtime/compile wiring now reads canonical nested payloads from `execution_extras` directly (`gfql_unified.py`, `reentry/runtime.py`, lowering attach helpers), preserving execution behavior while shrinking deprecated inspection surface. Added regression locking in `test_lowering.py` via canonical `execution_extras`/logical-plan assertions.
- **GFQL type-system T2 — binder strict schema validation hooks (#1302)**: Added binder-time strict schema checks in `graphistry/compute/gfql/frontends/cypher/binder.py` against `GraphSchemaCatalog` for missing labels/properties across MATCH patterns, WHERE predicates (including expr-tree path), and projection/unwind/call expressions. Diagnostics are deterministic and include alias/field/stage context with sorted availability hints. Strict-mode gating preserves loose/default behavior unless strict mode is enabled. Added focused regression coverage in `graphistry/tests/compute/gfql/cypher/test_binder.py` for admitted/rejected shapes and targeted strict/loose intersection amplification.
- **GFQL type-system T3 — type/nullability metadata propagation contract (#1300, #1262 T3)**: Added `graphistry/compute/gfql/ir/metadata.py` exposing a stable helper surface over the type/nullability metadata BoundIR/LogicalPlan already carry: `is_nullable`, `with_nullable`, `widen_to_nullable`, `column_logical_type`, `column_is_nullable`, `merge_types`, `bound_variable_type`, and `bound_variable_is_nullable`. Helpers treat `ScalarType.nullable` as the only LogicalType-level nullable bit today and pass `NodeRef`/`EdgeRef`/`PathType`/`ListType` through unchanged; `bound_variable_is_nullable` exposes `BoundVariable.nullable` directly so downstream passes asking "is this variable nullable" do not silently drop the binder-recorded bit on structural variables. Extended the LogicalPlan verifier with invariant 6 — type propagation continuity across a unary op's `input` slot: shared columns must agree on kind family (NodeRef/EdgeRef/ScalarType/PathType/ListType) and ScalarType nullability is monotone-widening, with `Filter`, `PatternMatch`, `SemiApply`, and `AntiSemiApply` carved out as the row-dropping operators that may legitimately narrow nullability. The check is skipped when either schema has no columns so existing planner-emitted plans that initialise `output_schema=RowSchema()` remain valid until the schema-population slice lands. Added `graphistry/tests/compute/gfql/test_ir_type_propagation.py` (61 tests) covering helper contract surface and verifier pass/fail cases (kind mismatch, nullability narrowing on Project/Distinct/OrderBy, Filter and PatternMatch carve-outs, dropped columns, structural-type pass-through, list-element recursion) plus a seam-amplification class that pins T3's helper + invariant-6 contract on plan shapes the post-#1303 lowering split (`projection_planning.py`, `cypher/reentry/runtime.py`) emits. Consolidated three existing inline patterns onto helpers within `ir/`: the two `isinstance(typ, ScalarType) and ... typ.nullable` checks inside `verifier.py` (invariant 5 optional-arm at line 188; invariant 6 nullability monotonicity at line 295) onto `is_nullable`, plus the BoundVariable read in `query_graph.py:224` (`is_required = not var.nullable`) onto `bound_variable_is_nullable`. Two further consolidation candidates were intentionally deferred under the cross-PR coordination guardrails: `binder.py:151` (`existing.nullable or branch_var.nullable` union merge — sits in T2 #1302's hot zone) and `lowering.py:571` (`variable.nullable or bool(variable.null_extended_from)` — sits in #1295/#1303's recently-landed hot zone). Those will land in a follow-on **T3.b slice tracked in #1309** once the sibling lanes settle. Helpers are also re-exported from `graphistry.compute.gfql.ir` (the package surface) so external adopters don't need to reach into the deep `ir.metadata` path.
- **GFQL / Cypher reentry cleanup — retire dual-contract scalar reentry extras path (#1294, #1260 S1)**: Removed legacy `CompiledCypherExecutionExtras` fields `scalar_reentry_alias` / `scalar_reentry_columns` and migrated runtime/compile branching to the canonical `reentry_plan` contract (`scalar_only` / `free_form` / whole-row lanes). `_execute_compiled_query_with_reentry` now dispatches scalar-only reentry via `ReentryPlan.scalar_columns` instead of legacy fields, lowering extras threading no longer forwards legacy scalars through `_execution_extras_with`, and whole-row reentry dispatch now requires a `ReentryPlan` (retiring the residual projection-contract fallback path). Added regression coverage locking absence of legacy extras fields and scalar-column plan parity in `test_lowering.py`.
- **GFQL type-system T1 — schema contract + canonical naming alignment (#1296)**: Stabilized the IR schema-catalog contract in `graphistry/compute/gfql/ir/compilation.py` while preserving existing `GFQLSchema is GraphSchemaCatalog` alias behavior. Added `GraphSchemaCatalog.from_schema_parts(...)` to normalize iterable inputs into frozen-set contract shapes and copy metadata safely, plus canonical accessors (`node_id`, `edge_source`, `edge_destination`) and membership helpers (`has_node_column`, `has_edge_column`) to provide a minimal stable interface for follow-on T2/T3 schema-validation and type-propagation lanes under #1262/#1259. Added focused contract tests in `graphistry/tests/compute/gfql/test_ir_compilation.py` and validated adjacent M0B conformance coverage remains green.
- **GFQL / Cypher monolith shrinkdown — extract bounded reentry glue from `lowering.py` (#1295, #1260 S2)**: Moved 17 reentry helpers (16 public + carry-internal `_literal_limit_value`, ~470 LOC) out of `graphistry/compute/gfql/cypher/lowering.py` into a new `graphistry/compute/gfql/cypher/reentry/` subpackage with four focused modules: `naming.py` (hidden-column / carry-name conventions), `scope.py` (alias-scope traversal for hidden reentry references), `carry.py` (prefix carry-column / order helpers, including `_literal_limit_value`), and `rewrite.py` (AST/query rewriters that retarget reentry expressions onto carried columns). The 16 public names are re-exported from `lowering.py` so existing callers (`from graphistry.compute.gfql.cypher.lowering import _reentry_hidden_column_name`) keep working unchanged; the moved modules pull lowering-internal helpers (`_unsupported`, `_unsupported_at_span`, `_render_expr_node`, `_rebuild_expr_node`, `_rewrite_expr_identifiers`, `_rewrite_where_clause_and_resync`, `_first_pattern_node_alias`, `_parse_row_expr`) lazily inside function bodies to avoid circular imports at module load. `carry.py` declares `ResultProjectionPlan` as a `TYPE_CHECKING`-only forward-string back-edge to lowering. `lowering.py` shrinks materially after the move; the orchestrator (`_compile_bounded_reentry_query`) and `_map_terminal_reentry_query` stay in `lowering.py` and are deferred to a follow-on monolith-shrinkdown slice.
- **GFQL / Cypher lowering — admit free-form carried-property bridge WHERE+RETURN shape (#1275)**: Extended bounded reentry lowering to admit intermediate free-form `MATCH` shapes where trailing predicates and projections reference carried alias properties (for example `WHERE c.id = x.id` and `RETURN x.id`) by wiring `_rewrite_multi_whole_row_prefix(...)` into the free-form lane, threading `multi_alias_carries` into `ReentryPlan.aliases` + expression rewrite, and removing the prior conservative carried-property failfast. Also fixed a structured-WHERE rewrite gap in reentry lowering: reentry `WhereClause` instances with `expr_tree=None` (predicate-only form) are now rewritten/resynced instead of being skipped/dropped, preventing runtime alias-validation failures on carried-property bridge predicates. Added/converted positive execution tests (including cuDF parity guard) for bridge WHERE and bridge WHERE+RETURN variants in `test_lowering.py` while preserving adjacent #1263 regression coverage.
- **GFQL / Cypher runtime — admit multi-prefix-row free-form intermediate MATCH (#1285, #1263 follow-up)**: Replaces the single-row-only failfast in `_compiled_query_freeform_reentry_state` with a per-row union loop in `_execute_compiled_query_with_reentry`, mirroring the scalar-only multi-row pattern from #1047. New `_freeform_broadcast_row_to_nodes` helper isolates per-row hidden-carry broadcast; the outer dispatcher loops over prefix rows, runs the suffix as a global MATCH per row, and unions results via the existing engine-polymorphic `_union_scalar_reentry_results`. Cartesian semantics fall out naturally — every prefix row × every trailing-MATCH row appears in the output. Out of scope (preserved as failfasts): `optional_reentry + multi-row free-form` (mirrors the scalar lane's existing guard at #1047). Carried-property bridge admit landed separately in #1287. Tests retargeted: the prior `..._failfast_rejects_..._on_multi_row_prefix` is now `..._executes_..._on_multi_row_prefix` (positive). New tests cover Cartesian semantics (2 prefix × 2 trailing = 4 rows; each pair appears twice), cuDF parity, and the OPTIONAL MATCH failfast. Pre-existing simple (single-row) free-form admits from #1279 stay green.
- **GFQL / Cypher lowering — #1273 acceptance slice admits scalar multi-alias WITH shape A**: First-stage bounded reentry now admits `MATCH ... WITH a.id AS a_id, b.id AS b_id ... MATCH ...` multi-alias scalar/property projections (shape A) while keeping whole-row multi-alias carries (for example `WITH a, b`) outside the admitted lane. The admission gate is explicitly narrowed to scalar/property projections only, so known TCK xfail contract shape `WITH n, x` (`with-where3-3`) remains fail-fast and unchanged pending broader #1273 closure. Tests were converted to positive execution assertions for the admitted shape, and remaining rejected shapes continue to point explicitly to #1273.
- **GFQL / Cypher row-boolean residual topology amplification (#1219)**: Added two cross-alias OR stress tests in `test_lowering.py` for previously under-covered topology classes: (1) disconnected cartesian-product `MATCH (a:A), (b:B)` with `WHERE a.x = 1 OR b.y = 2`, and (2) broader two-hop fanout `MATCH (a:A)-->(m:M)-->(b:B)` with the same disjunction. These lock row-wise disjunction semantics over wider join/fanout shapes on top of the existing 2x2 cross-alias union test.
- **GFQL / predicate pushdown safety — quote-aware null-safety classification hardening (#1219)**: `is_null_rejecting()` now masks quoted/backticked segments before scanning for boolean operators and null-safe forms (`IS NULL`, `IS NOT NULL`, `COALESCE`, `NULLIF`). This closes false-safe substring matches like `n.note = 'x is not null'` / `'coalesce('` that could previously be misclassified as null-safe for OPTIONAL-arm pushdown. Added regression coverage in `test_pushdown_safety.py` and pass-level lock in `test_predicate_pushdown_pass.py` to ensure quoted literal text does not trigger null-safe admission.
- **GFQL / predicate pushdown safety — whitespace-delimited OR detection hardening (#1219)**: `is_null_rejecting()` now normalizes unquoted whitespace and detects boolean operators via word-boundary token checks instead of exact `" and "` / `" or "` substrings. This closes a false-safe gap where newline/tab-delimited OR compounds (for example `n IS NULL\\nOR n.age > 5`) could bypass conservative OR handling and be incorrectly pushed into OPTIONAL arms. Added regression coverage in `test_pushdown_safety.py` plus a pass-level lock in `test_predicate_pushdown_pass.py`.
- **GFQL / Cypher row-boolean policy-boundary audit (#1219)**: Added `test_where_row_boolean_policy_boundary.py` to explicitly map current support boundaries before any future reject-subset gate decision. The suite locks parser/binder routing for structured/tree/mixed WHERE forms (including OR/NOT/XOR and pattern+row mixes), locks top-down execution behavior for representative row-boolean shapes, and pins known unsupported pattern-existence forms (`NOT((pattern))`, `exists { ... }`) as explicit validation failures. This codifies current behavior and provides a concrete evidence baseline for future policy changes.
- **GFQL / Cypher parser — quote-aware pattern-existence pre-scan (#1219)**: `_check_unsupported_syntax_patterns()` now masks quoted/backticked segments before applying pattern-existence unsupported-form regex checks. This fixes false-positive `unsupported-cypher-query` rejections for row-only queries where string literals contain lexemes like `exists { ... }` or `not((a)-...)`, while preserving rejection of true pattern-existence expressions. Added parser and policy-boundary regression coverage.
- **GFQL / Cypher parser — comment-aware pattern-existence pre-scan amplification (#1219)**: Extended the same unsupported-form pre-scan shielding to ignore `// ...` and `/* ... */` comment bodies. This closes an additional false-positive lane where comment text containing `exists { ... }` / `not((a)-...)` previously triggered `unsupported-cypher-query` on otherwise valid queries. Added narrow parser lexical-matrix tests and broader row-boolean boundary runtime checks with comment-wrapped lexemes.
- **GFQL / Cypher parser — pattern-existence boundary tightening for labeled/typed `NOT((pattern))` forms (#1219)**: Broadened unsupported-form pre-scan detection for `NOT((...))` pattern existence so node labels/properties and richer relationship tokens no longer bypass fail-fast rejection (for example `NOT((n:Admin)-[:R]->())`). Added parser, lowering, and policy-boundary regressions locking rejection of these variants while preserving valid row-boolean execution paths.
- **GFQL / Cypher lowering — runtime carry forwarding through trailing WITH narrowing (#1272, #999 partial)**: Fixed the IC5 sub-A collect/unwind reentry residual where carried scalars could degrade to null/NaN across a trailing `WITH d, bid` stage. Hidden reentry-property references are now excluded from one-source alias guard counting while still forcing bindings-row lowering for stages that reference hidden carry columns, so carry fields survive narrowing and remain readable in subsequent RETURN/ORDER BY. Updated regression coverage by converting the two #1272 failfast locks into positive execution assertions for both plain trailing-WITH and ORDER BY/LIMIT variants.
- **GFQL / Cypher lowering — residual multi-source row-projection failfast now points to issue #1273**: Remaining unsupported one-MATCH-source row-lowering residuals now raise the same `E108` boundary with an explicit `#1273` pointer so rejected shapes route directly to the tracked closure lane. Updated rejection-lock tests assert the issue pointer is present in emitted validation messages.
- **GFQL / Cypher lowering — admit simple free-form intermediate MATCH after WITH (#1263, #999 partial)**: Lifts the failfast at the `first_alias != reentry_alias` site of `_compile_bounded_reentry_query` for the conservative case: trailing MATCH whose first alias is not in the prefix WITH's carried whole-row set, with no carried-alias property reference in the trailing scope. Three-commit shape: (1) IR adds `ReentryPlan.free_form: bool = False` to mark the new shape (`graphistry/compute/gfql/cypher/reentry_plan.py`); (2) compile sets `reentry_alias = first_alias` and `non_source_alias_names = whole_row_carried` so the trailing MATCH compiles as a regular fresh-MATCH and the existing property-carry rewriter (#1248) treats every carried alias as non-source (`graphistry/compute/gfql/cypher/lowering.py`); (3) runtime adds `_compiled_query_freeform_reentry_state` in `gfql_unified.py` — for a single-prefix-row, broadcasts every `__cypher_reentry_*` hidden column from the prefix row onto every base node and returns `start_nodes=None` so the suffix runs as a global MATCH and the row pipeline carries the broadcast values through whichever alias the trailing MATCH binds. Compile-time failfast added for the carried-property variant (`free_form` AND any `<carried>.<prop>` ref in trailing scope) — the existing demote (#1071) + property-rewriter (#1248) chain double-wraps the synthesized hidden column name, and closing that case requires a rewrite-order refactor that lands as its own focused follow-up. Runtime-side multi-prefix-row free-form raises a clear failfast pointing at the multi-row follow-up. Tests retargeted: `..._failfast_rejects_intermediate_reentry_match_with_no_carried_source` → `..._failfast_rejects_intermediate_reentry_match_with_carried_property_in_trailing_where`; `..._failfast_rejects_simple_freeform_intermediate_reentry_match` → `..._executes_simple_freeform_intermediate_reentry_match`. Adds cuDF parity test and a multi-prefix-row failfast regression. Three TCK xfail-contract scenarios admitted to `MATCHES_EXPECTED` (`expr-typeconversion2-7`, `expr-typeconversion3-5`, `expr-typeconversion4-7` — all `MATCH (single-node) WITH * MATCH (n) RETURN <typecast>(n.<prop>)` shape) (#1263, #999, #989).
- **GFQL / Cypher lowering — scoped failfast for free-form intermediate MATCH after WITH (#1263, #999 partial)**: Replaced the generic `Cypher MATCH after WITH currently requires the trailing MATCH to start from the same carried node alias` error at `_compile_bounded_reentry_query` with a `#1263`-scoped error that names the LDBC SNB IC3 endpoint and points at the design doc for closure. The scoped wording calls out the gap shape — trailing MATCH whose first alias is not in the prefix `WITH`'s carried set — so users can identify whether their query falls into this lane or one of the other open IC3 sub-cases. Two regression-lock tests added: `test_string_cypher_failfast_rejects_simple_freeform_intermediate_reentry_match` (single-alias prefix; isolates the free-form gate without the slice 4.3a/b bare-ref interaction) and `test_string_cypher_failfast_rejects_intermediate_reentry_match_with_no_carried_source` retargeted from the prior #1256 wording. Closure of the gap (admitting the trailing MATCH as a fresh seed pattern that cross-joins with the carried row table at runtime) remains follow-up under #1263.
- **AI skills / workflow**: Updated the local `plan` skill template to reflect current pygraphistry validation commands, and added a new `review` skill with phased multi-wave review flow, adversarial confirmation, and explicit GPU validation guidance (local `docker/test-gpu-local.sh` or `dgx-spark` evidence path when no local GPU is available).
- **GFQL / Cypher lowering — secondary whole-row carry survives chained reentry boundaries (#1256, #989, #999 partial)**: Two extensions to `_demote_secondary_whole_row_aliases` in `graphistry/compute/gfql/cypher/lowering.py` so multi-alias carry survives a chained reentry compile. (1) **Forwarding-item drop** — bare-identifier projection items in downstream `WITH` stages whose name is a secondary alias are dropped at compile time (the same intent as slice 4.3c, integrated into the post-#1071 active rewrite path). Without this, a forwarding pattern like `WITH a, x, friend, ...` triggered the bare-ref failfast even though the carry already lives as a hidden scalar on the reentry-source's row table. (2) **Hidden-column forwarding** — for every `(secondary_alias, prop)` reference collected from trailing clauses, the synthesized `__cypher_reentry_<S>_<X>__` hidden alias is appended as a bare passthrough item to every downstream `WITH` stage so each recursive `compile_cypher_query` call sees it as a scalar carry. Without this, the inner compile failed alias resolution on the rewritten hidden identifier (`Unknown Cypher alias '__cypher_reentry_x_id__' in RETURN clause`) once a chained reentry stage narrowed the projection scope. New positive tests cover (a) chained reentry where the trailing MATCH continues to use the same primary alias, (b) chained reentry where the source is rebound between boundaries (`MATCH (a)-[:R]->(friend) ... MATCH (friend)-[:S]->(c)`), and (c) multi-alias `DISTINCT` forwarding through a single boundary. New failfast test pins the remaining gap — a trailing MATCH that does not start from any carried alias (free-form intermediate MATCH, the LDBC SNB IC3 prefix shape) — to the existing scoped error so future closure of that lane is regression-locked. Closes the chained-reentry portion of #1256; the free-form intermediate-MATCH case remains open follow-up.
- **GFQL / Cypher lowering — `ReentryPlan` IR + multi-alias whole-row carry slices (#989, #1026, #999 partial)**: Introduces an explicit `ReentryPlan` + `CarriedAlias` dataclass (`graphistry/compute/gfql/cypher/reentry_plan.py`) as the compile-time contract between a prefix `WITH` stage and the trailing `MATCH`, replacing the implicit handshake spread across tuple returns from `_bounded_reentry_carry_columns`, the `scalar_reentry_alias` / `scalar_reentry_columns` fields on `CompiledCypherExecutionExtras`, and runtime contract re-extraction in `_compiled_query_reentry_contract` (#987 step 1). Plan is exposed via `compiled_query.reentry_plan` and threaded through `_map_terminal_reentry_query` + `_attach_graph_context`. Builds three additional admit slices on top of the #1071 lift: (1) **slice 4.3a** lifts the residual single-whole-row gate at the compile site (`lowering.py`) and runtime contract (`gfql_unified.py`) so `WITH a, x` admits whenever only the trailing-MATCH source alias is referenced downstream — `ReentryPlan.aliases` records all whole-row aliases as `CarriedAlias` entries, with downstream non-source-alias bare references emitting an actionable failfast pointing to #989; (2) **slice 4.3b** adds a compile-time prefix rewrite (`_rewrite_multi_whole_row_prefix`) that turns `WITH a, x` into `WITH a, x.id AS __carry_x__id__` for every property of `x` referenced in trailing clauses (collected via `_collect_non_source_alias_property_refs` walking `WhereClause.expr_tree`, `ProjectionStage.where`, `ReturnItem`, `OrderItem`), and AST-rewrites trailing `<non_source>.<prop>` references to property access on the reentry-alias's hidden column — closes the multi-alias case of `#1026` regression-lock (`MATCH (a), (x) WITH a, x OPTIONAL MATCH (a)-->(b) RETURN x.id, b.id` now executes correctly with left-outer-join semantics, previously raised `GFQLValidationError`); (3) **slice 4.3c** drops bare carried-alias items at compile time when downstream `WITH a, x, y, collect(...)` re-projects them, so the bare-ref failfast does not false-positive on forwarding patterns. Adds 5 new positive/structure tests + 2 failfast-scope tests, retargets one prior `pytest.raises(GFQLValidationError)` regression-lock to a positive row assertion, and adds the multi-alias `OPTIONAL MATCH` regression test `test_issue_1026_multi_alias_with_optional_match_carries_secondary_property`. Cross-reentry-boundary forwarding (carry survival across `MATCH (a)-[:KNOWS]-(friend)`, the IC3 LDBC SNB shape) remains follow-up work tracked as #999 / slice 4.3d (#989, #1026, #999, #987).
- **GFQL / Cypher lowering — multi-alias carry through `WITH` before MATCH re-entry (#1071)**: Lifted the residual constraint that `WITH` before a MATCH re-entry must project exactly one whole-row node alias. The local Cypher compiler now accepts patterns like `MATCH (p)-[:KNOWS]-(friend) WITH p, friend MATCH (friend)-[:IS_LOCATED_IN]->(c) RETURN p.firstName, c.name` (LDBC SNB IC1 shape). Implementation pre-rewrites the prefix `WITH` in `_compile_bounded_reentry_query`: the trailing-MATCH primary alias is preserved as the sole whole-row carry; secondary aliases are demoted to scalar property carries via synthesized `S.X AS __cypher_reentry_<S>_<X>__` items, with downstream `S.X` references rewritten to bare hidden identifiers that compose with the existing single-alias carried-scalar machinery (#1047 / #1068). Returning a secondary alias as a whole-row entity (`RETURN s`) and re-binding a secondary alias as a node variable in the trailing MATCH remain unsupported with precise errors. Two prior failfast tests retargeted to assert correct multi-alias behavior; new tests cover IC1-shape, three-alias carry, and the secondary-whole-row-return rejection.
- **GFQL / Cypher lowering — OR/XOR around pattern predicates (#1236, #1031 slice 4)**: Local Cypher `WHERE` boolean trees now support disjunctive compositions that mix pattern-existence leaves with row expressions (for example `pattern OR expr`, `pattern XOR expr`). Lowering rewrites pattern leaves into correlated `semi_apply_mark(...)` row pre-filters that emit boolean marker columns, then evaluates the rewritten boolean expression in `where_rows(...)`. Added direct row-pipeline/safelist coverage for `semi_apply_mark` plus parser/lowering runtime regression tests for OR/XOR-around-pattern query shapes.
- **GFQL / Cypher residual cleanup (#1226, #1219)**: Retired `graphistry/compute/gfql/expr_split.py` by migrating top-level-AND splitting to `predicate_pushdown.py` (`split_top_level_and_conjuncts`) and updating conformance coverage to target the migrated splitter path. Fixed primitive literal atom fallback text in parser boolean-tree construction so `atom_text` now preserves Cypher keyword casing (`true`/`false`/`null`) instead of Python casing. Tightened optional-arm pushdown null-safety guardrails by treating OR-compound predicates as conservatively null-rejecting (disjunct-level alias analysis remains out of scope), with new regression coverage for mixed-alias `IS NOT NULL OR ...` forms.
- **GFQL / Cypher lowering — WHERE NOT (pattern) anti-semi execution (#1031 slice 2 phase 2b)**: `WherePatternPredicate(negated=True)` no longer hard-fails at lowering. The compiler now emits a row pre-filter call (`anti_semi_apply`) for negated pattern predicates in both general MATCH lowering and connected OPTIONAL MATCH clause lowering, with per-predicate validation (must include relationship, must not introduce new aliases, must share bound aliases). Added `anti_semi_apply` row-pipeline runtime operation + call-safelist entry, plus row-table base-graph context preservation needed for correlated bindings execution. New tests cover compile shape (`row_pre_filters` emission) and runtime behavior for `MATCH (n) WHERE NOT (n)-[:R]->()` (including mixed row-expression + NOT-pattern filtering), plus connected `OPTIONAL MATCH ... WHERE NOT (pattern)` filtering/null-fill semantics. Full `cypher/test_lowering.py` suite passes (756 passed / 66 skipped) and touched-module mypy is clean.
- **GFQL / Cypher parser + ast_normalizer — NOT-pattern AST plumbing (#1031 slice 2 phase 2a)**: Top-level `WHERE NOT (pattern)` shapes (e.g. `WHERE NOT (n)-[:R]->()`) now parse cleanly and lift into `WhereClause.predicates` as `WherePatternPredicate(negated=True)` entries instead of tripping the legacy "cannot yet be mixed with generic row expressions" E108.  `_split_top_level_and_pattern_leaves` adds a top-level `not(pattern_atom)` case that strips the NOT and emits the inner pattern as a negated leaf; `_build_where_with_pattern_lift` accepts both positive and negated leaves and emits one `WherePatternPredicate` per leaf with the matching `negated` flag.  ast_normalizer's `_rewrite_where_pattern_predicates_to_matches` partitions into positive (rewrites to appended MatchClause as before) vs negated (passes through to lowering).  Lowering now distinguishes the two cases: positive `WherePatternPredicate` still raises "must be rewritten before lowering" (defensive — slice 3 already rewrites all positives in ast_normalizer); negated raises a scoped "Cypher WHERE NOT (pattern) anti-semi-join lowering is not yet supported" pointing the way for the engine half (path-C row-pipeline anti-join, see `plans/1031-slices-2-3-4/findings/slice-2-scope.md`).  Adds `test_parse_lifts_top_level_not_pattern_to_negated_predicate` and `test_string_cypher_failfast_rejects_negated_pattern_until_slice2_lowering`.  De Morgan compositions, OR-around-pattern, and double-NOT remain rejected at the lift step (slice 4 / future).  Phase 2a only — runtime (anti-semi-join lowering) ships in a follow-up sub-PR (#1031).
- **GFQL / Cypher row-boolean residual matrix + guardrails (#1219 hardening)**: Locks compositional row-boolean WHERE shapes that #1217's Earley swap admitted but its initial test surface didn't cover.  Adds 11 native tests: nullable NOT/OR over a 4-row 3VL fixture (`NULL OR T = T`); N-ary OR (3 branches) + duplicate-branch companion isolating rightmost-drop associativity bugs; De Morgan equivalences (`NOT (A OR B)` ≡ `NOT A AND NOT B`; `NOT (A AND B)` ≡ `NOT A OR NOT B`) parametrized to assert both per-form expected rows AND the form-equivalence; double negation; XOR symmetric difference + XOR with NULL preserving 3VL; mixed-string-numeric AND inside OR exercising `_StringAllowingComparisonMixin` GT path; unit test locking `boolean_expr_to_text(BooleanExpr(op="pattern", ...))` round-trip for the (currently unreachable) defensive branch.  Three docstring guardrails: `expr_split.split_top_level_and` documents AND-only intent + the `_combine_conjuncts` AND-recombine mechanism that makes a hypothetical `split_top_level_or` silently incorrect; `predicate_pushdown._split_conjuncts` mirrored guard naming the failure mode; `_boolean_expr_text.boolean_expr_to_text` explicit `op == "pattern"` branch with both unreachability paths documented.  No production-code behavior change.  Closes the residual-frontier portion of #1219; deeper compositional shapes beyond current fixtures remain tracked under that issue (#1219, #1227).
- **GFQL / Cypher row-boolean residual matrix — cuDF parity follow-up (#1219 task 3)**: Parameterized the #1227 residual row-boolean test block across pandas and cuDF engines (`engine in [None, "cudf"]`) with runtime-gated cuDF execution and backend-stable row extraction for assertions. This extends the residual matrix coverage to cuDF paths without changing row-boolean semantics (#1276).
- **GFQL / Cypher parser + ast_normalizer — multi-positive WHERE pattern predicates (#1031 slice 3)**: AND-joined positive WHERE pattern predicates (`WHERE (n)-[:R]->() AND (n)-[:T]->()`) now lift into structured `WhereClause.predicates` as N `WherePatternPredicate` entries.  The ast_normalizer packs them into a single appended `MatchClause` whose `patterns: Tuple[Tuple[PatternElement, ...], ...]` carries one tuple per predicate (multi-pattern cartesian within MATCH), preserving the lowering invariant that only the FINAL match is connected — pre-binding seeds remain node-only.  Per-predicate validation (must include a relationship; cannot introduce new aliases) runs independently before the lift.  Removes the legacy `len(pattern_leaves) > 1` gate in `parser.py::_build_where_with_pattern_lift` and the corresponding gate in `ast_normalizer._rewrite_where_pattern_predicates_to_matches`.  Refactors `pattern_atom` to split the greedy `WHERE_PATTERN` lexer token (which gobbles `pattern AND pattern AND ...` chains as a single match) back into individual pattern-item texts via `_WHERE_PATTERN_ITEM_RE.finditer` and emit one `BooleanExpr(op="pattern")` per item, joined by an AND-tree via `_rebuild_and_tree`.  Adds `test_gfql_executes_multi_positive_where_pattern_predicates_as_intersected_seed` and updates the legacy rejection test to assert the new lift + compile shape.  Closes #1031 slice 3 (#1031).
- **GFQL / Cypher lowering**: Connected `MATCH + OPTIONAL MATCH` compilation now supports row-boolean `WHERE` expressions (`OR`/`NOT`/`XOR` and mixed row predicates) by carrying non-lowerable expressions into post-binding `where_rows(...)` filters for base and optional arms, preserving null-extension behavior while expanding supported disjunction shapes (#1219, #1224).
- **GFQL / Cypher parser**: switched the Cypher parser from Lark's LALR(1) backend to Earley.  *Earley's broader unification incidentally lifts the implicit LALR rejection on row-side OR/NOT/XOR among row predicates.  Coverage validated empirically across the risky shapes available to current fixtures: simple homogeneous AND/OR/NOT (correct rows); cross-alias OR with predicate-pushdown candidates (correct union — pushdown leaves the OR intact past the join); OPTIONAL MATCH + WHERE OR (the pre-existing OPTIONAL-MATCH-projection validator gates the projection shape regardless of WHERE — including the OR variant); type-coerced OR against a mixed-type Series (the call executor wraps pandas's `TypeError` as `GFQLTypeError(E303)` via the generic unsupported-row-expression path).  No silent wrong-rows surfaced in the shapes exercised; deeper compositional shapes (NOT inside OR with nullable arms, N-ary OR associativity, mixed-string-numeric AND inside OR, De Morgan compositions) are tracked under #1219.*  This eliminates four LALR-induced workarounds: the 3 dedicated pattern-shape `where_clause` grammar alternatives (now collapsed into a single `WHERE_PATTERN -> pattern_atom` leaf in `?primary`), `_canonicalize_where_single_pattern_and_expr` (regex source-rewrite that reordered `expr AND pattern AND expr` to `pattern AND <rest>` so LALR could match), `_mixed_where_pattern_expr_error` (pre-flight rejector replaced with a structural lift in `generic_where_clause`), and the `parse_cypher` `except LarkError` retry block.  `BooleanExpr.op` literal extended with `"pattern"` plus a new `BooleanExpr.pattern` payload field; the `pattern_atom` transformer wraps `WHERE_PATTERN` tokens as boolean-tree leaves; `_split_top_level_and_pattern_leaves` + `_rebuild_and_tree` + `_build_where_with_pattern_lift` extract pattern leaves from `expr_tree` into `WhereClause.predicates` as `WherePatternPredicate` entries before lowering.  Strict-improvement consequences (Earley accepts what LALR rejected): `WHERE expr OR expr` now parses as a structured `or` tree; `WHERE expr AND (expr OR expr)` parses as `and(left, or(...))`; `WHERE n:Label AND n.prop = X` routes through structured `where_predicates`; mixed label+property+string-comparison shapes work via the paired `_StringAllowingComparisonMixin` fix in `comparison.py`.  Slice 2/3/4 of #1200 territory (NOT-pattern, multi-positive-pattern, OR/XOR-around-pattern) emit explicit `unsupported` errors at the lift step.  1551 GFQL tests pass; the matching `tck-gfql` branch (`issue-1031-grammar-mixed-where-pattern-expr`) carries 8 paired contract refinements: `match-where1-10` lifted to UNEXPECTED_SUCCESS; `match-where5-{1,2,3}` + `expr-comparison2-1` + `with-where5-3` migrated to a new TYPE_ERROR_KEYS bucket (string-comparison-on-mixed-Series wraps as `GFQLTypeError(E303)`); `match-where5-4` upgraded to MATCHES_EXPECTED (Earley + 3-valued OR makes `WHERE i.var > 'te' OR i.var IS NOT NULL` semantically correct); `with2-1` filed under WRONG_ROW_KEYS (WITH-pipelined join now parses + executes but rows differ from oracle — separate gap); `with-where5-3` demoted from PROMOTION_ROW_KEYS (#1031, #1217).
- **GFQL / Comparison predicates**: extended `EQ`'s pre-existing string-accepting `_normalize_value` + `_validate_fields` overrides to its sibling comparison ops `NE` / `GT` / `LT` / `GE` / `LE` via a new `_StringAllowingComparisonMixin`.  Each `__call__` now handles `isinstance(self.val, str)` (pandas Series supports lexicographic `>`/`<`/`!=` on strings natively).  The strict raw-string rejection on the base `ComparisonPredicate` stays (still applies to `Between` and any direct-IR constructors where datetime-vs-string ambiguity matters).  Closes a latent gap surfaced by #1031's Earley swap, which unifies label + comparison routing and exposed that `WHERE prop OP 'string' AND <label>` patterns previously sidestepped `ComparisonPredicate` via raw-expr text (#1031, #1217).
- **GFQL / Cypher — `WhereClause.expr` field removal (closes #1213, completes #1200)**: Final slice of the umbrella. Drops the legacy raw-text `WhereClause.expr: Optional[ExpressionText]` field now that all production readers (binder, lowering, ast_normalizer) consume `expr_tree`-derived text via `boolean_expr_to_text()`. Sub-PR D removed the `expr=` argument from every `WhereClause(...)` writer site (3 in `parser.py` that synthesized `BooleanExpr` atoms in #1214, plus the structured-path constructions, plus `ast_normalizer.py:509` forwarder; gates switched to `expr_tree is not None`). Sub-PR E removed the field declaration from `cypher/ast.py` and rewrote the `WhereClause` docstring to the surviving routing contract: structured (predicates only — including `WherePatternPredicate`-only via `where_pattern_only_clause`), tree (expr_tree only), or mixed (both — for `WHERE pattern AND expr`). Test surface updated: `test_where_clause_expr_tree_invariant.py` rewritten from the now-vacuous `(expr is None) == (expr_tree is None)` symmetry assertion to a routing-shape contract test (9 query forms across the 3 shapes); 12 raw-text reader assertions across `test_parser.py`, `test_boolean_expr.py`, `test_ast_normalizer.py`, and `test_where_bool_conformance.py` migrated to `boolean_expr_to_text(where.expr_tree)`; the slice-1 backward-compat test asserting both fields was deleted as obsolete. `ExpressionText` itself stays — other AST nodes still use it (`ReturnItem`, `WithItem`, `OrderByItem`, page values, etc.). **API note**: `WhereClause` is exported from `graphistry.compute.gfql.cypher`; external code that constructs it directly (rare — it's parser output, not user-facing) must drop the `expr=` kwarg (#1200, #1213).
- **GFQL / Cypher lowering + ast_normalizer — `ExpressionText`-passthrough `WhereClause.expr` reader migration**: Second read-side slice of #1213. Migrated all `ExpressionText`-passthrough readers of `WhereClause.expr` to consume `WhereClause.expr_tree`-derived values via two new helpers in `cypher/lowering.py`: `_where_clause_expr_text(where)` synthesizes a fresh `ExpressionText` from `where.expr_tree` (using `where.span` to preserve master's error-position semantics — `where.span == where.expr.span` for parser-produced WhereClauses); `_rewrite_where_clause_and_resync(where, rewrite, field)` applies a text rewrite via the existing callback shape and resynchronizes `expr_tree` to a single-atom `BooleanExpr` carrying the rewritten text. **Side-effect fix**: closes the latent text/tree staleness bug that existed on master post-#1214 where `replace(where, expr=rewrite(where.expr, ...))` left `expr_tree` pointing at the pre-rewrite text. Sites migrated: `_extract_relationship_type_where` callers (2: connected-OPTIONAL-MATCH lowering at L8176, dynamic row-where extraction at L6322); `rewrite_expr` callers in reentry-where rewriting (2 sites at L7530-7538 and L7550-7553); `pre_join_filters.append` at L7998; `ast_normalizer.py::_rewrite_where` shortest-path rewrite. The last remaining read in `ast_normalizer.py:520` is a constructor passthrough (`expr=query.where.expr` inside a `WhereClause(...)` re-construction) — left for sub-PR D to drop along with the other writer-side construction-site updates. Behavior-preserving: full GFQL suite (1538/1538) green; targeted mypy clean. Sets up sub-PRs D + E (drop `expr=` from constructions; remove the field) for the colleague who landed #1214 (#1200, #1213).
- **GFQL / Cypher binder + lowering — text-only `WhereClause.expr` reader migration**: First read-side slice of #1213. Migrated all text-only readers of `WhereClause.expr.text` to consume `boolean_expr_to_text(WhereClause.expr_tree)` instead, leveraging the parser invariant `(expr is None) == (expr_tree is None)` from #1214. Sites: `frontends/cypher/binder.py::_where_predicates` (dropped the now-dead `elif where.expr is not None` fallback — unreachable per invariant), `cypher/lowering.py::_reject_unsupported_where_expr_forms`, `cypher/lowering.py::_reject_unsupported_variable_length_where_pattern_predicates`, and three `_check_expr` callers in lowering. Behavior-preserving: per-call output identical to master (verified via 1538 GFQL tests). Removed the now-redundant `test_where_predicates_with_expr_tree_none_falls_back_to_expr_text` test which exercised the dead fallback via a hand-built `WhereClause(expr=..., expr_tree=None)` fixture that violates the parser invariant. Span-access readers (entangled with `ExpressionText` passthrough) and `rewrite_expr` callers stay on `.expr` until #1213 sub-PR C (#1200, #1213).
- **GFQL / Cypher parser**: `generic_where_clause` now walks Lark's parsed `BooleanExpr` (always populated post-#1214 via single-atom synthesis for non-BooleanExpr operands) to lift bare label predicates and AND-spines of bare label predicates into structured `WhereClause.predicates`, replacing the previous text-level `split_top_level_and` + regex loop. Closes #1194 in the spirit of the issue: the grammar already declares the structured rule we want, and Lark's parsed tree is the single source of truth — no top-level AND splitting on text inside the WHERE body. `_BARE_LABEL_PREDICATE_RE.fullmatch` remains load-bearing on each atom as the false-positive guard from #1125 (unchanged). Adds two helpers: `_match_bare_label_atom` (atom-text → `(alias, labels)`) and `_lift_label_only_and_spine` (BooleanExpr AND-spine walker). Backward-compatible: identical I/O contract for all WHERE shapes (single label, multi-AND label chains, mixed label+property, OR/XOR/NOT, parenthesized boolean trees, string-literal false-positive guards). 4 new focused unit tests for the helpers complement the existing parser/binder/conformance/lowering coverage. Composes cleanly with #1214's expr_tree invariant — the walker now sees a uniform `BooleanExpr` for every routing case (#1194, #1213).
- **GFQL / Cypher WHERE expr_tree invariant**: Lifted `_boolean_expr_to_text` and `_flatten_top_level_ands` from `frontends/cypher/binder.py` to a new shared module `graphistry/compute/gfql/cypher/_boolean_expr_text.py` so subsequent slices can reconstruct WHERE-body text from `WhereClause.expr_tree` without depending on binder internals. Established the parser invariant `(WhereClause.expr is None) == (WhereClause.expr_tree is None)` by synthesizing single-atom `BooleanExpr` at three previously-asymmetric construction sites (`_mixed_where_clause`, `where_clause` non-structured branch, `generic_where_clause` single-atom fallback). Behavior-preserving: binder primary path now emits one `BoundPredicate` per top-level AND conjunct uniformly. Adds `test_where_clause_expr_tree_invariant.py` with 11 tests across structured, mixed, atom, and boolean-tree shapes (#1200, #1213).
- **GFQL / Cypher binder**: ``_where_predicates`` now walks ``WhereClause.expr_tree`` when populated and emits one ``BoundPredicate`` per top-level AND conjunct — flattened via ``_flatten_top_level_ands`` and stringified via ``_boolean_expr_to_text``.  Downstream passes (predicate pushdown) see pre-split single-conjunct strings, eliminating one source of text re-parsing.  Backward-compatible: when ``expr_tree`` is ``None`` (mixed-clause routes, structured ``where_predicates``, queries with no boolean operators), falls back to the existing ``where.expr.text`` path.  Inherits the slice-1 literal-atom fidelity caveat (``str(True) == "True"``).  20 tests in ``test_binder_expr_tree.py`` covering helper invariants, hand-built ``WhereClause`` fixtures (backward-compat, OR root, AND chain, no-expr), and end-to-end through ``parse_cypher`` + ``FrontendBinder`` (#1200, #1207).
- **GFQL / Cypher parser**: Parser now captures Lark's already-parsed boolean-expression tree (`and_op` / `or_op` / `xor_op` / `not_op`) as a structural `BooleanExpr` value on `WhereClause.expr_tree`, alongside the existing raw-text `.expr`.  Adds `grouped_expr` passthrough so parenthesized subexpressions preserve nested boolean structure rather than collapsing to atom leaves.  Backward-compatible: `.expr` stays populated; no binder/pushdown/`expr_split.py` changes this slice.  Downstream migration (binder walks tree to emit one `BoundPredicate` per top-level AND conjunct; pushdown drops text-split fallback; `expr_split.py` retired) is tracked in the remaining slices of #1200.  Slice 1 is strictly additive (#1200, #1202).
- **GFQL / Cypher WHERE boolean-shape conformance matrix**: Added `graphistry/tests/compute/gfql/cypher/test_where_bool_conformance.py` — 31 tests locking WHERE boolean-shape contracts across all 7 expression shapes (plain AND, `AND (OR)`, `(OR) AND`, NOT-prefix, XOR, mixed label+property, quoted/escaped AND) × 3 pipeline layers (parser routing to `.predicates` vs `.expr`, binder MATCH-clause predicate counts, pushdown `split_top_level_and` + `is_null_rejecting` per shape). Guards against silent drift in #1194 (grammar disambiguation) and #1200 (IR boolean-tree) migrations (#1201).
- **GFQL / IR refactor**: Consolidated the `("input", "left", "right", "subquery")` child-slot tuple that was duplicated across 5 sites (IR verifier, physical planner, two rewrite passes, one test helper) into a single `CHILD_SLOTS` constant and `iter_children` helper in `graphistry/compute/gfql/ir/logical_plan.py`. Adds 8 regression tests including: identity-preservation for `UnnestApply` and `PredicatePushdownPass` when no descendant is rewritten (the `rewritten_child is not child` guard is load-bearing for tier-2 fixed-point convergence), asymmetric identity preservation across `Join` when only one branch is rewritten, and a reflective `typing.get_type_hints` check that any future `LogicalPlan` subclass adding a new child slot must update `CHILD_SLOTS` (#1196, #1199).

### Fixed
- **GFQL / row pipeline — relationship alias in row expressions (#1072)**: Bare edge-alias tokens in row expressions (`select([("rel", "workAt")])`, `WHERE rel IS NOT NULL`, `RETURN rel`) no longer raise `unsupported token in row expression: '<alias>'`. `_gfql_resolve_token` in `graphistry/compute/gfql/row/pipeline.py` extends the bare-alias branch with edge-alias resolution: prefer `{alias}.{_edge}` when present, otherwise render `[:TYPE {prop: value, ...}]` via a new shared vectorized renderer in `graphistry/compute/gfql/row/entity_props.py` reused by `cypher/result_postprocess.py::_format_edge_entities` and the row-pipeline path. Edge-alias classification is gated on `_gfql_rows_edge_aliases` metadata propagated through row-table adapters so node-alias frames missing a node-id column are not misrendered as edges. Renderer normalizes string escaping (`\\`, `'`), float formatting (strips trailing `.0+`), and treats blank/whitespace `type` as absent (`[{...}]` instead of `[: {...}]`). Re-entry `WHERE` secondary-alias property predicates (`MATCH ... WITH a, b ... MATCH ... WHERE b.x = ...`) are now rewritten when the predicate has no `expr_tree` by synthesizing WHERE expression text from structured predicates and clearing consumed predicates in `cypher/lowering.py` to avoid stale dual representation. Carries upstream prerequisites #1071 (multi-alias carry through `WITH` before MATCH re-entry) and #1236 (OR/XOR-around-pattern WHERE lowering) needed for current TCK contract behavior. Adds regressions in `test_row_pipeline_ops.py` covering string escaping, float normalization, null-only properties, missing/empty `type`, multi-edge rows, `select`/`return` parity, node-alias misclassification guard, and bare-alias `id` parity; adds `test_lowering.py` regressions for re-entry WHERE rewrites on secondary aliases and OR/XOR-around carried+trailing alias property paths (#1072).
- **GFQL / comparison predicates**: Mixed-type scalar comparisons in Cypher `WHERE` execution (`>`, `<`, `>=`, `<=`) now preserve null-safe filter semantics across pandas and cuDF backends instead of failing whole-series evaluation on incomparable rows. Comparable rows keep backend-native ordering; incomparable/null rows evaluate non-matching (`False`) (#1219, #1223).
- **GFQL / predicate pushdown**: Fixed a silent `\b` regex bug in `_refs_for_segment` (`graphistry/compute/gfql/passes/predicate_pushdown.py`). The rf-string `rf"\\b..."` produced a literal backslash-b sequence, not a word-boundary assertion, so per-conjunct alias detection never matched and always fell back to the full original reference set — widening reference sets for every split conjunct and preventing some safe-pushable conjuncts from being recognized. Tests passed because the fallback is a superset. Also consolidated two duplicate "split WHERE body on top-level AND" implementations (one in `parser.py`, one in `predicate_pushdown.py`) into a shared helper `graphistry/compute/gfql/expr_split.py::split_top_level_and` with strictly quote/bracket/paren/backtick-aware splitting. Adds 20 direct unit tests for the shared helper and one regression test locking the `\b` fix (#1195, #1198).
- **GFQL / Cypher binder**: Replaced fragile regex-based WHERE label narrowing fallback in `_apply_where_label_narrowing` with AST-derived narrowing. `generic_where_clause` now lifts AND-joined bare label predicates (`WHERE n:Admin AND n:Active`) to structured `WhereClause.predicates` using the existing quote/bracket/paren/backtick-aware `_split_top_level_and_terms` helper; string-literal false-matches (e.g. `WHERE n.name = 'n:Admin'` incorrectly narrowing alias `n`) are closed by `fullmatch` anchoring. Removes `_WHERE_LABEL_RE` and `_WHERE_NON_CONJUNCTIVE_RE` from `binder.py`. Adds 10 targeted tests covering single/double/triple AND, multi-alias, multi-label-per-alias, lowercase `and`, XOR/OR/NOT conservative non-narrowing, mixed label+property all-or-nothing, and string-literal false-positive guards (#1125, #1193).
- **DataFrame engine coercion**: Unified all DataFrame-to-engine conversion behind `df_to_engine()` with explicit dispatch for Arrow, Spark, dask, dask_cudf, cuDF, Polars, and pandas; unknown types now raise `ValueError` instead of silently calling `.to_pandas()`. `_coerce_input_formats(g, engine)` replaces `_coerce_to_pandas(g)` as the engine-aware coercion entry point in `chain()`, `hop()`, and `materialize_nodes()`, preserving GPU (cuDF) output when input is cuDF. `to_pandas()` now handles all input types via the same dispatch. Adds `test_engine_coercion.py` with 50+ tests (#1148).
- **GFQL / cuDF engine guard**: `DFSamePathExecutor.run()` now checks cuDF availability before calling `_forward()` so `mode=auto` silently falls back to pandas and `mode=strict` raises a clear error, rather than propagating `ModuleNotFoundError` from inside hop/coerce internals (#1148).
- **RAPIDS 25.x / cuDF API**: Replaced deprecated `cudf.DataFrame.from_pandas()` with `cudf.from_pandas()` in `_cudf_from_pandas_best_effort()` (6 call sites) for RAPIDS 25.x+ compatibility (#1148).
- **GFQL / IR verifier**: `ListType.element_type` is now validated recursively by invariant 4 (schema consistency), catching invalid nested types at arbitrary depth. Converts the `xfail` placeholder test to a passing regression; adds a positive test for valid deep nesting (#1153).
- **GFQL / IR query graph**: `extract_query_graph` now preserves all optional-arm metadata when intermediate aliases are dropped by a final `RETURN` projection. Chained `OPTIONAL MATCH` arms retain their arm IDs and nullable-alias sets even when their outputs are absent from `RETURN`; `BoundQueryPart.metadata["arm_id"]` is used as the authoritative arm identity and unconditionally preferred over (potentially stale) `semantic_table` entries. Each nullable alias is now guaranteed to belong to exactly one arm even when sequential optional parts share the same output alias (#1156).
- **DataFrame input types**: `pa.Table` (Apache Arrow) and `pyspark.sql.DataFrame` (Spark) now work in `materialize_nodes()`, `get_degrees()`, `get_indegrees()`, `get_outdegrees()`, and `hypergraph()` without crashing. Both are coerced to pandas at each entry boundary; pandas/cuDF paths are unaffected. Mixed inputs (e.g. Arrow edges + pandas nodes) are handled correctly. Adds `test_df_types.py` with 22 tests covering Arrow compute, Arrow hypergraph, mixed-type boundaries, and Spark paths; adds a `test-spark` parallel CI job (Python 3.14, pyspark 4.x) (#1132).
- **GFQL / remote Cypher string path**: `gfql_remote("...")` no longer compiles strings through deprecated `compile_cypher()` compatibility API. Remote string compilation now uses the non-deprecated internal parser+lowering path (`parse_cypher` + `compile_cypher_query`) while preserving wire JSON behavior (`gfql_query`, `gfql_operations`, Let/Ref/CALL params, and union rejection). Added focused regressions in `graphistry/tests/compute/test_chain_remote_v2.py` to ensure the deprecated helper is not called from remote execution (#1185).

### Fixed
- **Plugins / cuDF**: `compute_igraph`, `layout_igraph`, and `layout_graphviz` now handle cuDF-backed graphs. Input DataFrames are converted to pandas via `ensure_pandas()` (with `nullable=True` to preserve nullable integer dtypes), and output DataFrames are restored to the detected original engine via `restore_engine()` (both in `graphistry.compute.engine_coercion`). `from_igraph` and `g_with_pgv_layout` merges with existing node/edge tables are also converted to pandas to avoid mixed-type merge errors. Previously, passing a cuDF graph to these functions would raise a `TypeError` inside the native library. The Cypher CALL path also benefits since it delegates to `compute_igraph` which now handles engine restoration internally.
- **Plugins / igraph + engine coercion (#1246)**: `from_igraph` renames duplicate `source`/`target` column labels emitted by `ig.get_edge_dataframe()` when those names also exist as edge attributes, fixing `"column 'source' is not unique"` crashes during endpoint remapping. `ensure_pandas` broadens its `to_pandas(nullable=True)` fallback to catch `NotImplementedError` (raised by newer cuDF on dtypes like `datetime64[ms]`) in addition to `TypeError`.

### Deprecated
- **GFQL / Cypher public API**: `compile_cypher()`, `compile_cypher_query()`, `CompiledCypherQuery`, `CompiledCypherUnionQuery`, and `CompiledCypherProcedureCall` are deprecated and **scheduled for removal in a future release**. All emit `DeprecationWarning` at use. Migrate to `g.gfql(..., language="cypher")` for execution or `cypher_to_gfql()` / `gfql_from_cypher()` for chain translation. Tracked in #1169.

### Added
- **Collections**: New `g.collections(...)` API for defining subsets via GFQL expressions with priority-based visual encodings. Includes helper constructors `graphistry.collection_set(...)` and `graphistry.collection_intersection(...)`, support for `showCollections`, `collectionsGlobalNodeColor`, and `collectionsGlobalEdgeColor` URL params, and automatic JSON encoding. Accepts GFQL AST, Chain objects, or wire-protocol dicts (#874).
- **Docs / Collections**: Added collections usage guide in visualization/layout/settings, tutorial notebook (`demos/more_examples/graphistry_features/collections.ipynb`), and cross-references in 10-minute guides, cheatsheet, and GFQL docs (#875).
- **GFQL / two-tier pass execution**: Extended `PassManager` to support two explicit pass tiers: Tier 1 structural passes run once in configured order; Tier 2 rewrite rules run in a fixed-point loop until a full sweep makes no changes or `max_iterations` is exceeded. `PassResult` gains a `changed: bool` field (default `True` for backward compatibility) used by the convergence check. Added `UnnestApply` as the first Tier 1 structural pass — rewrites non-correlated `Apply` nodes (empty `correlation_vars`) to `Join(join_type="cross")`, exposing them to downstream join-ordering passes; correlated Apply nodes are preserved. `PredicatePushdownPass` is wired as the first Tier 2 rewrite rule and now sets `changed=pushed > 0` for correct convergence. `DEFAULT_LOGICAL_PASSES` and `DEFAULT_TIER2_PASSES` are populated accordingly and wired into `gfql()` execution. 19 new unit tests across `test_pass_manager.py` and `test_unnest_apply.py` (#1189).
- **GFQL / pass framework skeleton**: Added `graphistry/compute/gfql/passes/` with `LogicalPass`, `PassResult`, and deterministic `PassManager.run()` sequencing. The pass manager now invokes IR `verify()` after each pass and fails fast on invalid pass output. Wired a new logical-pass pipeline hook into `gfql()` execution between logical-plan and physical-planner stages using a default no-op pass configuration to preserve runtime behavior. Added focused tests for pass ordering, verifier-failure propagation, and runtime pipeline hook invocation (`test_pass_manager.py`, `test_runtime_physical_cutover.py`) (#1180).
- **GFQL / predicate pushdown safety**: Added `graphistry/compute/gfql/ir/pushdown_safety.py` with three reusable utilities for `PredicatePushdownPass`: `is_null_rejecting(pred, null_extended_aliases)` — conservative syntactic heuristic returning True when a predicate references a null-extended alias (OPTIONAL MATCH) and does not use a null-safe form (IS NULL, IS NOT NULL, COALESCE, NULLIF); `is_null_safe` — inverse; `with_barrier_blocks_pushdown(scope_stack, pred_refs)` — returns True when a WITH-clause `ScopeFrame` prevents backward predicate movement for the given reference set. All three exported from `ir/__init__.py`. 41 unit tests (#1181).
- **GFQL / predicate pushdown rewrite**: Added `PredicatePushdownPass` implementation in `graphistry/compute/gfql/passes/predicate_pushdown.py` and wired it into logical planning route execution. The pass rewrites `Filter(input=PatternMatch(...))` by pushing safe predicates into `PatternMatch.predicates`, keeps residual filters for partial-push cases, and blocks null-rejecting pushdown into optional arms using existing safety helpers. Added focused pass tests and a lowering-route integration assertion (`test_predicate_pushdown_pass.py`, `cypher/test_lowering.py`) (#1187).
- **GFQL / scope-aware pushdown barriers**: Threaded binder scope metadata (`BoundIR.scope_stack`) into runtime logical-pass context via `CompiledCypherExecutionExtras` and `PlanContext`, and updated `PredicatePushdownPass` to enforce `with_barrier_blocks_pushdown()` using real scope data before moving conjuncts into `PatternMatch.predicates`. Added targeted regressions for blocked vs allowed WITH-boundary movement and compile-route scope metadata threading (`test_predicate_pushdown_pass.py`, `cypher/test_lowering.py`) (#1190).
- **GFQL / remote wire migration (M3 follow-up)**: `chain_remote.py` remote Cypher string path no longer imports or dispatches on `CompiledCypher*` classes for wire serialization. It now validates/serializes structural compiled-query shapes (`chain`, `graph_bindings`, `procedure_call`, `use_ref`) so remote wire payload generation is decoupled from compiler IR class identity while preserving existing Let and CALL wire formats. Added parity tests in `test_chain_remote_v2.py` for structural fake compiled-query inputs (including Let bindings/result serialization and structural union rejection) (#1168).
- **GFQL / M3 compatibility-deletion gate (PR3 slice)**: Cypher public compatibility surfaces now mark `compile_cypher()` and legacy `CompiledCypher*` exports as deprecated while retaining runtime compatibility. `graphistry.compute.gfql.cypher` now serves deprecated `CompiledCypherProcedureCall`, `CompiledCypherQuery`, `CompiledCypherUnionQuery`, and `compile_cypher_query` via lazy compatibility accessors with explicit deprecation warnings; `compile_cypher()` now emits a deprecation warning and migration guidance (`g.gfql(..., language="cypher")`, `cypher_to_gfql(...)`). API docs now describe `compile_cypher()` as deprecated/internal-shape oriented. Deferred boundaries remain unchanged: remote-wire migration stays tracked in #1168 and hard removal/versioned API cleanup stays tracked in #1169 (#1174).
- **GFQL / M3 runtime cutover to PhysicalPlanner**: `gfql()` compiled-query execution in `graphistry/compute/gfql_unified.py` now dispatches through `PhysicalPlanner.plan(...)` for planned logical routes, then executes via physical operator wrappers (`same_path`, `wavefront`, `row_pipeline`). Added bounded compatibility shims for currently-required lanes (`CALL`-backed compiled queries and connected OPTIONAL wavefront payloads), and explicit validation failure when a planned wavefront route lacks executable join payload metadata (no silent unmatched fallback). Added focused runtime cutover tests in `graphistry/tests/compute/gfql/test_runtime_physical_cutover.py` covering planner invocation, optional-wavefront parity, compatibility-shim continuity, and explicit wavefront mismatch failure behavior (#1173).
- **GFQL / M3 physical planner skeleton**: Added `graphistry/compute/gfql/physical_planner.py` with backend-neutral `PhysicalPlanner.plan(logical_plan, ctx) -> PhysicalPlan` route mapping and explicit wrapper contracts for current executor lanes: `same_path` (`execute_same_path_chain`), `wavefront` (`_apply_connected_match_join`), and `row_pipeline` (`execute_row_pipeline_call`). `PhysicalPlan` now carries stable route/operator metadata, and unsupported logical operator shapes fail with explicit planner errors (no silent fallback). Added focused planner route/wrapper tests in `graphistry/tests/compute/gfql/test_physical_planner.py` (#1164).
- **GFQL / M3 B3 compatibility matrix**: Added `docs/source/gfql/spec/m3_b3_compat_matrix.md` — per-surface closure plan for `CompiledCypherQuery` / `CompiledCypherUnionQuery` / `CompiledCypherGraphQuery` / `compile_cypher_query` before M3 deletion gate. Covers 6 surfaces (compiler internals, public API, runtime execution, remote wire, tests, docs) with sequenced closure strategy. Two deferred items tracked for follow-up issues (remote wire migration, public API deprecation removal) (#1165).
- **GFQL / Cypher compiler (M3 route coverage start)**: Expanded logical-plan route coverage for previously broad-deferred reentry/row-sequence flows under issue `#1154`. `MATCH ... WITH ... MATCH ...` reentry and row-sequence shapes (including `WITH`-only / `UNWIND` forms) now route as `planned` when supported by `LogicalPlanner`; planner now emits `PatternMatch` for covered multi-alias and edge-alias MATCH skeleton shapes. Route-boundary tests were added for planned reentry/row-sequence paths and for the still-deferred optional-reentry boundary (`OPTIONAL MATCH`) in this slice (#1155).
- **GFQL / M2 closure**: Added in-repo M2 exit-gate closure artifact at `docs/source/gfql/spec/m2_exit_gate_closure.md` with: PR1-PR5 evidence matrix, M2 exit checklist, RF4 implemented-vs-deferred construct mapping, merged-lane CI receipt summaries, and targeted local conformance receipts for planner/querygraph/verifier/cycle-policy plus scope/alias rejection slices. Includes deferred follow-up tracking issues `#1153` (verifier deep `ListType` recursion checks) and `#1154` (M3 route coverage for currently deferred reentry/row-sequence flows) for explicit deferred-item accounting under `#1137`/`#1139`.
- **GFQL / IR query graph**: Added `extract_query_graph(bound_ir: BoundIR) -> QueryGraph` in `graphistry/compute/gfql/ir/query_graph.py`. Walks `BoundQueryPart` query_parts, splits on WITH/RETURN scope boundaries, groups aliases within each scope into `ConnectedComponent` clusters via union-find on shared alias sets, collects boundary aliases (WITH outputs, handling renames like `WITH a AS b`) with their `LogicalType` from the scope-stack frame, and builds `OptionalArm` entries by grouping `null_extended_from` provenance sets — with `join_aliases` inferred from required (non-nullable) inputs to `optional_match` parts. Cycle-policy regression tests lock the existing lowering.py contracts for connected comma patterns, disconnected comma errors, and cross-WITH scalar alias reuse. `extract_query_graph` is exported from `ir/__init__.py`. 25 focused tests (#1135).
- **GFQL / IR compiler**: Added `graphistry/compute/gfql/ir/verifier.py` with `verify(plan: LogicalPlan) -> list[CompilerError]`. Tree-walks the operator DAG and checks five structural invariants: op_id uniqueness, dangling child references, predicate scope (non-empty expression and alias-visibility against `output_schema` on PatternMatch/Filter/IndexScan), output schema validity (all columns are LogicalType instances), and optional-arm nullability (PatternMatch optional=True requires non-empty arm_id and nullable ScalarType outputs). Traversal is cycle-safe via DFS ancestor tracking. `BoundPredicate` gains a `references: FrozenSet[str]` field; when non-empty the verifier checks that all referenced aliases appear in the operator's `output_schema.columns`. `verify` is exported from `ir/__init__.py`. 67 focused positive/negative tests; one documented xfail for ListType element_type deep recursion (future PR) (#1127).
- **GFQL / compiler**: Added initial `LogicalPlanner` skeleton in `graphistry/compute/gfql/logical_planner.py` with monotonic per-plan `IdGen` `op_id` assignment, minimal covered clause planning (`MATCH`/`WHERE`/`WITH`/`RETURN`/`UNWIND` + deterministic fallback), fail-fast guards for unsupported skeleton shapes (multi-alias/non-node `MATCH`, `DISTINCT` projections, `OPTIONAL MATCH`, unknown clauses), and contract tests for importability, deterministic purity, typed schema propagation, and unique op IDs (#1126).
- **GFQL / Cypher compiler**: CALL/GRAPH compatibility routing now maps supported Cypher CALL shapes to verified logical `ProcedureCall` operators instead of hard-defer, and graph-constructor artifacts (`CompiledCypherGraphQuery` + `CompiledGraphBinding`) now carry explicit logical route metadata (`logical_plan`, defer reason, route kind) while preserving existing runtime execution semantics (#1128).
- **GFQL / Cypher compiler**: `CompiledCypherQuery` escape-hatch surface was consolidated into grouped `post_processing` and `execution_extras` containers with backward-compatible properties, compile output now includes explicit logical route metadata (`logical_plan`, defer reason, and route kind), and connected OPTIONAL lowering now emits `QueryGraph` + logical-operator metadata while preserving existing execution parity checks (#1136).
- **GFQL / Cypher**: Extracted `ASTNormalizer` into `graphistry/compute/gfql/cypher/ast_normalizer.py` and moved shortestPath + WHERE-pattern-predicate rewrite ownership out of `lowering.py`, with parity-preserving wiring in compile/lowering flows and focused regression coverage for rewrite behavior and invocation order (#1117).
- **GFQL / Cypher compiler**: Lowering now functionally consumes `BoundIR` metadata for the M1 integration slice: binder-provided params are merged into effective lowering params (runtime overrides preserved) with binder metadata keys filtered out of runtime-param resolution, scope membership narrowing uses the active scope frame for WITH-boundary correctness, semantic-table entity kinds inform alias table routing, and nullable alias metadata is wired into optional-only alias detection. `_StageScope` duplicated table bookkeeping was reduced, binder now runs pre- and post-normalization in compile flow, and binder-path regression tests were added for these code paths (#1116).

### Changed
- **Collections**: Autofix validation now drops invalid collections (e.g., invalid GFQL ops) and non-string collection color fields instead of string-coercing them; warnings still emit when `warn=True`.
- **Collections**: `collections(...)` now always canonicalizes to URL-encoded JSON (string inputs are parsed + re-encoded); the `encode` parameter was removed to avoid ambiguous behavior.
- **Collections**: Set collections require an `id` field for server-side subgraph storage. In `strict` validation mode, missing IDs fail validation; in `autofix`, missing IDs are warned and deterministically auto-generated (`set-<index>` / `intersection-<index>`).
- **Collections**: Intersection collections now cross-validate that referenced set IDs exist; dangling references are warned and dropped in autofix mode.
- **Collections**: GFQL parsing consolidated to use `_wrap_gfql_expr` from `collections.py` as the canonical implementation with precise exception handling.

### Tests
- **Collections**: Added `test_collections.py` covering encoding, GFQL Chain/AST normalization, wire-protocol acceptance, validation modes, and helper constructors.
- **GFQL / Cypher binder**: Added PR-4 white-box binder semantic conformance coverage for name resolution success/failure (including unresolved alias errors), WITH scope-reset visibility, OPTIONAL MATCH `null_extended_from` lineage as `frozenset` clause ids, label narrowing from MATCH labels + conjunctive `WHERE alias:Label` checks, and SchemaConfidence rules (min-rule propagation, operand inheritance, and strong literal/`COUNT` behavior). Parser/lowering regression lanes remain green (#1114).
- **Plugins / cuDF**: 14 GPU tests in `TestCpuOnlyPluginsCudfRoundTrip` (`test_call_operations_gpu.py`) verifying real cuDF→pandas→cuDF round-trip for `compute_igraph` (pagerank, spanning_tree Graph-returning path, articulation_points list-return path, edge-attribute merge path), `layout_igraph`, `layout_graphviz`, `render_graphviz`, `execute_call`, `ensure_pandas` nullable dtype preservation, and `restore_engine` conversion. Requires `TEST_CUDF=1` and RAPIDS.
- **GFQL / Cypher**: Added bound-alias `WHERE NOT (pattern)` regression coverage for issue `#1237`, including an IC10-shaped direct-Cypher case (`MATCH (root {id: 'a'})-[:R]->(mid)-[:R]->(cand) WHERE NOT (root)-[:R]->(cand)`) plus compile-shape and mixed row+NOT predicate tests in `graphistry/tests/compute/gfql/cypher/test_lowering.py`.

## [0.54.1 - 2026-04-08]

### Infrastructure
- **CI / speedup**: All CI install steps migrated from floating `pip` to `uv` with per-Python-version hashed lockfiles, cutting the gating `test-minimal-python` job by **~47%** (e.g. 3.12: 733s → 406s, 3.8: 673s → 332s) and `python-lint-types` by **~47%** (49s → 26s avg). A single `generate-lockfiles` job (≤30s) runs in parallel with lint, so the new lockfile overhead does not extend the critical path (#1050).
- **CI / supply-chain security**: Introduced `UV_EXCLUDE_NEWER: "6 days"` globally across all CI jobs (belt-and-suspenders on top of hashed lockfiles) to reject packages published within the last 6 days, preventing 0-day supply chain attacks from reaching CI. All install steps use `--require-hashes` where feasible; umap/AI jobs exempt due to torch local-version-tag incompatibility with `--require-hashes` (#1050).
- **CI / GFQL split**: 944 GFQL-heavy tests (`test_lowering.py` + `test_row_pipeline_ops.py` + `test_parser.py`) moved from the serial `test-minimal-python` gate to a new parallel `test-gfql-core` job, further reducing the gating critical path (#1050).
- **Dockerfiles / supply-chain**: Added `ARG PIP_EXCLUDE_NEWER=6d` with matching `PIP_EXCLUDE_NEWER` env to all test Dockerfiles (`test-cpu`, `test-gpu`, `test-rapids-official`), applying the same 6-day cooldown to Docker-based installs (#1050).

### Added
- **GFQL / compiler**: Added initial IR type layer under `graphistry/compute/gfql/ir/` with `types.py` (`CypherAST`, `NodeRef`, `EdgeRef`, `RelSpec`, `LogicalType`, `QueryGraph`) and `bound_ir.py` (`BoundVariable`, `SemanticTable`, `ScopeFrame`, `BoundIR`) as frozen dataclasses for M0 binder scaffolding. No runtime behavior changes (#1091).

### Fixed
- **GFQL / Cypher**: `OPTIONAL MATCH` execution no longer materializes the full opt-arm result before joining. A semi-join filter now restricts the optional arm to join-key values present in the base MATCH result before the left-outer-join. On real benchmark graphs (LDBC SNB sf1 IS7) this eliminates the intermediate cross-product that previously caused ~120 GB RSS and a SIGKILL (#1052).
- **GFQL / Cypher**: `MATCH ... WITH scalar1, scalar2 ... MATCH ...` re-entry now supports multi-row WITH prefixes (N rows, not just 1). Each prefix row's scalars are broadcast independently to the base graph and the suffix MATCH runs once per row; results are unioned. This unblocks IC6 (`tag-cooccurrence`): the UNWIND fanout before the tag-cooccurrence MATCH produces 4+ prefix rows (#1047).
- **GFQL / cudf**: `graph.gfql(query, engine="cudf")` no longer crashes with SIGSEGV (returncode 139) on RAPIDS 25.02. Root cause: `Series.map(dict)` and `Series.to_pandas()` on cudf Series trigger numba JIT (via `numba_cuda.as_cuda_array`) which SIGSEGVs in RAPIDS 25.02. Fixed by introducing `safe_map_series()` in `Engine.py` that uses a GPU-native merge-based lookup with `to_arrow()` for cudf (stays on GPU, avoids numba path entirely), and replacing all eight affected call sites in `hop.py` (4 sites), `chain.py`, `df_executor.py` (2 sites), and `pipeline.py`. Validated on both RAPIDS 25.02 and 26.02. GPU performance lane restored (#977).
- **GFQL / Cypher**: Bounded zero-min variable-length relationship patterns (`*0..N`, e.g. `[:HAS_TYPE|IS_SUBCLASS_OF*0..3]`) are now supported. Previously `*0..N` raised an "unsupported" error at parse time while the open form `*0..` already worked. Fixes LDBC SNB IC12 and any query using bounded zero-min ranges (#983).
- **GFQL / Cypher**: Multi-row scalar prefix combined with `OPTIONAL MATCH` re-entry now raises a clear error instead of silently dropping null-fill rows. The multi-row fan-out path returns early before the optional null-fill branch; until null-fill is implemented for N>1 prefix rows, the engine raises `GFQLValidationError` with an actionable message (#1047).
- **GFQL / Cypher**: `CASE x WHEN null THEN ... ELSE ... END` now correctly matches when `x` is null. Previously `__cypher_case_eq__` used `pd.Series == None` which always evaluates to `False` in pandas; the fix returns the null-mask of the non-null operand when the other is a scalar null literal. This was the root blocker for IS7-style `CASE r WHEN null THEN false ELSE true END` over edge aliases from an OPTIONAL MATCH arm (#996).

### Tests
- **GFQL / comparison conformance**: Added exhaustive cross-backend comparison matrix coverage in `test_comparison_conformance.py` for pandas+cuDF over mixed scalar domains (`int`, `float`, `bool`, `string`) and null sentinels (`None`, `pd.NA`, `NaN`, `NaT`), with parity checks plus focused Cypher lowering regressions validated on RAPIDS 25.02 and 26.02 (#1219, #1223).
- **GFQL / oracle parity**: Extended reference enumerator (`graphistry/gfql/ref/enumerator.py`) to support multi-hop edge aliases — previously raised `ValueError`; oracle validates node/edge membership only so the engine's bare presence-marker column requires no special handling. Cleared `TestOracleLimitations` xfail; added `TestMultiHopEdgeAlias` with three parity tests. Added `_MIN_PARITY_CASES` count guard in `test_enumerator_parity.py` so future chain-kernel features must extend the parity suite or CI fails at import time. Added ref suite (`tests/gfql/ref/`) to `test-gfql-core` and `test-pandas-compat-gfql` CI jobs so oracle drift is caught automatically (#1086).
- **GFQL / Cypher**: Multi-row scalar prefix reentry — 13 new/updated tests: two-tag fanout, carried scalar visible in RETURN, empty prefix, single-row regression, bag-semantics duplicate-seed (explicit 4-row assertion), partial-hit (some prefix rows empty), partial-hit zero-contribution has no null rows, DISTINCT collapses duplicate prefix rows to single-row path, single-row + OPTIONAL MATCH still works (guard only fires for N>1), optional_reentry + multi-row guard raises `GFQLValidationError` specifically, empty base graph with multi-row prefix, cuDF path (#1047).
- **GFQL / Cypher**: Parser and execution tests for bounded zero-min variable-length relationships: `*0..N`, typed, multi-type, `*0..1` (seed + direct neighbors), `*0..100` (large bound stops at graph depth), `*0..0` (documents current empty-return behavior), `*0` exact still rejected; negative hop bounds `*-1`, `*-5..10`, `*1..-3` raise `GFQLSyntaxError` specifically (#983).
- **Tests / DRY**: Extracted `_mk_prefix_scalar_reentry_data()` and `_mk_multi_row_scalar_prefix_data()` helpers; pandas and cuDF factory twins now delegate to the shared data function eliminating duplicated DataFrame literals.
- **GFQL / Cypher**: Added 19 connected `MATCH + OPTIONAL MATCH` regression tests covering expression breadth (`type()`, `coalesce()`, arithmetic, `CASE WHEN ... IS NULL`), join edge cases (no matches, all match, multi-row, empty base, two shared aliases, integer IDs, custom node column, longer optional chains), and post-projection ops (ORDER BY, SKIP, LIMIT, DISTINCT) (#996).
- **GFQL / Cypher**: Added IS7-shape regression test for `CASE r WHEN null THEN false ELSE true END` over a connected MATCH + OPTIONAL MATCH with edge alias, covering both matching and non-matching OPTIONAL arms (#996).
- **GFQL / cudf**: 23 new tests for the `safe_map_series` cudf SIGSEGV fix (#977): unit tests for all mapping types (dict, `pd.Series`, `cudf.Series`, cudf+`pd.Series` path), edge cases (missing keys, empty mapping, NaN values, non-default index, mixed value types); hop integration tests (reverse, undirected, node-only, edge-only, empty result with edge hops, multi-hop ordering, missing-mask guard); chain integration test; Cypher label-filter, single-hop, and ORDER BY regression tests; DGX smoke script validating both pandas and cudf paths on RAPIDS 25.02 and 26.02 hardware (#977).
- **GFQL / chain**: Regression test — `safe_merge()` does not mutate the caller's right DataFrame (#892).
- **GFQL / chain**: Regression test — chain hop tag columns emit no `FutureWarning` on `fillna` (#881).
- **GFQL / schema**: Regression test — filtering on `bool` `label__*` columns does not raise `GFQLSchemaError` (#876).

## [0.54.0 - 2026-04-04]

### Added
- **Layout / treemap**: Built-in squarified treemap layout implementation (`graphistry/layout/gib/_squarify.py`); removes external layout dependency from `install_requires`. Coordinate transforms in `partitioned_layout.py` are now vectorized via DataFrame merge instead of per-row dict lookups (~3× faster CPU baseline). GPU path uses engine-native DataFrame throughout. 353 unit tests added (#1059).
- **GFQL / Cypher**: Support multi-alias `WITH DISTINCT` projections from connected MATCH patterns, including aggregation (e.g., `WITH DISTINCT tag, post RETURN tag.name, count(post)`). Bare alias references in row expressions now resolve to the alias-prefixed identity column on bindings-row tables (#880).
- **GFQL / Cypher**: Support multi-stage WITH chains on bindings-row tables (e.g., `WITH DISTINCT tag, post WITH tag, post.creationDate AS cd RETURN tag.name, sum(cd)`). Mixed whole-row + scalar WITH projections now use `extend` mode to add scalar columns without dropping alias-prefixed bindings columns (#880).
- **GFQL / Cypher**: Support connected `MATCH ... OPTIONAL MATCH ... RETURN` queries where the non-optional MATCH is a connected path (not just a single node). The compiler lowers each clause independently, left-outer-joins the binding-row tables on shared node aliases, and delegates RETURN / ORDER BY / SKIP / LIMIT to the standard row pipeline. This unblocks LDBC SNB Interactive `interactive-short-7` (IS7) and any query shape that combines a connected traversal with an optional extension and mixed-alias or `CASE`-expression projections (#996).
- **GFQL / Cypher**: Support `WHERE` clauses scoped to `OPTIONAL MATCH`, including label predicates and property comparisons. Each `WHERE` is associated with its preceding `MATCH` clause at parse time via `MatchClause.where` (#1024).
- **GFQL / Cypher**: Support multiple `OPTIONAL MATCH` clauses (1 non-optional + N optional) via chained left-outer-joins. Queries like `MATCH (a)-->(b) OPTIONAL MATCH (b)-->(c) OPTIONAL MATCH (c)-->(d) RETURN ...` now execute correctly (#1025).
- **GFQL / Cypher**: Support direct local Cypher `shortestPath(...)` scalar execution for the benchmark-facing subset, including `length(path)`, `path IS NULL`, `CASE path IS NULL WHEN true THEN -1 ELSE length(path) END`, and the official comma-seeded `interactive-complex-13` shape. Generic path-carrier projections and `allShortestPaths(...)` remain explicit fail-fast boundaries (#1010).

### Fixed
- **GFQL / Cypher (#1038, #1261 slices S1-S5)**: Hardened RETURN-side `CASE` handling in the local Cypher path for IC4-shaped query forms. Added a lowering fail-fast guard so aggregates nested inside row CASE expressions are rejected at compile-time with `E108` (instead of leaking to runtime row-expression failures), and stabilized regression-lock expectations across pandas compatibility lanes by asserting null-like semantics (`None`/`NaN`) where appropriate.
- **GFQL / Cypher**: Non-final `WITH alias, agg()` aggregate stages on bindings-row tables (e.g., `WITH tag, sum(cd) AS total`) now correctly group per alias and preserve `alias.*` property columns for subsequent stages. Previously the group key used the wrong column name (`id` instead of `tag.id`), the entity-blob serializer made every row unique, and property columns like `tag.name` were dropped before the next `RETURN` stage could access them (#1054).
- **GFQL / Cypher**: Extended scalar columns from a bindings-row `WITH` stage (e.g., `WITH tag, post.creationDate AS cd`) are now visible in subsequent non-aggregate stages (`WITH cd ... RETURN cd`). Previously, the next stage resolved the projected column name as an alias-qualified property path and prepended the active alias a second time, producing `None` instead of the actual scalar value (#1045).

- **GFQL / Cypher**: `MATCH (x) WITH x OPTIONAL MATCH (x)-->(y) RETURN ...` now null-fills unmatched rows (left-outer-join semantics) instead of silently dropping them. Previously produced wrong results with inner-join semantics (#1026).

- **GFQL / bindings rows**: `rows(binding_ops=...)` on `engine="cudf"` now preserves active-engine empty/intermediate tables instead of leaking pandas objects into the GPU path, and undirected multihop no-backtrack masking no longer uses a mixed-type sentinel that cuDF rejects. This fixes the `#1040` IC6 cudf/GPU failure class and the adjacent direct multihop/cartesian bindings-row replay cases.
- **GFQL / Cypher**: Support `WITH scalar, collect(alias) AS list UNWIND list AS alias MATCH ... RETURN` queries where carried scalars accompany the `collect()`. Previously only the single-item `WITH collect(alias) AS list` shape was supported (#1000).
- **GFQL / Cypher**: Pattern property maps in direct local Cypher now accept expression-valued entries such as `MATCH (a)-[:R]->(b {num: a.num})` and reentry-carried identifiers such as `MATCH (b {id: bid})`. Literal and parameter-valued property maps keep their existing lowering path.
- **GFQL / Cypher**: Alternating reentry shapes like `MATCH ... WITH ... MATCH ... WHERE ... WITH ... MATCH ... RETURN` are now supported in the local Cypher compiler. This moves the exact `#1000` IC6 query past the earlier post-reentry-`WHERE` barrier and up to the next `UNWIND after post-WITH MATCH` blocker.
- **GFQL / Cypher**: Alternating reentry shapes now preserve one `WHERE` per post-`WITH MATCH` stage, so queries like `MATCH ... WITH ... MATCH ... WHERE ... WITH ... MATCH ... WHERE ... WITH ... RETURN` no longer fail on the earlier single-global-`WHERE` compiler limit (#1000).
- **GFQL / Cypher**: Bounded reentry now supports scalar-only prefix `WITH ... MATCH ...` continuation for single-row prefix shapes, so queries like `MATCH (t) WITH t.id AS tid MATCH (p)-[:R]->(u {id: tid}) RETURN ...` no longer require carrying a whole-row alias through the prefix `WITH` stage (#1000).
- **GFQL / Cypher**: Connected comma-pattern row execution now lowers through joined bindings rows in the local compiler, so non-linear fanout shapes and grouped overlap cases like `MATCH (p)<-[:R]-(x), (x)-[:S]->(a), (x)-[:S]->(b)` and `RETURN a.id, count(b)` can execute through downstream row stages instead of failing on the older single-linear-path / single-source-row limitations (#1000).
- **GFQL / Cypher**: Exact official `interactive-complex-6` / `tag-cooccurrence` Cypher now runs in the local compiler. The remaining `#1000` gaps were cleared by attaching nested scalar-prefix reentry to the terminal consumer stage and by allowing joined-row multihop bindings to carry undirected, branching endpoint rows without dropping bare alias ids needed by row filters (#1000).
- **GFQL / bindings rows**: Native `rows()` and direct `rows(binding_ops=...)` now preserve open-range / fixed-point edge semantics during bindings serialization instead of collapsing those segments back to a single hop. This restores IS6-style multihop continuation row shaping from native GFQL chains under `#880`.
- **GFQL / Cypher**: Removed guard that rejected multi-hop connected patterns with edge alias projections (e.g., `MATCH (a)-[r:R]->(b)-[s:S]->(c) RETURN r.since, c.id`). The runtime bindings table already handles this correctly (#880).
- **GFQL / Cypher**: Direct local Cypher now supports comma-separated node-only `MATCH` cartesian products such as `MATCH (n), (m) RETURN n.num, m.num`, including cross-alias row filters, grouped/global aggregates, and `WITH`-staged row execution. This unlocks the `#990` prerequisite lane for `#1010`.
- **Tests / RAPIDS compat**: Replace `cudf.DataFrame.from_pandas()` with `cudf.from_pandas()` across GFQL Cypher test suite for RAPIDS 25.02 + 26.02 compatibility.

### Tests
- **GFQL / Cypher (#1038, #1261 slices S1-S5)**: Added/expanded regression coverage in `test_lowering.py`, `test_parser.py`, and `test_binder.py` for IC4-style RETURN-side CASE, parser rejection of malformed CASE, binder scope/name-resolution behavior for CASE after `WITH DISTINCT`, and explicit rejection of aggregate calls nested in row CASE expressions.
- **GFQL / bindings rows**: Added benchmark-shaped regressions for native IS6-style multihop continuation plus direct Cypher IS1 / IS3 / IS6 projection shapes.
- **GFQL / Cypher**: Added cartesian `MATCH` regressions covering scalar projection, non-simple row expressions, grouped/global aggregates, staged `WITH` filters, and direct `rows(binding_ops=[Node, Node])` cartesian row materialization.
- **GFQL / Cypher**: Added exact IC6 runtime regression coverage plus multihop joined-row regressions for undirected no-backtracking, branching reentry fanout, and direct `rows(binding_ops=...)` bare-alias row expressions (#1000).

## [0.53.16 - 2026-04-01]

### Added
- **GFQL / native chain**: Support connected multi-alias bindings-table materialization from native GFQL chains ending in bare `rows()`. Named traversal chains like `g.gfql([n(name="a"), e_forward(), n(name="b"), rows()])` now reuse connected `binding_ops` row materialization and expose alias-prefixed columns such as `a.id`, `b.id`, and edge alias properties (#880).

### Fixed
- **GFQL / bindings rows**: Reject duplicate aliases both in legacy named-chain execution and in direct `rows(binding_ops=...)` execution instead of silently overwriting labels or producing corrupted duplicate-prefixed row output.
- **GFQL / bindings rows**: Missing alias-prefixed properties on bindings tables now project as null in row expressions instead of failing with the generic `unsupported token in row expression` error. This aligns native-chain `rows() ... select()` behavior with the existing direct Cypher multi-alias projection path.

### Tests
- **GFQL / bindings rows**: Added regression coverage for direct `binding_ops` duplicate aliases and for native-chain injection guards that must preserve explicit `rows(source=...)`, `rows(alias_endpoints=...)`, `rows(binding_ops=...)`, and non-traversal middle segments.

## [0.53.15 - 2026-04-01]

### Added
- **GFQL / Cypher**: `shortestPath()` and `allShortestPaths()` syntax now parses and raises a clear "not yet supported" validation error instead of a generic syntax error (#997).
- **GFQL / Cypher**: Pattern existence expressions (`not((a)-[:R]-(b))`, `exists { ... }`) now detected and raise a clear validation error instead of a generic syntax error (#998).

### Fixed
- **GFQL / Cypher**: Fixed undirected MATCH returning the seed node instead of the peer when the stored edge is incoming (#994). The connected bindings row materializer now correctly orients undirected edges in both directions.

## [0.53.14 - 2026-04-01]

### Added
- **GFQL / Cypher**: Support bounded alternating multi-stage reentry read shapes in direct local Cypher, including `MATCH ... WITH ... MATCH ... WITH ... MATCH ... RETURN` for connected vectorized pipelines, plus nested reentry runtime composition and bindings-backed whole-row/scalar projection handling needed by this shape (#999).

## [0.53.13 - 2026-04-01]

### Added
- **GFQL / Cypher**: Support connected multi-alias row bindings for direct Cypher scalar projections and bounded `WITH ... MATCH` reentry. Connected single-path and connected multi-pattern shapes like `MATCH (a)-[:R]->(b), (b)-[:S]->(c) RETURN a.id, c.id` and the benchmark-facing `WITH ... MATCH` continuation behind `interactive-short-2` now materialize row bindings correctly while branching multihop and connected relationship-alias projection shapes remain explicit fail-fast boundaries.

## [0.53.12 - 2026-04-01]

### Added
- **GFQL / Cypher**: Support variable-length relationships in connected multi-relationship patterns. `MATCH (a)-[:R*2]->()-[:R]->(c) RETURN c` now works — variable-length hops at any position (start, middle, end) are supported with exact, range, and open-range forms (#973).

### Infra
- **CI**: Bump `test-minimal-python` timeout from 8 to 12 minutes (Python 3.14 suite exceeds 8 minutes on hosted runners).

## [0.53.11 - 2026-03-31]

### Fixed
- **GFQL / Cypher**: Added direct local Cypher support for the narrow graph-backed `MATCH ... With collect([DISTINCT] alias) AS list UNWIND list AS alias MATCH ... RETURN` reentry shape, moving those queries past the earlier parser rejection while preserving explicit fail-fast behavior for older unsupported multi-alias row-scope cases.

## [0.53.10 - 2026-03-31]

### Added
- **GFQL / Cypher**: Added bounded direct local Cypher reentry support for the vectorized same-alias `MATCH ... WITH ... MATCH ...` subset, including carried scalar projections and trailing `RETURN` / `ORDER BY` use on the carried alias.

### Fixed
- **GFQL / Cypher**: Unsupported cross-alias, fresh row-seeded, and prefix-order-dependent bounded reentry shapes now fail fast instead of silently miscompiling.

### Tests
- **GFQL / Cypher / cuDF**: Added pandas and cuDF regression coverage for bounded reentry at both the helper and end-to-end lowering layers, including targeted DGX validation on official RAPIDS `26.02` `cuda13`.

## [0.53.9 - 2026-03-31]

### Fixed
- **GFQL / GPU traversal**: Added a narrow one-hop undirected `hop()` fast path that avoids doubled edge-pair materialization for the common no-predicate traversal shape. On DGX-backed RAPIDS validation, warm `gplus` pipeline time improved `-39.67%` on `25.02` and `-39.27%` on `26.02`.

### Added
- **GFQL / Cypher**: Support multi-alias scalar `RETURN` projections in direct Cypher queries. `MATCH (a)-[:R]->(b) RETURN a.id AS a_id, b.id AS b_id` now works by building a bindings table from edges joined with node properties (#981).
- **GFQL / Cypher**: Edge alias property access in multi-alias `RETURN`. `MATCH (a)-[r:KNOWS]->(b) RETURN a.id, r.creationDate, b.firstName` now works — edge properties are accessible alongside node properties (#982).

## [0.53.8 - 2026-03-31]

### Added
- **GFQL / Cypher**: Support `*0..`, `*1..`, and other open-max variable-length relationship ranges in direct Cypher queries. For example, `MATCH (m)-[:REPLY_OF*0..]->(p) RETURN p` now parses and executes correctly, matching zero or more hops (#983).

### Docs
- **GFQL**: Show Cypher string syntax above the fold in "10 Minutes to GFQL" and "Overview" pages so the first code a reader sees is familiar Cypher, not the native chain API.

### Infra
- **CI**: Make GFQL doc example test CI-blocking instead of warning-only. Broken doc examples now fail the `test-docs` job.

## [0.53.7 - 2026-03-29]

### Fixed
- **GFQL docs**: Fixed 29 broken code examples across 12 doc files — wrong API params (`n(edge_match=...)`→`e_forward(edge_match=...)`), wrong imports (`remote`, `Chain`, `eq`), nonexistent classes (`PlottableValidator`, `is_not_in`), and wrong param names (`col_in`/`col_out`, `entity_cols`).
- **GFQL / Let**: Fixed nested `let()` inside `let()` failing at execution time despite passing `validate()`. The dependency resolver now treats nested `ASTLet` bindings as opaque execution units instead of walking into their internal bindings, which caused false "references undefined nodes" errors (#968).

### Tests
- **GFQL doc examples**: Added automated test harness (`docs/test_doc_examples.py`) that extracts and runs code examples from all GFQL doc files. Runs in CI via the docs docker build. Uses `.. doc-test: skip` / `xfail` markers for blocks that need special handling. 33 skip + 23 xfail markers on genuinely untestable blocks.
- **GFQL / Let**: Fixed nested let runtime scope isolation. Inner let bindings no longer leak into the outer scope's `ExecutionContext`. Added `child_context()` with read-through (lexical closure) and write-local semantics. Fixes name collisions between sibling inner lets and shadowing corruption (#968).
- **GFQL / Let**: Fixed nested let receiving the accumulated result instead of the original graph. Inner lets now filter from the outer scope's original graph independently, matching the behavior of Chain/Node bindings (#968).

### Docs
- **GFQL**: Documented nested let lexical scope rules (read-through, write-local, shadowing, sibling isolation) in wire protocol spec and LLM guide.

### Added
- **Docker / RAPIDS**: Added `docker/test-rapids-official-matrix.sh` to run the official RAPIDS compatibility matrix sequentially across `25.02` and `26.02` for `basic`, `gfql`, and `ai`.

### Changed
- **Docker / RAPIDS AI**: Official RAPIDS `ai` validation now preinstalls `torch==2.11.0+cpu` from the PyTorch CPU index before `-e .[test,testai,ai]`, preventing pip from layering CUDA 13 Torch wheels onto CUDA 12 RAPIDS images.

### Tests
- **Docker / RAPIDS matrix**: Validated no-GPU official-image cells for `25.02/basic`, `25.02/gfql`, `25.02/ai`, `26.02/basic`, `26.02/gfql`, and `26.02/ai`, using smoke imports of `cudf`, `cugraph`, `cuml`, `dask_cudf`, and `graphistry` plus focused `basic`, `gfql`, and `ai` test slices.

## [0.53.6 - 2026-03-28]

### Fixed
- **RAPIDS 26.02 compatibility**: Added backward-compatible shim in `lazy_cudf_import()` restoring `cudf.DataFrame.from_pandas()` and `cudf.Series.from_pandas()` class methods removed in RAPIDS 26.02, so all existing code paths and downstream users keep working across RAPIDS 24.12–26.02+.
- **RAPIDS 26.02 compatibility**: Fixed pre-existing bug where `calc_core_sample_indices=True` was passed to `cuml.DBSCAN.fit()` (never a valid `fit()` parameter on any cuml version — it is an `__init__()` parameter only).
- **RAPIDS 26.02 compatibility**: Added fallback for `cugraph.jaccard_w`, `cugraph.overlap_w`, and `cugraph.sorensen_w` weighted similarity functions removed in cugraph 24.04 — automatically reroutes to base algorithm with `use_weight=True` when unavailable, native call on older versions.
- **GFQL**: Fixed timezone-aware temporal comparisons (GT, LT, GE, LE, EQ, NE) crashing on cudf with `NotImplementedError: Binary operations with timezone aware operands is not supported`. Values are now compared as naive timestamps after tz conversion. Also fixed `s.dt.tz` attribute access that was missing on cudf < 26.02.
- **TigerGraph**: Replaced removed `pandas.Series.append()` with `pd.concat()` for pandas 2.0+ compatibility.

### Tests
- **Hypergraph**: Fixed contradictory dtype assertion in `honeypot_pdf()` test helper where datetime-parsed columns were asserted as both `float64` and `datetime64`.

## [0.53.5 - 2026-03-17]

### Fixed
- **GFQL**: Fixed `g.gfql()` rejecting pre-serialized Let dict envelopes (`{"type": "Let", "bindings": {...}}`). The dict dispatch now recognizes typed Let envelopes and deserializes via `ASTLet.from_json()` instead of misinterpreting them as bare binding dicts. This unblocks the ETL server from passing `gfql_query` Let payloads to `g.gfql()`.
- **GFQL / Remote**: Fixed `_step_to_json` emitting `"ChainRef"` instead of `"Ref"` for wire-protocol Ref entries. The wire type has always been `"Ref"` — removed the spurious `"ChainRef"` alias from `from_json()` and all documentation.

### Added
- **GFQL / Remote**: `gfql_remote()` now accepts `output` parameter for selecting which Let/DAG binding to return (sent as `gfql_output` in the request body).

## [0.53.4 - 2026-03-17]

### Fixed
- **GFQL / Remote**: Fixed `gfql_remote()` silently dropping WHERE clauses — queries with same-path constraints (e.g., `WHERE a.x = b.y`) now send the full Chain envelope via a new `gfql_query` request field. The existing `gfql_operations` flat array is still sent for backward compatibility with older servers.

### Added
- **GFQL / Remote**: `gfql_remote()` now accepts ASTLet/Let dict input for DAG queries, serialized as `{"type": "Let", ...}` in the `gfql_query` field.
- **GFQL / Remote**: `gfql_remote()` now accepts Cypher strings (compiled locally, sent as Chain or Let wire format). Supports `MATCH ... RETURN`, `GRAPH { ... }`, and `GRAPH g = ... USE g ...` forms.
- **GFQL / Remote**: `gfql_remote()` now accepts `params` for parameterized Cypher queries (e.g., `params={"cutoff": 10}` for `$cutoff` references).

### Docs
- **GFQL / Remote docs**: Updated remote mode guide with Cypher string, GRAPH constructor, multi-stage pipeline, and params examples.

## [0.53.3 - 2026-03-16]

### Docs
- **GFQL / Cypher Benchmark**: Fixed double-brace rendering in docs code example by replacing f-string with plain string.

## [0.53.2 - 2026-03-16]

### Docs
- **GFQL**: Added GFQL mascot to key docs pages (10 Minutes to GFQL, Overview, Cypher Benchmark).
- **GFQL / Cypher Benchmark**: Added GPU DataFrame ecosystem mention (Apache Arrow, NVIDIA RAPIDS / cuDF, cugraph) to benchmark notebook.

## [0.53.1 - 2026-03-16]

### Changed
- **GFQL / Cypher Benchmark**: Rewrote benchmark to use compound ``GRAPH { }`` pipeline (single ``g.gfql(...)`` call), retitled to "GFQL Cypher Benchmark: CPU/GPU DataFrames vs Neo4j", added Neo4j ETL timing, tightened to 2 lifecycle charts (ETL/Search/Analytics stacked bars, Neo4j → CPU → GPU ordering), and reran all benchmarks with warmup=2 runs=5. GPlus: 22.7x GPU vs CPU; Twitter 3-way: GPU 46x faster than Neo4j.

### Docs
- **GFQL / translate guide**: Added Cypher-string and ``GRAPH { }`` examples to the SQL/Pandas/Cypher/GFQL translation guide.
- **GFQL / Cypher Benchmark docs**: Added "Why the GFQL pipeline is shorter" design callout covering first-class graph values, multi-language single engine, and modern columnar execution.

## [0.53.0 - 2026-03-16]

### Added
- **GFQL / Cypher**: Added `GRAPH { MATCH ... }` graph constructors, `GRAPH g = GRAPH { ... }` named bindings, and `USE g` scoped graph switching as GFQL extensions to Cypher. These replace the earlier `RETURN GRAPH` syntax with a design aligned with GQL's deferred graph constructor direction and G-CORE's composable graph-in/graph-out vision. Graph constructors keep query results in graph state instead of flattening to rows, enabling multi-stage graph pipelines.
- **GFQL / Cypher**: Added `CALL graphistry.*.write()` support inside `GRAPH { }` constructors, enabling single-expression graph pipelines that chain search, enrichment, and analytics.
- **Benchmarks**: Added end-to-end GFQL CPU/GPU/Neo4j benchmark suite under `benchmarks/gfql/filter_pagerank/` with a filter → PageRank → filter pipeline on SNAP social graphs. Includes benchmark scripts, RTD docs page, presentation notebook, and rendered SVG charts. GPlus warm speedup: 25x GPU vs CPU; Twitter 3-way: GPU 54x faster than Neo4j.

### Changed
- **GFQL / Cypher**: Replaced `RETURN GRAPH` with `GRAPH { }` constructors to avoid overloading `RETURN` (row projection) with graph semantics.

### Docs
- **GFQL / Cypher docs**: Documented `GRAPH { }` constructors, `GRAPH g = ...` bindings, and `USE g` graph switching as GFQL extensions aligned with the GQL/G-CORE direction.
- **GFQL / translate guide**: Added Cypher-string and `GRAPH { }` examples to the SQL/Pandas/Cypher/GFQL translation guide, showing `g.gfql("MATCH ...")` alongside native chain syntax for each translation pattern.
- **GFQL / Benchmark docs**: Added story-first RTD benchmark page at `docs/source/gfql/benchmark_filter_pagerank.rst` with comparison charts for Graphistry GPU, Graphistry CPU, and Neo4j across Twitter and GPlus datasets.

## [0.52.0 - 2026-03-15]

### Added
- **GFQL / Cypher**: Added direct local Cypher multihop support for single variable-length relationship endpoint traversals through `g.gfql("MATCH ...")`, including `[*n]`, `[*m..n]`, and `[*]` in forward, reverse, undirected, and typed forms.

### Fixed
- **GFQL / Cypher WHERE lowering**: Supported direct local Cypher queries that combine one positive `WHERE` pattern predicate with ordinary row filters through top-level `AND`, including cases where the pattern predicate appears at either end or in the middle of the conjunction chain.
- **GFQL / Cypher validation**: Tightened direct local Cypher fail-fast boundaries for unsupported variable-length subfamilies, including path/list-carrier uses of relationship aliases, named path alias projections like `RETURN p` / `length(p)` / `relationships(p)`, exact/bounded `WHERE` pattern predicates, connected patterns that mix variable-length and standard relationships, and unsupported multi-alias `RETURN *` projections.
- **GFQL / Cypher pandas parity**: Normalized direct local Cypher row semantics across pandas 2/3 for stringified-list subscripts and string `min` / `max` aggregations with nulls, removing the last sibling TCK contract split on the current supported surface.
- **GFQL / multihop semantics**: Tightened undirected fixed-point wave-front output semantics so local Cypher `-[*]-` endpoint queries and the underlying GFQL/hop runtime exclude trivial seed backtracking while still keeping seeds that are rediscovered through a real cycle or another seed.

### Docs
- **GFQL / Cypher docs**: Clarified the current direct `g.gfql("MATCH ...")` multihop support boundary: endpoint-only `[*n]`, `[*m..n]`, and `[*]` relationship patterns are supported, while path-carrier and mixed-pattern residuals remain explicit validation failures.

## [0.52.1 - 2026-03-15]

### Added
- **GFQL / Cypher**: Added shared-registry-backed local Cypher `CALL graphistry.degree`, `CALL graphistry.igraph.<alg>`, and `CALL graphistry.cugraph.<alg>` procedure families. Bare calls stay row-returning for supported node/edge algorithms, while `.write()` preserves graph state and also covers topology-returning algorithms. The branch also keeps a smaller `graphistry.nx.*` compatibility subset on the same row/write contract: `pagerank`, `betweenness_centrality`, `edge_betweenness_centrality`, and `k_core.write()`.

### Fixed
- **GFQL / Cypher cugraph CALL parity**: Aligned local `CALL graphistry.cugraph.*` row/write output naming with real `compute_cugraph()` behavior for edge algorithms and multi-column node algorithms, and added backend-backed regression coverage for representative cuGraph and igraph CALL paths.

### Docs
- **GFQL docs**: Documented the local graph-preserving `CALL graphistry.*.write()` subset, clarified that omitting `.write()` keeps row-returning behavior, and updated enrich-then-match examples to show when local Cypher stays in graph state versus when `CALL ... YIELD ... RETURN ...` moves into row state.

## [0.51.3 - 2026-03-14]

### Docs
- **GFQL docs**: Clarified that `g.gfql_remote([...])` is the remote GFQL path for larger datasets and remote GPU execution, while `graphistry.cypher(...)` / `g.cypher(...)` is a separate remote database Cypher integration rather than the GFQL execution surface.
- **GFQL / Cypher docs**: Added a dedicated guide and helper reference for Cypher syntax through `g.gfql("MATCH ...")`, plus updated spec/reference docs to clarify the bound-graph execution path, helper APIs, and the current translation boundaries.

## [0.51.2 - 2026-03-13]

### Fixed
- **GFQL / Cypher validation**: Hardened local Cypher fail-fast handling for additional unsupported read-only query shapes so valid-but-unsupported queries raise `GFQLValidationError` instead of surfacing syntax errors, runtime errors, or wrong rows.

## [0.51.1 - 2026-03-12]

### Added
- **GFQL / Cypher**: Added local Cypher-string execution through `g.gfql(query, params=...)`. String queries that look like Cypher now execute locally through GFQL; remote `g.cypher(...)` semantics stay unchanged.
- **GFQL / Cypher compiler**: Added the `graphistry.compute.gfql.cypher` parser/compiler surface, including `parse_cypher`, `compile_cypher`, `cypher_to_gfql`, and `gfql_from_cypher`.
- **GFQL / Cypher runtime**: Added local lowering/execution support for the current Cypher fragment, including `MATCH` / `OPTIONAL MATCH`, `WHERE`, `WITH`, `RETURN`, `ORDER BY`, `SKIP`, `LIMIT`, `UNWIND`, `UNION`, and `CALL graphistry.*`.
- **GFQL / Row pipeline**: Added and expanded the row-pipeline operators used by Cypher lowering: `rows()`, `where_rows()`, `return_()`, `with_()`, `order_by()`, `skip()`, `limit()`, `distinct()`, `unwind()`, and `group_by()`.
- **GFQL / Row results**: Added whole-row entity projection helpers for Cypher node/edge/map outputs plus temporal/entity text normalization.

### Fixed
- **GFQL / Cypher validation/runtime parity**: Hardened lowering and row-pipeline boundaries so unsupported Cypher/query shapes fail fast with validation errors instead of falling through to unsupported execution paths.
- **GFQL / Cypher compatibility**: Fixed local Cypher execution across pandas 2/3 and Python 3.8-3.14 for temporal constructor rendering/parsing, whole-row projection text normalization, and Arrow-string null RHS handling in string predicates.
- **GFQL / Cypher aggregates**: Reject unsound aggregate multiplicity query shapes during local Cypher lowering instead of returning incorrect results.
- **GFQL / cuDF row projections**: Preserve list/map/entity row projections through pandas<->cuDF fallback paths, harden schema validation and struct/map access, and keep RAPIDS CUDA 13 execution aligned with pandas for supported local string-Cypher queries.

### Tests
- **GFQL / Cypher**: Added parser, lowering, execution, procedure-call, UNION, temporal, whole-row projection, and compatibility coverage for local Cypher execution.
- **GFQL / Row pipeline**: Expanded unit coverage for projection aliasing, ordering/grouping semantics, DISTINCT/UNWIND flows, and parser/precedence regressions across pure-vector execution paths.
- **GFQL / cuDF**: Added RAPIDS-focused regression coverage for schema validation, row projection precedence/list cases, and row-table preservation, keeping the supported string-Cypher TCK slice green on the latest GPU validation flow.

### Infra
- **Docker / GPU tests**: Added an opt-in RAPIDS CUDA 13 GPU validation path for local/DGX cuDF testing while keeping the default Graphistry GPU image flow unchanged.
- **CI**: Scoped the `docs_only_latest` optimization to push workflows so shallow PR refs do not suppress required jobs.

## [0.51.0 - 2026-03-02]

### Added
- **GEXF**: Added GEXF import/export with viz attribute bindings (color/size/position/thickness/opacity), validation, tests, and demo notebook.
- **GEXF**: Map node viz shapes to FA4 point icons on import.
- **GFQL / WHERE** (experimental): Added `Chain.where` field for same-path WHERE clause constraints. New modules: `same_path_types.py`, `df_executor.py`, and `same_path/` submodules implementing Yannakakis-style semijoin reduction for efficient WHERE filtering. Supports equality, inequality, and comparison operators on named alias columns.
- **GFQL / WHERE**: `gfql([...], where=[...])` list form now supports same-path WHERE constraints (no need to wrap in `Chain(...)`).
- **GFQL / cuDF same-path**: Added execution-mode gate `GRAPHISTRY_CUDF_SAME_PATH_MODE` (auto/oracle/strict) for GFQL cuDF same-path executor. Auto falls back to oracle when GPU unavailable; strict requires cuDF or raises.
- **GFQL / WHERE**: Added opt-in `GRAPHISTRY_NON_ADJ_WHERE_MULTI_EQ_SEMIJOIN` for multi-equality semijoin pruning (2-hop, experimental).
- **GFQL / WHERE**: Added opt-in `GRAPHISTRY_NON_ADJ_WHERE_INEQ_AGG` for aggregated inequality pruning on 2-hop non-adj clauses (experimental).
- **Telemetry**: Added optional OpenTelemetry helper and propagated trace headers through plot/upload/remote GFQL paths.

### Fixed
- **GFQL / chain**: Fixed `from_json` to validate `where` field type before casting, preventing type errors on malformed input.
- **GFQL / WHERE**: Fixed undirected edge handling in WHERE clause filtering to check both src→dst and dst→src directions.
- **GFQL / WHERE**: Fixed multi-hop path edge retention to keep all edges in valid paths, not just terminal edges.
- **GFQL / WHERE**: Fixed unfiltered start node handling with multi-hop edges in native path executor.
- **GFQL / WHERE**: Fixed vector-strategy guard to initialize start/end domains before pair-est gating (prevents UnboundLocalError).

### Performance
- **Compute / hop**: Optimized hop traversal with simplified domain operations and reduced redundant checks (8-35% faster across scenarios).
- **GFQL / WHERE**: Use DF-native forward pruning for cuDF equality constraints to avoid host syncs (pandas path unchanged).
- **GFQL / WHERE**: Default non-adjacent WHERE mode now `auto`, enabling value-mode + domain semijoin auto, with edge semijoin auto for edge clauses (opt-out via env).
- **GFQL / WHERE**: Auto mode skips value-mode on multi-clause non-adjacent WHERE when pair estimates exceed the semijoin threshold (guardrail against blowups).
- **GFQL / WHERE**: Avoid building semijoin pair tables when AUTO semijoin stays inactive; uses cheap pair estimates to gate work.
- **GFQL / WHERE**: Reduce semijoin dedup overhead and reuse cached edge pairs per edge when `allowed_edges` is unset.

### Tests
- **GFQL / df_executor**: Added comprehensive test suite (core, amplify, patterns, dimension) with 200+ tests covering Yannakakis semijoin, WHERE clause filtering, multi-hop paths, and pandas/cuDF parity.
- **GFQL / cuDF same-path**: Added strict/auto mode coverage for cuDF executor fallback behavior.

### Infra
- **Benchmarks**: Added GFQL benchmark scripts and a CI job that runs a small subset on GFQL/benchmark changes and uploads `gfql-bench.md`.
- **GFQL / same_path**: Modular architecture for WHERE execution: `same_path_types.py` (types), `df_executor.py` (execution), plus `same_path/` submodules for BFS, edge semantics, multihop, and WHERE filtering.
- **GFQL / WHERE**: Added OTel detail counters for semijoin pair sizes and mid-intersection sizes to help diagnose dense multi-clause blowups.
- **Linting**: Replace flake8 with ruff for linting (closes #466). Config in `pyproject.toml`, scripts in `bin/ruff.sh` / `bin/lint.sh`. Cleaned stale `# noqa` comments for W503/W504/E126 (codes not applicable in ruff).

## [0.50.6 - 2026-01-27]

### Fixed
- **GFQL / hypergraph**: Avoid `DataFrame.style` access when `return_as` yields a DataFrame, preventing Jinja2 import errors in minimal environments without Jinja2 (PR #909).

### Tests
- **Temporal**: Added datetime unit parity coverage (ms/us/ns) for ring layouts, GFQL time ring layouts, and temporal comparison predicates; relaxed honeypot hypergraph datetime unit expectations.

## [0.50.5 - 2026-01-25]

### Fixed
- **Predicates / str**: Centralized pandas/cuDF string predicate evaluation and NA handling; case-insensitive match/fullmatch now uses flags to align pandas 3 semantics.
- **Temporal**: Use pandas timezone localization/conversion for GFQL temporal parsing; drop `pytz` runtime dependency.
- **NodeXL**: Require `openpyxl>=3.1.5` in the `nodexl` extra for pandas 3 compatibility.

### Tests
- **Predicates / str**: Added NA=True and empty-tuple NA coverage for pandas and cuDF startswith/endswith/match/fullmatch.
- **Temporal**: Added timezone comparison/parity tests (pandas and cuDF) and ring layout microsecond vs nanosecond equivalence coverage.
- **Bolt util**: Relaxed dtype assertions to accept pandas 2/3 string and datetime unit differences.

### Docs
- **Docs / GFQL**: Updated datetime filtering and wire protocol examples to use pandas tz strings (no `pytz`).
- **Demos**: Removed `pytz` from demo notebooks/HTML.

### Infra
- **CI**: Added pandas 2.2.3/3.0.0 compatibility jobs and minimal suite coverage.

## [0.50.4 - 2026-01-15]

### Fixed
- **Compute / hop (cuDF)**: Hop label tracking could error or force host sync because it used pandas Index conversions; now stays engine-native. Example: `g.chain([n(), e(hops=2, label_node_hops='nh', label_edge_hops='eh', label_seeds=True)])`.

## [0.50.3 - 2026-01-14]

### Fixed
- **GFQL / let-ref**: Documented and tested existing letrec semantics for ref; list bindings now accept implicit Chains.
- **GFQL / schema**: Apply call() schema effects during validation so enrichments like `get_degrees` are recognized by downstream filters, and prioritize boundary-call validation before schema errors.
- **GFQL / filters**: Treat boolean literal filters on object-typed columns as booleans instead of numeric mismatches.

### Tests
- **Tests / GFQL**: Fixed cuDF compatibility in test files by using `to_set()` helper instead of `.tolist()` (cuDF doesn't support `tolist()`)

### Docs
- **Docs / GFQL**: Updated the GFQL remote notebook examples to use valid ref/edge traversals.

## [0.50.2 - 2026-01-11]

### Performance
- **Compute / hop**: Use scalar broadcast `Series(True, index=...)` instead of Python list splatting `Series([True] * len(...), ...)` for efficient GPU-friendly constant initialization
- **Predicates / str**: Use scalar broadcast for constant Series in `startswith`/`endswith` empty tuple edge cases
- **DGL**: Use `np.ones()` instead of `np.array([1] * len(...))` for efficient array initialization

### Fixed
- **Hypergraph**: Fixed engine auto-detection to use input DataFrame type instead of defaulting to cuDF when available
- **GFQL / chain**: Fixed cuDF compatibility in backward pass by removing `set()` wrappers around Series passed to `.isin()` (cuDF `.isin()` works directly with Series)
- **GFQL / chain**: Fixed cuDF compatibility by replacing `.combine_first()` with `.where()` pattern (cuDF lacks `combine_first`)
- **Compute / hop**: Fixed cuDF compatibility by making all operations engine-agnostic: vectorized `.isin()` instead of Python `set()`, engine-aware Series/concat construction, and `s_na(engine)` instead of `pd.NA` (fully GPU-accelerated)

### Infra
- **Engine.py**: Added `s_to_numeric(engine)` and `s_na(engine)` polymorphic utilities for engine-agnostic numeric conversion and null assignment

### Tests
- **GFQL / chain**: Added `engine_mode` parametrized fixture for automatic pandas/cuDF parity testing (enabled via `TEST_CUDF=1`). Chain optimization tests now run 156 tests (78 pandas + 78 cuDF) when GPU is available.

## [0.50.1 - 2026-01-09]

### Added
- **Compute / hop**: `hop()` supports `min_hops`/`max_hops` traversal bounds plus optional hop labels for nodes, edges, and seeds, and post-traversal slicing via `output_min_hops`/`output_max_hops` to keep outputs compact while traversing wider ranges.
- **Docs / hop**: Added bounded-hop walkthrough notebook (`docs/source/gfql/hop_bounds.ipynb`), cheatsheet and GFQL spec updates, and examples showing how to combine hop ranges, labels, and output slicing.
- **GFQL / reference**: Extended the pandas reference enumerator and parity tests to cover hop ranges, labeling, and slicing so GFQL correctness checks include the new traversal shapes.
- **Docs / GFQL**: Documented the external `tck-gfql` conformance harness and local run instructions in GFQL docs.

### Performance
- **GFQL / chain**: Optimized backward pass for simple single-hop edges by skipping full `hop()` call and using vectorized merge filtering instead (~50% faster on small graphs). Added `is_simple_single_hop()` method on `ASTEdge` for optimization eligibility checks.

### Fixed
- **Compute / hop**: Exact-hop traversals now prune branches that do not reach `min_hops`, avoid reapplying min-hop pruning in reverse passes, keep seeds in wavefront outputs, and reuse forward wavefronts when recomputing labels so edge/node hop labels stay aligned (fixes 3-hop branch inclusion issues and mislabeled slices).
- **GFQL / chain**: Fixed `output_min_hops`/`output_max_hops` semantics to correctly slice output nodes/edges matching oracle behavior.
- **GFQL / chain**: Fixed multi-hop detection in `_is_simple_single_hop` to check `to_fixed_point` flag and correctly identify optimization-eligible edges.
- **GFQL / enumerator**: Fixed hop labeling for paths outside `min_hops` range to use shortest path distance instead of enumeration order.
- **Compute / hop**: Fixed `min_hops` goal node calculation to use edge endpoints instead of lossy node merge, ensuring correct branch pruning.

### Tests
- **GFQL / hop**: Expanded `test_compute_hops.py` and GFQL parity suites to assert branch pruning, bounded outputs, label collision handling, and forward/reverse slice behavior.
- **Reference enumerator**: Added oracle parity tests for hop ranges and output slices to guard GFQL integrations.
- **GFQL / chain**: Added 78 tests for backward pass and combine_steps optimizations covering edge cases, direction semantics, hop labels, and multi-step chains.

### Infra
- **Tooling**: `bin/flake8.sh` / `bin/mypy.sh` now require installed tools (no auto-install), honor `FLAKE8_CMD` / `MYPY_CMD` and optional `MYPY_EXTRA_ARGS`; `bin/lint.sh` / `bin/typecheck.sh` resolve via uvx → python -m → bare.
- **CI / typecheck**: Stop forcing `PYTHON_VERSION` for mypy; rely on the job interpreter and `mypy.ini` defaults.
- **CI / GFQL**: Run the external `tck-gfql` conformance harness only when GFQL-related paths change (or on manual/scheduled runs).

## [0.50.0 - 2025-12-24]

### Added
- **Graphviz / plot_static**: Added text outputs (`graphviz-dot`, `mermaid-code`) and image outputs (`graphviz-svg`, `graphviz-png`), plus `graphviz` for any Graphviz format. Honors `reuse_layout` for bound positions, supports optional file outputs, and returns display-ready SVG/Image objects for notebooks; Graphviz render accepts passthrough args/positions for consistent layouts.

### Docs
- **Graphviz guides (RST)**: Updated [10min](https://pygraphistry.readthedocs.io/en/latest/10min.html), [Visualization 10min](https://pygraphistry.readthedocs.io/en/latest/visualization/10min.html), [GFQL overview](https://pygraphistry.readthedocs.io/en/latest/gfql/overview.html), [GFQL about](https://pygraphistry.readthedocs.io/en/latest/gfql/about.html), [Ecosystem](https://pygraphistry.readthedocs.io/en/latest/ecosystem.html), and [Layout catalog](https://pygraphistry.readthedocs.io/en/latest/visualization/layout/catalog.html) with static Graphviz examples, DOT/Mermaid text output snippets where relevant, and improved diagrams.
- **Graphviz reference (RST)**: Expanded [Graphviz plugin docs](https://pygraphistry.readthedocs.io/en/latest/api/plugins/compute/graphviz.html) with static rendering guidance.
- **Graphviz notebooks (ipynb)**: Refreshed outputs in [Graphviz demo](https://pygraphistry.readthedocs.io/en/latest/demos/demos_databases_apis/graphviz/graphviz.html), [Static rendering](https://pygraphistry.readthedocs.io/en/latest/demos/demos_databases_apis/graphviz/static_rendering.html), and [Hop/Chain graph pattern mining](https://pygraphistry.readthedocs.io/en/latest/demos/more_examples/graphistry_features/hop_and_chain_graph_pattern_mining.html).
- **Docs tooling**: Enabled `sphinx.ext.graphviz`, allowed rstcheck `graphviz` directive, and installed graphviz/pygraphviz/gcc in the docs Docker image; `docs/ci.sh` now builds only the sphinx service for CI.
- **Related MyST/Markdown**: GFQL spec docs remain at [GFQL spec index](https://pygraphistry.readthedocs.io/en/latest/gfql/spec/index.html).
- **RTD**: Fixed graphviz on Read the Docs by switching from `build.commands` to `build.jobs` (RTD's `apt_packages` is incompatible with `commands`). Docs now fail fast with clear error if `dot` is missing.

### Tests
- **Graphviz**: Added coverage for `plot_static` DOT/Mermaid engines and position reuse.

## [0.48.0 - 2025-12-20]

### Added
- **Arrow:** New `to_arrow()` public method for debugging DataFrame->Arrow conversion issues (#867).
- **Validation:** New `validate` parameter for `plot()` and `upload()` with modes:
  - `'autofix'` (default): Auto-coerce mixed-type columns to string + emit warning
  - `'strict'`: Raise `ArrowConversionError` on mixed types; may do data-level inspection
  - `'strict-fast'`: Same as strict but stays at metadata/schema level only (for high-throughput pipelines)

- **Validation:** New `validate` + `warn` parameters for `plot()`, `upload()`, and `to_arrow()` to control conversion behavior. `warn` controls warning emission during autofix conversions (default `True`; `validate=False` forces `warn=False`). Backward compatible: `validate=True` maps to `'strict'`, `validate=False` maps to `'autofix'` with `warn=False`. Encoding validation errors are also controlled by these modes. Works with pandas, cuDF, dask, dask_cudf, and Spark/Databricks DataFrames (#867).

### Changed
- **Arrow:** Auto-coerce mixed-type columns to string during Arrow conversion, preventing `ArrowTypeError` and `ArrowInvalid` exceptions when DataFrames contain columns with mixed types (e.g., bytes/float/string or list/scalar). Emits `RuntimeWarning` listing coerced columns. Applies to pandas, cuDF, and distributed DataFrames (dask, Spark) after collection (#867).

## [0.47.0 - 2025-12-15]

### Breaking 🔥
- **API v1 Removal**: Removed legacy VGraph/protobuf API v1 support in favor of API v3.
  * Removed `_etl1()`, `_etl_url()`, `_check_url()` methods from `pygraphistry.py`
  * Removed API v1 dispatch path from `PlotterBase.py`
  * Changed `register(api=...)` parameter type from `Literal[1, 3]` to `Literal[3]`
  * Updated `client_session.py` type from `Literal["arrow", "vgraph"]` to `Literal["arrow"]`
  * **Server Compatibility**: Graphistry server v2.45.7+ no longer supports api=1/2 uploads
  * **Migration**: Users calling `graphistry.register(api=1)` must switch to `graphistry.register(api=3)` or omit the parameter (defaults to v3)
  * **Auth Migration**: Users previously using `register(api=1, key="...")` must switch to JWT-based auth:
    - Username/password: `graphistry.register(api=3, username="...", password="...")`
    - Personal keys (recommended for scripts): `graphistry.register(api=3, personal_key_id="...", personal_key_secret="...")`
    - SSO: `graphistry.register(api=3, org_name="...", idp_name="...")`
    - See [authentication docs](https://pygraphistry.readthedocs.io/en/latest/server/register.html) for full options

## [0.46.1 - 2025-12-10]

### Added
- **GFQL**: Added auto_graph_renderer_switching config option for Kepler maps.

### Fixed
- **GFQL:** `Chain` now validates on construction (matching docs) and rejects invalid hops immediately; pass `validate=False` to defer validation when assembling advanced flows (fixes #860).
- **GFQL / eq:** `eq()` now accepts strings in addition to numeric/temporal values (use `isna()`/`notna()` for nulls); added coverage across validator, schema validation, JSON, and GFQL runtime (fixes #862).

### Docs
- **GFQL validation:** Clarified `Chain` constructor validation defaults, `validate=False` defer option, validation phases, and guidance for large/nested ASTs to reduce redundant validation (issue #860).

## [0.46.0 - 2025-12-01]

### Added
- **Plot: Geographic visualization support with Kepler.gl integration** (#799)
  * New bindings: `point_longitude` and `point_latitude` for specifying geographic coordinates
  * Kepler.gl encoding methods: `encode_kepler()`, `encode_kepler_dataset()`, `encode_kepler_layer()`, `encode_kepler_options()`, `encode_kepler_config()`
  * Configuration classes: `KeplerEncoding`, `KeplerDataset`, `KeplerLayer`, `KeplerOptions`, `KeplerConfig`
  * `mercator_layout()` - Convert lat/lon to Mercator projection with GPU/CPU support
  * Comprehensive user guide and API documentation
  * Added 55 tests in `test_kepler.py` and 6 tests in `test_layout.py`

## [0.45.10 - 2025-11-19]

### Added
- **GFQL / Oracle**: Introduced `graphistry.gfql.ref.enumerator`, a pandas-only reference implementation that enumerates fixed-length chains, enforces local + same-path predicates, applies strict null semantics, enforces safety caps, and emits alias tags/optional path bindings for use as a correctness oracle.

### Changed
- **GFQL / Chain**: AST graph operators now expose `execute(...)` instead of `__call__(...)`, and `chain.py` now invokes operators via explicit `op.execute(...)` / `op.reverse().execute(...)` to make the execution boundary explicit for binder extraction follow-up work.

### Fixed
- **Auth:** Work around server issue [graphistry/graphistry#2933](https://github.com/graphistry/graphistry/issues/2933) by automatically calling `/api/v2/o/<slug>/switch/` in ArrowUploader logins, SSO, and token refresh paths so `org_name` is honored for entitlements. Track the last `(org, token)` we switched to in the session to avoid redundant calls. (PR [#832](https://github.com/graphistry/pygraphistry/pull/832))
- **GFQL / Hypergraph:** Prevent `return_as=*` calls from importing pandas Styler/Jinja by skipping Protocol `isinstance()` checks whenever hypergraph legitimately returns DataFrames, fixing CI/test failures on setups without Jinja2.
- **UMAP / CuPy 13**: `umap_graph_to_weighted_edges()` now converts cuML COO matrices via `cupy.asnumpy()` / legacy `.get()` fallbacks instead of the removed `cupyx.scipy.sparse.coo_matrix.get()` so GFQL UMAP operations work again on RAPIDS 25.10 / CUDA 13 while staying compatible with older stacks (#844).
- **Init / Exports**: Re-export `graphistry.compute` from the top-level package so GFQL/remote tests importing `graphistry.compute` via `import graphistry` keep working across Python versions (#844).

### Tests
- **CI / Python**: Expand GitHub Actions coverage to Python 3.13 + 3.13/3.14 for CPU lint/type/test jobs, while pinning RAPIDS-dependent CPU/GPU suites to <=3.13 until NVIDIA publishes 3.14 wheels (ensures lint/mypy/pytest signal on the latest interpreter without breaking RAPIDS installs).
- **GFQL**: Added deterministic + property-based oracle tests (triangles, alias reuse, cuDF conversions, Hypothesis) plus parity checks ensuring pandas GFQL chains match the oracle outputs.
- **GFQL / Chain**: Added regression coverage that forces runtime `__call__` on AST operators to raise, confirming chain execution uses explicit `execute(...)` paths only.
- **Layouts**: Added comprehensive test coverage for `circle_layout()` and `group_in_a_box_layout()` with partition support (CPU/GPU)

### Infra
- **CI / HuggingFace cache**: Prewarm sentence-transformers models into a shared `HF_HOME` cache via Actions cache (per-OS key) using anonymous downloads, then run `test-core-umap` and `test-full-ai` with `HF_HUB_OFFLINE=1` to avoid HF 429s in `feature_utils` tests; no `HF_TOKEN` required (#853).
- **CI / DGL isolation**: Moved DGL/embed tests into a legacy CPU job pinned to torch 2.0.1/torchdata 0.6.1/dgl 2.1 (CPU wheels only) and removed DGL from the main matrix. Extras split into `dgl-cpu` (pinned) and `dgl-gpu` (torch 2.4.1 + dgl-cu12 2.4.0, opt-in); main jobs stay on newer torch without DGL install to avoid wheel/ABI churn (#856).

### Breaking 🔥
* **DGL extras**: `graphistry[ai]` no longer installs DGL. Use `graphistry[dgl-cpu]` (torch 2.0.1/torchdata 0.6.1/dgl 2.1, CPU-only) or `graphistry[dgl-gpu]` (torch 2.4.1 + dgl-cu12 2.4.0). `pip install graphistry[ai]` users must add one of the new DGL extras to keep DGL.

## [0.45.9 - 2025-11-10]

### Fixed
- **Layouts**: Fixed `group_in_a_box_layout` with GPU engine failing on older cuDF versions where `groupby.transform('size')` is not supported. Replaced with cuDF-compatible `groupby.size()` + `map()` pattern that works across all pandas and cuDF versions (#829).

## [0.45.8 - 2025-11-04]

### Changed
- **Docker**: Update `docker/test-cpu.Dockerfile` to default to Python 3.12 for parity with supported environments.

### Fixed

- **GFQL - let, ref**: `graphistry.compute.let` and `graphistry.compute.ref` are now accessible through the top-level `graphistry` module.

## [0.45.7 - 2025-10-21]

### Fixed
- **Auth**: `register(token=...)` now marks sessions authenticated, disables unused credential caching, and verifies tokens by default (opt-out) to unblock GFQL persistence workflows (fixes #824).

## [0.45.6 - 2025-10-21]

### Added
- **GFQL / Layouts:** Safelisted `ring_continuous_layout()`, `ring_categorical_layout()`, and `time_ring_layout()` for GFQL use, including stricter parameter validation, typing, and CPU/GPU coverage.

### Fixed
- **Layouts / FA2:** GFQL `fa2_layout()` now surfaces a clear GPU requirement instead of silently substituting a different CPU layout, while existing CPU workflows opt-in through an explicit fallback hook (PR #819).

## [0.45.5 - 2025-10-19]

### Added
- **GFQL: Relax chain homogeneity to allow call() at boundaries** (#792)
  - **Enhancement**: Relaxes v0.45.0 restriction to allow call() at chain start/end
  - Enables patterns like `[call('filter'), n(), e(), call('enrich')]` without requiring `let()`
  - Interior mixing still disallowed: `[n(), call(), e()]` raises GFQLValidationError
  - **Migration from v0.45.0**: Code that used `let()` for boundary patterns can now use simpler boundary syntax
  - Provides convenience for common filter/enrich patterns

### Docs
* **GFQL: Add LLM JSON generation guide to documentation site** (#807)
  * Comprehensive guide for LLMs (Claude, GPT, etc.) to generate valid GFQL JSON queries
  * Covers Core Types, Predicates, Common Patterns, Graph Algorithms, Visualization, Domain Examples
  * Includes generation rules, common mistakes, and call functions reference
  * Available at `docs/source/gfql/spec/llm_guide.md` with reference label `gfql-spec-llm-guide`
  * Includes maintenance process guide at `ai/prompts/GFQL_LLM_GUIDE_MAINTENANCE.md` for keeping guide updated

### Infra
- Refactored DataFrame type coercion into Engine module (#784)
  - Moved `safe_concat()` and `safe_merge()` from `compute/primitives.py` to `Engine.py`
  - Colocated with other polymorphic DataFrame methods (`df_concat`, `df_to_engine`, `resolve_engine`)
  - Centralized pandas/cuDF type handling prevents future type mismatch bugs
  - Fixed bug in `materialize_nodes()` using wrong concat method for Series
  - Comprehensive CPU and GPU Docker test coverage (80 tests passing with cuDF)

### Fixed
- Fixed potential None dereference crashes in DGL utilities and Sugiyama layout (#801)
  - Added None check for `_entity_to_index` in `dgl_utils.py:309` before calling `isin()` and `len()`
  - Added None checks for `layer` attributes in `sugiyamaLayout.py` before passing to `range()` (lines 474, 761)
  - Fixed `cast()` usage in `call_executor.py` to use proper `isinstance()` checks for polymorphic returns
  - Prevents TypeError crashes when optional attributes are None and when accessing DataFrame attributes
  - Added regression tests in `test_dgl_utils.py` and `test_sugiyama_none_dereference.py`

## [0.45.4 - 2025-10-18]

### Added
* **GFQL Remote: engine='auto' support for automatic DataFrame engine detection**
  * Remote GFQL operations now default to `engine='auto'` instead of manual engine specification
  * `chain_remote()`, `python_remote_g()`, `python_remote_table()`, `python_remote_json()` all support 'auto'
  * Client-side resolution inspects graph's DataFrame type (pandas/cudf) and passes resolved engine to server
  * **Example**: `g.gfql_remote(call('hypergraph', {'entity_types': ['user', 'product']}))` - automatically uses the right engine
  * **Migration**: Users who need explicit engine control can still pass `engine='pandas'` or `engine='cudf'`
  * **Benefits**: Seamless GPU/CPU usage without manual configuration, consistent with local GFQL behavior
  * Validates that dask engines aren't used remotely (server only supports pandas/cudf)
  * Updated type signatures across 5 files: `chain_remote.py`, `python_remote.py`, `chain_let.py`, `ComputeMixin.py`, `Plottable.py`

### Fixed
* **GFQL: Fix get_degrees parameter validation in remote operations**
  * Fixed `call('get_degrees', {'degree_in': '...', 'degree_out': '...'})` validation rejecting correct parameter names
  * **Problem**: Safelist had incorrect parameter names (`col_in`, `col_out`) instead of actual method signature (`degree_in`, `degree_out`)
  * **Solution**: Updated safelist to match `ComputeMixin.get_degrees()` signature (line 295-300)
  * Also fixed `GetDegreesParams` TypedDict in `graphistry/models/gfql/types/call.py` which had same incorrect names
  * Example that now works: `g.gfql_remote(call('get_degrees', {'degree_in': 'in_deg', 'degree_out': 'out_deg'}))`
  * Prevents confusing "Unknown parameters" errors for valid parameter names
* **Type Safety: Resolved all mypy type errors in graphistry codebase**
  * Fixed 6 mypy errors across 5 files (down from 10 total - remaining 4 are in external pyarrow-stubs package)
  * **arrow_uploader.py**: Added None checks before passing Optional[pa.Table] to methods expecting pa.Table
  * **PlotterBase.py**: Fixed `_table_to_arrow` return type to Optional[pa.Table] and updated `_make_arrow_dataset` signature
  * **Plottable.py & umap_utils.py**: Fixed overload signature overlaps for `umap()` method by removing default from `inplace: Literal[True]` parameter
  * **Impact**: Better IDE type checking and autocomplete, prevents type-related bugs at compile time
* **Hypergraph: Fix int32 NaN handling in Arrow-optimized columns**
  * Fixed `IntCastingNaNError: Cannot convert non-finite values (NA or inf) to integer` when hypergraph operations introduce NaN in int32 columns
  * **Problem**: Arrow serialization optimizes int64 → int32, then pandas merge/reindex introduces NaN. `coerce_col_safe()` handled int64 with NaN but not int32
  * **Solution**: Extended `coerce_col_safe()` in `hyper_dask.py` to handle both `int32` and `int64` dtypes with NaN values (fillna(0) before conversion)
  * **Root cause**: When client uploads clean int64 data, Arrow optimizes to int32, then hypergraph merge operations introduce NaN, causing conversion failures
  * **Impact**: Prevents cryptic server errors during GFQL remote hypergraph operations and local hypergraph with Arrow-optimized data

## [0.45.3 - 2025-10-17]

### Breaking 🔥
* **Hypergraph: Engine parameter now defaults to 'auto'**
  * Default changed from `engine='pandas'` to `engine='auto'`
  * Auto-detects DataFrame engine from graph's current nodes/edges (pandas/cudf/dask/dask_cudf)
  * **Migration**: Explicitly pass `engine='pandas'` to maintain old behavior
  * **Example**: `g.hypergraph(entity_types=['user', 'product'], engine='pandas')`
  * **Rationale**: Enables seamless GPU/CPU usage and proper engine propagation through GFQL operations
  * **Impact**: Users who relied on pandas-only behavior may see different DataFrame types returned
  * Most users benefit from automatic engine detection - only explicitly set if you need pandas-only

### Added
* **Type Safety: Introduced EngineAbstractType for engine parameters**
  * New type alias: `EngineAbstractType = Union[EngineAbstract, Literal['pandas', 'cudf', 'dask', 'dask_cudf', 'auto']]`
  * Provides compile-time type checking for engine string values (prevents typos)
  * IDE autocomplete now shows valid engine options
  * Supports both enum values (`EngineAbstract.AUTO`) and string literals (`'auto'`)
  * Updated 9 files with proper type annotations

### Changed
* **Hypergraph: Engine parameter propagation improvements**
  * Benefits outer engine parameter propagation: `g.gfql(call('hypergraph'), engine='cudf')` now works as expected
  * Updated all hypergraph signatures to use `EngineAbstractType` for type-safe API
  * Example that now works: `g.gfql(call('hypergraph', {'entity_types': ['a', 'b']}), engine='cudf')` - hypergraph respects outer engine
  * Files updated: `Engine.py`, `hyper_dask.py`, `hyper.py`, `Plottable.py`, `PlotterBase.py`, `pygraphistry.py`

### Fixed
* **Plot: Fix UnboundLocalError and improve API version error handling**
  * Fixed `UnboundLocalError` when calling `plot()` with `api_version=1` and certain render modes
  * Added proper initialization of `uploader` variable before conditional branches
  * Added clear error message for unsupported API versions (only 1 and 3 are supported)
  * Prevents confusing crashes and provides actionable error messages for configuration issues
* **GFQL Remote: Client-side validation now enforced before sending to server**
  * Fixed remote GFQL operations not validating `call()` parameters against safelist before execution
  * `ASTCall._validate_fields()` now calls `validate_call_params()` during deserialization
  * Catches invalid parameters during `Chain.from_json()` before sending requests to server
  * Prevents server-side errors from malformed client requests (e.g., invalid `engine`, `return_as` values, unknown parameters)
  * Added comprehensive test suite in `test_gfql_call_validation.py` with 28 validation tests covering:
    * Graph transformations: `hypergraph`, `umap`
    * Graph algorithms: `compute_igraph`, `get_degrees`
    * Graph traversals: `hop`
    * Visual encodings: `encode_point_color`
    * Metadata: `name`, `description`
  * Example that now fails fast client-side: `g.gfql_remote(call('hypergraph', {'engine': 'invalid'}))` → `GFQLTypeError` instead of server error

### Refactored
* **Import organization**: Hoisted dynamic imports to module level following PEP 8 conventions
  * Moved `validate_call_params` import to top-level in `ast.py`
  * Moved `resolve_engine` import to top-level in `hyper_dask.py`
* **Code cleanup**: Removed redundant comments per DECOMMENT protocol in test files

## [0.45.2 - 2025-10-17]

### Fixed
* **GFQL Remote: Metadata hydration after server-computed operations** (#798)
  * Server-computed metadata (bindings, encodings, styles, name/description) now returned to client after GFQL operations like `call('umap')`
  * Centralized metadata serialization/deserialization in `graphistry.io.metadata` with TypedDict structures
  * Properly typed `_complex_encodings` as `ComplexEncodingsDict` throughout codebase
* **Plot: Fix dataset_id invalidation in encoding and style methods** (#797)
  * Fixed 7 methods not invalidating `dataset_id` after modifying encodings/metadata/styles: `__encode()`, `encode_axis()`, `name()`, `description()`, `bind()` (conditional), `style()`, `addStyle()`
  * Added 25 tests in `test_dataset_id_invalidation.py` with parametric coverage of all encoding methods
  * Found via AST pattern matching + Pysa call graph analysis (Pysa found 2 additional bugs AST missed)

### Refactored
* **Import organization**: Hoisted dynamic imports to module level following PEP 8 conventions (#798)

## [0.45.1 - 2025-10-16]

### Fixed
* **UMAP: Fix mixed DataFrame types when engine='cudf' causing GFQL chain concatenation to fail** (#794)
  * **Problem**: UMAP with `engine='cuml'` was returning pandas nodes + cuDF edges, causing `TypeError: can only concatenate objects which are instances of...` in GFQL chain operations
  * **Example that now works**: `g.gfql([call('umap', {'X': ['col1', 'col2'], 'engine': 'cuml'}), call('name', {'name': 'result'})], engine='cudf')`
  * **Solution**: Now ensures both nodes and edges match the specified engine type (cuDF or pandas)
  * Added comprehensive test coverage in `TestCudfUmap` class

### Docs
* **GFQL: Fix critical documentation bugs where graph algorithms were called without edges** (#795)
  * **Critical fixes (3 instances):** PageRank and Louvain examples were calling algorithms on node-only patterns `n({...})` that lack the edges these algorithms require for meaningful computation
    * PageRank computes centrality from link structure - calling on nodes without edges produces meaningless scores
    * Louvain detects communities through connections - calling on nodes without edges cannot identify communities
  * Fixed 2 instances in quick.rst (lines ~377, ~407 PageRank Let binding examples)
  * Fixed 1 instance in about.rst (line ~305 Louvain multi-stage fraud analysis)
  * Changed patterns from `n({...})` to `[n({...}), e(), n()]` to include graph structure
  * **Style improvements:**
    * Removed unnecessary `Chain([...])` wrappers in Let binding examples (quick.rst lines ~335, ~353; about.rst ~287; overview.rst ~178)
    * Replaced low-level `ASTCall()` with user-friendly `call()` API in gfql_remote.ipynb (4 instances)
  * Examples now follow best practices and produce meaningful results when executed

## [0.45.0 - 2025-01-15]

### Breaking 🔥
* **GFQL: Chains must be homogeneous** (#786, #791)
  * Chains must be either all `call()` or all `n()`/`e()` operations, cannot mix
  * Previous behavior was likely buggy - mixed chains had unpredictable results
  * Mixed chains now raise `GFQLValidationError` with clear guidance
  * Migration: Use `let()` to compose sequences, e.g., `let({'filtered': [n(), e()], 'enriched': ref('filtered', [call(...)])})`
  * Affects both `.gfql()` and `.gfql_remote()`
  * **Note**: Boundary call patterns re-enabled in v0.45.5 (#792)

### Added
* **GFQL: Type-safe call() operations** - `from graphistry import call, CallMethodName` (#789)
  * TypedDict parameter classes with IDE autocomplete (e.g., `HopParams`, `UmapParams`)
  * Overloaded signatures for MyPy type checking
* **GFQL: Internal column validation** (#788)
  * Prevents filtering on or using `__gfql_*__` pattern in column names

### Fixed
* **Compute: Fix get_degrees() to respect degree_in/degree_out parameters** (#788)
* **GFQL: Fix chained ASTCall operations** - Pure `call()` chains now correctly apply sequentially (#786)

### Infra
* **Tests: Column name restriction coverage** (#788)

## [0.44.1 - 2025-10-13]

### Added
* **GFQL: Enhanced string predicates** (#697, #774)
  * **Case-insensitive matching**: `startswith()` and `endswith()` now support `case` parameter - `startswith('test', case=False)`
  * **Tuple pattern matching**: OR logic via tuples - `startswith(('test', 'prod'))` matches either pattern
  * **Full-string matching**: New `fullmatch(pat, case=True)` predicate for exact pattern validation
  * Examples:
    * `n({'filename': endswith(('.txt', '.csv'), case=False)})` - Case-insensitive file extensions
    * `n({'email': fullmatch(r'.*@company\.com')})` - Email validation
  * Works in both pandas and cuDF backends

### Fixed
* **Hypergraph: Restore backward compatibility with smart type detection** (#785)
  * **Breaking change introduced in version 0.43.2 has been eliminated** - all three API styles now work:
    * Old positional: `hypergraph(g, df, ['cols'])` - works again!
    * New convenience: `hypergraph(g, ['cols'])` - auto-selects dataframe from graph
    * Keyword: `hypergraph(g, entity_types=['cols'])` - explicit keyword style
  * **Root cause**: Version 0.43.2 added `*` marker forcing keyword-only arguments, breaking existing user code
  * **Solution**: Removed keyword-only argument restriction and added smart type detection
  * When second parameter is a list, treats it as `entity_types` and auto-selects dataframe from graph
  * When second parameter is DataFrame-like, treats it as `raw_events`
  * **User impact**: No migration needed - existing code continues to work as before version 0.43.2
  * Added comprehensive API compatibility test suites (`TestHypergraphAPICompatibility`, `TestHypergraphAPICompatibilityCudf`) with 9 tests total to prevent future regressions
* **GFQL: Extend engine coercion to let() and call() operations** (#783)
  * Fixed `gfql(ASTLet, engine='pandas'|'cudf')` and `call('umap', ...)` to honor engine parameter
  * Schema-changing operations (UMAP, hypergraph) in let/call context now correctly coerce DataFrames
  * Added `ensure_engine_match()` helper with graceful degradation for defensive type conversion
  * Added 40 comprehensive tests (8 helper + 16 let + 14 call + 2 get_indegrees integration) covering pandas↔cuDF coercion
  * **Root cause fixes**:
    * `is_legacy_cuml()` now catches both `ModuleNotFoundError` and `ImportError` for robust cuML handling
    * `CGFull` test fixture now includes `UMAPMixin` and `FeatureMixin` for proper UMAP support
  * Solves `get_indegrees()` merge error when UMAP creates cuDF edges but nodes remain pandas
  * Complements #777 (chain engine coercion) with consistent behavior across all GFQL operations
* **GFQL: Fix column name conflicts with internal tracking columns** (#776)
  * Fixed `collapse(column='index')` and similar operations failing when user columns conflicted with GFQL internal columns
  * Auto-generates unique internal column names to avoid all collisions
* **Compute: Fix engine-aware merge in get_degrees for cuDF/pandas compatibility** (#778)
  * Fixed `get_degrees()`, `get_indegrees()`, `get_topological_levels()` failing when merging mixed DataFrame types
  * Added engine detection and DataFrame conversion before merge operations
  * Pattern follows #777 fix - detect engine mismatch, convert to compatible types before merge
  * **UMAP lazy init behavior**: Enhanced UMAP engine initialization with three-level fallback (import detection, lazy import validation, runtime initialization) to gracefully handle broken GPU libraries (e.g., broken RMM). Note: `umap_lazy_init()` creates a new UMAP instance when parameters change - consider memoization for workflows with repeated calls using same parameters.
* **GFQL Chain: Fix engine parameter to correctly convert DataFrames after schema-changing operations** (#777)
  * Fixed `chain(engine='pandas'|'cudf')` returning wrong DataFrame type after UMAP/hypergraph operations
  * Added comprehensive test coverage (19 tests for pandas↔cuDF coercion with UMAP)
* **Search: Fix `search(..., fuzzy=True)` after `umap(y=['label'])` AssertionError** (#773, #629)

### Docs
* README: Added connector tutorials table with 16 categorized badges linking to demo notebooks (#771)
* ai: Compact CONVENTIONAL_COMMITS guide and enforce PLAN.md usage (3e537db)
* ai: Streamline PLAN.md template with phases, timestamps, and linear structure (1a85e6e)

## [0.44.0 - 2025-10-11]

### Added
* **GFQL Policy System enhancements** (#764)
  * **Policy shortcuts** - Reduce from 10 keys to 2: `'pre'`/`'post'` expand to all pre*/post* hooks, `'load'`/`'let'`/`'chain'`/`'binding'`/`'call'` for scope-specific hooks. Automatic composition with predictable order (general → scope → specific). Use `debug_policy()` for visibility.
  * **Complete execution hierarchy** - 10 hooks covering all levels: query (preload/postload), let/chain (prelet/postlet/prechain/postchain), binding (preletbinding/postletbinding), call (precall/postcall)
  * **OpenTelemetry fields** - `execution_depth`, `operation_path`, `parent_operation` enable proper span parent-child relationships
  * **Binding context** - Per-binding control with `binding_name`, `binding_index`, `total_bindings`, `binding_dependencies`, `binding_ast`
  * **Error context** - All post* hooks receive `success`, `error`, `error_type` fields
  * **Use cases**: OpenTelemetry tracing (2 keys instead of 10), server multi-policy composition, per-binding/DAG/chain-level control
  * 69 tests passing (48 core + 24 shortcuts + 14 let/chain + 5 binding hooks)

### Docs
* **Notebooks: Fix broken register link in memgraph demo** (#772, #627)
  * Follow up to #692 which fixed 47 notebooks but missed the memgraph tutorial
  * Changed broken link from `github.com/graphistry/pygraphistry#configure` to working docs: `pygraphistry.readthedocs.io/en/latest/server/register.html`

### Fixed
* **Hypergraph: Fix empty DataFrame structure when single entity + direct=True** (#766)
  * **Problem**: `hypergraph(entity_types=['single'], direct=True)` returned empty DataFrame with NO columns, causing `get_degrees()` to fail with `KeyError`
  * **Solution**: Empty edges DataFrame now has proper column structure (src, dst, edgeType, EventID, etc.)
  * **Engines**: All engines fixed (pandas, cudf, dask, dask_cudf)
  * **Additional fixes**:
    * `mt_series()` - Properly creates empty Series for dask/dask_cudf by wrapping pandas Series
    * `format_direct_edges()` - Uses `df_coercion()` for cross-engine empty DataFrame creation
    * `get_indegrees()` - Uses `.assign()` for cross-engine compatibility
    * `_safe_len()` - Fixed meta parameter for dask_cudf (was `meta=int`, now `meta=pd.Series([], dtype='int64')`)
    * Removed unnecessary `persist()` calls that broke lazy evaluation in dask_cudf
* **UMAP: Handle cuDF DataFrames with string node columns + improve error messages** (#765, #770)
  * **Fixed `TypeError: String arrays are not supported by cupy`** when using UMAP with cuDF DataFrames containing string-typed node ID columns (#765)
    * cuDF string columns are now converted to pandas before value extraction, avoiding cupy limitations
    * Simplified node ID extraction logic since values are always numpy arrays after conversion
  * **Improved error message when no numeric features available** (#770)
    * Validates after featurization to detect when all columns are dropped (all-strings edge case)
    * Provides helpful guidance: "No numeric features available for UMAP after featurization. Please provide at least one numeric column, or install 'skrub' for automatic string encoding: pip install skrub"
    * Applied validation to both nodes and edges paths
* **GFQL Policy: Ensure post* hooks always fire even on errors** (#764)
  * post* hooks now use consistent try/except/finally pattern
  * PolicyException takes precedence over operation errors
  * Error chaining preserved (`raise PolicyException from error`)
  * All post* hooks receive error context (success, error, error_type)

### Documentation
* **GFQL Policy**: Updated `docs/source/gfql/policy.rst` with new hooks and fields
* **OpenTelemetry Integration**: New guide `docs/source/gfql/policy_opentelemetry.rst`
  * Complete working examples for span tracing
  * Integration patterns for Jaeger, OTLP, and custom exporters
  * Best practices and performance considerations

## [0.43.2 - 2025-10-09]

### Breaking 🔥
* **Hypergraph: All parameters after `raw_events` now require keyword arguments** (#763) - **FIXED in version 0.44.1**
  * Added `*` marker in `hypergraph()` signature forcing keyword-only arguments
  * **Old code breaks**: `hypergraph(g, df, ['cols'])` → Must use `hypergraph(g, df, entity_types=['cols'])`
  * **Migration**: Upgrade to version 0.44.1+ for backward compatibility restoration - no code changes needed
  * **Note**: This breaking change only affected versions 0.43.2 - 0.44.0 (short-lived)

### Added
* **Hypergraph `from_edges` and `return_as` parameters now available in ALL contexts** (#763)
  * Works everywhere: GFQL, instance methods (`g.hypergraph()`), and module-level (`graphistry.hypergraph()`)
  * **`from_edges` parameter**: Use edges dataframe instead of nodes as input
    * `g.edges(df).hypergraph(from_edges=True)` - Direct method call
    * `g.gfql(call('hypergraph', {'from_edges': True}))` - GFQL
    * Default: `from_edges=False` (backward compatible)
  * **`return_as` parameter**: Control what hypergraph returns
    * `'graph'` - Returns Plottable (for method chaining)
    * `'all'` - Returns full dict with 5 keys: graph, entities, events, edges, nodes
    * `'entities'/'events'/'edges'/'nodes'` - Returns specific DataFrame
  * **Context-specific defaults** for optimal UX:
    * Module-level `graphistry.hypergraph(df)`: `return_as='all'` (backward compatible - returns dict)
    * Instance method `g.hypergraph()`: `return_as='graph'` (chainable - returns Plottable)
    * GFQL `g.gfql(call('hypergraph'))`: `return_as='graph'` (chainable - returns Plottable)
  * **Type safety**: Added `@overload` decorators for MyPy type inference based on `return_as` value
  * **Examples**:
    * Chainable: `g.hypergraph().plot()` - Returns Plottable
    * Full dict: `result = graphistry.hypergraph(df); g = result['graph']` - Backward compatible
    * Explicit all: `result = g.hypergraph(return_as='all')` - Get all 5 components
    * Extract DataFrame: `entities = g.hypergraph(return_as='entities')` - Just entities
    * From edges: `g.edges(df).hypergraph(from_edges=True, entity_types=['src', 'dst'])`

### Fixed
* **Hypergraph: Critical bug fix for return_as='graph' routing** (#763)
  * **Before**: `g.hypergraph()` incorrectly returned full dict (preventing method chaining)
  * **After**: `g.hypergraph()` correctly returns Plottable (enables `g.hypergraph().plot()`)
  * Impact: Instance methods and GFQL calls now chainable as designed
  * Added 'all' option for explicit full dict access when needed
* **Type safety: Resolved all mypy errors in PlotterBase and time ring layout**
  * Fixed Protocol signature mismatch in PlotterBase.hypergraph - added explicit `raw_events: Optional[Any]` type annotation
  * Fixed 10 pre-existing numpy type errors in layout/ring/time.py with proper `np.int64`, `np.datetime64`, `np.timedelta64` annotations
  * Added type: ignore comments for genuine numpy datetime arithmetic stub limitations
  * All 42 layout tests pass, full codebase now passes mypy type checks

## [0.43.1 - 2025-10-09]

### Added
* GFQL: Schema-changing operations (UMAP, hypergraph) now supported in chains (#761)
  * **UMAP in chains**: Can now use `call('umap', {...})` mixed with filters and other operations
  * **Hypergraph in chains**: Removed mixing restriction - now allows `[n(...), call('hypergraph', {...})]`
  * **Usage**: `g.gfql([n({'type': 'person'}), call('umap', {'n_neighbors': 15}), e()])`
  * Implemented via recursive dispatch that splits chains at schema-changer boundaries

### Fixed
* GFQL: Fix `"Column 'index' not found in edges"` error in schema-changing operations (#761)
  * Schema-changers now execute as: `before → schema_changer → rest` for proper isolation
  * Prevents tracking column conflicts when UMAP/hypergraph create new graph structures
* GFQL: Respect validate_schema flag for singleton schema-changers
  * Added validation check before execute_call() to honor user's validate_schema setting
* GFQL: Replace assertion with GFQLTypeError for proper error handling
  * Schema-changer type validation now uses structured exception instead of assert

## [0.43.0 - 2025-10-08]

### Added
* GFQL: Policy hook system for external query control and Hub integration
  * **Four-phase hooks**: `preload`, `postload`, `precall`, `postcall`
  * **Accept/Deny pattern**: Policies return `None` (accept) or raise `PolicyException` (deny)
  * **Context-rich**: Full access to query, graph stats, operation details, and timing
  * **Features**:
    * `preload` - Control before data loading (JWT validation, dataset access)
    * `postload` - Validate after data loading (size limits, content checks)
    * `precall` - Control before operation execution (feature gating, parameter validation)
    * `postcall` - Monitor after execution (performance tracking, result validation)
  * **Remote data support**: Special handling for `ASTRemoteGraph` with `is_remote` flag
  * **Thread-safe**: Uses thread-local storage with recursion prevention
  * **Usage**: `g.gfql(query, policy={'preload': check_auth, 'postcall': track_perf})`
* GFQL: Added UMAP call operation support
  * **UMAP embeddings**: UMAP dimensionality reduction available via `call('umap', {...})`
  * **Full parameter support**: All UMAP parameters validated through call safelist
  * **Policy integration**: UMAP operations controllable through precall/postcall policy hooks
  * **Usage**: `g.gfql(call('umap', {'X': ['x', 'y'], 'n_neighbors': 15}))`

### Fixed
* GFQL: Fixed remote operations incorrectly treating HTTP error responses as zip files
  * Added proper HTTP status code checking before attempting to parse server responses
  * Server validation errors now surface correctly instead of being masked by zip parsing failures

## [0.42.4 - 2025-10-05]

### Added
* GFQL: Remote GFQL persistence with persist=True parameter (#760)
  * Added `persist=False` parameter to `gfql_remote()` and `gfql_remote_shape()` methods
  * Added `url` property to access visualization URLs after server-side persistence
  * Enables server-side dataset persistence eliminating client round-trips

## [0.42.3 - 2025-10-04]

### Fixed
* GFQL: Fix dict-to-AST conversion in list contexts (#758)
  * Fixed critical regression where `g.gfql([{"type": "Node", ...}])` failed with `TypeError: 'dict' object is not callable`
  * Added dict-to-AST conversion loop in list processing branch using `from_json()`
  * Maintains backward compatibility while enabling dict convenience syntax within list queries
  * Added comprehensive `TestGFQLDictConversion` class with 6 regression tests for all dict conversion scenarios

## [0.42.2 - 2025-10-03]

### Fixed
* Tests: Fix NoAuthTestCase authentication bypass pattern that was broken due to incorrect operation order
  * `register(api=1)` was resetting `_is_authenticated` back to False after it was set to True
  * Fixed by calling `register()` first, then setting `_is_authenticated = True`
  * Added `setUp()` method to reset authentication state before each test for better isolation
  * Added comprehensive documentation explaining this is a temporary hack

## [0.42.1 - 2025-10-02]

### Fixed
* neo4j: Handle new spatial object format in driver 5.28+ for backwards compatibility

## [0.42.0 - 2025-10-02]

### Fixed
* GFQL: Fix hypergraph typing - add method to Plottable Protocol, resolve circular import

### Added
* GFQL: Renamed `chain()` methods to `gfql()` for clarity
  * New methods available: `g.gfql([...])`, `g.gfql_remote([...])`, `g.gfql_remote_shape([...])`
  * The old `chain*` methods are deprecated with no sunset date - continue working as before
  * All functionality remains the same, only method names have been added
* GFQL: Let bindings now accept ASTNode/ASTEdge matchers directly (#751)
  * Direct syntax: `let({'persons': n({'type': 'person'})})` without Chain wrapper
  * Auto-converts list syntax to Chain for backward compatibility
  * **Important**: Uses FILTER semantics - `n()` returns nodes only (no edges)
  * Independent bindings operate on root graph unless using `ref()`
* Development: Host-level convenience scripts for local testing
  * `./bin/pytest.sh` - Runs tests with highest available Python (3.8-3.14)
  * `./bin/mypy.sh` - Type checking without Docker overhead
  * `./bin/flake8.sh` - Linting with auto-detection of Python version
* GFQL: Add policy hook system for external policy injection with schema validation
  * Three-phase hooks: preload (before data), postload (after data), call (per operation)
  * Enable accept/deny/modify capabilities for GFQL queries
  * Schema validation for all policy modifications
  * Recursion prevention at depth 1 for safety
  * Enriched PolicyException with phase, reason, query_type, and data_size
  * Safe graph statistics extraction for pandas, cudf, dask, and dask-cudf
  * Closure-based state management pattern for Hub integration
  * Comprehensive test coverage with 48 unit tests
* GFQL: Add hypergraph transformation support for creating entity relationships from event data
  * Simple transformation: `g.gfql(hypergraph(entity_types=['user', 'product']))`
  * Typed builder with IDE support: `from graphistry.compute import hypergraph`
  * Full parameter support: entity_types, drop_na, direct, engine (pandas/cudf/dask), etc.
  * Remote execution: `g.gfql_remote(hypergraph(...))`
  * DAG composition: Use with `let()` for complex transformations
  * Safelist validation for all hypergraph parameters
  * Enhanced `opts` parameter validation for nested structures (CATEGORIES, EDGES, SKIP)
  * 19 unit tests including mocked remote execution
* GFQL: Add comprehensive validation framework with detailed error reporting
  * Built-in validation: `Chain()` constructor validates syntax automatically
  * Schema validation: `validate_chain_schema()` validates queries against DataFrame schemas
  * Pre-execution validation: `g.gfql(ops, validate_schema=True)` catches errors before execution
  * Structured error types: `GFQLValidationError`, `GFQLSyntaxError`, `GFQLTypeError`, `GFQLSchemaError`
  * Error codes (E1xx syntax, E2xx type, E3xx schema) for programmatic error handling
  * Collect-all mode: `validate(collect_all=True)` returns all errors instead of fail-fast
  * JSON validation: `Chain.from_json()` validates during parsing for safe LLM integration
  * Helpful error suggestions for common mistakes
  * Example notebook: `demos/gfql/gfql_validation_fundamentals.ipynb`

## [0.41.2 - 2025-08-28]

### Fixed
* Improve types by surfacing more on `Plottable`
  * `umap`, `search` and `embed`
  * shared types in `embed_types.py` and `umap_types.py`
* Add `mode_action` to `.privacy`
* Fixed `contains`, `startswith`, `endswith`, and `match` predicates to prevent error when run with cuDF

## [0.41.1 - 2025-08-15]

### Fixed
* Auth: Fix `chain_remote()` and `python_remote_g()` to use client session instead of global singleton (#733)
  * Fixes authentication errors when using `client.register()` with API keys
  * Ensures proper session isolation for multi-client scenarios
* Session: Fix missing certificate_validation support in remote operations (#734)
  * Fixed `chain_remote_generic()` to respect `self.session.certificate_validation`
  * Fixed `python_remote_generic()` to respect `self.session.certificate_validation`
  * Added comprehensive test coverage for certificate validation behavior
  * Ensures SSL verification can be properly disabled when needed for self-signed certificates
* Docs: Fix case sensitivity in server toctree to link concurrency.rst (#723)
* Docs: Correct hallucinated method names in GFQL documentation (#732)
  * Fixed `chain_remote_python` → `python_remote_g` (non-existent method)
  * Fixed `remote_python_table` → `python_remote_table`
  * Fixed `remote_python_json` → `python_remote_json`
  * Fixed code indentation issues in about.rst and combo.rst
* Logging: stop attaching a handler if one exists, let caller decide how to log

### Infra
* Docs: Add RST validation tooling to prevent documentation syntax errors
  * Added rstcheck configuration to validate RST files
  * Integrated validation into Docker build process
  * Added validation script for local development

## [0.41.0 - 2025-07-26]

### Added
* GFQL: Add comprehensive validation framework with detailed error reporting
  * Built-in validation: `Chain()` constructor validates syntax automatically
  * Schema validation: `validate_chain_schema()` validates queries against DataFrame schemas
  * Pre-execution validation: `g.chain(ops, validate_schema=True)` catches errors before execution
  * Structured error types: `GFQLValidationError`, `GFQLSyntaxError`, `GFQLTypeError`, `GFQLSchemaError`
  * Error codes (E1xx syntax, E2xx type, E3xx schema) for programmatic error handling
  * Collect-all mode: `validate(collect_all=True)` returns all errors instead of fail-fast
  * JSON validation: `Chain.from_json()` validates during parsing for safe LLM integration
  * Helpful error suggestions for common mistakes
  * Example notebook: `demos/gfql/gfql_validation_fundamentals.ipynb`

### Fixed
* Docs: Fix case sensitivity in server toctree to link concurrency.rst (#723)
* Docs: Fix notebook validation error in hop_and_chain_graph_pattern_mining.ipynb by adding missing 'outputs' field to code cell

### Infra
* CI: Add explicit timeout-minutes to all CI jobs to prevent stuck workflows (#710)
* CI: Add smart change detection to optimize CI runtime (#710)
  * Python changes trigger lint/type checks and Python tests
  * Documentation changes only trigger docs-related tests
  * Dedicated lint/type job runs once instead of per Python version
  * Reduces CI time for focused changes (e.g., docs-only PRs)

## [0.40.0 - 2025-07-23]

### Added
* GFQL: Add comprehensive validation framework with detailed error reporting
  * Built-in validation: `Chain()` constructor validates syntax automatically
  * Schema validation: `validate_chain_schema()` validates queries against DataFrame schemas
  * Pre-execution validation: `g.chain(ops, validate_schema=True)` catches errors before execution
  * Structured error types: `GFQLValidationError`, `GFQLSyntaxError`, `GFQLTypeError`, `GFQLSchemaError`
  * Error codes (E1xx syntax, E2xx type, E3xx schema) for programmatic error handling
  * Collect-all mode: `validate(collect_all=True)` returns all errors instead of fail-fast
  * JSON validation: `Chain.from_json()` validates during parsing for safe LLM integration
  * Helpful error suggestions for common mistakes
  * Example notebook: `demos/gfql/gfql_validation_fundamentals.ipynb`

### Fixed
* Engine: Fix resolve_engine() to use dynamic import for Plottable isinstance check to avoid Jinja dependency from pandas df.style getter (#701)
* Engine: Fix resolve_engine() to check both Plotter and Plottable classes for proper type detection

### Infra
* CI: Enable parallel test execution in GPU CI with pytest-xdist (#703)

### Docs
* Update copyright year from 2024 to 2025 in documentation and LICENSE.txt
* GFQL: Add comprehensive specification documentation (#698)
  * Core language specification with formal grammar, operations, predicates, and type system
  * Cypher to GFQL translation guide with Python and wire protocol examples
  * Python embedding guide with pandas/cuDF integration details
  * Wire protocol JSON format for client-server communication
  * Fix terminology: clarify g._node (node ID column) vs g._nodes (DataFrame)
  * Emphasize GFQL's declarative nature for graph-to-graph transformations
  * Add validation framework documentation with error code reference

## [0.39.1 - 2025-07-07]

### Fixed
* KQL: Fix Kusto syntax error: missing closing parenthesis in graph_query method (#689)

### Docs
* KQL: Add Microsoft Azure Data Explorer (Kusto) demo notebook to documentation TOC
* KQL: Update tutorial text

## [0.39.0 - 2025-06-30]

### Added
* Multi-tenant support: `graphistry.client()` and `graphistry.set_client_for()`
  * Global interface `PyGraphistry` class => Global `GraphistryClient` instance
  * `graphistry.client()` creates an independent `GraphistryClient` instance
* Type annotations added, especially in PlotterBase.py, arrow_uploader.py, and pygraphistry.py

### Changed
* Refactored Kusto and Spanner plugins:
  * Renamed `kustograph.py` to `kusto.py` for consistency
  * Renamed `spannergraph.py` to `spanner.py` for consistency
  * Improved configuration handling and error messages
* Enhanced test coverage with new tests for client_session, kusto, and spanner modules

### Breaking 🔥
* Plugin module renames: `graphistry.plugins.kustograph` → `graphistry.plugins.kusto` and `graphistry.plugins.spannergraph` → `graphistry.plugins.spanner`
* Configuration for `Spanner` now uses `g.configure_spanner(...)` instead of `g.register(spanner_config={...})`
* Configuration for `Kusto` now uses `g.configure_kusto(...)` instead of `g.register(kusto_config={...})`

### Fixed
* Fixed overzelous cache in `ArrowFileUploader`, now uses hashes to memoize uploads

## [0.38.3 - 2025-06-24]

### Fixed
* Fix relative imports in GFQL modules that broke pip install (#681)
  * Replace all `..` relative imports with absolute `graphistry.` imports
  * Add missing `__init__.py` files in `graphistry.models.gfql` subdirectories
  * Add lint check in `bin/lint.sh` to prevent future relative imports
  * Add Docker-based pip install test to CI pipeline

## [0.38.2 - 2025-06-24]

### Added
* GFQL temporal predicates and type system for date/time comparisons
  * Support for datetime, date, and time comparisons with operators: `gt`, `lt`, `ge`, `le`, `eq`, `ne`, `between`, `is_in`
  * Proper timezone handling for datetime comparisons
  * Type-safe temporal value handling with TypeGuard annotations
  * Temporal value classes: `DateTimeValue`, `DateValue`, `TimeValue` for explicit temporal types
  * Wire protocol support for JSON serialization of temporal predicates
  * Comprehensive documentation: datetime filtering guide, wire protocol reference, and examples notebook

## [0.38.1 - 2025-06-24]

### Breaking
* Plottable is now a Protocol
* py.typed added, type checking active on PyGraphistry!
* transform() and transform_umap() now require some parameters to be keyword-only

### Added
* CI: Enable notebook validation by default in docs builds (set VALIDATE_NOTEBOOK_EXECUTION=0 to disable)
* CI: Run notebook validation after doc generation for faster error detection

### Fixed
* Fix Sphinx documentation build errors in docstrings for kusto and spanner methods
* Fix toctree references to use correct file names without extensions
* Remove inherited members from PyTorch nn.Module in RGCN documentation to avoid formatting conflicts
* Fix Unicode characters in datetime_filtering.md for LaTeX compatibility

## [0.38.0 - 2025-06-17]

### Changed
* PyPI publish workflow now uses Trusted Publishing (OIDC) instead of password authentication

## [0.38.0 - 2025-06-17]

### Feat
* Kusto/Azure Data Explorer integration. `PyGraphistry.kusto()`, `kusto_query()`, `kusto_query_graph()`
* Extra kusto install target `pip install graphistry[kusto]` installs azure-kusto-data, azure-identity

### Fixed
* Fix sentence transformer model name handling to support both legacy format and new organization-prefixed formats (e.g., `mixedbread-ai/mxbai-embed-large-v1`)

### Changed
* Legacy `Plottable.spanner_init()` & `PyGraphistry.spanner_init()` helpers no longer shipped. Use `spanner()`

### Breaking
* Kusto device authentication doesn't persist.

### Test
* Add comprehensive tests for sentence transformer model name formats including legacy, organization-prefixed, and local path formats

## [0.37.0 - 2025-06-05]

### Fixed

* Fix embed_utils.py modifying global logging.StreamHandler.terminator ([#660](https://github.com/graphistry/pygraphistry/issues/660)) ([8480cd06](https://github.com/graphistry/pygraphistry/commit/8480cd06))

### Breaking 🔥

* `FeatureMixin.transform()` now raises `ValueError` for invalid `kind` parameter instead of silently continuing ([25e4bf51](https://github.com/graphistry/pygraphistry/commit/25e4bf51))
* `FeatureMixin._transform()` now raises `ValueError` when encoder is not initialized instead of returning `None` ([25e4bf51](https://github.com/graphistry/pygraphistry/commit/25e4bf51))
* `UMAPMixin.transform_umap()` now always returns `pd.DataFrame` (possibly empty) instead of `None` for `y_` in tuple return ([d2941ec4](https://github.com/graphistry/pygraphistry/commit/d2941ec4))

### Chore

* Switch to setup_logger utility in multiple modules ([842fb904](https://github.com/graphistry/pygraphistry/commit/842fb904))
* Add AI_PROGRESS/ and PLAN.md to .gitignore ([f0c18b3b](https://github.com/graphistry/pygraphistry/commit/f0c18b3b), [ac25a356](https://github.com/graphistry/pygraphistry/commit/ac25a356))

### Docs

* Add AI assistant prompt templates and conventional commits guidance ([a52048a7](https://github.com/graphistry/pygraphistry/commit/a52048a7))
* Simplify CLAUDE.md to point to ai_code_notes README ([e5393381](https://github.com/graphistry/pygraphistry/commit/e5393381))
* Update AI assistant documentation with Docker-first testing ([db5496eb](https://github.com/graphistry/pygraphistry/commit/db5496eb))

## [0.36.2 - 2025-05-16]

### Feat

* GFQL: Hop pattern matching now supports node ID column having same name as edge source or destination column

### Perf

* GFQL: Optimize hop operations with improved memory usage and reduced redundancy 

### Test

* GFQL: Comprehensive tests for column name conflicts in chain pattern matching

### Infra

* Add CLAUDE.md with performance guidelines

## [0.36.1 - 2025-04-17]

### Feat

* Add "erase_files_on_fail" option to plot and upload functions

## [0.36.0 - 2025-02-05]

### Breaking

* `from_cugraph` returns using the src/dst bindings of `cugraph.Graph` object instead of base `Plottable`
* `pip install graphistry[umap-learn]` and `pip install graphistry[ai]` are now Python 3.9+ (was 3.8+)
* `Plottable`'s fields `_node_dbscan` / `_edge_dbscan` are now `_dbscan_nodes` / `_dbscan_edges`

### Feat

* Switch to `skrub` for feature engineering
* More AI methods support GPU path
* Support cugraph 26.10+, numpy 2.0+
* Add more umap, dbscan fields to `Plottable`

### Infra

* `[umap-learn]` + `[ai]` unpin deps - scikit, scipy, torch (now 2), etc

### Refactor

* Move more type models to models/compute/{feature,umap,cluster}
* Turn more print => logger

### Fixes

* Remove lint/type ignores and fix root causes

### Tests

* Stop ignoring warnings in featurize and umap
* python version tests use corresponding python version for mypy
* ci umap tests: py 3.8, 3.9 => 3.9..3.12
* ci ai tests: py 3.8, 3.9 => 3.9..3.12
* ci tests dgl
* plugin tests check for module imports

## [0.35.10 - 2025-01-24]

### Fixes: 

* Spanner: better handling of spanner_config issues: #634, #644

## [0.35.9 - 2025-01-22]

### Docs 

* Spanner: minor changes to html and markdown in notebook for proper rendering in readthedocs 

## [0.35.8 - 2025-01-22]

### Docs

* Spanner: fix for plots rendering in readthedocs demo notebooks


## [0.35.7 - 2025-01-22]

### Feat 

* added support for Google Spanner Graph and Google Spanner `spanner_gql_to_g` and `spanner_query_to_df` 
* added new Google Spanner Graph demo notebook 

## [0.35.6 - 2025-01-11]

### Docs

* Fix typo in new shaping tutorial
* Privacy-preserving analytics

## [0.35.5 - 2025-01-10]

### Docs

* New tutorial on graph shaping

## [0.35.4 - 2024-12-28]

### Fixes

* `Plottable._render` now typed as `RenderModesConcrete`
* Remote GFQL - Handle `output_type is None` 

## [0.35.3 - 2024-12-24]

### Docs

* Rename CONTRIBUTE.md to CONTRIBUTING.md to match OSS standards (snyk)
* setup.py: add project_urls
* Add FUNDING.md
* Add CODE_OF_CONDUCT.md

### Feat

* GFQL serialization: Edge AST node deserializes as more precise `ASTEdge` subclasses

### Fixes

* GFQL Hop: Detect #614 of node id column name colliding with edge src/dst id column name and raise `NotImplementedError`
* MyPy: Remove explicit type annotation from Engine

## [0.35.2 - 2024-12-13]

### Docs

* Python remote mode notebook: Fixed engine results
* Python remote mode: Add JSON example

## [0.35.1 - 2024-12-11]

### Fixes

* Fix broken imports in new GFQL remote mode

## [0.35.0 - 2024-12-10]

### Docs

* New tutorial on GPU memory management and capacity planning in the GPU section
* New tutorial on remote-mode GFQL
* New tutorial on remote-mode Python

### Feat

* `plot(render=)` supports literal-typed mode values: `"auto"`, `"g"`, `"url"`, `"ipython"`, `"databricks"`, where `"g"` is a new Plottable
* Remote metadata: Expose and track uploaded `._dataset_id`, `._url`, `._nodes_file_id`, and `._edges_file_id`
* Remote upload: Factor out explicit upload method `g2 = g1.upload(); assert all([g2._dataset_id, g2._nodes_file_id, g2._edges_file_id])` from plot interface
* Remote dataset: Remote dataset binding via `g1 = graphistry.bind(dataset_id='abc123')`
* Remote GFQL: Remote GFQL calls via `g2 = g1.chain_remote([...])` and `meta_df = g1.chain_remote_shape([...])`
* Remote GPU Python: Remote Python calls via `g2 = g1.python_remote_g(...)`, `python_remote_table()`, and `python_remote_json()` for different return types

### Changed

* `plot(render=)` now `Union[bool, RenderMode]`, not just `bool` 

## [0.34.17 - 2024-10-20]

### Added

* Layout: `circle_layout()` that moves points to one or more rings based on an ordinal field such as degree
* Layout: `fa2_layout()` that uses the ForceAtlas2 algorithm to lay out the graph, with some extensions.
* Layout: `group_in_a_box_layout()` is significantly faster in CPU and GPU mode
* Layout: `group_in_a_box_layout()` exposes attribute `_partition_offsets`
* Compute methods `g.to_pandas()` and `g.to_cudf()`

### Fix

* cugraph methods now handle numerically-typed node/edge index columns
* repeat calls to `fa2_layout` and `group_in_a_box_layout` now work as expected

### Docs

* Add group-in-a-box layout tutorial

### Infra

* Expose `scene_settings` in `Plottable`

## [0.34.16 - 2024-10-13]

### Docs

* Update and streamline readme.md
* Add quicksheet for overall
* More crosslinking

### Infra

* Add markdown support to docsite
* ReadTheDocs homepage reuses github README.md
* Docs pip install caches
* Drop SVGs and external images during latexpdf generation

### Changed

* Treemap import `squarify` deferred to use to allow core import without squarify installed, such as in `--no-deps`

## [0.34.15 - 2024-10-11]

### Docs

* Improve GFQL translation doc
* Add examples and API links: Shaping, Hypergraphs, AI & ML
* Add performance docs
* Add AI examples

## [0.34.14 - 2024-10-09]

### Added

* HTTP responses with error status codes log an `logging.ERROR`-level message of the status code and response body

## [0.34.13 - 2024-10-07]

### Docs

* Add more GFQL cross-references

## [0.34.12 - 2024-10-07]

### Docs

* Fix ipynb examples in ReadTheDocs distribution

## [0.34.11 - 2024-10-07]

### Fix

* Types

### Infra

* Enable more Python version checks

## [0.34.10 - 2024-10-07]

### Fix

* Docs: Notebook builds

### Docs

* More links, especially around plugins
* Update color theme to match Graphistry branding

## [0.34.9 - 2024-10-07]

### Fix

* Docs: 10 Minutes to PyGraphistry links

## [0.34.8 - 2024-10-06]

### Fix

* Docs: PDF support
* Docs: Links

### Docs

* More accessible theme

## [0.34.7 - 2024-10-06]

### Docs

* RTD: Added notebook tutorials 
* RTD: Added various guides
* RTD: Added cross-references
* RTD: Cleaner navigation

### Infra

* Python: Add Python 12 to CI and document support
* Docs: Udated dependencies - Sphinx 8, Python 12, and various related
* Docs: Added nbsphinx - hub url grounding, ...
* Docs: Redo as a docker compose flow with incremental builds (docker, sphinx)
* Docs: Updated instructions for new flow

### Fix

* Docs: 2024
* Notebooks: Compatibility with nbsphinx - exactly one title heading, no uncommented `!`, correct references, ...

## [0.34.6 - 2024-10-04]

### Added

* Plugins: graphviz bindings, such as `g.layout_graphviz("dot")`

### Docs

* Reorganized readthedocs
* Added intro tutorials: `10 Minutes to PyGraphistry`, `10 Minutes to GFQL`, `Login and Sharing`

## [0.34.5 - 2024-09-23]

### Fixed

* GFQL: Fix `chain()` regression around an incorrectly disabled check manifesting as https://github.com/graphistry/pygraphistry/issues/583
* GFQL: Fix `chain()`, `hop()` traverse filtering logic for a multi-hop edge scenarios
* GFQL: Fix `hop()` predicate handling in multihop scenarios

### Infra

* GFQL: Expand test suite around multihop edge predicates in `hop()` and `chain()`

## [0.34.4 - 2024-09-20]

### Added

* UMAP: Optional kwargs passthrough to umap library constructor, fit, and transform methods: `g.umap(..., umap_kwargs={...}, umap_fit_kwargs={...}, umap_transform_kwargs={...})`
* Additional GPU support in featurize paths

### Changed

* Replace `verbose` with `logging`

### Refactor

* Narrow `use_scaler` and `use_scaler_target` typing to `ScalerType` (`Literal[...]`) vs `str`
* Rename `featurize_or_get_nodes_dataframe_if_X_is_None` (and edges variant) as non-private due to being shared

### Fixed

* get_indegrees: Fix warning https://github.com/graphistry/pygraphistry/issues/587

## [0.34.3 - 2024-08-03]

### Added

* Layout `modularity_weighted_layout` that uses edge weights to more strongly emphasize community structure

### Docs

* Tutorial for `modularity_weighted_layout`

### Infra

* Upgrade tests to`docker compose` from `docker-compose` 
* Remove deprecated `version` to address warnings

## [0.34.2 - 2024-07-22]

### Fixed

* Graceful CPU fallbacks: When lazy GPU dependency imports throw `ImportError`, commonly seen due to broken CUDA environments or having CUDA libraries but no GPU, warn and fall back to CPU.

* Ring layouts now support filtered inputs, giving expected positions

* `encode_axis()` updates are now functional, not inplace

### Changed

* Centralize lazy imports into `graphistry.utils.lazy_import`
* Lazy imports distinguish `ModuleNotFound` (=> `False`) from `ImportError` (warn + `False`)

## [0.34.1 - 2024-07-17]

### Infra

* Upgrade pypi automation to py3.8

## [0.34.0 - 2024-07-17]

### Added

* Ring layouts: `ring_categorical_layout()`, `ring_continuous_layout()`, `time_ring_layout()`
* Plottable interface includes `encode_axis()`, `settings()`
* Minimal global config manager

### Infra

* Test GPU infra updated to Graphistry 2.41 (RAPIDS 23.10, CUDA 11.8)
* Faster test preamble
* More aggressive low-memory support in GPU UMAP unit tests 

### Fixed

* cudf materialize nodes auto inference
* workaround feature_utils typecheck fail 

### Docs

* Ring layouts

### Breaking 🔥

* Dropping support for Python 3.7 (EOL)

## [0.33.9 - 2024-07-04]

### Added

* Added `personalized_pagerank` to the list of supported `compute_igraph` algorithms.

## [0.33.8 - 2024-04-30]

### Fixed

* Fix from_json when json object contains predicates.

## [0.33.7 - 2024-04-06]

### Fixed

* Fix refresh() for SSO

## [0.33.6 - 2024-04-05]

### Added

* `featurize()`, on error, coerces `object` dtype cols to `.astype(str)` and retries

## [0.33.5 - 2024-03-11]

### Fixed

* Fix upload-time validation rejecting graphs without a nodes table

## [0.33.4 - 2024-02-29]

### Added

* Fix validations import.

## [0.33.3 - 2024-02-28]

### Added

* Validations for dataset encodings.

## [0.33.2 - 2024-02-24]

### Added

* GFQL: Export shorter alias `e` for `e_undirected`
* Featurize: More auto-dropping of non-numerics when no `dirty_cat`

### Fixed

* GFQL: `hop()` defaults to `debugging_hop=False`
* GFQL: Edge cases around shortest-path multi-hop queries failing to enrich against target nodes during backwards pass

### Infra

* Pin test env to work around test fails: `'test': ['flake8>=5.0', 'mock', 'mypy', 'pytest'] + stubs + test_workarounds,` +  `test_workarounds = ['scikit-learn<=1.3.2']`
* Skip dbscan tests that require umap when it is not available

## [0.33.0 - 2023-12-26]

### Added

* GFQL: GPU acceleration of `chain`, `hop`, `filter_by_dict`
* `AbstractEngine`  to `engine.py::Engine` enum
* `compute.typing.DataFrameT` to centralize df-lib-agnostic type checking

### Refactor

* GFQL and more of compute uses generic dataframe methods and threads through engine

### Infra

* GPU tester threads through LOG_LEVEL

## [0.32.0 - 2023-12-22]

### Added

* GFQL `Chain` AST object
* GFQL query serialization - `Chain`, `ASTObject`, and `ASTPredict` implement `ASTSerializable`
  - Ex:`Chain.from_json(Chain([n(), e(), n()]).to_json())`
* GFQL predicate `is_year_end`

### Docs

* GFQL in readme.md

### Changes

* Refactor `ASTEdge`, `ASTNode` field naming convention to match other `ASTSerializable`s

### Breaking 🔥

* GFQL `e()` now aliases `e_undirected` instead of the base class `ASTEdge`

## [0.31.1 - 2023-12-05]

### Docs

* Update readthedocs yml to work around ReadTheDocs v2 yml interpretation regressions
* Make README.md pass markdownlint
* Switch markdownlint docker channel to official and pin

## [0.30.0 - 2023-12-04]

### Added

* Neptune: Can now use PyGraphistry OpenCypher/BOLT bindings with Neptune, in addition to existing Gremlin bindings
* chain/hop: `is_in()` membership predicate, `.chain([ n({'type': is_in(['a', 'b'])}) ])`
* hop: optional df queries - `hop(..., source_node_query='...', edge_query='...', destination_node_query='...')`
* chain: optional df queries:
  - `chain([n(query='...')])`
  - `chain([e_forward(..., source_node_query='...', edge_query='...', destination_node_query='...')])`
* `ASTPredicate` base class for filter matching
* Additional predicates for hop and chain match expressions:
  - categorical: is_in (example above), duplicated
  - temporal: is_month_start, is_month_end, is_quarter_start, is_quarter_end, is_year_start, is_year_end, is_leap_year
  - numeric: gt, lt, ge, le, eq, ne, between, isna, notna
  - str: contains, startswith, endswith, match, isnumeric, isalpha, isdigit, islower, isupper, isspace, isalnum, isdecimal, istitle, isnull, notnull

### Fixed

* chain/hop: source_node_match was being mishandled when multiple node attributes exist
* chain: backwards validation pass was too permissive; add `target_wave_front` check`
* hop: multi-hops with `source_node_match` specified was not checking intermediate hops
* hop: multi-hops reverse validation was mishandling intermediate nodes
* compute logging no longer default-overrides level to DEBUG

### Infra

* Docker tests support LOG_LEVEL

### Changed

* refactor: move `is_in`, `IsIn` implementations to `graphistry.ast.predicates`; old imports preserved
* `IsIn` now implements `ASTPredicate`
* Refactor: use `setup_logger(__name__)` more consistently instead of `logging.getLogger(__name__)`
* Refactor: drop unused imports
* Redo `setup_logger()` to activate formatted stream handler iff verbose / LOG_LEVEL

### Docs

* hop/chain: new query and predicate forms
* hop/chain graph pattern mining tutorial: [ipynb demo](demos/more_examples/graphistry_features/hop_and_chain_graph_pattern_mining.ipynb)
* Neptune: Initial tutorial for using PyGraphistry with Amazon Neptune's OpenCypher/BOLT bindings

## [0.29.7 - 2023-11-02]

### Added

* igraph: support `compute_igraph('community_optimal_modularity')`
* igraph: `compute_igraph('articulation_points')` labels nodes that are articulation points

### Fixed

* Type error in arrow uploader exception handler
* igraph: default coerce Graph-type node labels to strings, enabling plotting of g.compute_igraph('k_core')
* igraph: fix coercions when using numeric IDs that were confused by igraph swizzling

### Infra

* dask: Fixed parsing error in hypergraph dask tests
* igraph: Ensure in compute_igraph tests that default mode results coerce to arrow tables
* igraph: Test chaining
* tests: mount source folders to enable dev iterations without rebuilding

## [0.29.6 - 2023-10-23]

### Docs

* Memgraph: Add tutorial (https://github.com/graphistry/pygraphistry/pull/507 by https://github.com/karmenrabar)

### Fixed

* Guard against potential `requests`` null dereference in uploader error handling

### Security

* Add control `register(..., sso_opt_into_type='browser' | 'display' | None)`
* Fix display of SSO URL

## [0.29.5 - 2023-08-23]

### Fixed

* Lint: Update flake8 in test
* AI: UMAP ignores reserved columns and fewer exceptions on low dimensionaltiy

## [0.29.4 - 2023-08-22]

### Fixed

* Lint: Dynamic type checks

### Infra

* Adding Python 3.10, 3.11 to more of test matrix
* Unpin `setuptools` and `pandas`
* Fix tests that were breaking on pandas 2+

## [0.29.3 - 2023-07-19]

### Changed

* igraph: Change dependency to new package name before old deprecates (https://github.com/graphistry/pygraphistry/pull/494)

## [0.29.2 - 2023-07-10]

### Fixed

* Security: Allow token register without org
* Security: Refresh logic

## [0.29.1 - 2023-05-03]

### Fixed 

* AI: cuml OOM fix [#482](https://github.com/graphistry/pygraphistry/pull/482)

## [0.29.0 - 2023-05-01]

### Breaking 🔥
* AI: moves public `g.g_dgl` from KG `embed` method to private method `g._kg_dgl`
* AI: moves public `g.DGL_graph` to private attribute `g._dgl_graph`
* AI: To return matrices during transform, set the flag:  `X, y = g.transform(df, return_graph=False)` default behavior is ~ `g2 = g.transform(df)` returning a `Plottable` instance. 

## [0.28.7 - 2022-12-22]

### Added
* AI: all `transform_*` methods return graphistry Plottable instances, using an infer_graph method. To return matrices, set the `return_graph=False` flag. 
* AI: adds `g.get_matrix(**kwargs)` general method to retrieve (sub)-feature/target matrices
* AI: DBSCAN -- `g.featurize().dbscan()` and `g.umap().dbscan()` with options to use UMAP embedding, feature matrix, or subset of feature matrix via `g.dbscan(cols=[...])`
* AI: Demo cleanup using ModelDict & new features, refactoring demos using `dbscan` and `transform` methods.
* Tests: dbscan tests
* AI: Easy import of featurization kwargs for `g.umap(**kwargs)` and `g.featurize(**kwargs)`
* AI: `g.get_features_by_cols` returns featurized submatrix with `col_part` in their columns
* AI: `g.conditional_graph` and `g.conditional_probs` assessing conditional probs and graph
* AI Demos folder: OSINT, CYBER demos
* AI: Full text & semantic search (`g.search(..)` and `g.search_graph(..).plot()`)
* AI: Featurization: support for dataframe columns that are list of lists -> multilabel targets
                  set using `g.featurize(y=['list_of_lists_column'], multilabel=True,...)`
* AI: `g.embed(..)` code for fast knowledge graph embedding (2-layer RGCN) and its usage for link scoring and prediction
* AI: Exposes public methods `g.predict_links(..)` and `g.predict_links_all()`
* AI: automatic naming of graphistry objects during `g.search_graph(query)` -> `g._name = query`
* AI: RGCN demos - Infosec Jupyterthon 2022, SSH anomaly detection

### Fixed

* GIB: Add missing import during group-in-a-box cudf layout of 0-degree nodes
* Tests: SSO login tests catch more unexpected exns

## [0.28.6 - 2022-11-29]


### Added

* Personal keys: `register(personal_key_id=..., personal_key_secret=...)`
* SSO: `register()` (no user/pass), `register(idp_name=...)` (org-specific IDP)

### Fixed

* Type errors

## [0.28.4 - 2022-10-22]

### Added

* AI: `umap(engine='cuml')` now supports older RAPIDS versions via knn fallback for edge creation. Also: `"umap_learn"`, defaults to `"auto"`
* `prune_self_edges()` to drop any edges where the source and destination are the same

### Fixed

* Infra: Updated github actions versions and Ubuntu environment for publishing 

## [0.28.3 - 2022-10-12]

### Added

* AI: full text & semantic search (`g.search(..)` and `g.search_graph(..).plot()`)
* Featurization: support for dataframe columns that are list of lists -> multilabel targets
                  set using `g.featurize(y=['list_of_lists_column'], multilabel=True,...)`
                  Only supports single-column data targets


## [0.28.2 - 2022-10-11]

### Changed

* Infra: Updated github actions

### Fixed

* `encode_axis()` now correctly sets axis
* work around mypy mistyping operator & on pandas series 

## [0.28.1 - 2022-10-06]

### Changed

* Speed up `g.umap()` >100x by using cuML UMAP engine
* Drop official support for Python 3.6 - its LTS security support stopped 9mo ago
* neo4j: v5 support - backwards-compatible changing derefs from id to element_id

### Added

* umap: Optional `engine` parameter (default `cuml`) for `UMAP()`
* ipynb: UMAP purpose, functionality and parameter details, with general UMAP notebook planned in future (features folder)

### Fixed

* has_umap: removed as no longer necessary

## [0.28.0 - 2022-09-23]

### Added

* neo4j: v5 support (experimental)

### Changed

* Infra: suppress igraph pandas FutureWarnings

## [0.27.3 - 2022-09-07]

### Changed

* Infra: Remove heavy AI dependencies from `pip install graphistry[dev]`

### Added

* igraph: Optional `use_vids` parameter (default `False`) for `to_igraph()` and its callers (`layout_igraph`, `compute_graph`)
* igraph: add `coreness` and `harmonic_centrality` to `compute_igraph`

### Fixed

* igraph: CI errors around igraph
* igraph: Tolerate deprecation warning of `clustering`
* Docs: Typos and updates - thanks @gadde5300 + @szhorvat !

## [0.27.2 - 2022-09-02]

### Changed

* Speed up `import graphistry` 10X+ by lazily importing AI dependencies. Use of `pygraphistry[ai]` features will still trigger slow upstream dependency initialization times upon first use.

### Fixed

* Docs: Update Labs references to Hub

## [0.27.1 - 2022-07-25]

### Fixed

* `group_in_a_box_layout()`: Remove verbose output
* `group_in_a_box_layout()`: Remove synthesized edge weight

## [0.27.0 - 2022-07-25]

### Breaking 🔥

* Types: Switch `materialize_nodes` engine param to explicitly using`Engine` typing (no change to untyped user code)

### Added

* `g.keep_nodes(List or Series)`
* `g.group_in_a_box_layout(...)`: Both CPU (pandas/igraph) and (cudf/cugraph) versions, and various partitioning/layout/styling settings
* Internal clientside Brewer palettes helper for categorical point coloring

### Changed

* Infra: CI early fail on deeper lint
* Infra: Move Python 3.6 from core to minimal tests due to sklearn 1.0 incompatibility

### Fixed

* lint
* suppress known dgl bindings test type bug

## [0.26.1 - 2022-07-01]

### Breaking 🔥

* `_table_to_arrow()` for `cudf`: Updated for RAPIDS 2022.02+ to handle deprecation of `cudf.DataFrame.hash_columns()` in favor of new `cudf.DataFrame.hash_values()`

### Added

* `materialize_nodes()`: Supports `cudf`, materializing a `cudf.DataFrame` nodes table when `._edges` is an instance of `cudf.DataFrame`
* `to_cugraph()`, `from_cugraph()`, `compute_cugraph()`, `layout_cugraph()`
* docs: [cugraph demo notebook](demos/demos_databases_apis/gpu_rapids/cugraph.ipynb)

### Changed

* Infra: Update GPU test env settings
* `materialize_nodes`: Return regular index

### Fixed

* `hypergraph()` in dask handles failing metadata type inference
* tests: gpu env tweaks
* tests: umap logging was throwing warnings

## [0.26.0 - 2022-06-03]

### Added
* `g.transform()`
* `g.transform_umap()`
* `g.scale()`
* Memoization on UMAP and Featurize calls
* Adds **kwargs and propagates them through to different function calls (featurize, umap, scale, etc)

### Breaking 🔥

* Final deprecation of `register(api=2)` protobuf/vgraph mode - also works around need for protobuf test upgrades

## [0.25.3 - 2022-06-22]

### Added

* `register(..., org_name='my_org')`: Optionally upload into an organization
* `g.privacy(mode='organization')`: Optionally limit sharing to within your organization

### Changed

* docs: `org_name` in `README.md` and sharing tutorial

## [0.25.2 - 2022-05-11]

### Added

* `compute_igraph()`
* `layout_igraph()`
* `scene_settings()`

### Fixed

* `from_igraph` uses `g._node` instead of `'name'` in more cases 

## [0.25.1 - 2022-05-08]

### Fixed

* `g.from_igraph(ig)` will use IDs (ex: strings) for src/dst values instead of igraph indexes

## [0.25.0 - 2022-05-01]

Major version bump due to breaking igraph change

### Added

* igraph handlers: `graphistry.from_igraph`, `g.from_igraph`, `g.to_igraph`
* docs: README.md examples of using new igraph methods

### Changed

* Deprecation warnings in old igraph methods: `g.graph(ig)`, `igraph2pandas`, `pandas2igraph`
* Internal igraph handlers upgraded to use new igraph methods 

### Breaking 🔥

* `network2igraph` and `igraph2pandas` renamed output node ID column to `_n_implicit` (`constants.NODE`)

## [0.24.1 - 2022-04-29]

### Fixed

* Expose symbols for `.chain()` predicates as top-level: previous `ast` export was incorrect

## [0.24.0 - 2022-04-29]

Major version bump due to large dependency increases for kitchen-sink installs and overall sizeable new feature

### Added

* Use buildkit with pip install caching for test dockerfiles
* Graph AI branch: Autoencoding via dirty_cat and sentence_transformers (`g.featurize()`)
* Graph AI branch: UMAP via umap_learn (`g.umap()`)
* Graph AI branch: GNNs via DGL (`g.build_dgl_graph()`)
* `g.reset_caches()` to clear upload and compute caches (last 100)
* Central `setup_logger()`
* Official Python 3.10 support

### Changed

* Logging: Refactor to `setup_logger(__name__)`

### Fixed

* hypergraph: use default logger instead of DEBUG

## [0.23.3 - 2022-04-23]

### Added

* `g.collapse(node='root_id', column='some_col', attribute='some_val')

## [0.23.2 - 2022-04-11]

### Fixed

* Avoid runtime import exn when on GPU-less systems with cudf/dask_cudf installed

## [0.23.1 - 2022-04-08]

### Added

* Docs: `readme.md` digest of compute methods

### Fixed

* Docs: `get_degree()` -> `get_degrees()` (https://github.com/graphistry/pygraphistry/issues/330)
* Upload memoization handles column renames (https://github.com/graphistry/pygraphistry/issues/326)

## [0.23.0 - 2022-04-08]

### Breaking 🔥

* `g.edges()` now takes an optional 4th named parameter `edge` ID

Code that looks like `g.edges(some_fn, None, None, some_arg)` should now be like `g.edges(some_fn, None, None, None, some_arg)`

* Similar new optional `edge` ID parameter in `g.bind()`

### Changed

* `g.hop()` now takes optional `return_as_wave_front=False`, primarily for internal use by `chain()`

### Added

* `g.chain([...])` with `graphistry.ast.{n, e_forward, e_reverse, e_undirected}`

## [0.22.0 - 2022-04-06]

### Added

* Node dictionary-based filtering: `g.filter_nodes_by_dict({"some": "value", "another": 2})`
* Edge dictionary-based filtering: `g.filter_edges_by_dict({"some": "value", "another": 2})`
* Hops support edge filtering: `g.hop(hops=2, edge_match={"type": "transaction"})`
* Hops support pre-node filtering: `g.hop(hops=2, source_node_match={"type": "account"})`
* Hops support post-node filtering: `g.hop(hops=2, destination_node_match={"type": "wallet"})`
* Hops defaults to full graph if no initial nodes specified: `g.hop(hops=2, edge_match={"type": "transaction"})`

## [0.21.4 - 2022-03-30]

### Added

* Horizontal and radial axis using `.encode_axis(rows=[...])`

### Fixed

* Docs: Work around https://github.com/sphinx-doc/sphinx/issues/10291

## [0.21.0 - 2022-03-13]

### Added

* Better implementation of `.tree_layout(...)` using Sugiyama; good for small/medium DAGs
* Layout rotation method `.rotate(degree)`
* Compute method `.hops(nodes, hops, to_fixed_point, direction)`

### Changed

* Infra: `test-cpu-local-minimum.sh` accepts params

## [0.20.6 - 2022-03-12]

### Fixed

* Docs: Point color encodings

## [0.20.5 - 2021-12-06]

### Changed

* Unpin Networkx

### Fixed

* Docs: Removed deprecated `api=1`, `api=2` registration calls (#280 by @pradkrish)
* Docs: Fixed bug in honeypot nb (#279 by @pradkrish)
* Tests: Networkx test version sniffing

## [0.20.3 - 2021-11-21]

### Added

* Databricks notebook connector ([PR](https://github.com/graphistry/pygraphistry/pull/277))
* Databricks notebook + dashboard example ([PR](https://github.com/graphistry/pygraphistry/pull/277), [ipynb](https://github.com/graphistry/pygraphistry/blob/ad31a227136430bcd578feac1c18e90920ab4f00/demos/demos_databases_apis/databricks_pyspark/graphistry-notebook-dashboard.ipynb))

## [0.20.2 - 2021-10-18]

### Added

* Docs: [umap_learn tutorial notebook](https://github.com/graphistry/pygraphistry/blob/master/demos/demos_databases_apis/umap_learn/umap_learn.ipynb)

## [0.20.1 - 2021-08-24]

### Added

* Docs: Sharing control [demos/more_examples/graphistry_features/sharing_tutorial.ipynb](https://github.com/graphistry/pygraphistry/blob/master/demos/more_examples/graphistry_features/sharing_tutorial.ipynb)

## [0.20.0 - 2021-08-24]

### Added
* Feature: global `graphistry.privacy()` and compositional `Plotter.privacy()`
* Docs: How to use `privacy()`

### Changed

* Docs: Start removing deprecated 1.0 API docs

## [0.19.6 - 2021-08-15]

### Fixed

* Fix: NetworkX 2.5+ support - accept minor version tags

## [0.19.5 - 2021-08-15]

### Fixed

* Fix: igraph `.plot()` arrow coercion syntax error (https://github.com/graphistry/pygraphistry/issues/257)
* Fix: Lint duplicate import warning

### Changed

* CI: Treat lint warnings as CI failures


## [0.19.4 - 2021-07-22]

### Added
* Infra: Add CI stage that installs and tests with minimal core deps (https://github.com/graphistry/pygraphistry/issues/254)

### Fixed
* Fix: Core tests pass with minimal install dependencies (https://github.com/graphistry/pygraphistry/issues/253, https://github.com/graphistry/pygraphistry/issues/254)

## [0.19.3 - 2021-07-16]

### Added
* Feature: Compute methods `materialize_nodes`, `get_degrees`, `drop_nodes`, `get_topological_levels`
* Feature: Layout methods `tree_layout`, `layout_settings`
* Docs: New compute and layout methods

## [0.19.2 - 2021-07-14]

### Added
* Feature: `g.fetch_edges()` for neptune/gremlin edge attributes

### Fixed
* Fix: `g.fetch_nodes()` for neptune/gremlin node attrbutes

## [0.19.1 - 2021-07-09]

### Added
* Docs: [demos/demos_databases_apis/neptune/neptune_tutorial.ipynb](https://github.com/graphistry/pygraphistry/blob/master/demos/demos_databases_apis/neptune/neptune_tutorial.ipynb)

### Changed
* Docs: Updated [demos/for_analysis.ipynb](https://github.com/graphistry/pygraphistry/blob/master/demos/for_analysis.ipynb) to `api=3`

### Fixed
* Fix: Gremlin (Neptune) connector deduplicates nodes/edges

## [0.19.0 - 2021-07-09]

### Added
* Feature: Gremlin connector (GraphSONSerializersV2d0)
* Feature: Cosmos connector
* Feature: Neptune connector
* Feature: Chained composition operators:
  * `g.pipe((lambda g, a1, ...: g2), a1, ...)`
  * `g.edges((lambda g, a1, ...: df), None, None, a1, ...)`
  * `g.nodes((lambda g, a1, ...: df), None, a1, ...)`
* Feature: plotter::infer_labels: Guess node label names when not set, instead of defaulting to node_id. Runs during plots.
* Infra: Jupyter notebook: `cd docker && docker-compose build jupyter && docker-compose up jupyter`
* Docs: Neptune, Cosmos, chained composition

### Changed
* Refactor: Split out PlotterBase, interface Plottable

### Fixed
* Fix: Plotter has `hypergraph()`

## [0.18.2 - 2021-04-29]

### Added
* Docs: security.md

### Fixed

* Hypergraphs - detect and handle mismatching types across partitions

### Changed

* Infra: Speedup testing containers via incrementalization and docker settings
* Infra: Update testing container base builds

## [0.18.1 - 2021-03-26]

### Added

* Feature: Hypergraphs in dask, dask_cudf modes. Mixed nan support. (https://github.com/graphistry/pygraphistry/pull/225)
* Feature: Dask/dask_cuda frames can be passed in, which will be .computed(), memoized, and converted to arrow (https://github.com/graphistry/pygraphistry/pull/225)
* Infra: Test env var controls - WITH_LINT=1, WITH_TYPECHECK=1, WITH_BUILD=1 (https://github.com/graphistry/pygraphistry/pull/225)
* Docs: Inline hypergraph examples  (https://github.com/graphistry/pygraphistry/pull/225)

### Changed
* CI: Disable seccomp during test (docker perf) (https://github.com/graphistry/pygraphistry/pull/225)

## [0.18.0 - 2021-03-21]

### Added

* Feature: cudf mode for hypergraph (https://github.com/graphistry/pygraphistry/pull/224)
* Feature: pandas mode for hypergraph uses all-vectorized operations (https://github.com/graphistry/pygraphistry/pull/224)
* Infra: Engine class for picking dataframe engine - pandas/cudf/dask/dask_cudf (https://github.com/graphistry/pygraphistry/pull/224)
* CI: mypy type checking (https://github.com/graphistry/pygraphistry/pull/222)
* CI: GPU test harness (https://github.com/graphistry/pygraphistry/pull/223)

### Changed

* Hypergraph: Uses new pandas/cudf implementations (https://github.com/graphistry/pygraphistry/pull/224)

### Added

* Infra: Issue templates for bugs and feature requests

## [0.17.0 - 2021-02-08]

### Added

* Docs: Overhaul Sphinx docs - Update, clean all warnings, add to CI, reject commits that fail
* Docs: Setup.py (pypi) now includes full README.md
* Docs: Added ARCHITECTURE, CONTRIBUTE, and expanded DEVELOP
* Garden: DRY for CI + local dev via shared bin/ scripts
* Docker: Downgrade local dev 3.7 -> 3.6 to more quickly catch minimum version errors
* CI: Now tests building docs (fail on warnings), pypi wheels distro, and neo4j connector

### Breaking 🔥

* Changes in setup.py extras_require: 'all' installs more

## [0.16.3 - 2021-02-08]

### Added

* Docs: ARCHITECTURE.md and CONTRIBUTE.md

### Changed
* Quieted memoization fail warning
* CI: Removed TravisCI in favor of GHA
* CD: GHA now handles PyPI publish on tag push
* Docs: Readme install clarifies Python 3.6+
* Docs: Update DEVELOP.md dev flow

## [0.16.2 - 2021-02-08]

### Added

* Friendlier error message for calling .cypher(...) without setting BOLT auth/driver (https://github.com/graphistry/pygraphistry/issues/204) 
* CI: Run containerized neo4j connector tests
* Infrastructure: Set Python 3.9 support metadata

### Fixed

* Memoization: When memoize hashes throw exceptions, emit warning and fallback to unmemoized (b7a25c74e)

## [0.16.1] - 2021-02-07

### Added

* Friendlier error message for api=1, 2 server non-json responses (https://github.com/graphistry/pygraphistry/pull/187)
* CI: Moved to GitHub Actions for CI + optional manual publish
* CI: Added Python 3.9 to test matrix
* Infrastructure: Upgraded Versioneer to 0.19
* Infrastructure: Fewer warnings and enforce flake8 CI checks

### Breaking 🔥

* None known; many small changes to fix warnings so version bump out of caution

## [0.15.0] - 2021-01-11

### Added
* File API: Enable via `.plot(as_files=True)`. By default, auto-skips file re-uploads (disable via `.plot(memoize=False)`) for tables with same hash as those already uploaded in the same session. Use with `.register(api=3)` clients on Graphistry `2.34`+ servers. More details at  (https://github.com/graphistry/pygraphistry/pull/195) .
* Dev: More docs and logging as part of https://github.com/graphistry/pygraphistry/pull/195
* Auth service account docs in README.md (12.2.2020)

## [0.14.1] - 2020-11-16

### Added
* Examples for icons, badges, and new node/edge bindings
* graph-app-kit links
* Slack link

### Fixed
* Python test matrix: Removed 3.9
* Propagate misformatted etl1/2 server errors 

## [0.14.0] - 2020-10-12

### Breaking 🔥
* Warnings: Standardizing on Python's warnings.warn

### Fixed
* Neo4j: Improve handling of empty query results (https://github.com/graphistry/pygraphistry/issues/178)

### Added
* Icons: Add new as_text, blend_mode, border, and style options (Graphistry 2.32+)
* Badges: Add new badge encodings (Graphistry 2.32.+)
* Python 3.8, 3.9 in test matrix
* New binding shortcuts `g.nodes(df, col)` and `g.nodes(df, src_col, dst_col)`

### Changed
* Python 2.7: Removed __future__ (Python 2.7 has already been EOL so not breaking)
* Redid ipython detection
* Imports: Refactoring for more expected style
* Testing: Fixed most warnings in preperation for treating them as errors
* Testing: Integration tests against self-contained neo4j instance

## [0.13.0] - 2020-09-17

### Added

- Chainable methods `.addStyle()` and `.style()` in `api=3` for controlling foreground, background, logo, and page metadata. Requires Graphistry 2.31.10+ [08eddb8](https://github.com/graphistry/pygraphistry/pull/175/commits/08eddb8fe3ce8ebe66ad2773fc8ee57dfad2dc58)
- Chainable methods `.encode_[point|edge]_[color|icon|size]()` for more powerful *complex* encodings, and underlying generic handler `__encode()`. Requires Graphistry 2.31.10+ [f370ca8](https://github.com/graphistry/pygraphistry/pull/175/commits/f370ca82931e8fb61e40d62ba397b95e0d474f7f)
- More usage examples in README.md

### Changed

- Split `ArrowLoader::*encoding*`methods to `*binding*` vs. `*encoding*` ones to more precisely reflect the protocol. Not considered breaking as an internal method.

## [0.12.0] - 2020-09-08

### Added

- Neo4j 4 temporal and spatial type support - [#172](https://github.com/graphistry/pygraphistry/pull/172)
- CHANGELOG.md

### Changed
- Removed deprecated docker test harness in favor of `docker/` - [#172](https://github.com/graphistry/pygraphistry/pull/172)
