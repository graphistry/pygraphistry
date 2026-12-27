# -*- coding: utf-8 -*-
"""
Tests for Polars DataFrame support across plot, compute, and hypergraph paths.
Covers graphistry/pygraphistry#1133.

polars.DataFrame and polars.LazyFrame should work everywhere pd.DataFrame works for:
  - plot() upload path (via _table_to_arrow)
  - deprecated _table_to_pandas() compatibility shim
  - materialize_nodes() / get_degrees() / get_indegrees() / get_outdegrees()
  - hypergraph()
"""
import math
import sys
import pandas as pd
import pyarrow as pa
import unittest
from unittest import mock

try:
    import polars as pl
    HAS_POLARS = True
except ImportError:
    pl = None  # type: ignore[assignment]
    HAS_POLARS = False

from graphistry.tests.common import NoAuthTestCase
from graphistry.tests.test_compute import CGFull

# Module-level fixtures — only evaluated when polars is installed
if HAS_POLARS:
    EDGES_PL = pl.DataFrame({"src": ["a", "b", "c"], "dst": ["b", "c", "a"]})
    EDGES_LAZY = EDGES_PL.lazy()
    NODES_PL = pl.DataFrame({"id": ["a", "b", "c"], "v": [1, 2, 3]})
    NODES_LAZY = NODES_PL.lazy()
    EVENTS_PL = pl.DataFrame({"user": ["alice", "bob", "alice"], "action": ["click", "view", "buy"]})
    EVENTS_LAZY = EVENTS_PL.lazy()

EDGES_PD = pd.DataFrame({"src": ["a", "b", "c"], "dst": ["b", "c", "a"]})
NODES_PD = pd.DataFrame({"id": ["a", "b", "c"], "v": [1, 2, 3]})


# ------------------------------------------------------------------
# PlotterBase internals — _table_to_arrow and deprecated _table_to_pandas
# ------------------------------------------------------------------

@unittest.skipUnless(HAS_POLARS, "polars not installed")
class TestPolarsInternals(NoAuthTestCase):

    def test_table_to_pandas_dataframe(self):
        with self.assertWarns(DeprecationWarning):
            result = CGFull()._table_to_pandas(EDGES_PL)
        self.assertIsInstance(result, pd.DataFrame)
        self.assertEqual(list(result.columns), ["src", "dst"])

    def test_table_to_pandas_lazyframe(self):
        with self.assertWarns(DeprecationWarning):
            result = CGFull()._table_to_pandas(EDGES_LAZY)
        self.assertIsInstance(result, pd.DataFrame)
        self.assertEqual(list(result.columns), ["src", "dst"])

    def test_table_to_arrow_dataframe(self):
        result = CGFull()._table_to_arrow(EDGES_PL, memoize=False)
        self.assertIsInstance(result, pa.Table)
        self.assertFalse(result.schema.metadata)  # polars metadata must be stripped

    def test_table_to_arrow_lazyframe(self):
        result = CGFull()._table_to_arrow(EDGES_LAZY, memoize=False)
        self.assertIsInstance(result, pa.Table)

    def test_table_to_arrow_memoization(self):
        """Same polars frame → same Arrow object returned (memoized)."""
        g = CGFull()
        r1 = g._table_to_arrow(EDGES_PL, memoize=True)
        r2 = g._table_to_arrow(EDGES_PL, memoize=True)
        self.assertIs(r1, r2)

    def test_table_to_arrow_schema_metadata_stripped(self):
        """Polars attaches polars-specific schema metadata; it must be stripped."""
        result = CGFull()._table_to_arrow(NODES_PL, memoize=False)
        self.assertIsInstance(result, pa.Table)
        self.assertFalse(result.schema.metadata)


# ------------------------------------------------------------------
# Compute path
# ------------------------------------------------------------------

@unittest.skipUnless(HAS_POLARS, "polars not installed")
class TestPolarsCompute(NoAuthTestCase):

    def test_materialize_nodes_polars_edges(self):
        g = CGFull().edges(EDGES_PL, "src", "dst").materialize_nodes()
        self.assertIsInstance(g._nodes, pd.DataFrame)
        self.assertIn("id", g._nodes.columns)
        self.assertEqual(sorted(g._nodes["id"].tolist()), ["a", "b", "c"])

    def test_materialize_nodes_polars_lazy_edges(self):
        g = CGFull().edges(EDGES_LAZY, "src", "dst").materialize_nodes()
        self.assertIsInstance(g._nodes, pd.DataFrame)
        self.assertEqual(sorted(g._nodes["id"].tolist()), ["a", "b", "c"])

    def test_materialize_nodes_polars_edges_and_nodes(self):
        g = (CGFull()
             .edges(EDGES_PL, "src", "dst")
             .nodes(NODES_PL, "id")
             .materialize_nodes())
        self.assertIsInstance(g._nodes, pd.DataFrame)
        self.assertIn("v", g._nodes.columns)

    def test_materialize_nodes_polars_edges_pandas_nodes(self):
        """Mixed: Polars edges + pandas nodes."""
        g = (CGFull()
             .edges(EDGES_PL, "src", "dst")
             .nodes(NODES_PD, "id")
             .materialize_nodes())
        self.assertIsInstance(g._nodes, pd.DataFrame)
        self.assertIn("v", g._nodes.columns)

    def test_get_degrees_polars(self):
        g = CGFull().edges(EDGES_PL, "src", "dst").get_degrees()
        self.assertIsInstance(g._nodes, pl.DataFrame)
        self.assertIsInstance(g._edges, pl.DataFrame)
        self.assertIn("degree", g._nodes.columns)
        self.assertIn("degree_in", g._nodes.columns)
        self.assertIn("degree_out", g._nodes.columns)
        self.assertTrue(
            (g._nodes["degree"] == g._nodes["degree_in"] + g._nodes["degree_out"]).all()
        )

    def test_get_indegrees_polars(self):
        g = CGFull().edges(EDGES_PL, "src", "dst").get_indegrees()
        self.assertIsInstance(g._nodes, pl.DataFrame)
        self.assertIsInstance(g._edges, pl.DataFrame)
        self.assertIn("degree_in", g._nodes.columns)

    def test_get_outdegrees_polars(self):
        g = CGFull().edges(EDGES_PL, "src", "dst").get_outdegrees()
        self.assertIsInstance(g._nodes, pl.DataFrame)
        self.assertIsInstance(g._edges, pl.DataFrame)
        self.assertIn("degree_out", g._nodes.columns)


# ------------------------------------------------------------------
# hop / chain entry points
# ------------------------------------------------------------------

@unittest.skipUnless(HAS_POLARS, "polars not installed")
class TestPolarsHopChain(NoAuthTestCase):

    def test_hop_polars_edges(self):
        g = CGFull().edges(EDGES_PL, "src", "dst").materialize_nodes()
        result = g.hop(hops=1)
        self.assertIsInstance(result._edges, pd.DataFrame)
        self.assertIsInstance(result._nodes, pd.DataFrame)

    def test_hop_polars_lazy_edges(self):
        g = CGFull().edges(EDGES_LAZY, "src", "dst").materialize_nodes()
        result = g.hop(hops=1)
        self.assertIsInstance(result._edges, pd.DataFrame)

    def test_chain_polars_edges(self):
        from graphistry.compute.ast import n, e_forward
        g = CGFull().edges(EDGES_PL, "src", "dst").materialize_nodes()
        result = g.chain([n(), e_forward(hops=1)])
        self.assertIsInstance(result._edges, pd.DataFrame)
        self.assertIsInstance(result._nodes, pd.DataFrame)

    def test_chain_polars_lazy_edges(self):
        from graphistry.compute.ast import n, e_forward
        g = CGFull().edges(EDGES_LAZY, "src", "dst").materialize_nodes()
        result = g.chain([n(), e_forward(hops=1)])
        self.assertIsInstance(result._edges, pd.DataFrame)

    def test_gfql_polars_edges(self):
        from graphistry.compute.ast import n, e_forward
        g = CGFull().edges(EDGES_PL, "src", "dst").materialize_nodes()
        result = g.gfql([n(), e_forward(hops=1)])
        self.assertIsInstance(result._edges, pd.DataFrame)
        self.assertIsInstance(result._nodes, pd.DataFrame)

    def test_to_pandas_polars_edges(self):
        g = CGFull().edges(EDGES_PL, "src", "dst").nodes(NODES_PL, "id")
        result = g.to_pandas()
        self.assertIsInstance(result._edges, pd.DataFrame)
        self.assertIsInstance(result._nodes, pd.DataFrame)
        self.assertEqual(list(result._edges.columns), ["src", "dst"])

    def test_to_pandas_lazy_edges(self):
        g = CGFull().edges(EDGES_LAZY, "src", "dst").nodes(NODES_LAZY, "id")
        result = g.to_pandas()
        self.assertIsInstance(result._edges, pd.DataFrame)
        self.assertIsInstance(result._nodes, pd.DataFrame)


# ------------------------------------------------------------------
# Native Polars degree methods
# ------------------------------------------------------------------

def _degree_sig(df, cols):
    if isinstance(df, pl.LazyFrame):
        df = df.collect()
    rows = []
    for row in df.select(cols).iter_rows():
        rows.append(tuple(
            None if value is None or (isinstance(value, float) and math.isnan(value)) else value
            for value in row
        ))
    return sorted(rows, key=lambda row: tuple(str(value) for value in row))


@unittest.skipUnless(HAS_POLARS, "polars not installed")
class TestPolarsNativeDegrees(NoAuthTestCase):

    def _graph(self, edges, nodes=None):
        g = CGFull().edges(edges, "src", "dst")
        return g if nodes is None else g.nodes(nodes, "id")

    def test_get_degrees_stays_native_without_pandas_bridge(self):
        g = self._graph(EDGES_PL)
        # Patch the module attribute directly: `graphistry.compute.ComputeMixin`
        # resolves to the re-exported class on Python 3.9/3.10's string patcher.
        compute_mixin_module = sys.modules["graphistry.compute.ComputeMixin"]
        with mock.patch.object(
            compute_mixin_module,
            "df_to_engine",
            side_effect=AssertionError("pandas bridge used"),
        ):
            out = g.get_degrees()
        self.assertIsInstance(out._nodes, pl.DataFrame)
        self.assertIsInstance(out._edges, pl.DataFrame)

    def test_degrees_match_pandas_oracle(self):
        nodes = pl.DataFrame({"id": [0, 1, 2, 3, 4], "kind": list("abcde")})
        edges = pl.DataFrame({
            "src": [0, 1, 1, 2, 2, None],
            "dst": [1, 1, 2, 0, 0, 1],
        })
        oracle_g = self._graph(edges.to_pandas(), nodes.to_pandas())
        native_g = self._graph(edges, nodes)
        lazy_g = self._graph(edges.lazy(), nodes.lazy())
        for fn, cols in [
            ("get_degrees", ["id", "degree_in", "degree_out", "degree", "kind"]),
            ("get_indegrees", ["id", "degree_in", "kind"]),
            ("get_outdegrees", ["id", "degree_out", "kind"]),
        ]:
            oracle = getattr(oracle_g, fn)()._nodes
            eager = getattr(native_g, fn)()._nodes
            lazy = getattr(lazy_g, fn)()._nodes
            self.assertIsInstance(eager, pl.DataFrame)
            self.assertIsInstance(lazy, pl.LazyFrame)
            expected = _degree_sig(pl.from_pandas(oracle).select(cols), cols)
            self.assertEqual(_degree_sig(eager, cols), expected)
            self.assertEqual(_degree_sig(lazy, cols), expected)

    def test_degree_calls_keep_lazy_frames_lazy(self):
        g = self._graph(EDGES_LAZY, NODES_LAZY)
        for fn in ("get_degrees", "get_indegrees", "get_outdegrees"):
            out = getattr(g, fn)()
            self.assertIsInstance(out._nodes, pl.LazyFrame)
            self.assertIsInstance(out._edges, pl.LazyFrame)
            eager = getattr(self._graph(EDGES_PL, NODES_PL), fn)()
            self.assertEqual(
                _degree_sig(out._nodes, out._nodes.collect_schema().names()),
                _degree_sig(eager._nodes, eager._nodes.columns),
            )

    def test_mixed_eager_lazy_degrees_still_join(self):
        nodes = pl.DataFrame({"id": [0, 1, 2]})
        edges = pl.DataFrame({"src": [0, 1], "dst": [1, 2]})
        cases = [
            self._graph(edges.lazy(), nodes),
            self._graph(edges, nodes.lazy()),
        ]
        for g in cases:
            out = g.get_degrees()
            self.assertIsInstance(out._nodes, pl.LazyFrame)
            self.assertIsInstance(out._edges, pl.LazyFrame)
            self.assertEqual(
                _degree_sig(out._nodes.collect(), ["id", "degree_in", "degree_out", "degree"]),
                [(0, 0, 1, 1), (1, 1, 1, 2), (2, 1, 0, 1)],
            )

    def test_gfql_degree_calls_keep_lazy_frames_lazy(self):
        from graphistry.compute.ast import call
        g = self._graph(EDGES_LAZY)
        out = g.gfql([call("get_degrees")], engine="polars")
        self.assertIsInstance(out._nodes, pl.LazyFrame)
        self.assertIsInstance(out._edges, pl.LazyFrame)
        oracle = self._graph(EDGES_PL).get_degrees()._nodes
        self.assertEqual(
            _degree_sig(out._nodes, ["id", "degree_in", "degree_out", "degree"]),
            _degree_sig(oracle, ["id", "degree_in", "degree_out", "degree"]),
        )

    def test_degree_custom_columns_overwrite_prior_values(self):
        nodes = pl.DataFrame({
            "id": ["a", "b", "c"],
            "total": [99, 99, 99],
            "in_deg": [98, 98, 98],
            "out_deg": [97, 97, 97],
        })
        edges = pl.DataFrame({"src": ["a", "a"], "dst": ["b", "b"]})
        out = self._graph(edges, nodes).get_degrees(
            col="total", degree_in="in_deg", degree_out="out_deg"
        )
        self.assertEqual(
            _degree_sig(out._nodes, ["id", "in_deg", "out_deg", "total"]),
            [("a", 0, 2, 2), ("b", 2, 0, 2), ("c", 0, 0, 0)],
        )
        self.assertEqual(list(out._nodes.columns), ["id", "in_deg", "out_deg", "total"])

    def test_degree_output_column_names_must_be_distinct(self):
        from graphistry.compute.ast import call

        nodes = pl.DataFrame({"id": ["a", "b"], "degree_in": [10, 20]})
        edges = pl.DataFrame({"src": ["a"], "dst": ["b"]})
        g = self._graph(edges, nodes)
        for kwargs in (
            {"col": "degree_in"},
            {"col": "degree_out"},
            {"degree_in": "degree_out"},
        ):
            with self.assertRaisesRegex(ValueError, "distinct"):
                g.get_degrees(**kwargs)
        with self.assertRaisesRegex(ValueError, "distinct"):
            g.gfql([call("get_degrees", {"col": "degree_in"})], engine="polars")
        pd_g = self._graph(edges.to_pandas(), nodes.to_pandas())
        with self.assertRaisesRegex(ValueError, "distinct"):
            pd_g.get_degrees(col="degree_in")
        self.assertEqual(list(g._nodes.columns), ["id", "degree_in"])

    def test_mixed_numeric_dtypes_do_not_truncate_onto_node_ids(self):
        cases = [
            (
                pl.DataFrame({"id": pl.Series([0, 1, 2], dtype=pl.Int64)}),
                pl.DataFrame({
                    "src": pl.Series([0.5, 1.9, 2.0], dtype=pl.Float64),
                    "dst": pl.Series([1.0, 2.2, 0.0], dtype=pl.Float64),
                }),
            ),
            (
                pl.DataFrame({"id": pl.Series([0, 1, 2], dtype=pl.Int64)}),
                pl.DataFrame({
                    "src": pl.Series([0, 1, 2], dtype=pl.UInt64),
                    "dst": pl.Series([1, 2, 0], dtype=pl.UInt64),
                }),
            ),
            (
                pl.DataFrame({"id": pl.Series([0, 1, 2], dtype=pl.Int32)}),
                pl.DataFrame({
                    "src": pl.Series([0, 2**40, 1], dtype=pl.Int64),
                    "dst": pl.Series([1, 2, 0], dtype=pl.Int64),
                }),
            ),
        ]
        for nodes, edges in cases:
            oracle = self._graph(edges.to_pandas(), nodes.to_pandas()).get_degrees()._nodes
            out = self._graph(edges, nodes).get_degrees()._nodes
            cols = ["id", "degree_in", "degree_out", "degree"]
            expected = _degree_sig(pl.from_pandas(oracle), cols)
            self.assertEqual(_degree_sig(out, cols), expected)

    def test_empty_edges_match_pandas_oracle(self):
        empty = pl.DataFrame({
            "src": pl.Series([], dtype=pl.Int64),
            "dst": pl.Series([], dtype=pl.Int64),
        })
        nodes = pl.DataFrame({"id": pl.Series([0, 1], dtype=pl.Int64)})
        oracle = self._graph(empty.to_pandas(), nodes.to_pandas()).get_degrees()._nodes
        out = self._graph(empty, nodes).get_degrees()._nodes
        cols = ["id", "degree_in", "degree_out", "degree"]
        self.assertEqual(
            _degree_sig(out, cols),
            _degree_sig(pl.from_pandas(oracle), cols),
        )


# ------------------------------------------------------------------
# Hypergraph path
# ------------------------------------------------------------------

@unittest.skipUnless(HAS_POLARS, "polars not installed")
class TestPolarsHypergraph(NoAuthTestCase):

    def test_hypergraph_polars_dataframe(self):
        import graphistry
        h = graphistry.hypergraph(EVENTS_PL, verbose=False)
        self.assertIn("graph", h)
        g = h["graph"]
        self.assertIsInstance(g._nodes, pd.DataFrame)
        self.assertIsInstance(g._edges, pd.DataFrame)
        self.assertGreater(len(g._nodes), 0)
        self.assertGreater(len(g._edges), 0)

    def test_hypergraph_polars_lazy(self):
        import graphistry
        h = graphistry.hypergraph(EVENTS_LAZY, verbose=False)
        g = h["graph"]
        self.assertIsInstance(g._nodes, pd.DataFrame)
        self.assertGreater(len(g._nodes), 0)

    def test_hypergraph_polars_matches_pandas(self):
        import graphistry
        events_pd = EVENTS_PL.to_pandas()
        h_pd = graphistry.hypergraph(events_pd, verbose=False)
        h_pl = graphistry.hypergraph(EVENTS_PL, verbose=False)
        self.assertEqual(len(h_pd["graph"]._nodes), len(h_pl["graph"]._nodes))
        self.assertEqual(len(h_pd["graph"]._edges), len(h_pl["graph"]._edges))

    def test_hypergraph_polars_with_entity_types(self):
        import graphistry
        h = graphistry.hypergraph(EVENTS_PL, entity_types=["user"], verbose=False)
        g = h["graph"]
        self.assertIsInstance(g._nodes, pd.DataFrame)
        self.assertGreater(len(g._nodes), 0)


if __name__ == "__main__":
    unittest.main()
