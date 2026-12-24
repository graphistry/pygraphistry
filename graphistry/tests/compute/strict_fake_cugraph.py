"""Strict fake cuDF and cuGraph modules for this branch's device_order tests (OFFLINE).

Modelled real-stack behaviours exercised by ``graphistry/tests/compute/test_device_order.py``:

1. exact Graph type: algorithms reject any non-Graph object with TypeError (no subclass or wrapper);
2. undirected-only connected_components: a directed Graph raises ValueError("input graph must be undirected");
3. unordered vertex output: pagerank, bfs and connected_components return a shuffled vertex order;
4. isolates omitted from connected_components: only vertices touching an edge are returned;
5. cuDF Series/DataFrame.to_numpy() refuses copy=False and columns with nulls;
6. bfs has rows for edge endpoints only, distance and predecessor in the vertex dtype, the dtype's maximum as the
   distance of an unreachable vertex (our real-stack receipts) and -1 as its predecessor (cuGraph's documentation);
7. a merge does not promise the left frame's row order: rows come back rotated (cuDF gives no order guarantee);
8. results use int32 ids when the edge columns are int32;
9. Series assignment into a fake frame aligns on the index (pandas semantics, as cuDF does), so an
   attachment built for a different (or default) index lands on the wrong rows or as nulls.

Only ``test_device_order.py`` uses this module on this branch.
"""
from __future__ import annotations

import sys
import types
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

BEHAVIOURS = (
    "exact_graph_type",
    "undirected_only_wcc",
    "unordered_vertex_output",
    "isolates_omitted_from_wcc",
    "cudf_to_numpy_copy_false_refused",
    "cudf_to_numpy_nulls_refused",
    "bfs_marks_unreachable_with_the_dtype_maximum",
    "merge_row_order_not_promised",
    "vertex_dtype_follows_the_edges",
    "series_assignment_aligns_on_index",
)


class FakeCudfSeries(pd.Series):
    __module__ = "cudf"

    def __init__(self, data: Any = None, index: Any = None, dtype: Any = None, name: Any = None,
                 copy: Any = None, fastpath: bool = False) -> None:
        if isinstance(data, FakeDeviceArray):
            data = data._values
        if copy is None:
            super().__init__(data, index=index, dtype=dtype, name=name)
        else:
            super().__init__(data, index=index, dtype=dtype, name=name, copy=copy)

    @property
    def _constructor(self) -> type:  # cuDF operations on a series stay cuDF
        return FakeCudfSeries

    @property
    def _constructor_expanddim(self) -> type:
        return FakeCudfFrame

    def value_counts(self, *args: Any, **kwargs: Any) -> Any:  # pandas builds a plain Series here
        return FakeCudfSeries(super().value_counts(*args, **kwargs))

    @property
    def values(self) -> Any:
        return FakeDeviceArray(pd.Series.to_numpy(self))

    def to_pandas(self) -> pd.Series:
        return pd.Series(self.array, index=self.index, name=self.name)

    def to_numpy(self, *args: Any, **kwargs: Any) -> Any:
        if bool(self.isna().any()):
            raise ValueError("Column must have no nulls.")
        if kwargs.get("copy") is False:
            raise ValueError("cudf does not support copy=False in Series.to_numpy")
        return super().to_numpy(*args, **kwargs)


class FakeCudfFrame(pd.DataFrame):
    __module__ = "cudf"

    @property
    def _constructor(self) -> type:
        return FakeCudfFrame

    @property
    def _constructor_sliced(self) -> type:
        return FakeCudfSeries

    def to_pandas(self) -> pd.DataFrame:
        return pd.DataFrame(self)

    def merge(self, *args: Any, **kwargs: Any) -> Any:
        out = super().merge(*args, **kwargs)
        if len(out) < 2:
            return out
        return out.iloc[np.roll(np.arange(len(out)), len(out) // 2)].reset_index(drop=True)

    def to_numpy(self, *args: Any, **kwargs: Any) -> Any:
        if bool(self.to_pandas().isna().to_numpy().any()):
            raise ValueError("Column must have no nulls.")
        if kwargs.get("copy") is False:
            raise ValueError("cudf does not support copy=False in DataFrame.to_numpy")
        return super().to_numpy(*args, **kwargs)


def _unwrap(value: Any) -> Any:
    if isinstance(value, FakeDeviceArray):
        return value._values
    if isinstance(value, (list, tuple)):
        return type(value)(_unwrap(item) for item in value)
    if isinstance(value, slice):
        return value
    return value


class FakeDeviceArray:
    """Device-array stand-in for the cuDF ``Series.values`` property; no implicit NumPy conversion."""

    __array_ufunc__ = None

    def __init__(self, values: Any) -> None:
        self._values = np.asarray(_unwrap(values))

    def __array__(self, dtype: Any = None, copy: Any = None) -> Any:
        raise TypeError(
            "Implicit conversion to a NumPy array is not allowed. Please use `.get()` to construct a NumPy array explicitly."
        )

    def get(self) -> Any:
        return self._values.copy()

    def __len__(self) -> int:
        return int(len(self._values))

    def __getitem__(self, item: Any) -> Any:
        return self._values[_unwrap(item)]

    def __setitem__(self, key: Any, value: Any) -> None:
        self._values[_unwrap(key)] = _unwrap(value)

    def __eq__(self, other: Any) -> Any:
        return self._values == _unwrap(other)

    def __ne__(self, other: Any) -> Any:
        return self._values != _unwrap(other)

    def __lt__(self, other: Any) -> Any:
        return self._values < _unwrap(other)

    def __le__(self, other: Any) -> Any:
        return self._values <= _unwrap(other)

    def __gt__(self, other: Any) -> Any:
        return self._values > _unwrap(other)

    def __ge__(self, other: Any) -> Any:
        return self._values >= _unwrap(other)

    @property
    def dtype(self) -> Any:
        return self._values.dtype

    @property
    def shape(self) -> Any:
        return self._values.shape

    @property
    def size(self) -> int:
        return int(self._values.size)

    def min(self) -> Any:
        return self._values.min()

    def max(self) -> Any:
        return self._values.max()

    def any(self) -> bool:
        return bool(self._values.any())

    def all(self) -> bool:
        return bool(self._values.all())

    def sum(self) -> Any:
        return self._values.sum()

    def astype(self, dtype: Any) -> "FakeDeviceArray":
        return FakeDeviceArray(self._values.astype(dtype))

    def copy(self) -> "FakeDeviceArray":
        return FakeDeviceArray(self._values.copy())


def make_cudf() -> types.ModuleType:
    module = types.ModuleType("cudf")
    module.Series = FakeCudfSeries  # type: ignore[attr-defined]
    module.DataFrame = FakeCudfFrame  # type: ignore[attr-defined]
    module.from_pandas = lambda frame, **kwargs: FakeCudfFrame(frame)  # type: ignore[attr-defined]
    module.concat = lambda objs, **kwargs: FakeCudfFrame(pd.concat(objs, **kwargs))  # type: ignore[attr-defined]
    module.__version__ = "25.02.02"
    api = types.ModuleType("cudf.api")
    api_types = types.ModuleType("cudf.api.types")
    api_types.is_numeric_dtype = lambda series: bool(pd.api.types.is_numeric_dtype(series.dtype))  # type: ignore[attr-defined]
    module.api = api  # type: ignore[attr-defined]
    api.types = api_types  # type: ignore[attr-defined]
    return module


def make_cugraph(cudf_mod: types.ModuleType, *, shuffle_seed: int = 20261223) -> types.ModuleType:
    module = types.ModuleType("cugraph")
    module.__version__ = "25.02.00"  # type: ignore[attr-defined]

    class Graph:
        def __init__(self, directed: bool = True) -> None:
            self.directed = bool(directed)
            self.src = np.zeros(0, dtype=np.int64)
            self.dst = np.zeros(0, dtype=np.int64)
            self.vertices: Optional[np.ndarray] = None
            self.edge_dtype: Optional[str] = None
            self.edge_loader: Optional[str] = None

        def from_cudf_edgelist(self, frame: Any, source: str = "source", destination: str = "target",
                               edge_attr: Any = None, **kwargs: Any) -> None:
            self.edge_loader = "from_cudf_edgelist"
            self.edge_dtype = str(frame[source].dtype)
            self.src = np.asarray(frame[source].to_numpy(), dtype=np.int64)
            self.dst = np.asarray(frame[destination].to_numpy(), dtype=np.int64)

        def from_pandas_edgelist(self, frame: Any, source: str = "source", destination: str = "target",
                                 edge_attr: Any = None, **kwargs: Any) -> None:
            self.edge_loader = "from_pandas_edgelist"
            self.edge_dtype = str(frame[source].dtype)
            self.src = np.asarray(frame[source].to_numpy(), dtype=np.int64)
            self.dst = np.asarray(frame[destination].to_numpy(), dtype=np.int64)

        def from_dask_cudf_edgelist(self, frame: Any, **kwargs: Any) -> None:
            raise ValueError("dask graphs are not modelled by the strict fake")

        def add_nodes_from(self, values: Any) -> None:
            self.vertices = np.asarray(list(values), dtype=np.int64)

        def is_multi_gpu(self) -> bool:
            return False

        def is_directed(self) -> bool:
            return bool(self.directed)

    def _require_graph(graph: Any) -> None:
        if type(graph) is not Graph:
            raise TypeError(f"obj of type {type(graph)} is not supported")

    def _endpoint_vertices(graph: Graph) -> np.ndarray:
        if len(graph.src) == 0:
            return np.zeros(0, dtype=np.int64)
        return np.unique(np.concatenate([graph.src, graph.dst]))

    def _ids(graph: Graph) -> Any:
        return np.int32 if graph.edge_dtype == "int32" else np.int64

    def _shuffle(values: np.ndarray) -> np.ndarray:
        if len(values) <= 1:
            return values
        return np.roll(values, max(1, int(len(values)) // 2))

    def connected_components(graph: Graph, **kwargs: Any) -> Any:
        _require_graph(graph)
        if graph.directed:
            raise ValueError("input graph must be undirected")
        vertices = _endpoint_vertices(graph)  # isolates are omitted, as real cuGraph does
        if len(vertices) == 0:
            return cudf_mod.DataFrame({"vertex": np.zeros(0, np.int64), "labels": np.zeros(0, np.int64)})
        n = int(vertices.max()) + 1
        parent = np.arange(n, dtype=np.int64)

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = int(parent[x])
            return x

        for s, d in zip(graph.src.tolist(), graph.dst.tolist()):
            rs, rd = find(int(s)), find(int(d))
            if rs != rd:
                parent[rd] = rs
        labels = np.asarray([find(int(v)) for v in vertices], dtype=np.int64)
        ordered = _shuffle(vertices)
        index = np.searchsorted(vertices, ordered)
        return cudf_mod.DataFrame({"vertex": ordered.astype(_ids(graph)), "labels": labels[index].astype(_ids(graph))})

    def bfs(graph: Graph, start: int = 0, **kwargs: Any) -> Any:
        _require_graph(graph)
        vertices = _endpoint_vertices(graph)  # a vertex known only from the node table has no row
        adjacency: Dict[int, List[int]] = {}
        for s, d in zip(graph.src.tolist(), graph.dst.tolist()):
            adjacency.setdefault(int(s), []).append(int(d))
        dist = {int(start): 0}
        pred: Dict[int, int] = {}
        frontier = [int(start)]
        while frontier:
            step: List[int] = []
            for node in frontier:
                for other in adjacency.get(node, []):
                    if other not in dist:
                        dist[other], pred[other] = dist[node] + 1, node
                        step.append(other)
            frontier = step
        ids = _ids(graph)
        ordered = _shuffle(vertices)
        far = np.iinfo(ids).max
        return cudf_mod.DataFrame({
            "vertex": ordered.astype(ids),
            "distance": np.asarray([dist.get(int(v), far) for v in ordered], dtype=ids),
            "predecessor": np.asarray([pred.get(int(v), -1) for v in ordered], dtype=ids),
        })

    def pagerank(graph: Graph, alpha: float = 0.85, tol: float = 1e-12, max_iter: int = 100, **kwargs: Any) -> Any:
        _require_graph(graph)
        vertices = graph.vertices if graph.vertices is not None else _endpoint_vertices(graph)
        n = int(len(vertices))
        if n == 0:
            return cudf_mod.DataFrame({"vertex": np.zeros(0, np.int64), "pagerank": np.zeros(0, np.float64)})
        adjacency: Dict[int, List[int]] = {}
        outdeg = np.zeros(n, dtype=np.float64)
        for s, d in zip(graph.src.tolist(), graph.dst.tolist()):
            adjacency.setdefault(int(s), []).append(int(d))
            outdeg[int(s)] += 1
        x = np.full(n, 1.0 / n, dtype=np.float64)
        for _ in range(int(max_iter)):
            pushed = np.zeros(n, dtype=np.float64)
            for s, targets in adjacency.items():
                share = x[s] / outdeg[s]
                for d in targets:
                    pushed[d] += share
            dangling = float(x[outdeg == 0].sum())
            y = alpha * (pushed + dangling / n) + (1.0 - alpha) / n
            if np.abs(y - x).sum() < tol:
                x = y
                break
            x = y
        order = _shuffle(np.arange(n, dtype=np.int64))
        return cudf_mod.DataFrame({"vertex": np.asarray(vertices)[order].astype(_ids(graph)), "pagerank": x[order]})

    module.Graph = Graph  # type: ignore[attr-defined]
    module.MultiGraph = Graph  # type: ignore[attr-defined]
    module.BiPartiteGraph = Graph  # type: ignore[attr-defined]
    module.connected_components = connected_components  # type: ignore[attr-defined]
    module.bfs = bfs  # type: ignore[attr-defined]
    module.pagerank = pagerank  # type: ignore[attr-defined]
    return module


def make_modules() -> Dict[str, types.ModuleType]:
    cudf_mod = make_cudf()
    return {"cudf": cudf_mod, "cugraph": make_cugraph(cudf_mod)}


class _Absent:
    """Marker for a name that was not in the target before install (distinct from a None value)."""


_ABSENT = _Absent()


def install(modules: Optional[Dict[str, types.ModuleType]] = None, target: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Install the strict fakes into sys.modules (or `target`); returns the previous entries for restoring.

    A name present with value None (the lane-off cuDF import-refusal sentinel) is recorded as None and
    restored as None; a name that was absent is recorded as _ABSENT and removed on restore.
    """
    modules = modules or make_modules()
    target = sys.modules if target is None else target
    previous: Dict[str, Any] = {}
    for name, module in modules.items():
        previous[name] = target[name] if name in target else _ABSENT
        target[name] = module
    if "cudf" in modules:
        for sub in ("cudf.api", "cudf.api.types"):
            previous[sub] = target[sub] if sub in target else _ABSENT
        target["cudf.api"] = modules["cudf"].api  # type: ignore[attr-defined]
        target["cudf.api.types"] = modules["cudf"].api.types  # type: ignore[attr-defined]
    return previous


def restore(previous: Dict[str, Any], target: Optional[Dict[str, Any]] = None) -> None:
    target = sys.modules if target is None else target
    for name, module in previous.items():
        if module is _ABSENT:
            target.pop(name, None)
        else:
            target[name] = module
