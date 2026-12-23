"""Shared strict fake cuDF/cuGraph/CuPy/RMM modules for Lane 5 packets (P1234; OFFLINE).

Enforces the real-stack behaviours that broke probes on Spark:

1. exact Graph type: algorithms reject any non-Graph object with TypeError (no subclass/wrapper);
2. undirected-only connected_components: a directed Graph raises ValueError("input graph must be undirected");
3. unordered vertex output: pagerank, bfs and connected_components return a shuffled vertex order;
4. isolates omitted from connected_components: only vertices touching an edge are returned;
5. no implicit NumPy conversion of device arrays: the fake CuPy array's __array__ raises TypeError;
6. cuDF Series.to_numpy(copy=False) raises ValueError (copy=False is refused by cuDF);
7. rmm.mr StatisticsResourceAdaptor shape: the adaptor exposes only allocate, allocation_counts,
   deallocate, get_upstream, pop_counters, push_counters, upstream_mr; allocation_counts is a property
   returning a Statistics with current_bytes, current_count, peak_bytes, peak_count, total_bytes,
   total_count; LimitingResourceAdaptor has get_allocated_bytes/get_allocation_limit/get_upstream; the
   plain CudaMemoryResource has neither get_allocated_bytes nor get_allocation_limit.
8. bfs_nulls_unreachable: BFS returns nullable Int64 distance/predecessor columns with pd.NA for
   unreachable vertices (and for the start vertex's predecessor), like real cuGraph;
9. cudf_to_numpy_nulls_refused: cuDF Series/DataFrame.to_numpy() on a column that has nulls raises
   ValueError("Column must have no nulls."); to_pandas() is the null-safe host readout.

A packet README states which of these its tests exercise.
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
    "no_implicit_numpy_conversion",
    "cudf_to_numpy_copy_false_refused",
    "cudf_to_numpy_nulls_refused",
    "rmm_statistics_shape",
    "bfs_nulls_unreachable",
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
    def values(self) -> Any:
        return FakeDeviceArray(pd.Series.to_numpy(self))

    def to_pandas(self) -> pd.Series:
        return pd.Series(self.array, index=self.index, name=self.name)

    def to_numpy(self, *args: Any, **kwargs: Any) -> Any:
        if bool(self.isna().any()):
            raise ValueError("Column must have no nulls.")
        if kwargs.get("copy") is False:
            raise ValueError(
                "cudf does not support copy=False in Series.to_numpy (this is a TypeError/ValueError boundary)"
            )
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
    """CuPy-like array: implicit NumPy conversion is refused; .get() copies to host.

    ``__array_ufunc__ = None`` makes NumPy defer binary operators to this class (so comparisons against
    NumPy arrays work without an implicit conversion), and indexing accepts device arrays as indices.
    """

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


def make_cupy() -> types.ModuleType:
    module = types.ModuleType("cupy")
    module.ndarray = FakeDeviceArray  # type: ignore[attr-defined]
    module.int64 = np.int64  # type: ignore[attr-defined]
    module.__version__ = "13.4.0"
    module.asarray = lambda values, dtype=None: FakeDeviceArray(np.asarray(values, dtype=dtype))  # type: ignore[attr-defined]
    module.asnumpy = lambda arr: arr.get() if isinstance(arr, FakeDeviceArray) else np.asarray(arr)  # type: ignore[attr-defined]
    module.unique = lambda values: FakeDeviceArray(np.unique(values.get() if isinstance(values, FakeDeviceArray) else values))  # type: ignore[attr-defined]
    module.zeros = lambda n, dtype=None: FakeDeviceArray(np.zeros(int(n), dtype=dtype))  # type: ignore[attr-defined]
    module.arange = lambda *args, **kwargs: FakeDeviceArray(np.arange(*args, **kwargs))  # type: ignore[attr-defined]

    class _Runtime:
        @staticmethod
        def deviceSynchronize() -> None:
            return None

        @staticmethod
        def getDeviceCount() -> int:
            return 1

        @staticmethod
        def memGetInfo() -> Tuple[int, int]:
            return (8 * 1024 ** 3, 8 * 1024 ** 3)

    class _Cuda:
        runtime = _Runtime()
        @staticmethod
        def Device() -> Any:
            return types.SimpleNamespace(synchronize=lambda: None)

    module.cuda = _Cuda()  # type: ignore[attr-defined]
    return module


class Statistics:
    def __init__(self, current_bytes: int = 1024, current_count: int = 1, peak_bytes: int = 1024,
                 peak_count: int = 1, total_bytes: int = 1024, total_count: int = 1) -> None:
        self.current_bytes = current_bytes
        self.current_count = current_count
        self.peak_bytes = peak_bytes
        self.peak_count = peak_count
        self.total_bytes = total_bytes
        self.total_count = total_count


class CudaMemoryResource:
    def allocate(self, *args: Any, **kwargs: Any) -> int:
        return 0

    def deallocate(self, *args: Any, **kwargs: Any) -> None:
        return None


class LimitingResourceAdaptor:
    def __init__(self, upstream: Any, limit: int) -> None:
        self.upstream_mr = upstream
        self._limit = int(limit)

    def allocate(self, *args: Any, **kwargs: Any) -> int:
        return 0

    def deallocate(self, *args: Any, **kwargs: Any) -> None:
        return None

    def get_allocated_bytes(self) -> int:
        return 0

    def get_allocation_limit(self) -> int:
        return self._limit

    def get_upstream(self) -> Any:
        return self.upstream_mr


class StatisticsResourceAdaptor:
    def __init__(self, upstream: Any) -> None:
        self.upstream_mr = upstream
        self._counts = Statistics()

    @property
    def allocation_counts(self) -> Statistics:
        return self._counts

    def allocate(self, *args: Any, **kwargs: Any) -> int:
        return 0

    def deallocate(self, *args: Any, **kwargs: Any) -> None:
        return None

    def get_upstream(self) -> Any:
        return self.upstream_mr

    def pop_counters(self) -> Dict[str, Any]:
        return {}

    def push_counters(self, counters: Dict[str, Any]) -> None:
        return None


def make_rmm() -> types.ModuleType:
    module = types.ModuleType("rmm")
    module.__version__ = "25.02.00"  # type: ignore[attr-defined]
    mr = types.ModuleType("rmm.mr")
    mr.CudaMemoryResource = CudaMemoryResource  # type: ignore[attr-defined]
    mr.LimitingResourceAdaptor = LimitingResourceAdaptor  # type: ignore[attr-defined]
    mr.StatisticsResourceAdaptor = StatisticsResourceAdaptor  # type: ignore[attr-defined]
    state = {"resource": CudaMemoryResource()}
    mr.get_current_device_resource = lambda: state["resource"]  # type: ignore[attr-defined]

    def set_current_device_resource(resource: Any) -> None:
        state["resource"] = resource

    mr.set_current_device_resource = set_current_device_resource  # type: ignore[attr-defined]
    module.mr = mr  # type: ignore[attr-defined]
    return module


def _connectivity_arrays(src: np.ndarray, dst: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    return np.asarray(src, dtype=np.int64), np.asarray(dst, dtype=np.int64)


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
        return cudf_mod.DataFrame({"vertex": ordered, "labels": labels[index]})

    def bfs(graph: Graph, start: int = 0, **kwargs: Any) -> Any:
        _require_graph(graph)
        vertices = graph.vertices if graph.vertices is not None else _endpoint_vertices(graph)
        n = int(len(vertices))
        adjacency: Dict[int, List[int]] = {}
        for s, d in zip(graph.src.tolist(), graph.dst.tolist()):
            adjacency.setdefault(int(s), []).append(int(d))
        sentinel = np.iinfo(np.int64).max
        dist = np.full(n, sentinel, dtype=np.int64)
        pred = np.full(n, -1, dtype=np.int64)
        from collections import deque
        dist[int(start)] = 0
        queue = deque([int(start)])
        while queue:
            node = queue.popleft()
            for other in adjacency.get(node, []):
                if dist[other] == sentinel:
                    dist[other] = dist[node] + 1
                    pred[other] = node
                    queue.append(other)
        order = _shuffle(np.arange(n, dtype=np.int64))
        dist_out = pd.array(dist[order], dtype="Int64")
        pred_out = pd.array(pred[order], dtype="Int64")
        unreachable = dist[order] == sentinel
        dist_out[unreachable] = pd.NA
        pred_out[(pred[order] < 0) | unreachable] = pd.NA
        return cudf_mod.DataFrame({
            "vertex": np.asarray(vertices)[order], "distance": dist_out, "predecessor": pred_out,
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
        return cudf_mod.DataFrame({"vertex": np.asarray(vertices)[order], "pagerank": x[order]})

    module.Graph = Graph  # type: ignore[attr-defined]
    module.MultiGraph = Graph  # type: ignore[attr-defined]
    module.BiPartiteGraph = Graph  # type: ignore[attr-defined]
    module.connected_components = connected_components  # type: ignore[attr-defined]
    module.bfs = bfs  # type: ignore[attr-defined]
    module.pagerank = pagerank  # type: ignore[attr-defined]
    return module


def make_modules() -> Dict[str, types.ModuleType]:
    cudf_mod = make_cudf()
    return {
        "cudf": cudf_mod,
        "cupy": make_cupy(),
        "rmm": make_rmm(),
        "cugraph": make_cugraph(cudf_mod),
    }


def install(modules: Optional[Dict[str, types.ModuleType]] = None, target: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Install the strict fakes into sys.modules (or `target`); returns the previous entries for restoring."""
    modules = modules or make_modules()
    target = sys.modules if target is None else target
    previous: Dict[str, Any] = {}
    for name, module in modules.items():
        previous[name] = target.get(name)
        target[name] = module
    if "cudf" in modules:
        for sub in ("cudf.api", "cudf.api.types"):
            previous[sub] = target.get(sub)
        target["cudf.api"] = modules["cudf"].api  # type: ignore[attr-defined]
        target["cudf.api.types"] = modules["cudf"].api.types  # type: ignore[attr-defined]
    if "rmm" in modules:
        previous["rmm.mr"] = target.get("rmm.mr")
        target["rmm.mr"] = modules["rmm"].mr  # type: ignore[attr-defined]
    return previous


def restore(previous: Dict[str, Any], target: Optional[Dict[str, Any]] = None) -> None:
    target = sys.modules if target is None else target
    for name, module in previous.items():
        if module is None:
            target.pop(name, None)
        else:
            target[name] = module
