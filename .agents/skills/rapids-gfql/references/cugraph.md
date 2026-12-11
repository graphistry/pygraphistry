# cuGraph and BFS errors

The sampled cuGraph BFS wrappers return vertex, distance, and predecessor data, and the GFQL wrapper joins distances by vertex key. Do not rely on output row positions to match source or graph order.

When handling missing vertices or sources, catch only the specific error that has been verified for the supported versions. Do not convert every `Exception` into an unreachable/missing-source result: API mismatches, runtime failures, and GPU/device errors must surface to the caller. Add tests that distinguish the expected missing-source condition from an unrelated failure.

The current GFQL BFS route in [`native_shortest_path.py`](https://github.com/graphistry/pygraphistry/blob/develop/graphistry/compute/gfql/same_path/native_shortest_path.py) calls `cugraph.bfs` and still catches every exception; that behavior is tracked in #2628 and is not a pattern to copy.

Version-pinned references:

- [25.02 cuGraph BFS wrapper](https://github.com/rapidsai/cugraph/blob/v25.02.00/python/cugraph/cugraph/traversal/bfs.py#L119-L126)
- [25.12 cuGraph BFS wrapper](https://github.com/rapidsai/cugraph/blob/v25.12.00/python/cugraph/cugraph/traversal/bfs.py#L69-L76)
- [26.02 cuGraph BFS wrapper](https://github.com/rapidsai/cugraph/blob/v26.02.00/python/cugraph/cugraph/traversal/bfs.py#L69-L76)
- [26.10 cuGraph BFS wrapper](https://github.com/rapidsai/cugraph/blob/v26.10.00/python/cugraph/cugraph/traversal/bfs.py#L69-L76)
- [26.10 pylibcugraph BFS wrapper](https://github.com/rapidsai/cugraph/blob/v26.10.00/python/pylibcugraph/pylibcugraph/bfs.pyx#L50-L95)
- [GFQL BFS integration](https://github.com/graphistry/pygraphistry/blob/develop/graphistry/compute/gfql/same_path/native_shortest_path.py)
