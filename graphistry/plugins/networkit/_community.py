from __future__ import annotations

from typing import Mapping, Optional, Protocol, Sequence

import numpy as np

from graphistry.plugins._cpu_graph_substrate import DenseGraphInput
from graphistry.plugins.networkit._conversion import _networkit, resolve_networkit_node_ids
from graphistry.plugins.networkit._options import (
    OptionValue,
    _option_bool,
    _option_float,
    _option_group_node_ids,
    _option_int,
    _option_optional_int,
    _option_seed_node_ids,
)


class NativeGraph(Protocol):
    def numberOfNodes(self) -> int: ...
    def degree(self, node: int) -> int: ...

def run_networkit_community(
    alg: str,
    graph: NativeGraph,
    data: DenseGraphInput,
    params: Optional[Mapping[str, OptionValue]],
    directed: bool,
    damping: float,
    tol: float,
    max_iter: Optional[int],
    k: Optional[int],
    normalized: bool,
) -> Optional[Sequence[object]]:
    nk = _networkit()
    if alg == "louvain":
        values = nk.community.PLM(graph).run().getPartition().getVector()
        return values
    elif alg == "parallel_leiden":
        options = params or {}
        values = nk.community.ParallelLeiden(
            graph,
            randomize=_option_bool(options, "randomize", False),
            iterations=_option_int(options, "iterations", 3),
            gamma=_option_float(options, "gamma", 1.0),
        ).run().getPartition().getVector()
        return values
    elif alg == "label_propagation":
        options = params or {}
        plp_options = {}
        if "updateThreshold" in options:
            plp_options["updateThreshold"] = _option_optional_int(options, "updateThreshold")
        if "maxIterations" in options:
            plp_options["maxIterations"] = _option_optional_int(options, "maxIterations")
        values = nk.community.PLP(graph, **plp_options).run().getPartition().getVector()
        return values
    elif alg == "cut_clustering":
        alpha = _option_float(params or {}, "alpha", 0.5)
        values = nk.community.CutClustering(graph, alpha).run().getPartition().getVector()
        return values
    elif alg == "louvain_map_equation":
        options = params or {}
        strategy = options.get("parallelizationStrategy", "relaxmap")
        if not isinstance(strategy, str):
            raise ValueError(
                "NetworKit louvain_map_equation parallelizationStrategy must be a string."
            )
        values = nk.community.LouvainMapEquation(
            graph,
            hierarchical=_option_bool(options, "hierarchical", False),
            maxIterations=_option_int(options, "maxIterations", 32),
            parallelizationStrategy=strategy,
        ).run().getPartition().getVector()
        return values
    elif alg == "permanence_centrality":
        options = params or {}
        labels = options["partition"]
        if not isinstance(labels, (list, tuple)) or len(labels) != graph.numberOfNodes():
            raise ValueError("NetworKit permanence_centrality partition must have one label per dense graph node.")
        partition = nk.structures.Partition([int(label) for label in labels])
        algorithm = nk.centrality.PermanenceCentrality(graph, partition)
        values = [algorithm.getPermanence(node) for node in range(graph.numberOfNodes())]
        return values
    elif alg == "stable_partition_nodes":
        labels = (params or {})["partition"]
        if not isinstance(labels, (list, tuple)) or len(labels) != graph.numberOfNodes():
            raise ValueError("NetworKit stable_partition_nodes partition must have one label per dense graph node.")
        int_labels: list[int] = []
        for label in labels:
            if not isinstance(label, (int, np.integer)) or isinstance(label, (bool, np.bool_)):
                raise ValueError("NetworKit stable_partition_nodes partition labels must be integers.")
            int_labels.append(int(label))
        partition = nk.structures.Partition(int_labels)
        evaluation = nk.community.StablePartitionNodes(graph, partition)
        values = [int(evaluation.isStable(node)) for node in range(graph.numberOfNodes())]
        return values
    elif alg == "approx_group_betweenness":
        options = params or {}
        group_size = _option_int(options, "groupSize", 1)
        if group_size > graph.numberOfNodes():
            raise ValueError("NetworKit approx_group_betweenness groupSize cannot exceed the node count.")
        group = nk.centrality.ApproxGroupBetweenness(
            graph, groupSize=group_size, epsilon=_option_float(options, "epsilon", 0.1)
        ).run().groupMaxBetweenness()
        selected = set(int(node) for node in group)
        values = [int(node in selected) for node in range(graph.numberOfNodes())]
        return values
    elif alg == "gedwalk":
        options = params or {}
        if _option_int(options, "k", 1) > graph.numberOfNodes():
            raise ValueError("NetworKit gedwalk k cannot exceed the node count.")
        if graph.numberOfNodes() and nk.components.ConnectedComponents(graph).run().numberOfComponents() != 1:
            raise ValueError("NetworKit gedwalk requires a connected graph.")
        bound_strategies = {
            "no": nk.centrality.BoundStrategy.NO,
            "spectral": nk.centrality.BoundStrategy.SPECTRAL,
            "geometric": nk.centrality.BoundStrategy.GEOMETRIC,
            "adaptive_geometric": nk.centrality.BoundStrategy.ADAPTIVE_GEOMETRIC,
        }
        greedy_strategies = {
            "lazy": nk.centrality.GreedyStrategy.LAZY,
            "stochastic": nk.centrality.GreedyStrategy.STOCHASTIC,
        }
        bound_strategy = options.get("bs", "geometric")
        greedy_strategy = options.get("gs", "lazy")
        if not isinstance(bound_strategy, str) or not isinstance(greedy_strategy, str):
            raise ValueError("NetworKit gedwalk strategies must be strings.")
        algorithm = nk.centrality.GedWalk(
            graph,
            k=_option_int(options, "k", 1),
            epsilon=_option_float(options, "epsilon", 0.1),
            alpha=_option_float(options, "alpha", -1.0),
            bs=bound_strategies[bound_strategy],
            gs=greedy_strategies[greedy_strategy],
            spectralDelta=_option_float(options, "spectralDelta", 0.5),
        ).run()
        selected = set(int(node) for node in algorithm.groupMaxGedWalk())
        values = [int(node in selected) for node in range(graph.numberOfNodes())]
        return values
    elif alg == "approximate_pagerank":
        options = params or {}
        seed_value = options["seed"]
        public_seeds: list[object]
        if isinstance(seed_value, (int, np.integer)) and not isinstance(seed_value, (bool, np.bool_)):
            public_seeds = [seed_value]
        elif isinstance(seed_value, (list, tuple, np.ndarray)):
            public_seeds = list(seed_value)
        else:
            raise ValueError("NetworKit approximate_pagerank requires a public node ID or non-empty sequence of public node IDs.")
        seeds = _option_group_node_ids(
            {"group": public_seeds}, data, context=alg
        )
        sparse_scores = nk.scd.ApproximatePageRank(
            graph,
            alpha=_option_float(options, "alpha", 0.98),
            epsilon=_option_float(options, "epsilon", 1e-4),
        ).run(seeds)
        score_by_node = {int(node): float(score) for node, score in sparse_scores}
        values = [score_by_node.get(node, 0.0) for node in range(graph.numberOfNodes())]
        return values
    elif alg in {"clique_detect", "gce", "lfm_local", "local_t", "local_tightness_expansion", "page_rank_nibble", "tce", "two_phase_l"}:
        options = params or {}
        seeds = _option_seed_node_ids(options, data, context=alg)
        if len(seeds) != 1:
            raise ValueError(f"NetworKit {alg} currently accepts exactly one public seed node ID.")
        if alg == "clique_detect":
            detector = nk.scd.CliqueDetect(graph)
        elif alg == "gce":
            quality = options.get("Q", "M")
            if not isinstance(quality, str):
                raise ValueError("NetworKit gce Q must be 'M' or 'L'.")
            detector = nk.scd.GCE(graph, quality)
        elif alg == "lfm_local":
            detector = nk.scd.LFMLocal(graph, _option_float(options, "alpha", 1.0))
        elif alg == "local_t":
            detector = nk.scd.LocalT(graph)
        elif alg == "local_tightness_expansion":
            detector = nk.scd.LocalTightnessExpansion(graph, alpha=_option_float(options, "alpha", 1.0))
        elif alg == "page_rank_nibble":
            detector = nk.scd.PageRankNibble(
                graph,
                alpha=_option_float(options, "alpha", 0.15),
                epsilon=_option_float(options, "epsilon", 1e-4),
            )
        elif alg == "tce":
            detector = nk.scd.TCE(
                graph,
                refine=_option_bool(options, "refine", True),
                useJaccard=_option_bool(options, "useJaccard", False),
            )
        else:
            detector = nk.scd.TwoPhaseL(graph)
        members = detector.expandOneCommunity(seeds[0])
        selected = set(int(node) for node in members)
        values = [int(node in selected) for node in range(graph.numberOfNodes())]
        return values
    elif alg == "group_degree":
        options = params or {}
        group_size = _option_int(options, "k", 1)
        if group_size > graph.numberOfNodes():
            raise ValueError("NetworKit group_degree k cannot exceed the node count.")
        group = nk.centrality.GroupDegree(
            graph,
            k=group_size,
            countGroupNodes=_option_bool(options, "countGroupNodes", True),
        ).run().groupMaxDegree()
        selected = set(int(node) for node in group)
        values = [int(node in selected) for node in range(graph.numberOfNodes())]
        return values
    elif alg == "group_harmonic_closeness":
        group_size = _option_int(params or {}, "k", 1)
        if group_size > graph.numberOfNodes():
            raise ValueError("NetworKit group_harmonic_closeness k cannot exceed the node count.")
        group = nk.centrality.GroupHarmonicCloseness(
            graph, k=group_size
        ).run().groupMaxHarmonicCloseness()
        selected = set(int(node) for node in group)
        values = [int(node in selected) for node in range(graph.numberOfNodes())]
        return values
    elif alg == "group_closeness":
        options = params or {}
        group_size = _option_int(options, "k", 1)
        if group_size > graph.numberOfNodes():
            raise ValueError("NetworKit group_closeness k cannot exceed the node count.")
        group = nk.centrality.GroupCloseness(
            graph, k=group_size, H=_option_int(options, "H", 0)
        ).run().groupMaxCloseness()
        selected = set(int(node) for node in group)
        values = [int(node in selected) for node in range(graph.numberOfNodes())]
        return values
    elif alg == "group_closeness_grow_shrink":
        options = params or {}
        initial_group = _option_group_node_ids(options, data, context=alg)
        group = nk.centrality.GroupClosenessGrowShrink(
            graph,
            initial_group,
            extended=_option_bool(options, "extended", False),
            insertions=_option_int(options, "insertions", 0),
        ).run().groupMaxCloseness()
        selected = set(int(node) for node in group)
        values = [int(node in selected) for node in range(graph.numberOfNodes())]
        return values
    elif alg == "group_closeness_local_swaps":
        options = params or {}
        initial_group = _option_group_node_ids(options, data, context=alg)
        group = nk.centrality.GroupClosenessLocalSwaps(
            graph, initial_group, maxSwaps=_option_int(options, "maxSwaps", 0)
        ).run().groupMaxCloseness()
        selected = set(int(node) for node in group)
        values = [int(node in selected) for node in range(graph.numberOfNodes())]
        return values
    elif alg == "group_closeness_local_search":
        options = params or {}
        initial_group = _option_group_node_ids(options, data, context=alg)
        group = nk.centrality.GroupClosenessLocalSearch(
            graph,
            initial_group,
            runGrowShrink=_option_bool(options, "runGrowShrink", False),
            maxIterations=_option_int(options, "maxIterations", 0),
        ).run().groupMaxCloseness()
        selected = set(int(node) for node in group)
        values = [int(node in selected) for node in range(graph.numberOfNodes())]
        return values
    elif alg == "top_closeness":
        options = params or {}
        group_size = _option_int(options, "k", 1)
        if group_size > graph.numberOfNodes():
            raise ValueError("NetworKit top_closeness k cannot exceed the node count.")
        algorithm = nk.centrality.TopCloseness(
            graph,
            k=group_size,
            first_heu=_option_bool(options, "first_heu", True),
            sec_heu=_option_bool(options, "sec_heu", True),
        ).run()
        selected = set(int(node) for node in algorithm.topkNodesList())
        values = [int(node in selected) for node in range(graph.numberOfNodes())]
        return values
    elif alg == "top_harmonic_closeness":
        options = params or {}
        group_size = _option_int(options, "k", 1)
        if group_size > graph.numberOfNodes():
            raise ValueError("NetworKit top_harmonic_closeness k cannot exceed the node count.")
        algorithm = nk.centrality.TopHarmonicCloseness(
            graph,
            k=group_size,
            useNBbound=_option_bool(options, "useNBbound", False),
        ).run()
        selected = set(int(node) for node in algorithm.topkNodesList())
        values = [int(node in selected) for node in range(graph.numberOfNodes())]
        return values
    return None
