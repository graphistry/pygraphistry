#!/bin/bash
set -ex

# Run from project root
# - Extra args are passed through to the pytest phase
# - Set POLARS_COV=1 to collect coverage over graphistry/compute; the coverage
#   data file location is taken from $COVERAGE_FILE (as the CI py3.12 lane sets it)
# - Set POLARS_XDIST to pick the pytest-xdist worker spec (default `auto`); `0` forces
#   the serial path, which is what an A/B of this lane compares against
# - Non-zero exit code on fail

# Assume [polars,test] installed

python -m pytest --version

# Single source of truth for the polars test file list (CI reuses this script).
#
# COMPLETENESS IS ENFORCED, NOT REMEMBERED: polars is installed in NO other CI lane, so a
# module gated by `pytest.importorskip("polars")` that is missing from this array runs
# NOWHERE — it is collection-skipped everywhere else and silently reports green.
# `graphistry/tests/compute/gfql/test_polars_lane_completeness.py` parses this array and
# fails if any module-level polars-gated test file is absent from it (or listed but gone).
POLARS_TEST_FILES=(
    graphistry/tests/test_dot_export.py
    # rows() results drop the upload identity on both engines (#3278).
    graphistry/tests/test_dataset_id_invalidation.py
    # Preserve branch-specific Polars coverage alongside the shared GFQL suite.
    graphistry/tests/plugins/scipy/test_polars_amplification.py
    graphistry/tests/plugins/networkit/test_networkit_algorithms.py
    # Dispatch branch Polars-shape regression suites.
    graphistry/tests/plugins/dispatch/test_dispatch.py
    graphistry/tests/plugins/dispatch/test_dispatch_edge_matrix.py
    graphistry/tests/plugins/dispatch/test_dispatch_polars_shape_amplification.py
    graphistry/tests/compute/test_device_order.py
    graphistry/tests/compute/gfql/cypher/test_cross_alias_where_correctness.py
    graphistry/tests/compute/gfql/cypher/test_where_bool_conformance.py
    # graph-scope WITH percentileCont cutoff polars decline; pandas cases also run in core lanes
    graphistry/tests/compute/gfql/cypher/test_graph_node_quantile.py
    # graph-scope cutoff cuDF public-query checks; skipped where cuDF is absent
    graphistry/tests/compute/gfql/cypher/test_graph_node_quantile_cudf.py
    # graph-scope WITH aggregate thresholds (pandas oracle parity + polars decline)
    graphistry/tests/compute/gfql/cypher/test_graph_aggregate_threshold.py
    graphistry/tests/compute/gfql/test_date_predicates_date32_and_params.py
    graphistry/tests/compute/gfql/cypher/test_relationship_projection_multiplicity.py
    graphistry/tests/compute/gfql/index/test_csr_engine_positive.py
    graphistry/tests/compute/gfql/index/test_pandas_csr_no_polars.py
    graphistry/tests/compute/gfql/index/test_explain_engine_plans.py

    # CPU plan coverage for RAPIDS residuals includes two polars-backed lowering assertions.
    graphistry/tests/compute/gfql/cypher/test_rapids_26_10_cpu_coverage.py
    graphistry/tests/compute/gfql/index/test_single_index_decision.py
    graphistry/tests/compute/gfql/index/test_paired_dispatch.py
    graphistry/tests/compute/gfql/index/test_sorted_csr_build_ownership.py
    graphistry/tests/compute/gfql/index/test_csr_engine_positive.py
    graphistry/tests/compute/gfql/index/test_pandas_csr_no_polars.py
    graphistry/tests/plugins/test_cpu_graph_substrate.py
    # PageRank self-loop cases include a Polars frame; only this lane installs polars
    graphistry/tests/plugins/test_networkx.py
    graphistry/tests/plugins/scipy/test_scipy.py
    graphistry/tests/plugins/graphblas/test_graphblas_pagerank_native.py
    graphistry/tests/plugins/graphblas/test_graphblas.py
    graphistry/tests/plugins/graphblas/test_conversion_polars_fast_path.py
    graphistry/tests/plugins/test_igraph.py
    # The cross-engine signed-zero regression includes Polars and Polars-GPU cases.
    graphistry/tests/compute/gfql/index/test_float64_round_signed_zero.py
    # #2268 S1: engine-native empty-row helper test is engine-parametrized; its Polars
    # eager/lazy/GPU params only run in this lane because importorskip is dynamic
    graphistry/tests/compute/gfql/cypher/reentry/test_empty_frame_s1.py
    graphistry/tests/compute/gfql/test_searchany_wysiwyg_datetime.py
    graphistry/tests/compute/gfql/test_temporal_membership_1949.py
    graphistry/tests/test_plotterbase_optional_deps.py
    # These modules contain Polars-specific coverage and are otherwise skipped
    # outside this lane, where Polars is optional.
    graphistry/tests/plugins/scipy/test_polars_amplification.py
    graphistry/tests/plugins/scipy/test_scipy.py
    graphistry/tests/compute/test_polars.py
    graphistry/tests/compute/gfql/cypher/test_polars_edge_call_merge.py
    graphistry/tests/compute/gfql/cypher/test_polars_call_materialized.py
    graphistry/tests/compute/gfql/cypher/test_reentry_cross_row_tail_2904.py
    graphistry/tests/compute/gfql/cypher/test_reentry_refusals_2904.py
    # #2805 CALL output names are engine-parametrized; Polars params only run in this lane
    graphistry/tests/compute/gfql/cypher/test_call_output_names.py
    # cache-coverage lock: its static scans run everywhere, but the functional pin for the
    # polars single-alias lowering memo can only execute where polars is installed
    graphistry/tests/compute/gfql/test_clear_caches_covers_every_cache.py
    graphistry/tests/compute/gfql/test_engine_polars_hop.py
    graphistry/tests/compute/gfql/test_engine_polars_khop_ball.py
    graphistry/tests/compute/gfql/routes/test_route_switch_khop.py
    graphistry/tests/compute/gfql/test_polars_gpu_off_engine_calls.py
    graphistry/tests/compute/gfql/test_polars_gpu_without_cudf.py
    graphistry/tests/compute/gfql/test_parquet_hop.py
    graphistry/tests/compute/gfql/test_policy_polars_hooks.py
    graphistry/tests/compute/gfql/test_gpu_policy_hooks.py
    graphistry/tests/compute/gfql/test_cudf_semijoin_comparison_ops.py
    graphistry/tests/compute/gfql/routes/test_replay.py
    graphistry/tests/compute/gfql/test_engine_polars_chain.py
    graphistry/tests/compute/test_chain_consecutive_edges.py
    graphistry/tests/compute/gfql/test_engine_polars_row_pipeline.py
    graphistry/tests/compute/gfql/test_engine_polars_binding_rows.py
    graphistry/tests/compute/gfql/test_engine_polars_order_insensitive_binding_rows.py
    graphistry/tests/compute/gfql/test_engine_polars_fused_row_finish_aggregate.py
    graphistry/tests/compute/gfql/test_q2_scheduled_precollect.py
    graphistry/tests/compute/gfql/test_engine_polars_semi_join_dedupe.py
    graphistry/tests/compute/gfql/test_engine_polars_destination_first_edge_restriction.py
    graphistry/tests/compute/gfql/test_engine_polars_seed_first_edge_restriction.py
    graphistry/tests/compute/gfql/test_engine_polars_singleton_endpoint_equality.py
    graphistry/tests/compute/gfql/test_engine_polars_singleton_endpoint_datasets.py
    graphistry/tests/compute/gfql/test_engine_polars_literal_propagation.py
    graphistry/tests/compute/gfql/test_issue_2615_cross_relationship_where.py
    # #2601 AUTO mixed-engine merge case imports Polars inside the test function,
    # so module-level gate scans cannot discover that this file needs the Polars lane.
    graphistry/tests/compute/gfql/test_issue_2601_merge_dtypes.py
    graphistry/tests/compute/gfql/test_optional_match_int64_id_precision_3335.py
    # engine-parametrized (pandas/polars/cudf/polars-gpu); the pandas params also run in
    # test-gfql-core, but only this lane has polars installed
    graphistry/tests/compute/gfql/test_power_operator_tck.py
    graphistry/tests/compute/gfql/test_case_mixed_dtype.py
    graphistry/tests/compute/gfql/test_varlen_bounded_engine_parity_1787.py
    graphistry/tests/compute/gfql/test_engine_polars_with_match_reentry.py
    # engine-parametrized: its pandas params run in test-gfql-core, but the polars params
    # only ever run here (the file has no module-level importorskip, so nothing else flags it)
    graphistry/tests/compute/gfql/test_exec_context_scoping.py
    graphistry/tests/compute/gfql/test_engine_polars_cypher_conformance.py
    graphistry/tests/compute/gfql/cypher/test_reentry_row_token_stage1.py
    # aggregate x dtype type contract: the polars params of this file are the ONLY lane where the
    # native polars aggregate guard and the raw-polars-exception wrap are exercised
    graphistry/tests/compute/gfql/test_aggregate_type_contract.py
    graphistry/tests/compute/gfql/test_engine_polars_conformance_matrix.py
    graphistry/tests/compute/gfql/test_parallel_same_endpoint_tck.py
    graphistry/tests/compute/gfql/test_relationship_parallel_edges_2720.py
    graphistry/tests/compute/gfql/test_seeded_two_hop_ordered_rows.py
    graphistry/tests/compute/gfql/test_seeded_two_hop_ordered_rows_bounds.py
    graphistry/tests/compute/gfql/cypher/test_keyword_named_parameters.py
    graphistry/tests/compute/gfql/test_relationship_type_flags.py
    graphistry/tests/compute/gfql/test_plain_hop_index_coverage.py
    graphistry/tests/compute/gfql/test_polars_compat.py
    graphistry/tests/compute/gfql/test_match_clause_relationship_reuse.py
    graphistry/tests/compute/gfql/test_polars_constant_order_by.py
    graphistry/tests/compute/gfql/test_polars_constant_in.py
    graphistry/tests/compute/gfql/test_polars_seeded_three_hop.py
    graphistry/tests/compute/gfql/test_polars_lazy_hop_rows.py
    graphistry/tests/compute/gfql/test_polars_converging_row_order.py
    graphistry/tests/compute/gfql/test_polars_seeded_shared_count.py
    graphistry/tests/compute/gfql/test_polars_seeded_small_inputs.py
    graphistry/tests/compute/gfql/test_grouped_count_named_edge.py
    graphistry/tests/compute/gfql/test_grouped_count_named_edge_adversarial.py
    graphistry/tests/compute/gfql/test_grouped_count_null_ids.py
    graphistry/tests/compute/gfql/test_two_hop_count_null_ids.py
    graphistry/tests/compute/gfql/test_polars_literal_admissibility.py
    # #1985 size()/quantifier/comprehension declines: every case is parametrized pandas AND
    # polars, and the polars params (native size() lowering must keep declining a
    # non-sequence operand) only ever run here
    graphistry/tests/compute/gfql/test_size_nonlist_decline_1985.py
    graphistry/tests/compute/gfql/test_polars_string_predicate_nonstring.py
    graphistry/tests/compute/gfql/test_polars_categorical_predicates.py
    graphistry/tests/compute/gfql/cypher/test_string_predicate_nonstring_2335.py
    graphistry/tests/compute/gfql/cypher/test_string_predicate_families_2335.py
    graphistry/tests/compute/gfql/test_string_expression_parity.py
    graphistry/tests/compute/gfql/cypher/test_order_by_null_placement.py
    graphistry/tests/compute/gfql/cypher/test_polars_procedure_user_nodeid.py
    # #2806 the CALL directed option is engine-parametrized; Polars params only run in this lane
    graphistry/tests/compute/gfql/cypher/test_networkx_call_directed.py
    graphistry/tests/compute/gfql/cypher/test_null_equality_conjunction.py
    graphistry/tests/compute/gfql/cypher/test_missing_relationship_property_2262.py
    graphistry/tests/compute/gfql/cypher/test_missing_relationship_property_two_hop_2829.py
    # #2318 empty-map patterns are engine-parametrized; polars params only run here
    graphistry/tests/compute/gfql/cypher/test_issue_2318_empty_map_relationship.py
    # #2374 non-literal string predicate operands are engine-parametrized; Polars declines run only in this lane
    graphistry/tests/compute/gfql/cypher/test_string_predicate_nonliteral_rhs_2374.py
    # #2368 a projected boolean is not an alias; engine-parametrized, Polars params only run in this lane
    graphistry/tests/compute/gfql/cypher/test_projected_boolean_is_not_an_alias_2368.py
    # #2363 aggregates over string subscripts are engine-parametrized; Polars params only run in this lane
    graphistry/tests/compute/gfql/cypher/test_aggregate_string_subscript_2363.py
    # #2338 WITH WHERE quantifier scope is engine-parametrized; Polars structured declines run here
    graphistry/tests/compute/gfql/cypher/test_with_where_quantifier_scope_2338.py
    graphistry/tests/compute/gfql/cypher/test_issue_2258_entity_identity_membership.py
    # #2336 subscript parity is engine-parametrized; Polars native lowering only runs here
    graphistry/tests/compute/gfql/cypher/test_subscript_property_parity_2336.py
    # #2324 string parameters are engine-parametrized; Polars params only run in this lane
    graphistry/tests/compute/gfql/cypher/test_string_param_literal_2324.py
    # #2333 entity metadata is engine-parametrized; pandas/cuDF run in core and the
    # structured Polars declines only run in this lane
    graphistry/tests/compute/gfql/cypher/test_entity_metadata_multi_alias_2333.py
    # #2445 edge props/keys are engine-parametrized; pandas runs in core, Polars declines run here
    graphistry/tests/compute/gfql/cypher/test_optional_match_edge_properties_2445.py
    # grouped whole-entity identity is engine-parametrized; pandas runs in core,
    # while Polars only has this explicit lane
    graphistry/tests/compute/gfql/cypher/test_issue_2261_grouped_identity.py
    # quoted map keys/MATCH aliases are engine-parametrized; pandas runs in core,
    # polars params only run in this lane
    graphistry/tests/compute/gfql/test_properties_comprehension_map_2339.py
    graphistry/tests/compute/gfql/cypher/test_backtick_identifiers.py
    graphistry/tests/compute/gfql/test_conformance_ledger.py
    graphistry/tests/compute/gfql/test_polars_nan_clean.py
    graphistry/tests/compute/gfql/test_optional_match_polars_frames.py
    graphistry/tests/compute/gfql/test_optional_match_semantics.py
    graphistry/tests/compute/gfql/test_optional_match_with_pipeline_boundaries.py
    graphistry/tests/compute/gfql/test_row_multiplicity_semantics.py
    # #2034 ID-contract pins are engine-parametrized; polars params only run here
    graphistry/tests/compute/gfql/test_issue_2034_id_contracts.py
    # whole-entity RETURN bag multiplicity: engine-parametrized pandas/polars/cudf, and the
    # polars params (multi-entity binding-row rendering) only ever run here
    graphistry/tests/compute/gfql/test_whole_entity_projection_bag_1994.py
    graphistry/tests/compute/gfql/test_aggregate_identity_row_semantics.py
    graphistry/tests/compute/gfql/test_numeric_conformance_semantics.py
    # engine-parametrized absent-name strictness: the polars params of the level matrix
    # (0-rows / null-column / 3VL) only ever run here
    graphistry/tests/compute/gfql/test_strictness_levels.py
    graphistry/tests/compute/gfql/test_path_trail_semantics.py
    # #1911 alias-scoping pins: every case is parametrized pandas AND polars, and the
    # polars params (WITH-rebind decline parity, edge-identity collision crash) only run here
    graphistry/tests/compute/gfql/test_alias_scoping_semantics.py
    graphistry/tests/compute/gfql/cypher/test_binding_seed_identity.py
    # #1712 reentry-carry seed pins: no module-level importorskip (pandas params run in
    # test-gfql-core), but the polars params — native carry restriction + the typed
    # scalar-carry declines — only ever run here
    graphistry/tests/compute/gfql/test_reentry_carry_seed_restriction.py
    graphistry/tests/compute/gfql/test_count_and_param_semantics.py
    graphistry/tests/compute/gfql/row/test_row_pipeline_boundaries.py
    graphistry/tests/compute/gfql/test_unary_op_surface.py
    graphistry/tests/compute/gfql/test_hop_boundary_matrix.py
    graphistry/tests/compute/gfql/test_hop_semantics_pins.py
    # #1918 round-011 hop() pins: every case is parametrized pandas AND polars, and the
    # polars params (bound validation, hops=None run-to-closure, edges-only node output)
    # only ever run in this lane
    graphistry/tests/compute/gfql/test_hop_semantics_1918.py
    # #2796 hop-alias separation: pandas + Polars CPU ordinary-path and output_min_hops decline
    graphistry/tests/compute/gfql/test_hop_alias_separation.py
    graphistry/tests/compute/gfql/test_node_dtypes_memo_2029.py
    graphistry/tests/compute/gfql/test_seeded_converging.py
    # latency contract: the polars params (fast-path served pins + ratio pins) only run here
    graphistry/tests/compute/gfql/test_gfql_latency_contract.py
    graphistry/tests/compute/gfql/test_seed_rediscovery_2023.py
    graphistry/tests/compute/gfql/test_hop_scaling_pin.py
    graphistry/tests/compute/gfql/test_seeded_node_lookup_fastpath.py
    graphistry/tests/compute/gfql/test_native_seed_resolution_2027.py
    graphistry/tests/compute/gfql/test_native_seed_skip_refilter.py
    graphistry/tests/compute/gfql/test_polars_native_seed_resolution.py
    graphistry/tests/compute/gfql/test_polars_membership_seeded_hop.py
    graphistry/tests/compute/gfql/test_reentry_unique_seeds.py
    graphistry/tests/compute/gfql/lazy/engine/polars/chain_specializations/test_polars_admission.py
    graphistry/tests/compute/gfql/lazy/engine/polars/test_open_endpoint_sample.py
    graphistry/tests/compute/gfql/lazy/engine/polars/test_predicates.py
    # #2527 missing-binding checks raise ValueError (no assert) in the polars engine
    graphistry/tests/compute/gfql/lazy/engine/polars/test_runtime_binding_checks.py
    # #2527 index guards: the polars LazyFrame cells raise TypeError only where polars is installed
    graphistry/tests/compute/gfql/index/test_index_runtime_checks.py
    graphistry/tests/compute/gfql/lazy/engine/polars/chain_specializations/test_point_rows.py
    graphistry/tests/compute/gfql/lazy/engine/polars/chain_specializations/test_hotpaths.py
    graphistry/tests/compute/gfql/lazy/engine/polars/chain_specializations/test_plain_single_hop.py
    graphistry/tests/compute/gfql/lazy/engine/polars/chain_specializations/test_polars_filtered_undirected_onehop.py
    graphistry/tests/compute/gfql/test_polars_indexed_join_helpers.py
    graphistry/tests/compute/chain_specializations/test_native_admission.py
    graphistry/tests/compute/chain_specializations/test_point_rows.py
    graphistry/tests/compute/gfql/test_undirected_pairs_2026.py
    graphistry/tests/compute/gfql/test_native_seed_lane_explain.py
    # #1882/#1913-f4/#1879 crash-family pins: the polars params (filter helpers on polars
    # frames, polars prune_self_edges, nodes-only typed-decline advice) only run here
    graphistry/tests/compute/gfql/test_crash_family_1882_1879.py
    # the polars param here asserts remote execution DECLINES polars frames pre-request
    graphistry/tests/compute/test_remote_csv_fidelity.py
    # #1889 validate-vs-execute agreement: the polars params (both-frames-None used to raise
    # an empty-message AssertionError in ensure_nodes_polars) only ever run in this lane
    graphistry/tests/compute/gfql/test_validate_execute_agreement_1889.py
    # dotted/hyphenated column names as group_by aggregation sources: the polars params
    # (polars aggregates existing columns only) only run in this lane
    graphistry/tests/compute/gfql/test_entity_projection_kinds.py
    graphistry/tests/compute/gfql/cypher/test_result_postprocess.py
    graphistry/tests/compute/gfql/cypher/test_scalar_reentry_group_aggregate.py
    graphistry/tests/compute/gfql/test_group_by_agg_source_columns.py
    graphistry/tests/compute/gfql/test_aggregate_expression_shapes.py
    graphistry/tests/compute/gfql/test_polars_rows_entity_groupby.py
    graphistry/tests/compute/gfql/test_seeded_typed_hop_fastpath.py
    graphistry/tests/compute/gfql/test_residual_polars_native.py
    graphistry/tests/compute/gfql/index/test_engine_arrays.py
    graphistry/tests/compute/gfql/index/test_endpoint_rows_dense.py
    graphistry/tests/compute/gfql/index/test_auto_engine_agreement.py
    graphistry/tests/compute/gfql/index/test_index_keeps_dataset_id.py
    graphistry/tests/compute/gfql/index/test_degree_consult.py
    graphistry/tests/compute/gfql/test_single_alias_cache_key.py
    graphistry/tests/compute/gfql/test_semi_join_key_frame.py
    graphistry/tests/compute/gfql/test_fast_path_engagement.py
    graphistry/tests/compute/gfql/test_polars_node_group_missing_values.py
    graphistry/tests/compute/gfql/test_polars_fast_routes_missing_values.py
    graphistry/tests/compute/gfql/test_polars_seeded_lazy_missing_values.py
    graphistry/tests/compute/gfql/test_polars_node_only_lazy_edges.py
    graphistry/tests/compute/gfql/lazy/engine/polars/test_hop_single_pass.py
    graphistry/tests/compute/gfql/lazy/engine/polars/test_hop_single_pass_cases.py
    graphistry/tests/compute/gfql/test_polars_binding_open_node.py
    graphistry/tests/compute/gfql/test_known_cross_engine_divergences.py
    graphistry/tests/compute/gfql/test_searchany_wysiwyg_float.py
    graphistry/tests/compute/gfql/test_searchany_float_categorical_2422.py
    graphistry/tests/compute/gfql/test_searchany_categorical_gate.py
    graphistry/tests/compute/gfql/test_decline_guidance_cross_engine.py
    graphistry/tests/compute/gfql/test_endpoint_closure_matrix.py
    graphistry/tests/compute/gfql/test_typed_pattern_with_where_type_membership.py
    graphistry/tests/compute/gfql/test_gfql_unified_routing_contracts.py
    graphistry/tests/compute/gfql/test_hop_kernel_contracts.py
    graphistry/tests/compute/gfql/test_polars_membership_isin.py
    graphistry/tests/compute/gfql/test_shortest_path_backend_graph_context.py
    graphistry/tests/compute/gfql/test_polars_dtype_classifier_contracts.py
    graphistry/tests/compute/gfql/cypher/test_grouped_aggregate_fused_polars.py
    graphistry/tests/compute/gfql/cypher/test_seeded_two_hop_aggregate_fused_polars.py
    graphistry/tests/compute/gfql/cypher/test_grouped_aggregate_lowcard_count.py
    # engine-parametrized (pandas/polars); the polars params only ever run here
    graphistry/tests/compute/gfql/cypher/test_grouped_aggregate_cross_alias.py
    graphistry/tests/compute/gfql/cypher/test_issue_2681_polars_with_aggregate.py
    graphistry/tests/compute/gfql/cypher/test_endpoint_property_alias_2687.py
    graphistry/tests/compute/gfql/cypher/test_single_alias_where_2019.py
    graphistry/tests/compute/gfql/cypher/test_in_null_three_valued_2123.py
    graphistry/tests/compute/gfql/cypher/test_projected_literal_named_like_column_2346.py
    # module-level `importorskip("polars")` files that previously ran in no lane at all
    graphistry/tests/compute/gfql/test_engine_polars_narrow_combine.py
    graphistry/tests/compute/gfql/row/test_alias_prefilter_alignment_2020.py
    graphistry/tests/compute/gfql/lazy/engine/polars/test_chain_alias_column_collision_2039.py
    graphistry/tests/compute/gfql/lazy/engine/polars/test_chain_alias_shadow_restore_guard.py
    graphistry/tests/compute/gfql/lazy/engine/polars/test_chain_duplicate_node_rows_2051.py
    graphistry/tests/compute/gfql/cypher/test_variable_column_collision.py
    graphistry/tests/compute/test_chain_alias_column_collision.py
    graphistry/tests/compute/test_same_path_explicit_pandas_polars_input_2758.py
    graphistry/tests/plugins/test_networkx_missing_endpoint_ids.py
    graphistry/tests/compute/test_gfql_op_list_hides_internal_columns.py
    graphistry/tests/compute/gfql/routes/test_route_harness.py
    graphistry/tests/compute/gfql/routes/test_point_boundaries.py
    graphistry/tests/compute/gfql/routes/test_has_collision_contract.py
    graphistry/tests/compute/gfql/routes/test_node_selection_rows.py
    graphistry/tests/compute/gfql/test_join_backend_contracts.py
    graphistry/tests/compute/test_chain_validation_execution.py
    graphistry/tests/compute/gfql/test_engine_polars_semi_key_dedup.py
    graphistry/tests/compute/gfql/test_engine_polars_call_modality.py
    graphistry/tests/compute/gfql/test_engine_polars_gpu.py
    graphistry/tests/compute/gfql/test_rows_table_named_middle.py
    graphistry/tests/compute/gfql/test_viz_pipeline_conformance.py
    # polars-parametrized cases inside otherwise-pandas modules: these files DO run in the
    # pandas lanes, but their polars/polars-gpu parameters are skipped there for want of the
    # wheel, so the polars lane is the only place those parameters can execute
    graphistry/tests/compute/gfql/test_const_fold_engine_parity.py
    # #1915 temporal/UNION pins: every case is parametrized pandas AND polars, and the
    # polars params (Z-suffix text-temporal compare, IN [datetime(...)], mixed-type UNION
    # decline) only run here
    graphistry/tests/compute/gfql/test_temporal_and_union_semantics_1915.py
    graphistry/tests/compute/gfql/test_temporal_literal_boundary_2631.py
    graphistry/tests/compute/gfql/test_temporal_param_zoned_iso_1949.py
    # #1915 B-5/B-7/B-8/A-4 + #1880 temporal-half pins: the polars cells (literal
    # temporal fold, temporal-vs-string parse-or-E302, union name alignment) only run here
    graphistry/tests/compute/gfql/test_temporal_leak_family_1915.py
    graphistry/tests/compute/gfql/index/test_temporal_ns_precision_guard.py
    # #1934 incomparable-ordering-null pins: the polars typed-decline cells only run here
    graphistry/tests/compute/gfql/test_incomparable_ordering_null_1934.py
    # #2194 explicit epoch-ms contract: pandas oracle plus native Polars lowering in one file
    graphistry/tests/compute/gfql/test_epoch_datetime_value_contract.py
    graphistry/tests/compute/gfql/test_epoch_repair_regressions.py
    # #1937 split-month duration scaling: every case is parametrized pandas AND polars,
    # and the polars params only run here
    graphistry/tests/compute/gfql/test_duration_month_division_1937.py
    graphistry/tests/compute/gfql/index/test_edge_property_index.py
    graphistry/tests/compute/gfql/index/test_native_dense_property_scan.py
    graphistry/tests/compute/gfql/index/test_pandas_gather_isolation.py
    graphistry/tests/compute/gfql/index/test_string_property_index.py
    graphistry/tests/compute/gfql/index/test_nullable_property_index.py
    graphistry/tests/compute/gfql/index/test_typed_property_index.py
    graphistry/tests/compute/gfql/index/test_float_property_index.py
    graphistry/tests/compute/gfql/index/test_explain_property_coverage.py
    graphistry/tests/compute/gfql/index/test_intermediate_graph_indexes.py
    graphistry/tests/compute/gfql/index/test_cross_alias_or_index.py
    graphistry/tests/compute/gfql/index/test_cross_alias_or_default_policy.py
    graphistry/tests/compute/gfql/test_unseeded_binding_limit.py
    graphistry/tests/compute/gfql/test_rows_bindings_skip_traversal.py
    graphistry/tests/compute/gfql/test_polars_point_rows_scan.py
    graphistry/tests/compute/gfql/index/test_indexed_bindings.py
    graphistry/tests/compute/gfql/index/test_typed_adjacency.py
    graphistry/tests/compute/gfql/index/test_node_type_segments.py
    graphistry/tests/compute/gfql/index/test_indexed_bindings_membership_seed.py
    graphistry/tests/compute/gfql/index/test_index_ddl_in_one_call.py
    graphistry/tests/compute/gfql/cypher/test_in_list_seeds_the_pattern.py
    graphistry/tests/compute/gfql/index/test_indexed_bindings_hop_overhead.py
    graphistry/tests/compute/gfql/index/test_array_bindings_select.py
    graphistry/tests/compute/gfql/index/test_category_index.py
    graphistry/tests/compute/gfql/index/test_lazy_polars_index_2785.py
    graphistry/tests/compute/gfql/index/test_point_rows_indexed_edge_filter.py
    graphistry/tests/compute/gfql/test_rows_select_projection_pushdown.py
    graphistry/tests/compute/gfql/test_reentry_caller_graph_immutability.py
    graphistry/tests/compute/gfql/test_rewrite_param_discard.py
    # #1804 rows(alias_prefilters=...) native honouring: the polars params (and the typed
    # NIE decline) only ever run here
    graphistry/tests/compute/gfql/test_engine_polars_alias_prefilters.py
    # #1739 HAS_<Label> dup-id disambiguation on the grouped-aggregate fast path: the
    # polars params only ever run here
    graphistry/tests/compute/gfql/test_has_label_dup_id_fast_path.py
    graphistry/tests/compute/test_engine_coercion.py
    graphistry/tests/compute/test_lazy_frames.py
    graphistry/tests/compute/test_lazy_frames_behaviour.py
    graphistry/tests/compute/test_let_binding_contracts.py
    # index tests exercise the seeded-index hook in the polars hop entry (hop.py) — without
    # them the hook dominates the now-thin file and trips its per-file coverage floor
    graphistry/tests/compute/gfql/index/test_index.py
    # every cell is polars-only: the indexed-vs-scan EXISTS/NOT EXISTS agreement matrix
    graphistry/tests/compute/gfql/index/test_exists_pattern_index_agreement.py
    # engine-agnostic frame/series primitives (graphistry/Engine.py) — the polars branches of
    # these dispatch helpers are only measured when this lane covers graphistry (see cov widen below)
    graphistry/tests/test_engine_frame_helpers.py
    graphistry/tests/test_public_apis_do_not_mutate_inputs.py
    # callable filter rejection: the polars params only run here
    graphistry/tests/compute/test_callable_filter_rejection.py
    # indexed bindings relationship uniqueness: the polars params only run here
    graphistry/tests/compute/gfql/index/test_indexed_bindings_relationship_uniqueness.py
    # relationship-row aggregates vs a path oracle: the polars params only run here
    graphistry/tests/compute/gfql/cypher/test_relationship_row_aggregates.py
    # #2396 one-hop properties()/keys() scope: the polars params only run here
    graphistry/tests/compute/gfql/cypher/test_one_hop_properties_2396.py
    # #2780 OPTIONAL MATCH post-aggregate guard: the polars params only run here
    graphistry/tests/compute/gfql/cypher/test_optional_match_post_aggregate_2780.py
    # #2845 aggregates over an unmatched OPTIONAL MATCH: the polars params only run here
    graphistry/tests/compute/gfql/cypher/test_optional_null_row_aggregates_2845.py
    # #2846 WHERE on several MATCH clauses: the polars params only run here
    graphistry/tests/compute/gfql/cypher/test_multi_match_where_2846.py
    graphistry/tests/compute/gfql/test_string_predicate_na.py
    graphistry/tests/compute/gfql/test_call_filter_predicates_json.py
    graphistry/tests/compute/gfql/cypher/test_whole_node_group_keeps_columns.py
    graphistry/tests/compute/gfql/cypher/test_optional_match_whole_node_columns_3064.py
    graphistry/tests/compute/gfql/cypher/test_aggregate_return_order_2968.py
    graphistry/tests/compute/gfql/cypher/test_aggregate_named_like_property_2984.py
    # #2795 user columns ending in _x/_y: the polars params only run here
    graphistry/tests/compute/gfql/test_user_suffix_columns_2795.py
    # #2797 exact mixed numeric IDs: the module needs polars, so it only runs here
    graphistry/tests/compute/gfql/test_exact_mixed_numeric_id_2797.py
    # #2600 polars-gpu lane gate: the startup-probe tests collect on a Polars GPUEngine
    graphistry/tests/test_polars_gpu_lane_gate.py
    # bridge_polars_graph contract and the igraph/cuGraph methods on Polars-bound graphs
    graphistry/tests/test_bridge_polars_graph.py
    graphistry/tests/plugins/test_polars_graph_bridge.py
    graphistry/tests/layout/test_polars_layouts.py
    graphistry/tests/layout/modularity_weighted/test_modularity_weighted.py
    # These modules were added by WS1a and are otherwise collection-skipped when Polars
    # is absent from the core lane.
    graphistry/tests/compute/test_igraph_polars_amplification.py
    graphistry/tests/compute/test_igraph_polars_cypher_amplification.py
    graphistry/tests/compute/test_igraph_polars_graph_result.py
    graphistry/tests/layout/test_igraph_polars_layout_amplification.py
    # Plugin-SciPy adds Polars-specific PageRank coverage.
    # Result-order repeatability modules include Polars CPU/GPU cases.
    graphistry/tests/compute/gfql/test_result_order_repeatability.py
    graphistry/tests/compute/gfql/test_cudf_varlen_order_amplification.py
    graphistry/tests/compute/gfql/test_single_node_grouped.py
    graphistry/tests/compute/gfql/test_duplicate_edge_index_3338.py
)

# PARALLELISM. The py3.12 cell of this lane is the coverage cell and has repeatedly run out
# of its CI budget; xdist is the lever that does not require a workflow edit (pytest-xdist is
# already in the [test] extra, and test-gfql-core already runs `-n auto` under --cov, so
# coverage+xdist is an established combination in this repo).
#   * worker spec `auto` = os.cpu_count(): currently 2 on a standard GitHub-hosted
#     ubuntu-latest runner. It scales with the runner while avoiding a fixed worker count
#     that could oversubscribe smaller runners.
#   * --maxprocesses caps the count so a 24-core dev box does not fan out 24 polars processes
#     that then oversubscribe polars' own thread pool.
#   * --dist load (xdist's default) balances per test. `loadfile` was measured too: it is
#     bounded by the single largest module and only reaches 1.4x where `load` reaches 3.2x.
#     No test in this lane depends on execution order or on cross-test module state, and the
#     pass/skip node-id sets were compared serial-vs-parallel and are identical; POLARS_XDIST_DIST
#     is the escape hatch if a future order-dependent test needs `loadfile`/`loadscope`.
XDIST_ARGS=()
if [ "${POLARS_XDIST:-auto}" != "0" ]; then
    XDIST_ARGS=(
        -n "${POLARS_XDIST:-auto}"
        --maxprocesses "${POLARS_XDIST_MAX:-4}"
        --dist "${POLARS_XDIST_DIST:-load}"
    )
fi

COV_ARGS=()
if [ -n "${POLARS_COV:-}" ]; then
    COV_ARGS=(--cov=graphistry --cov-report=)
fi

python -B -m pytest -vv "${XDIST_ARGS[@]}" "${COV_ARGS[@]}" "${POLARS_TEST_FILES[@]}" "$@"

# cypher-lowering polars-parametrized cases (round ties, lower/upper, =~, numeric fns);
# appended into the same coverage data file when POLARS_COV=1 (CI audit reads it).
# Left SERIAL on purpose: it is one module and ~8s of the lane, so worker startup would eat
# the gain. Appending into the data file the xdist phase produced is verified — the merged
# result is line-for-line identical to running the whole script in one go.
COV_APPEND_ARGS=()
if [ -n "${POLARS_COV:-}" ]; then
    COV_APPEND_ARGS=(--cov=graphistry --cov-report= --cov-append)
fi
python -B -m pytest -vv "${COV_APPEND_ARGS[@]}" \
    graphistry/tests/compute/gfql/cypher/test_lowering.py -k polars
