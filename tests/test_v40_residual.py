import numpy as np
import pytest

from biohub_kaggle_stage2.v40_residual import (
    V40Graph,
    build_v40_overlay,
    match_v40_nodes_to_groups,
    require_v40_overlay_quality,
)


def test_v40_overlay_maps_nodes_and_edges_without_gt() -> None:
    arrays = {
        "group_t": np.asarray([0, 0, 1, 1], dtype=np.int16),
        "group_base_zyx": np.asarray(
            [[1, 2, 3], [5, 5, 5], [1, 3, 3], [5, 6, 5]],
            dtype=np.float32,
        ),
        "edge_index": np.asarray([[0, 2], [0, 3], [1, 2], [1, 3]], dtype=np.int32),
    }
    graph = V40Graph(
        node_ids=np.asarray([10, 11, 12, 13]),
        node_t=np.asarray([0, 0, 1, 1]),
        node_zyx=np.asarray(
            [[1, 2, 3], [5, 5, 5], [1, 3, 3], [5, 6, 5]],
            dtype=np.float32,
        ),
        edges=np.asarray([[10, 12], [11, 13]]),
    )
    overlay = build_v40_overlay(arrays, graph)
    assert overlay.audit["exact_overlay"] is True
    assert overlay.arrays["v40_edge_selected_mask"].tolist() == [
        True,
        False,
        False,
        True,
    ]
    require_v40_overlay_quality(overlay)


def test_v40_overlay_quality_gate_rejects_missing_candidate_edge() -> None:
    arrays = {
        "group_t": np.asarray([0, 1], dtype=np.int16),
        "group_base_zyx": np.asarray([[1, 2, 3], [1, 3, 3]], dtype=np.float32),
        "edge_index": np.empty((0, 2), dtype=np.int32),
    }
    graph = V40Graph(
        node_ids=np.asarray([10, 12]),
        node_t=np.asarray([0, 1]),
        node_zyx=np.asarray([[1, 2, 3], [1, 3, 3]], dtype=np.float32),
        edges=np.asarray([[10, 12]]),
    )
    overlay = build_v40_overlay(arrays, graph)
    assert overlay.audit["noncandidate_mapped_edges"] == 1
    assert overlay.audit["hidden_occupied_targets"] == 1
    assert overlay.arrays["v40_hidden_occupied_target_mask"].tolist() == [
        False,
        True,
    ]
    with pytest.raises(ValueError, match="not faithful enough"):
        require_v40_overlay_quality(overlay)


def test_sparse_matcher_prioritizes_cardinality_over_greedy_nearest() -> None:
    arrays = {
        "group_t": np.asarray([0, 0], dtype=np.int16),
        "group_base_zyx": np.asarray(
            [[0.0, 0.0, 0.0], [6.0 / 1.625, 0.0, 0.0]],
            dtype=np.float32,
        ),
    }
    graph = V40Graph(
        node_ids=np.asarray([10, 11]),
        node_t=np.asarray([0, 0]),
        node_zyx=np.asarray(
            [[5.8 / 1.625, 0.0, 0.0], [-6.5 / 1.625, 0.0, 0.0]],
            dtype=np.float32,
        ),
        edges=np.empty((0, 2), dtype=np.int64),
    )
    node_to_group, _, _ = match_v40_nodes_to_groups(arrays, graph)
    assert node_to_group.tolist() == [1, 0]
