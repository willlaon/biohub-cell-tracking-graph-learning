import numpy as np
import pytest

from biohub_kaggle_stage2.official_edge_oof import (
    compose_residual_v40_edges,
    official_oof_gate,
)
from biohub_kaggle_stage2.v40_residual import V40Graph


def test_compose_residual_edges_edits_only_requested_v40_sources() -> None:
    arrays = {
        "edge_index": np.asarray([[0, 2], [0, 3], [1, 2], [1, 3]]),
        "v40_node_id": np.asarray([10, 11, 12, 13]),
    }
    graph = V40Graph(
        node_ids=np.asarray([10, 11, 12, 13]),
        node_t=np.asarray([0, 0, 1, 1]),
        node_zyx=np.zeros((4, 3), dtype=np.float32),
        edges=np.asarray([[10, 12], [11, 13]]),
    )
    edges = compose_residual_v40_edges(
        arrays,
        graph,
        np.asarray([False, True, False, True]),
        np.asarray([0]),
    )
    assert {tuple(row) for row in edges.tolist()} == {(10, 13), (11, 13)}


def test_official_gate_requires_every_fold_to_improve() -> None:
    gate = official_oof_gate(
        [
            {
                "raw_edge_improvement": 0.002,
                "adjusted_edge_improvement": 0.001,
            },
            {
                "raw_edge_improvement": -0.001,
                "adjusted_edge_improvement": 0.001,
            },
        ]
    )
    assert gate["pass"] is False
    assert gate["ppo_initialization_allowed"] is False


def test_ppo_gate_threshold_is_not_rounded_display_score() -> None:
    gate = official_oof_gate(
        [
            {
                "raw_edge_improvement": 0.00009,
                "adjusted_edge_improvement": 0.0002,
            }
        ],
        minimum_raw_improvement=0.0001,
    )
    assert gate["pass"] is False


def test_v40_graph_rejects_duplicate_parent_targets() -> None:
    with pytest.raises(ValueError, match="single-parent"):
        V40Graph(
            node_ids=np.asarray([10, 11, 12]),
            node_t=np.asarray([0, 0, 1]),
            node_zyx=np.zeros((3, 3), dtype=np.float32),
            edges=np.asarray([[10, 12], [11, 12]]),
        )
