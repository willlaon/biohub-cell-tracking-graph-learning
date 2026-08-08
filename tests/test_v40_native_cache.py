import numpy as np

from biohub_kaggle_stage0.stage0_core import GroundTruthGraph
import biohub_kaggle_stage2.v40_native_cache as native
from biohub_kaggle_stage2.v40_native_cache import (
    _direct_v40_overlay,
    _official_baseline_edge_counts,
    build_v40_native_labeled_cache,
    position_embedding_32,
)
from biohub_kaggle_stage2.v40_residual import V40Graph


def test_position_embedding_has_32_finite_features() -> None:
    embedding = position_embedding_32(
        np.asarray([0, 1, 2]),
        np.asarray([[0, 0, 0], [1, 2, 3], [2, 4, 6]], dtype=np.float32),
    )
    assert embedding.shape == (3, 32)
    assert np.isfinite(embedding).all()


def test_direct_overlay_preserves_exact_nodes_and_locks_hidden_target() -> None:
    graph = V40Graph(
        node_ids=np.asarray([10, 11, 12, 13]),
        node_t=np.asarray([0, 0, 1, 1]),
        node_zyx=np.zeros((4, 3), dtype=np.float32),
        edges=np.asarray([[10, 12], [11, 13]]),
    )
    overlay, audit = _direct_v40_overlay(
        {"edge_index": np.asarray([[0, 2]], dtype=np.int32)},
        graph,
    )
    assert overlay["v40_node_id"].tolist() == [10, 11, 12, 13]
    assert overlay["v40_edge_selected_mask"].tolist() == [True]
    assert overlay["v40_source_editable_mask"].tolist() == [
        True,
        False,
        True,
        True,
    ]
    assert overlay["v40_hidden_occupied_target_mask"].tolist() == [
        False,
        False,
        False,
        True,
    ]
    assert audit["node_match_fraction"] == 1.0
    assert audit["edge_representation_fraction"] == 0.5


def test_native_cache_uses_every_v40_node_and_attaches_gt(monkeypatch) -> None:
    graph = V40Graph(
        node_ids=np.asarray([10, 11, 12, 13]),
        node_t=np.asarray([0, 0, 1, 1]),
        node_zyx=np.asarray(
            [[0, 0, 0], [0, 20, 0], [0, 1, 0], [0, 21, 0]],
            dtype=np.float32,
        ),
        edges=np.asarray([[10, 12], [11, 13]]),
    )
    gt = GroundTruthGraph(
        node_ids=np.asarray([100, 101, 102, 103]),
        times=np.asarray([0, 0, 1, 1]),
        coordinates_zyx=graph.node_zyx.copy(),
        edges=np.asarray([[100, 102], [101, 103]]),
        estimated_number_of_nodes=4.0,
    )
    monkeypatch.setattr(native, "read_ground_truth", lambda _: gt)
    arrays, audit = build_v40_native_labeled_cache(
        graph,
        gt_path="unused.geff",
    )
    assert len(arrays["group_t"]) == 4
    assert arrays["v40_node_present_mask"].all()
    assert arrays["v40_edge_selected_mask"].sum() == 2
    assert arrays["edge_label"][arrays["v40_edge_selected_mask"]].tolist() == [
        1,
        1,
    ]
    assert arrays["official_v40_baseline_edge_tp"].item() == 2
    assert arrays["official_v40_baseline_edge_fp"].item() == 0
    assert arrays["official_v40_baseline_edge_fn"].item() == 0
    assert audit["gt_used_for_observation_features"] is False


def test_official_baseline_counts_include_frozen_and_missing_edges() -> None:
    graph = V40Graph(
        node_ids=np.asarray([10, 11, 12, 13, 14]),
        node_t=np.asarray([0, 0, 1, 1, 1]),
        node_zyx=np.zeros((5, 3), dtype=np.float32),
        edges=np.asarray([[10, 12], [11, 13], [10, 14]]),
    )
    counts = _official_baseline_edge_counts(
        graph,
        np.asarray([100, 101, 102, 103, 104]),
        np.asarray([[100, 102], [101, 103], [100, 104], [101, 102]]),
    )
    assert counts["official_v40_baseline_edge_tp"].item() == 3
    assert counts["official_v40_baseline_edge_fp"].item() == 0
    assert counts["official_v40_baseline_edge_fn"].item() == 1
