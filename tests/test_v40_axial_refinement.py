from __future__ import annotations

from collections import defaultdict

from biohub_kaggle_stage2.v40_axial_refinement import (
    TrackAxialConfig,
    axial_refine_output_graph,
)


def _node(node_id: int, t: int, z: float, **extra):
    return {
        "node_id": node_id,
        "t": t,
        "z": z,
        "y": 10.0,
        "x": 10.0,
        **extra,
    }


def _edge(source: int, target: int):
    return {"source_id": source, "target_id": target}


def _stats():
    return defaultdict(int)


def test_refines_strong_two_sided_axial_outlier():
    nodes = {
        0: _node(0, 0, 10.0),
        1: _node(1, 1, 14.0),
        2: _node(2, 2, 10.0),
    }
    stats = _stats()
    axial_refine_output_graph(
        nodes,
        [_edge(0, 1), _edge(1, 2)],
        stats,
        TrackAxialConfig(sparse_budget=1.0, dense_budget=1.0),
    )
    assert nodes[1]["z"] == 10.0
    assert nodes[1]["axial_offset_z"] == -4.0
    assert stats["axial_refine_shifted"] == 1


def test_keeps_linear_axial_motion_unchanged():
    nodes = {
        0: _node(0, 0, 10.0),
        1: _node(1, 1, 11.0),
        2: _node(2, 2, 12.0),
    }
    stats = _stats()
    axial_refine_output_graph(
        nodes,
        [_edge(0, 1), _edge(1, 2)],
        stats,
        TrackAxialConfig(sparse_budget=1.0, dense_budget=1.0),
    )
    assert nodes[1]["z"] == 11.0
    assert stats["axial_refine_shifted"] == 0


def test_skips_synthetic_gap_node():
    nodes = {
        0: _node(0, 0, 10.0),
        1: _node(1, 1, 14.0, gap_synthetic=1),
        2: _node(2, 2, 10.0),
    }
    stats = _stats()
    axial_refine_output_graph(
        nodes,
        [_edge(0, 1), _edge(1, 2)],
        stats,
        TrackAxialConfig(sparse_budget=1.0, dense_budget=1.0),
    )
    assert nodes[1]["z"] == 14.0
    assert stats["axial_refine_skipped_synthetic"] == 1


def test_protects_nodes_adjacent_to_division():
    nodes = {
        0: _node(0, 0, 10.0),
        1: _node(1, 1, 14.0),
        2: _node(2, 1, 10.0),
        3: _node(3, 2, 10.0),
    }
    stats = _stats()
    axial_refine_output_graph(
        nodes,
        [_edge(0, 1), _edge(0, 2), _edge(1, 3)],
        stats,
        TrackAxialConfig(sparse_budget=1.0, dense_budget=1.0),
    )
    assert nodes[1]["z"] == 14.0
    assert stats["axial_refine_shifted"] == 0
