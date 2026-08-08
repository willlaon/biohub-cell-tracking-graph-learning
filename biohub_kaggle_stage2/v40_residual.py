"""Map frozen V40 output graphs onto grouped candidates without using GT."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching
from scipy.spatial import cKDTree


VOXEL_SIZE_UM_ZYX = np.asarray((1.625, 0.40625, 0.40625), dtype=np.float64)


@dataclass(frozen=True)
class V40Graph:
    node_ids: np.ndarray
    node_t: np.ndarray
    node_zyx: np.ndarray
    edges: np.ndarray

    def __post_init__(self) -> None:
        node_ids = np.asarray(self.node_ids).reshape(-1)
        node_t = np.asarray(self.node_t).reshape(-1)
        node_zyx = np.asarray(self.node_zyx).reshape(-1, 3)
        edges = np.asarray(self.edges).reshape(-1, 2)
        if not (len(node_ids) == len(node_t) == len(node_zyx)):
            raise ValueError("V40 node arrays have inconsistent lengths")
        if len(np.unique(node_ids)) != len(node_ids):
            raise ValueError("V40 node IDs must be unique")
        known_ids = set(int(value) for value in node_ids.tolist())
        dangling = [
            (int(source), int(target))
            for source, target in edges.tolist()
            if int(source) not in known_ids or int(target) not in known_ids
        ]
        if dangling:
            raise ValueError(f"V40 graph contains dangling edges: {dangling[:8]}")
        targets = np.asarray(edges, dtype=np.int64)[:, 1] if len(edges) else []
        if len(targets) != len(np.unique(targets)):
            raise ValueError("V40 graph violates the single-parent constraint")


@dataclass(frozen=True)
class V40Overlay:
    arrays: dict[str, np.ndarray]
    audit: dict[str, int | float | bool]


def _sparse_radius_assignment(
    group_um: np.ndarray,
    node_um: np.ndarray,
    radius_um: float,
) -> list[tuple[int, int, float]]:
    """Maximum-cardinality local assignment without a frame-wide dense matrix."""

    if len(group_um) == 0 or len(node_um) == 0:
        return []
    candidates = cKDTree(node_um).query_ball_point(
        group_um,
        r=radius_um,
    )
    row_indices: list[int] = []
    column_indices: list[int] = []
    costs: list[float] = []
    distance_by_pair: dict[tuple[int, int], float] = {}
    for group, options in enumerate(candidates):
        option_array = np.asarray(options, dtype=np.int32)
        if len(option_array):
            local_distance = np.linalg.norm(
                node_um[option_array] - group_um[group],
                axis=1,
            )
            for node, distance in zip(
                option_array.tolist(),
                local_distance.tolist(),
            ):
                if float(distance) > radius_um:
                    continue
                row_indices.append(group)
                column_indices.append(int(node))
                costs.append(1.0 + float(distance))
                distance_by_pair[(group, int(node))] = float(distance)

    # A private dummy target makes every row matchable. Its cost is larger
    # than the maximum possible sum of all real-edge costs, so minimizing the
    # sparse assignment first maximizes cardinality and then minimizes distance.
    dummy_cost = (len(group_um) + 1) * (radius_um + 1.0) + 1.0
    for group in range(len(group_um)):
        row_indices.append(group)
        column_indices.append(len(node_um) + group)
        costs.append(dummy_cost)
    matrix = coo_matrix(
        (
            np.asarray(costs, dtype=np.float64),
            (
                np.asarray(row_indices, dtype=np.int32),
                np.asarray(column_indices, dtype=np.int32),
            ),
        ),
        shape=(len(group_um), len(node_um) + len(group_um)),
    ).tocsr()
    rows, columns = min_weight_full_bipartite_matching(matrix)
    matches: list[tuple[int, int, float]] = []
    for group, node in zip(rows.tolist(), columns.tolist()):
        distance = distance_by_pair.get((int(group), int(node)))
        if distance is not None:
            matches.append((int(group), int(node), float(distance)))
    return matches


def match_v40_nodes_to_groups(
    arrays: Mapping[str, np.ndarray],
    graph: V40Graph,
    *,
    radius_um: float = 7.0,
    voxel_size_um_zyx: np.ndarray = VOXEL_SIZE_UM_ZYX,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cardinality-first one-to-one matching independently at every frame."""

    if radius_um <= 0:
        raise ValueError("radius_um must be positive")
    group_t = np.asarray(arrays["group_t"], dtype=np.int32).reshape(-1)
    group_zyx = np.asarray(arrays["group_base_zyx"], dtype=np.float64).reshape(-1, 3)
    node_ids = np.asarray(graph.node_ids, dtype=np.int64).reshape(-1)
    node_t = np.asarray(graph.node_t, dtype=np.int32).reshape(-1)
    node_zyx = np.asarray(graph.node_zyx, dtype=np.float64).reshape(-1, 3)
    scale = np.asarray(voxel_size_um_zyx, dtype=np.float64).reshape(3)

    node_to_group = np.full(len(node_ids), -1, dtype=np.int32)
    group_to_node_id = np.full(len(group_t), -1, dtype=np.int64)
    group_distance_um = np.full(len(group_t), np.nan, dtype=np.float32)
    common_times = np.intersect1d(np.unique(group_t), np.unique(node_t))
    for time in common_times.tolist():
        groups = np.flatnonzero(group_t == time)
        nodes = np.flatnonzero(node_t == time)
        local_matches = _sparse_radius_assignment(
            group_zyx[groups] * scale,
            node_zyx[nodes] * scale,
            radius_um,
        )
        for group_row, node_column, distance in local_matches:
            group = int(groups[group_row])
            node = int(nodes[node_column])
            node_to_group[node] = group
            group_to_node_id[group] = int(node_ids[node])
            group_distance_um[group] = float(distance)
    return node_to_group, group_to_node_id, group_distance_um


def build_v40_overlay(
    arrays: Mapping[str, np.ndarray],
    graph: V40Graph,
    *,
    radius_um: float = 7.0,
) -> V40Overlay:
    """Represent the exact V40 graph as baseline masks over candidate groups."""

    edge_index = np.asarray(arrays["edge_index"], dtype=np.int32).reshape(-1, 2)
    node_to_group, group_to_node_id, group_distance = match_v40_nodes_to_groups(
        arrays,
        graph,
        radius_um=radius_um,
    )
    node_ids = np.asarray(graph.node_ids, dtype=np.int64).reshape(-1)
    node_position = {
        int(node_id): index for index, node_id in enumerate(node_ids.tolist())
    }
    candidate_lookup = {
        (int(source), int(target)): index
        for index, (source, target) in enumerate(edge_index.tolist())
    }

    selected = np.zeros(len(edge_index), dtype=bool)
    unsafe_source = np.zeros(len(group_to_node_id), dtype=bool)
    hidden_occupied_target = np.zeros(len(group_to_node_id), dtype=bool)
    mapped_edges: list[tuple[int, int]] = []
    unmapped_node_edges: list[tuple[int, int]] = []
    noncandidate_edges: list[tuple[int, int]] = []
    for source_id, target_id in np.asarray(graph.edges, dtype=np.int64).reshape(-1, 2):
        source_group = int(node_to_group[node_position[int(source_id)]])
        target_group = int(node_to_group[node_position[int(target_id)]])
        if source_group < 0 or target_group < 0:
            unmapped_node_edges.append((int(source_id), int(target_id)))
            if source_group >= 0:
                unsafe_source[source_group] = True
            if target_group >= 0:
                hidden_occupied_target[target_group] = True
            continue
        pair = (source_group, target_group)
        mapped_edges.append(pair)
        candidate = candidate_lookup.get(pair)
        if candidate is None:
            noncandidate_edges.append(pair)
            unsafe_source[source_group] = True
            hidden_occupied_target[target_group] = True
        else:
            selected[candidate] = True

    graph_edge_count = int(len(np.asarray(graph.edges).reshape(-1, 2)))
    represented_edges = int(selected.sum())
    matched_nodes = int((node_to_group >= 0).sum())
    source_node_ids = {
        int(source)
        for source, _ in np.asarray(graph.edges, dtype=np.int64).reshape(-1, 2)
    }
    mapped_source_groups = {
        int(node_to_group[node_position[source]])
        for source in source_node_ids
        if int(node_to_group[node_position[source]]) >= 0
    }
    safe_source_groups = {
        group for group in mapped_source_groups if not unsafe_source[group]
    }
    safe_source_fraction = len(safe_source_groups) / max(len(source_node_ids), 1)
    audit: dict[str, int | float | bool] = {
        "v40_nodes": int(len(node_ids)),
        "matched_v40_nodes": matched_nodes,
        "unmatched_v40_nodes": int(len(node_ids) - matched_nodes),
        "node_match_fraction": matched_nodes / max(len(node_ids), 1),
        "candidate_groups": int(len(group_to_node_id)),
        "v40_edges": graph_edge_count,
        "mapped_endpoint_edges": int(len(mapped_edges)),
        "unmapped_endpoint_edges": int(len(unmapped_node_edges)),
        "noncandidate_mapped_edges": int(len(noncandidate_edges)),
        "hidden_occupied_targets": int(hidden_occupied_target.sum()),
        "represented_v40_edges": represented_edges,
        "edge_representation_fraction": represented_edges / max(graph_edge_count, 1),
        "v40_source_nodes": int(len(source_node_ids)),
        "safe_editable_v40_sources": int(len(safe_source_groups)),
        "safe_editable_source_fraction": safe_source_fraction,
        "exact_overlay": (
            matched_nodes == len(node_ids)
            and represented_edges == graph_edge_count
        ),
    }
    overlay_arrays = {
        "v40_node_present_mask": group_to_node_id >= 0,
        "v40_node_id": group_to_node_id,
        "v40_match_distance_um": group_distance,
        "v40_edge_selected_mask": selected,
        "v40_source_editable_mask": (
            (group_to_node_id >= 0) & ~unsafe_source
        ),
        "v40_hidden_occupied_target_mask": hidden_occupied_target,
        "v40_unmapped_node_edges": np.asarray(
            unmapped_node_edges,
            dtype=np.int64,
        ).reshape(-1, 2),
        "v40_noncandidate_group_edges": np.asarray(
            noncandidate_edges,
            dtype=np.int32,
        ).reshape(-1, 2),
    }
    return V40Overlay(arrays=overlay_arrays, audit=audit)


def require_v40_overlay_quality(
    overlay: V40Overlay,
    *,
    minimum_node_fraction: float = 0.99,
    minimum_edge_fraction: float = 0.95,
    minimum_safe_source_fraction: float = 0.99,
) -> None:
    """Fail closed before training on a poorly aligned residual baseline."""

    if (
        not 0 <= minimum_node_fraction <= 1
        or not 0 <= minimum_edge_fraction <= 1
        or not 0 <= minimum_safe_source_fraction <= 1
    ):
        raise ValueError("Overlay quality thresholds must lie in [0, 1]")
    node_fraction = float(overlay.audit["node_match_fraction"])
    edge_fraction = float(overlay.audit["edge_representation_fraction"])
    safe_source_fraction = float(
        overlay.audit["safe_editable_source_fraction"]
    )
    if (
        node_fraction < minimum_node_fraction
        or edge_fraction < minimum_edge_fraction
        or safe_source_fraction < minimum_safe_source_fraction
    ):
        raise ValueError(
            "V40 overlay is not faithful enough for residual learning: "
            f"nodes={node_fraction:.5f}, edges={edge_fraction:.5f}, "
            f"safe_sources={safe_source_fraction:.5f}"
        )


__all__ = [
    "V40Graph",
    "V40Overlay",
    "build_v40_overlay",
    "match_v40_nodes_to_groups",
    "require_v40_overlay_quality",
]
