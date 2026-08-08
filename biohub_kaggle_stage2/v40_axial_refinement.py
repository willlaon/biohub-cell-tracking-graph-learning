"""Conservative output-level axial refinement for the Biohub V40 graph.

The V40 tracker already supplies a legal lineage graph.  This module keeps
that topology fixed and selects at most one Z offset for eligible observed
nodes using two-sided linear-track context.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, MutableMapping, Sequence

import numpy as np


@dataclass(frozen=True)
class TrackAxialConfig:
    enabled: bool = True
    sparse_budget: float = 0.30
    dense_budget: float = 0.15
    sparse_offsets: tuple[float, ...] = (-2.0, 0.0, 2.0)
    dense_offsets: tuple[float, ...] = tuple(float(value) for value in range(-4, 5))
    voxel_z_um: float = 1.625
    minimum_gain_um: float = 1.0
    maximum_direction_disagreement_z: float = 2.0
    skip_synthetic: bool = True
    protect_division_neighbours: bool = True

    def __post_init__(self) -> None:
        if not 0.0 <= self.dense_budget <= self.sparse_budget <= 1.0:
            raise ValueError("Expected 0 <= dense_budget <= sparse_budget <= 1")
        if self.voxel_z_um <= 0 or self.minimum_gain_um < 0:
            raise ValueError("Invalid physical axial configuration")
        if self.maximum_direction_disagreement_z < 0:
            raise ValueError("maximum_direction_disagreement_z must be non-negative")
        sparse = np.asarray(self.sparse_offsets, dtype=np.float64)
        dense = np.asarray(self.dense_offsets, dtype=np.float64)
        if len(np.unique(sparse)) != len(sparse) or len(np.unique(dense)) != len(dense):
            raise ValueError("Axial offsets must be unique")
        if not np.any(np.isclose(sparse, 0.0)) or not np.any(np.isclose(dense, 0.0)):
            raise ValueError("Both offset banks must include zero")
        if not set(sparse.tolist()).issubset(set(dense.tolist())):
            raise ValueError("sparse_offsets must be a subset of dense_offsets")


# NOTEBOOK_INLINE_START
def _v40_axial_best_offset(
    current_z: float,
    predicted_z: float,
    offsets: Sequence[float],
    voxel_z_um: float,
) -> tuple[float, float]:
    """Return the deterministic best offset and residual improvement in um."""

    candidates = np.asarray(offsets, dtype=np.float64)
    residuals = np.abs(current_z + candidates - predicted_z) * float(voxel_z_um)
    order = np.lexsort((np.abs(candidates), residuals))
    best_index = int(order[0])
    baseline = abs(current_z - predicted_z) * float(voxel_z_um)
    return float(candidates[best_index]), float(baseline - residuals[best_index])


def _v40_axial_budget_mask(
    node_ids: Sequence[int],
    priority: Mapping[int, tuple[float, ...]],
    fraction: float,
) -> set[int]:
    """Select a deterministic global fraction without consulting annotations."""

    if not node_ids or fraction <= 0:
        return set()
    count = min(len(node_ids), int(np.ceil(float(fraction) * len(node_ids))))
    ranked = sorted(
        (int(node_id) for node_id in node_ids),
        key=lambda node_id: (*priority[node_id], -node_id),
        reverse=True,
    )
    return set(ranked[:count])


def axial_refine_output_graph(
    nodes_by_id: MutableMapping[int, MutableMapping[str, object]],
    edges: Sequence[Mapping[str, object]],
    stats: MutableMapping[str, int],
    config: TrackAxialConfig,
) -> MutableMapping[int, MutableMapping[str, object]]:
    """Choose one conservative Z correction per eligible linear-track node."""

    if not config.enabled or not edges:
        return nodes_by_id

    predecessors: dict[int, list[int]] = {}
    successors: dict[int, list[int]] = {}
    for edge in edges:
        source_id = int(edge["source_id"])
        target_id = int(edge["target_id"])
        source = nodes_by_id.get(source_id)
        target = nodes_by_id.get(target_id)
        if source is None or target is None:
            continue
        if int(target["t"]) != int(source["t"]) + 1:
            continue
        successors.setdefault(source_id, []).append(target_id)
        predecessors.setdefault(target_id, []).append(source_id)

    eligible: list[int] = []
    priority: dict[int, tuple[float, ...]] = {}
    diagnostics: dict[int, dict[str, float]] = {}
    sparse_offsets = tuple(float(value) for value in config.sparse_offsets)
    dense_offsets = tuple(float(value) for value in config.dense_offsets)

    for node_id, node in nodes_by_id.items():
        node_id = int(node_id)
        if config.skip_synthetic and int(node.get("gap_synthetic", 0)) == 1:
            stats["axial_refine_skipped_synthetic"] += 1
            continue
        previous_ids = predecessors.get(node_id, [])
        next_ids = successors.get(node_id, [])
        if len(previous_ids) != 1 or len(next_ids) != 1:
            stats["axial_refine_skipped_context"] += 1
            continue

        previous_id = int(previous_ids[0])
        next_id = int(next_ids[0])
        if config.protect_division_neighbours and (
            len(successors.get(previous_id, [])) != 1
            or len(predecessors.get(next_id, [])) != 1
            or len(successors.get(node_id, [])) != 1
            or len(predecessors.get(node_id, [])) != 1
        ):
            stats["axial_refine_skipped_division"] += 1
            continue

        previous = nodes_by_id[previous_id]
        following = nodes_by_id[next_id]
        if (
            int(previous["t"]) + 1 != int(node["t"])
            or int(node["t"]) + 1 != int(following["t"])
        ):
            stats["axial_refine_skipped_context"] += 1
            continue

        current_z = float(node["z"])
        previous_z = float(previous["z"])
        following_z = float(following["z"])
        predicted_z = 0.5 * (previous_z + following_z)
        sparse_offset, sparse_gain = _v40_axial_best_offset(
            current_z,
            predicted_z,
            sparse_offsets,
            config.voxel_z_um,
        )
        dense_offset, dense_gain = _v40_axial_best_offset(
            current_z,
            predicted_z,
            dense_offsets,
            config.voxel_z_um,
        )
        previous_offset, _ = _v40_axial_best_offset(
            current_z,
            previous_z,
            dense_offsets,
            config.voxel_z_um,
        )
        next_offset, _ = _v40_axial_best_offset(
            current_z,
            following_z,
            dense_offsets,
            config.voxel_z_um,
        )
        disagreement = abs(previous_offset - next_offset)
        baseline_residual = abs(current_z - predicted_z) * config.voxel_z_um

        diagnostics[node_id] = {
            "sparse_offset": sparse_offset,
            "sparse_gain": sparse_gain,
            "dense_offset": dense_offset,
            "dense_gain": dense_gain,
            "disagreement": disagreement,
            "baseline_residual": baseline_residual,
        }
        priority[node_id] = (
            float(abs(sparse_offset) > 0),
            sparse_gain,
            baseline_residual,
            -disagreement,
        )
        eligible.append(node_id)

    stats["axial_refine_candidates"] += len(eligible)
    sparse_selected = _v40_axial_budget_mask(
        eligible,
        priority,
        config.sparse_budget,
    )
    dense_selected = _v40_axial_budget_mask(
        eligible,
        priority,
        config.dense_budget,
    )
    stats["axial_refine_sparse_budget"] += len(sparse_selected)
    stats["axial_refine_dense_budget"] += len(dense_selected)

    for node_id in sorted(sparse_selected):
        info = diagnostics[node_id]
        use_dense = node_id in dense_selected
        offset = info["dense_offset"] if use_dense else info["sparse_offset"]
        gain = info["dense_gain"] if use_dense else info["sparse_gain"]
        if np.isclose(offset, 0.0):
            stats["axial_refine_kept_zero"] += 1
            continue
        if gain < config.minimum_gain_um:
            stats["axial_refine_rejected_gain"] += 1
            continue
        if info["disagreement"] > config.maximum_direction_disagreement_z:
            stats["axial_refine_rejected_disagreement"] += 1
            continue

        node = nodes_by_id[node_id]
        node["z"] = float(node["z"]) + float(offset)
        node["axial_refined"] = 1
        node["axial_offset_z"] = float(offset)
        stats["axial_refine_shifted"] += 1
        stats[
            "axial_refine_shifted_dense"
            if use_dense
            else "axial_refine_shifted_sparse"
        ] += 1

    return nodes_by_id
# NOTEBOOK_INLINE_END


__all__ = [
    "TrackAxialConfig",
    "axial_refine_output_graph",
]
