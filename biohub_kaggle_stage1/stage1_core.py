"""Pure NumPy/SciPy graph-cache utilities for Biohub Stage 1.

The official scorer matches predicted and GT nodes independently at every
frame with a 7 um physical-distance threshold and an optimal one-to-one
assignment. Tracking candidates use a wider 15 um gate so that valid motion
and division edges are not removed before the learned policy sees them.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


VOXEL_SIZE_UM_ZYX = np.asarray((1.625, 0.40625, 0.40625), dtype=np.float32)
MATCH_RADIUS_UM = 7.0
CANDIDATE_RADIUS_UM = 15.0
CANDIDATE_TOPK = 4
CANDIDATE_TIERS_UM = (7.0, 12.0, 15.0)


@dataclass(frozen=True)
class CandidateTable:
    """Adjacent-frame candidate edges indexed into the node arrays."""

    source: np.ndarray
    target: np.ndarray
    distance_um: np.ndarray
    distance_tier: np.ndarray

    def __len__(self) -> int:
        return int(len(self.source))

    @property
    def pairs(self) -> np.ndarray:
        if not len(self):
            return np.empty((0, 2), dtype=np.int32)
        return np.column_stack((self.source, self.target)).astype(np.int32, copy=False)


def _as_1d(array: np.ndarray, name: str, dtype: np.dtype | None = None) -> np.ndarray:
    value = np.asarray(array, dtype=dtype)
    if value.ndim == 2 and value.shape[1] == 1:
        value = value[:, 0]
    if value.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    return value


def _as_coords(array: np.ndarray, name: str) -> np.ndarray:
    value = np.asarray(array, dtype=np.float32)
    if value.ndim != 2 or value.shape[1] != 3:
        raise ValueError(f"{name} must have shape (N, 3), got {value.shape}")
    return value


def optimal_frame_matching(
    predicted_zyx_voxel: np.ndarray,
    gt_zyx_voxel: np.ndarray,
    *,
    voxel_size_um_zyx: np.ndarray = VOXEL_SIZE_UM_ZYX,
    max_distance_um: float = MATCH_RADIUS_UM,
) -> tuple[np.ndarray, np.ndarray]:
    """Match one frame exactly like tracksdata ``DistanceMatching(optimal=True)``.

    The assignment maximizes ``1 / (1 + physical_distance)`` over all pairs at
    or below ``max_distance_um``. Invalid assignments are removed afterwards.
    Returned indices address the GT array; unmatched predictions contain -1.
    """

    predicted = _as_coords(predicted_zyx_voxel, "predicted_zyx_voxel")
    gt = _as_coords(gt_zyx_voxel, "gt_zyx_voxel")
    scale = np.asarray(voxel_size_um_zyx, dtype=np.float64).reshape(3)
    if max_distance_um <= 0:
        raise ValueError("max_distance_um must be positive")

    matched_gt = np.full(len(predicted), -1, dtype=np.int64)
    matched_distance = np.full(len(predicted), np.nan, dtype=np.float32)
    if len(predicted) == 0 or len(gt) == 0:
        return matched_gt, matched_distance

    distances = cdist(predicted * scale, gt * scale)
    allowed = distances <= float(max_distance_um)
    weights = np.zeros_like(distances, dtype=np.float64)
    weights[allowed] = 1.0 / (1.0 + distances[allowed])

    pred_rows, gt_cols = linear_sum_assignment(weights, maximize=True)
    valid = allowed[pred_rows, gt_cols]
    pred_rows = pred_rows[valid]
    gt_cols = gt_cols[valid]
    matched_gt[pred_rows] = gt_cols
    matched_distance[pred_rows] = distances[pred_rows, gt_cols].astype(np.float32)
    return matched_gt, matched_distance


def match_detections_by_time(
    node_times: np.ndarray,
    node_zyx_voxel: np.ndarray,
    gt_node_ids: np.ndarray,
    gt_times: np.ndarray,
    gt_zyx_voxel: np.ndarray,
    *,
    voxel_size_um_zyx: np.ndarray = VOXEL_SIZE_UM_ZYX,
    max_distance_um: float = MATCH_RADIUS_UM,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply official one-to-one matching independently at every time point."""

    times = _as_1d(node_times, "node_times", np.int32)
    coords = _as_coords(node_zyx_voxel, "node_zyx_voxel")
    ids_gt = _as_1d(gt_node_ids, "gt_node_ids", np.int64)
    times_gt = _as_1d(gt_times, "gt_times", np.int32)
    coords_gt = _as_coords(gt_zyx_voxel, "gt_zyx_voxel")
    if len(times) != len(coords):
        raise ValueError("node_times and node_zyx_voxel length mismatch")
    if not (len(ids_gt) == len(times_gt) == len(coords_gt)):
        raise ValueError("GT node arrays have inconsistent lengths")

    matched_ids = np.full(len(times), -1, dtype=np.int64)
    matched_distance = np.full(len(times), np.nan, dtype=np.float32)
    for time in np.intersect1d(np.unique(times), np.unique(times_gt)):
        pred_index = np.flatnonzero(times == time)
        gt_index = np.flatnonzero(times_gt == time)
        local_match, local_distance = optimal_frame_matching(
            coords[pred_index],
            coords_gt[gt_index],
            voxel_size_um_zyx=voxel_size_um_zyx,
            max_distance_um=max_distance_um,
        )
        valid = local_match >= 0
        matched_ids[pred_index[valid]] = ids_gt[gt_index[local_match[valid]]]
        matched_distance[pred_index] = local_distance
    return matched_ids, matched_distance


def _nearest_options(distances: np.ndarray, indices: np.ndarray, topk: int) -> np.ndarray:
    """Return deterministic nearest options, breaking equal distances by index."""

    if len(indices) == 0:
        return indices
    order = np.lexsort((indices, distances[indices]))
    return indices[order[:topk]]


def build_geometric_candidates(
    node_times: np.ndarray,
    node_zyx_voxel: np.ndarray,
    *,
    radius_um: float = CANDIDATE_RADIUS_UM,
    topk: int = CANDIDATE_TOPK,
    voxel_size_um_zyx: np.ndarray = VOXEL_SIZE_UM_ZYX,
    tiers_um: tuple[float, ...] = CANDIDATE_TIERS_UM,
) -> CandidateTable:
    """Build the union of child-Top-K and parent-Top-K adjacent candidates."""

    times = _as_1d(node_times, "node_times", np.int32)
    coords = _as_coords(node_zyx_voxel, "node_zyx_voxel")
    scale = np.asarray(voxel_size_um_zyx, dtype=np.float64).reshape(3)
    if len(times) != len(coords):
        raise ValueError("node_times and node_zyx_voxel length mismatch")
    if radius_um <= 0:
        raise ValueError("radius_um must be positive")
    if topk < 1:
        raise ValueError("topk must be at least one")
    if not tiers_um or any(b <= a for a, b in zip(tiers_um, tiers_um[1:])):
        raise ValueError("tiers_um must be strictly increasing")
    if radius_um > tiers_um[-1] + 1e-6:
        raise ValueError("tiers_um must cover radius_um")

    candidates: dict[tuple[int, int], float] = {}
    for time in sorted(int(value) for value in np.unique(times)):
        source_index = np.flatnonzero(times == time)
        target_index = np.flatnonzero(times == time + 1)
        if len(source_index) == 0 or len(target_index) == 0:
            continue

        source_um = coords[source_index] * scale
        target_um = coords[target_index] * scale
        distances = cdist(source_um, target_um)
        allowed = distances <= float(radius_um)

        for local_source, source in enumerate(source_index):
            options = np.flatnonzero(allowed[local_source])
            chosen = _nearest_options(distances[local_source], options, topk)
            for local_target in chosen:
                target = int(target_index[local_target])
                candidates[(int(source), target)] = float(distances[local_source, local_target])

        for local_target, target in enumerate(target_index):
            options = np.flatnonzero(allowed[:, local_target])
            chosen = _nearest_options(distances[:, local_target], options, topk)
            for local_source in chosen:
                source = int(source_index[local_source])
                candidates[(source, int(target))] = float(distances[local_source, local_target])

    if not candidates:
        empty_i = np.empty(0, dtype=np.int32)
        return CandidateTable(empty_i, empty_i.copy(), np.empty(0, np.float32), np.empty(0, np.uint8))

    ordered = sorted(candidates)
    source = np.asarray([pair[0] for pair in ordered], dtype=np.int32)
    target = np.asarray([pair[1] for pair in ordered], dtype=np.int32)
    distance = np.asarray([candidates[pair] for pair in ordered], dtype=np.float32)
    tier = np.searchsorted(np.asarray(tiers_um), distance, side="left").astype(np.uint8)
    return CandidateTable(source, target, distance, tier)


def _edge_set(edges: np.ndarray | Iterable[tuple[int, int]]) -> set[tuple[int, int]]:
    value = np.asarray(list(edges) if not isinstance(edges, np.ndarray) else edges, dtype=np.int64)
    if value.size == 0:
        return set()
    value = value.reshape(-1, 2)
    return {(int(source), int(target)) for source, target in value.tolist()}


def label_candidates_from_sparse_gt(
    candidates: CandidateTable,
    matched_gt_ids: np.ndarray,
    gt_edges: np.ndarray | Iterable[tuple[int, int]],
) -> tuple[np.ndarray, np.ndarray, set[tuple[int, int]]]:
    """Create positive/negative/unknown labels using the source baseline mask.

    A detection row or column is supervised only when a matched positive edge
    proves that the relevant annotated transition is visible. Candidate labels
    are 1 for a matched GT edge, 0 for a known competing edge, and -1 for an
    unknown relation that must not enter BC/BCE losses.
    """

    matched = _as_1d(matched_gt_ids, "matched_gt_ids", np.int64)
    gt_edge_set = _edge_set(gt_edges)
    positive_pairs: set[tuple[int, int]] = set()
    matched_node_by_gt = {int(gt_id): index for index, gt_id in enumerate(matched) if gt_id >= 0}
    for gt_source, gt_target in gt_edge_set:
        if gt_source in matched_node_by_gt and gt_target in matched_node_by_gt:
            positive_pairs.add((matched_node_by_gt[gt_source], matched_node_by_gt[gt_target]))

    active_sources = {source for source, _ in positive_pairs}
    active_targets = {target for _, target in positive_pairs}
    labels = np.full(len(candidates), -1, dtype=np.int8)
    known = np.zeros(len(candidates), dtype=bool)
    for index, (source, target) in enumerate(candidates.pairs.tolist()):
        pair = (int(source), int(target))
        if source in active_sources or target in active_targets:
            known[index] = True
            labels[index] = 1 if pair in positive_pairs else 0
    return labels, known, positive_pairs


def _adjacent_gt_edges(
    gt_node_ids: np.ndarray,
    gt_times: np.ndarray,
    gt_edges: np.ndarray | Iterable[tuple[int, int]],
) -> set[tuple[int, int]]:
    ids = _as_1d(gt_node_ids, "gt_node_ids", np.int64)
    times = _as_1d(gt_times, "gt_times", np.int32)
    node_time = {int(node_id): int(time) for node_id, time in zip(ids, times)}
    return {
        pair
        for pair in _edge_set(gt_edges)
        if pair[0] in node_time
        and pair[1] in node_time
        and node_time[pair[1]] - node_time[pair[0]] == 1
    }


def compute_cache_audit(
    candidates: CandidateTable,
    matched_gt_ids: np.ndarray,
    gt_node_ids: np.ndarray,
    gt_times: np.ndarray,
    gt_edges: np.ndarray | Iterable[tuple[int, int]],
) -> dict[str, int | float]:
    """Measure detector and candidate oracle recall against sparse GT."""

    matched = _as_1d(matched_gt_ids, "matched_gt_ids", np.int64)
    ids_gt = _as_1d(gt_node_ids, "gt_node_ids", np.int64)
    known_edges = _adjacent_gt_edges(ids_gt, gt_times, gt_edges)
    pred_by_gt = {int(gt_id): index for index, gt_id in enumerate(matched) if gt_id >= 0}
    candidate_pairs = {tuple(pair) for pair in candidates.pairs.tolist()}

    recoverable_edges = {
        edge for edge in known_edges if edge[0] in pred_by_gt and edge[1] in pred_by_gt
    }
    covered_edges = {
        edge
        for edge in recoverable_edges
        if (pred_by_gt[edge[0]], pred_by_gt[edge[1]]) in candidate_pairs
    }

    children: dict[int, set[int]] = {}
    for source, target in known_edges:
        children.setdefault(source, set()).add(target)
    divisions = {source: targets for source, targets in children.items() if len(targets) >= 2}
    recoverable_divisions = {
        source: targets
        for source, targets in divisions.items()
        if source in pred_by_gt and all(target in pred_by_gt for target in targets)
    }
    covered_divisions = {
        source
        for source, targets in recoverable_divisions.items()
        if all((pred_by_gt[source], pred_by_gt[target]) in candidate_pairs for target in targets)
    }

    def ratio(numerator: int, denominator: int) -> float:
        return float(numerator / denominator) if denominator else float("nan")

    matched_unique = len({int(value) for value in matched if value >= 0})
    return {
        "predicted_nodes": int(len(matched)),
        "gt_nodes": int(len(ids_gt)),
        "matched_gt_nodes": int(matched_unique),
        "node_recall": ratio(matched_unique, len(ids_gt)),
        "candidate_edges": int(len(candidates)),
        "gt_adjacent_edges": int(len(known_edges)),
        "recoverable_gt_edges": int(len(recoverable_edges)),
        "covered_gt_edges": int(len(covered_edges)),
        "recoverable_edge_recall": ratio(len(recoverable_edges), len(known_edges)),
        "candidate_edge_recall": ratio(len(covered_edges), len(known_edges)),
        "conditional_candidate_edge_recall": ratio(len(covered_edges), len(recoverable_edges)),
        "gt_divisions": int(len(divisions)),
        "recoverable_gt_divisions": int(len(recoverable_divisions)),
        "covered_gt_divisions": int(len(covered_divisions)),
        "recoverable_division_recall": ratio(len(recoverable_divisions), len(divisions)),
        "candidate_division_recall": ratio(len(covered_divisions), len(divisions)),
        "conditional_candidate_division_recall": ratio(
            len(covered_divisions), len(recoverable_divisions)
        ),
    }


def validate_cache_arrays(arrays: Mapping[str, np.ndarray]) -> None:
    """Reject malformed caches before they are used by BC or PPO."""

    required = {
        "node_t",
        "node_zyx",
        "node_score",
        "node_feature",
        "node_gt_id",
        "node_match_distance_um",
        "edge_index",
        "edge_distance_um",
        "edge_distance_tier",
        "edge_model_prob",
        "edge_label",
        "edge_known_mask",
    }
    missing = sorted(required.difference(arrays))
    if missing:
        raise ValueError(f"Missing cache arrays: {missing}")

    node_t = _as_1d(arrays["node_t"], "node_t", np.int32)
    node_zyx = _as_coords(arrays["node_zyx"], "node_zyx")
    n_nodes = len(node_t)
    for key in ("node_score", "node_gt_id", "node_match_distance_um"):
        if len(np.asarray(arrays[key]).reshape(-1)) != n_nodes:
            raise ValueError(f"{key} length does not match node count")
    node_feature = np.asarray(arrays["node_feature"])
    if node_feature.ndim != 2 or node_feature.shape[0] != n_nodes:
        raise ValueError("node_feature must have shape (N, F)")

    edge_index = np.asarray(arrays["edge_index"], dtype=np.int64)
    if edge_index.size == 0:
        edge_index = edge_index.reshape(0, 2)
    if edge_index.ndim != 2 or edge_index.shape[1] != 2:
        raise ValueError("edge_index must have shape (E, 2)")
    n_edges = len(edge_index)
    for key in (
        "edge_distance_um",
        "edge_distance_tier",
        "edge_model_prob",
        "edge_label",
        "edge_known_mask",
    ):
        if len(np.asarray(arrays[key]).reshape(-1)) != n_edges:
            raise ValueError(f"{key} length does not match edge count")
    if n_edges:
        if edge_index.min() < 0 or edge_index.max() >= n_nodes:
            raise ValueError("edge_index contains an invalid node index")
        if not np.all(node_t[edge_index[:, 1]] - node_t[edge_index[:, 0]] == 1):
            raise ValueError("Every candidate must connect t to t+1")
        if np.any(np.asarray(arrays["edge_distance_um"]) > CANDIDATE_RADIUS_UM + 1e-3):
            raise ValueError("Candidate exceeds the configured 15 um gate")

    labels = np.asarray(arrays["edge_label"], dtype=np.int8).reshape(-1)
    known = np.asarray(arrays["edge_known_mask"], dtype=bool).reshape(-1)
    if not np.isin(labels, (-1, 0, 1)).all():
        raise ValueError("edge_label must contain only -1, 0, or 1")
    if np.any((labels >= 0) != known):
        raise ValueError("edge_label and edge_known_mask disagree")


def save_graph_cache(
    path: str | Path,
    arrays: Mapping[str, np.ndarray],
    metadata: Mapping[str, object],
) -> Path:
    """Write a compressed, pickle-free cache with an embedded JSON manifest."""

    validate_cache_arrays(arrays)
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {key: np.asarray(value) for key, value in arrays.items()}
    payload["metadata_json"] = np.asarray(
        json.dumps(dict(metadata), sort_keys=True, ensure_ascii=True)
    )
    np.savez_compressed(output, **payload)
    return output


def load_graph_cache(path: str | Path) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    """Load and validate a Stage 1 cache without enabling pickle."""

    with np.load(Path(path), allow_pickle=False) as handle:
        arrays = {key: handle[key] for key in handle.files if key != "metadata_json"}
        metadata = json.loads(str(handle["metadata_json"].item()))
    validate_cache_arrays(arrays)
    return arrays, metadata
