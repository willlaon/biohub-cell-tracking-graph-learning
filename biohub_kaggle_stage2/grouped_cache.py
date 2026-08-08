"""Schema-v2 grouped graph caches for Biohub behavioral cloning.

The public detector emits one base peak per proposed cell. Selected peaks may
expose several mutually exclusive Z coordinates, but those variants remain one
policy action group. Ground truth is attached in a separate function so cache
features and test-time candidate construction cannot depend on annotations.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

try:
    from biohub_kaggle_stage1.stage1_axial import (
        AxialVariantBank,
        build_grouped_axial_candidates,
        build_tiered_axial_variant_bank,
        lexicographic_percentile_rank,
        match_grouped_detections_by_time,
        select_rescue_mask_by_budget,
        temporal_axial_continuity_features,
    )
    from biohub_kaggle_stage1.stage1_core import (
        CANDIDATE_RADIUS_UM,
        CANDIDATE_TIERS_UM,
        CANDIDATE_TOPK,
        MATCH_RADIUS_UM,
        VOXEL_SIZE_UM_ZYX,
        CandidateTable,
        compute_cache_audit,
        label_candidates_from_sparse_gt,
    )
except ModuleNotFoundError:
    # Standalone Kaggle notebooks execute Stage 1 definitions first.
    pass


SCHEMA_VERSION = 2
EVENT_CONTINUE = 0
EVENT_DIVIDE = 1
EVENT_UNKNOWN = -1


@dataclass(frozen=True)
class GroupedCacheConfig:
    """Fixed Stage 1I candidate policy used to create schema-v2 caches."""

    sparse_offsets: tuple[float, ...] = (-2.0, 0.0, 2.0)
    dense_offsets: tuple[float, ...] = tuple(float(value) for value in range(-4, 5))
    sparse_budget: float = 0.30
    dense_budget: float = 0.15
    continuity_yx_radius_um: float = 12.0
    continuity_topk_yx: int = 4
    candidate_radius_um: float = CANDIDATE_RADIUS_UM
    candidate_topk: int = CANDIDATE_TOPK
    close_radius_um: float = 10.0
    match_radius_um: float = MATCH_RADIUS_UM

    def __post_init__(self) -> None:
        sparse = _validated_offsets(self.sparse_offsets, "sparse_offsets")
        dense = _validated_offsets(self.dense_offsets, "dense_offsets")
        if not set(sparse.tolist()).issubset(set(dense.tolist())):
            raise ValueError("sparse_offsets must be a subset of dense_offsets")
        if not 0.0 <= self.dense_budget <= self.sparse_budget <= 1.0:
            raise ValueError("Expected 0 <= dense_budget <= sparse_budget <= 1")
        if self.continuity_yx_radius_um <= 0:
            raise ValueError("continuity_yx_radius_um must be positive")
        if self.continuity_topk_yx < 1 or self.candidate_topk < 1:
            raise ValueError("Top-K values must be at least one")
        if self.candidate_radius_um <= 0 or self.match_radius_um <= 0:
            raise ValueError("Distance radii must be positive")
        if not 0 < self.close_radius_um <= self.candidate_radius_um:
            raise ValueError("close_radius_um must be in (0, candidate_radius_um]")


def _validated_offsets(values: Sequence[float], name: str) -> np.ndarray:
    offsets = np.asarray(values, dtype=np.float32).reshape(-1)
    if len(offsets) == 0 or len(np.unique(offsets)) != len(offsets):
        raise ValueError(f"{name} must be non-empty and unique")
    if not np.any(np.isclose(offsets, 0.0)):
        raise ValueError(f"{name} must include zero")
    return np.sort(offsets)


def _as_vector(
    value: np.ndarray,
    name: str,
    dtype: np.dtype | type | None = None,
) -> np.ndarray:
    array = np.asarray(value, dtype=dtype)
    if array.ndim == 2 and array.shape[1] == 1:
        array = array[:, 0]
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    return array


def _as_coordinates(value: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32)
    if array.ndim != 2 or array.shape[1] != 3:
        raise ValueError(f"{name} must have shape (N, 3)")
    return array


def _validate_base_arrays(arrays: Mapping[str, np.ndarray]) -> None:
    required = {
        "node_t",
        "node_zyx",
        "node_score",
        "node_feature",
        "edge_index",
        "edge_model_prob",
    }
    missing = sorted(required.difference(arrays))
    if missing:
        raise ValueError(f"Missing Stage 1 arrays: {missing}")

    node_t = _as_vector(arrays["node_t"], "node_t", np.int32)
    node_zyx = _as_coordinates(arrays["node_zyx"], "node_zyx")
    node_score = _as_vector(arrays["node_score"], "node_score")
    node_feature = np.asarray(arrays["node_feature"])
    if not (len(node_t) == len(node_zyx) == len(node_score)):
        raise ValueError("Stage 1 node arrays have inconsistent lengths")
    if node_feature.ndim != 2 or node_feature.shape[0] != len(node_t):
        raise ValueError("node_feature must have shape (N, F)")

    edge_index = np.asarray(arrays["edge_index"], dtype=np.int64).reshape(-1, 2)
    edge_probability = _as_vector(arrays["edge_model_prob"], "edge_model_prob")
    if len(edge_index) != len(edge_probability):
        raise ValueError("Stage 1 edge arrays have inconsistent lengths")
    if len(edge_index):
        if edge_index.min() < 0 or edge_index.max() >= len(node_t):
            raise ValueError("Stage 1 edge_index contains an invalid node index")
        if not np.all(node_t[edge_index[:, 1]] - node_t[edge_index[:, 0]] == 1):
            raise ValueError("Stage 1 edges must connect t to t+1")


def _unknown_training_arrays(group_count: int, edge_count: int) -> dict[str, np.ndarray]:
    return {
        "group_gt_id": np.full(group_count, -1, dtype=np.int64),
        "group_match_distance_um": np.full(group_count, np.nan, dtype=np.float16),
        "group_axial_target_variant_index": np.full(
            group_count, -1, dtype=np.int32
        ),
        "group_axial_target_class": np.full(group_count, -1, dtype=np.int8),
        "group_axial_known_mask": np.zeros(group_count, dtype=bool),
        "edge_label": np.full(edge_count, -1, dtype=np.int8),
        "edge_known_mask": np.zeros(edge_count, dtype=bool),
        "event_label": np.full(group_count, EVENT_UNKNOWN, dtype=np.int8),
        "event_known_mask": np.zeros(group_count, dtype=bool),
        "event_child_index": np.full((group_count, 2), -1, dtype=np.int32),
    }


def _priority_from_continuity(features: Mapping[str, np.ndarray]) -> np.ndarray:
    return lexicographic_percentile_rank(
        features["continuity_abs_best_offset_z"],
        features["continuity_gain_um"],
        features["continuity_baseline_distance_um"],
        features["continuity_offset_disagreement_z"],
        higher_is_priority=(True, True, True, True),
    )


def _summarize_group_edges(
    *,
    grouped: object,
    bank: AxialVariantBank,
    base_zyx: np.ndarray,
    base_edge_index: np.ndarray,
    base_edge_probability: np.ndarray,
    voxel_size_um_zyx: np.ndarray,
) -> dict[str, np.ndarray]:
    group_pairs = np.asarray(grouped.group_pairs, dtype=np.int32).reshape(-1, 2)
    concrete_pairs = np.asarray(grouped.edge_group_index, dtype=np.int32).reshape(-1, 2)
    concrete_distance = np.asarray(grouped.edges.distance_um, dtype=np.float32)
    pair_to_index = {
        (int(source), int(target)): index
        for index, (source, target) in enumerate(group_pairs.tolist())
    }

    minimum_distance = np.full(len(group_pairs), np.inf, dtype=np.float32)
    best_source_variant = np.full(len(group_pairs), -1, dtype=np.int32)
    best_target_variant = np.full(len(group_pairs), -1, dtype=np.int32)
    for concrete_index, (source_group, target_group) in enumerate(
        concrete_pairs.tolist()
    ):
        group_edge_index = pair_to_index[(int(source_group), int(target_group))]
        distance = float(concrete_distance[concrete_index])
        if distance < float(minimum_distance[group_edge_index]):
            minimum_distance[group_edge_index] = distance
            best_source_variant[group_edge_index] = int(
                grouped.edges.source[concrete_index]
            )
            best_target_variant[group_edge_index] = int(
                grouped.edges.target[concrete_index]
            )
    if np.any(~np.isfinite(minimum_distance)):
        raise ValueError("A selected group pair has no concrete edge within the gate")

    scale = np.asarray(voxel_size_um_zyx, dtype=np.float64).reshape(3)
    if len(group_pairs):
        base_distance = np.linalg.norm(
            (base_zyx[group_pairs[:, 1]] - base_zyx[group_pairs[:, 0]])
            * scale[None, :],
            axis=1,
        ).astype(np.float32)
    else:
        base_distance = np.empty(0, dtype=np.float32)

    probability_by_pair: dict[tuple[int, int], float] = {}
    for pair, probability in zip(
        np.asarray(base_edge_index, dtype=np.int32).reshape(-1, 2).tolist(),
        np.asarray(base_edge_probability, dtype=np.float32).reshape(-1).tolist(),
    ):
        key = (int(pair[0]), int(pair[1]))
        if np.isfinite(probability):
            probability_by_pair[key] = max(
                float(probability),
                probability_by_pair.get(key, -np.inf),
            )
    model_probability = np.full(len(group_pairs), np.nan, dtype=np.float32)
    model_probability_known = np.zeros(len(group_pairs), dtype=bool)
    for index, pair in enumerate(group_pairs.tolist()):
        key = (int(pair[0]), int(pair[1]))
        if key in probability_by_pair:
            model_probability[index] = probability_by_pair[key]
            model_probability_known[index] = True

    distance_tier = np.searchsorted(
        np.asarray(CANDIDATE_TIERS_UM, dtype=np.float32),
        minimum_distance,
        side="left",
    ).astype(np.uint8)
    return {
        "edge_index": group_pairs,
        "edge_base_distance_um": base_distance.astype(np.float16),
        "edge_min_distance_um": minimum_distance.astype(np.float16),
        "edge_distance_tier": distance_tier,
        "edge_model_prob": model_probability.astype(np.float16),
        "edge_model_prob_known_mask": model_probability_known,
        "edge_best_source_variant_index": best_source_variant,
        "edge_best_target_variant_index": best_target_variant,
        "edge_best_source_offset_z": bank.node_offset_z[
            best_source_variant
        ].astype(np.float16),
        "edge_best_target_offset_z": bank.node_offset_z[
            best_target_variant
        ].astype(np.float16),
    }


def build_unlabeled_grouped_cache(
    base_arrays: Mapping[str, np.ndarray],
    config: GroupedCacheConfig = GroupedCacheConfig(),
    *,
    voxel_size_um_zyx: np.ndarray = VOXEL_SIZE_UM_ZYX,
) -> dict[str, np.ndarray]:
    """Convert one Stage 1 graph into a GT-free grouped schema-v2 cache."""

    _validate_base_arrays(base_arrays)
    base_t = np.asarray(base_arrays["node_t"], dtype=np.int32)
    base_zyx = np.asarray(base_arrays["node_zyx"], dtype=np.float32)

    continuity = temporal_axial_continuity_features(
        base_t,
        base_zyx,
        offsets=config.sparse_offsets,
        yx_radius_um=config.continuity_yx_radius_um,
        topk_yx=config.continuity_topk_yx,
        voxel_size_um_zyx=voxel_size_um_zyx,
    )
    priority = _priority_from_continuity(continuity)
    sparse_mask = select_rescue_mask_by_budget(
        base_t,
        priority,
        config.sparse_budget,
        per_frame=False,
    )
    dense_mask = select_rescue_mask_by_budget(
        base_t,
        priority,
        config.dense_budget,
        per_frame=False,
    )
    bank = build_tiered_axial_variant_bank(
        base_t,
        base_zyx,
        (
            (sparse_mask, config.sparse_offsets),
            (dense_mask, config.dense_offsets),
        ),
    )
    grouped = build_grouped_axial_candidates(
        base_t,
        bank,
        radius_um=config.candidate_radius_um,
        topk=config.candidate_topk,
        close_radius_um=config.close_radius_um,
        voxel_size_um_zyx=voxel_size_um_zyx,
    )

    group_tier = np.zeros(len(base_t), dtype=np.uint8)
    group_tier[sparse_mask] = 1
    group_tier[dense_mask] = 2
    action_offsets = _validated_offsets(config.dense_offsets, "dense_offsets")
    action_mask = np.zeros((len(base_t), len(action_offsets)), dtype=bool)
    for group in range(len(base_t)):
        variants = bank.variants_for_group(group)
        for offset in bank.node_offset_z[variants]:
            action_index = np.flatnonzero(np.isclose(action_offsets, offset))
            if len(action_index) != 1:
                raise ValueError(f"Variant offset {offset} has no unique action class")
            action_mask[group, int(action_index[0])] = True

    edge_arrays = _summarize_group_edges(
        grouped=grouped,
        bank=bank,
        base_zyx=base_zyx,
        base_edge_index=np.asarray(base_arrays["edge_index"]),
        base_edge_probability=np.asarray(base_arrays["edge_model_prob"]),
        voxel_size_um_zyx=voxel_size_um_zyx,
    )
    result = {
        "frame_start": np.asarray(
            base_arrays.get(
                "frame_start",
                int(base_t.min()) if len(base_t) else 0,
            ),
            dtype=np.int32,
        ),
        "frame_stop": np.asarray(
            base_arrays.get(
                "frame_stop",
                int(base_t.max()) + 1 if len(base_t) else 0,
            ),
            dtype=np.int32,
        ),
        "frame_count": np.asarray(
            base_arrays.get(
                "frame_count",
                int(base_t.max() - base_t.min() + 1) if len(base_t) else 0,
            ),
            dtype=np.int32,
        ),
        "group_t": base_t.astype(np.int16),
        "group_base_zyx": base_zyx.astype(np.float32),
        "group_score": np.asarray(base_arrays["node_score"], dtype=np.float16),
        "group_feature": np.asarray(base_arrays["node_feature"], dtype=np.float16),
        "group_axial_tier": group_tier,
        "group_priority": priority.astype(np.float16),
        "group_continuity_direction_count": np.asarray(
            continuity["continuity_direction_count"], dtype=np.int8
        ),
        "group_continuity_baseline_distance_um": np.asarray(
            continuity["continuity_baseline_distance_um"], dtype=np.float16
        ),
        "group_continuity_gain_um": np.asarray(
            continuity["continuity_gain_um"], dtype=np.float16
        ),
        "group_continuity_best_offset_z": np.asarray(
            continuity["continuity_best_offset_z"], dtype=np.float16
        ),
        "group_continuity_abs_best_offset_z": np.asarray(
            continuity["continuity_abs_best_offset_z"], dtype=np.float16
        ),
        "group_continuity_offset_disagreement_z": np.asarray(
            continuity["continuity_offset_disagreement_z"], dtype=np.float16
        ),
        "axial_action_offsets": action_offsets.astype(np.float16),
        "group_offset_action_mask": action_mask,
        "variant_ptr": bank.group_ptr.astype(np.int32),
        "variant_group": bank.node_group.astype(np.int32),
        "variant_zyx": bank.node_zyx.astype(np.float32),
        "variant_offset_z": bank.node_offset_z.astype(np.float16),
        **edge_arrays,
        **_unknown_training_arrays(len(base_t), len(grouped.group_pairs)),
    }
    validate_grouped_cache_arrays(
        result,
        candidate_radius_um=config.candidate_radius_um,
        match_radius_um=config.match_radius_um,
    )
    return result


def _bank_from_cache(arrays: Mapping[str, np.ndarray]) -> AxialVariantBank:
    group_t = np.asarray(arrays["group_t"], dtype=np.int32)
    variant_group = np.asarray(arrays["variant_group"], dtype=np.int32)
    return AxialVariantBank(
        node_t=group_t[variant_group],
        node_zyx=np.asarray(arrays["variant_zyx"], dtype=np.float32),
        node_group=variant_group,
        node_offset_z=np.asarray(arrays["variant_offset_z"], dtype=np.float32),
        group_ptr=np.asarray(arrays["variant_ptr"], dtype=np.int32),
        rescue_mask=np.asarray(arrays["group_axial_tier"], dtype=np.uint8) > 0,
    )


def _event_labels(
    *,
    group_t: np.ndarray,
    group_gt_id: np.ndarray,
    edge_index: np.ndarray,
    positive_pairs: set[tuple[int, int]],
    gt_node_ids: np.ndarray,
    gt_times: np.ndarray,
    gt_edges: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    group_count = len(group_t)
    labels = np.full(group_count, EVENT_UNKNOWN, dtype=np.int8)
    known = np.zeros(group_count, dtype=bool)
    children = np.full((group_count, 2), -1, dtype=np.int32)
    gt_time_by_id = {
        int(node_id): int(time)
        for node_id, time in zip(gt_node_ids.tolist(), gt_times.tolist())
    }
    group_by_gt = {
        int(gt_id): group
        for group, gt_id in enumerate(group_gt_id.tolist())
        if gt_id >= 0
    }
    adjacent_children: dict[int, set[int]] = {}
    for source, target in gt_edges.tolist():
        source = int(source)
        target = int(target)
        if (
            source in gt_time_by_id
            and target in gt_time_by_id
            and gt_time_by_id[target] == gt_time_by_id[source] + 1
        ):
            adjacent_children.setdefault(source, set()).add(target)

    candidate_pairs = {
        (int(source), int(target))
        for source, target in np.asarray(edge_index, dtype=np.int32).tolist()
    }
    for gt_source, gt_children in adjacent_children.items():
        if len(gt_children) not in (1, 2) or gt_source not in group_by_gt:
            continue
        if not all(gt_child in group_by_gt for gt_child in gt_children):
            continue
        source_group = int(group_by_gt[gt_source])
        child_groups = sorted(int(group_by_gt[value]) for value in gt_children)
        required = {(source_group, child_group) for child_group in child_groups}
        if not required.issubset(candidate_pairs) or not required.issubset(positive_pairs):
            continue
        labels[source_group] = (
            EVENT_DIVIDE if len(child_groups) == 2 else EVENT_CONTINUE
        )
        known[source_group] = True
        children[source_group, : len(child_groups)] = child_groups
    return labels, known, children


def attach_grouped_ground_truth_labels(
    arrays: Mapping[str, np.ndarray],
    *,
    gt_node_ids: np.ndarray,
    gt_times: np.ndarray,
    gt_zyx_voxel: np.ndarray,
    gt_edges: np.ndarray,
    config: GroupedCacheConfig = GroupedCacheConfig(),
    voxel_size_um_zyx: np.ndarray = VOXEL_SIZE_UM_ZYX,
) -> tuple[dict[str, np.ndarray], dict[str, int | float]]:
    """Attach train-only axial, edge, and event labels to an unlabeled cache."""

    validate_grouped_cache_arrays(
        arrays,
        candidate_radius_um=config.candidate_radius_um,
        match_radius_um=config.match_radius_um,
    )
    ids_gt = _as_vector(gt_node_ids, "gt_node_ids", np.int64)
    times_gt = _as_vector(gt_times, "gt_times", np.int32)
    coordinates_gt = _as_coordinates(gt_zyx_voxel, "gt_zyx_voxel")
    edges_gt = np.asarray(gt_edges, dtype=np.int64).reshape(-1, 2)
    if not (len(ids_gt) == len(times_gt) == len(coordinates_gt)):
        raise ValueError("GT node arrays have inconsistent lengths")
    if len(np.unique(ids_gt)) != len(ids_gt):
        raise ValueError("GT node IDs must be unique")

    bank = _bank_from_cache(arrays)
    variant_gt_id, variant_match_distance = match_grouped_detections_by_time(
        bank,
        ids_gt,
        times_gt,
        coordinates_gt,
        voxel_size_um_zyx=voxel_size_um_zyx,
        max_distance_um=config.match_radius_um,
    )
    group_count = bank.group_count
    group_gt_id = np.full(group_count, -1, dtype=np.int64)
    group_match_distance = np.full(group_count, np.nan, dtype=np.float32)
    target_variant = np.full(group_count, -1, dtype=np.int32)
    target_class = np.full(group_count, -1, dtype=np.int8)
    action_offsets = np.asarray(arrays["axial_action_offsets"], dtype=np.float32)
    for group in range(group_count):
        variants = bank.variants_for_group(group)
        matched_variants = variants[variant_gt_id[variants] >= 0]
        if len(matched_variants) > 1:
            raise ValueError("Grouped matching selected more than one variant")
        if len(matched_variants) == 0:
            continue
        variant = int(matched_variants[0])
        group_gt_id[group] = int(variant_gt_id[variant])
        group_match_distance[group] = float(variant_match_distance[variant])
        target_variant[group] = variant
        matching_action = np.flatnonzero(
            np.isclose(action_offsets, float(bank.node_offset_z[variant]))
        )
        if len(matching_action) != 1:
            raise ValueError("Matched variant has no unique axial action class")
        target_class[group] = int(matching_action[0])

    candidate_table = CandidateTable(
        source=np.asarray(arrays["edge_index"], dtype=np.int32)[:, 0],
        target=np.asarray(arrays["edge_index"], dtype=np.int32)[:, 1],
        distance_um=np.asarray(arrays["edge_min_distance_um"], dtype=np.float32),
        distance_tier=np.asarray(arrays["edge_distance_tier"], dtype=np.uint8),
    )
    edge_label, edge_known, positive_pairs = label_candidates_from_sparse_gt(
        candidate_table,
        group_gt_id,
        edges_gt,
    )
    event_label, event_known, event_children = _event_labels(
        group_t=np.asarray(arrays["group_t"], dtype=np.int32),
        group_gt_id=group_gt_id,
        edge_index=np.asarray(arrays["edge_index"], dtype=np.int32),
        positive_pairs=positive_pairs,
        gt_node_ids=ids_gt,
        gt_times=times_gt,
        gt_edges=edges_gt,
    )

    result = {
        key: np.asarray(value).copy()
        for key, value in arrays.items()
    }
    result.update(
        {
            "group_gt_id": group_gt_id,
            "group_match_distance_um": group_match_distance.astype(np.float16),
            "group_axial_target_variant_index": target_variant,
            "group_axial_target_class": target_class,
            "group_axial_known_mask": group_gt_id >= 0,
            "edge_label": edge_label,
            "edge_known_mask": edge_known,
            "event_label": event_label,
            "event_known_mask": event_known,
            "event_child_index": event_children,
        }
    )
    validate_grouped_cache_arrays(
        result,
        candidate_radius_um=config.candidate_radius_um,
        match_radius_um=config.match_radius_um,
    )
    audit = compute_cache_audit(
        candidate_table,
        group_gt_id,
        ids_gt,
        times_gt,
        edges_gt,
    )
    audit.update(
        {
            "base_groups": int(group_count),
            "variant_nodes": int(bank.variant_count),
            "variant_multiplier": float(
                bank.variant_count / max(group_count, 1)
            ),
            "known_axial_labels": int(np.count_nonzero(group_gt_id >= 0)),
            "known_edge_labels": int(np.count_nonzero(edge_known)),
            "positive_edge_labels": int(np.count_nonzero(edge_label == 1)),
            "known_event_labels": int(np.count_nonzero(event_known)),
            "division_event_labels": int(
                np.count_nonzero(event_label == EVENT_DIVIDE)
            ),
        }
    )
    return result, audit


def validate_grouped_cache_arrays(
    arrays: Mapping[str, np.ndarray],
    *,
    candidate_radius_um: float = CANDIDATE_RADIUS_UM,
    match_radius_um: float = MATCH_RADIUS_UM,
) -> None:
    """Validate schema-v2 shape, grouping, geometry, and label invariants."""

    required = {
        "group_t",
        "group_base_zyx",
        "group_score",
        "group_feature",
        "group_axial_tier",
        "group_priority",
        "axial_action_offsets",
        "group_offset_action_mask",
        "variant_ptr",
        "variant_group",
        "variant_zyx",
        "variant_offset_z",
        "edge_index",
        "edge_base_distance_um",
        "edge_min_distance_um",
        "edge_distance_tier",
        "edge_model_prob",
        "edge_model_prob_known_mask",
        "edge_best_source_variant_index",
        "edge_best_target_variant_index",
        "group_gt_id",
        "group_match_distance_um",
        "group_axial_target_variant_index",
        "group_axial_target_class",
        "group_axial_known_mask",
        "edge_label",
        "edge_known_mask",
        "event_label",
        "event_known_mask",
        "event_child_index",
    }
    missing = sorted(required.difference(arrays))
    if missing:
        raise ValueError(f"Missing grouped cache arrays: {missing}")

    group_t = _as_vector(arrays["group_t"], "group_t", np.int32)
    group_zyx = _as_coordinates(arrays["group_base_zyx"], "group_base_zyx")
    group_count = len(group_t)
    if len(group_zyx) != group_count:
        raise ValueError("group_base_zyx length does not match group count")
    for name in (
        "group_score",
        "group_axial_tier",
        "group_priority",
        "group_gt_id",
        "group_match_distance_um",
        "group_axial_target_variant_index",
        "group_axial_target_class",
        "group_axial_known_mask",
        "event_label",
        "event_known_mask",
    ):
        if len(np.asarray(arrays[name]).reshape(-1)) != group_count:
            raise ValueError(f"{name} length does not match group count")
    group_feature = np.asarray(arrays["group_feature"])
    if group_feature.ndim != 2 or group_feature.shape[0] != group_count:
        raise ValueError("group_feature must have shape (G, F)")

    action_offsets = _as_vector(
        arrays["axial_action_offsets"], "axial_action_offsets", np.float32
    )
    action_mask = np.asarray(arrays["group_offset_action_mask"], dtype=bool)
    if action_mask.shape != (group_count, len(action_offsets)):
        raise ValueError("group_offset_action_mask must have shape (G, A)")
    if np.any(action_mask.sum(axis=1) < 1):
        raise ValueError("Every group must expose at least one axial action")

    variant_ptr = _as_vector(arrays["variant_ptr"], "variant_ptr", np.int64)
    if len(variant_ptr) != group_count + 1 or variant_ptr[0] != 0:
        raise ValueError("variant_ptr must be a CSR pointer with length G+1")
    if np.any(np.diff(variant_ptr) < 1):
        raise ValueError("Every group must contain at least one variant")
    variant_count = int(variant_ptr[-1])
    variant_group = _as_vector(arrays["variant_group"], "variant_group", np.int64)
    variant_zyx = _as_coordinates(arrays["variant_zyx"], "variant_zyx")
    variant_offset = _as_vector(
        arrays["variant_offset_z"], "variant_offset_z", np.float32
    )
    if not (
        len(variant_group)
        == len(variant_zyx)
        == len(variant_offset)
        == variant_count
    ):
        raise ValueError("Variant arrays do not match variant_ptr")
    expected_group = np.repeat(np.arange(group_count), np.diff(variant_ptr))
    if not np.array_equal(variant_group, expected_group):
        raise ValueError("Variants must be contiguous and ordered by group")
    if variant_count:
        if not np.allclose(variant_zyx[:, 1:], group_zyx[variant_group, 1:]):
            raise ValueError("Axial variants may not change Y/X")
        if not np.allclose(
            variant_zyx[:, 0],
            group_zyx[variant_group, 0] + variant_offset,
        ):
            raise ValueError("variant_offset_z disagrees with variant coordinates")
        for variant, group in enumerate(variant_group.tolist()):
            action = np.flatnonzero(np.isclose(action_offsets, variant_offset[variant]))
            if len(action) != 1 or not action_mask[int(group), int(action[0])]:
                raise ValueError("Variant is missing from its group action mask")
    if int(action_mask.sum()) != variant_count:
        raise ValueError("Action mask and variant count disagree")

    edge_index = np.asarray(arrays["edge_index"], dtype=np.int64).reshape(-1, 2)
    edge_count = len(edge_index)
    for name in (
        "edge_base_distance_um",
        "edge_min_distance_um",
        "edge_distance_tier",
        "edge_model_prob",
        "edge_model_prob_known_mask",
        "edge_best_source_variant_index",
        "edge_best_target_variant_index",
        "edge_label",
        "edge_known_mask",
    ):
        if len(np.asarray(arrays[name]).reshape(-1)) != edge_count:
            raise ValueError(f"{name} length does not match edge count")
    if edge_count:
        if edge_index.min() < 0 or edge_index.max() >= group_count:
            raise ValueError("edge_index contains an invalid group index")
        if not np.all(group_t[edge_index[:, 1]] - group_t[edge_index[:, 0]] == 1):
            raise ValueError("Every group edge must connect t to t+1")
        minimum_distance = np.asarray(
            arrays["edge_min_distance_um"], dtype=np.float32
        )
        if np.any(minimum_distance > float(candidate_radius_um) + 2e-2):
            raise ValueError("A group edge exceeds the candidate radius")
        if np.any(
            minimum_distance
            > np.asarray(arrays["edge_base_distance_um"], dtype=np.float32) + 2e-2
        ):
            raise ValueError("Variant minimum distance exceeds base distance")
        best_source = np.asarray(
            arrays["edge_best_source_variant_index"], dtype=np.int64
        )
        best_target = np.asarray(
            arrays["edge_best_target_variant_index"], dtype=np.int64
        )
        if (
            best_source.min() < 0
            or best_target.min() < 0
            or best_source.max() >= variant_count
            or best_target.max() >= variant_count
        ):
            raise ValueError("Best concrete variant index is invalid")
        if not np.array_equal(variant_group[best_source], edge_index[:, 0]):
            raise ValueError("Best source variant belongs to the wrong group")
        if not np.array_equal(variant_group[best_target], edge_index[:, 1]):
            raise ValueError("Best target variant belongs to the wrong group")

    probability = np.asarray(arrays["edge_model_prob"], dtype=np.float32)
    probability_known = np.asarray(
        arrays["edge_model_prob_known_mask"], dtype=bool
    )
    if np.any(probability_known & ~np.isfinite(probability)):
        raise ValueError("Known edge model probabilities must be finite")
    if np.any(~probability_known & ~np.isnan(probability)):
        raise ValueError("Unknown edge model probabilities must be NaN")

    axial_known = np.asarray(arrays["group_axial_known_mask"], dtype=bool)
    group_gt_id = np.asarray(arrays["group_gt_id"], dtype=np.int64)
    match_distance = np.asarray(arrays["group_match_distance_um"], dtype=np.float32)
    target_variant = np.asarray(
        arrays["group_axial_target_variant_index"], dtype=np.int64
    )
    target_class = np.asarray(arrays["group_axial_target_class"], dtype=np.int64)
    if np.any(axial_known != (group_gt_id >= 0)):
        raise ValueError("group_gt_id and group_axial_known_mask disagree")
    if np.any(axial_known & (~np.isfinite(match_distance))):
        raise ValueError("Known axial labels require a finite match distance")
    if np.any(axial_known & (match_distance > float(match_radius_um) + 2e-2)):
        raise ValueError("Known axial label exceeds the official match radius")
    if np.any(~axial_known & np.isfinite(match_distance)):
        raise ValueError("Unknown axial labels must have NaN match distance")
    if np.any(~axial_known & ((target_variant != -1) | (target_class != -1))):
        raise ValueError("Unknown axial targets must use -1 sentinels")
    for group in np.flatnonzero(axial_known):
        variant = int(target_variant[group])
        action = int(target_class[group])
        if not int(variant_ptr[group]) <= variant < int(variant_ptr[group + 1]):
            raise ValueError("Axial target variant belongs to the wrong group")
        if action < 0 or action >= len(action_offsets):
            raise ValueError("Axial target class is invalid")
        if not action_mask[group, action]:
            raise ValueError("Axial target class is masked out")
        if not np.isclose(variant_offset[variant], action_offsets[action]):
            raise ValueError("Axial target variant and class disagree")

    edge_label = np.asarray(arrays["edge_label"], dtype=np.int8)
    edge_known = np.asarray(arrays["edge_known_mask"], dtype=bool)
    if not np.isin(edge_label, (-1, 0, 1)).all():
        raise ValueError("edge_label must contain only -1, 0, or 1")
    if np.any((edge_label >= 0) != edge_known):
        raise ValueError("edge_label and edge_known_mask disagree")

    event_label = np.asarray(arrays["event_label"], dtype=np.int8)
    event_known = np.asarray(arrays["event_known_mask"], dtype=bool)
    event_children = np.asarray(arrays["event_child_index"], dtype=np.int64)
    if event_children.shape != (group_count, 2):
        raise ValueError("event_child_index must have shape (G, 2)")
    if not np.isin(event_label, (EVENT_UNKNOWN, EVENT_CONTINUE, EVENT_DIVIDE)).all():
        raise ValueError("event_label contains an invalid value")
    if np.any((event_label >= 0) != event_known):
        raise ValueError("event_label and event_known_mask disagree")
    edge_lookup = {
        (int(source), int(target)): index
        for index, (source, target) in enumerate(edge_index.tolist())
    }
    for source in np.flatnonzero(event_known):
        expected_children = 2 if event_label[source] == EVENT_DIVIDE else 1
        child_row = event_children[source]
        if np.any(child_row[:expected_children] < 0):
            raise ValueError("Known event is missing a child")
        if np.any(child_row[expected_children:] != -1):
            raise ValueError("Known event contains too many children")
        for child in child_row[:expected_children]:
            edge = edge_lookup.get((int(source), int(child)))
            if edge is None or edge_label[edge] != 1:
                raise ValueError("Known event child is not a positive candidate edge")
    if np.any(event_children[~event_known] != -1):
        raise ValueError("Unknown events must use -1 child sentinels")


def save_grouped_cache(
    path: str | Path,
    arrays: Mapping[str, np.ndarray],
    metadata: Mapping[str, object],
) -> Path:
    """Write a compressed, pickle-free schema-v2 cache."""

    validate_grouped_cache_arrays(arrays)
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = dict(metadata)
    manifest["schema_version"] = SCHEMA_VERSION
    manifest.setdefault("gt_used_for_candidate_features", False)
    payload = {key: np.asarray(value) for key, value in arrays.items()}
    payload["metadata_json"] = np.asarray(
        json.dumps(manifest, sort_keys=True, ensure_ascii=True)
    )
    np.savez_compressed(output, **payload)
    return output


def load_grouped_cache(
    path: str | Path,
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    """Load and validate a schema-v2 cache without enabling pickle."""

    with np.load(Path(path), allow_pickle=False) as handle:
        arrays = {
            key: handle[key]
            for key in handle.files
            if key != "metadata_json"
        }
        metadata = json.loads(str(handle["metadata_json"].item()))
    if int(metadata.get("schema_version", -1)) != SCHEMA_VERSION:
        raise ValueError("Expected a schema-v2 grouped cache")
    validate_grouped_cache_arrays(arrays)
    return arrays, metadata
