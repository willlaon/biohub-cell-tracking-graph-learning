"""Grouped axial-localization candidates for Biohub Stage 1E.

The public detector produces one integer Z/Y/X peak per cell candidate.  Z is
the least precise axis, so selected base peaks may expose three mutually
exclusive coordinate variants at Z offsets ``-2, 0, +2``.  This module keeps
that uncertainty grouped instead of pretending that the variants are three
independent cells.

Ground truth is intentionally absent from every function in this file.  The
rescue mask can therefore be computed at test time and audited against sparse
training annotations only after it has been chosen.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

try:
    from biohub_kaggle_stage1.stage1_core import (
        CANDIDATE_RADIUS_UM,
        CANDIDATE_TIERS_UM,
        CANDIDATE_TOPK,
        VOXEL_SIZE_UM_ZYX,
        CandidateTable,
        _as_1d,
        _as_coords,
        _nearest_options,
    )
except ModuleNotFoundError:
    # Standalone Kaggle notebooks execute stage1_core.py first.
    pass


DEFAULT_AXIAL_OFFSETS = (-2.0, 0.0, 2.0)


@dataclass(frozen=True)
class AxialVariantBank:
    """Variable-size mutually exclusive coordinate variants for base peaks."""

    node_t: np.ndarray
    node_zyx: np.ndarray
    node_group: np.ndarray
    node_offset_z: np.ndarray
    group_ptr: np.ndarray
    rescue_mask: np.ndarray

    @property
    def group_count(self) -> int:
        return int(len(self.group_ptr) - 1)

    @property
    def variant_count(self) -> int:
        return int(len(self.node_t))

    def variants_for_group(self, group: int) -> np.ndarray:
        group = int(group)
        if group < 0 or group >= self.group_count:
            raise IndexError(f"group {group} is outside [0, {self.group_count})")
        return np.arange(
            int(self.group_ptr[group]),
            int(self.group_ptr[group + 1]),
            dtype=np.int32,
        )


@dataclass(frozen=True)
class GroupedAxialCandidates:
    """Concrete variant edges plus their base-group relationships."""

    edges: CandidateTable
    edge_group_index: np.ndarray
    group_pairs: np.ndarray

    def __len__(self) -> int:
        return len(self.edges)


def _validate_offsets(offsets: Sequence[float]) -> np.ndarray:
    value = np.asarray(offsets, dtype=np.float32).reshape(-1)
    if len(value) == 0:
        raise ValueError("At least one axial offset is required")
    if len(np.unique(value)) != len(value):
        raise ValueError("Axial offsets must be unique")
    if not np.any(np.isclose(value, 0.0)):
        raise ValueError("Axial offsets must include zero")
    return np.sort(value)


def _materialize_axial_variant_bank(
    times: np.ndarray,
    coordinates: np.ndarray,
    offsets_by_group: Sequence[np.ndarray],
    rescue_mask: np.ndarray,
    z_bounds: tuple[float, float] | None,
) -> AxialVariantBank:
    if z_bounds is not None:
        z_min, z_max = (float(value) for value in z_bounds)
        if z_max < z_min:
            raise ValueError("z_bounds must satisfy minimum <= maximum")
    else:
        z_min, z_max = -np.inf, np.inf

    variant_times: list[int] = []
    variant_coordinates: list[np.ndarray] = []
    variant_groups: list[int] = []
    variant_offsets: list[float] = []
    group_ptr = [0]

    for group, (time, coordinate, requested) in enumerate(
        zip(times.tolist(), coordinates, offsets_by_group)
    ):
        seen_z: set[float] = set()
        for requested_offset in requested:
            shifted = coordinate.copy()
            shifted[0] = np.clip(
                float(coordinate[0] + requested_offset),
                z_min,
                z_max,
            )
            shifted_z = float(shifted[0])
            if shifted_z in seen_z:
                continue
            seen_z.add(shifted_z)
            variant_times.append(int(time))
            variant_coordinates.append(shifted)
            variant_groups.append(group)
            variant_offsets.append(shifted_z - float(coordinate[0]))
        group_ptr.append(len(variant_times))

    return AxialVariantBank(
        node_t=np.asarray(variant_times, dtype=np.int32),
        node_zyx=np.asarray(variant_coordinates, dtype=np.float32).reshape(-1, 3),
        node_group=np.asarray(variant_groups, dtype=np.int32),
        node_offset_z=np.asarray(variant_offsets, dtype=np.float32),
        group_ptr=np.asarray(group_ptr, dtype=np.int32),
        rescue_mask=rescue_mask.astype(bool, copy=True),
    )


def build_axial_variant_bank(
    base_t: np.ndarray,
    base_zyx: np.ndarray,
    rescue_mask: np.ndarray,
    *,
    offsets: Sequence[float] = DEFAULT_AXIAL_OFFSETS,
    z_bounds: tuple[float, float] | None = None,
) -> AxialVariantBank:
    """Expand only rescued base peaks and retain one group per physical cell.

    Non-rescued groups contain only the original coordinate.  Rescued groups
    contain every requested offset, with duplicate clipped coordinates removed
    near a volume boundary.  ``group_ptr`` is a CSR-style index into variants.
    """

    times = _as_1d(base_t, "base_t", np.int32)
    coordinates = _as_coords(base_zyx, "base_zyx")
    rescued = _as_1d(rescue_mask, "rescue_mask", bool)
    axial_offsets = _validate_offsets(offsets)
    if not (len(times) == len(coordinates) == len(rescued)):
        raise ValueError("Base node arrays and rescue_mask must have equal length")
    offsets_by_group = [
        axial_offsets if expand else np.asarray((0.0,), dtype=np.float32)
        for expand in rescued.tolist()
    ]
    return _materialize_axial_variant_bank(
        times,
        coordinates,
        offsets_by_group,
        rescued,
        z_bounds,
    )


def build_tiered_axial_variant_bank(
    base_t: np.ndarray,
    base_zyx: np.ndarray,
    tiers: Sequence[tuple[np.ndarray, Sequence[float]]],
    *,
    z_bounds: tuple[float, float] | None = None,
) -> AxialVariantBank:
    """Build nested axial uncertainty tiers without duplicating base groups.

    Every tier supplies a group mask and an offset bank. A group selected by
    multiple tiers receives the sorted union of their offsets, so a dense
    high-priority tier can safely refine a broader sparse tier.
    """

    times = _as_1d(base_t, "base_t", np.int32)
    coordinates = _as_coords(base_zyx, "base_zyx")
    if len(times) != len(coordinates):
        raise ValueError("Base node arrays must have equal length")

    offsets_by_group: list[set[float]] = [{0.0} for _ in range(len(times))]
    rescued = np.zeros(len(times), dtype=bool)
    for tier_index, (tier_mask, tier_offsets) in enumerate(tiers):
        selected = _as_1d(tier_mask, f"tiers[{tier_index}].mask", bool)
        if len(selected) != len(times):
            raise ValueError("Every tier mask must match the base node count")
        axial_offsets = _validate_offsets(tier_offsets)
        has_nonzero_offset = bool(np.any(~np.isclose(axial_offsets, 0.0)))
        for group in np.flatnonzero(selected):
            offsets_by_group[int(group)].update(
                float(value) for value in axial_offsets
            )
        if has_nonzero_offset:
            rescued |= selected

    requested = [
        np.asarray(sorted(values), dtype=np.float32)
        for values in offsets_by_group
    ]
    return _materialize_axial_variant_bank(
        times,
        coordinates,
        requested,
        rescued,
        z_bounds,
    )


def _minimum_group_distance_matrix(
    source_groups: np.ndarray,
    target_groups: np.ndarray,
    bank: AxialVariantBank,
    voxel_size_um_zyx: np.ndarray,
) -> np.ndarray:
    """Compute exact minimum concrete-variant distance for every group pair."""

    scale = np.asarray(voxel_size_um_zyx, dtype=np.float64).reshape(3)
    max_variants = int(np.diff(bank.group_ptr).max(initial=0))

    def padded_z(groups: np.ndarray) -> np.ndarray:
        values = np.full((len(groups), max_variants), np.nan, dtype=np.float64)
        for local_group, group in enumerate(groups):
            variants = bank.variants_for_group(int(group))
            values[local_group, : len(variants)] = bank.node_zyx[variants, 0]
        return values

    source_z = padded_z(source_groups)
    target_z = padded_z(target_groups)
    axial_delta = (
        target_z[None, :, None, :] - source_z[:, None, :, None]
    )
    minimum_abs_z = np.nanmin(np.abs(axial_delta), axis=(2, 3))

    representative = bank.group_ptr[:-1]
    source_yx = bank.node_zyx[representative[source_groups], 1:].astype(np.float64)
    target_yx = bank.node_zyx[representative[target_groups], 1:].astype(np.float64)
    y_delta = target_yx[None, :, 0] - source_yx[:, None, 0]
    x_delta = target_yx[None, :, 1] - source_yx[:, None, 1]
    return np.sqrt(
        (minimum_abs_z * scale[0]) ** 2
        + (y_delta * scale[1]) ** 2
        + (x_delta * scale[2]) ** 2
    )


def build_grouped_axial_candidates(
    base_t: np.ndarray,
    bank: AxialVariantBank,
    *,
    radius_um: float = CANDIDATE_RADIUS_UM,
    topk: int = CANDIDATE_TOPK,
    close_radius_um: float | None = 10.0,
    voxel_size_um_zyx: np.ndarray = VOXEL_SIZE_UM_ZYX,
    tiers_um: tuple[float, ...] = CANDIDATE_TIERS_UM,
) -> GroupedAxialCandidates:
    """Select group neighbors, then materialize valid concrete variant edges.

    Group pairs are the union of bidirectional Top-K neighbors and, when
    configured, all pairs within ``close_radius_um``.  Distances used for group
    selection are minima over available variants.  Concrete edges still obey
    the unchanged 15 um gate.
    """

    times = _as_1d(base_t, "base_t", np.int32)
    if len(times) != bank.group_count:
        raise ValueError("base_t must contain one time for every variant group")
    if radius_um <= 0:
        raise ValueError("radius_um must be positive")
    if topk < 1:
        raise ValueError("topk must be at least one")
    if close_radius_um is not None:
        if close_radius_um <= 0 or close_radius_um > radius_um:
            raise ValueError("close_radius_um must be in (0, radius_um]")
    if not tiers_um or any(b <= a for a, b in zip(tiers_um, tiers_um[1:])):
        raise ValueError("tiers_um must be strictly increasing")
    if radius_um > tiers_um[-1] + 1e-6:
        raise ValueError("tiers_um must cover radius_um")

    chosen_groups: set[tuple[int, int]] = set()
    for time in sorted(int(value) for value in np.unique(times)):
        source_groups = np.flatnonzero(times == time)
        target_groups = np.flatnonzero(times == time + 1)
        if len(source_groups) == 0 or len(target_groups) == 0:
            continue

        distances = _minimum_group_distance_matrix(
            source_groups,
            target_groups,
            bank,
            voxel_size_um_zyx,
        )
        allowed = distances <= float(radius_um)

        if close_radius_um is not None:
            close_source, close_target = np.nonzero(distances <= float(close_radius_um))
            chosen_groups.update(
                (
                    int(source_groups[local_source]),
                    int(target_groups[local_target]),
                )
                for local_source, local_target in zip(close_source, close_target)
            )

        for local_source, source_group in enumerate(source_groups):
            options = np.flatnonzero(allowed[local_source])
            chosen = _nearest_options(distances[local_source], options, topk)
            chosen_groups.update(
                (int(source_group), int(target_groups[local_target]))
                for local_target in chosen
            )
        for local_target, target_group in enumerate(target_groups):
            options = np.flatnonzero(allowed[:, local_target])
            chosen = _nearest_options(distances[:, local_target], options, topk)
            chosen_groups.update(
                (int(source_groups[local_source]), int(target_group))
                for local_source in chosen
            )

    source_parts: list[np.ndarray] = []
    target_parts: list[np.ndarray] = []
    distance_parts: list[np.ndarray] = []
    edge_group_parts: list[np.ndarray] = []
    scale = np.asarray(voxel_size_um_zyx, dtype=np.float64).reshape(3)
    for source_group, target_group in sorted(chosen_groups):
        source_variants = bank.variants_for_group(source_group)
        target_variants = bank.variants_for_group(target_group)
        source_grid = np.repeat(source_variants, len(target_variants))
        target_grid = np.tile(target_variants, len(source_variants))
        distances = np.linalg.norm(
            (bank.node_zyx[target_grid] - bank.node_zyx[source_grid]) * scale[None, :],
            axis=1,
        )
        keep = distances <= float(radius_um)
        kept = int(np.count_nonzero(keep))
        if kept == 0:
            continue
        source_parts.append(source_grid[keep])
        target_parts.append(target_grid[keep])
        distance_parts.append(distances[keep])
        edge_group_parts.append(
            np.repeat(
                np.asarray([[source_group, target_group]], dtype=np.int32),
                kept,
                axis=0,
            )
        )

    group_pairs = np.asarray(sorted(chosen_groups), dtype=np.int32).reshape(-1, 2)
    if not source_parts:
        empty_i = np.empty(0, dtype=np.int32)
        edges = CandidateTable(
            empty_i,
            empty_i.copy(),
            np.empty(0, dtype=np.float32),
            np.empty(0, dtype=np.uint8),
        )
        return GroupedAxialCandidates(
            edges=edges,
            edge_group_index=np.empty((0, 2), dtype=np.int32),
            group_pairs=group_pairs,
        )

    source = np.concatenate(source_parts).astype(np.int32, copy=False)
    target = np.concatenate(target_parts).astype(np.int32, copy=False)
    distance = np.concatenate(distance_parts).astype(np.float32, copy=False)
    tier = np.searchsorted(
        np.asarray(tiers_um),
        distance,
        side="left",
    ).astype(np.uint8)
    edges = CandidateTable(source, target, distance, tier)
    return GroupedAxialCandidates(
        edges=edges,
        edge_group_index=np.concatenate(edge_group_parts).astype(np.int32, copy=False),
        group_pairs=group_pairs,
    )


def match_grouped_detections_by_time(
    bank: AxialVariantBank,
    gt_node_ids: np.ndarray,
    gt_times: np.ndarray,
    gt_zyx_voxel: np.ndarray,
    *,
    voxel_size_um_zyx: np.ndarray = VOXEL_SIZE_UM_ZYX,
    max_distance_um: float = 7.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Match groups to GT one-to-one and select one concrete variant per group."""

    ids_gt = _as_1d(gt_node_ids, "gt_node_ids", np.int64)
    times_gt = _as_1d(gt_times, "gt_times", np.int32)
    coordinates_gt = _as_coords(gt_zyx_voxel, "gt_zyx_voxel")
    if not (len(ids_gt) == len(times_gt) == len(coordinates_gt)):
        raise ValueError("GT node arrays have inconsistent lengths")
    if max_distance_um <= 0:
        raise ValueError("max_distance_um must be positive")

    matched_ids = np.full(bank.variant_count, -1, dtype=np.int64)
    matched_distance = np.full(bank.variant_count, np.nan, dtype=np.float32)
    scale = np.asarray(voxel_size_um_zyx, dtype=np.float64).reshape(3)
    group_times = bank.node_t[bank.group_ptr[:-1]]

    for time in np.intersect1d(np.unique(group_times), np.unique(times_gt)):
        groups = np.flatnonzero(group_times == time)
        gt_index = np.flatnonzero(times_gt == time)
        if len(groups) == 0 or len(gt_index) == 0:
            continue

        group_gt_distance = np.empty((len(groups), len(gt_index)), dtype=np.float64)
        best_variant = np.empty((len(groups), len(gt_index)), dtype=np.int32)
        gt_um = coordinates_gt[gt_index] * scale
        for local_group, group in enumerate(groups):
            variants = bank.variants_for_group(int(group))
            distances = cdist(bank.node_zyx[variants] * scale, gt_um)
            local_best = np.argmin(distances, axis=0)
            group_gt_distance[local_group] = distances[
                local_best,
                np.arange(len(gt_index)),
            ]
            best_variant[local_group] = variants[local_best]

        allowed = group_gt_distance <= float(max_distance_um)
        weights = np.zeros_like(group_gt_distance)
        weights[allowed] = 1.0 / (1.0 + group_gt_distance[allowed])
        group_rows, gt_columns = linear_sum_assignment(weights, maximize=True)
        valid = allowed[group_rows, gt_columns]
        for group_row, gt_column in zip(group_rows[valid], gt_columns[valid]):
            variant = int(best_variant[group_row, gt_column])
            matched_ids[variant] = int(ids_gt[gt_index[gt_column]])
            matched_distance[variant] = float(group_gt_distance[group_row, gt_column])

    return matched_ids, matched_distance


def axial_profile_statistics(
    profile_logits: np.ndarray,
    profile_offsets: np.ndarray,
) -> dict[str, np.ndarray]:
    """Summarize detector logits sampled along Z without using annotations."""

    logits = np.asarray(profile_logits, dtype=np.float64)
    offsets = _as_1d(profile_offsets, "profile_offsets", np.float64)
    if logits.ndim != 2 or logits.shape[1] != len(offsets):
        raise ValueError("profile_logits must have shape (N, len(profile_offsets))")
    if len(offsets) < 3 or not np.any(np.isclose(offsets, 0.0)):
        raise ValueError("profile_offsets must include zero and at least three samples")

    centered = logits - logits.max(axis=1, keepdims=True)
    probabilities = np.exp(centered)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    entropy = -np.sum(
        probabilities * np.log(np.clip(probabilities, 1e-12, None)),
        axis=1,
    ) / np.log(len(offsets))
    mean = np.sum(probabilities * offsets[None, :], axis=1)
    variance = np.sum(
        probabilities * (offsets[None, :] - mean[:, None]) ** 2,
        axis=1,
    )
    center_index = int(np.flatnonzero(np.isclose(offsets, 0.0))[0])
    other_logits = np.delete(logits, center_index, axis=1)
    center_margin = logits[:, center_index] - other_logits.max(axis=1)

    return {
        "profile_entropy": entropy.astype(np.float32),
        "profile_mean_offset_z": mean.astype(np.float32),
        "profile_abs_mean_offset_z": np.abs(mean).astype(np.float32),
        "profile_std_z": np.sqrt(np.maximum(variance, 0.0)).astype(np.float32),
        "profile_center_margin": center_margin.astype(np.float32),
    }


def temporal_axial_continuity_features(
    base_t: np.ndarray,
    base_zyx: np.ndarray,
    *,
    offsets: Sequence[float] = DEFAULT_AXIAL_OFFSETS,
    yx_radius_um: float = 12.0,
    topk_yx: int = 4,
    voxel_size_um_zyx: np.ndarray = VOXEL_SIZE_UM_ZYX,
) -> dict[str, np.ndarray]:
    """Measure how much a shared Z offset improves adjacent-frame continuity.

    For each node, candidate neighbors are selected only by Y/X distance.  The
    same candidate Z offset is then scored against the closest predecessor and
    successor.  A large positive gain flags a peak whose detected Z coordinate
    is inconsistent with its local temporal neighborhood.
    """

    times = _as_1d(base_t, "base_t", np.int32)
    coordinates = _as_coords(base_zyx, "base_zyx").astype(np.float64)
    axial_offsets = _validate_offsets(offsets).astype(np.float64)
    if len(times) != len(coordinates):
        raise ValueError("base_t and base_zyx length mismatch")
    if yx_radius_um <= 0:
        raise ValueError("yx_radius_um must be positive")
    if topk_yx < 1:
        raise ValueError("topk_yx must be at least one")

    scale = np.asarray(voxel_size_um_zyx, dtype=np.float64).reshape(3)
    offset_costs = np.zeros((len(times), len(axial_offsets)), dtype=np.float64)
    direction_count = np.zeros(len(times), dtype=np.int8)
    baseline_nearest = np.full((len(times), 2), np.nan, dtype=np.float64)
    best_direction_offset = np.full((len(times), 2), np.nan, dtype=np.float64)
    time_to_index = {
        int(time): np.flatnonzero(times == time)
        for time in np.unique(times)
    }

    for node_index, (time, coordinate) in enumerate(zip(times.tolist(), coordinates)):
        for direction_slot, adjacent_time in enumerate((int(time) - 1, int(time) + 1)):
            adjacent_index = time_to_index.get(adjacent_time)
            if adjacent_index is None or len(adjacent_index) == 0:
                continue
            yx_delta_um = (
                coordinates[adjacent_index, 1:] - coordinate[None, 1:]
            ) * scale[None, 1:]
            yx_distance = np.linalg.norm(yx_delta_um, axis=1)
            allowed = np.flatnonzero(yx_distance <= float(yx_radius_um))
            if len(allowed) == 0:
                continue
            ordered = allowed[
                np.lexsort((adjacent_index[allowed], yx_distance[allowed]))
            ][:topk_yx]
            neighbor_coordinates = coordinates[adjacent_index[ordered]]

            cost_by_offset = np.empty(len(axial_offsets), dtype=np.float64)
            for offset_index, offset in enumerate(axial_offsets):
                shifted = coordinate.copy()
                shifted[0] += offset
                distances = np.linalg.norm(
                    (neighbor_coordinates - shifted[None, :]) * scale[None, :],
                    axis=1,
                )
                cost_by_offset[offset_index] = float(distances.min())
            offset_costs[node_index] += cost_by_offset
            direction_count[node_index] += 1
            zero_index = int(np.flatnonzero(np.isclose(axial_offsets, 0.0))[0])
            baseline_nearest[node_index, direction_slot] = cost_by_offset[zero_index]
            best_direction_offset[node_index, direction_slot] = axial_offsets[
                int(np.argmin(cost_by_offset))
            ]

    valid = direction_count > 0
    zero_index = int(np.flatnonzero(np.isclose(axial_offsets, 0.0))[0])
    baseline_cost = np.full(len(times), np.nan, dtype=np.float64)
    best_cost = np.full(len(times), np.nan, dtype=np.float64)
    best_offset = np.zeros(len(times), dtype=np.float64)
    baseline_cost[valid] = offset_costs[valid, zero_index] / direction_count[valid]
    best_offset_index = np.argmin(offset_costs, axis=1)
    best_cost[valid] = (
        offset_costs[np.flatnonzero(valid), best_offset_index[valid]]
        / direction_count[valid]
    )
    best_offset[valid] = axial_offsets[best_offset_index[valid]]
    gain = np.zeros(len(times), dtype=np.float64)
    gain[valid] = baseline_cost[valid] - best_cost[valid]

    disagreement = np.zeros(len(times), dtype=np.float64)
    has_both = np.isfinite(best_direction_offset).all(axis=1)
    disagreement[has_both] = np.abs(
        best_direction_offset[has_both, 0] - best_direction_offset[has_both, 1]
    )

    return {
        "continuity_direction_count": direction_count,
        "continuity_baseline_distance_um": baseline_cost.astype(np.float32),
        "continuity_best_distance_um": best_cost.astype(np.float32),
        "continuity_gain_um": gain.astype(np.float32),
        "continuity_best_offset_z": best_offset.astype(np.float32),
        "continuity_abs_best_offset_z": np.abs(best_offset).astype(np.float32),
        "continuity_offset_disagreement_z": disagreement.astype(np.float32),
        "nearest_previous_distance_um": baseline_nearest[:, 0].astype(np.float32),
        "nearest_next_distance_um": baseline_nearest[:, 1].astype(np.float32),
    }


def percentile_rank(values: np.ndarray, *, higher_is_priority: bool = True) -> np.ndarray:
    """Return deterministic ranks in [0, 1], with one meaning highest priority."""

    array = _as_1d(values, "values", np.float64)
    if len(array) == 0:
        return np.empty(0, dtype=np.float32)
    finite = np.isfinite(array)
    sanitized = array.copy()
    fill = float(np.nanmin(sanitized[finite])) if finite.any() else 0.0
    sanitized[~finite] = fill
    order = np.lexsort((np.arange(len(array)), sanitized))
    ranks = np.empty(len(array), dtype=np.float64)
    ranks[order] = np.arange(len(array), dtype=np.float64)
    if len(array) > 1:
        ranks /= len(array) - 1
    if not higher_is_priority:
        ranks = 1.0 - ranks
    return ranks.astype(np.float32)


def lexicographic_percentile_rank(
    *signals: np.ndarray,
    higher_is_priority: Sequence[bool] | None = None,
) -> np.ndarray:
    """Rank by ordered signals without letting a tie breaker cross a primary tier.

    The first signal is the most important. Later signals are consulted only
    when every earlier value ties, and the original index is the final stable
    tie breaker. This is useful for discrete axial-offset priorities whose
    large tied groups should not be cut by array order alone.
    """

    if not signals:
        raise ValueError("At least one ranking signal is required")
    arrays = [
        _as_1d(values, f"signals[{index}]", np.float64)
        for index, values in enumerate(signals)
    ]
    lengths = {len(values) for values in arrays}
    if len(lengths) != 1:
        raise ValueError("All ranking signals must have equal length")
    length = next(iter(lengths))
    if length == 0:
        return np.empty(0, dtype=np.float32)

    directions = (
        tuple(True for _ in arrays)
        if higher_is_priority is None
        else tuple(bool(value) for value in higher_is_priority)
    )
    if len(directions) != len(arrays):
        raise ValueError("higher_is_priority must match the number of signals")

    sanitized: list[np.ndarray] = []
    for values, prefer_high in zip(arrays, directions):
        finite = np.isfinite(values)
        if finite.any():
            finite_values = values[finite]
            fill = (
                float(np.min(finite_values))
                if prefer_high
                else float(np.max(finite_values))
            )
        else:
            fill = 0.0
        clean = values.copy()
        clean[~finite] = fill
        sanitized.append(clean if prefer_high else -clean)

    order = np.lexsort(
        tuple([np.arange(length, dtype=np.int64), *reversed(sanitized)])
    )
    ranks = np.empty(length, dtype=np.float64)
    ranks[order] = np.arange(length, dtype=np.float64)
    if length > 1:
        ranks /= length - 1
    return ranks.astype(np.float32)


def combine_ranked_rescue_signals(
    signals: Mapping[str, np.ndarray],
    *,
    weights: Mapping[str, float] | None = None,
    lower_is_priority: Sequence[str] = ("profile_center_margin",),
) -> np.ndarray:
    """Combine heterogeneous test-time signals through weighted rank averaging."""

    if not signals:
        raise ValueError("At least one rescue signal is required")
    lengths = {len(_as_1d(value, name)) for name, value in signals.items()}
    if len(lengths) != 1:
        raise ValueError("All rescue signals must have equal length")
    weight_map = dict(weights or {})
    unknown_weights = set(weight_map).difference(signals)
    if unknown_weights:
        raise ValueError(f"Unknown signal weights: {sorted(unknown_weights)}")

    total = np.zeros(next(iter(lengths)), dtype=np.float64)
    total_weight = 0.0
    low_priority_names = set(lower_is_priority)
    for name, values in signals.items():
        weight = float(weight_map.get(name, 1.0))
        if weight < 0:
            raise ValueError("Signal weights must be non-negative")
        if weight == 0:
            continue
        total += weight * percentile_rank(
            values,
            higher_is_priority=name not in low_priority_names,
        )
        total_weight += weight
    if total_weight == 0:
        raise ValueError("At least one signal weight must be positive")
    return (total / total_weight).astype(np.float32)


def select_rescue_mask_by_budget(
    node_t: np.ndarray,
    priority: np.ndarray,
    budget_fraction: float,
    *,
    per_frame: bool = False,
) -> np.ndarray:
    """Select the highest-priority groups under a deterministic rescue budget."""

    times = _as_1d(node_t, "node_t", np.int32)
    scores = _as_1d(priority, "priority", np.float64)
    if len(times) != len(scores):
        raise ValueError("node_t and priority length mismatch")
    if not 0.0 <= float(budget_fraction) <= 1.0:
        raise ValueError("budget_fraction must be between zero and one")

    selected = np.zeros(len(times), dtype=bool)
    partitions = (
        [np.flatnonzero(times == time) for time in np.unique(times)]
        if per_frame
        else [np.arange(len(times), dtype=np.int64)]
    )
    for indices in partitions:
        count = int(np.ceil(float(budget_fraction) * len(indices)))
        if count == 0:
            continue
        order = np.lexsort((indices, -scores[indices]))
        selected[indices[order[:count]]] = True
    return selected
