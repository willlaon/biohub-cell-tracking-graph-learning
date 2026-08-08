"""Behavioral-cloning data contracts for grouped Biohub candidate graphs.

The detector graph is the observation available at test time. Sparse ground
truth is used only to construct known expert actions and masks. This module
keeps those responsibilities explicit so BC and later PPO share the same
action space without accidentally exposing annotations as input features.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

from .grouped_cache import (
    EVENT_CONTINUE,
    EVENT_DIVIDE,
    load_grouped_cache,
    validate_grouped_cache_arrays,
)


@dataclass(frozen=True)
class WindowSpec:
    """Half-open time window over one schema-v2 cache."""

    sample_id: str
    embryo_id: str
    frame_start: int
    frame_stop: int
    contains_division: bool

    def __post_init__(self) -> None:
        if self.frame_start >= self.frame_stop:
            raise ValueError("WindowSpec requires frame_start < frame_stop")


@dataclass(frozen=True)
class ExpertAction:
    """One canonical source/event/children action from sparse GT."""

    source_group: int
    event_type: int
    child_1: int
    child_2: int = -1

    @property
    def children(self) -> tuple[int, ...]:
        if self.event_type == EVENT_CONTINUE:
            return (self.child_1,)
        if self.event_type == EVENT_DIVIDE:
            return (self.child_1, self.child_2)
        raise ValueError(f"Unsupported expert event type: {self.event_type}")


@dataclass(frozen=True)
class CacheRecord:
    """One cache file and the identity fields needed for embryo-disjoint CV."""

    path: Path
    sample_id: str
    embryo_id: str
    split: str


def _window_starts(
    frame_start: int,
    frame_stop: int,
    *,
    window_frames: int,
    stride: int,
) -> list[int]:
    if window_frames < 2:
        raise ValueError("window_frames must be at least two")
    if stride < 1:
        raise ValueError("stride must be positive")
    frame_count = frame_stop - frame_start
    if frame_count <= window_frames:
        return [frame_start]
    last = frame_stop - window_frames
    starts = list(range(frame_start, last + 1, stride))
    if starts[-1] != last:
        starts.append(last)
    return starts


def build_window_specs(
    arrays: Mapping[str, np.ndarray],
    *,
    sample_id: str,
    embryo_id: str,
    window_frames: int = 32,
    stride: int = 16,
    division_context_before: int = 8,
) -> list[WindowSpec]:
    """Cover a full cache with sliding and division-centered training windows."""

    validate_grouped_cache_arrays(arrays)
    group_t = np.asarray(arrays["group_t"], dtype=np.int32)
    if len(group_t) == 0:
        return []
    frame_start = int(np.asarray(arrays["frame_start"]).item())
    frame_stop = int(np.asarray(arrays["frame_stop"]).item())
    if frame_stop - frame_start < 2:
        return []

    starts = set(
        _window_starts(
            frame_start,
            frame_stop,
            window_frames=window_frames,
            stride=stride,
        )
    )
    event_known = np.asarray(arrays["event_known_mask"], dtype=bool)
    event_label = np.asarray(arrays["event_label"], dtype=np.int8)
    division_times = sorted(
        {
            int(group_t[index])
            for index in np.flatnonzero(
                event_known & (event_label == EVENT_DIVIDE)
            )
        }
    )
    maximum_start = max(frame_start, frame_stop - window_frames)
    for time in division_times:
        starts.add(
            min(
                maximum_start,
                max(frame_start, time - int(division_context_before)),
            )
        )

    specs = []
    for start in sorted(starts):
        stop = min(frame_stop, start + window_frames)
        contains_division = any(start <= time and time + 1 < stop for time in division_times)
        specs.append(
            WindowSpec(
                sample_id=sample_id,
                embryo_id=embryo_id,
                frame_start=int(start),
                frame_stop=int(stop),
                contains_division=contains_division,
            )
        )
    validate_window_coverage(arrays, specs)
    return specs


def validate_window_coverage(
    arrays: Mapping[str, np.ndarray],
    windows: Sequence[WindowSpec],
) -> None:
    """Ensure every known axial, event, and edge target enters a window."""

    group_t = np.asarray(arrays["group_t"], dtype=np.int32)
    edge_index = np.asarray(arrays["edge_index"], dtype=np.int32).reshape(-1, 2)
    axial_known = np.asarray(arrays["group_axial_known_mask"], dtype=bool)
    event_known = np.asarray(arrays["event_known_mask"], dtype=bool)
    edge_known = np.asarray(arrays["edge_known_mask"], dtype=bool)
    event_label = np.asarray(arrays["event_label"], dtype=np.int8)
    event_children = np.asarray(arrays["event_child_index"], dtype=np.int32)

    covered_groups = np.zeros(len(group_t), dtype=bool)
    covered_events = np.zeros(len(group_t), dtype=bool)
    covered_edges = np.zeros(len(edge_index), dtype=bool)
    for window in windows:
        in_window = (group_t >= window.frame_start) & (group_t < window.frame_stop)
        covered_groups |= in_window
        required_children = np.where(event_label == EVENT_DIVIDE, 2, 1)
        event_complete = in_window.copy()
        for slot in range(event_children.shape[1]):
            required = slot < required_children
            child = event_children[:, slot]
            child_inside = np.zeros(len(group_t), dtype=bool)
            valid_child = child >= 0
            child_inside[valid_child] = in_window[child[valid_child]]
            event_complete &= ~required | child_inside
        covered_events |= event_complete
        if len(edge_index):
            covered_edges |= in_window[edge_index[:, 0]] & in_window[edge_index[:, 1]]

    missing_groups = np.flatnonzero(axial_known & ~covered_groups)
    missing_events = np.flatnonzero(event_known & ~covered_events)
    missing_edges = np.flatnonzero(edge_known & ~covered_edges)
    if len(missing_groups) or len(missing_events) or len(missing_edges):
        raise ValueError(
            "Training windows miss known labels: "
            f"groups={missing_groups[:8].tolist()}, "
            f"events={missing_events[:8].tolist()}, "
            f"edges={missing_edges[:8].tolist()}"
        )


def slice_grouped_cache(
    arrays: Mapping[str, np.ndarray],
    window: WindowSpec,
) -> dict[str, np.ndarray]:
    """Select one time window and remap all group and edge indices."""

    validate_grouped_cache_arrays(arrays)
    group_t = np.asarray(arrays["group_t"], dtype=np.int32)
    group_keep = (group_t >= window.frame_start) & (group_t < window.frame_stop)
    old_groups = np.flatnonzero(group_keep)
    remap = np.full(len(group_t), -1, dtype=np.int32)
    remap[old_groups] = np.arange(len(old_groups), dtype=np.int32)

    edge_index = np.asarray(arrays["edge_index"], dtype=np.int32).reshape(-1, 2)
    edge_keep = (
        group_keep[edge_index[:, 0]] & group_keep[edge_index[:, 1]]
        if len(edge_index)
        else np.empty(0, dtype=bool)
    )
    old_edges = np.flatnonzero(edge_keep)

    group_keys = {
        "group_t",
        "group_base_zyx",
        "group_score",
        "group_feature",
        "group_axial_tier",
        "group_priority",
        "group_continuity_direction_count",
        "group_continuity_baseline_distance_um",
        "group_continuity_gain_um",
        "group_continuity_best_offset_z",
        "group_continuity_abs_best_offset_z",
        "group_continuity_offset_disagreement_z",
        "group_offset_action_mask",
        "group_gt_id",
        "group_match_distance_um",
        "group_axial_target_variant_index",
        "group_axial_target_class",
        "group_axial_known_mask",
        "event_label",
        "event_known_mask",
    }
    edge_keys = {
        "edge_base_distance_um",
        "edge_min_distance_um",
        "edge_distance_tier",
        "edge_model_prob",
        "edge_model_prob_known_mask",
        "edge_best_source_variant_index",
        "edge_best_target_variant_index",
        "edge_best_source_offset_z",
        "edge_best_target_offset_z",
        "edge_label",
        "edge_known_mask",
    }
    result: dict[str, np.ndarray] = {
        "frame_start": np.asarray(window.frame_start, dtype=np.int32),
        "frame_stop": np.asarray(window.frame_stop, dtype=np.int32),
        "frame_count": np.asarray(window.frame_stop - window.frame_start, dtype=np.int32),
        "axial_action_offsets": np.asarray(arrays["axial_action_offsets"]).copy(),
    }
    for key in group_keys:
        result[key] = np.asarray(arrays[key])[old_groups].copy()
    for key in edge_keys:
        result[key] = np.asarray(arrays[key])[old_edges].copy()
    for key in (
        "v40_node_present_mask",
        "v40_node_id",
        "v40_match_distance_um",
        "v40_source_editable_mask",
        "v40_hidden_occupied_target_mask",
        "oracle_source_supervision_mask",
    ):
        if key in arrays:
            result[key] = np.asarray(arrays[key])[old_groups].copy()
    if "v40_edge_selected_mask" in arrays:
        result["v40_edge_selected_mask"] = np.asarray(
            arrays["v40_edge_selected_mask"]
        )[old_edges].copy()
    for key in (
        "official_v40_baseline_edge_tp",
        "official_v40_baseline_edge_fp",
        "official_v40_baseline_edge_fn",
        "ppo_reward_baseline_edge_tp",
        "ppo_reward_baseline_edge_fp",
        "ppo_reward_baseline_edge_fn",
    ):
        if key in arrays:
            result[key] = np.asarray(arrays[key]).copy()
    result["edge_index"] = remap[edge_index[old_edges]].astype(np.int32, copy=False)

    children = np.asarray(arrays["event_child_index"], dtype=np.int32)[old_groups].copy()
    valid_child = children >= 0
    children[valid_child] = remap[children[valid_child]]
    children[children < 0] = -1
    labels = np.asarray(result["event_label"], dtype=np.int8)
    required_children = np.where(labels == EVENT_DIVIDE, 2, 1)
    required_slots = (
        np.arange(children.shape[1], dtype=np.int32)[None, :]
        < required_children[:, None]
    )
    complete_event = np.all(~required_slots | (children >= 0), axis=1)
    result["event_known_mask"] &= complete_event
    result["event_child_index"] = children

    # Variant arrays are not policy observations. Axial actions use the fixed
    # offset classes and masks, so slicing does not need to retain variant IDs.
    return result


def expert_actions_from_arrays(
    arrays: Mapping[str, np.ndarray],
) -> list[ExpertAction]:
    """Convert all known continuation/division labels into canonical actions."""

    group_t = np.asarray(arrays["group_t"], dtype=np.int32)
    labels = np.asarray(arrays["event_label"], dtype=np.int8)
    known = np.asarray(arrays["event_known_mask"], dtype=bool)
    children = np.asarray(arrays["event_child_index"], dtype=np.int32)
    edge_index = np.asarray(arrays["edge_index"], dtype=np.int32).reshape(-1, 2)
    edge_label = np.asarray(arrays["edge_label"], dtype=np.int8)
    edge_lookup = {
        (int(source), int(target)): index
        for index, (source, target) in enumerate(edge_index.tolist())
    }

    actions: list[ExpertAction] = []
    order = sorted(np.flatnonzero(known).tolist(), key=lambda value: (group_t[value], value))
    for source in order:
        event_type = int(labels[source])
        expected = 2 if event_type == EVENT_DIVIDE else 1
        selected = [int(value) for value in children[source, :expected]]
        if len(set(selected)) != expected or any(value < 0 for value in selected):
            raise ValueError(f"Malformed expert children for source group {source}")
        for child in selected:
            edge = edge_lookup.get((source, child))
            if edge is None or int(edge_label[edge]) != 1:
                raise ValueError(
                    f"Expert child ({source}, {child}) is not a positive candidate edge"
                )
        actions.append(
            ExpertAction(
                source_group=int(source),
                event_type=event_type,
                child_1=selected[0],
                child_2=selected[1] if expected == 2 else -1,
            )
        )
    replay_expert_actions(arrays, actions)
    return actions


def replay_expert_actions(
    arrays: Mapping[str, np.ndarray],
    actions: Iterable[ExpertAction],
) -> set[tuple[int, int]]:
    """Replay actions under hard masks and return the reconstructed edge set."""

    group_t = np.asarray(arrays["group_t"], dtype=np.int32)
    edge_index = np.asarray(arrays["edge_index"], dtype=np.int32).reshape(-1, 2)
    candidates = {
        (int(source), int(target))
        for source, target in edge_index.tolist()
    }
    processed_sources: set[int] = set()
    occupied_targets: set[int] = set()
    selected: set[tuple[int, int]] = set()

    for action in actions:
        source = int(action.source_group)
        if source in processed_sources:
            raise ValueError(f"Source group {source} was processed twice")
        if action.event_type not in (EVENT_CONTINUE, EVENT_DIVIDE):
            raise ValueError(f"Invalid event type {action.event_type}")
        children = action.children
        if len(set(children)) != len(children):
            raise ValueError("A division must choose two distinct children")
        for child in children:
            pair = (source, int(child))
            if pair not in candidates:
                raise ValueError(f"Expert action selects a non-candidate edge {pair}")
            if group_t[child] != group_t[source] + 1:
                raise ValueError(f"Expert action is not adjacent in time: {pair}")
            if child in occupied_targets:
                raise ValueError(f"Child group {child} already has a parent")
            occupied_targets.add(int(child))
            selected.add(pair)
        processed_sources.add(source)

    expected = set()
    children = np.asarray(arrays["event_child_index"], dtype=np.int32)
    labels = np.asarray(arrays["event_label"], dtype=np.int8)
    known = np.asarray(arrays["event_known_mask"], dtype=bool)
    for source in np.flatnonzero(known):
        count = 2 if int(labels[source]) == EVENT_DIVIDE else 1
        expected.update((int(source), int(child)) for child in children[source, :count])
    if selected != expected:
        missing = sorted(expected - selected)
        extra = sorted(selected - expected)
        raise ValueError(
            f"Expert replay mismatch: missing={missing[:8]}, extra={extra[:8]}"
        )
    return selected


def discover_cache_records(
    root: str | Path,
    *,
    split: str = "train",
) -> list[CacheRecord]:
    """Read cache identity metadata without retaining graph arrays in memory."""

    records: list[CacheRecord] = []
    for path in sorted(Path(root).rglob("*.npz")):
        _, metadata = load_grouped_cache(path)
        sample_id = str(metadata.get("sample_id", path.stem))
        embryo_id = str(metadata.get("embryo_id", sample_id.split("_", 1)[0]))
        cache_split = str(metadata.get("split", split))
        if cache_split != split:
            continue
        records.append(
            CacheRecord(
                path=path,
                sample_id=sample_id,
                embryo_id=embryo_id,
                split=cache_split,
            )
        )
    return records
