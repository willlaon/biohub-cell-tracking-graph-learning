"""GT-only residual graph-edit actions for Biohub BC and PPO.

The observation graph and the frozen V40 selection are test-time features.
Sparse GT is consulted only here to construct masked expert actions.  Replaying
the actions must reconstruct every annotation-safe source subgraph exactly.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Iterable, Mapping

import numpy as np

from .grouped_cache import EVENT_DIVIDE


class GraphEditType(IntEnum):
    KEEP = 0
    SWAP = 1
    DROP = 2
    GAP = 3
    DIVISION = 4


@dataclass(frozen=True)
class GraphEditAction:
    source_group: int
    action_type: GraphEditType
    remove_edge_indices: tuple[int, ...] = ()
    add_edge_indices: tuple[int, ...] = ()
    add_gap_edge_indices: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if self.source_group < 0:
            raise ValueError("source_group must be non-negative")
        if self.action_type == GraphEditType.KEEP and (
            self.remove_edge_indices
            or self.add_edge_indices
            or self.add_gap_edge_indices
        ):
            raise ValueError("KEEP cannot add or remove edges")
        if self.action_type == GraphEditType.GAP and not self.add_gap_edge_indices:
            raise ValueError("GAP requires at least one positive gap edge")
        if self.action_type != GraphEditType.GAP and self.add_gap_edge_indices:
            raise ValueError("Only GAP may add a gap edge")


def _edge_lookup(edge_index: np.ndarray) -> dict[tuple[int, int], int]:
    lookup: dict[tuple[int, int], int] = {}
    for index, (source, target) in enumerate(edge_index.tolist()):
        pair = (int(source), int(target))
        if pair in lookup:
            raise ValueError(f"Duplicate candidate edge: {pair}")
        lookup[pair] = index
    return lookup


def _known_event_targets(
    arrays: Mapping[str, np.ndarray],
) -> dict[int, tuple[int, ...]]:
    labels = np.asarray(arrays["event_label"], dtype=np.int8)
    known = np.asarray(arrays["event_known_mask"], dtype=bool)
    children = np.asarray(arrays["event_child_index"], dtype=np.int32)
    targets: dict[int, tuple[int, ...]] = {}
    for source in np.flatnonzero(known).tolist():
        count = 2 if int(labels[source]) == EVENT_DIVIDE else 1
        selected = tuple(sorted(int(value) for value in children[source, :count]))
        if len(selected) != count or len(set(selected)) != count or min(selected) < 0:
            raise ValueError(f"Malformed known event for source {source}")
        targets[int(source)] = selected
    return targets


def _positive_gap_edges(
    arrays: Mapping[str, np.ndarray],
) -> dict[int, tuple[int, ...]]:
    required = {"gap_edge_index", "gap_edge_label", "gap_edge_known_mask"}
    if not required.issubset(arrays):
        return {}
    gap_edges = np.asarray(arrays["gap_edge_index"], dtype=np.int32).reshape(-1, 2)
    labels = np.asarray(arrays["gap_edge_label"], dtype=np.int8).reshape(-1)
    known = np.asarray(arrays["gap_edge_known_mask"], dtype=bool).reshape(-1)
    if not (len(gap_edges) == len(labels) == len(known)):
        raise ValueError("Gap edge arrays have inconsistent lengths")
    by_source: dict[int, list[int]] = {}
    for index in np.flatnonzero(known & (labels == 1)).tolist():
        source = int(gap_edges[index, 0])
        by_source.setdefault(source, []).append(int(index))
    return {
        source: tuple(indices)
        for source, indices in by_source.items()
    }


def build_oracle_source_supervision_mask(
    arrays: Mapping[str, np.ndarray],
    source_editable_mask: np.ndarray,
) -> np.ndarray:
    """Mask known GT events that cannot be expressed by the candidate graph."""

    editable = np.asarray(source_editable_mask, dtype=bool).reshape(-1).copy()
    group_count = len(np.asarray(arrays["event_label"]).reshape(-1))
    if len(editable) != group_count:
        raise ValueError("source_editable_mask must align with graph groups")
    candidate_pairs = {
        (int(source), int(target))
        for source, target in np.asarray(
            arrays["edge_index"],
            dtype=np.int32,
        ).reshape(-1, 2)
    }
    hidden_target = np.asarray(
        arrays.get(
            "v40_hidden_occupied_target_mask",
            np.zeros(group_count, dtype=bool),
        ),
        dtype=bool,
    )
    for source, targets in _known_event_targets(arrays).items():
        if any(
            (source, target) not in candidate_pairs
            or hidden_target[target]
            for target in targets
        ):
            editable[source] = False
    return editable


def build_gap_oracle_arrays(
    arrays: Mapping[str, np.ndarray],
    *,
    gt_node_ids: np.ndarray,
    gt_times: np.ndarray,
    gt_edges: np.ndarray,
) -> dict[str, np.ndarray]:
    """Find positive t-to-t+2 gaps whose intermediate GT node is unmatched."""

    ids = np.asarray(gt_node_ids, dtype=np.int64).reshape(-1)
    times = np.asarray(gt_times, dtype=np.int32).reshape(-1)
    edges = np.asarray(gt_edges, dtype=np.int64).reshape(-1, 2)
    if len(ids) != len(times):
        raise ValueError("GT IDs and times have inconsistent lengths")
    time_by_id = {
        int(node_id): int(time)
        for node_id, time in zip(ids.tolist(), times.tolist())
    }
    children: dict[int, list[int]] = {}
    for source, target in edges.tolist():
        source = int(source)
        target = int(target)
        if (
            source in time_by_id
            and target in time_by_id
            and time_by_id[target] == time_by_id[source] + 1
        ):
            children.setdefault(source, []).append(target)

    group_gt_id = np.asarray(arrays["group_gt_id"], dtype=np.int64)
    group_t = np.asarray(arrays["group_t"], dtype=np.int32)
    group_by_gt = {
        int(gt_id): int(group)
        for group, gt_id in enumerate(group_gt_id.tolist())
        if int(gt_id) >= 0
    }
    positive: set[tuple[int, int]] = set()
    for gt_source, source_group in group_by_gt.items():
        source_children = children.get(gt_source, [])
        if len(source_children) != 1:
            continue
        middle = int(source_children[0])
        if middle in group_by_gt:
            continue
        middle_children = children.get(middle, [])
        if len(middle_children) != 1:
            continue
        target = int(middle_children[0])
        target_group = group_by_gt.get(target)
        if target_group is None:
            continue
        if int(group_t[target_group]) != int(group_t[source_group]) + 2:
            continue
        positive.add((source_group, target_group))

    gap_edge_index = np.asarray(
        sorted(positive),
        dtype=np.int32,
    ).reshape(-1, 2)
    return {
        "gap_edge_index": gap_edge_index,
        "gap_edge_label": np.ones(len(gap_edge_index), dtype=np.int8),
        "gap_edge_known_mask": np.ones(len(gap_edge_index), dtype=bool),
    }


def derive_graph_edit_oracle(
    arrays: Mapping[str, np.ndarray],
    baseline_selected_mask: np.ndarray,
    *,
    source_editable_mask: np.ndarray | None = None,
) -> list[GraphEditAction]:
    """Derive minimal source-wise edits from frozen V40 to annotation-safe GT."""

    edge_index = np.asarray(arrays["edge_index"], dtype=np.int32).reshape(-1, 2)
    baseline = np.asarray(baseline_selected_mask, dtype=bool).reshape(-1)
    if len(baseline) != len(edge_index):
        raise ValueError("baseline_selected_mask must align with edge_index")
    lookup = _edge_lookup(edge_index)
    expected_by_source = _known_event_targets(arrays)
    gap_by_source = _positive_gap_edges(arrays)
    if source_editable_mask is not None:
        editable = np.asarray(source_editable_mask, dtype=bool).reshape(-1)
        group_count = len(np.asarray(arrays["event_label"]).reshape(-1))
        if len(editable) != group_count:
            raise ValueError("source_editable_mask must align with graph groups")
        expected_by_source = {
            source: targets
            for source, targets in expected_by_source.items()
            if editable[source]
        }
        gap_by_source = {
            source: indices
            for source, indices in gap_by_source.items()
            if editable[source]
        }
    baseline_by_source: dict[int, set[int]] = {}
    baseline_indices_by_source: dict[int, set[int]] = {}
    for edge in np.flatnonzero(baseline).tolist():
        source, target = (int(value) for value in edge_index[edge])
        baseline_by_source.setdefault(source, set()).add(target)
        baseline_indices_by_source.setdefault(source, set()).add(int(edge))

    sources = sorted(set(expected_by_source) | set(gap_by_source))
    actions: list[GraphEditAction] = []
    event_label = np.asarray(arrays["event_label"], dtype=np.int8)
    for source in sources:
        current_targets = baseline_by_source.get(source, set())
        current_edges = baseline_indices_by_source.get(source, set())
        expected_targets = set(expected_by_source.get(source, ()))
        expected_edges = {
            lookup[(source, target)]
            for target in expected_targets
            if (source, target) in lookup
        }
        missing_expected = expected_targets.difference(
            int(edge_index[index, 1]) for index in expected_edges
        )
        if missing_expected and source not in gap_by_source:
            raise ValueError(
                f"Known source {source} has non-candidate GT children "
                f"{sorted(missing_expected)} without a GAP action"
            )

        remove_edges = tuple(sorted(current_edges - expected_edges))
        add_edges = tuple(sorted(expected_edges - current_edges))
        if (
            current_targets == expected_targets
            and source not in gap_by_source
        ):
            action_type = GraphEditType.KEEP
        elif source in gap_by_source and not expected_targets:
            action_type = GraphEditType.GAP
        elif (
            source in expected_by_source
            and int(event_label[source]) == EVENT_DIVIDE
        ):
            action_type = GraphEditType.DIVISION
        elif add_edges:
            action_type = GraphEditType.SWAP
        elif remove_edges:
            action_type = GraphEditType.DROP
        else:
            action_type = GraphEditType.KEEP
        actions.append(
            GraphEditAction(
                source_group=int(source),
                action_type=action_type,
                remove_edge_indices=remove_edges,
                add_edge_indices=add_edges,
                add_gap_edge_indices=gap_by_source.get(source, ()),
            )
        )

    replay_graph_edit_oracle(
        arrays,
        baseline,
        actions,
        source_editable_mask=source_editable_mask,
    )
    return actions


def replay_graph_edit_oracle(
    arrays: Mapping[str, np.ndarray],
    baseline_selected_mask: np.ndarray,
    actions: Iterable[GraphEditAction],
    *,
    source_editable_mask: np.ndarray | None = None,
) -> tuple[set[tuple[int, int]], set[tuple[int, int]]]:
    """Replay oracle edits and verify all known adjacent/gap source subgraphs."""

    edge_index = np.asarray(arrays["edge_index"], dtype=np.int32).reshape(-1, 2)
    selected = set(np.flatnonzero(np.asarray(baseline_selected_mask, dtype=bool)))
    gap_edges = np.asarray(
        arrays.get("gap_edge_index", np.empty((0, 2), dtype=np.int32)),
        dtype=np.int32,
    ).reshape(-1, 2)
    selected_gap: set[int] = set()
    seen_sources: set[int] = set()
    for action in actions:
        source = int(action.source_group)
        if source in seen_sources:
            raise ValueError(f"Source {source} was edited twice")
        for edge in action.remove_edge_indices:
            if not 0 <= edge < len(edge_index) or int(edge_index[edge, 0]) != source:
                raise ValueError(f"Invalid removed edge {edge} for source {source}")
            selected.discard(int(edge))
        for edge in action.add_edge_indices:
            if not 0 <= edge < len(edge_index) or int(edge_index[edge, 0]) != source:
                raise ValueError(f"Invalid added edge {edge} for source {source}")
            selected.add(int(edge))
        for edge in action.add_gap_edge_indices:
            if not 0 <= edge < len(gap_edges) or int(gap_edges[edge, 0]) != source:
                raise ValueError(f"Invalid GAP edge {edge} for source {source}")
            selected_gap.add(int(edge))
        seen_sources.add(source)

    adjacent_pairs = {
        (int(edge_index[index, 0]), int(edge_index[index, 1]))
        for index in selected
    }
    gap_pairs = {
        (int(gap_edges[index, 0]), int(gap_edges[index, 1]))
        for index in selected_gap
    }
    expected_by_source = _known_event_targets(arrays)
    editable: np.ndarray | None = None
    if source_editable_mask is not None:
        editable = np.asarray(source_editable_mask, dtype=bool).reshape(-1)
        if len(editable) != len(np.asarray(arrays["event_label"]).reshape(-1)):
            raise ValueError("source_editable_mask must align with graph groups")
        expected_by_source = {
            source: targets
            for source, targets in expected_by_source.items()
            if editable[source]
        }
    for source, targets in expected_by_source.items():
        actual = {
            target
            for edge_source, target in adjacent_pairs
            if edge_source == source
        }
        if actual != set(targets):
            raise ValueError(
                f"Oracle replay mismatch for source {source}: "
                f"expected={sorted(targets)}, actual={sorted(actual)}"
            )
    positive_gap = _positive_gap_edges(arrays)
    if editable is not None:
        positive_gap = {
            source: indices
            for source, indices in positive_gap.items()
            if editable[source]
        }
    for source, indices in positive_gap.items():
        adjacent_actual = {
            target
            for edge_source, target in adjacent_pairs
            if edge_source == source
        }
        if adjacent_actual:
            raise ValueError(
                f"GAP source {source} retained adjacent edges: "
                f"{sorted(adjacent_actual)}"
            )
        expected = {
            (int(gap_edges[index, 0]), int(gap_edges[index, 1]))
            for index in indices
        }
        actual = {pair for pair in gap_pairs if pair[0] == source}
        if actual != expected:
            raise ValueError(
                f"GAP replay mismatch for source {source}: "
                f"expected={sorted(expected)}, actual={sorted(actual)}"
            )
    return adjacent_pairs, gap_pairs


def summarize_graph_edit_actions(
    actions: Iterable[GraphEditAction],
) -> dict[str, int]:
    counts = {action_type.name.lower(): 0 for action_type in GraphEditType}
    total = 0
    for action in actions:
        counts[action.action_type.name.lower()] += 1
        total += 1
    return {"actions": total, **counts}


__all__ = [
    "GraphEditAction",
    "GraphEditType",
    "build_gap_oracle_arrays",
    "build_oracle_source_supervision_mask",
    "derive_graph_edit_oracle",
    "replay_graph_edit_oracle",
    "summarize_graph_edit_actions",
]
