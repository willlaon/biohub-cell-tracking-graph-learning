"""Constraint-aware decoding and validation metrics for Biohub BC policies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import torch

from .bc_model import GraphTensors, PolicyOutput
from .grouped_cache import EVENT_DIVIDE


@dataclass(frozen=True)
class DecodeConfig:
    edge_threshold: float = 0.50
    division_threshold: float = 0.65
    maximum_children: int = 2

    def __post_init__(self) -> None:
        if not 0.0 <= self.edge_threshold <= 1.0:
            raise ValueError("edge_threshold must be in [0, 1]")
        if not 0.0 <= self.division_threshold <= 1.0:
            raise ValueError("division_threshold must be in [0, 1]")
        if self.maximum_children not in (1, 2):
            raise ValueError("maximum_children must be one or two")


@dataclass(frozen=True)
class DecodedGraph:
    coordinates_zyx: np.ndarray
    edges: np.ndarray
    edge_probability: np.ndarray
    event_division_probability: np.ndarray
    axial_action: np.ndarray
    edge_indices: np.ndarray | None = None


@dataclass(frozen=True)
class PreparedPolicyDecode:
    """Policy outputs converted once for repeated constrained decoding."""

    coordinates_zyx: np.ndarray
    edge_index: np.ndarray
    edge_probability: np.ndarray
    event_division_probability: np.ndarray
    axial_action: np.ndarray
    edge_order: np.ndarray


def _sigmoid(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def prepare_policy_decode(
    arrays: Mapping[str, np.ndarray],
    output: PolicyOutput,
) -> PreparedPolicyDecode:
    """Convert logits and sort candidate edges once for a threshold grid."""

    axial_logits = output.axial_logits.detach().cpu().numpy()
    axial_action = np.argmax(axial_logits, axis=1).astype(np.int16)
    action_offsets = np.asarray(arrays["axial_action_offsets"], dtype=np.float32)
    coordinates = np.asarray(arrays["group_base_zyx"], dtype=np.float32).copy()
    coordinates[:, 0] += action_offsets[axial_action]

    event_probability = torch.softmax(output.event_logits, dim=-1)[:, EVENT_DIVIDE]
    event_probability_np = event_probability.detach().cpu().numpy().astype(np.float32)
    edge_probability = torch.sigmoid(output.edge_logits).detach().cpu().numpy()
    edge_index = np.asarray(arrays["edge_index"], dtype=np.int32).reshape(-1, 2)

    order = np.lexsort(
        (
            edge_index[:, 1] if len(edge_index) else np.empty(0),
            edge_index[:, 0] if len(edge_index) else np.empty(0),
            -edge_probability,
        )
    )
    return PreparedPolicyDecode(
        coordinates_zyx=coordinates,
        edge_index=edge_index,
        edge_probability=edge_probability,
        event_division_probability=event_probability_np,
        axial_action=axial_action,
        edge_order=order,
    )


def decode_prepared_policy(
    prepared: PreparedPolicyDecode,
    config: DecodeConfig = DecodeConfig(),
) -> DecodedGraph:
    """Greedily select legal edges from one prepared policy prediction."""

    coordinates = prepared.coordinates_zyx
    edge_index = prepared.edge_index
    edge_probability = prepared.edge_probability
    event_probability_np = prepared.event_division_probability
    child_count = np.zeros(len(coordinates), dtype=np.int8)
    parent_used = np.zeros(len(coordinates), dtype=bool)
    selected: list[int] = []
    for edge in prepared.edge_order.tolist():
        probability = float(edge_probability[edge])
        if probability < config.edge_threshold:
            break
        source, target = (int(value) for value in edge_index[edge])
        child_limit = 1
        if (
            config.maximum_children >= 2
            and event_probability_np[source] >= config.division_threshold
        ):
            child_limit = 2
        if child_count[source] >= child_limit or parent_used[target]:
            continue
        selected.append(edge)
        child_count[source] += 1
        parent_used[target] = True

    selected_array = np.asarray(selected, dtype=np.int64)
    return DecodedGraph(
        coordinates_zyx=coordinates,
        edges=edge_index[selected_array]
        if len(selected_array)
        else np.empty((0, 2), dtype=np.int32),
        edge_probability=edge_probability[selected_array]
        if len(selected_array)
        else np.empty(0, dtype=np.float32),
        event_division_probability=event_probability_np,
        axial_action=prepared.axial_action,
        edge_indices=selected_array,
    )


def decode_policy(
    arrays: Mapping[str, np.ndarray],
    output: PolicyOutput,
    graph: GraphTensors,
    config: DecodeConfig = DecodeConfig(),
) -> DecodedGraph:
    """Prepare and decode one policy prediction."""

    del graph  # Kept in the public signature for existing notebook callers.
    return decode_prepared_policy(
        prepare_policy_decode(arrays, output),
        config,
    )


def decode_primary_baseline(
    arrays: Mapping[str, np.ndarray],
    *,
    edge_threshold: float = 0.48,
    maximum_children: int = 2,
) -> DecodedGraph:
    """Decode the frozen primary probabilities without learned BC residuals."""

    edge_index = np.asarray(arrays["edge_index"], dtype=np.int32).reshape(-1, 2)
    probability = np.asarray(arrays["edge_model_prob"], dtype=np.float32)
    known = np.asarray(arrays["edge_model_prob_known_mask"], dtype=bool)
    probability = np.where(known, probability, 0.0)
    order = np.lexsort(
        (
            edge_index[:, 1] if len(edge_index) else np.empty(0),
            edge_index[:, 0] if len(edge_index) else np.empty(0),
            -probability,
        )
    )
    child_count = np.zeros(len(arrays["group_t"]), dtype=np.int8)
    parent_used = np.zeros(len(arrays["group_t"]), dtype=bool)
    selected: list[int] = []
    for edge in order.tolist():
        if float(probability[edge]) < edge_threshold:
            break
        source, target = (int(value) for value in edge_index[edge])
        if child_count[source] >= maximum_children or parent_used[target]:
            continue
        selected.append(edge)
        child_count[source] += 1
        parent_used[target] = True
    selected_array = np.asarray(selected, dtype=np.int64)
    return DecodedGraph(
        coordinates_zyx=np.asarray(arrays["group_base_zyx"], dtype=np.float32).copy(),
        edges=edge_index[selected_array]
        if len(selected_array)
        else np.empty((0, 2), dtype=np.int32),
        edge_probability=probability[selected_array]
        if len(selected_array)
        else np.empty(0, dtype=np.float32),
        event_division_probability=np.zeros(len(arrays["group_t"]), dtype=np.float32),
        axial_action=np.flatnonzero(
            np.isclose(np.asarray(arrays["axial_action_offsets"]), 0.0)
        ).astype(np.int16).repeat(len(arrays["group_t"])),
        edge_indices=selected_array,
    )


def known_graph_metrics(
    arrays: Mapping[str, np.ndarray],
    decoded: DecodedGraph,
) -> dict[str, float | int]:
    """Score decoded edges against sparse-safe known candidate labels."""

    edge_index = np.asarray(arrays["edge_index"], dtype=np.int32).reshape(-1, 2)
    known = np.asarray(arrays["edge_known_mask"], dtype=bool)
    labels = np.asarray(arrays["edge_label"], dtype=np.int8)
    positive = labels == 1
    if decoded.edge_indices is not None:
        selected_indices = np.asarray(decoded.edge_indices, dtype=np.int64)
    else:
        edge_lookup = {
            (int(source), int(target)): index
            for index, (source, target) in enumerate(edge_index.tolist())
        }
        selected_indices = np.asarray(
            [
                edge_lookup[(int(source), int(target))]
                for source, target in decoded.edges.tolist()
                if (int(source), int(target)) in edge_lookup
            ],
            dtype=np.int64,
        )
    selected_known = (
        selected_indices[known[selected_indices]]
        if len(selected_indices)
        else selected_indices
    )
    true_positive = int(np.count_nonzero(positive[selected_known]))
    false_positive = int(len(selected_known) - true_positive)
    false_negative = int(np.count_nonzero(known & positive) - true_positive)
    denominator = true_positive + false_positive + false_negative

    event_known = np.asarray(arrays["event_known_mask"], dtype=bool)
    event_label = np.asarray(arrays["event_label"], dtype=np.int8)
    predicted_children = np.zeros(len(arrays["group_t"]), dtype=np.int8)
    if len(decoded.edges):
        np.add.at(predicted_children, decoded.edges[:, 0], 1)
    predicted_division = predicted_children >= 2
    gt_division = event_label == EVENT_DIVIDE
    division_tp = int(np.count_nonzero(predicted_division & event_known & gt_division))
    division_fp = int(np.count_nonzero(predicted_division & event_known & ~gt_division))
    division_fn = int(np.count_nonzero(~predicted_division & event_known & gt_division))
    division_denominator = division_tp + division_fp + division_fn

    axial_known = np.asarray(arrays["group_axial_known_mask"], dtype=bool)
    axial_target = np.asarray(arrays["group_axial_target_class"], dtype=np.int64)
    axial_correct = int(
        np.count_nonzero(
            axial_known & (decoded.axial_action.astype(np.int64) == axial_target)
        )
    )
    return {
        "edge_tp": true_positive,
        "edge_fp": false_positive,
        "edge_fn": false_negative,
        "edge_jaccard": true_positive / denominator if denominator else float("nan"),
        "division_tp": division_tp,
        "division_fp": division_fp,
        "division_fn": division_fn,
        "division_jaccard": (
            division_tp / division_denominator
            if division_denominator
            else float("nan")
        ),
        "known_axial": int(np.count_nonzero(axial_known)),
        "axial_accuracy": (
            axial_correct / np.count_nonzero(axial_known)
            if np.any(axial_known)
            else float("nan")
        ),
        "selected_edges": int(len(decoded.edges)),
    }


def aggregate_known_metrics(
    rows: list[Mapping[str, float | int]],
) -> dict[str, float | int]:
    edge_tp = sum(int(row["edge_tp"]) for row in rows)
    edge_fp = sum(int(row["edge_fp"]) for row in rows)
    edge_fn = sum(int(row["edge_fn"]) for row in rows)
    div_tp = sum(int(row["division_tp"]) for row in rows)
    div_fp = sum(int(row["division_fp"]) for row in rows)
    div_fn = sum(int(row["division_fn"]) for row in rows)
    edge_denominator = edge_tp + edge_fp + edge_fn
    division_denominator = div_tp + div_fp + div_fn
    edge_jaccard = edge_tp / edge_denominator if edge_denominator else float("nan")
    division_jaccard = (
        div_tp / division_denominator if division_denominator else float("nan")
    )
    axial_weights = [int(row["known_axial"]) for row in rows]
    axial_total = sum(axial_weights)
    axial_accuracy = (
        sum(
            weight * float(row["axial_accuracy"])
            for weight, row in zip(axial_weights, rows)
            if weight
        )
        / axial_total
        if axial_total
        else float("nan")
    )
    return {
        "edge_tp": edge_tp,
        "edge_fp": edge_fp,
        "edge_fn": edge_fn,
        "edge_jaccard": edge_jaccard,
        "division_tp": div_tp,
        "division_fp": div_fp,
        "division_fn": div_fn,
        "division_jaccard": division_jaccard,
        "known_axial": axial_total,
        "axial_accuracy": axial_accuracy,
        "bc_gate_score": (
            edge_jaccard
            + (0.1 * division_jaccard if division_jaccard == division_jaccard else 0.0)
        ),
    }
