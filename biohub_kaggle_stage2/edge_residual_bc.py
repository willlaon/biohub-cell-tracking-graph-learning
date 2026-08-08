"""Edge-only residual BC over a frozen V40 graph."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Mapping

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch import nn
import torch.nn.functional as F

from .bc_model import GraphTensors, MessageBlock, graph_tensors_from_arrays
from .graph_edit_oracle import (
    GraphEditType,
    derive_graph_edit_oracle,
)
from .grouped_cache import EVENT_DIVIDE


EDGE_ACTIONS = (
    GraphEditType.KEEP,
    GraphEditType.SWAP,
    GraphEditType.DROP,
)
EDGE_ACTION_TO_CLASS = {
    action: index for index, action in enumerate(EDGE_ACTIONS)
}


@dataclass(frozen=True)
class EdgeResidualConfig:
    node_input_dim: int = 44
    edge_input_dim: int = 12
    hidden_dim: int = 192
    message_passing_layers: int = 4
    dropout: float = 0.10
    baseline_logit_magnitude: float = 4.0

    def to_dict(self) -> dict[str, int | float]:
        return asdict(self)


@dataclass
class EdgeResidualOutput:
    action_logits: torch.Tensor
    edge_logits: torch.Tensor
    node_embedding: torch.Tensor | None = None


@dataclass(frozen=True)
class EdgeOnlyTargets:
    source_action_target: np.ndarray
    source_action_known_mask: np.ndarray
    edge_target: np.ndarray
    edge_known_mask: np.ndarray


@dataclass(frozen=True)
class EdgeResidualDecode:
    selected_edge_mask: np.ndarray
    edited_sources: np.ndarray
    edit_confidence: np.ndarray


def edge_only_targets(
    arrays: Mapping[str, np.ndarray],
    baseline_selected_mask: np.ndarray,
) -> EdgeOnlyTargets:
    """Create GT-supervised targets while excluding GAP and DIVISION sources."""

    edge_index = np.asarray(arrays["edge_index"], dtype=np.int32).reshape(-1, 2)
    action_target = np.full(
        len(np.asarray(arrays["group_t"])),
        -1,
        dtype=np.int64,
    )
    action_known = np.zeros(len(action_target), dtype=bool)
    node_present = np.asarray(
        arrays.get(
            "v40_node_present_mask",
            np.ones(len(action_target), dtype=bool),
        ),
        dtype=bool,
    )
    source_editable = np.asarray(
        arrays.get(
            "v40_source_editable_mask",
            node_present,
        ),
        dtype=bool,
    )
    supervision_source = np.asarray(
        arrays.get(
            "oracle_source_supervision_mask",
            source_editable,
        ),
        dtype=bool,
    )
    baseline = np.asarray(baseline_selected_mask, dtype=bool).reshape(-1)
    baseline_out_degree = np.bincount(
        edge_index[baseline, 0],
        minlength=len(action_target),
    )
    source_supervised = (
        source_editable
        & supervision_source
        & (baseline_out_degree <= 1)
    )
    hidden_occupied_target = np.asarray(
        arrays.get(
            "v40_hidden_occupied_target_mask",
            np.zeros(len(action_target), dtype=bool),
        ),
        dtype=bool,
    )
    actions = derive_graph_edit_oracle(
        arrays,
        baseline_selected_mask,
        source_editable_mask=source_supervised,
    )
    event_label = np.asarray(arrays["event_label"], dtype=np.int8)
    event_known = np.asarray(arrays["event_known_mask"], dtype=bool)
    for action in actions:
        if (
            not node_present[action.source_group]
            or not source_supervised[action.source_group]
        ):
            continue
        added_targets = [
            int(edge_index[edge, 1])
            for edge in action.add_edge_indices
        ]
        if any(not node_present[target] for target in added_targets):
            continue
        if any(hidden_occupied_target[target] for target in added_targets):
            continue
        if (
            event_known[action.source_group]
            and int(event_label[action.source_group]) == EVENT_DIVIDE
        ):
            continue
        action_class = EDGE_ACTION_TO_CLASS.get(action.action_type)
        if action_class is None:
            continue
        action_target[action.source_group] = action_class
        action_known[action.source_group] = True

    edge_known = np.asarray(arrays["edge_known_mask"], dtype=bool).copy()
    if len(edge_index):
        edge_known &= (
            action_known[edge_index[:, 0]]
            & node_present[edge_index[:, 0]]
            & node_present[edge_index[:, 1]]
            & ~hidden_occupied_target[edge_index[:, 1]]
        )
    return EdgeOnlyTargets(
        source_action_target=action_target,
        source_action_known_mask=action_known,
        edge_target=np.asarray(arrays["edge_label"], dtype=np.float32).copy(),
        edge_known_mask=edge_known,
    )


class EdgeResidualPolicy(nn.Module):
    """Predict sparse KEEP/SWAP/DROP edits relative to exact V40 selection."""

    def __init__(self, config: EdgeResidualConfig = EdgeResidualConfig()) -> None:
        super().__init__()
        self.config = config
        self.node_encoder = nn.Sequential(
            nn.LayerNorm(config.node_input_dim),
            nn.Linear(config.node_input_dim, config.hidden_dim),
            nn.SiLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.LayerNorm(config.hidden_dim),
        )
        self.edge_encoder = nn.Sequential(
            nn.LayerNorm(config.edge_input_dim),
            nn.Linear(config.edge_input_dim, config.hidden_dim),
            nn.SiLU(),
            nn.Linear(config.hidden_dim, config.hidden_dim),
        )
        self.blocks = nn.ModuleList(
            MessageBlock(config.hidden_dim, config.hidden_dim, config.dropout)
            for _ in range(config.message_passing_layers)
        )
        self.action_head = nn.Linear(config.hidden_dim, len(EDGE_ACTIONS))
        self.edge_residual_head = nn.Sequential(
            nn.Linear(3 * config.hidden_dim, config.hidden_dim),
            nn.SiLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, 1),
        )

    def forward(
        self,
        graph: GraphTensors,
        baseline_selected_mask: torch.Tensor,
    ) -> EdgeResidualOutput:
        baseline = baseline_selected_mask.to(
            device=graph.edge_features.device,
            dtype=graph.edge_features.dtype,
        ).reshape(-1)
        if len(baseline) != len(graph.edge_features):
            raise ValueError("baseline_selected_mask must align with graph edges")
        edge_input = torch.cat(
            (graph.edge_features, baseline[:, None]),
            dim=1,
        )
        if graph.node_features.shape[1] != self.config.node_input_dim:
            raise ValueError("Unexpected node feature dimension")
        if edge_input.shape[1] != self.config.edge_input_dim:
            raise ValueError("Unexpected edge feature dimension")

        node = self.node_encoder(graph.node_features)
        edge = self.edge_encoder(edge_input)
        for block in self.blocks:
            node = block(node, edge, graph.edge_index)
        action_logits = self.action_head(node)
        if graph.edge_index.numel():
            source, target = graph.edge_index
            residual = self.edge_residual_head(
                torch.cat((node[source], node[target], edge), dim=1)
            ).squeeze(1)
        else:
            residual = edge.new_empty((0,))
        baseline_logit = torch.where(
            baseline > 0.5,
            torch.full_like(baseline, self.config.baseline_logit_magnitude),
            torch.full_like(baseline, -self.config.baseline_logit_magnitude),
        )
        return EdgeResidualOutput(
            action_logits=action_logits,
            edge_logits=baseline_logit + residual,
            node_embedding=node,
        )


def edge_residual_loss(
    output: EdgeResidualOutput,
    targets: EdgeOnlyTargets,
    *,
    device: torch.device | str,
    action_weight: float = 0.5,
) -> tuple[torch.Tensor, dict[str, float | int]]:
    action_known = torch.as_tensor(
        targets.source_action_known_mask,
        dtype=torch.bool,
        device=device,
    )
    action_target = torch.as_tensor(
        targets.source_action_target,
        dtype=torch.long,
        device=device,
    )
    edge_known = torch.as_tensor(
        targets.edge_known_mask,
        dtype=torch.bool,
        device=device,
    )
    edge_target = torch.as_tensor(
        targets.edge_target,
        dtype=torch.float32,
        device=device,
    )
    if action_known.any():
        action_loss = F.cross_entropy(
            output.action_logits[action_known],
            action_target[action_known],
        )
    else:
        action_loss = output.action_logits.sum() * 0.0
    if edge_known.any():
        positives = edge_target[edge_known].sum()
        negatives = edge_known.sum() - positives
        positive_weight = (negatives / positives.clamp_min(1.0)).clamp(1.0, 30.0)
        edge_loss = F.binary_cross_entropy_with_logits(
            output.edge_logits[edge_known],
            edge_target[edge_known],
            pos_weight=positive_weight,
        )
    else:
        edge_loss = output.edge_logits.sum() * 0.0
    loss = edge_loss + float(action_weight) * action_loss
    return loss, {
        "loss": float(loss.detach().cpu()),
        "edge_loss": float(edge_loss.detach().cpu()),
        "action_loss": float(action_loss.detach().cpu()),
        "known_edges": int(edge_known.sum().item()),
        "known_sources": int(action_known.sum().item()),
    }


def graph_and_targets(
    arrays: Mapping[str, np.ndarray],
    *,
    device: torch.device | str,
) -> tuple[GraphTensors, torch.Tensor, EdgeOnlyTargets]:
    baseline = np.asarray(arrays["v40_edge_selected_mask"], dtype=bool)
    graph = graph_tensors_from_arrays(arrays, device=device)
    baseline_tensor = torch.as_tensor(
        baseline,
        dtype=torch.bool,
        device=device,
    )
    return graph, baseline_tensor, edge_only_targets(arrays, baseline)


def decode_edge_residual(
    arrays: Mapping[str, np.ndarray],
    output: EdgeResidualOutput,
    *,
    edit_budget_fraction: float = 0.05,
    edit_confidence_threshold: float = 0.55,
    edge_probability_threshold: float = 0.50,
) -> EdgeResidualDecode:
    """Apply sparse edits with a global one-parent assignment."""

    if not 0 <= edit_budget_fraction <= 1:
        raise ValueError("edit_budget_fraction must lie in [0, 1]")
    if not 0 <= edit_confidence_threshold <= 1:
        raise ValueError("edit_confidence_threshold must lie in [0, 1]")
    if not 0 < edge_probability_threshold < 1:
        raise ValueError("edge_probability_threshold must lie in (0, 1)")

    edge_index = np.asarray(arrays["edge_index"], dtype=np.int32).reshape(-1, 2)
    baseline = np.asarray(arrays["v40_edge_selected_mask"], dtype=bool).copy()
    action_probability = torch.softmax(
        output.action_logits.detach().cpu(),
        dim=1,
    ).numpy()
    edge_logits = output.edge_logits.detach().cpu().numpy()
    edge_probability = 1.0 / (1.0 + np.exp(-np.clip(edge_logits, -30, 30)))
    out_degree = np.bincount(
        edge_index[baseline, 0],
        minlength=len(action_probability),
    )
    node_present = np.asarray(
        arrays.get(
            "v40_node_present_mask",
            np.ones(len(action_probability), dtype=bool),
        ),
        dtype=bool,
    )
    source_editable = np.asarray(
        arrays.get(
            "v40_source_editable_mask",
            node_present,
        ),
        dtype=bool,
    )
    hidden_occupied_target = np.asarray(
        arrays.get(
            "v40_hidden_occupied_target_mask",
            np.zeros(len(action_probability), dtype=bool),
        ),
        dtype=bool,
    )
    candidate_sources = np.unique(edge_index[:, 0]) if len(edge_index) else np.empty(0)
    edit_confidence = 1.0 - action_probability[:, EDGE_ACTION_TO_CLASS[GraphEditType.KEEP]]
    predicted_action = np.argmax(action_probability, axis=1)
    eligible = np.asarray(
        [
            int(source)
            for source in candidate_sources.tolist()
            if node_present[int(source)]
            and source_editable[int(source)]
            and out_degree[int(source)] <= 1
            and predicted_action[int(source)] != EDGE_ACTION_TO_CLASS[GraphEditType.KEEP]
            and edit_confidence[int(source)] >= edit_confidence_threshold
        ],
        dtype=np.int32,
    )
    budget = int(np.ceil(edit_budget_fraction * len(candidate_sources)))
    if budget <= 0 or len(eligible) == 0:
        return EdgeResidualDecode(
            selected_edge_mask=baseline,
            edited_sources=np.empty(0, dtype=np.int32),
            edit_confidence=edit_confidence.astype(np.float32),
        )
    order = np.lexsort((eligible, -edit_confidence[eligible]))
    edited_sources = eligible[order[:budget]]
    edited_set = set(int(value) for value in edited_sources.tolist())

    selected = baseline.copy()
    if len(edge_index):
        clear = np.asarray(
            [int(source) in edited_set for source in edge_index[:, 0]],
            dtype=bool,
        )
        selected[clear] = False
    occupied_targets = set(
        int(value) for value in edge_index[selected, 1].tolist()
    )
    available_targets = sorted(
        {
            int(target)
            for source, target in edge_index.tolist()
            if int(source) in edited_set
            and node_present[int(target)]
            and not hidden_occupied_target[int(target)]
            and int(target) not in occupied_targets
        }
    )
    if not available_targets:
        return EdgeResidualDecode(
            selected_edge_mask=selected,
            edited_sources=edited_sources,
            edit_confidence=edit_confidence.astype(np.float32),
        )

    target_column = {
        target: index for index, target in enumerate(available_targets)
    }
    edge_lookup = {
        (int(source), int(target)): index
        for index, (source, target) in enumerate(edge_index.tolist())
    }
    rows = len(edited_sources)
    columns = len(available_targets) + rows
    scores = np.full((rows, columns), -1e6, dtype=np.float64)
    threshold_logit = float(
        np.log(edge_probability_threshold)
        - np.log1p(-edge_probability_threshold)
    )
    for row, source in enumerate(edited_sources.tolist()):
        source_edges = np.flatnonzero(edge_index[:, 0] == source)
        for edge in source_edges.tolist():
            target = int(edge_index[edge, 1])
            column = target_column.get(target)
            if column is not None:
                scores[row, column] = float(edge_logits[edge] - threshold_logit)
        scores[row, len(available_targets) + row] = 0.0

    assigned_rows, assigned_columns = linear_sum_assignment(scores, maximize=True)
    for row, column in zip(assigned_rows.tolist(), assigned_columns.tolist()):
        if column >= len(available_targets) or scores[row, column] <= 0:
            continue
        source = int(edited_sources[row])
        target = int(available_targets[column])
        selected[edge_lookup[(source, target)]] = True

    selected_targets = edge_index[selected, 1]
    if len(selected_targets) != len(np.unique(selected_targets)):
        raise AssertionError("Residual decoder violated the single-parent constraint")
    final_out_degree = np.bincount(
        edge_index[selected, 0],
        minlength=len(action_probability),
    )
    inherited_overfull = np.flatnonzero(final_out_degree > 2)
    for source in inherited_overfull.tolist():
        source_edges = edge_index[:, 0] == int(source)
        if (
            out_degree[source] <= 2
            or not np.array_equal(selected[source_edges], baseline[source_edges])
        ):
            raise AssertionError(
                "Residual decoder created or modified a source with "
                "more than two children"
            )
    return EdgeResidualDecode(
        selected_edge_mask=selected,
        edited_sources=edited_sources,
        edit_confidence=edit_confidence.astype(np.float32),
    )


__all__ = [
    "EDGE_ACTIONS",
    "EdgeOnlyTargets",
    "EdgeResidualConfig",
    "EdgeResidualDecode",
    "EdgeResidualOutput",
    "EdgeResidualPolicy",
    "decode_edge_residual",
    "edge_only_targets",
    "edge_residual_loss",
    "graph_and_targets",
]
