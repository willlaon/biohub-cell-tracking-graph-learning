"""Residual graph policy used for Biohub behavioral cloning."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Mapping

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


VOXEL_SIZE_UM_ZYX = np.asarray((1.625, 0.40625, 0.40625), dtype=np.float32)


@dataclass(frozen=True)
class BCModelConfig:
    """Compact graph policy suitable for Kaggle notebook inference."""

    node_feature_dim: int = 32
    node_scalar_dim: int = 12
    edge_feature_dim: int = 11
    action_count: int = 9
    hidden_dim: int = 192
    message_passing_layers: int = 4
    dropout: float = 0.10

    def to_dict(self) -> dict[str, int | float]:
        return asdict(self)


@dataclass
class GraphTensors:
    node_features: torch.Tensor
    edge_features: torch.Tensor
    edge_index: torch.Tensor
    axial_action_mask: torch.Tensor
    axial_target: torch.Tensor
    axial_known: torch.Tensor
    event_target: torch.Tensor
    event_known: torch.Tensor
    edge_target: torch.Tensor
    edge_known: torch.Tensor
    primary_edge_logit: torch.Tensor

    def to(self, device: torch.device | str) -> "GraphTensors":
        return GraphTensors(
            **{
                key: value.to(device)
                for key, value in self.__dict__.items()
            }
        )


@dataclass
class PolicyOutput:
    axial_logits: torch.Tensor
    event_logits: torch.Tensor
    edge_logits: torch.Tensor


def _finite(values: np.ndarray, fill: float = 0.0) -> np.ndarray:
    return np.nan_to_num(
        np.asarray(values, dtype=np.float32),
        nan=fill,
        posinf=fill,
        neginf=fill,
    )


def _logit(values: np.ndarray, epsilon: float = 1e-4) -> np.ndarray:
    clipped = np.clip(values, epsilon, 1.0 - epsilon)
    return np.log(clipped) - np.log1p(-clipped)


def graph_tensors_from_arrays(
    arrays: Mapping[str, np.ndarray],
    *,
    device: torch.device | str = "cpu",
) -> GraphTensors:
    """Convert schema-v2 arrays or a sliced cache into model observations."""

    group_t = np.asarray(arrays["group_t"], dtype=np.float32)
    group_zyx = np.asarray(arrays["group_base_zyx"], dtype=np.float32)
    learned = np.asarray(arrays["group_feature"], dtype=np.float32)
    frame_start = int(np.asarray(arrays["frame_start"]).item())
    frame_count = max(int(np.asarray(arrays["frame_count"]).item()), 1)
    time_relative = (group_t - frame_start) / max(frame_count - 1, 1)
    coordinate_scale = np.asarray((64.0, 256.0, 256.0), dtype=np.float32)
    normalized_zyx = group_zyx / coordinate_scale[None, :]

    score = np.clip(_finite(arrays["group_score"], 0.5), 1e-4, 1 - 1e-4)
    scalar = np.column_stack(
        (
            _logit(score),
            time_relative,
            normalized_zyx,
            _finite(arrays["group_axial_tier"]) / 2.0,
            _finite(arrays["group_priority"]),
            _finite(arrays["group_continuity_direction_count"]) / 2.0,
            _finite(arrays["group_continuity_baseline_distance_um"]) / 15.0,
            _finite(arrays["group_continuity_gain_um"]) / 15.0,
            _finite(arrays["group_continuity_best_offset_z"]) / 4.0,
            _finite(arrays["group_continuity_offset_disagreement_z"]) / 8.0,
        )
    ).astype(np.float32, copy=False)
    node_features = np.concatenate((learned, scalar), axis=1)

    edge_index = np.asarray(arrays["edge_index"], dtype=np.int64).reshape(-1, 2)
    primary_probability = np.asarray(arrays["edge_model_prob"], dtype=np.float32)
    primary_known = np.asarray(arrays["edge_model_prob_known_mask"], dtype=bool)
    min_distance = _finite(arrays["edge_min_distance_um"], 15.0)
    if len(edge_index):
        displacement_um = (
            group_zyx[edge_index[:, 1]] - group_zyx[edge_index[:, 0]]
        ) * VOXEL_SIZE_UM_ZYX[None, :]
    else:
        displacement_um = np.empty((0, 3), dtype=np.float32)
    filled_probability = np.where(
        primary_known,
        primary_probability,
        1.0 / (1.0 + np.exp((min_distance - 8.0) / 2.0)),
    )
    primary_logit = _logit(filled_probability)
    edge_features = np.column_stack(
        (
            primary_logit / 8.0,
            primary_known.astype(np.float32),
            _finite(arrays["edge_base_distance_um"], 15.0) / 15.0,
            min_distance / 15.0,
            _finite(arrays["edge_distance_tier"]) / 3.0,
            displacement_um / 15.0,
            _finite(arrays["edge_best_source_offset_z"]) / 4.0,
            _finite(arrays["edge_best_target_offset_z"]) / 4.0,
            np.abs(
                _finite(arrays["edge_best_target_offset_z"])
                - _finite(arrays["edge_best_source_offset_z"])
            )
            / 8.0,
        )
    ).astype(np.float32, copy=False)

    def tensor(value: np.ndarray, dtype: torch.dtype) -> torch.Tensor:
        return torch.as_tensor(value, dtype=dtype, device=device)

    return GraphTensors(
        node_features=tensor(node_features, torch.float32),
        edge_features=tensor(edge_features, torch.float32),
        edge_index=tensor(edge_index.T, torch.long),
        axial_action_mask=tensor(
            np.asarray(arrays["group_offset_action_mask"], dtype=bool),
            torch.bool,
        ),
        axial_target=tensor(
            np.asarray(arrays["group_axial_target_class"], dtype=np.int64),
            torch.long,
        ),
        axial_known=tensor(
            np.asarray(arrays["group_axial_known_mask"], dtype=bool),
            torch.bool,
        ),
        event_target=tensor(
            np.asarray(arrays["event_label"], dtype=np.int64),
            torch.long,
        ),
        event_known=tensor(
            np.asarray(arrays["event_known_mask"], dtype=bool),
            torch.bool,
        ),
        edge_target=tensor(
            np.asarray(arrays["edge_label"], dtype=np.float32),
            torch.float32,
        ),
        edge_known=tensor(
            np.asarray(arrays["edge_known_mask"], dtype=bool),
            torch.bool,
        ),
        primary_edge_logit=tensor(primary_logit, torch.float32),
    )


class MessageBlock(nn.Module):
    def __init__(self, hidden_dim: int, edge_dim: int, dropout: float) -> None:
        super().__init__()
        self.message = nn.Sequential(
            nn.Linear(2 * hidden_dim + edge_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.update = nn.Sequential(
            nn.Linear(3 * hidden_dim, 2 * hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(2 * hidden_dim, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        node: torch.Tensor,
        edge_features: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        if edge_index.numel() == 0:
            return self.norm(node + self.update(torch.cat((node, node * 0, node * 0), dim=-1)))
        source, target = edge_index
        message = self.message(
            torch.cat((node[source], node[target], edge_features), dim=-1)
        )
        incoming = torch.zeros_like(node)
        outgoing = torch.zeros_like(node)
        incoming.index_add_(0, target, message)
        outgoing.index_add_(0, source, message)
        ones = torch.ones((len(source), 1), device=node.device, dtype=node.dtype)
        incoming_count = torch.zeros((len(node), 1), device=node.device, dtype=node.dtype)
        outgoing_count = torch.zeros((len(node), 1), device=node.device, dtype=node.dtype)
        incoming_count.index_add_(0, target, ones)
        outgoing_count.index_add_(0, source, ones)
        incoming = incoming / incoming_count.clamp_min(1.0)
        outgoing = outgoing / outgoing_count.clamp_min(1.0)
        update = self.update(torch.cat((node, incoming, outgoing), dim=-1))
        return self.norm(node + update)


class ResidualGraphPolicy(nn.Module):
    """Graph policy that learns corrections to the frozen primary edge model."""

    def __init__(self, config: BCModelConfig = BCModelConfig()) -> None:
        super().__init__()
        self.config = config
        input_dim = config.node_feature_dim + config.node_scalar_dim
        self.node_encoder = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, config.hidden_dim),
            nn.SiLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.LayerNorm(config.hidden_dim),
        )
        self.edge_encoder = nn.Sequential(
            nn.LayerNorm(config.edge_feature_dim),
            nn.Linear(config.edge_feature_dim, config.hidden_dim),
            nn.SiLU(),
            nn.Linear(config.hidden_dim, config.hidden_dim),
        )
        self.blocks = nn.ModuleList(
            MessageBlock(config.hidden_dim, config.hidden_dim, config.dropout)
            for _ in range(config.message_passing_layers)
        )
        self.axial_head = nn.Linear(config.hidden_dim, config.action_count)
        self.event_head = nn.Linear(config.hidden_dim, 2)
        self.edge_residual_head = nn.Sequential(
            nn.Linear(3 * config.hidden_dim, config.hidden_dim),
            nn.SiLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, 1),
        )

    def forward(self, graph: GraphTensors) -> PolicyOutput:
        node = self.node_encoder(graph.node_features)
        edge = self.edge_encoder(graph.edge_features)
        for block in self.blocks:
            node = block(node, edge, graph.edge_index)
        axial_logits = self.axial_head(node).masked_fill(
            ~graph.axial_action_mask,
            torch.finfo(node.dtype).min,
        )
        event_logits = self.event_head(node)
        if graph.edge_index.numel():
            source, target = graph.edge_index
            residual = self.edge_residual_head(
                torch.cat((node[source], node[target], edge), dim=-1)
            ).squeeze(-1)
            edge_logits = graph.primary_edge_logit + residual
        else:
            edge_logits = graph.primary_edge_logit
        return PolicyOutput(
            axial_logits=axial_logits,
            event_logits=event_logits,
            edge_logits=edge_logits,
        )


def _balanced_binary_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    positives = target.sum()
    negatives = target.numel() - positives
    pos_weight = (negatives / positives.clamp_min(1.0)).clamp(1.0, 20.0)
    return F.binary_cross_entropy_with_logits(
        logits,
        target,
        pos_weight=pos_weight,
    )


def masked_bc_loss(
    output: PolicyOutput,
    graph: GraphTensors,
    *,
    edge_weight: float = 1.0,
    event_weight: float = 0.5,
    axial_weight: float = 0.25,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Masked BC objective over only annotation-safe labels."""

    zero = output.edge_logits.sum() * 0.0
    if torch.any(graph.edge_known):
        edge_loss = _balanced_binary_loss(
            output.edge_logits[graph.edge_known],
            graph.edge_target[graph.edge_known],
        )
    else:
        edge_loss = zero
    if torch.any(graph.event_known):
        event_loss = F.cross_entropy(
            output.event_logits[graph.event_known],
            graph.event_target[graph.event_known],
            weight=torch.as_tensor(
                (1.0, 8.0),
                device=output.event_logits.device,
                dtype=output.event_logits.dtype,
            ),
        )
    else:
        event_loss = zero
    if torch.any(graph.axial_known):
        axial_loss = F.cross_entropy(
            output.axial_logits[graph.axial_known],
            graph.axial_target[graph.axial_known],
        )
    else:
        axial_loss = zero
    total = (
        edge_weight * edge_loss
        + event_weight * event_loss
        + axial_weight * axial_loss
    )
    return total, {
        "loss": float(total.detach().cpu()),
        "edge_loss": float(edge_loss.detach().cpu()),
        "event_loss": float(event_loss.detach().cpu()),
        "axial_loss": float(axial_loss.detach().cpu()),
        "known_edges": int(graph.edge_known.sum().item()),
        "known_events": int(graph.event_known.sum().item()),
        "known_axial": int(graph.axial_known.sum().item()),
    }

