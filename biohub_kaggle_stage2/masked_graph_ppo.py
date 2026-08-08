"""Legality-masked Graph-PPO over a frozen V40 graph."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch
from torch import nn

from .bc_model import GraphTensors
from .edge_residual_bc import (
    EDGE_ACTION_TO_CLASS,
    EdgeResidualConfig,
    EdgeResidualDecode,
    EdgeResidualOutput,
    EdgeResidualPolicy,
)
from .graph_edit_oracle import GraphEditType


@dataclass(frozen=True)
class MaskedGraphPPOConfig:
    uncertainty_budget_fraction: float = 0.05
    minimum_normalized_entropy: float = 0.35
    queue_priority_mode: str = "policy_entropy"
    edit_penalty: float = 0.002
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_ratio: float = 0.20
    value_weight: float = 0.50
    entropy_weight: float = 0.01
    rollout_queue_noise: float = 0.05
    allow_drop: bool = True
    minimum_edit_logit_advantage: float = 0.0


@dataclass(frozen=True)
class PPOOption:
    action_type: GraphEditType
    edge_index: int = -1


@dataclass
class PPOTransition:
    source_group: int
    options: tuple[PPOOption, ...]
    chosen_index: int
    old_log_probability: float
    old_value: float
    reward: float
    done: bool
    advantage: float = 0.0
    return_value: float = 0.0


@dataclass
class PPORollout:
    transitions: list[PPOTransition]
    initial_edge_mask: np.ndarray
    final_edge_mask: np.ndarray
    source_queue: np.ndarray


class MaskedGraphPPOPolicy(nn.Module):
    """Edge-edit actor plus a source-wise critic; Division remains disabled."""

    def __init__(
        self,
        actor: EdgeResidualPolicy,
    ) -> None:
        super().__init__()
        self.actor = actor
        hidden = actor.config.hidden_dim
        self.value_head = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward(
        self,
        graph: GraphTensors,
        baseline_selected_mask: torch.Tensor,
    ) -> tuple[EdgeResidualOutput, torch.Tensor]:
        output = self.actor(graph, baseline_selected_mask)
        if output.node_embedding is None:
            raise RuntimeError("Edge actor did not expose node embeddings")
        values = self.value_head(output.node_embedding).squeeze(1)
        return output, values


def initialize_masked_graph_ppo(
    bc_checkpoint: str | Path,
    official_oof_gate: Mapping[str, object],
    *,
    device: torch.device | str = "cpu",
) -> MaskedGraphPPOPolicy:
    """Load BC actor weights only after every official OOF fold passes."""

    if not bool(official_oof_gate.get("pass", False)):
        raise RuntimeError("Official OOF gate failed; Masked Graph-PPO is blocked")
    payload = torch.load(
        bc_checkpoint,
        map_location=device,
        weights_only=False,
    )
    actor = EdgeResidualPolicy(
        EdgeResidualConfig(**payload["model_config"])
    ).to(device)
    actor.load_state_dict(payload["state_dict"])
    return MaskedGraphPPOPolicy(actor).to(device)


def initialize_v40_masked_graph_ppo(
    *,
    model_config: EdgeResidualConfig | None = None,
    seed: int = 20260803,
    device: torch.device | str = "cpu",
) -> MaskedGraphPPOPolicy:
    """Create a neutral policy whose deterministic decode is exactly V40.

    The actor receives the frozen V40 selection as its state, but no BC weights.
    All legal KEEP/DROP/SWAP options start with equal logits. Deterministic
    decoding therefore selects KEEP (the first legal option), while stochastic
    rollouts retain full exploration support.
    """

    config = model_config or EdgeResidualConfig(baseline_logit_magnitude=0.0)
    if float(config.baseline_logit_magnitude) != 0.0:
        raise ValueError("Direct V40 PPO requires zero baseline logit magnitude")
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    actor = EdgeResidualPolicy(config).to(device)
    policy = MaskedGraphPPOPolicy(actor).to(device)
    with torch.no_grad():
        nn.init.zeros_(actor.action_head.weight)
        nn.init.zeros_(actor.action_head.bias)
        final_edge_layer = actor.edge_residual_head[-1]
        if not isinstance(final_edge_layer, nn.Linear):
            raise TypeError("Unexpected Edge residual output layer")
        nn.init.zeros_(final_edge_layer.weight)
        nn.init.zeros_(final_edge_layer.bias)
        for parameter in policy.value_head.parameters():
            parameter.zero_()
    return policy


def load_masked_graph_ppo_checkpoint(
    path: str | Path,
    *,
    device: torch.device | str = "cpu",
) -> tuple[MaskedGraphPPOPolicy, dict[str, object]]:
    payload = torch.load(path, map_location=device, weights_only=False)
    supported = {
        "biohub_masked_graph_ppo_edge_v1",
        "biohub_v40_direct_masked_graph_ppo_edge_v1",
    }
    if payload.get("schema") not in supported:
        raise ValueError("Not a supported Masked Graph-PPO checkpoint")
    actor = EdgeResidualPolicy(
        EdgeResidualConfig(**payload["actor_model_config"])
    ).to(device)
    policy = MaskedGraphPPOPolicy(actor).to(device)
    incompatible = policy.load_state_dict(payload["policy_state_dict"], strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"Masked Graph-PPO checkpoint mismatch: {incompatible}")
    policy.eval()
    return policy, payload


def uncertain_source_queue(
    arrays: Mapping[str, np.ndarray],
    output: EdgeResidualOutput,
    *,
    budget_fraction: float,
    minimum_normalized_entropy: float,
    eligible_source_mask: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
    exploration_noise: float = 0.0,
    priority_mode: str = "policy_entropy",
    allow_drop: bool = True,
) -> np.ndarray:
    """Select uncertain V40 sources using only legal edit options."""

    if not 0 <= budget_fraction <= 1:
        raise ValueError("budget_fraction must lie in [0, 1]")
    edge_index = np.asarray(arrays["edge_index"], dtype=np.int32).reshape(-1, 2)
    baseline = np.asarray(arrays["v40_edge_selected_mask"], dtype=bool)
    group_count = len(output.action_logits)
    editable = np.asarray(
        arrays.get(
            "v40_source_editable_mask",
            np.ones(group_count, dtype=bool),
        ),
        dtype=bool,
    )
    present = np.asarray(
        arrays.get(
            "v40_node_present_mask",
            np.ones(group_count, dtype=bool),
        ),
        dtype=bool,
    )
    if eligible_source_mask is None:
        eligible_source = np.ones(group_count, dtype=bool)
    else:
        eligible_source = np.asarray(eligible_source_mask, dtype=bool).reshape(-1)
        if len(eligible_source) != group_count:
            raise ValueError("eligible_source_mask must align with source groups")
    if exploration_noise < 0:
        raise ValueError("exploration_noise must be non-negative")
    if priority_mode not in {"policy_entropy", "v40_margin"}:
        raise ValueError(f"Unsupported source priority mode: {priority_mode}")
    edge_model_probability = np.asarray(
        arrays.get("edge_model_prob", np.full(len(edge_index), 0.5)),
        dtype=np.float64,
    ).reshape(-1)
    if len(edge_model_probability) != len(edge_index):
        raise ValueError("edge_model_prob must align with candidate edges")
    edge_model_probability = np.nan_to_num(
        edge_model_probability,
        nan=0.5,
        posinf=1.0,
        neginf=0.0,
    ).clip(0.0, 1.0)
    out_degree = np.bincount(
        edge_index[baseline, 0],
        minlength=group_count,
    )
    candidate_sources = np.unique(edge_index[:, 0]) if len(edge_index) else np.empty(0)
    legality = MaskedGraphEditEnv(
        arrays,
        np.empty(0, dtype=np.int32),
        allow_drop=allow_drop,
    )
    entropy = np.full(group_count, -np.inf, dtype=np.float64)
    eligible_rows = []
    for source_value in candidate_sources.tolist():
        source = int(source_value)
        if (
            not editable[source]
            or not present[source]
            or not eligible_source[source]
            or out_degree[source] > 1
        ):
            continue
        options = legality.legal_options(source)
        if len(options) <= 1:
            continue
        if priority_mode == "policy_entropy":
            logits = option_logits(output, source, options).detach().cpu()
            probability = torch.softmax(logits, dim=0).numpy()
            score = float(
                -np.sum(probability * np.log(np.clip(probability, 1e-12, None)))
                / math.log(len(options))
            )
        else:
            source_edges = legality.edges_by_source.get(
                source,
                np.empty(0, dtype=np.int32),
            )
            current_edges = source_edges[baseline[source_edges]]
            if len(current_edges) != 1:
                continue
            current_probability = float(edge_model_probability[current_edges[0]])
            alternative_edges = [
                option.edge_index
                for option in options
                if option.action_type == GraphEditType.SWAP
            ]
            drop_uncertainty = 1.0 - current_probability
            if alternative_edges:
                best_alternative = float(
                    np.max(edge_model_probability[np.asarray(alternative_edges)])
                )
                swap_uncertainty = 1.0 - min(
                    abs(current_probability - best_alternative),
                    1.0,
                )
            else:
                swap_uncertainty = 0.0
            score = max(drop_uncertainty, swap_uncertainty)
        entropy[source] = score
        if score >= minimum_normalized_entropy:
            eligible_rows.append(source)
    eligible = np.asarray(eligible_rows, dtype=np.int32)
    budget = int(math.ceil(budget_fraction * len(candidate_sources)))
    if budget <= 0 or len(eligible) == 0:
        return np.empty(0, dtype=np.int32)
    priority = entropy[eligible].copy()
    if rng is not None and exploration_noise > 0:
        priority += float(exploration_noise) * rng.gumbel(size=len(eligible))
    order = np.lexsort((eligible, -priority))
    return eligible[order[:budget]]


class MaskedGraphEditEnv:
    """Annotation-masked source-wise graph editor with hard legality checks."""

    def __init__(
        self,
        arrays: Mapping[str, np.ndarray],
        source_queue: np.ndarray,
        *,
        edit_penalty: float = 0.002,
        allow_drop: bool = True,
    ) -> None:
        self.arrays = arrays
        self.edge_index = np.asarray(
            arrays["edge_index"],
            dtype=np.int32,
        ).reshape(-1, 2)
        self.truth = np.asarray(arrays["edge_label"], dtype=bool)
        self.known = np.asarray(arrays["edge_known_mask"], dtype=bool)
        self.present = np.asarray(
            arrays.get(
                "v40_node_present_mask",
                np.ones(len(np.asarray(arrays["group_t"])), dtype=bool),
            ),
            dtype=bool,
        )
        self.hidden_occupied_target = np.asarray(
            arrays.get(
                "v40_hidden_occupied_target_mask",
                np.zeros(len(self.present), dtype=bool),
            ),
            dtype=bool,
        )
        self.selected = np.asarray(
            arrays["v40_edge_selected_mask"],
            dtype=bool,
        ).copy()
        self.initial = self.selected.copy()
        self.baseline_tp = int(
            np.asarray(
                arrays.get(
                    "ppo_reward_baseline_edge_tp",
                    np.sum(self.known & self.truth & self.initial),
                )
            ).item()
        )
        self.baseline_fp = int(
            np.asarray(
                arrays.get(
                    "ppo_reward_baseline_edge_fp",
                    np.sum(self.known & ~self.truth & self.initial),
                )
            ).item()
        )
        self.baseline_fn = int(
            np.asarray(
                arrays.get(
                    "ppo_reward_baseline_edge_fn",
                    np.sum(self.known & self.truth & ~self.initial),
                )
            ).item()
        )
        if min(self.baseline_tp, self.baseline_fp, self.baseline_fn) < 0:
            raise ValueError("PPO reward baseline Edge counts must be non-negative")
        self.reward_scale = float(
            max(self.baseline_tp + self.baseline_fp + self.baseline_fn, 1)
        )
        self.edges_by_source: dict[int, np.ndarray] = {}
        if len(self.edge_index):
            order = np.argsort(self.edge_index[:, 0], kind="stable")
            sorted_sources = self.edge_index[order, 0]
            sources, starts = np.unique(sorted_sources, return_index=True)
            stops = np.r_[starts[1:], len(order)]
            self.edges_by_source = {
                int(source): order[int(start) : int(stop)]
                for source, start, stop in zip(sources, starts, stops)
            }
        self.parent_by_target: dict[int, int] = {}
        for source, target in self.edge_index[self.selected].tolist():
            target = int(target)
            if target in self.parent_by_target:
                raise ValueError("Initial graph violates the single-parent constraint")
            self.parent_by_target[target] = int(source)
        self.source_queue = np.asarray(source_queue, dtype=np.int32)
        if len(np.unique(self.source_queue)) != len(self.source_queue):
            raise ValueError("Each PPO source may be edited at most once")
        self.edit_penalty = float(edit_penalty)
        self.allow_drop = bool(allow_drop)
        self.position = 0

    def score(self) -> float:
        added = self.selected & ~self.initial & self.known
        removed = self.initial & ~self.selected & self.known
        tp_delta = int(np.sum(added & self.truth) - np.sum(removed & self.truth))
        fp_delta = int(np.sum(added & ~self.truth) - np.sum(removed & ~self.truth))
        tp = self.baseline_tp + tp_delta
        fp = self.baseline_fp + fp_delta
        fn = self.baseline_fn - tp_delta
        if min(tp, fp, fn) < 0:
            raise AssertionError("Residual edit produced invalid PPO reward Edge counts")
        denominator = tp + fp + fn
        return tp / denominator if denominator else 0.0

    def legal_options(self, source_group: int) -> tuple[PPOOption, ...]:
        source = int(source_group)
        options = [PPOOption(GraphEditType.KEEP)]
        source_edges = self.edges_by_source.get(
            source,
            np.empty(0, dtype=np.int32),
        )
        current_edges = source_edges[self.selected[source_edges]]
        if len(current_edges) and self.allow_drop:
            options.append(PPOOption(GraphEditType.DROP))
        current_set = set(int(edge) for edge in current_edges.tolist())
        # A source without a V40 edge would turn SWAP into an implicit GAP/add.
        # GAP remains hard-masked during the Edge-only PPO stage.
        if len(current_edges):
            for edge in source_edges.tolist():
                target = int(self.edge_index[edge, 1])
                parent = self.parent_by_target.get(target)
                if (
                    edge not in current_set
                    and self.present[target]
                    and not self.hidden_occupied_target[target]
                    and (parent is None or parent == source)
                ):
                    options.append(PPOOption(GraphEditType.SWAP, int(edge)))
        return tuple(options)

    def step(
        self,
        source_group: int,
        option: PPOOption,
    ) -> tuple[float, bool]:
        if self.position >= len(self.source_queue):
            raise RuntimeError("PPO episode is already complete")
        expected = int(self.source_queue[self.position])
        if int(source_group) != expected:
            raise ValueError(f"Expected source {expected}, got {source_group}")
        legal = self.legal_options(expected)
        if option not in legal:
            raise ValueError(f"Illegal PPO option {option} for source {expected}")
        before = self.score()
        source_edges = self.edges_by_source.get(
            expected,
            np.empty(0, dtype=np.int32),
        )
        previous_edges = source_edges[self.selected[source_edges]]
        if option.action_type == GraphEditType.DROP:
            for edge in previous_edges.tolist():
                self.parent_by_target.pop(int(self.edge_index[edge, 1]), None)
            self.selected[source_edges] = False
        elif option.action_type == GraphEditType.SWAP:
            for edge in previous_edges.tolist():
                self.parent_by_target.pop(int(self.edge_index[edge, 1]), None)
            self.selected[source_edges] = False
            self.selected[option.edge_index] = True
            target = int(self.edge_index[option.edge_index, 1])
            if target in self.parent_by_target:
                raise AssertionError("SWAP target became occupied after masking")
            self.parent_by_target[target] = expected
        elif option.action_type != GraphEditType.KEEP:
            raise ValueError("Edge PPO only supports KEEP, DROP, and SWAP")

        selected_targets = self.edge_index[self.selected, 1]
        if len(selected_targets) != len(np.unique(selected_targets)):
            raise AssertionError("PPO action violated the single-parent constraint")
        after = self.score()
        changed = not np.array_equal(
            self.selected[source_edges],
            self.initial[source_edges],
        )
        reward = (
            self.reward_scale * (after - before)
            - (self.edit_penalty if changed else 0.0)
        )
        self.position += 1
        return reward, self.position == len(self.source_queue)


def option_logits(
    output: EdgeResidualOutput,
    source_group: int,
    options: Sequence[PPOOption],
) -> torch.Tensor:
    """Flatten KEEP/DROP/SWAP-edge choices into one masked categorical."""

    source = int(source_group)
    values = []
    for option in options:
        if option.action_type == GraphEditType.KEEP:
            values.append(
                output.action_logits[
                    source,
                    EDGE_ACTION_TO_CLASS[GraphEditType.KEEP],
                ]
            )
        elif option.action_type == GraphEditType.DROP:
            values.append(
                output.action_logits[
                    source,
                    EDGE_ACTION_TO_CLASS[GraphEditType.DROP],
                ]
            )
        elif option.action_type == GraphEditType.SWAP:
            values.append(
                output.action_logits[
                    source,
                    EDGE_ACTION_TO_CLASS[GraphEditType.SWAP],
                ]
                + output.edge_logits[option.edge_index]
            )
        else:
            raise ValueError("Division/GAP options are masked in Edge PPO")
    return torch.stack(values)


@torch.inference_mode()
def decode_masked_graph_ppo(
    policy: MaskedGraphPPOPolicy,
    graph: GraphTensors,
    baseline_selected_mask: torch.Tensor,
    arrays: Mapping[str, np.ndarray],
    *,
    config: MaskedGraphPPOConfig = MaskedGraphPPOConfig(),
) -> EdgeResidualDecode:
    """Deterministically apply the masked PPO policy to one candidate graph."""

    if config.minimum_edit_logit_advantage < 0:
        raise ValueError("minimum_edit_logit_advantage must be non-negative")

    policy.eval()
    output, _ = policy(graph, baseline_selected_mask)
    source_queue = uncertain_source_queue(
        arrays,
        output,
        budget_fraction=config.uncertainty_budget_fraction,
        minimum_normalized_entropy=config.minimum_normalized_entropy,
        priority_mode=config.queue_priority_mode,
        allow_drop=config.allow_drop,
    )
    environment = MaskedGraphEditEnv(
        arrays,
        source_queue,
        edit_penalty=config.edit_penalty,
        allow_drop=config.allow_drop,
    )
    edited_sources = []
    for source in source_queue.tolist():
        options = environment.legal_options(source)
        logits = option_logits(output, source, options)
        chosen_index = int(torch.argmax(logits).item())
        if (
            chosen_index != 0
            and float((logits[chosen_index] - logits[0]).detach().cpu())
            < config.minimum_edit_logit_advantage
        ):
            chosen_index = 0
        option = options[chosen_index]
        before = environment.selected.copy()
        environment.step(source, option)
        source_edges = environment.edges_by_source.get(
            int(source),
            np.empty(0, dtype=np.int32),
        )
        if not np.array_equal(
            before[source_edges],
            environment.selected[source_edges],
        ):
            edited_sources.append(int(source))
    return EdgeResidualDecode(
        selected_edge_mask=environment.selected.copy(),
        edited_sources=np.asarray(edited_sources, dtype=np.int32),
        edit_confidence=np.zeros(
            len(np.asarray(arrays["group_t"])),
            dtype=np.float32,
        ),
    )


@torch.no_grad()
def collect_rollout(
    policy: MaskedGraphPPOPolicy,
    graph: GraphTensors,
    baseline_selected_mask: torch.Tensor,
    arrays: Mapping[str, np.ndarray],
    *,
    config: MaskedGraphPPOConfig = MaskedGraphPPOConfig(),
    eligible_source_mask: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
) -> PPORollout:
    policy.eval()
    output, values = policy(graph, baseline_selected_mask)
    source_queue = uncertain_source_queue(
        arrays,
        output,
        budget_fraction=config.uncertainty_budget_fraction,
        minimum_normalized_entropy=config.minimum_normalized_entropy,
        eligible_source_mask=eligible_source_mask,
        rng=rng,
        exploration_noise=config.rollout_queue_noise,
        priority_mode=config.queue_priority_mode,
        allow_drop=config.allow_drop,
    )
    environment = MaskedGraphEditEnv(
        arrays,
        source_queue,
        edit_penalty=config.edit_penalty,
        allow_drop=config.allow_drop,
    )
    transitions: list[PPOTransition] = []
    for source in source_queue.tolist():
        options = environment.legal_options(source)
        distribution = torch.distributions.Categorical(
            logits=option_logits(output, source, options)
        )
        chosen = distribution.sample()
        option = options[int(chosen)]
        reward, done = environment.step(source, option)
        transitions.append(
            PPOTransition(
                source_group=int(source),
                options=options,
                chosen_index=int(chosen),
                old_log_probability=float(
                    distribution.log_prob(chosen).detach().cpu()
                ),
                old_value=float(values[source].detach().cpu()),
                reward=float(reward),
                done=bool(done),
            )
        )

    next_value = 0.0
    advantage = 0.0
    for index in range(len(transitions) - 1, -1, -1):
        transition = transitions[index]
        nonterminal = 0.0 if transition.done else 1.0
        delta = (
            transition.reward
            + config.gamma * next_value * nonterminal
            - transition.old_value
        )
        advantage = (
            delta
            + config.gamma * config.gae_lambda * nonterminal * advantage
        )
        transition.advantage = float(advantage)
        transition.return_value = float(advantage + transition.old_value)
        next_value = transition.old_value
    return PPORollout(
        transitions=transitions,
        initial_edge_mask=environment.initial,
        final_edge_mask=environment.selected.copy(),
        source_queue=source_queue,
    )


def masked_ppo_loss(
    policy: MaskedGraphPPOPolicy,
    graph: GraphTensors,
    baseline_selected_mask: torch.Tensor,
    rollout: PPORollout,
    *,
    config: MaskedGraphPPOConfig = MaskedGraphPPOConfig(),
) -> tuple[torch.Tensor, dict[str, float | int]]:
    if not rollout.transitions:
        zero = next(policy.parameters()).sum() * 0.0
        return zero, {
            "loss": 0.0,
            "actor_loss": 0.0,
            "value_loss": 0.0,
            "entropy": 0.0,
            "transitions": 0,
        }
    output, values = policy(graph, baseline_selected_mask)
    new_log_probabilities = []
    entropies = []
    advantages = []
    returns = []
    old_log_probabilities = []
    predicted_values = []
    for transition in rollout.transitions:
        logits = option_logits(
            output,
            transition.source_group,
            transition.options,
        )
        distribution = torch.distributions.Categorical(logits=logits)
        chosen = torch.as_tensor(
            transition.chosen_index,
            dtype=torch.long,
            device=logits.device,
        )
        new_log_probabilities.append(distribution.log_prob(chosen))
        entropies.append(distribution.entropy())
        advantages.append(transition.advantage)
        returns.append(transition.return_value)
        old_log_probabilities.append(transition.old_log_probability)
        predicted_values.append(values[transition.source_group])

    new_log_probability = torch.stack(new_log_probabilities)
    old_log_probability = torch.as_tensor(
        old_log_probabilities,
        dtype=new_log_probability.dtype,
        device=new_log_probability.device,
    )
    advantage = torch.as_tensor(
        advantages,
        dtype=new_log_probability.dtype,
        device=new_log_probability.device,
    )
    if len(advantage) > 1:
        advantage = (advantage - advantage.mean()) / advantage.std(
            unbiased=False
        ).clamp_min(1e-6)
    return_target = torch.as_tensor(
        returns,
        dtype=new_log_probability.dtype,
        device=new_log_probability.device,
    )
    predicted_value = torch.stack(predicted_values)
    ratio = torch.exp(new_log_probability - old_log_probability)
    unclipped = ratio * advantage
    clipped = torch.clamp(
        ratio,
        1.0 - config.clip_ratio,
        1.0 + config.clip_ratio,
    ) * advantage
    actor_loss = -torch.minimum(unclipped, clipped).mean()
    value_loss = torch.mean((predicted_value - return_target) ** 2)
    entropy = torch.stack(entropies).mean()
    loss = (
        actor_loss
        + config.value_weight * value_loss
        - config.entropy_weight * entropy
    )
    return loss, {
        "loss": float(loss.detach().cpu()),
        "actor_loss": float(actor_loss.detach().cpu()),
        "value_loss": float(value_loss.detach().cpu()),
        "entropy": float(entropy.detach().cpu()),
        "transitions": len(rollout.transitions),
    }


__all__ = [
    "MaskedGraphEditEnv",
    "MaskedGraphPPOConfig",
    "MaskedGraphPPOPolicy",
    "PPOOption",
    "PPORollout",
    "PPOTransition",
    "collect_rollout",
    "decode_masked_graph_ppo",
    "initialize_masked_graph_ppo",
    "initialize_v40_masked_graph_ppo",
    "load_masked_graph_ppo_checkpoint",
    "masked_ppo_loss",
    "option_logits",
    "uncertain_source_queue",
]
