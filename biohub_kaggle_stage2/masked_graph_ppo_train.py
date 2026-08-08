"""Training loop for officially gated Edge-only Masked Graph-PPO."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import random
from typing import Mapping, Sequence

import numpy as np
import torch

from .bc_data import CacheRecord, slice_grouped_cache
from .edge_residual_bc import EdgeResidualConfig, graph_and_targets
from .graph_edit_oracle import GraphEditType
from .edge_residual_train import (
    EdgeResidualTrainingConfig,
    build_residual_windows,
)
from .grouped_cache import load_grouped_cache
from .masked_graph_ppo import (
    MaskedGraphPPOConfig,
    collect_rollout,
    initialize_masked_graph_ppo,
    initialize_v40_masked_graph_ppo,
    masked_ppo_loss,
)
from .sequence_oof import SequenceFold, build_leave_one_embryo_out_folds


@dataclass(frozen=True)
class MaskedGraphPPOTrainingConfig:
    epochs: int = 3
    learning_rate: float = 3e-5
    weight_decay: float = 1e-4
    ppo_updates_per_rollout: int = 2
    max_grad_norm: float = 0.5
    seed: int = 20260729
    direct_v40_actionable_curriculum: bool = False
    direct_v40_keep_control_ratio: float = 1.0
    select_best_training_epoch: bool = False
    window_config: EdgeResidualTrainingConfig = field(
        default_factory=lambda: EdgeResidualTrainingConfig(
            window_frames=32,
            window_stride=16,
        )
    )
    ppo: MaskedGraphPPOConfig = field(
        default_factory=MaskedGraphPPOConfig
    )


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def direct_v40_curriculum_source_mask(
    source_action_target: np.ndarray,
    source_action_known_mask: np.ndarray,
    *,
    keep_control_ratio: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict[str, int]]:
    """Balance rare legal edits with sampled KEEP controls for direct PPO."""

    if keep_control_ratio < 0:
        raise ValueError("keep_control_ratio must be non-negative")
    target = np.asarray(source_action_target, dtype=np.int64).reshape(-1)
    known = np.asarray(source_action_known_mask, dtype=bool).reshape(-1)
    if len(target) != len(known):
        raise ValueError("Action targets and known mask must align")
    actionable = np.flatnonzero(
        known & (target != int(GraphEditType.KEEP))
    )
    keep = np.flatnonzero(
        known & (target == int(GraphEditType.KEEP))
    )
    control_count = min(
        len(keep),
        int(np.ceil(float(keep_control_ratio) * len(actionable))),
    )
    controls = (
        np.asarray(
            rng.choice(keep, size=control_count, replace=False),
            dtype=np.int64,
        )
        if control_count
        else np.empty(0, dtype=np.int64)
    )
    mask = np.zeros(len(target), dtype=bool)
    mask[actionable] = True
    mask[controls] = True
    return mask, {
        "actionable_sources": int(len(actionable)),
        "keep_control_sources": int(len(controls)),
        "eligible_sources": int(np.sum(mask)),
    }


def train_masked_graph_ppo(
    records: Sequence[CacheRecord],
    bc_checkpoint: str | Path | None,
    official_oof_gate: Mapping[str, object] | None,
    output_path: str | Path,
    *,
    config: MaskedGraphPPOTrainingConfig = MaskedGraphPPOTrainingConfig(),
    device: torch.device | str | None = None,
    initialization_mode: str = "bc",
    fold: SequenceFold | None = None,
) -> dict[str, object]:
    """Train Edge PPO from either a gated BC actor or neutral frozen V40."""

    if not records:
        raise ValueError("At least one training sequence is required")
    if config.epochs < 1 or config.ppo_updates_per_rollout < 1:
        raise ValueError("PPO epochs and updates must be positive")
    if config.direct_v40_keep_control_ratio < 0:
        raise ValueError("Direct V40 KEEP-control ratio must be non-negative")
    if initialization_mode not in {"bc", "v40_direct"}:
        raise ValueError(f"Unsupported PPO initialization: {initialization_mode}")
    if initialization_mode == "bc" and not bool(
        (official_oof_gate or {}).get("pass", False)
    ):
        raise RuntimeError("Official BC OOF gate failed; PPO training is blocked")
    if initialization_mode == "bc" and bc_checkpoint is None:
        raise ValueError("BC initialization requires a checkpoint")
    device = torch.device(
        device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    _set_seed(config.seed)
    if initialization_mode == "bc":
        assert bc_checkpoint is not None and official_oof_gate is not None
        policy = initialize_masked_graph_ppo(
            bc_checkpoint,
            official_oof_gate,
            device=device,
        )
        actor_initialization: dict[str, object] = {
            "mode": "gated_edge_residual_bc",
            "checkpoint": str(bc_checkpoint),
        }
    else:
        first_arrays, _ = load_grouped_cache(records[0].path)
        first_graph, _, _ = graph_and_targets(first_arrays, device="cpu")
        actor_config = EdgeResidualConfig(
            node_input_dim=int(first_graph.node_features.shape[1]),
            edge_input_dim=int(first_graph.edge_features.shape[1]) + 1,
            baseline_logit_magnitude=0.0,
        )
        policy = initialize_v40_masked_graph_ppo(
            model_config=actor_config,
            seed=config.seed,
            device=device,
        )
        actor_initialization = {
            "mode": "neutral_v40",
            "bc_checkpoint_used": False,
            "deterministic_decode_before_training": "exact_v40",
            "legal_action_logits": "uniform",
        }
    optimizer = torch.optim.AdamW(
        policy.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    windows = build_residual_windows(records, config.window_config)
    rng = np.random.default_rng(config.seed)
    windows_by_cache: dict[Path, list[int]] = {}
    for index, item in enumerate(windows):
        windows_by_cache.setdefault(item.cache.path, []).append(index)
    cache_paths = list(windows_by_cache)
    history = []
    best_state_dict: dict[str, torch.Tensor] | None = None
    best_training_rank = (-float("inf"), -float("inf"))
    selected_training_epoch = config.epochs
    for epoch in range(1, config.epochs + 1):
        order = []
        for cache_index in rng.permutation(len(cache_paths)).tolist():
            local = windows_by_cache[cache_paths[cache_index]]
            order.extend(
                local[index] for index in rng.permutation(len(local)).tolist()
            )
        cached_path: Path | None = None
        cached_arrays: dict[str, np.ndarray] | None = None
        totals = {
            "loss": 0.0,
            "reward": 0.0,
            "transitions": 0,
            "rollouts": 0,
            "empty_rollouts": 0,
            "optimizer_steps": 0,
            "curriculum_actionable_sources": 0,
            "curriculum_keep_control_sources": 0,
            "keep_actions": 0,
            "swap_actions": 0,
            "drop_actions": 0,
            "positive_edit_actions": 0,
            "negative_edit_actions": 0,
        }
        for window_index in order:
            item = windows[window_index]
            if cached_path != item.cache.path:
                cached_arrays, _ = load_grouped_cache(item.cache.path)
                known = np.asarray(cached_arrays["edge_known_mask"], dtype=bool)
                truth = np.asarray(cached_arrays["edge_label"], dtype=bool)
                selected = np.asarray(
                    cached_arrays["v40_edge_selected_mask"],
                    dtype=bool,
                )
                cached_arrays["ppo_reward_baseline_edge_tp"] = np.asarray(
                    np.sum(known & truth & selected),
                    dtype=np.int64,
                )
                cached_arrays["ppo_reward_baseline_edge_fp"] = np.asarray(
                    np.sum(known & ~truth & selected),
                    dtype=np.int64,
                )
                cached_arrays["ppo_reward_baseline_edge_fn"] = np.asarray(
                    np.sum(known & truth & ~selected),
                    dtype=np.int64,
                )
                cached_path = item.cache.path
            assert cached_arrays is not None
            arrays = slice_grouped_cache(cached_arrays, item.window)
            graph, baseline, targets = graph_and_targets(arrays, device=device)
            eligible_source_mask = targets.source_action_known_mask
            if (
                initialization_mode == "v40_direct"
                and config.direct_v40_actionable_curriculum
            ):
                eligible_source_mask, curriculum = (
                    direct_v40_curriculum_source_mask(
                        targets.source_action_target,
                        targets.source_action_known_mask,
                        keep_control_ratio=(
                            config.direct_v40_keep_control_ratio
                        ),
                        rng=rng,
                    )
                )
                totals["curriculum_actionable_sources"] += curriculum[
                    "actionable_sources"
                ]
                totals["curriculum_keep_control_sources"] += curriculum[
                    "keep_control_sources"
                ]
            rollout = collect_rollout(
                policy,
                graph,
                baseline,
                arrays,
                config=config.ppo,
                eligible_source_mask=eligible_source_mask,
                rng=rng,
            )
            totals["rollouts"] += 1
            totals["transitions"] += len(rollout.transitions)
            totals["reward"] += sum(
                transition.reward for transition in rollout.transitions
            )
            for transition in rollout.transitions:
                action = transition.options[
                    transition.chosen_index
                ].action_type
                totals[f"{action.name.lower()}_actions"] += 1
                if action != GraphEditType.KEEP:
                    if transition.reward > 0:
                        totals["positive_edit_actions"] += 1
                    elif transition.reward < 0:
                        totals["negative_edit_actions"] += 1
            if not rollout.transitions:
                totals["empty_rollouts"] += 1
                continue
            for _ in range(config.ppo_updates_per_rollout):
                policy.train()
                optimizer.zero_grad(set_to_none=True)
                loss, _ = masked_ppo_loss(
                    policy,
                    graph,
                    baseline,
                    rollout,
                    config=config.ppo,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    policy.parameters(),
                    config.max_grad_norm,
                )
                optimizer.step()
                totals["loss"] += float(loss.detach().cpu())
                totals["optimizer_steps"] += 1
        totals["loss"] /= max(totals["optimizer_steps"], 1)
        totals["mean_reward"] = totals["reward"] / max(
            totals["transitions"], 1
        )
        edit_actions = totals["swap_actions"] + totals["drop_actions"]
        totals["positive_edit_precision"] = totals[
            "positive_edit_actions"
        ] / max(edit_actions, 1)
        history.append({"epoch": epoch, **totals})
        if config.select_best_training_epoch:
            precision_gate = float(
                totals["positive_edit_precision"] >= 0.5
                and totals["positive_edit_actions"] > 0
            )
            training_rank = (precision_gate, float(totals["mean_reward"]))
            if training_rank > best_training_rank:
                best_training_rank = training_rank
                selected_training_epoch = epoch
                best_state_dict = {
                    key: value.detach().cpu().clone()
                    for key, value in policy.state_dict().items()
                }
        print(
            f"masked PPO epoch {epoch:02d}: "
            f"loss={totals['loss']:.6f} "
            f"reward={totals['reward']:.3f} "
            f"transitions={totals['transitions']}",
            flush=True,
        )

    if config.select_best_training_epoch:
        if best_state_dict is None:
            raise RuntimeError("No finite direct-PPO training epoch was selected")
        policy.load_state_dict(best_state_dict, strict=True)
        del best_state_dict

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": (
            "biohub_v40_direct_masked_graph_ppo_edge_v1"
            if initialization_mode == "v40_direct"
            else "biohub_masked_graph_ppo_edge_v1"
        ),
        "policy_state_dict": policy.state_dict(),
        "actor_model_config": policy.actor.config.to_dict(),
        "training_config": asdict(config),
        "initialization": actor_initialization,
        "official_bc_oof_gate": (
            dict(official_oof_gate) if official_oof_gate is not None else None
        ),
        "source_bc_checkpoint": (
            str(bc_checkpoint) if bc_checkpoint is not None else None
        ),
        "fold": asdict(fold) if fold is not None else None,
        "outer_validation_used_for_model_selection": False,
        "training_source_mask": (
            "edge_only_targets.actionable_plus_sampled_keep_controls"
            if (
                initialization_mode == "v40_direct"
                and config.direct_v40_actionable_curriculum
            )
            else "edge_only_targets.source_action_known_mask"
        ),
        "training_protocol": (
            (
                "v40_direct_actionable_curriculum_v2"
                if config.ppo.allow_drop
                else "v40_direct_atomic_swap_curriculum_v1"
            )
            if (
                initialization_mode == "v40_direct"
                and config.direct_v40_actionable_curriculum
            )
            else "standard"
        ),
        "legal_action_space": (
            ["KEEP", "DROP", "SWAP"]
            if config.ppo.allow_drop
            else ["KEEP", "SWAP"]
        ),
        "checkpoint_selection": {
            "scope": "training_rollouts_only",
            "outer_validation_used": False,
            "metric": (
                "precision_gate_then_mean_reward"
                if config.select_best_training_epoch
                else "last_epoch"
            ),
            "selected_epoch": int(selected_training_epoch),
        },
        "reward_metric": "full_cache_candidate_edge_jaccard_delta",
        "official_metric_used_for_training": False,
        "records": [record.sample_id for record in records],
        "embryos": sorted({record.embryo_id for record in records}),
        "division_head_enabled": False,
        "gap_head_enabled": False,
        "history": history,
    }
    torch.save(payload, output)
    summary = {
        key: value
        for key, value in payload.items()
        if key not in {"policy_state_dict"}
    }
    output.with_suffix(".json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return summary


def train_v40_direct_masked_graph_ppo(
    records: Sequence[CacheRecord],
    output_path: str | Path,
    *,
    config: MaskedGraphPPOTrainingConfig = MaskedGraphPPOTrainingConfig(),
    device: torch.device | str | None = None,
    fold: SequenceFold | None = None,
) -> dict[str, object]:
    """Train PPO directly from an exact frozen-V40 initial policy."""

    return train_masked_graph_ppo(
        records,
        None,
        None,
        output_path,
        config=config,
        device=device,
        initialization_mode="v40_direct",
        fold=fold,
    )


def _train_masked_graph_ppo_fold_worker(
    records: Sequence[CacheRecord],
    bc_checkpoint: str,
    official_oof_gate: Mapping[str, object],
    output_path: str,
    config: MaskedGraphPPOTrainingConfig,
    device_index: int,
) -> dict[str, object]:
    torch.cuda.set_device(device_index)
    return train_masked_graph_ppo(
        records,
        bc_checkpoint,
        official_oof_gate,
        output_path,
        config=config,
        device=torch.device(f"cuda:{device_index}"),
    )


def train_masked_graph_ppo_oof_records(
    records: Sequence[CacheRecord],
    bc_oof_dir: str | Path,
    official_oof_gate: Mapping[str, object],
    output_dir: str | Path,
    *,
    config: MaskedGraphPPOTrainingConfig = MaskedGraphPPOTrainingConfig(),
    device: torch.device | str | None = None,
) -> list[dict[str, object]]:
    """Train one PPO policy per strict outer BC fold."""

    if not bool(official_oof_gate.get("pass", False)):
        raise RuntimeError("Official BC OOF gate failed; PPO OOF is blocked")
    records = list(records)
    folds = build_leave_one_embryo_out_folds(records)
    by_sample = {record.sample_id: record for record in records}
    bc_root = Path(bc_oof_dir)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    jobs: list[
        tuple[SequenceFold, list[CacheRecord], Path, Path]
    ] = []
    for fold in folds:
        bc_checkpoint = bc_root / f"{fold.name}_edge_residual_best.pt"
        if not bc_checkpoint.is_file():
            raise FileNotFoundError(bc_checkpoint)
        output_path = destination / f"{fold.name}_masked_graph_ppo.pt"
        jobs.append(
            (
                fold,
                [by_sample[sample] for sample in fold.train_samples],
                bc_checkpoint,
                output_path,
            )
        )

    parallel = device is None and torch.cuda.device_count() >= len(jobs)
    if parallel:
        context = mp.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=len(jobs),
            mp_context=context,
        ) as executor:
            futures = [
                executor.submit(
                    _train_masked_graph_ppo_fold_worker,
                    train_records,
                    str(bc_checkpoint),
                    official_oof_gate,
                    str(output_path),
                    config,
                    device_index,
                )
                for device_index, (
                    _fold,
                    train_records,
                    bc_checkpoint,
                    output_path,
                ) in enumerate(jobs)
            ]
            summaries = [future.result() for future in futures]
    else:
        summaries = [
            train_masked_graph_ppo(
                train_records,
                bc_checkpoint,
                official_oof_gate,
                output_path,
                config=config,
                device=device,
            )
            for _fold, train_records, bc_checkpoint, output_path in jobs
        ]
    results = []
    for (fold, _records, bc_checkpoint, output_path), summary in zip(
        jobs,
        summaries,
    ):
        results.append(
            {
                "fold": asdict(fold),
                "source_bc_checkpoint": str(bc_checkpoint),
                "ppo_checkpoint": str(output_path),
                "training": summary,
            }
        )
    (destination / "masked_graph_ppo_oof_training.json").write_text(
        json.dumps(
            {
                "parallel_folds": parallel,
                "folds": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return results


def _train_v40_direct_fold_worker(
    records: Sequence[CacheRecord],
    output_path: str,
    config: MaskedGraphPPOTrainingConfig,
    fold: SequenceFold,
    device_index: int,
) -> dict[str, object]:
    torch.cuda.set_device(device_index)
    return train_v40_direct_masked_graph_ppo(
        records,
        output_path,
        config=config,
        device=torch.device(f"cuda:{device_index}"),
        fold=fold,
    )


def train_v40_direct_masked_graph_ppo_oof_records(
    records: Sequence[CacheRecord],
    output_dir: str | Path,
    *,
    config: MaskedGraphPPOTrainingConfig = MaskedGraphPPOTrainingConfig(),
    device: torch.device | str | None = None,
) -> list[dict[str, object]]:
    """Train one neutral-V40 PPO policy per leave-one-embryo-out fold."""

    records = list(records)
    folds = build_leave_one_embryo_out_folds(records)
    by_sample = {record.sample_id: record for record in records}
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    jobs: list[tuple[SequenceFold, list[CacheRecord], Path]] = []
    for fold in folds:
        output_path = destination / f"{fold.name}_v40_direct_masked_graph_ppo.pt"
        jobs.append(
            (
                fold,
                [by_sample[sample] for sample in fold.train_samples],
                output_path,
            )
        )

    parallel = device is None and torch.cuda.device_count() >= len(jobs)
    if parallel:
        context = mp.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=len(jobs),
            mp_context=context,
        ) as executor:
            futures = [
                executor.submit(
                    _train_v40_direct_fold_worker,
                    train_records,
                    str(output_path),
                    config,
                    fold,
                    device_index,
                )
                for device_index, (fold, train_records, output_path) in enumerate(
                    jobs
                )
            ]
            summaries = [future.result() for future in futures]
    else:
        summaries = [
            train_v40_direct_masked_graph_ppo(
                train_records,
                output_path,
                config=config,
                device=device,
                fold=fold,
            )
            for fold, train_records, output_path in jobs
        ]

    results = []
    for (fold, _records, output_path), summary in zip(jobs, summaries):
        results.append(
            {
                "fold": asdict(fold),
                "initialization": "neutral_v40",
                "ppo_checkpoint": str(output_path),
                "training": summary,
            }
        )
    (destination / "v40_direct_masked_graph_ppo_oof_training.json").write_text(
        json.dumps(
            {
                "schema": "biohub_v40_direct_masked_graph_ppo_oof_training_v1",
                "parallel_folds": parallel,
                "folds": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return results


__all__ = [
    "MaskedGraphPPOTrainingConfig",
    "direct_v40_curriculum_source_mask",
    "train_masked_graph_ppo",
    "train_masked_graph_ppo_oof_records",
    "train_v40_direct_masked_graph_ppo",
    "train_v40_direct_masked_graph_ppo_oof_records",
]
