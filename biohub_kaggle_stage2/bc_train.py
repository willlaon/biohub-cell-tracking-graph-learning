"""End-to-end masked behavioral cloning over full grouped-cache datasets."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import json
import multiprocessing as mp
from pathlib import Path
import random
from typing import Iterable, Mapping, Sequence

import numpy as np
import torch

from .bc_data import (
    CacheRecord,
    WindowSpec,
    build_window_specs,
    expert_actions_from_arrays,
    slice_grouped_cache,
)
from .bc_decode import (
    DecodeConfig,
    aggregate_known_metrics,
    decode_prepared_policy,
    decode_primary_baseline,
    known_graph_metrics,
    prepare_policy_decode,
)
from .bc_model import (
    BCModelConfig,
    ResidualGraphPolicy,
    graph_tensors_from_arrays,
    masked_bc_loss,
)
from .grouped_cache import load_grouped_cache


@dataclass(frozen=True)
class BCTrainingConfig:
    window_frames: int = 32
    window_stride: int = 16
    division_context_before: int = 8
    division_window_repeat: int = 3
    epochs: int = 12
    final_epochs: int | None = None
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    gradient_accumulation: int = 8
    max_grad_norm: float = 0.5
    patience: int = 4
    seed: int = 20260725
    edge_thresholds: tuple[float, ...] = (0.38, 0.44, 0.50, 0.56)
    division_thresholds: tuple[float, ...] = (0.40, 0.55, 0.70, 0.85)

    def __post_init__(self) -> None:
        if self.window_frames < 2 or self.window_stride < 1:
            raise ValueError("Invalid training window configuration")
        if self.epochs < 1 or self.gradient_accumulation < 1:
            raise ValueError("epochs and gradient_accumulation must be positive")
        if self.division_window_repeat < 1:
            raise ValueError("division_window_repeat must be positive")
        if self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError("Invalid optimizer configuration")
        if self.patience < 1:
            raise ValueError("patience must be positive")


@dataclass(frozen=True)
class WindowRecord:
    cache: CacheRecord
    window: WindowSpec


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_training_windows(
    records: Sequence[CacheRecord],
    config: BCTrainingConfig,
) -> list[WindowRecord]:
    """Build a complete all-sample window manifest with division oversampling."""

    windows: list[WindowRecord] = []
    for record in records:
        arrays, _ = load_grouped_cache(record.path)
        specs = build_window_specs(
            arrays,
            sample_id=record.sample_id,
            embryo_id=record.embryo_id,
            window_frames=config.window_frames,
            stride=config.window_stride,
            division_context_before=config.division_context_before,
        )
        for spec in specs:
            repeats = config.division_window_repeat if spec.contains_division else 1
            windows.extend(WindowRecord(record, spec) for _ in range(repeats))
    return windows


def shuffle_windows_by_cache(
    windows: Sequence[WindowRecord],
    rng: np.random.Generator,
) -> list[WindowRecord]:
    """Shuffle caches and their local windows while keeping each cache contiguous."""

    grouped: dict[Path, list[WindowRecord]] = {}
    for window in windows:
        grouped.setdefault(window.cache.path, []).append(window)

    cache_paths = list(grouped)
    ordered: list[WindowRecord] = []
    for cache_index in rng.permutation(len(cache_paths)).tolist():
        local = grouped[cache_paths[cache_index]]
        local_order = rng.permutation(len(local)).tolist()
        ordered.extend(local[index] for index in local_order)
    return ordered


def audit_expert_replay(records: Sequence[CacheRecord]) -> dict[str, int]:
    """Require exact expert reconstruction for every cache before optimization."""

    cache_count = action_count = edge_count = division_count = 0
    for record in records:
        arrays, _ = load_grouped_cache(record.path)
        actions = expert_actions_from_arrays(arrays)
        cache_count += 1
        action_count += len(actions)
        edge_count += sum(len(action.children) for action in actions)
        division_count += sum(action.event_type == 1 for action in actions)
    return {
        "caches": cache_count,
        "expert_actions": action_count,
        "expert_edges": edge_count,
        "expert_divisions": division_count,
        "replay_pass": True,
    }


def _model_config_from_record(record: CacheRecord) -> BCModelConfig:
    arrays, _ = load_grouped_cache(record.path)
    return BCModelConfig(
        node_feature_dim=int(np.asarray(arrays["group_feature"]).shape[1]),
        action_count=int(len(np.asarray(arrays["axial_action_offsets"]))),
    )


def _detach_output(output):
    from .bc_model import PolicyOutput

    return PolicyOutput(
        axial_logits=output.axial_logits.detach().cpu(),
        event_logits=output.event_logits.detach().cpu(),
        edge_logits=output.edge_logits.detach().cpu(),
    )


@torch.inference_mode()
def evaluate_policy_grid(
    model: ResidualGraphPolicy,
    records: Sequence[CacheRecord],
    device: torch.device,
    config: BCTrainingConfig,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Evaluate primary and all BC decoder thresholds on complete validation FOVs."""

    model.eval()
    grid = [
        DecodeConfig(edge_threshold=edge, division_threshold=division)
        for edge in config.edge_thresholds
        for division in config.division_thresholds
    ]
    rows_by_grid: list[list[Mapping[str, float | int]]] = [[] for _ in grid]
    baseline_rows: list[Mapping[str, float | int]] = []

    for record in records:
        arrays, _ = load_grouped_cache(record.path)
        graph_device = graph_tensors_from_arrays(arrays, device=device)
        output_cpu = _detach_output(model(graph_device))
        prepared = prepare_policy_decode(arrays, output_cpu)
        baseline_rows.append(
            known_graph_metrics(
                arrays,
                decode_primary_baseline(arrays),
            )
        )
        for index, decode_config in enumerate(grid):
            decoded = decode_prepared_policy(prepared, decode_config)
            rows_by_grid[index].append(known_graph_metrics(arrays, decoded))

    baseline = aggregate_known_metrics(list(baseline_rows))
    table: list[dict[str, object]] = []
    for decode_config, rows in zip(grid, rows_by_grid):
        metrics = aggregate_known_metrics(list(rows))
        table.append(
            {
                "edge_threshold": decode_config.edge_threshold,
                "division_threshold": decode_config.division_threshold,
                **metrics,
            }
        )
    table.sort(
        key=lambda row: (
            float(row["bc_gate_score"]),
            float(row["edge_jaccard"]),
            float(row["division_jaccard"])
            if float(row["division_jaccard"]) == float(row["division_jaccard"])
            else -1.0,
            float(row["edge_threshold"]),
        ),
        reverse=True,
    )
    best = {
        "baseline": baseline,
        "best_bc": table[0] if table else {},
        "bc_not_below_primary": (
            bool(table)
            and float(table[0]["bc_gate_score"])
            >= float(baseline["bc_gate_score"])
        ),
    }
    return best, table


def _train_one_epoch(
    model: ResidualGraphPolicy,
    optimizer: torch.optim.Optimizer,
    windows: Sequence[WindowRecord],
    device: torch.device,
    config: BCTrainingConfig,
    rng: np.random.Generator,
) -> dict[str, float | int]:
    model.train()
    order = shuffle_windows_by_cache(windows, rng)
    optimizer.zero_grad(set_to_none=True)
    totals = {
        "loss": 0.0,
        "edge_loss": 0.0,
        "event_loss": 0.0,
        "axial_loss": 0.0,
        "known_edges": 0,
        "known_events": 0,
        "known_axial": 0,
    }
    used = 0
    cached_path: Path | None = None
    cached_arrays: dict[str, np.ndarray] | None = None

    for step, window_record in enumerate(order, start=1):
        if cached_path != window_record.cache.path:
            cached_arrays, _ = load_grouped_cache(window_record.cache.path)
            cached_path = window_record.cache.path
        assert cached_arrays is not None
        sliced = slice_grouped_cache(cached_arrays, window_record.window)
        graph = graph_tensors_from_arrays(sliced, device=device)
        output = model(graph)
        loss, metrics = masked_bc_loss(output, graph)
        if not torch.isfinite(loss):
            raise FloatingPointError(
                f"Non-finite BC loss in {window_record.cache.sample_id}"
            )
        accumulation_start = (
            (step - 1) // config.gradient_accumulation
        ) * config.gradient_accumulation
        accumulation_size = min(
            config.gradient_accumulation,
            len(order) - accumulation_start,
        )
        (loss / accumulation_size).backward()
        used += 1
        for key in ("loss", "edge_loss", "event_loss", "axial_loss"):
            totals[key] += float(metrics[key])
        for key in ("known_edges", "known_events", "known_axial"):
            totals[key] += int(metrics[key])

        if step % config.gradient_accumulation == 0 or step == len(order):
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

    for key in ("loss", "edge_loss", "event_loss", "axial_loss"):
        totals[key] /= max(used, 1)
    totals["windows"] = used
    return totals


def train_fold(
    train_records: Sequence[CacheRecord],
    validation_records: Sequence[CacheRecord],
    output_dir: str | Path,
    *,
    fold_name: str,
    training_config: BCTrainingConfig = BCTrainingConfig(),
    model_config: BCModelConfig | None = None,
    device: torch.device | None = None,
) -> dict[str, object]:
    """Train one embryo-disjoint fold and retain its best validation checkpoint."""

    if not train_records or not validation_records:
        raise ValueError("Both train and validation records are required")
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_deterministic_seed(training_config.seed)
    replay = audit_expert_replay([*train_records, *validation_records])
    windows = build_training_windows(train_records, training_config)
    if not windows:
        raise ValueError("No BC training windows were produced")
    model_config = model_config or _model_config_from_record(train_records[0])
    model = ResidualGraphPolicy(model_config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training_config.learning_rate,
        weight_decay=training_config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=training_config.epochs,
        eta_min=training_config.learning_rate * 0.1,
    )
    rng = np.random.default_rng(training_config.seed)
    history: list[dict[str, object]] = []
    best_score = -np.inf
    best_epoch = 0
    stale_epochs = 0
    checkpoint_path = output_path / f"{fold_name}_best.pt"

    for epoch in range(1, training_config.epochs + 1):
        train_metrics = _train_one_epoch(
            model,
            optimizer,
            windows,
            device,
            training_config,
            rng,
        )
        validation_summary, grid_table = evaluate_policy_grid(
            model,
            validation_records,
            device,
            training_config,
        )
        scheduler.step()
        best_bc = validation_summary["best_bc"]
        score = float(best_bc["bc_gate_score"])
        row = {
            "epoch": epoch,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            **train_metrics,
            "validation": validation_summary,
        }
        history.append(row)
        print(
            f"{fold_name} epoch {epoch:02d}: "
            f"loss={train_metrics['loss']:.5f} "
            f"BC={score:.5f} "
            f"primary={validation_summary['baseline']['bc_gate_score']:.5f}",
            flush=True,
        )
        if score > best_score + 1e-6:
            best_score = score
            best_epoch = epoch
            stale_epochs = 0
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "model_config": model_config.to_dict(),
                    "training_config": asdict(training_config),
                    "fold_name": fold_name,
                    "epoch": epoch,
                    "validation_summary": validation_summary,
                    "threshold_grid": grid_table,
                    "expert_replay": replay,
                },
                checkpoint_path,
            )
        else:
            stale_epochs += 1
        if stale_epochs >= training_config.patience:
            break

    result = {
        "fold_name": fold_name,
        "train_embryos": sorted({record.embryo_id for record in train_records}),
        "validation_embryos": sorted(
            {record.embryo_id for record in validation_records}
        ),
        "train_caches": len(train_records),
        "validation_caches": len(validation_records),
        "training_windows": len(windows),
        "best_epoch": best_epoch,
        "best_score": best_score,
        "checkpoint": str(checkpoint_path),
        "expert_replay": replay,
        "history": history,
    }
    (output_path / f"{fold_name}_summary.json").write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )
    return result


def _train_fold_on_device(
    records: Sequence[CacheRecord],
    output_dir: str,
    validation_embryo: str,
    training_config: BCTrainingConfig,
    device_index: int,
) -> dict[str, object]:
    """Spawn-safe entry point for one embryo-disjoint GPU fold."""

    torch.cuda.set_device(device_index)
    train_records = [
        record for record in records if record.embryo_id != validation_embryo
    ]
    validation_records = [
        record for record in records if record.embryo_id == validation_embryo
    ]
    return train_fold(
        train_records,
        validation_records,
        output_dir,
        fold_name=f"validate_{validation_embryo}",
        training_config=training_config,
        device=torch.device(f"cuda:{device_index}"),
    )


def train_two_fold_and_final(
    records: Sequence[CacheRecord],
    output_dir: str | Path,
    *,
    training_config: BCTrainingConfig = BCTrainingConfig(),
    device: torch.device | None = None,
) -> dict[str, object]:
    """Run leave-one-embryo-out folds, then fit the deployable all-data policy."""

    embryos = sorted({record.embryo_id for record in records})
    if len(embryos) < 2:
        raise ValueError("At least two embryos are required for embryo-disjoint CV")
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    available_gpus = torch.cuda.device_count() if device is None else 0
    parallel_folds = available_gpus >= len(embryos)
    if parallel_folds:
        print(
            f"Training {len(embryos)} CV folds in parallel on "
            f"{available_gpus} GPUs",
            flush=True,
        )
        context = mp.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=len(embryos),
            mp_context=context,
        ) as executor:
            futures = [
                executor.submit(
                    _train_fold_on_device,
                    records,
                    str(output_path),
                    validation_embryo,
                    training_config,
                    device_index,
                )
                for device_index, validation_embryo in enumerate(embryos)
            ]
            fold_results = [future.result() for future in futures]
    else:
        fold_results = []
        for validation_embryo in embryos:
            train_records = [
                record
                for record in records
                if record.embryo_id != validation_embryo
            ]
            validation_records = [
                record
                for record in records
                if record.embryo_id == validation_embryo
            ]
            fold_results.append(
                train_fold(
                    train_records,
                    validation_records,
                    output_path,
                    fold_name=f"validate_{validation_embryo}",
                    training_config=training_config,
                    device=device,
                )
            )

    fold_payloads = [
        torch.load(result["checkpoint"], map_location="cpu", weights_only=False)
        for result in fold_results
    ]
    accepted = all(
        bool(payload["validation_summary"]["bc_not_below_primary"])
        for payload in fold_payloads
    )
    best_epochs = [int(payload["epoch"]) for payload in fold_payloads]
    final_epochs = (
        training_config.final_epochs
        if training_config.final_epochs is not None
        else max(1, int(round(float(np.median(best_epochs)))))
    )
    chosen_threshold = {
        "edge_threshold": float(
            np.median(
                [
                    payload["validation_summary"]["best_bc"]["edge_threshold"]
                    for payload in fold_payloads
                ]
            )
        ),
        "division_threshold": float(
            np.median(
                [
                    payload["validation_summary"]["best_bc"]["division_threshold"]
                    for payload in fold_payloads
                ]
            )
        ),
    }

    final_config = BCTrainingConfig(
        **{
            **asdict(training_config),
            "epochs": final_epochs,
            "patience": final_epochs + 1,
        }
    )
    set_deterministic_seed(final_config.seed + 17)
    replay = audit_expert_replay(records)
    windows = build_training_windows(records, final_config)
    model_config = _model_config_from_record(records[0])
    model = ResidualGraphPolicy(model_config).to(
        device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    final_device = next(model.parameters()).device
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=final_config.learning_rate,
        weight_decay=final_config.weight_decay,
    )
    rng = np.random.default_rng(final_config.seed + 17)
    final_history = []
    for epoch in range(1, final_epochs + 1):
        metrics = _train_one_epoch(
            model,
            optimizer,
            windows,
            final_device,
            final_config,
            rng,
        )
        final_history.append({"epoch": epoch, **metrics})
        print(
            f"final epoch {epoch:02d}: loss={metrics['loss']:.5f}",
            flush=True,
        )

    final_path = output_path / "biohub_bc_all_labeled.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "model_config": model_config.to_dict(),
            "training_config": asdict(final_config),
            "epochs": final_epochs,
            "decode_thresholds": chosen_threshold,
            "cv_gate_pass": accepted,
            "fold_summaries": [
                payload["validation_summary"] for payload in fold_payloads
            ],
            "expert_replay": replay,
        },
        final_path,
    )
    summary = {
        "embryos": embryos,
        "caches": len(records),
        "folds": fold_results,
        "parallel_folds": parallel_folds,
        "cv_gate_pass": accepted,
        "final_epochs": final_epochs,
        "decode_thresholds": chosen_threshold,
        "final_checkpoint": str(final_path),
        "final_training_windows": len(windows),
        "expert_replay": replay,
        "final_history": final_history,
    }
    (output_path / "stage2c_bc_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return summary


def load_policy_checkpoint(
    path: str | Path,
    *,
    device: torch.device | str = "cpu",
) -> tuple[ResidualGraphPolicy, dict[str, object]]:
    payload = torch.load(path, map_location=device, weights_only=False)
    model = ResidualGraphPolicy(BCModelConfig(**payload["model_config"]))
    model.load_state_dict(payload["state_dict"], strict=True)
    model.to(device).eval()
    return model, payload
