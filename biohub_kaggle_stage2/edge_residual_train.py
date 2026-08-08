"""Sequence-held-out training for the V40 Edge residual BC policy."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import csv
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import random
from typing import Mapping, Sequence

import numpy as np
import torch

from biohub_kaggle_stage0.stage0_core import read_ground_truth

from .bc_data import (
    CacheRecord,
    WindowSpec,
    build_window_specs,
    discover_cache_records,
    slice_grouped_cache,
)
from .edge_residual_bc import (
    EdgeResidualConfig,
    EdgeResidualOutput,
    EdgeResidualPolicy,
    decode_edge_residual,
    edge_residual_loss,
    graph_and_targets,
)
from .grouped_cache import load_grouped_cache, save_grouped_cache
from .graph_edit_oracle import (
    build_gap_oracle_arrays,
    build_oracle_source_supervision_mask,
    derive_graph_edit_oracle,
    summarize_graph_edit_actions,
)
from .sequence_oof import (
    SequenceFold,
    build_leave_one_embryo_out_folds,
    write_sequence_oof_manifest,
)
from .v40_residual import (
    V40Graph,
    build_v40_overlay,
    require_v40_overlay_quality,
)


@dataclass(frozen=True)
class EdgeResidualTrainingConfig:
    baseline_name: str = "hybrid_axial_v1_coupled"
    window_frames: int = 32
    window_stride: int = 16
    epochs: int = 10
    final_epochs: int | None = None
    learning_rate: float = 2e-4
    weight_decay: float = 1e-4
    gradient_accumulation: int = 8
    max_grad_norm: float = 0.5
    patience: int = 3
    seed: int = 20260728
    inner_selection_fraction: float = 0.15
    edit_budget_fractions: tuple[float, ...] = (0.01, 0.025, 0.05)
    edit_confidence_thresholds: tuple[float, ...] = (0.55, 0.65, 0.75)
    edge_probability_thresholds: tuple[float, ...] = (0.45, 0.50, 0.55)
    minimum_overlay_node_fraction: float = 0.99
    minimum_overlay_edge_fraction: float = 0.95
    minimum_overlay_safe_source_fraction: float = 0.99


@dataclass(frozen=True)
class ResidualWindow:
    cache: CacheRecord
    window: WindowSpec


def build_inner_sequence_split(
    records: Sequence[CacheRecord],
    config: EdgeResidualTrainingConfig,
) -> tuple[list[CacheRecord], list[CacheRecord]]:
    """Create a deterministic whole-sequence split inside the outer train set."""

    if len(records) < 2:
        raise ValueError(
            "Nested OOF model selection requires at least two outer-train sequences"
        )
    fraction = float(config.inner_selection_fraction)
    if not 0.0 < fraction < 1.0:
        raise ValueError("inner_selection_fraction must be strictly between 0 and 1")
    ordered = sorted(
        records,
        key=lambda record: hashlib.sha256(
            f"{config.seed}:{record.sample_id}".encode("utf-8")
        ).hexdigest(),
    )
    selection_count = min(
        len(ordered) - 1,
        max(1, int(round(len(ordered) * fraction))),
    )
    selection_ids = {
        record.sample_id for record in ordered[:selection_count]
    }
    fit = sorted(
        (record for record in records if record.sample_id not in selection_ids),
        key=lambda record: record.sample_id,
    )
    selection = sorted(
        (record for record in records if record.sample_id in selection_ids),
        key=lambda record: record.sample_id,
    )
    if {record.sample_id for record in fit} & {
        record.sample_id for record in selection
    }:
        raise AssertionError("Inner fit/selection sequence leakage")
    return fit, selection


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_v40_graph_csvs(paths: Sequence[str | Path]) -> dict[str, V40Graph]:
    """Stream one or more V40 output CSVs into per-sequence graphs."""

    node_rows: dict[str, list[tuple[int, int, float, float, float]]] = {}
    edge_rows: dict[str, list[tuple[int, int]]] = {}
    for path in paths:
        with Path(path).open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            required = {
                "dataset",
                "row_type",
                "node_id",
                "t",
                "z",
                "y",
                "x",
                "source_id",
                "target_id",
            }
            if reader.fieldnames is None or not required.issubset(reader.fieldnames):
                raise ValueError(f"Bad V40 CSV header in {path}")
            for row in reader:
                sample_id = row["dataset"]
                if row["row_type"] == "node":
                    node_rows.setdefault(sample_id, []).append(
                        (
                            int(row["node_id"]),
                            int(row["t"]),
                            float(row["z"]),
                            float(row["y"]),
                            float(row["x"]),
                        )
                    )
                elif row["row_type"] == "edge":
                    edge_rows.setdefault(sample_id, []).append(
                        (int(row["source_id"]), int(row["target_id"]))
                    )
                else:
                    raise ValueError(f"Unknown row_type {row['row_type']!r}")

    graphs: dict[str, V40Graph] = {}
    for sample_id, rows in node_rows.items():
        rows.sort(key=lambda row: row[0])
        nodes = np.asarray(rows, dtype=np.float64)
        graphs[sample_id] = V40Graph(
            node_ids=nodes[:, 0].astype(np.int64),
            node_t=nodes[:, 1].astype(np.int32),
            node_zyx=nodes[:, 2:5].astype(np.float32),
            edges=np.asarray(
                edge_rows.get(sample_id, []),
                dtype=np.int64,
            ).reshape(-1, 2),
        )
    extra_edges = sorted(set(edge_rows) - set(graphs))
    if extra_edges:
        raise ValueError(f"V40 CSV has edges without nodes: {extra_edges[:8]}")
    return graphs


def build_v40_residual_caches(
    records: Sequence[CacheRecord],
    graphs: Mapping[str, V40Graph],
    output_dir: str | Path,
    *,
    config: EdgeResidualTrainingConfig = EdgeResidualTrainingConfig(),
    ground_truth_root: str | Path | None = None,
) -> tuple[list[CacheRecord], list[dict[str, object]]]:
    """Attach exact V40 masks and fail before training if alignment is poor."""

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    expected = {record.sample_id for record in records}
    if set(graphs) != expected:
        raise ValueError(
            "V40/cache sample mismatch: "
            f"missing={sorted(expected - set(graphs))[:8]}, "
            f"extra={sorted(set(graphs) - expected)[:8]}"
        )

    residual_records: list[CacheRecord] = []
    audits: list[dict[str, object]] = []
    failed_quality: list[str] = []
    failed_oracle: list[str] = []
    audit_path = destination.parent / "v40_overlay_audit.json"

    def write_audit() -> None:
        failed = sorted(set(failed_quality) | set(failed_oracle))
        audit_path.write_text(
            json.dumps(
                {
                    "minimum_node_fraction": config.minimum_overlay_node_fraction,
                    "minimum_edge_fraction": config.minimum_overlay_edge_fraction,
                    "minimum_safe_source_fraction": (
                        config.minimum_overlay_safe_source_fraction
                    ),
                    "failed_samples": failed,
                    "failed_quality_samples": failed_quality,
                    "failed_oracle_samples": failed_oracle,
                    "samples": audits,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    for position, record in enumerate(records, start=1):
        arrays, metadata = load_grouped_cache(record.path)
        if ground_truth_root is not None:
            gt = read_ground_truth(
                Path(ground_truth_root) / f"{record.sample_id}.geff"
            )
            arrays = {
                **arrays,
                **build_gap_oracle_arrays(
                    arrays,
                    gt_node_ids=gt.node_ids,
                    gt_times=gt.times,
                    gt_edges=gt.edges,
                ),
            }
        overlay = build_v40_overlay(arrays, graphs[record.sample_id])
        try:
            require_v40_overlay_quality(
                overlay,
                minimum_node_fraction=config.minimum_overlay_node_fraction,
                minimum_edge_fraction=config.minimum_overlay_edge_fraction,
                minimum_safe_source_fraction=(
                    config.minimum_overlay_safe_source_fraction
                ),
            )
        except ValueError:
            failed_quality.append(record.sample_id)
        augmented = {**arrays, **overlay.arrays}
        supervision_mask = build_oracle_source_supervision_mask(
            augmented,
            overlay.arrays["v40_source_editable_mask"],
        )
        augmented["oracle_source_supervision_mask"] = supervision_mask
        oracle_summary: dict[str, int] = {}
        oracle_error: str | None = None
        try:
            oracle_summary = summarize_graph_edit_actions(
                derive_graph_edit_oracle(
                    augmented,
                    overlay.arrays["v40_edge_selected_mask"],
                    source_editable_mask=supervision_mask,
                )
            )
        except (ValueError, AssertionError) as error:
            failed_oracle.append(record.sample_id)
            oracle_error = f"{type(error).__name__}: {error}"
        audits.append(
            {
                "sample_id": record.sample_id,
                **overlay.audit,
                "oracle_error": oracle_error,
                **{
                    f"oracle_{key}": value
                    for key, value in oracle_summary.items()
                },
            },
        )
        write_audit()
        if oracle_error is None:
            output_path = destination / f"{record.sample_id}.npz"
            save_grouped_cache(
                output_path,
                augmented,
                {
                    **metadata,
                    "v40_residual_overlay": overlay.audit,
                    "v40_baseline": config.baseline_name,
                    "graph_edit_oracle": oracle_summary,
                    "gt_used_for_candidate_features": False,
                },
            )
            residual_records.append(
                CacheRecord(
                    path=output_path,
                    sample_id=record.sample_id,
                    embryo_id=record.embryo_id,
                    split=record.split,
                )
            )
        print(
            f"[overlay {position}/{len(records)}] {record.sample_id}: "
            f"nodes={float(overlay.audit['node_match_fraction']):.5f} "
            f"edges={float(overlay.audit['edge_representation_fraction']):.5f}",
            flush=True,
        )
    failed = sorted(set(failed_quality) | set(failed_oracle))
    if failed:
        raise ValueError(
            "V40 overlay/oracle gate failed for "
            f"{len(failed)} sequences; see {audit_path}"
        )
    return residual_records, audits


def build_residual_windows(
    records: Sequence[CacheRecord],
    config: EdgeResidualTrainingConfig,
) -> list[ResidualWindow]:
    windows: list[ResidualWindow] = []
    for record in records:
        arrays, _ = load_grouped_cache(record.path)
        specs = build_window_specs(
            arrays,
            sample_id=record.sample_id,
            embryo_id=record.embryo_id,
            window_frames=config.window_frames,
            stride=config.window_stride,
        )
        windows.extend(ResidualWindow(record, spec) for spec in specs)
    return windows


def _known_edge_counts(
    arrays: Mapping[str, np.ndarray],
    selected_edge_mask: np.ndarray,
) -> dict[str, int]:
    known = np.asarray(arrays["edge_known_mask"], dtype=bool)
    truth = np.asarray(arrays["edge_label"], dtype=bool)
    selected = np.asarray(selected_edge_mask, dtype=bool)
    return {
        "tp": int(np.sum(known & truth & selected)),
        "fp": int(np.sum(known & ~truth & selected)),
        "fn": int(np.sum(known & truth & ~selected)),
    }


def _aggregate_edge_counts(rows: Sequence[Mapping[str, int]]) -> dict[str, float | int]:
    tp = sum(int(row["tp"]) for row in rows)
    fp = sum(int(row["fp"]) for row in rows)
    fn = sum(int(row["fn"]) for row in rows)
    denominator = tp + fp + fn
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "edge_jaccard": tp / denominator if denominator else float("nan"),
    }


@torch.inference_mode()
def evaluate_edge_residual_grid(
    model: EdgeResidualPolicy,
    records: Sequence[CacheRecord],
    device: torch.device,
    config: EdgeResidualTrainingConfig,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    model.eval()
    grid = [
        (budget, confidence, edge_threshold)
        for budget in config.edit_budget_fractions
        for confidence in config.edit_confidence_thresholds
        for edge_threshold in config.edge_probability_thresholds
    ]
    baseline_rows: list[dict[str, int]] = []
    grid_rows: list[list[dict[str, int]]] = [[] for _ in grid]
    edit_counts = [0 for _ in grid]
    for record in records:
        arrays, _ = load_grouped_cache(record.path)
        graph, baseline_tensor, _ = graph_and_targets(arrays, device=device)
        output = model(graph, baseline_tensor)
        output_cpu = EdgeResidualOutput(
            action_logits=output.action_logits.detach().cpu(),
            edge_logits=output.edge_logits.detach().cpu(),
        )
        baseline = np.asarray(arrays["v40_edge_selected_mask"], dtype=bool)
        baseline_rows.append(_known_edge_counts(arrays, baseline))
        for index, (budget, confidence, edge_threshold) in enumerate(grid):
            decoded = decode_edge_residual(
                arrays,
                output_cpu,
                edit_budget_fraction=budget,
                edit_confidence_threshold=confidence,
                edge_probability_threshold=edge_threshold,
            )
            grid_rows[index].append(
                _known_edge_counts(arrays, decoded.selected_edge_mask)
            )
            edit_counts[index] += len(decoded.edited_sources)

    baseline_metrics = _aggregate_edge_counts(baseline_rows)
    table = []
    for parameters, rows, edits in zip(grid, grid_rows, edit_counts):
        budget, confidence, edge_threshold = parameters
        table.append(
            {
                "edit_budget_fraction": budget,
                "edit_confidence_threshold": confidence,
                "edge_probability_threshold": edge_threshold,
                "edited_sources": edits,
                **_aggregate_edge_counts(rows),
            }
        )
    table.sort(
        key=lambda row: (
            float(row["edge_jaccard"]),
            -float(row["edit_budget_fraction"]),
            float(row["edit_confidence_threshold"]),
        ),
        reverse=True,
    )
    best = table[0] if table else {}
    return {
        "baseline": baseline_metrics,
        "best_bc": best,
        "known_edge_improvement": (
            float(best["edge_jaccard"]) - float(baseline_metrics["edge_jaccard"])
            if best else float("-inf")
        ),
    }, table


def _train_epoch(
    model: EdgeResidualPolicy,
    optimizer: torch.optim.Optimizer,
    windows: Sequence[ResidualWindow],
    device: torch.device,
    config: EdgeResidualTrainingConfig,
    rng: np.random.Generator,
) -> dict[str, float | int]:
    model.train()
    by_cache: dict[Path, list[ResidualWindow]] = {}
    for window in windows:
        by_cache.setdefault(window.cache.path, []).append(window)
    cache_paths = list(by_cache)
    ordered_windows: list[ResidualWindow] = []
    for cache_index in rng.permutation(len(cache_paths)).tolist():
        local = by_cache[cache_paths[cache_index]]
        ordered_windows.extend(
            local[index] for index in rng.permutation(len(local)).tolist()
        )
    optimizer.zero_grad(set_to_none=True)
    totals = {
        "loss": 0.0,
        "edge_loss": 0.0,
        "action_loss": 0.0,
        "known_edges": 0,
        "known_sources": 0,
    }
    cached_path: Path | None = None
    cached_arrays: dict[str, np.ndarray] | None = None
    for step, item in enumerate(ordered_windows, start=1):
        if cached_path != item.cache.path:
            cached_arrays, _ = load_grouped_cache(item.cache.path)
            cached_path = item.cache.path
        assert cached_arrays is not None
        arrays = slice_grouped_cache(cached_arrays, item.window)
        graph, baseline, targets = graph_and_targets(arrays, device=device)
        output = model(graph, baseline)
        loss, metrics = edge_residual_loss(output, targets, device=device)
        accumulation_start = (
            (step - 1) // config.gradient_accumulation
        ) * config.gradient_accumulation
        accumulation_size = min(
            config.gradient_accumulation,
            len(ordered_windows) - accumulation_start,
        )
        (loss / accumulation_size).backward()
        for key in ("loss", "edge_loss", "action_loss"):
            totals[key] += float(metrics[key])
        for key in ("known_edges", "known_sources"):
            totals[key] += int(metrics[key])
        if step % config.gradient_accumulation == 0 or step == len(ordered_windows):
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
    for key in ("loss", "edge_loss", "action_loss"):
        totals[key] /= max(len(ordered_windows), 1)
    totals["windows"] = len(ordered_windows)
    return totals


def train_edge_residual_fold(
    train_records: Sequence[CacheRecord],
    validation_records: Sequence[CacheRecord],
    output_dir: str | Path,
    *,
    fold: SequenceFold,
    config: EdgeResidualTrainingConfig = EdgeResidualTrainingConfig(),
    device: torch.device | None = None,
) -> dict[str, object]:
    """Fit one outer fold without using its held-out sequences for selection."""

    if not train_records or not validation_records:
        raise ValueError("A fold requires train and validation records")
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(config.seed)
    fit_records, selection_records = build_inner_sequence_split(
        train_records,
        config,
    )
    outer_validation_ids = {record.sample_id for record in validation_records}
    if outer_validation_ids & {
        record.sample_id for record in fit_records + selection_records
    }:
        raise ValueError("Outer validation sequences leaked into nested model selection")
    windows = build_residual_windows(fit_records, config)
    first_arrays, _ = load_grouped_cache(train_records[0].path)
    first_graph, _, _ = graph_and_targets(first_arrays, device="cpu")
    model_config = EdgeResidualConfig(
        node_input_dim=int(first_graph.node_features.shape[1]),
        edge_input_dim=int(first_graph.edge_features.shape[1]) + 1,
    )
    model = EdgeResidualPolicy(model_config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    rng = np.random.default_rng(config.seed)
    history = []
    best_score = -np.inf
    best_epoch = 0
    stale = 0
    selection_checkpoint = (
        destination / f"{fold.name}_edge_residual_selection.pt"
    )
    for epoch in range(1, config.epochs + 1):
        train_metrics = _train_epoch(
            model,
            optimizer,
            windows,
            device,
            config,
            rng,
        )
        validation, grid = evaluate_edge_residual_grid(
            model,
            selection_records,
            device,
            config,
        )
        score = float(validation["best_bc"]["edge_jaccard"])
        history.append(
            {
                "epoch": epoch,
                "train": train_metrics,
                "validation": validation,
            }
        )
        print(
            f"{fold.name} epoch {epoch:02d}: "
            f"loss={train_metrics['loss']:.5f} "
            f"V40={validation['baseline']['edge_jaccard']:.6f} "
            f"BC={score:.6f}",
            flush=True,
        )
        if score > best_score + 1e-7:
            best_score = score
            best_epoch = epoch
            stale = 0
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "model_config": model_config.to_dict(),
                    "training_config": asdict(config),
                    "fold": asdict(fold),
                    "epoch": epoch,
                    "inner_selection": validation,
                    "threshold_grid": grid,
                },
                selection_checkpoint,
            )
        else:
            stale += 1
        if stale >= config.patience:
            break
    if best_epoch < 1 or not selection_checkpoint.is_file():
        raise RuntimeError(f"Nested selection failed for {fold.name}")

    selection_payload = torch.load(
        selection_checkpoint,
        map_location="cpu",
        weights_only=False,
    )
    selected_validation = selection_payload["inner_selection"]
    selected_grid = selection_payload["threshold_grid"]

    # Refit from scratch on every outer-train sequence. The outer validation
    # embryo remains untouched until the official OOF scoring pass.
    set_seed(config.seed + 1)
    refit_model = EdgeResidualPolicy(model_config).to(device)
    refit_optimizer = torch.optim.AdamW(
        refit_model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    refit_windows = build_residual_windows(train_records, config)
    refit_rng = np.random.default_rng(config.seed + 1)
    refit_history = []
    for epoch in range(1, best_epoch + 1):
        refit_metrics = _train_epoch(
            refit_model,
            refit_optimizer,
            refit_windows,
            device,
            config,
            refit_rng,
        )
        refit_history.append({"epoch": epoch, **refit_metrics})
        print(
            f"{fold.name} refit {epoch:02d}/{best_epoch:02d}: "
            f"loss={refit_metrics['loss']:.5f}",
            flush=True,
        )

    checkpoint = destination / f"{fold.name}_edge_residual_best.pt"
    torch.save(
        {
            "state_dict": refit_model.state_dict(),
            "model_config": model_config.to_dict(),
            "training_config": asdict(config),
            "fold": asdict(fold),
            "epoch": best_epoch,
            "validation": selected_validation,
            "threshold_grid": selected_grid,
            "nested_selection": {
                "fit_samples": [
                    record.sample_id for record in fit_records
                ],
                "selection_samples": [
                    record.sample_id for record in selection_records
                ],
                "outer_validation_samples": [
                    record.sample_id for record in validation_records
                ],
                "outer_validation_used_for_model_selection": False,
            },
            "refit_samples": [
                record.sample_id for record in train_records
            ],
            "refit_history": refit_history,
        },
        checkpoint,
    )
    selection_checkpoint.unlink()
    result = {
        "fold": asdict(fold),
        "train_caches": len(train_records),
        "validation_caches": len(validation_records),
        "inner_fit_caches": len(fit_records),
        "inner_selection_caches": len(selection_records),
        "selection_training_windows": len(windows),
        "refit_training_windows": len(refit_windows),
        "best_epoch": best_epoch,
        "best_known_edge_jaccard": best_score,
        "selected_decode_config": {
            key: selected_validation["best_bc"][key]
            for key in (
                "edit_budget_fraction",
                "edit_confidence_threshold",
                "edge_probability_threshold",
            )
        },
        "checkpoint": str(checkpoint),
        "outer_validation_used_for_model_selection": False,
        "history": history,
        "refit_history": refit_history,
    }
    (destination / f"{fold.name}_edge_residual_summary.json").write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )
    return result


def consensus_edge_residual_decode_config(
    fold_results: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    """Freeze deployment thresholds from inner-only fold selections."""

    if not fold_results:
        raise ValueError("At least one fold result is required")
    rows = [
        dict(result["selected_decode_config"])
        for result in fold_results
    ]

    def choose(key: str, *, conservative: str) -> float:
        values = [float(row[key]) for row in rows]
        counts = {
            value: values.count(value)
            for value in sorted(set(values))
        }
        maximum = max(counts.values())
        tied = [value for value, count in counts.items() if count == maximum]
        return min(tied) if conservative == "min" else max(tied)

    return {
        "edit_budget_fraction": choose(
            "edit_budget_fraction",
            conservative="min",
        ),
        "edit_confidence_threshold": choose(
            "edit_confidence_threshold",
            conservative="max",
        ),
        "edge_probability_threshold": choose(
            "edge_probability_threshold",
            conservative="max",
        ),
        "selection_source": "nested_inner_consensus",
        "outer_validation_used": False,
    }


def train_edge_residual_final(
    records: Sequence[CacheRecord],
    output_dir: str | Path,
    *,
    epochs: int,
    decode_config: Mapping[str, object] | None = None,
    config: EdgeResidualTrainingConfig = EdgeResidualTrainingConfig(),
    device: torch.device | None = None,
) -> Path:
    """Fit the deployable Edge-only policy on all sequences after OOF passes."""

    if epochs < 1:
        raise ValueError("Final training epochs must be positive")
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(config.seed + 17)
    windows = build_residual_windows(records, config)
    first_arrays, _ = load_grouped_cache(records[0].path)
    first_graph, _, _ = graph_and_targets(first_arrays, device="cpu")
    model_config = EdgeResidualConfig(
        node_input_dim=int(first_graph.node_features.shape[1]),
        edge_input_dim=int(first_graph.edge_features.shape[1]) + 1,
    )
    model = EdgeResidualPolicy(model_config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    rng = np.random.default_rng(config.seed + 17)
    history = []
    for epoch in range(1, epochs + 1):
        metrics = _train_epoch(
            model,
            optimizer,
            windows,
            device,
            config,
            rng,
        )
        history.append({"epoch": epoch, **metrics})
        print(
            f"final edge residual epoch {epoch:02d}: "
            f"loss={metrics['loss']:.5f}",
            flush=True,
        )
    checkpoint = destination / "biohub_v40_edge_residual_all_sequences.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "model_config": model_config.to_dict(),
            "training_config": asdict(config),
            "epochs": epochs,
            "decode_config": dict(decode_config or {}),
            "records": len(records),
            "embryos": sorted({record.embryo_id for record in records}),
            "division_head_enabled": False,
            "gap_head_enabled": False,
            "history": history,
        },
        checkpoint,
    )
    return checkpoint


def _train_edge_residual_fold_worker(
    records: Sequence[CacheRecord],
    output_dir: str,
    fold: SequenceFold,
    config: EdgeResidualTrainingConfig,
    device_index: int,
) -> dict[str, object]:
    """Spawn-safe entry point for one embryo-held-out GPU fold."""

    torch.cuda.set_device(device_index)
    by_sample = {record.sample_id: record for record in records}
    return train_edge_residual_fold(
        [by_sample[sample] for sample in fold.train_samples],
        [by_sample[sample] for sample in fold.validation_samples],
        output_dir,
        fold=fold,
        config=config,
        device=torch.device(f"cuda:{device_index}"),
    )


def train_edge_residual_oof_records(
    residual_records: Sequence[CacheRecord],
    output_dir: str | Path,
    *,
    config: EdgeResidualTrainingConfig = EdgeResidualTrainingConfig(),
    device: torch.device | None = None,
    overlay_audits: Sequence[Mapping[str, object]] = (),
) -> dict[str, object]:
    """Train nested outer folds from already aligned residual caches."""

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    residual_records = list(residual_records)
    if not residual_records:
        raise ValueError("At least one residual cache is required")
    manifest = write_sequence_oof_manifest(
        residual_records,
        destination / "sequence_oof_manifest.json",
    )
    folds = build_leave_one_embryo_out_folds(residual_records)
    by_sample = {record.sample_id: record for record in residual_records}
    parallel_folds = device is None and torch.cuda.device_count() >= len(folds)
    if parallel_folds:
        context = mp.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=len(folds),
            mp_context=context,
        ) as executor:
            futures = [
                executor.submit(
                    _train_edge_residual_fold_worker,
                    residual_records,
                    str(destination),
                    fold,
                    config,
                    device_index,
                )
                for device_index, fold in enumerate(folds)
            ]
            fold_results = [future.result() for future in futures]
    else:
        fold_results = []
        for fold in folds:
            fold_results.append(
                train_edge_residual_fold(
                    [by_sample[sample] for sample in fold.train_samples],
                    [by_sample[sample] for sample in fold.validation_samples],
                    destination,
                    fold=fold,
                    config=config,
                    device=device,
                )
            )
    summary = {
        "schema": "biohub_v40_edge_residual_oof_v1",
        "records": len(residual_records),
        "embryos": sorted({record.embryo_id for record in residual_records}),
        "sequence_oof_sha256": manifest["sha256"],
        "overlay_audits": list(overlay_audits),
        "folds": fold_results,
        "parallel_folds": parallel_folds,
        "official_oof_gate_pass": False,
        "ppo_initialization_exported": False,
        "next_required_step": "official whole-sequence scoring of fold checkpoints",
    }
    (destination / "edge_residual_oof_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return summary


def prepare_and_train_edge_residual_oof(
    *,
    grouped_cache_root: str | Path,
    v40_csv_paths: Sequence[str | Path],
    output_dir: str | Path,
    ground_truth_root: str | Path | None = None,
    config: EdgeResidualTrainingConfig = EdgeResidualTrainingConfig(),
    device: torch.device | None = None,
) -> dict[str, object]:
    """Build legacy grouped-cache overlays and train nested outer folds."""

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    records = discover_cache_records(grouped_cache_root, split="train")
    graphs = load_v40_graph_csvs(v40_csv_paths)
    residual_records, overlay_audits = build_v40_residual_caches(
        records,
        graphs,
        destination / "residual_caches",
        config=config,
        ground_truth_root=ground_truth_root,
    )
    return train_edge_residual_oof_records(
        residual_records,
        destination,
        config=config,
        device=device,
        overlay_audits=overlay_audits,
    )


__all__ = [
    "EdgeResidualTrainingConfig",
    "build_inner_sequence_split",
    "build_v40_residual_caches",
    "consensus_edge_residual_decode_config",
    "evaluate_edge_residual_grid",
    "load_v40_graph_csvs",
    "prepare_and_train_edge_residual_oof",
    "train_edge_residual_final",
    "train_edge_residual_fold",
    "train_edge_residual_oof_records",
]
