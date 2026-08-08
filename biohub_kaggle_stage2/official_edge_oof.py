"""Official whole-sequence OOF gate for V40 Edge residual BC."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch

from biohub_kaggle_stage0.stage0_core import read_ground_truth

from .bc_data import CacheRecord
from .edge_residual_bc import (
    EdgeResidualConfig,
    EdgeResidualOutput,
    EdgeResidualPolicy,
    decode_edge_residual,
    graph_and_targets,
)
from .grouped_cache import load_grouped_cache
from .v40_residual import V40Graph


VOXEL_SCALE_UM_ZYX = (1.625, 0.40625, 0.40625)


@dataclass(frozen=True)
class OfficialDecodeConfig:
    edit_budget_fraction: float
    edit_confidence_threshold: float
    edge_probability_threshold: float


def compose_residual_v40_edges(
    arrays: Mapping[str, np.ndarray],
    graph: V40Graph,
    selected_edge_mask: np.ndarray,
    edited_sources: np.ndarray,
) -> np.ndarray:
    """Apply group-space edits to the original V40 node-ID edge set."""

    edge_index = np.asarray(arrays["edge_index"], dtype=np.int32).reshape(-1, 2)
    group_node_id = np.asarray(arrays["v40_node_id"], dtype=np.int64)
    edited_groups = set(int(value) for value in edited_sources.tolist())
    edited_node_ids = {
        int(group_node_id[group])
        for group in edited_groups
        if int(group_node_id[group]) >= 0
    }
    result = {
        (int(source), int(target))
        for source, target in np.asarray(graph.edges, dtype=np.int64).reshape(-1, 2)
        if int(source) not in edited_node_ids
    }
    selected = np.flatnonzero(np.asarray(selected_edge_mask, dtype=bool))
    for edge in selected.tolist():
        source_group, target_group = (
            int(value) for value in edge_index[edge]
        )
        if source_group not in edited_groups:
            continue
        source_id = int(group_node_id[source_group])
        target_id = int(group_node_id[target_group])
        if source_id < 0 or target_id < 0:
            raise ValueError("Residual edit references a node absent from V40")
        result.add((source_id, target_id))
    return np.asarray(sorted(result), dtype=np.int64).reshape(-1, 2)


def _tracksdata_graph(
    node_ids: np.ndarray,
    node_t: np.ndarray,
    node_zyx: np.ndarray,
    edges: np.ndarray,
):
    import polars as pl
    import tracksdata as td

    graph = td.graph.InMemoryGraph()
    for key in ("z", "y", "x"):
        graph.add_node_attr_key(key, pl.Float64, -999999.0)
    ids = np.asarray(node_ids, dtype=np.int64).reshape(-1)
    times = np.asarray(node_t, dtype=np.int32).reshape(-1)
    coordinates = np.asarray(node_zyx, dtype=np.float64).reshape(-1, 3)
    added_ids = graph.bulk_add_nodes(
        [
            {
                "t": int(time),
                "z": float(coordinate[0]),
                "y": float(coordinate[1]),
                "x": float(coordinate[2]),
            }
            for time, coordinate in zip(times.tolist(), coordinates.tolist())
        ]
    )
    remap = {
        int(original): int(added)
        for original, added in zip(ids.tolist(), added_ids)
    }
    edge_rows = [
        {
            "source_id": remap[int(source)],
            "target_id": remap[int(target)],
        }
        for source, target in np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    ]
    if edge_rows:
        graph.bulk_add_edges(edge_rows)
    return graph


def _official_row(
    predicted_graph: V40Graph,
    predicted_edges: np.ndarray,
    gt_path: Path,
) -> dict[str, float | int]:
    import tracksdata as td
    from biohub_tracking import metrics

    gt = read_ground_truth(gt_path)
    pred_td = _tracksdata_graph(
        predicted_graph.node_ids,
        predicted_graph.node_t,
        predicted_graph.node_zyx,
        predicted_edges,
    )
    gt_td = _tracksdata_graph(
        gt.node_ids,
        gt.times,
        gt.coordinates_zyx,
        gt.edges,
    )
    metrics._evaluate(
        pred_td,
        gt_td,
        "jaccard",
        scale=VOXEL_SCALE_UM_ZYX,
        max_distance=7.0,
    )
    if pred_td.num_edges() == 0:
        edge_tp = 0
        edge_fp = 0
        edge_fn = gt_td.num_edges()
    else:
        edge_attrs = metrics._evaluate_matched_graph(pred_td, gt_td)
        edge_tp = int(
            edge_attrs[td.DEFAULT_ATTR_KEYS.MATCHED_EDGE_MASK].sum()
        )
        edge_valid_pred = int(edge_attrs["pred_valid"].sum())
        edge_fp = edge_valid_pred - edge_tp
        edge_fn = gt_td.num_edges() - edge_tp
    result = metrics.EvaluationResult(
        edge_tp=edge_tp,
        edge_fp=edge_fp,
        edge_fn=edge_fn,
        division_tp=0,
        division_fp=0,
        division_fn=0,
        num_pred_nodes=pred_td.num_nodes(),
    )
    recall = metrics.node_recall(pred_td, gt_td)
    return metrics.per_sample_metrics(
        result,
        float(gt.estimated_number_of_nodes),
        recall,
    )


def load_edge_residual_checkpoint(
    path: str | Path,
    *,
    device: torch.device | str,
) -> tuple[EdgeResidualPolicy, dict[str, object]]:
    payload = torch.load(path, map_location=device, weights_only=False)
    model = EdgeResidualPolicy(
        EdgeResidualConfig(**payload["model_config"])
    ).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload


@torch.inference_mode()
def evaluate_fold_official(
    validation_records: Sequence[CacheRecord],
    graphs: Mapping[str, V40Graph],
    *,
    competition_root: str | Path,
    checkpoint_path: str | Path,
    device: torch.device | None = None,
) -> dict[str, object]:
    """Compare exact V40 and the fold BC checkpoint with official metrics."""

    from biohub_tracking.metrics import summarise

    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, payload = load_edge_residual_checkpoint(
        checkpoint_path,
        device=device,
    )
    best = payload["validation"]["best_bc"]
    decode_config = OfficialDecodeConfig(
        edit_budget_fraction=float(best["edit_budget_fraction"]),
        edit_confidence_threshold=float(best["edit_confidence_threshold"]),
        edge_probability_threshold=float(best["edge_probability_threshold"]),
    )
    baseline_rows = []
    residual_rows = []
    samples = []
    train_dir = Path(competition_root) / "train"
    for position, record in enumerate(validation_records, start=1):
        arrays, _ = load_grouped_cache(record.path)
        graph_tensor, baseline_tensor, _ = graph_and_targets(
            arrays,
            device=device,
        )
        output = model(graph_tensor, baseline_tensor)
        decoded = decode_edge_residual(
            arrays,
            EdgeResidualOutput(
                output.action_logits.detach().cpu(),
                output.edge_logits.detach().cpu(),
            ),
            edit_budget_fraction=decode_config.edit_budget_fraction,
            edit_confidence_threshold=decode_config.edit_confidence_threshold,
            edge_probability_threshold=decode_config.edge_probability_threshold,
        )
        v40_graph = graphs[record.sample_id]
        residual_edges = compose_residual_v40_edges(
            arrays,
            v40_graph,
            decoded.selected_edge_mask,
            decoded.edited_sources,
        )
        gt_path = train_dir / f"{record.sample_id}.geff"
        baseline_row = _official_row(v40_graph, v40_graph.edges, gt_path)
        residual_row = _official_row(v40_graph, residual_edges, gt_path)
        baseline_rows.append(baseline_row)
        residual_rows.append(residual_row)
        samples.append(
            {
                "sample_id": record.sample_id,
                "edited_sources": int(len(decoded.edited_sources)),
                "baseline": baseline_row,
                "residual": residual_row,
            }
        )
        print(
            f"[official {position}/{len(validation_records)}] "
            f"{record.sample_id}: edits={len(decoded.edited_sources)}",
            flush=True,
        )
    baseline = summarise(baseline_rows)
    residual = summarise(residual_rows)
    return {
        "decode_config": decode_config.__dict__,
        "baseline": baseline,
        "residual": residual,
        "raw_edge_improvement": (
            float(residual["edge_jaccard"])
            - float(baseline["edge_jaccard"])
        ),
        "adjusted_edge_improvement": (
            float(residual["adj_edge_jaccard"])
            - float(baseline["adj_edge_jaccard"])
        ),
        "samples": samples,
    }


def official_oof_gate(
    fold_results: Sequence[Mapping[str, object]],
    *,
    minimum_raw_improvement: float = 1e-4,
) -> dict[str, object]:
    """Require every held-out embryo to improve, with no adjusted regression."""

    decisions = []
    for result in fold_results:
        raw = float(result["raw_edge_improvement"])
        adjusted = float(result["adjusted_edge_improvement"])
        decisions.append(
            {
                "raw_edge_improvement": raw,
                "adjusted_edge_improvement": adjusted,
                "pass": raw >= minimum_raw_improvement and adjusted >= 0.0,
            }
        )
    passed = bool(decisions) and all(bool(row["pass"]) for row in decisions)
    return {
        "pass": passed,
        "minimum_raw_improvement": minimum_raw_improvement,
        "folds": decisions,
        "ppo_initialization_allowed": passed,
    }


def export_ppo_initialization(
    final_bc_checkpoint: str | Path,
    gate: Mapping[str, object],
    output_path: str | Path,
) -> Path:
    """Export BC actor weights only after the official OOF gate passes."""

    if not bool(gate.get("pass", False)):
        raise RuntimeError("Official OOF gate failed; PPO initialization is blocked")
    payload = torch.load(
        final_bc_checkpoint,
        map_location="cpu",
        weights_only=False,
    )
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "schema": "biohub_masked_graph_ppo_init_v1",
            "state_dict": payload["state_dict"],
            "model_config": payload["model_config"],
            "source_checkpoint": str(final_bc_checkpoint),
            "official_oof_gate": dict(gate),
            "action_space": ["KEEP", "SWAP", "DROP"],
            "division_head_enabled": False,
            "gap_head_enabled": False,
        },
        output,
    )
    return output


def write_official_oof_report(
    fold_results: Sequence[Mapping[str, object]],
    output_path: str | Path,
) -> dict[str, object]:
    gate = official_oof_gate(fold_results)
    payload = {"folds": list(fold_results), "gate": gate}
    Path(output_path).write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )
    return payload


__all__ = [
    "OfficialDecodeConfig",
    "compose_residual_v40_edges",
    "evaluate_fold_official",
    "export_ppo_initialization",
    "official_oof_gate",
    "write_official_oof_report",
]
