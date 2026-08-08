"""Official whole-sequence gate for Edge-only Masked Graph-PPO."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch

from .bc_data import CacheRecord
from .edge_residual_bc import (
    EdgeResidualOutput,
    decode_edge_residual,
    graph_and_targets,
)
from .grouped_cache import load_grouped_cache
from .masked_graph_ppo import (
    MaskedGraphPPOConfig,
    decode_masked_graph_ppo,
    load_masked_graph_ppo_checkpoint,
    uncertain_source_queue,
)
from .official_edge_oof import (
    _official_row,
    compose_residual_v40_edges,
    load_edge_residual_checkpoint,
)
from .v40_residual import V40Graph


@torch.inference_mode()
def evaluate_fold_ppo_official(
    validation_records: Sequence[CacheRecord],
    graphs: Mapping[str, V40Graph],
    *,
    competition_root: str | Path,
    bc_checkpoint_path: str | Path,
    ppo_checkpoint_path: str | Path,
    ppo_config: MaskedGraphPPOConfig = MaskedGraphPPOConfig(),
    device: torch.device | None = None,
) -> dict[str, object]:
    """Compare strict held-out PPO against its own outer-fold BC initializer."""

    from biohub_tracking.metrics import summarise

    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bc_model, bc_payload = load_edge_residual_checkpoint(
        bc_checkpoint_path,
        device=device,
    )
    ppo_policy, ppo_payload = load_masked_graph_ppo_checkpoint(
        ppo_checkpoint_path,
        device=device,
    )
    bc_decode = bc_payload["validation"]["best_bc"]
    train_dir = Path(competition_root) / "train"
    bc_rows = []
    ppo_rows = []
    samples = []
    for position, record in enumerate(validation_records, start=1):
        arrays, _ = load_grouped_cache(record.path)
        graph_tensor, baseline_tensor, _ = graph_and_targets(
            arrays,
            device=device,
        )
        bc_output = bc_model(graph_tensor, baseline_tensor)
        bc_decoded = decode_edge_residual(
            arrays,
            EdgeResidualOutput(
                bc_output.action_logits.detach().cpu(),
                bc_output.edge_logits.detach().cpu(),
            ),
            edit_budget_fraction=float(bc_decode["edit_budget_fraction"]),
            edit_confidence_threshold=float(
                bc_decode["edit_confidence_threshold"]
            ),
            edge_probability_threshold=float(
                bc_decode["edge_probability_threshold"]
            ),
        )
        ppo_decoded = decode_masked_graph_ppo(
            ppo_policy,
            graph_tensor,
            baseline_tensor,
            arrays,
            config=ppo_config,
        )
        v40_graph = graphs[record.sample_id]
        bc_edges = compose_residual_v40_edges(
            arrays,
            v40_graph,
            bc_decoded.selected_edge_mask,
            bc_decoded.edited_sources,
        )
        ppo_edges = compose_residual_v40_edges(
            arrays,
            v40_graph,
            ppo_decoded.selected_edge_mask,
            ppo_decoded.edited_sources,
        )
        gt_path = train_dir / f"{record.sample_id}.geff"
        bc_row = _official_row(v40_graph, bc_edges, gt_path)
        ppo_row = _official_row(v40_graph, ppo_edges, gt_path)
        bc_rows.append(bc_row)
        ppo_rows.append(ppo_row)
        samples.append(
            {
                "sample_id": record.sample_id,
                "bc_edited_sources": int(len(bc_decoded.edited_sources)),
                "ppo_edited_sources": int(len(ppo_decoded.edited_sources)),
                "bc": bc_row,
                "ppo": ppo_row,
            }
        )
        print(
            f"[official PPO {position}/{len(validation_records)}] "
            f"{record.sample_id}: edits={len(ppo_decoded.edited_sources)}",
            flush=True,
        )
    bc = summarise(bc_rows)
    ppo = summarise(ppo_rows)
    return {
        "bc": bc,
        "ppo": ppo,
        "raw_edge_improvement": (
            float(ppo["edge_jaccard"]) - float(bc["edge_jaccard"])
        ),
        "adjusted_edge_improvement": (
            float(ppo["adj_edge_jaccard"]) - float(bc["adj_edge_jaccard"])
        ),
        "ppo_config": ppo_config.__dict__,
        "ppo_training_records": len(ppo_payload["records"]),
        "samples": samples,
    }


def official_ppo_oof_gate(
    fold_results: Sequence[Mapping[str, object]],
    *,
    minimum_raw_improvement: float = 1e-4,
) -> dict[str, object]:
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
        "final_ppo_training_allowed": passed,
        "division_stage_allowed": passed,
    }


@torch.inference_mode()
def evaluate_fold_v40_direct_ppo_official(
    validation_records: Sequence[CacheRecord],
    graphs: Mapping[str, V40Graph],
    *,
    competition_root: str | Path,
    ppo_checkpoint_path: str | Path,
    ppo_config: MaskedGraphPPOConfig = MaskedGraphPPOConfig(),
    device: torch.device | None = None,
) -> dict[str, object]:
    """Compare a held-out neutral-V40 PPO fold with exact frozen V40."""

    from biohub_tracking.metrics import summarise

    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy, payload = load_masked_graph_ppo_checkpoint(
        ppo_checkpoint_path,
        device=device,
    )
    if payload.get("schema") != "biohub_v40_direct_masked_graph_ppo_edge_v1":
        raise ValueError("Expected a direct-V40 PPO checkpoint")
    initialization = payload.get("initialization", {})
    if not isinstance(initialization, Mapping) or initialization.get("mode") != "neutral_v40":
        raise RuntimeError("Direct PPO checkpoint did not start from neutral V40")
    if payload.get("source_bc_checkpoint") is not None:
        raise RuntimeError("Direct V40 PPO unexpectedly references a BC checkpoint")
    if bool(payload.get("outer_validation_used_for_model_selection", True)):
        raise RuntimeError("Outer validation leaked into direct V40 PPO")
    validation_embryos = {record.embryo_id for record in validation_records}
    training_embryos = set(str(value) for value in payload.get("embryos", []))
    overlap = validation_embryos & training_embryos
    if overlap:
        raise RuntimeError(f"Direct PPO outer-fold leakage: {sorted(overlap)}")

    train_dir = Path(competition_root) / "train"
    v40_rows = []
    ppo_rows = []
    samples = []
    action_totals = {
        "decision_sources": 0,
        "edited_sources": 0,
        "swap_sources": 0,
        "drop_sources": 0,
        "no_op_sources": 0,
        "changed_candidate_edges": 0,
    }
    for position, record in enumerate(validation_records, start=1):
        arrays, _ = load_grouped_cache(record.path)
        graph_tensor, baseline_tensor, _ = graph_and_targets(arrays, device=device)
        decoded = decode_masked_graph_ppo(
            policy,
            graph_tensor,
            baseline_tensor,
            arrays,
            config=ppo_config,
        )
        output, _ = policy(graph_tensor, baseline_tensor)
        source_queue = uncertain_source_queue(
            arrays,
            output,
            budget_fraction=ppo_config.uncertainty_budget_fraction,
            minimum_normalized_entropy=ppo_config.minimum_normalized_entropy,
            priority_mode=ppo_config.queue_priority_mode,
            allow_drop=ppo_config.allow_drop,
        )
        v40_graph = graphs[record.sample_id]
        ppo_edges = compose_residual_v40_edges(
            arrays,
            v40_graph,
            decoded.selected_edge_mask,
            decoded.edited_sources,
        )
        gt_path = train_dir / f"{record.sample_id}.geff"
        v40_row = _official_row(v40_graph, v40_graph.edges, gt_path)
        ppo_row = _official_row(v40_graph, ppo_edges, gt_path)
        v40_rows.append(v40_row)
        ppo_rows.append(ppo_row)

        edge_index = np.asarray(arrays["edge_index"], dtype=np.int32).reshape(-1, 2)
        baseline = np.asarray(arrays["v40_edge_selected_mask"], dtype=bool)
        selected = np.asarray(decoded.selected_edge_mask, dtype=bool)
        swaps = 0
        drops = 0
        for source in decoded.edited_sources.tolist():
            local = edge_index[:, 0] == int(source)
            before_count = int(np.sum(baseline & local))
            after_count = int(np.sum(selected & local))
            if before_count and not after_count:
                drops += 1
            elif before_count and after_count:
                swaps += 1
            else:
                raise AssertionError("Direct Edge PPO produced an implicit GAP")
        changed_edges = int(np.sum(baseline != selected))
        no_ops = int(len(source_queue) - len(decoded.edited_sources))
        if no_ops < 0:
            raise AssertionError("Edited sources exceed the PPO decision queue")
        action_totals["decision_sources"] += int(len(source_queue))
        action_totals["edited_sources"] += int(len(decoded.edited_sources))
        action_totals["swap_sources"] += swaps
        action_totals["drop_sources"] += drops
        action_totals["no_op_sources"] += no_ops
        action_totals["changed_candidate_edges"] += changed_edges
        samples.append(
            {
                "sample_id": record.sample_id,
                "decision_sources": int(len(source_queue)),
                "edited_sources": int(len(decoded.edited_sources)),
                "swap_sources": swaps,
                "drop_sources": drops,
                "no_op_sources": no_ops,
                "changed_candidate_edges": changed_edges,
                "v40": v40_row,
                "ppo": ppo_row,
            }
        )
        print(
            f"[official direct PPO {position}/{len(validation_records)}] "
            f"{record.sample_id}: edits={len(decoded.edited_sources)}",
            flush=True,
        )

    v40 = summarise(v40_rows)
    ppo = summarise(ppo_rows)
    return {
        "baseline": "v40",
        "v40": v40,
        "ppo": ppo,
        "raw_edge_improvement": (
            float(ppo["edge_jaccard"]) - float(v40["edge_jaccard"])
        ),
        "adjusted_edge_improvement": (
            float(ppo["adj_edge_jaccard"])
            - float(v40["adj_edge_jaccard"])
        ),
        "actions": action_totals,
        "ppo_config": ppo_config.__dict__,
        "ppo_training_records": len(payload["records"]),
        "ppo_training_embryos": sorted(training_embryos),
        "outer_validation_used_for_model_selection": False,
        "samples": samples,
    }


def official_v40_direct_ppo_oof_gate(
    fold_results: Sequence[Mapping[str, object]],
    *,
    minimum_raw_improvement: float = 1e-4,
) -> dict[str, object]:
    """Require real legal edits and non-degrading adjusted Edge on both embryos."""

    decisions = []
    for result in fold_results:
        raw = float(result["raw_edge_improvement"])
        adjusted = float(result["adjusted_edge_improvement"])
        actions = result.get("actions", {})
        edited = int(actions.get("edited_sources", 0)) if isinstance(actions, Mapping) else 0
        decisions.append(
            {
                "raw_edge_improvement": raw,
                "adjusted_edge_improvement": adjusted,
                "edited_sources": edited,
                "pass": (
                    raw >= minimum_raw_improvement
                    and adjusted >= 0.0
                    and edited > 0
                ),
            }
        )
    passed = bool(decisions) and all(bool(row["pass"]) for row in decisions)
    return {
        "pass": passed,
        "minimum_raw_improvement": minimum_raw_improvement,
        "requires_nonzero_legal_edits": True,
        "folds": decisions,
        "final_ppo_training_allowed": passed,
        "division_stage_allowed": passed,
        "submission_allowed": False,
    }


def write_official_v40_direct_ppo_oof_report(
    fold_results: Sequence[Mapping[str, object]],
    output_path: str | Path,
) -> dict[str, object]:
    payload = {
        "schema": "biohub_v40_direct_masked_graph_ppo_oof_v1",
        "baseline": "v40",
        "folds": list(fold_results),
        "gate": official_v40_direct_ppo_oof_gate(fold_results),
    }
    Path(output_path).write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )
    return payload


def write_official_ppo_oof_report(
    fold_results: Sequence[Mapping[str, object]],
    output_path: str | Path,
) -> dict[str, object]:
    payload = {
        "schema": "biohub_masked_graph_ppo_oof_v1",
        "folds": list(fold_results),
        "gate": official_ppo_oof_gate(fold_results),
    }
    Path(output_path).write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )
    return payload


__all__ = [
    "evaluate_fold_ppo_official",
    "evaluate_fold_v40_direct_ppo_official",
    "official_ppo_oof_gate",
    "official_v40_direct_ppo_oof_gate",
    "write_official_v40_direct_ppo_oof_report",
    "write_official_ppo_oof_report",
]
