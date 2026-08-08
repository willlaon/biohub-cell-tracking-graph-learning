"""Build exact-node residual caches directly from frozen V40 output graphs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

import numpy as np

from biohub_kaggle_stage0.stage0_core import (
    embryo_id_from_sample,
    read_ground_truth,
)

from .bc_data import CacheRecord
from .grouped_cache import (
    GroupedCacheConfig,
    attach_grouped_ground_truth_labels,
    build_unlabeled_grouped_cache,
    save_grouped_cache,
)
from .graph_edit_oracle import (
    build_gap_oracle_arrays,
    build_oracle_source_supervision_mask,
    derive_graph_edit_oracle,
    summarize_graph_edit_actions,
)
from .v40_residual import V40Graph


def position_embedding_32(
    times: np.ndarray,
    coordinates_zyx: np.ndarray,
) -> np.ndarray:
    """Use four-frequency sin/cos features for t/z/y/x, as in the pair model."""

    t = np.asarray(times, dtype=np.float32).reshape(-1)
    zyx = np.asarray(coordinates_zyx, dtype=np.float32).reshape(-1, 3)
    if len(t) != len(zyx):
        raise ValueError("times and coordinates must have equal length")
    time_scale = max(float(t.max() - t.min()), 1.0) if len(t) else 1.0
    scalars = np.column_stack(
        (
            (t - (float(t.min()) if len(t) else 0.0)) / time_scale,
            zyx[:, 0] / 64.0,
            zyx[:, 1] / 256.0,
            zyx[:, 2] / 256.0,
        )
    )
    frequencies = np.asarray((1.0, 2.0, 4.0, 8.0), dtype=np.float32)
    features = []
    for scalar in scalars.T:
        angles = np.pi * scalar[:, None] * frequencies[None, :]
        features.extend((np.sin(angles), np.cos(angles)))
    return np.concatenate(features, axis=1).astype(np.float32, copy=False)


def _direct_v40_overlay(
    arrays: Mapping[str, np.ndarray],
    graph: V40Graph,
) -> tuple[dict[str, np.ndarray], dict[str, int | float | bool]]:
    edge_index = np.asarray(arrays["edge_index"], dtype=np.int32).reshape(-1, 2)
    node_ids = np.asarray(graph.node_ids, dtype=np.int64).reshape(-1)
    node_t = np.asarray(graph.node_t, dtype=np.int32).reshape(-1)
    node_position = {
        int(node_id): index for index, node_id in enumerate(node_ids.tolist())
    }
    candidate_lookup = {
        (int(source), int(target)): index
        for index, (source, target) in enumerate(edge_index.tolist())
    }
    selected = np.zeros(len(edge_index), dtype=bool)
    unsafe_source = np.zeros(len(node_ids), dtype=bool)
    hidden_target = np.zeros(len(node_ids), dtype=bool)
    hidden_edges = []
    for source_id, target_id in np.asarray(graph.edges, dtype=np.int64).reshape(-1, 2):
        source = node_position[int(source_id)]
        target = node_position[int(target_id)]
        candidate = candidate_lookup.get((source, target))
        if candidate is None:
            unsafe_source[source] = True
            hidden_target[target] = True
            hidden_edges.append((int(source_id), int(target_id)))
        else:
            selected[candidate] = True

    source_ids = {
        int(source)
        for source, _ in np.asarray(graph.edges, dtype=np.int64).reshape(-1, 2)
    }
    source_groups = {node_position[source] for source in source_ids}
    safe_sources = {
        source for source in source_groups if not unsafe_source[source]
    }
    edge_count = len(np.asarray(graph.edges).reshape(-1, 2))
    represented = int(selected.sum())
    audit: dict[str, int | float | bool] = {
        "v40_nodes": int(len(node_ids)),
        "matched_v40_nodes": int(len(node_ids)),
        "unmatched_v40_nodes": 0,
        "node_match_fraction": 1.0,
        "candidate_groups": int(len(node_ids)),
        "v40_edges": int(edge_count),
        "represented_v40_edges": represented,
        "edge_representation_fraction": represented / max(edge_count, 1),
        "hidden_v40_edges": int(len(hidden_edges)),
        "hidden_occupied_targets": int(hidden_target.sum()),
        "v40_source_nodes": int(len(source_ids)),
        "safe_editable_v40_sources": int(len(safe_sources)),
        "safe_editable_source_fraction": (
            len(safe_sources) / max(len(source_ids), 1)
        ),
        "exact_node_universe": True,
    }
    overlay = {
        "v40_node_present_mask": np.ones(len(node_ids), dtype=bool),
        "v40_node_id": node_ids.copy(),
        "v40_match_distance_um": np.zeros(len(node_ids), dtype=np.float32),
        "v40_edge_selected_mask": selected,
        "v40_source_editable_mask": ~unsafe_source,
        "v40_hidden_occupied_target_mask": hidden_target,
        "v40_hidden_node_id_edges": np.asarray(
            hidden_edges,
            dtype=np.int64,
        ).reshape(-1, 2),
    }
    return overlay, audit


def _official_baseline_edge_counts(
    graph: V40Graph,
    group_gt_id: np.ndarray,
    gt_edges: np.ndarray,
) -> dict[str, np.ndarray]:
    """Count V40 edges after the same one-to-one node matching used for labels."""

    node_ids = np.asarray(graph.node_ids, dtype=np.int64).reshape(-1)
    matched_gt = np.asarray(group_gt_id, dtype=np.int64).reshape(-1)
    if len(node_ids) != len(matched_gt):
        raise ValueError("V40 nodes and matched GT IDs must have equal length")
    matched_by_node_id = {
        int(node_id): int(gt_id)
        for node_id, gt_id in zip(node_ids.tolist(), matched_gt.tolist())
    }
    gt_edge_set = {
        (int(source), int(target))
        for source, target in np.asarray(gt_edges, dtype=np.int64).reshape(-1, 2)
    }
    true_positive = 0
    false_positive = 0
    for source_id, target_id in np.asarray(graph.edges, dtype=np.int64).reshape(-1, 2):
        source_gt = matched_by_node_id[int(source_id)]
        target_gt = matched_by_node_id[int(target_id)]
        if source_gt < 0 or target_gt < 0:
            continue
        if (source_gt, target_gt) in gt_edge_set:
            true_positive += 1
        else:
            false_positive += 1
    false_negative = len(gt_edge_set) - true_positive
    if false_negative < 0:
        raise AssertionError("V40 baseline has more true-positive edges than GT edges")
    return {
        "official_v40_baseline_edge_tp": np.asarray(
            true_positive,
            dtype=np.int64,
        ),
        "official_v40_baseline_edge_fp": np.asarray(
            false_positive,
            dtype=np.int64,
        ),
        "official_v40_baseline_edge_fn": np.asarray(
            false_negative,
            dtype=np.int64,
        ),
    }


def build_v40_native_labeled_cache(
    graph: V40Graph,
    *,
    gt_path: str | Path,
    config: GroupedCacheConfig | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    """Create one exact-V40 node graph and attach sparse GT supervision."""

    config = config or GroupedCacheConfig(
        sparse_offsets=(0.0,),
        dense_offsets=(0.0,),
        sparse_budget=0.0,
        dense_budget=0.0,
        candidate_topk=4,
    )
    ids = np.asarray(graph.node_ids, dtype=np.int64).reshape(-1)
    times = np.asarray(graph.node_t, dtype=np.int32).reshape(-1)
    coordinates = np.asarray(graph.node_zyx, dtype=np.float32).reshape(-1, 3)
    position = {int(node_id): index for index, node_id in enumerate(ids.tolist())}
    adjacent_edges = []
    for source_id, target_id in np.asarray(graph.edges, dtype=np.int64).reshape(-1, 2):
        source = position[int(source_id)]
        target = position[int(target_id)]
        if int(times[target]) == int(times[source]) + 1:
            adjacent_edges.append((source, target))
    base = {
        "node_t": times,
        "node_zyx": coordinates,
        "node_score": np.full(len(ids), 0.5, dtype=np.float32),
        "node_feature": position_embedding_32(times, coordinates),
        "edge_index": np.asarray(adjacent_edges, dtype=np.int32).reshape(-1, 2),
        "edge_model_prob": np.full(
            len(adjacent_edges),
            0.99,
            dtype=np.float32,
        ),
    }
    unlabeled = build_unlabeled_grouped_cache(base, config)
    gt = read_ground_truth(gt_path)
    labeled, label_audit = attach_grouped_ground_truth_labels(
        unlabeled,
        gt_node_ids=gt.node_ids,
        gt_times=gt.times,
        gt_zyx_voxel=gt.coordinates_zyx,
        gt_edges=gt.edges,
        config=config,
    )
    overlay, overlay_audit = _direct_v40_overlay(labeled, graph)
    arrays = {
        **labeled,
        **overlay,
        **_official_baseline_edge_counts(
            graph,
            labeled["group_gt_id"],
            gt.edges,
        ),
        **build_gap_oracle_arrays(
            labeled,
            gt_node_ids=gt.node_ids,
            gt_times=gt.times,
            gt_edges=gt.edges,
        ),
    }
    supervision = build_oracle_source_supervision_mask(
        arrays,
        arrays["v40_source_editable_mask"],
    )
    arrays["oracle_source_supervision_mask"] = supervision
    actions = derive_graph_edit_oracle(
        arrays,
        arrays["v40_edge_selected_mask"],
        source_editable_mask=supervision,
    )
    oracle_audit = summarize_graph_edit_actions(actions)
    return arrays, {
        "schema": "biohub_v40_native_residual_v1",
        "label_audit": label_audit,
        "overlay_audit": overlay_audit,
        "oracle_audit": oracle_audit,
        "supervised_sources": int(supervision.sum()),
        "gt_used_for_observation_features": False,
    }


def build_v40_native_cache_set(
    graphs: Mapping[str, V40Graph],
    *,
    ground_truth_root: str | Path,
    output_dir: str | Path,
    minimum_edge_fraction: float = 0.95,
    minimum_safe_source_fraction: float = 0.99,
) -> tuple[list[CacheRecord], list[dict[str, object]]]:
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    gt_root = Path(ground_truth_root)
    records = []
    audits = []
    failed = []
    audit_path = destination.parent / "v40_native_cache_audit.json"
    for position, (sample_id, graph) in enumerate(sorted(graphs.items()), start=1):
        arrays, audit = build_v40_native_labeled_cache(
            graph,
            gt_path=gt_root / f"{sample_id}.geff",
        )
        output_path = destination / f"{sample_id}.npz"
        embryo_id = embryo_id_from_sample(sample_id)
        save_grouped_cache(
            output_path,
            arrays,
            {
                "sample_id": sample_id,
                "embryo_id": embryo_id,
                "split": "train",
                **audit,
            },
        )
        records.append(
            CacheRecord(output_path, sample_id, embryo_id, "train")
        )
        audits.append({"sample_id": sample_id, **audit})
        overlay = audit["overlay_audit"]
        if (
            float(overlay["edge_representation_fraction"])
            < minimum_edge_fraction
            or float(overlay["safe_editable_source_fraction"])
            < minimum_safe_source_fraction
        ):
            failed.append(sample_id)
        audit_path.write_text(
            json.dumps(
                {
                    "schema": "biohub_v40_native_cache_audit_v1",
                    "minimum_edge_fraction": minimum_edge_fraction,
                    "minimum_safe_source_fraction": minimum_safe_source_fraction,
                    "failed_samples": failed,
                    "samples": audits,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(
            f"[native {position}/{len(graphs)}] {sample_id}: "
            f"nodes={len(graph.node_ids)} "
            f"candidates={len(arrays['edge_index'])}",
            flush=True,
        )
    if failed:
        raise ValueError(
            "V40-native candidate coverage gate failed for "
            f"{len(failed)} sequences; see {audit_path}"
        )
    return records, audits


__all__ = [
    "_official_baseline_edge_counts",
    "build_v40_native_cache_set",
    "build_v40_native_labeled_cache",
    "position_embedding_32",
]
