"""Kaggle workers for full-cache generation, BC inference, and CSV merging."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass, replace
import json
import os
from pathlib import Path
import time
from typing import Iterable, Mapping

import numpy as np
import torch

from biohub_kaggle_stage0.stage0_core import (
    discover_competition_root,
    discover_samples,
    read_ground_truth,
)
from biohub_kaggle_stage1.stage1_inference import (
    InferenceConfig,
    find_support_root,
    infer_graph_arrays,
    load_support_model,
)
from biohub_kaggle_stage2.bc_decode import (
    DecodeConfig,
    DecodedGraph,
    decode_policy,
    decode_primary_baseline,
)
from biohub_kaggle_stage2.bc_model import graph_tensors_from_arrays
from biohub_kaggle_stage2.bc_train import load_policy_checkpoint
from biohub_kaggle_stage2.grouped_cache import (
    GroupedCacheConfig,
    attach_grouped_ground_truth_labels,
    build_unlabeled_grouped_cache,
    load_grouped_cache,
    save_grouped_cache,
)


CSV_COLUMNS = [
    "id",
    "dataset",
    "row_type",
    "node_id",
    "t",
    "z",
    "y",
    "x",
    "source_id",
    "target_id",
]


@dataclass(frozen=True)
class SubmissionVariant:
    name: str
    use_bc: bool
    edge_threshold_delta: float = 0.0
    division_threshold_delta: float = 0.0
    minimum_component_nodes: int = 1
    keep_division_components: bool = True


SUBMISSION_VARIANTS = {
    "primary": SubmissionVariant(
        name="primary",
        use_bc=False,
        minimum_component_nodes=1,
    ),
    "bc_cv": SubmissionVariant(
        name="bc_cv",
        use_bc=True,
        minimum_component_nodes=1,
    ),
    "bc_conservative": SubmissionVariant(
        name="bc_conservative",
        use_bc=True,
        edge_threshold_delta=0.05,
        division_threshold_delta=0.15,
        minimum_component_nodes=4,
    ),
    "bc_division": SubmissionVariant(
        name="bc_division",
        use_bc=True,
        edge_threshold_delta=-0.04,
        division_threshold_delta=-0.15,
        minimum_component_nodes=4,
    ),
}


def _inference_config() -> InferenceConfig:
    return InferenceConfig(
        detection_threshold=0.995,
        detection_tta=True,
        pool_kernel_um=3.0,
        candidate_radius_um=15.0,
        candidate_topk=4,
        match_radius_um=7.0,
        start_frame=0,
        max_frames=None,
        verify_weight_sha256=True,
    )


def _grouped_config() -> GroupedCacheConfig:
    return GroupedCacheConfig()


def _atomic_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def generate_full_training_cache_shard(
    *,
    competition_root: str | Path | None,
    support_root: str | Path | None,
    output_dir: str | Path,
    shard_index: int,
    shard_count: int,
) -> dict[str, object]:
    """Run frozen primary inference and attach sparse GT for one GPU shard."""

    if not 0 <= shard_index < shard_count:
        raise ValueError("Invalid shard index")
    root = discover_competition_root(competition_root)
    support = find_support_root(support_root)
    records = [
        record
        for record in discover_samples(root, "train")
        if record.gt_path is not None
    ][shard_index::shard_count]
    destination = Path(output_dir)
    cache_dir = destination / "caches"
    cache_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    inference_config = _inference_config()
    grouped_config = _grouped_config()
    model, model_metadata = load_support_model(
        support,
        device,
        verify_sha256=True,
    )
    downsample = tuple(
        int(value) for value in model_metadata.get("downsample", [1, 4, 4])
    )
    rows: list[dict[str, object]] = []
    started = time.time()

    for position, record in enumerate(records, start=1):
        output_path = cache_dir / f"{record.sample_id}.stage2c.schema_v2.npz"
        sample_started = time.time()
        if output_path.is_file():
            try:
                _, metadata = load_grouped_cache(output_path)
                if metadata.get("sample_id") == record.sample_id:
                    rows.append(
                        {
                            "sample_id": record.sample_id,
                            "embryo_id": record.embryo_id,
                            "resumed": True,
                            "elapsed_seconds": 0.0,
                            **dict(metadata.get("audit", {})),
                        }
                    )
                    print(
                        f"[{position}/{len(records)}] resume {record.sample_id}",
                        flush=True,
                    )
                    continue
            except Exception:
                output_path.unlink(missing_ok=True)

        base_arrays = infer_graph_arrays(
            model,
            record.image_path,
            device,
            inference_config,
            downsample=downsample,
        )
        unlabeled = build_unlabeled_grouped_cache(base_arrays, grouped_config)
        ground_truth = read_ground_truth(record.gt_path)
        labeled, audit = attach_grouped_ground_truth_labels(
            unlabeled,
            gt_node_ids=ground_truth.node_ids,
            gt_times=ground_truth.times,
            gt_zyx_voxel=ground_truth.coordinates_zyx,
            gt_edges=ground_truth.edges,
            config=grouped_config,
        )
        elapsed = time.time() - sample_started
        metadata = {
            "sample_id": record.sample_id,
            "embryo_id": record.embryo_id,
            "split": "train",
            "image_path_name": record.image_path.name,
            "primary_weight_sha256": model_metadata["weight_sha256"],
            "downsample": list(downsample),
            "inference_config": asdict(inference_config),
            "grouped_config": asdict(grouped_config),
            "audit": audit,
            "elapsed_seconds": elapsed,
            "gt_used_for_candidate_features": False,
            "gt_used_for_training_labels": True,
        }
        save_grouped_cache(output_path, labeled, metadata)
        row = {
            "sample_id": record.sample_id,
            "embryo_id": record.embryo_id,
            "resumed": False,
            "elapsed_seconds": elapsed,
            **audit,
        }
        rows.append(row)
        print(
            f"[{position}/{len(records)}] {record.sample_id}: "
            f"groups={audit['base_groups']} edges={audit['candidate_edges']} "
            f"known={audit['known_edge_labels']} time={elapsed / 60:.2f}m",
            flush=True,
        )

    summary = {
        "shard_index": shard_index,
        "shard_count": shard_count,
        "records": len(records),
        "completed": len(rows),
        "elapsed_seconds": time.time() - started,
        "primary_weight_sha256": model_metadata["weight_sha256"],
        "rows": rows,
    }
    _atomic_json(destination / f"cache_shard_{shard_index}_summary.json", summary)
    return summary


def validate_full_cache_output(
    output_dir: str | Path,
    *,
    expected_samples: Iterable[str],
) -> dict[str, object]:
    """Validate cache count, identities, replay labels, and aggregate oracle coverage."""

    destination = Path(output_dir)
    paths = sorted((destination / "caches").glob("*.npz"))
    observed: set[str] = set()
    totals: dict[str, float] = {}
    embryo_counts: dict[str, int] = {}
    for path in paths:
        _, metadata = load_grouped_cache(path)
        sample_id = str(metadata["sample_id"])
        if sample_id in observed:
            raise ValueError(f"Duplicate cache for {sample_id}")
        observed.add(sample_id)
        embryo_id = str(metadata["embryo_id"])
        embryo_counts[embryo_id] = embryo_counts.get(embryo_id, 0) + 1
        for key, value in dict(metadata.get("audit", {})).items():
            if isinstance(value, (int, float)) and np.isfinite(value):
                totals[key] = totals.get(key, 0.0) + float(value)
    expected = set(expected_samples)
    missing = sorted(expected - observed)
    extra = sorted(observed - expected)
    if missing or extra:
        raise ValueError(
            f"Cache coverage mismatch: missing={missing[:8]}, extra={extra[:8]}"
        )
    summary = {
        "integrity_pass": True,
        "cache_count": len(paths),
        "embryo_counts": embryo_counts,
        "totals": totals,
    }
    _atomic_json(destination / "full_cache_summary.json", summary)
    return summary


def _component_filter(
    decoded: DecodedGraph,
    *,
    minimum_nodes: int,
    keep_divisions: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    node_count = len(decoded.coordinates_zyx)
    if minimum_nodes <= 1 or not len(decoded.edges):
        return (
            np.arange(node_count, dtype=np.int32),
            decoded.edges,
            decoded.edge_probability,
        )
    adjacency: list[list[int]] = [[] for _ in range(node_count)]
    out_degree = np.zeros(node_count, dtype=np.int8)
    for source, target in decoded.edges.tolist():
        adjacency[source].append(target)
        adjacency[target].append(source)
        out_degree[source] += 1
    keep = np.zeros(node_count, dtype=bool)
    visited = np.zeros(node_count, dtype=bool)
    for start in range(node_count):
        if visited[start]:
            continue
        stack = [start]
        visited[start] = True
        component: list[int] = []
        while stack:
            node = stack.pop()
            component.append(node)
            for neighbor in adjacency[node]:
                if not visited[neighbor]:
                    visited[neighbor] = True
                    stack.append(neighbor)
        has_division = np.any(out_degree[np.asarray(component, dtype=np.int32)] >= 2)
        if len(component) >= minimum_nodes or (keep_divisions and has_division):
            keep[np.asarray(component, dtype=np.int32)] = True
    if not np.any(keep):
        keep[:] = True
    edge_keep = keep[decoded.edges[:, 0]] & keep[decoded.edges[:, 1]]
    return (
        np.flatnonzero(keep).astype(np.int32),
        decoded.edges[edge_keep],
        decoded.edge_probability[edge_keep],
    )


def _variant_decode_config(
    payload: Mapping[str, object],
    variant: SubmissionVariant,
) -> DecodeConfig:
    base = dict(payload.get("decode_thresholds", {}))
    edge = float(base.get("edge_threshold", 0.50)) + variant.edge_threshold_delta
    division = (
        float(base.get("division_threshold", 0.65))
        + variant.division_threshold_delta
    )
    return DecodeConfig(
        edge_threshold=float(np.clip(edge, 0.05, 0.95)),
        division_threshold=float(np.clip(division, 0.05, 0.95)),
    )


def infer_submission_shard(
    *,
    competition_root: str | Path | None,
    support_root: str | Path | None,
    checkpoint_path: str | Path,
    output_dir: str | Path,
    variant_name: str,
    shard_index: int,
    shard_count: int,
) -> dict[str, object]:
    """Run one hidden-test shard and write a standalone CSV fragment."""

    if variant_name not in SUBMISSION_VARIANTS:
        raise ValueError(f"Unknown submission variant: {variant_name}")
    variant = SUBMISSION_VARIANTS[variant_name]
    root = discover_competition_root(competition_root)
    support = find_support_root(support_root)
    records = discover_samples(root, "test")[shard_index::shard_count]
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    inference_config = _inference_config()
    grouped_config = _grouped_config()
    primary_model, primary_metadata = load_support_model(
        support,
        device,
        verify_sha256=True,
    )
    downsample = tuple(
        int(value) for value in primary_metadata.get("downsample", [1, 4, 4])
    )
    policy, payload = load_policy_checkpoint(checkpoint_path, device=device)
    decode_config = _variant_decode_config(payload, variant)
    shard_csv = destination / f"submission_shard_{shard_index}.csv"
    stats_rows: list[dict[str, object]] = []
    row_id = 0
    started = time.time()

    with shard_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for position, record in enumerate(records, start=1):
            sample_started = time.time()
            base_arrays = infer_graph_arrays(
                primary_model,
                record.image_path,
                device,
                inference_config,
                downsample=downsample,
            )
            arrays = build_unlabeled_grouped_cache(base_arrays, grouped_config)
            if variant.use_bc:
                graph = graph_tensors_from_arrays(arrays, device=device)
                with torch.inference_mode():
                    output = policy(graph)
                decoded = decode_policy(arrays, output, graph, decode_config)
            else:
                decoded = decode_primary_baseline(arrays)
            kept_nodes, kept_edges, _ = _component_filter(
                decoded,
                minimum_nodes=variant.minimum_component_nodes,
                keep_divisions=variant.keep_division_components,
            )
            kept_set = set(int(value) for value in kept_nodes.tolist())
            times = np.asarray(arrays["group_t"], dtype=np.int32)
            for node_id in kept_nodes.tolist():
                z, y, x = decoded.coordinates_zyx[node_id]
                writer.writerow(
                    {
                        "id": row_id,
                        "dataset": record.sample_id,
                        "row_type": "node",
                        "node_id": int(node_id),
                        "t": int(times[node_id]),
                        "z": max(0, int(round(float(z)))),
                        "y": max(0, int(round(float(y)))),
                        "x": max(0, int(round(float(x)))),
                        "source_id": -1,
                        "target_id": -1,
                    }
                )
                row_id += 1
            for source, target in kept_edges.tolist():
                if int(source) not in kept_set or int(target) not in kept_set:
                    raise AssertionError("Component filter produced a dangling edge")
                writer.writerow(
                    {
                        "id": row_id,
                        "dataset": record.sample_id,
                        "row_type": "edge",
                        "node_id": -1,
                        "t": -1,
                        "z": -1,
                        "y": -1,
                        "x": -1,
                        "source_id": int(source),
                        "target_id": int(target),
                    }
                )
                row_id += 1
            elapsed = time.time() - sample_started
            stats_rows.append(
                {
                    "sample_id": record.sample_id,
                    "raw_nodes": len(decoded.coordinates_zyx),
                    "nodes": len(kept_nodes),
                    "edges": len(kept_edges),
                    "elapsed_seconds": elapsed,
                }
            )
            print(
                f"[{position}/{len(records)}] {record.sample_id}: "
                f"nodes={len(kept_nodes)} edges={len(kept_edges)} "
                f"time={elapsed / 60:.2f}m",
                flush=True,
            )
    summary = {
        "variant": asdict(variant),
        "decode_config": asdict(decode_config),
        "shard_index": shard_index,
        "shard_count": shard_count,
        "records": len(records),
        "rows": row_id,
        "elapsed_seconds": time.time() - started,
        "primary_weight_sha256": primary_metadata["weight_sha256"],
        "cv_gate_pass": bool(payload.get("cv_gate_pass", False)),
        "samples": stats_rows,
    }
    _atomic_json(destination / f"submission_shard_{shard_index}_summary.json", summary)
    return summary


def infer_submission_variants_shard(
    *,
    competition_root: str | Path | None,
    support_root: str | Path | None,
    checkpoint_path: str | Path,
    output_dir: str | Path,
    variant_names: Iterable[str],
    shard_index: int,
    shard_count: int,
) -> dict[str, dict[str, object]]:
    """Infer several decode variants while sharing detector and policy work."""

    names = tuple(dict.fromkeys(str(name) for name in variant_names))
    if not names:
        raise ValueError("At least one submission variant is required")
    unknown = [name for name in names if name not in SUBMISSION_VARIANTS]
    if unknown:
        raise ValueError(f"Unknown submission variants: {unknown}")

    root = discover_competition_root(competition_root)
    support = find_support_root(support_root)
    records = discover_samples(root, "test")[shard_index::shard_count]
    destination = Path(output_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    inference_config = _inference_config()
    grouped_config = _grouped_config()
    primary_model, primary_metadata = load_support_model(
        support,
        device,
        verify_sha256=True,
    )
    downsample = tuple(
        int(value) for value in primary_metadata.get("downsample", [1, 4, 4])
    )
    policy, payload = load_policy_checkpoint(checkpoint_path, device=device)

    states: dict[str, dict[str, object]] = {}
    started = time.time()
    try:
        for name in names:
            variant_dir = destination / name
            variant_dir.mkdir(parents=True, exist_ok=True)
            shard_csv = variant_dir / f"submission_shard_{shard_index}.csv"
            handle = shard_csv.open("w", newline="", encoding="utf-8")
            writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
            writer.writeheader()
            states[name] = {
                "variant": SUBMISSION_VARIANTS[name],
                "decode_config": _variant_decode_config(
                    payload,
                    SUBMISSION_VARIANTS[name],
                ),
                "handle": handle,
                "writer": writer,
                "row_id": 0,
                "samples": [],
            }

        for position, record in enumerate(records, start=1):
            sample_started = time.time()
            base_arrays = infer_graph_arrays(
                primary_model,
                record.image_path,
                device,
                inference_config,
                downsample=downsample,
            )
            arrays = build_unlabeled_grouped_cache(base_arrays, grouped_config)
            graph = graph_tensors_from_arrays(arrays, device=device)
            with torch.inference_mode():
                output = policy(graph)
            times = np.asarray(arrays["group_t"], dtype=np.int32)

            variant_counts: list[str] = []
            for name, state in states.items():
                variant = state["variant"]
                if not isinstance(variant, SubmissionVariant):
                    raise TypeError("Invalid submission variant state")
                if variant.use_bc:
                    decoded = decode_policy(
                        arrays,
                        output,
                        graph,
                        state["decode_config"],
                    )
                else:
                    decoded = decode_primary_baseline(arrays)
                kept_nodes, kept_edges, _ = _component_filter(
                    decoded,
                    minimum_nodes=variant.minimum_component_nodes,
                    keep_divisions=variant.keep_division_components,
                )
                kept_set = set(int(value) for value in kept_nodes.tolist())
                writer = state["writer"]
                row_id = int(state["row_id"])
                for node_id in kept_nodes.tolist():
                    z, y, x = decoded.coordinates_zyx[node_id]
                    writer.writerow(
                        {
                            "id": row_id,
                            "dataset": record.sample_id,
                            "row_type": "node",
                            "node_id": int(node_id),
                            "t": int(times[node_id]),
                            "z": max(0, int(round(float(z)))),
                            "y": max(0, int(round(float(y)))),
                            "x": max(0, int(round(float(x)))),
                            "source_id": -1,
                            "target_id": -1,
                        }
                    )
                    row_id += 1
                for source, target in kept_edges.tolist():
                    if int(source) not in kept_set or int(target) not in kept_set:
                        raise AssertionError("Component filter produced a dangling edge")
                    writer.writerow(
                        {
                            "id": row_id,
                            "dataset": record.sample_id,
                            "row_type": "edge",
                            "node_id": -1,
                            "t": -1,
                            "z": -1,
                            "y": -1,
                            "x": -1,
                            "source_id": int(source),
                            "target_id": int(target),
                        }
                    )
                    row_id += 1
                state["row_id"] = row_id
                state["samples"].append(
                    {
                        "sample_id": record.sample_id,
                        "raw_nodes": len(decoded.coordinates_zyx),
                        "nodes": len(kept_nodes),
                        "edges": len(kept_edges),
                        "elapsed_seconds": time.time() - sample_started,
                    }
                )
                variant_counts.append(
                    f"{name}={len(kept_nodes)}n/{len(kept_edges)}e"
                )
            print(
                f"[{position}/{len(records)}] {record.sample_id}: "
                + " ".join(variant_counts)
                + f" time={(time.time() - sample_started) / 60:.2f}m",
                flush=True,
            )
    finally:
        for state in states.values():
            state["handle"].close()

    summaries: dict[str, dict[str, object]] = {}
    for name, state in states.items():
        summary = {
            "variant": asdict(state["variant"]),
            "decode_config": asdict(state["decode_config"]),
            "shard_index": shard_index,
            "shard_count": shard_count,
            "records": len(records),
            "rows": int(state["row_id"]),
            "elapsed_seconds": time.time() - started,
            "primary_weight_sha256": primary_metadata["weight_sha256"],
            "cv_gate_pass": bool(payload.get("cv_gate_pass", False)),
            "samples": state["samples"],
        }
        _atomic_json(
            destination
            / name
            / f"submission_shard_{shard_index}_summary.json",
            summary,
        )
        summaries[name] = summary
    return summaries


def merge_submission_shards(
    output_dir: str | Path,
    *,
    expected_datasets: Iterable[str],
    output_name: str = "submission.csv",
) -> Path:
    """Merge worker CSVs, verify graph references, and renumber global row IDs."""

    destination = Path(output_dir)
    shard_paths = sorted(destination.glob("submission_shard_*.csv"))
    if not shard_paths:
        raise FileNotFoundError("No submission shard CSV files were found")
    rows_by_dataset: dict[str, list[dict[str, str]]] = {}
    for path in shard_paths:
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames != CSV_COLUMNS:
                raise ValueError(f"Bad CSV header in {path}: {reader.fieldnames}")
            for row in reader:
                rows_by_dataset.setdefault(row["dataset"], []).append(row)
    expected = set(expected_datasets)
    observed = set(rows_by_dataset)
    if observed != expected:
        raise ValueError(
            f"Submission datasets mismatch: "
            f"missing={sorted(expected - observed)[:8]}, "
            f"extra={sorted(observed - expected)[:8]}"
        )

    output_path = destination / output_name
    row_id = 0
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for dataset in sorted(rows_by_dataset):
            rows = rows_by_dataset[dataset]
            node_ids = {
                int(row["node_id"])
                for row in rows
                if row["row_type"] == "node"
            }
            if not node_ids:
                raise ValueError(f"{dataset} contains no node rows")
            for row in rows:
                if row["row_type"] == "edge":
                    if (
                        int(row["source_id"]) not in node_ids
                        or int(row["target_id"]) not in node_ids
                    ):
                        raise ValueError(f"{dataset} contains a dangling edge")
                row["id"] = str(row_id)
                writer.writerow(row)
                row_id += 1
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    cache = subparsers.add_parser("cache")
    cache.add_argument("--competition-root", default=None)
    cache.add_argument("--support-root", default=None)
    cache.add_argument("--output-dir", required=True)
    cache.add_argument("--shard-index", type=int, required=True)
    cache.add_argument("--shard-count", type=int, required=True)

    infer = subparsers.add_parser("infer")
    infer.add_argument("--competition-root", default=None)
    infer.add_argument("--support-root", default=None)
    infer.add_argument("--checkpoint", required=True)
    infer.add_argument("--output-dir", required=True)
    infer.add_argument("--variant", choices=sorted(SUBMISSION_VARIANTS), required=True)
    infer.add_argument("--shard-index", type=int, required=True)
    infer.add_argument("--shard-count", type=int, required=True)

    infer_multi = subparsers.add_parser("infer-multi")
    infer_multi.add_argument("--competition-root", default=None)
    infer_multi.add_argument("--support-root", default=None)
    infer_multi.add_argument("--checkpoint", required=True)
    infer_multi.add_argument("--output-dir", required=True)
    infer_multi.add_argument(
        "--variants",
        choices=sorted(SUBMISSION_VARIANTS),
        nargs="+",
        required=True,
    )
    infer_multi.add_argument("--shard-index", type=int, required=True)
    infer_multi.add_argument("--shard-count", type=int, required=True)

    args = parser.parse_args()
    if args.command == "cache":
        generate_full_training_cache_shard(
            competition_root=args.competition_root,
            support_root=args.support_root,
            output_dir=args.output_dir,
            shard_index=args.shard_index,
            shard_count=args.shard_count,
        )
    elif args.command == "infer":
        infer_submission_shard(
            competition_root=args.competition_root,
            support_root=args.support_root,
            checkpoint_path=args.checkpoint,
            output_dir=args.output_dir,
            variant_name=args.variant,
            shard_index=args.shard_index,
            shard_count=args.shard_count,
        )
    else:
        infer_submission_variants_shard(
            competition_root=args.competition_root,
            support_root=args.support_root,
            checkpoint_path=args.checkpoint,
            output_dir=args.output_dir,
            variant_names=args.variants,
            shard_index=args.shard_index,
            shard_count=args.shard_count,
        )


if __name__ == "__main__":
    main()
