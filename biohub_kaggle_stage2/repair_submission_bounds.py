"""Repair rounded graph coordinates at image bounds and audit the full CSV."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Mapping


AXES = ("t", "z", "y", "x")
SHAPE_COLUMNS = ("T", "Z", "Y", "X")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_sample_shapes(
    manifest_path: str | Path,
    *,
    embryo_id: str | None = None,
) -> dict[str, tuple[int, int, int, int]]:
    shapes: dict[str, tuple[int, int, int, int]] = {}
    with Path(manifest_path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"sample_id", "embryo_id", *SHAPE_COLUMNS}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError("Sample manifest does not contain T/Z/Y/X columns")
        for row in reader:
            if embryo_id is not None and row["embryo_id"] != embryo_id:
                continue
            sample_id = row["sample_id"]
            shape = tuple(int(row[key]) for key in SHAPE_COLUMNS)
            if any(value <= 0 for value in shape):
                raise ValueError(f"Invalid image shape for {sample_id}: {shape}")
            shapes[sample_id] = shape
    if not shapes:
        raise ValueError(f"No manifest samples found for embryo={embryo_id!r}")
    return shapes


def repair_and_audit_submission(
    input_path: str | Path,
    manifest_path: str | Path,
    output_path: str | Path,
    *,
    embryo_id: str | None = None,
    expected_changes: int | None = None,
    repair_outdegree_over_2: bool = False,
    expected_edge_drops: int | None = None,
) -> dict[str, object]:
    source = Path(input_path)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shapes = load_sample_shapes(manifest_path, embryo_id=embryo_id)

    counters = {
        "input_rows": 0,
        "rows": 0,
        "nodes": 0,
        "edges": 0,
        "divisions": 0,
        "duplicate_nodes": 0,
        "duplicate_edges": 0,
        "missing_edge_endpoints": 0,
        "non_adjacent_edges": 0,
        "indegree_over_1": 0,
        "outdegree_over_2": 0,
        "out_of_volume_nodes_after_repair": 0,
    }
    changed_nodes: list[dict[str, object]] = []
    dropped_outdegree_edges: list[dict[str, object]] = []
    axis_changes = {axis: 0 for axis in AXES}
    seen_datasets: set[str] = set()
    completed_datasets: set[str] = set()
    current_dataset: str | None = None
    node_time: dict[int, int] = {}
    edge_pairs: set[tuple[int, int]] = set()
    indegree: dict[int, int] = {}
    outdegree: dict[int, int] = {}

    def finish_dataset() -> None:
        nonlocal current_dataset
        if current_dataset is None:
            return
        counters["divisions"] += sum(value == 2 for value in outdegree.values())
        counters["indegree_over_1"] += sum(value > 1 for value in indegree.values())
        counters["outdegree_over_2"] += sum(value > 2 for value in outdegree.values())
        completed_datasets.add(current_dataset)

    with source.open(newline="", encoding="utf-8") as input_handle:
        reader = csv.DictReader(input_handle)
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
            raise ValueError(f"Bad submission header: {reader.fieldnames}")
        with destination.open("w", newline="", encoding="utf-8") as output_handle:
            writer = csv.DictWriter(output_handle, fieldnames=reader.fieldnames)
            writer.writeheader()
            for row in reader:
                counters["input_rows"] += 1
                dataset = row["dataset"]
                if dataset not in shapes:
                    raise ValueError(f"Unexpected dataset in submission: {dataset}")
                if dataset != current_dataset:
                    finish_dataset()
                    if dataset in completed_datasets:
                        raise ValueError(f"Dataset rows are not contiguous: {dataset}")
                    current_dataset = dataset
                    seen_datasets.add(dataset)
                    node_time = {}
                    edge_pairs = set()
                    indegree = {}
                    outdegree = {}

                if row["row_type"] == "node":
                    counters["nodes"] += 1
                    node_id = int(row["node_id"])
                    if node_id in node_time:
                        counters["duplicate_nodes"] += 1
                    original = {axis: int(row[axis]) for axis in AXES}
                    repaired: dict[str, int] = {}
                    for axis, limit in zip(AXES, shapes[dataset]):
                        repaired[axis] = min(max(original[axis], 0), limit - 1)
                        if repaired[axis] != original[axis]:
                            axis_changes[axis] += 1
                            row[axis] = str(repaired[axis])
                    if repaired != original:
                        changed_nodes.append(
                            {
                                "dataset": dataset,
                                "node_id": node_id,
                                "before": original,
                                "after": repaired,
                                "shape_tzyx": list(shapes[dataset]),
                            }
                        )
                    if any(
                        repaired[axis] < 0 or repaired[axis] >= limit
                        for axis, limit in zip(AXES, shapes[dataset])
                    ):
                        counters["out_of_volume_nodes_after_repair"] += 1
                    node_time[node_id] = repaired["t"]
                elif row["row_type"] == "edge":
                    source_id = int(row["source_id"])
                    target_id = int(row["target_id"])
                    if (
                        repair_outdegree_over_2
                        and outdegree.get(source_id, 0) >= 2
                    ):
                        dropped_outdegree_edges.append(
                            {
                                "dataset": dataset,
                                "input_row_id": int(row.get("id", -1)),
                                "source_id": source_id,
                                "target_id": target_id,
                                "reason": "source_outdegree_would_exceed_2",
                            }
                        )
                        continue
                    counters["edges"] += 1
                    edge = (source_id, target_id)
                    if edge in edge_pairs:
                        counters["duplicate_edges"] += 1
                    edge_pairs.add(edge)
                    if source_id not in node_time or target_id not in node_time:
                        counters["missing_edge_endpoints"] += 1
                    elif node_time[target_id] - node_time[source_id] != 1:
                        counters["non_adjacent_edges"] += 1
                    indegree[target_id] = indegree.get(target_id, 0) + 1
                    outdegree[source_id] = outdegree.get(source_id, 0) + 1
                else:
                    raise ValueError(f"Unknown row_type {row['row_type']!r}")
                if "id" in row:
                    row["id"] = str(counters["rows"])
                writer.writerow(row)
                counters["rows"] += 1
    finish_dataset()

    missing_datasets = sorted(set(shapes) - seen_datasets)
    extra_datasets = sorted(seen_datasets - set(shapes))
    invariant_keys = (
        "duplicate_nodes",
        "duplicate_edges",
        "missing_edge_endpoints",
        "non_adjacent_edges",
        "indegree_over_1",
        "outdegree_over_2",
        "out_of_volume_nodes_after_repair",
    )
    clean = (
        all(counters[key] == 0 for key in invariant_keys)
        and not missing_datasets
        and not extra_datasets
    )
    if expected_changes is not None and len(changed_nodes) != expected_changes:
        clean = False
    if (
        expected_edge_drops is not None
        and len(dropped_outdegree_edges) != expected_edge_drops
    ):
        clean = False

    report = {
        "schema": "biohub_submission_graph_repair_v2",
        "input_path": str(source),
        "output_path": str(destination),
        "input_sha256": _sha256(source),
        "output_sha256": _sha256(destination),
        "embryo_id": embryo_id,
        "expected_datasets": len(shapes),
        "seen_datasets": len(seen_datasets),
        "missing_datasets": missing_datasets,
        "extra_datasets": extra_datasets,
        "changed_node_count": len(changed_nodes),
        "expected_changes": expected_changes,
        "axis_changes": axis_changes,
        "changed_nodes": changed_nodes,
        "repair_outdegree_over_2": repair_outdegree_over_2,
        "dropped_outdegree_edge_count": len(dropped_outdegree_edges),
        "expected_edge_drops": expected_edge_drops,
        "dropped_outdegree_edges": dropped_outdegree_edges,
        **counters,
        "clean_graph_audit": clean,
    }
    if not clean:
        raise ValueError(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--audit", required=True)
    parser.add_argument("--embryo")
    parser.add_argument("--expected-changes", type=int)
    parser.add_argument("--repair-outdegree-over-2", action="store_true")
    parser.add_argument("--expected-edge-drops", type=int)
    args = parser.parse_args()
    report = repair_and_audit_submission(
        args.input,
        args.manifest,
        args.output,
        embryo_id=args.embryo,
        expected_changes=args.expected_changes,
        repair_outdegree_over_2=args.repair_outdegree_over_2,
        expected_edge_drops=args.expected_edge_drops,
    )
    Path(args.audit).write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
