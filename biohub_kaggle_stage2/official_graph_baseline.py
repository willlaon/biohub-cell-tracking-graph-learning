"""Official train-GT benchmark for two frozen tracking graph baselines."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from biohub_kaggle_stage0.stage0_core import read_ground_truth

from .official_edge_oof import VOXEL_SCALE_UM_ZYX, _tracksdata_graph
from .v40_residual import V40Graph


def _validate_lineage_graph(
    sample_id: str,
    graph: V40Graph,
    *,
    maximum_outdegree: int | None = 2,
) -> None:
    edges = np.asarray(graph.edges, dtype=np.int64).reshape(-1, 2)
    if len(edges) != len(np.unique(edges, axis=0)):
        raise ValueError(f"{sample_id}: duplicate edges")
    if not np.isfinite(graph.node_zyx).all():
        raise ValueError(f"{sample_id}: non-finite coordinates")

    node_time = {
        int(node_id): int(time)
        for node_id, time in zip(graph.node_ids.tolist(), graph.node_t.tolist())
    }
    out_degree: dict[int, int] = {}
    for source, target in edges.tolist():
        source_i, target_i = int(source), int(target)
        if node_time[target_i] - node_time[source_i] != 1:
            raise ValueError(f"{sample_id}: edge is not adjacent-frame")
        out_degree[source_i] = out_degree.get(source_i, 0) + 1
    observed_maximum = max(out_degree.values(), default=0)
    if maximum_outdegree is not None and observed_maximum > maximum_outdegree:
        raise ValueError(
            f"{sample_id}: out-degree {observed_maximum} exceeds "
            f"{maximum_outdegree}"
        )


def load_graph_csvs(
    paths: Sequence[str | Path],
    *,
    maximum_outdegree: int | None = 2,
) -> dict[str, V40Graph]:
    """Load one or more submission-format graph CSV files."""

    node_rows: dict[str, list[tuple[int, int, float, float, float]]] = {}
    edge_rows: dict[str, list[tuple[int, int]]] = {}
    for source_path in paths:
        path = Path(source_path)
        with path.open(newline="", encoding="utf-8") as handle:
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
                raise ValueError(f"Bad graph CSV header in {path}")
            for row in reader:
                sample_id = str(row["dataset"])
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
                    raise ValueError(f"Unknown row_type {row['row_type']!r} in {path}")

    graphs: dict[str, V40Graph] = {}
    for sample_id, rows in node_rows.items():
        rows.sort(key=lambda row: row[0])
        nodes = np.asarray(rows, dtype=np.float64)
        graph = V40Graph(
            node_ids=nodes[:, 0].astype(np.int64),
            node_t=nodes[:, 1].astype(np.int32),
            node_zyx=nodes[:, 2:5].astype(np.float32),
            edges=np.asarray(
                edge_rows.get(sample_id, []), dtype=np.int64
            ).reshape(-1, 2),
        )
        _validate_lineage_graph(
            sample_id,
            graph,
            maximum_outdegree=maximum_outdegree,
        )
        graphs[sample_id] = graph
    extra_edges = sorted(set(edge_rows) - set(graphs))
    if extra_edges:
        raise ValueError(f"Edges without node rows: {extra_edges[:8]}")
    return graphs


def _official_full_row(
    predicted_graph: V40Graph,
    gt_path: Path,
) -> dict[str, float | int]:
    from biohub_tracking import metrics

    gt = read_ground_truth(gt_path)
    pred_td = _tracksdata_graph(
        predicted_graph.node_ids,
        predicted_graph.node_t,
        predicted_graph.node_zyx,
        predicted_graph.edges,
    )
    gt_td = _tracksdata_graph(
        gt.node_ids,
        gt.times,
        gt.coordinates_zyx,
        gt.edges,
    )
    result = metrics.evaluate(
        pred_td,
        gt_td,
        scale=VOXEL_SCALE_UM_ZYX,
        max_distance=7.0,
    )
    recall = metrics.node_recall(pred_td, gt_td)
    return metrics.per_sample_metrics(
        result,
        float(gt.estimated_number_of_nodes),
        recall,
    )


def evaluate_graph_collection(
    graphs: Mapping[str, V40Graph],
    *,
    competition_root: str | Path,
    label: str,
) -> dict[str, object]:
    """Score a frozen graph collection with the official 7 um metric."""

    from biohub_tracking.metrics import summarise

    train_dir = Path(competition_root) / "train"
    rows: list[dict[str, object]] = []
    for position, sample_id in enumerate(sorted(graphs), start=1):
        gt_path = train_dir / f"{sample_id}.geff"
        if not gt_path.is_dir():
            raise FileNotFoundError(f"Missing GT graph: {gt_path}")
        row = _official_full_row(graphs[sample_id], gt_path)
        rows.append(
            {
                "sample_id": sample_id,
                "embryo_id": sample_id.split("_", 1)[0],
                **row,
            }
        )
        print(f"[{label} {position}/{len(graphs)}] {sample_id}", flush=True)

    embryos = sorted({str(row["embryo_id"]) for row in rows})
    by_embryo = {
        embryo: summarise(
            [row for row in rows if row["embryo_id"] == embryo]
        )
        for embryo in embryos
    }
    return {
        "label": label,
        "samples": rows,
        "embryos": by_embryo,
        "all": summarise(rows),
    }


def _metric_delta(
    candidate: Mapping[str, object],
    reference: Mapping[str, object],
    key: str,
) -> float:
    candidate_value = float(candidate[key])
    reference_value = float(reference[key])
    if not math.isfinite(candidate_value) or not math.isfinite(reference_value):
        return float("nan")
    return candidate_value - reference_value


def compare_graph_reports(
    reference: Mapping[str, object],
    candidate: Mapping[str, object],
    *,
    minimum_adjusted_edge_improvement: float = 1e-4,
    minimum_score_improvement: float = 0.0,
) -> dict[str, object]:
    """Require the candidate to improve adjusted Edge score in both embryos."""

    reference_embryos = reference["embryos"]
    candidate_embryos = candidate["embryos"]
    if set(reference_embryos) != set(candidate_embryos):
        raise ValueError("Reference/candidate embryo sets differ")

    def decision(
        reference_summary: Mapping[str, object],
        candidate_summary: Mapping[str, object],
    ) -> dict[str, object]:
        deltas = {
            key: _metric_delta(candidate_summary, reference_summary, key)
            for key in (
                "edge_jaccard",
                "adj_edge_jaccard",
                "division_jaccard",
                "score",
                "node_recall",
            )
        }
        passed = (
            deltas["adj_edge_jaccard"]
            >= minimum_adjusted_edge_improvement
            and deltas["score"] >= minimum_score_improvement
        )
        return {
            "reference": dict(reference_summary),
            "candidate": dict(candidate_summary),
            "delta": deltas,
            "pass": bool(passed),
        }

    embryos = {
        embryo: decision(
            reference_embryos[embryo], candidate_embryos[embryo]
        )
        for embryo in sorted(reference_embryos)
    }
    overall = decision(reference["all"], candidate["all"])
    passed = bool(overall["pass"]) and all(
        bool(row["pass"]) for row in embryos.values()
    )
    return {
        "schema": "biohub_official_graph_baseline_comparison_v1",
        "reference_label": reference["label"],
        "candidate_label": candidate["label"],
        "minimum_adjusted_edge_improvement": (
            minimum_adjusted_edge_improvement
        ),
        "minimum_score_improvement": minimum_score_improvement,
        "embryos": embryos,
        "all": overall,
        "gate": {
            "pass": passed,
            "candidate_baseline_allowed": passed,
        },
    }


def write_graph_comparison(
    reference: Mapping[str, object],
    candidate: Mapping[str, object],
    output_path: str | Path,
) -> dict[str, object]:
    report = compare_graph_reports(reference, candidate)
    Path(output_path).write_text(
        json.dumps(report, indent=2, allow_nan=True), encoding="utf-8"
    )
    return report


__all__ = [
    "compare_graph_reports",
    "evaluate_graph_collection",
    "load_graph_csvs",
    "write_graph_comparison",
]
