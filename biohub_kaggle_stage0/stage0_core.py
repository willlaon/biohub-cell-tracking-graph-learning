"""Core utilities for the Biohub Stage 0 Kaggle data audit.

The module intentionally avoids importing the competition baseline. It reads the
official Zarr v3 image metadata and sparse GEFF arrays directly so the first
audit has as few moving parts as possible.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd


COMPETITION_SLUG = "biohub-cell-tracking-during-development"
VOXEL_SIZE_UM = np.asarray([1.625, 0.40625, 0.40625], dtype=np.float64)


@dataclass(frozen=True)
class SampleRecord:
    sample_id: str
    embryo_id: str
    image_path: Path
    gt_path: Path | None


@dataclass(frozen=True)
class GroundTruthGraph:
    node_ids: np.ndarray
    times: np.ndarray
    coordinates_zyx: np.ndarray
    edges: np.ndarray
    estimated_number_of_nodes: float


def embryo_id_from_sample(sample_id: str) -> str:
    """Return the official embryo prefix from ``{embryo_id}_{field_of_view}``."""
    value = str(sample_id).strip()
    if not value:
        raise ValueError("sample_id must be non-empty")
    return value.split("_", 1)[0]


def discover_competition_root(explicit: str | Path | None = None) -> Path:
    """Find a mounted Biohub competition directory without scanning large trees."""
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(Path(explicit))

    env_root = os.environ.get("BIOHUB_COMPETITION_ROOT")
    if env_root:
        candidates.append(Path(env_root))

    candidates.extend(
        [
            Path("/kaggle/input/competitions") / COMPETITION_SLUG,
            Path("/kaggle/input") / COMPETITION_SLUG,
            Path.cwd() / COMPETITION_SLUG,
        ]
    )

    seen: set[str] = set()
    for candidate in candidates:
        key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        if (candidate / "train").is_dir():
            return candidate.resolve()

    rendered = "\n".join(f"  - {path}" for path in candidates)
    raise FileNotFoundError(
        "Could not find the Biohub competition mount. Checked:\n" + rendered
    )


def discover_samples(root: str | Path, split: str = "train") -> list[SampleRecord]:
    """List image volumes and pair training images with same-named GEFF graphs."""
    split_dir = Path(root) / split
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Missing split directory: {split_dir}")

    records: list[SampleRecord] = []
    for image_path in sorted(split_dir.glob("*.zarr")):
        sample_id = image_path.name[: -len(".zarr")]
        gt_candidate = split_dir / f"{sample_id}.geff"
        gt_path = gt_candidate if gt_candidate.is_dir() else None
        records.append(
            SampleRecord(
                sample_id=sample_id,
                embryo_id=embryo_id_from_sample(sample_id),
                image_path=image_path,
                gt_path=gt_path,
            )
        )

    if not records:
        raise FileNotFoundError(f"No .zarr samples found under {split_dir}")
    return records


def _import_zarr():
    try:
        import zarr
    except ImportError as exc:
        raise ImportError(
            "zarr>=3 is required. On Kaggle run: %pip install -q 'zarr>=3,<4'"
        ) from exc
    return zarr


def read_image_metadata(image_path: str | Path) -> dict[str, object]:
    """Read array metadata only; this does not decompress any image timepoint."""
    zarr = _import_zarr()
    root = zarr.open_group(str(image_path), mode="r")
    image = root["0"]
    shape = tuple(int(value) for value in image.shape)
    if len(shape) != 4:
        raise ValueError(f"Expected (T,Z,Y,X), got {shape} at {image_path}")
    chunks = tuple(int(value) for value in image.chunks)
    return {
        "T": shape[0],
        "Z": shape[1],
        "Y": shape[2],
        "X": shape[3],
        "image_dtype": str(image.dtype),
        "image_chunks": "x".join(str(value) for value in chunks),
    }


def _as_1d(array: np.ndarray, name: str) -> np.ndarray:
    value = np.asarray(array)
    if value.ndim == 2 and value.shape[1] == 1:
        value = value[:, 0]
    value = value.reshape(-1)
    if value.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got {value.shape}")
    return value


def _find_numeric_key(value: object, key: str) -> float | None:
    if isinstance(value, dict):
        if key in value:
            try:
                return float(value[key])
            except (TypeError, ValueError):
                pass
        for child in value.values():
            found = _find_numeric_key(child, key)
            if found is not None:
                return found
    elif isinstance(value, list):
        for child in value:
            found = _find_numeric_key(child, key)
            if found is not None:
                return found
    return None


def _read_estimated_node_count(gt_path: Path, root: object) -> float:
    attrs = dict(getattr(root, "attrs", {}))
    found = _find_numeric_key(attrs, "estimated_number_of_nodes")
    if found is not None:
        return found

    metadata_path = gt_path / "zarr.json"
    if metadata_path.is_file():
        with metadata_path.open("r", encoding="utf-8") as handle:
            metadata = json.load(handle)
        found = _find_numeric_key(metadata, "estimated_number_of_nodes")
        if found is not None:
            return found
    return math.nan


def read_ground_truth(gt_path: str | Path) -> GroundTruthGraph:
    """Read the official sparse GEFF node and edge arrays."""
    zarr = _import_zarr()
    path = Path(gt_path)
    root = zarr.open_group(str(path), mode="r")

    node_ids = _as_1d(np.asarray(root["nodes/ids"][:]), "nodes/ids").astype(
        np.int64, copy=False
    )
    times = _as_1d(
        np.asarray(root["nodes/props/t/values"][:]), "nodes/props/t/values"
    ).astype(np.int64, copy=False)
    coordinates = np.column_stack(
        [
            _as_1d(
                np.asarray(root[f"nodes/props/{axis}/values"][:]),
                f"nodes/props/{axis}/values",
            )
            for axis in ("z", "y", "x")
        ]
    ).astype(np.float64, copy=False)

    edges = np.asarray(root["edges/ids"][:], dtype=np.int64)
    if edges.size == 0:
        edges = np.empty((0, 2), dtype=np.int64)
    if edges.ndim != 2 or edges.shape[1] != 2:
        raise ValueError(f"edges/ids must have shape (N,2), got {edges.shape}")

    if not (len(node_ids) == len(times) == len(coordinates)):
        raise ValueError(
            "GEFF node arrays have inconsistent lengths: "
            f"ids={len(node_ids)}, t={len(times)}, zyx={len(coordinates)}"
        )
    if len(np.unique(node_ids)) != len(node_ids):
        raise ValueError("GEFF node IDs are not unique")

    return GroundTruthGraph(
        node_ids=node_ids,
        times=times,
        coordinates_zyx=coordinates,
        edges=edges,
        estimated_number_of_nodes=_read_estimated_node_count(path, root),
    )


def graph_statistics(graph: GroundTruthGraph) -> dict[str, object]:
    node_time = {
        int(node_id): int(time)
        for node_id, time in zip(graph.node_ids.tolist(), graph.times.tolist())
    }
    out_degree: dict[int, int] = {}
    dangling_edges = 0
    edge_dt: list[int] = []
    for source, target in graph.edges.tolist():
        source_i, target_i = int(source), int(target)
        if source_i not in node_time or target_i not in node_time:
            dangling_edges += 1
            continue
        out_degree[source_i] = out_degree.get(source_i, 0) + 1
        edge_dt.append(node_time[target_i] - node_time[source_i])

    divisions = sum(degree >= 2 for degree in out_degree.values())
    estimated = float(graph.estimated_number_of_nodes)
    sparse_fraction = (
        float(len(graph.node_ids) / estimated)
        if math.isfinite(estimated) and estimated > 0
        else math.nan
    )
    return {
        "gt_nodes": int(len(graph.node_ids)),
        "gt_edges": int(len(graph.edges)),
        "gt_divisions": int(divisions),
        "gt_time_min": int(graph.times.min()) if len(graph.times) else -1,
        "gt_time_max": int(graph.times.max()) if len(graph.times) else -1,
        "estimated_nodes": estimated,
        "labeled_node_fraction": sparse_fraction,
        "dangling_edges": int(dangling_edges),
        "edge_dt_1": int(sum(value == 1 for value in edge_dt)),
        "edge_dt_other": int(sum(value != 1 for value in edge_dt)),
    }


def audit_records(
    records: Sequence[SampleRecord],
    max_samples: int | None = None,
    strict: bool = False,
) -> pd.DataFrame:
    """Build a sample-level manifest while keeping failures visible."""
    selected = list(records[:max_samples] if max_samples is not None else records)
    rows: list[dict[str, object]] = []
    for index, record in enumerate(selected, start=1):
        row: dict[str, object] = {
            "sample_id": record.sample_id,
            "embryo_id": record.embryo_id,
            "image_path": str(record.image_path),
            "gt_path": str(record.gt_path) if record.gt_path else "",
            "has_gt": record.gt_path is not None,
            "audit_error": "",
        }
        try:
            row.update(read_image_metadata(record.image_path))
            if record.gt_path is None:
                raise FileNotFoundError(f"Missing paired GEFF for {record.sample_id}")
            row.update(graph_statistics(read_ground_truth(record.gt_path)))
        except Exception as exc:  # Keep the manifest useful when one sample is bad.
            row["audit_error"] = f"{type(exc).__name__}: {exc}"
            if strict:
                raise
        rows.append(row)
        if index == 1 or index % 10 == 0 or index == len(selected):
            print(f"Audited {index}/{len(selected)} samples")
    return pd.DataFrame(rows)


def _stable_hash(value: str, seed: int) -> int:
    payload = f"{seed}:{value}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def assign_embryo_folds(
    manifest: pd.DataFrame,
    n_splits: int = 5,
    seed: int = 20260722,
    weight_column: str = "gt_nodes",
) -> pd.DataFrame:
    """Greedily balance folds by embryo while guaranteeing zero embryo leakage."""
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")
    required = {"sample_id", "embryo_id", weight_column}
    missing = required.difference(manifest.columns)
    if missing:
        raise ValueError(f"Manifest missing columns: {sorted(missing)}")

    result = manifest.copy()
    valid = result[result["audit_error"].fillna("") == ""].copy()
    if valid.empty:
        raise ValueError("No successfully audited samples are available for splitting")

    grouped = (
        valid.groupby("embryo_id", as_index=False)[weight_column]
        .sum()
        .rename(columns={weight_column: "fold_weight"})
    )
    actual_splits = min(int(n_splits), len(grouped))
    if actual_splits < 2:
        raise ValueError("At least two embryos are required for an embryo-disjoint split")

    grouped["tie_break"] = grouped["embryo_id"].map(
        lambda value: _stable_hash(str(value), seed)
    )
    grouped = grouped.sort_values(
        ["fold_weight", "tie_break"], ascending=[False, True]
    )

    fold_weight = [0.0] * actual_splits
    fold_groups = [0] * actual_splits
    assignment: dict[str, int] = {}
    for row in grouped.itertuples(index=False):
        fold = min(
            range(actual_splits),
            key=lambda value: (fold_weight[value], fold_groups[value], value),
        )
        assignment[str(row.embryo_id)] = fold
        fold_weight[fold] += float(row.fold_weight)
        fold_groups[fold] += 1

    result["fold"] = result["embryo_id"].map(assignment).astype("Int64")
    result["split_role"] = "train"
    result.loc[result["fold"] == 0, "split_role"] = "validation"
    result.loc[result["fold"].isna(), "split_role"] = "audit_failed"

    leakage = result.dropna(subset=["fold"]).groupby("embryo_id")["fold"].nunique()
    if not leakage.empty and int(leakage.max()) != 1:
        raise AssertionError("Embryo leakage detected across folds")
    return result


def build_geometric_candidates(
    graph: GroundTruthGraph,
    radius_um: float,
    topk: int,
) -> set[tuple[int, int]]:
    """Create adjacent-frame candidates from the union of child and parent Top-K."""
    if radius_um <= 0:
        raise ValueError("radius_um must be positive")
    if topk < 1:
        raise ValueError("topk must be at least 1")

    candidates: set[tuple[int, int]] = set()
    unique_times = sorted(int(value) for value in np.unique(graph.times))
    for time in unique_times:
        source_index = np.flatnonzero(graph.times == time)
        target_index = np.flatnonzero(graph.times == time + 1)
        if len(source_index) == 0 or len(target_index) == 0:
            continue

        source_xyz = graph.coordinates_zyx[source_index] * VOXEL_SIZE_UM
        target_xyz = graph.coordinates_zyx[target_index] * VOXEL_SIZE_UM
        delta = source_xyz[:, None, :] - target_xyz[None, :, :]
        distance = np.linalg.norm(delta, axis=-1)
        allowed = distance <= float(radius_um)

        for local_source in range(len(source_index)):
            options = np.flatnonzero(allowed[local_source])
            if len(options):
                order = options[np.argsort(distance[local_source, options])[:topk]]
                source_id = int(graph.node_ids[source_index[local_source]])
                candidates.update(
                    (source_id, int(graph.node_ids[target_index[target]]))
                    for target in order.tolist()
                )

        for local_target in range(len(target_index)):
            options = np.flatnonzero(allowed[:, local_target])
            if len(options):
                order = options[np.argsort(distance[options, local_target])[:topk]]
                target_id = int(graph.node_ids[target_index[local_target]])
                candidates.update(
                    (int(graph.node_ids[source_index[source]]), target_id)
                    for source in order.tolist()
                )
    return candidates


def known_adjacent_edges(graph: GroundTruthGraph) -> set[tuple[int, int]]:
    node_time = {
        int(node_id): int(time)
        for node_id, time in zip(graph.node_ids.tolist(), graph.times.tolist())
    }
    return {
        (int(source), int(target))
        for source, target in graph.edges.tolist()
        if int(source) in node_time
        and int(target) in node_time
        and node_time[int(target)] - node_time[int(source)] == 1
    }


def division_sources(edges: Iterable[tuple[int, int]]) -> dict[int, set[int]]:
    children: dict[int, set[int]] = {}
    for source, target in edges:
        children.setdefault(int(source), set()).add(int(target))
    return {source: values for source, values in children.items() if len(values) >= 2}


def geometric_coverage_sweep(
    records: Sequence[SampleRecord],
    radii_um: Sequence[float] = (7.0, 10.0, 12.0, 15.0),
    topk_values: Sequence[int] = (4, 8, 16),
    max_samples: int | None = None,
) -> pd.DataFrame:
    """Micro-average known-edge and known-division candidate coverage."""
    selected = list(records[:max_samples] if max_samples is not None else records)
    keys = [(float(radius), int(topk)) for radius in radii_um for topk in topk_values]
    totals = {
        key: {
            "samples": 0,
            "candidate_edges": 0,
            "known_edges": 0,
            "covered_edges": 0,
            "known_divisions": 0,
            "covered_divisions": 0,
        }
        for key in keys
    }

    for index, record in enumerate(selected, start=1):
        if record.gt_path is None:
            continue
        graph = read_ground_truth(record.gt_path)
        known_edges = known_adjacent_edges(graph)
        divisions = division_sources(known_edges)
        for key in keys:
            candidates = build_geometric_candidates(graph, *key)
            covered = known_edges.intersection(candidates)
            covered_divisions = sum(
                all((source, child) in candidates for child in children)
                for source, children in divisions.items()
            )
            bucket = totals[key]
            bucket["samples"] += 1
            bucket["candidate_edges"] += len(candidates)
            bucket["known_edges"] += len(known_edges)
            bucket["covered_edges"] += len(covered)
            bucket["known_divisions"] += len(divisions)
            bucket["covered_divisions"] += covered_divisions
        if index == 1 or index % 10 == 0 or index == len(selected):
            print(f"Geometry sweep {index}/{len(selected)} samples")

    rows: list[dict[str, object]] = []
    for (radius, topk), values in totals.items():
        known_edges = int(values["known_edges"])
        known_divisions = int(values["known_divisions"])
        rows.append(
            {
                "radius_um": radius,
                "topk": topk,
                **values,
                "known_edge_recall": (
                    values["covered_edges"] / known_edges if known_edges else math.nan
                ),
                "known_division_pair_recall": (
                    values["covered_divisions"] / known_divisions
                    if known_divisions
                    else math.nan
                ),
                "candidates_per_known_edge": (
                    values["candidate_edges"] / known_edges if known_edges else math.nan
                ),
            }
        )
    return pd.DataFrame(rows).sort_values(["radius_um", "topk"]).reset_index(drop=True)


def build_stage0_summary(
    root: Path,
    manifest: pd.DataFrame,
    geometry: pd.DataFrame,
    config: dict[str, object],
) -> dict[str, object]:
    valid = manifest[manifest["audit_error"].fillna("") == ""]
    best_row: dict[str, object] | None = None
    if not geometry.empty:
        ranked = geometry.sort_values(
            ["known_division_pair_recall", "known_edge_recall", "candidate_edges"],
            ascending=[False, False, True],
        )
        best_row = ranked.iloc[0].to_dict()

    return {
        "competition_root": str(root),
        "sample_count": int(len(manifest)),
        "successful_audits": int(len(valid)),
        "audit_failures": int(len(manifest) - len(valid)),
        "embryo_count": int(valid["embryo_id"].nunique()),
        "actual_fold_count": (
            int(valid["fold"].nunique()) if "fold" in valid.columns else 0
        ),
        "gt_nodes": int(valid["gt_nodes"].fillna(0).sum()) if len(valid) else 0,
        "gt_edges": int(valid["gt_edges"].fillna(0).sum()) if len(valid) else 0,
        "gt_divisions": int(valid["gt_divisions"].fillna(0).sum()) if len(valid) else 0,
        "recommended_geometry_by_coverage": best_row,
        "config": config,
    }


def write_json(path: str | Path, value: object) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, default=str)
        handle.write("\n")
