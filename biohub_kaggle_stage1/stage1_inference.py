"""Inference and graph-cache construction for Biohub Stage 1.

This module intentionally reuses the public support pack's learned model and
checkpoint. It adds the missing experiment boundary around that model:

1. detect nodes from adjacent two-frame image windows;
2. keep learned node and pairwise edge features;
3. build a physical-distance candidate graph;
4. match detections to sparse GT with the official 7 um rule; and
5. save labels suitable for behavioral cloning and later PPO training.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from biohub_kaggle_stage0.stage0_core import GroundTruthGraph, read_ground_truth
    from biohub_kaggle_stage1.stage1_core import (
        CANDIDATE_RADIUS_UM,
        CANDIDATE_TOPK,
        CandidateTable,
        MATCH_RADIUS_UM,
        VOXEL_SIZE_UM_ZYX,
        build_geometric_candidates,
        compute_cache_audit,
        label_candidates_from_sparse_gt,
        match_detections_by_time,
        save_graph_cache,
    )
except ModuleNotFoundError:
    # Standalone Kaggle notebooks execute Stage 0 and Stage 1 definitions in
    # earlier cells, so those symbols already exist without an installed package.
    pass


POS_EMBED_DIM = 8
DEFAULT_AXIAL_PROFILE_OFFSETS = tuple(range(-4, 5))
DEFAULT_WEIGHT_RELATIVE_PATH = Path(
    "weights/unet_transformer/split_0/edge_predictor_best.pth"
)


@dataclass(frozen=True)
class InferenceConfig:
    """Parameters that define a reproducible Stage 1 cache."""

    detection_threshold: float = 0.99
    detection_tta: bool = True
    pool_kernel_um: float = 3.0
    candidate_radius_um: float = CANDIDATE_RADIUS_UM
    candidate_topk: int = CANDIDATE_TOPK
    match_radius_um: float = MATCH_RADIUS_UM
    start_frame: int = 0
    max_frames: int | None = None
    verify_weight_sha256: bool = True

    def __post_init__(self) -> None:
        if not 0.0 < self.detection_threshold < 1.0:
            raise ValueError("detection_threshold must be between zero and one")
        if self.pool_kernel_um <= 0:
            raise ValueError("pool_kernel_um must be positive")
        if self.candidate_radius_um <= 0:
            raise ValueError("candidate_radius_um must be positive")
        if self.candidate_topk < 1:
            raise ValueError("candidate_topk must be at least one")
        if self.match_radius_um <= 0:
            raise ValueError("match_radius_um must be positive")
        if self.start_frame < 0:
            raise ValueError("start_frame must be non-negative")
        if self.max_frames is not None and self.max_frames < 2:
            raise ValueError("max_frames must be at least two")


def find_support_root(explicit: str | Path | None = None) -> Path:
    """Find the mounted public support pack without scanning image volumes."""

    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(Path(explicit))
    env_root = os.environ.get("BIOHUB_SUPPORT_ROOT")
    if env_root:
        candidates.append(Path(env_root))

    kaggle_input = Path("/kaggle/input")
    if kaggle_input.is_dir():
        candidates.extend(path for path in kaggle_input.iterdir() if path.is_dir())
        # Kaggle's current resource mount uses
        # /kaggle/input/datasets/<owner>/<slug>/versions/<version>.
        candidates.extend(
            path
            for pattern in ("datasets/*/*", "datasets/*/*/versions/*")
            for path in kaggle_input.glob(pattern)
            if path.is_dir()
        )

    module_path = globals().get("__file__")
    if module_path:
        workspace_root = Path(module_path).resolve().parents[1]
        candidates.append(workspace_root / "references" / "biohub-support-pack-core")

    checked: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        key = str(candidate.resolve()) if candidate.exists() else str(candidate)
        if key in seen:
            continue
        seen.add(key)
        checked.append(candidate)
        if (
            (candidate / "ARTIFACT_MANIFEST.json").is_file()
            and (candidate / DEFAULT_WEIGHT_RELATIVE_PATH).is_file()
            and (candidate / "repo" / "src" / "biohub_tracking" / "models").is_dir()
        ):
            return candidate.resolve()

    rendered = "\n".join(f"  - {path}" for path in checked)
    raise FileNotFoundError("Could not find the Biohub support pack. Checked:\n" + rendered)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _import_support_models(support_root: Path) -> tuple[type[nn.Module], type[nn.Module]]:
    source_root = support_root / "repo" / "src"
    source_text = str(source_root)
    if source_text not in sys.path:
        sys.path.insert(0, source_text)
    from biohub_tracking.models import SimpleNodeTransformer, TemporalUNet3D

    return TemporalUNet3D, SimpleNodeTransformer


class UNetNodeTransformer(nn.Module):
    """Checkpoint-compatible wrapper copied from the public training source."""

    def __init__(
        self,
        temporal_unet_class: type[nn.Module],
        node_transformer_class: type[nn.Module],
        *,
        unet_out_channels: int,
        unet_layers: list[int],
    ) -> None:
        super().__init__()
        self.unet_out_channels = int(unet_out_channels)
        self.unet = temporal_unet_class(
            in_channels=1,
            out_channels=self.unet_out_channels,
            layers=unet_layers,
        )
        self.detect_head = nn.Conv3d(self.unet_out_channels, 1, kernel_size=1)
        self.transformer = node_transformer_class(
            feat_dim=self.unet_out_channels + 4 * POS_EMBED_DIM,
            hidden_dim=128,
            n_heads=4,
            n_blocks=4,
            dropout=0.3,
        )

    def encode(self, images: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        unet_output = self.unet(images.unsqueeze(2))
        detection_logits = [
            self.detect_head(unet_output[:, index])
            for index in range(unet_output.shape[1])
        ]
        return unet_output, detection_logits

    @staticmethod
    def index_features(
        feature_map: torch.Tensor,
        coordinates: torch.Tensor,
    ) -> torch.Tensor:
        """Index one feature map at integer downsampled Z/Y/X coordinates."""

        spatial = feature_map.shape[2:]
        z = coordinates[:, 0].long().clamp(0, spatial[0] - 1)
        y = coordinates[:, 1].long().clamp(0, spatial[1] - 1)
        x = coordinates[:, 2].long().clamp(0, spatial[2] - 1)
        return feature_map[0, :, z, y, x].T

    def predict_edges(
        self,
        source_features: torch.Tensor,
        target_features: torch.Tensor,
        source_coordinates: torch.Tensor,
        target_coordinates: torch.Tensor,
        source_position: torch.Tensor,
        target_position: torch.Tensor,
    ) -> torch.Tensor:
        source = torch.cat((source_features, source_position), dim=-1)
        target = torch.cat((target_features, target_position), dim=-1)
        return self.transformer(
            source,
            target,
            source_coordinates,
            target_coordinates,
        )


def load_support_model(
    support_root: str | Path,
    device: torch.device,
    *,
    verify_sha256: bool = True,
) -> tuple[UNetNodeTransformer, dict[str, Any]]:
    """Reconstruct the public model, verify its checkpoint, and load weights."""

    root = Path(support_root)
    manifest = json.loads((root / "ARTIFACT_MANIFEST.json").read_text(encoding="utf-8"))
    model_manifest = manifest.get("models", {}).get("unet_transformer", manifest["model"])
    weight_path = root / model_manifest["weight_path"]
    expected_sha = str(model_manifest["weight_sha256"]).lower()
    actual_sha = _sha256(weight_path) if verify_sha256 else expected_sha
    if actual_sha != expected_sha:
        raise ValueError(
            f"Checkpoint SHA256 mismatch: expected {expected_sha}, got {actual_sha}"
        )

    config_path = weight_path.parent / "config.json"
    config = dict(model_manifest.get("config", {}))
    if config_path.is_file():
        config.update(json.loads(config_path.read_text(encoding="utf-8")))
    temporal_unet, node_transformer = _import_support_models(root)
    model = UNetNodeTransformer(
        temporal_unet,
        node_transformer,
        unet_out_channels=int(config.get("unet_out_channels", 32)),
        unet_layers=[int(value) for value in config.get("unet_layers", [32, 64, 128])],
    )
    try:
        state = torch.load(weight_path, map_location=device, weights_only=True)
    except TypeError:
        state = torch.load(weight_path, map_location=device)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()

    resolved = {
        **config,
        "weight_path": str(weight_path),
        "weight_sha256": actual_sha,
        "support_root": str(root.resolve()),
    }
    return model, resolved


def extract_position_features(
    coordinates_tzyx: np.ndarray,
    image_shape_tzyx: tuple[int, int, int, int],
) -> np.ndarray:
    """Reproduce the public model's 32-dimensional sinusoidal embedding."""

    coordinates = np.asarray(coordinates_tzyx, dtype=np.float32)
    if coordinates.ndim != 2 or coordinates.shape[1] != 4:
        raise ValueError("coordinates_tzyx must have shape (N, 4)")
    frequencies = 2.0 ** np.arange(POS_EMBED_DIM // 2, dtype=np.float32)
    embeddings: list[np.ndarray] = []
    for values, size in zip(coordinates.T, image_shape_tzyx):
        angles = (values / max(int(size), 1))[:, None] * frequencies[None, :] * np.pi
        embeddings.extend((np.sin(angles), np.cos(angles)))
    return np.concatenate(embeddings, axis=1).astype(np.float32, copy=False)


def pool_kernel_from_um(
    distance_um: float,
    voxel_size_um_zyx: np.ndarray,
) -> tuple[int, int, int]:
    """Convert a physical NMS diameter to an odd kernel on each image axis."""

    result: list[int] = []
    for voxel_size in np.asarray(voxel_size_um_zyx, dtype=np.float64):
        width = max(1, round(float(distance_um) / float(voxel_size)))
        if width % 2 == 0:
            width += 1
        result.append(int(width))
    return tuple(result)  # type: ignore[return-value]


def detect_local_peaks(
    logits: torch.Tensor,
    *,
    threshold: float,
    pool_kernel: tuple[int, int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Return integer downsampled coordinates and probabilities for local peaks."""

    if logits.ndim == 4 and logits.shape[0] == 1:
        logits = logits[0]
    if logits.ndim != 3:
        raise ValueError(f"Expected detection logits with shape (Z,Y,X), got {logits.shape}")
    volume = logits[None, None]
    padding = tuple(width // 2 for width in pool_kernel)
    pooled = F.max_pool3d(volume, pool_kernel, stride=1, padding=padding)
    probabilities = torch.sigmoid(volume)
    peaks = (volume == pooled) & (probabilities > float(threshold))
    coordinates = torch.nonzero(peaks[0, 0], as_tuple=False)
    if len(coordinates) == 0:
        return np.empty((0, 3), np.float32), np.empty(0, np.float32)
    scores = probabilities[0, 0][tuple(coordinates.T)]
    return (
        coordinates.detach().cpu().numpy().astype(np.float32, copy=False),
        scores.detach().cpu().numpy().astype(np.float32, copy=False),
    )


def sample_axial_logit_profiles(
    logits: torch.Tensor,
    coordinates_zyx: np.ndarray,
    *,
    offsets: tuple[int, ...] = DEFAULT_AXIAL_PROFILE_OFFSETS,
) -> np.ndarray:
    """Sample raw detector logits around every local peak along the Z axis."""

    if logits.ndim == 4 and logits.shape[0] == 1:
        logits = logits[0]
    if logits.ndim != 3:
        raise ValueError(f"Expected detection logits with shape (Z,Y,X), got {logits.shape}")
    coordinates = np.asarray(coordinates_zyx, dtype=np.int64)
    if coordinates.size == 0:
        return np.empty((0, len(offsets)), dtype=np.float32)
    if coordinates.ndim != 2 or coordinates.shape[1] != 3:
        raise ValueError("coordinates_zyx must have shape (N, 3)")
    if not offsets or 0 not in offsets or len(set(offsets)) != len(offsets):
        raise ValueError("offsets must be unique, non-empty, and include zero")

    coordinate_tensor = torch.as_tensor(coordinates, dtype=torch.long, device=logits.device)
    offset_tensor = torch.as_tensor(offsets, dtype=torch.long, device=logits.device)
    z = (coordinate_tensor[:, 0, None] + offset_tensor[None, :]).clamp(
        0, logits.shape[0] - 1
    )
    y = coordinate_tensor[:, 1, None].expand_as(z).clamp(0, logits.shape[1] - 1)
    x = coordinate_tensor[:, 2, None].expand_as(z).clamp(0, logits.shape[2] - 1)
    return (
        logits[z, y, x]
        .detach()
        .cpu()
        .numpy()
        .astype(np.float32, copy=False)
    )


def _find_nested_number(value: object, key: str) -> float | None:
    if isinstance(value, dict):
        if key in value:
            try:
                return float(value[key])
            except (TypeError, ValueError):
                pass
        for child in value.values():
            found = _find_nested_number(child, key)
            if found is not None:
                return found
    if isinstance(value, list):
        for child in value:
            found = _find_nested_number(child, key)
            if found is not None:
                return found
    return None


def _open_image(image_path: str | Path) -> tuple[Any, float, float]:
    import zarr

    root = zarr.open_group(str(image_path), mode="r")
    image = root["0"]
    attrs = dict(root.attrs)
    q_low = _find_nested_number(attrs, "0.001")
    q_high = _find_nested_number(attrs, "0.999")
    if q_low is None or q_high is None:
        raise ValueError(f"Missing image quantiles 0.001/0.999 in {image_path}")
    if q_high <= q_low:
        raise ValueError(f"Invalid image quantiles in {image_path}: {q_low}, {q_high}")
    return image, q_low, q_high


def _load_frame(image: Any, time: int, downsample: tuple[int, int, int]) -> torch.Tensor:
    dz, dy, dx = downsample
    raw = np.asarray(image[time, ::dz, ::dy, ::dx], dtype=np.float32)
    return torch.from_numpy(raw)


def _restrict_ground_truth_window(
    graph: GroundTruthGraph,
    frame_start: int,
    frame_stop: int,
) -> GroundTruthGraph:
    """Restrict sparse GT to the half-open absolute-time window [start, stop)."""

    if frame_start < 0 or frame_stop <= frame_start:
        raise ValueError("Ground-truth window must satisfy 0 <= start < stop")
    times = np.asarray(graph.times)
    node_mask = (times >= int(frame_start)) & (times < int(frame_stop))
    node_ids = np.asarray(graph.node_ids)[node_mask]
    allowed = set(int(value) for value in node_ids.tolist())
    edges = np.asarray(
        [edge for edge in np.asarray(graph.edges).tolist() if edge[0] in allowed and edge[1] in allowed],
        dtype=np.int64,
    )
    if edges.size == 0:
        edges = np.empty((0, 2), dtype=np.int64)
    return GroundTruthGraph(
        node_ids=node_ids.astype(np.int64, copy=False),
        times=np.asarray(graph.times)[node_mask].astype(np.int64, copy=False),
        coordinates_zyx=np.asarray(graph.coordinates_zyx)[node_mask].astype(
            np.float64, copy=False
        ),
        edges=edges.reshape(-1, 2),
        estimated_number_of_nodes=float(graph.estimated_number_of_nodes),
    )


def _restrict_ground_truth(graph: GroundTruthGraph, frame_count: int) -> GroundTruthGraph:
    """Backward-compatible prefix restriction used by Stage 1A/1B callers."""

    return _restrict_ground_truth_window(graph, 0, int(frame_count))


def adjacent_division_events(graph: GroundTruthGraph) -> list[dict[str, Any]]:
    """Return GT nodes with at least two children in the immediately next frame."""

    time_by_id = {
        int(node_id): int(time)
        for node_id, time in zip(
            np.asarray(graph.node_ids).tolist(), np.asarray(graph.times).tolist()
        )
    }
    adjacent_children: dict[int, set[int]] = {}
    for source, target in np.asarray(graph.edges, dtype=np.int64).reshape(-1, 2):
        source_id = int(source)
        target_id = int(target)
        source_time = time_by_id.get(source_id)
        target_time = time_by_id.get(target_id)
        if source_time is None or target_time != source_time + 1:
            continue
        adjacent_children.setdefault(source_id, set()).add(target_id)

    events: list[dict[str, Any]] = []
    for source_id, children in adjacent_children.items():
        if len(children) < 2:
            continue
        child_ids = sorted(children)
        events.append(
            {
                "source_id": source_id,
                "source_time": time_by_id[source_id],
                "child_count": len(child_ids),
                "child_ids": child_ids,
            }
        )
    return sorted(events, key=lambda row: (row["source_time"], row["source_id"]))


@torch.inference_mode()
def infer_detection_arrays(
    model: UNetNodeTransformer,
    image_path: str | Path,
    device: torch.device,
    config: InferenceConfig,
    *,
    downsample: tuple[int, int, int] = (1, 4, 4),
    voxel_size_um_zyx: np.ndarray = VOXEL_SIZE_UM_ZYX,
    axial_profile_offsets: tuple[int, ...] = DEFAULT_AXIAL_PROFILE_OFFSETS,
) -> dict[str, np.ndarray]:
    """Run one detector pass and retain peaks above the configured floor.

    This deliberately skips node-feature extraction and the dense pairwise
    transformer. Threshold sweeps can therefore reuse the same local maxima,
    while rebuilding the geometric candidate graph exactly at each threshold.
    """

    image, q_low, q_high = _open_image(image_path)
    full_frame_count = int(image.shape[0])
    frame_start = int(config.start_frame)
    requested_frames = config.max_frames or (full_frame_count - frame_start)
    frame_stop = min(full_frame_count, frame_start + requested_frames)
    frame_count = frame_stop - frame_start
    if frame_count < 2:
        raise ValueError(
            f"At least two image frames are required from start_frame={frame_start}"
        )

    downsample_array = np.asarray(downsample, dtype=np.float32)
    effective_voxel_size = np.asarray(voxel_size_um_zyx) * downsample_array
    pool_kernel = pool_kernel_from_um(config.pool_kernel_um, effective_voxel_size)

    node_times: list[int] = []
    node_coordinates: list[np.ndarray] = []
    node_scores: list[float] = []
    node_axial_profiles: list[np.ndarray] = []
    detected_frames: set[int] = set()
    target_shape: tuple[int, int, int] | None = None
    tta_flips = ((-1,), (-2,), (-2, -1))

    for time in range(frame_start, frame_stop - 1):
        frames = torch.stack(
            [_load_frame(image, current, downsample) for current in (time, time + 1)]
        )
        if target_shape is None:
            target_shape = tuple(int(value) for value in frames.shape[1:])
        elif tuple(frames.shape[1:]) != target_shape:
            frames = F.interpolate(
                frames[:, None], size=target_shape, mode="trilinear", align_corners=False
            )[:, 0]
        frames = ((frames - q_low) / (q_high - q_low + 1e-6)).clamp(min=0.0)
        frames = frames.unsqueeze(0).to(device)

        unet_output, detection_logits = model.encode(frames)
        if config.detection_tta:
            for flip_dimensions in tta_flips:
                _, flipped_logits = model.encode(frames.flip(flip_dimensions))
                for local_time in range(2):
                    detection_logits[local_time] += flipped_logits[local_time].flip(
                        flip_dimensions
                    )
            detection_logits = [value / 4.0 for value in detection_logits]

        for local_time, absolute_time in enumerate((time, time + 1)):
            if absolute_time in detected_frames:
                continue
            downsampled_coordinates, scores = detect_local_peaks(
                detection_logits[local_time][0, 0],
                threshold=config.detection_threshold,
                pool_kernel=pool_kernel,
            )
            original_coordinates = downsampled_coordinates * downsample_array[None, :]
            node_times.extend([absolute_time] * len(original_coordinates))
            node_coordinates.extend(original_coordinates)
            node_scores.extend(float(value) for value in scores)
            node_axial_profiles.extend(
                sample_axial_logit_profiles(
                    detection_logits[local_time][0, 0],
                    downsampled_coordinates,
                    offsets=axial_profile_offsets,
                )
            )
            detected_frames.add(absolute_time)

        del frames, unet_output, detection_logits

    return {
        "frame_start": np.asarray(frame_start, dtype=np.int32),
        "frame_stop": np.asarray(frame_stop, dtype=np.int32),
        "frame_count": np.asarray(frame_count, dtype=np.int32),
        "node_t": np.asarray(node_times, dtype=np.int16),
        "node_zyx": np.asarray(node_coordinates, dtype=np.float32).reshape(-1, 3),
        "node_score": np.asarray(node_scores, dtype=np.float32),
        "node_axial_profile_logits": np.asarray(
            node_axial_profiles,
            dtype=np.float32,
        ).reshape(-1, len(axial_profile_offsets)),
        "node_axial_profile_offsets": np.asarray(
            axial_profile_offsets,
            dtype=np.int8,
        ),
    }


def audit_detection_thresholds(
    detection_arrays: dict[str, np.ndarray],
    graph: GroundTruthGraph,
    thresholds: tuple[float, ...] | list[float],
    config: InferenceConfig,
    *,
    voxel_size_um_zyx: np.ndarray = VOXEL_SIZE_UM_ZYX,
) -> list[dict[str, int | float]]:
    """Rebuild and audit the candidate graph at every detector threshold."""

    normalized_thresholds = sorted({float(value) for value in thresholds})
    if not normalized_thresholds:
        raise ValueError("At least one detection threshold is required")
    if normalized_thresholds[0] < config.detection_threshold - 1e-8:
        raise ValueError("Thresholds cannot be below the detector inference floor")
    if normalized_thresholds[0] <= 0.0 or normalized_thresholds[-1] >= 1.0:
        raise ValueError("Detection thresholds must be between zero and one")

    frame_count = int(np.asarray(detection_arrays["frame_count"]).item())
    frame_start = int(np.asarray(detection_arrays.get("frame_start", 0)).item())
    frame_stop = int(
        np.asarray(detection_arrays.get("frame_stop", frame_start + frame_count)).item()
    )
    node_t = np.asarray(detection_arrays["node_t"], dtype=np.int16).reshape(-1)
    node_zyx = np.asarray(detection_arrays["node_zyx"], dtype=np.float32).reshape(-1, 3)
    node_score = np.asarray(detection_arrays["node_score"], dtype=np.float32).reshape(-1)
    if not (len(node_t) == len(node_zyx) == len(node_score)):
        raise ValueError("Detection arrays have inconsistent node counts")

    restricted_graph = _restrict_ground_truth_window(graph, frame_start, frame_stop)
    rows: list[dict[str, int | float]] = []
    for threshold in normalized_thresholds:
        keep = node_score > threshold
        selected_t = node_t[keep]
        selected_zyx = node_zyx[keep]
        matched_ids, _ = match_detections_by_time(
            selected_t,
            selected_zyx,
            restricted_graph.node_ids,
            restricted_graph.times,
            restricted_graph.coordinates_zyx,
            voxel_size_um_zyx=voxel_size_um_zyx,
            max_distance_um=config.match_radius_um,
        )
        candidates = build_geometric_candidates(
            selected_t,
            selected_zyx,
            radius_um=config.candidate_radius_um,
            topk=config.candidate_topk,
            voxel_size_um_zyx=voxel_size_um_zyx,
        )
        audit = compute_cache_audit(
            candidates,
            matched_ids,
            restricted_graph.node_ids,
            restricted_graph.times,
            restricted_graph.edges,
        )
        audit.update(
            detection_threshold=float(threshold),
            frames=int(frame_count),
            frame_start=int(frame_start),
            frame_stop=int(frame_stop),
            nodes_per_frame=float(len(selected_t) / frame_count),
            candidate_edges_per_transition=float(
                len(candidates) / max(frame_count - 1, 1)
            ),
        )
        rows.append(audit)
    return rows


def select_highest_full_coverage_threshold(
    rows: list[dict[str, int | float]],
) -> float | None:
    """Select the highest threshold with full node, edge, and division coverage."""

    eligible = [
        float(row["detection_threshold"])
        for row in rows
        if int(row["matched_gt_nodes"]) == int(row["gt_nodes"])
        and int(row["covered_gt_edges"]) == int(row["gt_adjacent_edges"])
        and int(row["recoverable_gt_edges"]) == int(row["gt_adjacent_edges"])
        and int(row["covered_gt_divisions"]) == int(row["gt_divisions"])
        and int(row["recoverable_gt_divisions"]) == int(row["gt_divisions"])
    ]
    return max(eligible) if eligible else None


def diagnose_unmatched_ground_truth(
    detection_arrays: dict[str, np.ndarray],
    graph: GroundTruthGraph,
    threshold: float,
    config: InferenceConfig,
    *,
    voxel_size_um_zyx: np.ndarray = VOXEL_SIZE_UM_ZYX,
) -> list[dict[str, int | float | str]]:
    """Explain every unmatched GT node using detector peaks retained at the floor."""

    threshold = float(threshold)
    if threshold < config.detection_threshold - 1e-8:
        raise ValueError("Diagnostic threshold cannot be below the inference floor")

    frame_count = int(np.asarray(detection_arrays["frame_count"]).item())
    frame_start = int(np.asarray(detection_arrays.get("frame_start", 0)).item())
    frame_stop = int(
        np.asarray(detection_arrays.get("frame_stop", frame_start + frame_count)).item()
    )
    restricted_graph = _restrict_ground_truth_window(graph, frame_start, frame_stop)

    node_t = np.asarray(detection_arrays["node_t"], dtype=np.int64).reshape(-1)
    node_zyx = np.asarray(detection_arrays["node_zyx"], dtype=np.float64).reshape(-1, 3)
    node_score = np.asarray(detection_arrays["node_score"], dtype=np.float64).reshape(-1)
    active = node_score > threshold
    active_matched_ids, _ = match_detections_by_time(
        node_t[active],
        node_zyx[active],
        restricted_graph.node_ids,
        restricted_graph.times,
        restricted_graph.coordinates_zyx,
        voxel_size_um_zyx=voxel_size_um_zyx,
        max_distance_um=config.match_radius_um,
    )
    matched_gt_ids = set(int(value) for value in active_matched_ids if value >= 0)
    voxel_size = np.asarray(voxel_size_um_zyx, dtype=np.float64)

    def nearest_peak(
        candidate_indices: np.ndarray,
        gt_coordinate: np.ndarray,
    ) -> tuple[int | None, float]:
        if not len(candidate_indices):
            return None, float("nan")
        distances = np.linalg.norm(
            (node_zyx[candidate_indices] - gt_coordinate[None, :]) * voxel_size[None, :],
            axis=1,
        )
        local_index = int(np.argmin(distances))
        return int(candidate_indices[local_index]), float(distances[local_index])

    rows: list[dict[str, int | float | str]] = []
    for gt_id, gt_time, gt_coordinate in zip(
        restricted_graph.node_ids,
        restricted_graph.times,
        restricted_graph.coordinates_zyx,
    ):
        gt_id_int = int(gt_id)
        if gt_id_int in matched_gt_ids:
            continue
        same_frame = np.flatnonzero(node_t == int(gt_time))
        active_same_frame = same_frame[active[same_frame]]
        floor_index, floor_distance = nearest_peak(same_frame, gt_coordinate)
        active_index, active_distance = nearest_peak(active_same_frame, gt_coordinate)

        if len(same_frame):
            floor_distances = np.linalg.norm(
                (node_zyx[same_frame] - gt_coordinate[None, :]) * voxel_size[None, :],
                axis=1,
            )
            floor_within = int(np.count_nonzero(floor_distances <= config.match_radius_um))
        else:
            floor_within = 0
        if len(active_same_frame):
            active_distances = np.linalg.norm(
                (node_zyx[active_same_frame] - gt_coordinate[None, :])
                * voxel_size[None, :],
                axis=1,
            )
            active_within = int(np.count_nonzero(active_distances <= config.match_radius_um))
        else:
            active_within = 0

        if active_within:
            diagnosis = "one_to_one_assignment_competition"
        elif floor_within:
            diagnosis = "lower_threshold_can_recover"
        elif np.isfinite(floor_distance) and floor_distance <= config.candidate_radius_um:
            diagnosis = "localization_error_over_7um"
        else:
            diagnosis = "no_floor_peak_near_gt"

        floor_coordinate = (
            node_zyx[floor_index] if floor_index is not None else np.full(3, np.nan)
        )
        active_coordinate = (
            node_zyx[active_index] if active_index is not None else np.full(3, np.nan)
        )
        rows.append(
            {
                "detection_threshold": threshold,
                "gt_id": gt_id_int,
                "time": int(gt_time),
                "gt_z": float(gt_coordinate[0]),
                "gt_y": float(gt_coordinate[1]),
                "gt_x": float(gt_coordinate[2]),
                "floor_nearest_z": float(floor_coordinate[0]),
                "floor_nearest_y": float(floor_coordinate[1]),
                "floor_nearest_x": float(floor_coordinate[2]),
                "floor_nearest_distance_um": floor_distance,
                "floor_nearest_score": (
                    float(node_score[floor_index])
                    if floor_index is not None
                    else float("nan")
                ),
                "floor_peaks_within_7um": floor_within,
                "active_nearest_z": float(active_coordinate[0]),
                "active_nearest_y": float(active_coordinate[1]),
                "active_nearest_x": float(active_coordinate[2]),
                "active_nearest_distance_um": active_distance,
                "active_peaks_within_7um": active_within,
                "diagnosis": diagnosis,
            }
        )
    return rows


@torch.inference_mode()
def infer_graph_arrays(
    model: UNetNodeTransformer,
    image_path: str | Path,
    device: torch.device,
    config: InferenceConfig,
    *,
    downsample: tuple[int, int, int] = (1, 4, 4),
    voxel_size_um_zyx: np.ndarray = VOXEL_SIZE_UM_ZYX,
) -> dict[str, np.ndarray]:
    """Run the two-frame public model and return a whole-video candidate graph."""

    image, q_low, q_high = _open_image(image_path)
    full_frame_count = int(image.shape[0])
    frame_start = int(config.start_frame)
    requested_frames = config.max_frames or (full_frame_count - frame_start)
    frame_stop = min(full_frame_count, frame_start + requested_frames)
    frame_count = frame_stop - frame_start
    if frame_count < 2:
        raise ValueError(
            f"At least two image frames are required from start_frame={frame_start}"
        )

    downsample_array = np.asarray(downsample, dtype=np.float32)
    downsample_tensor = torch.as_tensor(downsample_array, device=device)
    effective_voxel_size = np.asarray(voxel_size_um_zyx) * downsample_array
    pool_kernel = pool_kernel_from_um(config.pool_kernel_um, effective_voxel_size)

    node_times: list[int] = []
    node_coordinates: list[np.ndarray] = []
    node_scores: list[float] = []
    feature_sums: list[np.ndarray] = []
    feature_counts: list[int] = []
    frame_nodes: dict[int, np.ndarray] = {}
    edge_indices: list[np.ndarray] = []
    edge_distances: list[np.ndarray] = []
    edge_tiers: list[np.ndarray] = []
    edge_probabilities: list[np.ndarray] = []

    target_shape: tuple[int, int, int] | None = None
    tta_flips = ((-1,), (-2,), (-2, -1))
    for time in range(frame_start, frame_stop - 1):
        frames = torch.stack(
            [_load_frame(image, current, downsample) for current in (time, time + 1)]
        )
        if target_shape is None:
            target_shape = tuple(int(value) for value in frames.shape[1:])
        elif tuple(frames.shape[1:]) != target_shape:
            frames = F.interpolate(
                frames[:, None], size=target_shape, mode="trilinear", align_corners=False
            )[:, 0]
        frames = ((frames - q_low) / (q_high - q_low + 1e-6)).clamp(min=0.0)
        frames = frames.unsqueeze(0).to(device)

        unet_output, detection_logits = model.encode(frames)
        if config.detection_tta:
            for flip_dimensions in tta_flips:
                _, flipped_logits = model.encode(frames.flip(flip_dimensions))
                for local_time in range(2):
                    detection_logits[local_time] += flipped_logits[local_time].flip(
                        flip_dimensions
                    )
            detection_logits = [value / 4.0 for value in detection_logits]

        for local_time, absolute_time in enumerate((time, time + 1)):
            if absolute_time in frame_nodes:
                continue
            downsampled_coordinates, scores = detect_local_peaks(
                detection_logits[local_time][0, 0],
                threshold=config.detection_threshold,
                pool_kernel=pool_kernel,
            )
            first = len(node_times)
            original_coordinates = downsampled_coordinates * downsample_array[None, :]
            node_times.extend([absolute_time] * len(original_coordinates))
            node_coordinates.extend(original_coordinates)
            node_scores.extend(float(value) for value in scores)
            feature_sums.extend(
                np.zeros(model.unet_out_channels, dtype=np.float32)
                for _ in range(len(original_coordinates))
            )
            feature_counts.extend([0] * len(original_coordinates))
            frame_nodes[absolute_time] = np.arange(
                first, first + len(original_coordinates), dtype=np.int32
            )

        pair_features: list[torch.Tensor] = []
        pair_coordinates_downsampled: list[torch.Tensor] = []
        for local_time, absolute_time in enumerate((time, time + 1)):
            global_indices = frame_nodes[absolute_time]
            if len(global_indices):
                coordinates_original = np.asarray(
                    [node_coordinates[index] for index in global_indices], dtype=np.float32
                )
                coordinates_downsampled = torch.as_tensor(
                    coordinates_original / downsample_array[None, :],
                    dtype=torch.float32,
                    device=device,
                )
                features = model.index_features(
                    unet_output[:, local_time], coordinates_downsampled
                )
                feature_values = features.detach().cpu().numpy()
                for global_index, value in zip(global_indices.tolist(), feature_values):
                    feature_sums[global_index] += value
                    feature_counts[global_index] += 1
            else:
                coordinates_downsampled = torch.empty((0, 3), device=device)
                features = torch.empty(
                    (0, model.unet_out_channels), dtype=unet_output.dtype, device=device
                )
            pair_coordinates_downsampled.append(coordinates_downsampled)
            pair_features.append(features)

        source_indices = frame_nodes[time]
        target_indices = frame_nodes[time + 1]
        if len(source_indices) and len(target_indices):
            source_local_tzyx = np.column_stack(
                (
                    np.zeros(len(source_indices), dtype=np.float32),
                    pair_coordinates_downsampled[0].cpu().numpy(),
                )
            )
            target_local_tzyx = np.column_stack(
                (
                    np.ones(len(target_indices), dtype=np.float32),
                    pair_coordinates_downsampled[1].cpu().numpy(),
                )
            )
            position_shape = (2, *target_shape)
            source_position = torch.as_tensor(
                extract_position_features(source_local_tzyx, position_shape), device=device
            )
            target_position = torch.as_tensor(
                extract_position_features(target_local_tzyx, position_shape), device=device
            )
            logits = model.predict_edges(
                pair_features[0],
                pair_features[1],
                pair_coordinates_downsampled[0] * downsample_tensor,
                pair_coordinates_downsampled[1] * downsample_tensor,
                source_position,
                target_position,
            )
            probability_matrix = torch.softmax(logits, dim=0).detach().cpu().numpy()

            local_times = np.concatenate(
                (np.zeros(len(source_indices), np.int32), np.ones(len(target_indices), np.int32))
            )
            local_coordinates = np.asarray(
                [node_coordinates[index] for index in source_indices]
                + [node_coordinates[index] for index in target_indices],
                dtype=np.float32,
            )
            candidates = build_geometric_candidates(
                local_times,
                local_coordinates,
                radius_um=config.candidate_radius_um,
                topk=config.candidate_topk,
                voxel_size_um_zyx=voxel_size_um_zyx,
            )
            local_source = candidates.source
            local_target = candidates.target - len(source_indices)
            edge_indices.append(
                np.column_stack(
                    (source_indices[local_source], target_indices[local_target])
                ).astype(np.int32, copy=False)
            )
            edge_distances.append(candidates.distance_um)
            edge_tiers.append(candidates.distance_tier)
            edge_probabilities.append(
                probability_matrix[local_source, local_target].astype(np.float32, copy=False)
            )

        del frames, unet_output, detection_logits

    node_feature = np.zeros((len(node_times), model.unet_out_channels), dtype=np.float32)
    for index, (feature_sum, count) in enumerate(zip(feature_sums, feature_counts)):
        if count:
            node_feature[index] = feature_sum / count

    def concatenate_or_empty(values: list[np.ndarray], shape: tuple[int, ...], dtype: Any) -> np.ndarray:
        if values:
            return np.concatenate(values, axis=0).astype(dtype, copy=False)
        return np.empty(shape, dtype=dtype)

    return {
        "frame_start": np.asarray(frame_start, dtype=np.int32),
        "frame_stop": np.asarray(frame_stop, dtype=np.int32),
        "frame_count": np.asarray(frame_count, dtype=np.int32),
        "node_t": np.asarray(node_times, dtype=np.int16),
        "node_zyx": np.asarray(node_coordinates, dtype=np.float32).reshape(-1, 3),
        "node_score": np.asarray(node_scores, dtype=np.float16),
        "node_feature": node_feature.astype(np.float16),
        "edge_index": concatenate_or_empty(edge_indices, (0, 2), np.int32),
        "edge_distance_um": concatenate_or_empty(edge_distances, (0,), np.float16),
        "edge_distance_tier": concatenate_or_empty(edge_tiers, (0,), np.uint8),
        "edge_model_prob": concatenate_or_empty(edge_probabilities, (0,), np.float16),
    }


def attach_ground_truth_labels(
    arrays: dict[str, np.ndarray],
    graph: GroundTruthGraph,
    config: InferenceConfig,
    *,
    voxel_size_um_zyx: np.ndarray = VOXEL_SIZE_UM_ZYX,
) -> tuple[dict[str, np.ndarray], dict[str, int | float]]:
    """Attach official node matches, sparse edge labels, and oracle diagnostics."""

    frame_count = int(np.asarray(arrays.get("frame_count", 0)).item())
    frame_start = int(np.asarray(arrays.get("frame_start", 0)).item())
    if frame_count == 0 and len(arrays["node_t"]):
        frame_start = int(np.min(arrays["node_t"]))
        frame_stop = int(np.max(arrays["node_t"])) + 1
        frame_count = frame_stop - frame_start
    else:
        frame_stop = int(
            np.asarray(arrays.get("frame_stop", frame_start + frame_count)).item()
        )
    restricted_graph = _restrict_ground_truth_window(graph, frame_start, frame_stop)
    matched_ids, matched_distance = match_detections_by_time(
        arrays["node_t"],
        arrays["node_zyx"],
        restricted_graph.node_ids,
        restricted_graph.times,
        restricted_graph.coordinates_zyx,
        voxel_size_um_zyx=voxel_size_um_zyx,
        max_distance_um=config.match_radius_um,
    )
    candidates = CandidateTable(
        source=arrays["edge_index"][:, 0],
        target=arrays["edge_index"][:, 1],
        distance_um=arrays["edge_distance_um"].astype(np.float32),
        distance_tier=arrays["edge_distance_tier"],
    )
    labels, known, _ = label_candidates_from_sparse_gt(
        candidates, matched_ids, restricted_graph.edges
    )
    result = {
        **arrays,
        "node_gt_id": matched_ids.astype(np.int64),
        "node_match_distance_um": matched_distance.astype(np.float16),
        "edge_label": labels,
        "edge_known_mask": known,
    }
    audit = compute_cache_audit(
        candidates,
        matched_ids,
        restricted_graph.node_ids,
        restricted_graph.times,
        restricted_graph.edges,
    )
    return result, audit


def build_sample_cache(
    *,
    model: UNetNodeTransformer,
    image_path: str | Path,
    gt_path: str | Path,
    output_path: str | Path,
    sample_id: str,
    embryo_id: str,
    device: torch.device,
    model_metadata: dict[str, Any],
    config: InferenceConfig,
) -> tuple[Path, dict[str, Any]]:
    """Build, label, validate, and save one Stage 1 sample cache."""

    downsample = tuple(int(value) for value in model_metadata.get("downsample", [1, 4, 4]))
    arrays = infer_graph_arrays(
        model,
        image_path,
        device,
        config,
        downsample=downsample,
    )
    graph = read_ground_truth(gt_path)
    arrays, audit = attach_ground_truth_labels(arrays, graph, config)
    metadata: dict[str, Any] = {
        "schema_version": 1,
        "sample_id": sample_id,
        "embryo_id": embryo_id,
        "coordinate_order": ["z", "y", "x"],
        "coordinate_unit": "original_voxel",
        "voxel_size_um_zyx": VOXEL_SIZE_UM_ZYX.tolist(),
        "official_match_radius_um": config.match_radius_um,
        "candidate_radius_um": config.candidate_radius_um,
        "candidate_topk": config.candidate_topk,
        "inference_config": asdict(config),
        "model": {
            key: value
            for key, value in model_metadata.items()
            if key not in {"weight_path", "support_root"}
        },
        "audit": audit,
    }
    path = save_graph_cache(output_path, arrays, metadata)
    return path, metadata
