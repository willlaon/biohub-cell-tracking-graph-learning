"""Dual-seed association inference and sparse-GT audit for Biohub Stage 2B.

The detector and candidate graph remain fixed to the Stage 1 policy. The
independent seed is evaluated only as a temporal association expert on the
same primary detections. Routing is applied to each complete adjacent-frame
source-by-target logit matrix before probabilities are sampled on the fixed
15 um, bidirectional Top-K candidate graph.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping
import zipfile

import numpy as np
import torch
import torch.nn.functional as F

try:
    from biohub_kaggle_stage1.stage1_core import (
        VOXEL_SIZE_UM_ZYX,
        build_geometric_candidates,
    )
    from biohub_kaggle_stage1.stage1_inference import (
        InferenceConfig,
        UNetNodeTransformer,
        _import_support_models,
        _load_frame,
        _open_image,
        _sha256,
        detect_local_peaks,
        extract_position_features,
        pool_kernel_from_um,
    )
    from biohub_kaggle_stage2.dual_seed_routing import (
        align_secondary_logits,
        route_by_target_confidence,
    )
except ModuleNotFoundError:
    # Standalone Kaggle notebooks execute these source files in earlier cells.
    pass


SECONDARY_WEIGHT_SHA256 = (
    "9bac2fa0dadc4a6fc1899e0caf187f4b553e0a7cd90ba1261a68b35ffe9e305f"
)


@dataclass(frozen=True)
class DualSeedAuditConfig:
    """Parameters held fixed for the Stage 2B association ablation."""

    edge_threshold: float = 0.48
    calibrated_secondary_weight: float = 0.5
    temperature: float = 1.0

    def __post_init__(self) -> None:
        if not 0.0 < self.edge_threshold < 1.0:
            raise ValueError("edge_threshold must be strictly between zero and one")
        if not 0.0 <= self.calibrated_secondary_weight <= 1.0:
            raise ValueError("calibrated_secondary_weight must be in [0, 1]")
        if self.temperature <= 0.0:
            raise ValueError("temperature must be positive")


def _manifest_model(manifest: Mapping[str, Any]) -> dict[str, Any]:
    models = manifest.get("models", {})
    if isinstance(models, Mapping) and "unet_transformer" in models:
        return dict(models["unet_transformer"])
    model = manifest.get("model")
    if isinstance(model, Mapping):
        return dict(model)
    raise KeyError("Artifact manifest does not describe a UNet-transformer model")


def discover_artifact_root_by_sha256(
    search_root: str | Path,
    expected_sha256: str = SECONDARY_WEIGHT_SHA256,
) -> Path:
    """Find one mounted model artifact by its immutable checkpoint digest."""

    root = Path(search_root)
    expected = str(expected_sha256).lower()
    matches: list[Path] = []
    for manifest_path in sorted(root.rglob("ARTIFACT_MANIFEST.json")):
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            model_manifest = _manifest_model(manifest)
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if str(model_manifest.get("weight_sha256", "")).lower() == expected:
            matches.append(manifest_path.parent)
    if not matches:
        raise FileNotFoundError(
            f"Could not find model artifact with weight SHA256 {expected} under {root}"
        )
    return matches[0].resolve()


def _materialize_weight_tree(
    artifact_root: Path,
    weight_relative_path: Path,
    output_root: Path,
) -> Path:
    direct = artifact_root / weight_relative_path
    if direct.is_file():
        return direct

    archive_path = artifact_root / "weights.zip"
    if not archive_path.is_file():
        raise FileNotFoundError(
            f"Missing checkpoint and weights.zip: {direct} / {archive_path}"
        )

    destination = output_root / "secondary_seed_weights"
    marker = destination / ".extracted"
    if not marker.is_file():
        destination.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive_path) as archive:
            archive.extractall(destination)
        marker.write_text("ok\n", encoding="ascii")

    relative_without_weights = weight_relative_path
    if weight_relative_path.parts and weight_relative_path.parts[0] == "weights":
        relative_without_weights = Path(*weight_relative_path.parts[1:])
    candidates = (
        destination / weight_relative_path,
        destination / relative_without_weights,
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    rendered = "\n".join(f"  - {candidate}" for candidate in candidates)
    raise FileNotFoundError("Extracted checkpoint was not found at:\n" + rendered)


def load_independent_seed_model(
    artifact_root: str | Path,
    architecture_support_root: str | Path,
    device: torch.device,
    *,
    expected_sha256: str = SECONDARY_WEIGHT_SHA256,
    materialize_root: str | Path = "/kaggle/working",
) -> tuple[UNetNodeTransformer, dict[str, Any]]:
    """Load the independent checkpoint with the primary support-pack code."""

    root = Path(artifact_root)
    manifest = json.loads(
        (root / "ARTIFACT_MANIFEST.json").read_text(encoding="utf-8")
    )
    model_manifest = _manifest_model(manifest)
    manifest_sha = str(model_manifest["weight_sha256"]).lower()
    expected = str(expected_sha256).lower()
    if manifest_sha != expected:
        raise ValueError(
            f"Secondary manifest SHA256 mismatch: expected {expected}, got {manifest_sha}"
        )

    weight_relative_path = Path(model_manifest["weight_path"])
    weight_path = _materialize_weight_tree(
        root,
        weight_relative_path,
        Path(materialize_root),
    )
    actual_sha = _sha256(weight_path)
    if actual_sha != expected:
        raise ValueError(
            f"Secondary checkpoint SHA256 mismatch: expected {expected}, got {actual_sha}"
        )

    config = dict(model_manifest.get("config", {}))
    config_path = weight_path.parent / "config.json"
    if config_path.is_file():
        config.update(json.loads(config_path.read_text(encoding="utf-8")))

    temporal_unet, node_transformer = _import_support_models(
        Path(architecture_support_root)
    )
    model = UNetNodeTransformer(
        temporal_unet,
        node_transformer,
        unet_out_channels=int(config.get("unet_out_channels", 32)),
        unet_layers=[
            int(value) for value in config.get("unet_layers", [32, 64, 128])
        ],
    )
    try:
        state = torch.load(weight_path, map_location=device, weights_only=True)
    except TypeError:
        state = torch.load(weight_path, map_location=device)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()

    return model, {
        **config,
        "artifact_root": str(root.resolve()),
        "weight_path": str(weight_path.resolve()),
        "weight_sha256": actual_sha,
    }


def _dense_logits(value: torch.Tensor) -> np.ndarray:
    tensor = value
    if tensor.ndim == 3 and tensor.shape[0] == 1:
        tensor = tensor[0]
    if tensor.ndim != 2:
        raise ValueError(
            "Expected edge logits with shape (source_count, target_count), "
            f"got {tuple(tensor.shape)}"
        )
    return tensor.detach().float().cpu().numpy()


def _softmax_by_target(logits: np.ndarray) -> np.ndarray:
    matrix = np.asarray(logits, dtype=np.float32)
    shifted = matrix - matrix.max(axis=0, keepdims=True)
    exponential = np.exp(shifted)
    return (exponential / exponential.sum(axis=0, keepdims=True)).astype(
        np.float32
    )


@torch.inference_mode()
def infer_dual_seed_arrays(
    primary_model: UNetNodeTransformer,
    secondary_model: UNetNodeTransformer,
    image_path: str | Path,
    device: torch.device,
    inference_config: InferenceConfig,
    audit_config: DualSeedAuditConfig,
    *,
    downsample: tuple[int, int, int] = (1, 4, 4),
    voxel_size_um_zyx: np.ndarray = VOXEL_SIZE_UM_ZYX,
) -> dict[str, np.ndarray]:
    """Score one fixed primary-detection graph with both temporal experts."""

    if primary_model.unet_out_channels != secondary_model.unet_out_channels:
        raise ValueError("Primary and secondary models have incompatible feature widths")

    image, q_low, q_high = _open_image(image_path)
    full_frame_count = int(image.shape[0])
    frame_start = int(inference_config.start_frame)
    requested_frames = (
        inference_config.max_frames or (full_frame_count - frame_start)
    )
    frame_stop = min(full_frame_count, frame_start + requested_frames)
    frame_count = frame_stop - frame_start
    if frame_count < 2:
        raise ValueError("Dual-seed inference requires at least two image frames")

    downsample_array = np.asarray(downsample, dtype=np.float32)
    downsample_tensor = torch.as_tensor(downsample_array, device=device)
    effective_voxel_size = (
        np.asarray(voxel_size_um_zyx, dtype=np.float32) * downsample_array
    )
    pool_kernel = pool_kernel_from_um(
        inference_config.pool_kernel_um,
        effective_voxel_size,
    )

    node_times: list[int] = []
    node_coordinates: list[np.ndarray] = []
    node_scores: list[float] = []
    primary_feature_sums: list[np.ndarray] = []
    primary_feature_counts: list[int] = []
    frame_nodes: dict[int, np.ndarray] = {}
    edge_indices: list[np.ndarray] = []
    edge_distances: list[np.ndarray] = []
    edge_tiers: list[np.ndarray] = []
    method_probabilities: dict[str, list[np.ndarray]] = {
        "primary": [],
        "secondary": [],
        "calibrated_blend": [],
        "confidence_router": [],
    }
    route_target_indices: list[np.ndarray] = []
    route_secondary_weights: list[np.ndarray] = []
    route_primary_margins: list[np.ndarray] = []
    route_secondary_margins: list[np.ndarray] = []
    route_primary_parents: list[np.ndarray] = []
    route_secondary_parents: list[np.ndarray] = []

    target_shape: tuple[int, int, int] | None = None
    tta_flips = ((-1,), (-2,), (-2, -1))
    for time in range(frame_start, frame_stop - 1):
        frames = torch.stack(
            [
                _load_frame(image, current, downsample)
                for current in (time, time + 1)
            ]
        )
        if target_shape is None:
            target_shape = tuple(int(value) for value in frames.shape[1:])
        elif tuple(frames.shape[1:]) != target_shape:
            frames = F.interpolate(
                frames[:, None],
                size=target_shape,
                mode="trilinear",
                align_corners=False,
            )[:, 0]
        frames = ((frames - q_low) / (q_high - q_low + 1e-6)).clamp(min=0.0)
        frames = frames.unsqueeze(0).to(device)

        primary_output, detection_logits = primary_model.encode(frames)
        if inference_config.detection_tta:
            for flip_dimensions in tta_flips:
                _, flipped_logits = primary_model.encode(
                    frames.flip(flip_dimensions)
                )
                for local_time in range(2):
                    detection_logits[local_time] += flipped_logits[
                        local_time
                    ].flip(flip_dimensions)
            detection_logits = [value / 4.0 for value in detection_logits]

        # V33 uses zero secondary detection weight: the second seed contributes
        # features and edge logits, never additional or shifted node detections.
        secondary_output, secondary_detection_logits = secondary_model.encode(
            frames
        )
        del secondary_detection_logits

        for local_time, absolute_time in enumerate((time, time + 1)):
            if absolute_time in frame_nodes:
                continue
            downsampled_coordinates, scores = detect_local_peaks(
                detection_logits[local_time][0, 0],
                threshold=inference_config.detection_threshold,
                pool_kernel=pool_kernel,
            )
            first = len(node_times)
            original_coordinates = (
                downsampled_coordinates * downsample_array[None, :]
            )
            node_times.extend([absolute_time] * len(original_coordinates))
            node_coordinates.extend(original_coordinates)
            node_scores.extend(float(value) for value in scores)
            primary_feature_sums.extend(
                np.zeros(primary_model.unet_out_channels, dtype=np.float32)
                for _ in range(len(original_coordinates))
            )
            primary_feature_counts.extend([0] * len(original_coordinates))
            frame_nodes[absolute_time] = np.arange(
                first,
                first + len(original_coordinates),
                dtype=np.int32,
            )

        primary_features: list[torch.Tensor] = []
        secondary_features: list[torch.Tensor] = []
        pair_coordinates: list[torch.Tensor] = []
        for local_time, absolute_time in enumerate((time, time + 1)):
            global_indices = frame_nodes[absolute_time]
            if len(global_indices):
                original = np.asarray(
                    [node_coordinates[index] for index in global_indices],
                    dtype=np.float32,
                )
                coordinates = torch.as_tensor(
                    original / downsample_array[None, :],
                    dtype=torch.float32,
                    device=device,
                )
                primary_feature = primary_model.index_features(
                    primary_output[:, local_time],
                    coordinates,
                )
                primary_feature_values = (
                    primary_feature.detach().float().cpu().numpy()
                )
                for global_index, value in zip(
                    global_indices.tolist(),
                    primary_feature_values,
                ):
                    primary_feature_sums[global_index] += value
                    primary_feature_counts[global_index] += 1
                secondary_feature = secondary_model.index_features(
                    secondary_output[:, local_time],
                    coordinates,
                )
            else:
                coordinates = torch.empty((0, 3), device=device)
                primary_feature = torch.empty(
                    (0, primary_model.unet_out_channels),
                    dtype=primary_output.dtype,
                    device=device,
                )
                secondary_feature = torch.empty_like(primary_feature)
            pair_coordinates.append(coordinates)
            primary_features.append(primary_feature)
            secondary_features.append(secondary_feature)

        source_indices = frame_nodes[time]
        target_indices = frame_nodes[time + 1]
        if len(source_indices) and len(target_indices):
            source_local_tzyx = np.column_stack(
                (
                    np.zeros(len(source_indices), dtype=np.float32),
                    pair_coordinates[0].cpu().numpy(),
                )
            )
            target_local_tzyx = np.column_stack(
                (
                    np.ones(len(target_indices), dtype=np.float32),
                    pair_coordinates[1].cpu().numpy(),
                )
            )
            position_shape = (2, *target_shape)
            source_position = torch.as_tensor(
                extract_position_features(
                    source_local_tzyx,
                    position_shape,
                ),
                device=device,
            )
            target_position = torch.as_tensor(
                extract_position_features(
                    target_local_tzyx,
                    position_shape,
                ),
                device=device,
            )

            primary_logits = _dense_logits(
                primary_model.predict_edges(
                    primary_features[0],
                    primary_features[1],
                    pair_coordinates[0] * downsample_tensor,
                    pair_coordinates[1] * downsample_tensor,
                    source_position,
                    target_position,
                )
            )
            secondary_logits = _dense_logits(
                secondary_model.predict_edges(
                    secondary_features[0],
                    secondary_features[1],
                    pair_coordinates[0] * downsample_tensor,
                    pair_coordinates[1] * downsample_tensor,
                    source_position,
                    target_position,
                )
            )
            routing = route_by_target_confidence(
                primary_logits,
                secondary_logits,
                temperature=audit_config.temperature,
            )
            fixed_weight = audit_config.calibrated_secondary_weight
            calibrated_blend_logits = (
                (1.0 - fixed_weight) * primary_logits
                + fixed_weight * routing.secondary_aligned_logits
            )
            dense_probabilities = {
                "primary": _softmax_by_target(primary_logits),
                "secondary": _softmax_by_target(
                    routing.secondary_aligned_logits
                ),
                "calibrated_blend": _softmax_by_target(
                    calibrated_blend_logits
                ),
                "confidence_router": _softmax_by_target(
                    routing.routed_logits
                ),
            }

            local_times = np.concatenate(
                (
                    np.zeros(len(source_indices), np.int32),
                    np.ones(len(target_indices), np.int32),
                )
            )
            local_coordinates = np.asarray(
                [node_coordinates[index] for index in source_indices]
                + [node_coordinates[index] for index in target_indices],
                dtype=np.float32,
            )
            candidates = build_geometric_candidates(
                local_times,
                local_coordinates,
                radius_um=inference_config.candidate_radius_um,
                topk=inference_config.candidate_topk,
                voxel_size_um_zyx=voxel_size_um_zyx,
            )
            local_source = candidates.source
            local_target = candidates.target - len(source_indices)
            edge_indices.append(
                np.column_stack(
                    (
                        source_indices[local_source],
                        target_indices[local_target],
                    )
                ).astype(np.int32, copy=False)
            )
            edge_distances.append(candidates.distance_um)
            edge_tiers.append(candidates.distance_tier)
            for method, probabilities in dense_probabilities.items():
                method_probabilities[method].append(
                    probabilities[local_source, local_target]
                )

            route_target_indices.append(target_indices.astype(np.int32))
            route_secondary_weights.append(routing.secondary_weight)
            route_primary_margins.append(routing.primary_margin)
            route_secondary_margins.append(routing.secondary_margin)
            route_primary_parents.append(
                source_indices[routing.primary_parent_index]
            )
            route_secondary_parents.append(
                source_indices[routing.secondary_parent_index]
            )

        del frames, primary_output, secondary_output, detection_logits

    def concatenate_or_empty(
        values: list[np.ndarray],
        shape: tuple[int, ...],
        dtype: Any,
    ) -> np.ndarray:
        if values:
            return np.concatenate(values, axis=0).astype(dtype, copy=False)
        return np.empty(shape, dtype=dtype)

    node_feature = np.zeros(
        (len(node_times), primary_model.unet_out_channels),
        dtype=np.float32,
    )
    for index, (feature_sum, count) in enumerate(
        zip(primary_feature_sums, primary_feature_counts)
    ):
        if count:
            node_feature[index] = feature_sum / count

    result = {
        "frame_start": np.asarray(frame_start, dtype=np.int32),
        "frame_stop": np.asarray(frame_stop, dtype=np.int32),
        "frame_count": np.asarray(frame_count, dtype=np.int32),
        "node_t": np.asarray(node_times, dtype=np.int16),
        "node_zyx": np.asarray(node_coordinates, dtype=np.float32).reshape(-1, 3),
        "node_score": np.asarray(node_scores, dtype=np.float16),
        "node_feature": node_feature.astype(np.float16),
        "edge_index": concatenate_or_empty(edge_indices, (0, 2), np.int32),
        "edge_distance_um": concatenate_or_empty(
            edge_distances, (0,), np.float16
        ),
        "edge_distance_tier": concatenate_or_empty(
            edge_tiers, (0,), np.uint8
        ),
        "route_target_index": concatenate_or_empty(
            route_target_indices, (0,), np.int32
        ),
        "route_secondary_weight": concatenate_or_empty(
            route_secondary_weights, (0,), np.float16
        ),
        "route_primary_margin": concatenate_or_empty(
            route_primary_margins, (0,), np.float16
        ),
        "route_secondary_margin": concatenate_or_empty(
            route_secondary_margins, (0,), np.float16
        ),
        "route_primary_parent_index": concatenate_or_empty(
            route_primary_parents, (0,), np.int32
        ),
        "route_secondary_parent_index": concatenate_or_empty(
            route_secondary_parents, (0,), np.int32
        ),
    }
    for method, values in method_probabilities.items():
        result[f"edge_{method}_prob"] = concatenate_or_empty(
            values, (0,), np.float16
        )
    # Preserve the Stage 1 compatibility key for label attachment and caches.
    result["edge_model_prob"] = result["edge_confidence_router_prob"]
    return result


def _ratio(numerator: int, denominator: int) -> float:
    return float(numerator / denominator) if denominator else float("nan")


def _candidate_top1_sources(
    edge_index: np.ndarray,
    probabilities: np.ndarray,
) -> dict[int, int]:
    best: dict[int, tuple[float, int]] = {}
    for (source, target), probability in zip(
        np.asarray(edge_index, dtype=np.int64),
        np.asarray(probabilities, dtype=np.float64),
    ):
        previous = best.get(int(target))
        candidate = (float(probability), -int(source))
        if previous is None or candidate > (previous[0], -previous[1]):
            best[int(target)] = (float(probability), int(source))
    return {target: value[1] for target, value in best.items()}


def summarize_dual_seed_audit(
    arrays: Mapping[str, np.ndarray],
    config: DualSeedAuditConfig,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Score four association policies on the sparse-GT-known candidate subset."""

    edge_index = np.asarray(arrays["edge_index"], dtype=np.int64).reshape(-1, 2)
    labels = np.asarray(arrays["edge_label"], dtype=np.int8).reshape(-1)
    known = np.asarray(arrays["edge_known_mask"], dtype=bool).reshape(-1)
    if not (len(edge_index) == len(labels) == len(known)):
        raise ValueError("Edge arrays and sparse-GT labels have inconsistent lengths")

    true_source_by_target: dict[int, int] = {}
    positive_rows = np.flatnonzero(known & (labels == 1))
    for row in positive_rows.tolist():
        source, target = edge_index[row]
        previous = true_source_by_target.setdefault(int(target), int(source))
        if previous != int(source):
            raise ValueError("Sparse GT contains multiple parents for one target")

    division_targets: dict[int, set[int]] = {}
    for target, source in true_source_by_target.items():
        division_targets.setdefault(source, set()).add(target)
    division_targets = {
        source: targets
        for source, targets in division_targets.items()
        if len(targets) >= 2
    }

    method_columns = {
        "primary": "edge_primary_prob",
        "secondary": "edge_secondary_prob",
        "calibrated_blend": "edge_calibrated_blend_prob",
        "confidence_router": "edge_confidence_router_prob",
    }
    rows: list[dict[str, Any]] = []
    top1_by_method: dict[str, dict[int, int]] = {}
    probability_by_method: dict[str, np.ndarray] = {}
    for method, column in method_columns.items():
        probabilities = np.asarray(arrays[column], dtype=np.float64).reshape(-1)
        if len(probabilities) != len(edge_index):
            raise ValueError(f"{column} has an inconsistent length")
        if not np.isfinite(probabilities).all():
            raise ValueError(f"{column} contains non-finite probabilities")
        probability_by_method[method] = probabilities
        selected = probabilities >= config.edge_threshold
        true_positive = int(np.count_nonzero(selected & known & (labels == 1)))
        false_positive = int(np.count_nonzero(selected & known & (labels == 0)))
        false_negative = int(np.count_nonzero(~selected & known & (labels == 1)))

        top1_sources = _candidate_top1_sources(edge_index, probabilities)
        top1_by_method[method] = top1_sources
        correct_targets = sum(
            top1_sources.get(target) == source
            for target, source in true_source_by_target.items()
        )
        threshold_targets = 0
        for target, source in true_source_by_target.items():
            rows_for_edge = np.flatnonzero(
                (edge_index[:, 0] == source) & (edge_index[:, 1] == target)
            )
            if len(rows_for_edge) and np.max(probabilities[rows_for_edge]) >= (
                config.edge_threshold
            ):
                threshold_targets += 1

        division_top1 = 0
        division_threshold = 0
        for source, targets in division_targets.items():
            top1_ok = all(
                top1_sources.get(target) == source for target in targets
            )
            division_top1 += int(top1_ok)
            threshold_ok = top1_ok
            for target in targets:
                rows_for_edge = np.flatnonzero(
                    (edge_index[:, 0] == source)
                    & (edge_index[:, 1] == target)
                )
                threshold_ok = bool(
                    threshold_ok
                    and len(rows_for_edge)
                    and np.max(probabilities[rows_for_edge])
                    >= config.edge_threshold
                )
            division_threshold += int(threshold_ok)

        rows.append(
            {
                "method": method,
                "known_edges": int(np.count_nonzero(known)),
                "known_positive_edges": int(len(positive_rows)),
                "selected_known_edges": int(np.count_nonzero(selected & known)),
                "true_positive": true_positive,
                "false_positive": false_positive,
                "false_negative": false_negative,
                "known_edge_precision": _ratio(
                    true_positive, true_positive + false_positive
                ),
                "known_edge_recall": _ratio(
                    true_positive, true_positive + false_negative
                ),
                "known_edge_jaccard": _ratio(
                    true_positive,
                    true_positive + false_positive + false_negative,
                ),
                "recoverable_parent_targets": int(len(true_source_by_target)),
                "top1_correct_targets": int(correct_targets),
                "target_top1_accuracy": _ratio(
                    correct_targets, len(true_source_by_target)
                ),
                "threshold_recalled_targets": int(threshold_targets),
                "target_edge_recall_at_threshold": _ratio(
                    threshold_targets, len(true_source_by_target)
                ),
                "recoverable_division_pairs": int(len(division_targets)),
                "top1_correct_division_pairs": int(division_top1),
                "division_pair_top1_recall": _ratio(
                    division_top1, len(division_targets)
                ),
                "threshold_correct_division_pairs": int(
                    division_threshold
                ),
                "division_pair_recall_at_threshold": _ratio(
                    division_threshold, len(division_targets)
                ),
            }
        )

    primary_top1 = top1_by_method["primary"]
    secondary_top1 = top1_by_method["secondary"]
    router_top1 = top1_by_method["confidence_router"]
    corrections = 0
    harms = 0
    unchanged_correct = 0
    unchanged_wrong = 0
    for target, source in true_source_by_target.items():
        primary_correct = primary_top1.get(target) == source
        router_correct = router_top1.get(target) == source
        if not primary_correct and router_correct:
            corrections += 1
        elif primary_correct and not router_correct:
            harms += 1
        elif primary_correct:
            unchanged_correct += 1
        else:
            unchanged_wrong += 1

    shared_targets = sorted(
        set(primary_top1).intersection(secondary_top1)
    )
    expert_agreements = sum(
        primary_top1[target] == secondary_top1[target]
        for target in shared_targets
    )
    route_weights = np.asarray(
        arrays.get("route_secondary_weight", np.empty(0)),
        dtype=np.float64,
    )
    summary = {
        "edge_threshold": float(config.edge_threshold),
        "candidate_edges": int(len(edge_index)),
        "known_edges": int(np.count_nonzero(known)),
        "known_positive_edges": int(len(positive_rows)),
        "recoverable_parent_targets": int(len(true_source_by_target)),
        "recoverable_division_pairs": int(len(division_targets)),
        "expert_agreement_targets": int(expert_agreements),
        "expert_compared_targets": int(len(shared_targets)),
        "expert_top1_agreement_rate": _ratio(
            expert_agreements, len(shared_targets)
        ),
        "router_corrections_vs_primary": int(corrections),
        "router_harms_vs_primary": int(harms),
        "router_net_corrections": int(corrections - harms),
        "router_unchanged_correct": int(unchanged_correct),
        "router_unchanged_wrong": int(unchanged_wrong),
        "dense_route_targets": int(len(route_weights)),
        "secondary_route_targets": int(np.count_nonzero(route_weights > 0.5)),
        "secondary_route_fraction": (
            float(np.mean(route_weights > 0.5))
            if len(route_weights)
            else float("nan")
        ),
    }
    return rows, summary
