"""Exact NumPy reference for Pilkwang's V33 dual-seed edge router.

The source notebook calibrates the secondary logits column by column across
candidate parents, then routes each target node to the temporal expert with
the larger top-1 versus top-2 parent-probability margin.

Source:
https://www.kaggle.com/code/pilkwang/biohub-cell-tracking-two-seeds-logit-blend
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ConfidenceRoutingResult:
    """Diagnostics and routed logits for one adjacent-frame dense edge matrix."""

    routed_logits: np.ndarray
    secondary_aligned_logits: np.ndarray
    secondary_weight: np.ndarray
    primary_margin: np.ndarray
    secondary_margin: np.ndarray
    primary_parent_index: np.ndarray
    secondary_parent_index: np.ndarray


def _logit_matrix(value: np.ndarray, name: str) -> np.ndarray:
    matrix = np.asarray(value, dtype=np.float32)
    if matrix.ndim != 2:
        raise ValueError(f"{name} must have shape (source_count, target_count)")
    if matrix.shape[0] < 1:
        raise ValueError(f"{name} must contain at least one source")
    if not np.isfinite(matrix).all():
        raise ValueError(f"{name} must contain only finite values")
    return matrix


def align_secondary_logits(
    primary_logits: np.ndarray,
    secondary_logits: np.ndarray,
    *,
    minimum_scale: float = 0.5,
    maximum_scale: float = 2.0,
    minimum_std: float = 1e-4,
) -> np.ndarray:
    """Match secondary per-target mean/std to the primary logit columns."""

    primary = _logit_matrix(primary_logits, "primary_logits")
    secondary = _logit_matrix(secondary_logits, "secondary_logits")
    if primary.shape != secondary.shape:
        raise ValueError("Primary and secondary logits must have identical shapes")
    if not 0 < minimum_scale <= maximum_scale:
        raise ValueError("Expected 0 < minimum_scale <= maximum_scale")
    if minimum_std <= 0:
        raise ValueError("minimum_std must be positive")

    primary_center = primary.mean(axis=0, keepdims=True)
    secondary_center = secondary.mean(axis=0, keepdims=True)
    primary_scale = np.maximum(
        primary.std(axis=0, keepdims=True), minimum_std
    )
    secondary_scale = np.maximum(
        secondary.std(axis=0, keepdims=True), minimum_std
    )
    scale_ratio = np.clip(
        primary_scale / secondary_scale,
        minimum_scale,
        maximum_scale,
    )
    return (
        (secondary - secondary_center) * scale_ratio + primary_center
    ).astype(np.float32)


def _parent_confidence(
    logits: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    shifted = logits - logits.max(axis=0, keepdims=True)
    exp_logits = np.exp(shifted)
    probabilities = exp_logits / exp_logits.sum(axis=0, keepdims=True)
    ranking = np.argsort(-probabilities, axis=0, kind="stable")
    columns = np.arange(logits.shape[1])
    top1 = ranking[0]
    top2 = ranking[1]
    margin = probabilities[top1, columns] - probabilities[top2, columns]
    return top1.astype(np.int32), margin.astype(np.float32)


def route_by_target_confidence(
    primary_logits: np.ndarray,
    secondary_logits: np.ndarray,
    *,
    temperature: float = 1.0,
) -> ConfidenceRoutingResult:
    """Reproduce V33 confidence routing before edge probability thresholding.

    Inputs are dense `(source_count, target_count)` matrices for one adjacent
    frame pair. With at least two sources, each target column is copied wholly
    from the model with the larger parent margin. The comparison is strict, so
    a tie remains with the primary model. V33 uses a 50/50 fallback when only
    one source exists.
    """

    primary = _logit_matrix(primary_logits, "primary_logits")
    secondary = _logit_matrix(secondary_logits, "secondary_logits")
    if primary.shape != secondary.shape:
        raise ValueError("Primary and secondary logits must have identical shapes")
    if temperature <= 0:
        raise ValueError("temperature must be positive")

    secondary_aligned = align_secondary_logits(primary, secondary)
    target_count = primary.shape[1]

    if primary.shape[0] >= 2:
        primary_parent, primary_margin = _parent_confidence(primary)
        secondary_parent, secondary_margin = _parent_confidence(
            secondary_aligned
        )
        secondary_weight = (secondary_margin > primary_margin).astype(
            np.float32
        )
    else:
        primary_parent = np.zeros(target_count, dtype=np.int32)
        secondary_parent = np.zeros(target_count, dtype=np.int32)
        primary_margin = np.full(target_count, np.nan, dtype=np.float32)
        secondary_margin = np.full(target_count, np.nan, dtype=np.float32)
        secondary_weight = np.full(target_count, 0.5, dtype=np.float32)

    weight_matrix = secondary_weight[None, :]
    routed = (
        (1.0 - weight_matrix) * primary
        + weight_matrix * secondary_aligned
    )
    if temperature != 1.0:
        routed_center = routed.mean(axis=0, keepdims=True)
        routed = routed_center + (routed - routed_center) / temperature

    return ConfidenceRoutingResult(
        routed_logits=routed.astype(np.float32),
        secondary_aligned_logits=secondary_aligned,
        secondary_weight=secondary_weight,
        primary_margin=primary_margin,
        secondary_margin=secondary_margin,
        primary_parent_index=primary_parent,
        secondary_parent_index=secondary_parent,
    )
