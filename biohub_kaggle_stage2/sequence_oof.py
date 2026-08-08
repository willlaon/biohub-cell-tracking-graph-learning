"""Leakage-proof sequence-held-out manifests for Biohub graph policies."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Iterable, Sequence

from .bc_data import CacheRecord


@dataclass(frozen=True)
class SequenceFold:
    name: str
    train_samples: tuple[str, ...]
    validation_samples: tuple[str, ...]
    train_embryos: tuple[str, ...]
    validation_embryos: tuple[str, ...]


def _unique_records(records: Sequence[CacheRecord]) -> dict[str, CacheRecord]:
    by_sample: dict[str, CacheRecord] = {}
    for record in records:
        previous = by_sample.get(record.sample_id)
        if previous is not None and previous.path != record.path:
            raise ValueError(
                f"Duplicate sample_id {record.sample_id!r}: "
                f"{previous.path} and {record.path}"
            )
        by_sample[record.sample_id] = record
    if not by_sample:
        raise ValueError("At least one cache record is required")
    return by_sample


def build_leave_one_embryo_out_folds(
    records: Sequence[CacheRecord],
) -> list[SequenceFold]:
    """Use whole FOV sequences and hold out every embryo in turn."""

    by_sample = _unique_records(records)
    embryos = sorted({record.embryo_id for record in by_sample.values()})
    if len(embryos) < 2:
        raise ValueError("At least two embryos are required for OOF evaluation")

    folds: list[SequenceFold] = []
    for validation_embryo in embryos:
        validation = sorted(
            sample_id
            for sample_id, record in by_sample.items()
            if record.embryo_id == validation_embryo
        )
        train = sorted(set(by_sample) - set(validation))
        fold = SequenceFold(
            name=f"validate_{validation_embryo}",
            train_samples=tuple(train),
            validation_samples=tuple(validation),
            train_embryos=tuple(
                sorted({by_sample[sample].embryo_id for sample in train})
            ),
            validation_embryos=(validation_embryo,),
        )
        validate_sequence_fold(fold, by_sample.values())
        folds.append(fold)
    validate_oof_coverage(folds, by_sample.values())
    return folds


def validate_sequence_fold(
    fold: SequenceFold,
    records: Iterable[CacheRecord],
) -> None:
    """Reject sample, path, or embryo leakage across one OOF boundary."""

    by_sample = _unique_records(tuple(records))
    train = set(fold.train_samples)
    validation = set(fold.validation_samples)
    unknown = (train | validation) - set(by_sample)
    if unknown:
        raise ValueError(f"Fold {fold.name} references unknown samples: {sorted(unknown)}")
    overlap = train & validation
    if overlap:
        raise ValueError(f"Fold {fold.name} leaks samples: {sorted(overlap)}")
    if not train or not validation:
        raise ValueError(f"Fold {fold.name} requires non-empty train and validation sets")

    train_paths = {by_sample[sample].path.resolve() for sample in train}
    validation_paths = {
        by_sample[sample].path.resolve() for sample in validation
    }
    path_overlap = train_paths & validation_paths
    if path_overlap:
        raise ValueError(
            f"Fold {fold.name} leaks cache paths: "
            f"{sorted(str(path) for path in path_overlap)}"
        )

    train_embryos = {by_sample[sample].embryo_id for sample in train}
    validation_embryos = {
        by_sample[sample].embryo_id for sample in validation
    }
    embryo_overlap = train_embryos & validation_embryos
    if embryo_overlap:
        raise ValueError(
            f"Fold {fold.name} leaks embryos: {sorted(embryo_overlap)}"
        )
    if train_embryos != set(fold.train_embryos):
        raise ValueError(f"Fold {fold.name} train embryo metadata is stale")
    if validation_embryos != set(fold.validation_embryos):
        raise ValueError(f"Fold {fold.name} validation embryo metadata is stale")


def validate_oof_coverage(
    folds: Sequence[SequenceFold],
    records: Iterable[CacheRecord],
) -> None:
    """Require each complete sequence to appear in validation exactly once."""

    by_sample = _unique_records(tuple(records))
    counts = {sample_id: 0 for sample_id in by_sample}
    for fold in folds:
        validate_sequence_fold(fold, by_sample.values())
        for sample_id in fold.validation_samples:
            counts[sample_id] += 1
    invalid = {
        sample_id: count
        for sample_id, count in counts.items()
        if count != 1
    }
    if invalid:
        raise ValueError(
            "OOF validation coverage must be exactly once per sequence: "
            f"{invalid}"
        )


def manifest_payload(
    records: Sequence[CacheRecord],
    folds: Sequence[SequenceFold],
) -> dict[str, object]:
    """Create a stable manifest whose digest changes with any split identity."""

    by_sample = _unique_records(records)
    validate_oof_coverage(folds, by_sample.values())
    payload: dict[str, object] = {
        "schema": "biohub_sequence_oof_v1",
        "split_unit": "complete_fov_sequence",
        "embryo_disjoint": True,
        "records": [
            {
                "sample_id": sample_id,
                "embryo_id": record.embryo_id,
                "split": record.split,
                "cache_name": record.path.name,
            }
            for sample_id, record in sorted(by_sample.items())
        ],
        "folds": [asdict(fold) for fold in folds],
    }
    canonical = json.dumps(
        payload,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    payload["sha256"] = hashlib.sha256(canonical).hexdigest()
    return payload


def write_sequence_oof_manifest(
    records: Sequence[CacheRecord],
    path: str | Path,
) -> dict[str, object]:
    folds = build_leave_one_embryo_out_folds(records)
    payload = manifest_payload(records, folds)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return payload


__all__ = [
    "SequenceFold",
    "build_leave_one_embryo_out_folds",
    "manifest_payload",
    "validate_oof_coverage",
    "validate_sequence_fold",
    "write_sequence_oof_manifest",
]
