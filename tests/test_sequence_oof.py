from pathlib import Path

import pytest

from biohub_kaggle_stage2.bc_data import CacheRecord
from biohub_kaggle_stage2.sequence_oof import (
    SequenceFold,
    build_leave_one_embryo_out_folds,
    manifest_payload,
    validate_sequence_fold,
)


def _records() -> list[CacheRecord]:
    return [
        CacheRecord(Path("44b6_a.npz"), "44b6_a", "44b6", "train"),
        CacheRecord(Path("44b6_b.npz"), "44b6_b", "44b6", "train"),
        CacheRecord(Path("6bba_a.npz"), "6bba_a", "6bba", "train"),
    ]


def test_leave_one_embryo_out_is_sequence_disjoint_and_complete() -> None:
    records = _records()
    folds = build_leave_one_embryo_out_folds(records)
    assert [fold.name for fold in folds] == ["validate_44b6", "validate_6bba"]
    assert folds[0].validation_samples == ("44b6_a", "44b6_b")
    assert folds[1].validation_samples == ("6bba_a",)

    payload = manifest_payload(records, folds)
    assert payload["split_unit"] == "complete_fov_sequence"
    assert payload["embryo_disjoint"] is True
    assert len(payload["sha256"]) == 64


def test_sequence_fold_rejects_same_embryo_leakage() -> None:
    fold = SequenceFold(
        name="bad",
        train_samples=("44b6_a",),
        validation_samples=("44b6_b",),
        train_embryos=("44b6",),
        validation_embryos=("44b6",),
    )
    with pytest.raises(ValueError, match="leaks embryos"):
        validate_sequence_fold(fold, _records())


def test_sequence_fold_rejects_sample_overlap() -> None:
    fold = SequenceFold(
        name="bad",
        train_samples=("44b6_a", "6bba_a"),
        validation_samples=("44b6_a",),
        train_embryos=("44b6", "6bba"),
        validation_embryos=("44b6",),
    )
    with pytest.raises(ValueError, match="leaks samples"):
        validate_sequence_fold(fold, _records())
