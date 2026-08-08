from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from biohub_kaggle_stage1.stage1_core import (
    CandidateTable,
    build_geometric_candidates,
    compute_cache_audit,
    label_candidates_from_sparse_gt,
    load_graph_cache,
    optimal_frame_matching,
    save_graph_cache,
    validate_cache_arrays,
)


def candidate_table(pairs: list[tuple[int, int]]) -> CandidateTable:
    source = np.asarray([pair[0] for pair in pairs], dtype=np.int32)
    target = np.asarray([pair[1] for pair in pairs], dtype=np.int32)
    return CandidateTable(
        source=source,
        target=target,
        distance_um=np.ones(len(pairs), dtype=np.float32),
        distance_tier=np.zeros(len(pairs), dtype=np.uint8),
    )


def valid_cache_arrays() -> dict[str, np.ndarray]:
    return {
        "frame_count": np.asarray(2, dtype=np.int32),
        "node_t": np.asarray([0, 1], dtype=np.int16),
        "node_zyx": np.asarray([[0, 0, 0], [0, 1, 0]], dtype=np.float32),
        "node_score": np.asarray([0.9, 0.8], dtype=np.float16),
        "node_feature": np.zeros((2, 32), dtype=np.float16),
        "node_gt_id": np.asarray([100, 101], dtype=np.int64),
        "node_match_distance_um": np.asarray([0.0, 0.2], dtype=np.float16),
        "edge_index": np.asarray([[0, 1]], dtype=np.int32),
        "edge_distance_um": np.asarray([0.40625], dtype=np.float16),
        "edge_distance_tier": np.asarray([0], dtype=np.uint8),
        "edge_model_prob": np.asarray([0.75], dtype=np.float16),
        "edge_label": np.asarray([1], dtype=np.int8),
        "edge_known_mask": np.asarray([True]),
    }


class OfficialMatchingTests(unittest.TestCase):
    def test_uses_anisotropic_physical_distance_and_inclusive_radius(self) -> None:
        gt = np.asarray([[0.0, 0.0, 0.0]], dtype=np.float32)

        inside_in_z = np.asarray([[4.0, 0.0, 0.0]], dtype=np.float32)
        matched, distance = optimal_frame_matching(inside_in_z, gt)
        self.assertEqual(matched.tolist(), [0])
        self.assertAlmostEqual(float(distance[0]), 6.5, places=4)

        outside_in_y = np.asarray([[0.0, 18.0, 0.0]], dtype=np.float32)
        matched, distance = optimal_frame_matching(outside_in_y, gt)
        self.assertEqual(matched.tolist(), [-1])
        self.assertTrue(np.isnan(distance[0]))

        exact_boundary = np.asarray([[0.0, 0.0, 7.0]], dtype=np.float32)
        matched, distance = optimal_frame_matching(
            exact_boundary, gt, voxel_size_um_zyx=np.ones(3)
        )
        self.assertEqual(matched.tolist(), [0])
        self.assertEqual(float(distance[0]), 7.0)

    def test_enforces_optimal_one_to_one_assignment(self) -> None:
        predicted = np.asarray([[0.0, 0.0, 0.0], [0.0, 0.25, 0.0]], dtype=np.float32)
        gt = np.asarray([[0.0, 0.0, 0.0]], dtype=np.float32)
        matched, _ = optimal_frame_matching(predicted, gt)
        self.assertEqual(np.count_nonzero(matched >= 0), 1)
        self.assertEqual(matched.tolist(), [0, -1])


class CandidateGraphTests(unittest.TestCase):
    def test_unions_source_and_target_topk(self) -> None:
        times = np.asarray([0, 0, 1, 1], dtype=np.int32)
        coords = np.asarray(
            [[0, 0, 0], [0, 0, 10], [0, 0, 1], [0, 0, 2]], dtype=np.float32
        )
        candidates = build_geometric_candidates(
            times,
            coords,
            radius_um=15.0,
            topk=1,
            voxel_size_um_zyx=np.ones(3),
        )
        self.assertEqual(set(map(tuple, candidates.pairs.tolist())), {(0, 2), (0, 3), (1, 3)})
        tier_by_pair = {
            tuple(pair): int(tier)
            for pair, tier in zip(candidates.pairs.tolist(), candidates.distance_tier)
        }
        self.assertEqual(tier_by_pair[(1, 3)], 1)

    def test_keeps_both_division_children_beyond_seven_um(self) -> None:
        times = np.asarray([0, 1, 1], dtype=np.int32)
        coords = np.asarray([[0, 0, 0], [0, 0, -11], [0, 0, 11]], dtype=np.float32)
        candidates = build_geometric_candidates(
            times,
            coords,
            radius_um=15.0,
            topk=2,
            voxel_size_um_zyx=np.ones(3),
        )
        self.assertEqual(set(map(tuple, candidates.pairs.tolist())), {(0, 1), (0, 2)})
        self.assertEqual(candidates.distance_tier.tolist(), [1, 1])


class SparseSupervisionTests(unittest.TestCase):
    def test_labels_only_active_rows_or_columns(self) -> None:
        candidates = candidate_table([(0, 2), (0, 3), (1, 2), (1, 3)])
        matched_gt = np.asarray([10, 11, 12, 13], dtype=np.int64)
        labels, known, positives = label_candidates_from_sparse_gt(
            candidates, matched_gt, np.asarray([[10, 12]], dtype=np.int64)
        )
        self.assertEqual(positives, {(0, 2)})
        self.assertEqual(labels.tolist(), [1, 0, 0, -1])
        self.assertEqual(known.tolist(), [True, True, True, False])

    def test_audit_requires_both_division_edges(self) -> None:
        candidates = candidate_table([(0, 1), (0, 2)])
        audit = compute_cache_audit(
            candidates,
            matched_gt_ids=np.asarray([10, 11, 12]),
            gt_node_ids=np.asarray([10, 11, 12]),
            gt_times=np.asarray([0, 1, 1]),
            gt_edges=np.asarray([[10, 11], [10, 12]]),
        )
        self.assertEqual(audit["gt_divisions"], 1)
        self.assertEqual(audit["covered_gt_divisions"], 1)
        self.assertEqual(audit["candidate_division_recall"], 1.0)


class CacheTests(unittest.TestCase):
    def test_pickle_free_npz_round_trip(self) -> None:
        arrays = valid_cache_arrays()
        metadata = {"sample_id": "example", "audit": {"node_recall": 1.0}}
        with tempfile.TemporaryDirectory() as directory:
            path = save_graph_cache(Path(directory) / "cache.npz", arrays, metadata)
            loaded_arrays, loaded_metadata = load_graph_cache(path)
        self.assertEqual(loaded_metadata, metadata)
        np.testing.assert_array_equal(loaded_arrays["edge_index"], arrays["edge_index"])
        np.testing.assert_array_equal(loaded_arrays["node_feature"], arrays["node_feature"])

    def test_rejects_non_adjacent_candidate(self) -> None:
        arrays = valid_cache_arrays()
        arrays["node_t"] = np.asarray([0, 2], dtype=np.int16)
        with self.assertRaisesRegex(ValueError, "t to t\\+1"):
            validate_cache_arrays(arrays)


if __name__ == "__main__":
    unittest.main()
