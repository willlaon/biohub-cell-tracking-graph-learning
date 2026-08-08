from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np

from biohub_kaggle_stage2.grouped_cache import (
    EVENT_CONTINUE,
    EVENT_DIVIDE,
    GroupedCacheConfig,
    attach_grouped_ground_truth_labels,
    build_unlabeled_grouped_cache,
    load_grouped_cache,
    save_grouped_cache,
    validate_grouped_cache_arrays,
)


def synthetic_base_arrays() -> dict[str, np.ndarray]:
    # Three independent neighborhoods. The first division has base Z distances
    # of 16.25 um, so its child edges exist only after dense axial variants.
    node_t = np.asarray([0, 0, 0, 1, 1, 1, 1], dtype=np.int16)
    node_zyx = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [0.0, 50.0, 0.0],
            [0.0, 100.0, 0.0],
            [10.0, 0.0, 0.0],
            [-10.0, 0.0, 0.0],
            [0.0, 50.0, 1.0],
            [0.0, 100.0, 1.0],
        ],
        dtype=np.float32,
    )
    return {
        "frame_start": np.asarray(0, dtype=np.int32),
        "frame_stop": np.asarray(2, dtype=np.int32),
        "frame_count": np.asarray(2, dtype=np.int32),
        "node_t": node_t,
        "node_zyx": node_zyx,
        "node_score": np.linspace(0.99, 0.999, len(node_t), dtype=np.float32),
        "node_feature": np.arange(len(node_t) * 5, dtype=np.float32).reshape(
            len(node_t), 5
        ),
        "edge_index": np.asarray([[1, 5], [2, 6]], dtype=np.int32),
        "edge_model_prob": np.asarray([0.8, 0.6], dtype=np.float32),
    }


def synthetic_gt() -> dict[str, np.ndarray]:
    return {
        "gt_node_ids": np.asarray([100, 110, 200, 201, 210], dtype=np.int64),
        "gt_times": np.asarray([0, 0, 1, 1, 1], dtype=np.int32),
        "gt_zyx_voxel": np.asarray(
            [
                [0.0, 0.0, 0.0],
                [0.0, 50.0, 0.0],
                [6.0, 0.0, 0.0],
                [-6.0, 0.0, 0.0],
                [0.0, 50.0, 1.0],
            ],
            dtype=np.float32,
        ),
        "gt_edges": np.asarray(
            [[100, 200], [100, 201], [110, 210]],
            dtype=np.int64,
        ),
    }


class GroupedCacheTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = GroupedCacheConfig(
            sparse_budget=1.0,
            dense_budget=1.0,
        )

    def test_unlabeled_cache_groups_variants_and_rescues_edges(self) -> None:
        arrays = build_unlabeled_grouped_cache(
            synthetic_base_arrays(),
            self.config,
        )
        validate_grouped_cache_arrays(arrays)

        self.assertEqual(len(arrays["group_t"]), 7)
        self.assertEqual(len(arrays["variant_zyx"]), 7 * 9)
        self.assertTrue(np.all(arrays["group_axial_tier"] == 2))
        self.assertTrue(np.all(arrays["group_offset_action_mask"]))
        self.assertTrue(np.all(arrays["group_gt_id"] == -1))
        self.assertTrue(np.all(arrays["edge_label"] == -1))
        self.assertFalse(np.any(arrays["edge_known_mask"]))

        edge_lookup = {
            tuple(pair): index
            for index, pair in enumerate(arrays["edge_index"].tolist())
        }
        self.assertIn((0, 3), edge_lookup)
        self.assertIn((0, 4), edge_lookup)
        self.assertGreater(
            float(arrays["edge_base_distance_um"][edge_lookup[(0, 3)]]),
            15.0,
        )
        self.assertLess(
            float(arrays["edge_min_distance_um"][edge_lookup[(0, 3)]]),
            15.0,
        )
        self.assertFalse(
            bool(arrays["edge_model_prob_known_mask"][edge_lookup[(0, 3)]])
        )
        self.assertTrue(np.isnan(arrays["edge_model_prob"][edge_lookup[(0, 3)]]))
        self.assertTrue(
            bool(arrays["edge_model_prob_known_mask"][edge_lookup[(1, 5)]])
        )
        self.assertAlmostEqual(
            float(arrays["edge_model_prob"][edge_lookup[(1, 5)]]),
            0.8,
            places=3,
        )

    def test_ground_truth_labels_are_separate_and_sparse_safe(self) -> None:
        unlabeled = build_unlabeled_grouped_cache(
            synthetic_base_arrays(),
            self.config,
        )
        labeled, audit = attach_grouped_ground_truth_labels(
            unlabeled,
            config=self.config,
            **synthetic_gt(),
        )

        feature_keys = {
            key
            for key in unlabeled
            if key
            not in {
                "group_gt_id",
                "group_match_distance_um",
                "group_axial_target_variant_index",
                "group_axial_target_class",
                "group_axial_known_mask",
                "edge_label",
                "edge_known_mask",
                "event_label",
                "event_known_mask",
                "event_child_index",
            }
        }
        for key in feature_keys:
            np.testing.assert_array_equal(unlabeled[key], labeled[key])

        self.assertEqual(labeled["group_gt_id"].tolist(), [100, 110, -1, 200, 201, 210, -1])
        action_offsets = labeled["axial_action_offsets"]
        target_offsets = np.full(7, np.nan, dtype=np.float32)
        known = labeled["group_axial_known_mask"]
        target_offsets[known] = action_offsets[
            labeled["group_axial_target_class"][known]
        ]
        self.assertEqual(float(target_offsets[3]), -4.0)
        self.assertEqual(float(target_offsets[4]), 4.0)

        edge_lookup = {
            tuple(pair): index
            for index, pair in enumerate(labeled["edge_index"].tolist())
        }
        for pair in ((0, 3), (0, 4), (1, 5)):
            self.assertEqual(int(labeled["edge_label"][edge_lookup[pair]]), 1)
            self.assertTrue(bool(labeled["edge_known_mask"][edge_lookup[pair]]))
        self.assertEqual(int(labeled["edge_label"][edge_lookup[(2, 6)]]), -1)
        self.assertFalse(bool(labeled["edge_known_mask"][edge_lookup[(2, 6)]]))

        self.assertEqual(int(labeled["event_label"][0]), EVENT_DIVIDE)
        self.assertEqual(labeled["event_child_index"][0].tolist(), [3, 4])
        self.assertEqual(int(labeled["event_label"][1]), EVENT_CONTINUE)
        self.assertEqual(labeled["event_child_index"][1].tolist(), [5, -1])
        self.assertEqual(int(labeled["event_label"][2]), -1)
        self.assertEqual(labeled["event_child_index"][2].tolist(), [-1, -1])

        self.assertEqual(audit["matched_gt_nodes"], 5)
        self.assertEqual(audit["covered_gt_edges"], 3)
        self.assertEqual(audit["covered_gt_divisions"], 1)
        self.assertEqual(audit["division_event_labels"], 1)

    def test_tier_budgets_are_nested_and_have_expected_size(self) -> None:
        config = GroupedCacheConfig(
            sparse_budget=0.50,
            dense_budget=0.25,
        )
        arrays = build_unlabeled_grouped_cache(synthetic_base_arrays(), config)
        tier = arrays["group_axial_tier"]
        self.assertEqual(int(np.count_nonzero(tier >= 1)), 4)
        self.assertEqual(int(np.count_nonzero(tier == 2)), 2)
        self.assertEqual(len(arrays["variant_zyx"]), 7 + 2 * 2 + 2 * 8)

    def test_save_load_round_trip_and_schema_manifest(self) -> None:
        arrays = build_unlabeled_grouped_cache(
            synthetic_base_arrays(),
            self.config,
        )
        labeled, _ = attach_grouped_ground_truth_labels(
            arrays,
            config=self.config,
            **synthetic_gt(),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = save_grouped_cache(
                Path(directory) / "grouped_cache.npz",
                labeled,
                {"sample_id": "synthetic"},
            )
            loaded, metadata = load_grouped_cache(path)
        self.assertEqual(metadata["schema_version"], 2)
        self.assertFalse(metadata["gt_used_for_candidate_features"])
        self.assertEqual(metadata["sample_id"], "synthetic")
        for key in labeled:
            np.testing.assert_array_equal(loaded[key], labeled[key])

    def test_validator_rejects_unknown_probability_without_nan(self) -> None:
        arrays = build_unlabeled_grouped_cache(
            synthetic_base_arrays(),
            self.config,
        )
        unknown = np.flatnonzero(~arrays["edge_model_prob_known_mask"])
        self.assertGreater(len(unknown), 0)
        malformed = {key: value.copy() for key, value in arrays.items()}
        malformed["edge_model_prob"][unknown[0]] = 0.0
        with self.assertRaisesRegex(ValueError, "must be NaN"):
            validate_grouped_cache_arrays(malformed)


if __name__ == "__main__":
    unittest.main()
