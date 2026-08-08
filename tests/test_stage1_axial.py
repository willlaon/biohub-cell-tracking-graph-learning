from __future__ import annotations

import unittest

import numpy as np

from biohub_kaggle_stage1.stage1_axial import (
    axial_profile_statistics,
    build_axial_variant_bank,
    build_grouped_axial_candidates,
    build_tiered_axial_variant_bank,
    combine_ranked_rescue_signals,
    lexicographic_percentile_rank,
    match_grouped_detections_by_time,
    select_rescue_mask_by_budget,
    temporal_axial_continuity_features,
)


class AxialVariantBankTests(unittest.TestCase):
    def test_expands_only_rescued_groups_and_records_mutual_exclusion(self) -> None:
        times = np.asarray([0, 0, 1], dtype=np.int32)
        coordinates = np.asarray(
            [[4, 0, 0], [8, 0, 5], [5, 0, 1]],
            dtype=np.float32,
        )
        bank = build_axial_variant_bank(
            times,
            coordinates,
            np.asarray([True, False, True]),
        )

        self.assertEqual(bank.group_ptr.tolist(), [0, 3, 4, 7])
        self.assertEqual(bank.node_group.tolist(), [0, 0, 0, 1, 2, 2, 2])
        self.assertEqual(bank.node_offset_z.tolist(), [-2.0, 0.0, 2.0, 0.0, -2.0, 0.0, 2.0])
        self.assertEqual(bank.variants_for_group(1).tolist(), [3])

    def test_removes_duplicate_clipped_boundary_variants(self) -> None:
        bank = build_axial_variant_bank(
            np.asarray([0]),
            np.asarray([[0, 0, 0]], dtype=np.float32),
            np.asarray([True]),
            z_bounds=(0, 10),
        )
        self.assertEqual(bank.variant_count, 2)
        self.assertEqual(bank.node_zyx[:, 0].tolist(), [0.0, 2.0])
        self.assertEqual(bank.node_offset_z.tolist(), [0.0, 2.0])

    def test_tiered_bank_unions_dense_and_sparse_offsets_per_group(self) -> None:
        times = np.asarray([0, 0, 1], dtype=np.int32)
        coordinates = np.asarray(
            [[10, 0, 0], [20, 0, 0], [30, 0, 0]],
            dtype=np.float32,
        )
        bank = build_tiered_axial_variant_bank(
            times,
            coordinates,
            (
                (
                    np.asarray([True, True, False]),
                    (-2.0, 0.0, 2.0),
                ),
                (
                    np.asarray([True, False, False]),
                    tuple(float(value) for value in range(-4, 5)),
                ),
            ),
        )

        self.assertEqual(bank.group_ptr.tolist(), [0, 9, 12, 13])
        self.assertEqual(
            bank.node_offset_z[bank.variants_for_group(0)].tolist(),
            [float(value) for value in range(-4, 5)],
        )
        self.assertEqual(
            bank.node_offset_z[bank.variants_for_group(1)].tolist(),
            [-2.0, 0.0, 2.0],
        )
        self.assertEqual(
            bank.node_offset_z[bank.variants_for_group(2)].tolist(),
            [0.0],
        )
        self.assertEqual(bank.rescue_mask.tolist(), [True, True, False])


class GroupedCandidateTests(unittest.TestCase):
    def test_materializes_only_available_variant_edges(self) -> None:
        times = np.asarray([0, 1, 1], dtype=np.int32)
        coordinates = np.asarray(
            [[4, 0, 0], [8, 0, 0], [4, 0, 20]],
            dtype=np.float32,
        )
        bank = build_axial_variant_bank(
            times,
            coordinates,
            np.asarray([True, True, False]),
        )
        grouped = build_grouped_axial_candidates(
            times,
            bank,
            radius_um=5.0,
            topk=1,
            close_radius_um=None,
            voxel_size_um_zyx=np.ones(3),
            tiers_um=(2.0, 4.0, 5.0),
        )

        self.assertEqual(grouped.group_pairs.tolist(), [[0, 1]])
        self.assertTrue(np.all(grouped.edge_group_index == np.asarray([0, 1])))
        self.assertTrue(np.all(grouped.edges.distance_um <= 5.0))
        self.assertEqual(len(grouped.edges), 6)

    def test_grouped_matching_allows_only_one_gt_per_base_peak(self) -> None:
        bank = build_axial_variant_bank(
            np.asarray([0]),
            np.asarray([[5, 0, 0]], dtype=np.float32),
            np.asarray([True]),
        )
        matched, _ = match_grouped_detections_by_time(
            bank,
            gt_node_ids=np.asarray([10, 11]),
            gt_times=np.asarray([0, 0]),
            gt_zyx_voxel=np.asarray([[3, 0, 0], [7, 0, 0]], dtype=np.float32),
            voxel_size_um_zyx=np.ones(3),
            max_distance_um=1.0,
        )

        self.assertEqual(int(np.count_nonzero(matched >= 0)), 1)


class RescueSignalTests(unittest.TestCase):
    def test_profile_statistics_flag_flat_axial_peak(self) -> None:
        offsets = np.asarray([-1, 0, 1], dtype=np.int8)
        peaked = np.asarray([[-4.0, 4.0, -4.0]])
        flat = np.asarray([[0.0, 0.1, 0.0]])
        statistics = axial_profile_statistics(np.concatenate((peaked, flat)), offsets)

        self.assertLess(statistics["profile_entropy"][0], statistics["profile_entropy"][1])
        self.assertGreater(
            statistics["profile_center_margin"][0],
            statistics["profile_center_margin"][1],
        )

    def test_temporal_continuity_prefers_correcting_z_outlier(self) -> None:
        times = np.asarray([0, 1, 2], dtype=np.int32)
        coordinates = np.asarray(
            [[10, 0, 0], [12, 0, 0], [10, 0, 0]],
            dtype=np.float32,
        )
        features = temporal_axial_continuity_features(
            times,
            coordinates,
            offsets=(-2, 0, 2),
            voxel_size_um_zyx=np.ones(3),
        )

        self.assertEqual(float(features["continuity_best_offset_z"][1]), -2.0)
        self.assertAlmostEqual(float(features["continuity_gain_um"][1]), 2.0)
        self.assertEqual(int(features["continuity_direction_count"][1]), 2)

    def test_rank_combination_and_budget_are_deterministic(self) -> None:
        priority = combine_ranked_rescue_signals(
            {
                "profile_entropy": np.asarray([0.1, 0.9, 0.2, 0.8]),
                "profile_center_margin": np.asarray([5.0, 1.0, 4.0, 2.0]),
            }
        )
        mask = select_rescue_mask_by_budget(
            np.asarray([0, 0, 1, 1]),
            priority,
            0.5,
        )
        self.assertEqual(mask.tolist(), [False, True, False, True])

    def test_lexicographic_rank_breaks_primary_ties_without_crossing_tiers(self) -> None:
        priority = lexicographic_percentile_rank(
            np.asarray([2.0, 2.0, 0.0, 2.0]),
            np.asarray([0.1, 0.9, 100.0, 0.5]),
        )

        self.assertEqual(np.argsort(priority).tolist(), [2, 0, 3, 1])
        self.assertAlmostEqual(float(priority[2]), 0.0)
        self.assertAlmostEqual(float(priority[1]), 1.0)


if __name__ == "__main__":
    unittest.main()
