from __future__ import annotations

import unittest

import numpy as np

from biohub_kaggle_stage2.dual_seed_audit import (
    DualSeedAuditConfig,
    summarize_dual_seed_audit,
)


class DualSeedAuditTests(unittest.TestCase):
    def test_summary_counts_router_correction_and_division_pair(self) -> None:
        arrays = {
            "edge_index": np.asarray(
                [
                    [0, 3],
                    [1, 3],
                    [0, 4],
                    [2, 4],
                    [2, 5],
                    [1, 5],
                ],
                dtype=np.int32,
            ),
            "edge_label": np.asarray([1, 0, 1, 0, 1, 0], dtype=np.uint8),
            "edge_known_mask": np.ones(6, dtype=bool),
            "edge_primary_prob": np.asarray(
                [0.40, 0.60, 0.70, 0.30, 0.80, 0.20], dtype=np.float32
            ),
            "edge_secondary_prob": np.asarray(
                [0.70, 0.30, 0.65, 0.35, 0.75, 0.25], dtype=np.float32
            ),
            "edge_calibrated_blend_prob": np.asarray(
                [0.55, 0.45, 0.68, 0.32, 0.78, 0.22], dtype=np.float32
            ),
            "edge_confidence_router_prob": np.asarray(
                [0.70, 0.30, 0.70, 0.30, 0.80, 0.20], dtype=np.float32
            ),
            "route_secondary_weight": np.asarray([1.0, 0.0, 0.0]),
        }
        rows, summary = summarize_dual_seed_audit(
            arrays,
            DualSeedAuditConfig(edge_threshold=0.48),
        )
        by_method = {row["method"]: row for row in rows}

        self.assertEqual(summary["router_corrections_vs_primary"], 1)
        self.assertEqual(summary["router_harms_vs_primary"], 0)
        self.assertEqual(summary["router_net_corrections"], 1)
        self.assertAlmostEqual(summary["secondary_route_fraction"], 1 / 3)
        self.assertEqual(
            by_method["confidence_router"]["top1_correct_targets"], 3
        )
        self.assertEqual(
            by_method["confidence_router"]["recoverable_division_pairs"], 1
        )
        self.assertEqual(
            by_method["confidence_router"]["top1_correct_division_pairs"], 1
        )
        self.assertAlmostEqual(
            by_method["confidence_router"]["known_edge_jaccard"], 1.0
        )

    def test_known_edge_metrics_ignore_unknown_candidates(self) -> None:
        arrays = {
            "edge_index": np.asarray([[0, 2], [1, 2]], dtype=np.int32),
            "edge_label": np.asarray([1, 0], dtype=np.uint8),
            "edge_known_mask": np.asarray([True, False]),
            "route_secondary_weight": np.asarray([0.0]),
        }
        for method in (
            "primary",
            "secondary",
            "calibrated_blend",
            "confidence_router",
        ):
            arrays[f"edge_{method}_prob"] = np.asarray(
                [0.8, 0.9], dtype=np.float32
            )

        rows, _ = summarize_dual_seed_audit(
            arrays,
            DualSeedAuditConfig(),
        )
        self.assertTrue(
            all(row["known_edge_precision"] == 1.0 for row in rows)
        )

    def test_rejects_inconsistent_probability_length(self) -> None:
        arrays = {
            "edge_index": np.asarray([[0, 1]], dtype=np.int32),
            "edge_label": np.asarray([1], dtype=np.uint8),
            "edge_known_mask": np.asarray([True]),
            "route_secondary_weight": np.asarray([0.0]),
        }
        for method in (
            "primary",
            "secondary",
            "calibrated_blend",
            "confidence_router",
        ):
            arrays[f"edge_{method}_prob"] = np.asarray(
                [0.9], dtype=np.float32
            )
        arrays["edge_secondary_prob"] = np.asarray([], dtype=np.float32)

        with self.assertRaises(ValueError):
            summarize_dual_seed_audit(arrays, DualSeedAuditConfig())


if __name__ == "__main__":
    unittest.main()
