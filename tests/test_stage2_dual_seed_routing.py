from __future__ import annotations

import unittest

import numpy as np

from biohub_kaggle_stage2.dual_seed_routing import (
    align_secondary_logits,
    route_by_target_confidence,
)


class DualSeedRoutingTests(unittest.TestCase):
    def test_router_selects_expert_with_larger_parent_margin(self) -> None:
        primary = np.asarray(
            [
                [4.0, 2.0, 3.0],
                [1.0, 1.9, 1.0],
                [0.0, -2.0, 0.0],
                [0.0, -2.0, 0.0],
            ],
            dtype=np.float32,
        )
        secondary = np.asarray(
            [
                [2.0, 4.0, 3.0],
                [1.9, 1.0, 1.0],
                [-2.0, 0.0, 0.0],
                [-2.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )

        result = route_by_target_confidence(primary, secondary)

        np.testing.assert_array_equal(
            result.secondary_weight,
            np.asarray([0.0, 1.0, 0.0], dtype=np.float32),
        )
        np.testing.assert_allclose(result.routed_logits[:, 0], primary[:, 0])
        np.testing.assert_allclose(
            result.routed_logits[:, 1],
            result.secondary_aligned_logits[:, 1],
        )
        np.testing.assert_allclose(result.routed_logits[:, 2], primary[:, 2])
        self.assertGreater(result.primary_margin[0], result.secondary_margin[0])
        self.assertGreater(result.secondary_margin[1], result.primary_margin[1])
        self.assertEqual(result.primary_margin[2], result.secondary_margin[2])

    def test_alignment_matches_primary_column_statistics_when_unclipped(self) -> None:
        primary = np.asarray(
            [[0.0, -1.0], [1.0, 0.0], [2.0, 4.0]],
            dtype=np.float32,
        )
        secondary = np.asarray(
            [[2.0, 10.0], [4.0, 12.0], [6.0, 20.0]],
            dtype=np.float32,
        )

        aligned = align_secondary_logits(primary, secondary)

        np.testing.assert_allclose(
            aligned.mean(axis=0),
            primary.mean(axis=0),
            atol=1e-6,
        )
        np.testing.assert_allclose(
            aligned.std(axis=0),
            primary.std(axis=0),
            atol=1e-6,
        )

    def test_single_source_uses_v33_half_blend_fallback(self) -> None:
        primary = np.asarray([[2.0, -1.0]], dtype=np.float32)
        secondary = np.asarray([[6.0, 3.0]], dtype=np.float32)

        result = route_by_target_confidence(primary, secondary)

        np.testing.assert_allclose(result.secondary_weight, 0.5)
        np.testing.assert_allclose(result.routed_logits, primary)
        self.assertTrue(np.isnan(result.primary_margin).all())
        self.assertTrue(np.isnan(result.secondary_margin).all())

    def test_temperature_preserves_column_means_and_changes_spread(self) -> None:
        primary = np.asarray(
            [[3.0, 0.0], [1.0, 2.0], [-1.0, 1.0]],
            dtype=np.float32,
        )
        secondary = primary.copy()

        base = route_by_target_confidence(primary, secondary, temperature=1.0)
        softened = route_by_target_confidence(
            primary, secondary, temperature=2.0
        )

        np.testing.assert_allclose(
            softened.routed_logits.mean(axis=0),
            base.routed_logits.mean(axis=0),
        )
        np.testing.assert_allclose(
            softened.routed_logits.std(axis=0),
            base.routed_logits.std(axis=0) / 2.0,
        )

    def test_rejects_mismatched_or_nonfinite_inputs(self) -> None:
        with self.assertRaises(ValueError):
            route_by_target_confidence(
                np.zeros((2, 3), dtype=np.float32),
                np.zeros((3, 2), dtype=np.float32),
            )
        with self.assertRaises(ValueError):
            route_by_target_confidence(
                np.asarray([[0.0], [np.nan]], dtype=np.float32),
                np.zeros((2, 1), dtype=np.float32),
            )


if __name__ == "__main__":
    unittest.main()
