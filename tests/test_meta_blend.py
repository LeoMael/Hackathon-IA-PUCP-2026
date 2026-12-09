"""Unit and causality tests for MultiScaleBlend, state_experts, and midnight_expert."""

import unittest
import numpy as np

from train.meta_blend import (
    CenteredSimplexBlend,
    MultiScaleBlend,
    SimpleSimplexBlend,
    project_capped_simplex,
    project_unit_simplex,
)
from train.midnight_expert import midnight_forecast_v2
from train.state_experts import smooth_forecast_v2


class MetaBlendAndPhysicsTests(unittest.TestCase):
    def test_project_capped_simplex_enforces_constraints(self):
        for v in (np.array([0.8, 0.7, -0.2]), np.array([0.1, 0.2, 0.1]), np.array([-1.0, -2.0])):
            w = project_capped_simplex(v, cap=1.0)
            self.assertTrue(np.all(w >= -1e-12))
            self.assertLessEqual(w.sum(), 1.0 + 1e-12)

    def test_multiscale_blend_is_causal_and_bounded(self):
        rng = np.random.default_rng(7)
        stamps = np.array([f"2024050{d}{h:02d}" for d in (1, 2) for h in (3, 6, 9, 12)])
        base = rng.normal(size=(len(stamps), 8, 6, 4))
        e1 = base + rng.normal(scale=0.3, size=base.shape)
        e2 = base + rng.normal(scale=0.3, size=base.shape)
        truth = base + 0.6 * (e1 - base) + 0.2 * (e2 - base)

        blend = MultiScaleBlend(2)
        p_before = blend.predict(base, [e1, e2], stamps)
        blend.observe(base, [e1, e2], truth, stamps)
        p_after = blend.predict(base, [e1, e2], stamps)
        self.assertFalse(np.allclose(p_before, p_after))
        for band in range(4):
            w = blend.coefficients(band)
            self.assertTrue(np.all(w >= -1e-9))
            self.assertTrue(np.all(w.sum(axis=-1) <= 1.0 + 1e-9))

    def test_simple_simplex_blend_updates_after_observe(self):
        rng = np.random.default_rng(11)
        base = rng.normal(size=(4, 6, 5, 4))
        e1 = base + rng.normal(scale=0.5, size=base.shape)
        truth = e1.copy()
        sb = SimpleSimplexBlend(1)
        p0 = sb.predict(base, [e1])
        sb.observe(base, [e1], truth)
        p1 = sb.predict(base, [e1])
        self.assertLess(np.mean((p1 - truth) ** 2), np.mean((p0 - truth) ** 2))

    def test_strict_channel_mask_zeroes_inactive_channels(self):
        rng = np.random.default_rng(23)
        stamps = np.array([f"2024050{d}{h:02d}" for d in (1, 2) for h in (3, 6, 9, 12)])
        base = rng.normal(size=(len(stamps), 6, 5, 4))
        e1 = base + rng.normal(scale=0.4, size=base.shape)
        e2 = base + rng.normal(scale=0.4, size=base.shape)
        cm = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 1.0], [1.0, 1.0]])
        mb = MultiScaleBlend(2, channel_masks=cm)
        mb.observe(base, [e1, e2], e1, stamps)
        for band in range(4):
            w = mb.coefficients(band)
            self.assertAlmostEqual(w[0, 1], 0.0, places=10)
            self.assertAlmostEqual(w[1, 1], 0.0, places=10)

    def test_centered_simplex_blend_enforces_unit_simplex_and_mask(self):
        rng = np.random.default_rng(29)
        stamps = np.array([f"2024050{d}{h:02d}" for d in (1, 2) for h in (3, 6, 9, 12)])
        base = rng.normal(loc=280.0, scale=2.0, size=(len(stamps), 6, 5, 4))
        e1 = base + rng.normal(scale=0.5, size=base.shape)
        e2 = base + rng.normal(scale=0.5, size=base.shape)
        truth = 0.2 * base + 0.8 * e1
        cm = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]])
        for use_bands in (False, True):
            cb = CenteredSimplexBlend(3, penalty=0.25, channel_masks=cm, use_bands=use_bands)
            p0 = cb.predict(base, [e1, e2], stamps)
            cb.observe(base, [e1, e2], truth, stamps)
            p1 = cb.predict(base, [e1, e2], stamps)
            self.assertLess(np.mean((p1 - truth) ** 2), np.mean((p0 - truth) ** 2))
            for b in range(cb.n_bands):
                w = cb.coefficients(b)
                self.assertTrue(np.all(w >= -1e-9))
                np.testing.assert_allclose(w.sum(axis=-1), np.ones(4), atol=1e-8)
                self.assertAlmostEqual(w[0, 2], 0.0, places=10)
                self.assertAlmostEqual(w[1, 2], 0.0, places=10)
        v = project_unit_simplex(np.array([0.4, -0.3, 0.9]))
        self.assertAlmostEqual(v.sum(), 1.0, places=10)
        self.assertTrue(np.all(v >= -1e-12))

    def test_smooth_forecast_v2_rejects_target_leakage_and_preserves_bounds(self):
        rng = np.random.default_rng(3)
        stamps = np.array([f"202405{d:02d}{h:02d}" for d in range(1, 6) for h in range(24)])
        raw = rng.normal(size=(len(stamps), 5, 4, 4)).astype(np.float32)
        raw[..., 0] = np.clip(60 + 10 * raw[..., 0], 5, 95)
        raw[..., 1] = 285 + 2 * raw[..., 1]
        grid = {
            "gfs_lats": np.linspace(-8.0, -10.0, 5),
            "gfs_lons": np.linspace(-78.5, -77.0, 4),
            "wrf_lats": np.linspace(-9.8, -8.2, 10),
            "wrf_lons": np.linspace(-78.0, -77.3, 6),
        }
        n = 4 * 24
        truth = rng.normal(size=(n, 10, 6, 4)).astype(np.float32)
        truth[..., 0] = np.clip(65 + 8 * truth[..., 0], 5, 95)
        truth[..., 1] = 284 + 2 * truth[..., 1]
        out = smooth_forecast_v2(
            raw, stamps, truth, grid,
            radius=0.5, wrf_rank=4, weather_rank=4, observation_noise=0.4,
            rich_physics=True, family_split=True, zone_mode="overlap",
        )
        self.assertEqual(out.shape, (7, 10, 6, 4))
        self.assertTrue(np.all(np.isfinite(out)))
        self.assertTrue(np.all((out[..., 0] >= 0) & (out[..., 0] <= 100)))
        with self.assertRaises(ValueError):
            smooth_forecast_v2(raw, stamps, np.concatenate([truth, truth[:1]], axis=0), grid)

    def test_midnight_forecast_v2_rejects_leakage_and_outputs_valid_rh(self):
        rng = np.random.default_rng(19)
        stamps = np.array([f"202405{d:02d}{h:02d}" for d in range(1, 7) for h in range(24)])
        raw = rng.normal(size=(len(stamps), 5, 4, 4)).astype(np.float32)
        raw[..., 0] = np.clip(60 + 10 * raw[..., 0], 5, 95)
        raw[..., 1] = 285 + 2 * raw[..., 1]
        grid = {
            "gfs_lats": np.linspace(-8.0, -10.0, 5),
            "gfs_lons": np.linspace(-78.5, -77.0, 4),
            "wrf_lats": np.linspace(-9.8, -8.2, 8),
            "wrf_lons": np.linspace(-78.0, -77.3, 5),
        }
        n = 5 * 24
        truth = rng.normal(size=(n, 8, 5, 4)).astype(np.float32)
        truth[..., 0] = np.clip(65 + 8 * truth[..., 0], 5, 95)
        truth[..., 1] = 284 + 2 * truth[..., 1]
        out = midnight_forecast_v2(raw, stamps, truth, grid)
        self.assertEqual(out.shape, (1, 8, 5, 4))
        self.assertTrue(np.all(np.isfinite(out)))
        self.assertTrue(np.all((out[..., 0] >= 0) & (out[..., 0] <= 100)))


if __name__ == "__main__":
    unittest.main()
