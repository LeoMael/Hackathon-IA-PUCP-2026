import unittest

import numpy as np

from train.cycle_smoother import smooth_forecast
from train.predict_cycle import cycle_experts


class CycleSmootherTests(unittest.TestCase):
    def test_rejects_labels_extending_into_query_date(self):
        stamps = np.array(["2024050100", "2024050200", "2024050201"])
        with self.assertRaisesRegex(ValueError, "training dates"):
            smooth_forecast(np.ones((3, 2, 2, 4)), stamps, np.ones((2, 1, 1, 4)), {},
                            radius=.5, wrf_rank=2, observation_noise=.3)

    def test_later_weather_cannot_cross_a_missing_date(self):
        rng = np.random.default_rng(250)
        days = [f"202405{day:02d}" for day in range(1, 12)] + ["20240513"]
        stamps = np.array([f"{day}{h:02d}" for day in days for h in range(24)])
        raw = (rng.normal(size=(len(stamps), 3, 3, 4)) + [65., 280., 2., -1.]).astype(np.float32)
        prior = raw[:240, 1:2, 1:2].copy() + rng.normal(size=(240, 1, 1, 4))
        grid = dict(wrf_lats=np.array([.25]), wrf_lons=np.array([.25]),
                    gfs_lats=np.array([.5, .25, 0]), gfs_lons=np.array([0, .25, .5]))
        early = cycle_experts(raw[:264], stamps[:264], prior, grid)
        raw[-24:] += [10., -2., 5., 2.]
        full = cycle_experts(raw, stamps, prior, grid)
        for first, both in zip(early, full, strict=True):
            self.assertEqual(both.shape, (14, 1, 1, 4))
            np.testing.assert_allclose(first, both[:7], rtol=0, atol=1.e-8)
            self.assertTrue(np.isfinite(both).all())
