import unittest

import numpy as np

from train.scale_blend import ScaleBlend, split_bands


class ScaleBlendTests(unittest.TestCase):
    def test_weather_bands_reassemble_and_do_not_mix_dates(self):
        data = np.random.default_rng(22).normal(size=(3, 7, 7, 4))
        stamps = np.array(["2024060103", "2024060121", "2024060203"])
        bands = split_bands(data, stamps)
        np.testing.assert_allclose(sum(bands), data, atol=1e-12)
        self.assertTrue(all(np.allclose(part[-1], 0) for part in bands[2:]))

    def test_forecast_does_not_update_weights_until_observation(self):
        rng = np.random.default_rng(22)
        base = rng.normal(size=(2, 7, 7, 4))
        expert = base + rng.normal(size=base.shape)
        stamps = np.array(["2024060103", "2024060121"])
        stack = ScaleBlend()
        pred = stack.predict(base, expert, base, stamps)
        np.testing.assert_allclose(pred, base + .175 * (expert - base))
        np.testing.assert_array_equal(stack.predict(base, expert, base, stamps), pred)
        stack.observe(base, expert, base, expert, stamps)
        updated = stack.predict(base, expert, base, stamps)
        self.assertLess(np.abs(updated - expert).mean(), np.abs(pred - expert).mean())
