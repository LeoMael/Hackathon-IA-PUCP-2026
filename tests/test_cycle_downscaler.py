import unittest

import numpy as np

from train.cycle_downscaler import cycle_features


class CycleFeaturesTests(unittest.TestCase):
    def test_features_use_only_current_day_and_ignore_unavailable_anchors(self):
        times = ["2024060122", "2024060200", "2024060201", "2024060203", "2024060304"]
        values = np.array([50, 10, 11, 13, 80], dtype=np.float32).reshape(-1, 1, 1, 1)

        features, initial, anchored = cycle_features(times, values)

        np.testing.assert_array_equal(anchored, [False, True, True, True, False])
        self.assertEqual(initial[3], 1)
        np.testing.assert_allclose(features[3, 0, 0], [13, 3, 3, 0, 4 / 3], rtol=1e-6)
        values[4] = -500
        revised, _, _ = cycle_features(times, values)
        np.testing.assert_array_equal(features[:4], revised[:4])
