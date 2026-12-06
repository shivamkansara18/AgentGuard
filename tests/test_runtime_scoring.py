import unittest

import numpy as np

from agentguard.runtime.scoring import _missing_feature_rate


class RuntimeOODTests(unittest.TestCase):
    def test_missing_mask_rates_match_offline_float32_boundaries(self):
        columns = tuple(range(23))
        for observed_count in range(len(columns) + 1):
            with self.subTest(observed_count=observed_count):
                values = (1.0,) * observed_count + (0.0,) * (
                    len(columns) - observed_count
                )
                offline = float(
                    (1.0 - np.asarray([values], dtype=np.float32).mean(axis=1))[0]
                )
                self.assertEqual(_missing_feature_rate(values, columns), offline)
