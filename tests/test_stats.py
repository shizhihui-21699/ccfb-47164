"""统计工具测试：χ² 生存函数与加权平均。"""

import math
import unittest

from c14assistant.stats_utils import chi2_critical, chi2_sf, weighted_mean


class TestChi2(unittest.TestCase):
    def test_zero_statistic(self):
        self.assertAlmostEqual(chi2_sf(0.0, 1), 1.0)

    def test_known_critical_value_df1(self):
        # χ²_1 的 95% 临界值 = 3.8414588...
        self.assertAlmostEqual(chi2_sf(3.841458820694124, 1), 0.05, places=3)
        self.assertAlmostEqual(chi2_critical(1, 0.05), 3.8415, places=2)

    def test_large_statistic_tiny_p(self):
        self.assertLess(chi2_sf(163.52, 1), 1e-30)

    def test_l4_combine_p_known(self):
        # C4a/C4b 合并 T=0.8889, df=1 -> p≈0.346
        p = chi2_sf(0.8889, 1)
        self.assertTrue(0.30 < p < 0.40, p)

    def test_monotone(self):
        prev = 1.0
        for t in (0.1, 1.0, 2.0, 5.0, 10.0, 20.0):
            p = chi2_sf(t, 3)
            self.assertLessEqual(p, prev + 1e-12)
            prev = p


class TestWeightedMean(unittest.TestCase):
    def test_equal_sigmas(self):
        mean, sigma = weighted_mean([2770.0, 2730.0], [30.0, 30.0])
        self.assertAlmostEqual(mean, 2750.0)
        self.assertAlmostEqual(sigma, 30.0 / math.sqrt(2))

    def test_weighted(self):
        mean, sigma = weighted_mean([100.0, 102.0], [10.0, 2.0])
        # 高精度样品权重 25 倍
        self.assertGreater(mean, 101.5)
        self.assertAlmostEqual(sigma, 1.0 / math.sqrt(1 / 100 + 1 / 4), places=6)

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            weighted_mean([1.0], [0.0])
        with self.assertRaises(ValueError):
            weighted_mean([1.0, 2.0], [1.0])


if __name__ == "__main__":
    unittest.main()
