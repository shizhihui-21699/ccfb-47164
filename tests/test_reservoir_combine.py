"""海洋储存库校正与同单位合并检验测试。"""
import math
import unittest

import _bootstrap  # noqa: F401

from radiocarbon.reservoir import correct_marine_reservoir, is_marine_material
from radiocarbon.combine import (
    Measurement,
    chi2_sf,
    combine_measurements,
)


class TestReservoir(unittest.TestCase):
    def test_marine_detection(self):
        self.assertTrue(is_marine_material("贝壳"))
        self.assertTrue(is_marine_material("牡蛎壳"))
        self.assertTrue(is_marine_material("鱼骨"))
        self.assertTrue(is_marine_material("shell"))
        self.assertFalse(is_marine_material("木炭"))
        self.assertFalse(is_marine_material("炭化植物种子"))
        self.assertFalse(is_marine_material(None))

    def test_correction_math(self):
        c = correct_marine_reservoir(1540, 30, "贝壳",
                                     delta_r=-90, delta_r_sigma=30, r_global=400)
        self.assertEqual(c.reservoir_offset, 310)
        self.assertAlmostEqual(c.corrected_age, 1230.0, places=6)
        self.assertAlmostEqual(c.corrected_sigma, math.hypot(30, 30), places=6)

    def test_default_delta_r_uncertainty(self):
        c = correct_marine_reservoir(1000, 20, "鱼骨")
        self.assertEqual(c.reservoir_offset, 400)  # ΔR 默认 0
        self.assertAlmostEqual(c.corrected_age, 600.0)
        self.assertAlmostEqual(c.corrected_sigma, math.hypot(20, 100))


class TestCombine(unittest.TestCase):
    def test_chi2_sf_known_value(self):
        # χ²=3.841, df=1 的上侧概率约 0.05
        self.assertAlmostEqual(chi2_sf(3.841459, 1), 0.05, delta=1e-3)
        self.assertAlmostEqual(chi2_sf(0.0, 2), 1.0, places=9)
        self.assertGreater(chi2_sf(100.0, 2), 0.0)
        self.assertLess(chi2_sf(100.0, 2), 1e-20)

    def test_equal_sigma_two_samples(self):
        r = combine_measurements([(1000, 40), (1080, 40)])
        self.assertAlmostEqual(r.weighted_mean, 1040.0)
        self.assertAlmostEqual(r.sigma_mean, 40 / math.sqrt(2))
        self.assertAlmostEqual(r.chi2, 2.0)  # 各贡献 1
        self.assertEqual(r.df, 1)
        self.assertTrue(r.combinable)

    def test_u3_replicates_pass(self):
        r = combine_measurements([
            Measurement(1700, 28, "Q12", "木炭"),
            Measurement(1735, 26, "Q13", "木炭"),
            Measurement(1725, 35, "Q14", "种子"),
        ], alpha=0.05)
        self.assertAlmostEqual(r.weighted_mean, 1720.2, delta=0.2)
        self.assertAlmostEqual(r.sigma_mean, 16.7, delta=0.2)
        self.assertAlmostEqual(r.chi2, 0.86, delta=0.05)
        self.assertGreater(r.p_value, 0.5)
        self.assertTrue(r.combinable)

    def test_u1_conflicting_pair_fails(self):
        r = combine_measurements([(1040, 25), (1990, 30)])
        self.assertFalse(r.combinable)
        self.assertGreater(r.chi2, 500)
        self.assertLess(r.p_value, 1e-100)

    def test_accepts_dict_and_raises_on_single(self):
        r = combine_measurements([{"age_bp": 1000, "sigma": 20, "id": "A"},
                                  {"age": 1020, "sigma": 20}])
        self.assertTrue(r.combinable)
        with self.assertRaises(ValueError):
            combine_measurements([(1000, 20)])


if __name__ == "__main__":
    unittest.main()
