"""海洋储库校正与同单位合并检验测试。"""

import math
import unittest

from c14assistant.combine import combine_samples
from c14assistant.reservoir import correct_reservoir
from c14assistant.site_data import MARINE_SAMPLES, COMBINE_GROUPS


class TestReservoir(unittest.TestCase):
    def test_shell_bh07_correction(self):
        m = next(x for x in MARINE_SAMPLES if x["id"] == "BH-07")
        rc = correct_reservoir(
            m["age"], m["sigma"], m["delta_r"], m["delta_r_sigma"], m["global_r"]
        )
        self.assertEqual(rc.total_offset, 520.0)
        self.assertAlmostEqual(rc.corrected_age, 2450.0)
        self.assertAlmostEqual(rc.corrected_sigma, math.hypot(35, 40), places=6)

    def test_fish_correction(self):
        rc = correct_reservoir(2860, 40, 80, 30, 400)
        self.assertAlmostEqual(rc.corrected_age, 2380.0)
        self.assertAlmostEqual(rc.corrected_sigma, math.hypot(40, 30), places=6)

    def test_delta_only_style(self):
        # 只给 ΔR、不给全球 R（global_r=0）时也能工作
        rc = correct_reservoir(2500, 30, 100, 20, global_r=0)
        self.assertEqual(rc.corrected_age, 2400.0)
        self.assertAlmostEqual(rc.corrected_sigma, math.hypot(30, 20))


class TestCombine(unittest.TestCase):
    def test_l4_pair_combinable(self):
        res = combine_samples(COMBINE_GROUPS["L4"])
        self.assertTrue(res.combinable)
        self.assertAlmostEqual(res.mean_age, 2750.0)
        self.assertAlmostEqual(res.mean_sigma, 30 / math.sqrt(2), places=6)
        self.assertAlmostEqual(res.p_value, 0.3458, places=2)

    def test_bad_unit_rejected(self):
        res = combine_samples(COMBINE_GROUPS["BAD-UNIT"])
        self.assertFalse(res.combinable)
        self.assertEqual(res.df, 1)
        self.assertLess(res.p_value, 1e-20)
        self.assertTrue(res.pairwise[0]["significant_at_2sigma"])

    def test_identical_samples(self):
        res = combine_samples([
            {"id": "a", "age": 2000, "sigma": 20},
            {"id": "b", "age": 2000, "sigma": 20},
        ])
        self.assertTrue(res.combinable)
        self.assertAlmostEqual(res.t_stat, 0.0)
        self.assertEqual(res.p_value, 1.0)

    def test_single_sample(self):
        res = combine_samples([{"id": "s", "age": 1000, "sigma": 10}])
        self.assertTrue(res.combinable)
        self.assertEqual(res.mean_age, 1000)
        self.assertEqual(res.mean_sigma, 10)


if __name__ == "__main__":
    unittest.main()
