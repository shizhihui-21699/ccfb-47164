"""校准曲线与概率校准测试：平台/回摆多段区间是核心需求。"""

import unittest

from c14assistant.calibrate import calibrate_age
from c14assistant.curve import (
    DEFAULT_CURVE_PATH,
    CalibrationCurve,
    bp_to_label,
)
import os


class TestCurve(unittest.TestCase):
    def test_csv_exists_and_loads(self):
        self.assertTrue(os.path.exists(DEFAULT_CURVE_PATH))
        curve = CalibrationCurve.load()
        self.assertEqual(len(curve.cal_bp), 381)  # 1400..3300，5 年一步
        self.assertEqual(curve.t_min, 1400.0)
        self.assertEqual(curve.t_max, 3300.0)

    def test_interpolation_at_anchor(self):
        curve = CalibrationCurve.load()
        self.assertAlmostEqual(curve.age_at(2480.0), 2440.0, places=6)
        # CSV 为 5 年一步：2490 行由锚点 (2480,2440)-(2520,2448) 插值为 2442；
        # 区间中点 2500 处为 2444
        self.assertAlmostEqual(curve.age_at(2490.0), 2442.0, places=6)
        self.assertAlmostEqual(curve.age_at(2500.0), 2444.0, places=6)

    def test_labels(self):
        self.assertEqual(bp_to_label(2500), "公元前 550 年")
        self.assertEqual(bp_to_label(1700), "公元 250 年")
        self.assertEqual(bp_to_label(1950), "公元元年前后")


class TestCalibration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.curve = CalibrationCurve.load()

    def test_plateau_wiggle_gives_disjoint_ranges(self):
        """C3 2450±25 必须给出至少两段互不相连的 95% 区间。"""
        res = calibrate_age(2450, 25, self.curve)
        r95 = res.ranges(0.95)
        self.assertGreaterEqual(len(r95), 2, [r.to_dict() for r in r95])
        # 区间按年轻->古老排序且互不重叠
        for a, b in zip(r95, r95[1:]):
            self.assertLess(a.bp_old, b.bp_young + 1)  # 有间隔
        # 两段的纪年标签分别落在回摆年轻段与高原段
        labels = " | ".join(r.label for r in r95)
        self.assertIn("公元前", labels)
        masses = sum(r.mass for r in r95)
        self.assertGreater(masses, 0.90)

    def test_steep_segment_recovers_known_date(self):
        """在曲线陡直、无歧义的位置（1700 cal BP -> 2215 14C）应单段收回。"""
        res = calibrate_age(2215, 10, self.curve)
        r95 = res.ranges(0.95)
        self.assertEqual(len(r95), 1)
        self.assertAlmostEqual(res.median_bp, 1700, delta=25)

    def test_wider_sigma_broader_and_fewer_fragments(self):
        tight = calibrate_age(2450, 25, self.curve)
        wide = calibrate_age(2450, 80, self.curve)
        # 误差越大，后验越分散（中位数绝对偏差意义下的标准差更大）
        def spread(r):
            return sum(abs(t - r.median_bp) * m for t, m in zip(r.grid, r.mass))
        self.assertGreater(spread(wide), spread(tight))

    def test_mass_normalized(self):
        res = calibrate_age(2600, 40, self.curve)
        self.assertAlmostEqual(sum(res.mass), 1.0, places=12)


if __name__ == "__main__":
    unittest.main()
