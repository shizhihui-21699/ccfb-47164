"""曲线与单样校准测试：平台/回摆 → 多段不相连 HPD 区间。"""
import unittest

import _bootstrap  # noqa: F401

from radiocarbon.curve import DEFAULT_CURVE_PATH, CalibrationCurve, cal_bp_to_label
from radiocarbon.calibrate import calibrate_age


class TestCurve(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.curve = CalibrationCurve.load_csv(DEFAULT_CURVE_PATH)

    def test_curve_loaded_and_sorted(self):
        self.assertEqual(self.curve.knot_count(), 26)
        self.assertEqual(self.curve.young_edge, 400.0)
        self.assertEqual(self.curve.old_edge, 2800.0)
        # 严格递增
        self.assertTrue(all(b > a for a, b in
                            zip(self.curve.cal_bp, self.curve.cal_bp[1:])))

    def test_interpolation_and_domain(self):
        self.assertAlmostEqual(self.curve.c14_at(2330), 1798.0, places=6)
        # 线性插值中点
        self.assertAlmostEqual(self.curve.c14_at(2295), (1800 + 1798) / 2, places=6)
        with self.assertRaises(Exception):
            self.curve.c14_at(100)

    def test_year_label(self):
        self.assertEqual(cal_bp_to_label(2276), "公元前 326 年")
        self.assertEqual(cal_bp_to_label(1054), "公元 896 年")
        self.assertEqual(cal_bp_to_label(1950), "公元 0 年")


class TestCalibration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.curve = CalibrationCurve.load_csv(DEFAULT_CURVE_PATH)

    def test_q11_has_three_disconnected_95_segments(self):
        r = calibrate_age(1798, 30, self.curve, step=1.0)
        segs95 = r.hpd[0.95]
        self.assertEqual(len(segs95), 3, f"Q11 应给出 3 段，实际 {len(segs95)}")
        # 段按老→新排序，互不重叠且之间有间隙
        for s in segs95:
            self.assertGreater(s.width_years, 20)
        # 主段是平台段，质量约 71%，覆盖 ~2162–2488
        main = max(segs95, key=lambda s: s.mass)
        self.assertAlmostEqual(main.mass, 0.711, delta=0.03)
        self.assertGreater(main.older_cal_bp, 2450)
        self.assertLess(main.younger_cal_bp, 2200)
        # 三段质量之和接近 0.95
        self.assertGreater(sum(s.mass for s in segs95), 0.94)
        # 密度归一化
        self.assertAlmostEqual(sum(r.density), 1.0, places=9)

    def test_q17_single_segment(self):
        r = calibrate_age(1040, 25, self.curve, step=1.0)
        self.assertEqual(len(r.hpd[0.95]), 1)
        self.assertAlmostEqual(r.median_cal_bp, 1054, delta=6)

    def test_q20_q18_outliers_calibrate_to_expected_sides(self):
        q20 = calibrate_age(700, 30, self.curve, step=1.0)
        q18 = calibrate_age(1990, 30, self.curve, step=1.0)
        self.assertLess(q20.median_cal_bp, 760)       # 很年轻（公元后）
        self.assertGreater(q18.median_cal_bp, 2550)    # 很老（公元前）

    def test_invalid_sigma(self):
        with self.assertRaises(ValueError):
            calibrate_age(1000, 0, self.curve)


if __name__ == "__main__":
    unittest.main()
