"""贝叶斯序列模型测试：DP 精确解对拍暴力枚举、收窄性质、异常评估。"""
import itertools
import unittest

import _bootstrap  # noqa: F401

from radiocarbon.curve import DEFAULT_CURVE_PATH, CalibrationCurve, curve_from_points
from radiocarbon.calibrate import likelihood_vector, normalize
from radiocarbon.sequence import (
    SeqEvent,
    assess_outliers,
    build_ordered_sequence,
)


class TestDPBruteForce(unittest.TestCase):
    """用小网格曲线把前向-后向边缘分布与暴力枚举联合后验对拍。"""

    def test_two_event_chain_matches_bruteforce(self):
        # 一条简单单调-ish 的小曲线，网格步长 5 年，域 600–900
        curve = curve_from_points(
            [(600, 560), (700, 640), (800, 720), (900, 800)],
            sigma=15.0, name="对拍曲线")
        step = 5.0
        grid = []
        t = 600.0
        while t <= 900.0 + 1e-9:
            grid.append(t)
            t += step
        e_old = SeqEvent("OLD", "老事件", 700, 25)
        e_new = SeqEvent("NEW", "新事件", 620, 25)
        res = build_ordered_sequence([e_old, e_new], curve, step=step)

        l0 = normalize(likelihood_vector(700, 25, curve, grid))
        l1 = normalize(likelihood_vector(620, 25, curve, grid))
        m = len(grid)
        # 链中 OLD 在前（应更老，cal BP 更大、下标更大）：合法 j_old >= j_new
        joint = {}
        z = 0.0
        for a in range(m):  # OLD 下标
            for b in range(m):  # NEW 下标
                if a >= b:
                    w = l0[a] * l1[b]
                    joint[(a, b)] = w
                    z += w
        marg_old_brute = [sum(w for (a, b), w in joint.items() if a == j) / z
                          for j in range(m)]
        marg_new_brute = [sum(w for (a, b), w in joint.items() if b == j) / z
                          for j in range(m)]
        for got, exp in zip(res.posteriors[0].constrained_density, marg_old_brute):
            self.assertAlmostEqual(got, exp, places=9)
        for got, exp in zip(res.posteriors[1].constrained_density, marg_new_brute):
            self.assertAlmostEqual(got, exp, places=9)
        # 证据为正且后验归一
        self.assertGreater(res.evidence, 0)
        for p in res.posteriors:
            self.assertAlmostEqual(sum(p.constrained_density), 1.0, places=9)
            self.assertGreaterEqual(p.agreement, 0.0)
            self.assertLessEqual(p.agreement, 100.0)


class TestQingquanBackbone(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.curve = CalibrationCurve.load_csv(DEFAULT_CURVE_PATH)
        # 与 data/qingquan_site.json 经校正/合并后的骨架一致的数值
        cls.events = [
            SeqEvent("U4", "第④层 Q11", 1798, 30, unit="U4"),
            SeqEvent("U3", "第③层三样品合并", 1720.2, 16.7, unit="U3", role="combined"),
            SeqEvent("U2", "第②层贝壳鱼骨合并", 1211.3, 31.0, unit="U2", role="combined"),
            SeqEvent("U1", "第①层 Q17", 1040, 25, unit="U1"),
        ]
        cls.res = build_ordered_sequence(cls.events, cls.curve, step=1.0)

    def test_model_agreement_high(self):
        self.assertGreater(self.res.mean_agreement, 90)
        self.assertGreater(self.res.min_agreement, 80)

    def test_medians_follow_stratigraphic_order(self):
        med = [p.constrained_median for p in self.res.posteriors]
        for a, b in zip(med, med[1:]):
            self.assertGreater(a, b, "老→新中位 cal BP 应严格递减")
        self.assertGreater(med[0], 2300)   # U4 被收窄到平台老段
        self.assertAlmostEqual(med[3], 1054, delta=10)

    def test_q11_narrows_to_plateau_segment(self):
        q11 = self.res.event_by_id("U4")
        segs = [s for s in q11.constrained_segments_95 if s.mass >= 0.005]
        main = max(segs, key=lambda s: s.mass)
        self.assertGreater(main.mass, 0.85)          # 质量集中到平台主段
        self.assertGreater(main.older_cal_bp, 2400)
        self.assertLess(main.younger_cal_bp, 2200)
        # 相比单样 3 段，序列后验的主峰一致性高
        self.assertGreater(q11.agreement, 70)

    def test_adjacent_violation_metrics_in_range(self):
        self.assertEqual(len(self.res.adjacent_violation), 3)
        for v in self.res.adjacent_violation:
            self.assertGreaterEqual(v, 0.0)
            self.assertLessEqual(v, 1.0)


class TestOutlierAssessment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.curve = CalibrationCurve.load_csv(DEFAULT_CURVE_PATH)
        # 管线第五遍使用的诊断链
        cls.chain = [
            SeqEvent("U4", "U4", 1798, 30, unit="U4"),
            SeqEvent("U3", "U3", 1720.2, 16.7, unit="U3"),
            SeqEvent("U2", "U2", 1211.3, 31.0, unit="U2"),
            SeqEvent("Q20", "U2 可疑木炭", 700, 30, unit="U2"),
            SeqEvent("U1", "U1 Q17", 1040, 25, unit="U1"),
            SeqEvent("Q18", "U1 可疑木炭", 1990, 30, unit="U1"),
        ]

    def test_loo_recommends_q18_and_flags_both_outliers(self):
        a = assess_outliers(self.chain, self.curve, threshold=55, step=2.0)
        self.assertEqual(a.recommended_id, "Q18")
        self.assertIn("Q18", a.candidate_ids)
        self.assertIn("Q20", a.candidate_ids)
        rows = {r.event.id: r for r in a.rows}
        self.assertLess(rows["Q18"].agreement_full, 10)
        self.assertLess(rows["Q20"].agreement_full, 10)
        # 每个事件都有 LOO 重拟合平均一致性
        for r in a.rows:
            self.assertIsNotNone(r.loo_mean_agreement)
            self.assertGreater(r.loo_mean_agreement, 0)


if __name__ == "__main__":
    unittest.main()
