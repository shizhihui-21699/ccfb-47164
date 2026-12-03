"""贝叶斯序列 DP 与一致性/剔除分析测试（合成数据，确定性）。"""

import math
import unittest

from c14assistant.agreement import (
    analyze_sequence,
    classify_direction,
    overlap_agreement,
)
from c14assistant.sequence import SequenceEvent, sequence_posteriors

GRID = [1400 + i for i in range(1901)]  # 1400..3300 cal BP


def gaussian_mass(center: float, sd: float) -> list[float]:
    w = [math.exp(-0.5 * ((t - center) / sd) ** 2) for t in GRID]
    s = sum(w)
    return [x / s for x in w]


def make_event(eid: str, center: float, sd: float, label: str = "") -> SequenceEvent:
    return SequenceEvent(
        id=eid, label=label or eid, grid=GRID, mass=gaussian_mass(center, sd)
    )


class TestSequenceDP(unittest.TestCase):
    def test_ordered_tight_dates_recovered(self):
        # 链从老到新：2900 > 2500 > 2100 > 1700（cal BP），彼此不冲突
        events = [
            make_event("E1", 2900, 8),
            make_event("E2", 2500, 8),
            make_event("E3", 2100, 8),
            make_event("E4", 1700, 8),
        ]
        posts, z = sequence_posteriors(events)
        self.assertGreater(z, 0)
        medians = [p.constrained_median_bp for p in posts]
        # 顺序保持（BP 应递减）
        for a, b in zip(medians, medians[1:]):
            self.assertGreaterEqual(a, b - 1.0)
        # 紧数据下中位数回到真值附近
        for p, true in zip(posts, [2900, 2500, 2100, 1700]):
            self.assertAlmostEqual(p.constrained_median_bp, true, delta=15,
                                   msg=(p.event_id, p.constrained_median_bp))

    def test_order_constraint_pulls_conflicting_event(self):
        # E2 的数据偏年轻（1900），但它位于 E1(2900) 与 E3(2100) 之间；
        # 顺序 k_E1 >= k_E2 >= k_E3 要求 E2 不年轻于 E3(2100)，
        # 约束后 E2 中位数应被推向更古老一侧（>= ~2050）。
        events = [
            make_event("E1", 2900, 10),
            make_event("E2", 1900, 12),
            make_event("E3", 2100, 10),
        ]
        posts, _ = sequence_posteriors(events)
        e2 = posts[1]
        self.assertGreater(e2.constrained_median_bp, 2000)
        # 约束后分布与无约束分布的重叠应明显小于 1
        ov = overlap_agreement(events[1].mass, e2.mass)
        self.assertLess(ov, 80)


class TestAgreement(unittest.TestCase):
    def test_overlap_extremes(self):
        m = gaussian_mass(2500, 20)
        self.assertAlmostEqual(overlap_agreement(m, m), 100.0, places=6)
        other = gaussian_mass(1500, 20)
        self.assertLess(overlap_agreement(m, other), 1.0)

    def test_direction_classification(self):
        d, delta = classify_direction(1500.0, 1700.0)  # 无约束更年轻
        self.assertEqual(d, "late_intrusion")
        self.assertLess(delta, 0)
        d, delta = classify_direction(3000.0, 2200.0)  # 无约束更古老
        self.assertEqual(d, "early_residual")
        d, _ = classify_direction(2500.0, 2490.0)
        self.assertEqual(d, "consistent")

    def test_analyze_sequence_removes_gross_residual_at_end(self):
        # 干净主干 + 链尾一个偏古老的“残留”样品（矛盾量级与真实校准尾部相容，
        # 不会在 1 年网格上精确下溢为 0）
        events = [
            make_event("L4", 2900, 25),
            make_event("C3", 2500, 25),
            make_event("C2", 2150, 25),
            make_event("C1", 1700, 25),
            make_event("BAD", 2300, 30),  # 最年轻槽位却比 C1 老约 600 年
        ]
        ana = analyze_sequence(events)
        self.assertIsNotNone(ana.recommended_remove, ana.recommendation_reason)
        # 留一排名第一应是 BAD
        self.assertEqual(ana.loo[0].removed_id, "BAD")
        # 贪心第一步剔除 BAD，最终回到 4 个主干事件且整体一致性高
        self.assertTrue(ana.greedy_steps, "应产生贪心剔除步骤")
        self.assertEqual(ana.greedy_steps[0].removed_id, "BAD")
        self.assertEqual(ana.retained_ids, ["L4", "C3", "C2", "C1"])
        self.assertGreater(ana.final_score, 85)
        # 基线中 BAD 一致性低且方向为早期残留
        bad_ag = ana.agreement_of("BAD")
        self.assertLess(bad_ag.agreement, 60)
        self.assertEqual(bad_ag.direction, "early_residual")


if __name__ == "__main__":
    unittest.main()
