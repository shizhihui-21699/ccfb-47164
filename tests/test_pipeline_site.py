"""遗址级管线与工具注册表测试（锁定演示场景的关键结论）。"""

import unittest

from c14assistant.pipeline import analyze_site
from c14assistant.tools import build_default_registry


class TestSitePipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = analyze_site()

    def test_story_exclusions_and_directions(self):
        d = self.d
        self.assertEqual(d["primary_recommended_remove"], "C1R")
        self.assertEqual(d["recommended_exclusion_order"], ["C1R", "C2X"])
        screens = {s["sample_id"]: s for s in d["suspect_screen"]}
        self.assertEqual(screens["C1R"]["direction"], "early_residual")
        self.assertEqual(screens["C2X"]["direction"], "late_intrusion")
        self.assertLess(screens["C1R"]["agreement_index"], 10)
        self.assertLess(screens["C2X"]["agreement_index"], 60)
        # C1R 破坏度最大 -> 单次剔除收益最高
        self.assertGreater(
            screens["C1R"]["damage_pp"], screens["C2X"]["damage_pp"]
        )

    def test_backbone_narrows_c3_to_single_segment(self):
        bb = self.d["backbone_sequence"]
        self.assertGreater(bb["fit_score_mean"], 85)
        c3 = next(e for e in bb["events"] if e["id"] == "L3")
        self.assertEqual(len(c3["constrained_hdr95"]), 1)
        r = c3["constrained_hdr95"][0]
        # 收窄到高原段：古老端 ~2730 cal BP（约前 780），年轻端 ~2360（约前 410）
        self.assertTrue(2700 < r["cal_bp_old"] < 2760, r)
        self.assertTrue(2330 < r["cal_bp_young"] < 2400, r)
        self.assertIn("公元前", r["label"])

        # 约束前 C3 确实是两段不相连区间
        l3 = next(n for n in self.d["unit_pipeline"] if n["unit"] == "L3")
        self.assertGreaterEqual(len(l3["calibration"]["hdr_95"]), 2)

    def test_l4_combine_recorded(self):
        l4 = next(n for n in self.d["unit_pipeline"] if n["unit"] == "L4")
        self.assertIsNotNone(l4["combine"])
        self.assertTrue(l4["combine"]["combinable"])
        self.assertAlmostEqual(l4["combine"]["combined_c14_age"], 2750.0, places=1)

    def test_exclude_parameter(self):
        d2 = analyze_site(exclude=["C1R"])
        ids = [s["sample_id"] for s in d2["suspect_screen"]]
        self.assertNotIn("C1R", ids)
        self.assertIn("C2X", ids)
        self.assertEqual(d2["excluded"], ["C1R"])
        # 报告数据结构可 JSON 序列化（工具层会 json.dumps）
        import json
        json.dumps(d2, ensure_ascii=False)


class TestToolRegistry(unittest.TestCase):
    def test_schemas_and_site_tool(self):
        reg = build_default_registry()
        names = reg.names()
        for n in ("calibrate_c14", "correct_marine_reservoir", "combine_unit",
                  "analyze_site_sequence"):
            self.assertIn(n, names)
        schemas = reg.schemas()
        self.assertEqual(len(schemas), 4)
        self.assertTrue(all(s["type"] == "function" for s in schemas))

    def test_calibrate_tool(self):
        reg = build_default_registry()
        out = reg.call("calibrate_c14", {"age": 2450, "sigma": 25, "sample_id": "C3"})
        self.assertNotIn("error", out)
        self.assertGreaterEqual(len(out["hdr_95"]), 2)

    def test_reservoir_then_calibrate_chain_tools(self):
        reg = build_default_registry()
        rc = reg.call("correct_marine_reservoir", {
            "age": 2970, "sigma": 35, "delta_r": 120, "delta_r_sigma": 40,
            "sample_id": "BH-07"})
        self.assertAlmostEqual(rc["corrected_c14_age"], 2450)
        cal = reg.call("calibrate_c14", {
            "age": rc["corrected_c14_age"],
            "sigma": rc["corrected_c14_sigma"]})
        self.assertGreaterEqual(len(cal["hdr_95"]), 2)

    def test_unknown_tool_and_bad_args(self):
        reg = build_default_registry()
        self.assertIn("error", reg.call("nope", {}))
        out = reg.call("combine_unit", {"samples": []})
        self.assertIn("error", out)


if __name__ == "__main__":
    unittest.main()
