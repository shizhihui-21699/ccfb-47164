"""遗址工作流端到端 + 口语助手 / 仿真模型 / 工具循环测试。"""
import json
import os
import unittest
from unittest.mock import patch

import _bootstrap  # noqa: F401

from radiocarbon.agent import (
    Assistant,
    HttpModelClient,
    ModelReply,
    ScriptedModel,
    SimulatedModel,
    ToolCall,
    extract_age_sigma,
    extract_deltar,
    extract_sample_ids,
)
from radiocarbon.pipeline import run_site_analysis
from radiocarbon.tools import Tool, ToolRegistry


def _analysis():
    # 模块级缓存：pipeline 含 LOO 多次序列拟合，整组测试只跑一次
    if not hasattr(_analysis, "_cache"):
        _analysis._cache = run_site_analysis()
    return _analysis._cache


class TestSitePipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a = _analysis()

    def test_site_structure(self):
        self.assertEqual(self.a.site.site_id, "qingquan")
        self.assertEqual(len(self.a.site.units), 4)
        self.assertEqual(sum(len(u.samples) for u in self.a.site.units), 9)
        # 老→新顺序
        self.assertEqual([u.id for u in self.a.site.ordered_units_old_to_young()],
                         ["U4", "U3", "U2", "U1"])

    def test_marine_corrections_applied(self):
        q15 = next(st for ua in self.a.unit_analyses for st in ua.stages
                   if st.sample.id == "Q15")
        q16 = next(st for ua in self.a.unit_analyses for st in ua.stages
                   if st.sample.id == "Q16")
        self.assertIsNotNone(q15.correction)
        self.assertAlmostEqual(q15.eff_age, 1230.0, places=1)
        self.assertAlmostEqual(q16.eff_age, 1190.0, places=1)

    def test_combine_decisions(self):
        u3 = self.a.unit_analysis("U3")
        self.assertTrue(u3.combine_all.combinable)
        self.assertAlmostEqual(u3.combine_all.weighted_mean, 1720.2, delta=0.2)

        u2 = self.a.unit_analysis("U2")
        self.assertFalse(u2.combine_all.combinable)
        self.assertEqual(u2.excluded_ids, ["Q20"])
        self.assertEqual(u2.core_sample_ids, ["Q15", "Q16"])
        self.assertIsNotNone(u2.core_combine)
        self.assertTrue(u2.core_combine.combinable)

        u1 = self.a.unit_analysis("U1")
        self.assertFalse(u1.combine_all.combinable)
        self.assertEqual(u1.excluded_ids, ["Q18"])
        # 锚点解析为 Q17 作为 U1 代表
        self.assertEqual(u1.backbone_event.age_bp, 1040)

    def test_backbone_sequence_narrows_and_is_consistent(self):
        self.assertEqual([p.event.unit for p in self.a.backbone.posteriors],
                         ["U4", "U3", "U2", "U1"])
        self.assertGreater(self.a.backbone.mean_agreement, 90)
        med = [p.constrained_median for p in self.a.backbone.posteriors]
        self.assertGreater(med[0], med[1] > med[2] > med[3])
        q11 = self.a.backbone.event_by_id("U4")
        main = max((s for s in q11.constrained_segments_95 if s.mass >= 0.005),
                   key=lambda s: s.mass)
        self.assertGreater(main.mass, 0.85)

    def test_diagnoses_direction(self):
        diag = {d.sample_id: d for d in self.a.diagnoses}
        self.assertEqual(set(diag), {"Q20", "Q18"})
        self.assertEqual(diag["Q20"].diagnosis, "晚期侵入")
        self.assertEqual(diag["Q18"].diagnosis, "早期残留")
        self.assertGreater(diag["Q20"].p_younger_conflict, 0.99)
        self.assertGreater(diag["Q18"].p_older_conflict, 0.99)
        self.assertIn("362", diag["Q20"].detail)   # 与 U1 中位的年龄差
        self.assertIn("1363", diag["Q18"].detail)  # 与直接下伏 U2 的年龄差

    def test_loo_recommendation(self):
        self.assertIsNotNone(self.a.loo)
        self.assertEqual(self.a.loo.recommended_id, "Q18")

    def test_report_and_dict_serializable(self):
        from radiocarbon.report import render_site_report, render_chat_summary
        report = render_site_report(self.a)
        for phrase in ("海洋储存库", "χ²", "贝叶斯序列",
                       "晚期侵入", "早期残留", "留一法", "1798", "Q11"):
            self.assertIn(phrase, report)
        summary = render_chat_summary(self.a)
        self.assertIn("晚期侵入", summary)
        self.assertIn("早期残留", summary)
        # 整个结构化结果可 JSON 序列化（工具消息要走 JSON）
        json.dumps(self.a.to_dict(), ensure_ascii=False)


class TestChineseParsing(unittest.TestCase):
    def test_extract_age_sigma(self):
        pairs = extract_age_sigma("Q12=1700±28、Q13=1735±26、Q14=1725±35")
        self.assertEqual(pairs, [(1700.0, 28.0), (1735.0, 26.0), (1725.0, 35.0)])

    def test_extract_deltar_and_ids(self):
        self.assertEqual(extract_deltar("ΔR=-90±30"), (-90.0, 30.0))
        self.assertEqual(extract_sample_ids("Q15 和 q16 还有 Q20"), ["Q15", "Q16", "Q20"])


class TestSimulatedAgent(unittest.TestCase):
    def setUp(self):
        self.registry = ToolRegistry()

    def test_calibration_question_calls_tool_and_answers(self):
        assistant = Assistant(registry=self.registry, model=SimulatedModel())
        result = assistant.ask("我有个炭屑 1798±30 BP，帮我校准，看看是不是多段区间？")
        self.assertEqual(len(result.tool_records), 1)
        rec = result.tool_records[0]
        self.assertEqual(rec.name, "calibrate_c14")
        self.assertTrue(rec.observation["ok"])
        self.assertIn("3 段", result.answer)
        self.assertIn("公元前", result.answer)

    def test_marine_question(self):
        assistant = Assistant(registry=self.registry, model=SimulatedModel())
        result = assistant.ask("贝壳 Q15 原始 1540±30，ΔR=-90±30，先扣海洋效应再校准。")
        self.assertEqual(result.tool_records[0].name, "date_marine_sample")
        self.assertIn("1230", result.answer)

    def test_combine_question(self):
        assistant = Assistant(registry=self.registry, model=SimulatedModel())
        result = assistant.ask(
            "第三层三个木炭 Q12=1700±28、Q13=1735±26、Q14=1725±35，能合并吗？")
        self.assertEqual(result.tool_records[0].name, "combine_measurements")
        self.assertIn("可以合并", result.answer)

    def test_site_question_runs_full_workflow(self):
        assistant = Assistant(registry=self.registry, model=SimulatedModel())
        result = assistant.ask("把青泉遗址按地层叠压做贝叶斯序列，判断异常样品是侵入还是残留、剔除哪个。")
        self.assertEqual(len(result.tool_records), 1)
        rec = result.tool_records[0]
        self.assertEqual(rec.name, "analyze_site")
        self.assertTrue(rec.observation["ok"])
        payload = rec.observation["result"]
        self.assertIn("report_text", payload)
        self.assertIn("晚期侵入", result.answer)
        self.assertIn("早期残留", result.answer)

    def test_help_and_unknown(self):
        a1 = Assistant(registry=self.registry, model=SimulatedModel())
        r1 = a1.ask("你能做什么？")
        self.assertEqual(r1.tool_records, [])
        self.assertIn("碳十四测年助手", r1.answer)

        a2 = Assistant(registry=self.registry, model=SimulatedModel())
        r2 = a2.ask("今天天气怎么样")
        self.assertEqual(r2.tool_records, [])
        self.assertIn("测年", r2.answer)


class TestToolLoopWithScriptedModel(unittest.TestCase):
    def test_multi_step_loop_and_unknown_tool_error(self):
        registry = ToolRegistry()
        # 注册一个测试用 echo 工具
        registry._register(Tool(
            name="echo_test",
            description="测试用",
            parameters={"type": "object", "properties": {"x": {"type": "number"}}},
            func=lambda x=0: {"echo": x, "text": f"echo={x}"}))
        script = ScriptedModel([
            ModelReply(content="先调工具", tool_calls=[ToolCall("c1", "echo_test", {"x": 42})]),
            ModelReply(content="工具结果已收到，最终答复 done。"),
        ])
        assistant = Assistant(registry=registry, model=script)
        result = assistant.ask("测试多轮工具循环")
        self.assertEqual(result.answer, "工具结果已收到，最终答复 done。")
        self.assertEqual(len(result.tool_records), 1)
        self.assertEqual(result.tool_records[0].observation["result"]["echo"], 42)
        self.assertEqual(script.calls[0]["tool_calls"], ["echo_test"])

    def test_unknown_tool_returns_envelope_error(self):
        registry = ToolRegistry()
        obs = registry.call("does_not_exist", {})
        self.assertFalse(obs["ok"])
        self.assertIn("未知工具", obs["error"])


class TestHttpAdapterConfig(unittest.TestCase):
    def test_missing_base_url_raises(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(RuntimeError):
                HttpModelClient()


if __name__ == "__main__":
    unittest.main()
