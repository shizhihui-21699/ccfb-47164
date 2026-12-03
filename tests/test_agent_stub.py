"""Agent + 仿真模型替身的端到端口语流程测试。"""

import unittest

from c14assistant.agent import Agent
from c14assistant.demo_scenarios import SCRIPTED_QUESTIONS
from c14assistant.llm_stub import StubModelClient, detect_intent


class TestIntentParser(unittest.TestCase):
    def test_intents(self):
        self.assertEqual(detect_intent(SCRIPTED_QUESTIONS[0]), "calibrate")
        self.assertEqual(detect_intent(SCRIPTED_QUESTIONS[1]), "marine")
        self.assertEqual(detect_intent(SCRIPTED_QUESTIONS[2]), "combine")
        self.assertEqual(detect_intent(SCRIPTED_QUESTIONS[3]), "sequence")
        self.assertEqual(detect_intent(SCRIPTED_QUESTIONS[4]), "sequence")
        self.assertEqual(detect_intent(SCRIPTED_QUESTIONS[5]), "combine")


class TestAgentScriptedFlow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.agent = Agent(model=StubModelClient())
        cls.answers = []
        for q in SCRIPTED_QUESTIONS:
            cls.answers.append(cls.agent.ask(q))

    def test_q1_multi_range_answer(self):
        a = self.answers[0]
        self.assertIn("2 段互不相连", a)
        self.assertIn("公元前", a)
        self.assertIn("公元", a)  # 年轻回摆段跨入公元前后
        self.assertIn("后验概率", a)
        tool_names = [e.name for e in self.agent.trace if e.kind == "tool_call"]
        self.assertIn("calibrate_c14", tool_names)

    def test_q2_marine_chain(self):
        a = self.answers[1]
        self.assertIn("海洋储库校正", a)
        self.assertIn("520", a)
        self.assertIn("2450±53", a)
        names = [e.name for e in self.agent.trace if e.kind == "tool_call"]
        # 储库校正 -> 校准 的链式调用
        self.assertIn("correct_marine_reservoir", names)
        self.assertIn("calibrate_c14", names)
        idx_res = names.index("correct_marine_reservoir")
        self.assertGreater(names.index("calibrate_c14", idx_res), idx_res)

    def test_q3_combine_then_calibrate_context_isolated(self):
        a = self.answers[2]
        self.assertIn("可合并", a)
        self.assertIn("2750±21.2", a)
        self.assertIn("公元前 10", a)  # 约公元前 1000 年
        # 不应串入 Q2 的贝壳储库上下文
        self.assertNotIn("BH-07", a)
        self.assertNotIn("海洋储库校正", a)

    def test_q4_sequence_decision(self):
        a = self.answers[3]
        self.assertIn("贝叶斯地层序列", a)
        self.assertIn("C1R", a)
        self.assertIn("C2X", a)
        self.assertIn("早期残留", a)
        self.assertIn("晚期侵入", a)
        self.assertIn("收窄", a)
        self.assertIn("单一高原段", a)
        # 调用了遗址序列工具
        seq_calls = [e for e in self.agent.trace
                     if e.kind == "tool_call" and e.name == "analyze_site_sequence"]
        self.assertTrue(seq_calls)
        self.assertEqual(seq_calls[0].arguments.get("exclude"), [])

    def test_q5_followup_exclude(self):
        a = self.answers[4]
        self.assertIn("已剔除：C1R", a)
        seq_calls = [e for e in self.agent.trace
                     if e.kind == "tool_call" and e.name == "analyze_site_sequence"]
        self.assertEqual(seq_calls[-1].arguments.get("exclude"), ["C1R"])
        self.assertIn("C2X", a)

    def test_q6_non_combinable(self):
        a = self.answers[5]
        self.assertIn("不能简单合并", a)
        self.assertIn("Ux-1", a)
        self.assertIn("p=0.0000", a)


if __name__ == "__main__":
    unittest.main()
