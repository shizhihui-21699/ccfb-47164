"""CLI 子进程冒烟测试。"""

import os
import subprocess
import sys
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class TestCli(unittest.TestCase):
    def test_ask_one_shot(self):
        env = dict(os.environ, PYTHONPATH=REPO_ROOT)
        proc = subprocess.run(
            [sys.executable, "-m", "c14assistant.cli", "ask",
             "C3 木炭 2450±25 帮我校准，看有几段区间"],
            cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("校准结果", proc.stdout)
        self.assertIn("互不相连", proc.stdout)

    def test_demo_flag(self):
        env = dict(os.environ, PYTHONPATH=REPO_ROOT)
        proc = subprocess.run(
            [sys.executable, "-m", "c14assistant.cli", "demo"],
            cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=180,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("演示结束", proc.stdout)
        self.assertIn("贝叶斯地层序列", proc.stdout)


if __name__ == "__main__":
    unittest.main()
