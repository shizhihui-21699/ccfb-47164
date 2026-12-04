"""碳十四测年助手命令行。

用法：
    python3 -m radiocarbon.cli ask "1798±30 BP 校准一下"
    python3 -m radiocarbon.cli ask "青泉遗址整体序列分析，异常样品剔哪个"
    python3 -m radiocarbon.cli repl              # 多轮口语对话
    python3 -m radiocarbon.cli demo              # 一键演示全部能力
    python3 -m radiocarbon.cli report            # 打印青泉遗址完整分析报告
    python3 -m radiocarbon.cli selftest          # 运行单元测试
"""

from __future__ import annotations

import argparse
import sys
import unittest
from pathlib import Path

from .agent import Assistant, SimulatedModel
from .tools import ToolRegistry


def _print_ask(question: str, as_json: bool = False) -> int:
    assistant = Assistant(registry=ToolRegistry(), model=SimulatedModel())
    result = assistant.ask(question)
    if as_json:
        import json
        print(json.dumps({
            "question": result.question,
            "answer": result.answer,
            "tool_calls": [
                {"name": r.name, "arguments": r.arguments,
                 "ok": r.observation.get("ok"),
                 "error": r.observation.get("error")}
                for r in result.tool_records
            ],
        }, ensure_ascii=False, indent=2))
        return 0
    print("=" * 78)
    print(f"研究员：{question}")
    for i, rec in enumerate(result.tool_records, 1):
        obs = rec.observation
        status = "成功" if obs.get("ok") else f"失败：{obs.get('error')}"
        print(f"  [工具 {i}] {rec.name}({_fmt_args(rec.arguments)}) → {status}")
    print("-" * 78)
    print(result.answer)
    print("=" * 78)
    return 0


def _fmt_args(args: dict) -> str:
    parts = []
    for k, v in args.items():
        s = repr(v)
        if len(s) > 100:
            s = s[:97] + "..."
        parts.append(f"{k}={s}")
    return ", ".join(parts)


def _repl() -> int:
    print("碳十四测年助手（仿真模型替身）。输入问题回车；输入 exit/quit 退出；"
          "输入 demo 看完整演示。")
    assistant = Assistant(registry=ToolRegistry(), model=SimulatedModel())
    while True:
        try:
            question = input("\n研究员 › ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见。")
            return 0
        if not question:
            continue
        if question in ("exit", "quit", "退出"):
            print("再见。")
            return 0
        if question == "demo":
            from examples.run_demo import run_demo
            run_demo()
            continue
        try:
            result = assistant.ask(question)
        except Exception as exc:  # 对话中任何意外都不应让 REPL 崩溃
            print(f"[助手出错] {type(exc).__name__}: {exc}")
            continue
        for i, rec in enumerate(result.tool_records, 1):
            obs = rec.observation
            status = "成功" if obs.get("ok") else f"失败：{obs.get('error')}"
            print(f"  [调用工具 {i}] {rec.name} → {status}")
        print("\n助手：")
        print(result.answer)


def _report() -> int:
    from .pipeline import run_site_analysis
    from .report import render_site_report
    analysis = run_site_analysis()
    print(render_site_report(analysis))
    return 0


def _demo() -> int:
    from examples.run_demo import run_demo
    run_demo()
    return 0


def _selftest() -> int:
    tests_dir = Path(__file__).resolve().parent.parent / "tests"
    loader = unittest.TestLoader()
    suite = loader.discover(str(tests_dir), pattern="test_*.py")
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="radiocarbon",
        description="碳十四测年助手（纯标准库 / 内网可运行 / 仿真模型替身）")
    sub = parser.add_subparsers(dest="command")

    p_ask = sub.add_parser("ask", help="用一句口语提问并作答")
    p_ask.add_argument("question", help="研究员的问题（中文）")
    p_ask.add_argument("--json", action="store_true", help="以 JSON 输出")

    sub.add_parser("repl", help="交互式多轮对话")
    sub.add_parser("demo", help="运行端到端演示")
    sub.add_parser("report", help="打印青泉遗址完整分析报告")
    sub.add_parser("selftest", help="运行单元测试")

    args = parser.parse_args(argv)
    if args.command == "ask":
        return _print_ask(args.question, as_json=args.json)
    if args.command == "repl":
        return _repl()
    if args.command == "demo":
        return _demo()
    if args.command == "report":
        return _report()
    if args.command == "selftest":
        return _selftest()
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
