#!/usr/bin/env python3
"""命令行入口。

用法：
    python3 -m c14assistant.cli ask "C3 2450±25 帮我校准"
    python3 -m c14assistant.cli demo
    python3 -m c14assistant.cli            # 交互式 REPL
"""

from __future__ import annotations

import argparse
import sys

from .agent import Agent


def _one_shot(question: str, show_tools: bool) -> int:
    agent = Agent()
    ans = agent.ask(question, echo_tools=show_tools)
    print(ans)
    return 0


def _repl() -> int:
    agent = Agent()
    print("碳十四测年助手（离线仿真模型）。输入问题后回车；:quit 退出，:reset 清空上下文，:tools 查看工具。")
    while True:
        try:
            text = input("\n研究员> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            continue
        if text in (":quit", ":exit", "quit", "exit"):
            break
        if text == ":reset":
            agent.reset()
            print("（上下文已清空）")
            continue
        if text == ":tools":
            for name in agent.registry.names():
                print(" -", name)
            continue
        try:
            ans = agent.ask(text, echo_tools=False)
            print("\n助手：")
            print(ans)
        except Exception as e:  # REPL 不应因单次提问崩溃
            print(f"[处理失败] {type(e).__name__}: {e}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="c14assistant",
        description="考古研究所碳十四测年助手（纯标准库、可内网离线运行）",
    )
    sub = parser.add_subparsers(dest="cmd")

    p_ask = sub.add_parser("ask", help="单轮提问并打印回答")
    p_ask.add_argument("question", nargs="+", help="研究员的口语问题（可加引号）")
    p_ask.add_argument("--show-tools", action="store_true", help="打印工具调用过程")

    sub.add_parser("demo", help="运行内置完整场景演示")

    args = parser.parse_args(argv)

    if args.cmd == "ask":
        return _one_shot(" ".join(args.question), args.show_tools)
    if args.cmd == "demo":
        from .demo_scenarios import run_demo

        run_demo()
        return 0
    return _repl()


if __name__ == "__main__":
    sys.exit(main())
