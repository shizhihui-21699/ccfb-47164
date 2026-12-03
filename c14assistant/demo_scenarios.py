"""内置演示场景：模拟研究员在终端里用口语连续提问。

运行：
    python3 demo.py                 # 从仓库根目录
    python3 -m c14assistant.cli demo
"""

from __future__ import annotations

import sys

from .agent import Agent

SCRIPTED_QUESTIONS: list[str] = [
    # 1. 单点校准：平台+回摆 -> 多段不相连区间
    "C3 这个木炭样品的碳十四年龄是 2450±25 年，测量误差 25 年。"
    "帮我校准一下，看看对应哪些日历年？曲线有平台和回摆，会不会分出好几段互不相连的区间？",
    # 2. 海洋样品：先扣储库效应，再校准（链式两次工具调用）
    "我们有个贝壳样品 BH-07，实测碳十四年龄 2970±35，它是海相样品，"
    "当地 ΔR 大概是 120±40。贝壳和鱼骨是不是要先扣海洋储存库效应？扣完再帮我校准。",
    # 3. 同单位合并检验 + 合并后校准（链式）
    "④层同一个灶址出了两个木炭：C4a 是 2770±30，C4b 是 2730±30。"
    "同一单位的多个样品先做合并检验，看能不能合并；如果可以，把合并后的年代也校准出来。",
    # 4. 全遗址贝叶斯序列 + 一致性 + 剔除决策（核心场景）
    "现在把整个青溪遗址按地层叠压关系做贝叶斯序列建模：④层最下，往上依次是③层、②层、①层。"
    "用一致性指数检查每个样品，判断低一致性的是晚期侵入还是早期残留，"
    "告诉我该剔除哪个、剔除后区间怎么收窄。",
    # 5. 多轮跟进：指定剔除 C1R 后重跑
    "好的，那就先把 C1R 剔除，用剩下的数据重新跑一遍序列分析。",
    # 6. 一组故意不一致的同单位样品 -> 不能合并
    "另外同一单位还有一组样品：Ux-1 是 2050±25，Ux-2 是 2530±28，帮我检验能不能合并。",
]


def run_demo(show_tool_calls: bool = True) -> None:
    print("=" * 78)
    print("  考古研究所 · 碳十四测年助手 —— 离线仿真演示")
    print("  模型：StubModelClient（规则替身，接口与内网真实模型一致）")
    print("  曲线：data/curve_simplified.csv（简化段，含平台与回摆）")
    print("=" * 78)

    agent = Agent()  # 同一个 Agent 保持多轮上下文

    for i, q in enumerate(SCRIPTED_QUESTIONS, 1):
        print("\n" + "─" * 78)
        print(f"🧑 研究员（问题 {i}/{len(SCRIPTED_QUESTIONS)}）：")
        print(f"   {q}")
        print("─" * 78)
        answer = agent.ask(q, echo_tools=show_tool_calls)
        print("🤖 助手：")
        for line in answer.splitlines():
            print(f"   {line}")

    print("\n" + "=" * 78)
    print("  演示结束。可运行 `python3 -m c14assistant.cli` 进入自由提问，")
    print("  或 `python3 -m unittest discover -s tests -v` 运行测试。")
    print("=" * 78)


if __name__ == "__main__":
    run_demo()
