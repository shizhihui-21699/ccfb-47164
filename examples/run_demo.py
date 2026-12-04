"""青泉遗址端到端演示：口语提问 → 仿真模型选择工具 → 工具执行 → 中文作答。

可直接运行：``python3 examples/run_demo.py``
或通过 CLI：``python3 -m radiocarbon.cli demo``
"""

from __future__ import annotations

import sys
from pathlib import Path

# 允许直接 `python3 examples/run_demo.py` 运行时找到仓库内的 radiocarbon 包
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from radiocarbon.agent import Assistant, SimulatedModel  # noqa: E402
from radiocarbon.tools import ToolRegistry  # noqa: E402

DEMO_QUESTIONS = [
    (
        "单样校准（平台+回摆 → 多段区间）",
        "我这边有个底层炭屑样品，常规碳十四年龄是 1798±30 BP，"
        "用所里那段简化校准曲线帮我校准一下，看看日历年区间，是不是对应好几段不相连的区间？",
    ),
    (
        "海洋储存库校正（贝壳）",
        "这是贝丘层出土的一枚贝壳 Q15，原始测年 1540±30 BP，"
        "当地 ΔR=-90±30 年、全球海洋储存库按 400 年算，先扣海洋储存库效应再校准。",
    ),
    (
        "同单位多样品合并检验（第三层三件木炭）",
        "第三层灰坑有三个木炭样品：Q12=1700±28、Q13=1735±26、Q14=1725±35，"
        "都出自同一个单位，先检验一下能不能合并。",
    ),
    (
        "遗址级完整工作流（序列 + 合并 + 海洋 + 剔样）",
        "帮我把青泉遗址这批样品整体搭一个碳十四年代框架：按地层叠压先后做贝叶斯序列把区间收窄；"
        "同一单位的多个样品先检验能否合并；贝壳和鱼骨先扣海洋储存库效应；"
        "一致性指数过低的样品判断是晚期侵入还是早期残留，看看剔除哪个让整体最合理。",
    ),
]


def _print_separator(title: str | None = None) -> None:
    print("\n" + "=" * 84)
    if title:
        print(title)
        print("-" * 84)


def run_demo(print_full_report: bool = True) -> None:
    print("""
##############################################################################
#        考古研究所 · 碳十四测年助手 —— 端到端演示（纯标准库 / 内网可运行）      #
#  模型：SimulatedModel 仿真接口替身（中文意图→工具调用），可替换为内网模型     #
#  曲线：data/calibration_curve_simple.csv（简化合成曲线，含平台与回摆）        #
#  遗址：data/qingquan_site.json（青泉遗址，虚构教学数据）                      #
##############################################################################
""")
    registry = ToolRegistry()
    for idx, (scene, question) in enumerate(DEMO_QUESTIONS, 1):
        _print_separator(f"场景 {idx}：{scene}")
        print(f"研究员口语提问：\n  「{question}」\n")
        assistant = Assistant(registry=registry, model=SimulatedModel())
        result = assistant.ask(question)
        for i, rec in enumerate(result.tool_records, 1):
            obs = rec.observation
            status = "执行成功" if obs.get("ok") else f"执行失败：{obs.get('error')}"
            print(f"  ▶ 模型调用工具 {i}: {rec.name}")
            print(f"    参数: {_fmt(rec.arguments)}")
            print(f"    状态: {status}")
        print("\n  助手答复：")
        for line in result.answer.splitlines():
            print(f"    {line}")
        # 最后一个全站场景：打印完整报告（含全部数值表与工具轨迹）
        if print_full_report and idx == len(DEMO_QUESTIONS):
            site_rec = result.tool_records[-1]
            report = (site_rec.observation.get("result") or {}).get("report_text")
            if report:
                _print_separator("工具产出的完整中文分析报告")
                print(report)
    _print_separator("演示结束")
    print("后续可运行：")
    print("  python3 -m radiocarbon.cli ask \"你的问题\"   # 单轮口语问答")
    print("  python3 -m radiocarbon.cli repl               # 多轮对话")
    print("  python3 -m radiocarbon.cli report             # 查看完整报告")
    print("  python3 -m radiocarbon.cli selftest           # 运行测试")


def _fmt(args: dict) -> str:
    parts = []
    for k, v in args.items():
        s = repr(v)
        if len(s) > 160:
            s = s[:157] + "..."
        parts.append(f"{k}={s}")
    return ", ".join(parts)


if __name__ == "__main__":
    run_demo()
