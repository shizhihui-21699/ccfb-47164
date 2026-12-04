"""暴露给对话模型的工具注册表。

每个工具是一个纯 Python 函数，入参为 JSON 可序列化的基本类型，
返回 JSON 可序列化的结果字典，并附带面向研究员的中文 ``text`` / ``answer``。
:class:`radiocarbon.agent.Assistant` 负责“模型 → 工具调用 → 观测 → 模型答复”
的循环；仿真模型与未来接入的内网真实模型都使用同一套工具 schema。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .calibrate import calibrate_age
from .combine import combine_measurements
from .curve import DEFAULT_CURVE_PATH, CalibrationCurve
from .pipeline import run_site_analysis
from .report import render_chat_summary, render_site_report
from .reservoir import correct_marine_reservoir
from .sequence import SeqEvent, assess_outliers, build_ordered_sequence
from .site import Site, load_site


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    func: Callable[..., dict[str, Any]]

    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


def _events_from_dicts(items: list[dict[str, Any]]) -> list[SeqEvent]:
    events: list[SeqEvent] = []
    for i, d in enumerate(items):
        events.append(
            SeqEvent(
                id=str(d.get("id") or f"E{i + 1}"),
                name=str(d.get("name") or d.get("id") or f"事件{i + 1}"),
                age_bp=float(d["age_bp"]),
                sigma=float(d.get("sigma", 30.0)),
                unit=str(d.get("unit", "")),
                material=str(d.get("material", "")),
                role=str(d.get("role", "sample")),
            )
        )
    return events


class ToolRegistry:
    """工具集合 + 统一调度。"""

    def __init__(self, curve: CalibrationCurve | None = None, site: Site | None = None):
        self.curve = curve or CalibrationCurve.load_csv(
            DEFAULT_CURVE_PATH, name="简化校准曲线（教学段·含平台与回摆）")
        self._site = site
        self._site_id = site.site_id if site is not None else "qingquan"
        self._tools: dict[str, Tool] = {}
        self._register_builtins()

    # ---- 站点缓存 ---------------------------------------------------------
    def get_site(self, site_id: str = "qingquan") -> Site:
        if self._site is None or (site_id and site_id != self._site_id):
            self._site = load_site()  # 目前随包只有青泉演示站
            self._site_id = self._site.site_id
        return self._site

    # ---- 注册 -------------------------------------------------------------
    def _register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def _register_builtins(self) -> None:
        self._register(Tool(
            name="calibrate_c14",
            description=(
                "把一个常规碳十四年龄（¹⁴C BP ± 误差）用简化校准曲线校准为日历年概率分布，"
                "返回 68%/95% 最高密度区间（HPD，可能是多段互不相连的区间）、峰位与中文报告。"
                "当曲线有平台/回摆时，一个年龄可能对应多段离散区间。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "age_bp": {"type": "number", "description": "常规 14C 年龄（BP，距 1950）"},
                    "sigma": {"type": "number", "description": "测年 1σ 误差（年），默认 30"},
                    "confidence": {"type": "number", "description": "可信水平，默认 0.95"},
                    "step": {"type": "number", "description": "日历年网格步长（年），默认 1"},
                },
                "required": ["age_bp"],
            },
            func=self._tool_calibrate,
        ))

        self._register(Tool(
            name="date_marine_sample",
            description=(
                "贝壳、鱼骨等海洋样品的定年工具：先扣除海洋储存库效应 "
                "R=R_global+ΔR（误差按平方和传播），再用校准曲线校准，"
                "一次返回校正量与校准区间。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "age_bp": {"type": "number", "description": "原始常规 14C 年龄 BP"},
                    "sigma": {"type": "number", "description": "原始测年 1σ 误差"},
                    "material": {"type": "string", "description": "材料，如 贝壳 / 鱼骨"},
                    "delta_r": {"type": "number", "description": "区域海洋储库偏差 ΔR（年），默认 0"},
                    "delta_r_sigma": {"type": "number", "description": "ΔR 的 1σ 不确定度，默认 100"},
                    "r_global": {"type": "number", "description": "全球平均海洋储库年龄，默认 400"},
                    "step": {"type": "number", "description": "网格步长，默认 1"},
                },
                "required": ["age_bp", "sigma"],
            },
            func=self._tool_date_marine,
        ))

        self._register(Tool(
            name="correct_marine_reservoir",
            description="仅做海洋储存库效应校正（不校准），返回校正后年龄与传播误差。",
            parameters={
                "type": "object",
                "properties": {
                    "age_bp": {"type": "number"},
                    "sigma": {"type": "number"},
                    "material": {"type": "string", "default": "贝壳"},
                    "delta_r": {"type": "number", "default": 0},
                    "delta_r_sigma": {"type": "number", "default": 100},
                    "r_global": {"type": "number", "default": 400},
                },
                "required": ["age_bp", "sigma"],
            },
            func=self._tool_correct_marine,
        ))

        self._register(Tool(
            name="combine_measurements",
            description=(
                "对同一单位 / 同一事件的多个测年值做逆方差加权平均与卡方同质性检验"
                "（Ward-Wilson）。p≥alpha 判定可合并并返回合并年龄；否则不能直接合并。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "measurements": {
                        "type": "array",
                        "description": "测年值列表，每项 {id?, age_bp, sigma, material?}",
                        "items": {"type": "object"},
                    },
                    "alpha": {"type": "number", "description": "显著性水平，默认 0.05"},
                    "unit_name": {"type": "string", "description": "单位名称（用于报告）"},
                },
                "required": ["measurements"],
            },
            func=self._tool_combine,
        ))

        self._register(Tool(
            name="build_sequence",
            description=(
                "按地层叠压先后（事件列表必须按从老/深到新/浅排列）做贝叶斯序列建模："
                "网格前向-后向精确求解每个事件的顺序约束后验，把多段校准区间收窄，"
                "返回各事件约束后验区间与一致性指数。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "events": {
                        "type": "array",
                        "description": "有序事件列表（老→新），每项 {id, name?, age_bp, sigma, unit?, material?}",
                        "items": {"type": "object"},
                    },
                    "step": {"type": "number", "default": 1},
                },
                "required": ["events"],
            },
            func=self._tool_build_sequence,
        ))

        self._register(Tool(
            name="assess_outliers",
            description=(
                "对有序序列做一致性指数（原始校准后验与序列约束后验的交叠度）评估，"
                "并对每个事件做留一法（LOO）重拟合排名，结合层位邻接关系诊断"
                "晚期侵入（年代比上覆层还新）或早期残留（年代比下伏层还老），"
                "给出剔除哪个样品整体最合理的建议。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "events": {"type": "array", "items": {"type": "object"}},
                    "threshold": {"type": "number", "default": 60,
                                 "description": "一致性警戒阈值（0-100）"},
                    "step": {"type": "number", "default": 1},
                },
                "required": ["events"],
            },
            func=self._tool_assess_outliers,
        ))

        self._register(Tool(
            name="load_site",
            description="载入内置的青泉遗址演示数据（地层单位、样品、海洋校正参数与备注）。",
            parameters={
                "type": "object",
                "properties": {"site_id": {"type": "string", "default": "qingquan"}},
            },
            func=self._tool_load_site,
        ))

        self._register(Tool(
            name="analyze_site",
            description=(
                "对青泉遗址运行完整碳十四分析工作流：海洋校正 → 同单位合并检验/LOO 核心搜索 "
                "→ 地层序贝叶斯骨架 → 一致性与侵入/残留诊断 → 留一法剔样比较，"
                "返回结构化结果、完整中文报告 report_text 与对话摘要 answer。"
                "当研究员要求对整个遗址 / 整套样品做序列建模与异常判断时使用。"
            ),
            parameters={
                "type": "object",
                "properties": {"site_id": {"type": "string", "default": "qingquan"}},
            },
            func=self._tool_analyze_site,
        ))

    # ---- schema / 调度 ----------------------------------------------------
    def schemas(self) -> list[dict[str, Any]]:
        return [t.schema() for t in self._tools.values()]

    def names(self) -> list[str]:
        return list(self._tools.keys())

    def call(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        arguments = arguments or {}
        tool = self._tools.get(name)
        if tool is None:
            return {"ok": False, "error": f"未知工具：{name}；可用：{', '.join(self.names())}"}
        try:
            result = tool.func(**arguments)
            return {"ok": True, "tool": name, "result": result}
        except Exception as exc:  # 工具错误不应杀死对话循环
            return {"ok": False, "tool": name, "error": f"{type(exc).__name__}: {exc}"}

    # ---- 工具实现 ---------------------------------------------------------
    def _tool_calibrate(self, age_bp: float, sigma: float = 30.0,
                        confidence: float = 0.95, step: float = 1.0) -> dict[str, Any]:
        levels = tuple(sorted({0.68, float(confidence)}))
        res = calibrate_age(float(age_bp), float(sigma), self.curve,
                            step=float(step), levels=levels)
        data = res.to_dict()
        data["text"] = res.render()
        return data

    def _tool_date_marine(self, age_bp: float, sigma: float, material: str = "贝壳",
                          delta_r: float = 0.0, delta_r_sigma: float = 100.0,
                          r_global: float = 400.0, step: float = 1.0) -> dict[str, Any]:
        corr = correct_marine_reservoir(
            float(age_bp), float(sigma), material=material,
            delta_r=float(delta_r), delta_r_sigma=float(delta_r_sigma),
            r_global=float(r_global))
        cal = calibrate_age(corr.corrected_age, corr.corrected_sigma, self.curve,
                            step=float(step))
        text = corr.render() + "\n\n" + cal.render(title="【扣除海洋储存库效应后的校准结果】")
        return {
            "reservoir_correction": corr.to_dict(),
            "calibration": cal.to_dict(),
            "text": text,
        }

    def _tool_correct_marine(self, age_bp: float, sigma: float, material: str = "贝壳",
                             delta_r: float = 0.0, delta_r_sigma: float = 100.0,
                             r_global: float = 400.0) -> dict[str, Any]:
        corr = correct_marine_reservoir(
            float(age_bp), float(sigma), material=material,
            delta_r=float(delta_r), delta_r_sigma=float(delta_r_sigma),
            r_global=float(r_global))
        data = corr.to_dict()
        data["text"] = corr.render()
        return data

    def _tool_combine(self, measurements: list[dict[str, Any]], alpha: float = 0.05,
                      unit_name: str = "同一单位") -> dict[str, Any]:
        res = combine_measurements(measurements, alpha=float(alpha))
        data = res.to_dict()
        data["text"] = res.render(unit_name=unit_name)
        return data

    def _tool_build_sequence(self, events: list[dict[str, Any]], step: float = 1.0) -> dict[str, Any]:
        seq_events = _events_from_dicts(events)
        res = build_ordered_sequence(seq_events, self.curve, step=float(step))
        data = res.to_dict()
        data["text"] = res.render()
        return data

    def _tool_assess_outliers(self, events: list[dict[str, Any]], threshold: float = 60.0,
                              step: float = 1.0) -> dict[str, Any]:
        seq_events = _events_from_dicts(events)
        assessment = assess_outliers(seq_events, self.curve,
                                     threshold=float(threshold), step=float(step))
        data = assessment.to_dict()
        data["text"] = assessment.render()
        return data

    def _tool_load_site(self, site_id: str = "qingquan") -> dict[str, Any]:
        site = self.get_site(site_id)
        lines = [f"【遗址数据】{site.name}", site.description,
                 f"曲线：{site.curve_name or site.curve_relpath}"]
        for u in site.ordered_units_old_to_young():
            lines.append(f"- {u.id} {u.name}（order={u.order}，{u.period_hint}）："
                         + "，".join(f"{s.id}({s.material} {s.age_bp}±{s.sigma}"
                                    f"{'，海洋' if s.is_marine else ''})" for s in u.samples))
        return {"site": site.to_dict(), "text": "\n".join(lines)}

    def _tool_analyze_site(self, site_id: str = "qingquan") -> dict[str, Any]:
        site = self.get_site(site_id)
        analysis = run_site_analysis(site=site, curve=self.curve)
        report = render_site_report(analysis)
        answer = render_chat_summary(analysis)
        return {
            "analysis": analysis.to_dict(),
            "report_text": report,
            "answer": answer,
        }


def dumps_json(obj: Any) -> str:
    """工具观测统一 JSON 序列化（中文不转义）。"""
    return json.dumps(obj, ensure_ascii=False, default=str)
