"""工具注册表：把碳十四分析能力暴露给模型（function-calling）。

每个工具是一个纯函数处理器 + JSON Schema 描述。仿真模型替身（llm_stub）
和未来的内网真实模型（llm_http.HttpModelClient）都通过同一个
ToolRegistry 调用工具，Agent 循环不关心模型来源。
"""

from __future__ import annotations

import json
import traceback
from dataclasses import dataclass
from typing import Any, Callable

from .calibrate import CalibrationCurve, calibrate_age
from .combine import combine_samples
from .pipeline import analyze_site
from .reservoir import correct_reservoir

Handler = Callable[..., dict[str, Any]]


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Handler

    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


def _tool_calibrate(
    age: float,
    sigma: float,
    sample_id: str = "",
    curve_path: str | None = None,
    **_: Any,
) -> dict[str, Any]:
    curve = CalibrationCurve.load(curve_path) if curve_path else CalibrationCurve.load()
    res = calibrate_age(float(age), float(sigma), curve)
    out = res.to_dict()
    out["sample_id"] = sample_id
    return out


def _tool_reservoir(
    age: float,
    sigma: float,
    delta_r: float = 0.0,
    delta_r_sigma: float = 0.0,
    global_r: float = 400.0,
    global_r_sigma: float = 0.0,
    sample_id: str = "",
    material: str = "贝壳",
    **_: Any,
) -> dict[str, Any]:
    rc = correct_reservoir(
        age=float(age),
        sigma=float(sigma),
        delta_r=float(delta_r),
        delta_r_sigma=float(delta_r_sigma),
        global_r=float(global_r),
        global_r_sigma=float(global_r_sigma),
        sample_id=sample_id,
        material=material,
    )
    return rc.to_dict()


def _tool_combine(samples: list[dict[str, Any]], alpha: float = 0.05, **_: Any) -> dict[str, Any]:
    if not isinstance(samples, list) or not samples:
        raise ValueError("samples 必须是非空列表，每项含 id/age/sigma")
    cr = combine_samples(samples, alpha=float(alpha))
    return cr.to_dict()


def _tool_site_sequence(exclude: list[str] | None = None, **_: Any) -> dict[str, Any]:
    return analyze_site(exclude=exclude or [])


CALIBRATE_SCHEMA = {
    "type": "object",
    "properties": {
        "age": {"type": "number", "description": "碳十四测年值（^14C yr BP），海洋样品须先扣除储库效应"},
        "sigma": {"type": "number", "description": "测年值 1σ 不确定度（年）"},
        "sample_id": {"type": "string", "description": "样品编号，如 C3、BH-07"},
    },
    "required": ["age", "sigma"],
}

RESERVOIR_SCHEMA = {
    "type": "object",
    "properties": {
        "age": {"type": "number", "description": "海洋样品实测 ^14C 年龄"},
        "sigma": {"type": "number", "description": "实测 1σ 误差"},
        "delta_r": {"type": "number", "description": "局地海洋储库偏差 ΔR（年），无则 0"},
        "delta_r_sigma": {"type": "number", "description": "ΔR 的 1σ 误差"},
        "global_r": {"type": "number", "description": "全球海洋平均储库年龄 R，简化默认 400"},
        "global_r_sigma": {"type": "number", "description": "全球 R 的误差，默认 0"},
        "sample_id": {"type": "string"},
        "material": {"type": "string", "description": "贝壳/鱼骨等"},
    },
    "required": ["age", "sigma"],
}

COMBINE_SCHEMA = {
    "type": "object",
    "properties": {
        "samples": {
            "type": "array",
            "description": "同一单位的多个样品",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "age": {"type": "number"},
                    "sigma": {"type": "number"},
                },
                "required": ["id", "age", "sigma"],
            },
        },
        "alpha": {"type": "number", "description": "显著性水平，默认 0.05"},
    },
    "required": ["samples"],
}

SITE_SEQUENCE_SCHEMA = {
    "type": "object",
    "properties": {
        "exclude": {
            "type": "array",
            "items": {"type": "string"},
            "description": "需要从分析中剔除的样品/事件 id（如二次分析时指定 C1R、C2X）；首次完整分析留空",
        }
    },
    "required": [],
}


def build_default_registry() -> "ToolRegistry":
    return ToolRegistry(
        [
            ToolSpec(
                name="calibrate_c14",
                description=(
                    "把一个碳十四年龄（±误差）用简化校准曲线校准为日历年后验分布，"
                    "返回中位数与 68%/95% HDR 区间；曲线有平台和回摆时会返回多段互不相连的日历年区间。"
                    "海洋样品必须先调用 correct_marine_reservoir。"
                ),
                parameters=CALIBRATE_SCHEMA,
                handler=_tool_calibrate,
            ),
            ToolSpec(
                name="correct_marine_reservoir",
                description=(
                    "对贝壳、鱼骨等海洋来源样品扣除海洋储存库效应（全球 R + 局地 ΔR），"
                    "传播误差，返回校正后的 ^14C 年龄与误差；之后应调用 calibrate_c14。"
                ),
                parameters=RESERVOIR_SCHEMA,
                handler=_tool_reservoir,
            ),
            ToolSpec(
                name="combine_unit",
                description=(
                    "检验同一地层单位的多个碳十四样品能否合并：逆方差加权平均 + χ² 一致性检验，"
                    "返回合并年龄、T、自由度、p 值与是否可合并。"
                ),
                parameters=COMBINE_SCHEMA,
                handler=_tool_combine,
            ),
            ToolSpec(
                name="analyze_site_sequence",
                description=(
                    "对青溪遗址演示数据执行完整贝叶斯地层序列分析：单位合并检验、叠压顺序 DP 建模、"
                    "区间收窄、各样品一致性指数、侵入/残留方向判定、留一剔除排名与建议剔除顺序。"
                    "当研究员询问整个遗址/地层序列/剔除哪个样品时调用。"
                ),
                parameters=SITE_SEQUENCE_SCHEMA,
                handler=_tool_site_sequence,
            ),
        ]
    )


class ToolRegistry:
    def __init__(self, specs: list[ToolSpec]):
        self._specs = {s.name: s for s in specs}

    def names(self) -> list[str]:
        return list(self._specs)

    def schemas(self) -> list[dict[str, Any]]:
        return [s.schema() for s in self._specs.values()]

    def get(self, name: str) -> ToolSpec | None:
        return self._specs.get(name)

    def call(self, name: str, arguments: dict[str, Any] | str | None) -> dict[str, Any]:
        spec = self._specs.get(name)
        if spec is None:
            return {"error": f"未知工具 {name}", "available": self.names()}
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError as e:
                return {"error": f"工具参数不是合法 JSON: {e}"}
        arguments = arguments or {}
        if not isinstance(arguments, dict):
            return {"error": "工具参数必须是对象"}
        try:
            return spec.handler(**arguments)
        except Exception as e:  # 工具错误不应杀掉对话循环
            return {
                "error": f"{type(e).__name__}: {e}",
                "tool": name,
                "traceback": traceback.format_exc(limit=3),
            }
