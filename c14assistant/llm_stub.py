"""仿真模型接口替身（Stub Model Client）。

所里内网与互联网隔离，真实大模型端点暂不可用，因此用这个**确定性规则替身**
模拟一个具备 function-calling 能力的模型：
- 第一轮：把研究员的中文口语解析为意图与参数，产出工具调用；
- 工具返回后：根据上一个工具结果决定下一步（如储库校正后接着校准、
  合并通过后接着校准），或用 answer 渲染器生成最终中文回答。

它实现与真实模型客户端相同的 ``complete(messages, tools) -> ModelResponse``
接口；接入内网模型时只需在 Agent 构造时传入 ``HttpModelClient``
（见 llm_http.py），工具层与对话循环无需改动。

注意：这里的“解析”是为了让离线演示与测试可重复；真实模型负责自由抽取参数，
工具的数值计算全部在 c14assistant 的算法模块中完成，替身不做任何数值推断。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from . import answer
from .site_data import MARINE_SAMPLES, SAMPLE_REGISTRY

# ---------------------------------------------------------------------------
# 数据结构（与 OpenAI chat/completions 的 tool_calls 子集对齐）
# ---------------------------------------------------------------------------


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class ModelResponse:
    content: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)


# ---------------------------------------------------------------------------
# 中文参数抽取
# ---------------------------------------------------------------------------

_PAIR_RE = re.compile(r"(\d{3,5}(?:\.\d+)?)\s*±\s*(\d{1,3}(?:\.\d+)?)")
_PAIR_CN_RE = re.compile(r"(\d{3,5}(?:\.\d+)?)\s*(?:正负|±)\s*(\d{1,3}(?:\.\d+)?)")
_NAMED_PAIR_RE = re.compile(
    r"([A-Za-z]{1,6}[-_]?\d{1,3}[A-Za-z]?)"
    r"[^0-9±]{0,12}?"
    r"(\d{3,5}(?:\.\d+)?)\s*±\s*(\d{1,3}(?:\.\d+)?)"
)
_ID_TOKEN_RE = re.compile(r"[A-Za-z]{1,6}[-_]?\d{1,3}[A-Za-z]?")
_DELTA_RE = re.compile(r"(?:Δ\s*R|delta\s*r|德尔塔\s*R)", re.IGNORECASE)

_INTENT_KEYWORDS: dict[str, list[str]] = {
    "sequence": [
        "贝叶斯", "序列", "地层", "叠压", "层位", "一致性指数", "剔除", "侵入",
        "残留", "建模", "整个遗址", "青溪", "先剔", "哪个样品",
    ],
    "combine": [
        "合并", "合流", "组合", "同一单位", "同单位", "一起", "加权",
        "卡方", "χ", "能否合", "能不能合", "合并检验",
    ],
    "marine": [
        "贝壳", "鱼骨", "海洋", "海相", "储库", "ΔR", "delta", "海水",
    ],
    "calibrate": ["校准", "校正", "日历年", "区间", "calibrat", "测年"],
}


def _all_pairs(text: str) -> list[tuple[float, float, int]]:
    """返回 (age, sigma, start) 列表，合并 ± 与“正负”两种写法。"""
    out: list[tuple[float, float, int]] = []
    for rx in (_PAIR_RE, _PAIR_CN_RE):
        for m in rx.finditer(text):
            out.append((float(m.group(1)), float(m.group(2)), m.start()))
    # 去重（同一位置）
    seen: set[int] = set()
    uniq = []
    for age, sig, pos in sorted(out, key=lambda x: x[2]):
        if pos in seen:
            continue
        seen.add(pos)
        uniq.append((age, sig, pos))
    return uniq


def detect_intent(text: str) -> str:
    low = text.lower()
    scores: dict[str, int] = {}
    for intent, kws in _INTENT_KEYWORDS.items():
        scores[intent] = sum(low.count(k.lower()) for k in kws)
    # 优先级：序列 > 海洋（储库） > 合并 > 校准；分数相同时按此序
    order = ["sequence", "marine", "combine", "calibrate"]
    best = max(order, key=lambda i: (scores[i], -order.index(i)))
    if scores[best] == 0:
        return "calibrate"
    return best


def _mentioned_registry_ids(text: str) -> list[str]:
    """按出现顺序返回文本中提到的、项目数据库里已知的样品 id（精确边界）。"""
    upper = text.upper()
    ids = sorted(SAMPLE_REGISTRY.keys(), key=len, reverse=True)
    found: list[str] = []
    spans: list[tuple[int, int]] = []
    for sid in ids:
        for m in re.finditer(r"(?<![A-Z0-9])" + re.escape(sid) + r"(?![A-Z0-9])", upper):
            if any(not (m.end() <= a or m.start() >= b) for a, b in spans):
                continue
            spans.append((m.start(), m.end()))
            if sid not in found:
                found.append(sid)
    found.sort(key=lambda sid: min(
        m.start() for m in re.finditer(
            r"(?<![A-Z0-9])" + re.escape(sid) + r"(?![A-Z0-9])", upper
        )
    ))
    return found


def extract_exclusions(text: str) -> list[str]:
    """提取“剔除/去掉/排除 X”语境中的已知样品 id。"""
    if not re.search(r"剔除|去掉|排除|删除|移除|不要", text):
        return []
    return [sid for sid in _mentioned_registry_ids(text)]


class StubModelClient:
    """规则仿真模型：离线、确定性、可重复。"""

    name = "stub-rule-model-v0"

    def __init__(self) -> None:
        self.call_log: list[dict[str, Any]] = []  # 供演示/测试观察“模型决策”

    # -- 对外主入口 ---------------------------------------------------------
    def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None
    ) -> ModelResponse:
        last = messages[-1]
        if last.get("role") == "tool":
            return self._after_tool(messages, last)
        text = last.get("content", "") if last.get("role") == "user" else ""
        resp = self._plan_first(text)
        for tc in resp.tool_calls:
            self.call_log.append({"phase": "plan", "name": tc.name, "arguments": tc.arguments})
        return resp

    # -- 第一轮：口语 -> 工具调用 -------------------------------------------
    def _plan_first(self, text: str) -> ModelResponse:
        intent = detect_intent(text)
        if intent == "sequence":
            excl = extract_exclusions(text)
            return ModelResponse(tool_calls=[ToolCall("call-site", "analyze_site_sequence", {"exclude": excl})])
        if intent == "marine":
            return ModelResponse(tool_calls=[ToolCall("call-res", "correct_marine_reservoir", self._marine_args(text))])
        if intent == "combine":
            return ModelResponse(tool_calls=[ToolCall("call-comb", "combine_unit", self._combine_args(text))])
        return ModelResponse(tool_calls=[ToolCall("call-cal", "calibrate_c14", self._calibrate_args(text))])

    # -- 参数抽取 ------------------------------------------------------------
    def _marine_args(self, text: str) -> dict[str, Any]:
        record: dict[str, Any] | None = None
        for m in MARINE_SAMPLES:
            if m["id"].upper() in text.upper():
                record = dict(m)
                break
        pairs = _all_pairs(text)
        delta_r = delta_sig = None
        dm = _DELTA_RE.search(text)
        if dm:
            window = text[dm.end(): dm.end() + 30]
            mp = _PAIR_RE.search(window)
            if mp:
                delta_r, delta_sig = float(mp.group(1)), float(mp.group(2))
        raw_age = raw_sig = None
        for age, sig, pos in pairs:
            if dm and abs(pos - dm.start()) < 40 and delta_r is not None and abs(age - delta_r) < 1:
                continue  # ΔR 那一对
            if age >= 1000:
                raw_age, raw_sig = age, sig
                break
        if record is None:
            record = dict(MARINE_SAMPLES[0])
        args: dict[str, Any] = {
            "sample_id": record["id"],
            "material": record.get("material", "贝壳"),
            "global_r": record.get("global_r", 400.0),
            "global_r_sigma": record.get("global_r_sigma", 0.0),
            "age": raw_age if raw_age is not None else record["age"],
            "sigma": raw_sig if raw_sig is not None else record["sigma"],
            "delta_r": delta_r if delta_r is not None else record.get("delta_r", 0.0),
            "delta_r_sigma": delta_sig if delta_sig is not None else record.get("delta_r_sigma", 0.0),
        }
        return args

    def _combine_args(self, text: str) -> dict[str, Any]:
        named = [
            {"id": m.group(1), "age": float(m.group(2)), "sigma": float(m.group(3))}
            for m in _NAMED_PAIR_RE.finditer(text)
            if 1000 <= float(m.group(2)) <= 4000
        ]
        if named:
            # 去重（同一 id 保留第一个）
            seen: set[str] = set()
            samples = []
            for s in named:
                if s["id"].upper() in seen:
                    continue
                seen.add(s["id"].upper())
                samples.append(s)
            if len(samples) >= 2:
                return {"samples": samples}
        # 提到的已知样品 id -> 项目数据库记录
        ids = _mentioned_registry_ids(text)
        samples = []
        for sid in ids:
            rec = SAMPLE_REGISTRY.get(sid)
            if rec and "age" in rec and "sigma" in rec and rec.get("unit"):
                samples.append({"id": sid, "age": rec["age"], "sigma": rec["sigma"]})
        if len(samples) >= 2:
            return {"samples": samples}
        # 组名（如 L4 / T1-H1 / BAD-UNIT）
        from .site_data import get_combine_group
        for gid in ("L4", "T1-H1", "BAD-UNIT"):
            if gid.upper() in text.upper() or (gid == "L4" and ("④" in text or "四层" in text)):
                grp = get_combine_group(gid)
                if grp:
                    return {"samples": [dict(s) for s in grp]}
        # 兜底：演示环境默认使用 L4 组，保证离线可演示
        return {"samples": [dict(s) for s in get_combine_group("L4")]}

    def _calibrate_args(self, text: str) -> dict[str, Any]:
        pairs = _all_pairs(text)
        args: dict[str, Any] = {}
        ids = _mentioned_registry_ids(text)
        sid = ids[0] if ids else ""
        if pairs:
            age, sig, _pos = pairs[0]
            args = {"age": age, "sigma": sig, "sample_id": sid}
        elif sid and sid in SAMPLE_REGISTRY and "age" in SAMPLE_REGISTRY[sid]:
            rec = SAMPLE_REGISTRY[sid]
            args = {"age": rec["age"], "sigma": rec["sigma"], "sample_id": sid}
        else:
            # 最后兜底：取文本中第一个 3-5 位数作为年龄
            m = re.search(r"(\d{3,5})", text)
            args = {"age": float(m.group(1)) if m else 2450.0, "sigma": 30.0, "sample_id": sid}
        return args

    # -- 工具返回后：链式规划或生成最终回答 -----------------------------------
    def _after_tool(self, messages: list[dict[str, Any]], tool_msg: dict[str, Any]) -> ModelResponse:
        name = tool_msg.get("name", "")
        data = answer.parse_tool_json(tool_msg.get("content", "{}"))
        if isinstance(data, dict) and data.get("error"):
            return ModelResponse(content=answer.render_error(name, str(data["error"])))

        if name == "correct_marine_reservoir":
            return ModelResponse(tool_calls=[ToolCall(
                "call-cal-after-res",
                "calibrate_c14",
                {
                    "age": data["corrected_c14_age"],
                    "sigma": data["corrected_c14_sigma"],
                    "sample_id": data.get("sample_id") or "海洋校正样品",
                },
            )])

        if name == "combine_unit":
            if data.get("combinable"):
                return ModelResponse(tool_calls=[ToolCall(
                    "call-cal-after-combine",
                    "calibrate_c14",
                    {
                        "age": data["combined_c14_age"],
                        "sigma": data["combined_c14_sigma"],
                        "sample_id": f"合并组（{data['n']} 样品）",
                    },
                )])
            return ModelResponse(content=answer.render_combine_noncombinable(data))

        if name == "calibrate_c14":
            reservoir = combine = None
            # 只回看“当前这一轮”（最后一条 user 消息之后）的工具结果，
            # 避免把上一个问题的储库/合并上下文带到本次校准回答。
            last_user = max(
                (i for i, m in enumerate(messages) if m.get("role") == "user"),
                default=-1,
            )
            for m in messages[last_user + 1 :]:
                if m.get("role") != "tool":
                    continue
                td = answer.parse_tool_json(m.get("content", "{}"))
                if m.get("name") == "correct_marine_reservoir":
                    reservoir = td
                elif m.get("name") == "combine_unit":
                    combine = td
            return ModelResponse(content=answer.render_calibration(data, reservoir=reservoir, combine=combine))

        if name == "analyze_site_sequence":
            return ModelResponse(content=answer.render_site_analysis(data))

        return ModelResponse(content=json.dumps(data, ensure_ascii=False, indent=2))
