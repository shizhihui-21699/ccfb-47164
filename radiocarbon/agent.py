"""口语助手：模型 ↔ 工具调用循环。

* :class:`Assistant` 实现标准的 tool-calling 循环：把对话历史与工具 schema
  交给模型，模型返回文本或工具调用；执行工具后把观测回灌，直到模型给出
  最终答复。循环本身与具体模型无关。
* :class:`SimulatedModel` 是题目要求的“仿真接口替身”：在内网隔离、真实模型
  暂未接入时，它用确定性的中文意图识别 + 参数抽取来决定调用哪个工具，
  并把工具结果组织成中文答复。它实现与真实模型相同的 ``respond`` 契约，
  因此接入真模型时只需替换 ``model=HttpModelClient(...)``。
* :class:`HttpModelClient` 是面向所内内网模型服务的 OpenAI 兼容适配器
  （仅用标准库 ``urllib``，默认不发起任何网络请求）。
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
import uuid
from dataclasses import dataclass, field
from typing import Any, Protocol

from .tools import ToolRegistry, dumps_json

SYSTEM_PROMPT = (
    "你是“碳十四测年助手”，服务于考古研究所的研究员。你可以调用校准、海洋校正、"
    "合并检验、贝叶斯序列与异常诊断工具完成计算。规则：\n"
    "1. 所有年代数值、区间、统计量必须来自工具返回，不得自行估算或编造；\n"
    "2. 研究员用口语提问，你用简洁中文回答，区间同时给出 cal BP 与公元前/公元；\n"
    "3. 校准曲线存在平台与回摆，一个测年值可能对应多段不相连区间，必须如实列出；\n"
    "4. 贝壳、鱼骨等海洋样品必须先扣除海洋储存库效应；同一单位多样品先做合并检验；\n"
    "5. 涉及地层先后的问题使用序列模型收窄区间，并依据一致性指数与方向判断\n"
    "   晚期侵入 / 早期残留及剔除建议；\n"
    "6. 若工具报错或数据不足，明确说明，不要假装成功。"
)


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class ModelReply:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    reasoning: str = ""


class ModelClient(Protocol):
    def respond(self, messages: list[dict[str, Any]], schemas: list[dict[str, Any]]) -> ModelReply: ...


@dataclass
class ToolRecord:
    name: str
    arguments: dict[str, Any]
    observation: dict[str, Any]


@dataclass
class AskResult:
    question: str
    answer: str
    tool_records: list[ToolRecord]
    messages: list[dict[str, Any]]

    def tool_trace_text(self) -> str:
        lines = ["【本次提问的工具调用轨迹】"]
        for i, rec in enumerate(self.tool_records, 1):
            obs = rec.observation
            status = "ok" if obs.get("ok") else f"error: {obs.get('error')}"
            lines.append(f"{i}. {rec.name}({json.dumps(rec.arguments, ensure_ascii=False)}) -> {status}")
        return "\n".join(lines)


class Assistant:
    """带工具循环的对话助手（会话历史保存在实例上，可用于 REPL 多轮）。"""

    def __init__(
        self,
        registry: ToolRegistry | None = None,
        model: ModelClient | None = None,
        max_steps: int = 12,
        system_prompt: str = SYSTEM_PROMPT,
    ):
        self.registry = registry or ToolRegistry()
        self.model = model or SimulatedModel()
        self.max_steps = max_steps
        self.messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]

    def ask(self, question: str) -> AskResult:
        self.messages.append({"role": "user", "content": question})
        records: list[ToolRecord] = []
        answer = ""
        for _ in range(self.max_steps):
            reply = self.model.respond(self.messages, self.registry.schemas())
            if reply.reasoning:
                pass  # 仿真模型的“思考”不进入对话历史
            if not reply.tool_calls:
                answer = reply.content or ""
                self.messages.append({"role": "assistant", "content": answer})
                return AskResult(question=question, answer=answer,
                                 tool_records=records, messages=list(self.messages))
            # 记录模型的工具调用请求（OpenAI 风格）
            self.messages.append({
                "role": "assistant",
                "content": reply.content or "",
                "tool_calls": [
                    {"id": tc.id, "type": "function",
                     "function": {"name": tc.name,
                                  "arguments": json.dumps(tc.arguments, ensure_ascii=False)}}
                    for tc in reply.tool_calls
                ],
            })
            for tc in reply.tool_calls:
                obs = self.registry.call(tc.name, tc.arguments)
                records.append(ToolRecord(name=tc.name, arguments=tc.arguments, observation=obs))
                self.messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": dumps_json(obs),
                })
        raise RuntimeError(f"工具调用超过最大轮数 {self.max_steps}：{question}")


# ---------------------------------------------------------------------------
# 中文口语参数抽取
# ---------------------------------------------------------------------------

_AGE_SIG_PAT = re.compile(
    r"(\d{3,5}(?:\.\d+)?)\s*(?:±|\+/-|\+/−|＋/－|正负|误差为?|标准差为?)\s*"
    r"(\d{1,3}(?:\.\d+)?)",
)
_AGE_BARE_PAT = re.compile(r"(?<![\d.])(\d{3,5}(?:\.\d+)?)(?![\d.])")
_DELTAR_PAT = re.compile(r"Δ\s*R\s*[=＝]?\s*(-?\d{1,4})\s*(?:±|正负)?\s*(\d{1,3})?")
_SAMPLE_ID_PAT = re.compile(r"[QqＱ]\s?(\d{1,3})")
_LAYER_CN_PAT = re.compile(r"第\s*([一二三四五六七八九十\d]+)\s*层")

_CN_NUM = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}


def cn_layer_to_order(text: str) -> int | None:
    if text.isdigit():
        return int(text)
    if text in _CN_NUM:
        return _CN_NUM[text]
    if len(text) == 2 and text[0] == "十":
        return 10 + _CN_NUM.get(text[1], 0)
    if len(text) == 2 and text[1] == "十":
        return _CN_NUM.get(text[0], 0) * 10
    return None


def extract_age_sigma(text: str) -> list[tuple[float, float]]:
    """抽取所有 ``年龄±误差`` 数值对。"""
    out: list[tuple[float, float]] = []
    for m in _AGE_SIG_PAT.finditer(text):
        age = float(m.group(1))
        sig = float(m.group(2))
        if 100 <= age <= 6000 and 1 <= sig <= 500:
            out.append((age, sig))
    return out


def extract_deltar(text: str) -> tuple[float, float] | None:
    m = _DELTAR_PAT.search(text)
    if not m:
        return None
    return float(m.group(1)), float(m.group(2)) if m.group(2) else 100.0


def extract_sample_ids(text: str) -> list[str]:
    ids = []
    for m in _SAMPLE_ID_PAT.finditer(text):
        ids.append(f"Q{int(m.group(1)):02d}" if len(m.group(1)) <= 2 else f"Q{m.group(1)}")
    # 统一成站点里的 Q11 风格（两位）
    norm = []
    for sid in ids:
        num = int(sid[1:])
        norm.append(f"Q{num:02d}")
    return list(dict.fromkeys(norm))


def looks_marine(text: str) -> bool:
    return any(kw in text for kw in
               ("贝壳", "贝类", "蚌", "螺", "牡蛎", "蚝", "蛤", "鱼骨", "鱼鳞", "鱼", "海洋", "shell", "fish"))


def _new_call(name: str, arguments: dict[str, Any]) -> ToolCall:
    return ToolCall(id=f"call-{uuid.uuid4().hex[:10]}", name=name, arguments=arguments)


HELP_TEXT = (
    "我是碳十四测年助手，可以用口语帮你做这些事：\n"
    "1. **校准单个样品**：直接说“1798±30 BP 校准一下”，我会调用校准工具，"
    "列出 68%/95% 日历年区间（曲线平台/回摆可能给出好几段不相连区间）；\n"
    "2. **海洋样品校正**：如“贝壳 Q15 原始 1540±30，ΔR=-90±30，先扣海洋储存库再校准”；\n"
    "3. **同单位合并检验**：如“第③层 Q12=1700±28、Q13=1735±26、Q14=1725±35 能合并吗”；\n"
    "4. **整个遗址的序列建模与异常诊断**：如“把青泉遗址按地层叠压做贝叶斯序列，"
    "看看一致性低的样品是侵入还是残留、剔除哪个最合理”。\n"
    "当前模型由仿真接口替身提供（所内内网与互联网隔离）；接入内网模型服务后，"
    "把 Assistant 的 model 换成 HttpModelClient 即可，工具与流程不变。"
)


class SimulatedModel:
    """确定性的仿真模型替身：中文意图 → 工具调用 → 中文答复。

    它不调用任何网络或大模型，行为可复现，用于在隔离内网中演示与测试
    “研究员口语提问 → 模型选择并调用校准工具 → 工具结果 → 作答”的完整链路。
    """

    def __init__(self) -> None:
        self._pending: dict[str, Any] | None = None

    def respond(self, messages: list[dict[str, Any]], schemas: list[dict[str, Any]]) -> ModelReply:
        last = messages[-1] if messages else {}
        if last.get("role") == "tool":
            return self._finalize_from_tool(last.get("content", ""))
        question = self._latest_user_text(messages)
        self._pending = None
        return self._plan(question)

    # ---- 规划 -------------------------------------------------------------
    def _plan(self, q: str) -> ModelReply:
        q_clean = q.strip()
        low = q_clean.lower()

        if any(k in q_clean for k in ("你会什么", "能做什么", "怎么用", "帮助", "help", "功能介绍")):
            return ModelReply(content=HELP_TEXT, reasoning="用户询问能力，直接给出帮助")

        is_site = ("青泉" in q_clean or "遗址" in q_clean or "整套" in q_clean or "全部样品" in q_clean
                   or ("序列" in q_clean and any(k in q_clean for k in ("地层", "叠压", "贝叶斯", "整体", "建模", "框架")))
                   or ("异常" in q_clean and ("剔除" in q_clean or "侵入" in q_clean or "残留" in q_clean)))
        if is_site:
            return ModelReply(
                content="好的，这是一个完整的遗址级分析，我先调用全站分析工具，"
                        "它会依次完成海洋校正、同单位合并检验、地层序贝叶斯建模和剔样诊断。",
                tool_calls=[_new_call("analyze_site", {"site_id": "qingquan"})],
                reasoning="复杂遗址问题 → analyze_site 工作流工具")

        if any(k in q_clean for k in ("合并", "能否合", "能不能合", "一致性检验", "合并不")):
            pairs = extract_age_sigma(q_clean)
            if len(pairs) >= 2:
                measurements = []
                ids = extract_sample_ids(q_clean)
                for i, (age, sig) in enumerate(pairs):
                    measurements.append({
                        "id": ids[i] if i < len(ids) else f"S{i + 1}",
                        "age_bp": age, "sigma": sig,
                        "material": "木炭",
                    })
                layer = _LAYER_CN_PAT.search(q_clean)
                unit_name = f"第{layer.group(1)}层" if layer else "同一单位"
                return ModelReply(
                    content=f"我来对这 {len(pairs)} 个样品做加权平均与卡方一致性检验。",
                    tool_calls=[_new_call("combine_measurements",
                                          {"measurements": measurements, "alpha": 0.05,
                                           "unit_name": unit_name})],
                    reasoning="合并意图 + 内联数值 → combine_measurements")
            # 没有内联数值：引导走全站分析（站点数据里有单位样品）
            return ModelReply(
                content="我用青泉遗址的归档数据来做这个单位的合并检验与后续序列分析。",
                tool_calls=[_new_call("analyze_site", {"site_id": "qingquan"})],
                reasoning="单位合并但未给数值 → 全站工作流")

        pairs = extract_age_sigma(q_clean)
        if pairs:
            age, sig = pairs[0]
            marine = looks_marine(q_clean)
            if marine or any(k in q_clean for k in ("储存库", "海洋效应", "ΔR", "delta")):
                dr = extract_deltar(q_clean) or (-90.0, 30.0)
                material = "鱼骨" if "鱼" in q_clean else ("贝壳" if "贝" in q_clean or "壳" in q_clean else "海洋样品")
                return ModelReply(
                    content=f"这是海洋样品（{material}），我先扣除海洋储存库效应，再调用校准工具。",
                    tool_calls=[_new_call("date_marine_sample", {
                        "age_bp": age, "sigma": sig, "material": material,
                        "delta_r": dr[0], "delta_r_sigma": dr[1], "r_global": 400.0})],
                    reasoning="海洋样品校准 → date_marine_sample（校正+校准）")
            return ModelReply(
                content=f"我调用校准工具，把 {age:g}±{sig:g} ¹⁴C BP 放到简化曲线上校准。",
                tool_calls=[_new_call("calibrate_c14",
                                      {"age_bp": age, "sigma": sig, "confidence": 0.95})],
                reasoning="单样校准 → calibrate_c14")

        if "校准" in q_clean or "calibrat" in low or "日历年" in q_clean or "多少年" in q_clean:
            return ModelReply(
                content="请给出测年值和误差，例如“1798±30 BP 校准一下”；"
                        "如果是贝壳/鱼骨，请同时给出 ΔR 或说明用默认区域参数。")
        return ModelReply(
            content="我暂时没从这句话里解析出测年数值或遗址名称。你可以这样问我：\n"
                    "· “1798±30 BP 校准，看看有几段日历年区间”\n"
                    "· “贝壳 1540±30，ΔR=-90±30，扣海洋效应后校准”\n"
                    "· “第③层 Q12=1700±28、Q13=1735±26、Q14=1725±35 能合并吗”\n"
                    "· “分析青泉遗址整个地层序列，判断异常样品剔除哪个”")

    # ---- 观测回灌后的最终答复（仿真模型“生成”答案） ----------------------
    def _finalize_from_tool(self, content: str) -> ModelReply:
        try:
            envelope = json.loads(content)
        except json.JSONDecodeError:
            return ModelReply(content=content)
        if not envelope.get("ok"):
            return ModelReply(content=f"工具执行失败：{envelope.get('error', '未知错误')}。"
                                      "请检查参数或稍后再试（也可运行 `python -m radiocarbon.cli selftest`）。")
        result = envelope.get("result", {})
        if isinstance(result, dict):
            if result.get("answer"):
                return ModelReply(content=result["answer"], reasoning="依据全站分析结果生成中文答复")
            if result.get("text"):
                return ModelReply(content=result["text"], reasoning="依据工具渲染文本生成答复")
            return ModelReply(content=json.dumps(result, ensure_ascii=False, indent=2))
        return ModelReply(content=str(result))

    @staticmethod
    def _latest_user_text(messages: list[dict[str, Any]]) -> str:
        for msg in reversed(messages):
            if msg.get("role") == "user":
                content = msg.get("content", "")
                if isinstance(content, list):  # 兼容多模态内容结构
                    return " ".join(str(c.get("text", "")) for c in content if isinstance(c, dict))
                return str(content)
        return ""


class ScriptedModel:
    """测试用：按脚本依次返回预设回复 / 工具调用。"""

    def __init__(self, replies: list[ModelReply]):
        self.replies = list(replies)
        self.calls: list[dict[str, Any]] = []

    def respond(self, messages: list[dict[str, Any]], schemas: list[dict[str, Any]]) -> ModelReply:
        if not self.replies:
            return ModelReply(content="（脚本已用完）")
        reply = self.replies.pop(0)
        self.calls.append({"messages_len": len(messages), "tool_calls": [tc.name for tc in reply.tool_calls]})
        return reply


# ---------------------------------------------------------------------------
# 内网真实模型适配器（OpenAI 兼容，标准库实现）
# ---------------------------------------------------------------------------

class HttpModelClient:
    """通过所内内网的 OpenAI 兼容 /v1/chat/completions 接口调用真实模型。

    环境变量：
      ``RADIOCARBON_MODEL_BASE_URL``  如 http://model.intranet.local:8000/v1
      ``RADIOCARBON_MODEL_NAME``      模型名，默认 intranet-llm
      ``RADIOCARBON_MODEL_API_KEY``   可选 Bearer 令牌（内网通常不需要）
      ``RADIOCARBON_MODEL_TIMEOUT``  超时秒，默认 120

    本类只在 ``respond`` 被调用时发起请求；默认配置下不会触网。
    """

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        timeout: float | None = None,
    ):
        self.base_url = (base_url or os.environ.get("RADIOCARBON_MODEL_BASE_URL", "")).rstrip("/")
        self.model = model or os.environ.get("RADIOCARBON_MODEL_NAME", "intranet-llm")
        self.api_key = api_key if api_key is not None else os.environ.get("RADIOCARBON_MODEL_API_KEY", "")
        self.timeout = float(timeout or os.environ.get("RADIOCARBON_MODEL_TIMEOUT", "120"))
        if not self.base_url:
            raise RuntimeError(
                "未配置内网模型地址：请设置环境变量 RADIOCARBON_MODEL_BASE_URL "
                "（或继续使用默认的 SimulatedModel 仿真替身）。")

    def respond(self, messages: list[dict[str, Any]], schemas: list[dict[str, Any]]) -> ModelReply:
        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model,
            "messages": messages,
            "tools": schemas,
            "tool_choice": "auto",
            "temperature": 0.2,
        }
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST")
        if self.api_key:
            req.add_header("Authorization", f"Bearer {self.api_key}")
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        message = body["choices"][0]["message"]
        calls: list[ToolCall] = []
        for tc in message.get("tool_calls") or []:
            fn = tc.get("function", {})
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            calls.append(ToolCall(id=tc.get("id", f"call-{uuid.uuid4().hex[:8]}"),
                                  name=fn.get("name", ""), arguments=args))
        return ModelReply(content=message.get("content") or "", tool_calls=calls)
