"""Agent 对话循环：模型 ↔ 工具 的 function-calling 闭环。

不依赖任何第三方库。模型客户端只需实现
    complete(messages, tools) -> ModelResponse
（见 llm_stub.StubModelClient 与 llm_http.HttpModelClient）。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from .llm_stub import ModelResponse, StubModelClient, ToolCall
from .tools import ToolRegistry, build_default_registry

SYSTEM_PROMPT = """你是“考古研究所碳十四测年助手”，服务于考古研究员，用中文回答。

你的工作方式：
1. 所有数值计算（校准、储库校正、合并检验、贝叶斯序列、一致性指数、剔除评估）
   都必须调用提供的工具完成，不要自己估算或编造数字；
2. 贝壳、鱼骨等海洋样品必须先调用 correct_marine_reservoir 扣除海洋储存库效应，
   再调用 calibrate_c14；
3. 同一地层单位的多个样品先调用 combine_unit 做 χ² 合并检验：通过才用合并年龄
   校准；不通过则提示进入序列/剔除分析；
4. 涉及整个遗址、地层叠压顺序、区间收窄、一致性指数、侵入/残留、剔除哪个样品时，
   调用 analyze_site_sequence；
5. 校准曲线有平台和回摆，一个测年值可能对应多段互不相连的日历年区间，
   回答时要逐段给出纪年标签与后验概率，并说明贝叶斯地层序列如何收窄；
6. 一致性指数低于 60 的样品要给出方向判断（偏年轻→晚期侵入；偏古老→早期残留）
   与留一剔除依据，但提醒研究员结合考古现象复核；
7. 数据与曲线是简化/演示数据，结论需注明局限，正式研究应用完整曲线与专业软件复核。

回答要求：结构清晰、数字与工具返回一致、给出可执行的下一步建议。
"""


@dataclass
class AgentTraceEntry:
    kind: str  # "tool_call" | "tool_result" | "final"
    name: str = ""
    arguments: dict[str, Any] = field(default_factory=dict)
    result_preview: str = ""


class Agent:
    """有状态的对话代理；每次 ask 推进若干轮模型-工具交互。"""

    def __init__(
        self,
        model: Any | None = None,
        registry: ToolRegistry | None = None,
        system_prompt: str = SYSTEM_PROMPT,
        max_steps: int = 8,
        trace: list[AgentTraceEntry] | None = None,
    ) -> None:
        self.model = model or StubModelClient()
        self.registry = registry or build_default_registry()
        self.max_steps = max_steps
        self.messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt}
        ]
        self.trace: list[AgentTraceEntry] = trace if trace is not None else []

    def reset(self) -> None:
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        self.trace.clear()

    def ask(self, user_text: str, *, echo_tools: bool = False) -> str:
        """处理一句研究员口语，返回最终中文回答。"""
        self.messages.append({"role": "user", "content": user_text})
        for _ in range(self.max_steps):
            resp: ModelResponse = self.model.complete(
                self.messages, self.registry.schemas()
            )
            if resp.content and not resp.tool_calls:
                self.messages.append({"role": "assistant", "content": resp.content})
                self.trace.append(AgentTraceEntry(kind="final"))
                return resp.content

            # 记录 assistant 的工具调用（OpenAI 风格消息）
            tool_calls_msg = []
            for tc in resp.tool_calls:
                tool_calls_msg.append(
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                        },
                    }
                )
                self.trace.append(
                    AgentTraceEntry(
                        kind="tool_call", name=tc.name, arguments=dict(tc.arguments)
                    )
                )
                if echo_tools:
                    print(f"  🔧 调用工具 {tc.name}({json.dumps(tc.arguments, ensure_ascii=False)})")

            self.messages.append(
                {"role": "assistant", "content": resp.content or "", "tool_calls": tool_calls_msg}
            )

            for tc in resp.tool_calls:
                result = self.registry.call(tc.name, tc.arguments)
                content = json.dumps(result, ensure_ascii=False)
                self.messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.name,
                        "content": content,
                    }
                )
                preview = content if len(content) < 300 else content[:300] + "…"
                self.trace.append(
                    AgentTraceEntry(kind="tool_result", name=tc.name, result_preview=preview)
                )
                if echo_tools:
                    print(f"     ↳ {tc.name} 返回 {len(content)} 字符")

        return "（工具调用轮次超过上限，请简化问题或检查工具参数。）"
