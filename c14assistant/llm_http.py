"""内网真实模型的 HTTP 客户端（替换仿真替身的接入点）。

所里内网与互联网隔离，模型由内网网关提供一个 OpenAI 兼容的
``/v1/chat/completions`` 端点。本客户端只用标准库 urllib，
不依赖 requests/openai SDK，可直接在内网运行。

用法（示例）::

    from c14assistant.agent import Agent
    from c14assistant.llm_http import HttpModelClient

    model = HttpModelClient(
        base_url="http://llm-gateway.intranet.local/v1",
        model="c14-assistant-7b",
        api_key=None,  # 内网无鉴权时留空；如需令牌从环境变量读取
        timeout=60,
    )
    agent = Agent(model=model)
    print(agent.ask("帮我校准 C3 2450±25"))

模型返回的 tool_calls 会被解析为 llm_stub.ToolCall，交给同一个
ToolRegistry 执行；工具结果以 role=tool 消息回传，循环与离线替身完全一致。
"""

from __future__ import annotations

import json
import os
import urllib.request
from typing import Any

from .llm_stub import ModelResponse, ToolCall


class HttpModelClient:
    name = "http-intranet-model"

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout: float = 60.0,
        temperature: float = 0.2,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key or os.environ.get("C14_LLM_API_KEY")
        self.timeout = timeout
        self.temperature = temperature

    def _to_openai_messages(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for m in messages:
            if m.get("role") == "tool":
                out.append(
                    {
                        "role": "tool",
                        "tool_call_id": m.get("tool_call_id", "call_"),
                        "content": m.get("content", ""),
                    }
                )
            elif m.get("tool_calls"):
                out.append(
                    {
                        "role": "assistant",
                        "content": m.get("content") or "",
                        "tool_calls": m["tool_calls"],
                    }
                )
            else:
                out.append({"role": m["role"], "content": m.get("content", "")})
        return out

    def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None
    ) -> ModelResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": self._to_openai_messages(messages),
            "temperature": self.temperature,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        if self.api_key:
            req.add_header("Authorization", f"Bearer {self.api_key}")

        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))

        msg = body["choices"][0]["message"]
        tool_calls: list[ToolCall] = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function", {})
            raw_args = fn.get("arguments", "{}")
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            except json.JSONDecodeError:
                args = {}
            tool_calls.append(
                ToolCall(id=tc.get("id", "call"), name=fn.get("name", ""), arguments=args)
            )
        return ModelResponse(content=msg.get("content"), tool_calls=tool_calls)
