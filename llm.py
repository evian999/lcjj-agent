


import json
from dataclasses import dataclass, field
from typing import Any, Iterator

import httpx


@dataclass
class Response:
    """一次模型回复的结构化结果（供 Display 渲染）。"""
    reasoning: str = ""
    content: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)


class RealLLM:
    """调用 OpenAI 兼容接口（/chat/completions）的真实模型。

    只要服务商兼容 OpenAI 协议（OpenAI、DeepSeek、Moonshot、vLLM、
    Ollama 的 /v1、各类中转站等），填好 base_url / api_key / model 即可使用。

    用法::

        llm = RealLLM("https://api.deepseek.com/v1", "sk-xxx", "deepseek-chat")
        print(llm.chat([{"role": "user", "content": "你好"}]))
        print(llm.ask("用一句话解释什么是黑洞"))

    事件流与 FakeLLM 保持一致，可直接替换给 mini_agent 使用::

        for event in llm.stream([{"role": "user", "content": "看看当前目录"}]):
            # ("text", 片段) / ("tool", 工具名, 参数)
            ...
    """

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float = 60.0,
        extra_headers: dict[str, str] | None = None,
    ):
        if not base_url:
            raise ValueError("base_url 不能为空")
        if not model:
            raise ValueError("model 不能为空")
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.extra_headers = extra_headers or {}

    # ---------- 内部工具 ----------
    @property
    def _endpoint(self) -> str:
        url = self.base_url
        if url.endswith("/chat/completions"):
            return url
        return f"{url}/chat/completions"

    def _headers(self) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        headers.update(self.extra_headers)
        return headers

    def _payload(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        stream: bool = False,
        temperature: float | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": stream,
        }
        if tools:
            payload["tools"] = tools
        if temperature is not None:
            payload["temperature"] = temperature
        payload.update(kwargs)
        return payload

    # ---------- 一次性拿到完整结果 ----------
    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
        **kwargs: Any,
    ) -> str:
        """发送对话消息，返回模型回复的纯文本内容。"""
        payload = self._payload(
            messages, tools=tools, stream=False, temperature=temperature, **kwargs
        )
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(self._endpoint, headers=self._headers(), json=payload)
        if resp.status_code >= 400:
            raise RuntimeError(
                f"模型接口返回 {resp.status_code}: {resp.text[:500]}"
            )
        data = resp.json()
        try:
            return data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError) as exc:
            raise RuntimeError(f"无法解析模型响应: {data}") from exc

    def ask(self, prompt: str, *, system: str | None = None, **kwargs: Any) -> str:
        """单轮提问的便捷方法。"""
        messages: list[dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return self.chat(messages, **kwargs)

    # ---------- 非流式：返回结构化 Response（含 tool_calls） ----------
    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
        **kwargs: Any,
    ) -> Response:
        """发送对话消息，返回 Response（reasoning / content / tool_calls）。"""
        payload = self._payload(
            messages, tools=tools, stream=False, temperature=temperature, **kwargs
        )
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(self._endpoint, headers=self._headers(), json=payload)
        if resp.status_code >= 400:
            raise RuntimeError(f"模型接口返回 {resp.status_code}: {resp.text[:500]}")

        data = resp.json()
        try:
            msg = data["choices"][0]["message"]
        except (KeyError, IndexError) as exc:
            raise RuntimeError(f"无法解析模型响应: {data}") from exc

        # 部分推理模型把思考放在 reasoning_content
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        content = msg.get("content") or ""
        tool_calls: list[dict[str, Any]] = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            args = fn.get("arguments") or "{}"
            try:
                parsed = json.loads(args)
            except json.JSONDecodeError:
                parsed = {"_raw": args}
            tool_calls.append(
                {"id": tc.get("id", ""), "tool": fn.get("name", ""), "kwargs": parsed}
            )
        return Response(reasoning, content, tool_calls, raw=msg)

    # ---------- 流式：产出 ('text', 片段) / ('tool', 名称, 参数) ----------
    def stream(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
        **kwargs: Any,
    ) -> Iterator[tuple]:
        payload = self._payload(
            messages, tools=tools, stream=True, temperature=temperature, **kwargs
        )
        # 累积 tool_calls（流式下按 index 分片下发）
        tool_calls: dict[int, dict[str, Any]] = {}

        with httpx.Client(timeout=self.timeout) as client:
            with client.stream(
                "POST", self._endpoint, headers=self._headers(), json=payload
            ) as resp:
                if resp.status_code >= 400:
                    body = resp.read().decode("utf-8", "ignore")
                    raise RuntimeError(
                        f"模型接口返回 {resp.status_code}: {body[:500]}"
                    )
                for line in resp.iter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[len("data:"):].strip()
                    if data_str == "[DONE]":
                        break
                    chunk = json.loads(data_str)
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}

                    if delta.get("content"):
                        yield ("text", delta["content"])

                    for tc in delta.get("tool_calls") or []:
                        idx = tc.get("index", 0)
                        slot = tool_calls.setdefault(
                            idx,
                            {"name": "", "arguments": ""},
                        )
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            slot["name"] += fn["name"]
                        if fn.get("arguments"):
                            slot["arguments"] += fn["arguments"]

        for idx in sorted(tool_calls):
            slot = tool_calls[idx]
            if slot["name"]:
                yield ("tool", slot["name"], slot["arguments"])


class FakeLLM:
    """按预设脚本吐事件：('text', 片段) / ('tool', 工具名, 参数)"""
    def __init__(self, user_msg: str):
        if "文件" in user_msg or "ls" in user_msg or "目录" in user_msg:
            self.script = [
                ("text", "好的，我先看看当前目录有哪些文件。\n"),
                ("tool", "run_bash", "ls -1 | head -8"),
                ("text", "\n根据结果，这里一共有若干个文件。需要我进一步分析吗？"),
            ]
        else:
            self.script = [
                ("text", f"你说了：「{user_msg}」。"),
                ("text", "\n（这是 demo 的假回复，接上真实 API 就是真模型了）"),
            ]

    def stream(self):
        # 把 text 拆成逐字，模拟流式；tool 作为整条事件抛出
        for item in self.script:
            if item[0] == "text":
                for ch in item[1]:
                    yield ("text", ch)
            else:
                yield item

    def complete(self, messages: list[dict[str, Any]] | None = None, **_: Any) -> Response:
        """非流式版本，方便与 RealLLM 一起被 ReAct 循环使用。"""
        user = ""
        for m in messages or []:
            if m.get("role") == "user":
                user = m.get("content", "")
        if any(k in user for k in ("文件", "ls", "目录")):
            return Response(
                content="好的，我先看看当前目录有哪些文件。",
                tool_calls=[{"id": "call_1", "tool": "run_bash",
                             "kwargs": {"cmd": "ls -1 | head -8"}}],
            )
        return Response(content=f"你说了：「{user}」。（这是 FakeLLM 的演示回复）")