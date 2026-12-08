"""utils.py —— mini_agent 的零散工具与配置。

把跟「agent 界面」无关的东西都收在这里：
- 工具（agent 的“手脚”）：run_bash 及其 schema / 分发
- 模型配置：从环境变量（或本地 .env）读取 base_url / api_key / model
"""
import os
import json
import subprocess
from pathlib import Path
from typing import Any

from llm import RealLLM, FakeLLM


# ---------- 工具：agent 的“手脚” ----------
def run_bash(cmd: str) -> str:
    """执行一条 shell 命令，返回输出（截断到 2000 字）。"""
    try:
        out = subprocess.run(
            cmd, shell=True, capture_output=True, text=True, timeout=30
        )
        return (out.stdout or out.stderr).strip()[:2000]
    except Exception as e:
        return f"ERROR: {e}"


# 可供模型调用的工具表
TOOLS = {"run_bash": run_bash}

# 传给 OpenAI 兼容接口的 tools schema
TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "run_bash",
            "description": "在本机执行一条 shell 命令并返回输出。适合查看文件、目录、系统信息等。",
            "parameters": {
                "type": "object",
                "properties": {
                    "cmd": {
                        "type": "string",
                        "description": "要执行的 shell 命令",
                    }
                },
                "required": ["cmd"],
            },
        },
    }
]


def call_tool(name: str, raw_arguments: str) -> str:
    """执行模型请求的工具。arguments 可能是 JSON 串，也可能是命令原文。"""
    fn = TOOLS.get(name)
    if fn is None:
        return f"ERROR: 未知工具 {name}"
    try:
        args = json.loads(raw_arguments)
    except (json.JSONDecodeError, TypeError):
        args = raw_arguments
    if isinstance(args, dict):
        return fn(**args)
    return fn(args)


def stream_events(llm, messages: list[dict[str, Any]]):
    """统一 FakeLLM / RealLLM 的事件流入口，都产出 ('text', 片段) / ('tool', 名, 参数)。"""
    if isinstance(llm, RealLLM):
        yield from llm.stream(messages, tools=TOOL_SCHEMAS)
    else:
        yield from llm.stream()


# ---------- 配置：从环境变量 / .env 读取模型信息 ----------
def _load_dotenv(path: str | None = None) -> None:
    """若存在 .env 且未在环境变量中设置，则补齐（极简实现，不覆盖已有值）。

    默认读取本文件所在目录的 .env，这样从任意目录运行 `lch` 也能找到配置。
    """
    if path is None:
        p = Path(__file__).resolve().parent / ".env"
    else:
        p = Path(path)
    if not p.is_file():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key, val = key.strip(), val.strip().strip('"').strip("'")
        os.environ.setdefault(key, val)


def get_llm(user_msg: str = "") -> RealLLM | FakeLLM:
    """构建模型对象。

    优先读环境变量 BASE_URL / API_KEY / MODEL（也支持 .env）。
    配置齐全时返回真实模型 RealLLM；缺配置时退回 FakeLLM 以便 demo 仍可运行。
    """
    _load_dotenv()
    base_url = os.environ.get("BASE_URL", "").strip()
    api_key = os.environ.get("API_KEY", "").strip()
    model = os.environ.get("MODEL", "").strip()

    if base_url and api_key and model:
        return RealLLM(base_url=base_url, api_key=api_key, model=model)

    print(
        "[提示] 未检测到完整模型配置，暂用 FakeLLM 演示。\n"
        "       设置环境变量 BASE_URL / API_KEY / MODEL（或写进 .env）即可接入真实模型。"
    )
    return FakeLLM(user_msg)
