"""cli.py —— LaiCheng Harness 的交互前端。

用事件驱动的 RichDisplay 渲染「输入 + 回复」（THOUGHT / ANSWER / ACTION / OBSERVATION）。
后端是一个极简 ReAct 循环：模型决定要不要调用 run_bash，结果回灌后再产出答案。
"""
import json
import sys

from rich.console import Console

from llm import RealLLM
from utils import get_llm, call_tool, TOOL_SCHEMAS
from display import (
    RichDisplay,
    show_banner,
    show_prompt_help,
    show_goodbye,
)

# Windows 控制台默认 GBK，中文/符号会崩，统一切到 UTF-8
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass

console = Console()
display = RichDisplay(console)

EXIT_WORDS = ("/exit", "exit", "quit", "q")
MAX_STEPS = 8

SYSTEM_PROMPT = (
    "你是 LaiCheng Harness，一个简洁的 CLI 助手。"
    "只有当用户明确需要查看文件、目录或执行系统命令时，才调用 run_bash 工具；"
    "闲聊、问答、解释类问题请直接用文字回答，不要调用任何工具。"
    "run_bash 在 Windows 上执行，常用 dir、type 等命令；不确定时先用 dir 探查目录，避免臆造命令。"
)


def _assistant_tool_msg(resp) -> dict:
    """把模型回复里的 tool_calls 还原成 OpenAI 消息格式，供回灌上下文。"""
    calls = []
    for i, tc in enumerate(resp.tool_calls):
        calls.append({
            "id": tc.get("id") or f"call_{i}",
            "type": "function",
            "function": {
                "name": tc["tool"],
                "arguments": json.dumps(tc.get("kwargs", {}), ensure_ascii=False),
            },
        })
    return {"role": "assistant", "content": resp.content or "", "tool_calls": calls}


def run_agent(llm, user_msg: str) -> None:
    """ReAct 循环：思考 -> 决策 -> 调工具 -> 观察 -> 再思考，直到给出答案。"""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]

    for _ in range(MAX_STEPS):
        display("thinking")
        resp = llm.complete(messages, tools=TOOL_SCHEMAS)
        display("response", resp)

        if not resp.tool_calls:
            break

        messages.append(_assistant_tool_msg(resp))
        for i, tc in enumerate(resp.tool_calls):
            display("tool_call", tc)
            result = call_tool(tc["tool"], tc.get("kwargs", {}))
            display("observation", result)
            messages.append({
                "role": "tool",
                "tool_call_id": tc.get("id") or f"call_{i}",
                "content": result,
            })

    console.print()


def main() -> None:
    probe = get_llm()
    is_real = isinstance(probe, RealLLM)

    show_banner(
        console,
        model=getattr(probe, "model", ""),
        base_url=getattr(probe, "base_url", ""),
    )

    while True:
        try:
            user = console.input("[bold #dbe4ee]❯ [/]")
        except (KeyboardInterrupt, EOFError):
            console.print()
            break

        cmd = user.strip()
        if cmd.lower() in EXIT_WORDS:
            break
        if not cmd:
            continue
        if cmd.lower() in ("/help", "help", "?"):
            show_prompt_help(console)
            continue

        llm = probe if is_real else get_llm(cmd)
        run_agent(llm, cmd)

    show_goodbye(console)


if __name__ == "__main__":
    main()
