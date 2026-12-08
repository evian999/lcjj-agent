"""display.py —— 终端视觉层：实心块 banner + 事件驱动的输入/回复渲染。

- banner：冷白实心块字标（ansi_shadow，LaiCheng 与 Harness 之间空一行）
- Display / RichDisplay：按事件（user / thinking / response / tool_call / observation）
  绘制「输入 + 回复」，参考 illustrated-agents 的标签块风格。
只负责「画」，不关心交互流程（交互在 cli.py）。
"""
import random
import threading
import time

from rich.align import Align
from rich.console import Console, Group
from rich.live import Live
from rich.markdown import Heading, Markdown
from rich.text import Text
from rich.rule import Rule

# Rich 默认把一级标题（H1）居中，这里改成左对齐，避免整段看起来像居中。
Heading.LEVEL_ALIGN["h1"] = "left"

# 冷峻的白色（banner 用）
COLD_WHITE = "#dbe4ee"

# 暖橙（点缀）
ORANGE = "#ff8700"

# 实心块字标：LaiCheng / Harness（figlet ansi_shadow，中间空一行）
BANNER = """██╗      █████╗ ██╗ ██████╗██╗  ██╗███████╗███╗   ██╗ ██████╗
██║     ██╔══██╗██║██╔════╝██║  ██║██╔════╝████╗  ██║██╔════╝
██║     ███████║██║██║     ███████║█████╗  ██╔██╗ ██║██║  ███╗
██║     ██╔══██║██║██║     ██╔══██║██╔══╝  ██║╚██╗██║██║   ██║
███████╗██║  ██║██║╚██████╗██║  ██║███████╗██║ ╚████║╚██████╔╝
╚══════╝╚═╝  ╚═╝╚═╝ ╚═════╝╚═╝  ╚═╝╚══════╝╚═╝  ╚═══╝ ╚═════╝

██╗  ██╗ █████╗ ██████╗ ███╗   ██╗███████╗███████╗███████╗
██║  ██║██╔══██╗██╔══██╗████╗  ██║██╔════╝██╔════╝██╔════╝
███████║███████║██████╔╝██╔██╗ ██║█████╗  ███████╗███████╗
██╔══██║██╔══██║██╔══██╗██║╚██╗██║██╔══╝  ╚════██║╚════██║
██║  ██║██║  ██║██║  ██║██║ ╚████║███████╗███████║███████║
╚═╝  ╚═╝╚═╝  ╚═╝╚═╝  ╚═╝╚═╝  ╚═══╝╚══════╝╚══════╝╚══════╝"""


def show_banner(
    console: Console,
    *,
    model: str = "",
    base_url: str = "",
    version: str = "0.1.0",
) -> None:
    """启动 banner：实心块字标（冷白）+ 标语 + 模型信息。"""
    console.print(Text(BANNER, style=f"bold {COLD_WHITE}", no_wrap=True, overflow="ignore"))

    tagline = Text()
    tagline.append("✦ ", style=COLD_WHITE)
    tagline.append("LaiCheng Harness", style=f"bold {COLD_WHITE}")
    tagline.append("   a highlight-style CLI agent", style="grey62")
    tagline.append(f"   v{version}", style="grey62")
    console.print(Align.left(tagline))

    info = Text()
    if model and base_url:
        info.append("  model  ", style="grey62")
        info.append(model, style="bold white")
        info.append("    base  ", style="grey62")
        info.append(base_url, style="white")
    else:
        info.append(
            "  未检测到模型配置 · 使用 FakeLLM 演示（.env 设置 BASE_URL / API_KEY / MODEL）",
            style="grey62",
        )
    console.print(info)
    console.print(Text("  /help 查看命令   ·   /exit 退出", style="grey62"))
    console.print()


# ---------- Display：事件驱动渲染（输入 + 回复样式） ----------

THINKING_FRAMES = [
    "        ",
    " ~      ",
    " ~~     ",
    "~~~    ",
    "~~ ~~  ",
    "~  ~~ ~",
    "   ~~~ ",
    "     ~~",
    "        ",
]

THINKING_MESSAGES = [
    "Thinking...",
    "Connecting the dots...",
    "Tracing the logic...",
    "Reading the room...",
    "Weighing options...",
    "Following the thread...",
    "Gathering context...",
    "Working it out...",
    "Almost there...",
]


class Display:
    """纯 ANSI 版：把输入与回复画成「左侧高亮条 + 标签块」的终端输出。"""

    def __call__(self, event: str, data=None) -> None:
        if event == "user":
            print("\n\033[1m\033[37m▌ 你\033[0m")
            print(f"\033[37m{data}\033[0m\n")
        elif event == "thinking":
            print("\033[2m  思考中…\033[0m")
        elif event == "response":
            if getattr(data, "reasoning", ""):
                print(f"\033[1m\033[32m▌ THOUGHT\033[0m")
                print(f"\033[2m{data.reasoning}\033[0m")
            if data.content:
                print(f"\033[1m\033[32m▌ ANSWER\033[0m")
                print(f"{data.content}\033[0m\n")
        elif event == "tool_call" and data:
            print(f"\033[1m\033[33m▌ ACTION\033[0m  \033[33m{data['tool']}({data['kwargs']})\033[0m")
        elif event == "observation":
            print(f"\033[1m\033[36m▌ OBSERVATION\033[0m")
            print(f"\033[36m{data}\033[0m")
            print(f"\033[2m{'─' * 80}\033[0m\n")


class RichDisplay:
    """Rich 版：带 thinking 波浪动画，THOUGHT/ANSWER/ACTION/OBSERVATION 标签。"""

    def __init__(self, console: Console | None = None):
        self.console = console or Console()
        self._live = None
        self._animating = False

    def __call__(self, event: str, data=None) -> None:
        # 不再单独打印 "你" 块：用户输入已由输入框本身回显，避免重复两遍。

        if event == "thinking":
            self._animating = True
            self._live = Live(self.console, refresh_per_second=8, transient=True)
            self._live.start()
            self._msg = random.choice(THINKING_MESSAGES)
            threading.Thread(target=self._animate, daemon=True).start()

        elif event == "response":
            self._stop()
            if getattr(data, "reasoning", ""):
                self.console.print(
                    Text.assemble(
                        (f"  {'THOUGHT':<11} ", "bold dark_orange"),
                        (data.reasoning, "dim italic"),
                    )
                )
            if data.content:
                label = Text(f"  {'ANSWER':<11} ", style="bold green")
                block = Group(label, self._md(data.content))
                self.console.print(block)
                self.console.print()

        elif event == "tool_call" and data:
            self.console.print(
                Text.assemble(
                    (f"  {'ACTION':<11} ", "bold yellow"),
                    (f"{data['tool']}({data['kwargs']})", "yellow"),
                )
            )

        elif event == "observation":
            self.console.print(
                Text.assemble(
                    (f"  {'OBSERVATION':<11} ", "bold cyan"),
                    (str(data), "cyan"),
                )
            )
            self.console.print()
            self.console.print(Rule(style="dim"), end="\n\n")

    @staticmethod
    def _md(text: str) -> Markdown:
        """用 Rich 的 Markdown 渲染回复；justify=left 且 H1 已改左对齐。"""
        return Markdown(
            text, style="green", code_theme="monokai",
            hyperlinks=True, justify="left",
        )

    def _animate(self) -> None:
        i = 0
        while self._animating and self._live:
            frame = THINKING_FRAMES[i % len(THINKING_FRAMES)]
            self._live.update(Text(f"  {self._msg}  {frame}", style="dark_orange"))
            time.sleep(0.15)
            i += 1

    def _stop(self) -> None:
        self._animating = False
        if self._live:
            self._live.stop()
            self._live = None


def show_prompt_help(console: Console) -> None:
    """显示可用命令帮助。"""
    console.print(
        Text.assemble(
            ("  /exit ", f"bold {ORANGE}"),
            ("退出    ", "grey62"),
            ("/help ", f"bold {ORANGE}"),
            ("命令帮助", "grey62"),
        )
    )


def show_goodbye(console: Console) -> None:
    console.print(Text("再见 👋", style=f"bold {ORANGE}"))
