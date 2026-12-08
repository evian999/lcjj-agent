"""mini_agent.py —— 入口薄壳。

前端交互已迁到 cli.py，视觉绘制在 display.py，工具与配置在 utils.py。
保留本文件是为了兼容 `python mini_agent.py` 的启动方式。
"""
from cli import main

if __name__ == "__main__":
    main()
