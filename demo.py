#!/usr/bin/env python3
"""仓库根目录演示入口：python3 demo.py

显式把脚本所在目录加入 sys.path，保证在 `python -I` 等隔离模式或
从其他工作目录调用时也能找到 c14assistant 包。
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from c14assistant.demo_scenarios import run_demo  # noqa: E402

if __name__ == "__main__":
    run_demo()
