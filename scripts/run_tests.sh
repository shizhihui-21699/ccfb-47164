#!/usr/bin/env bash
# 运行全部单元测试（从仓库根目录执行）。
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m unittest discover -s tests -t . "$@"
