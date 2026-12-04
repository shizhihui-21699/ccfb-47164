"""测试公共引导：保证无论从哪里运行都能导入仓库内的 radiocarbon 包。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
