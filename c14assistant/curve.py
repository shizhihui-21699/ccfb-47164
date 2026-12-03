"""简化校准曲线：加载 CSV、线性插值、日历年标签换算。

内部统一使用 **cal BP**（距 1950 年的年数，值越大越古老）。
考古常用的 BCE/CE 标签换算（碳十四惯例，不设公元 0 年）：
    cal BP > 1950 -> 公元前 (cal_BP - 1950) 年
    cal BP < 1950 -> 公元 (1950 - cal_BP) 年
"""

from __future__ import annotations

import csv
import os
from bisect import bisect_left
from dataclasses import dataclass

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CURVE_PATH = os.path.join(REPO_ROOT, "data", "curve_simplified.csv")

BP_BASE_YEAR = 1950  # cal BP 的基准年


def bp_to_label(cal_bp: float) -> str:
    """把 cal BP 格式化为中文考古纪年标签。"""
    v = round(cal_bp)
    if abs(v - BP_BASE_YEAR) <= 5:
        return "公元元年前后"
    if v > BP_BASE_YEAR:
        return f"公元前 {v - BP_BASE_YEAR} 年"
    return f"公元 {BP_BASE_YEAR - v} 年"


def bp_range_label(bp_old: float, bp_young: float) -> str:
    """区间标签：按考古习惯从古老端写到年轻端，如 '公元前 770 年—公元前 470 年'。"""
    return f"{bp_to_label(bp_old)}—{bp_to_label(bp_young)}"


def interp_series(x: tuple[float, ...], y: tuple[float, ...], t: float) -> float:
    """通用线性插值；t 超出范围时钳制到端点值。"""
    if t <= x[0]:
        return y[0]
    if t >= x[-1]:
        return y[-1]
    i = bisect_left(x, t)
    if i == 0:
        return y[0]
    x0, x1 = x[i - 1], x[i]
    y0, y1 = y[i - 1], y[i]
    if x1 == x0:
        return y0
    return y0 + (y1 - y0) * (t - x0) / (x1 - x0)


@dataclass(frozen=True)
class CalibrationCurve:
    """一条校准曲线的简化表示。

    Attributes
    ----------
    cal_bp : 升序排列的日历网格（年轻 -> 古老）。
    c14_age : 每个网格点对应的 ^14C 年龄。
    c14_sigma : 曲线不确定度（1σ）。
    path : 数据文件路径。
    """

    cal_bp: tuple[float, ...]
    c14_age: tuple[float, ...]
    c14_sigma: tuple[float, ...]
    path: str = ""

    @classmethod
    def load(cls, path: str | None = None) -> "CalibrationCurve":
        path = path or DEFAULT_CURVE_PATH
        cal: list[float] = []
        age: list[float] = []
        sig: list[float] = []
        with open(path, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                cal.append(float(row["cal_bp"]))
                age.append(float(row["c14_age"]))
                sig.append(float(row["c14_sigma"]))
        order = sorted(range(len(cal)), key=lambda i: cal[i])  # 确保升序
        return cls(
            cal_bp=tuple(cal[i] for i in order),
            c14_age=tuple(age[i] for i in order),
            c14_sigma=tuple(sig[i] for i in order),
            path=path,
        )

    @property
    def t_min(self) -> float:
        """最年轻端（cal BP 最小值）。"""
        return self.cal_bp[0]

    @property
    def t_max(self) -> float:
        """最古老端（cal BP 最大值）。"""
        return self.cal_bp[-1]

    def age_at(self, t: float) -> float:
        """曲线在 cal BP = t 处的 ^14C 年龄（线性插值，端点外钳制）。"""
        return interp_series(self.cal_bp, self.c14_age, t)

    def sigma_at(self, t: float) -> float:
        """曲线在 cal BP = t 处的不确定度（线性插值，端点外钳制）。"""
        return interp_series(self.cal_bp, self.c14_sigma, t)

    def grid(self, step: float = 1.0) -> list[float]:
        """生成等距日历年网格（默认 1 年一步，覆盖曲线范围）。"""
        n = int(round((self.t_max - self.t_min) / step))
        return [self.t_min + i * step for i in range(n + 1)]
