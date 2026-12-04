"""碳十四校准：把 ``14C BP ± σ`` 映射为日历年后验分布。

做法（简化但完整的贝叶斯校准）：

* 在曲线覆盖的日历年网格上，逐点计算“该日历年对应的曲线 14C 年龄”
  与测量值的高斯似然，总误差 = ``sqrt(测量σ² + 曲线σ²)``；
* 先验为曲线定义域上的均匀先验；
* 后验 = 归一化似然；
* 用**最高密度区间（HPD）**提取可信区间：把网格点按后验密度从高到低
  累积到目标概率，再把连续网格点聚成段——曲线平台 / 回摆造成的多峰
  会自然呈现为**数段互不相连的日历区间**；
* 同时给出各峰的位置与质量占比，以及中文报告文本。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

from .curve import CalibrationCurve, cal_bp_to_label, cal_range_label

#: 报告中使用的可信水平
DEFAULT_LEVELS = (0.68, 0.95)
DEFAULT_STEP = 1.0  # 日历年网格步长（年）


@dataclass
class Segment:
    """一段连续的日历区间（cal BP；``older`` 为较大值）。"""

    older_cal_bp: float
    younger_cal_bp: float
    mass: float  # 该段内的后验概率质量（0–1）

    @property
    def width_years(self) -> float:
        return self.older_cal_bp - self.younger_cal_bp

    def to_dict(self) -> dict:
        return {
            "older_cal_bp": round(self.older_cal_bp, 1),
            "younger_cal_bp": round(self.younger_cal_bp, 1),
            "width_years": round(self.width_years, 1),
            "probability": round(self.mass, 4),
            "label": cal_range_label(self.older_cal_bp, self.younger_cal_bp),
        }


@dataclass
class Mode:
    """后验的一个峰。"""

    cal_bp: float
    mass: float
    label: str

    def to_dict(self) -> dict:
        return {
            "cal_bp": round(self.cal_bp, 1),
            "probability_mass": round(self.mass, 4),
            "label": cal_bp_to_label(self.cal_bp),
        }


@dataclass
class CalibrationResult:
    """单次校准的完整结果。"""

    age_bp: float
    sigma: float
    curve_name: str
    step: float
    grid: list[float]                 # 升序 cal BP（年轻端 -> 古老端）
    weights: list[float]              # 未归一化似然
    density: list[float]              # 归一化后每网格点概率质量（和为 1）
    hpd: dict[float, list[Segment]] = field(default_factory=dict)
    modes: list[Mode] = field(default_factory=list)
    median_cal_bp: float | None = None

    # ---- 便捷访问 ---------------------------------------------------------
    def intervals(self, level: float = 0.95) -> list[Segment]:
        return self.hpd.get(level, [])

    @property
    def disconnected_count_95(self) -> int:
        return len(self.hpd.get(0.95, []))

    def quantile_cal_bp(self, q: float) -> float:
        """cal BP 分布的分位数（q=0 最年轻端，q=1 最老端；grid 升序）。"""
        target = q
        cum = 0.0
        for t, p in zip(self.grid, self.density):
            cum += p
            if cum >= target:
                return t
        return self.grid[-1]

    def to_dict(self) -> dict:
        return {
            "age_bp": self.age_bp,
            "sigma": self.sigma,
            "curve": self.curve_name,
            "step_years": self.step,
            "median_cal_bp": round(self.median_cal_bp, 1) if self.median_cal_bp else None,
            "median_label": cal_bp_to_label(self.median_cal_bp) if self.median_cal_bp else None,
            "intervals_68": [s.to_dict() for s in self.hpd.get(0.68, [])],
            "intervals_95": [s.to_dict() for s in self.hpd.get(0.95, [])],
            "n_disconnected_95": len(self.hpd.get(0.95, [])),
            "modes": [m.to_dict() for m in self.modes],
        }

    def render(self, title: str | None = None) -> str:
        """渲染成面向研究员的中文文本。"""
        lines: list[str] = []
        lines.append(title or "【碳十四校准结果】")
        lines.append(
            f"测量值：{self.age_bp:g} ± {self.sigma:g} ¹⁴C BP"
            f"（曲线：{self.curve_name}，网格步长 {self.step:g} 年）"
        )
        if self.median_cal_bp is not None:
            lines.append(
                f"后验中位数：cal BP {self.median_cal_bp:.0f}"
                f"（{cal_bp_to_label(self.median_cal_bp)}）"
            )
        for level in (0.68, 0.95):
            segs = self.hpd.get(level, [])
            if not segs:
                continue
            lines.append(f"{int(level * 100)}% 最高密度区间（HPD）：共 {len(segs)} 段"
                         + ("，互不相连" if len(segs) > 1 else ""))
            for idx, seg in enumerate(segs, 1):
                lines.append(
                    f"  {idx}. cal BP {seg.younger_cal_bp:.0f}–{seg.older_cal_bp:.0f}"
                    f"｜{cal_range_label(seg.older_cal_bp, seg.younger_cal_bp)}"
                    f"｜段内概率 {seg.mass * 100:.1f}%"
                )
        if self.modes:
            top = "；".join(
                f"{cal_bp_to_label(m.cal_bp)}（约 cal BP {m.cal_bp:.0f}，质量 {m.mass * 100:.0f}%）"
                for m in self.modes[:4]
            )
            lines.append(f"主要峰位：{top}")
        if self.disconnected_count_95 > 1:
            lines.append(
                "提示：曲线平台/回摆导致同一测年值对应多段离散日历年区间，"
                "需要地层顺序的贝叶斯序列建模收窄（见 sequence 工具）。"
            )
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# 网格与似然（sequence 模块复用同一套定义，保证单样校准与序列模型一致）
# ---------------------------------------------------------------------------

def build_grid(curve: CalibrationCurve, step: float = DEFAULT_STEP) -> list[float]:
    """升序 cal BP 网格：从曲线最年轻端到最老端。"""
    t0, t1 = curve.young_edge, curve.old_edge
    n = int(round((t1 - t0) / step)) + 1
    return [t0 + i * (t1 - t0) / (n - 1) for i in range(n)]


def likelihood_vector(
    age_bp: float, sigma: float, curve: CalibrationCurve, grid: Sequence[float]
) -> list[float]:
    """计算每个网格点上的高斯似然权重（未归一化）。

    似然是在 14C 年龄空间定义的：``L(t) = N(age; curve.c14(t), σ总)``，
    其中 ``σ总 = sqrt(测量σ² + 曲线结点σ²)``。
    """
    weights: list[float] = []
    for t in grid:
        mu = curve.c14_at(t)
        sc = curve.sigma_at(t)
        s = math.hypot(sigma, sc)
        z = (age_bp - mu) / s
        weights.append(math.exp(-0.5 * z * z) / s)
    return weights


def normalize(weights: Sequence[float]) -> list[float]:
    total = sum(weights)
    if total <= 0:
        raise ValueError("似然全为 0，无法归一化（检查测年值是否远离曲线范围）")
    return [w / total for w in weights]


def hpd_segments(
    grid: Sequence[float], density: Sequence[float], level: float
) -> list[Segment]:
    """从归一化密度提取 HPD 连续段。

    grid 必须升序（年轻→古老）。返回的段按时间从老到新排序。
    """
    order = sorted(range(len(grid)), key=lambda j: density[j], reverse=True)
    selected = [False] * len(grid)
    cum = 0.0
    for j in order:
        selected[j] = True
        cum += density[j]
        if cum >= level - 1e-12:
            break
    # 把连续选中的下标聚成段
    runs: list[tuple[int, int]] = []
    j = 0
    n = len(grid)
    while j < n:
        if not selected[j]:
            j += 1
            continue
        a = j
        while j + 1 < n and selected[j + 1]:
            j += 1
        b = j
        runs.append((a, b))
        j += 1
    segments: list[Segment] = []
    for a, b in runs:
        mass = sum(density[a : b + 1])
        # 下标越大 cal BP 越大（越老）
        segments.append(
            Segment(
                older_cal_bp=grid[b],
                younger_cal_bp=grid[a],
                mass=mass,
            )
        )
    segments.sort(key=lambda s: s.older_cal_bp, reverse=True)  # 最老的段在前
    return segments


def find_modes(
    grid: Sequence[float], density: Sequence[float], min_mass: float = 0.08
) -> list[Mode]:
    """找密度峰并按“峰间鞍部分割”分配质量，返回质量排序的峰列表。"""
    n = len(grid)
    peaks: list[int] = []
    for i in range(1, n - 1):
        if density[i] >= density[i - 1] and density[i] > density[i + 1]:
            peaks.append(i)
    if not peaks:
        peaks = [max(range(n), key=lambda j: density[j])]
    peak_set = set(peaks)
    # 以相邻峰之间的最低密度点（鞍部）为界划分流域
    bounds = [0]
    for p0, p1 in zip(peaks, peaks[1:]):
        saddle = min(range(p0, p1 + 1), key=lambda j: density[j])
        bounds.append(saddle)
    bounds.append(n - 1)
    modes: list[Mode] = []
    for k, p in enumerate(peaks):
        left = bounds[k]
        right = bounds[k + 1]
        mass = sum(density[left : right + 1])
        if mass >= min_mass:
            modes.append(Mode(cal_bp=grid[p], mass=mass, label=cal_bp_to_label(grid[p])))
    modes.sort(key=lambda m: m.mass, reverse=True)
    return modes


def median_of(grid: Sequence[float], density: Sequence[float]) -> float:
    cum = 0.0
    for t, p in zip(grid, density):
        cum += p
        if cum >= 0.5:
            return t
    return grid[-1]


def calibrate_age(
    age_bp: float,
    sigma: float,
    curve: CalibrationCurve,
    step: float = DEFAULT_STEP,
    levels: Sequence[float] = DEFAULT_LEVELS,
) -> CalibrationResult:
    """校准单个 14C 年龄，返回完整 :class:`CalibrationResult`。"""
    if sigma <= 0:
        raise ValueError("测年误差 sigma 必须为正数")
    grid = build_grid(curve, step)
    weights = likelihood_vector(age_bp, sigma, curve, grid)
    density = normalize(weights)
    hpd = {float(lv): hpd_segments(grid, density, float(lv)) for lv in levels}
    modes = find_modes(grid, density)
    return CalibrationResult(
        age_bp=float(age_bp),
        sigma=float(sigma),
        curve_name=curve.name,
        step=step,
        grid=grid,
        weights=weights,
        density=density,
        hpd=hpd,
        modes=modes,
        median_cal_bp=median_of(grid, density),
    )
