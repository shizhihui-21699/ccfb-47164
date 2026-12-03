"""碳十四校准：把 ^14C 年龄转换为日历年后验分布。

模型（简化但完整的概率校准）：
    对每个日历年网格点 t（cal BP），曲线给出预测 ^14C 年龄 μ(t) 与曲线误差 σ_c(t)；
    样品测量 y ± σ_y 的似然为
        L(t) = Normal(y | μ(t), sqrt(σ_y² + σ_c(t)²))
    先验在曲线覆盖区间上均匀，故后验质量 ∝ L(t)（网格等距）。

由于曲线有平台与回摆，后验常常是多峰的；本模块用最高密度区间（HDR）
提取 **若干段互不相连的日历年区间**，并给出每段的后验概率。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .curve import CalibrationCurve, bp_range_label


@dataclass
class CalendarRange:
    """一段连续的日历区间（HDR 的一个连通分量）。"""

    bp_young: float  # 年轻端（cal BP 较小）
    bp_old: float  # 古老端（cal BP 较大）
    mass: float  # 该段占总后验的质量（0..1）
    label: str  # 中文纪年标签

    def to_dict(self) -> dict:
        return {
            "cal_bp_young": round(self.bp_young, 1),
            "cal_bp_old": round(self.bp_old, 1),
            "years": f"{self.bp_old:.0f}–{self.bp_young:.0f} cal BP",
            "label": self.label,
            "posterior_mass": round(self.mass, 4),
            "probability_percent": round(100.0 * self.mass, 1),
        }


@dataclass
class CalibrationResult:
    age: float
    sigma: float
    grid: list[float]
    mass: list[float]  # 归一化后验 PMF（求和为 1），与 grid 等长
    median_bp: float
    mean_bp: float
    mode_bp: float
    primary_mode_bp: float = 0.0  # 最大 HDR 段内的密度峰值（比全局众数更有解释力）
    hdr: dict[float, list[CalendarRange]] = field(default_factory=dict)
    curve_path: str = ""
    outside_warning: str = ""

    def ranges(self, cred: float = 0.95) -> list[CalendarRange]:
        return self.hdr.get(cred, [])

    def primary_range(self, cred: float = 0.95) -> CalendarRange | None:
        rs = self.ranges(cred)
        return max(rs, key=lambda r: r.mass) if rs else None

    def to_dict(self) -> dict:
        return {
            "c14_age": self.age,
            "c14_sigma": self.sigma,
            "median_cal_bp": round(self.median_bp, 1),
            "mean_cal_bp": round(self.mean_bp, 1),
            "mode_cal_bp": round(self.mode_bp, 1),
            "primary_mode_cal_bp": round(self.primary_mode_bp, 1),
            "curve": self.curve_path,
            "outside_warning": self.outside_warning,
            "hdr_95": [r.to_dict() for r in self.ranges(0.95)],
            "hdr_68": [r.to_dict() for r in self.ranges(0.68)],
        }


def _gaussian_logpdf(y: float, mu: float, sd: float) -> float:
    z = (y - mu) / sd
    return -0.5 * z * z - math.log(sd) - 0.5 * math.log(2.0 * math.pi)


def posterior_mass(
    age: float,
    sigma: float,
    curve: CalibrationCurve,
    grid_step: float = 1.0,
) -> tuple[list[float], list[float], str]:
    """计算网格上的归一化后验质量，返回 (grid, mass, warning)。"""
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    grid = curve.grid(grid_step)
    logw: list[float] = []
    for t in grid:
        mu = curve.age_at(t)
        sc = curve.sigma_at(t)
        sd = math.hypot(sigma, sc)
        logw.append(_gaussian_logpdf(age, mu, sd))
    maxlog = max(logw)
    w = [math.exp(lw - maxlog) for lw in logw]
    total = sum(w)
    mass = [wi / total for wi in w]

    warning = ""
    # 端点处似然仍很大说明真实年代可能落在曲线覆盖范围之外
    edge_frac = mass[0] + mass[-1]
    if edge_frac > 0.02:
        warning = (
            f"后验有 {edge_frac * 100:.1f}% 质量落在简化曲线覆盖范围"
            f"（{curve.t_min:.0f}–{curve.t_max:.0f} cal BP）的端点，"
            "真实年代可能超出本简化曲线段，结论需用完整曲线复核。"
        )
    return grid, mass, warning


def _hdr_runs(
    grid: list[float], mass: list[float], cred: float, min_run_mass: float = 0.005
) -> list[CalendarRange]:
    """取最高密度单元格集合，按网格连通性切成若干段。

    ``min_run_mass``：丢弃占总后验质量低于该比例的碎片段（网格离散 +
    HDR 截止可能产生单格噪声岛）；若全部段都过小则保留最大段。
    """
    n = len(grid)
    order = sorted(range(n), key=lambda i: mass[i], reverse=True)
    chosen: set[int] = set()
    cum = 0.0
    for i in order:
        chosen.add(i)
        cum += mass[i]
        if cum >= cred:
            break
    # 切成连续游程
    runs: list[tuple[int, int]] = []
    i = 0
    while i < n:
        if i in chosen:
            j = i
            while j + 1 < n and (j + 1) in chosen:
                j += 1
            runs.append((i, j))
            i = j + 1
        else:
            i += 1
    ranges: list[CalendarRange] = []
    for a, b in runs:
        run_mass = sum(mass[a : b + 1])
        bp_young = grid[a]  # 网格升序，a 端更年轻（BP 更小）
        bp_old = grid[b]
        ranges.append(
            CalendarRange(
                bp_young=bp_young,
                bp_old=bp_old,
                mass=run_mass,
                label=bp_range_label(bp_old, bp_young),
            )
        )
    # 过滤微不足道的碎片段（如 HDR 截止处的单格噪声岛）
    significant = [r for r in ranges if r.mass >= min_run_mass]
    if significant:
        ranges = significant
    # 按日历位置从年轻到古老排序
    ranges.sort(key=lambda r: r.bp_young)
    return ranges


def calibrate_age(
    age: float,
    sigma: float,
    curve: CalibrationCurve | None = None,
    grid_step: float = 1.0,
    cred_levels: tuple[float, ...] = (0.68, 0.95),
) -> CalibrationResult:
    """校准单个 ^14C 年龄，返回完整结果（含多段 HDR 区间）。"""
    curve = curve or CalibrationCurve.load()
    grid, mass, warning = posterior_mass(age, sigma, curve, grid_step)

    mean_bp = sum(t * m for t, m in zip(grid, mass))
    median_bp = _weighted_median(grid, mass)
    mode_bp = grid[max(range(len(grid)), key=lambda i: mass[i])]

    hdr: dict[float, list[CalendarRange]] = {}
    for cred in cred_levels:
        hdr[cred] = _hdr_runs(grid, mass, cred)

    # 主区间（95% HDR 中质量最大的段）内的峰值年
    primary_mode_bp = mode_bp
    if hdr.get(0.95):
        primary = max(hdr[0.95], key=lambda r: r.mass)
        try:
            a_idx = grid.index(primary.bp_young)
            b_idx = grid.index(primary.bp_old)
            pm = max(range(a_idx, b_idx + 1), key=lambda k: mass[k])
            primary_mode_bp = grid[pm]
        except ValueError:
            pass

    return CalibrationResult(
        age=float(age),
        sigma=float(sigma),
        grid=grid,
        mass=mass,
        median_bp=median_bp,
        mean_bp=mean_bp,
        mode_bp=mode_bp,
        primary_mode_bp=primary_mode_bp,
        hdr=hdr,
        curve_path=curve.path,
        outside_warning=warning,
    )


def _weighted_median(grid: list[float], mass: list[float]) -> float:
    """加权中位数（在网格点间线性插值，网格等距）。"""
    total = sum(mass)
    target = total / 2.0
    cum = 0.0
    step = grid[1] - grid[0] if len(grid) > 1 else 1.0
    for i, (t, m) in enumerate(zip(grid, mass)):
        if cum + m >= target and m > 0:
            if i == 0:
                return t
            prev_cum = cum
            frac = (target - prev_cum) / m
            return t - step + frac * step
        cum += m
    return grid[-1]


def format_calibration_answer(res: CalibrationResult, cred: float = 0.95) -> str:
    """把校准结果格式化为研究员可读的中文报告片段。"""
    lines = [
        f"校准输入：^14C 年龄 {res.age:.0f} ± {res.sigma:.0f} yr BP",
        f"后验中位数约 {res.median_bp:.0f} cal BP（{bp_to_label_safe(res.median_bp)}），"
        f"众数 {res.mode_bp:.0f} cal BP。",
    ]
    rs = res.ranges(cred)
    if len(rs) == 1:
        r = rs[0]
        lines.append(
            f"{int(cred * 100)}% 可信区间为**单段**：{r.label}"
            f"（{r.bp_old:.0f}–{r.bp_young:.0f} cal BP，段内后验质量 {r.mass * 100:.0f}%）。"
        )
    else:
        lines.append(
            f"{int(cred * 100)}% 最高密度区间因曲线平台/回摆分裂为 "
            f"**{len(rs)} 段互不相连的日历年区间**："
        )
        for k, r in enumerate(rs, 1):
            lines.append(
                f"  区间{k}：{r.label}（{r.bp_old:.0f}–{r.bp_young:.0f} cal BP），"
                f"后验概率约 {r.mass * 100:.1f}%"
            )
    if res.outside_warning:
        lines.append(f"⚠ {res.outside_warning}")
    return "\n".join(lines)


def bp_to_label_safe(bp: float) -> str:
    from .curve import bp_to_label

    return bp_to_label(bp)
