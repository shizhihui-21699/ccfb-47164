"""地层叠压顺序下的贝叶斯序列建模（简化的 OxCal Sequence 对应物）。

模型
----
设 n 个年代事件按地层叠压关系排成一条从古老到年轻的链
    E_0（最深）→ E_1 → … → E_{n-1}（最浅），
各自的校准后验质量（在共同日历年网格上）为 P_i(k)。
cal BP 网格下标 k 越大表示年代越古老，因此叠压给出硬顺序约束：
    k_0 ≥ k_1 ≥ … ≥ k_{n-1}。
联合后验（网格离散、顺序先验均匀）为
    π(k_0,…,k_{n-1}) ∝ ∏_i P_i(k_i) · 1[k_0 ≥ … ≥ k_{n-1}]。

直接枚举是 O(G^n)；利用顺序约束的链式结构，用**前向-后向 DP**
在 O(n·G) 时间内求出每个事件的精确边缘后验 Q_i(k)：
    F_i[k] = P_i[k] · Σ_{j≥k} F_{i-1}[j]
    B_i[k] = P_i[k] · Σ_{j≤k} B_{i+1}[j]
    Q_i[k] ∝ F_i[k] · B_i[k] / P_i[k]
（F_i、B_i 各含一次 P_i，相除去掉重复因子。）

约束后分布通常会把平台/回摆造成的多段区间压缩到与地层顺序相容的段上，
从而收窄年代。该实现是确定性的、无需 MCMC、纯标准库。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .calibrate import CalendarRange, _hdr_runs, _weighted_median


@dataclass
class SequenceEvent:
    """序列中的一个年代事件（已校准到共同网格）。"""

    id: str
    label: str
    grid: list[float]
    mass: list[float]  # 无约束校准后验 PMF，与 grid 等长且归一

    def __post_init__(self) -> None:
        if len(self.grid) != len(self.mass):
            raise ValueError(f"event {self.id}: grid/mass length mismatch")


@dataclass
class SequencePosterior:
    event_id: str
    label: str
    grid: list[float]
    mass: list[float]  # 顺序约束下的边缘后验 PMF（归一）
    unconstrained_median_bp: float
    constrained_median_bp: float
    mode_bp: float
    hdr95: list[CalendarRange] = field(default_factory=list)
    hdr68: list[CalendarRange] = field(default_factory=list)


def _tail_sums(v: list[float]) -> list[float]:
    """tail[k] = Σ_{j>=k} v[j]。"""
    out = [0.0] * len(v)
    acc = 0.0
    for k in range(len(v) - 1, -1, -1):
        acc += v[k]
        out[k] = acc
    return out


def _head_sums(v: list[float]) -> list[float]:
    """head[k] = Σ_{j<=k} v[j]。"""
    out = [0.0] * len(v)
    acc = 0.0
    for k in range(len(v)):
        acc += v[k]
        out[k] = acc
    return out


def sequence_posteriors(
    events: list[SequenceEvent],
) -> tuple[list[SequencePosterior], float]:
    """对按古老→年轻排序的事件链做 DP 推断。

    返回 (每个事件的约束后验列表, 序列模型配分函数 Z=Σ F_{n-1})。
    """
    n = len(events)
    if n == 0:
        raise ValueError("sequence needs at least one event")
    grid0 = events[0].grid
    g = len(grid0)
    for ev in events:
        if len(ev.grid) != g or any(
            abs(a - b) > 1e-9 for a, b in zip(ev.grid, grid0)
        ):
            raise ValueError(
                f"event {ev.id} grid differs from the common calibration grid; "
                "all events must use the same curve/grid step"
            )

    P = [ev.mass for ev in events]

    # 前向
    F: list[list[float]] = [[0.0] * g for _ in range(n)]
    F[0] = P[0][:]
    for i in range(1, n):
        tail = _tail_sums(F[i - 1])
        Pi = P[i]
        Fi = F[i]
        for k in range(g):
            Fi[k] = Pi[k] * tail[k]

    # 后向
    B: list[list[float]] = [[0.0] * g for _ in range(n)]
    B[n - 1] = P[n - 1][:]
    for i in range(n - 2, -1, -1):
        head = _head_sums(B[i + 1])
        Pi = P[i]
        Bi = B[i]
        for k in range(g):
            Bi[k] = Pi[k] * head[k]

    z = sum(F[n - 1])

    posteriors: list[SequencePosterior] = []
    for i, ev in enumerate(events):
        Pi = P[i]
        q = [0.0] * g
        for k in range(g):
            if Pi[k] > 1e-300:
                q[k] = F[i][k] * B[i][k] / Pi[k]
        qsum = sum(q)
        if qsum <= 0:
            # 理论上不应发生（顺序锥与网格总有交集）；兜底退回无约束分布
            q = Pi[:]
            qsum = sum(q)
        q = [x / qsum for x in q]

        med_free = _weighted_median(ev.grid, Pi)
        med_con = _weighted_median(ev.grid, q)
        mode = ev.grid[max(range(g), key=lambda k: q[k])]
        posteriors.append(
            SequencePosterior(
                event_id=ev.id,
                label=ev.label,
                grid=ev.grid,
                mass=q,
                unconstrained_median_bp=med_free,
                constrained_median_bp=med_con,
                mode_bp=mode,
                hdr95=_hdr_runs(ev.grid, q, 0.95),
                hdr68=_hdr_runs(ev.grid, q, 0.68),
            )
        )
    return posteriors, z


def check_order_medians(posteriors: list[SequencePosterior]) -> bool:
    """检查约束后验中位数是否满足链顺序（BP 应不增：古老端在前）。"""
    for a, b in zip(posteriors, posteriors[1:]):
        if a.constrained_median_bp < b.constrained_median_bp - 1.0:
            return False
    return True
