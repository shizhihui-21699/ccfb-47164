#!/usr/bin/env python3
"""生成简化校准曲线数据 data/curve_simplified.csv。

这是一条为教学/演示用的**简化**碳十四校准曲线（不是真实 IntCal 数据）：
- 横轴 cal_bp：日历年，距 1950 年的年数（值越大越古老）；
- 纵轴 c14_age：对应的碳十四年龄（^14C yr BP）；
- c14_sigma：曲线自身的 1σ 不确定度（简化常数型，略有起伏）。

曲线设计包含任务要求的两个关键形态：
1. 平台（plateau）：cal BP 约 2720–2420（约公元前 770–前 470 年），
   ^14C 年龄几乎压在 ~2440–2480 不动 —— 一个 ^14C 年龄会映射到很宽的日历段；
2. 回摆（wiggle / 局部倒转）：cal BP 约 2250–1980 一带曲线多次起伏，
   使 ^14C 年龄 ~2450 在更年轻处（约 cal BP 1978，公元前 28 年前后）
   再次与曲线相交 —— 于是同一个测年值对应**两段互不相连**的日历区间。

运行：python3 data/generate_curve.py
仅使用标准库。
"""

from __future__ import annotations

import csv
import os

# (cal_bp, c14_age) 锚点，按 cal_bp 升序（年轻 -> 古老）。
ANCHORS: list[tuple[int, float]] = [
    (1400, 1950.0),
    (1450, 1992.0),
    (1500, 2035.0),
    (1550, 2080.0),
    (1600, 2125.0),
    (1650, 2170.0),
    (1700, 2215.0),
    (1750, 2260.0),
    (1800, 2305.0),
    (1850, 2345.0),
    (1880, 2372.0),
    (1920, 2400.0),
    (1950, 2422.0),
    (1980, 2452.0),
    (2000, 2475.0),
    (2030, 2492.0),
    (2050, 2506.0),
    (2080, 2525.0),
    (2100, 2542.0),
    (2125, 2568.0),
    (2150, 2586.0),   # 回摆峰 A
    (2175, 2572.0),
    (2200, 2558.0),   # 局部谷（曲线倒转）
    (2225, 2580.0),
    (2250, 2606.0),   # 回摆峰 B
    (2275, 2588.0),
    (2300, 2564.0),
    (2325, 2534.0),
    (2350, 2506.0),
    (2375, 2482.0),
    (2400, 2462.0),
    (2420, 2450.0),   # 平台年轻端
    (2450, 2442.0),
    (2480, 2440.0),   # 平台谷底
    (2520, 2448.0),
    (2550, 2456.0),
    (2580, 2448.0),
    (2620, 2444.0),
    (2650, 2452.0),
    (2680, 2462.0),
    (2700, 2472.0),
    (2720, 2484.0),   # 平台古老端
    (2740, 2520.0),
    (2760, 2562.0),
    (2790, 2612.0),
    (2820, 2662.0),
    (2850, 2708.0),
    (2880, 2738.0),
    (2900, 2762.0),
    (2950, 2812.0),
    (3000, 2862.0),
    (3050, 2904.0),
    (3100, 2946.0),
    (3150, 2984.0),
    (3200, 3026.0),
    (3250, 3064.0),
    (3300, 3102.0),
]

STEP = 5  # 输出网格步长（日历年）


def interp_anchors(t: float) -> float:
    """在锚点间线性插值。"""
    if t <= ANCHORS[0][0]:
        return ANCHORS[0][1]
    if t >= ANCHORS[-1][0]:
        return ANCHORS[-1][1]
    for i in range(len(ANCHORS) - 1):
        t0, y0 = ANCHORS[i]
        t1, y1 = ANCHORS[i + 1]
        if t0 <= t <= t1:
            return y0 + (y1 - y0) * (t - t0) / (t1 - t0)
    raise RuntimeError("unreachable")


def curve_sigma(t: float) -> float:
    """曲线不确定度：简化为 22–28 yr 之间的平滑缓慢变化。"""
    return 22.0 + 6.0 * (t - ANCHORS[0][0]) / (ANCHORS[-1][0] - ANCHORS[0][0])


def main() -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    out = os.path.join(here, "curve_simplified.csv")
    rows = []
    t = ANCHORS[0][0]
    while t <= ANCHORS[-1][0]:
        rows.append((t, round(interp_anchors(t), 2), round(curve_sigma(t), 1)))
        t += STEP
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["cal_bp", "c14_age", "c14_sigma"])
        w.writerows(rows)
    print(f"wrote {len(rows)} rows -> {out}")
    print(f"range cal_bp {rows[0][0]}..{rows[-1][0]}")


if __name__ == "__main__":
    main()
