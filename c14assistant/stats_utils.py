"""轻量统计函数（仅用标准库）。

包含 χ² 分布生存函数（用于多样本合并检验）所需的正则化不完全伽马函数。
算法参考 Numerical Recipes 的 gser / gcf。
"""

from __future__ import annotations

import math


def _gammap_series(a: float, x: float) -> float:
    """正则化下不完全伽马 P(a,x)，级数展开（x < a+1 时收敛快）。"""
    if x <= 0.0:
        return 0.0
    gln = math.lgamma(a)
    ap = a
    term = 1.0 / a
    total = term
    for _ in range(1000):
        ap += 1.0
        term *= x / ap
        total += term
        if abs(term) < abs(total) * 1e-14:
            break
    return math.exp(-x + a * math.log(x) - gln) * total


def _gammaq_cf(a: float, x: float) -> float:
    """正则化上不完全伽马 Q(a,x)，连分式展开（x >= a+1 时使用）。"""
    if x <= 0.0:
        return 1.0
    gln = math.lgamma(a)
    b = x + 1.0 - a
    c = 1e300
    d = 1.0 / b
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < 1e-300:
            d = 1e-300
        c = b + an / c
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-14:
            break
    return math.exp(-x + a * math.log(x) - gln) * h


def regularized_gamma_q(a: float, x: float) -> float:
    """Q(a, x) = Γ(a,x) / Γ(a)，上正则化不完全伽马。"""
    if a <= 0 or x < 0:
        raise ValueError("a must be > 0 and x >= 0")
    if x < a + 1.0:
        return 1.0 - _gammap_series(a, x)
    return _gammaq_cf(a, x)


def chi2_sf(t_stat: float, df: int) -> float:
    """χ²(df) 的上侧概率 P(χ²_df >= t_stat)，即合并检验的 p 值。

    t_stat < 0 视为 0（p=1）。
    """
    if t_stat <= 0.0:
        return 1.0
    if df <= 0:
        raise ValueError("df must be positive")
    return regularized_gamma_q(df / 2.0, t_stat / 2.0)


def chi2_critical(df: int, alpha: float = 0.05) -> float:
    """χ²(df) 在显著性水平 alpha 下的临界值（上侧分位），用二分法求。"""
    lo, hi = 0.0, max(1.0, float(df) * 4.0)
    while chi2_sf(hi, df) > alpha:
        hi *= 2.0
    for _ in range(80):
        mid = (lo + hi) / 2.0
        if chi2_sf(mid, df) > alpha:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def weighted_mean(values: list[float], sigmas: list[float]) -> tuple[float, float]:
    """逆方差加权平均，返回 (均值, 均值的 1σ)。"""
    if not values or len(values) != len(sigmas):
        raise ValueError("values and sigmas must be non-empty equal-length lists")
    if any(s <= 0 for s in sigmas):
        raise ValueError("sigmas must be positive")
    w = [1.0 / (s * s) for s in sigmas]
    wsum = sum(w)
    mean = sum(wi * v for wi, v in zip(w, values)) / wsum
    sigma = math.sqrt(1.0 / wsum)
    return mean, sigma
