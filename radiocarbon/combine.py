"""同一单位多个测年样品的合并前一致性检验。

流程（Ward & Wilson 1978 的加权平均 + 卡方同质性检验，简化实现）：

1. 对同一单位（或同一事件）的若干 ``(age, sigma)`` 做逆方差加权平均：

       μ   = Σ wᵢ xᵢ / Σ wᵢ,   wᵢ = 1/σᵢ²
       σμ  = sqrt(1 / Σ wᵢ)

2. 计算同质性统计量：

       T = Σ wᵢ (xᵢ − μ)²  ~  χ²(df = n−1)

3. 由卡方上侧概率 ``p = P(χ²_{n-1} ≥ T)`` 判断能否合并：
   ``p ≥ alpha``（默认 0.05）时认为样品来自同一真实年龄、**可以合并**；
   否则说明组内存在离散（可能混入异常样品 / 不同事件），不应直接合并，
   应转序贯异常诊断（见 :mod:`radiocarbon.sequence`）。

卡方生存函数用纯标准库的正则化不完全伽马函数（Numerical Recipes 算法）实现，
不依赖 scipy。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# 正则化不完全伽马函数 Q(a, x) = Γ(a, x) / Γ(a)（上侧）
# ---------------------------------------------------------------------------

def _gammq(a: float, x: float) -> float:
    """正则化上不完全伽马函数 Q(a, x) = Γ(a, x) / Γ(a)。

    x 较小时用 P(a,x) 的幂级数（Q = 1 − P）；x 较大时用
    上不完全伽马的 Lentz 连分式（A&S 6.5.29）：

        Γ(a,x)/(e^{-x} x^a) = 1 / F,
        F = b0 + a1/(b1 + a2/(b2 + …)),
        b0 = x + 1 − a,  b_n = x + 2n + 1 − a (n≥1),
        a_n = −n (n − a).
    """
    if x < 0.0 or a <= 0.0:
        raise ValueError("gammq 需要 a>0 且 x>=0")
    if x == 0.0:
        return 1.0

    if x < a + 1.0:
        # 级数求 P(a,x)
        ap = a
        term = 1.0 / a
        total = term
        for _ in range(10000):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) < abs(total) * 1e-15:
                break
        p_val = total * math.exp(-x + a * math.log(x) - math.lgamma(a))
        return max(0.0, min(1.0, 1.0 - p_val))

    # Lentz 连分式求 F（随后 R = 1/F）
    tiny = 1e-300
    eps = 1e-14
    b0 = x + 1.0 - a
    f = b0
    c = f
    d = 0.0
    for n in range(1, 10000):
        an = -n * (n - a)
        bn = x + 2.0 * n + 1.0 - a
        d = bn + an * d
        if abs(d) < tiny:
            d = tiny
        c = bn + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = c * d
        f *= delta
        if abs(delta - 1.0) < eps:
            break
    r_ratio = 1.0 / f
    q = math.exp(-x + a * math.log(x) - math.lgamma(a)) * r_ratio
    return max(0.0, min(1.0, q))


def chi2_sf(statistic: float, df: int) -> float:
    """卡方分布上侧概率 P(χ²_df ≥ statistic)。"""
    if df <= 0:
        return float("nan")
    if statistic <= 0:
        return 1.0
    return _gammq(df / 2.0, statistic / 2.0)


def format_pvalue(p: float) -> str:
    """p 值显示：常规小数保留 4 位，极小值用科学计数法。"""
    if p != p:  # NaN
        return "NA"
    if p <= 0:
        return "<1e-300"
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


@dataclass
class Measurement:
    """一个待合并的测年值。"""

    age_bp: float
    sigma: float
    id: str = ""
    material: str = ""

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "material": self.material,
            "age_bp": self.age_bp,
            "sigma": self.sigma,
        }


@dataclass
class CombineResult:
    """合并检验结果。"""

    measurements: list[Measurement]
    weighted_mean: float
    sigma_mean: float
    chi2: float
    df: int
    p_value: float
    alpha: float
    combinable: bool
    weights: list[float] = field(default_factory=list)
    contributions: list[float] = field(default_factory=list)

    @property
    def threshold_chi2(self) -> float:
        """alpha 水平下卡方临界值（反解用二分，仅用于展示）。"""
        return _chi2_ppf_sf(self.alpha, self.df)

    def to_dict(self) -> dict:
        return {
            "n": len(self.measurements),
            "alpha": self.alpha,
            "weighted_mean_age_bp": round(self.weighted_mean, 2),
            "sigma_mean": round(self.sigma_mean, 2),
            "chi2": round(self.chi2, 3),
            "df": self.df,
            "p_value": self.p_value,
            "p_value_display": format_pvalue(self.p_value),
            "chi2_critical": round(self.threshold_chi2, 3),
            "combinable": self.combinable,
            "decision": (
                "通过一致性检验（p≥α）：可视为同一事件，建议采用加权平均年龄"
                if self.combinable
                else "未通过一致性检验（p<α）：组内离散过大，不能直接合并，"
                     "需检查异常样品 / 分层归属，转序列异常诊断"
            ),
            "items": [
                {
                    **m.to_dict(),
                    "weight": round(w, 6),
                    "chi2_contribution": round(c, 3),
                }
                for m, w, c in zip(self.measurements, self.weights, self.contributions)
            ],
        }

    def render(self, unit_name: str = "同一单位") -> str:
        lines = [
            f"【同单位合并检验·{unit_name}】（n={len(self.measurements)}，"
            f"显著性水平 α={self.alpha:g}）"
        ]
        for m, c in zip(self.measurements, self.contributions):
            tag = f"（{m.material}）" if m.material else ""
            mid = f" {m.id}" if m.id else ""
            lines.append(
                f"  - {mid}{tag}：{m.age_bp:g} ± {m.sigma:g} BP，"
                f"对 χ² 贡献 {c:.2f}"
            )
        lines.append(
            f"  加权平均：{self.weighted_mean:.1f} ± {self.sigma_mean:.1f} ¹⁴C BP"
        )
        lines.append(
            f"  同质性 χ² = {self.chi2:.2f}（df={self.df}），"
            f"p = {format_pvalue(self.p_value)}，临界 χ² = {self.threshold_chi2:.2f}"
        )
        if self.combinable:
            lines.append(
                f"  ✅ 结论：p ≥ {self.alpha:g}，样品彼此一致，可以合并；"
                f"合并年龄取 {self.weighted_mean:.0f} ± {self.sigma_mean:.0f} BP。"
            )
        else:
            lines.append(
                f"  ⚠️ 结论：p < {self.alpha:g}，样品不能直接合并；"
                "请先做序列一致性 / 留一法异常诊断，剔除或重新归属异常样品后再合并。"
            )
        return "\n".join(lines)


def _chi2_ppf_sf(p_tail: float, df: int) -> float:
    """求满足 P(χ²_df ≥ x) = p_tail 的临界 x（二分搜索）。"""
    lo, hi = 0.0, max(1.0, df * 4.0)
    while chi2_sf(hi, df) > p_tail and hi < 1e6:
        hi *= 2.0
    for _ in range(80):
        mid = (lo + hi) / 2.0
        if chi2_sf(mid, df) > p_tail:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def combine_measurements(
    measurements: SequenceLike, alpha: float = 0.05
) -> CombineResult:
    """对一组测年值做加权平均 + 卡方合并检验。

    参数可以是 :class:`Measurement` 列表，也可以是 ``(age, sigma)`` 二元组
    或 ``{"age_bp":..., "sigma":...}`` 字典列表。
    """
    meas = [_as_measurement(m) for m in measurements]
    if len(meas) < 2:
        raise ValueError("合并检验至少需要 2 个样品")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha 必须在 (0,1) 之间")
    weights = [1.0 / (m.sigma * m.sigma) for m in meas]
    wsum = sum(weights)
    mean = sum(w * m.age_bp for w, m in zip(weights, meas)) / wsum
    sigma_mean = math.sqrt(1.0 / wsum)
    contributions = [w * (m.age_bp - mean) ** 2 for w, m in zip(weights, meas)]
    chi2 = sum(contributions)
    df = len(meas) - 1
    p = chi2_sf(chi2, df)
    return CombineResult(
        measurements=meas,
        weighted_mean=mean,
        sigma_mean=sigma_mean,
        chi2=chi2,
        df=df,
        p_value=p,
        alpha=alpha,
        combinable=p >= alpha,
        weights=weights,
        contributions=contributions,
    )


# 类型别名（避免引入 typing.Sequence 在运行时的兼容问题，直接用 list 注解）
SequenceLike = list


def _as_measurement(item) -> Measurement:
    if isinstance(item, Measurement):
        return item
    if isinstance(item, dict):
        age = item.get("age_bp", item.get("age"))
        sigma = item.get("sigma", item.get("error", item.get("std")))
        if age is None or sigma is None:
            raise ValueError(f"字典形式的测量值需要 age_bp 与 sigma：{item}")
        return Measurement(
            age_bp=float(age),
            sigma=float(sigma),
            id=str(item.get("id", "")),
            material=str(item.get("material", "")),
        )
    if isinstance(item, (tuple, list)) and len(item) >= 2:
        return Measurement(age_bp=float(item[0]), sigma=float(item[1]))
    raise ValueError(f"无法识别的测量值：{item!r}")
