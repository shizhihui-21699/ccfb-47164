"""同一单位（同一层位/同一事件）多个 ^14C 样品的合并检验。

流程（Ward & Wilson 式加权平均 + χ² 一致性检验，OxCal R_Combine 的简化对应）：
1. 加权平均  μ = Σ(y_i/σ_i²) / Σ(1/σ_i²)，  σ_μ = 1/sqrt(Σ 1/σ_i²)；
2. 一致性统计量  T = Σ (y_i - μ)² / σ_i²  ~  χ²(n-1)（若样品来自同一真实年代）；
3. p = P(χ²_{n-1} ≥ T)；在 α=0.05 下 p ≥ 0.05（T ≤ 临界值）则认为
   离散度可由测量误差解释，**可以合并**，用 μ ± σ_μ 作为该单位的一个年代；
   否则**不能合并**，提示存在期次混合/侵入/残留，应进入序列模型与剔除分析。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .stats_utils import chi2_critical, chi2_sf, weighted_mean


@dataclass
class SampleAge:
    id: str
    age: float
    sigma: float

    @classmethod
    def from_dict(cls, d: dict) -> "SampleAge":
        return cls(
            id=str(d.get("id", d.get("sample_id", ""))),
            age=float(d["age"] if "age" in d else d["c14_age"]),
            sigma=float(d["sigma"] if "sigma" in d else d["c14_sigma"]),
        )


@dataclass
class CombineResult:
    samples: list[SampleAge]
    mean_age: float
    mean_sigma: float
    t_stat: float
    df: int
    p_value: float
    critical_05: float
    alpha: float
    combinable: bool
    pairwise: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "n": len(self.samples),
            "samples": [
                {"id": s.id, "age": s.age, "sigma": s.sigma} for s in self.samples
            ],
            "combined_c14_age": round(self.mean_age, 2),
            "combined_c14_sigma": round(self.mean_sigma, 2),
            "chi2_T": round(self.t_stat, 4),
            "df": self.df,
            "p_value": round(self.p_value, 5),
            "chi2_critical_0.05": round(self.critical_05, 4),
            "alpha": self.alpha,
            "combinable": self.combinable,
            "verdict": (
                f"p={self.p_value:.3f} ≥ {self.alpha}，差异可由测量误差解释，"
                "可以合并"
                if self.combinable
                else f"p={self.p_value:.4f} < {self.alpha}，离散度过大，"
                "不能简单合并，需排查混合样品/侵入/残留并做序列剔除分析"
            ),
            "pairwise": self.pairwise,
        }


def combine_samples(
    samples: list[dict | SampleAge], alpha: float = 0.05
) -> CombineResult:
    """检验同一单位多个样品能否合并，并给出加权平均年代。"""
    sa: list[SampleAge] = []
    for s in samples:
        sa.append(s if isinstance(s, SampleAge) else SampleAge.from_dict(s))
    if not sa:
        raise ValueError("at least one sample is required")

    ages = [s.age for s in sa]
    sigmas = [s.sigma for s in sa]
    mean, mean_sigma = weighted_mean(ages, sigmas)

    n = len(sa)
    if n == 1:
        return CombineResult(
            samples=sa,
            mean_age=ages[0],
            mean_sigma=sigmas[0],
            t_stat=0.0,
            df=0,
            p_value=1.0,
            critical_05=float("nan"),
            alpha=alpha,
            combinable=True,
        )

    t_stat = sum(((a - mean) / s) ** 2 for a, s in zip(ages, sigmas))
    df = n - 1
    p = chi2_sf(t_stat, df)
    crit = chi2_critical(df, alpha)
    combinable = p >= alpha

    # 两两差异（标准化），帮助定位是哪两个样品不一致
    pairwise: list[dict] = []
    for i in range(n):
        for j in range(i + 1, n):
            z = (sa[i].age - sa[j].age) / (
                (sa[i].sigma**2 + sa[j].sigma**2) ** 0.5
            )
            pairwise.append(
                {
                    "a": sa[i].id or f"#{i+1}",
                    "b": sa[j].id or f"#{j+1}",
                    "delta_age": round(sa[i].age - sa[j].age, 1),
                    "z": round(z, 2),
                    "significant_at_2sigma": abs(z) > 2.0,
                }
            )

    return CombineResult(
        samples=sa,
        mean_age=mean,
        mean_sigma=mean_sigma,
        t_stat=t_stat,
        df=df,
        p_value=p,
        critical_05=crit,
        alpha=alpha,
        combinable=combinable,
        pairwise=pairwise,
    )
