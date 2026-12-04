"""海洋储存库效应（marine reservoir effect）校正。

贝壳、鱼骨等海洋生物的碳来自海水，而海水中的 ^14C 与大气不完全平衡，
使得它们测得的 ``14C BP`` 比同期陆生样品偏老，偏老的量称为**海洋储存库年龄**
``R``。区域偏差用 ``ΔR`` 表示：

    R = R_global + ΔR

其中 ``R_global`` 是全球平均海洋储存库年龄（简化取 ~400 年），
``ΔR`` 是当地相对于全球海洋曲线的偏差（需由区域资料给定，带不确定度）。

校正后的“陆生等效”年龄：

    age_corr   = age_meas - R_global - ΔR
    sigma_corr = sqrt(sigma_meas² + sigma_ΔR²)

本模块只做这一步显式扣除；校正后的年龄再进入同一条简化校准曲线。
真实工作应使用 Marine20 海洋曲线与区域 ΔR 数据库，本项目按题意采用简化处理。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

#: 海洋类材料关键词（中文 / 英文）
MARINE_KEYWORDS = (
    "贝壳", "贝类", "蚌", "螺", "牡蛎", "蚝", "蛤", "蚬", "扇贝",
    "鱼骨", "鱼骨", "鱼鳞", "鱼类", "鱼", "海鱼", "海洋", "海生",
    "shell", "shellfish", "mollusk", "mollusc", "oyster", "clam",
    "fish bone", "fishbone", "fish", "marine",
)

#: 全球平均海洋储存库年龄的简化默认值（年）
DEFAULT_R_GLOBAL = 400.0
#: 未提供 ΔR 时的保守不确定度（年）
DEFAULT_DELTA_R_SIGMA = 100.0


def is_marine_material(material: str | None) -> bool:
    """判断材料名称是否属于海洋样品（贝壳 / 鱼骨等）。"""
    if not material:
        return False
    text = material.strip().lower()
    return any(kw in text for kw in MARINE_KEYWORDS)


@dataclass
class ReservoirCorrection:
    """一次海洋储存库校正的输入与结果。"""

    material: str
    age_bp: float
    sigma: float
    r_global: float
    delta_r: float
    delta_r_sigma: float
    corrected_age: float
    corrected_sigma: float

    @property
    def reservoir_offset(self) -> float:
        """实际扣除的总储存库年龄 R = R_global + ΔR。"""
        return self.r_global + self.delta_r

    def to_dict(self) -> dict:
        return {
            "material": self.material,
            "is_marine": True,
            "raw_age_bp": round(self.age_bp, 2),
            "raw_sigma": round(self.sigma, 2),
            "r_global": self.r_global,
            "delta_r": self.delta_r,
            "delta_r_sigma": self.delta_r_sigma,
            "reservoir_offset_R": round(self.reservoir_offset, 1),
            "corrected_age_bp": round(self.corrected_age, 2),
            "corrected_sigma": round(self.corrected_sigma, 2),
            "note": (
                f"已扣除海洋储存库效应 R={self.reservoir_offset:g} 年"
                f"（全球 R_global={self.r_global:g} + 区域 ΔR={self.delta_r:g}±{self.delta_r_sigma:g}）；"
                "校正后年龄方可与陆生样品一起校准/合并。"
            ),
        }

    def render(self) -> str:
        return (
            f"【海洋储存库校正·{self.material}】\n"
            f"  原始测年：{self.age_bp:g} ± {self.sigma:g} ¹⁴C BP\n"
            f"  储存库扣除：R_global {self.r_global:g} + ΔR {self.delta_r:g} "
            f"± {self.delta_r_sigma:g} ⇒ R = {self.reservoir_offset:g} 年\n"
            f"  校正后年龄：{self.corrected_age:g} ± {self.corrected_sigma:g} ¹⁴C BP"
        )


def correct_marine_reservoir(
    age_bp: float,
    sigma: float,
    material: str = "贝壳",
    delta_r: float = 0.0,
    delta_r_sigma: float = DEFAULT_DELTA_R_SIGMA,
    r_global: float = DEFAULT_R_GLOBAL,
) -> ReservoirCorrection:
    """扣除海洋储存库效应，返回校正后的年龄与传播误差。"""
    if sigma <= 0:
        raise ValueError("测年误差 sigma 必须为正数")
    if delta_r_sigma < 0 or r_global < 0:
        raise ValueError("ΔR 不确定度与 R_global 不能为负")
    corrected = age_bp - (r_global + delta_r)
    corrected_sigma = math.hypot(sigma, delta_r_sigma)
    return ReservoirCorrection(
        material=material,
        age_bp=float(age_bp),
        sigma=float(sigma),
        r_global=float(r_global),
        delta_r=float(delta_r),
        delta_r_sigma=float(delta_r_sigma),
        corrected_age=float(corrected),
        corrected_sigma=float(corrected_sigma),
    )
