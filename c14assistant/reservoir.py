"""海洋储存库效应（marine reservoir effect）校正。

贝壳、鱼骨等海洋来源样品的 ^14C 年龄包含海洋储库年龄 R：
    实测 ^14C 年龄 y_meas = 样品真实大气 ^14C 年龄 + R
其中 R = 全球海洋平均储库年龄 R_global（本简化工具取常数 400 yr）
        + 局地偏差 ΔR（researcher 依据当地海洋资料给出，带误差）。

校正：
    y_corr = y_meas - (R_global + ΔR)
    σ_corr = sqrt(σ_meas² + σ_ΔR² + σ_Rglobal²)
然后再用（陆地）校准曲线校准 —— 这是简化处理；严格做法应使用 Marine 曲线，
本项目数据为简化曲线，已在 README/答案中注明。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

DEFAULT_GLOBAL_RESERVOIR = 400.0  # 简化的全球海洋储库年龄（yr）
DEFAULT_GLOBAL_RESERVOIR_SIGMA = 0.0


@dataclass
class ReservoirCorrection:
    sample_id: str
    material: str
    raw_age: float
    raw_sigma: float
    global_r: float
    global_r_sigma: float
    delta_r: float
    delta_r_sigma: float

    @property
    def total_offset(self) -> float:
        return self.global_r + self.delta_r

    @property
    def offset_sigma(self) -> float:
        return math.hypot(self.global_r_sigma, self.delta_r_sigma)

    @property
    def corrected_age(self) -> float:
        return self.raw_age - self.total_offset

    @property
    def corrected_sigma(self) -> float:
        return math.sqrt(
            self.raw_sigma**2
            + self.delta_r_sigma**2
            + self.global_r_sigma**2
        )

    def to_dict(self) -> dict:
        return {
            "sample_id": self.sample_id,
            "material": self.material,
            "raw_c14_age": self.raw_age,
            "raw_c14_sigma": self.raw_sigma,
            "global_reservoir_r": self.global_r,
            "delta_r": self.delta_r,
            "delta_r_sigma": self.delta_r_sigma,
            "total_reservoir_offset": round(self.total_offset, 1),
            "offset_sigma": round(self.offset_sigma, 1),
            "corrected_c14_age": round(self.corrected_age, 2),
            "corrected_c14_sigma": round(self.corrected_sigma, 2),
            "note": (
                "已扣除海洋储存库效应；校正后的 ^14C 年龄再进入陆地简化曲线校准。"
                "严格研究应改用 Marine20 等海洋校准曲线。"
            ),
        }


def correct_reservoir(
    age: float,
    sigma: float,
    delta_r: float = 0.0,
    delta_r_sigma: float = 0.0,
    global_r: float = DEFAULT_GLOBAL_RESERVOIR,
    global_r_sigma: float = DEFAULT_GLOBAL_RESERVOIR_SIGMA,
    sample_id: str = "",
    material: str = "贝壳",
) -> ReservoirCorrection:
    """扣除海洋储存库效应，返回校正后的 ^14C 年龄与传播误差。"""
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    if delta_r_sigma < 0 or global_r_sigma < 0:
        raise ValueError("uncertainties must be non-negative")
    return ReservoirCorrection(
        sample_id=sample_id,
        material=material,
        raw_age=float(age),
        raw_sigma=float(sigma),
        global_r=float(global_r),
        global_r_sigma=float(global_r_sigma),
        delta_r=float(delta_r),
        delta_r_sigma=float(delta_r_sigma),
    )
