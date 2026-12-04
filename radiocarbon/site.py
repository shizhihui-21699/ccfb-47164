"""遗址 / 单位 / 样品数据模型与加载。

数据格式见 ``data/qingquan_site.json``：

* ``units`` 按田野编号列出地层单位，``order`` 越大越深、时代越早
  （U4=4 底层最老，U1=1 顶层最新）；
* 每个样品可带 ``reservoir`` 参数（``r_global`` / ``delta_r`` /
  ``delta_r_sigma``），或材料名命中贝壳 / 鱼骨等海洋关键词；
* :func:`effective_age` 负责在进入校准 / 合并 / 序列之前完成海洋校正。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .reservoir import ReservoirCorrection, correct_marine_reservoir, is_marine_material

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SITE_PATH = REPO_ROOT / "data" / "qingquan_site.json"
DEFAULT_CURVE_PATH = REPO_ROOT / "data" / "calibration_curve_simple.csv"


@dataclass
class Sample:
    id: str
    name: str = ""
    material: str = ""
    age_bp: float = 0.0
    sigma: float = 30.0
    reservoir: dict[str, float] | None = None
    note: str = ""

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Sample":
        return cls(
            id=str(d["id"]),
            name=str(d.get("name", "")),
            material=str(d.get("material", "")),
            age_bp=float(d["age_bp"]),
            sigma=float(d.get("sigma", 30.0)),
            reservoir=d.get("reservoir"),
            note=str(d.get("note", "")),
        )

    @property
    def is_marine(self) -> bool:
        return self.reservoir is not None or is_marine_material(self.material)

    def correction(self) -> ReservoirCorrection | None:
        """若为海洋样品，返回储存库校正结果；否则 None。"""
        if not self.is_marine:
            return None
        r = self.reservoir or {}
        return correct_marine_reservoir(
            age_bp=self.age_bp,
            sigma=self.sigma,
            material=self.material or "海洋样品",
            delta_r=float(r.get("delta_r", 0.0)),
            delta_r_sigma=float(r.get("delta_r_sigma", 100.0)),
            r_global=float(r.get("r_global", 400.0)),
        )

    def effective_age(self) -> tuple[float, float, ReservoirCorrection | None]:
        """返回进入陆地校准流程的 ``(年龄, 误差, 校正信息)``。"""
        corr = self.correction()
        if corr is None:
            return self.age_bp, self.sigma, None
        return corr.corrected_age, corr.corrected_sigma, corr

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "material": self.material,
            "age_bp": self.age_bp,
            "sigma": self.sigma,
            "is_marine": self.is_marine,
            "reservoir": self.reservoir,
            "note": self.note,
        }


@dataclass
class Unit:
    id: str
    name: str
    order: int
    samples: list[Sample] = field(default_factory=list)
    period_hint: str = ""

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Unit":
        return cls(
            id=str(d["id"]),
            name=str(d.get("name", d["id"])),
            order=int(d.get("order", 0)),
            samples=[Sample.from_dict(s) for s in d.get("samples", [])],
            period_hint=str(d.get("period_hint", "")),
        )

    @property
    def sample_ids(self) -> list[str]:
        return [s.id for s in self.samples]

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "order": self.order,
            "period_hint": self.period_hint,
            "samples": [s.to_dict() for s in self.samples],
        }


@dataclass
class Site:
    site_id: str
    name: str
    description: str = ""
    curve_relpath: str = "data/calibration_curve_simple.csv"
    curve_name: str = ""
    alpha: float = 0.05
    agreement_threshold: float = 55.0
    units: list[Unit] = field(default_factory=list)
    features: list[dict[str, Any]] = field(default_factory=list)
    source_path: Path | None = None

    def ordered_units_old_to_young(self) -> list[Unit]:
        """按地层从老（深）到新（浅）排序：order 降序。"""
        return sorted(self.units, key=lambda u: u.order, reverse=True)

    def unit(self, unit_id: str) -> Unit | None:
        for u in self.units:
            if u.id == unit_id:
                return u
        return None

    def sample(self, sample_id: str) -> Sample | None:
        for u in self.units:
            for s in u.samples:
                if s.id == sample_id:
                    return s
        return None

    def curve_path(self) -> Path:
        p = Path(self.curve_relpath)
        if p.is_absolute():
            return p
        if self.source_path is not None:
            # 相对路径相对于站点文件所在目录的上两级（仓库根）
            return (self.source_path.parent.parent / p).resolve()
        return REPO_ROOT / p

    def to_dict(self) -> dict[str, Any]:
        return {
            "site_id": self.site_id,
            "name": self.name,
            "description": self.description,
            "curve": self.curve_relpath,
            "curve_name": self.curve_name,
            "alpha": self.alpha,
            "agreement_threshold": self.agreement_threshold,
            "units": [u.to_dict() for u in self.ordered_units_old_to_young()],
            "features": self.features,
        }


def load_site(path: str | Path | None = None) -> Site:
    """加载遗址 JSON；默认加载随包的青泉遗址演示数据。"""
    path = Path(path) if path is not None else DEFAULT_SITE_PATH
    with path.open("r", encoding="utf-8-sig") as fh:
        raw = json.load(fh)
    return Site(
        site_id=str(raw["site_id"]),
        name=str(raw.get("name", raw["site_id"])),
        description=str(raw.get("description", "")),
        curve_relpath=str(raw.get("curve", "data/calibration_curve_simple.csv")),
        curve_name=str(raw.get("curve_name", "")),
        alpha=float(raw.get("alpha", 0.05)),
        agreement_threshold=float(raw.get("agreement_threshold", 55.0)),
        units=[Unit.from_dict(u) for u in raw.get("units", [])],
        features=list(raw.get("features", [])),
        source_path=path.resolve(),
    )
