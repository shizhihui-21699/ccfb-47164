"""简化校准曲线。

曲线以若干结点 ``(cal_bp, c14_bp, sigma)`` 给出，``cal_bp`` 为距 1950 年的
日历年数（越大越老），``c14_bp`` 为对应的放射性碳年龄（ conventional 14C age）。
结点之间做线性插值——对一个“简化数据”演示来说，线性插值透明、可测、无依赖。

随包数据 ``data/calibration_curve_simple.csv`` 是人工构造的教学曲线，刻意包含：

* 一段**平台**（plateau）：cal BP 约 2180–2400 之间 c14 年龄几乎不变；
* 一段**回摆**（wiggle / 非单调）：cal BP 约 1650–2050 之间曲线上下折返。

于是某些测量值的水平线会与曲线相交多次，校准后得到数段互不相连的日历区间。
"""

from __future__ import annotations

import csv
from bisect import bisect_right
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

#: 校准曲线数据文件的默认位置（包内 data/ 目录）
DEFAULT_CURVE_PATH = Path(__file__).resolve().parent.parent / "data" / "calibration_curve_simple.csv"


class CurveDomainError(ValueError):
    """查询的日历年龄超出曲线覆盖范围。"""


def cal_bp_to_label(cal_bp: float) -> str:
    """把 cal BP 粗略换算成中文纪年标签。

    采用考古科普中常见的简化换算 ``公元年 = 1950 - cal BP``；
    结果为负时记作“公元前 N 年”。**不做**天文年 / 无公元零年的严格换算，
    仅用于简化演示。
    """
    year = 1950.0 - float(cal_bp)
    rounded = int(round(year))
    if rounded < 0:
        return f"公元前 {-rounded} 年"
    return f"公元 {rounded} 年"


def cal_range_label(older_cal_bp: float, younger_cal_bp: float) -> str:
    """把一段 ``[较老 cal BP, 较新 cal BP]`` 渲染成中文区间。

    入参顺序不敏感，内部按时间从老到新排列。
    """
    old = max(float(older_cal_bp), float(younger_cal_bp))
    young = min(float(older_cal_bp), float(younger_cal_bp))
    return f"{cal_bp_to_label(old)} ~ {cal_bp_to_label(young)}（cal BP {young:.0f}–{old:.0f}）"


@dataclass
class CalibrationCurve:
    """分段线性校准曲线。"""

    name: str = "简化校准曲线"
    cal_bp: list[float] = field(default_factory=list)
    c14_bp: list[float] = field(default_factory=list)
    sigma: list[float] = field(default_factory=list)
    source: str = ""

    def __post_init__(self) -> None:
        if not (len(self.cal_bp) == len(self.c14_bp) == len(self.sigma)):
            raise ValueError("cal_bp / c14_bp / sigma 三列长度必须一致")
        if len(self.cal_bp) < 2:
            raise ValueError("校准曲线至少需要两个结点")
        rows = sorted(
            zip(self.cal_bp, self.c14_bp, self.sigma), key=lambda r: r[0]
        )
        self.cal_bp = [float(r[0]) for r in rows]
        self.c14_bp = [float(r[1]) for r in rows]
        self.sigma = [float(r[2]) for r in rows]
        for a, b in zip(self.cal_bp, self.cal_bp[1:]):
            if b <= a:
                raise ValueError("cal_bp 结点必须严格递增且无重复")

    # ---- 基本查询 ---------------------------------------------------------
    @property
    def young_edge(self) -> float:
        """曲线覆盖的最年轻端（最小 cal BP）。"""
        return self.cal_bp[0]

    @property
    def old_edge(self) -> float:
        """曲线覆盖的最老端（最大 cal BP）。"""
        return self.cal_bp[-1]

    def _segment(self, t: float) -> tuple[int, float]:
        """返回 (左侧结点下标, 插值比例 u)，t = cal[ i ] + u*(cal[i+1]-cal[i])。"""
        if t < self.cal_bp[0] or t > self.cal_bp[-1]:
            raise CurveDomainError(
                f"cal BP {t:.1f} 超出曲线范围 "
                f"[{self.cal_bp[0]:.0f}, {self.cal_bp[-1]:.0f}]"
            )
        if t == self.cal_bp[-1]:
            return len(self.cal_bp) - 2, 1.0
        i = bisect_right(self.cal_bp, t) - 1
        i = max(0, min(i, len(self.cal_bp) - 2))
        span = self.cal_bp[i + 1] - self.cal_bp[i]
        u = 0.0 if span == 0 else (t - self.cal_bp[i]) / span
        return i, u

    def c14_at(self, cal_bp: float) -> float:
        """日历年龄 ``cal_bp`` 处的曲线 14C 年龄（线性插值）。"""
        i, u = self._segment(cal_bp)
        return self.c14_bp[i] + u * (self.c14_bp[i + 1] - self.c14_bp[i])

    def sigma_at(self, cal_bp: float) -> float:
        """日历年龄 ``cal_bp`` 处的曲线误差（线性插值）。"""
        i, u = self._segment(cal_bp)
        return self.sigma[i] + u * (self.sigma[i + 1] - self.sigma[i])

    def crossings(self, age_bp: float, tol: float = 0.0) -> list[float]:
        """求水平线 ``c14 = age_bp`` 与曲线的所有交点（cal BP）。

        用于直观展示“一个测年值对应几段区间”。``tol`` 为把近水平段
        （平台）端点也纳入时的容差（14C 年）。
        """
        out: list[float] = []
        for i in range(len(self.cal_bp) - 1):
            x0, x1 = self.cal_bp[i], self.cal_bp[i + 1]
            y0, y1 = self.c14_bp[i], self.c14_bp[i + 1]
            d0, d1 = y0 - age_bp, y1 - age_bp
            if d0 == 0:
                out.append(x0)
            elif d0 * d1 < 0:
                out.append(x0 + (age_bp - y0) * (x1 - x0) / (y1 - y0))
            elif tol > 0 and abs(d0) <= tol and abs(d1) <= tol and y1 != y0:
                # 平台段整体贴近水平线：返回两端，由调用方聚成区间
                out.extend([x0, x1])
        if self.c14_bp[-1] == age_bp:
            out.append(self.cal_bp[-1])
        return sorted(set(round(x, 6) for x in out))

    # ----  IO  -------------------------------------------------------------
    @classmethod
    def load_csv(
        cls,
        path: str | Path = DEFAULT_CURVE_PATH,
        name: str | None = None,
    ) -> "CalibrationCurve":
        """从 CSV 载入曲线。

        表头需含 ``cal_bp,c14_bp``，可选 ``sigma``（缺省 25 年）。
        ``name`` 可覆盖曲线显示名；否则用文件名或表内 ``name`` 列。
        """
        path = Path(path)
        file_name = path.stem
        source = str(path)
        rows: list[tuple[float, float, float]] = []
        csv_name: str | None = None
        with path.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                if not row or not row.get("cal_bp"):
                    continue
                if (row.get("cal_bp") or "").strip().startswith("#"):
                    continue
                cal = float(row["cal_bp"])
                c14 = float(row["c14_bp"])
                sig = float(row["sigma"]) if row.get("sigma") else 25.0
                rows.append((cal, c14, sig))
                if row.get("name") and not csv_name:
                    csv_name = row["name"].strip()
                if row.get("source"):
                    source = row["source"].strip()
        if not rows:
            raise ValueError(f"曲线文件 {path} 中没有数据行")
        return cls(
            name=name or csv_name or file_name,
            cal_bp=[r[0] for r in rows],
            c14_bp=[r[1] for r in rows],
            sigma=[r[2] for r in rows],
            source=source,
        )

    def knot_count(self) -> int:
        return len(self.cal_bp)


def curve_from_points(
    points: Iterable[tuple[float, float]], sigma: float = 25.0, name: str = "临时曲线"
) -> CalibrationCurve:
    """从 ``(cal_bp, c14_bp)`` 结点序列快速构造曲线（测试 / 调参用）。"""
    pts = list(points)
    return CalibrationCurve(
        name=name,
        cal_bp=[p[0] for p in pts],
        c14_bp=[p[1] for p in pts],
        sigma=[sigma] * len(pts),
    )
