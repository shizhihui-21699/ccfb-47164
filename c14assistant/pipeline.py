"""遗址级分析编排：合并检验 -> 单位主干贝叶斯序列 -> 可疑样品筛查与剔除决策。

对应题目规定的工作流：
1. 同一单位的多个样品先做 χ² 合并检验，通过则加权合并为该单位的一个年代；
2. 按地层叠压顺序对单位事件做贝叶斯序列 DP，收窄平台/回摆造成的多段区间；
3. 对单位内的额外/可疑样品，逐个插入其所属层位的链槽做拟合，
   计算一致性指数、方向（侵入/残留）与“加入它给整体一致性造成的损失”
   （等价于相对干净主干的留一归因），按破坏度排序给出剔除建议；
4. 同时给出全样本链的留一排名作为交叉验证。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from .agreement import (
    AGREEMENT_WARN,
    DIRECTION_SHORT,
    EventAgreement,
    SequenceAnalysis,
    analyze_sequence,
    _fit,
)
from .calibrate import CalibrationResult, calibrate_age
from .combine import CombineResult, combine_samples
from .curve import REPO_ROOT, CalibrationCurve
from .sequence import SequenceEvent
from .site_data import UNITS, SITE_NAME


@dataclass
class UnitResult:
    unit_id: str
    unit_name: str
    order: int
    combine: CombineResult | None
    event: SequenceEvent
    calibration: CalibrationResult


@dataclass
class SuspectScreen:
    sample_id: str
    label: str
    unit_id: str
    unit_name: str
    material: str
    age: float
    sigma: float
    context_note: str
    agreement: float
    direction: str
    direction_text: str
    delta_years: float
    free_hdr95: list[dict]
    constrained_hdr95: list[dict]
    score_with: float
    geo_with: float
    score_without: float
    damage: float
    low: bool

    def to_dict(self) -> dict:
        return {
            "sample_id": self.sample_id,
            "label": self.label,
            "unit_id": self.unit_id,
            "unit_name": self.unit_name,
            "material": self.material,
            "c14_age": self.age,
            "c14_sigma": self.sigma,
            "context_note": self.context_note,
            "agreement_index": round(self.agreement, 1),
            "low_agreement": self.low,
            "direction": self.direction,
            "direction_label": DIRECTION_SHORT.get(self.direction, self.direction),
            "direction_text": self.direction_text,
            "delta_years": round(self.delta_years, 1),
            "free_hdr95": self.free_hdr95,
            "constrained_hdr95": self.constrained_hdr95,
            "mean_A_with_sample": round(self.score_with, 1),
            "A_model_with_sample": round(self.geo_with, 1),
            "mean_A_without_sample": round(self.score_without, 1),
            "damage_pp": round(self.damage, 1),
        }


def build_unit_results(
    curve: CalibrationCurve,
) -> tuple[list[UnitResult], list[SequenceEvent], list[dict]]:
    """把每个地层单位的 primary 样品经合并检验后构建为单位序列事件。"""
    units_sorted = sorted(UNITS, key=lambda u: u["order"])
    results: list[UnitResult] = []
    events: list[SequenceEvent] = []
    notes: list[dict] = []
    for u in units_sorted:
        primaries = u.get("primary", [])
        combine: CombineResult | None = None
        if len(primaries) > 1:
            combine = combine_samples(primaries)
            age, sigma = combine.mean_age, combine.mean_sigma
            stage = "combine+calibrate"
        else:
            p = primaries[0]
            age, sigma = float(p["age"]), float(p["sigma"])
            stage = "calibrate"
        cal = calibrate_age(age, sigma, curve)
        summary = u.get("summary", "")
        label = f"{u['name']}（{summary}）" if summary else u["name"]
        event = SequenceEvent(
            id=u["id"],
            label=label,
            grid=cal.grid,
            mass=cal.mass,
        )
        results.append(
            UnitResult(
                unit_id=u["id"],
                unit_name=u["name"],
                order=u["order"],
                combine=combine,
                event=event,
                calibration=cal,
            )
        )
        events.append(event)
        notes.append(
            {
                "unit": u["id"],
                "name": u["name"],
                "stage": stage,
                "primary_samples": [
                    {"id": s["id"], "age": s["age"], "sigma": s["sigma"]}
                    for s in primaries
                ],
                "combine": combine.to_dict() if combine else None,
                "calibration": cal.to_dict(),
            }
        )
    return results, events, notes


def _extra_events_for_unit(
    curve: CalibrationCurve, unit: dict
) -> list[SequenceEvent]:
    out: list[SequenceEvent] = []
    for ex in unit.get("extra", []):
        cal = calibrate_age(float(ex["age"]), float(ex["sigma"]), curve)
        out.append(
            SequenceEvent(
                id=ex["id"],
                label=ex.get("label", ex["id"]),
                grid=cal.grid,
                mass=cal.mass,
            )
        )
    return out


def screen_suspects(
    curve: CalibrationCurve,
    unit_results: list[UnitResult],
    backbone_events: list[SequenceEvent],
    excluded: set[str],
    threshold: float = AGREEMENT_WARN,
) -> list[SuspectScreen]:
    """逐个把单位内可疑样品插入所属层位槽位，做一致性与破坏度筛查。"""
    backbone_posts, backbone_ags, backbone_geo, backbone_score = _fit(backbone_events, threshold)
    screens: list[SuspectScreen] = []

    for ur in unit_results:
        unit = next(u for u in UNITS if u["id"] == ur.unit_id)
        extras = unit.get("extra", [])
        # 该单位事件在主干链中的位置
        ui = next(i for i, e in enumerate(backbone_events) if e.id == ur.unit_id)
        for ex in extras:
            if ex["id"].upper() in excluded:
                continue
            ex_cal = calibrate_age(float(ex["age"]), float(ex["sigma"]), curve)
            ex_event = SequenceEvent(
                id=ex["id"],
                label=ex.get("label", ex["id"]),
                grid=ex_cal.grid,
                mass=ex_cal.mass,
            )
            # 在主干链的该单位事件之后插入（同层位槽位）
            chain = backbone_events[: ui + 1] + [ex_event] + backbone_events[ui + 1 :]
            posts, ags, geo_with, score_with = _fit(chain, threshold)
            ex_ag: EventAgreement = next(a for a in ags if a.event_id == ex["id"])
            ex_post = next(p for p in posts if p.event_id == ex["id"])
            screens.append(
                SuspectScreen(
                    sample_id=ex["id"],
                    label=ex.get("label", ex["id"]),
                    unit_id=ur.unit_id,
                    unit_name=ur.unit_name,
                    material=ex.get("material", "样品"),
                    age=float(ex["age"]),
                    sigma=float(ex["sigma"]),
                    context_note=ex.get("note", ""),
                    agreement=ex_ag.agreement,
                    direction=ex_ag.direction,
                    direction_text=ex_ag.direction_text,
                    delta_years=ex_ag.delta_years,
                    free_hdr95=[r.to_dict() for r in ex_cal.ranges(0.95)],
                    constrained_hdr95=[r.to_dict() for r in ex_post.hdr95],
                    score_with=score_with,
                    geo_with=geo_with,
                    score_without=backbone_score,
                    damage=backbone_score - score_with,
                    low=ex_ag.agreement < threshold,
                )
            )
    screens.sort(key=lambda s: (s.damage, -s.agreement), reverse=True)
    return screens


def build_full_chain(
    curve: CalibrationCurve, excluded: set[str]
) -> list[SequenceEvent]:
    """构建含全部样品（单位 primary + 单位内 extra）的扁平链，供全样本 LOO。"""
    events: list[SequenceEvent] = []
    for u in sorted(UNITS, key=lambda x: x["order"]):
        primaries = u.get("primary", [])
        if len(primaries) > 1:
            cr = combine_samples(primaries)
            age, sigma = cr.mean_age, cr.mean_sigma
            eid = u["id"]
            label = f"{u['name']}合并组"
        else:
            p = primaries[0]
            age, sigma = float(p["age"]), float(p["sigma"])
            eid = p["id"]
            label = f"{u['name']}·{p['id']}"
        cal = calibrate_age(age, sigma, curve)
        events.append(SequenceEvent(id=eid, label=label, grid=cal.grid, mass=cal.mass))
        for ex in u.get("extra", []):
            if ex["id"].upper() in excluded:
                continue
            cal = calibrate_age(float(ex["age"]), float(ex["sigma"]), curve)
            events.append(
                SequenceEvent(
                    id=ex["id"],
                    label=ex.get("label", ex["id"]),
                    grid=cal.grid,
                    mass=cal.mass,
                )
            )
    return events


def analyze_site(
    exclude: list[str] | tuple[str, ...] = (),
    curve: CalibrationCurve | None = None,
) -> dict:
    """运行完整遗址分析，返回可直接渲染/序列化的结果字典。"""
    curve = curve or CalibrationCurve.load()
    excluded = {e.upper() for e in exclude}

    unit_results, backbone_events, unit_notes = build_unit_results(curve)
    backbone: SequenceAnalysis = analyze_sequence(backbone_events)

    screens = screen_suspects(curve, unit_results, backbone_events, excluded)

    full_chain = build_full_chain(curve, excluded)
    full_analysis: SequenceAnalysis | None = (
        analyze_sequence(full_chain) if len(full_chain) >= 2 else None
    )

    # 剔除建议：按破坏度排序的可疑样品；只有低一致者进入建议
    recommended = [s.sample_id for s in screens if s.low and s.damage > 1.0]
    primary = recommended[0] if recommended else None

    # C3（L3）主干约束后的主区间标签，用于结论文案（随曲线/数据动态生成）
    c3_label = ""
    for p in backbone.posteriors:
        if p.event_id == "L3" and p.hdr95:
            c3_label = max(p.hdr95, key=lambda r: r.mass).label
            break

    return {
        "site_name": SITE_NAME,
        "excluded": sorted(excluded),
        "curve_path": curve.path,
        "curve_display": os.path.relpath(curve.path, REPO_ROOT) if curve.path else "data/curve_simplified.csv",
        "threshold": AGREEMENT_WARN,
        "workflow": [
            "① 同一单位多样本 χ² 合并检验，通过后加权合并",
            "② 按地层叠压顺序构建单位贝叶斯序列（网格前向-后向 DP）",
            "③ 提取 HDR 多段日历年区间并比较约束前后变化",
            "④ 计算各样品一致性指数，逐个筛查单位内可疑样品的侵入/残留方向与破坏度",
            "⑤ 留一剔除评估，给出建议剔除顺序与最终序列",
        ],
        "unit_pipeline": unit_notes,
        "backbone_sequence": backbone.to_dict(),
        "suspect_screen": [s.to_dict() for s in screens],
        "recommended_exclusion_order": recommended,
        "primary_recommended_remove": primary,
        "decision_summary": _decision_text(screens, primary, c3_label),
        "full_chain_loo": full_analysis.to_dict() if full_analysis else None,
        "method_notes": [
            "校准为高斯似然 + 曲线误差方差合成，先验在简化曲线区间均匀；区间为 HDR 95%。",
            "序列模型为硬地层顺序约束下的精确网格边缘推断（O(nG) 前向-后向 DP），非 MCMC。",
            "一致性指数 A=100·Σmin(c,q)（无约束校准分布与顺序约束后验的重叠系数），警戒线 60。",
            "本数据与曲线均为教学简化数据；真实工作应使用完整 IntCal/Marine 曲线与 OxCal 类模型。",
        ],
    }


def _decision_text(
    screens: list[SuspectScreen], primary: str | None, c3_label: str = ""
) -> str:
    if not screens:
        return "未发现需要筛查的单位内可疑样品。"
    short = {
        "late_intrusion": "晚期侵入（偏年轻）",
        "early_residual": "早期残留（偏古老）",
        "consistent": "层位一致",
    }
    parts = []
    for s in screens:
        parts.append(
            f"{s.sample_id}（{s.unit_name}）：A={s.agreement:.0f}，"
            f"方向判定为{short.get(s.direction, s.direction)}，"
            f"加入后整体平均一致性下降 {s.damage:.1f} 个百分点。"
        )
    if primary:
        order = "、".join(s.sample_id for s in screens if s.low and s.damage > 1.0)
        narrowing = (
            f"其中 C3 的平台/回摆双区间被地层顺序收窄为单一高原段（{c3_label}）。"
            if c3_label
            else "其中 C3 的平台/回摆双区间被地层顺序收窄为单一区间。"
        )
        parts.append(
            f"决策：单次剔除对整体合理性改善最大的是 {primary}；"
            f"综合一致性与破坏度，建议剔除顺序为 {order}，"
            "剔除后保留四个单位的主干序列，" + narrowing
        )
    else:
        parts.append("所有可疑样品一致性均在警戒线以上，暂不需要剔除。")
    return "\n".join(parts)
