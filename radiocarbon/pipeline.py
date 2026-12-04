"""遗址级碳十四分析工作流编排。

把题目要求的完整考古 workflow 串成一个可调用的分析：

1. 载入遗址单位 / 样品与简化曲线；
2. 贝壳、鱼骨先做海洋储存库（ΔR）校正，误差传播；
3. 同一单位的多样品先做加权平均 + 卡方一致性合并检验；
   不通过的单位做留一（LOO）核心子集搜索，定位导致离散的样品；
4. 以“每个地层单位一个 accepted 事件”构建地层序贝叶斯骨架序列
   （精确网格前向-后向），得到收窄后的日历年区间与一致性指数；
5. 对可疑样品，用干净骨架的相邻单位后验做层位锚点冲突计算，
   诊断“晚期侵入” vs “早期残留”；
6. 在含全部样品的诊断链上做留一法比较，回答“剔除哪个让整体最合理”。

本模块只做计算与结构化结果；中文报告由 :mod:`radiocarbon.report` 渲染。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .calibrate import CalibrationResult, calibrate_age
from .combine import CombineResult, Measurement, combine_measurements, format_pvalue
from .curve import CalibrationCurve, cal_bp_to_label
from .reservoir import ReservoirCorrection
from .sequence import (
    OutlierAssessment,
    SeqEvent,
    SequenceResult,
    assess_outliers,
    build_ordered_sequence,
)
from .site import Sample, Site, Unit, load_site


@dataclass
class SampleStage:
    sample: Sample
    correction: ReservoirCorrection | None
    eff_age: float
    eff_sigma: float
    calibration: CalibrationResult

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample": self.sample.to_dict(),
            "reservoir_correction": self.correction.to_dict() if self.correction else None,
            "effective_age_bp": round(self.eff_age, 2),
            "effective_sigma": round(self.eff_sigma, 2),
            "calibration": self.calibration.to_dict(),
        }


@dataclass
class UnitAnalysis:
    unit: Unit
    stages: list[SampleStage]
    combine_all: CombineResult | None
    core_combine: CombineResult | None = None
    core_sample_ids: list[str] = field(default_factory=list)
    excluded_ids: list[str] = field(default_factory=list)
    backbone_event: SeqEvent | None = None
    resolve_note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "unit": self.unit.to_dict(),
            "samples": [st.to_dict() for st in self.stages],
            "combine_all": self.combine_all.to_dict() if self.combine_all else None,
            "core_combine": self.core_combine.to_dict() if self.core_combine else None,
            "core_sample_ids": self.core_sample_ids,
            "excluded_ids": self.excluded_ids,
            "backbone_event": self.backbone_event.to_dict() if self.backbone_event else None,
            "resolve_note": self.resolve_note,
        }


@dataclass
class CandidateDiagnosis:
    sample_id: str
    unit_id: str
    material: str
    raw_median_cal_bp: float
    p_younger_conflict: float   # P(样品比更晚锚点还年轻)
    p_older_conflict: float     # P(样品比更早锚点还老)
    diagnosis: str               # 晚期侵入 / 早期残留 / 存疑
    detail: str
    anchor_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "unit_id": self.unit_id,
            "material": self.material,
            "raw_median_cal_bp": round(self.raw_median_cal_bp, 1),
            "raw_median_label": cal_bp_to_label(self.raw_median_cal_bp),
            "p_younger_conflict": round(self.p_younger_conflict, 3),
            "p_older_conflict": round(self.p_older_conflict, 3),
            "diagnosis": self.diagnosis,
            "detail": self.detail,
            "anchor_ids": self.anchor_ids,
        }


@dataclass
class SiteAnalysis:
    site: Site
    curve: CalibrationCurve
    step: float
    unit_analyses: list[UnitAnalysis]
    backbone: SequenceResult
    diagnoses: list[CandidateDiagnosis]
    loo: OutlierAssessment | None
    diag_events: list[SeqEvent]
    trace: list[dict[str, Any]]

    # -- 便捷访问 -----------------------------------------------------------
    @property
    def candidate_ids(self) -> list[str]:
        return [d.sample_id for d in self.diagnoses]

    def unit_analysis(self, unit_id: str) -> UnitAnalysis | None:
        for ua in self.unit_analyses:
            if ua.unit.id == unit_id:
                return ua
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "site": self.site.to_dict(),
            "curve_name": self.curve.name,
            "step_years": self.step,
            "units": [ua.to_dict() for ua in self.unit_analyses],
            "backbone_sequence": self.backbone.to_dict(),
            "candidate_diagnoses": [d.to_dict() for d in self.diagnoses],
            "loo_assessment": self.loo.to_dict() if self.loo else None,
            "diagnostic_chain_events": [e.to_dict() for e in self.diag_events],
            "trace": self.trace,
            "decision_summary": self.decision_summary(),
        }

    def decision_summary(self) -> dict[str, Any]:
        removed = self.candidate_ids
        loo_rec = self.loo.recommended_id if self.loo else None
        return {
            "remove_ids": removed,
            "loo_first_recommendation": loo_rec,
            "final_model_mean_agreement": round(self.backbone.mean_agreement, 1),
            "final_model_min_agreement": round(self.backbone.min_agreement, 1),
            "conclusion": (
                "两个低一致性样品均应从年代骨架中剔除："
                + "、".join(
                    f"{d.sample_id}（{d.diagnosis}）" for d in self.diagnoses
                )
                + "；剔除后以四个地层单位的合并/代表年龄构建的序列模型"
                f"平均一致性 {self.backbone.mean_agreement:.1f}。"
                + (
                    f"留一法中单独剔除 {loo_rec} 的整体改善最大，可作为优先剔除对象。"
                    if loo_rec else ""
                )
            ),
        }


# ---------------------------------------------------------------------------
# 锚点冲突概率
# ---------------------------------------------------------------------------

def _p_cand_younger_than(cand_density: list[float], anchor_density: list[float]) -> float:
    """P(t_cand < t_anchor)：候选日历年比锚点更年轻（grid 升序，下标更小）。"""
    prob = 0.0
    m = len(cand_density)
    for jc, pc in enumerate(cand_density):
        if pc == 0.0:
            continue
        prob += pc * sum(anchor_density[ja] for ja in range(jc + 1, m))
    return min(1.0, max(0.0, prob))


def _p_cand_older_than(cand_density: list[float], anchor_density: list[float]) -> float:
    """P(t_cand > t_anchor)：候选日历年比锚点更老。"""
    prob = 0.0
    for jc, pc in enumerate(cand_density):
        if pc == 0.0:
            continue
        prob += pc * sum(anchor_density[ja] for ja in range(jc))
    return min(1.0, max(0.0, prob))


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def run_site_analysis(
    site: Site | str | Path | None = None,
    curve: CalibrationCurve | None = None,
    step: float = 1.0,
    run_loo: bool = True,
) -> SiteAnalysis:
    """运行青泉（或同结构）遗址的完整分析。"""
    if site is None or isinstance(site, (str, Path)):
        site = load_site(site)
    if curve is None:
        curve = CalibrationCurve.load_csv(site.curve_path(), name=site.curve_name or None)

    trace: list[dict[str, Any]] = []

    def log(step_name: str, tool: str, args: dict[str, Any], summary: str) -> None:
        trace.append({"step": step_name, "tool": tool, "arguments": args, "summary": summary})

    log("加载遗址数据", "load_site", {"site_id": site.site_id},
        f"载入 {site.name}：{len(site.units)} 个地层单位、"
        f"{sum(len(u.samples) for u in site.units)} 个样品；曲线 {curve.name}（{curve.knot_count()} 结点）")

    unit_analyses: list[UnitAnalysis] = []
    # 第一遍：海洋校正 + 单样校准 + 全单位合并检验 + LOO 核心搜索
    for unit in site.ordered_units_old_to_young():
        stages: list[SampleStage] = []
        for s in unit.samples:
            eff_age, eff_sig, corr = s.effective_age()
            cal = calibrate_age(eff_age, eff_sig, curve, step=step)
            stages.append(SampleStage(sample=s, correction=corr, eff_age=eff_age,
                                      eff_sigma=eff_sig, calibration=cal))
            if corr is not None:
                log("海洋储存库校正", "correct_marine_reservoir",
                    {"sample_id": s.id, "material": s.material,
                     "age_bp": s.age_bp, "sigma": s.sigma,
                     "delta_r": (s.reservoir or {}).get("delta_r", 0.0)},
                    corr.render().replace("\n", " | "))

        meas = [Measurement(st.eff_age, st.eff_sigma, st.sample.id, st.sample.material)
                for st in stages]
        combine_all = combine_measurements(meas, alpha=site.alpha) if len(meas) >= 2 else None
        if combine_all is not None:
            log("同单位合并检验", "combine_measurements",
                {"unit": unit.id, "sample_ids": unit.sample_ids, "alpha": site.alpha},
                f"{unit.id} 全样品：加权平均 {combine_all.weighted_mean:.1f}±{combine_all.sigma_mean:.1f}，"
                f"χ²={combine_all.chi2:.2f}(df={combine_all.df})，p={format_pvalue(combine_all.p_value)}，"
                f"{'可合并' if combine_all.combinable else '不可合并'}")

        ua = UnitAnalysis(unit=unit, stages=stages, combine_all=combine_all)

        if combine_all is not None and combine_all.combinable:
            ua.backbone_event = SeqEvent(
                id=unit.id, name=f"{unit.name}（{len(stages)} 样品合并）",
                age_bp=combine_all.weighted_mean, sigma=combine_all.sigma_mean,
                unit=unit.id, role="combined")
            ua.core_sample_ids = list(unit.sample_ids)
        elif len(stages) == 1:
            st = stages[0]
            ua.backbone_event = SeqEvent(
                id=unit.id, name=f"{unit.name}（{st.sample.id}）",
                age_bp=st.eff_age, sigma=st.eff_sigma, unit=unit.id, role="unit")
            ua.core_sample_ids = [st.sample.id]
        else:
            # 合并失败：LOO 搜索可合并的最大核心子集（每次剔除一个样品）
            best: tuple[int, float, CombineResult, list[str]] | None = None
            for i, st in enumerate(stages):
                subset = [stages[j] for j in range(len(stages)) if j != i]
                if len(subset) < 2:
                    continue
                cr = combine_measurements(
                    [Measurement(x.eff_age, x.eff_sigma, x.sample.id, x.sample.material)
                     for x in subset], alpha=site.alpha)
                if cr.combinable:
                    ids = [x.sample.id for x in subset]
                    key = (len(subset), cr.p_value)
                    if best is None or key > (best[0], best[1]):
                        best = (len(subset), cr.p_value, cr, ids)
            if best is not None:
                _, _, core_cr, core_ids = best
                ua.core_combine = core_cr
                ua.core_sample_ids = core_ids
                ua.excluded_ids = [s.id for s in unit.samples if s.id not in set(core_ids)]
                ua.backbone_event = SeqEvent(
                    id=unit.id, name=f"{unit.name}（核心样品 {','.join(core_ids)} 合并）",
                    age_bp=core_cr.weighted_mean, sigma=core_cr.sigma_mean,
                    unit=unit.id, role="combined")
                log("LOO 核心子集搜索", "combine_measurements",
                    {"unit": unit.id, "exclude": ua.excluded_ids},
                    f"{unit.id} 剔除 {ua.excluded_ids} 后核心 {core_ids} 可合并："
                    f"{core_cr.weighted_mean:.1f}±{core_cr.sigma_mean:.1f}，p={format_pvalue(core_cr.p_value)}")
            else:
                ua.resolve_note = "全组合并失败且无两样品以上可合并核心，留待序列锚点解析"
        unit_analyses.append(ua)

    # 第二遍：为仍无骨架事件的单位（如两件样品且合并失败的顶层单位）
    # 用已确定的相邻单位序列做锚点解析，选出与层位相容的代表样品。
    resolved_order = site.ordered_units_old_to_young()
    for pos, unit in enumerate(resolved_order):
        ua = next(u for u in unit_analyses if u.unit.id == unit.id)
        if ua.backbone_event is not None:
            continue
        # 用所有已解析单位先建一条参考链
        ref_events = [u2.backbone_event for u2 in unit_analyses
                      if u2.backbone_event is not None and u2.unit.order > unit.order]
        # 也加入更年轻的已解析单位（通常没有，因为按老->新处理）
        ref_events += [u2.backbone_event for u2 in unit_analyses
                       if u2.backbone_event is not None and u2.unit.order < unit.order]
        if not ref_events:
            continue
        ref_seq = build_ordered_sequence(ref_events, curve, step=step)
        best_stage = None
        best_score = -1.0
        for st in ua.stages:
            # 与最近的老锚点比“应更年轻”，与最近的新锚点比“应更老”
            score = 0.0
            for rp in ref_seq.posteriors:
                anchor_dens = rp.constrained_density
                if rp.event.unit and _unit_order(site, rp.event.unit) > unit.order:
                    score += _p_cand_younger_than(st.calibration.density, anchor_dens)
                elif rp.event.unit and _unit_order(site, rp.event.unit) < unit.order:
                    score += _p_cand_older_than(st.calibration.density, anchor_dens)
            if score > best_score:
                best_score, best_stage = score, st
        if best_stage is not None:
            ua.backbone_event = SeqEvent(
                id=unit.id, name=f"{unit.name}（序列锚点选定 {best_stage.sample.id}）",
                age_bp=best_stage.eff_age, sigma=best_stage.eff_sigma,
                unit=unit.id, role="unit")
            ua.core_sample_ids = [best_stage.sample.id]
            ua.excluded_ids = [s.id for s in unit.samples if s.id != best_stage.sample.id]
            ua.resolve_note = (
                f"合并检验失败；经相邻地层序列锚点比较，{best_stage.sample.id} "
                f"与层位顺序相容（相容得分 {best_score:.2f}），取为单位代表；"
                f"其余 {ua.excluded_ids} 列为异常候选")
            log("锚点解析单位代表", "build_sequence",
                {"unit": unit.id, "chosen": best_stage.sample.id}, ua.resolve_note)

    # 第三遍：构建干净骨架序列（每个单位一个事件，按地层老->新）
    backbone_events: list[SeqEvent] = []
    for unit in resolved_order:
        ua = next(u for u in unit_analyses if u.unit.id == unit.id)
        if ua.backbone_event is not None:
            backbone_events.append(ua.backbone_event)
    backbone = build_ordered_sequence(backbone_events, curve, step=step)
    log("地层序列贝叶斯建模", "build_sequence",
        {"events": [e.id for e in backbone_events], "step": step},
        f"骨架 {len(backbone_events)} 事件，平均一致性 {backbone.mean_agreement:.1f}，"
        f"最低 {backbone.min_agreement:.1f}")

    # 第四遍：异常候选的锚点冲突诊断
    diagnoses: list[CandidateDiagnosis] = []
    for ua in unit_analyses:
        unit = ua.unit
        # 骨架中本单位代表事件的位置（每单位恰好一个骨架事件）
        own_idx = next((i for i, bp in enumerate(backbone.posteriors)
                        if (bp.event.unit or bp.event.id) == unit.id), None)
        own_rep = backbone.posteriors[own_idx] if own_idx is not None else None
        adj_young = backbone.posteriors[own_idx + 1] if own_idx is not None and own_idx + 1 < len(backbone.posteriors) else None
        adj_old = backbone.posteriors[own_idx - 1] if own_idx is not None and own_idx - 1 >= 0 else None
        for cand_id in ua.excluded_ids:
            st = next(s for s in ua.stages if s.sample.id == cand_id)
            p_young = 0.0
            p_old = 0.0
            young_anchors: list[str] = []
            old_anchors: list[str] = []
            for bp in backbone.posteriors:
                ref_order = _unit_order(site, bp.event.unit or bp.event.id)
                dens = bp.constrained_density
                if ref_order < unit.order:  # 更晚 / 上覆单位
                    p_young = max(p_young, _p_cand_younger_than(st.calibration.density, dens))
                    young_anchors.append(bp.event.id)
                elif ref_order > unit.order:  # 更早 / 下伏单位
                    p_old = max(p_old, _p_cand_older_than(st.calibration.density, dens))
                    old_anchors.append(bp.event.id)
            # 同单位已接受的核心代表（如 U2 贝壳鱼骨合并值 / U1 的 Q17）也是锚点
            if own_rep is not None:
                p_young = max(p_young, _p_cand_younger_than(
                    st.calibration.density, own_rep.constrained_density))
                p_old = max(p_old, _p_cand_older_than(
                    st.calibration.density, own_rep.constrained_density))

            raw_med = st.calibration.median_cal_bp or 0.0
            diagnosis, detail = _diagnose(
                cand_id=cand_id, unit=unit, raw_med=raw_med,
                p_young=p_young, p_old=p_old, site=site,
                adj_old=adj_old, adj_young=adj_young,
                old_anchor_ids=old_anchors, young_anchor_ids=young_anchors)
            diagnoses.append(CandidateDiagnosis(
                sample_id=cand_id, unit_id=unit.id, material=st.sample.material,
                raw_median_cal_bp=raw_med,
                p_younger_conflict=p_young, p_older_conflict=p_old,
                diagnosis=diagnosis, detail=detail,
                anchor_ids=young_anchors + old_anchors
                + ([own_rep.event.id] if own_rep is not None else [])))
            log("一致性 / 侵入残留诊断", "assess_outliers",
                {"sample_id": cand_id, "unit": unit.id},
                f"{cand_id}：{diagnosis}（年轻向冲突 P={p_young:.2f}，"
                f"年老向冲突 P={p_old:.2f}）")

    # 第五遍：诊断链 + 留一法比较（含全部样品，按单位顺序展开）
    diag_events: list[SeqEvent] = []
    for unit in resolved_order:
        ua = next(u for u in unit_analyses if u.unit.id == unit.id)
        if ua.backbone_event is not None:
            diag_events.append(ua.backbone_event)
        for cand_id in ua.excluded_ids:
            st = next(s for s in ua.stages if s.sample.id == cand_id)
            diag_events.append(SeqEvent(
                id=cand_id, name=f"{cand_id}（{st.sample.material}·{unit.id} 登记）",
                age_bp=st.eff_age, sigma=st.eff_sigma, unit=unit.id, role="sample"))
    loo = None
    if run_loo and len(diag_events) >= 3:
        loo = assess_outliers(diag_events, curve, threshold=site.agreement_threshold, step=step)
        log("留一法剔样比较", "assess_outliers",
            {"chain": [e.id for e in diag_events], "threshold": site.agreement_threshold},
            f"LOO 首选剔除 {loo.recommended_id}；可疑候选 {loo.candidate_ids}")

    return SiteAnalysis(
        site=site, curve=curve, step=step, unit_analyses=unit_analyses,
        backbone=backbone, diagnoses=diagnoses, loo=loo,
        diag_events=diag_events, trace=trace)


def _unit_order(site: Site, unit_id: str) -> int:
    u = site.unit(unit_id)
    return u.order if u else -1



def _diagnose(
    cand_id: str,
    unit: Unit,
    raw_med: float,
    p_young: float,
    p_old: float,
    site: Site,
    adj_old: "EventPosterior | None",
    adj_young: "EventPosterior | None",
    old_anchor_ids: list[str],
    young_anchor_ids: list[str],
) -> tuple[str, str]:
    """根据相邻单位锚点的冲突概率与中位年龄差，给出侵入 / 残留诊断与证据说明。

    判据（容差 60 年）：
    * 候选原始年代显著**年轻于直接上覆（更晚）相邻单位**，且年轻向冲突概率高
      → 晚期侵入；
    * 候选原始年代显著**老于直接下伏（更早）相邻单位**，且年老向冲突概率高
      → 早期残留。
    """
    tol = 60.0
    sample = site.sample(cand_id)
    note = (sample.note.strip() if sample and sample.note else "")
    note_txt = f" {note}" if note else ""
    raw_label = cal_bp_to_label(raw_med)

    if p_young >= 0.8 and adj_young is not None and raw_med <= adj_young.constrained_median - tol:
        aym = adj_young.constrained_median
        gap = aym - raw_med
        detail = (
            f"{cand_id} 原始校准后验中位约 cal BP {raw_med:.0f}（{raw_label}）；"
            f"其登记于 {unit.id}（{unit.name}），而直接上覆的更晚相邻单位 "
            f"{adj_young.event.unit or adj_young.event.id} 序列后验中位为 cal BP {aym:.0f}"
            f"（{cal_bp_to_label(aym)}），候选样品比该上覆层年龄还年轻约 {gap:.0f} 年；"
            f"对全部更晚层位锚点（{', '.join(young_anchor_ids) or adj_young.event.id}）的"
            f"顺序冲突概率最高达 {p_young:.0%}。该年代无法容纳在登记层位的叠压关系中，"
            "指向后期扰动带入（晚期侵入，如灰坑、兽洞/虫洞或扰动带混入）。"
            + note_txt)
        return "晚期侵入", detail

    if p_old >= 0.8 and adj_old is not None and raw_med >= adj_old.constrained_median + tol:
        aom = adj_old.constrained_median
        gap = raw_med - aom
        detail = (
            f"{cand_id} 原始校准后验中位约 cal BP {raw_med:.0f}（{raw_label}）；"
            f"其登记于 {unit.id}（{unit.name}），而直接下伏的更早相邻单位 "
            f"{adj_old.event.unit or adj_old.event.id} 序列后验中位为 cal BP {aom:.0f}"
            f"（{cal_bp_to_label(aom)}），候选样品比该下伏层年龄还老约 {gap:.0f} 年；"
            f"对全部更早层位锚点（{', '.join(old_anchor_ids) or adj_old.event.id}）的"
            f"顺序冲突概率最高达 {p_old:.0%}。该年代远早于遗址主堆积，"
            "指向早期老材料被后期堆积再搬运（早期残留，如老炭/老木效应或地层扰动）。"
            + note_txt)
        return "早期残留", detail

    return "存疑", (
        f"{cand_id} 与骨架相邻锚点的年轻向冲突 {p_young:.0%}、年老向冲突 {p_old:.0%}，"
        "且与直接相邻单位的中位年龄差未超过容差，未达到侵入/残留的强判据，"
        "建议结合样品原位信息与微层位复核。" + note_txt)
