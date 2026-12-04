"""按地层叠压顺序的贝叶斯序列建模。

考古地层学的基本定律是叠压关系：下层（更早堆积）中的样品日历年龄应当
**老于**上层中的样品。单样校准由于曲线平台 / 回摆会给出多段离散区间，
加入顺序约束后，联合后验会把每个事件的区间“收窄”到与层位关系相容的部分。

本模块对**一条有序事件链**做精确的网格贝叶斯计算（不需要 MCMC、不需要
第三方库、结果确定可复现）：

* 网格为曲线定义域上的等距 cal BP 网格（升序，下标越大越老）；
* 每个事件 i 有独立校准似然 ``L_i[j]``（见 :mod:`radiocarbon.calibrate`）；
* 顺序约束：事件按“老 → 新”排列，故相邻事件满足
  ``index(i) ≥ index(i+1)``（cal BP：``t_i ≥ t_{i+1}``）；
* 前向-后向（前缀 / 后缀和）求每个事件的约束后验边缘分布与模型证据；
* 一致性指数 ``A_i`` = 单样原始后验与序列约束后验的直方图交叠度（0–100，
  越高越一致；是 OxCal ``A_index`` 的简化可解释版本，并非同一统计量）；
* 留一法（LOO）：逐个剔除事件重拟合，比较剩余事件的平均一致性，
  回答“剔除哪个样品让整体最合理”；
* 结合原始年代与层位邻接关系，把低一致性样品诊断为
  **晚期侵入**（年代比上覆层还新）或 **早期残留**（年代比下伏层还老）。

遗址级的工作流（海洋校正 → 同单位合并检验 → 序列 → 剔样 → 重拟合）
在 :mod:`radiocarbon.pipeline` 中编排。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .calibrate import (
    CalibrationResult,
    Segment,
    build_grid,
    calibrate_age,
    hpd_segments,
    likelihood_vector,
    median_of,
    normalize,
)
from .curve import CalibrationCurve, cal_bp_to_label

#: 一致性指数默认阈值（低于此值视为可疑；OxCal 常用 60% 作为经验警戒线）
DEFAULT_AGREEMENT_THRESHOLD = 60.0
#: 诊断侵入 / 残留时，相对邻层中位年龄的最小偏离（年）
DIAGNOSE_TOL_YEARS = 60.0


@dataclass
class SeqEvent:
    """序列中的一个定年事件（可以是单样品，也可以是同单位合并后的年龄）。"""

    id: str
    name: str
    age_bp: float
    sigma: float
    unit: str = ""
    material: str = ""
    role: str = "sample"  # sample | combined | unit

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "age_bp": self.age_bp,
            "sigma": self.sigma,
            "unit": self.unit,
            "material": self.material,
            "role": self.role,
        }


@dataclass
class EventPosterior:
    """单个事件在序列模型中的后验。"""

    event: SeqEvent
    raw: CalibrationResult
    constrained_density: list[float]      # 网格升序 cal BP 上的约束后验（和为 1）
    agreement: float                       # 一致性指数 0–100
    constrained_segments_95: list[Segment]
    constrained_segments_68: list[Segment]
    constrained_median: float

    def to_dict(self) -> dict:
        return {
            "event": self.event.to_dict(),
            "raw_median_cal_bp": round(self.raw.median_cal_bp, 1) if self.raw.median_cal_bp else None,
            "raw_intervals_95": [s.to_dict() for s in self.raw.hpd.get(0.95, [])],
            "constrained_median_cal_bp": round(self.constrained_median, 1),
            "constrained_median_label": cal_bp_to_label(self.constrained_median),
            "constrained_intervals_95": [s.to_dict() for s in self.constrained_segments_95],
            "constrained_intervals_68": [s.to_dict() for s in self.constrained_segments_68],
            "agreement_index": round(self.agreement, 1),
        }


@dataclass
class SequenceResult:
    """有序序列模型的完整结果。"""

    grid: list[float]
    events: list[SeqEvent]
    posteriors: list[EventPosterior]
    evidence: float
    mean_agreement: float
    min_agreement: float
    adjacent_violation: list[float]  # 相邻事件原始后验违反层位顺序的概率

    def event_by_id(self, event_id: str) -> EventPosterior | None:
        for p in self.posteriors:
            if p.event.id == event_id:
                return p
        return None

    def to_dict(self) -> dict:
        return {
            "n_events": len(self.events),
            "grid_step_years": round(self.grid[1] - self.grid[0], 3) if len(self.grid) > 1 else None,
            "model_agreement": round(self.mean_agreement, 1),
            "min_agreement": round(self.min_agreement, 1),
            "evidence_log": round(_safe_log(self.evidence), 2),
            "adjacent_order_violation_prob": [round(v, 4) for v in self.adjacent_violation],
            "events": [p.to_dict() for p in self.posteriors],
        }

    def render(self, title: str = "【地层序列贝叶斯建模结果】") -> str:
        lines = [title]
        lines.append(
            f"有序事件 {len(self.events)} 个（按地层从老到新）；"
            f"模型平均一致性指数 {self.mean_agreement:.1f}，"
            f"最低 {self.min_agreement:.1f}"
        )
        for i, p in enumerate(self.posteriors):
            e = p.event
            raw_n = len(p.raw.hpd.get(0.95, []))
            con = [s for s in p.constrained_segments_95 if s.mass >= 0.005]
            con_txt = "；".join(
                f"cal BP {s.younger_cal_bp:.0f}–{s.older_cal_bp:.0f}"
                f"（{cal_bp_to_label(s.older_cal_bp)}~{cal_bp_to_label(s.younger_cal_bp)}，{s.mass * 100:.0f}%）"
                for s in con
            ) or "无"
            lines.append(
                f"  {i + 1}. {e.id} {e.name}（{_fmt_age(e.age_bp)}±{_fmt_age(e.sigma)} BP"
                f"{('，' + e.material) if e.material else ''}）"
            )
            lines.append(
                f"     单样校准：{raw_n} 段 95% 区间，"
                f"中位 {p.raw.median_cal_bp:.0f}（{cal_bp_to_label(p.raw.median_cal_bp)}）"
            )
            lines.append(
                f"     序列约束后：{len(con)} 段，中位 {p.constrained_median:.0f}"
                f"（{cal_bp_to_label(p.constrained_median)}）；95%：{con_txt}"
            )
            lines.append(f"     一致性指数 A = {p.agreement:.1f}")
            if i < len(self.adjacent_violation):
                v = self.adjacent_violation[i]
                if v > 0.05:
                    lines.append(f"     ⚠️ 与下一事件的原始顺序冲突概率 {v * 100:.1f}%")
        return "\n".join(lines)


def _safe_log(x: float) -> float:
    import math

    return math.log(x) if x > 0 else float("-inf")


def _fmt_age(v: float) -> str:
    """年龄数字显示：最多一位小数并去掉多余的 .0。"""
    return f"{v:.1f}".rstrip("0").rstrip(".")


# ---------------------------------------------------------------------------
# 核心求解
# ---------------------------------------------------------------------------

def _prefix_sum(values: list[float]) -> list[float]:
    out: list[float] = []
    acc = 0.0
    for v in values:
        acc += v
        out.append(acc)
    return out


def _suffix_sum(values: list[float]) -> list[float]:
    n = len(values)
    out = [0.0] * n
    acc = 0.0
    for j in range(n - 1, -1, -1):
        acc += values[j]
        out[j] = acc
    return out


def build_ordered_sequence(
    events: list[SeqEvent],
    curve: CalibrationCurve,
    step: float = 1.0,
) -> SequenceResult:
    """对一条“老 → 新”的有序事件链做精确网格贝叶斯推断。"""
    if len(events) < 1:
        raise ValueError("序列至少需要 1 个事件")
    grid = build_grid(curve, step)  # 升序 cal BP：下标越大越老
    m = len(grid)

    # 每个事件的似然向量与单样校准结果（用于一致性与展示）
    lik: list[list[float]] = []
    raw_density: list[list[float]] = []
    raw_results: list[CalibrationResult] = []
    for e in events:
        w = likelihood_vector(e.age_bp, e.sigma, curve, grid)
        lik.append(w)
        raw_density.append(normalize(w))
        # 单样结果用同一网格（calibrate_age 内部会重建等距网格，这里直接复用向量）
        raw_results.append(_raw_result_from_vectors(e, curve, grid, w, raw_density[-1]))

    n = len(events)
    # 前向 F[i][j]：事件 0..i 满足顺序、且事件 i 落在网格 j 的联合权重
    forward: list[list[float]] = [lik[0][:]]
    for i in range(1, n):
        suf_prev = _suffix_sum(forward[i - 1])  # Σ_{k>=j} F[i-1][k]
        forward.append([lik[i][j] * suf_prev[j] for j in range(m)])

    # 后向 B[i][j]：已知事件 i 在 j，事件 i+1..n-1 的未来权重（不含 L_i）
    backward: list[list[float]] = [[1.0] * m for _ in range(n)]
    for i in range(n - 2, -1, -1):
        q = [lik[i + 1][k] * backward[i + 1][k] for k in range(m)]
        pre_q = _prefix_sum(q)  # Σ_{k<=j} L_{i+1}[k] B[i+1][k]
        backward[i] = pre_q

    evidence = sum(forward[n - 1])

    posteriors: list[EventPosterior] = []
    for i, e in enumerate(events):
        marginal = [forward[i][j] * backward[i][j] for j in range(m)]
        c_density = normalize(marginal)
        agree = 100.0 * sum(
            min(raw_density[i][j], c_density[j]) for j in range(m)
        )
        seg95 = hpd_segments(grid, c_density, 0.95)
        seg68 = hpd_segments(grid, c_density, 0.68)
        med = median_of(grid, c_density)
        posteriors.append(
            EventPosterior(
                event=e,
                raw=raw_results[i],
                constrained_density=c_density,
                agreement=min(100.0, max(0.0, agree)),
                constrained_segments_95=seg95,
                constrained_segments_68=seg68,
                constrained_median=med,
            )
        )

    # 相邻事件原始后验违反顺序的概率。网格升序 cal BP（下标越大越老），
    # 链中事件按“老→新”排列，故合法顺序为 index_i >= index_{i+1}；
    # 违反即 P(index_i < index_{i+1})。
    violations: list[float] = []
    for i in range(n - 1):
        ri, rj = raw_density[i], raw_density[i + 1]
        viol = 0.0
        for a in range(m):
            if ri[a] == 0.0:
                continue
            viol += ri[a] * sum(rj[b] for b in range(a + 1, m))
        violations.append(viol)

    agreements = [p.agreement for p in posteriors]
    return SequenceResult(
        grid=grid,
        events=events,
        posteriors=posteriors,
        evidence=evidence,
        mean_agreement=sum(agreements) / len(agreements),
        min_agreement=min(agreements),
        adjacent_violation=violations,
    )


def _raw_result_from_vectors(
    event: SeqEvent,
    curve: CalibrationCurve,
    grid: list[float],
    weights: list[float],
    density: list[float],
) -> CalibrationResult:
    """用已算好的网格向量构造 CalibrationResult（避免重复计算）。"""
    from .calibrate import find_modes

    hpd = {0.68: hpd_segments(grid, density, 0.68), 0.95: hpd_segments(grid, density, 0.95)}
    return CalibrationResult(
        age_bp=event.age_bp,
        sigma=event.sigma,
        curve_name=curve.name,
        step=grid[1] - grid[0] if len(grid) > 1 else 1.0,
        grid=grid,
        weights=weights,
        density=density,
        hpd=hpd,
        modes=find_modes(grid, density),
        median_cal_bp=median_of(grid, density),
    )


# ---------------------------------------------------------------------------
# 一致性诊断与留一法剔样
# ---------------------------------------------------------------------------

@dataclass
class OutlierRow:
    """单个样品的异常诊断行。"""

    event: SeqEvent
    agreement_full: float
    raw_median_cal_bp: float
    constrained_median_cal_bp: float
    loo_mean_agreement: float | None
    loo_agreement_without: dict[str, float] = field(default_factory=dict)
    diagnosis: str = "正常"
    diagnosis_detail: str = ""
    is_candidate: bool = False

    def to_dict(self) -> dict:
        return {
            "id": self.event.id,
            "name": self.event.name,
            "agreement_index_full": round(self.agreement_full, 1),
            "raw_median_cal_bp": round(self.raw_median_cal_bp, 1),
            "raw_median_label": cal_bp_to_label(self.raw_median_cal_bp),
            "constrained_median_cal_bp": round(self.constrained_median_cal_bp, 1),
            "loo_mean_agreement": (
                round(self.loo_mean_agreement, 1) if self.loo_mean_agreement is not None else None
            ),
            "loo_agreement_of_others": {k: round(v, 1) for k, v in self.loo_agreement_without.items()},
            "is_candidate": self.is_candidate,
            "diagnosis": self.diagnosis,
            "diagnosis_detail": self.diagnosis_detail,
        }


@dataclass
class OutlierAssessment:
    """剔样评估结果。"""

    full: SequenceResult
    rows: list[OutlierRow]
    threshold: float
    candidate_ids: list[str]
    recommended_id: str | None
    reference: SequenceResult | None = None  # 剔除全部候选后的参考序列

    def to_dict(self) -> dict:
        return {
            "threshold": self.threshold,
            "candidate_ids": self.candidate_ids,
            "recommended_remove_id": self.recommended_id,
            "rows": [r.to_dict() for r in self.rows],
            "reference_sequence": self.reference.to_dict() if self.reference else None,
            "conclusion": self.conclusion_text(),
        }

    def conclusion_text(self) -> str:
        if not self.candidate_ids:
            return (
                f"所有事件一致性指数均 ≥ {self.threshold:g}，"
                "没有需要剔除的样品；序列模型整体合理。"
            )
        rec = next((r for r in self.rows if r.event.id == self.recommended_id), None)
        parts = [f"一致性低于阈值 {self.threshold:g} 的可疑样品：{', '.join(self.candidate_ids)}。"]
        for r in self.rows:
            if r.is_candidate:
                parts.append(f"  · {r.event.id}：{r.diagnosis}——{r.diagnosis_detail}")
        if rec is not None:
            parts.append(
                f"留一法比较：单独剔除 {rec.event.id} 后，其余事件平均一致性 "
                f"{rec.loo_mean_agreement:.1f}（全模型平均 {self.full.mean_agreement:.1f}），"
                "是“剔除哪个让整体最合理”的首选；建议按迭代清洗流程剔除全部低一致性样品后重拟合。"
            )
        return "\n".join(parts)

    def render(self) -> str:
        lines = ["【一致性指数与剔样诊断】",
                 f"警戒阈值 A < {self.threshold:g}；全序列平均一致性 {self.full.mean_agreement:.1f}"]
        lines.append(f"{'样品':<10}{'A指数':>7}{'原始中位':>10}{'序列中位':>10}{'剔除后均A':>10}  诊断")
        for r in self.rows:
            loo = f"{r.loo_mean_agreement:7.1f}" if r.loo_mean_agreement is not None else "    -  "
            lines.append(
                f"{r.event.id:<10}{r.agreement_full:7.1f}"
                f"{r.raw_median_cal_bp:10.0f}{r.constrained_median_cal_bp:10.0f}{loo:>10}  "
                f"{r.diagnosis}"
            )
        lines.append("")
        lines.append(self.conclusion_text())
        return "\n".join(lines)


def _diagnose_row(
    row: OutlierRow,
    events: list[SeqEvent],
    k: int,
    reference: SequenceResult | None,
) -> None:
    """用剔除候选后的参考序列的层位邻接关系诊断侵入 / 残留。"""
    raw_t = row.raw_median_cal_bp
    # 参考序列中位于 k 之前 / 之后的最近未剔除事件
    older_ref = None  # 列表中更靠前（地层更老）的参考事件后验
    younger_ref = None
    if reference is not None:
        ref_ids = [p.event.id for p in reference.posteriors]
        for idx in range(k - 1, -1, -1):
            if events[idx].id in ref_ids:
                older_ref = reference.event_by_id(events[idx].id)
                break
        for idx in range(k + 1, len(events)):
            if events[idx].id in ref_ids:
                younger_ref = reference.event_by_id(events[idx].id)
                break
    elif k > 0:
        older_ref = None
    detail_parts: list[str] = []
    diagnosis = "一致性偏低，建议核查样品来源 / 测年"
    if younger_ref is not None and raw_t < younger_ref.constrained_median - DIAGNOSE_TOL_YEARS:
        diagnosis = "晚期侵入"
        detail_parts.append(
            f"原始校准中位 cal BP {raw_t:.0f}（{cal_bp_to_label(raw_t)}）"
            f"比其上覆/更晚层位 {younger_ref.event.id} 的序列中位 "
            f"cal BP {younger_ref.constrained_median:.0f} 还要年轻 "
            f"{younger_ref.constrained_median - raw_t:.0f} 年，"
            "不符合其层位，疑似晚期扰动（坑穴、虫洞、后期混入）带入。"
        )
    elif older_ref is not None and raw_t > older_ref.constrained_median + DIAGNOSE_TOL_YEARS:
        diagnosis = "早期残留"
        detail_parts.append(
            f"原始校准中位 cal BP {raw_t:.0f}（{cal_bp_to_label(raw_t)}）"
            f"比其下伏/更早层位 {older_ref.event.id} 的序列中位 "
            f"cal BP {older_ref.constrained_median:.0f} 还要老 "
            f"{raw_t - older_ref.constrained_median:.0f} 年，"
            "疑似早期老材料被后期堆积再搬运（老炭 / 老木效应、地层扰动）。"
        )
    else:
        # 退化为用全序列相邻后验判断方向
        fp = None
        detail_parts.append("与层位顺序的冲突主要体现在后验被顺序约束挤压。")
    row.diagnosis = diagnosis
    row.diagnosis_detail = " ".join(detail_parts)


def assess_outliers(
    events: list[SeqEvent],
    curve: CalibrationCurve,
    threshold: float = DEFAULT_AGREEMENT_THRESHOLD,
    step: float = 1.0,
) -> OutlierAssessment:
    """对有序事件链做一致性评估 + 留一法剔样排名 + 侵入/残留诊断。"""
    if len(events) < 3:
        raise ValueError("异常诊断至少需要 3 个有序事件")
    full = build_ordered_sequence(events, curve, step=step)
    full_map = {p.event.id: p for p in full.posteriors}

    # 第一轮：全模型一致性，确定候选
    candidate_ids = [
        p.event.id for p in full.posteriors if p.agreement < threshold
    ]

    # 剔除全部候选后的参考序列（用于诊断的层位锚点）
    ref_events = [e for e in events if e.id not in set(candidate_ids)]
    reference = build_ordered_sequence(ref_events, curve, step=step) if len(ref_events) >= 2 else None

    rows: list[OutlierRow] = []
    for k, e in enumerate(events):
        fp = full_map[e.id]
        loo_events = events[:k] + events[k + 1 :]
        loo = build_ordered_sequence(loo_events, curve, step=step)
        loo_others = {p.event.id: p.agreement for p in loo.posteriors}
        loo_mean = sum(loo_others.values()) / len(loo_others) if loo_others else None
        row = OutlierRow(
            event=e,
            agreement_full=fp.agreement,
            raw_median_cal_bp=fp.raw.median_cal_bp or 0.0,
            constrained_median_cal_bp=fp.constrained_median,
            loo_mean_agreement=loo_mean,
            loo_agreement_without=loo_others,
            is_candidate=e.id in set(candidate_ids),
        )
        if row.is_candidate:
            _diagnose_row(row, events, k, reference)
        rows.append(row)

    # 推荐：候选中剔除后“其余事件平均一致性”最高者
    recommended = None
    cand_rows = [r for r in rows if r.is_candidate and r.loo_mean_agreement is not None]
    if cand_rows:
        recommended = max(cand_rows, key=lambda r: r.loo_mean_agreement).event.id

    return OutlierAssessment(
        full=full,
        rows=rows,
        threshold=threshold,
        candidate_ids=candidate_ids,
        recommended_id=recommended,
        reference=reference,
    )


@dataclass
class CleaningStep:
    removed_id: str
    reason: str
    mean_agreement_before: float
    mean_agreement_after: float
    diagnosis: str


@dataclass
class CleanSequenceResult:
    history: list[CleaningStep]
    assessment: OutlierAssessment | None
    final: SequenceResult
    removed_ids: list[str]


def iterative_clean_sequence(
    events: list[SeqEvent],
    curve: CalibrationCurve,
    threshold: float = DEFAULT_AGREEMENT_THRESHOLD,
    step: float = 1.0,
    max_remove: int = 5,
) -> CleanSequenceResult:
    """迭代剔除低一致性样品：每轮用 LOO 选出“剔除后整体最合理”的一个，
    直到所有保留事件一致性 ≥ 阈值或仅剩 2 个事件。"""
    current = list(events)
    history: list[CleaningStep] = []
    last_assessment: OutlierAssessment | None = None
    for _ in range(max_remove):
        if len(current) <= 2:
            break
        assess = assess_outliers(current, curve, threshold=threshold, step=step)
        last_assessment = assess
        if not assess.candidate_ids or assess.recommended_id is None:
            break
        rec_id = assess.recommended_id
        rec_row = next(r for r in assess.rows if r.event.id == rec_id)
        before = assess.full.mean_agreement
        current = [e for e in current if e.id != rec_id]
        after = build_ordered_sequence(current, curve, step=step).mean_agreement
        history.append(
            CleaningStep(
                removed_id=rec_id,
                reason=rec_row.diagnosis_detail or rec_row.diagnosis,
                mean_agreement_before=before,
                mean_agreement_after=after,
                diagnosis=rec_row.diagnosis,
            )
        )
    final = build_ordered_sequence(current, curve, step=step)
    return CleanSequenceResult(
        history=history,
        assessment=last_assessment,
        final=final,
        removed_ids=[h.removed_id for h in history],
    )
