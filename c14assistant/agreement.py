"""一致性指数（OxCal Agreement 的简化实现）与剔除决策。

对序列中每个事件 i：
- c_i(k)：**无约束**校准后验（仅由测年值+曲线得到的多峰分布）；
- q_i(k)：加入地层顺序约束后的边缘后验（sequence.sequence_posteriors）。

定义一致性指数
    A_i = 100 · Σ_k min(c_i(k), q_i(k))
即两个归一化分布在共同网格上的重叠系数（0–100），与 OxCal Agreement index
的直觉一致：接近 100 表示层序与测年相容；低于经验警戒线 60 表示该样品的
校准分布大部分落在序列顺序允许范围之外，可能是**晚期侵入**（偏年轻）或
**早期残留/老木**（偏古老）。

模型整体一致性同时报告：
- A_model（几何平均，OxCal 口径，对极端冲突敏感，可能接近 0）；
- fit_score（算术平均，用于剔除决策，避免单个 A=0 使评分退化）。

剔除决策采用**留一驱动的贪心前向选择**：每一轮枚举“去掉哪个事件后重跑
序列”，选择使保留事件平均一致性提升最大的事件剔除（且该事件自身 A 低于
警戒线、提升超过容差），直到没有低一致性事件或剔除不再改善整体。
另输出基线的全量留一排名，回答“只剔一个该剔谁”。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .sequence import SequenceEvent, SequencePosterior, sequence_posteriors

AGREEMENT_WARN = 60.0  # 一致性警戒线（%，对应 OxCal 常用 60% 阈值）
DIRECTION_TOL_YEARS = 40.0  # 方向判定的中位数偏移容差（年）


def overlap_agreement(c: list[float], q: list[float]) -> float:
    """重叠系数 ×100：Σ min(c_k, q_k)。两个 PMF 均已归一。"""
    if len(c) != len(q):
        raise ValueError("mass vectors must share grid")
    ov = sum(min(a, b) for a, b in zip(c, q))
    return max(0.0, min(100.0, 100.0 * ov))


def geometric_mean(values: list[float], floor: float = 0.5) -> float:
    """0..100 数值的几何平均；对接近 0 的 A 用 floor 兜底以免对数爆炸。"""
    if not values:
        return 0.0
    logs = [math.log(max(v, floor) / 100.0) for v in values]
    return 100.0 * math.exp(sum(logs) / len(logs))


def classify_direction(
    free_median_bp: float, constrained_median_bp: float
) -> tuple[str, float]:
    """返回 (方向标签, 偏移年数 Δ=c_med−q_med)。

    Δ<0：无约束年代更年轻（cal BP 更小）→ 晚期侵入嫌疑；
    Δ>0：更古老 → 早期残留/老木嫌疑。
    """
    delta = free_median_bp - constrained_median_bp
    if delta < -DIRECTION_TOL_YEARS:
        return "late_intrusion", delta
    if delta > DIRECTION_TOL_YEARS:
        return "early_residual", delta
    return "consistent", delta


DIRECTION_LABEL = {
    "late_intrusion": "晚期侵入（测年偏年轻，可能来自后期扰动/挖坑混入）",
    "early_residual": "早期残留（测年偏古老，可能是老木/旧物再利用）",
    "consistent": "与层位顺序基本一致",
}

DIRECTION_SHORT = {
    "late_intrusion": "晚期侵入",
    "early_residual": "早期残留",
    "consistent": "层位一致",
}


@dataclass
class EventAgreement:
    event_id: str
    label: str
    agreement: float
    free_median_bp: float
    constrained_median_bp: float
    delta_years: float
    direction: str
    direction_text: str
    low: bool


@dataclass
class LooRow:
    removed_id: str
    removed_label: str
    removed_agreement: float
    direction: str
    direction_text: str
    score_after: float  # 剔除后保留事件的平均 A（决策口径）
    geo_after: float  # 剔除后 A_model 几何平均
    improvement: float  # score_after - 基线平均 A


@dataclass
class GreedyStep:
    round: int
    removed_id: str
    removed_label: str
    removed_agreement: float
    direction: str
    score_before: float
    score_after: float
    geo_before: float
    geo_after: float
    reason: str


@dataclass
class SequenceAnalysis:
    events: list[SequenceEvent]
    posteriors: list[SequencePosterior]
    agreements: list[EventAgreement]
    model_agreement: float  # 基线几何平均 A_model
    fit_score: float  # 基线算术平均 A（决策口径）
    threshold: float
    loo: list[LooRow]
    recommended_remove: str | None
    recommendation_reason: str
    greedy_steps: list[GreedyStep]
    retained_ids: list[str]
    final_posteriors: list[SequencePosterior]
    final_agreements: list[EventAgreement]
    final_model_agreement: float
    final_score: float

    def agreement_of(self, event_id: str) -> EventAgreement | None:
        for a in self.agreements:
            if a.event_id == event_id:
                return a
        return None

    def to_dict(self) -> dict:
        def event_block(a: EventAgreement, p: SequencePosterior) -> dict:
            return {
                "id": a.event_id,
                "label": a.label,
                "agreement_index": round(a.agreement, 1),
                "low_agreement": a.low,
                "free_median_cal_bp": round(a.free_median_bp, 1),
                "constrained_median_cal_bp": round(a.constrained_median_bp, 1),
                "delta_years": round(a.delta_years, 1),
                "direction": a.direction,
                "direction_text": a.direction_text,
                "constrained_hdr95": [r.to_dict() for r in p.hdr95],
                "constrained_hdr68": [r.to_dict() for r in p.hdr68],
            }

        return {
            "model_agreement_geomean": round(self.model_agreement, 1),
            "fit_score_mean": round(self.fit_score, 1),
            "threshold": self.threshold,
            "events": [event_block(a, p) for a, p in zip(self.agreements, self.posteriors)],
            "leave_one_out": [
                {
                    "removed": r.removed_id,
                    "label": r.removed_label,
                    "own_agreement": round(r.removed_agreement, 1),
                    "direction": r.direction,
                    "direction_text": r.direction_text,
                    "mean_agreement_after": round(r.score_after, 1),
                    "model_agreement_after": round(r.geo_after, 1),
                    "improvement_pp": round(r.improvement, 1),
                }
                for r in self.loo
            ],
            "recommended_remove": self.recommended_remove,
            "recommendation_reason": self.recommendation_reason,
            "greedy_removal_steps": [
                {
                    "round": s.round,
                    "removed": s.removed_id,
                    "label": s.removed_label,
                    "agreement": round(s.removed_agreement, 1),
                    "direction": s.direction,
                    "mean_A_before": round(s.score_before, 1),
                    "mean_A_after": round(s.score_after, 1),
                    "A_model_before": round(s.geo_before, 1),
                    "A_model_after": round(s.geo_after, 1),
                    "reason": s.reason,
                }
                for s in self.greedy_steps
            ],
            "retained_ids": self.retained_ids,
            "final_model_agreement": round(self.final_model_agreement, 1),
            "final_mean_agreement": round(self.final_score, 1),
            "final_events": [
                {
                    "id": p.event_id,
                    "label": p.label,
                    "agreement_index": round(
                        next(a.agreement for a in self.final_agreements if a.event_id == p.event_id),
                        1,
                    ),
                    "median_cal_bp": round(p.constrained_median_bp, 1),
                    "hdr95": [r.to_dict() for r in p.hdr95],
                }
                for p in self.final_posteriors
            ],
        }


def _agreements_for(
    events: list[SequenceEvent],
    posteriors: list[SequencePosterior],
    threshold: float,
) -> list[EventAgreement]:
    out: list[EventAgreement] = []
    for ev, post in zip(events, posteriors):
        a = overlap_agreement(ev.mass, post.mass)
        direction, delta = classify_direction(
            post.unconstrained_median_bp, post.constrained_median_bp
        )
        out.append(
            EventAgreement(
                event_id=ev.id,
                label=ev.label,
                agreement=a,
                free_median_bp=post.unconstrained_median_bp,
                constrained_median_bp=post.constrained_median_bp,
                delta_years=delta,
                direction=direction,
                direction_text=DIRECTION_LABEL[direction],
                low=a < threshold,
            )
        )
    return out


def _fit(
    events: list[SequenceEvent], threshold: float = AGREEMENT_WARN
) -> tuple[list[SequencePosterior], list[EventAgreement], float, float]:
    """拟合序列，返回 (后验, 一致性列表, 几何平均 A_model, 算术平均 score)。"""
    posts, _z = sequence_posteriors(events)
    ags = _agreements_for(events, posts, threshold)
    geo = geometric_mean([a.agreement for a in ags])
    score = sum(a.agreement for a in ags) / len(ags)
    return posts, ags, geo, score


def _loo_rows(
    events: list[SequenceEvent],
    base_ags: list[EventAgreement],
    base_score: float,
) -> list[LooRow]:
    rows: list[LooRow] = []
    for j, victim in enumerate(events):
        kept = events[:j] + events[j + 1 :]
        _, kept_ags, geo_after, score_after = _fit(kept) if len(kept) >= 2 else (
            [], [EventAgreement(victim.id, victim.label, 100.0, 0, 0, 0, "consistent", "", False)],
            100.0,
            100.0,
        )
        va = base_ags[j]
        rows.append(
            LooRow(
                removed_id=victim.id,
                removed_label=victim.label,
                removed_agreement=va.agreement,
                direction=va.direction,
                direction_text=va.direction_text,
                score_after=score_after,
                geo_after=geo_after,
                improvement=score_after - base_score,
            )
        )
    rows.sort(key=lambda r: r.score_after, reverse=True)
    return rows


def analyze_sequence(
    events: list[SequenceEvent],
    threshold: float = AGREEMENT_WARN,
    max_greedy_rounds: int = 4,
    improvement_floor: float = 2.0,
) -> SequenceAnalysis:
    """评估序列一致性、留一剔除排名，并做留一驱动的贪心剔除重拟合。"""
    if len(events) < 2:
        raise ValueError("sequence analysis needs at least 2 events")

    posteriors, agreements, model_a, score = _fit(events, threshold)
    loo = _loo_rows(events, agreements, score)
    best = loo[0]

    # ---- “只剔一个”的建议：留一收益最大且被剔者自身低一致 ----
    recommended_id: str | None = None
    if (
        best.removed_agreement < threshold
        and best.improvement >= improvement_floor
    ):
        recommended_id = best.removed_id
        va = next(a for a in agreements if a.event_id == recommended_id)
        reason = (
            f"单次留一评估中，剔除 {recommended_id}（{va.label}）对整体最合理："
            f"其一致性指数 A={va.agreement:.0f}（<{threshold:.0f} 警戒线），"
            f"方向判定为「{va.direction_text}」；剔除后整体平均一致性 "
            f"{score:.1f}→{best.score_after:.1f}（+{best.improvement:.1f} 个百分点），"
            f"几何平均 A_model {model_a:.1f}→{best.geo_after:.1f}。"
        )
    elif any(a.low for a in agreements):
        worst = min((a for a in agreements if a.low), key=lambda a: a.agreement)
        reason = (
            f"存在低一致性事件（最低 {worst.event_id} A={worst.agreement:.0f}），"
            f"但留一剔除的最大平均一致性提升仅 {best.improvement:.1f} 个百分点，"
            "建议先复核层位归属与测年数据，暂不自动剔除。"
        )
    else:
        reason = (
            f"全部事件一致性指数均 ≥ {threshold:.0f}，地层顺序与测年数据相容，"
            "无需剔除；贝叶斯约束后的区间即为收窄结果。"
        )

    # ---- 留一驱动的贪心迭代剔除 ----
    greedy_steps: list[GreedyStep] = []
    current = events[:]
    cur_posts, cur_ags, cur_geo, cur_score = posteriors, agreements, model_a, score
    for rnd in range(1, max_greedy_rounds + 1):
        cur_loo = _loo_rows(current, cur_ags, cur_score)
        pick = cur_loo[0]
        pick_ag = next(a for a in cur_ags if a.event_id == pick.removed_id)
        if pick_ag.agreement >= threshold:
            break
        if pick.improvement < improvement_floor:
            break
        greedy_steps.append(
            GreedyStep(
                round=rnd,
                removed_id=pick.removed_id,
                removed_label=pick.removed_label,
                removed_agreement=pick_ag.agreement,
                direction=pick_ag.direction,
                score_before=cur_score,
                score_after=pick.score_after,
                geo_before=cur_geo,
                geo_after=pick.geo_after,
                reason=(
                    f"{pick_ag.direction_text}；本轮枚举所有剔除方案后，"
                    f"剔除它平均一致性提升最大（{cur_score:.1f}→{pick.score_after:.1f}）。"
                ),
            )
        )
        idx = next(i for i, e in enumerate(current) if e.id == pick.removed_id)
        current = current[:idx] + current[idx + 1 :]
        cur_posts, cur_ags, cur_geo, cur_score = _fit(current, threshold)

    final_posteriors = cur_posts
    final_agreements = cur_ags

    return SequenceAnalysis(
        events=events,
        posteriors=posteriors,
        agreements=agreements,
        model_agreement=model_a,
        fit_score=score,
        threshold=threshold,
        loo=loo,
        recommended_remove=recommended_id,
        recommendation_reason=reason,
        greedy_steps=greedy_steps,
        retained_ids=[e.id for e in current],
        final_posteriors=final_posteriors,
        final_agreements=final_agreements,
        final_model_agreement=cur_geo,
        final_score=cur_score,
    )
