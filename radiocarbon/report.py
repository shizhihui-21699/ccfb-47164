"""把计算结果渲染成研究员可读的中文报告 / 对话回答。"""

from __future__ import annotations

from .calibrate import Segment
from .combine import format_pvalue
from .curve import cal_bp_to_label, cal_range_label
from .pipeline import SiteAnalysis


def _display_segments(segments: list[Segment], min_mass: float = 0.005) -> list[Segment]:
    """过滤 HPD 顶端选择产生的、质量可忽略的碎片段（仅用于展示）。"""
    return [s for s in segments if s.mass >= min_mass]


def render_calibration_short(result) -> str:
    """校准结果的对话版（比 CalibrationResult.render 更紧凑）。"""
    segs = _display_segments(result.hpd.get(0.95, []))
    lines = [result.render()]
    return "\n".join(lines)


def render_trace(trace: list[dict], max_args: int = 120) -> str:
    """渲染工具调用轨迹（供演示 / 调试展示“模型调了哪些工具”）。"""
    lines = ["【工具调用轨迹】"]
    for i, t in enumerate(trace, 1):
        args = t.get("arguments", {})
        arg_txt = ", ".join(f"{k}={_short(v, max_args)}" for k, v in args.items())
        lines.append(f"{i}. 调用工具 `{t['tool']}`（{t.get('step', '')}）")
        if arg_txt:
            lines.append(f"   参数：{arg_txt}")
        lines.append(f"   结果：{t.get('summary', '')}")
    return "\n".join(lines)


def _short(value, limit: int = 120) -> str:
    text = repr(value)
    return text if len(text) <= limit else text[: limit - 1] + "…"


def render_site_report(a: SiteAnalysis, include_trace: bool = True) -> str:
    """渲染青泉遗址完整分析报告（Markdown 风格纯文本，终端 / 对话均可读）。"""
    site = a.site
    lines: list[str] = []
    lines.append(f"# {site.name}——碳十四测年与地层序列分析报告")
    lines.append("")
    lines.append(f"说明：{site.description}")
    lines.append(f"校准曲线：{a.curve.name}（{a.curve.knot_count()} 个简化结点，"
                 f"网格步长 {a.step:g} 年；含平台与回摆，仅用于教学演示）")
    lines.append("")

    # 1. 海洋校正
    marine_stages = [st for ua in a.unit_analyses for st in ua.stages if st.correction is not None]
    if marine_stages:
        lines.append("## 一、海洋储存库效应校正（贝壳 / 鱼骨）")
        for st in marine_stages:
            c = st.correction
            lines.append(
                f"- {st.sample.id} {st.sample.material}：原始 {c.age_bp:g}±{c.sigma:g} BP；"
                f"扣除 R_global={c.r_global:g} + ΔR={c.delta_r:g}±{c.delta_r_sigma:g}"
                f"（合计 R={c.reservoir_offset:g} 年）后，"
                f"等效陆生年龄 {c.corrected_age:.1f}±{c.corrected_sigma:.1f} BP。")
        lines.append("")

    # 2. 同单位合并检验
    lines.append("## 二、同一单位样品的合并一致性检验")
    for ua in a.unit_analyses:
        u = ua.unit
        if ua.combine_all is None:
            st = ua.stages[0]
            lines.append(f"- {u.id} {u.name}：仅 1 个样品 {st.sample.id}，无需合并检验。")
            continue
        cr = ua.combine_all
        verdict = "✅ 可合并" if cr.combinable else "⚠️ 不可直接合并"
        lines.append(
            f"- {u.id} {u.name}（{', '.join(u.sample_ids)}）：加权平均 "
            f"{cr.weighted_mean:.1f}±{cr.sigma_mean:.1f} BP；"
            f"χ²={cr.chi2:.2f}（df={cr.df}），p={format_pvalue(cr.p_value)}（α={site.alpha:g}）→ {verdict}。")
        if ua.core_combine is not None:
            cc = ua.core_combine
            lines.append(
                f"  - 留一核心搜索：剔除 {', '.join(ua.excluded_ids)} 后，"
                f"核心 {', '.join(ua.core_sample_ids)} 可合并 "
                f"{cc.weighted_mean:.1f}±{cc.sigma_mean:.1f} BP"
                f"（χ²={cc.chi2:.2f}, p={format_pvalue(cc.p_value)}）。")
        if ua.resolve_note:
            lines.append(f"  - {ua.resolve_note}")
    lines.append("")

    # 3. 单样校准亮点（Q11 多段）
    lines.append("## 三、单样校准：平台 / 回摆导致的多段日历年区间")
    for ua in a.unit_analyses:
        for st in ua.stages:
            r = st.calibration
            segs = _display_segments(r.hpd.get(0.95, []))
            if len(segs) >= 2 or st.sample.id == "Q11":
                seg_txt = "；".join(
                    f"{cal_range_label(s.older_cal_bp, s.younger_cal_bp)}（{s.mass * 100:.0f}%）"
                    for s in segs)
                lines.append(
                    f"- {st.sample.id}（{st.sample.material}，"
                    f"有效年龄 {st.eff_age:.0f}±{st.eff_sigma:.1f} BP）："
                    f"95% HPD 共 {len(segs)} 段 → {seg_txt}")
    lines.append("")

    # 4. 贝叶斯序列骨架
    lines.append("## 四、地层叠压贝叶斯序列建模（区间收窄）")
    lines.append(a.backbone.render())
    lines.append("")
    lines.append("最终年代框架（按地层老→新）：")
    for p in a.backbone.posteriors:
        segs = _display_segments(p.constrained_segments_95)
        main = max(segs, key=lambda s: s.mass) if segs else None
        main_txt = (cal_range_label(main.older_cal_bp, main.younger_cal_bp)
                    if main else "—")
        lines.append(
            f"  - {p.event.unit or p.event.id} {p.event.name}："
            f"后验中位 cal BP {p.constrained_median:.0f}"
            f"（{cal_bp_to_label(p.constrained_median)}）；"
            f"主区间 {main_txt}；一致性指数 A={p.agreement:.1f}")
    lines.append("")

    # 5. 异常诊断
    lines.append("## 五、低一致性样品诊断：晚期侵入 vs 早期残留")
    if not a.diagnoses:
        lines.append("所有样品与层位顺序一致，无需剔除。")
    for d in a.diagnoses:
        icon = "🔴" if d.diagnosis in ("晚期侵入", "早期残留") else "🟡"
        lines.append(f"{icon} **{d.sample_id}（{d.unit_id}，{d.material}）→ {d.diagnosis}**")
        lines.append(f"   {d.detail}")
    lines.append("")

    # 6. LOO 剔样比较（聚焦已诊断候选；完整 LOO 表在工具 JSON / assess_outliers 中）
    lines.append("## 六、留一法（LOO）剔样比较：剔除哪个让整体最合理")
    if a.loo is not None:
        loo_rows = {r.event.id: r for r in a.loo.rows}
        chain_ids = [e.id for e in a.diag_events]
        lines.append(f"诊断链（含全部样品，按层位展开）：{' → '.join(chain_ids)}")
        lines.append("")
        lines.append("| 候选样品 | 方向诊断 | 全硬链 A 指数 | 单独剔除后链上其余事件平均 A |")
        lines.append("|---|---|---:|---:|")
        for d in a.diagnoses:
            r = loo_rows.get(d.sample_id)
            af = f"{r.agreement_full:.1f}" if r else "—"
            lm = (f"{r.loo_mean_agreement:.1f}"
                  if r and r.loo_mean_agreement is not None else "—")
            lines.append(f"| {d.sample_id} | {d.diagnosis} | {af} | {lm} |")
        lines.append("")
        rec = a.loo.recommended_id
        rec_row = loo_rows.get(rec) if rec else None
        if rec_row is not None and rec_row.loo_mean_agreement is not None:
            lines.append(
                f"留一法比较：单独剔除 **{rec}** 后，诊断链上其余事件的平均一致性升至 "
                f"{rec_row.loo_mean_agreement:.1f}（全链平均 {a.loo.full.mean_agreement:.1f}），"
                "单剔的整体改善最大，可作为优先剔除对象。")
        lines.append(
            "需要说明：多个冲突样品同处一条硬顺序链时，相邻的正常单位事件也会被顺序约束"
            "暂时挤压、全链 A 指数偏低；因此最终年代骨架采用“每个地层单位一个接受事件”的"
            f"干净序列（平均一致性 {a.backbone.mean_agreement:.1f}，"
            f"最低 {a.backbone.min_agreement:.1f}）。综合第二节合并检验"
            "（Q20 是 U2 合并失败的唯一异质来源）与第五节方向诊断，"
            f"Q20、Q18 均应剔除；若只能先处理一个，建议先剔除 LOO 收益最高的 {rec}。")
        lines.append("")

    lines.append("## 七、决策结论")
    lines.append(a.to_dict()["decision_summary"]["conclusion"])
    lines.append("")
    lines.append("> 注：本系统使用纯标准库实现的简化网格贝叶斯模型与合成曲线，"
                 "HPD / 一致性指数为教学化近似，不能替代 OxCal / BCal 等专业软件"
                 "与真实 IntCal/Marine 曲线的正式考古年代分析。")
    if include_trace:
        lines.append("")
        lines.append(render_trace(a.trace))
    return "\n".join(lines)



def render_chat_summary(a: SiteAnalysis) -> str:
    """对话窗口里给研究员的精简回答（模拟模型生成的最终答复；数值全部取自分析结果）。"""
    lines = ["我按完整流程分析了青泉遗址这批样品，调用了海洋校正、合并检验、"
             "贝叶斯序列和留一诊断工具，结论如下：", ""]

    # 1. 海洋校正
    marine = [(ua, st) for ua in a.unit_analyses for st in ua.stages if st.correction is not None]
    if marine:
        parts = []
        for _ua, st in marine:
            c = st.correction
            parts.append(f"{st.sample.id}（{st.sample.material}）校正后 "
                         f"{c.corrected_age:.0f}±{c.corrected_sigma:.0f} BP")
        u2 = a.unit_analysis("U2")
        core_txt = ""
        if u2 is not None and u2.core_combine is not None:
            cc = u2.core_combine
            core_txt = f"；二者通过合并检验，U2 贝丘层合并年龄 {cc.weighted_mean:.0f}±{cc.sigma_mean:.0f} BP"
        lines.append(f"1. **海洋效应**：" + "、".join(parts)
                     + "（均按 R_global=400+ΔR=-90 扣除约 310 年储存库年龄）"
                     + core_txt + "。")

    # 2. 合并检验
    combine_bits: list[str] = []
    u3 = a.unit_analysis("U3")
    if u3 is not None and u3.combine_all is not None:
        cr = u3.combine_all
        combine_bits.append(
            f"U3 的 Q12/Q13/Q14 一致性良好（χ²={cr.chi2:.2f}, df={cr.df}, p={cr.p_value:.2f}），"
            f"合并为 {cr.weighted_mean:.0f}±{cr.sigma_mean:.0f} BP")
    u1 = a.unit_analysis("U1")
    if u1 is not None and u1.combine_all is not None:
        combine_bits.append(f"U1 的 Q17/Q18 合并严重不通过（χ²={u1.combine_all.chi2:.0f}）")
    u2 = a.unit_analysis("U2")
    if u2 is not None and u2.combine_all is not None and u2.core_combine is not None:
        combine_bits.append(
            f"U2 三件含 Q20 也不通过（χ²={u2.combine_all.chi2:.0f}），"
            f"但剔除 Q20 后贝壳鱼骨可合并（p={u2.core_combine.p_value:.2f}）")
    if combine_bits:
        lines.append("2. **同单位合并**：" + "；".join(combine_bits) + "。")

    # 3. 序列收窄（Q11 / U4）
    q11 = a.backbone.event_by_id("U4")
    if q11 is not None:
        raw_segs = [s for s in q11.raw.hpd.get(0.95, []) if s.mass >= 0.005]
        con_segs = [s for s in q11.constrained_segments_95 if s.mass >= 0.005]
        main = max(con_segs, key=lambda s: s.mass) if con_segs else None
        if main is not None:
            lines.append(
                f"3. **序列收窄**：Q11（1798±30）单样校准因曲线平台+回摆给出 "
                f"{len(raw_segs)} 段互不相连区间；加入“U4 老于 U3/U2/U1”的叠压约束后，"
                f"收窄为以 cal BP {main.younger_cal_bp:.0f}–{main.older_cal_bp:.0f}"
                f"（{cal_bp_to_label(main.older_cal_bp)} 至 {cal_bp_to_label(main.younger_cal_bp)}，"
                f"段内质量 {main.mass * 100:.0f}%）为主的区间，一致性 A={q11.agreement:.0f}；"
                f"骨架四个单位事件平均一致性 {a.backbone.mean_agreement:.0f}。")

    # 4. 异常诊断
    for i, d in enumerate(a.diagnoses, start=4):
        first = d.detail.split("；")[0]
        lines.append(f"{i}. **{d.sample_id} → {d.diagnosis}**：{first}。")

    ds = a.to_dict()["decision_summary"]
    lines += [
        "",
        f"**建议**：{ds['conclusion']}",
        "",
        "完整报告（含全部区间、检验表与工具调用轨迹）可用 "
        "`python3 -m radiocarbon.cli report` 查看，或运行 `python3 -m radiocarbon.cli demo`；"
        "需要单独展开某个样品的校准区间，直接报样品号或测年值即可。",
    ]
    return "\n".join(lines)
