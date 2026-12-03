"""把工具返回的结构化结果渲染成研究员可读的中文回答。

``llm_stub.StubModelClient`` 在“模型生成最终回答”这一步调用这里的渲染函数；
接入真实模型后，这些结构化结果会作为 tool message 交给模型自行组织语言，
渲染器仍可用于 CLI 的结构化输出与测试快照。
"""

from __future__ import annotations

import json
from typing import Any


def _hdr_lines(ranges: list[dict], indent: str = "  ") -> list[str]:
    lines = []
    for k, r in enumerate(ranges, 1):
        lines.append(
            f"{indent}区间{k}：{r['label']}（{r['cal_bp_old']:.0f}–{r['cal_bp_young']:.0f} cal BP）"
            f"，后验概率约 {r['probability_percent']:.1f}%"
        )
    return lines


def render_calibration(
    cal: dict[str, Any],
    reservoir: dict[str, Any] | None = None,
    combine: dict[str, Any] | None = None,
    question_hint: str = "",
) -> str:
    """渲染单次校准回答（可附带储库校正/合并的前序结果上下文）。"""
    sid = cal.get("sample_id") or question_hint or "样品"
    head = [f"【碳十四校准结果】{sid}"]
    if reservoir:
        head.append(
            f"· 海洋储库校正：实测 {reservoir['raw_c14_age']:.0f}±{reservoir['raw_c14_sigma']:.0f} "
            f"({reservoir.get('material', '海洋样品')}) − 储库偏移 "
            f"{reservoir['total_reservoir_offset']:.0f}（全球 R={reservoir['global_reservoir_r']:.0f}"
            f" + ΔR={reservoir['delta_r']:.0f}±{reservoir['delta_r_sigma']:.0f}）"
            f" → 校正后 ^14C 年龄 {reservoir['corrected_c14_age']:.0f}±"
            f"{reservoir['corrected_c14_sigma']:.1f} yr BP"
        )
    if combine:
        head.append(
            f"· 同单位合并：{combine['n']} 个样品加权平均 {combine['combined_c14_age']:.0f}"
            f"±{combine['combined_c14_sigma']:.1f} yr BP"
            f"（χ²={combine['chi2_T']:.2f}, df={combine['df']}, p={combine['p_value']:.3f}，"
            f"{'可合并' if combine['combinable'] else '不可合并'}）"
        )
    head.append(
        f"· 校准输入：^14C 年龄 {cal['c14_age']:.0f} ± {cal['c14_sigma']:.1f} yr BP；"
        f"后验中位数 {cal['median_cal_bp']:.0f} cal BP，"
        f"主区间峰值约 {cal.get('primary_mode_cal_bp', cal['mode_cal_bp']):.0f} cal BP。"
    )

    r95 = cal.get("hdr_95", [])
    if len(r95) <= 1:
        if r95:
            r = r95[0]
            head.append(
                f"· 95% 可信区间为单段：{r['label']}"
                f"（{r['cal_bp_old']:.0f}–{r['cal_bp_young']:.0f} cal BP，段内质量 {r['probability_percent']:.0f}%）。"
            )
        else:
            head.append("· 未提取到有效区间。")
    else:
        head.append(
            f"· 95% 最高密度区间受曲线平台/回摆影响，分裂为 **{len(r95)} 段互不相连的日历年区间**："
        )
        head.extend(_hdr_lines(r95))
        head.append(
            "  （各段概率为该段占总后验的质量；取整后之和可能略低于 95%。）"
        )

    r68 = cal.get("hdr_68", [])
    if len(r68) > 1:
        head.append(f"· 68% 区间同样多段：" + "；".join(
            f"{r['label']}({r['probability_percent']:.0f}%)" for r in r68
        ))
    if cal.get("outside_warning"):
        head.append(f"⚠ {cal['outside_warning']}")
    head.append(
        "方法：简化曲线线性插值 + 高斯似然（合成测量与曲线误差）+ HDR 区间；"
        "平台/回摆导致的多解需要地层贝叶斯序列进一步收窄。"
    )
    return "\n".join(head)


def render_combine_noncombinable(combine: dict[str, Any]) -> str:
    lines = [
        "【同单位样品合并检验】结论：**不能简单合并**",
        f"· 样品：" + "、".join(
            f"{s['id']}({s['age']:.0f}±{s['sigma']:.0f})" for s in combine["samples"]
        ),
        f"· 加权平均 {combine['combined_c14_age']:.0f}±{combine['combined_c14_sigma']:.1f}，"
        f"但 χ²={combine['chi2_T']:.2f}（df={combine['df']}，临界值 {combine['chi2_critical_0.05']:.2f}），"
        f"p={combine['p_value']:.4f} < {combine['alpha']}。",
        f"· {combine['verdict']}。",
        "· 两两差异：" + "；".join(
            f"{p['a']} vs {p['b']} Δ={p['delta_age']:.0f} yr, z={p['z']}"
            f"{'（>2σ，显著）' if p['significant_at_2sigma'] else ''}"
            for p in combine.get("pairwise", [])
        ),
        "建议：不要取加权平均；应把各样品放入地层贝叶斯序列做一致性指数与留一剔除分析，"
        "判断异常样品是晚期侵入还是早期残留。",
    ]
    return "\n".join(lines)


def _fmt_event_range_line(e: dict, prefix: str = "") -> list[str]:
    out = []
    for r in e.get("constrained_hdr95", e.get("hdr95", [])):
        out.append(
            f"{prefix}{r['label']}（{r['cal_bp_old']:.0f}–{r['cal_bp_young']:.0f} cal BP，"
            f"质量 {r['probability_percent']:.0f}%）"
        )
    return out


def render_site_analysis(d: dict[str, Any]) -> str:
    """渲染遗址级贝叶斯序列 + 剔除决策报告。"""
    curve_display = d.get("curve_display") or d.get("curve_path", "简化曲线")
    L: list[str] = []
    L.append(f"【{d['site_name']}】贝叶斯地层序列与一致性分析报告")
    L.append(f"校准曲线：{curve_display}（简化段 1400–3300 cal BP，含平台与回摆）")
    if d.get("excluded"):
        L.append(f"本次分析按要求已剔除：{'、'.join(d['excluded'])}")
    L.append("")

    # 流程与合并
    L.append("一、数据处理流程")
    for w in d["workflow"]:
        L.append(f"  {w}")
    L.append("")
    L.append("二、同一单位合并检验与单位年代（无序列约束的校准结果）")
    for n in d["unit_pipeline"]:
        cb = n.get("combine")
        if cb:
            L.append(
                f"  · {n['unit']} {n['name']}：{len(cb['samples'])} 个样品合并 "
                f"{cb['combined_c14_age']:.0f}±{cb['combined_c14_sigma']:.1f} yr BP "
                f"（χ²={cb['chi2_T']:.2f}, df={cb['df']}, p={cb['p_value']:.3f} → "
                f"{'可合并' if cb['combinable'] else '不可合并'}）"
            )
        cal = n["calibration"]
        r95 = cal.get("hdr_95", [])
        seg = "；".join(f"{r['label']}({r['probability_percent']:.0f}%)" for r in r95)
        L.append(f"    校准中位数 {cal['median_cal_bp']:.0f} cal BP；95% 区间：{seg}")
    L.append("")

    # 主干序列收窄
    bb = d["backbone_sequence"]
    L.append("三、地层叠压贝叶斯序列（单位主干，网格前向-后向 DP 精确推断）")
    L.append(
        f"  主干整体一致性 A_model(几何平均)={bb['model_agreement_geomean']}，"
        f"平均 A={bb['fit_score_mean']}（警戒线 {d['threshold']:.0f}）。"
    )
    for e in bb["events"]:
        flag = " ⚠低一致" if e["low_agreement"] else ""
        L.append(
            f"  · {e['id']} {e['label']}：A={e['agreement_index']:.0f}{flag}，"
            f"约束后中位数 {e['constrained_median_cal_bp']:.0f} cal BP"
        )
        for line in _fmt_event_range_line(e, prefix="      "):
            L.append(line)
    # 重点：C3 收窄对比
    c3_free = next(n for n in d["unit_pipeline"] if n["unit"] == "L3")["calibration"]
    c3_con = next(e for e in bb["events"] if e["id"] == "L3")
    free_segs = c3_free.get("hdr_95", [])
    con_segs = c3_con.get("constrained_hdr95", [])
    if len(free_segs) >= 2 and len(con_segs) == 1:
        L.append("")
        L.append("  ★ 关键收窄（C3，^14C 2450±25）：")
        L.append(
            "    约束前有 "
            + str(len(free_segs))
            + " 段不相连区间："
            + "；".join(f"{r['label']}（{r['probability_percent']:.0f}%）" for r in free_segs)
        )
        L.append(
            "    地层顺序（④~约前 900 → ②~约前 300–公元初 → ①~公元 250）排除了年轻回摆段，"
            f"约束后只剩 {con_segs[0]['label']}（质量 {con_segs[0]['probability_percent']:.0f}%），"
            "多解被收窄为单一高原段。"
        )
    L.append("")

    # 可疑样品筛查（含留一归因）
    screens = d["suspect_screen"]
    L.append("四、一致性指数与可疑样品筛查（逐个插入所属层位槽位，留一归因）")
    if not screens:
        L.append("  （本次没有待筛查的单位内可疑样品。）")
    else:
        L.append(f"  {'样品':6s} {'单位':4s} {'A':>5s}  {'方向':6s} {'加入后平均A':>10s} {'剔除后A':>8s} {'破坏度':>6s}")
        for s in screens:
            L.append(
                f"  {s['sample_id']:6s} {s['unit_id']:4s} {s['agreement_index']:5.1f}  "
                f"{s.get('direction_label', s['direction']):6s} "
                f"{s['mean_A_with_sample']:10.1f} {s['mean_A_without_sample']:8.1f} "
                f"{s['damage_pp']:6.1f}"
            )
            L.append(f"         考古记录：{s['context_note'] or s['direction_text']}")
            L.append(
                f"         无约束校准："
                + "；".join(f"{r['label']}({r['probability_percent']:.0f}%)" for r in s["free_hdr95"])
            )
            L.append(
                f"         序列约束后："
                + "；".join(f"{r['label']}({r['probability_percent']:.0f}%)" for r in s["constrained_hdr95"])
            )
        L.append(
            "  口径：把每个可疑样品单独放回其出土层位的链槽重跑 DP；破坏度 = "
            "干净主干平均 A − 加入该样品后的平均 A，即剔除它对整体合理性的改善幅度。"
        )
    L.append("")

    # 剔除决策与最终年表
    L.append("五、剔除决策与最终年表建议")
    L.append(f"  {d['decision_summary'].replace(chr(10), chr(10) + '  ')}")
    L.append("")
    L.append("  最终保留的单位年表（贝叶斯约束 95% 区间）：")
    for e in bb["events"]:
        rs = e.get("constrained_hdr95", [])
        if rs:
            L.append(f"  · {e['id']} {e['label']}：{rs[0]['label']}")
    L.append("")
    rec = d.get("recommended_exclusion_order") or []
    if rec:
        L.append(f"  对建议剔除的样品（{'、'.join(rec)}），请结合考古现象复核：扰坑/扰动记录、")
        L.append("  木炭种属与木心/边材效应、样品是否经历二次沉积；确认后可在分析中指定剔除重跑。")
    L.append("  方法局限：本结果基于简化曲线与网格 DP；贝壳/鱼骨应先做 ΔR 校正并用 Marine 曲线，")
    L.append("  正式报告请使用完整 IntCal/Marine 曲线与 OxCal 等专业工具复核。")
    return "\n".join(L)


def render_error(tool_name: str, err: str) -> str:
    return (
        f"工具 {tool_name} 执行出错：{err}\n"
        "请检查输入参数（年龄/误差为正数、样品列表非空），或换一种说法再试。"
    )


def parse_tool_json(content: str) -> dict[str, Any]:
    try:
        return json.loads(content)
    except Exception:
        return {"_raw": content}
