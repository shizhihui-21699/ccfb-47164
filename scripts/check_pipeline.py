"""验证 pipeline.analyze_site 的完整故事。"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from c14assistant.pipeline import analyze_site

d = analyze_site()
print("site:", d["site_name"])
print("\n== 单位主干序列 ==")
bb = d["backbone_sequence"]
print("backbone A_model(geo)=%.1f mean=%.1f" % (bb["model_agreement_geomean"], bb["fit_score_mean"]))
for e in bb["events"]:
    print(f"  {e['id']} A={e['agreement_index']:5.1f} conMed={e['constrained_median_cal_bp']:.1f}")
    for r in e["constrained_hdr95"]:
        print(f"      q95 {r['label']} mass={r['posterior_mass']:.3f}")
# C3 自由区间（unit_pipeline 里）
c3note = next(n for n in d["unit_pipeline"] if n["unit"] == "L3")
print("  C3 无约束 hdr95:")
for r in c3note["calibration"]["hdr_95"]:
    print(f"      free {r['label']} mass={r['posterior_mass']:.3f}")
l4note = next(n for n in d["unit_pipeline"] if n["unit"] == "L4")
print("  L4 combine:", l4note["combine"]["verdict"], "T=", l4note["combine"]["chi2_T"], "p=", l4note["combine"]["p_value"])

print("\n== 可疑样品筛查 ==")
for s in d["suspect_screen"]:
    print(f"  {s['sample_id']} ({s['unit_id']}) A={s['agreement_index']:5.1f} {s['direction']:15s} "
          f"damage={s['damage_pp']:5.1f} score {s['mean_A_with_sample']} -> without {s['mean_A_without_sample']}")
    print("     free:", [(r['label'], r['probability_percent']) for r in s["free_hdr95"]])
    print("     con :", [(r['label'], r['probability_percent']) for r in s["constrained_hdr95"]])

print("\n推荐剔除顺序:", d["recommended_exclusion_order"], " primary:", d["primary_recommended_remove"])
print(d["decision_summary"])

print("\n== 全样本链 LOO 前三 ==")
for r in d["full_chain_loo"]["leave_one_out"][:4]:
    print(f"  remove {r['removed']:4s} ownA={r['own_agreement']:5.1f} meanA_after={r['mean_agreement_after']:5.1f} gain={r['improvement_pp']:5.1f}")

# 断言
assert d["recommended_exclusion_order"] == ["C1R", "C2X"], d["recommended_exclusion_order"]
assert d["primary_recommended_remove"] == "C1R"
c3bb = next(e for e in bb["events"] if e["id"] == "L3")
assert len(c3bb["constrained_hdr95"]) == 1
assert bb["fit_score_mean"] > 85
c1r = next(s for s in d["suspect_screen"] if s["sample_id"] == "C1R")
c2x = next(s for s in d["suspect_screen"] if s["sample_id"] == "C2X")
assert c1r["direction"] == "early_residual"
assert c2x["direction"] == "late_intrusion"
assert c1r["damage_pp"] > c2x["damage_pp"]
print("\nPIPELINE STORY ASSERTIONS PASSED")
