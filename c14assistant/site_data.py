"""演示遗址数据（教学/测试用虚构数据）。

遗址：青溪遗址（虚构），四个地层单位，叠压关系（深→浅 = 老→新）：
④层 L4 → ③层 L3 → ②层 L2 → ①层 L1。

每个单位：
- ``primary``：该单位的主测年样品；多个时先做合并检验（L4 的两个木炭可合并）；
- ``extra``：同单位内需要筛查的可疑样品（可能是侵入/残留）。

数据设计与简化曲线（data/curve_simplified.csv，含平台与回摆）配合：
- L4 主样品 C4a 2770±30 + C4b 2730±30 → 合并 2750±21 → 约 2890 cal BP（前 1000–前 880）；
- L3 主样品 C3 2450±25：压在平台+回摆上，无约束校准给出**两段不相连区间**
  （高原段 ~2349–2733 cal BP，后验 74%；回摆年轻段 ~1909–2052 cal BP，21%），
  经单位主干序列约束后收窄为高原段（~2360–2730，95% 质量集中）；
- L2 主样品 C2 2530±28：回摆区样品，序列后与层位相容（A≈80）；
- L2 extra C2X 2050±25：校准 ~1515 cal BP（公元 355–515），比上覆 L1 的 C1
  （~1705 cal BP，公元 157–333）还年轻 → **晚期侵入**嫌疑，A≈18；
- L1 主样品 C1 2220±30 → ~1705 cal BP，顶层锚点；
- L1 extra C1R 2900±30 → ~3047 cal BP（早于最深的 L4），大块木炭心 →
  **早期残留/老木**嫌疑，A≈0，对整体破坏最大，留一剔除收益最高。

海洋样品（独立问答演示储库校正，不进入陆地序列）：
- BH-07 贝壳 2970±35，ΔR=120±40，全球储库简化取 400 → 校正 2450±53，
  恰好回到平台/回摆年龄，可再演示多段区间；
- FISH-01 鱼骨 2860±40，ΔR=80±30 → 校正 ≈2380±54。
"""

from __future__ import annotations

SITE_NAME = "青溪遗址（教学演示数据；曲线为简化段，非真实 IntCal）"

# 地层单位，按 order 从深（老）到浅（新）排列
UNITS: list[dict] = [
    {
        "id": "L4",
        "name": "④层",
        "order": 0,
        "summary": "最深堆积，灶址",
        "primary": [
            {"id": "C4a", "material": "木炭", "age": 2770.0, "sigma": 30.0},
            {"id": "C4b", "material": "木炭", "age": 2730.0, "sigma": 30.0},
        ],
        "extra": [],
    },
    {
        "id": "L3",
        "name": "③层",
        "order": 1,
        "summary": "含平台歧义样 C3",
        "primary": [
            {"id": "C3", "material": "木炭", "age": 2450.0, "sigma": 25.0},
        ],
        "extra": [],
    },
    {
        "id": "L2",
        "name": "②层",
        "order": 2,
        "summary": "含疑似扰动混入样 C2X",
        "primary": [
            {"id": "C2", "material": "炭化木", "age": 2530.0, "sigma": 28.0},
        ],
        "extra": [
            {
                "id": "C2X",
                "label": "②层样品 C2X（采集记录：出土于②层，邻扰坑 H1）",
                "material": "木炭",
                "age": 2050.0,
                "sigma": 25.0,
                "note": "采集记录提示邻近后期扰坑 H1，可能为晚期侵入",
            },
        ],
    },
    {
        "id": "L1",
        "name": "①层",
        "order": 3,
        "summary": "表土下顶层，含大块木炭心 C1R",
        "primary": [
            {"id": "C1", "material": "木炭", "age": 2220.0, "sigma": 30.0},
        ],
        "extra": [
            {
                "id": "C1R",
                "label": "①层大块木炭心 C1R（可能为老木/早期残留）",
                "material": "木炭（木心）",
                "age": 2900.0,
                "sigma": 30.0,
                "note": "大块木心，可能来自更早堆积或老木利用",
            },
        ],
    },
]

# 海洋来源样品（储库校正演示）
MARINE_SAMPLES: list[dict] = [
    {
        "id": "BH-07",
        "material": "贝壳",
        "age": 2970.0,
        "sigma": 35.0,
        "delta_r": 120.0,
        "delta_r_sigma": 40.0,
        "global_r": 400.0,
        "global_r_sigma": 0.0,
    },
    {
        "id": "FISH-01",
        "material": "鱼骨",
        "age": 2860.0,
        "sigma": 40.0,
        "delta_r": 80.0,
        "delta_r_sigma": 30.0,
        "global_r": 400.0,
        "global_r_sigma": 0.0,
    },
]

# 同一单位合并检验的独立演示组（口语提问可命中）
COMBINE_GROUPS: dict[str, list[dict]] = {
    "L4": UNITS[0]["primary"],
    "T1-H1": [
        {"id": "H1-1", "material": "木炭", "age": 2620.0, "sigma": 30.0},
        {"id": "H1-2", "material": "木炭", "age": 2660.0, "sigma": 30.0},
    ],
    "BAD-UNIT": [
        {"id": "Ux-1", "material": "木炭", "age": 2050.0, "sigma": 25.0},
        {"id": "Ux-2", "material": "木炭", "age": 2530.0, "sigma": 28.0},
    ],
}

# 全部已知样品 id -> 记录（口语解析时回填项目数据）
SAMPLE_REGISTRY: dict[str, dict] = {}
for _u in UNITS:
    for _s in _u["primary"] + _u.get("extra", []):
        SAMPLE_REGISTRY[_s["id"].upper()] = dict(_s, unit=_u["id"])
for _m in MARINE_SAMPLES:
    SAMPLE_REGISTRY[_m["id"].upper()] = dict(_m)


def get_marine_sample(sample_id: str) -> dict | None:
    for m in MARINE_SAMPLES:
        if m["id"].upper() == sample_id.upper():
            return dict(m)
    return None


def get_combine_group(group_id: str) -> list[dict] | None:
    return COMBINE_GROUPS.get(group_id) or COMBINE_GROUPS.get(group_id.upper())
