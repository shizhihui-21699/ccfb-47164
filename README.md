# 碳十四测年助手（Python · 纯标准库 · 内网可运行）

考古研究所的碳十四测年助手：研究员用**口语提问**，对话模型通过**工具调用**完成
校准、海洋储存库校正、同单位合并检验、地层叠压贝叶斯序列建模与异常样品
（晚期侵入 / 早期残留）诊断，并用中文回答。

> 本仓库是为题目交付的**可运行教学/原型系统**：校准曲线是一段人工构造的
> 简化合成数据（含平台与回摆），模型暂由确定性的**仿真接口替身**
> `SimulatedModel` 承担；接入所内内网模型服务时只需替换一个客户端适配器，
> 工具与全部算法不变。所有数据与计算均在本地，**无任何第三方依赖、不访问互联网**。

## 需求与实现对照

| 题目难点 / 要求 | 实现 | 验证 |
|---|---|---|
| 曲线有平台和回摆，一个测年值对应多段互不相连日历年区间 | `radiocarbon/calibrate.py`：1 年网格高斯似然 + HPD 最高密度分段；`data/calibration_curve_simple.csv`（26 结点，平台 cal BP 2260–2400，回摆 1650–2050） | Q11=1798±30 给出 **3 段** 95% 区间（约 1657–1715 / 1955–2019 / 2162–2488 cal BP） |
| 按地层叠压先后做贝叶斯序列把区间收窄 | `radiocarbon/sequence.py`：有序事件链的**精确网格前向-后向（前缀/后缀和）**，硬顺序约束 `t_老 ≥ t_新`，输出每个事件的约束后验与 HPD | 干净骨架平均一致性 94.0；Q11 的 3 段被收窄为平台主段（cal BP 2157–2503，质量 89%） |
| 一致性过低样本判断晚期侵入 / 早期残留、剔除哪个最合理 | 一致性指数 A（原始后验与约束后验交叠度）+ 逐事件**留一法 LOO 重拟合排名** + 相邻单位锚点冲突概率与中位年龄差方向诊断；`pipeline.py` 编排 | Q20 诊断**晚期侵入**（比上覆 U1 还年轻 362 年，冲突 P=100%）；Q18 诊断**早期残留**（比直接下伏 U2 还老 1363 年，P=100%）；LOO 单剔 Q18 收益最大（平均 A 26.0→55.4） |
| 贝壳、鱼骨先扣海洋储存库效应 | `radiocarbon/reservoir.py`：`R=R_global+ΔR` 扣除，误差平方和传播；材料关键词自动识别 | Q15 贝壳 1540±30（ΔR=-90±30）→ 1230±42；Q16 鱼骨 1500±34 → 1190±45 |
| 同一单位多个样本先检验能否合并 | `radiocarbon/combine.py`：逆方差加权平均 + Ward-Wilson 卡方同质性检验（纯标准库正则化不完全伽马，精度 ~1e-14） | U3 三件 χ²=0.86, df=2, p=0.65 → 合并 1720±17；U2 贝壳鱼骨 p=0.52 → 合并 1211±31；U1 一对 χ²=592（p≈1e-130）不可合并；U2 三件含 Q20 χ²=141，LOO 剔除 Q20 后核心可合并 |
| 所里内网与互联网隔离 | 仅用 Python 标准库；曲线/遗址数据随包；默认模型是本地规则替身；HTTP 适配器仅在显式配置内网地址时发请求 | `python3 -m radiocarbon.cli selftest` 38 个测试全过 |
| 模型暂由仿真接口替身 | `radiocarbon/agent.py::SimulatedModel`（中文意图识别 + 参数抽取 + 工具规划 + 中文答复），与真实模型实现同一 `respond(messages, schemas)` 契约 | 4 个口语场景端到端演示，工具调用轨迹完整 |
| 校准曲线取一段简化数据 | `data/calibration_curve_simple.csv` + `data/curve_notes.md` 说明设计 | — |

## 目录结构

```
workspace/
├── radiocarbon/            # 主包（零依赖）
│   ├── curve.py            # 简化曲线加载 / 线性插值 / 交点 / 纪年标签
│   ├── calibrate.py        # 单样校准：网格似然、HPD 多段区间、峰位
│   ├── reservoir.py        # 海洋储存库（ΔR）校正
│   ├── combine.py          # 加权平均 + 卡方合并检验（含不完全伽马）
│   ├── sequence.py         # 地层序贝叶斯序列（DP 精确解）、A 指数、LOO 诊断
│   ├── site.py             # 遗址 / 单位 / 样品数据模型与 JSON 加载
│   ├── pipeline.py         # 遗址级完整工作流编排与侵入/残留诊断
│   ├── report.py           # 中文报告 / 对话摘要渲染
│   ├── tools.py            # 8 个工具的注册表与 JSON-schema（模型可调用）
│   ├── agent.py            # 工具调用循环、SimulatedModel、HttpModelClient
│   └── cli.py              # ask / repl / demo / report / selftest
├── data/
│   ├── calibration_curve_simple.csv   # 简化校准曲线（26 结点，含平台+回摆）
│   ├── curve_notes.md                # 曲线设计说明（非真实曲线免责）
│   └── qingquan_site.json            # 青泉遗址虚构教学数据（4 单位 9 样品）
├── examples/run_demo.py    # 4 场景端到端演示脚本
├── tests/                  # 38 个 unittest（含 DP 对拍暴力枚举）
├── requirements.txt        # 空依赖说明
└── README.md
```

## 快速开始

要求 Python 3.9+（开发与验证使用 Python 3.15），**无需 pip 安装任何包**。

```bash
# 一键看完整演示（4 个口语场景 + 青泉遗址完整报告与工具轨迹），约 3 秒
python3 -m radiocarbon.cli demo
# 或直接运行示例脚本
python3 examples/run_demo.py

# 单轮口语问答
python3 -m radiocarbon.cli ask "1798±30 BP 校准一下"
python3 -m radiocarbon.cli ask "贝壳 1540±30，ΔR=-90±30，先扣海洋效应再校准"
python3 -m radiocarbon.cli ask "第三层 Q12=1700±28、Q13=1735±26、Q14=1725±35 能合并吗"
python3 -m radiocarbon.cli ask "分析青泉遗址整个地层序列，异常样品剔除哪个最合理"
python3 -m radiocarbon.cli ask "..." --json          # 结构化输出（含工具调用）

# 多轮对话（同一 session 保留历史）
python3 -m radiocarbon.cli repl

# 直接打印青泉遗址完整中文分析报告
python3 -m radiocarbon.cli report

# 运行测试
python3 -m radiocarbon.cli selftest
# 或：python3 -m unittest discover -s tests -v
```

## 演示数据讲了一个什么故事

青泉遗址（虚构）四层地层自下而上 U4→U3→U2→U1，另有 H1 晚期灰坑打破①②层：

1. **U4 第④层**：Q11 炭屑 1798±30 BP，正落在曲线平台-回摆能级，单样校准
   给出三段互不相连区间；序列加入叠压约束后，两个年轻分支被排除，收窄到
   约公元前 553–前 207 年的平台主段（中位约公元前 365 年）。
2. **U3 第③层**：Q12/Q13/Q14 三件木炭一致性检验通过，合并 1720±17 BP
   （中位约公元前 77 年，曲线回摆使其仍有多峰，但层位顺序相容，A=94）。
3. **U2 第②层贝丘层**：Q15 贝壳、Q16 鱼骨先按 ΔR=-90±30 扣除约 310 年
   海洋储存库，校正后合并为 1211±31 BP（中位约公元 625 年，A=99.6）。
   同层登记的 Q20 木炭只有 700±30 BP（约公元 1258 年），比上覆 U1 还年轻，
   合并检验与序列锚点均判定为 **晚期侵入**（邻近 H1 灰坑扰动带）。
4. **U1 第①层**：Q17 木炭 1040±25 BP（约公元 896 年，A=100）为正常顶层；
   同层 Q18 木炭 1990±30 BP（约公元前 738 年）比直接下伏 U2 还老约 1363 年，
   判定为 **早期残留**（老炭再沉积）。
5. **剔样决策**：两个样品都应剔除；LOO 比较中单独剔除 Q18 后链上其余事件
   平均一致性提升最大（55.4），可作为优先处理对象；剔除后四单位干净骨架
   平均一致性 94.0、最低 82.3，构成最终年代框架。

## 工具清单（模型可调用）

| 工具 | 作用 |
|---|---|
| `calibrate_c14` | 单样校准 → 68/95% HPD 多段区间、峰位、中文文本 |
| `date_marine_sample` | 海洋样品“ΔR 校正 + 校准”一步完成 |
| `correct_marine_reservoir` | 仅做海洋储存库校正 |
| `combine_measurements` | 加权平均 + 卡方同质性检验与合并决策 |
| `build_sequence` | 任意“老→新”有序事件链的贝叶斯序列建模 |
| `assess_outliers` | 一致性指数 + LOO 排名 + 侵入/残留诊断 |
| `load_site` | 读取内置青泉遗址数据 |
| `analyze_site` | 一键跑完整工作流，返回结构化结果 + `report_text` + `answer` |

工具 schema 为 OpenAI function-calling 风格（`ToolRegistry.schemas()`），
仿真模型与真实模型共用；工具结果统一为 JSON 可序列化字典，中文不转义。

## 接入所内内网真实模型

`SimulatedModel` 与 `HttpModelClient` 实现同一个 `respond(messages, schemas)`
契约。内网模型若提供 OpenAI 兼容的 `/v1/chat/completions`（大多数本地部署
框架都提供），只需：

```bash
export RADIOCARBON_MODEL_BASE_URL="http://model.intranet.local:8000/v1"
export RADIOCARBON_MODEL_NAME="your-local-model"
# 如需要：export RADIOCARBON_MODEL_API_KEY="..."
```

```python
from radiocarbon.agent import Assistant, HttpModelClient
from radiocarbon.tools import ToolRegistry

assistant = Assistant(
    registry=ToolRegistry(),
    model=HttpModelClient(),          # 不配置环境变量会明确报错，不会静默触网
)
print(assistant.ask("青泉遗址整体序列分析，异常样品剔除哪个？").answer)
```

也可以实现自己的 `ModelClient`（如对接所内自研网关 / 本地 vLLM / Ollama），
只需返回 `ModelReply(content=..., tool_calls=[ToolCall(...)])`。
系统提示词（`SYSTEM_PROMPT`）已约束模型：数值必须来自工具、不得编造、
多段区间如实列出、海洋先校正、同单位先合并、按顺序建模与诊断。

## 替换为真实曲线 / 真实遗址

- **曲线**：按 `data/calibration_curve_simple.csv` 的表头
  `cal_bp,c14_bp,sigma` 放入一段真实曲线结点（如 IntCal20 节选），
  用 `CalibrationCurve.load_csv("path/to.csv", name="IntCal20 节选")`
  或在 `ToolRegistry(curve=...)` / `run_site_analysis(curve=...)` 注入；
  海洋样品建议后续改用 Marine 曲线（当前为题意要求的简化 ΔR 扣除）。
- **遗址**：仿照 `data/qingquan_site.json` 写单位（`order` 越大越深越老）、
  样品（可选 `reservoir` 参数）与备注，`load_site("your.json")` 即可驱动
  同一套工作流。

## 算法说明与边界

- 校准是在 1 年（序列默认同）等距网格上的贝叶斯似然：
  `L(t)=N(age; curve.c14(t), √(σ_meas²+σ_curve²))`，曲线定义域上均匀先验；
  区间用 HPD（密度排序累积到水平后连续网格聚段），因此多峰自然产出多段区间。
- 序列模型是**硬顺序约束下的精确网格推断**：前向 `F[i][j]=L_i[j]·Σ_{k≥j}F[i-1][k]`、
  后向 `B[i][j]=Σ_{k≤j}L_{i+1}[k]B[i+1][k]`（网格升序 cal BP、链按老→新），
  边缘 `∝F·B`；`tests/test_sequence.py` 用小网格暴力枚举对拍，误差 <1e-9。
- 一致性指数 `A=100·Σ min(p_raw, p_seq)` 是 OxCal `A_index` 的**简化可解释版本**
  （直方图交叠），阈值默认 55–60 仅作教学警戒。
- 当多个强冲突样品同处一条硬链时，相邻正常事件的全链 A 也会被挤压；
  工作流因此采用“合并/锚点解析出的单位级干净骨架”做最终年代框架，
  并用合并检验 + 相邻锚点方向冲突 + LOO 共同支撑剔样决策（报告第六节有说明）。
- 本系统是教学/原型实现，**不能替代 OxCal、BCal 等专业软件与真实
  IntCal/Marine 曲线的正式考古年代分析**；`data/` 中所有年代数值均为虚构。
