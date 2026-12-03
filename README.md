# 碳十四测年助手（C14 Assistant）

考古研究所的 Python 碳十四测年辅助系统：研究员用**口语提问**，
一个（当前为**离线仿真替身**的）大模型通过 **function-calling 调用校准工具**
完成计算并给出中文报告。全部算法只用 **Python 标准库**，可整体拷贝进
与互联网隔离的所内内网运行。

针对题目中的五个难点，分别有对应实现：

| 难点 | 实现 | 入口 |
|---|---|---|
| 校准曲线有平台、回摆，一个测年值对应多段不相连日历年区间 | 高斯似然校准 + HDR 最高密度区间提取，自动输出多段区间与各段后验概率 | `c14assistant/calibrate.py`、`curve.py`、`data/curve_simplified.csv` |
| 按地层叠压先后做贝叶斯序列建模、收窄区间 | 硬顺序约束下的网格前向-后向 DP，`O(n·G)` 求每个事件的精确边缘后验 | `c14assistant/sequence.py`、`pipeline.py` |
| 一致性指数过低 → 判断晚期侵入/早期残留、剔除哪个最合理 | OxCal 风格重叠一致性指数 `A=100·Σmin(c,q)`（警戒线 60）+ 方向判定 + 留一归因/剔除排名 | `c14assistant/agreement.py`、`pipeline.py` |
| 贝壳、鱼骨先扣海洋储存库效应 | 全球 R（简化 400）+ 局地 ΔR 校正，误差传播，再校准 | `c14assistant/reservoir.py` |
| 同一单位多个样品先检验能否合并 | 逆方差加权平均 + χ²(n−1) 一致性检验（纯标准库不完全伽马求 p 值） | `c14assistant/combine.py`、`stats_utils.py` |

另外包含：中文口语 → 工具调用的**仿真模型替身** `llm_stub.py`、
OpenAI 兼容的**内网真实模型 HTTP 客户端** `llm_http.py`（替换替身即可）、
Agent 工具调用循环 `agent.py`、命令行 `cli.py`、6 问完整场景 `demo.py`、
44 个 unittest 测试。

## 快速开始

要求 Python ≥ 3.9（开发验证环境为 Python 3.15，无任何第三方依赖）。

```bash
# 1) 运行完整场景演示（6 个口语问题，含工具调用过程与中文报告）
python3 demo.py
# 等价：python3 -m c14assistant.cli demo

# 2) 单轮口语提问
python3 -m c14assistant.cli ask "C3 木炭 2450±25 帮我校准，看看有几段区间"
python3 -m c14assistant.cli ask "贝壳 BH-07 2970±35，ΔR=120±40，先扣储库再校准"
python3 -m c14assistant.cli ask "C4a 2770±30 和 C4b 2730±30 同单位，能合并吗"

# 3) 交互式 REPL（支持 :tools / :reset / :quit）
python3 -m c14assistant.cli

# 4) 运行全部测试
python3 -m unittest discover -s tests -t . -v

# 5) 重新生成简化曲线 CSV（可选）
python3 data/generate_curve.py
```

## 演示场景（青溪遗址，虚构教学数据）

四层地层（深→浅 = 老→新）：④层 L4 → ③层 L3 → ②层 L2 → ①层 L1。

- **Q1 多段校准**：C3 木炭 `2450±25`。简化曲线在约 2720–2420 cal BP
  有一个 ~2450 的平台、在 ~2250–1980 有回摆，于是 95% HDR 分裂为两段
  互不相连区间：**公元前 97 年—公元 35 年（约 20%）** 与
  **公元前 782 年—公元前 402 年（约 75%）**。
- **Q2 海洋校正**：贝壳 BH-07 实测 `2970±35`，ΔR=`120±40`，
  扣全球 R=400 后得 `2450±53`，再校准同样得到两段区间
  （前 162—公元 99，约 29%；前 806—前 358，约 66%）。
- **Q3 合并检验**：④层 C4a `2770±30` + C4b `2730±30`，
  加权合并 `2750±21`，χ²=0.89（df=1），p=0.346 ≥ 0.05 → **可合并**，
  校准为单段 **公元前 1003—前 885 年**。
- **Q4 贝叶斯序列 + 剔除决策**：单位主干（L4 合并组、L3=C3、L2=C2、L1=C1）
  序列整体平均一致性 A=89.4。地层顺序把 C3 的双区间收窄为单一高原段
  **公元前 777—前 416 年**（年轻回摆段被排除）。两个单位内可疑样品：
  - **C1R**（①层大块木炭心，`2900±30` → 约 3050 cal BP，早于最深层）：
    A≈0，方向**早期残留/老木**，加入后整体 A 下降 57.8 pp，单次留一剔除收益最大；
  - **C2X**（②层，`2050±25` → 约 1515 cal BP，比上覆①层 C1 的 ~1705 还年轻，
    且记录邻近扰坑 H1）：A≈16，方向**晚期侵入**，破坏度 32.4 pp。
  - 建议剔除顺序 **C1R → C2X**。
- **Q5 多轮跟进**：“先把 C1R 剔除重跑” → 工具以 `exclude=["C1R"]` 重算，
  报告更新为只筛查 C2X 并建议剔除它。
- **Q6 不可合并组**：Ux-1 `2050±25` 与 Ux-2 `2530±28`，
  χ²=163.5，p≈0 → **不能合并**，建议进入序列/剔除分析。

> 上述数字随 `data/curve_simplified.csv` 的最终平滑版本略有 1–3 年浮动，
> 以实际运行输出为准；测试只锁定结构性结论（段数、顺序、方向、排名）。

## 方法说明

### 1. 校准与多段区间（`calibrate.py`）

- 网格：曲线覆盖区间内 1 年一步；曲线值与曲线误差按 CSV 线性插值。
- 似然：`L(t) = Normal(y | μ_curve(t), sqrt(σ_y² + σ_curve(t)²))`，
  先验在曲线区间均匀；后验质量归一化为 PMF。
- 区间：按密度从高到低取累计质量 ≥ 可信度（68%/95%）的单元格（HDR），
  按网格连通性切成若干**互不相连的段**，每段给出 cal BP 端点、
  中文纪年标签（`公元前/公元`，碳十四惯例不设公元 0 年）与段后验概率；
  小于 0.5% 质量的单格噪声碎片自动过滤。

### 2. 海洋储存库校正（`reservoir.py`）

`y_corr = y_meas − (R_global + ΔR)`，
`σ_corr = sqrt(σ_meas² + σ_ΔR² + σ_Rglobal²)`。
本简化项目对全球海洋储库取常数 400 yr；严格研究应使用 Marine20 曲线与
随时间变化的全球 R，代码与报告均对此作了注明。

### 3. 同单位合并检验（`combine.py` + `stats_utils.py`）

逆方差加权均值与误差；统计量 `T = Σ (y_i−μ)²/σ_i² ~ χ²(n−1)`，
p 值用纯标准库实现的正则化不完全伽马（级数 + 连分式）计算；
`p ≥ 0.05` 判定可合并。另输出两两标准化差异定位不一致来源。

### 4. 贝叶斯地层序列（`sequence.py`）

事件按地层叠压从老到新排成链，cal BP 网格下标越大越古老，故硬约束
`k_0 ≥ k_1 ≥ … ≥ k_{n-1}`，联合后验 `∝ Π P_i(k_i)·1[顺序]`。
前向/后向递推：

```
F_i[k] = P_i[k] · Σ_{j≥k} F_{i-1}[j]
B_i[k] = P_i[k] · Σ_{j≤k} B_{i+1}[j]
Q_i[k] ∝ F_i[k]·B_i[k]/P_i[k]
```

复杂度 O(n·G)，确定性、无需 MCMC、无随机种子问题；得到每个事件的
约束边缘后验、中位数与 HDR 区间。

### 5. 一致性指数与剔除决策（`agreement.py` + `pipeline.py`）

- `A_i = 100 · Σ_k min(c_i(k), q_i(k))`：无约束校准分布与顺序约束后验的
  重叠系数（0–100），口径对齐 OxCal Agreement；经验警戒线 60。
- 方向：比较无约束中位数与约束后验中位数（cal BP），
  `Δ<−40 yr` → 偏年轻 = 晚期侵入嫌疑；`Δ>+40 yr` → 偏古老 = 早期残留/老木。
- 遗址级流程（`pipeline.analyze_site`）：先把各单位 primary 样品合并成
  **单位主干链**拟合；再把单位内可疑样品**逐个插入所属层位槽位**重拟合，
  用“加入它使主干平均 A 下降多少”（破坏度 ≈ 留一归因）排序，
  给出建议剔除顺序；同时保留全样本链的留一排名（`full_chain_loo`）供交叉验证。
- `agreement.analyze_sequence` 还提供通用的全链留一表与留一驱动贪心剔除，
  可供 API/测试直接使用。

## 模型替身与内网真实模型替换

`Agent` 只依赖模型客户端的一个方法：

```python
class ModelClient(Protocol):
    def complete(self, messages, tools) -> ModelResponse: ...
```

- 默认 `StubModelClient`（`llm_stub.py`）：确定性中文意图/参数解析，
  能规划多步工具链（储库校正→校准；合并→校准）并把结构化结果渲染成中文报告，
  保证离线演示与测试可重复。它**不做任何数值计算**。
- 接入内网模型时用 `HttpModelClient`（`llm_http.py`，仅用 `urllib`），
  对接 OpenAI 兼容的 `/v1/chat/completions`（支持 tools/tool_calls）：

```python
from c14assistant.agent import Agent
from c14assistant.llm_http import HttpModelClient

model = HttpModelClient(
    base_url="http://llm-gateway.intranet.local/v1",
    model="所内模型名",
    api_key=None,            # 或设环境变量 C14_LLM_API_KEY
    timeout=60,
)
agent = Agent(model=model)
print(agent.ask("把整个遗址做贝叶斯序列分析，看该剔除哪个样品"))
```

工具 Schema 见 `tools.build_default_registry().schemas()`（OpenAI function-calling
格式），系统提示词见 `agent.SYSTEM_PROMPT`（规定了“海洋先校正、同单位先合并、
序列问题走 analyze_site_sequence、数字必须来自工具”等行为）。

## 替换为真实校准曲线

`data/curve_simplified.csv` 是**手工设计的简化教学曲线**（锚点见
`data/generate_curve.py`，刻意包含 Hallstatt 式平台与回摆，非真实 IntCal 数据）。
换成真实曲线（如 IntCal20 截取段）时，保持三列 CSV 即可：

```
cal_bp,c14_age,c14_sigma
1400,1950.0,22.0
...
```

然后在 Python 中 `CalibrationCurve.load("/path/to/intcal_segment.csv")`
传给 `calibrate_age(..., curve=...)` / `pipeline.analyze_site(curve=...)`；
海洋样品建议改用 Marine20 曲线（可按同一 `CalibrationCurve` 接口加载）。

## 目录结构

```
workspace/
├── demo.py                    # 场景演示入口（python3 demo.py）
├── README.md
├── requirements.txt           # 无第三方依赖
├── data/
│   ├── curve_simplified.csv   # 简化曲线（381 行，5 年步长）
│   └── generate_curve.py     # 曲线生成脚本（锚点 + 平滑误差）
├── c14assistant/
│   ├── curve.py               # 曲线加载/插值/纪年标签
│   ├── calibrate.py           # 校准似然 + HDR 多段区间
│   ├── reservoir.py           # 海洋储库校正
│   ├── combine.py             # 同单位合并 χ² 检验
│   ├── stats_utils.py         # 不完全伽马/χ² p 值/加权平均
│   ├── sequence.py            # 地层顺序贝叶斯 DP
│   ├── agreement.py           # 一致性指数/方向/留一/贪心
│   ├── site_data.py           # 青溪遗址虚构数据
│   ├── pipeline.py            # 遗址级编排（合并→主干→筛查→决策）
│   ├── tools.py               # 工具注册表 + JSON Schema
│   ├── answer.py              # 中文报告渲染
│   ├── llm_stub.py            # 仿真模型替身（口语→工具调用）
│   ├── llm_http.py            # 内网真实模型 HTTP 客户端
│   ├── agent.py               # 工具调用循环 + 系统提示词
│   ├── cli.py                 # ask / demo / REPL
│   └── demo_scenarios.py      # 6 个脚本化口语问题
├── scripts/check_pipeline.py  # 管线故事冒烟脚本
└── tests/                     # 44 个 unittest（含 CLI 子进程）
```

## 局限与正式使用建议

- 曲线为简化段（1400–3300 cal BP），先验在该区间均匀；超出范围的样品会给出
  端点质量警告。真实研究应使用完整 IntCal20/Marine20 曲线与相应误差。
- 序列模型是硬顺序 + 均匀顺序先验的网格精确推断，未建模事件间相位（phase）、
  边界（boundary）、沉积速率与 OxCal 式离群点先验；剔除决策是辅助证据，
  最终需结合考古现象（扰坑、层位、木种/木心、样品上下文）。
- 海洋校正对全球储库用常数 400 yr 的简化处理；ΔR 应取当地实测值。
- 仿真替身的中文解析是规则实现，用于离线演示与测试；接入真实模型后
  参数抽取与报告撰写由模型完成，数值仍全部来自本包工具。
