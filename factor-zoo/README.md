# Vibe-Trading 因子库（Factor Zoo）独立抽取

- 抽取日期：2026-11-14
- 来源软件：`Vibe-Trading` v0.1.19（MIT 许可证，仓库 https://github.com/HKUDS/Vibe-Trading）
- 抽取位置：原源码 `agent/src/factors/`、`agent/src/skills/{alpha-zoo,factor-research,multi-factor}`
- 本体许可：MIT；各子库自带 LICENSE/NOTICE，保留在对应目录内

## 目录结构

```
factor-zoo\
├─ README.md                 本说明
├─ factors\                  因子库本体（引擎代码 + 五个因子子库）
│  ├─ base.py                因子基类
│  ├─ registry.py            因子注册表
│  ├─ bench_runner.py        IC/IR 评测引擎
│  ├─ compare_runner.py       因子对比
│  ├─ factor_analysis_core.py 因子分析核心
│  ├─ data_availability.py    数据可用性检查
│  ├─ research_contract.py    研究契约/证据约束
│  ├─ cli_handlers.py         CLI 接入
│  ├─ _backend.py
│  └─ zoo\                   五个预置因子库
└─ skills\                   配套技能文档（在软件本体内供 Agent 调用）
   ├─ alpha-zoo\             浏览/评测整库因子
   ├─ factor-research\       IC/IR、分位回测、因子组合方法论
   └─ multi-factor\          多因子标准化、加权、TopN 选股
```

## 五个因子子库（共 478 个纯因子）

| 子库目录 | 纯因子数 | 来源 / 类型 | 说明 |
|---|---:|---|---|
| `factors\zoo\academic` | 12 | 学术异象 / Fama-French · Carhart | 市值、价值、盈利、投资、动量、反转、偏度、流动性、52周高点等 |
| `factors\zoo\alpha101` | 101 | Kakushadze WorldQuant 101 Formulaic Alphas | 量价截面 Alpha，编号 alpha_001 ~ alpha_101 |
| `factors\zoo\fundamental` | 20 | 基本面因子 | 估值（PB/PS/PE 类）、盈利、质量、成长、杠杆、股息等，含行业中性变体 |
| `factors\zoo\gtja191` | 191 | 国泰君安 Alpha191 | 经典量价/情绪截面因子，编号 alpha_001 ~ alpha_191 |
| `factors\zoo\qlib158` | 154 | 微软 Qlib Alpha158 | 量价技术因子：均线、量价、波动、偏度、相关、Beta、RSV、Rank 等多周期（5/10/20/30/60 日） |
| **合计** | **478** | — | 与软件官方"478 个 Alpha"口径一致 |

> 计数口径：各子库 `.py` 文件减去 `__init__.py` 后即为纯因子实现；目录内 `.py` 总数 495（含引擎与 `__init__`）。

### academic 因子清单（12）
bab、carhart_mom、cma、corr_rewire、high52w、hml、illiq、mkt_rf、retskew、rmw、smb、strev

### fundamental 因子清单（20）
accruals、asset_growth、book_to_market、cash_to_assets、cfo_yield、dividend_yield、dividend_yield_ind_neutral、earnings_growth、earnings_yield、fcf_yield、gross_profitability、leverage、operating_margin、pb、pb_ind_neutral、ps_ttm、ps_ttm_ind_neutral、revenue_growth、roa、roe

## 怎么用

本目录是**因子定义参考库**，供阅读公式、对照实现、或移植到自己的研究环境。

「因坊」本体程序**不加载本目录**——本体（`us_stock_predictor/`）的因子计算在
`factor_operators.py` / `factor_zoo_runtime.py` / `factor_zoo_c13.py` 中独立实现，
轴约定与本目录一致，但不 import 这里的代码。删掉本目录不影响软件运行。

若要在本项目之外单独使用这里的评测引擎，需自行补齐上游依赖（pandas / numpy / scipy 等）
与注册表入口；上游原始项目见 [Vibe-Trading](https://github.com/HKUDS/Vibe-Trading)。

## 研究方法要点（摘自 factor-research 技能文档）

1. 因子值 CSV：行=日期，列=标的代码；收益 CSV 结构必须完全对齐。
2. 收益必须是因子观测日**之后**的前瞻收益，避免前视偏差。
3. 有效性判断看 IC/IR、分位回测；再做因子衰减（不同持有期 IC）、行业/市场差异比较。
4. 多因子组合：先截面 Z-score 标准化，再等权或按 IC 加权，最后 TopN 建仓。

## 许可与免责

- 本目录代码取自 Vibe-Trading，以上游 **MIT** 发布。完整声明与许可全文见同目录 `NOTICE.md`。
- 各子库（alpha101 / gtja191 / qlib158 / academic）的原始出处与许可见各自目录内 `LICENSE.md`、`NOTICE`，其效力优先。
- 因坊本体以 **AGPL-3.0** 发布；就本目录而言 MIT 条款继续有效，可按 MIT 单独使用。
- 因子仅为研究与回测用途，不构成投资建议；历史回测表现不代表未来收益。
