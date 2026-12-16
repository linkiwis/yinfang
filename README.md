# 因坊（离线因子研究与组合回测）

<p align="center">
  <a href="https://github.com/linkiwis/yinfang/releases/latest">
    <img src="https://img.shields.io/badge/%E2%AC%87%20%E4%B8%8B%E8%BD%BD-v3.1.1%20Windows%20%E5%85%8D%E5%AE%89%E8%A3%85-2f855a?style=for-the-badge" alt="下载 v3.1.1">
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/license-AGPL--3.0-2b6cb0?style=for-the-badge" alt="License: AGPL-3.0">
  </a>
</p>

<p align="center">
  <sub>下载地址：<a href="https://github.com/linkiwis/yinfang/releases/latest">github.com/linkiwis/yinfang/releases/latest</a></sub>
</p>

一个纯本地的标的因子研究 / 组合回测工具。**软件本身不含任何联网取数功能，也不附带任何行情或新闻数据**——数据由使用者自行准备并导入。

<p align="center">
  <img src="docs/screenshots/home.png" width="300" alt="因坊首页">
  &nbsp;&nbsp;
  <img src="docs/screenshots/factor-pool.png" width="620" alt="因子库：候选因子与 IC 体检">
  <br>
  <sub>左：首页（v3.1.1）；右：因子库 → 候选库，53 个建档因子带 IC 与冗余标记</sub>
</p>

- 版本：3.1.1；本版新增「检查更新」入口、升级不丢数据的版本化资源机制、配置结构版本与迁移钩子
- 运行环境：Windows 10/11，Python 3.10+（推荐 3.12/3.14）
- 依赖：pandas / numpy / matplotlib / lxml

---

## 一、这个版本包含什么

| 包含       | 说明                                                     |
| -------- | ------------------------------------------------------ |
| 因子库与因子计算 | `factor-zoo` 全量因子定义、因子分类基线 `data/factor_taxonomy.json` |
| 组合工作台    | 组合构建、打分、严选、观察库/静默库、晋级查重                                |
| 回测引擎     | walk-forward 样本外回测、交易成本、风控与仓位模型                        |
| 报告与图表    | 本地 HTML / 图片报告                                         |
| 基金持仓分析框架 | 基于**本地缓存**的 13F 持仓对比（无在线取数）                            |
| 桌面启动器    | `launcher.py`（Tk 图形界面）                                 |

## 二、这个版本明确**不**包含什么

1. **没有取数代码。** 原本的行情、新闻、以及 SEC 13F、OpenFIGI 在线查询，全部已移除，只保留同名接口。
   - 一旦触发，会抛出明确的 `OfflineDataError` / `OfflineNetworkError`，不会静默联网。
2. **没有数据。** `data/store`、`data/raw`、`data/cache` 为空目录；不含历史行情、新闻、报告、实盘记录。
3. **没有个人研究配置。** `config.json` 是出厂默认（4 只演示标的：AAPL / MSFT / NVDA / QQQ），不含任何私域组合与自选池。
4. **没有代理池、没有数据外发通道。** 取数网络配置段已清空。唯一会联网的功能是你主动使用的「Agent 聊天」：它只把对话内容发给你自己配置的大模型服务商，不向作者或任何中间服务器回传数据；软件不预置任何密钥。

> 数据请在合规数据源（券商、交易所授权数据商、SAR 官方站点等）下载后再导入。

## 三、快速开始

### 0. 用打包好的 exe（不想装 Python 就走这条）

去 [Releases](https://github.com/linkiwis/yinfang/releases/latest) 下 `yinfang-v3.1.1-win64.exe`，双击即用。单文件、免安装、不需要 Python。

- 首次启动会花 5–15 秒在同目录释放 `data/`、`config.json`、`models_plugins/`，之后启动很快
- 建议单独建一个文件夹放它，别放桌面或 C 盘根目录
- **可能被杀软误报**：PyInstaller 打包的单文件 exe 常被 Windows Defender / 360 判为可疑。若被拦，选「更多信息 → 仍要运行」，或把该文件夹加进信任区。源码全在仓库里，可自行编译核对
- 升级：用新 exe 直接覆盖旧 exe，数据全保留（详见下文「4. 升级到新版本」）

### 1. 依赖（源码运行才需要）

```bat
pip install -r requirements.txt
```

### 2. 导入行情（必须，否则软件跑不起来）

准备日线 CSV，放到任意目录，然后：

```bat
python 工具\导入行情.py D:\my_data\AAPL.csv
python 工具\导入行情.py D:\my_data\            :: 批量导入整个目录
python 工具\导入行情.py D:\my_data\AAPL.csv --dry-run   :: 只检查不写入
```

- 文件名即代码（`AAPL.csv` → `AAPL`），也可用 `--symbol` 指定
- 自动识别列名：`date/open/close/high/low/volume`、`收盘/开盘/最高/最低/成交量`、`Adj Close` 等常见写法
- 自动补齐 `pct_chg / change / amplitude / amount / turnover`
- 按日期合并去重，可反复导入
- 落盘位置：`data/store/<SYMBOL>_daily.csv`

**数据量建议**：至少 260 个交易日，建议 3 年以上（回测默认回看 3 年）。

### 3. 启动

```bat
python launcher.py          :: 图形界面
python main.py combo        :: 或直接命令行跑组合
```

### 4. 升级到新版本

直接**用新的 `因坊.exe` 覆盖旧的 exe 即可**，程序与数据是分开的（`app_root()` 在打包后返回 exe 所在目录）：

- 你的 `config.json`、`data/store` 行情、`data/agent` 密钥、`reports`、自定义因子与插件，**全部不会被覆盖**。
- 换版本时程序会自动把旧的 `config.json` 备份成 `config.json.v<旧版本号>.bak`，就在旁边，随时可以对比或回滚。
- 新版自带的因子表、因子包、板块映射如果有更新，会先备份到 `data/_seed_backup/<时间戳>/` 再覆盖，旧的永远留着。
- `data/seed_version.json` 记录出厂资源版本，`data/.last_app_version` 记录上次运行的版本，用于判断是否需要升级动作。

**检查更新**：首页「管理工具」区有「检查更新」按钮，点一下会用 3 秒超时去 GitHub 查最新 Release，只读不写、不下载、不替换。启动时是否自动检查由 `config.json` 的 `update.check_on_start` 控制，**默认为 `false`**（不联网）。想关掉就在更新窗口里取消勾选。

> 本程序不自动下载安装包。检查到的版本只做提示，升级仍由你自己下载 exe 覆盖——这样不存在被中间人替换、半截文件覆盖坏程序的风险。

## 四、CSV 格式

最少需要：日期、开盘、收盘、最高、最低、成交量。示例：

```csv
date,open,high,low,close,volume
2024-01-02,185.5,186.7,184.2,185.1,52000000
2024-01-03,184.9,185.8,183.6,184.3,47000000
```

导入后统一为标准 11 列：

```
date,open,close,high,low,volume,amount,amplitude,pct_chg,change,turnover
```

## 五、目录结构

```
yinfang\
├─ launcher.py              桌面启动器
├─ main.py                  命令行入口
├─ config.json              首次运行自动生成（个人配置，已加入 .gitignore）
├─ config.example.json      出厂配置参考
├─ requirements.txt
├─ us_stock_predictor\      核心包（125 个模块）
│   ├─ data_feed.py         行情层（只读本地 CSV）
│   ├─ news_feed.py         新闻层（恒返回空）
│   ├─ http_client.py       HTTP 层（一律拒绝）
│   ├─ fund_holdings.py     13F 持仓（只读本地缓存）
│   └─ ...
├─ factor-zoo\              因子定义
├─ models_plugins\          插件
├─ 工具\
│   └─ 导入行情.py          CSV 导入器
└─ data\
    ├─ factor_taxonomy.json 因子分类基线（软件配置，非行情数据）
    ├─ store\               日线数据（空，需自行导入）
    ├─ raw\                 新闻/原始数据（空）
    └─ cache\               缓存（空）
```

## 六、Agent 聊天（可选联网）

软件默认完全离线运行。**只有在使用「Agent 聊天」时才会联网**，取数、回测、报告生成全程不需要网络。

- 需先在首页「模型管理」里自行填写服务商地址、模型名与 API Key，**软件不预置任何 Key**。
- Key 经 Windows DPAPI 加密后保存在 `data/agent/models.json`，只有当前 Windows 账户能解密；换机器或换用户无法还原。
- 对话内容只会发送到你自己选择的服务商，不经过本项目任何服务器，作者也拿不到。
- 内置预设：DeepSeek、豆包（火山方舟）、通义千问、Kimi、智谱 GLM、文心一言、腾讯混元、硅基流动、OpenAI、Anthropic Claude、Google Gemini、xAI Grok、Mistral、本地 Ollama；另有「自定义」可填任意 OpenAI 兼容端点。
- 大模型生成的内容仅供研究方法参考，可能出错，**不构成投资建议**。

### 助手身份与工具调用

首页「模型管理」右上角有「助手身份设置 →」，也可以从聊天窗口顶栏的「身份」直接进入。

- **6 个预设身份**：研究助手、因子研究员、代码医生、数据质检、改进顾问、自定义。每个身份都带一段完整的系统提示词，决定它用什么口吻说话、先看哪些数据、守哪些规矩。提示词可以直接改、可以恢复默认、可以点「预览最终提示词」看到实际发给模型的内容（身份提示词 + 当前研究状态 + 可用工具清单）。

- **可调用本地工具**：开启后，Agent 不必等你贴数据，会自己去读。共 13 个：

  | 只读（随时可用）                         | 能做什么                                                           |
  | -------------------------------- | -------------------------------------------------------------- |
  | `watchlist`                      | 看标的池、基准、当前模型                                                   |
  | `config_summary`                 | 看回看窗口、成本、因子池等关键配置                                              |
  | `list_factors` / `factor_detail` | 按风格（趋势/反转/摆动/波动/形态/区间/量价/量能/风险/价格水平）或等级（高/中/低）筛因子，看 IC、t 值、覆盖度 |
  | `list_reports` / `read_report`   | 列出并读取已生成的报告（HTML 会自动去掉标签）                                      |
  | `check_data`                     | 逐个 CSV 查行数、日期范围、必需列、样本是否过短                                     |
  | `symbol_stats`                   | 手算区间收益、年化波动、最大回撤、日均成交（未计分红拆股）                                  |
  | `portfolio_metrics`              | 从最近一份报告里抽夏普、回撤等指标                                              |
  | `tail_log`                       | 看运行日志尾部                                                        |

  | 写操作（默认先问你）                 | 能改什么                               |
  | -------------------------- | ---------------------------------- |
  | `set_config`               | 只允许改回看天数、无风险利率、当前模型、基准、年交易日、报告语言六项 |
  | `pool_add` / `pool_remove` | 增删标的池里的标的（不允许清空）                   |

- **写操作默认二次确认**：Agent 想改配置或增删标的时，会弹窗写清"改哪个键、改成什么"，你点允许才执行。关掉确认开关界面上会有红字警告，不建议关。

- **不支持工具调用的服务会自动降级**：若服务商返回不支持 `tools` 的错误，对话会自动退回纯聊天并在界面上提示，不会卡死。

- **单次提问最多 6 轮工具调用**（可调 1–20），到上限会先给出阶段性回答，避免无限循环。

**关于数据外发，需要你知道的一点**：工具只在本机读写文件，不上传任何东西。但工具读到的内容会作为对话上下文发给**你选择的那个模型服务商**，否则模型无法据此回答。也就是说，开启工具后，标的代码、因子名称、报告摘要这类文本会出现在发往服务商的请求里。如果这不可接受，把「允许 Agent 调用本地工具」关掉即可，Agent 就只用你打字的那些内容。

## 七、已知限制

1. **新闻与情绪因子恒为中性**：本版没有新闻源，情绪权重在计算中等效为 0。需要情绪因子可自行扩展 `news_feed.py` 的本地读取。
2. **实时行情不可用**：`get_realtime_quotes()` 恒返回空列表。
3. **基金持仓需自备缓存**：把 13F 快照 JSON 放入 `data/fund_holdings/` 才能使用对比功能。
4. **更新检查只提示、不自动安装**：设计如此。单文件 exe 运行时自身被系统锁定，无法自覆盖；自动替换需要外挂更新器，反而引入半截文件与杀软误报风险。
5. **本目录是源码形态**，可直接 `python launcher.py` 运行；免安装的单文件 `因坊.exe` 由 PyInstaller 打包产出，首次启动会在 exe 同目录释放运行所需文件（约 5–15 秒），之后启动更快。

## 八、免责声明

本软件仅用于个人学习与研究，不构成任何投资建议。软件不含数据、不提供数据、不代为获取数据。使用者自行导入的行情与新闻数据，其来源合法性、授权范围与使用条件由使用者自行负责；请遵守数据提供方的服务条款与所在地法律法规。

因子计算结果、回测收益均为历史模拟，不代表未来表现。

## 九、许可与数据声明

- 本仓库代码以 **GNU Affero General Public License v3.0（AGPL-3.0）** 发布，全文见 `LICENSE`。
- 你可以自由使用、修改、分发（包括收费分发）。但如果你修改了本程序，并通过网络（含部署成 Web 服务、SaaS、接口服务）向他人提供，**必须把修改后的完整源码一并开放**；分发二进制时也必须同时提供对应源码。
- 本仓库包含的部分因子实现另有其原始许可（`factor-zoo/factors/zoo/alpha101/LICENSE.md`、`gtja191/LICENSE.md`、`qlib158/LICENSE.md`、`academic/LICENSE.md`），这些许可优先适用于对应子目录，不因本仓库的 AGPL 而改变。
- 如果你希望在闭源或不公开源码的前提下使用本项目，需要单独取得商业授权（详见下方"商业授权"）。
- **不含任何行情、财务或新闻数据**。`data/` 下只有因子定义表、因子包配置与 11 行板块映射；行情需使用者自行准备并导入。
- 软件不内置任何联网取数功能，不代为获取数据，也不提供数据下载能力。使用者导入的数据，其来源合法性、授权范围与使用条件由使用者自行负责。
- 因子的学术与开源出处见 `NOTICE.txt`（含 WorldQuant Alpha101、国泰君安 191、Qlib 158、学术因子等来源说明）。
- 内置标的清单、板块映射与因子统计仅用于演示与研究流程，**不构成任何标的推荐或投资建议**；回测与统计结果基于历史数据，不代表未来表现。

### 商业授权

AGPL-3.0 对个人研究、教学、开源项目没有额外负担。但如果你的公司在以下场景使用，需要单独取得商业授权：

- 把本项目或其衍生作品集成进闭源产品对外销售；
- 基于本项目提供不公开源码的托管服务或内部平台；
- 无法接受 AGPL 的源码开放义务。

联系方式：在仓库提 Issue 说明用途即可。

## 十、如何参与

- 发现 bug 或想加因子：提 Issue 说明复现步骤或因子公式。
- 提交代码：Fork → 改 `us_stock_predictor/` 或 `factor-zoo/factors/zoo/` → 提 PR。
- 自定义因子也可以不写代码：软件里「因子池 → 候选库 → ＋自定义因子」直接用表达式加。
