# CHANGELOG

## 3.1.1 — 2026-12-15

### 新增：检查更新

- 首页「管理工具」加「检查更新」按钮：查 GitHub 最新 Release，只提示版本号与发布日期，**不下载、不替换、不上传任何本地内容**
- 单线程 + 3 秒超时，接口不通 / 限流 / 未发布都有中文提示，绝不阻塞界面
- `config.json` 新增 `update` 段：`check_on_start`（默认 `false`）、`check_interval_days`、`last_check`、`skipped_version`
- 不自动安装是设计选择：单文件 exe 运行时自身被系统锁定，无法自覆盖；外挂更新器会引入半截文件与杀软误报风险

### 新增：界面版权声明

- 首页底部加「© 2026 Yinfang Authors · 以 AGPL-3.0 发布 · 查看许可」，点击弹出许可说明并可跳转 LICENSE（对应 AGPL-3.0 第 0 条对界面适当法律声明的建议）

### 改进：升级不丢数据

- **出厂资源版本化**：新增 `data/seed_version.json` 记录种子版本。因子表、因子包、板块映射、使用说明、NOTICE、示例配置被列入 `SEED_MANAGED`，版本提升时先备份到 `data/_seed_backup/<时间戳>/` 再覆盖，修掉「老用户永远拿不到新因子表」的问题
- **配置结构版本**：`DEFAULT_CONFIG` 加 `_schema_version`，配套 `_MIGRATIONS` 与 `migrate_config()` 迁移钩子，为后续字段改名/删除留出通道（深合并只能加键，改不了名）
- **升级前备份**：应用版本变化时把 `config.json` 备份成 `config.json.v<旧版本>.bak`；`data/.last_app_version` 记录上次运行版本

### 修复

- **记事本改配置会丢设置**：Windows 记事本另存的 UTF-8 带 BOM，`json.loads` 见状抛 `Unexpected UTF-8 BOM`，旧逻辑据此判定配置损坏并隔离，用户的自选池与模型选择被静默重置为出厂默认。读取统一改用 `utf-8-sig`（`config.py`、`agent_tools.py`、`agent_client.py`）

### 文档

- README 补「4. 升级到新版本」与已知限制说明；使用说明新增「【升级与检查更新】」与 3 条常见问题；NOTICE 同步

### 验证

- 三场景真机实测 18 项全通过：干净首启（释放齐全 / 版本号 3.1.1）、老用户升级（自定义字段与自选池保留 / taxonomy 升新版 / 旧文件进备份 / 生成 .bak）、BOM 配置（正常读取不隔离）

---

## 3.1.0 — 2026-12-15

### 新增：助手身份与 Agent 工具调用

- 助手身份窗口（模型管理右上角 / 聊天顶栏「身份」）：6 个预设身份（研究助手、因子研究员、代码医生、数据质检、改进顾问、自定义），提示词可编辑、可恢复默认、可预览最终发给模型的内容
- 13 个本地工具：10 只读（标的池、配置、因子库、报告、日志、数据质检、行情统计、组合指标）+ 3 写（改配置六项、增删标的）
- 工具循环：最多 N 轮（默认 6），两种协议各自拼消息格式；写操作弹窗确认；服务不支持 tools 自动降级；流式效果用分片模拟
- 设置项：`use_tools`、`confirm_writes`、`max_rounds`、`history_limit`，存 `data/agent/settings.json`

### 修复

- 因子筛选说明写「等级 S/A/B/C」而实际是高/中/低，导致模型照说明传筛出 0 条；改为高/中/低并做归一
- 系统提示把 watchlist 对象数组直接 str()，会把整段字典发给模型；改为只提取代码
- 模型管理「协议」提示文字被下拉框压掉半截，缩短为「openai 或 anthropic」

### 文档

- README 新增「助手身份与工具调用」；使用说明新增「【助手身份】」「【Agent 能调用的工具】」；NOTICE 补工具调用说明与数据外发口径
- 交付说明新增第九节

### 验证

- 工具层 38 项、工具循环 29 项（本地假服务，不连外网）全部通过
- exe 端到端：空目录首启 → 首页 → Agent 聊天 → 模型管理 → 助手身份 全部可打开

---

# 版本变更记录（CHANGELOG）

当前版本：**8.33.11**

<!-- AUTO-CHANGES:START -->

> 本区由软件自动维护（最近刷新：2026-12-15 00:31:30，共 15 条记录）。源码文件每次改动会被 SHA256 自动检测并登记；
> 待补充摘要可用 `python main.py note "改动说明"` 补写。

| 时间 | 版本 | 类型 | 涉及文件 | 摘要 | 记录方 |
|---|---|---|---|---|---|
| 2026-12-15 00:31:30 | 8.33.11 | 模型切换 | config.json | 已删除自定义因子 USER_9878BE26 | user |
| 2026-12-15 00:31:25 | 8.33.11 | 模型切换 | config.json | 已加入自定义因子「测试·20日乖离」 | user |
| 2026-12-15 00:30:54 | 8.33.11 | 模型切换 | config.json | 已删除自定义因子 USER_403EBD7B | user |
| 2026-12-15 00:30:50 | 8.33.11 | 模型切换 | config.json | 已加入自定义因子「测试·20日乖离」 | user |
| 2026-12-15 00:30:15 | 8.33.11 | 模型切换 | config.json | 已删除自定义因子 USER_B34A207D | user |
| 2026-12-15 00:30:11 | 8.33.11 | 模型切换 | config.json | 已加入自定义因子「测试·20日乖离」 | user |
| 2026-12-15 00:14:56 | 8.33.11 | 模型切换 | config.json | 已加入自定义因子「测试·20日乖离」 | user |
| 2026-12-15 00:14:56 | 8.33.11 | 模型切换 | config.json | 已保存研究因子组合「自测·自定义因子组合」 | user |
| 2026-12-15 00:14:56 | 8.33.11 | 模型切换 | config.json | 已删除因子组合 user_test_pack | user |
| 2026-12-15 00:14:56 | 8.33.11 | 模型切换 | config.json | 已删除自定义因子 USER_1526C7CE | user |
| 2026-12-15 00:14:55 | 8.33.11 | 模型切换 | config.json | 已删除自定义因子 USER_54AEA20E | user |
| 2026-12-15 00:14:34 | 8.33.11 | 模型切换 | config.json | 已删除自定义因子 USER_5D53DE5C | user |
| 2026-12-15 00:14:34 | 8.33.11 | 模型切换 | config.json | 已加入自定义因子「测试·20日乖离」 | user |
| 2026-12-15 00:14:14 | 8.33.11 | 模型切换 | config.json | 已加入自定义因子「测试·20日乖离」 | user |
| 2026-12-14 21:15:35 | 8.33.11 | 自动检测 | README.md;VERSION;config.example.json;config.json;factor-... | 自动检测到源码改动（新增 README.md, VERSION, config.example.json, config.json, factor-zoo/README.md, factor-zoo/factors/__init__.py, factor-zoo/factors/_backend.py, factor-zoo/factors/base.py, factor-zoo/factors/bench_runner.py, factor-zoo/factors/bench_runner_strict.py, factor-zoo/factors/cli_handlers.py, fact | auto |

<!-- AUTO-CHANGES:END -->
