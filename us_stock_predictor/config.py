"""全局路径与配置加载。"""
from __future__ import annotations

import json
from pathlib import Path

# 项目根目录：源码时=包目录上一级；打包后=exe 所在目录
from .env import app_root

ROOT_DIR = app_root()
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"            # 原始抓取数据（每批次 K线 csv / 新闻 json 快照）
STORE_DIR = DATA_DIR / "store"        # 本地数据仓：累积未复权日K与新闻，增量更新/离线兜底
CACHE_DIR = DATA_DIR / "cache"        # 代码映射等缓存
REPORTS_DIR = ROOT_DIR / "reports"    # 分析报告
LOGS_DIR = ROOT_DIR / "logs"
PLUGINS_DIR = ROOT_DIR / "models_plugins"  # 可插拔第三方模型插件目录（放 .py 即被模型池发现）
CONFIG_PATH = ROOT_DIR / "config.json"
MANIFEST_CSV = ROOT_DIR / "manifest.csv"
MANIFEST_MD = ROOT_DIR / "MANIFEST.md"

for _d in (DATA_DIR, RAW_DIR, STORE_DIR, CACHE_DIR, REPORTS_DIR, LOGS_DIR, PLUGINS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

#: 配置结构版本。字段改名 / 删除 / 语义变化时递增，
#: 并在 _MIGRATIONS 里补一条对应迁移函数，老用户升级后自动转换。
SCHEMA_VERSION = 1

#: {目标版本: 迁移函数}。迁移函数收到旧配置 dict，返回新 dict；
#: 抛异常则跳过该步（保留原值，不阻断启动）。
_MIGRATIONS = {}

DEFAULT_CONFIG = {
    "watchlist": [{"symbol": "AAPL", "aliases": ["苹果"]}],
    "benchmark": "SPY",
    "lookback_days": 260,
    "active_model": "ensemble",
    # 启用集：参与日常计算/报告/当期评分的模型（模型池里勾选的子集，有序）。
    # 缺失时按各模型 default_enabled 自动迁移（v6.5→v7.0 等于当前六个模型，行为不变）。
    "enabled_models": ["rule", "logreg", "nn", "momentum", "meanrev", "ensemble"],
    "news": {"per_symbol": 12, "global_keywords": ["美股"],
             "global_articles": 20, "lookback_hours": 72, "fetch_fulltext": False,
             # 新闻本地缓存 TTL（小时）：该窗口内已成功刷新过的大盘/个股新闻直接读 data/store 不联网；
             # 0=每次联网（旧行为）。手动“联网刷新数据”会强制联网并重置计时。news_min_count=命中本地所需最少条数。
             "cache_ttl_hours": 6, "news_min_count": 3,
             # 冷门股条数不足时在线补爬的冷却小时数：冷却内即便不足也先用本地、不重复联网撞超时；手动强刷绕过。
             "retry_cooldown_hours": 3},
    "model": {"technical_weight": 0.7, "sentiment_weight": 0.3,
              "rsi_period": 14, "macd_fast": 12, "macd_slow": 26,
              "macd_signal": 9, "boll_period": 20, "atr_period": 14,
              "target_atr_multiple": 2.0, "stop_atr_multiple": 1.5},
    "risk_free_rate_annual": 0.043,
    "trading_days_per_year": 252,
    "schedule": {"times": ["06:10", "22:10"], "weekdays_only": True},
    # 软件版不联网，网络段仅为兼容旧配置保留
    "network": {"timeout_sec": 12, "retries": 0, "polite_sleep_sec": 0.0,
                "proxies": [], "proxy_rotate": False, "verify_ssl": True},
    "backtest": {"enabled": True, "years": 3, "main_horizon": 20,
                 "horizons": [20, 60], "step": 5, "min_train": 252,
                 "max_train": 756, "rolling_window": 40},
    # 性能：日度 best 全量重算跨股票本地多进程（纯本地 CPU、零联网，不增加任何对外请求）。
    # parallel_workers=进程数：默认 min(8, CPU 逻辑核, 股票数)；设 1=完全串行（回退旧行为）。
    "performance": {"parallel_workers": 8, "all_profiles_workers": 12},
    "credit": {"score_interval_days": 1},
    # 数据质量口径：min_valid_date 定义标的“真实有效起点”，早于该日期的行情（如中转源
    # 抽样/分页残留的稀疏历史）在写入侧丢弃；用于 BTC 等（v8.1.7，R23/R24）。
    "data_quality": {"min_valid_date": {}},
    # 交易成本（v8.1.8 E1）：currency=bp（1bp=0.01%），side=one_way 表示 tiers 内为单程、
    # 往返=2×单程。事件驱动扣费：开/平各半个往返、反手=1完整往返、同向不扣；期末不强制平仓。
    # 下列为保守零售经验默认（非实测），可在 config.json 调整。
    "trading_cost": {
        "currency": "bp", "side": "one_way",
        "tiers": {
            "stock":         {"commission": 0, "spread": 1,  "slippage": 2,  "impact": 1},
            "broad_etf":     {"commission": 0, "spread": 1,  "slippage": 1,  "impact": 1},
            "lever_etf":     {"commission": 0, "spread": 3,  "slippage": 5,  "impact": 2},
            "commodity_etf": {"commission": 0, "spread": 3,  "slippage": 4,  "impact": 2},
            "crypto":        {"commission": 0, "spread": 15, "slippage": 15, "impact": 10},
        },
        # 个股→成本档；未列出的符号默认按 stock（见 trading_cost 模块）。
        "symbol_tier": {
            "AAPL": "stock", "MSFT": "stock", "NVDA": "stock", "AMZN": "stock",
            "GOOGL": "stock", "META": "stock", "TSLA": "stock",
            "QQQ": "broad_etf", "SPY": "broad_etf", "EWY": "broad_etf",
            "MUU": "lever_etf", "BNO": "commodity_etf", "BTC": "crypto",
        },
    },
    "retention_days": 30,
    "report_language": "zh-CN",
    # 配置结构版本（见文件头 SCHEMA_VERSION）。老配置缺此键时按 0 处理并自动迁移。
    "_schema_version": SCHEMA_VERSION,
    # 版本更新检查：软件本体离线运行，只有你主动点「检查更新」，
    # 或把 check_on_start 设为 True 时才会访问 GitHub。失败静默降级，不影响使用。
    "update": {
        "check_on_start": False,
        "check_interval_days": 7,
        "last_check": "",
        "skipped_version": "",
    },
}


def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _read_user_config() -> dict | None:
    """读 config.json；损坏则隔离并回退 .bak，都失败返回 None（用默认配置）。"""
    import json as _json
    if not CONFIG_PATH.exists():
        bak = CONFIG_PATH.with_name(CONFIG_PATH.name + ".bak")
        if bak.exists():  # 主文件被误删，从备份恢复
            try:
                import shutil
                shutil.copy2(bak, CONFIG_PATH)
                return _json.loads(CONFIG_PATH.read_text(encoding="utf-8-sig"))
            except Exception:
                return None
        return None
    try:
        return _json.loads(CONFIG_PATH.read_text(encoding="utf-8-sig"))
    except Exception:
        from .safeio import quarantine, bak_path
        quarantine(CONFIG_PATH)
        b = bak_path(CONFIG_PATH)
        if b.exists():
            try:
                import shutil
                data = _json.loads(b.read_text(encoding="utf-8-sig"))
                shutil.copy2(b, CONFIG_PATH)  # 用备份还原主文件
                return data
            except Exception:
                pass
        return None


def migrate_config(user_cfg: dict) -> tuple[dict, bool]:
    """把用户配置迁移到当前 schema 版本。

    返回 (迁移后的配置, 是否有改动)。迁移只发生在本进程内存里；
    需要落盘时由调用方（bootstrap）决定，避免每次读配置都写文件。
    """
    try:
        ver = int(user_cfg.get("_schema_version") or 0)
    except Exception:
        ver = 0
    changed = False
    while ver < SCHEMA_VERSION:
        nxt = ver + 1
        fn = _MIGRATIONS.get(nxt)
        if fn is not None:
            try:
                out = fn(dict(user_cfg))
                if isinstance(out, dict):
                    user_cfg = out
            except Exception:
                pass  # 单步迁移失败不影响启动
        ver = nxt
        changed = True
    if user_cfg.get("_schema_version") != SCHEMA_VERSION:
        user_cfg["_schema_version"] = SCHEMA_VERSION
        changed = True
    return user_cfg, changed


def load_config() -> dict:
    """读取 config.json，缺失/损坏字段用默认值补齐（损坏自动回退 .bak）。"""
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))  # 深拷贝
    user_cfg = _read_user_config()
    if user_cfg is not None:
        user_cfg.pop("_comment", None)
        user_cfg, _ = migrate_config(user_cfg)
        cfg = _deep_merge(cfg, user_cfg)
    return cfg
