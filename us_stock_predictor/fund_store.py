"""二次基金预测 · 存储与数据适配层（与股票池完全隔离）。

概念：每个股票组合的 kelly_conf5（置信度综合凯利模型5）逐日组合净值曲线，
被定义成一只"虚拟基金"。本模块负责：
- 基金独立目录 data/fund/（与 data/best 股票池物理分开）；
- 基金净值 nav.csv 的落盘/读取；
- 把单条净值序列包装成模型能吃的 dfi（OHLC=净值，无真实成交量→volume=0）；
- 基金侧全局配置 fund_config.json 的读写。

口径：纯增量模块，不读写任何股票 data/best、config.json，杜绝数据杂交。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATA_DIR
from .safeio import atomic_write_csv, atomic_write_text

# ---- 基金独立根目录 ----
FUND_ROOT = DATA_DIR / "fund"
FUND_PROFILES = FUND_ROOT / "profiles"
FUND_CONFIG_PATH = FUND_ROOT / "fund_config.json"

# 基金净值来源的仓控方法（置信度综合凯利模型5）
FUND_SIZING_METHOD = "kelly_conf5"


def ensure_dirs() -> None:
    FUND_ROOT.mkdir(parents=True, exist_ok=True)
    FUND_PROFILES.mkdir(parents=True, exist_ok=True)


def fund_profile_dir(profile: str) -> Path:
    p = FUND_PROFILES / str(profile)
    p.mkdir(parents=True, exist_ok=True)
    return p


def nav_path(profile: str) -> Path:
    return fund_profile_dir(profile) / "nav.csv"


def backtest_dir(profile: str) -> Path:
    p = fund_profile_dir(profile) / "backtest"
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_nav(profile: str, dates, nav, *, version=None) -> Path:
    """把 kelly_conf5 逐日净值落盘为 nav.csv（date, nav, ret）。

    dates/nav 等长、按时间正序；ret 为相邻净值的收益率。
    """
    ensure_dirs()
    d = [str(x) for x in dates]
    v = np.asarray(nav, dtype=float)
    if len(d) != len(v):
        raise ValueError(f"dates({len(d)}) 与 nav({len(v)}) 长度不一致")
    df = pd.DataFrame({"date": d, "nav": v})
    df["ret"] = df["nav"].pct_change()
    p = nav_path(profile)
    if version is not None:
        df["ledger_version"] = version
        legacy = p.with_name("nav.legacy.csv")
        if p.exists() and not legacy.exists() and "ledger_version" not in pd.read_csv(p, nrows=0):
            atomic_write_text(legacy, p.read_text(encoding="utf-8"))
    atomic_write_csv(p, df, encoding="utf-8")
    return p


def load_nav(profile: str) -> pd.DataFrame | None:
    """读取 nav.csv；不存在返回 None。"""
    p = nav_path(profile)
    if not p.exists():
        return None
    return pd.read_csv(p, encoding="utf-8")


def nav_version(nav: pd.DataFrame) -> str:
    if not nav.empty and "ledger_version" in nav:
        return str(nav["ledger_version"].iloc[0])
    return "legacy"


def build_fund_dfi(nav_df: pd.DataFrame) -> pd.DataFrame:
    """把基金净值包装成 K 线 dfi。

    基金一天只有一个净值、无日内波动和成交量：
    - open/high/low = close = nav；volume/amount = 0；
    - 价格类指标（MA/MACD/RSI/BOLL）有效；KDJ/ATR/量能类因 high=low、volume=0 退化。
    """
    out = pd.DataFrame()
    out["date"] = pd.to_datetime(nav_df["date"])
    nav = nav_df["nav"].astype(float).to_numpy()
    out["open"] = nav
    out["close"] = nav
    out["high"] = nav
    out["low"] = nav
    out["volume"] = 0.0
    out["amount"] = 0.0
    out["change"] = out["close"].diff()
    out["pct_chg"] = out["close"].pct_change() * 100.0
    out["amplitude"] = 0.0
    return out.reset_index(drop=True)


# ---- 基金侧全局配置（全局一套模型勾选）----
def default_fund_config() -> dict:
    from . import model_registry as _R
    return {"fund_enabled_models": _R.default_enabled_ids()}


def load_fund_config() -> dict:
    """缺失时只读返回默认；现存坏库明确报错并保留，不在读取时重写。"""
    try:
        raw = FUND_CONFIG_PATH.read_text(encoding="utf-8")
    except FileNotFoundError:
        return default_fund_config()
    try:
        obj = json.loads(raw)
        _validate_fund_config(obj)
    except (ValueError, TypeError) as exc:
        raise ValueError("基金配置损坏，已保留原文件；请检查 fund_config.json：" + str(exc)) from exc
    return obj


def _validate_fund_config(obj: dict) -> None:
    ids = obj.get("fund_enabled_models") if isinstance(obj, dict) else None
    if (not isinstance(ids, list) or not ids
            or any(not isinstance(mid, str) or not mid.strip() for mid in ids)):
        raise ValueError("fund_enabled_models 须为非空模型ID列表")


def save_fund_config(obj: dict) -> None:
    """显式保存才落盘；临时文件原子替换，失败时保留上一份完整配置。"""
    _validate_fund_config(obj)
    text = json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)
    atomic_write_text(FUND_CONFIG_PATH, text, encoding="utf-8")
