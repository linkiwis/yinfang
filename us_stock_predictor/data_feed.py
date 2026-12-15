"""行情数据层（软件版·离线）。

本模块不包含任何联网取数代码——所有行情数据均来自用户自行导入的本地 CSV：
    data/store/<SYMBOL>_daily.csv
列要求：date,open,close,high,low,volume,amount,amplitude,pct_chg,change,turnover

导入方式：主界面点「导入行情 CSV」（源码用户也可运行 工具/导入行情.py）。
"""
from __future__ import annotations

import json
import logging
from datetime import date, datetime

import pandas as pd

from . import datastore
from .config import CACHE_DIR

log = logging.getLogger("data_feed")


class OfflineDataError(RuntimeError):
    """软件版未内置取数功能，需要用户导入本地数据。"""


FALLBACK_NAMES = {
    "AAPL": "苹果", "MSFT": "微软", "NVDA": "英伟达", "AMZN": "亚马逊",
    "GOOGL": "谷歌", "GOOG": "谷歌", "META": "Meta平台", "TSLA": "特斯拉",
    "AVGO": "博通", "AMD": "超微半导体", "INTC": "英特尔", "QCOM": "高通",
    "MU": "美光", "TXN": "德州仪器", "ADBE": "奥多比", "ORCL": "甲骨文",
    "CRM": "赛富时", "NOW": "ServiceNow", "SHOP": "Shopify", "SNOW": "Snowflake",
    "PLTR": "Palantir", "UBER": "优步", "NFLX": "奈飞", "DIS": "迪士尼",
    "JPM": "摩根大通", "BAC": "美国银行", "GS": "高盛", "MS": "摩根士丹利",
    "V": "Visa", "MA": "万事达", "BRK.B": "伯克希尔", "JNJ": "强生",
    "PFE": "辉瑞", "UNH": "联合健康", "XOM": "埃克森美孚", "CVX": "雪佛龙",
    "COST": "好市多", "WMT": "沃尔玛", "HD": "家得宝", "MCD": "麦当劳",
    "KO": "可口可乐", "PEP": "百事", "TSM": "台积电", "ASML": "阿斯麦",
    "BABA": "阿里巴巴", "PDD": "拼多多", "JD": "京东", "BIDU": "百度",
    "NIO": "蔚来", "XPEV": "小鹏", "LI": "理想汽车", "TME": "腾讯音乐",
    "BILI": "哔哩哔哩", "NTES": "网易", "TCOM": "携程", "BILI": "哔哩哔哩",
    "SPY": "标普500ETF", "QQQ": "纳指100ETF", "DIA": "道指ETF",
    "IWM": "罗素2000ETF", "VOO": "先锋标普ETF",
}


_KLINE_COLS = ["date", "open", "close", "high", "low", "volume", "amount",
               "amplitude", "pct_chg", "change", "turnover"]


_TX_EXCHANGE = {"oq": "NASDAQ", "ob": "NASDAQ", "ny": "NYSE",
                "am": "NYSE(ARCA)", "pk": "OTC", "us": "US"}


_SYMBOL_CACHE = CACHE_DIR / "symbol_map.json"


def _load_symbol_cache() -> dict:
    """读取本地代码映射缓存（导入工具会维护，可缺省）。"""
    try:
        p = CACHE_DIR / "symbol_map.json"
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        pass
    return {}


def resolve_symbol(symbol):
    """本地解析：不联网，名称优先取缓存，其次取内置表，最后回退代码本身。"""
    sym = str(symbol).strip().upper()
    rec = _load_symbol_cache().get(sym) or {}
    return {
        "symbol": sym,
        "name": rec.get("name") or FALLBACK_NAMES.get(sym, sym),
        "exchange": rec.get("exchange", ""),
        "secid": rec.get("secid", ""),
        "source": "local",
    }


def get_daily_kline(symbol, lookback=260, *args, **kwargs):
    """只读本地日K。缺数据时抛出明确错误，提示导入。"""
    sym = str(symbol).strip().upper()
    df = datastore.load_kline(sym)
    if df is None or df.empty:
        raise OfflineDataError(
            f"本地没有 {sym} 的日K数据。请点主界面「导入行情 CSV」导入，"
            f"把 CSV 放到 data/store/{sym}_daily.csv")
    return df.tail(int(lookback)).reset_index(drop=True)


def refresh_daily_kline(symbol, lookback, *args, **kwargs):
    """软件版不联网，刷新等同于重新读取本地文件。"""
    return get_daily_kline(symbol, lookback)


def get_realtime_quotes(symbols):
    """软件版不提供实时快照。"""
    return []


def search_stocks(keyword, limit=8):
    """在本地代码表与内置名称表中做模糊搜索，不联网。"""
    kw = str(keyword).strip()
    if not kw:
        return []
    k = kw.upper()
    out = []
    seen = set()
    for sym, name in FALLBACK_NAMES.items():
        if k in sym or kw in name:
            out.append({"symbol": sym, "name": name})
            seen.add(sym)
    for sym, rec in _load_symbol_cache().items():
        if sym in seen:
            continue
        nm = str((rec or {}).get("name", ""))
        if k in sym or (kw and kw in nm):
            out.append({"symbol": sym, "name": nm or sym})
    return out[: int(limit)]


def _normalize_refresh_tail(raw, sessions, prev_close=None, bootstrap=False):
    """离线模式下无需归一化，原样返回（保留签名供上层调用）。"""
    return raw


def _fetch_kline_online(symbol, lookback, info=None, expected_date=None, **kwargs):
    """软件版不联网，直接返回空，由调用方走本地兜底。"""
    return None, None


def now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
