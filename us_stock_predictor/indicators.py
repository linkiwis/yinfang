"""技术指标计算（pandas/numpy 实现，无第三方 TA 库依赖）。"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _rma(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(alpha=1 / period, adjust=False).mean()


def add_indicators(df: pd.DataFrame, mcfg: dict) -> pd.DataFrame:
    """在 K 线 DataFrame 上追加技术指标列。"""
    out = df.copy()
    c = out["close"]

    for n in (5, 10, 20, 60):
        out[f"ma{n}"] = c.rolling(n).mean()
    fast, slow, sig = mcfg["macd_fast"], mcfg["macd_slow"], mcfg["macd_signal"]
    ema_f, ema_s = c.ewm(span=fast, adjust=False).mean(), c.ewm(span=slow, adjust=False).mean()
    out["dif"] = ema_f - ema_s
    out["dea"] = out["dif"].ewm(span=sig, adjust=False).mean()
    out["macd_hist"] = (out["dif"] - out["dea"]) * 2

    period = mcfg["rsi_period"]
    delta = c.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain, avg_loss = _rma(gain, period), _rma(loss, period)
    rs = avg_gain / avg_loss.replace(0, np.nan)
    out["rsi"] = (100 - 100 / (1 + rs)).fillna(50)

    low9, high9 = out["low"].rolling(9).min(), out["high"].rolling(9).max()
    rsv = (c - low9) / (high9 - low9).replace(0, np.nan) * 100
    out["k"] = rsv.ewm(alpha=1 / 3, adjust=False).mean().fillna(50)
    out["d"] = out["k"].ewm(alpha=1 / 3, adjust=False).mean().fillna(50)
    out["j"] = 3 * out["k"] - 2 * out["d"]

    bp = mcfg["boll_period"]
    out["boll_mid"] = c.rolling(bp).mean()
    std = c.rolling(bp).std()
    out["boll_up"] = out["boll_mid"] + 2 * std
    out["boll_dn"] = out["boll_mid"] - 2 * std
    out["boll_pos"] = ((c - out["boll_dn"]) /
                       (out["boll_up"] - out["boll_dn"]).replace(0, np.nan)).clip(0, 1)

    ap = mcfg["atr_period"]
    tr = pd.concat([
        out["high"] - out["low"],
        (out["high"] - c.shift()).abs(),
        (out["low"] - c.shift()).abs(),
    ], axis=1).max(axis=1)
    out["atr"] = _rma(tr, ap)

    out["vol_ma20"] = out["volume"].rolling(20).mean()
    out["vol_ratio"] = out["volume"] / out["vol_ma20"].replace(0, np.nan)

    win = min(252, len(out))
    out["hi_252"] = out["high"].rolling(win).max()
    out["lo_252"] = out["low"].rolling(win).min()
    return out


def latest_snapshot(df: pd.DataFrame) -> dict:
    """取最新一日的指标快照，并附带前值用于判断金叉/拐头。"""
    last, prev = df.iloc[-1], df.iloc[-2]
    cols = ["close", "ma5", "ma10", "ma20", "ma60", "dif", "dea", "macd_hist",
            "rsi", "k", "d", "j", "boll_up", "boll_mid", "boll_dn", "boll_pos",
            "atr", "vol_ratio", "hi_252", "lo_252", "volume"]
    snap = {k: (None if pd.isna(last.get(k)) else float(last.get(k))) for k in cols}
    snap["date"] = last["date"].strftime("%Y-%m-%d")
    snap["prev_macd_hist"] = float(prev["macd_hist"]) if not pd.isna(prev["macd_hist"]) else 0.0
    snap["prev_k"] = float(prev["k"]) if not pd.isna(prev["k"]) else 50.0
    snap["prev_d"] = float(prev["d"]) if not pd.isna(prev["d"]) else 50.0
    snap["prev_rsi"] = float(prev["rsi"]) if not pd.isna(prev["rsi"]) else 50.0
    return snap
