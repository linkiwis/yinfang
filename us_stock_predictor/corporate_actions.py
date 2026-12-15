# -*- coding: utf-8 -*-
"""公司行动（拆分/合股）登记与前复权视图（E1 最小版）。

通用公司行动框架（多源确认、防误杀、并购/私有化处理）在已批准的 Q3 写入护栏独立成版、
排 N1 之后落地；本模块当前仅登记已由发行人公告 + SEC 497 确认的 forward split。

口径
----
- forward split N:1（1 旧股 -> N 新股）：ex_date **之前** OHLC ×(1/N)、volume ×N；
  ex_date 当日及之后不变。因此前复权序列的最新价 = 真实最新价，只把拆分前历史压到可比口径。
- store 保留未复权原始数据；所有收益/指标/回测计算在本视图上进行。
"""
from __future__ import annotations

import pandas as pd

# 登记：symbol -> [{"ex_date", "ratio", "kind"}]（ratio=N 表示 N:1 正向拆分）
FORWARD_SPLITS: dict[str, list[dict]] = {
    "MUU": [{"ex_date": "2026-07-15", "ratio": 20, "kind": "forward_split"}],
}


def events(symbol) -> list[dict]:
    return FORWARD_SPLITS.get(str(symbol).upper(), [])


def fingerprint(symbol) -> list[dict]:
    """缓存指纹：登记改变则回测/指标缓存自动失效。"""
    return [{"ex_date": e["ex_date"], "ratio": e["ratio"], "kind": e["kind"]}
            for e in events(symbol)]


def apply_adjustments(df: pd.DataFrame, symbol, as_of=None) -> pd.DataFrame:
    """对未复权日 K 返回前复权副本；无登记或空帧时原样返回。

    as_of 非空时只应用截至该日的拆分事件，避免用截止日之后的公司行动反向
    调整截止日之前的价格/成交量（历史窗口测试的前视污染）。
    """
    evs = events(symbol)
    if as_of is not None:
        cut = pd.Timestamp(as_of).normalize()
        evs = [e for e in evs if pd.Timestamp(e["ex_date"]) <= cut]
    if not evs or df is None or len(df) == 0:
        return df
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    price_factor = pd.Series(1.0, index=out.index)
    vol_factor = pd.Series(1.0, index=out.index)
    for e in evs:
        ex = pd.Timestamp(e["ex_date"])
        r = float(e["ratio"])
        before = out["date"] < ex
        price_factor = price_factor.mask(before, price_factor / r)
        vol_factor = vol_factor.mask(before, vol_factor * r)
    for c in ("open", "close", "high", "low"):
        if c in out.columns:
            out[c] = out[c].astype(float) * price_factor
    if "volume" in out.columns:
        out["volume"] = out["volume"].astype(float) * vol_factor
    # 重算派生列（连续复权口径），消除拆分日的面值跳空
    if {"open", "close", "high", "low"} <= set(out.columns):
        prev_close = out["close"].shift()
        out["change"] = out["close"].diff()
        out["pct_chg"] = out["close"].pct_change() * 100
        out["amplitude"] = (out["high"] - out["low"]) / prev_close * 100
    return out
