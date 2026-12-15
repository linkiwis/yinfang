"""仓控已结算账本。信号在收盘后可知，统一按下一交易日收盘模拟成交。"""
from __future__ import annotations

import numpy as np
import pandas as pd


LEDGER_VERSION = "next-close-v2"
PPY = 252
RISK_LOOKBACK = 63
WINDOWS = {"q1": 63, "h1": 126, "y1": 252}


def align_frames(frames, watch):
    """用日期键对齐同一交易日历。覆盖起点之前留现金，内部缺口或行情陈旧须核对。"""
    calendars = {}
    for symbol in watch:
        frame = frames.get(symbol)
        if frame is None or frame.empty:
            continue
        dates = pd.DatetimeIndex(pd.to_datetime(frame["date"], errors="raise"))
        if (dates.tz is not None or dates.hasnans or not dates.is_unique
                or not dates.is_monotonic_increasing or not dates.equals(dates.normalize())):
            raise ValueError(f"{symbol} 日度帧日期必须为无重复的升序交易日")
        calendars[symbol] = dates
    if not calendars:
        raise ValueError("仓控回验没有可用日度帧")
    grid = pd.DatetimeIndex(sorted(set().union(*calendars.values())))
    rows = np.full((len(grid), len(watch)), -1, dtype=int)
    returns = np.zeros((len(grid) - 1, len(watch)))
    for j, symbol in enumerate(watch):
        if symbol not in calendars:
            continue
        dates = calendars[symbol]
        start = grid.get_loc(dates[0])
        missing = grid[start:].difference(dates)
        if len(missing):
            raise ValueError(f"{symbol} 从 {missing[0]:%Y-%m-%d} 起有交易日缺口或行情陈旧，请核对日历和来源")
        rows[:, j] = dates.get_indexer(grid)
        observed = frames[symbol]["step_ret"].to_numpy(float)[:-1]
        if not np.isfinite(observed).all() or (observed < -1).any():
            raise ValueError(f"{symbol} 有无效的已结算日收益")
        returns[start:, j] = observed
    return grid, rows, returns


def settle(dates, rows, asset_returns, targets, rates, *, delay=1, hold_missing=False):
    """用收盘成交价和单程费率逐日结算，返回初始净值、逐区间账目和各股净贡献。"""
    if delay < 1:
        raise ValueError("收盘信号至少在下一交易日执行")
    if not np.isfinite(rates).all() or (rates < 0).any():
        raise ValueError("交易费率须为非负有限数")
    n, assets = asset_returns.shape
    nav = np.ones(n + 1)
    parts = np.zeros_like(asset_returns)
    executed = np.zeros_like(asset_returns)
    cash = np.ones(n)
    gross = np.zeros(n)
    fees = np.zeros(n)
    turnover = np.zeros(n)
    pretrade = np.zeros(assets)
    traded_signal = np.zeros(n, dtype=bool)
    for i, ret in enumerate(asset_returns):
        weights = targets[i - delay] if i >= delay else np.zeros(assets)
        if hold_missing and np.isnan(weights).all():
            # 影子记录漏跑时持有漂移后的原仓。禁止用历史帧补填信号。
            weights = pretrade
        elif i >= delay:
            traded_signal[i] = True
        # 以费后净值为权重基数。费用是实际换仓额乘费率，以期初净值归一化。
        if np.abs(weights) @ rates >= 1:
            raise ValueError("目标仓位和费率无法结算")
        fraction = 0.0
        for _ in range(100):
            invested = (1 - fraction) * weights
            fee_by_asset = np.abs(invested - pretrade) * rates
            new_fraction = float(fee_by_asset.sum())
            if abs(new_fraction - fraction) <= 1e-13:
                break
            fraction = new_fraction
        else:
            raise ValueError("成交费用求解未收敛")
        pnl = invested * ret
        parts[i] = pnl - fee_by_asset
        end_ratio = 1 + float(parts[i].sum())
        if not np.isfinite(end_ratio) or end_ratio <= 0 or new_fraction >= 1:
            raise ValueError(f"{dates[i]:%Y-%m-%d} 结算净值失效")
        nav[i + 1] = nav[i] * end_ratio
        executed[i] = weights
        cash[i] = 1 - float(weights.sum())
        gross[i] = pnl.sum()
        fees[i] = new_fraction
        turnover[i] = np.abs(invested - pretrade).sum()
        pretrade = invested * (1 + ret) / end_ratio

    signal_dates = pd.Series(dates[:-1]).shift(delay).where(traded_signal)
    ledger = pd.DataFrame({"signal_date": signal_dates, "start_date": dates[:-1],
                           "end_date": dates[1:], "nav_open": nav[:-1], "nav_close": nav[1:],
                           "net_return": parts.sum(axis=1), "holding_return": gross,
                           "cost_return": fees, "cost_amount": fees * nav[:-1],
                           "cash_return": 0.0, "financing_return": 0.0,
                           "turnover": turnover, "cash_weight": cash,
                           "long_weight": np.maximum(executed, 0).sum(axis=1),
                           "short_weight": -np.minimum(executed, 0).sum(axis=1),
                           "available_assets": (rows[:-1] >= 0).sum(axis=1)})
    return nav, ledger, executed, parts


def metrics(dates, nav, ledger, rf_annual):
    """由同一结算序列统计。短窗口缺完整样本时保留缺值。"""
    if not np.isfinite(rf_annual) or rf_annual <= -1:
        raise ValueError("年化现金基准利率必须为大于 -100% 的有限数")
    r = ledger["net_return"].to_numpy()
    n = len(r)
    elapsed = (dates[-1] - dates[0]).days
    ratio = nav[-1] / nav[0]
    with np.errstate(over="ignore", invalid="ignore"):
        cagr = float(ratio ** (365.2425 / elapsed) - 1) if elapsed else np.nan
        session_ann = float(ratio ** (PPY / n) - 1) if n else np.nan
    dd = float((nav / np.maximum.accumulate(nav) - 1).min())
    sd = float(r.std(ddof=1)) if n >= 2 else np.nan
    scale = np.sqrt(PPY)
    rf_daily = np.expm1(np.log1p(rf_annual) / PPY)
    return {"total": float(ratio - 1), "ann": cagr, "ann_252": session_ann,
            "dd": dd, "vol": sd * scale, "days": n,
            "sharpe": (float(r.mean()) - rf_daily) / sd * scale if sd > 1e-12 else np.nan,
            "sharpe0": float(r.mean()) / sd * scale if sd > 1e-12 else np.nan,
            "calmar": cagr / abs(dd) if dd < 0 else np.nan,
            "turnover": float(ledger["turnover"].sum()),
            **{k: float(nav[-1] / nav[-w - 1] - 1) if n >= w else np.nan
               for k, w in WINDOWS.items()}}


def risk_matched_scale(model_returns, benchmark_returns):
    """日期 t 收盘只用已结算的前 63 个区间。比例不超过 1，余额留现金。"""
    model = pd.Series(np.r_[model_returns, np.nan]).rolling(RISK_LOOKBACK).std().shift(1)
    equal = pd.Series(np.r_[benchmark_returns, np.nan]).rolling(RISK_LOOKBACK).std().shift(1)
    return (model / equal.where(equal > 1e-12)).fillna(0).clip(0, 1).to_numpy()
