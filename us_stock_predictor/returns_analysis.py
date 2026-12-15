"""收益与风险分析：区间收益、年化、波动、夏普、回撤、Beta/Alpha、情景测算。"""
from __future__ import annotations

from math import erf, sqrt

import numpy as np
import pandas as pd


def _period_return(close: pd.Series, n: int) -> float | None:
    if len(close) <= n:
        return None
    return float(close.iloc[-1] / close.iloc[-n - 1] - 1)


def max_drawdown(df: pd.DataFrame) -> tuple[float, str, str]:
    close = df["close"]
    cum_max = close.cummax()
    dd = close / cum_max - 1
    end_idx = int(dd.values.argmin())
    start_idx = int(close.iloc[:end_idx + 1].values.argmax())
    return (float(dd.iloc[end_idx]),
            df["date"].iloc[start_idx].strftime("%Y-%m-%d"),
            df["date"].iloc[end_idx].strftime("%Y-%m-%d"))


def analyze_returns(df: pd.DataFrame, benchmark: pd.DataFrame | None,
                    rf_annual: float = 0.043, tdy: int = 252) -> dict:
    close = df["close"]
    daily = close.pct_change().dropna()
    n = len(close)

    ytd_ret = None
    year = close.index.max() if False else df["date"].dt.year
    cur_year = int(year.iloc[-1])
    ytd_mask = df["date"].dt.year == cur_year
    if ytd_mask.sum() >= 2:
        base = close[ytd_mask].iloc[0]
        ytd_ret = float(close.iloc[-1] / base - 1)

    ann_ret = float(close.iloc[-1] / close.iloc[0]) ** (tdy / max(n - 1, 1)) - 1 if n > 1 else None
    ann_vol = float(daily.std() * np.sqrt(tdy)) if len(daily) > 2 else None
    rf_d = rf_annual / tdy
    sharpe = float((daily - rf_d).mean() / daily.std() * np.sqrt(tdy)) if daily.std() > 0 else None
    mdd, mdd_start, mdd_end = max_drawdown(df)
    calmar = ann_ret / abs(mdd) if (ann_ret is not None and mdd < 0) else None

    up = daily[daily > 0]
    dn = daily[daily < 0]
    win_rate = float(len(up) / len(daily)) if len(daily) else None
    up_down_ratio = float(up.mean() / abs(dn.mean())) if len(up) and len(dn) and dn.mean() else None

    out = {
        "bars": int(n),
        "ret_5d": _period_return(close, 5),
        "ret_20d": _period_return(close, 20),
        "ret_60d": _period_return(close, 60),
        "ret_120d": _period_return(close, 120),
        "ret_252d": _period_return(close, 252),
        "ret_ytd": ytd_ret,
        "annual_return": ann_ret,
        "annual_volatility": ann_vol,
        "sharpe": sharpe,
        "max_drawdown": mdd,
        "mdd_span": f"{mdd_start} ~ {mdd_end}",
        "calmar": calmar,
        "up_day_ratio": win_rate,
        "up_down_ratio": up_down_ratio,
    }

    if benchmark is not None and len(benchmark) > 30:
        m = benchmark[["date", "close"]].rename(columns={"close": "bm"})
        j = pd.merge(df[["date", "close"]], m, on="date", how="inner")
        if len(j) > 30:
            ri = j["close"].pct_change().dropna()
            rm = j["bm"].pct_change().dropna()
            aligned = pd.concat([ri, rm], axis=1, join="inner").dropna()
            aligned.columns = ["i", "m"]
            if len(aligned) > 20 and aligned["m"].var() > 0:
                cov = np.cov(aligned["i"], aligned["m"])
                beta = float(cov[0, 1] / cov[1, 1])
                alpha_d = ((aligned["i"] - rf_d).mean()
                           - beta * (aligned["m"] - rf_d).mean())
                out.update({
                    "beta": beta,
                    "alpha_annual": float(alpha_d * tdy),
                    "corr_spy": float(aligned["i"].corr(aligned["m"])),
                    "benchmark_bars": int(len(aligned)),
                })
    return out


def scenario_odds(df: pd.DataFrame, horizon_days: int = 20,
                  cfg: dict | None = None, symbol: str = "") -> dict:
    """基于历史日收益正态近似，估算持有 N 日上涨概率与区间（统计估计，非保证）。

    E1：主数值已扣一次往返交易成本（净口径），*_gross 为未扣费毛口径。
    """
    from . import trading_cost as _tcx
    daily = df["close"].pct_change().dropna()
    if len(daily) < 30:
        return {}
    mu_d, sd_d = daily.mean(), daily.std()
    mu = mu_d * horizon_days
    sd = sd_d * np.sqrt(horizon_days)
    _rf = float(_tcx.round_trip_bps(cfg or {}, symbol)) * _tcx.BP

    def _net(x):
        return float((1.0 + x) * (1.0 - _rf) - 1.0)

    lo_g, hi_g = mu - 1.96 * sd, mu + 1.96 * sd
    return {
        "horizon_days": horizon_days,
        "expected_return": _net(mu),
        "expected_return_gross": float(mu),
        "p_up": float(0.5 * (1 + erf((mu - _rf) / sd / sqrt(2)))),
        "p_up_gross": float(0.5 * (1 + erf(mu / sd / sqrt(2)))),
        "p5_interval": [_net(lo_g), _net(hi_g)],
        "p5_interval_gross": [float(lo_g), float(hi_g)],
        "round_trip_bps": round(_rf / _tcx.BP, 2),
        "note": "已扣一次往返交易成本（净口径）；历史日收益正态近似，仅统计参考，不代表未来实际走势",
    }
