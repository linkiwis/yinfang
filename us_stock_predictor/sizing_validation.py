"""B 的本地对照。所有可交易基准沿用日度仓控的结算和费用规则。"""
from __future__ import annotations

from .env import app_root

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import sizing_ledger as ledger
from .trading_cost import one_way_bps

ROOT = app_root()
# 发行人派息数据本地存档的核对日期，续更时与存档一起更新。
SPY_DISTRIBUTIONS_THROUGH = "2026-11-06"
COMPARATORS = ("kelly_conf5", "kelly_equal", "best", "bh", "bh_risk", "cash", "spy")


def equal_within_signals(weights, sectors):
    """保留每天的开仓名单、方向及每个板块的多空额度，只去掉同板块内凯利大小。"""
    equal = np.zeros_like(weights)
    for sector in dict.fromkeys(sectors):
        columns = np.array([s == sector for s in sectors])
        group = weights[:, columns]
        for sign in (1, -1):
            active = sign * group > 0
            count = active.sum(axis=1)
            gross = np.where(active, group, 0).sum(axis=1)
            per_asset = np.divide(gross, count, out=np.zeros(len(weights)), where=count > 0)
            equal[:, columns] += active * per_asset[:, None]
    return equal


def spy_distribution_series(path):
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    return pd.Series({pd.Timestamp(r["exDate"]): sum(float(r[key]) for key in
                     ("dividend", "shortTeamCapital", "longTeamCapital")
                     if r.get(key) not in (None, "", "-")) for r in rows}, dtype=float).sort_index()


def spy_returns(dates, close, distributions=None):
    """按除息日将每股分派加回，缺价格或除息日缺口时拒绝拼接。"""
    price = close.reindex(dates).to_numpy(float)
    if not np.isfinite(price).all() or (price <= 0).any():
        return None
    payout = np.zeros(len(dates))
    if distributions is not None:
        events = distributions.loc[dates[0]:dates[-1]]
        if not events.index.isin(dates).all():
            raise ValueError("SPY 除息日与回验日历不一致")
        payout = events.reindex(dates, fill_value=0).to_numpy(float)
    return (price[1:] + payout[1:]) / price[:-1] - 1


def local_spy(dates, *, total=True):
    """本地资料超出派息核对期时，仅显示价格对照并更换标签。"""
    prices = ROOT / "data/store/SPY_daily.csv"
    dist = ROOT / "research/benchmark_data/spy_distributions_ssga.json"
    if not prices.is_file():
        return None
    frame = pd.read_csv(prices, usecols=["date", "close"], parse_dates=["date"])
    close = frame.drop_duplicates("date", keep="last").set_index("date")["close"]
    covered = total and dist.is_file() and dates[-1] <= pd.Timestamp(SPY_DISTRIBUTIONS_THROUGH)
    distributions = spy_distribution_series(dist) if covered else None
    returns = spy_returns(dates, close, distributions)
    if returns is None:
        return None
    return returns, ("SPY 总回报（扣费）" if covered else "SPY 价格（扣费，派息覆盖未核对）")


def settle_spy(dates, returns, cfg, *, delay=1, cost_scale=1.):
    rows = np.arange(len(dates))[:, None]
    return ledger.settle(dates, rows, returns[:, None], np.ones_like(rows, dtype=float),
                         np.array([one_way_bps(cfg, "SPY") * 1e-4 * cost_scale]), delay=delay)


def common_window(wf, start=None):
    """用同一日期与同一费用口径重算各对照的比较区间。"""
    dates = pd.DatetimeIndex(wf["dates"])
    if start is None:
        start = ledger.RISK_LOOKBACK + 1
    if len(dates) < start + 2:
        return None
    result = {sid: ledger.metrics(dates[start:], wf["curves"][sid][start:],
                                  wf["ledgers"][sid].iloc[start:], wf["rf_annual"])
              for sid in COMPARATORS if sid in wf["ledgers"]}
    result["start"] = dates[start].strftime("%Y-%m-%d")
    result["end"] = dates[-1].strftime("%Y-%m-%d")
    return result
