"""模型 6、7 的低换手规则。仅转换日度目标，费用和净值仍由正式账本结算。"""
from __future__ import annotations

import numpy as np

from .sizing_methods import KELLY5_STOCK_CAP, KELLY_SHORT_CAP

_EPS = 1e-12
_SHORT_DAYS = 3


def _groups(sectors):
    values = np.asarray(sectors)
    return [np.flatnonzero(values == key) for key in dict.fromkeys(sectors)]


def _limit_plan(weights, groups):
    """沿用模型 5 的板块和组合目标限制。"""
    weights = weights.copy()
    for indices in groups:
        part = weights[indices]
        long = part > 0
        total = part[long].sum()
        if total > .4:
            weights[indices[long]] *= .4 / total
    for mask, cap in ((weights > 0, .7), (weights < 0, .3)):
        gross = np.abs(weights[mask]).sum()
        if gross > cap:
            weights[mask] *= cap / gross
    return weights


def _confirmed_target(source, day, prior):
    target = source[day].copy()
    recent = source[max(0, day - _SHORT_DAYS + 1):day + 1]
    confirmed = (len(recent) == _SHORT_DAYS) & (recent < -_EPS).all(axis=0)
    target[(prior >= -_EPS) & (target < -_EPS) & ~confirmed] = 0
    return target


def drift_weights(weights, returns):
    """由上一收盘费后持仓推到下一收盘成交前的持仓。"""
    return weights * (1 + returns) / (1 + weights @ returns)


def model6_targets(source, returns, sectors, delay):
    """比较信号日已知实际仓位与模型 5 目标。全行 NaN 表示无新调仓单。"""
    plans = np.full_like(source, np.nan)
    holdings = np.zeros(source.shape[1])
    groups = _groups(sectors)
    for day in range(len(source)):
        if day:
            holdings = drift_weights(holdings, returns[day - 1])
        if day >= delay and not np.isnan(plans[day - delay]).all():
            holdings = plans[day - delay].copy()
        target = _confirmed_target(source, day, holdings)
        clipped = np.clip(holdings, -KELLY_SHORT_CAP, KELLY5_STOCK_CAP)
        bounded = _limit_plan(clipped, groups)
        act = ((np.abs(target - holdings) >= .035)
               | (np.sign(target) != np.sign(holdings))
               | (np.abs(holdings - bounded) > _EPS))
        if act.any():
            plans[day] = _limit_plan(np.where(act, target, bounded), groups)
    return plans


def model7_targets(source, directions, sectors):
    """同向目标归零缓冲 1 日，过滤同向小幅变化。"""
    plans = np.full_like(source, np.nan)
    previous = np.zeros(source.shape[1])
    zero_days = np.zeros(source.shape[1], dtype=int)
    groups = _groups(sectors)
    for day in range(len(source)):
        target = _confirmed_target(source, day, previous)
        change = np.abs(target - previous)
        occupied = np.abs(previous) > _EPS
        exit_or_reverse = occupied & (np.sign(previous) != np.sign(target))
        zero_days = np.where(np.abs(target) <= _EPS, zero_days + 1, 0)
        keep = (zero_days == 1) & (directions[day] == np.sign(previous))
        keep |= ~exit_or_reverse & occupied & (change < .01)
        plan = _limit_plan(np.where(keep, previous, target), groups)
        if np.max(np.abs(plan - previous)) > _EPS:
            plans[day], previous = plan, plan
    return plans
