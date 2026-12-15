"""模型8：收益估计定分组预算，组内按共同风险分配。只读日度帧。

与B42 return_budget_risk_all逐日对账；不读研究结果、不联网、不写业务数据。
内部收益估计只用于预算，不替代全软件best选模，也不以best方向作为入场门。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .sizing_execution import _groups, _limit_plan

HISTORY = 504
MIN_TRAIN = 80
RETRAIN = 21
HORIZON = 20
RISK_WINDOW = 63
RISK_MIN = 40


def _fit(x, y):
    mean, sd = x.mean(axis=0), x.std(axis=0) + 1e-8
    z = np.c_[np.ones(len(x)), (x - mean) / sd]
    penalty = np.eye(z.shape[1]) * (len(x) * .1)
    penalty[0, 0] = 1e-8
    coef = np.linalg.solve(z.T @ z + penalty, z.T @ y)
    error = float(np.std(y - z @ coef, ddof=1))
    return mean, sd, coef, error, len(y)


def _bound(weights, groups):
    clipped = np.clip(np.nan_to_num(weights, nan=0), 0, .3)
    return np.array([_limit_plan(row, groups) for row in clipped])


def targets(frames, watch, dates, rows, returns, rates, sectors):
    """信号t只用截至t收盘的数据；t+1买入到t+21的标签，须等t+21才训练。"""
    n, m = rows.shape
    groups = _groups(sectors)
    features = np.full((n, m, 5), np.nan)
    future = np.full((n, m), np.nan)
    for j in range(m):
        # step_ret[t]是t到t+1的收益，shift(1)保证不偷看信号后的区间。
        rr = pd.Series(np.r_[returns[:, j], np.nan]).where(rows[:, j] >= 0).shift(1)
        for k, window in enumerate((5, 20, 60)):
            features[:, j, k] = np.expm1(np.log1p(rr).rolling(window, min_periods=window).sum())
        for k, window in enumerate((20, 60), 3):
            features[:, j, k] = rr.rolling(window, min_periods=window).std()
        nav = np.r_[1, np.cumprod(1 + returns[:, j])]
        for i in range(n - HORIZON - 1):
            if rows[i, j] >= 0:
                future[i, j] = nav[i + HORIZON + 1] / nav[i + 1] - 1

    mu = np.full((n, m), np.nan)
    error = np.full((n, m), np.nan)
    counts = np.zeros((n, m), int)
    fitted = {}
    last_train = np.full(m, -1, int)
    for i in range(n):
        if i % RETRAIN == 0:
            fitted = {}
            end = i - HORIZON - 1
            history = np.arange(max(0, end - HISTORY + 1), end + 1)
            for j in range(m):
                valid = np.isfinite(features[history, j]).all(axis=1) & np.isfinite(future[history, j])
                if valid.sum() >= MIN_TRAIN:
                    fitted[j] = _fit(features[history, j][valid], future[history, j][valid] - 2 * rates[j])
                    last_train[j] = i
        for j, fit in fitted.items():
            if np.isfinite(features[i, j]).all():
                mean, sd, coef, residual, count = fit
                z = np.r_[1, (features[i, j] - mean) / sd]
                mu[i, j] = z @ coef
                error[i, j], counts[i, j] = residual, count

    # 用真实收益尺度的二阶增长近似构造预算；这是预算器，不是已保证正确的最优凯利。
    raw = np.divide(.5 * np.maximum(mu, 0), error ** 2 + mu ** 2,
                    out=np.zeros_like(mu), where=np.isfinite(error) & (error > 1e-8))
    amount = _bound(raw, groups)
    available = rows >= 0
    equal = np.zeros_like(amount)
    budgets = np.zeros_like(amount)
    for cols in groups:
        count = available[:, cols].sum(axis=1)
        budget = amount[:, cols].sum(axis=1)
        equal[:, cols] = available[:, cols] * np.divide(
            budget, count, out=np.zeros(n), where=count > 0)[:, None]
        budgets[:, cols] = budget[:, None]

    risk = equal.copy()
    latest_cov = None
    for i in range(n):
        past = returns[max(0, i - RISK_WINDOW):i]
        if len(past) < RISK_MIN:
            continue
        cov = np.atleast_2d(np.cov(past, rowvar=False))
        # 向独立波动估计收缩50%，减轻小样本相关性不稳定。
        cov = .5 * cov + .5 * np.diag(np.diag(cov)) + np.eye(m) * 1e-8
        if i == n - 1:
            latest_cov = cov
        for cols in groups:
            active = cols[equal[i, cols] > 0]
            if len(active) < 2:
                continue
            budget = equal[i, active].sum()
            weight = np.maximum(np.linalg.solve(cov[np.ix_(active, active)], np.ones(len(active))), 0)
            if weight.sum():
                risk[i, active] = budget * weight / weight.sum()
    plans = _bound(risk, groups)

    snap, history = {}, {}
    for j, symbol in enumerate(watch):
        f = frames[symbol]
        history[symbol] = [str(f['best'].iloc[t]) for t in rows[:, j]
                           if t >= 0 and pd.notna(f['best'].iloc[t]) and str(f['best'].iloc[t])]
        t = rows[-1, j]
        if t < 0:
            continue
        weight = float(plans[-1, j])
        status = ('组内风险分配' if counts[-1, j] >= MIN_TRAIN else '组内分配（本票估计不足）') if weight > 0 else (
            '分组预算为零' if budgets[-1, j] <= 1e-12 else '风险分配后为零')
        snap[symbol] = {'sym': symbol, 'sector': sectors[j], 'f': weight, 'raw': float(risk[-1, j]),
            'model': str(f['best'].iloc[t]), 'dir': int(f['best_dir'].iloc[t]),
            'prob': float(f['best_prob'].iloc[t]) if pd.notna(f['best_prob'].iloc[t]) else None,
            'status': status, 'group_budget': float(budgets[-1, j]), 'budget_weight': float(amount[-1, j]),
            'expected_net20': float(mu[-1, j]) if np.isfinite(mu[-1, j]) else None,
            'residual20': float(error[-1, j]) if np.isfinite(error[-1, j]) else None,
            'train_n': int(counts[-1, j]), 'risk_n': min(n - 1, RISK_WINDOW),
            'vol_annual': float(np.sqrt(latest_cov[j, j] * 252)) if latest_cov is not None else None,
            'trained_at': dates[last_train[j]].strftime('%Y-%m-%d') if last_train[j] >= 0 else None}
    return plans, history, snap
