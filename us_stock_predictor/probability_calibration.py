"""D1: calibration of past out-of-sample best outputs, never base-model refitting.

Only frozen frames are accepted. Fits use strictly matured labels; every fitted
mapping is frozen for 60 observation dates. No I/O, networking, registry changes,
or production signal writes. Raw directions are retained or neutralized, not reversed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HORIZON = 20
HISTORY = 504
BLOCK = 60
MIN_DATES = 120
GROUP_DATES = 60
GROUP_ROWS = 120
SHRINK_DATES = 120
LOCAL_PRIOR_DATES = 400  # 20 overlapping dates × 20 prior blocks; a fixed heuristic.


def pava_fit(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.ndim != 1 or x.shape != y.shape or not len(x):
        raise ValueError('校准输入须为非空等长一维数组')
    if not (np.isfinite(x).all() and np.isfinite(y).all()) or ((x < 0) | (x > 1)).any() or ((y < 0) | (y > 1)).any():
        raise ValueError('校准输入必须为0到1的有限数')
    unique, inv = np.unique(x, return_inverse=True)
    counts = np.bincount(inv).astype(float)
    sums = np.bincount(inv, weights=y)
    blocks = []
    for i in range(len(unique)):
        blocks.append([i, i, sums[i], counts[i]])
        while len(blocks) > 1 and blocks[-2][2] / blocks[-2][3] > blocks[-1][2] / blocks[-1][3]:
            b, a = blocks.pop(), blocks.pop()
            blocks.append([a[0], b[1], a[2] + b[2], a[3] + b[3]])
    values = np.empty(len(unique))
    for lo, hi, total, count in blocks:
        values[lo:hi + 1] = total / count
    return unique, values


def asset_group(symbol):
    # Freezes broadly comparable product types; does not mix leverage into cash equity.
    if symbol in {'MUU', 'SOXL', 'TQQQ', 'UPRO', 'SPXL'}:
        return 'leveraged'
    if symbol in {'BTC', 'ETH'}:
        return 'crypto'
    if symbol in {'BNO', 'GLD', 'SLV', 'USO'}:
        return 'commodity_fund'
    if symbol in {'QQQ', 'SPY', 'EWY', 'EWJ', 'IWM', 'DIA'}:
        return 'equity_fund'
    return 'stock'


def observations(frames):
    """Preserve all available best outputs, including the unmatured latest rows."""
    dates = pd.DatetimeIndex(sorted(set().union(*(pd.to_datetime(f.date) for f in frames.values()))))
    lookup = {d: i for i, d in enumerate(dates)}
    items = []
    for symbol, frame in frames.items():
        dd = pd.DatetimeIndex(pd.to_datetime(frame.date))
        if not dd.is_monotonic_increasing or not dd.is_unique:
            raise ValueError('日度帧日期须严格升序且唯一')
        for i, row in enumerate(frame.itertuples(index=False)):
            p = float(row.best_prob)
            if not isinstance(row.best, str) or not row.best or not np.isfinite(p):
                continue
            if not 0 <= p <= 1 or int(row.best_dir) not in (-1, 0, 1):
                raise ValueError('原始best概率或方向无效')
            fwd = float(row.fwd20)
            hist = frame.fwd20.iloc[max(0, i - HORIZON - HISTORY):max(0, i - HORIZON)].to_numpy(float)
            hist = hist[np.isfinite(hist)]
            frequency = ((hist > 0).sum() + 1) / (len(hist) + 2) if len(hist) >= MIN_DATES else np.nan
            items.append({'symbol': symbol, 'frame_row': i, 'date': dd[i], 'index': lookup[dd[i]],
                          'maturity': lookup[dd[i + HORIZON]] if i + HORIZON < len(dd) else len(dates) + HORIZON,
                          'asset_group': asset_group(symbol), 'model': row.best,
                          'raw': p, 'raw_dir': int(row.best_dir), 'fwd20': fwd,
                          'y': float(fwd > 0) if np.isfinite(fwd) else np.nan,
                          'frequency': frequency})
    if not items:
        raise ValueError('没有有效best预测可供校准')
    return dates, pd.DataFrame(items).sort_values(['index', 'symbol']).reset_index(drop=True)


def calibrated_direction(direction, probability):
    """A probability opposing the original direction is a refusal, never a stronger bet."""
    if not np.isfinite(probability) or direction == 0:
        return 0
    return int(direction) if direction * (probability - .5) > 0 else 0


def local_support(mapping, sub):
    """Dates supporting each PAVA constant block, rather than the whole group's size."""
    knot, level = mapping
    fitted = np.interp(sub.raw, knot, level)
    counts = {v: sub.loc[fitted == v, 'index'].nunique() for v in np.unique(level)}
    return np.array([counts[v] for v in level], float)


def evidence_shrink(probability, mapping, support, prior):
    """Use the smaller adjacent block support when interpolating; no probability cap."""
    knot, level = mapping
    pp = np.asarray(probability, float)
    right = np.clip(np.searchsorted(knot, pp, side='left'), 0, len(knot) - 1)
    left = np.clip(right - 1, 0, len(knot) - 1)
    exact = knot[right] == pp
    count = np.where(exact, support[right], np.minimum(support[left], support[right]))
    weight = count / (count + LOCAL_PRIOR_DATES)
    return prior + weight * (np.interp(pp, knot, level) - prior)


def walk_forward(frames):
    dates, result = observations(frames)
    result['global_pava'] = np.nan
    result['grouped'] = np.nan
    result['guarded'] = np.nan
    result['prior'] = np.nan
    result['calibration_level'] = 'insufficient_history'
    result['training_dates'] = 0
    trace, fits, next_fit, fold = [], None, 0, -1
    result['fold'] = -1
    for day in sorted(result['index'].unique()):
        if day >= next_fit:
            train = result[(result.maturity < day) & (result['index'] >= day - HISTORY) & result.y.notna()]
            n_dates = train['index'].nunique()
            if n_dates < MIN_DATES:
                continue
            mapping = pava_fit(train.raw, train.y)
            fits = {'global': (mapping, n_dates, local_support(mapping, train)), 'types': {}, 'models': {}}
            global_prior = (train.y.sum() + 1) / (len(train) + 2)
            fits['prior'] = {'global': float(global_prior)}
            for group, sub in train.groupby('asset_group'):
                fits['prior'][group] = float((sub.y.sum() + 1) / (len(sub) + 2))
                nd = sub['index'].nunique()
                if nd >= GROUP_DATES and len(sub) >= GROUP_ROWS:
                    mapping = pava_fit(sub.raw, sub.y)
                    fits['types'][group] = (mapping, nd, local_support(mapping, sub))
            for group, sub in train.groupby(['asset_group', 'model']):
                nd = sub['index'].nunique()
                if nd >= GROUP_DATES and len(sub) >= GROUP_ROWS:
                    mapping = pava_fit(sub.raw, sub.y)
                    fits['models'][group] = (mapping, nd, local_support(mapping, sub))
            next_fit = int(day) + BLOCK
            fold += 1
            trace.append({'fold': fold, 'start_index': int(day), 'start': str(dates[day].date()),
                          'planned_end': str(dates[min(next_fit - 1, len(dates) - 1)].date()),
                          'training_rows': len(train), 'training_dates': n_dates,
                          'latest_maturity': str(dates[int(train.maturity.max())].date()),
                          'type_mappings': len(fits['types']), 'model_mappings': len(fits['models'])})
        current = result.index[result['index'] == day]
        if fits is None:
            continue
        result.loc[current, 'global_pava'] = np.interp(result.loc[current, 'raw'], *fits['global'][0])
        for (asset, model), sub in result.loc[current].groupby(['asset_group', 'model']):
            prior = fits['prior'].get(asset, fits['prior']['global'])
            if (asset, model) in fits['models']:
                mapping, nd, support = fits['models'][asset, model]
                level = 'asset_and_model'
            elif asset in fits['types']:
                mapping, nd, support = fits['types'][asset]
                level = 'asset_type'
            else:
                mapping, nd, support = fits['global']
                level = 'global_fallback'
            # Distinct date count controls shrinkage. It is NOT claimed to equal
            # independent sample size; uncertainty is assessed by date blocks.
            weight = nd / (nd + SHRINK_DATES)
            value = weight * np.interp(sub.raw, *mapping) + (1 - weight) * prior
            result.loc[sub.index, 'grouped'] = np.clip(value, .001, .999)
            result.loc[sub.index, 'guarded'] = evidence_shrink(sub.raw, mapping, support, fits['prior']['global'])
            result.loc[sub.index, 'prior'] = prior
            result.loc[sub.index, 'calibration_level'] = level
            result.loc[sub.index, 'training_dates'] = nd
        result.loc[current, 'fold'] = fold
    result['cal_dir'] = [calibrated_direction(d, p) for d, p in zip(result.raw_dir, result.guarded)]
    return dates, result, trace


def probability_metrics(p, y):
    p, y = np.asarray(p, float), np.asarray(y, float)
    ok = np.isfinite(p) & np.isfinite(y)
    p, y = p[ok], y[ok]
    if not len(p):
        return {'n': 0}
    bins = []
    for k in range(10):
        lo = k / 10
        use = (p >= lo) & ((p < (k + 1) / 10) if k < 9 else (p <= 1))
        if use.any():
            bins.append({'lo': float(lo), 'n': int(use.sum()), 'predicted': float(p[use].mean()),
                         'actual': float(y[use].mean())})
    ranks = pd.Series(p).rank(method='average').to_numpy()
    pos, neg = y.sum(), len(y) - y.sum()
    clipped = np.clip(p, 1e-6, 1 - 1e-6)
    return {'n': len(p), 'brier': float(np.mean((p - y) ** 2)),
            'logloss': float(-np.mean(y * np.log(clipped) + (1 - y) * np.log1p(-clipped))),
            'auc': float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg)) if pos and neg else None,
            'ece10': float(sum(b['n'] * abs(b['predicted'] - b['actual']) for b in bins) / len(y)),
            'mean_p': float(p.mean()), 'actual_up': float(y.mean()), 'bins': bins}
