"""C 级候选因子的静态扩展（13 项）。

来源：research/factor_zoo_v21 的 qlib158 / alpha101 / gtja191 适配器，
逐式平移为本项目生产层算子；不做公式求值、不加载历史值。
数值必须与研究层逐值一致，见 tests/test_factor_c13_identity.py。
"""
from __future__ import annotations

import numpy as np

from . import factor_operators as op

IDS = (
    "qlib158_rsv20",
    "qlib158_vma30",
    "qlib158_vma20",
    "qlib158_vsump20",
    "alpha101_092",
    "alpha101_030",
    "alpha101_053",
    "alpha101_051",
    "alpha101_049",
    "alpha101_034",
    "gtja191_091",
    "gtja191_048",
    "gtja191_191",
)


def supported_ids():
    return list(IDS)


def _less(a, b):
    """源库 (a<b).astype(float)：NaN 比较按 False（0）处理。"""
    return np.less(a, b).astype(np.float64)


def _mask(v, *conds):
    ok = np.isfinite(v)
    for c in conds:
        ok = ok & np.isfinite(c)
    return np.where(ok, v, np.nan)


def _piece(close):
    return ((op.delay(close, 20) - op.delay(close, 10)) / 10.0) \
        - ((op.delay(close, 10) - close) / 10.0)


def _run(close):
    return op.safe_div(close, op.delay(close, 1)) - 1.0


def _frac_pos(vol, w):
    d = op.delta(vol, 1)
    s = op.ts_sum(np.abs(d), w)
    return op.safe_div(op.ts_sum(np.where(np.isfinite(d), np.maximum(d, 0.0), np.nan), w), s)


def _compute(panel, fid):
    o = np.asarray(panel["open"], float)
    h = np.asarray(panel["high"], float)
    l = np.asarray(panel["low"], float)
    c = np.asarray(panel["close"], float)
    v = np.asarray(panel["volume"], float)

    if fid == "qlib158_rsv20":
        return op.safe_div(c - op.ts_min(l, 20), op.ts_max(h, 20) - op.ts_min(l, 20))
    if fid == "qlib158_vma30":
        return op.safe_div(op.ts_mean(v, 30), v + 1e-12)
    if fid == "qlib158_vma20":
        return op.safe_div(op.ts_mean(v, 20), v + 1e-12)
    if fid == "qlib158_vsump20":
        return _frac_pos(v, 20)
    if fid == "alpha101_092":
        obs = op.observed_over(panel, (("volume", 49), ("close", 33), ("high", 33),
                                       ("low", 33), ("open", 33)))
        a = op.ts_rank(op.ts_decay_linear(
            np.where(np.isfinite((h + l) / 2.0 + c) & np.isfinite(l + o),
                     _less((h + l) / 2.0 + c, l + o), np.nan), 15), 19)
        b = op.ts_rank(op.ts_decay_linear(
            op.ts_corr(op.cs_rank(l), op.cs_rank(op.ts_mean(v, 30)), 8), 7), 7)
        return np.where(obs, np.fmin(a, b), np.nan)
    if fid == "alpha101_030":
        # 注意：与论文原式 (1-rank)*sum 的括号位置不同，这里跟随研究层实现
        # （1-rank*sum）。评级是对该实现测的，换写法则评级不成立。
        r = op.cs_rank(np.sign(op.delta(c, 1))
                       + np.sign(op.delay(c, 1) - op.delay(c, 2))
                       + np.sign(op.delay(c, 2) - op.delay(c, 3)))
        return op.safe_div(1.0 - r * op.ts_sum(v, 5), op.ts_sum(v, 20))
    if fid == "alpha101_053":
        return -1.0 * op.delta(op.safe_div((c - l) - (h - c), c - l), 9)
    if fid == "alpha101_051":
        x = _piece(c)
        out = np.where(x < -0.05, 1.0, -1.0 * (c - op.delay(c, 1)))
        return _mask(out, x)
    if fid == "alpha101_049":
        x = _piece(c)
        out = np.where(x < -0.1, 1.0, -1.0 * (c - op.delay(c, 1)))
        return _mask(out, x)
    if fid == "alpha101_034":
        rr = _run(c)
        q = 1.0 - op.cs_rank(op.safe_div(op.ts_std(rr, 2), op.ts_std(rr, 5)))
        q = q + (1.0 - op.cs_rank(op.delta(c, 1)))
        return op.cs_rank(q)
    if fid == "gtja191_091":
        return -1.0 * op.cs_rank(c - op.ts_max(c, 5)) \
            * op.cs_rank(op.ts_corr(op.ts_mean(v, 40), l, 5))
    if fid == "gtja191_048":
        r = op.cs_rank(np.sign(op.delta(c, 1))
                       + np.sign(op.delay(c, 1) - op.delay(c, 2))
                       + np.sign(op.delay(c, 2) - op.delay(c, 3)))
        return -1.0 * op.safe_div(r * op.ts_sum(v, 5), op.ts_sum(v, 20))
    if fid == "gtja191_191":
        return op.ts_corr(op.ts_mean(v, 20), l, 5) + (h + l) / 2.0 - c

    raise ValueError("这些因子没有执行公式，不能进入矩阵：" + str(fid))


def features_subset(panel, old, ids):
    ids = list(ids)
    missing = [fid for fid in ids if fid not in IDS]
    if missing:
        raise ValueError("这些因子没有执行公式，不能进入矩阵：" + "、".join(missing))
    shape = np.asarray(panel["close"]).shape
    if len(shape) != 2 or any(np.asarray(panel[k]).shape != shape
                              for k in ("open", "high", "low", "volume")):
        raise ValueError("因子面板必须为相同形状的日期×标的二维矩阵")
    if not ids:
        return np.empty((*shape, 0), dtype="float32")
    return np.stack([_compute(panel, fid) for fid in ids], axis=2).astype("float32")


features = features_subset
