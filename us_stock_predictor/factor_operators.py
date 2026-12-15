"""r15固定执行器：受控面板算子（纯 NumPy，2D array = 日期×标的）。

轴约定（与 factor-zoo/factors/base.py 一致，经人工核读后独立重写，不 import 该库）：
- cs_*  : 截面算子，作用于同一行（同一日期）的不同标的。
- ts_*  : 时序算子，作用于同一列（同一标的）的历史窗口。
窗口内任一 NaN ⇒ 输出 NaN（min_periods=n），与源实现一致，不插补。
"""
from __future__ import annotations
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def _as2d(a):
    a = np.asarray(a, dtype=np.float64)
    if a.ndim != 2:
        raise ValueError("算子只接受 2D array（日期×标的）")
    return a


def _windows(a, n):
    if n < 1:
        raise ValueError(f"窗口必须 >=1，收到 {n}")
    if len(a) < n:
        return None
    return sliding_window_view(a, window_shape=n, axis=0)  # (T-n+1, S, n)


def _place(shape, n, value):
    out = np.full(shape, np.nan)
    out[n - 1:] = value
    return out


def _all_valid(w):
    return ~np.isnan(w).any(axis=2)


def safe_div(a, b, eps=0.0):
    a = _as2d(a); b = _as2d(b)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.divide(a, b, out=np.full(np.broadcast_shapes(a.shape, b.shape), np.nan), where=(b != eps))
    return out


def delta(a, n=1):
    a = _as2d(a)
    out = np.full_like(a, np.nan)
    if n < len(a):
        out[n:] = a[n:] - a[:-n]
    return out


def delay(a, n=1):
    a = _as2d(a)
    out = np.full_like(a, np.nan)
    if n < len(a):
        out[n:] = a[:-n]
    return out


def ts_sum(a, n):
    a = _as2d(a); w = _windows(a, n)
    if w is None:
        return np.full_like(a, np.nan)
    ok = _all_valid(w)
    s = np.where(ok, w.sum(axis=2), np.nan)
    return _place(a.shape, n, s)


def ts_mean(a, n):
    a = _as2d(a); w = _windows(a, n)
    if w is None:
        return np.full_like(a, np.nan)
    ok = _all_valid(w)
    m = np.where(ok, w.mean(axis=2), np.nan)
    return _place(a.shape, n, m)


def ts_std(a, n, ddof=1):
    a = _as2d(a); w = _windows(a, n)
    if w is None or n <= ddof:
        return np.full_like(a, np.nan)
    ok = _all_valid(w)
    s = np.full(ok.shape, np.nan)
    if ok.any():
        # 与基线 np.nanstd + _all_valid 掩码同口径：只有完整有效窗口有值；
        # 只对 ok 窗口计算，避免含单个有效值时 numpy 的 ddof<=0 警告。
        s[ok] = np.nanstd(w[ok], axis=1, ddof=ddof)
    return _place(a.shape, n, s)


def ts_max(a, n):
    a = _as2d(a); w = _windows(a, n)
    if w is None:
        return np.full_like(a, np.nan)
    ok = _all_valid(w)
    return _place(a.shape, n, np.where(ok, w.max(axis=2), np.nan))


def ts_min(a, n):
    a = _as2d(a); w = _windows(a, n)
    if w is None:
        return np.full_like(a, np.nan)
    ok = _all_valid(w)
    return _place(a.shape, n, np.where(ok, w.min(axis=2), np.nan))


def ts_rank(a, n):
    """窗口内最后一个值的百分位秩（并列取平均秩）。

    与源库 base.ts_rank 同口径：只要求最后一根有效；窗口内缺失不剔除整格，
    而是以实际有效样本数作分母。
    """
    a = _as2d(a); w = _windows(a, n)
    if w is None:
        return np.full_like(a, np.nan)
    last = w[:, :, -1]
    valid = np.isfinite(w)
    cnt = valid.sum(axis=2)
    exp = last[:, :, None]
    less = np.sum((w < exp) & valid, axis=2)
    eq = np.sum((w == exp) & valid, axis=2)
    pct = (less + 0.5 * (eq + 1)) / np.where(cnt > 0, cnt, np.nan)
    ok = np.isfinite(last) & (cnt > 0)
    return _place(a.shape, n, np.where(ok, pct, np.nan))

def _arg(a, n, fn):
    a = _as2d(a); w = _windows(a, n)
    if w is None:
        return np.full_like(a, np.nan)
    ok = _all_valid(w)
    pos = np.where(ok, fn(w, axis=2), np.nan)
    return _place(a.shape, n, pos.astype(float))


def ts_argmax(a, n):
    """窗口内最大值的位置索引，0 = 窗口最早一日，n-1 = 窗口最后一日（与 bottleneck 一致）。"""
    return _arg(a, n, np.argmax)


def ts_argmin(a, n):
    return _arg(a, n, np.argmin)


def ts_corr(x, y, n):
    """逐列滚动 Pearson 相关；窗口含 NaN 或任一序列常值 ⇒ NaN。"""
    x = _as2d(x); y = _as2d(y)
    if x.shape != y.shape:
        raise ValueError("ts_corr 两个输入形状必须一致")
    wx = _windows(x, n); wy = _windows(y, n)
    if wx is None:
        return np.full_like(x, np.nan)
    ok = _all_valid(wx) & _all_valid(wy)
    with np.errstate(invalid="ignore", divide="ignore"):
        dx = wx - wx.mean(axis=2, keepdims=True)
        dy = wy - wy.mean(axis=2, keepdims=True)
        num = (dx * dy).sum(axis=2)
        den = np.sqrt((dx * dx).sum(axis=2) * (dy * dy).sum(axis=2))
        r = np.where(ok & (den > 0), num / den, np.nan)
    return _place(x.shape, n, np.clip(r, -1.0, 1.0))


def ts_slope(a, n):
    """窗口内对时间序号（0..n-1）的一元线性回归斜率。"""
    a = _as2d(a); w = _windows(a, n)
    if w is None:
        return np.full_like(a, np.nan)
    ok = _all_valid(w)
    t = np.arange(n, dtype=np.float64)
    tc = t - t.mean()
    sxx = (tc * tc).sum()
    yc = w - w.mean(axis=2, keepdims=True)
    sxy = (yc * tc[None, None, :]).sum(axis=2)
    with np.errstate(invalid="ignore", divide="ignore"):
        b = np.where(ok, sxy / sxx, np.nan)
    return _place(a.shape, n, b)


def ts_rsquare(a, n):
    """窗口内对时间序号一元线性回归的 R²（由 t 与价格的相关系数平方得到）。"""
    a = _as2d(a)
    t = np.broadcast_to(np.arange(len(a), dtype=np.float64)[:, None], a.shape)
    r = ts_corr(a, t, n)
    return r * r



def ts_quantile(a, n, q):
    """窗口内 q 分位数（linear 插值，与 pandas rolling.quantile 一致）；窗口含 NaN ⇒ NaN。"""
    a = _as2d(a); w = _windows(a, n)
    if w is None:
        return np.full_like(a, np.nan)
    ok = _all_valid(w)
    sw = np.sort(np.where(np.isfinite(w), w, 0.0), axis=2)
    k = q * (n - 1)
    lo = int(np.floor(k)); hi = int(np.ceil(k)); frac = k - lo
    v = sw[:, :, lo] * (1.0 - frac) + sw[:, :, hi] * frac
    v = np.where(ok, v, np.nan)
    return _place(a.shape, n, v)


def ts_resi(a, n):
    """最新观测相对同一窗口 OLS 拟合值的残差（与 base.ts_resi 一致）。"""
    a = _as2d(a)
    fit = ts_mean(a, n) + ts_slope(a, n) * ((n - 1) / 2.0)
    return a - fit


def ts_cov(x, y, n):
    """滚动样本协方差（ddof=1，与 pandas rolling.cov 一致）；窗口含 NaN ⇒ NaN。"""
    x = _as2d(x); y = _as2d(y)
    if x.shape != y.shape:
        raise ValueError("ts_cov 两个输入形状必须一致")
    wx = _windows(x, n); wy = _windows(y, n)
    if wx is None:
        return np.full_like(x, np.nan)
    ok = _all_valid(wx) & _all_valid(wy)
    sxy = (wx * wy).sum(axis=2)
    sx = wx.sum(axis=2)
    sy = wy.sum(axis=2)
    v = (sxy - sx * sy / float(n)) / float(n - 1)
    return _place(x.shape, n, np.where(ok, v, np.nan))


def ts_product(a, n):
    """滚动乘积；窗口含 NaN ⇒ NaN。"""
    a = _as2d(a); w = _windows(a, n)
    if w is None:
        return np.full_like(a, np.nan)
    ok = _all_valid(w)
    v = np.prod(np.where(np.isfinite(w), w, 1.0), axis=2)
    return _place(a.shape, n, np.where(ok, v, np.nan))


def ts_decay_linear(a, n):
    """线性衰减加权均值：最近一日权重 n，最早一日权重 1（WorldQuant decay_linear）。"""
    a = _as2d(a); w = _windows(a, n)
    if w is None:
        return np.full_like(a, np.nan)
    ok = _all_valid(w)
    wts = np.arange(1.0, n + 1.0)
    v = (np.where(np.isfinite(w), w, 0.0) * wts).sum(axis=2) / wts.sum()
    return _place(a.shape, n, np.where(ok, v, np.nan))


def signed_power(a, p):
    """sign(a)*|a|^p。"""
    a = _as2d(a)
    return np.sign(a) * np.power(np.abs(a), p)


def cs_scale(a, k=1.0):
    """同日跨标的缩放：a*k / sum(|a|)；全缺失行保留 NaN。"""
    a = _as2d(a)
    den = np.nansum(np.abs(a), axis=1, keepdims=True)
    out = np.where(np.isfinite(a), a * k / np.where(den > 0, den, np.nan), np.nan)
    return out


def observed_over(fields, pairs):
    """源库 observed_over：每个 (字段名, n) 要求最近 n 根全部非缺失。

    fields 为 {名: 2D 数组}；返回布尔 2D。
    """
    ok = None
    for key, n in pairs:
        a = _as2d(fields[key])
        w = _windows(a, n)
        out = np.zeros(a.shape, dtype=bool)
        if w is not None:
            out[n - 1:] = (~np.isnan(w)).all(axis=2)
        ok = out if ok is None else (ok & out)
    if ok is None:
        raise ValueError("observed_over 需要至少一个 (字段, n)")
    return ok

def cs_rank(a):
    """同日跨标的百分位秩，并列取平均秩，缺失保留缺失。"""
    a = _as2d(a)
    out = np.full_like(a, np.nan)
    for i in range(a.shape[0]):
        row = a[i]
        valid = np.isfinite(row)
        k = int(valid.sum())
        if k == 0:
            continue
        vals = row[valid]
        order = np.argsort(vals, kind="mergesort")
        ranks = np.empty(k, dtype=np.float64)
        sorted_vals = vals[order]
        # 并列平均秩
        i0 = 0
        while i0 < k:
            j = i0 + 1
            while j < k and sorted_vals[j] == sorted_vals[i0]:
                j += 1
            avg = (i0 + 1 + j) / 2.0
            ranks[order[i0:j]] = avg
            i0 = j
        out[i, valid] = ranks / float(k)
    return out


def cs_zscore(a, ddof=1):
    """同日跨标的 z-score（样本标准差），标的不够或标准差为 0 ⇒ 该行 NaN。"""
    a = _as2d(a)
    out = np.full_like(a, np.nan)
    for i in range(a.shape[0]):
        row = a[i]
        valid = np.isfinite(row)
        k = int(valid.sum())
        if k < 2:
            continue
        vals = row[valid]
        sd = vals.std(ddof=ddof)
        if not np.isfinite(sd) or sd == 0:
            continue
        out[i, valid] = (vals - vals.mean()) / sd
    return out


def sign(a):
    a = _as2d(a)
    return np.where(np.isfinite(a), np.sign(a), np.nan)


def abs_(a):
    return np.abs(_as2d(a))
