"""候选库执行层：把已建档候选因子按研究层公式接入生产组合。

设计约束：
- 只接收显式白名单 ID，不执行 formula 文本、不 eval；
- 公式逐式平移自 research/factor_zoo_v21 的适配器，保留其滚动/EMA 暖机口径，
  以便和 2026-11-15 的 33 标的冻结研究值逐值对齐；
- 本模块不读取历史研究值，研究值只在独立校验脚本里当作 oracle；
- 任何未通过数值对齐的 ID 不加入 IDS，候选库仍显示“待执行适配”。
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from . import factor_operators as op

IDS = (
    # 趋势 / 均线
    "cg_bias_300", "lib_adxr_60", "finta_trix20", "ma_ppos_200", "lib_aroono_60",
    "lib_kst_20", "ma_disp_40", "lib_tsi_20", "ma_align_90", "ma_dist_78",
    "cg_gap_30",
    # 量价 / 摆动
    "gtja191_094", "vp_volskew_156", "gtja191_152", "vp_mfi_30", "gtja191_183",
    "gtja191_122", "vp_turnover_250", "qlib158_sumn30", "gtja191_097",
    "qlib158_sump60", "gtja191_186", "gtja191_072", "gtja191_166",
    "gtja191_069", "gtja191_129", "lib_pgo_60", "lib_vtxm_20", "lib_kdjd_20",
    "lib_kdjj_60", "lib_ar_60", "lib_stochrsi_20", "vp_vstd_78",
    # 反转 / 分布
    "dist_upfr_120", "dist_skew_200", "dist_ent_300", "dist_kurt_26",
    "qlib158_roc30", "alpha101_003", "dist_meddev_156",
    # 区间 / 路径 / 通道
    "new_dd_duration60", "path_dddur_30", "qlib158_imax60", "path_under_20",
    "path_lo_250", "cg_rpos_250", "path_nhnl_20", "qlib158_min60",
    "path_upx_20", "qlib158_imxd30", "qlib158_qtld60", "qlib158_max60",
    "path_dd_90", "qlib158_qtlu60", "qlib158_min30", "ch_brk_26",
    "ch_donch_120", "ch_sqz_156", "ch_kelt_90", "ch_width_30", "ch_boll_250",
    # 相对风险 / 动量 / 价格水平
    "xa_spz_120", "xa_corr_156", "qlib158_beta30", "xa_beta_200",
    "xa_relmom_30", "vp_vwapmom_13", "a360_open_32", "a360_vwap_29",
    "new_idio_vol60",
)

# 需要当日多票截面的 ID；单票路径必须拒绝
CROSS_IDS = {"alpha101_003", "xa_spz_120", "xa_corr_156", "xa_beta_200", "xa_relmom_30"}


def supported_ids() -> list[str]:
    return list(dict.fromkeys(IDS))


def _df(x) -> pd.DataFrame:
    return x if isinstance(x, pd.DataFrame) else pd.DataFrame(x)


def _roll(x, n, how="mean"):
    """研究层滚动口径：min_periods=max(1,min(n,2))，ddof=1。"""
    d = _df(x)
    r = d.rolling(n, min_periods=max(1, min(n, 2)))
    if how == "mean":
        return r.mean().to_numpy(float)
    if how == "sum":
        return r.sum().to_numpy(float)
    if how == "std":
        return r.std(ddof=1).to_numpy(float)
    if how == "max":
        return r.max().to_numpy(float)
    if how == "min":
        return r.min().to_numpy(float)
    if how == "median":
        return r.median().to_numpy(float)
    if how == "skew":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return r.skew().to_numpy(float)
    if how == "kurt":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return r.kurt().to_numpy(float)
    raise ValueError(how)


def _ema(x, n):
    """研究层 EMA 口径：span=n, min_periods=2, adjust=False。"""
    return _df(x).ewm(span=n, min_periods=max(1, min(n, 2)), adjust=False).mean().to_numpy(float)


def _ema_finta(x, n):
    """finta 适配器口径：adjust=True, ignore_na=False，不设 min_periods。"""
    return _df(x).ewm(span=n, adjust=True, ignore_na=False).mean().to_numpy(float)


def _sma(x, n, m):
    """GTJA SMA：ewm(alpha=m/n, adjust=False)。"""
    return _df(x).ewm(alpha=float(m) / float(n), adjust=False).mean().to_numpy(float)


def _shift(x, k):
    a = np.asarray(x, float)
    out = np.full(a.shape, np.nan)
    if 0 < k < len(a):
        out[k:] = a[:-k]
    return out


def _ret(c):
    r = np.full(c.shape, np.nan)
    r[1:] = c[1:] / c[:-1] - 1.0
    return r


def _safe_div(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    out = np.full(np.broadcast_shapes(a.shape, b.shape), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        np.divide(a, b, out=out, where=(np.isfinite(b)) & (b != 0))
    return out


def _tr(panel):
    h, l, c = panel["high"].astype(float), panel["low"].astype(float), panel["close"].astype(float)
    pc = _shift(c, 1)
    return np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))


def _roll_apply(x, n, fn):
    return _df(x).rolling(n, min_periods=max(1, min(n, 2))).apply(fn, raw=True).to_numpy(float)


def _ts_std_strict(x, n):
    """严格窗口标准差；与因子算子 ts_std 同口径，但不触发全 NaN 窗口告警。"""
    return _df(x).rolling(n, min_periods=n).std(ddof=1).to_numpy(float)


def _entropy_win(a):
    a = a[np.isfinite(a)]
    if len(a) < 3:
        return np.nan
    lo, hi = a.min(), a.max()
    if hi <= lo:
        return 0.0
    counts, _ = np.histogram(a, bins=min(6, len(a)), range=(lo, hi + 1e-12))
    p = counts[counts > 0].astype(float)
    p = p / p.sum()
    return float(-(p * np.log(p)).sum())


def _nanmean_cols(a):
    x = np.asarray(a, float)
    cnt = np.isfinite(x).sum(axis=1, keepdims=True)
    total = np.nansum(np.where(np.isfinite(x), x, 0.0), axis=1, keepdims=True)
    return _safe_div(total, cnt)


def _mkt(panel):
    return _nanmean_cols(panel["close"].astype(float))


def _mkt_ret(panel):
    m = _mkt(panel)
    r = np.full(m.shape, np.nan)
    r[1:] = m[1:] / m[:-1] - 1.0
    return np.repeat(r, panel["close"].shape[1], axis=1)


def _rcorr(a, b, n):
    A, B = _df(a), _df(b)
    mp = max(1, min(n, 2))
    cov = A.rolling(n, min_periods=mp).cov(B)
    sa = A.rolling(n, min_periods=mp).std(ddof=1)
    sb = B.rolling(n, min_periods=mp).std(ddof=1)
    return (cov / (sa * sb)).to_numpy(float)


def _qlib_pos(d):
    return np.where(np.isfinite(d), np.maximum(d, 0.0), np.nan)


def _qlib_neg(d):
    return np.where(np.isfinite(d), np.maximum(-d, 0.0), np.nan)


def _qlib_frac_pos_neg(a, w):
    d = op.delta(a, 1)
    s = op.ts_sum(np.abs(d), w)
    return op.safe_div(op.ts_sum(_qlib_pos(d), w), s), op.safe_div(op.ts_sum(_qlib_neg(d), w), s)


def _lib_rsv(panel, n):
    c, h, l = (panel[k].astype(float) for k in ("close", "high", "low"))
    mx, mn = _roll(h, n, "max"), _roll(l, n, "min")
    return np.where((mx - mn) > 0, (c - mn) / (mx - mn) * 100.0, np.nan)


def _lib_kdj_k(panel, n):
    return _ema(_lib_rsv(panel, n), max(1, n // 3))


def _lib_kdj_d(panel, n):
    return _ema(_lib_kdj_k(panel, n), max(1, n // 3))


def _lib_dx(panel, n):
    h, l, c = (panel[k].astype(float) for k in ("high", "low", "close"))
    pdm = np.maximum(h - _shift(h, 1), 0)
    mdm = np.maximum(_shift(l, 1) - l, 0)
    pdm = np.where(pdm > mdm, pdm, 0.0)
    mdm = np.where(mdm > pdm, mdm, 0.0)
    tr = _roll(_tr(panel), n, "sum")
    pdi = np.where(tr > 0, _roll(pdm, n, "sum") / tr * 100.0, np.nan)
    mdi = np.where(tr > 0, _roll(mdm, n, "sum") / tr * 100.0, np.nan)
    return np.where((pdi + mdi) > 0, np.abs(pdi - mdi) / (pdi + mdi) * 100.0, np.nan)


def _a360_vwap(panel):
    vol = panel["volume"].astype(float)
    amt = panel.get("amount")
    if amt is None:
        return (panel["high"].astype(float) + panel["low"].astype(float) + panel["close"].astype(float)) / 3.0
    amt = np.asarray(amt, float)
    return np.where((vol != 0) & np.isfinite(vol) & np.isfinite(amt), amt / vol, np.nan)


def _compute(panel, fid):
    o, h, l, c, v = (np.asarray(panel[k], float) for k in ("open", "high", "low", "close", "volume"))

    # ---- 趋势 / 均线 ----
    if fid == "cg_bias_300":
        return _roll(np.where((h - l) > 0, (c - o) / (h - l), np.nan), 300)
    if fid == "cg_gap_30":
        return _roll(np.where(_shift(c, 1) > 0, o / _shift(c, 1) - 1.0, np.nan), 30)
    if fid == "lib_adxr_60":
        dx = _ema(_lib_dx(panel, 60), 60)
        return (dx + _shift(dx, 60)) / 2.0
    if fid == "lib_aroono_60":
        up = _roll_apply(c, 60, lambda a: float(np.argmax(a)) / max(1, len(a) - 1)) * 100.0
        dn = _roll_apply(c, 60, lambda a: float(np.argmin(a)) / max(1, len(a) - 1)) * 100.0
        return up - dn
    if fid == "lib_kst_20":
        r1 = np.where(_shift(c, 5) > 0, c / _shift(c, 5) - 1.0, np.nan)
        r2 = np.where(_shift(c, 10) > 0, c / _shift(c, 10) - 1.0, np.nan)
        r3 = np.where(_shift(c, 20) > 0, c / _shift(c, 20) - 1.0, np.nan)
        r4 = np.where(_shift(c, 40) > 0, c / _shift(c, 40) - 1.0, np.nan)
        return _roll(r1, 20) + 2.0 * _roll(r2, 20) + 3.0 * _roll(r3, 20) + 4.0 * _roll(r4, 20)
    if fid == "lib_tsi_20":
        m = c - _shift(c, 1)
        a, b = _ema(_ema(m, 20), 20), _ema(_ema(np.abs(m), 20), 20)
        return np.where(b > 0, 100.0 * a / b, np.nan)
    if fid == "lib_pgo_60":
        x = np.where(_roll(c, 60, "std") > 0, (c - _roll(c, 60)) / _roll(c, 60, "std"), np.nan)
        return _ema(x, 20)
    if fid == "ma_ppos_200":
        mx, mn = _roll(c, 200, "max"), _roll(c, 200, "min")
        return np.where((mx - mn) > 0, (c - mn) / (mx - mn), np.nan)
    if fid == "ma_disp_40":
        m = _roll(c, 40)
        return np.where(m > 0, _roll(c, 40, "std") / m, np.nan)
    if fid == "ma_align_90":
        a, b, d = _roll(c, max(1, 90 // 4)), _roll(c, max(1, 90 // 2)), _roll(c, 90)
        return np.where((d > 0) & (b > 0), ((a > b).astype(float) + (b > d).astype(float)) / 2.0 - 0.5, np.nan)
    if fid == "ma_dist_78":
        m = _roll(c, 78)
        return np.where(m > 0, c / m - 1.0, np.nan)

    # ---- 量价 / 摆动 ----
    if fid == "vp_volskew_156":
        return _roll(v, 156, "skew")
    if fid == "vp_turnover_250":
        return _roll(v, 250)
    if fid == "vp_vstd_78":
        m = _roll(v, 78)
        return np.where(m > 0, _roll(v, 78, "std") / m, np.nan)
    if fid == "vp_vwapmom_13":
        vwap = _safe_div(_roll(c * v, 13, "sum"), _roll(v, 13, "sum"))
        prev = _shift(vwap, 13)
        return np.where(prev > 0, vwap / prev - 1.0, np.nan)
    if fid == "vp_mfi_30":
        tp = (h + l + c) / 3.0
        mf = tp * v
        dtp = np.zeros_like(tp)
        dtp[1:] = tp[1:] - tp[:-1]
        pos = np.where(dtp > 0, mf, 0.0)
        neg = np.where(dtp < 0, mf, 0.0)
        sp, sn = _roll(pos, 30, "sum"), _roll(neg, 30, "sum")
        return _safe_div(sp, sp + sn) * 100.0
    if fid == "lib_vtxm_20":
        vm = np.abs(l - _shift(h, 1))
        tr = _roll(_tr(panel), 20, "sum")
        return _safe_div(_roll(vm, 20, "sum"), tr)
    if fid == "lib_kdjd_20":
        return _lib_kdj_d(panel, 20)
    if fid == "lib_kdjj_60":
        return 3.0 * _lib_kdj_k(panel, 60) - 2.0 * _lib_kdj_d(panel, 60)
    if fid == "lib_ar_60":
        su, sd = _roll(h - o, 60, "sum"), _roll(o - l, 60, "sum")
        return _safe_div(su, sd) * 100.0
    if fid == "lib_stochrsi_20":
        d = c - _shift(c, 1)
        up, dn = _roll(np.where(d > 0, d, 0.0), 20), _roll(np.where(d < 0, -d, 0.0), 20)
        rsi = _safe_div(up, up + dn) * 100.0
        mn, mx = _roll(rsi, 20, "min"), _roll(rsi, 20, "max")
        return _safe_div(rsi - mn, mx - mn)
    if fid == "qlib158_sumn30":
        return _qlib_frac_pos_neg(c, 30)[1]
    if fid == "qlib158_sump60":
        return _qlib_frac_pos_neg(c, 60)[0]
    if fid == "qlib158_roc30":
        return op.safe_div(op.delay(c, 30), c)
    if fid == "qlib158_beta30":
        return op.safe_div(op.ts_slope(c, 30), c)

    # ---- 反转 / 分布 ----
    if fid == "dist_upfr_120":
        return _roll((_ret(c) > 0).astype(float), 120)
    if fid == "dist_skew_200":
        return _roll(_ret(c), 200, "skew")
    if fid == "dist_kurt_26":
        return _roll(_ret(c), 26, "kurt")
    if fid == "dist_meddev_156":
        md = _roll(c, 156, "median")
        return np.where(md > 0, c / md - 1.0, np.nan)
    if fid == "dist_ent_300":
        return _roll_apply(_ret(c), 300, _entropy_win)
    if fid == "alpha101_003":
        return -op.ts_corr(op.cs_rank(o), op.cs_rank(v), 10)

    # ---- 区间 / 路径 / 通道 ----
    if fid == "new_dd_duration60":
        return 59.0 - op.ts_argmax(c, 60)
    if fid == "path_dddur_30":
        return _roll((c < _roll(c, 30, "max")).astype(float), 30)
    if fid == "path_under_20":
        return _roll((c < _roll(c, 20)).astype(float), 20)
    if fid == "path_lo_250":
        return np.where(_roll(l, 250, "min") > 0, c / _roll(l, 250, "min") - 1.0, np.nan)
    if fid == "path_nhnl_20":
        mx, mn = _roll(c, 20, "max"), _roll(c, 20, "min")
        nh = (c >= mx * 0.999).astype(float)
        nl = (c <= mn * 1.001).astype(float)
        return _roll(nh, 20) - _roll(nl, 20)
    if fid == "path_upx_20":
        ma = _roll(c, 20)
        s = np.where(np.isfinite(ma), (c > ma).astype(float), np.nan)
        prev = _shift(s, 1)
        cross = ((s > 0) & (prev <= 0)).astype(float)
        return _roll(cross, 20, "sum")
    if fid == "path_dd_90":
        mx = _roll(c, 90, "max")
        return np.where(mx > 0, c / mx - 1.0, np.nan)
    if fid == "cg_rpos_250":
        return _roll(np.where((h - l) > 0, (c - l) / (h - l), np.nan), 250)
    if fid == "qlib158_imax60":
        return op.ts_argmax(h, 60) / 60.0
    if fid == "qlib158_imxd30":
        return (op.ts_argmax(h, 30) - op.ts_argmin(l, 30)) / 30.0
    if fid == "qlib158_min60":
        return op.safe_div(op.ts_min(l, 60), c)
    if fid == "qlib158_min30":
        return op.safe_div(op.ts_min(l, 30), c)
    if fid == "qlib158_max60":
        return op.safe_div(op.ts_max(h, 60), c)
    if fid == "qlib158_qtld60":
        return op.safe_div(op.ts_quantile(c, 60, 0.2), c)
    if fid == "qlib158_qtlu60":
        return op.safe_div(op.ts_quantile(c, 60, 0.8), c)
    if fid == "ch_brk_26":
        mx = _roll(h, 26, "max")
        return _roll((c >= mx * 0.999).astype(float), 26, "sum") / 26.0
    if fid == "ch_donch_120":
        mx, mn = _roll(h, 120, "max"), _roll(l, 120, "min")
        return np.where((mx - mn) > 0, (c - mn) / (mx - mn), np.nan)
    if fid == "ch_sqz_156":
        m, s = _roll(c, 156), _roll(c, 156, "std")
        mx, mn = _roll(h, 156, "max"), _roll(l, 156, "min")
        return np.where((s > 0) & (m > 0), ((mx - mn) / m) / (s / m), np.nan)
    if fid == "ch_kelt_90":
        m, a = _roll(c, 90), _roll(_tr(panel), 90)
        return np.where(a > 0, (c - m) / a, np.nan)
    if fid == "ch_width_30":
        m = _roll(c, 30)
        return np.where(m > 0, (_roll(h, 30, "max") - _roll(l, 30, "min")) / m, np.nan)
    if fid == "ch_boll_250":
        m, s = _roll(c, 250), _roll(c, 250, "std")
        return np.where(s > 0, (c - m) / s, np.nan)

    # ---- 相对风险 / 动量 / 价格水平 ----
    if fid == "xa_spz_120":
        m = np.repeat(_mkt(panel), c.shape[1], axis=1)
        ratio = np.where(m > 0, c / m, np.nan)
        mu, sd = _roll(ratio, 120), _roll(ratio, 120, "std")
        return np.where(sd > 0, (ratio - mu) / sd, np.nan)
    if fid == "xa_corr_156":
        return _rcorr(_ret(c), _mkt_ret(panel), 156)
    if fid == "xa_beta_200":
        ri, rm = _ret(c), _mkt_ret(panel)
        A, B = _df(ri), _df(rm)
        mp = max(1, min(200, 2))
        cov = A.rolling(200, min_periods=mp).cov(B).to_numpy(float)
        var = B.rolling(200, min_periods=mp).var(ddof=1).to_numpy(float)
        return np.where(var > 0, cov / var, np.nan)
    if fid == "xa_relmom_30":
        m = np.repeat(_mkt(panel), c.shape[1], axis=1)
        prev_c, prev_m = _shift(c, 30), _shift(m, 30)
        return np.where((prev_c > 0) & (prev_m > 0), (c / prev_c) - (m / prev_m), np.nan)
    if fid == "a360_open_32":
        return np.where((c != 0) & np.isfinite(_shift(o, 32)), o / _shift(o, 32), np.nan)
    if fid == "a360_vwap_29":
        vwap = _a360_vwap(panel)
        prev = _shift(vwap, 29)
        return _safe_div(vwap, prev)
    if fid == "new_idio_vol60":
        ret = _ret(c)
        pool = np.repeat(_nanmean_cols(ret), c.shape[1], axis=1)
        beta = _safe_div(op.ts_cov(ret, pool, 60), op.ts_std(pool, 60) ** 2)
        return _ts_std_strict(ret - beta * pool, 60)

    # ---- GTJA ----
    if fid == "gtja191_069":
        po = _shift(o, 1)
        dtm = np.where(o <= po, 0.0, np.maximum(np.maximum(h - o, 0.0), np.maximum(o - po, 0.0)))
        dbm = np.where(o >= po, 0.0, np.maximum(np.maximum(o - l, 0.0), np.maximum(o - po, 0.0)))
        sd = _df(dtm).rolling(20, min_periods=20).sum().to_numpy(float)
        sb = _df(dbm).rolling(20, min_periods=20).sum().to_numpy(float)
        out = np.where(sd > sb, _safe_div(sd - sb, sd),
                       np.where(sd < sb, _safe_div(sd - sb, sb), 0.0))
        return np.where(np.isfinite(sd) & np.isfinite(sb), out, np.nan)
    if fid == "gtja191_072":
        hi6 = _df(h).rolling(6, min_periods=6).max().to_numpy(float)
        lo6 = _df(l).rolling(6, min_periods=6).min().to_numpy(float)
        raw = np.where((hi6 - lo6) != 0, (hi6 - c) / (hi6 - lo6) * 100.0, np.nan)
        return _df(raw).ewm(alpha=1.0 / 15.0, adjust=False).mean().to_numpy(float)
    if fid == "gtja191_094":
        pc = _shift(c, 1)
        signed = np.where(c > pc, v, np.where(c < pc, -v, 0.0))
        signed = np.where(np.isfinite(c) & np.isfinite(pc) & np.isfinite(v), signed, np.nan)
        return _df(signed).rolling(30, min_periods=30).sum().to_numpy(float)
    if fid == "gtja191_097":
        return _ts_std_strict(v, 10)
    if fid == "gtja191_122":
        s = _sma(_sma(_sma(np.log(c), 13, 2), 13, 2), 13, 2)
        return _safe_div(s - _shift(s, 1), _shift(s, 1))
    if fid == "gtja191_129":
        dc = c - _shift(c, 1)
        signed = np.where(dc < 0, -dc, 0.0)
        signed = np.where(np.isfinite(dc), signed, np.nan)
        return _df(signed).rolling(12, min_periods=12).sum().to_numpy(float)
    if fid == "gtja191_152":
        s = _shift(_sma(_shift(_safe_div(c, _shift(c, 9)), 1), 9, 1), 1)
        left, right = _df(s).rolling(12, min_periods=12).mean().to_numpy(float), _df(s).rolling(26, min_periods=26).mean().to_numpy(float)
        return _sma(left - right, 9, 1)
    if fid == "gtja191_166":
        ret = _ret(c)
        m = _df(ret).rolling(20, min_periods=20).mean().to_numpy(float)
        num = _df(ret - m).rolling(20, min_periods=20).sum().to_numpy(float) * -20.0 * 19.0 ** 1.5
        den = 19.0 * 18.0 * np.power(_df(ret ** 2).rolling(20, min_periods=20).sum().to_numpy(float), 1.5)
        return _safe_div(num, den)
    if fid == "gtja191_183":
        dev = c - _df(c).rolling(24, min_periods=24).mean().to_numpy(float)
        csum = _df(dev).rolling(24, min_periods=24).sum().to_numpy(float)
        return _safe_div(_df(csum).rolling(24, min_periods=24).max().to_numpy(float)
                         - _df(csum).rolling(24, min_periods=24).min().to_numpy(float),
                         _df(c).rolling(24, min_periods=24).std(ddof=1).to_numpy(float))
    if fid == "gtja191_186":
        hd, ld = h - _shift(h, 1), _shift(l, 1) - l
        prev = _shift(c, 1)
        tr = np.maximum(h - l, np.maximum(np.abs(prev - h), np.abs(prev - l)))
        ld_cond = ((ld > 0) & (ld > hd)).astype(float)
        hd_cond = ((hd > 0) & (hd > ld)).astype(float)
        dm_plus = _df(ld * ld_cond).rolling(14, min_periods=14).sum().to_numpy(float) * 100.0
        dm_minus = _df(hd * hd_cond).rolling(14, min_periods=14).sum().to_numpy(float) * 100.0
        tr14 = _df(tr).rolling(14, min_periods=14).sum().to_numpy(float)
        di_p, di_m = _safe_div(dm_plus, tr14), _safe_div(dm_minus, tr14)
        dx = _safe_div(np.abs(di_p - di_m), di_p + di_m) * 100.0
        a172 = _df(dx).rolling(6, min_periods=6).mean().to_numpy(float)
        return (a172 + _shift(a172, 6)) / 2.0
    if fid == "finta_trix20":
        e3 = _ema_finta(_ema_finta(_ema_finta(c, 20), 20), 20)
        return np.where(e3 != 0, 100.0 * (e3 - _shift(e3, 1)) / e3, np.nan)

    raise ValueError("这些因子没有执行公式，不能进入矩阵：" + str(fid))


def features_subset(panel, old, ids):
    ids = list(ids)
    missing = [fid for fid in ids if fid not in IDS]
    if missing:
        raise ValueError("这些因子没有执行公式，不能进入矩阵：" + "、".join(missing))
    shape = np.asarray(panel["close"]).shape
    if len(shape) != 2 or any(np.asarray(panel[k]).shape != shape for k in ("open", "high", "low", "volume")):
        raise ValueError("因子面板必须为相同形状的日期×标的二维矩阵")
    if not ids:
        return np.empty((*shape, 0), dtype="float32")
    return np.stack([_compute(panel, fid) for fid in ids], axis=2).astype("float32")


features = features_subset
