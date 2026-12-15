"""cs_sign10 因子组合的模型池适配器（过渡用）。

它替代原来的 21 个分类器：不再训练、不投票、不选模，只把 10 个因子按固定方向合成一个排序分。

两个必须说清楚的限制：
1. 输出是「排序分」（0–1，越大越看多），不是上涨概率。下游只应按分位排序使用，不要当概率做校准评估。
2. 本适配器拿不到同日截面（插件接口是逐股的），所以这里的 z-score 是「该股自身滚动 252 日」标准化，
   不是原来的逐日截面标准化。生产口径请用 us_stock_predictor.cs_signal（截面版）。
"""
import numpy as np
import pandas as pd

API_VERSION = 1

SIGNS = {
    "OLD8": -1.0,
    "dist_upfr_60": -1.0,
    "ch_brk_78": -1.0,
    "finta_ppo": -1.0,
    "academic_hml": 1.0,
    "academic_bab": -1.0,
    "vol_rvup_20": 1.0,
    "qlib158_klen": 1.0,
    "lib_cr_60": -1.0,
    "dist_amax_90": -1.0,
}

WIN = 252


def _z(s: pd.Series) -> pd.Series:
    m = s.rolling(WIN, min_periods=60).mean()
    sd = s.rolling(WIN, min_periods=60).std(ddof=0)
    return (s - m) / sd.where(sd > 0)


def _ema(s: pd.Series, span: int) -> pd.Series:
    return s.ewm(span=span, adjust=True, ignore_na=False).mean()


def factors(dfi: pd.DataFrame) -> dict:
    o = dfi["open"].astype(float)
    h = dfi["high"].astype(float)
    l = dfi["low"].astype(float)
    c = dfi["close"].astype(float)
    v = dfi["volume"].astype(float) if "volume" in dfi else pd.Series(index=dfi.index, dtype=float)
    ret = c.pct_change(fill_method=None)

    hi = h.rolling(252, min_periods=60).max()
    lo = l.rolling(252, min_periods=60).min()
    f = {}
    f["OLD8"] = (c - lo) / (hi - lo).where((hi - lo) > 0)

    f["dist_upfr_60"] = (ret > 0).astype(float).rolling(60, min_periods=20).mean()

    brk = (c >= h.rolling(78, min_periods=20).max() * 0.999).astype(float)
    f["ch_brk_78"] = brk.rolling(78, min_periods=20).mean()

    e12, e26 = _ema(c, 12), _ema(c, 26)
    f["finta_ppo"] = 100.0 * (e12 - e26) / e26.where(e26 != 0)

    f["academic_hml"] = -(c / c.shift(252) - 1.0)

    # 低 beta 需要同日截面才能算，逐股接口下无法还原，这里留空并由下游忽略
    f["academic_bab"] = pd.Series(np.nan, index=dfi.index, dtype=float)

    sq = pd.Series(np.where(ret > 0, ret * ret, 0.0), index=dfi.index, dtype=float)
    f["vol_rvup_20"] = np.sqrt(sq.rolling(20, min_periods=5).mean())

    f["qlib158_klen"] = (h - l) / o.where(o != 0)

    pc = c.shift(1)
    up = np.maximum(h - pc, 0).rolling(60, min_periods=20).sum()
    dn = np.maximum(pc - l, 0).rolling(60, min_periods=20).sum()
    f["lib_cr_60"] = np.where(dn > 0, up / dn * 100.0, np.nan)
    f["lib_cr_60"] = pd.Series(f["lib_cr_60"], index=dfi.index)

    f["dist_amax_90"] = h.rolling(90, min_periods=20).apply(
        lambda a: float(np.argmax(a)) / max(1, len(a) - 1), raw=True)

    return f


def score(dfi, ctx=None):
    """返回 0–1 的排序分；不是概率，只用于同日排序比较。"""
    f = factors(dfi)
    parts, weights = [], []
    for k, sgn in SIGNS.items():
        s = f.get(k)
        if s is None:
            continue
        z = _z(s)
        if np.isfinite(z.to_numpy()).sum() < 30:
            continue
        parts.append(np.nan_to_num(z.to_numpy(dtype=float), nan=0.0))
        weights.append(sgn)
    if not parts:
        return np.full(len(dfi), np.nan)
    raw = np.average(np.stack(parts, axis=1), axis=1, weights=np.abs(weights))
    raw = raw / (np.nanstd(raw) + 1e-12)
    return 1.0 / (1.0 + np.exp(-np.clip(raw, -6, 6)))


PLUGIN_MODELS = [
    {
        "id": "cs_rank",
        "name": "截面排序（cs_sign10 过渡适配）",
        "short": "cs_sign10排序",
        "kind": "vector",
        "entry": "score",
        "desc": "替代原 21 分类器：10 因子固定方向合成一个排序分，不训练、不投票、不选模。"
                "输出 0–1 排序分，不是概率；逐股标准化，生产口径用 cs_signal 的截面版。",
        "ref": "cs_sign10 / 反转+区间+波动",
        "style": "逆向、低波、抗趋势",
        "default_enabled": True,
    },
]
