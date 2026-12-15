"""因子入库全流程：清洗→去极值→标准化→IC/分层/衰减/分段→中性化→复检→相关性→正交化→终检。

宇宙：美股正股 27 只（剔 QQQ/SOXL/EWY/BNO/BTC/MUU）。
中性化用行业哑变量 + 成交额对数做代理（本地无市值数据，必须标注为代理）。
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as cfgmod
from . import factor_runtime
from .cross_section import _spearman, forward_return, MIN_XS
from .cs_screen import build_full_panel, UNIVERSE_EXCLUDE

HORIZONS = (1, 5, 10, 20)
MAIN_H = 20
MAD_K = 3.0
CORR_CUT = 0.70
CONF_MIN = 0.80
COVER_MIN = 0.60

# 手工行业标注（本地无行业字段，按 GICS 一级近似）
SECTOR = {
    "AAPL": "IT", "MSFT": "IT", "NVDA": "IT", "ORCL": "IT", "TSM": "IT", "SONY": "IT",
    "GOOGL": "COMM", "META": "COMM", "AMZN": "CONS", "TSLA": "CONS",
    "KO": "STAP", "WMT": "STAP", "COST": "STAP", "PG": "STAP", "HD": "CONS",
    "LLY": "HLTH", "JNJ": "HLTH", "ABBV": "HLTH", "UNH": "HLTH",
    "JPM": "FIN", "BAC": "FIN", "MA": "FIN", "V": "FIN",
    "XOM": "ENRG", "CVX": "ENRG", "MMM": "INDU", "GOLD": "MATR",
}


def _rank_average(x):
    """把一列同向标准化值排成 0-1 的秩，用于分层避免量纲影响。"""
    out = np.full(len(x), np.nan)
    ok = np.isfinite(x)
    if ok.sum() < 2:
        return out
    r = pd.Series(x[ok]).rank().to_numpy() - 1
    out[ok] = r / (len(r) - 1)
    return out


def winsor_z(x):
    """第 2、3 步：逐日截面 MAD 3 倍截尾 + z-score。"""
    T, S, F = x.shape
    out = np.full_like(x, np.nan)
    for t in range(T):
        for k in range(F):
            v = x[t, :, k].astype(float)
            ok = np.isfinite(v)
            if ok.sum() < MIN_XS:
                continue
            a = v[ok]
            med = np.median(a)
            mad = np.median(np.abs(a - med))
            lim = MAD_K * 1.4826 * mad if mad > 0 else 3 * a.std()
            a = np.clip(a, med - lim, med + lim)
            sd = a.std()
            if sd <= 0:
                continue
            row = out[t, :, k]
            row[ok] = (a - a.mean()) / sd
    return out


def ic_series(xz, fwd):
    T, S, F = xz.shape
    ic = np.full((T, F), np.nan)
    for t in range(T):
        y = fwd[t]
        ok = np.isfinite(y)
        if ok.sum() < MIN_XS:
            continue
        for k in range(F):
            v = xz[t, :, k]
            m = ok & np.isfinite(v)
            if m.sum() < MIN_XS:
                continue
            ic[t, k] = _spearman(v[m], y[m])
    return ic


def layer_returns(xz, fwd, n=5):
    """五分层：逐日按因子排序分 n 组，返回各层平均未来收益 (n,)。"""
    T, S, F = xz.shape
    acc = np.zeros((F, n)); cnt = np.zeros((F, n))
    for t in range(T):
        y = fwd[t]
        for k in range(F):
            v = xz[t, :, k]
            m = np.isfinite(v) & np.isfinite(y)
            if m.sum() < n * 2:
                continue
            idx = np.argsort(v[m])
            for g in range(n):
                sel = idx[g * len(idx) // n:(g + 1) * len(idx) // n]
                if len(sel) == 0:
                    continue
                acc[k, g] += y[m][sel].mean(); cnt[k, g] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        return acc / np.where(cnt > 0, cnt, np.nan)


def monotonic_score(layers):
    """分层单调性：五层均值是否按因子高低单调，取平均相邻差分方向一致比例。"""
    n = layers.shape[1]
    diffs = np.diff(layers, axis=1)
    valid = np.isfinite(diffs)
    if valid.sum() == 0:
        return np.nan
    sign = np.sign(diffs)
    pos_ratio = np.nanmean(sign > 0)
    return float(max(pos_ratio, 1 - pos_ratio))


def neutralize(xz, panel):
    """第 5 步：逐日截面回归取残差（行业哑变量 + 成交额对数）。逐因子各自取有效行，不要求全因子同时有效。"""
    T, S, F = xz.shape
    close, vol = panel["close"], panel["volume"]
    dv = np.log(np.where(close * vol > 0, close * vol, np.nan))
    sectors = sorted({SECTOR.get(s, "OTHER") for s in panel["symbols"]})
    base = np.zeros((S, len(sectors) - 1))
    for j, s in enumerate(panel["symbols"]):
        idx = sectors.index(SECTOR.get(s, "OTHER"))
        if idx > 0:
            base[j, idx - 1] = 1.0
    out = np.full_like(xz, np.nan)
    for t in range(T):
        d = dv[t]
        d = np.where(np.isfinite(d), d, np.nanmedian(d))
        dz = (d - d.mean()) / (d.std() + 1e-12)
        X = np.column_stack([np.ones(S), base, dz])
        for k in range(F):
            v = xz[t, :, k]
            m = np.isfinite(v)
            if m.sum() < X.shape[1] + 3:
                continue
            beta, *_ = np.linalg.lstsq(X[m], v[m], rcond=None)
            r = v[m] - X[m] @ beta
            sd = r.std()
            if sd > 0:
                out[t, m, k] = r / sd
    return out


def orthogonalize(xz, base_xz, ids, base_ids):
    """第 8 步：对已入库因子回归取残差；候选自身已在库里时，回归时排除自己。"""
    T, S, F = xz.shape
    B = base_xz.shape[2]
    out = np.full_like(xz, np.nan)
    keep = []
    for k, fid in enumerate(ids):
        cols = [b for b in range(B) if base_ids[b] != fid]
        keep.append(cols if cols else list(range(B)))
    for t in range(T):
        Xb = base_xz[t].reshape(S, B)
        for k in range(F):
            cols = keep[k]
            v = xz[t, :, k]
            m = np.isfinite(v) & np.isfinite(Xb[:, cols]).all(axis=1)
            if m.sum() < len(cols) + 5:
                continue
            X = np.column_stack([np.ones(m.sum()), Xb[m][:, cols]])
            beta, *_ = np.linalg.lstsq(X, v[m], rcond=None)
            r = v[m] - X @ beta
            sd = r.std()
            if sd > 0:
                out[t, m, k] = r / sd
    return out


def mean_corr(xz, min_n=MIN_XS):
    T, S, F = xz.shape
    acc = np.zeros((F, F)); cnt = np.zeros((F, F))
    for t in range(T):
        blk = xz[t]
        for i in range(F):
            for j in range(i + 1, F):
                m = np.isfinite(blk[:, i]) & np.isfinite(blk[:, j])
                if m.sum() < min_n:
                    continue
                if blk[m, i].std() == 0 or blk[m, j].std() == 0:
                    continue
                acc[i, j] += _spearman(blk[m, i], blk[m, j]); cnt[i, j] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        c = acc / np.where(cnt > 0, cnt, np.nan)
    c = np.where(np.isfinite(c), c, 0.0)
    return np.clip(c + c.T + np.eye(F), -1, 1)


def ic_stats(ic, mask=None):
    s = ic if mask is None else ic[mask]
    s = s[np.isfinite(s)]
    if len(s) < 30:
        return np.nan, np.nan, np.nan, 0
    m, sd = s.mean(), s.std(ddof=1)
    return float(m), float(m / sd) if sd > 0 else np.nan, float(m / (sd / np.sqrt(len(s)))) if sd > 0 else np.nan, len(s)


def grade(icn, tn, mono, stable, cov):
    if not np.isfinite(icn):
        return "E"
    a = abs(icn)
    if cov < COVER_MIN:
        return "D"
    if a >= 0.04 and abs(tn) >= 4 and mono >= 0.8 and stable >= 3:
        return "A"
    if a >= 0.025 and abs(tn) >= 3 and mono >= 0.6 and stable >= 2:
        return "B"
    if a >= 0.015 and abs(tn) >= 2:
        return "C"
    return "D"


def stable_count(ic, parts):
    """分段稳定性：每段 IC 符号与全样本符号一致的段数（NaN 段记不稳）。"""
    F = ic.shape[1]
    overall = np.array([np.nanmean(ic[:, k]) if np.isfinite(ic[:, k]).any() else np.nan for k in range(F)])
    seg = np.array([[np.nanmean(ic[p, k]) if np.isfinite(ic[p, k]).any() else np.nan for k in range(F)]
                    for p in parts])
    return (np.sign(seg) == np.sign(overall)[None, :]).sum(axis=0)


def main():
    cfg = cfgmod.load_config()
    syms = [w["symbol"].upper() for w in cfg.get("watchlist", [])
            if w["symbol"].upper() not in UNIVERSE_EXCLUDE]
    panel = build_full_panel(syms)
    ids = panel["ids"]
    F = len(ids)
    T, S, _ = panel["x"].shape
    print("宇宙 27 只：", len(panel["symbols"]), "天", T)

    raw = panel["x"]
    cov = np.isfinite(raw).sum(axis=(0, 1)) / (T * S)          # 第 1 步：覆盖度
    xz = winsor_z(raw)                                          # 第 2、3 步

    fwd = {h: forward_return(panel["close"], h) for h in HORIZONS}
    ic_raw = ic_series(xz, fwd[MAIN_H])                         # 第 4 步：IC
    decay = {h: np.nanmean(ic_series(xz, fwd[h]), axis=0) for h in HORIZONS}
    layers_raw = layer_returns(xz, fwd[MAIN_H])                 # 分层
    mono_raw = np.array([monotonic_score(layers_raw[k:k + 1]) for k in range(F)])

    parts = np.array_split(np.arange(T), 4)
    seg_raw = np.array([[np.nanmean(ic_raw[p, k]) for k in range(F)] for p in parts])
    stable_raw = stable_count(ic_raw, parts)

    old_idx = [ids.index(f"OLD{i}") for i in range(1, 9)]
    xz_neu = neutralize(xz, panel)                              # 第 5 步
    ic_neu = ic_series(xz_neu, fwd[MAIN_H])                     # 第 6 步：复检
    layers_neu = layer_returns(xz_neu, fwd[MAIN_H])
    mono_neu = np.array([monotonic_score(layers_neu[k:k + 1]) for k in range(F)])
    seg_neu = np.array([[np.nanmean(ic_neu[p, k]) for k in range(F)] for p in parts])
    stable_neu = stable_count(ic_neu, parts)

    corr = mean_corr(xz_neu)                                    # 第 7 步
    r = pd.DataFrame({"id": ids, "cov": cov,
                      "ic_raw": [ic_stats(ic_raw[:, k])[0] for k in range(F)],
                      "t_raw": [ic_stats(ic_raw[:, k])[2] for k in range(F)],
                      "mono_raw": mono_raw, "stable_raw": stable_raw,
                      "ic_neu": [ic_stats(ic_neu[:, k])[0] for k in range(F)],
                      "t_neu": [ic_stats(ic_neu[:, k])[2] for k in range(F)],
                      "mono_neu": mono_neu, "stable_neu": stable_neu})
    for h in HORIZONS:
        r[f"ic_h{h}"] = decay[h]
    for g in range(5):
        r[f"Q{g + 1}"] = layers_neu[:, g]
    r["spread"] = layers_neu[:, 4] - layers_neu[:, 0]
    r["grade"] = [grade(r.loc[i, "ic_neu"], r.loc[i, "t_neu"], r.loc[i, "mono_neu"],
                        r.loc[i, "stable_neu"], r.loc[i, "cov"]) for i in r.index]

    # 相关去重（按 |IC_neu| 保留）
    order = r.assign(a=r["ic_neu"].abs()).sort_values("a", ascending=False)
    chosen, dropped = [], []
    for _, row in order.iterrows():
        if not np.isfinite(row["ic_neu"]):
            continue
        i = ids.index(row["id"])
        clash = [c for c in chosen if abs(corr[i, ids.index(c)]) >= CORR_CUT]
        if clash:
            c = max(clash, key=lambda z: abs(corr[i, ids.index(z)]))
            dropped.append((row["id"], c, float(corr[i, ids.index(c)])))
        else:
            chosen.append(row["id"])

    old_ids = [f"OLD{i}" for i in range(1, 9)]
    xz_orth = orthogonalize(xz_neu, xz_neu[:, :, old_idx], ids, old_ids)
    ic_orth = ic_series(xz_orth, fwd[MAIN_H])                   # 第 8 步
    r["ic_orth"] = [ic_stats(ic_orth[:, k])[0] for k in range(F)]
    r["t_orth"] = [ic_stats(ic_orth[:, k])[2] for k in range(F)]
    seg_orth = np.array([[np.nanmean(ic_orth[p, k]) for k in range(F)] for p in parts])
    r["stable_orth"] = stable_count(ic_orth, parts)  # 第 9 步

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(cfgmod.ROOT_DIR) / "reports" / f"factor_pipeline_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    r.to_csv(out_dir / "pipeline.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(corr, index=ids, columns=ids).to_csv(out_dir / "corr.csv", encoding="utf-8-sig")
    meta = {"symbols": len(panel["symbols"]), "days": T,
            "start": str(panel["dates"][0].date()), "end": str(panel["dates"][-1].date()),
            "universe": "美股正股 27 只", "sector_source": "手工 GICS 近似",
            "size_proxy": "成交额对数（本地无市值）"}
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    g = r["grade"].value_counts().to_dict()
    lines = ["# 因子入库全流程", "",
             f"27 只美股正股，{T} 天（{meta['start']} → {meta['end']}），预测期 20 日。",
             "步骤：清洗→去极值(MAD3)→标准化(z)→IC/分层/衰减/分段→中性化→复检→相关去重→正交化→终检。",
             "中性化 = 行业哑变量 + 成交额对数（市值代理）。", "",
             f"## 分级：A {g.get('A',0)} / B {g.get('B',0)} / C {g.get('C',0)} / D {g.get('D',0)} / E {g.get('E',0)}", ""]
    for lv in ("A", "B", "C"):
        sub = r[r["grade"] == lv].sort_values("ic_neu", key=lambda s: s.abs(), ascending=False)
        if sub.empty:
            continue
        lines += [f"### {lv} 级（{len(sub)} 项）", "",
                  "| 因子 | 覆盖 | IC原 | IC中性 | t中性 | 分层Q1→Q5 | Q5-Q1 | 单调 | 分段 | 正交后IC |",
                  "|---|---:|---:|---:|---:|---|---:|---:|---:|---:|"]
        for _, x in sub.iterrows():
            q = " / ".join(f"{x[f'Q{i+1}']*100:+.1f}%" for i in range(5))
            lines.append(f"| `{x['id']}` | {x['cov']:.0%} | {x['ic_raw']:+.3f} | {x['ic_neu']:+.3f} | "
                         f"{x['t_neu']:+.2f} | {q} | {x['spread']*100:+.1f}% | {x['mono_neu']:.2f} | {int(x['stable_neu'])}/4 | {x['ic_orth']:+.3f} |")
        lines.append("")
    lines += ["## 衰减（原始因子 IC 均值，未中性化）", "", "| 因子 | 1日 | 5日 | 10日 | 20日 |", "|---|---:|---:|---:|---:|"]
    for _, x in r.sort_values("ic_neu", key=lambda s: s.abs(), ascending=False).head(15).iterrows():
        lines.append(f"| `{x['id']}` | {x.get('ic_h1', float('nan')):+.3f} | {x.get('ic_h5', float('nan')):+.3f} | "
                     f"{x.get('ic_h10', float('nan')):+.3f} | {x.get('ic_h20', float('nan')):+.3f} |")
    lines += ["", f"## 去重：保留 {len(chosen)} 项，剔除 {len(dropped)} 项", ""]
    for a, b, rr in dropped[:30]:
        lines.append(f"- `{a}` 与 `{b}` 重复（ρ {rr:+.2f}）")
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")

    print("分级:", g)
    print("A/B 名单:", ", ".join(r[r['grade'].isin(['A','B'])]['id'].tolist()))
    print("报告:", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
