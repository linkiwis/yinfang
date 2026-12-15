"""10 因子激进组合：滚动 IC 加权合成、只做多、集中持仓、按换手计成本。

风格激进 = 持仓集中（前 25%）+ 等权（不做波动缩放）+ 20 日满仓换手。
底线 = 最大回撤不得差于 −25%。
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as cfgmod
from .cross_section import forward_return, MIN_XS
from .cs_screen import build_full_panel, UNIVERSE_EXCLUDE
from .factor_pipeline import winsor_z, ic_series

# 10 项：按分类档案挑的，去掉了互相重复的和低等级的
COMBO = [
    "OLD8",            # 52周位置（区间/反转）  -0.046
    "dist_upfr_60",    # 60日上涨天数占比      -0.035
    "ch_brk_78",       # 78日通道突破          -0.040
    "finta_ppo",       # PPO                   -0.041
    "academic_hml",    # 252日收益负z          +0.038
    "academic_bab",    # 低beta                -0.030
    "vol_rvup_20",     # 上行波动              +0.033
    "qlib158_klen",    # 振幅                  +0.027
    "lib_cr_60",       # 60日CR能量            -0.026
    "dist_amax_90",    # 90日最高点距今        -0.031
]

TRAIN_WIN = 252
STEP = 20
FEE = 0.0010
TOP_FRAC = 0.25        # 激进：只拿前 25%
WARMUP = 280


def block_weights(xz, fwd, ids, t, train_win=TRAIN_WIN, mode="ic", custom=None):
    """返回 (F,) 权重。custom 模式直接用用户权重（按 |w| 归一），不做滚动估计。"""
    if mode == "custom" and custom is not None:
        w = np.asarray(custom, dtype=float)
        if not np.isfinite(w).all():
            w = np.where(np.isfinite(w), w, 0.0)
        s_abs = np.abs(w).sum()
        return w / s_abs if s_abs > 0 else np.ones(len(ids)) / len(ids)
    lo = max(0, t - train_win - STEP)
    hi = max(1, t - STEP)
    ic = ic_series(xz[lo:hi], fwd[lo:hi])
    w = np.nanmean(ic, axis=0)
    w = np.where(np.isfinite(w), w, 0.0)
    if np.abs(w).sum() <= 0:
        return np.ones(len(ids)) / len(ids)
    if mode == "sign":
        return np.sign(w) / len(ids)
    return w / np.abs(w).sum()


def run(panel, xz, ids, top_frac=TOP_FRAC, label="", mode="ic", step=STEP, fee=FEE, custom=None):
    close = panel["close"]
    T, S = close.shape
    fwd = forward_return(close, STEP)
    ret = np.full_like(close, np.nan)
    ret[1:] = close[1:] / close[:-1] - 1.0

    K = max(1, min(S, int(round(S * top_frac))))
    prev_w = np.zeros(S)
    daily = np.full(T, np.nan)
    blocks = []
    # 末尾到期日也要落块：若数据末日正好是换仓日，先生成一条待生效仓；
    # 下一交易日行情到了再变成 1/N。旧循环 range(WARMUP, T - 1, step)
    # 会把这根到期日排除，导致进度 5/5 时报告仍停在上一期。
    for t in range(WARMUP, T, step):
        w_f = block_weights(xz, fwd, ids, t, mode=mode, custom=custom)
        score = np.nansum(xz[t] * w_f[None, :], axis=1)
        score = np.where(np.isfinite(xz[t]).any(axis=1), score, np.nan)
        ok = np.isfinite(score)
        if ok.sum() < K:
            continue
        top = np.argsort(-score[ok])[:K]
        idx = np.where(ok)[0][top]
        w = np.zeros(S); w[idx] = 1.0 / K
        turn = np.abs(w - prev_w).sum() * fee
        prev_w = w
        # 未来函数修正：t 日收盘价就是本期建仓价，收益必须从 t+1 开始计；
        # t 日不是“信号日”，而是本期收盘换仓日。
        seg = slice(t + 1, min(t + 1 + step, T))
        r = np.nansum(np.where(np.isfinite(ret[seg]), ret[seg], 0.0) * w[None, :], axis=1)
        if len(r):
            r[0] -= turn
        daily[seg] = r
        # 因子贡献：把持仓股的打分质量按因子拆开（Σ w_f·z_fi / Σ score_i），乘区块收益 = 该因子贡献
        denom = float(np.sum(score[idx]))
        if abs(denom) > 1e-12:
            shares = {ids[j]: float(np.nansum(w_f[j] * xz[t][idx, j]) / denom) for j in range(len(ids))}
        else:
            shares = {fid: 0.0 for fid in ids}
        blocks.append({"start": str(panel["dates"][t].date()), "turnover": round(float(turn / fee), 2),
                       "holdings": [panel["symbols"][i] for i in idx],
                       "score_mean": float(np.mean(score[idx])),
                       "ret": float(np.nansum(r)) if len(r) else 0.0,
                       "pending": bool(len(r) == 0),
                       "held_days": int(len(r)),
                       "contrib": {k: round(float(v), 4) for k, v in shares.items()},
                       "weights": {ids[j]: round(float(w_f[j]), 4) for j in range(len(ids))}})
    return daily, blocks, K


def metrics(daily):
    d = daily[np.isfinite(daily)]
    if len(d) < 30:
        return {}
    eq = np.cumprod(1 + d)
    total = eq[-1] - 1
    ann = (1 + total) ** (252 / len(d)) - 1
    vol = d.std(ddof=1) * np.sqrt(252)
    sharpe = (d.mean() / d.std(ddof=1)) * np.sqrt(252) if d.std(ddof=1) > 0 else np.nan
    peak = np.maximum.accumulate(eq)
    dd = (eq / peak - 1).min()
    return {"days": int(len(d)), "total": float(total), "annual": float(ann), "vol": float(vol),
            "sharpe": float(sharpe), "maxdd": float(dd), "win": float((d > 0).mean())}


def bench_daily(panel):
    close = panel["close"]
    n_days, n_syms = close.shape
    if n_days < 2:
        return np.full(n_days, np.nan)
    ret = close[1:] / close[:-1] - 1.0
    return np.concatenate([np.full(1, np.nan), np.nanmean(ret, axis=1)])


def main():
    cfg = cfgmod.load_config()
    syms = [w["symbol"].upper() for w in cfg.get("watchlist", [])
            if w["symbol"].upper() not in UNIVERSE_EXCLUDE]
    panel = build_full_panel(syms, ids=COMBO)
    ids = panel["ids"]
    xz = winsor_z(panel["x"])
    daily, blocks, K = run(panel, xz, ids, mode="ic")
    daily_s, _, _ = run(panel, xz, ids, mode="sign")
    m = metrics(daily)
    ms = metrics(daily_s)
    bench = bench_daily(panel)
    if len(daily) and np.isfinite(daily).any():
        mask = np.isfinite(daily)
        mb = metrics(bench[mask])
    else:
        mb = metrics(bench)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(cfgmod.ROOT_DIR) / "reports" / f"combo10_{stamp}"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(blocks).to_csv(out / "blocks.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({"date": panel["dates"], "port": daily}).to_csv(out / "daily.csv", index=False, encoding="utf-8-sig")
    (out / "summary.json").write_text(json.dumps({"combo": ids, "top_k": K, "port": m, "port_sign": ms, "bench": mb},
                                                 ensure_ascii=False, indent=2), encoding="utf-8")

    passed = m.get("maxdd", -1) > -0.25
    lines = ["# 10 因子激进组合", "",
             f"因子：{', '.join(ids)}",
             f"持仓：前 {TOP_FRAC:.0%}（{K} 只）、等权、每 {STEP} 日换仓、单边成本 {FEE*1e4:.0f}bp。",
             "权重：滚动 252 日 IC 均值（只用已成熟数据），带符号。", "",
             "| 口径 | 年化 | 波动 | 夏普 | 最大回撤 | 胜率 |", "|---|---:|---:|---:|---:|---:|",
             f"| 组合（IC 加权） | {m['annual']:+.2%} | {m['vol']:.2%} | {m['sharpe']:.2f} | {m['maxdd']:.1%} | {m['win']:.1%} |",
             f"| 组合（仅方向等权） | {ms['annual']:+.2%} | {ms['vol']:.2%} | {ms['sharpe']:.2f} | {ms['maxdd']:.1%} | {ms['win']:.1%} |",
             f"| 等权基准（同区间） | {mb['annual']:+.2%} | {mb['vol']:.2%} | {mb['sharpe']:.2f} | {mb['maxdd']:.1%} | {mb['win']:.1%} |",
             "", f"底线检查：最大回撤 {m['maxdd']:.1%}，要求优于 −25% → {'通过' if passed else '不通过'}", ""]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print("K =", K, "区块", len(blocks))
    print({k: round(v, 4) for k, v in m.items()})
    print("基准:", {k: round(v, 4) for k, v in mb.items()})
    print("通过:", passed, "报告:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
