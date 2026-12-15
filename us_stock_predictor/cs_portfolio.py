"""v2 组合层：把排序分变成可执行的仓位。

修三件 cs_model 没做的事：
1. 成本：按权重变动计双边费用（默认单边 10bp）
2. 只做多：分数前 20% 建多头，不做空
3. 风险配权：按 60 日波动倒数分配，单票封顶 30%

产物写 reports/cs_port_<时间戳>/。只读行情。
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as cfgmod
from .cross_section import build_panel, forward_return, _spearman, FACTOR_NAMES
from .cs_model import cross_section_label, _fit_ridge, _predict, TRAIN_WIN, MIN_TRAIN, STEP, HORIZON

TOP_FRAC = 0.20
FEE_ONEWAY = 0.0010     # 10bp 单边
CAP = 0.30              # 单票上限（与 kelly_conf5 一致）
VOL_WIN = 60


def _vol(close, s, win=VOL_WIN):
    """截至 s 的日收益波动（不含 s 当日）。"""
    lo = max(1, s - win)
    seg = close[lo:s + 1]
    with np.errstate(invalid="ignore", divide="ignore"):
        r = seg[1:] / seg[:-1] - 1.0
    return np.nanstd(r, axis=0, ddof=1)


def _cap_weights(w, cap=CAP):
    """按上限迭代截断并归一。"""
    w = np.clip(w, 0, None)
    if w.sum() <= 0:
        return w
    w = w / w.sum()
    for _ in range(50):
        over = w > cap
        if not over.any():
            break
        w[over] = cap
        free = ~over
        rest = 1.0 - cap * over.sum()
        if free.sum() == 0 or rest <= 0:
            break
        w[free] = w[free] / w[free].sum() * rest
    return w


def run(symbols=None, horizon=HORIZON, top_frac=TOP_FRAC, fee=FEE_ONEWAY, cap=CAP):
    panel = build_panel(symbols, horizon)
    close, factors = panel["close"], panel["factors"]
    fwd = forward_return(close, horizon)
    label = cross_section_label(fwd)
    T, S, F = factors.shape

    w_prev = np.zeros(S)
    rows = []
    for s in range(max(MIN_TRAIN, TRAIN_WIN), T - horizon, STEP):
        tr_lo, tr_hi = max(0, s - TRAIN_WIN), s - horizon
        Xs, ys = [], []
        for t in range(tr_lo, tr_hi):
            m = np.isfinite(factors[t]).all(axis=1) & np.isfinite(label[t])
            if m.sum() < 8:
                continue
            Xs.append(factors[t][m]); ys.append(label[t][m])
        if not Xs:
            continue
        X = np.vstack(Xs); y = np.concatenate(ys)
        if len(y) < MIN_TRAIN:
            continue
        model = _fit_ridge(X, y)

        m_s = np.isfinite(factors[s]).all(axis=1)
        if m_s.sum() < 8:
            continue
        score = _predict(model, factors[s][m_s])
        idx = np.flatnonzero(m_s)
        k = max(1, int(round(len(idx) * top_frac)))
        pick = idx[np.argsort(-score)[:k]]

        vol = _vol(close, s)
        inv = np.zeros(S)
        v = vol[pick]
        v[~np.isfinite(v) | (v <= 0)] = np.nan
        inv[pick] = 1.0 / v
        inv[~np.isfinite(inv)] = 0
        w = _cap_weights(inv, cap)

        ret_next = close[s + horizon] / close[s] - 1.0
        gross = float(np.nansum(w * np.nan_to_num(ret_next)))
        bench = float(np.nanmean(ret_next[idx]))
        turn = float(np.abs(w - w_prev).sum())          # 双边合计
        cost = turn * fee
        net = gross - cost

        rows.append({"date": str(panel["dates"][s].date()),
                     "n": int(m_s.sum()), "k": k,
                     "rank_ic": _spearman(score, fwd[s][idx]),
                     "gross": gross, "cost": cost, "net": net, "bench": bench,
                     "turnover": turn,
                     "weight_max": float(w.max()),
                     "holdings": ",".join(panel["symbols"][i] for i in np.flatnonzero(w > 0))})
        w_prev = w

    if not rows:
        raise ValueError("无可评估区块")
    df = pd.DataFrame(rows)
    per_year = 252.0 / STEP
    eq = np.cumprod(1 + df["net"].to_numpy())
    eq_g = np.cumprod(1 + df["gross"].to_numpy())
    eq_b = np.cumprod(1 + df["bench"].to_numpy())

    def st(e, r):
        ann = e[-1] ** (per_year / len(r)) - 1
        vol = r.std(ddof=1) * np.sqrt(per_year)
        sharpe = ann / vol if vol > 0 else np.nan
        dd = float((e / np.maximum.accumulate(e) - 1).min())
        return {"annual": float(ann), "vol": float(vol), "sharpe": float(sharpe), "maxdd": dd}

    summary = {
        "blocks": len(df), "start": df["date"].iloc[0], "end": df["date"].iloc[-1],
        "rank_ic_mean": float(df["rank_ic"].mean()),
        "rank_ic_ir": float(df["rank_ic"].mean() / df["rank_ic"].std(ddof=1)),
        "fee_oneway": fee, "cap": cap, "top_frac": top_frac,
        "gross": st(eq_g, df["gross"].to_numpy()),
        "net": st(eq, df["net"].to_numpy()),
        "bench": st(eq_b, df["bench"].to_numpy()),
        "turnover_avg": float(df["turnover"].mean()),
        "cost_avg": float(df["cost"].mean()),
        "weight_max_avg": float(df["weight_max"].mean()),
    }
    return panel, df, summary


def write_report(panel, df, summary, out_dir=None):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(out_dir or (cfgmod.ROOT_DIR / "reports" / f"cs_port_{stamp}"))
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "blocks.csv", index=False, encoding="utf-8-sig")
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    s = summary
    lines = [
        "# 组合层：多头 + 风险配权 + 成本", "",
        f"{s['blocks']} 个区块，{s['start']} → {s['end']}；单边费率 {s['fee_oneway']*10000:.0f}bp，"
        f"单票上限 {s['cap']*100:.0f}%，多头取前 {s['top_frac']*100:.0f}%。", "",
        "## 表现", "",
        "| 口径 | 年化 | 波动 | 夏普 | 最大回撤 |", "|---|---:|---:|---:|---:|",
        f"| 毛收益（不计成本） | {s['gross']['annual']:+.2%} | {s['gross']['vol']:.2%} | {s['gross']['sharpe']:+.2f} | {s['gross']['maxdd']:.2%} |",
        f"| **净收益（计成本）** | **{s['net']['annual']:+.2%}** | **{s['net']['vol']:.2%}** | **{s['net']['sharpe']:+.2f}** | **{s['net']['maxdd']:.2%}** |",
        f"| 等权基准 | {s['bench']['annual']:+.2%} | {s['bench']['vol']:.2%} | {s['bench']['sharpe']:+.2f} | {s['bench']['maxdd']:.2%} |", "",
        f"平均换手（双边合计）{s['turnover_avg']:.2f}，平均成本 {s['cost_avg']*100:.2f}%/区块，"
        f"最大单票权重均值 {s['weight_max_avg']:.1%}。", "",
        f"RankIC 均值 {s['rank_ic_mean']:+.4f}，ICIR {s['rank_ic_ir']:+.3f}。", "",
        "注：区块间不重叠（每 20 日一调），但组合权重按上一期目标比较，未模拟漂移，成本略偏保守。",
    ]
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return out_dir


def main():
    panel, df, summary = run()
    out = write_report(panel, df, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("报告:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
