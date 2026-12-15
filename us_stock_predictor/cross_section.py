"""截面评估层：把"单票 20 日涨跌"换成"同日 33 只的相对强弱"。

这是 v2 的第一块地基，替代原系统的方向命中率评估。
只读本地行情，不写 data/ 业务分区，产物落到 reports/cs_eval_<时间戳>/。

指标口径：
- RankIC：同一交易日、同一批标的，因子值排序 与 未来 h 日收益排序 的 Spearman 相关
- ICIR：IC 均值 / IC 标准差
- 分层：按因子值分 5 层，看每层平均未来收益是否单调
- 相关矩阵：同一天截面相关的均值，用来找"同一个信号的两种写法"
"""
from __future__ import annotations

import io
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as cfgmod
from . import datastore, corporate_actions, indicators
from . import backtest

FACTOR_NAMES = ["均线趋势", "MACD", "RSI(14)", "KDJ", "布林位置", "动量(20/60日)", "量价配合", "52周位置"]
MIN_XS = 8          # 一天至少这么多个标的才算一次截面
HORIZON = 20


def build_panel(symbols=None, horizon=HORIZON, cfg=None):
    """读本地行情 → 复权 → 指标 → 8 因子，对齐成 (T,S) 与 (T,S,8)。"""
    cfg = cfg or cfgmod.load_config()
    if symbols is None:
        symbols = [w["symbol"].upper() for w in cfg.get("watchlist", [])]
    mcfg = cfg.get("model", {})
    frames = {}
    for sym in symbols:
        raw = datastore.load_kline(sym)
        if raw is None or raw.empty:
            continue
        adj = corporate_actions.apply_adjustments(raw.copy(), sym)
        adj["date"] = pd.to_datetime(adj["date"])
        dfi = indicators.add_indicators(adj, mcfg)
        x = backtest.factor_matrix(dfi)
        frames[sym] = pd.DataFrame(x, columns=FACTOR_NAMES, index=dfi["date"].to_numpy())
        frames[sym]["close"] = dfi["close"].to_numpy()
    if len(frames) < MIN_XS:
        raise ValueError(f"可用标的不足 {MIN_XS} 只，无法做截面评估")
    dates = sorted(set().union(*[set(f.index) for f in frames.values()]))
    idx = pd.DatetimeIndex(dates)
    syms = sorted(frames)
    close = np.full((len(idx), len(syms)), np.nan)
    factors = np.full((len(idx), len(syms), len(FACTOR_NAMES)), np.nan)
    for j, s in enumerate(syms):
        f = frames[s].reindex(idx)
        close[:, j] = f["close"].to_numpy(float)
        factors[:, j, :] = f[FACTOR_NAMES].to_numpy(float)
    return {"dates": idx, "symbols": syms, "close": close, "factors": factors, "horizon": horizon}


def forward_return(close, horizon):
    """未来 h 日收益（不含当日），末尾 h 行为 NaN。"""
    fwd = np.full_like(close, np.nan)
    fwd[:-horizon] = close[horizon:] / close[:-horizon] - 1.0
    return fwd


def _spearman(a, b):
    """无 scipy 依赖的 Spearman：秩相关。"""
    ra = pd.Series(a).rank().to_numpy(float)
    rb = pd.Series(b).rank().to_numpy(float)
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    den = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / den) if den > 0 else np.nan


def rank_ic(factors, fwd):
    """逐日截面 RankIC，返回 (T,F)。"""
    T, S, F = factors.shape
    ic = np.full((T, F), np.nan)
    for t in range(T):
        y = fwd[t]
        ok_y = np.isfinite(y)
        if ok_y.sum() < MIN_XS:
            continue
        for k in range(F):
            x = factors[t, :, k]
            m = ok_y & np.isfinite(x)
            if m.sum() < MIN_XS:
                continue
            ic[t, k] = _spearman(x[m], y[m])
    return ic


def ic_stats(ic):
    """把 IC 序列折成可用指标。"""
    out = []
    for k in range(ic.shape[1]):
        s = ic[:, k]
        s = s[np.isfinite(s)]
        if len(s) < 20:
            out.append({"name": FACTOR_NAMES[k], "n": len(s), "ic_mean": np.nan})
            continue
        mean, std = float(s.mean()), float(s.std(ddof=1))
        t = mean / (std / np.sqrt(len(s))) if std > 0 else np.nan
        out.append({"name": FACTOR_NAMES[k], "n": len(s), "ic_mean": mean, "ic_std": std,
                    "ic_ir": mean / std if std > 0 else np.nan, "t": float(t),
                    "pos_ratio": float((s > 0).mean())})
    return pd.DataFrame(out)


def layered(factors, fwd, q=5):
    """逐日按因子值分 q 层，返回各层平均未来收益与首尾差。"""
    T, S, F = factors.shape
    rows = []
    for k in range(F):
        buckets = np.full((T, q), np.nan)
        for t in range(T):
            x, y = factors[t, :, k], fwd[t]
            m = np.isfinite(x) & np.isfinite(y)
            if m.sum() < q * 2:
                continue
            xv, yv = x[m], y[m]
            order = np.argsort(np.argsort(xv))  # 0..n-1 的名次
            b = np.minimum((order * q) // len(xv), q - 1)
            for g in range(q):
                sel = b == g
                if sel.any():
                    buckets[t, g] = yv[sel].mean()
        with np.errstate(invalid="ignore"):
            avg = np.nanmean(buckets, axis=0)
            spread = np.nanmean(buckets[:, -1] - buckets[:, 0])
        rows.append({"name": FACTOR_NAMES[k],
                     "Q1": avg[0], "Q2": avg[1], "Q3": avg[2], "Q4": avg[3], "Q5": avg[q - 1],
                     "Q5-Q1": spread,
                     "monotonic": bool(np.all(np.diff(avg) > 0)),
                     "days": int(np.isfinite(buckets).all(axis=1).sum())})
    return pd.DataFrame(rows)


def corr_matrix(factors):
    """同日截面相关的均值矩阵 (F,F)。"""
    T, S, F = factors.shape
    acc = np.zeros((F, F))
    n = 0
    for t in range(T):
        block = factors[t]
        ok = np.isfinite(block).all(axis=1)
        if ok.sum() < MIN_XS:
            continue
        c = pd.DataFrame(block[ok]).corr(method="spearman").to_numpy()
        acc += c
        n += 1
    return acc / n if n else acc


def evaluate(symbols=None, horizon=HORIZON, cfg=None):
    panel = build_panel(symbols, horizon, cfg)
    fwd = forward_return(panel["close"], horizon)
    ic = rank_ic(panel["factors"], fwd)
    return {"panel": panel, "fwd": fwd, "ic": ic,
            "stats": ic_stats(ic), "layers": layered(panel["factors"], fwd),
            "corr": corr_matrix(panel["factors"])}


def write_report(result, out_dir=None):
    """落盘：ic.csv / layers.csv / corr.csv / report.md。"""
    panel = result["panel"]
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(out_dir or (cfgmod.ROOT_DIR / "reports" / f"cs_eval_{stamp}"))
    out_dir.mkdir(parents=True, exist_ok=True)
    result["stats"].to_csv(out_dir / "ic.csv", index=False, encoding="utf-8-sig")
    result["layers"].to_csv(out_dir / "layers.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(result["corr"], index=FACTOR_NAMES, columns=FACTOR_NAMES).to_csv(
        out_dir / "corr.csv", encoding="utf-8-sig")
    d0, d1 = panel["dates"][0].date(), panel["dates"][-1].date()
    meta = {"symbols": len(panel["symbols"]), "days": len(panel["dates"]),
            "start": str(d0), "end": str(d1), "horizon": panel["horizon"]}
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [f"# 截面评估 · {d0} → {d1}", "",
             f"标的 {meta['symbols']} 只，交易日 {meta['days']} 天，预测期 {meta['horizon']} 日。", "",
             "## RankIC", "",
             "| 因子 | 有效截面 | IC 均值 | IC 标准差 | ICIR | t 值 | IC>0 占比 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for _, r in result["stats"].iterrows():
        if not np.isfinite(r.get("ic_mean", np.nan)):
            lines.append(f"| {r['name']} | {int(r['n'])} | 不足 | | | | |")
            continue
        lines.append(f"| {r['name']} | {int(r['n'])} | {r['ic_mean']:+.4f} | {r['ic_std']:.4f} | "
                     f"{r['ic_ir']:+.3f} | {r['t']:+.2f} | {r['pos_ratio']:.2%} |")
    lines += ["", "## 分层（未来收益均值）", "",
              "| 因子 | Q1 | Q2 | Q3 | Q4 | Q5 | Q5-Q1 | 单调 |", "|---|---:|---:|---:|---:|---:|---:|:--:|"]
    for _, r in result["layers"].iterrows():
        lines.append(f"| {r['name']} | {r['Q1']:+.2%} | {r['Q2']:+.2%} | {r['Q3']:+.2%} | "
                     f"{r['Q4']:+.2%} | {r['Q5']:+.2%} | {r['Q5-Q1']:+.2%} | {'是' if r['monotonic'] else '否'} |")
    corr = result["corr"]
    lines += ["", "## 相关（同日截面相关均值）", "", "| | " + " | ".join(FACTOR_NAMES) + " |",
              "|---|" + "---:|" * len(FACTOR_NAMES)]
    for i, nm in enumerate(FACTOR_NAMES):
        lines.append(f"| {nm} | " + " | ".join(f"{corr[i, j]:+.2f}" for j in range(len(FACTOR_NAMES))) + " |")
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return out_dir


def main():
    res = evaluate()
    out = write_report(res)
    pd.set_option("display.width", 160)
    print(res["stats"].to_string(index=False))
    print("报告:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
