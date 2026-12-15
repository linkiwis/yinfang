"""53 项因子的截面筛选：可用性、单因子 RankIC、相关性去重。

输出一份"代表集"：去掉算不出的、去掉互相高度重复的，剩下的才值得进排序器。
产物写 reports/cs_screen_<时间戳>/。
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as cfgmod
from . import datastore, corporate_actions, indicators, backtest, factor_runtime
from .cross_section import forward_return, _spearman, FACTOR_NAMES, MIN_XS

HORIZON = 20
CORR_CUT = 0.70         # 高于此值判为重复
COVER_MIN = 0.60        # 有效格占比低于此值，先淘汰

# 截面必须同资产、同时段、同币种。这些不是美股正股，混进来会把振幅类因子带偏。
UNIVERSE_EXCLUDE = {"QQQ", "SOXL", "EWY", "BNO", "BTC", "MUU"}

# 板块分组：tech = 大盘科技+通讯（含 AMZN、TSLA，市场口径常归科技）
#           tech_strict = 严格 GICS 信息技术 + 通讯服务
GROUPS = {
    "tech": ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "ORCL", "TSM", "SONY"],
    "tech_strict": ["AAPL", "MSFT", "NVDA", "GOOGL", "META", "ORCL", "TSM", "SONY"],
}


def build_full_panel(symbols=None, horizon=HORIZON, ids=None, end_date=None):
    """对齐 OHLCV → old(8 维) → 53 项特征矩阵。

    end_date 非空时，先在原始日 K 上截到该交易日（含），再做公司行动与指标；
    这样短窗口回测/搜索不会读到截止日之后的行情，也不会用之后的拆分事件反向调整价格。
    """
    cfg = cfgmod.load_config()
    if symbols is None:
        symbols = [w["symbol"].upper() for w in cfg.get("watchlist", [])]
    mcfg = cfg.get("model", {})
    ids = list(ids or factor_runtime.supported_ids())
    end = pd.Timestamp(end_date).normalize() if end_date is not None and str(end_date).strip() else None

    raw_frames, old_frames, dates = {}, {}, set()
    for sym in symbols:
        raw = datastore.load_kline(sym)
        if raw is None or raw.empty:
            continue
        if end is not None:
            raw = raw[pd.to_datetime(raw["date"]) <= end].reset_index(drop=True)
            if raw.empty:
                continue
        adj = corporate_actions.apply_adjustments(raw.copy(), sym, as_of=end)
        adj["date"] = pd.to_datetime(adj["date"])
        dfi = indicators.add_indicators(adj, mcfg)
        raw_frames[sym] = dfi.set_index("date")
        old_frames[sym] = pd.DataFrame(backtest.factor_matrix(dfi), index=dfi["date"])
        dates |= set(dfi["date"])
    idx = pd.DatetimeIndex(sorted(dates))
    syms = sorted(raw_frames)
    panel = {k: np.full((len(idx), len(syms)), np.nan) for k in ("open", "high", "low", "close", "volume")}
    if all("amount" in raw_frames[s].columns for s in syms):
        panel["amount"] = np.full((len(idx), len(syms)), np.nan)
    old = np.full((len(idx), len(syms), 8), np.nan)
    for j, s in enumerate(syms):
        f = raw_frames[s].reindex(idx)
        for k in panel:
            panel[k][:, j] = f[k].to_numpy(float)
        old[:, j, :] = old_frames[s].reindex(idx).to_numpy(float)
    x = factor_runtime.features(panel, old, ids)
    return {"dates": idx, "symbols": syms, "close": panel["close"],
            "volume": panel["volume"], "x": x, "ids": ids}


def factor_ic(panel, fwd):
    """逐日截面 RankIC，返回 (T,F)。"""
    x, T, S, F = panel["x"], panel["x"].shape[0], panel["x"].shape[1], panel["x"].shape[2]
    ic = np.full((T, F), np.nan)
    for t in range(T):
        y = fwd[t]
        ok = np.isfinite(y)
        if ok.sum() < MIN_XS:
            continue
        for k in range(F):
            col = x[t, :, k]
            m = ok & np.isfinite(col)
            if m.sum() < MIN_XS:
                continue
            if np.nanstd(col[m]) == 0:
                continue
            ic[t, k] = _spearman(col[m], y[m])
    return ic


def mean_corr(x, min_n=MIN_XS):
    """同日截面相关均值（成对有效计数不同，按对累计）。"""
    T, S, F = x.shape
    acc = np.zeros((F, F)); cnt = np.zeros((F, F))
    for t in range(T):
        blk = x[t]
        okc = np.isfinite(blk)
        if okc.sum(axis=0).max() < min_n:
            continue
        for i in range(F):
            for j in range(i + 1, F):
                m = okc[:, i] & okc[:, j]
                if m.sum() < min_n:
                    continue
                a, b = blk[m, i], blk[m, j]
                if np.std(a) == 0 or np.std(b) == 0:
                    continue
                acc[i, j] += _spearman(a, b); cnt[i, j] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        c = acc / np.where(cnt > 0, cnt, np.nan)
        c = np.where(np.isfinite(c), c, 0.0)
    c = c + c.T + np.diag(np.ones(F))
    return np.clip(c, -1, 1), cnt


def screen(panel, fwd):
    T, S, F = panel["x"].shape
    ids = panel["ids"]
    coverage = np.isfinite(panel["x"]).sum(axis=(0, 1)) / (T * S)
    ic = factor_ic(panel, fwd)
    stats = []
    for k, fid in enumerate(ids):
        s = ic[:, k]; s = s[np.isfinite(s)]
        if len(s) < 30:
            stats.append({"id": fid, "cov": coverage[k], "n": len(s),
                          "ic": np.nan, "ir": np.nan, "t": np.nan})
            continue
        mean, std = s.mean(), s.std(ddof=1)
        stats.append({"id": fid, "cov": coverage[k], "n": len(s), "ic": float(mean),
                      "ir": float(mean / std) if std > 0 else np.nan,
                      "t": float(mean / (std / np.sqrt(len(s)))) if std > 0 else np.nan})
    df = pd.DataFrame(stats)
    corr, cnt = mean_corr(panel["x"])
    return df, corr, cnt, ic


def greedy_pick(df, corr, cut=CORR_CUT, cover_min=COVER_MIN):
    """按 |IC| 从大到小挑，相关性高于 cut 的丢弃。"""
    ids = list(df["id"])
    cand = df[(df["ic"].notna()) & (df["cov"] >= cover_min)].copy()
    cand["abs_ic"] = cand["ic"].abs()
    cand = cand.sort_values("abs_ic", ascending=False)
    chosen, dropped = [], []
    for _, r in cand.iterrows():
        i = ids.index(r["id"])
        if all(abs(corr[i, ids.index(c)]) < cut for c in chosen):
            chosen.append(r["id"])
        else:
            hit = max(chosen, key=lambda c: abs(corr[i, ids.index(c)]))
            dropped.append((r["id"], hit, float(corr[i, ids.index(hit)])))
    return chosen, dropped


def write_report(df, chosen, dropped, corr, cnt, out_dir=None, meta=None):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(out_dir or (cfgmod.ROOT_DIR / "reports" / f"cs_screen_{stamp}"))
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "screen.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(corr, index=df["id"], columns=df["id"]).to_csv(out_dir / "corr53.csv", encoding="utf-8-sig")
    (out_dir / "meta.json").write_text(json.dumps(meta or {}, ensure_ascii=False, indent=2), encoding="utf-8")

    live = df[(df["ic"].notna()) & (df["cov"] >= COVER_MIN)].sort_values("ic", key=lambda s: s.abs(), ascending=False)
    lines = ["# 53 项因子筛选", "",
             f"标的 {meta['symbols']} 只，交易日 {meta['days']} 天，预测期 {HORIZON} 日。",
             f"覆盖门槛 {COVER_MIN:.0%}，去重阈值 |ρ| ≥ {CORR_CUT}。", "",
             f"## 可用 {len(live)} / {len(df)} 项", "",
             "## 单因子 RankIC（按 |IC| 排序）", "",
             "| 因子 | 覆盖 | IC 均值 | ICIR | t 值 | 有效截面 |", "|---|---:|---:|---:|---:|---:|"]
    for _, r in live.head(30).iterrows():
        lines.append(f"| {r['id']} | {r['cov']:.0%} | {r['ic']:+.4f} | {r['ir']:+.3f} | {r['t']:+.2f} | {int(r['n'])} |")
    lines += ["", f"## 代表集（{len(chosen)} 项，互相 |ρ| < {CORR_CUT}）", ""]
    for c in chosen:
        r = df[df["id"] == c].iloc[0]
        lines.append(f"- `{c}`　IC {r['ic']:+.4f}　ICIR {r['ir']:+.3f}　覆盖 {r['cov']:.0%}")
    lines += ["", f"## 被去重 {len(dropped)} 项（与代表重复）", "", "| 因子 | 被谁代表 | ρ |", "|---|---|---:|"]
    for a, b, r in dropped[:40]:
        lines.append(f"| `{a}` | `{b}` | {r:+.2f} |")
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return out_dir


def main():
    group = (sys.argv[1] if len(sys.argv) > 1 else "stocks").lower()
    cfg = cfgmod.load_config()
    if group in GROUPS:
        syms = GROUPS[group]
        label = {"tech": "科技+通讯 10 只", "tech_strict": "严格 IT+通讯 8 只"}[group]
    else:
        syms = [w["symbol"].upper() for w in cfg.get("watchlist", [])
                if w["symbol"].upper() not in UNIVERSE_EXCLUDE]
        label = "美股正股（剔 QQQ/SOXL/EWY/BNO/BTC/MUU）"
    panel = build_full_panel(syms)
    fwd = forward_return(panel["close"], HORIZON)
    df, corr, cnt, ic = screen(panel, fwd)
    chosen, dropped = greedy_pick(df, corr)
    meta = {"symbols": len(panel["symbols"]), "days": len(panel["dates"]),
            "start": str(panel["dates"][0].date()), "end": str(panel["dates"][-1].date()),
            "universe": label, "members": panel["symbols"]}
    out = write_report(df, chosen, dropped, corr, cnt, meta=meta)
    print("宇宙:", label, "->", len(panel["symbols"]), "只:", ",".join(panel["symbols"]))
    print("可用:", int(df["ic"].notna().sum()), "/", len(df))
    print("代表集(%d):" % len(chosen), ", ".join(chosen))
    print("报告:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
