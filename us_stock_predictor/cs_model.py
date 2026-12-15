"""v2 预测层：截面排序，替代原「21 个分类器 + 逐日选模」。

与旧版的区别：
1. 标签：未来 20 日收益的**同日截面分位**（0–1），不是涨跌 0/1
2. 模型：单一岭回归排序器，权重固定；没有 best、没有逐日换模型
3. 输出：排序分（不是假装校准过的概率）
4. 组合：按分数分位建多空/多头组合，等权，单票封顶
5. 评估：样本外 RankIC + 换手后收益 + 夏普 + 回撤，对照等权基准

全部本地计算，只读行情，产物写 reports/cs_model_<时间戳>/。
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as cfgmod
from .cross_section import build_panel, forward_return, _spearman, FACTOR_NAMES

HORIZON = 20
TRAIN_WIN = 504          # 训练窗（交易日）
MIN_TRAIN = 250
STEP = 20                # 每 20 日重训一次（非重叠，避免标签重叠污染）
TOP_FRAC = 0.20          # 多头/空头各取 20%
RIDGE = 1.0              # 岭系数


# ---------------------------------------------------------------- 标签
def cross_section_label(fwd):
    """把未来收益变成同日截面分位（0–1）。NaN 保留。"""
    T, S = fwd.shape
    lab = np.full((T, S), np.nan)
    for t in range(T):
        y = fwd[t]
        m = np.isfinite(y)
        if m.sum() < 5:
            continue
        r = pd.Series(y[m]).rank(method="average").to_numpy()
        lab[t, m] = (r - 1) / (m.sum() - 1) if m.sum() > 1 else 0.5
    return lab


# ---------------------------------------------------------------- 模型
def _fit_ridge(X, y, lam=RIDGE):
    """闭式岭回归，含截距（截距不惩罚）。"""
    mu, sd = X.mean(axis=0), X.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (X - mu) / sd
    ybar = y.mean()
    A = Z.T @ Z + lam * np.eye(Z.shape[1])
    w = np.linalg.solve(A, Z.T @ (y - ybar))
    return {"mu": mu, "sd": sd, "w": w, "b": ybar}


def _predict(model, X):
    Z = (X - model["mu"]) / model["sd"]
    return Z @ model["w"] + model["b"]


# ---------------------------------------------------------------- 回测
def run(symbols=None, horizon=HORIZON, top_frac=TOP_FRAC):
    panel = build_panel(symbols, horizon)
    close, factors = panel["close"], panel["factors"]
    fwd = forward_return(close, horizon)
    label = cross_section_label(fwd)
    T, S, F = factors.shape

    blocks, skipped = [], 0
    for s in range(max(MIN_TRAIN, TRAIN_WIN) , T - horizon, STEP):
        tr_lo, tr_hi = max(0, s - TRAIN_WIN), s - horizon
        if tr_hi - tr_lo < MIN_TRAIN:
            skipped += 1
            continue
        Xs, ys = [], []
        for t in range(tr_lo, tr_hi):
            m = np.isfinite(factors[t]).all(axis=1) & np.isfinite(label[t])
            if m.sum() < 8:
                continue
            Xs.append(factors[t][m])
            ys.append(label[t][m])
        if not Xs:
            skipped += 1
            continue
        X = np.vstack(Xs); y = np.concatenate(ys)
        if len(y) < MIN_TRAIN:
            skipped += 1
            continue
        model = _fit_ridge(X, y)

        m_s = np.isfinite(factors[s]).all(axis=1)
        if m_s.sum() < 8:
            skipped += 1
            continue
        score = np.full(S, np.nan)
        score[m_s] = _predict(model, factors[s][m_s])

        # 组合：分数前 top_frac 做多，后 top_frac 做空，等权
        k = max(1, int(round(m_s.sum() * top_frac)))
        order = np.argsort(-score[m_s])
        idx = np.flatnonzero(m_s)
        longs, shorts = idx[order[:k]], idx[order[-k:]]
        ret_next = close[s + horizon] / close[s] - 1.0

        ls = float(np.nanmean(ret_next[longs]) - np.nanmean(ret_next[shorts]))
        lo = float(np.nanmean(ret_next[longs]) - np.nanmean(ret_next[idx]))
        bench = float(np.nanmean(ret_next[idx]))
        ic = _spearman(score[m_s], fwd[s][m_s])
        blocks.append({"date": str(panel["dates"][s].date()),
                       "n": int(m_s.sum()), "k": k,
                       "rank_ic": ic, "ls": ls, "long_excess": lo, "bench": bench,
                       "longs": ",".join(panel["symbols"][i] for i in longs),
                       "shorts": ",".join(panel["symbols"][i] for i in shorts)})

    if not blocks:
        raise ValueError("没有可评估的样本外区块，检查数据长度")
    df = pd.DataFrame(blocks)

    # 逐块复利：多空、纯多（多头组合）、等权基准
    eq_ls = np.cumprod(1 + df["ls"].to_numpy())
    eq_lo = np.cumprod(1 + df["long_excess"].to_numpy())
    eq_bench = np.cumprod(1 + df["bench"].to_numpy())
    per_year = 252.0 / STEP

    def stats(eq, r):
        ann = eq[-1] ** (per_year / len(r)) - 1
        vol = r.std(ddof=1) * np.sqrt(per_year)
        sharpe = ann / vol if vol > 0 else np.nan
        dd = float((eq / np.maximum.accumulate(eq) - 1).min())
        return {"annual": float(ann), "vol": float(vol), "sharpe": float(sharpe), "maxdd": dd}

    summary = {
        "blocks": len(df), "skipped": skipped,
        "start": df["date"].iloc[0], "end": df["date"].iloc[-1],
        "rank_ic_mean": float(df["rank_ic"].mean()),
        "rank_ic_ir": float(df["rank_ic"].mean() / df["rank_ic"].std(ddof=1)) if df["rank_ic"].std(ddof=1) > 0 else np.nan,
        "rank_ic_pos": float((df["rank_ic"] > 0).mean()),
        "ls": stats(eq_ls, df["ls"].to_numpy()),
        "long_excess": stats(eq_lo, df["long_excess"].to_numpy()),
        "bench": stats(eq_bench, df["bench"].to_numpy()),
        "turnover_per_year": per_year,
    }
    return panel, df, summary


def write_report(panel, df, summary, out_dir=None):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(out_dir or (cfgmod.ROOT_DIR / "reports" / f"cs_model_{stamp}"))
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "blocks.csv", index=False, encoding="utf-8-sig")
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    s = summary
    lines = [
        "# 截面排序模型 · 样本外结果", "",
        f"未重叠区块 {s['blocks']} 个（每 {STEP} 日重训一次），{s['start']} → {s['end']}。",
        f"标的 {len(panel['symbols'])} 只，因子 {len(FACTOR_NAMES)} 个，训练窗 {TRAIN_WIN} 日，岭系数 {RIDGE}。", "",
        "## 预测力（样本外）", "",
        f"- RankIC 均值：**{s['rank_ic_mean']:+.4f}**",
        f"- ICIR：**{s['rank_ic_ir']:+.3f}**",
        f"- 正向区块占比：{s['rank_ic_pos']:.1%}", "",
        "## 组合表现（逐块复利）", "",
        "| 组合 | 年化 | 波动 | 夏普 | 最大回撤 |", "|---|---:|---:|---:|---:|",
        f"| 多空（前/后 20%） | {s['ls']['annual']:+.2%} | {s['ls']['vol']:.2%} | {s['ls']['sharpe']:+.2f} | {s['ls']['maxdd']:.2%} |",
        f"| 纯多（超额 vs 等权） | {s['long_excess']['annual']:+.2%} | {s['long_excess']['vol']:.2%} | {s['long_excess']['sharpe']:+.2f} | {s['long_excess']['maxdd']:.2%} |",
        f"| 等权基准 | {s['bench']['annual']:+.2%} | {s['bench']['vol']:.2%} | {s['bench']['sharpe']:+.2f} | {s['bench']['maxdd']:.2%} |", "",
        f"换手：每次调仓全换，年化约 {s['turnover_per_year']:.1f} 次（成本未计入，需按实际费率折算）。", "",
        "## 与旧版对比", "",
        "| 项 | 旧版 | 本版 |", "|---|---|---|",
        "| 预测对象 | 单票 20 日涨跌 | 同日截面分位 |",
        "| 模型 | 21 个分类器 + 逐日 best | 1 个岭回归排序器，权重固定 |",
        "| 输出 | 概率（未校准） | 排序分 |",
        "| 评估 | 方向命中率 0.5000 | 样本外 RankIC + 换手后收益 |",
    ]
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return out_dir


def main():
    panel, df, summary = run()
    out = write_report(panel, df, summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "blocks"}, ensure_ascii=False, indent=2))
    print("报告:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
