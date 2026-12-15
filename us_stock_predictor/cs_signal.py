"""把 cs_sign10 组合接成可执行信号：输出当日截面分位，并给出「分位 → 历史 20 日收益」映射表。

这一层就是原来的「预测模型层」，现在退化为纯排序：分数排成 0-1 分位，不再训练分类器。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as cfgmod
from .cross_section import forward_return
from .cs_screen import build_full_panel, UNIVERSE_EXCLUDE
from .factor_pipeline import winsor_z, ic_series
from .cs_combo import COMBO, STEP, TRAIN_WIN, block_weights, WARMUP

PACK = Path(cfgmod.ROOT_DIR) / "data" / "factor_packs" / "cs_sign10.json"


def pava(y, w):
    """保序回归（PAVA）：把桶均值压成非递减序列，不改变整体水平。"""
    y = list(map(float, y)); w = list(map(float, w))
    blocks = [[y[i], w[i], 1] for i in range(len(y))]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] > blocks[i + 1][0]:
            v = (blocks[i][0] * blocks[i][1] + blocks[i + 1][0] * blocks[i + 1][1]) / (blocks[i][1] + blocks[i + 1][1])
            blocks[i] = [v, blocks[i][1] + blocks[i + 1][1], blocks[i][2] + blocks[i + 1][2]]
            del blocks[i + 1]
            if i > 0:
                i -= 1
        else:
            i += 1
    out = []
    for v, _, n in blocks:
        out += [v] * n
    return np.array(out)


def main():
    pack = json.loads(PACK.read_text(encoding="utf-8"))
    cfg = cfgmod.load_config()
    syms = [w["symbol"].upper() for w in cfg.get("watchlist", [])
            if w["symbol"].upper() not in UNIVERSE_EXCLUDE]
    panel = build_full_panel(syms, ids=pack["factors"])
    xz = winsor_z(panel["x"])
    ids = panel["ids"]
    close = panel["close"]
    T, S = close.shape
    fwd = forward_return(close, STEP)
    dates = panel["dates"]

    # 历史：每个区块的分数分位 → 该区块实现收益，用于建映射表
    rows, realized = [], []
    for t in range(WARMUP, T - STEP, STEP):
        w_f = block_weights(xz, fwd, ids, t, mode="sign")
        score = np.nansum(xz[t] * w_f[None, :], axis=1)
        score = np.where(np.isfinite(xz[t]).any(axis=1), score, np.nan)
        ok = np.isfinite(score) & np.isfinite(fwd[t])
        if ok.sum() < 8:
            continue
        r = pd.Series(score[ok]).rank(pct=True).to_numpy()
        rows.append((dates[t], score[ok], r, fwd[t][ok]))

    # 分位桶 -> 历史 20 日收益均值
    pct_all, ret_all = [], []
    for _, _, p, y in rows:
        pct_all.append(p); ret_all.append(y)
    pct_all = np.concatenate(pct_all); ret_all = np.concatenate(ret_all)
    bins = np.array([0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0])
    mapping = {}
    for i in range(10):
        m = (pct_all >= bins[i]) & (pct_all < bins[i + 1])
        mapping[f"{bins[i]:.1f}-{bins[i+1]:.1f}"] = {
            "样本": int(m.sum()),
            "平均20日收益": round(float(np.mean(ret_all[m])), 4) if m.sum() else None,
            "正收益占比": round(float(np.mean(ret_all[m] > 0)), 3) if m.sum() else None,
        }

    # 最后一期信号
    t_last = max(t for t in range(WARMUP, T - STEP + 1, STEP)) if T - STEP >= WARMUP else T - 1
    w_f = block_weights(xz, fwd, ids, t_last, mode="sign")
    score = np.nansum(xz[t_last] * w_f[None, :], axis=1)
    score = np.where(np.isfinite(xz[t_last]).any(axis=1), score, np.nan)
    ok = np.isfinite(score)
    K = max(2, int(round(S * pack["top_frac"])))
    pct = np.full(S, np.nan)
    pct[ok] = pd.Series(score[ok]).rank(pct=True).to_numpy()
    order = np.argsort(-np.where(ok, score, -np.inf))
    sel = order[:K]

    out = Path(cfgmod.ROOT_DIR) / "reports" / f"signal_{dates[t_last].strftime('%Y%m%d')}"
    out.mkdir(parents=True, exist_ok=True)
    sig = pd.DataFrame({
        "symbol": [panel["symbols"][i] for i in range(S)],
        "as_of": str(dates[t_last].date()),
        "score": np.round(score, 4),
        "pct": np.round(pct, 3),
        "hold": [panel["symbols"][i] in [panel["symbols"][j] for j in sel] for i in range(S)],
    }).sort_values("score", ascending=False)
    sig.to_csv(out / "signal.csv", index=False, encoding="utf-8-sig")
    # 单调校准：原始桶均值不单调，必须压成非递减后才能当预期收益用
    keys = list(mapping)
    raw = [mapping[k]["平均20日收益"] for k in keys]
    cnt = [mapping[k]["样本"] for k in keys]
    cal = pava(raw, cnt)
    for k, c in zip(keys, cal):
        mapping[k]["校准20日收益"] = round(float(c), 4)
    (out / "mapping.json").write_text(json.dumps(mapping, ensure_ascii=False, indent=2), encoding="utf-8")

    # 单调性检查：分位桶收益是否单调
    means = [mapping[k]["平均20日收益"] for k in mapping]
    mono = np.mean(np.diff(means) > 0) if all(v is not None for v in means) else float("nan")
    print("as_of", dates[t_last].date(), "持仓", [panel["symbols"][j] for j in sel])
    print("分位桶均值:", [round(v, 4) if v is not None else None for v in means])
    print("桶间上升比例:", round(float(mono), 3))
    print("输出:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
