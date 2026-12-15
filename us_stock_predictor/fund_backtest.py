"""二次基金预测 · 独立周步长 walk-forward 研究链，输入为组合净值。

复用 backtest 的部分指标、因子、模型和统计函数；本模块保留独立的训练与选模
编排，按 backtest.step 抽样。收益标签为信号日收盘到 t+h 收盘，尚未接入主链
daily_best 的逐日选模及次日收盘成交的20段结算。其预测表现不能与主链同口径混比。

输出落在 data/fund/profiles/{组合}/backtest/，与股票 data/backtest 物理分开。
"""
from __future__ import annotations

import json
import logging
import time

import numpy as np
import pandas as pd

from . import backtest as BT
from . import fund_store as FS
from .indicators import add_indicators
from .ml_model import LogisticModel
from .nn_model import NeuralNetModel
from .predictor import rating_of

log = logging.getLogger("fund_backtest")


def fund_id(profile: str) -> str:
    return f"FUND_{profile}"


def fund_walkforward(profile: str, cfg: dict | None = None,
                     force: bool = True) -> dict:
    """对单只基金（某组合的 kelly_conf5 净值）做完整 walk-forward。"""
    from .config import load_config
    from . import fund_pool as FP

    cfg = cfg or load_config()
    mcfg = cfg["model"]
    btcfg = cfg["backtest"]
    enabled = FP.current_enabled()

    nav = FS.load_nav(profile)
    if nav is None or len(nav) < 120:
        raise ValueError(f"基金「{profile}」净值缺失或不足 120 日，无法回测")
    raw_dfi = FS.build_fund_dfi(nav)
    dfi = add_indicators(raw_dfi, mcfg)
    x = BT.factor_matrix(dfi)
    scores = BT.rule_total_scores(x)
    c = dfi["close"].to_numpy()
    dates = dfi["date"]

    h_main = int(btcfg["main_horizon"])
    hs = sorted(set(btcfg["horizons"]))
    fwd = {h: np.concatenate([c[h:] / c[:-h] - 1, np.full(h, np.nan)]) for h in hs}

    step, min_train, max_train = (int(btcfg["step"]), int(btcfg["min_train"]),
                                  int(btcfg["max_train"]))
    valid_start = 60
    last_test = len(dfi) - max(hs) - 1
    test_idx = list(range(max(min_train, valid_start), last_test, step))

    # ---- 滚动：logreg / nn 训练 + 规则分（逻辑同 backtest_symbol）----
    model = None
    nn_model = None
    last_train_at = -10 ** 9
    nn_every = int(btcfg.get("nn_retrain_every", 10))
    nn_min = int(btcfg.get("nn_min_train", 120))
    records = []
    for k, i in enumerate(test_idx):
        tr_end = i - 1 - max(hs)
        tr_start = max(valid_start, tr_end - max_train)
        xtr = x[tr_start:tr_end + 1]
        ytr = (fwd[h_main] > 0).astype(float)[tr_start:tr_end + 1]
        msk = ~np.isnan(xtr).any(axis=1) & ~np.isnan(ytr)
        if i - last_train_at >= step:
            if msk.sum() >= 60 and len(np.unique(ytr[msk])) >= 2:
                model = LogisticModel(
                    l2=float(btcfg.get("lr_l2", 1e-3)),
                    lr=float(btcfg.get("lr_lr", 0.3)),
                    epochs=int(btcfg.get("lr_epochs", 400))).fit(xtr[msk], ytr[msk])
            last_train_at = i
        if nn_model is None or (k % nn_every == 0):
            if msk.sum() >= nn_min and len(np.unique(ytr[msk])) >= 2:
                nn_model = NeuralNetModel(
                    hidden=tuple(btcfg.get("nn_hidden", [12, 6])),
                    lr=float(btcfg.get("nn_lr", 0.02)),
                    epochs=int(btcfg.get("nn_epochs", 300)),
                    l2=float(btcfg.get("nn_l2", 1e-4)),
                    seed=int(btcfg.get("nn_seed", 42))).fit(xtr[msk], ytr[msk])
        prob = float(model.predict_proba(x[i])) if model else np.nan
        nprob = float(nn_model.predict_proba(x[i])) if nn_model else np.nan
        sc = float(scores[i])
        next_i = test_idx[k + 1] if k + 1 < len(test_idx) else None
        step_ret = (c[next_i] / c[i] - 1) if next_i is not None else np.nan
        records.append({
            "date": dates.iloc[i].strftime("%Y-%m-%d"),
            "rule_score": round(sc, 1), "rating": rating_of(sc),
            "rule_dir": BT._direction(sc),
            "ml_prob": round(prob, 4) if not np.isnan(prob) else np.nan,
            "ml_dir": (1 if prob >= 0.5 else -1) if not np.isnan(prob) else 0,
            "nn_prob": round(nprob, 4) if not np.isnan(nprob) else np.nan,
            "nn_dir": (1 if nprob >= 0.5 else -1) if not np.isnan(nprob) else 0,
            "step_ret": round(float(step_ret), 6) if not np.isnan(step_ret) else np.nan,
            **{f"fwd{h}": round(float(fwd[h][i]), 6) for h in hs}})
    det = pd.DataFrame(records)

    # ---- 内置动量/均值回归/集成（向量化，复用 models）----
    from .models import vector_signals, ensemble_from_parts
    sig = vector_signals(dfi, None)
    ti = np.array(test_idx)
    det["mom_prob"] = np.round(sig["momentum"].to_numpy()[ti], 4)
    det["mr_prob"] = np.round(sig["meanrev"].to_numpy()[ti], 4)
    rule_p = det["rule_score"].to_numpy() / 100.0
    det["ens_prob"] = np.round(ensemble_from_parts(
        rule_p, det["ml_prob"].to_numpy(),
        det["mom_prob"].to_numpy(), det["mr_prob"].to_numpy()), 4)
    for pc, dc in (("mom_prob", "mom_dir"), ("mr_prob", "mr_dir"),
                   ("ens_prob", "ens_dir")):
        det[dc] = np.where(det[pc] >= 0.6, 1,
                           np.where(det[pc] <= 0.4, -1, 0))

    # ---- 基金启用集内的 vector 插件（只算启用的，独立于股票）----
    from .model_registry import plugin_vector_series
    pseries = plugin_vector_series(dfi, only_ids=enabled)
    for mid, arr in pseries.items():
        va = np.asarray(arr, dtype=float)
        vals = np.array([va[i] if i < len(va) else np.nan for i in test_idx], float)
        det[f"{mid}_prob"] = np.round(vals, 4)
        det[f"{mid}_dir"] = np.where(np.isnan(vals), 0,
                                     np.where(vals >= 0.5, 1, -1))

    # ---- 统计（直接复用股票 _summarize，口径一致）----
    stats = BT._summarize(det, h_main, hs, cfg, fund_id(profile))
    stats["profile"] = profile
    stats["fund_id"] = fund_id(profile)
    stats["ledger_version"] = FS.nav_version(nav)

    # ---- 每只基金各自的 best（候选=基金全局启用集）----
    bp = BT.best_pick(stats, candidates=enabled)
    best_mid = bp[0] if bp else "ensemble"
    stats["fund_best"] = best_mid

    # ---- 当下最新一日各模型概率（全已兑现样本训练）----
    latest = _latest_probs(dfi, x, fwd, hs, btcfg, enabled, pseries)
    stats["latest"] = latest

    # ---- 落盘 ----
    bdir = FS.backtest_dir(profile)
    det.to_csv(bdir / f"{fund_id(profile)}_bt.csv", index=False, encoding="utf-8-sig")
    disk = {k: v for k, v in stats.items() if k != "detail_df"}
    (bdir / f"{fund_id(profile)}_bt.json").write_text(
        json.dumps(disk, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("基金 %s 回测完成：%d 点，best=%s", profile, stats["n_points"], best_mid)
    stats["detail_df"] = det
    return stats


def _latest_probs(dfi, x, fwd, hs, btcfg, enabled, pseries) -> dict:
    """最新交易日各模型对基金未来20日的上涨概率。"""
    h_main = int(btcfg["main_horizon"])
    max_train = int(btcfg["max_train"])
    valid_start = 60
    tr_end = len(dfi) - 1 - h_main
    tr_start = max(valid_start, tr_end - max_train)
    xtr = x[tr_start:tr_end + 1]
    ytr = (fwd[h_main] > 0).astype(float)[tr_start:tr_end + 1]
    msk = ~np.isnan(xtr).any(axis=1) & ~np.isnan(ytr)
    out = {}
    if msk.sum() >= 60 and len(np.unique(ytr[msk])) >= 2:
        fm = LogisticModel(
            l2=float(btcfg.get("lr_l2", 1e-3)), lr=float(btcfg.get("lr_lr", 0.3)),
            epochs=int(btcfg.get("lr_epochs", 400))).fit(xtr[msk], ytr[msk])
        out["logreg"] = round(float(fm.predict_proba(x[-1])), 4)
    if msk.sum() >= int(btcfg.get("nn_min_train", 120)) and len(np.unique(ytr[msk])) >= 2:
        nf = NeuralNetModel(
            hidden=tuple(btcfg.get("nn_hidden", [12, 6])),
            lr=float(btcfg.get("nn_lr", 0.02)),
            epochs=int(btcfg.get("nn_epochs", 300)),
            l2=float(btcfg.get("nn_l2", 1e-4)),
            seed=int(btcfg.get("nn_seed", 42))).fit(xtr[msk], ytr[msk])
        out["nn"] = round(float(nf.predict_proba(x[-1])), 4)
    # 向量内置与插件：取序列最后一点
    from .models import vector_signals
    sig = vector_signals(dfi, None)
    for key in ("rule", "momentum", "meanrev", "ensemble"):
        v = float(sig[key].to_numpy()[-1])
        out[key] = round(v, 4) if not np.isnan(v) else None
    for mid, arr in pseries.items():
        v = float(np.asarray(arr, dtype=float)[-1])
        out[mid] = round(v, 4) if not np.isnan(v) else None
    return out
