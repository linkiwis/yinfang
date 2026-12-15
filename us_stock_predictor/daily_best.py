# -*- coding: utf-8 -*-
"""每日 best【预测模型】历史底座（v8.9.5）。

周度回测（backtest，每 5 个交易日一个检验点）只能"每周选一次 best"；本模块对
**每个交易日**都做一次 best 决策并沉淀历史：

  1. 每个交易日让全部启用模型给出当天方向/概率：
     - rule / momentum / meanrev / 已注册插件：纯向量化，日度直接算（插件在回测时本就
       按整段日度输出，只是周度保存时被采样）；
     - logreg / nn：周训日测（每 5 / 50 个交易日重训，中间几天用同一模型预测），
       训练次数不增加；
     - ensemble 每日由 rule/logreg/momentum/meanrev 等权组合。
  2. 严格无前瞻：当天选 best 只用截至 (当天 − 20 交易日)【已兑现】的 (方向, fwd20)
     算指数衰减命中率，半衰期按**时间长度**固定 ≈1.2 年（日度=252 个交易日，
     周度=60 周），最小有效方向样本按时间固定 ≈5 个月（日度=100，周度=20），
     再经集成安全垫（5pp）与 tie-break（3pp）——逻辑与 backtest.best_pick 完全相同。
  3. 记录当天 best 的方向 / 置信度(概率) / 评级：这正是分数凯利"方向/置信度门"的输入。

落盘：
  - data/best/profiles/{组合}/daily_best.csv   长表，每日每股一行；
  - data/best/profiles/{组合}/frames/{SYM}.csv 每股日度全模型表；
  - data/best/profiles/{组合}/daily_best.json  元数据与指纹；
  - data/best/profiles/{组合}/current_confidence.json 末点可信度展示数据。

同步原则（关键）：
  - 无新交易日且指纹未变 → 复用既有帧和长表；可信度侧文件缺失时从既有帧补建。
  - 有新交易日、缺帧、指纹变化或强制 → 最近窗口滚动全量重算，窗口外更老历史
    保留，并**自动再独立重跑一遍 best 选择逐格双检**。
仅依赖 numpy/pandas，零联网（日K由调用方保证已更新；取数失败走本地兜底）。
"""
from __future__ import annotations
import json
import os
import time
from copy import deepcopy
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATA_DIR
from . import datastore
from .indicators import add_indicators
from .predictor import rating_of
from .ml_model import LogisticModel
from .nn_model import NeuralNetModel
from .models import ENSEMBLE_PARTS, vector_signals, ensemble_from_parts
from . import daily_snapshots
from .safeio import atomic_write_csv, atomic_write_text
from .model_registry import plugin_vector_series
from .kelly_sizing import _col
from .backtest import (factor_matrix, rule_total_scores, _direction,
                       _decay_hit, best_pick, pick_confidence,
                       DEFAULT_BTCFG, algo_fingerprint, _hit_n_keys)
from . import corporate_actions as _ca

BEST_ROOT = DATA_DIR / "best"


def profile_name(cfg: dict) -> str:
    """当前运行组合名；无 profiles 配置返回"默认"。"""
    return (cfg or {}).get("active_profile", "默认") or "默认"


def _profile_root(cfg: dict | None = None) -> Path:
    """当前组合的 best 目录：data/best/profiles/{组合名}。"""
    name = profile_name(cfg) if cfg else "默认"
    return BEST_ROOT / "profiles" / name


def best_dir(cfg: dict | None = None) -> Path:
    return daily_snapshots.current(_profile_root(cfg))


def frames_dir(cfg: dict | None = None) -> Path:
    return best_dir(cfg) / "frames"


def load_profile_frames(profile: str) -> dict:
    """直接读某组合已存的 frames（不重算），返回 {sym: DataFrame}。无数据返回空。"""
    fdir = frames_dir({"active_profile": profile})
    out = {}
    if not fdir.exists():
        return out
    for f in fdir.glob("*.csv"):
        try:
            out[f.stem] = pd.read_csv(f)
        except OSError:
            pass
    return out


def load_profile_conf(profile: str) -> dict:
    """读某组合的 current_confidence.json。"""
    cj = best_dir({"active_profile": profile}) / "current_confidence.json"
    if cj.exists():
        try:
            return json.loads(cj.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
    return {}


def ensure_profile_conf(profile: str, frames: dict, ids,
                        symbols=None, force: bool = False) -> dict:
    """侧文件缺失或不完整时，从既有日度帧恢复末点可信度；不重选 best。"""
    wanted = list(symbols) if symbols is not None else list(frames)
    wanted = [sym for sym in wanted if sym not in frames or "consensus_p" not in frames[sym]
              or (not frames[sym].empty and pd.notna(frames[sym]["best"].iloc[-1])
                  and bool(frames[sym]["best"].iloc[-1]))]
    if not force:
        saved = load_profile_conf(profile)
        if all(isinstance(saved.get(sym), dict) for sym in wanted):
            return saved
    conf = _confidence(frames, ids, wanted)
    path = best_dir({"active_profile": profile}) / "current_confidence.json"
    atomic_write_text(path, json.dumps(conf, ensure_ascii=False, indent=2))
    return conf


def _confidence(frames, ids, wanted):
    return {sym: item for sym in wanted if sym in frames
            if (item := _frame_confidence(frames[sym], ids))}


# 向后兼容：默认组合的路径（模块级常量，老代码引用）
BEST_DIR = BEST_ROOT / "profiles" / "默认"
FRAMES_DIR = BEST_DIR / "frames"
LOG_CSV = BEST_DIR / "daily_best.csv"
META_JSON = BEST_DIR / "daily_best.json"
CONF_JSON = BEST_DIR / "current_confidence.json"

# 日度口径（按"时间长度"与周度 best 对齐）
HALFLIFE_D = 252     # 衰减半衰期 ≈1.2 年（周度 60 周）
MIN_N_D = 100        # 最小有效方向样本 ≈5 个月（周度 20 周）
LAG_D = 20           # fwd20 兑现滞后（交易日）
LR_RETRAIN_D = 5     # logreg 每 5 个交易日重训
NN_RETRAIN_D = 50    # nn 每 50 个交易日（≈10 周）重训
LONG_COST = 0.002

BUILTIN = ("rule", "logreg", "nn", "momentum", "meanrev", "ensemble")


def _require_daily_horizon(btcfg):
    if int(btcfg.get("main_horizon", LAG_D)) != LAG_D:
        raise ValueError("日度预测/选模/仓控目前固定20交易日；其他期限仅可做独立研究，禁止混入20日兑现链")


# ----------------------------------------------------------------- logreg/nn
def _train_series(dfi, x, fwd20, btcfg, reuse=None):
    """全量日度 walk-forward 的 logreg / nn 概率序列（长度 n，缺失 NaN）。

    reuse=(ml_old, nn_old, n_old)：历史概率按位置拷贝、只训练 n_old 之后（全量重算路径
    使用；增量路径改为按日期对齐，见 sync 与 _train_new）。
    """
    n = len(dfi)
    h = int(btcfg["main_horizon"])
    min_train = int(btcfg["min_train"])
    max_train = int(btcfg["max_train"])
    valid_start = 60
    y = (fwd20 > 0).astype(float)
    ml = np.full(n, np.nan)
    nn = np.full(n, np.nan)
    lo = min_train
    if reuse is not None:
        ml_old, nn_old, n_old = reuse
        n_old = int(min(n_old, n))
        ml[:n_old] = np.asarray(ml_old, float)[:n_old]
        nn[:n_old] = np.asarray(nn_old, float)[:n_old]
        lo = max(min_train, n_old)
    model, nnet = None, None
    last_lr = -10 ** 9
    for i in range(lo, n):
        tr_end = i - 1 - h
        tr_start = max(valid_start, tr_end - max_train)
        xtr = x[tr_start:tr_end + 1]
        ytr = y[tr_start:tr_end + 1]
        msk = ~np.isnan(xtr).any(axis=1) & ~np.isnan(ytr)
        if i - last_lr >= LR_RETRAIN_D:
            if msk.sum() >= 60 and len(np.unique(ytr[msk])) >= 2:
                model = LogisticModel(
                    l2=float(btcfg.get("lr_l2", 1e-3)),
                    lr=float(btcfg.get("lr_lr", 0.30)),
                    epochs=int(btcfg.get("lr_epochs", 400))
                ).fit(xtr[msk], ytr[msk])
            last_lr = i
        if model is not None:
            ml[i] = float(model.predict_proba(x[i]))
        if nnet is None or i % NN_RETRAIN_D == 0:
            if msk.sum() >= int(btcfg.get("nn_min_train", 120)) and \
                    len(np.unique(ytr[msk])) >= 2:
                nnet = NeuralNetModel(
                    hidden=tuple(btcfg.get("nn_hidden", [12, 6])),
                    lr=float(btcfg.get("nn_lr", 0.02)),
                    epochs=int(btcfg.get("nn_epochs", 300)),
                    l2=float(btcfg.get("nn_l2", 1e-4)),
                    seed=int(btcfg.get("nn_seed", 42))
                ).fit(xtr[msk], ytr[msk])
        if nnet is not None:
            nn[i] = float(nnet.predict_proba(x[i]))
    return ml, nn


def _train_new(dfi, x, fwd20, btcfg, new_idx):
    """增量：只为新增交易日训练/预测（新增段首日重训锚模型，之后按 5/50 日节奏）。

    历史模型对象不落盘，无法直接"沿用"；故在新增段首日按截至 (首日−1−h) 的已兑现数据
    重训一个锚模型（与历史最后一次训练窗相差 <5 日、概率差异可忽略），随后严格按节奏。
    返回 (ml_new[], nn_new[])，与 new_idx 等长、等序。
    """
    h = int(btcfg["main_horizon"])
    max_train = int(btcfg["max_train"])
    valid_start = 60
    y = (fwd20 > 0).astype(float)

    def train_at(i):
        tr_end = i - 1 - h
        tr_start = max(valid_start, tr_end - max_train)
        xtr = x[tr_start:tr_end + 1]
        ytr = y[tr_start:tr_end + 1]
        msk = ~np.isnan(xtr).any(axis=1) & ~np.isnan(ytr)
        m = LogisticModel(
            l2=float(btcfg.get("lr_l2", 1e-3)),
            lr=float(btcfg.get("lr_lr", 0.30)),
            epochs=int(btcfg.get("lr_epochs", 400)))
        if msk.sum() >= 60 and len(np.unique(ytr[msk])) >= 2:
            m.fit(xtr[msk], ytr[msk])
        else:
            m = None
        n = None
        if msk.sum() >= int(btcfg.get("nn_min_train", 120)) and \
                len(np.unique(ytr[msk])) >= 2:
            n = NeuralNetModel(
                hidden=tuple(btcfg.get("nn_hidden", [12, 6])),
                lr=float(btcfg.get("nn_lr", 0.02)),
                epochs=int(btcfg.get("nn_epochs", 300)),
                l2=float(btcfg.get("nn_l2", 1e-4)),
                seed=int(btcfg.get("nn_seed", 42)))
            n.fit(xtr[msk], ytr[msk])
        return m, n

    model, nnet = None, None
    last_lr, last_nn = -10 ** 9, -10 ** 9
    ml_out, nn_out = [], []
    for i in new_idx:
        if model is None or i - last_lr >= LR_RETRAIN_D:
            model, _ = train_at(i)
            last_lr = i
        if nnet is None or i - last_nn >= NN_RETRAIN_D:
            _, nnet = train_at(i)
            last_nn = i
        ml_out.append(float(model.predict_proba(x[i])) if model is not None
                      else np.nan)
        nn_out.append(float(nnet.predict_proba(x[i])) if nnet is not None
                      else np.nan)
    return ml_out, nn_out


# ----------------------------------------------------------------- best 选择
SCOPE_VERSION = "selected-v1"


def _model_scope(frame, ids):
    """按实际预测名单组装日度集成和仓控共识，保留底稿供诊断。"""
    frame = frame.copy()
    probs = {}
    for mid in ids:
        column = "rule_score" if mid == "rule" else f"{_col(mid)}_prob"
        if mid != "ensemble" and column in frame:
            raw = frame[column].to_numpy(float)
            vals = np.where(np.isfinite(raw), raw, np.nan)
            probs[mid] = vals / 100 if mid == "rule" else vals
    if "ensemble" in ids:
        parts = [probs[mid] for mid in ENSEMBLE_PARTS if mid in probs]
        combined = np.full(len(frame), np.nan)
        if parts:
            values = np.array(parts)
            count = np.isfinite(values).sum(axis=0)
            if len(parts) == len(ENSEMBLE_PARTS) and "ens_prob" in frame:
                # 原全量底稿先取平均后舍入，全四部件时保持原精度。
                combined = np.where(count, frame["ens_prob"].to_numpy(float), np.nan)
            else:
                combined = np.divide(np.nansum(values, axis=0), count, out=combined, where=count > 0)
                frame["ens_dir"] = np.where(combined >= .6, 1, np.where(combined <= .4, -1, 0))
        if "ens_dir" not in frame:
            frame["ens_dir"] = np.zeros(len(frame), dtype=int)
        frame["ens_dir"] = frame["ens_dir"].where(np.isfinite(combined), 0)
        frame["ens_prob"] = np.round(combined, 4)
        probs["ensemble"] = frame["ens_prob"].to_numpy(float)
    if probs:
        values = np.array(list(probs.values()))
        count = np.isfinite(values).sum(axis=0)
        frame["consensus_p"] = np.divide(np.nansum(values, axis=0), count,
                                         out=np.full(len(frame), .5), where=count > 0)
    else:
        frame["consensus_p"] = .5
    return frame, probs


def _assign_best(fr: pd.DataFrame, ids, start: int) -> pd.DataFrame:
    """对每个交易日（i≥start）严格无前瞻选当天 best，并取其当天方向/概率/评级。

    若 fr 已带 best 列（增量路径），i<start 的历史 best 原样继承、不被覆盖。
    """
    fr, probs = _model_scope(fr, ids)
    n = len(fr)
    fwd = fr["fwd20"].to_numpy(float)
    dirs = {mid: fr[f"{_col(mid)}_dir"].fillna(0).to_numpy(int)
            for mid in probs if f"{_col(mid)}_dir" in fr.columns}
    if "best" in fr.columns:
        best = fr["best"].fillna("").astype(object).to_numpy().copy()
        bdecay = (fr["best_decay"].to_numpy(float).copy()
                  if "best_decay" in fr.columns else np.full(n, np.nan))
        bdir = (fr["best_dir"].fillna(0).astype(int).to_numpy().copy()
                if "best_dir" in fr.columns else np.zeros(n, int))
        bprob = (fr["best_prob"].to_numpy(float).copy()
                 if "best_prob" in fr.columns else np.full(n, np.nan))
    else:
        best = np.array([""] * n, object)
        bdecay = np.full(n, np.nan)
        bdir = np.zeros(n, int)
        bprob = np.full(n, np.nan)
    for i in range(start, n):
        k = i - LAG_D
        dec, nmap, cex = {}, {}, {}
        available = [mid for mid in ids if mid in dirs and np.isfinite(probs[mid][i])]
        best[i], bdir[i], bprob[i], bdecay[i] = "", 0, np.nan, np.nan
        if not available:
            continue
        for m in available:
            darr = dirs[m][:max(k + 1, 0)]
            farr = fwd[:max(k + 1, 0)]
            if len(darr):
                dec[m] = _decay_hit(darr, farr, HALFLIFE_D)
            nmap[m] = int((darr != 0).sum())
            lg = darr > 0
            cex[m] = float(np.mean(farr[lg] - LONG_COST) - np.mean(farr)) \
                if lg.sum() else 0.0
        summ = {"decay_hit": dec,
                "cost_stats": {m: {"net_excess": cex[m]} for m in cex}}
        for m in nmap:
            summ[f"{_col(m)}_n"] = nmap[m]
        bm = best_pick(summ, min_n=MIN_N_D, candidates=available)[0]
        best[i] = bm
        bdir[i] = dirs[bm][i]
        bprob[i] = probs[bm][i]
        if dec.get(bm) is not None:
            bdecay[i] = dec[bm]
    fr["best"] = best
    fr["best_decay"] = bdecay
    fr["best_dir"] = bdir
    fr["best_prob"] = bprob
    return fr


# ----------------------------------------------------------------- 组装表
def _assemble(dates, scores, ml, nn, step, fwd20, mom, mr, ens, pseries):
    fr = pd.DataFrame({
        "date": dates,
        "rule_score": np.round(scores, 1),
        "rating": [rating_of(s) for s in scores],
        "rule_dir": [_direction(s) for s in scores],
        "ml_prob": np.round(ml, 4),
        "nn_prob": np.round(nn, 4),
        "ml_dir": np.where(np.isnan(ml), 0, np.where(ml >= 0.5, 1, -1)),
        "nn_dir": np.where(np.isnan(nn), 0, np.where(nn >= 0.5, 1, -1)),
        "step_ret": np.round(step, 6),
        "fwd20": np.round(fwd20, 6),
        "mom_prob": np.round(mom, 4),
        "mr_prob": np.round(mr, 4),
        "ens_prob": np.round(ens, 4)})
    fr["mom_dir"] = np.where(mom >= 0.6, 1, np.where(mom <= 0.4, -1, 0))
    fr["mr_dir"] = np.where(mr >= 0.6, 1, np.where(mr <= 0.4, -1, 0))
    fr["ens_dir"] = np.where(ens >= 0.6, 1, np.where(ens <= 0.4, -1, 0))
    for mid, arr in pseries.items():
        p = np.asarray(arr, float)
        fr[f"{mid}_prob"] = np.round(p, 4)
        fr[f"{mid}_dir"] = np.where(np.isnan(p), 0, np.where(p >= 0.5, 1, -1))
    return fr


def _prepare_inputs(sym, cfg, btcfg, *, local=None):
    """读本地日K（零联网；数据由主流程提前更新）→复权→指标→因子/向量化/插件。"""
    _require_daily_horizon(btcfg)
    if local is None:
        local = datastore.load_kline(sym)
    if local is None or local.empty:
        raise ConnectionError(f"{sym} 本地数据仓为空，请先运行数据更新")
    n_rows = int(btcfg["years"] * 252) + 80
    df = local.tail(n_rows).reset_index(drop=True)
    df = _ca.apply_adjustments(df, sym)
    dfi = add_indicators(df, cfg["model"])
    x = factor_matrix(dfi)
    scores = rule_total_scores(x)
    c = dfi["close"].to_numpy()
    h = int(btcfg["main_horizon"])
    fwd20 = np.concatenate([c[h:] / c[:-h] - 1, np.full(h, np.nan)])
    step = np.concatenate([c[1:] / c[:-1] - 1, [np.nan]])
    sig = vector_signals(dfi, None)
    mom = sig["momentum"].to_numpy(float)
    mr = sig["meanrev"].to_numpy(float)
    plugin_ids = [m for m in cfg["enabled_models"] if m not in BUILTIN]
    pseries = plugin_vector_series(dfi, only_ids=plugin_ids, x=x)
    dates = dfi["date"].dt.strftime("%Y-%m-%d").to_numpy()
    return dfi, x, scores, step, fwd20, mom, mr, pseries, dates


# ----------------------------------------------------------------- 全量
def compute_frame(symbol, cfg, btcfg,*,local=None) -> pd.DataFrame:
    sym = str(symbol).upper()
    fr = compute_probabilities(sym, cfg, btcfg,local=local)
    return _assign_best(fr, cfg["enabled_models"], int(btcfg["min_train"]))


def compute_probabilities(sym, cfg, btcfg, *, local=None) -> pd.DataFrame:
    """同一只股票的模型概率底稿。组合选模在各自启用集上单独进行。"""
    dfi, x, scores, step, fwd20, mom, mr, pseries, dates = \
        _prepare_inputs(sym, cfg, btcfg, local=local)
    ml, nn = _train_series(dfi, x, fwd20, btcfg)
    ens = ensemble_from_parts(scores / 100.0, ml, mom, mr)
    frame = _assemble(dates, scores, ml, nn, step, fwd20, mom, mr, ens, pseries)
    return apply_factor_probabilities(frame,cfg,sym,dates)


def apply_factor_probabilities(frame,cfg,sym,dates=None):
    """同一生产入口应用因子逻辑回归；批测可安全复用未改写的基础概率帧。"""
    frame=frame.copy(deep=True)
    dates=frame['date'].to_numpy() if dates is None else dates
    from .factor_runtime import selected, probabilities, prepare
    if selected(cfg):
        factor_cfg=cfg if cfg.get('_factor_runtime') else prepare(cfg)
        pack_prob = probabilities(factor_cfg, sym, dates)
        use = np.isfinite(pack_prob)
        frame.loc[use,'ml_prob'] = np.round(pack_prob[use],4)
        frame.loc[use,'ml_dir'] = np.where(pack_prob[use]>=.5,1,-1)
        combined = ensemble_from_parts(frame.rule_score.to_numpy()/100,frame.ml_prob.to_numpy(),frame.mom_prob.to_numpy(),frame.mr_prob.to_numpy())
        frame.loc[use,'ens_prob'] = np.round(combined[use],4)
        frame.loc[use,'ens_dir'] = np.where(combined[use]>=.6,1,np.where(combined[use]<=.4,-1,0))
        frame['factor_pack'] = factor_cfg['_factor_runtime']['id']
        frame['factor_applied'] = use
    return frame


def _frame_worker(item):
    """多进程 worker（必须顶层、可 pickle，供 Windows spawn）：计算单股全量日度帧。

    纯本地计算（只读本地 K 线、零联网），与股票池其余标的无耦合，可安全并行；
    HMM/NN/LR 均固定 seed，输出与串行逐格一致。
    """
    sym, cfg, btcfg,*local = item
    return sym, compute_frame(sym, cfg, btcfg,local=local[0] if local else None)


def _compute_fresh_frames(watchlist, cfg, btcfg,*,klines=None):
    """逐股算全量帧；按 performance.parallel_workers 跨股票本地并行（纯 CPU、零联网）。

    workers<=1 或仅 1 只时回退串行（旧行为），便于排查/省电；ex.map 按输入顺序返回。
    """
    syms = [w["symbol"] for w in watchlist]
    if len(syms) <= 1:
        return {w["symbol"]: compute_frame(w["symbol"], cfg, btcfg,local=None if klines is None else klines.get(w['symbol'].upper())) for w in watchlist}
    try:
        nw = int((cfg.get("performance") or {}).get("parallel_workers", 8))
    except (TypeError, ValueError):
        nw = 8
    if nw <= 1:
        return {w["symbol"]: compute_frame(w["symbol"], cfg, btcfg,local=None if klines is None else klines.get(w['symbol'].upper())) for w in watchlist}
    nw = max(1, min(nw, len(syms), mp.cpu_count() or 1))
    if nw <= 1:
        return {w["symbol"]: compute_frame(w["symbol"], cfg, btcfg,local=None if klines is None else klines.get(w['symbol'].upper())) for w in watchlist}
    tasks = [(s, cfg, btcfg,None if klines is None else klines.get(s.upper())) for s in syms]
    fresh = {}
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=nw, mp_context=ctx) as ex:
        for sym, fr in ex.map(_frame_worker, tasks):
            fresh[sym] = fr
    return fresh


# ----------------------------------------------------------------- 增量
# 增量插件拟合窗口：必须与全量 _prepare_inputs 的 tail(years*252+80)=836 一致。
# 插件在整段输入上"重新拟合"（knn/svm/nb/线性/hmm 等，非固定 lookback 因果），窗口不同＝训练集
# 不同、best 会分叉；故不能为省算力用更短窗口（旧 300 日会使 best 与全量严重不一致、甚至方向相反）。


def compute_new_rows(symbol, cfg, btcfg, old: pd.DataFrame) -> pd.DataFrame:
    """只返回 old 落盘之后新增交易日的行（历史不动；新增行含 best）。零联网。

    - 长表（本地全量）：只做复权/指标/因子/rule/mom/mr（纯向量化，快）与新增段训练
      （logreg/nn 仅新增日，1–2 次）；
    - 插件（迭代是大头）：只在最近 PLUGIN_TAIL 日窗口整段输出，按日期取新增日；
    - best 新增日：以 old 完整历史＋新增当天，对新增日严格无前瞻选择。
    """
    _require_daily_horizon(btcfg)
    sym = str(symbol).upper()
    local = datastore.load_kline(sym)
    if local is None or local.empty:
        return pd.DataFrame()
    local = _ca.apply_adjustments(local, sym)
    dfiL = add_indicators(local, cfg["model"])
    xL = factor_matrix(dfiL)
    scoresL = rule_total_scores(xL)
    cL = dfiL["close"].to_numpy()
    h = int(btcfg["main_horizon"])
    fwdL = np.concatenate([cL[h:] / cL[:-h] - 1, np.full(h, np.nan)])
    stepL = np.concatenate([cL[1:] / cL[:-1] - 1, [np.nan]])
    sigL = vector_signals(dfiL, None)
    momL = sigL["momentum"].to_numpy(float)
    mrL = sigL["meanrev"].to_numpy(float)
    datesL = dfiL["date"].dt.strftime("%Y-%m-%d").to_numpy()

    old_dates = set(old["date"].astype(str))
    new_idx = [i for i, d in enumerate(datesL) if d not in old_dates]
    if not new_idx:
        return pd.DataFrame()
    ml_new, nn_new = _train_new(dfiL, xL, fwdL, btcfg, new_idx)

    # 插件：与全量一致的 836 日窗口整段拟合（保证新增日插件输出 = 全量同日期）
    plug_w = int(btcfg["years"] * 252) + 80
    dfiS = add_indicators(local.tail(plug_w).reset_index(drop=True),
                          cfg["model"])
    plugin_ids = [m for m in cfg["enabled_models"] if m not in BUILTIN]
    pseriesS = plugin_vector_series(dfiS, only_ids=plugin_ids)
    datesS = dfiS["date"].dt.strftime("%Y-%m-%d").to_numpy()
    sidx = {d: i for i, d in enumerate(datesS)}

    rows = []
    for j, iL in enumerate(new_idx):
        d = datesL[iL]
        mln, nnn = ml_new[j], nn_new[j]
        rp = scoresL[iL] / 100.0
        ensv = ensemble_from_parts(
            np.array([rp]), np.array([mln]),
            np.array([momL[iL]]), np.array([mrL[iL]]))
        ensv = float(ensv[0]) if len(ensv) else np.nan
        row = {
            "date": d,
            "rule_score": round(float(scoresL[iL]), 1),
            "rating": rating_of(scoresL[iL]),
            "rule_dir": _direction(scoresL[iL]),
            "ml_prob": round(mln, 4) if np.isfinite(mln) else np.nan,
            "nn_prob": round(nnn, 4) if np.isfinite(nnn) else np.nan,
            "ml_dir": (1 if mln >= 0.5 else -1) if np.isfinite(mln) else 0,
            "nn_dir": (1 if nnn >= 0.5 else -1) if np.isfinite(nnn) else 0,
            "step_ret": round(float(stepL[iL]), 6),
            "fwd20": round(float(fwdL[iL]), 6),
            "mom_prob": round(float(momL[iL]), 4),
            "mr_prob": round(float(mrL[iL]), 4),
            "ens_prob": round(ensv, 4) if np.isfinite(ensv) else np.nan,
            "mom_dir": (1 if momL[iL] >= .6 else -1 if momL[iL] <= .4 else 0),
            "mr_dir": (1 if mrL[iL] >= .6 else -1 if mrL[iL] <= .4 else 0),
            "ens_dir": (1 if ensv >= .6 else -1 if ensv <= .4 else 0)
            if np.isfinite(ensv) else 0}
        iS = sidx.get(d)
        for mid in plugin_ids:
            p = float(pseriesS[mid][iS]) if iS is not None else np.nan
            row[f"{mid}_prob"] = round(p, 4) if np.isfinite(p) else np.nan
            row[f"{mid}_dir"] = (1 if p >= .5 else -1) if np.isfinite(p) else 0
        rows.append(row)
    newdf = pd.DataFrame(rows)
    # 完整表 = old（历史，含 best5列）＋新增（无 best），按日期排序，对新增日算 best
    cur = pd.concat([old, newdf], ignore_index=True)
    cur = cur.sort_values("date").reset_index(drop=True)
    all_dates = cur["date"].astype(str).to_numpy()
    start_i = int(np.where(all_dates == datesL[new_idx[0]])[0][0])
    cur = _assign_best(cur, cfg["enabled_models"], start_i)
    new_set = {datesL[i] for i in new_idx}
    return cur[cur["date"].astype(str).isin(new_set)].reset_index(drop=True)


def _long_table(frames: dict, min_train: int) -> pd.DataFrame:
    rows = []
    for sym, fr in frames.items():
        for r in fr.iloc[min_train:].itertuples():
            if pd.isna(r.best) or not r.best:
                continue
            rows.append({
                "date": r.date, "symbol": sym, "best_model": r.best,
                "best_decay": r.best_decay, "best_dir": r.best_dir,
                "best_prob": (round(float(r.best_prob), 4)
                              if np.isfinite(r.best_prob) else np.nan)})
    out = pd.DataFrame(rows, columns=["date", "symbol", "best_model", "best_decay", "best_dir", "best_prob"])
    if len(out):
        out = out.sort_values(["date", "symbol"]).reset_index(drop=True)
    return out


# ----------------------------------------------------------------- 原子写
def _write_csv(p: Path, df: pd.DataFrame) -> None:
    atomic_write_csv(p, df)


# ----------------------------------------------------------------- 指纹/sync
def _fp_snapshot(cfg) -> dict:
    from .factor_runtime import selected, signature
    return {
        "factor_runtime": ({**cfg.get('_factor_runtime', {}), 'definition': signature()} if selected(cfg) else None),
        "scope_version": SCOPE_VERSION,
        "symbols": [w["symbol"] for w in cfg["watchlist"]],
        "models": list(cfg["enabled_models"]),
        "algo": algo_fingerprint(),
        "ca": {w["symbol"].upper(): _ca.fingerprint(w["symbol"].upper())
               for w in cfg["watchlist"]}}


def _need_full(cur, old) -> bool:
    if not old:
        return True
    return (cur["symbols"] != old.get("symbols")
            or cur.get('factor_runtime') != old.get('factor_runtime')
            or cur.get("scope_version") != old.get("scope_version")
            or cur["models"] != old.get("models")
            or cur["algo"] != old.get("algo")
            or cur["ca"] != old.get("ca"))


def _key(r) -> tuple:
    return (r.date, r.symbol, r.best_model, r.best_dir,
            None if not np.isfinite(r.best_prob)
            else round(float(r.best_prob), 3))


def _verify_best(item):
    sym, frame, models, min_train = item
    cols = [c for c in ("best", "best_decay", "best_dir", "best_prob") if c in frame.columns]
    return sym, _assign_best(frame.drop(columns=cols), models, min_train)


def sync_daily_best(cfg, force: bool = False, *, fresh_provider=None,
                    klines=None, input_fingerprint=None, executor=None) -> dict:
    """每日 best 同步（方案A·滚动全量，可复现、无增量近似分叉）。

    - 无新增交易日且指纹未变、非 force → 快速返回（不重算不重写，约 0.1 秒）；
    - 有新增交易日 / 股票·模型·算法·复权指纹变化 / 缺帧 / force → 在统一窗口
      tail(years*252+80)=836 上<b>全量重算</b>；旧帧中被窗口滚出的更早交易日
      作为“更老历史”只追加冻结、不丢（帧随时间长期积累）。
    """
    # 即使已有缓存也先检查，避免60日标签仍按固定20日滞后参与选模/仓控。
    _require_daily_horizon({**DEFAULT_BTCFG, **cfg.get("backtest", {})})
    from .factor_runtime import prepare,selected,SPEC
    # Capture once before preparing cross-sectional factors. All prices and
    # factor probabilities in this run must describe this exact local snapshot.
    if klines is None:
        symbols=[w['symbol'].upper() for w in cfg['watchlist']]
        if selected(cfg):symbols=list(dict.fromkeys(symbols+list(SPEC['reference_symbols'])))
        klines={s:datastore.load_kline(s) for s in symbols}
    else:klines={str(s).upper():f for s,f in klines.items()}
    cfg = prepare(cfg,raw=klines)
    btcfg = dict(DEFAULT_BTCFG)
    btcfg.update(cfg.get("backtest", {}))
    min_train = int(btcfg["min_train"])
    n_rows = int(btcfg["years"] * 252) + 80
    # 按当前组合隔离目录
    base = _profile_root(cfg)
    _bdir = daily_snapshots.current(base)
    _fdir = _bdir / "frames"
    _log_csv = _bdir / "daily_best.csv"
    _meta_json = _bdir / "daily_best.json"

    cur = _fp_snapshot(cfg)
    # Hash the actual bars and parameters even on ordinary single-profile runs.
    # A same-date vendor correction/parameter edit is not detectable by max(date).
    from .safeio import frame_fingerprint
    supplied=deepcopy(input_fingerprint) if input_fingerprint is not None else {}
    # Older all-profile callers supplied these twice under different schemas.
    # Normalize to the calculation block shared by every entry point.
    supplied.pop('model',None)
    supplied.pop('backtest',None)
    wanted_symbols={w['symbol'].upper() for w in cfg['watchlist']}
    supplied['bars']={s:frame_fingerprint(f.tail(n_rows).reset_index(drop=True)) for s,f in klines.items() if f is not None and not f.empty and s in wanted_symbols}
    supplied['calculation']=deepcopy({'model':cfg.get('model',{}),'backtest':btcfg})
    cur['inputs']=supplied
    old = None
    if _meta_json.exists():
        try:
            old = json.loads(_meta_json.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            old = None
    old_frames = {}
    for sym in cur["symbols"]:
        p = _fdir / f"{sym}.csv"
        if p.exists():
            try:
                old_frames[sym] = pd.read_csv(p)
            except OSError:
                pass
    missing = len(old_frames) != len(cur["symbols"])
    old_inputs = (old or {}).get("inputs", {})
    # Only reuse missing-source data if no other calculation input changed.
    bars = dict(supplied["bars"])
    for sym in old_frames:
        key = sym.upper()
        if key not in bars and key in old_inputs.get("bars", {}):
            bars[key] = old_inputs["bars"][key]
    cur["inputs"] = {**supplied, "bars": bars}
    fp_changed = (_need_full(cur, old) or
                  cur["inputs"] != old_inputs)

    has_new = False
    for sym in cur["symbols"]:
        loc = klines.get(sym.upper())
        if loc is None:
            continue
        if sym not in old_frames:
            has_new = True
            break
        if loc["date"].max() > pd.to_datetime(old_frames[sym]["date"]).max():
            has_new = True
            break

    t0 = time.perf_counter()
    if not (force or fp_changed or missing or has_new):
        _conf = ensure_profile_conf(profile_name(cfg), old_frames,
                                    cfg["enabled_models"])
        return {"frames": old_frames,
                "long": pd.read_csv(_log_csv) if _log_csv.exists()
                else pd.DataFrame(),
                "meta": old, "conf": _conf, "full": False,
                "warnings": ['本地行情缺失，保留旧日度帧：'+s for s in sorted(wanted_symbols-set(supplied['bars']))],
                "seconds": round(time.perf_counter() - t0, 2)}

    # 滚动全量：统一窗口重算最近 n_rows（跨股票本地并行，纯 CPU、零联网）
    missing_source=[s for s in cur['symbols'] if klines.get(s.upper()) is None or klines[s.upper()].empty]
    if missing_source:raise ConnectionError('缺少本批本地行情，保留旧日度帧：'+'、'.join(missing_source))
    fresh = (_compute_fresh_frames(cfg["watchlist"], cfg, btcfg,klines=klines) if fresh_provider is None
             else fresh_provider(cfg, btcfg))
    frames = {}
    for sym, fr in fresh.items():
        od = old_frames.get(sym) if (old or {}).get("scope_version") == cur.get("scope_version") else None
        if od is not None and len(od):
            earliest = str(fr["date"].iloc[0])
            older = od[od["date"].astype(str) < earliest]
            merged = pd.concat([older, fr], ignore_index=True)
        else:
            merged = fr
        frames[sym] = merged.drop_duplicates(subset="date", keep="last") \
                            .sort_values("date").reset_index(drop=True)

    # 双检：只对最近窗口（fresh），复用第一遍概率、独立重跑 best 选择逐格比对
    verification = [(sym, fr, cfg["enabled_models"], min_train) for sym, fr in fresh.items()]
    f2 = dict(map(_verify_best, verification) if executor is None else executor.map(_verify_best, verification))
    l1 = _long_table(fresh, min_train)
    l2 = _long_table(f2, min_train)
    diff = sorted({_key(r) for r in l1.itertuples()}
                  ^ {_key(r) for r in l2.itertuples()})
    warnings_out = [f"双检不一致：{k}" for k in diff[:20]]

    # 长期表：由完整帧（更老冻结＋最近窗口最新）统一生成
    long1 = _long_table(frames, min_train)

    if set(frames) != set(cur["symbols"]) or any(fr.empty for fr in frames.values()):
        raise ValueError("日度帧未覆盖本组合全部标的，保留上次完整记录")
    if diff:
        raise ValueError(warnings_out[0])
    meta = {**cur,
            "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "mode": "rolling-full",
            "window_rows": n_rows,
            "warnings": warnings_out[:20],
            "min_train": min_train, "halflife_d": HALFLIFE_D,
            "min_n_d": MIN_N_D, "lag_d": LAG_D}
    conf_out = _confidence(frames, cfg["enabled_models"], cur["symbols"])
    with daily_snapshots.stage(base, cur["symbols"]) as target:
        for sym, fr in frames.items():
            _write_csv(target / "frames" / f"{sym}.csv", fr)
        _write_csv(target / "daily_best.csv", long1)
        atomic_write_text(target / "daily_best.json", json.dumps(meta, ensure_ascii=False, indent=2))
        atomic_write_text(target / "current_confidence.json", json.dumps(conf_out, ensure_ascii=False, indent=2))
    return {"frames": frames, "long": long1, "meta": meta, "conf": conf_out,
            "full": True, "warnings": warnings_out[:20],
            "seconds": round(time.perf_counter() - t0, 2)}


def _frame_confidence(fr: pd.DataFrame, ids) -> dict | None:
    """对帧【末点】构造日度 summary，复用 backtest.pick_confidence 得日度 best 可信度。

    严格无前瞻：全部统计截至 (末点 − LAG_D) 已兑现；近期＝该截止点前 60 个交易日。
    与 _assign_best 选模同口径（decay / fwd20 / 成本），仅额外产出全样本 hit、无脑
    基准 base、近期 hit 供四级分级（✅稳健/⚠️待确认/🚨运气/🔀共识）——只标记、不改选。
    """
    n = len(fr)
    k = n - 1 - LAG_D
    if k < 40:
        return None
    if "consensus_p" in fr.columns:
        row = fr.iloc[-1]
        if pd.isna(row["best"]) or not row["best"]:
            return None
        ids = [mid for mid in ids if pd.notna(
            row.get("rule_score" if mid == "rule" else f"{_col(mid)}_prob", np.nan))]
    fwd = fr["fwd20"].to_numpy(float)
    fseg_all = fwd[:k + 1]
    f_valid = ~np.isnan(fseg_all)
    base = float(np.mean(fseg_all[f_valid] > 0)) if f_valid.sum() else 0.5
    bh_mean = float(np.mean(fseg_all[f_valid])) if f_valid.sum() else 0.0
    decay, recent_hit, recent_n, cex = {}, {}, {}, {}
    extra: dict = {}
    r0 = max(0, k + 1 - 60)
    for m in ids:
        dc = f"{_col(m)}_dir"
        if dc not in fr.columns:
            continue
        dseg = fr[dc].to_numpy(float)[:k + 1]
        valid = (dseg != 0) & ~np.isnan(fseg_all)
        nv = int(valid.sum())
        if nv:
            hitv = float(np.mean(np.sign(fseg_all[valid]) == dseg[valid]))
            lg = dseg > 0
            cex[m] = (float(np.mean(fseg_all[lg] - LONG_COST)) - bh_mean) \
                if lg.sum() else 0.0
        else:
            hitv, cex[m] = 0.0, 0.0
        decay[m] = _decay_hit(dseg, fseg_all, HALFLIFE_D)
        rs, rf = dseg[r0:k + 1], fseg_all[r0:k + 1]
        rv = (rs != 0) & ~np.isnan(rf)
        recent_hit[m] = float(np.mean(np.sign(rf[rv]) == rs[rv])) if rv.sum() else None
        recent_n[m] = int(rv.sum())
        hk, nk = _hit_n_keys(m)
        extra[hk] = round(hitv, 4)
        extra[nk] = nv
    summary = {"decay_hit": decay, "base_up_rate": round(base, 4),
               "recent_hit": recent_hit, "recent_n": recent_n,
               "cost_stats": {m: {"net_excess": cex.get(m, 0.0)} for m in cex}}
    summary.update(extra)
    return pick_confidence(summary, candidates=list(ids))


def current_best(frames: dict) -> tuple[dict, str | None]:
    """从每日 best 历史【本地帧】取最新交易日的日度 best（表①当前建议统一用它）。

    返回 (cur, best_date)：cur[sym] = {model, dir, prob, rating}——
    模型/方向/概率直接取该帧末点（日度 best），评级由概率现算（评级不落地、不进公式）。
    """
    cur, dates = {}, []
    for sym, fr in (frames or {}).items():
        if fr is None or not len(fr) or "best" not in fr.columns:
            continue
        last = fr.sort_values("date").iloc[-1]
        dates.append(str(last["date"])[:10])
        P = float(last["best_prob"]) if pd.notna(last["best_prob"]) else None
        if pd.isna(last["best"]) or not last["best"] or P is None or not np.isfinite(P):
            continue
        cur[sym] = {"model": last["best"], "dir": int(last["best_dir"]),
                    "prob": P,
                    # best_prob 是 0–1 上涨概率，×100 成评分再评级（高=看多、低=看空）
                    "rating": rating_of(P * 100) if P is not None else None}
    return cur, (max(dates) if dates else None)
