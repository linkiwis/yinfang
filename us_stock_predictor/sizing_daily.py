# -*- coding: utf-8 -*-
"""日度仓控 walk-forward（v8.9.5 起；v8.9.9 起表①取本模块“末点快照”、三表同源；
v8.9.10 起周度仓控 sizing_backtest 已删除、本模块为唯一口径）。

日度口径（每个交易日一决策）：
  - 每个交易日 i：读取 daily_best 重建的当天 best（含方向 D / 概率 P）；
    正式入口使用次日成交20日历史，截至(i−21)兑现；frame默认保留旧研究输入口径。
    用“当天 best 模型”的已兑现历史构造 ctx（r_long/r_short/step_hist，
    target_vol 的年化用 √252、波动率最小样本 60 日），各仓控模型给出每股目标权重；
  - 组合折减（板块多头 40% / 总多头 70% / 总空头 30%）；
  - 收盘信号在下一交易日收盘模拟执行，按已结算收益和成交费生成账本。
基准：best 等权只做多、扣费固定等权、按过去波动匹配模型5的等权＋现金。
窗口：近一季度 63 日 / 近半年 126 日 / 近一年 252 日。
输出含 period='daily'、weeks（日点数）、snap 等，供 sizing_report 渲染。
**snap（v8.9.9）**：默认方法（分数凯利）在最新交易日的每股明细（折减前 raw / 折减后 f、
p/b/n、评级、状态），表①直接渲染它——与表②（累计）、表③（曲线）是同一次日度推演的
“当日快照 / 区间累计 / 全程曲线”三种呈现，严格同源。
零联网（frames 由 daily_best 本地生成）。
"""
from __future__ import annotations

import logging

log = logging.getLogger("sizing_daily")
import numpy as np
import pandas as pd

from .sizing_methods import (SIZING_METHODS, method_ids, default_method,
                             LONG_COST, SHORT_COST, CONF_MIN)
from .trading_cost import one_way_bps
from . import sizing_execution as _execution
from . import sizing_ledger as _ledger
from . import sizing_validation as _validation
from .kelly_sizing import _col, _shrink_pb
from .credit_score import asset_class
from .predictor import rating_of

LAG_D = 20          # fwd20 兑现滞后（交易日）
PPY = 252           # 每年交易日
MIN_VOL_N = 60      # target_vol 波动率最小样本（日）
SNAP_MIN_N = 15     # 表①状态判定的最小历史信号数
Q1, H1, Y1 = 63, 126, 252


def _asset(sym):
    return asset_class(sym)


def _ctx_day(fr, t):
    """当天best及已兑现历史；成交对齐帧滞后21日，旧研究帧滞后20日。"""
    bm = str(fr["best"].iloc[t])
    D = int(fr["best_dir"].iloc[t])
    pv = fr["best_prob"].iloc[t]
    P = float(pv) if pd.notna(pv) and np.isfinite(float(pv)) else np.nan
    aligned = 'execution_fwd20' in fr.columns
    fwd = fr['execution_fwd20' if aligned else 'fwd20'].to_numpy(float)
    step = fr["step_ret"].to_numpy(float)
    col = _col(bm)
    dhist = fr[f"{col}_dir"].to_numpy(float) if f"{col}_dir" in fr.columns \
        else np.zeros(len(fr))
    k = t - (21 if aligned else LAG_D)
    dh = dhist[:max(k + 1, 0)]
    fh = fwd[:max(k + 1, 0)]
    row = fr.iloc[t]
    if "consensus_p" in fr.columns:
        mean_p = float(row["consensus_p"]) if pd.notna(row["consensus_p"]) else .5
    else:
        # 旧研究帧按原口径复算。新日度帧已经保存有效预测名单的共识。
        values = [float(row[c]) for c in fr.columns
                  if c.endswith("_prob") and c != "best_prob" and pd.notna(row[c])]
        if "rule_score" in fr.columns and pd.notna(row["rule_score"]):
            values.append(float(row["rule_score"]) / 100.0)
        mean_p = float(np.mean(values)) if values else .5
    ctx = {"D": D,
           "P": (P if np.isfinite(P) else 0.5),
           "mean_p": mean_p,
           "r_long": fh[dh > 0] - (float(row['execution_long_cost']) if aligned else LONG_COST),
           "r_short": -fh[dh < 0] - (float(row['execution_short_cost']) if aligned else SHORT_COST),
           "step_hist": step[:max(t, 0)],
           "ppy": PPY, "min_vol_n": MIN_VOL_N,
           "min_sig_n": SNAP_MIN_N}
    return bm, ctx


def _pos_day(fr, t, method_fn):
    """当天 best + 该 best 的已兑现历史 → 目标权重。"""
    bm, ctx = _ctx_day(fr, t)
    return bm, float(method_fn(ctx))


def _snap_status(D, P, raw, f, n):
    """表①状态：建议 / 建议做空 / 观望 / 无正期望 / 样本不足。"""
    if D == 0:
        return "观望"
    if D > 0:
        if P < CONF_MIN:
            return "观望"
        if n < SNAP_MIN_N:
            return "样本不足"
        if raw <= 0:
            return "无正期望"
        return "建议" if f > 0 else "观望"
    # 做空：目标仓位 raw 为负、0 表示无空头正期望
    if (1 - P) < CONF_MIN:
        return "观望"
    if n < SNAP_MIN_N:
        return "样本不足"
    if raw >= 0:
        return "无正期望"
    return "建议做空" if f < 0 else "观望"


def _targets(frames, watch, method_id, rows, capture):
    if method_id and SIZING_METHODS[method_id].get("portfolio_method"):
        raise ValueError("组合级仓控须通过run_daily_walkforward计算")
    if method_id and SIZING_METHODS[method_id].get("base_method"):
        raise ValueError("该模型须通过日度结算账本应用低换手规则")
    method_fn = SIZING_METHODS[method_id]["fn"] if method_id else None
    n_w = len(watch)
    besthist = {s: [] for s in watch} if capture else None
    snap = {} if capture else None
    weights = np.zeros(rows.shape)
    for i, row in enumerate(rows):
        pos = dict.fromkeys(watch, 0.0)
        last = capture and i == len(rows) - 1 and method_fn is not None
        pre = {}
        for s, t in zip(watch, row):
            if t >= 0:
                fr = frames[s]
                selected = fr["best"].iloc[t]
                if pd.isna(selected) or not selected:
                    continue
                if method_fn is None:
                    bm = str(selected)
                    D = int(fr["best_dir"].iloc[t])
                    f = (1.0 / n_w) if D > 0 else 0.0
                elif last:
                    bm, cxx = _ctx_day(fr, t)
                    f = float(method_fn(cxx))
                    D, P = cxx["D"], cxx["P"]
                    r = cxx["r_long"] if D > 0 else (cxx["r_short"] if D < 0 else [])
                    p, b, n = _shrink_pb(r) if len(r) else (None, None, 0)
                    pre[s] = {"bm": bm, "D": D, "P": P, "raw": f,
                              "p": p, "b": b, "n": n, "mean_p": cxx["mean_p"]}
                else:
                    bm, f = _pos_day(fr, t, method_fn)
                pos[s] = float(f)
                if capture:
                    besthist[s].append(bm)
        if method_fn is not None:
            sec = {}
            for s, v in pos.items():
                if v > 0:
                    a = _asset(s)
                    sec[a] = sec.get(a, 0.0) + v
            for name, tot in sec.items():
                if tot > 0.4:
                    for s in pos:
                        if pos[s] > 0 and _asset(s) == name:
                            pos[s] *= 0.4 / tot
            tl = sum(v for v in pos.values() if v > 0)
            if tl > 0.7:
                for s in pos:
                    if pos[s] > 0:
                        pos[s] *= 0.7 / tl
            tsh = sum(-v for v in pos.values() if v < 0)
            if tsh > 0.3:
                for s in pos:
                    if pos[s] < 0:
                        pos[s] *= 0.3 / tsh
        # 末点折减“后”：组装 snap（表①数据源）
        if last:
            for s, d in pre.items():
                f = float(pos.get(s, 0.0))
                D, P, raw, n = d["D"], d["P"], d["raw"], d["n"]
                _conv = abs(P - 0.5) * 2.0   # 方向坚定度：|方向概率−0.5|×2（多空对称）
                snap[s] = {"sym": s, "sector": _asset(s), "model": d["bm"],
                           "dir": D, "prob": P,
                           "conv": round(float(_conv), 3),
                           "mean_p": round(float(d.get("mean_p", 0.5)), 3),
                           "rating": rating_of(P * 100),
                           "p": d["p"], "b": d["b"], "n": n,
                           "raw": raw, "f": f,
                           "status": _snap_status(D, P, raw, f, n)}
        weights[i] = list(pos.values())
    return weights, besthist, snap


def _track(frames, watch, cfg, method_id, capture=False):
    """旧口径重放，供 B13/B19 等历史研究复现。正式报告使用结算账本。"""
    n = max(len(frames[s]) for s in watch)
    rows = np.column_stack([np.arange(n) - (n - len(frames[s])) for s in watch])
    weights, besthist, snap = _targets(frames, watch, method_id, rows, capture)
    moves = np.zeros_like(weights)
    for j, s in enumerate(watch):
        moves[-len(frames[s]):, j] = frames[s]["step_ret"].fillna(0).to_numpy(float)
    rates = np.array([one_way_bps(cfg, s) * 1e-4 for s in watch])
    trades = np.diff(weights, axis=0, prepend=np.zeros((1, len(watch))))
    parts = weights * moves - abs(trades) * rates
    ret = parts.sum(axis=1)
    return np.cumprod(1 + ret), ret, besthist, dict(zip(watch, parts.T.tolist())), snap


def _buyhold(frames, watch):
    lengths = {s: len(frames[s]) for s in watch}
    kmax = max(lengths.values()) - 1
    w0 = 1.0 / len(watch)
    eq, chrono, rets = 1.0, [], []
    for k in range(kmax, -1, -1):
        g = 0.0
        for s in watch:
            fr = frames[s]
            t = lengths[s] - 1 - k
            if 0 <= t < lengths[s]:
                sr = fr["step_ret"].iloc[t]
                if pd.notna(sr):
                    g += w0 * float(sr)
        eq *= 1 + g
        chrono.append(eq)
        rets.append(g)
    return np.array(chrono), np.array(rets)


def _window(sl):
    return sl[-1] / sl[0] - 1 if len(sl) and sl[0] > 0 else 0.0


def _metrics(curve, ret):
    days = len(curve)
    dd = curve / np.maximum.accumulate(curve) - 1
    ann = curve[-1] ** (PPY / days) - 1 if days and curve[-1] > 0 else 0.0
    sd = ret.std()
    sharpe = ret.mean() / sd * np.sqrt(PPY) if sd > 0 else 0.0
    return {"total": curve[-1] - 1, "dd": dd.min(), "ann": ann,
            "sharpe": sharpe,
            "calmar": (ann / abs(dd.min()) if dd.min() < 0 else 0.0),
            "days": days,
            "q1": _window(curve[-Q1:]), "h1": _window(curve[-H1:]),
            "y1": _window(curve[-Y1:])}


def _method_worker(item):
    """Windows spawn worker。各方法只读同一日历和信号帧。"""
    frames, watch, rows, sid = item
    return sid, _targets(frames, watch, sid, rows, capture=True)


def _signal_directions(frames, watch, rows):
    directions = np.zeros(rows.shape)
    for j, symbol in enumerate(watch):
        available = rows[:, j] >= 0
        if available.any():
            source = frames[symbol]["best_dir"].fillna(0).to_numpy()
            directions[available, j] = source[rows[available, j]]
    return directions


def _execution_snapshot(base_snap, watch, plans, held, asset_returns, delay):
    """最后一天只有信号。无新订单时，显示截至信号日已知的模拟持仓。"""
    hold = np.isnan(plans[-1]).all()
    weights = plans[-1]
    if hold:
        last_execution = len(plans) - 1 - delay
        if last_execution >= 0 and not np.isnan(plans[last_execution]).all():
            weights = plans[last_execution]
        elif len(held):
            weights = _execution.drift_weights(held[-1], asset_returns[-1])
        else:
            weights = np.zeros(len(watch))
    snap = {}
    for symbol, weight in zip(watch, weights):
        if symbol not in base_snap:
            continue
        base = base_snap[symbol]
        status = base["status"]
        if hold:
            status = "沿用持仓" if abs(weight) > 1e-12 else "维持空仓"
        elif abs(weight - base["f"]) > 1e-12:
            status = "暂缓建仓" if abs(weight) <= 1e-12 else "低换手调整"
        snap[symbol] = {**base, "f": float(weight), "status": status, "base_target": base["f"]}
    return snap


def run_daily_walkforward(cfg, frames=None, method_workers=None, *, methods=None,
                          delay=1, cost_scale=1., market=True,history_policy='frame'):
    if frames is None:
        from .daily_best import sync_daily_best
        frames = sync_daily_best(cfg)["frames"]
    if history_policy=='execution20':
        from .sizing_history import prepare_frames
        frames=prepare_frames(frames,cfg)
    elif history_policy!='frame':
        raise ValueError('Unknown sizing history policy: '+str(history_policy))
    watch_all = list(dict.fromkeys(w["symbol"] for w in cfg["watchlist"]))
    # 单股/局部调用时 frames 只含被分析标的，watch 必须与 frames 对齐，
    # 否则 model8 等仓控方法按全池索引 frames[symbol] 会抛 KeyError。
    watch = [s for s in watch_all if s in frames]
    dropped = [s for s in watch_all if s not in frames]
    if dropped:
        log.warning("仓控对齐：%d 只标的本批次无 frame，已跳过（%s）",
                    len(dropped), "、".join(dropped[:8]))
    dates, rows, asset_returns = _ledger.align_frames(frames, watch)
    rates = np.array([one_way_bps(cfg, s) * 1e-4 * cost_scale for s in watch])
    rf = float(cfg.get("risk_free_rate_annual", 0))
    sids = method_ids() if methods is None else list(methods)
    derived = {sid: SIZING_METHODS[sid]["base_method"] for sid in sids
               if "base_method" in SIZING_METHODS[sid]}
    portfolio_ids = {sid for sid in sids if SIZING_METHODS[sid].get("portfolio_method")}
    signal_ids = list(dict.fromkeys(derived.get(sid, sid) for sid in sids if sid not in portfolio_ids))
    curves, rets, metrics, names = {}, {}, {}, {}
    # 每个方法都产出：末点快照 snap、每股逐日明细 perday（供该模型专属表①②）。
    # best 是【预测模型】路径、与仓控方法无关，各方法 besthist 相同，只存一份共用。
    snaps, perweeks, ledgers, executed, targets = {}, {}, {}, {}, {}
    besthist = None
    # 方法并行度：method_workers=None 时读 performance.parallel_workers；
    # 多组合子进程显式传 1（串行），避免嵌套进程池过度订阅 CPU。
    if method_workers is None:
        try:
            method_workers = int((cfg.get("performance") or {}).get(
                "parallel_workers", 8))
        except (TypeError, ValueError):
            method_workers = 8
    import multiprocessing as _mp
    method_workers = max(1, min(method_workers, len(signal_ids),
                                _mp.cpu_count() or 1))

    def _store(sid, weights, name, bh=None, snap=None, *, hold_missing=False):
        nonlocal besthist
        curve, ledger, held, parts = _ledger.settle(dates, rows, asset_returns, weights, rates,
                                                   delay=delay, hold_missing=hold_missing)
        curves[sid], ledgers[sid] = curve, ledger
        rets[sid], metrics[sid] = ledger["net_return"].to_numpy(), _ledger.metrics(dates, curve, ledger, rf)
        targets[sid], executed[sid], names[sid] = weights, held, name
        if sid in sids:
            snaps[sid], perweeks[sid] = snap, dict(zip(watch, parts.T))
        if besthist is None and bh is not None:
            besthist = bh

    mtasks = [(frames, watch, rows, sid) for sid in signal_ids]
    if method_workers <= 1:
        signals = dict(map(_method_worker, mtasks))
    else:
        from concurrent.futures import ProcessPoolExecutor
        ctx = _mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=method_workers,
                                 mp_context=ctx) as ex:
            signals = dict(ex.map(_method_worker, mtasks))
    sectors = [_asset(s) for s in watch]
    for sid in sids:
        if sid == "risk_budget8":
            from .sizing_model8 import targets as model8_targets
            base_rates = np.array([one_way_bps(cfg, s) * 1e-4 for s in watch])
            plans, bh, snap = model8_targets(frames, watch, dates, rows, asset_returns, base_rates, sectors)
            _store(sid, plans, SIZING_METHODS[sid]["name"], bh, snap)
            continue
        weights, bh, snap = signals[derived.get(sid, sid)]
        name = SIZING_METHODS[sid]["name"]
        if sid not in derived:
            _store(sid, weights, name, bh, snap)
            continue
        if sid == "kelly_conf6":
            plans = _execution.model6_targets(weights, asset_returns, sectors, delay)
        else:
            plans = _execution.model7_targets(weights, _signal_directions(frames, watch, rows), sectors)
        _store(sid, plans, name, bh, hold_missing=True)
        snaps[sid] = _execution_snapshot(snap, watch, plans, executed[sid], asset_returns, delay)
    best_weights, _, _ = _targets(frames, watch, None, rows, capture=False)
    _store("best", best_weights, "best 等权（只做多）")
    equal_weights = (rows >= 0).astype(float) / len(watch)
    _store("bh", equal_weights, "固定等权（扣费）")
    _store("cash", np.zeros_like(equal_weights), "现金（不计息）")
    if "kelly_conf5" in rets:
        exposure_weights = _validation.equal_within_signals(targets["kelly_conf5"], sectors)
        _store("kelly_equal", exposure_weights, "模型5同信号等权")
        scale = _ledger.risk_matched_scale(rets["kelly_conf5"], rets["bh"])
        _store("bh_risk", equal_weights * scale[:, None], "等权＋现金（波动匹配）")
    spy = _validation.local_spy(dates) if market else None
    if spy is not None:
        market_returns, names["spy"] = spy
        curve, book, _, _ = _validation.settle_spy(dates, market_returns, cfg, delay=delay, cost_scale=cost_scale)
        curves["spy"], ledgers["spy"], rets["spy"] = curve, book, book.net_return.to_numpy()
        metrics["spy"] = _ledger.metrics(dates, curve, book, rf)
    _default = default_method()
    wf = {"weeks": len(dates), "dates": dates.strftime("%Y-%m-%d").tolist(), "period": "daily",
            "curves": curves, "rets": rets, "metrics": metrics,
            "ledgers": ledgers, "targets": targets, "executed": executed,
            "ledger_version": _ledger.LEDGER_VERSION, "rf_annual": rf,
            "history_kind": "rolling-reconstructed-v1",
            "sizing_history_policy": ('execution20-v1' if all('execution_fwd20' in f for f in frames.values()) else 'legacy-signal-close20'),
            "names": names, "sizing_ids": sids,
            "snaps": snaps, "perweeks": perweeks, "besthist": besthist,
            # 兼容键：默认方法（分数凯利）的快照/逐日明细，供 pipeline·sizing_tracker
            "snap": snaps.get(_default), "perweek": perweeks.get(_default),
            "watch": watch}
    wf["risk_comparison"] = (_validation.common_window(wf, _ledger.RISK_LOOKBACK + delay)
                             if "bh_risk" in ledgers else None)
    return wf
