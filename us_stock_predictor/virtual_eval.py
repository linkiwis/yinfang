"""虚拟实盘实战评估系统 MVP（virtual_eval/1）。

用现有最高层联动链路（测试时间窗 → 自动找搭配全评估池 → 组合选择 → 组合实测 →
基准/报告）做逐月历史回退，输出 7 类排序各自的虚拟账户：每类独立账户，top3 主账户 +
top5 敏感性账户，外加全池等天等权基准账户。

账户模型（冻结口径，不是逐组合平均）：
- 每个账户是策略 sleeve 账户：月初按该类 topN 选组合，每个组合是一个独立 sleeve；
  账户月初把资金等权分配到 N 个 sleeve。
- 每个 sleeve 用 combo_perf.evaluate 在整段评估期连续运行一次，拿到连续日收益与 blocks
  （含股票持仓、换手）；sleeve 日收益已扣自身股票级单边 10bp 换手费。
- 账户层：按 sleeve 当前净值计算份额；月初（as_of 收盘）调仓到等权目标，
  交易额 = Σ|目标市值 − 当前市值|，按 fee_bp 单边计账户调仓费；首月从现金建仓同样计 10bp；
  期末不清算。基准账户 100% 持有 cs_sign10，首日建仓计 10bp，之后不主动月调仓。
- 账户日净值 = Σ 份额 × sleeve 净值；sleeve 收益从 as_of 次日开始计入。
  sleeve 自身按 step 在月内继续再平衡，费用已内含；账户层不重复收 sleeve 内部换手费。

数据隔离（硬约束）：只允许写 data/virtual_eval/<run_id>/ 与 reports/virtual_eval/<run_id>/
（或显式注入的 test_root）；禁止写 factor_packs / workbench* / factor_silence /
factor_trials / 现有 reports/search_* 与 reports/walkforward_*。

子命令：
    run      逐月回退，产出账户净值/月收益/指标/换手与 manifest
    resume   续跑未完成月份与缺失 sleeve 缓存
    report   延迟调用 virtual_eval_report.render（报告模块由另一 Agent 提供）
"""
from __future__ import annotations

from .env import app_root

import argparse
import hashlib
import inspect
import json
import logging
import os
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import (
    combo_perf, combo_search, combo_specs, cs_combo, cs_screen,
    factor_runtime, factor_silence, workbench, config as cfgmod,
)
from .factor_pipeline import winsor_z, ic_series
from .walkforward_rank import (
    CLASSES, CLASS_KEYS, PARAM_RULE, class_value, dedup_pool, rank_top,
    resolve_eval_end, month_grid, _f,
)

ROOT = app_root()
DATA_ROOT = ROOT / "data" / "virtual_eval"
REPORT_ROOT = ROOT / "reports" / "virtual_eval"
CONTRACT_VERSION = "virtual_eval/1"
BENCH_ID = "bench_cs_sign10"
BENCH_PACK = "cs_sign10"

# 预算预设：quick / standard
BUDGETS = {
    "quick": {"max_evals": 120, "seeds": 3, "rounds": 4},
    "standard": {"max_evals": 600, "seeds": 5, "rounds": 6},
}

# 禁止写入的目录名片段（落在项目内即拒绝）
BANNED_PARTS = ("factor_packs", "factor_silence", "factor_trials", "workbench",
                "walkforward", "factor_catalog", "factor_leaderboard", "factor_playbook")

CODE_FINGERPRINT_FILES = (
    "virtual_eval.py", "combo_search.py", "combo_perf.py", "cs_screen.py",
    "cs_combo.py", "combo_specs.py", "workbench.py", "factor_silence.py",
)


class ContractError(Exception):
    """接口契约/口径/路径隔离校验失败；main 捕获后以退出码 2 结束。"""


# ---------- 基础工具 ----------

def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _version() -> str:
    try:
        return (ROOT / "VERSION").read_text(encoding="utf-8").strip()
    except OSError:
        return "unknown"


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _file_sha256(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_json_safe(v) for v in obj.tolist()]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if not np.isfinite(v) else v
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(_json_safe(payload), ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _assert_write_path(path: Path, test_root: str | Path | None = None) -> Path:
    """路径隔离守卫：只允许 data/virtual_eval、reports/virtual_eval 或显式 test_root 下。"""
    p = Path(path).resolve()
    allowed = [DATA_ROOT.resolve(), REPORT_ROOT.resolve()]
    if test_root:
        allowed.append(Path(test_root).resolve())
    if not any(p == a or a in p.parents for a in allowed):
        raise ContractError(f"写路径越出允许根目录：{p}")
    parts = [x.lower() for x in p.parts]
    for banned in BANNED_PARTS:
        if any(banned in part for part in parts):
            raise ContractError(f"写路径命中禁止目录 {banned}：{p}")
    return p


# ---------- 接口契约检查 ----------

def check_contract() -> dict:
    """集中核验被适配接口的签名与可调用性；契约漂移抛 ContractError。"""
    expected = {
        "combo_search.main": (combo_search.main, ["argv"]),
        "combo_perf.evaluate": (combo_perf.evaluate, ["spec", "cfg", "syms", "panel", "xz", "bench", "as_of"]),
        "cs_screen.build_full_panel": (cs_screen.build_full_panel, ["symbols", "horizon", "ids", "end_date"]),
        "cs_combo.run": (cs_combo.run, ["panel", "xz", "ids", "top_frac", "label", "mode", "step", "fee", "custom"]),
        "cs_combo.metrics": (cs_combo.metrics, ["daily"]),
        "cs_combo.bench_daily": (cs_combo.bench_daily, ["panel"]),
        "combo_specs.load_specs": (combo_specs.load_specs, ["cfg"]),
    }
    report: dict[str, dict] = {"contract_version": CONTRACT_VERSION, "checks": {}}
    for name, (obj, params) in expected.items():
        if not callable(obj):
            raise ContractError(f"接口不可调用：{name}")
        try:
            sig = inspect.signature(obj)
            have = list(sig.parameters)
        except (TypeError, ValueError) as exc:
            raise ContractError(f"无法读取 {name} 签名：{exc}")
        missing = [p for p in params if p not in have]
        if missing:
            raise ContractError(f"接口契约漂移：{name} 缺少参数 {missing}（现有 {have}）")
        report["checks"][name] = {"signature": str(sig), "status": "ok"}
    report["status"] = "ok"
    return report


def _code_fingerprint() -> dict:
    out = {}
    for fname in CODE_FINGERPRINT_FILES:
        f = Path(__file__).resolve().parent / fname
        out[fname] = _file_sha256(f) if f.exists() else "missing"
    return out


# ---------- 选样：fresh / reuse ----------

def _records_from_cache(cache: dict) -> list[dict]:
    return list(cache.get("records") or [])


def _records_from_month_doc(doc: dict) -> list[dict]:
    records = []
    for c in doc.get("candidates") or []:
        m = c.get("m") or {}
        records.append({
            "ids": list(c["ids"]), "mode": c["mode"],
            "top_frac": float(c["top_frac"]), "step": int(c["step"]),
            "full": {"sharpe": m.get("sharpe"), "annual": m.get("annual"), "maxdd": m.get("maxdd")},
            "tail": {"sharpe": m.get("tail_sharpe")},
            "recent": {"sharpe": m.get("recent_sharpe")},
            "score": m.get("score"), "robust": m.get("robust"),
            "years": {}, "fold_ok": 0,
        })
    return records


def _select_accounts(cands: list[dict], sorts: list[str], depths: list[int]) -> dict:
    """返回 {(cls, depth): [cand, ...]}，类内因子集不重复。"""
    out: dict[tuple[str, int], list[dict]] = {}
    for cls in sorts:
        for depth in depths:
            top = rank_top(cands, cls, depth)
            if len({c["key"] for c in top}) != len(top):
                raise ContractError(f"排序 {cls} 类内出现重复因子集")
            out[(cls, depth)] = top
    return out


def _spec_from_cand(cand: dict, fee_oneway: float) -> dict:
    return {
        "id": cand["key"], "factors": list(cand["ids"]),
        "weight_mode": cand["mode"], "top_frac": float(cand["top_frac"]),
        "rebalance_days": int(cand["step"]), "fee_oneway": fee_oneway, "weights": {},
    }


# ---------- sleeve 评估与缓存 ----------

def _sleeve_key(spec: dict) -> str:
    return "|".join(spec["factors"]) + f"|{spec['weight_mode']}|{spec['top_frac']}|{spec['rebalance_days']}"


def _eval_sleeve(spec: dict, cfg, panel, xz, bench, final_eval_end: str, fee_bp: float) -> dict:
    res = combo_perf.evaluate(spec, cfg=cfg, panel=panel, xz=xz, bench=bench, as_of=final_eval_end)
    daily = np.asarray(res["daily"], dtype=float)
    dates = pd.DatetimeIndex(res["dates"])
    # 未来函数硬校验：sleeve 有效收益日期不得晚于最终评估终点
    valid = np.flatnonzero(np.isfinite(daily))
    if len(valid) and str(dates[valid[-1]].date()) > final_eval_end:
        raise ContractError(f"sleeve {spec['id']} 收益日期晚于评估终点 {final_eval_end}")
    blocks = res.get("blocks") or []
    return {
        "spec": spec, "dates": [str(d.date()) for d in dates],
        "daily": [None if not np.isfinite(v) else float(v) for v in daily],
        "blocks": blocks, "K": int(res["K"]), "ids": list(res["ids"]),
        "window_end": res.get("window_end"),
    }


def _precompute(panel: dict, xz: np.ndarray) -> dict:
    """一次性预计算前向收益/日收益/全表 IC，供所有 sleeve 切片复用（与 combo_search.Engine 同口径）。"""
    close = panel["close"]
    fwd = np.full_like(close, np.nan)
    fwd[:-20] = close[20:] / close[:-20] - 1.0
    ret = np.full_like(close, np.nan)
    ret[1:] = close[1:] / close[:-1] - 1.0
    ic_all = ic_series(xz, fwd)
    return {"panel": panel, "xz": xz, "close": close, "ret": ret, "ic_all": ic_all,
            "dates": pd.DatetimeIndex(panel["dates"]), "ids": list(panel["ids"])}


def _run_with_blocks(pre: dict, ids: list[str], mode: str, top_frac: float,
                     step: int, fee: float) -> tuple[np.ndarray, list[dict], int]:
    """与 cs_combo.run 完全一致的再平衡循环，但用预计算 ic_all/ret，单次亚秒级；额外记录 blocks。"""
    cols = [pre["ids"].index(f) for f in ids]
    T, S = pre["close"].shape
    K = max(1, min(S, int(round(S * top_frac))))
    prev_w = np.zeros(S)
    daily = np.full(T, np.nan)
    xzc = pre["xz"][:, :, cols]
    cs_mode = "sign" if mode == "sign_equal" else ("ic" if mode == "ic" else "custom")
    blocks: list[dict] = []
    # 与 cs_combo.run 同口径：保留最后一个只到数据末日的短区块。
    for t in range(combo_search.WARMUP, T - 1, step):
        lo = max(0, t - combo_search.TRAIN_WIN - combo_search.SHIFT)
        hi = max(1, t - combo_search.SHIFT)
        w = np.nanmean(pre["ic_all"][lo:hi][:, cols], axis=0)
        w = np.where(np.isfinite(w), w, 0.0)
        if cs_mode == "custom":
            raise ContractError("快速路径不支持 custom 权重，请走 combo_perf.evaluate")
        if np.abs(w).sum() <= 0:
            w_f = np.ones(len(ids)) / len(ids)
        elif cs_mode == "sign":
            w_f = np.sign(w) / len(ids)
        else:
            w_f = w / np.abs(w).sum()
        score = np.nansum(xzc[t] * w_f[None, :], axis=1)
        score = np.where(np.isfinite(xzc[t]).any(axis=1), score, np.nan)
        ok = np.isfinite(score)
        if ok.sum() < K:
            continue
        top = np.argsort(-score[ok])[:K]
        idx = np.where(ok)[0][top]
        w = np.zeros(S)
        w[idx] = 1.0 / K
        turn = np.abs(w - prev_w).sum() * fee
        prev_w = w
        seg = slice(t + 1, min(t + 1 + step, T))
        r = np.nansum(np.where(np.isfinite(pre["ret"][seg]), pre["ret"][seg], 0.0) * w[None, :], axis=1)
        if len(r):
            r[0] -= turn
        daily[seg] = r
        denom = float(np.sum(score[idx]))
        shares: dict[str, float] = {}
        if abs(denom) > 1e-12:
            for j, fid in enumerate(ids):
                shares[fid] = round(float(np.nansum(w_f[j] * xzc[t, idx, j]) / denom), 4)
        blocks.append({
            "start": str(pre["dates"][t].date()),
            "turnover": round(float(turn / fee), 2) if fee > 0 else 0.0,
            "holdings": [pre["panel"]["symbols"][i] for i in idx],
            "score_mean": float(np.mean(score[idx])),
            "ret": float(np.nansum(r)) if len(r) else 0.0,
            "contrib": shares,
            "weights": {ids[j]: round(float(w_f[j]), 4) for j in range(len(ids))},
        })
    return daily, blocks, K


def _eval_sleeve_fast(spec: dict, pre: dict, final_eval_end: str) -> dict:
    """快速路径评估 sleeve；输出结构与 _eval_sleeve 一致。"""
    ids = list(spec["factors"])
    daily, blocks, K = _run_with_blocks(
        pre, ids, spec["weight_mode"], float(spec["top_frac"]),
        int(spec["rebalance_days"]), float(spec["fee_oneway"]))
    dates = pre["dates"]
    valid = np.flatnonzero(np.isfinite(daily))
    if len(valid) and str(dates[valid[-1]].date()) > final_eval_end:
        raise ContractError(f"sleeve {spec['id']} 收益日期晚于评估终点 {final_eval_end}")
    return {
        "spec": spec, "dates": [str(d.date()) for d in dates],
        "daily": [None if not np.isfinite(v) else float(v) for v in daily],
        "blocks": blocks, "K": int(K), "ids": ids,
        "window_end": str(dates[-1].date()),
    }


def _cross_check(sleeves: dict[str, dict], sleeve_specs: dict[str, dict], cfg, panel, xz,
                 bench, final_eval_end: str, n: int = 2) -> dict:
    """抽 n 个 sleeve 用 combo_perf.evaluate 慢路径复算，与快速/缓存日收益比对（<1e-10）。"""
    diffs: list[float] = []
    for key, sl in list(sleeves.items())[:n]:
        spec = sleeve_specs[key]
        ref = _eval_sleeve(spec, cfg, panel, xz, bench, final_eval_end, float(spec["fee_oneway"]))
        a = np.array([np.nan if v is None else v for v in sl["daily"]], dtype=float)
        b = np.array([np.nan if v is None else v for v in ref["daily"]], dtype=float)
        if len(a) != len(b):
            raise ContractError("快速/慢路径日期长度不一致")
        mask = np.isfinite(a) & np.isfinite(b)
        d = float(np.max(np.abs(a[mask] - b[mask]))) if mask.any() else 0.0
        diffs.append(d)
    max_diff = max(diffs) if diffs else 0.0
    if max_diff >= 1e-10:
        raise ContractError(f"快速路径与 combo_perf.evaluate 日收益最大差 {max_diff:.3e} ≥ 1e-10")
    return {"checked": len(diffs), "max_abs_diff": max_diff,
            "engine": "combo_search.Engine/ic_all+blocks"}


def _nav_series(sleeve: dict) -> pd.Series:
    daily = pd.Series([np.nan if v is None else float(v) for v in sleeve["daily"]],
                      index=pd.to_datetime(sleeve["dates"]))
    nav = pd.Series(np.ones(len(daily)), index=daily.index)
    prev = 1.0
    for i, r in enumerate(daily.values):
        if np.isfinite(r):
            prev *= 1.0 + r
        nav.iloc[i] = prev
    return nav


# ---------- 账户模拟 ----------

def _nav_at(nav: pd.Series, ts: pd.Timestamp) -> float:
    if ts in nav.index:
        v = nav.loc[ts]
    else:
        prior = nav.index[nav.index <= ts]
        if not len(prior):
            return 1.0
        v = nav.loc[prior[-1]]
    if not np.isfinite(v) or v <= 0:
        raise ContractError(f"sleeve 净值在 {ts.date()} 不可用（{v}）")
    return float(v)


def simulate_account(account_id: str, schedule: list[dict], sleeves: dict[str, dict],
                     fee: float, dates: pd.DatetimeIndex) -> dict:
    """按月初等权 sleeve 调仓模拟账户净值曲线。

    schedule: [{as_of, eval_end, sleeves: [sleeve_key, ...]}]
    返回 daily 序列、月度收益、交易记录、换手分解。
    """
    navs = {k: _nav_series(v) for k, v in sleeves.items()}
    holdings: dict[str, float] = {}
    cash = 1.0
    daily_rows: list[dict] = []
    trade_rows: list[dict] = []
    monthly: list[dict] = []
    acct_turnover: list[float] = []
    sleeve_turnover: list[float] = []
    prev_mv: float = 1.0

    for month in schedule:
        b = pd.Timestamp(month["as_of"])
        e = pd.Timestamp(month["eval_end"])
        if b not in dates:
            raise ContractError(f"选样日 {b.date()} 不在面板交易日内")
        cur = {sid: sh * _nav_at(navs[sid], b) for sid, sh in holdings.items()}
        pre_mv = cash + sum(cur.values())
        if pre_mv <= 0:
            raise ContractError(f"账户 {account_id} 在 {b.date()} 期初市值非正")
        target = month["sleeves"]
        n = len(target)
        if n == 0:
            raise ContractError(f"账户 {account_id} 在 {b.date()} 无目标 sleeve")
        tgt = {sid: pre_mv / n for sid in target}
        union = set(cur) | set(tgt)
        turnover_val = sum(abs(tgt.get(s, 0.0) - cur.get(s, 0.0)) for s in union)
        cost = turnover_val * fee
        post_mv = pre_mv - cost
        if post_mv <= 0:
            raise ContractError(f"账户 {account_id} 扣费后市值非正（{b.date()}）")
        acct_turnover.append(turnover_val / pre_mv)

        # 费用按各 sleeve 调仓前成交额占比分摊，trades.cost 合计与实际扣费做平
        def _alloc(delta_pre: float) -> float:
            return cost * abs(delta_pre) / turnover_val if turnover_val > 0 else 0.0

        new_holdings: dict[str, float] = {}
        for sid in target:
            nav_b = _nav_at(navs[sid], b)
            tmv = post_mv / n
            new_holdings[sid] = tmv / nav_b
            old_v = float(cur.get(sid, 0.0))
            trade_rows.append({
                "month": str(b.date()), "date": str(b.date()), "account": account_id,
                "sleeve": sid, "action": "rebalance" if sid in cur else "buy",
                "old_value": round(old_v, 8),
                "target_value": round(tmv, 8),
                "delta": round(tmv - old_v, 8),
                "cost": round(_alloc(tgt[sid] - old_v), 8),
            })
        for sid, old_v in cur.items():
            if sid not in target:
                trade_rows.append({
                    "month": str(b.date()), "date": str(b.date()), "account": account_id,
                    "sleeve": sid, "action": "drop", "old_value": round(float(old_v), 8),
                    "target_value": 0.0, "delta": round(-float(old_v), 8),
                    "cost": round(_alloc(-float(old_v)), 8),
                })
        holdings = new_holdings
        cash = 0.0
        # 收益基准保持调仓前市值 pre_mv；建仓/调仓费体现在首日市值相对 pre_mv 的回落里，
        # 保证月收益 = 当月日收益链乘积，且总收益 = 各月链乘积（1e-10 一致）。
        prev_mv = pre_mv

        # sleeve 内部换手：每个 sleeve 当月 blocks 平均换手 × 权重(1/n)，再跨 sleeve 求和
        sleeve_block_means: list[float] = []
        for sid in target:
            blks = [float(blk.get("turnover") or 0.0)
                    for blk in sleeves[sid].get("blocks") or []
                    if str(b.date()) <= str(blk.get("start") or "") <= str(e.date())]
            if blks:
                sleeve_block_means.append(float(np.mean(blks)) / n)
        sleeve_turnover.append(float(sum(sleeve_block_means)))

        seg = dates[(dates > b) & (dates <= e)]
        seg_ret: list[float] = []
        for d in seg:
            mv = sum(sh * _nav_at(navs[sid], d) for sid, sh in holdings.items())
            ret = mv / prev_mv - 1.0
            daily_rows.append({"date": str(d.date()), "nav": float(mv), "ret": float(ret)})
            seg_ret.append(float(ret))
            prev_mv = mv
        month_total = float(np.prod([1 + r for r in seg_ret]) - 1.0) if seg_ret else None
        monthly.append({"month": str(b.date()), "month_key": str(b.date())[:7], "ret": month_total})

    return {"daily": daily_rows, "monthly": monthly, "trades": trade_rows,
            "account_turnover": acct_turnover, "sleeve_turnover": sleeve_turnover}


def simulate_benchmark(sleeve: dict, dates: pd.DatetimeIndex, grid: list[tuple[str, str]],
                       fee: float) -> dict:
    """基准账户：100% cs_sign10，首日建仓计 10bp，之后不主动月调仓；月度按网格窗口切分。"""
    daily = pd.Series([np.nan if v is None else float(v) for v in sleeve["daily"]],
                       index=pd.to_datetime(sleeve["dates"]))
    first_as_of, final_eval_end = grid[0][0], grid[-1][1]
    booked = dates[(dates > pd.Timestamp(first_as_of)) & (dates <= pd.Timestamp(final_eval_end))]
    daily_rows, monthly = [], []
    prev_mv = 1.0
    first = True
    ret_by_date: dict[str, float] = {}
    for d in booked:
        if d in daily.index and np.isfinite(daily.loc[d]):
            r = float(daily.loc[d])
            if first:
                r -= fee
                first = False
        else:
            r = 0.0
        mv = prev_mv * (1 + r)
        ret = mv / prev_mv - 1.0
        daily_rows.append({"date": str(d.date()), "nav": float(mv), "ret": float(ret)})
        ret_by_date[str(d.date())] = float(ret)
        prev_mv = mv
    for as_of, eval_end in grid:
        seg = [ret_by_date[str(d.date())] for d in dates[(dates > pd.Timestamp(as_of)) & (dates <= pd.Timestamp(eval_end))]]
        monthly.append({"month": as_of, "month_key": as_of[:7],
                        "ret": float(np.prod([1 + x for x in seg]) - 1.0) if seg else None})
    return {"daily": daily_rows, "monthly": monthly, "trades": [],
            "account_turnover": [fee], "sleeve_turnover": [0.0]}


# ---------- 指标 ----------

def _perf_metrics(daily_rows: list[dict], monthly: list[dict], bench_monthly: list[dict],
                  acct_turn: list[float], sleeve_turn: list[float]) -> dict:
    rets = np.array([r["ret"] for r in daily_rows if r["ret"] is not None], dtype=float)
    navs = np.array([r["nav"] for r in daily_rows], dtype=float)
    # 起始现金净值为 1.0；首日收益与首月建仓费均计入，不能用 navs[0] 当起点
    total = float(navs[-1] - 1.0) if len(navs) else None
    days = int(len(rets))
    annual = float((1 + total) ** (252 / days) - 1.0) if total is not None and days > 1 else None
    sharpe = None
    if days >= 2 and rets.std(ddof=1) > 1e-12:
        sharpe = float(rets.mean() / rets.std(ddof=1) * np.sqrt(252))
    eq = np.cumprod(1 + rets) if days else np.array([])
    maxdd = float((eq / np.maximum.accumulate(eq) - 1).min()) if days else None
    vol = float(rets.std(ddof=1) * np.sqrt(252)) if days >= 2 else None

    m_ret = [m["ret"] for m in monthly if m["ret"] is not None]
    b_map = {m["month"]: m["ret"] for m in bench_monthly}
    excess, beat = [], 0
    for m in monthly:
        br = b_map.get(m["month"])
        if m["ret"] is not None and br is not None:
            excess.append(m["ret"] - br)
            if m["ret"] > br:
                beat += 1
    mean_excess = float(np.mean(excess)) if excess else None
    ir = None
    if len(excess) >= 2 and np.std(excess, ddof=1) > 1e-12:
        ir = float(np.mean(excess) / np.std(excess, ddof=1) * np.sqrt(12))
    n_months = len(monthly)

    def _ann(seq):
        return float(np.mean(seq) * 12) if seq else None

    return {
        "days": days, "n_months": n_months, "total_return": total, "annual": annual,
        "sharpe": sharpe, "maxdd": maxdd, "vol_annual": vol,
        "win_month_pos": int(sum(x > 0 for x in m_ret)),
        "win_month_beat": beat, "mean_monthly_ret": float(np.mean(m_ret)) if m_ret else None,
        "mean_monthly_excess": mean_excess, "ir_monthly": ir,
        "turnover_account_oneway": float(np.mean(acct_turn)) if acct_turn else None,
        "turnover_sleeve_internal": float(np.mean(sleeve_turn)) if sleeve_turn else None,
        "turnover_total": (float(np.mean(acct_turn)) + float(np.mean(sleeve_turn))) if acct_turn and sleeve_turn else None,
        "turnover_account_annual": _ann(acct_turn),
        "turnover_sleeve_annual": _ann(sleeve_turn),
        "turnover_total_annual": (_ann(acct_turn) + _ann(sleeve_turn)) if acct_turn and sleeve_turn else None,
    }


# ---------- run 编排 ----------

def _make_run_id(budget: str) -> str:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    rand = "".join(random.choices("0123456789abcdef", k=4))
    return f"veval_{stamp}_{budget}_{rand}"


def _grid_from_range(cfg, start: str, end: str) -> list[tuple[str, str]]:
    full = month_grid(cfg, start=start, n=12)
    return [(a, e) for a, e in full if pd.Timestamp(a) <= pd.Timestamp(end)]


def _setup_dirs(run_id: str, test_root: str | None = None) -> dict[str, Path]:
    base = Path(test_root) if test_root else DATA_ROOT
    rep_base = Path(test_root) / "reports" if test_root else REPORT_ROOT
    dirs = {
        "data": base / run_id, "report": rep_base / run_id,
        "months": base / run_id / "months", "specs": base / run_id / "specs",
        "daily": base / run_id / "daily", "trades": base / run_id / "trades",
        "metrics": base / run_id / "metrics", "cache": base / run_id / "cache",
        "sleeves": base / run_id / "cache" / "sleeves", "logs": base / run_id / "logs",
    }
    for key, d in dirs.items():
        _assert_write_path(d, test_root)
        d.mkdir(parents=True, exist_ok=True)
    return dirs


def _load_reuse_months(reuse_dir: Path, grid: list[tuple[str, str]]) -> dict[str, dict]:
    out = {}
    for as_of, _ in grid:
        mk = as_of[:7]
        f = reuse_dir / "months" / f"{mk}.json"
        if not f.exists():
            raise ContractError(f"复用选样缺少月份文件：{f}")
        doc = json.loads(f.read_text(encoding="utf-8"))
        if doc.get("cutoff") != as_of:
            raise ContractError(f"复用月份 {mk} cutoff={doc.get('cutoff')} 与网格 {as_of} 不一致")
        doc["_source_sha256"] = _file_sha256(f)
        out[mk] = doc
    return out


def _month_cache_valid(dirs: dict[str, Path], mk: str, as_of: str) -> bool:
    """resume 时校验该月 months/<mk>.json 与 cache/<mk>.json 均在且口径一致。"""
    month_f = dirs["months"] / f"{mk}.json"
    cache_f = dirs["cache"] / f"{mk}.json"
    if not (month_f.exists() and cache_f.exists()):
        return False
    mdoc = json.loads(month_f.read_text(encoding="utf-8"))
    if mdoc.get("cutoff") != as_of:
        raise ContractError(f"resume 月份 {mk} cutoff 不一致：{mdoc.get('cutoff')} != {as_of}")
    cache = json.loads(cache_f.read_text(encoding="utf-8"))
    if cache.get("window_end") != as_of:
        raise ContractError(f"resume cache window_end={cache.get('window_end')} != {as_of}")
    return True


def _write_month_artifacts(dirs: dict[str, Path], mk: str, sel: dict, sorts: list[str]) -> None:
    """选样当月即落盘 months/<mk>.json 与 specs/<mk>.json，供 resume 识别已完成月份。"""
    month_payload = {
        "month_key": mk, "cutoff": sel["as_of"], "eval_end": sel["eval_end"],
        "accounts": {}, "bench": BENCH_ID,
    }
    specs_payload = {"month_key": mk, "cutoff": sel["as_of"], "eval_end": sel["eval_end"],
                     "param_rule": PARAM_RULE, "candidates": []}
    for (cls, depth), cands_top in sel["accounts"].items():
        aid = f"{cls}_top{depth}"
        month_payload["accounts"][aid] = {
            "class": cls, "depth": depth, "sleeves": [
                {"rank": i + 1, "ids": c["ids"], "n_factors": c["n_factors"],
                 "mode": c["mode"], "top_frac": c["top_frac"], "step": c["step"],
                 "select_metric": class_value(c["raw"], cls), "weight": 1.0 / len(cands_top)}
                for i, c in enumerate(cands_top)],
        }
    for c in sel["cands"]:
        specs_payload["candidates"].append({
            "key": c["key"], "ids": c["ids"], "n_factors": c["n_factors"],
            "mode": c["mode"], "top_frac": c["top_frac"], "step": c["step"],
            "m": {cls: class_value(c["raw"], cls) for cls in sorts}})
    _atomic_write_json(dirs["months"] / f"{mk}.json", month_payload)
    _atomic_write_json(dirs["specs"] / f"{mk}.json", specs_payload)


def run_pipeline(args, test_root: str | None = None) -> int:
    contract = check_contract()
    budget = BUDGETS[args.budget]
    max_evals = args.max_evals or budget["max_evals"]
    seeds = args.seeds or budget["seeds"]
    rounds = args.rounds or budget["rounds"]
    fee = float(args.fee_bp) / 1e4
    sorts = [s.strip() for s in args.sorts.split(",") if s.strip()]
    depths = [int(x) for x in args.depths.split(",") if x.strip()]
    for cls in sorts:
        if cls not in CLASS_KEYS:
            raise ContractError(f"未知排序类：{cls}")
    for d in depths:
        if d not in (3, 5):
            raise ContractError(f"深度仅支持 3/5，收到 {d}")

    run_id = args.run_id or _make_run_id(args.budget)
    dirs = _setup_dirs(run_id, test_root)
    if (dirs["data"] / "manifest.json").exists() and not args.resume:
        raise ContractError(f"run_id {run_id} 已存在；续跑请加 --resume")

    cfg = workbench.cfg_for(args.workbench, cfgmod.load_config())
    grid = _grid_from_range(cfg, args.start, args.end)
    if not grid:
        raise ContractError("网格为空：检查 --start/--end")

    log_path = dirs["logs"] / "run.log"
    logger = logging.getLogger(f"veval.{run_id}")
    logger.setLevel(logging.INFO)
    # 重复使用同一 run_id 时，先关闭旧 FileHandler 再移除，避免句柄泄漏。
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        try:
            handler.close()
        except Exception:
            pass
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(fh)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(sh)

    total_months = len(grid)
    print(f"PROGRESS phase=prepare done=0 total={total_months} msg=contract_ok run_id={run_id}", flush=True)
    logger.info("契约检查通过；网格 %d 期；预算 evals=%d seeds=%d rounds=%d fee=%.4f",
                total_months, max_evals, seeds, rounds, fee)

    final_eval_end = grid[-1][1]

    # ---- 前置 running manifest：取消/中断后 resume 有参数可恢复（M1）----
    manifest = {
        "run_id": run_id, "status": "running", "version": _version(),
        "contract_version": CONTRACT_VERSION, "created_at": _now(), "updated_at": _now(),
        "params": {"start": args.start, "end": args.end, "sorts": sorts, "depths": depths,
                   "budget": args.budget, "max_evals": max_evals, "seeds": seeds,
                   "rounds": rounds, "fee_bp": args.fee_bp, "workbench": args.workbench},
        "grid": [{"as_of": a, "eval_end": e} for a, e in grid],
        "panel_fingerprint": None, "code_fingerprint": _code_fingerprint(),
        "contract_check": contract,
        "selection_source": {"mode": "reused" if args.reuse_months else "fresh",
                             "source": str(args.reuse_months) if args.reuse_months else None,
                             "files": {}},
        "fee_basis": "sleeve 内部单边 10bp 已含在日收益；账户月初调仓按成交额单边 fee_bp；首月建仓计 10bp；期末不清算；基准首日建仓 10bp 后不主动月调仓。",
        "sleeve_engine": "combo_search.Engine/ic_all+blocks",
        "fast_check": None, "accounts": [], "error": None, "stage": "prepare",
    }
    _atomic_write_json(dirs["data"] / "manifest.json", manifest)

    def _fail(exc: BaseException) -> None:
        """M5：异常落 failed manifest（含 error/stage），不写 metrics/报告。"""
        manifest["status"] = "failed"
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        manifest["updated_at"] = _now()
        try:
            _atomic_write_json(dirs["data"] / "manifest.json", manifest)
        except Exception:
            pass

    try:
        # ---- 选样 ----
        selection: dict[str, dict] = {}
        source_info = manifest["selection_source"]
        reuse_docs: dict[str, dict] = {}
        if args.reuse_months:
            reuse_docs = _load_reuse_months(Path(args.reuse_months), grid)
            source_info["files"] = {mk: doc["_source_sha256"] for mk, doc in reuse_docs.items()}

        for mi, (as_of, eval_end) in enumerate(grid, 1):
            mk = as_of[:7]
            cache_f = dirs["cache"] / f"{mk}.json"
            if args.resume and _month_cache_valid(dirs, mk, as_of):
                # M1：该月 cache 与月份产物均在且校验通过，跳过搜索/选样，仅重算账户/metrics
                cache = json.loads(cache_f.read_text(encoding="utf-8"))
                records = _records_from_cache(cache)
                source_info["files"][mk] = _file_sha256(cache_f)
            elif args.reuse_months:
                doc = reuse_docs[mk]
                records = _records_from_month_doc(doc)
                source_info["files"][mk] = doc["_source_sha256"]
            else:
                search_dir = dirs["report"] / "search" / mk
                _assert_write_path(search_dir, test_root)
                argv = ["--as-of", as_of, "--workbench", args.workbench,
                        "--max-evals", str(max_evals), "--seeds", str(seeds),
                        "--rounds", str(rounds), "--fee-bp", str(args.fee_bp),
                        "--no-save", "--write-top", "0",
                        "--export-cache", str(cache_f), "--report-dir", str(search_dir),
                        "--tag", f"veval_{mk}"]
                logf = (dirs["logs"] / f"search_{mk}.log").open("w", encoding="utf-8")
                old_stdout = sys.stdout
                try:
                    sys.stdout = logf
                    rc = combo_search.main(argv)
                finally:
                    sys.stdout = old_stdout
                    logf.close()
                if rc != 0:
                    raise ContractError(f"combo_search 退出码 {rc}（{mk}）")
                cache = json.loads(cache_f.read_text(encoding="utf-8"))
                if cache.get("window_end") != as_of:
                    raise ContractError(f"cache window_end={cache.get('window_end')} != as_of={as_of}")
                records = _records_from_cache(cache)
                source_info["files"][mk] = _file_sha256(cache_f)

            cands = dedup_pool(records)
            accounts = _select_accounts(cands, sorts, depths)
            selection[mk] = {"as_of": as_of, "eval_end": eval_end, "cands": cands, "accounts": accounts}
            _write_month_artifacts(dirs, mk, selection[mk], sorts)
            logger.info("%s 候选 %d 个（原始记录 %d）", mk, len(cands), len(records))
            print(f"PROGRESS phase=search month={mk} done={mi} total={total_months} msg=candidates={len(cands)}", flush=True)

        # ---- 面板（截止最终评估终点）----
        manifest["stage"] = "panel"
        syms = [w["symbol"].upper() for w in cfg.get("watchlist", [])]
        paused = factor_silence.paused_ids(args.workbench)
        allowed_ids = [f for f in factor_runtime.supported_ids() if f not in paused]
        panel = cs_screen.build_full_panel(syms, ids=allowed_ids, end_date=final_eval_end)
        if str(pd.to_datetime(panel["dates"])[-1].date()) > final_eval_end:
            raise ContractError(f"面板截止晚于最终评估终点 {final_eval_end}")
        xz = winsor_z(panel["x"])
        bench = cs_combo.bench_daily(panel)
        dates = pd.DatetimeIndex(panel["dates"])
        pre = _precompute(panel, xz)

        panel_fp = {
            "symbols": list(panel["symbols"]),
            "dates": [str(d.date()) for d in dates],
            "close_sha256": _sha256_bytes(np.ascontiguousarray(panel["close"]).tobytes()),
            "xz_sha256": _sha256_bytes(np.ascontiguousarray(xz).tobytes()),
            "composition": "symbols+dates+close+xz(winsor_z)",
            "n_symbols": len(panel["symbols"]), "n_days": len(dates),
            "n_factors": len(panel["ids"]), "window_end": str(dates[-1].date()),
        }
        manifest["panel_fingerprint"] = panel_fp
        manifest["stage"] = "sleeves"
        manifest["updated_at"] = _now()
        _atomic_write_json(dirs["data"] / "manifest.json", manifest)

        # ---- sleeve 评估（带缓存）----
        sleeves: dict[str, dict] = {}
        sleeve_specs: dict[str, dict] = {}
        total_sleeves = sum(len(v) for sel in selection.values() for v in sel["accounts"].values())
        done = 0
        bench_spec = combo_specs.load_specs(cfg).get(BENCH_PACK)
        if not bench_spec:
            raise ContractError(f"基准组合 {BENCH_PACK} 不存在")

        def get_sleeve(spec: dict) -> str:
            key = _sleeve_key(spec)
            if key in sleeves:
                return key
            cache_f = dirs["sleeves"] / f"{hashlib.sha1(key.encode()).hexdigest()[:16]}.json"
            if cache_f.exists():
                cached = json.loads(cache_f.read_text(encoding="utf-8"))
                if cached.get("panel_fp") == panel_fp["close_sha256"] + ":" + panel_fp["xz_sha256"]:
                    sleeves[key] = cached["sleeve"]
                    sleeve_specs[key] = spec
                    return key
            if spec.get("weight_mode") == "custom":
                res = _eval_sleeve(spec, cfg, panel, xz, bench, final_eval_end, fee)
                engine_tag = "combo_perf.evaluate"
            else:
                res = _eval_sleeve_fast(spec, pre, final_eval_end)
                engine_tag = "fast1"
            sleeves[key] = res
            sleeve_specs[key] = spec
            _atomic_write_json(cache_f, {"panel_fp": panel_fp["close_sha256"] + ":" + panel_fp["xz_sha256"],
                                         "engine": engine_tag, "spec": spec, "sleeve": res})
            return key

        # 收集全部目标 spec
        account_schedule: dict[str, list[dict]] = {}
        account_meta: dict[str, dict] = {}
        for mk, sel in selection.items():
            for (cls, depth), cands_top in sel["accounts"].items():
                aid = f"{cls}_top{depth}"
                specs = [_spec_from_cand(c, fee) for c in cands_top]
                keys = [get_sleeve(s) for s in specs]
                account_schedule.setdefault(aid, []).append(
                    {"as_of": sel["as_of"], "eval_end": sel["eval_end"], "sleeves": keys})
                account_meta[aid] = {"class": cls, "depth": depth, "bench": BENCH_ID}

        print(f"PROGRESS phase=sleeves done={len(sleeves)} total={total_sleeves} msg=evaluated", flush=True)
        logger.info("独立 sleeve 缓存 %d 个；账户 %d 个", len(sleeves), len(account_schedule) + 1)

        # ---- 基准 sleeve（慢路径适配层）----
        bench_spec["fee_oneway"] = fee
        bench_sleeve = _eval_sleeve(bench_spec, cfg, panel, xz, bench, final_eval_end, fee)

        # ---- 快速路径交叉校验：抽 2 个 sleeve 与 combo_perf.evaluate 比对 ----
        fast_check = _cross_check(sleeves, sleeve_specs, cfg, panel, xz, bench, final_eval_end)

        # ---- 模拟账户 ----
        manifest["stage"] = "simulate"
        first_as_of = grid[0][0]
        results: dict[str, dict] = {}
        for aid, schedule in account_schedule.items():
            results[aid] = simulate_account(aid, schedule, sleeves, fee, dates)
        results[BENCH_ID] = simulate_benchmark(bench_sleeve, dates, grid, fee)

        bench_monthly = results[BENCH_ID]["monthly"]
        summary_rows, monthly_rows, daily_rows, nav_wide = [], [], [], {}

        for aid, res in results.items():
            meta = account_meta.get(aid, {"class": "bench", "depth": 0, "bench": ""})
            m = _perf_metrics(res["daily"], res["monthly"], bench_monthly,
                              res["account_turnover"], res["sleeve_turnover"])
            row = {"account": aid, "class": meta["class"], "depth": meta["depth"], **m,
                   "bench_id": BENCH_ID}
            summary_rows.append(row)
            for mr in res["monthly"]:
                br = next((b["ret"] for b in bench_monthly if b["month"] == mr["month"]), None)
                monthly_rows.append({"account": aid, "month": mr["month"],
                                      "month_key": mr.get("month_key", mr["month"][:7]),
                                      "ret": mr["ret"], "bench_ret": br,
                                      "excess": None if mr["ret"] is None or br is None else mr["ret"] - br})
            for dr in res["daily"]:
                daily_rows.append({"account": aid, "date": dr["date"], "nav": dr["nav"], "ret": dr["ret"]})
        daily_df = pd.DataFrame(daily_rows)
        daily_df.to_csv(dirs["daily"] / "daily.csv", index=False, encoding="utf-8-sig")

        wide = daily_df.pivot(index="date", columns="account", values="nav").reset_index()
        wide.to_csv(dirs["daily"] / "nav_wide.csv", index=False, encoding="utf-8-sig")

        trades_rows = []
        for res in results.values():
            trades_rows.extend(res["trades"])
        pd.DataFrame(trades_rows).to_csv(dirs["trades"] / "account_trades.csv", index=False, encoding="utf-8-sig")

        sleeve_reb_rows = []
        for aid, schedule in account_schedule.items():
            weight = 1.0 / int(account_meta[aid]["depth"])
            for month in schedule:
                b, e = month["as_of"], month["eval_end"]
                for sid in month["sleeves"]:
                    sl = sleeves[sid]
                    for blk in sl.get("blocks") or []:
                        bs = str(blk.get("start") or "")
                        if b <= bs <= e:
                            sleeve_reb_rows.append({
                                "month": b, "account": aid, "sleeve": sid, "date": bs,
                                "holdings": " ".join(blk.get("holdings") or []),
                                "turnover": blk.get("turnover"), "ret": blk.get("ret"),
                                "weight": round(weight, 6),
                                "weights": json.dumps(blk.get("weights") or {}, ensure_ascii=False)})
        pd.DataFrame(sleeve_reb_rows).to_csv(dirs["trades"] / "sleeve_rebalances.csv",
                                             index=False, encoding="utf-8-sig")

        summary_df = pd.DataFrame(summary_rows)
        summary_df.to_csv(dirs["metrics"] / "summary.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(monthly_rows).to_csv(dirs["metrics"] / "monthly.csv", index=False, encoding="utf-8-sig")

        # ---- manifest completed ----
        manifest["status"] = "completed"
        manifest["accounts"] = list(results.keys())
        manifest["fast_check"] = fast_check
        manifest["stage"] = "done"
        manifest["updated_at"] = _now()
        _atomic_write_json(dirs["data"] / "manifest.json", manifest)

        readme = _readme(manifest)
        _atomic_write_text(dirs["data"] / "README.md", readme)

        print(f"RUN_ID={run_id}", flush=True)
        print(f"DATA_DIR={dirs['data']}", flush=True)
        print(f"REPORT_DIR={dirs['report']}", flush=True)
        print(f"REPORT_PATH={dirs['report']}", flush=True)
        logger.info("完成：%d 账户，%d 个月", len(results), total_months)
        return 0
    except Exception as exc:
        _fail(exc)
        raise


def _readme(manifest: dict) -> str:
    return (
        f"# virtual_eval 运行 {manifest['run_id']}\n\n"
        f"- 契约版本：{manifest['contract_version']}；软件版本：{manifest['version']}\n"
        f"- 选样来源：{manifest['selection_source']['mode']}\n"
        f"- 费用口径：{manifest['fee_basis']}\n\n"
        "## 输出 schema\n\n"
        "- `daily/daily.csv`：account,date,nav,ret\n"
        "- `daily/nav_wide.csv`：date 列 + 各账户 nav\n"
        "- `trades/account_trades.csv`：month,date,account,sleeve,action,old_value,target_value,delta,cost\n"
        "- `trades/sleeve_rebalances.csv`：month,account,sleeve,date,holdings,turnover,ret,weight（blocks 含股票持仓）\n"
        "- `metrics/summary.csv`：账户级净值/年化/夏普/回撤/月胜率/超额/IR/换手分解\n"
        "- `metrics/monthly.csv`：account,month,month_key,ret,bench_ret,excess\n"
        "- `months/<YYYY-MM>.json`：选样与 sleeve 权重；`specs/<YYYY-MM>.json`：候选排序依据\n"
        "- `cache/<YYYY-MM>.json`：fresh 搜索 cache；`cache/sleeves/<key>.json`：sleeve 结果缓存\n"
    )


def resume_run(args, test_root: str | None = None) -> int:
    """续跑：从 manifest 恢复参数，复用已落盘的 sleeve 缓存与月份产物，只补缺失部分。"""
    base = Path(test_root) if test_root else DATA_ROOT
    run_dir = base / args.run_id
    mf = run_dir / "manifest.json"
    if not mf.exists():
        raise ContractError(f"resume 找不到 manifest：{mf}")
    manifest = json.loads(mf.read_text(encoding="utf-8"))
    if manifest.get("status") == "completed":
        print(f"run {args.run_id} 已完成（completed），不重算", flush=True)
        return 0
    prm = manifest.get("params") or {}
    src = manifest.get("selection_source") or {}
    args.start = prm.get("start", "2025-10-31")
    args.end = prm.get("end", "2026-09-30")
    args.sorts = ",".join(prm.get("sorts") or CLASS_KEYS)
    args.depths = ",".join(str(x) for x in (prm.get("depths") or [3, 5]))
    args.fee_bp = prm.get("fee_bp", 10.0)
    args.workbench = prm.get("workbench", workbench.DEFAULT_ID)
    args.budget = prm.get("budget", "quick")
    args.max_evals = prm.get("max_evals")
    args.seeds = prm.get("seeds")
    args.rounds = prm.get("rounds")
    args.reuse_months = src.get("source")
    args.resume = True
    return run_pipeline(args, test_root=test_root)


def report_run(args) -> int:
    run_dir = DATA_ROOT / args.run_id
    if not run_dir.exists():
        raise ContractError(f"run_id 不存在：{args.run_id}")
    try:
        from . import virtual_eval_report  # type: ignore
    except ImportError as exc:
        raise ContractError(f"报告模块 virtual_eval_report 尚不存在：{exc}")
    if not hasattr(virtual_eval_report, "render"):
        raise ContractError("virtual_eval_report 缺少 render(run_dir, out_dir)")
    out_dir = REPORT_ROOT / args.run_id
    _assert_write_path(out_dir)
    path = virtual_eval_report.render(run_dir, out_dir)
    print(f"RUN_ID={args.run_id}", flush=True)
    print(f"REPORT_PATH={path}", flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="virtual-eval", description="虚拟实盘实战评估系统 MVP")
    sub = ap.add_subparsers(dest="command", required=True)

    rp = sub.add_parser("run", help="逐月回退跑账户评估")
    rp.add_argument("--start", required=True)
    rp.add_argument("--end", required=True)
    rp.add_argument("--budget", choices=list(BUDGETS), default="quick")
    rp.add_argument("--sorts", default=",".join(CLASS_KEYS))
    rp.add_argument("--depths", default="3,5")
    rp.add_argument("--workbench", default=workbench.DEFAULT_ID)
    rp.add_argument("--fee-bp", type=float, default=10.0)
    rp.add_argument("--reuse-months", default=None)
    rp.add_argument("--run-id", default=None)
    rp.add_argument("--resume", action="store_true")
    rp.add_argument("--max-evals", type=int, default=None)
    rp.add_argument("--seeds", type=int, default=None)
    rp.add_argument("--rounds", type=int, default=None)

    rsp = sub.add_parser("resume", help="续跑未完成月份")
    rsp.add_argument("--run-id", required=True)
    rsp.add_argument("--workbench", default=workbench.DEFAULT_ID)
    rsp.add_argument("--fee-bp", type=float, default=10.0)

    rep = sub.add_parser("report", help="调用报告模块渲染（延迟 import）")
    rep.add_argument("--run-id", required=True)

    args = ap.parse_args(argv)
    try:
        if args.command == "run":
            return run_pipeline(args)
        if args.command == "resume":
            return resume_run(args)
        return report_run(args)
    except ContractError as exc:
        print(f"[virtual-eval] {exc}", file=sys.stderr, flush=True)
        return 2
    except Exception as exc:
        print(f"[virtual-eval] 未预期错误：{type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
