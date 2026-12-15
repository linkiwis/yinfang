"""逐月全评估池排序的样本外预测力研究（walk-forward rank study）。

口径（与任务定义一一对应，禁止未来函数）：
- 每月在截止日（as-of）当天调用 combo_search 生产同款搜索链路，导出全量 Engine.cache；
- 同一因子集若有多条参数记录，取截止日前 full.sharpe 最大者（并列看 robust，再按 top_frac/step）；
- 七种排序共用去重后的同一候选池：robust / score / recent_sharpe / tail_sharpe / sharpe / annual / maxdd；
- 每类取前 3（主测）与前 5（敏感性）；下月实测窗口 (as-of, eval_end]，自建仓、按 step 再平衡、
  单边 10bp 换手，收益从 t+1 起算；窗口指标自实现，不走 cs_combo.metrics 的 30 日门槛；
- 同月等权基准：窗口内全部标的天天等权日收益（nanmean，无费用）；
- 强者恒强：用截止 eval_end 的面板重新 evaluate，记录“截至下月末”的同口径指标。

子命令：
    month     跑单个选样月（--as-of YYYY-MM-DD），输出 months/<YYYY-MM>.json + logs/<YYYY-MM>.log
    aggregate 汇总 months/*.json 出 detail/ic/ic_summary/pairwise/strong/overlap/summary CSV + summary.json

不引入 scipy；Spearman 用 pandas rank + pearson 等价实现。
"""
from __future__ import annotations

from .env import app_root

import argparse
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import combo_perf, config as cfgmod, workbench
from .combo_search import Engine, SHIFT, TRAIN_WIN
from .cs_combo import bench_daily
from .cross_section import _spearman

ROOT = app_root()

CLASSES = [
    ("robust", "稳健分"),
    ("score", "目标分"),
    ("recent_sharpe", "最近窗口夏普"),
    ("tail_sharpe", "后40%夏普"),
    ("sharpe", "全区间夏普"),
    ("annual", "全区间年化"),
    ("maxdd", "最大回撤(越接近0越好)"),
]
CLASS_KEYS = [k for k, _ in CLASSES]
DEPTHS = (3, 5)
PARAM_RULE = ("同一因子集(sorted ids)的多条参数记录：优先取截止日前 full.sharpe 最大者；"
              "并列取 robust 最大；再并列按 (top_frac 升序, step 升序)。NaN 指标排最后。")


class WalkforwardError(Exception):
    """口径/未来函数校验失败；main 捕获后以退出码 2 结束。"""


# ---------- 基础工具 ----------

def _f(x):
    """转 float；NaN/Inf/None 一律返回 None。"""
    try:
        v = float(x)
        return v if np.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _version() -> str:
    try:
        return (ROOT / "VERSION").read_text(encoding="utf-8").strip()
    except OSError:
        return "unknown"


def resolve_eval_end(cfg, as_of: str) -> str:
    """as-of 的下一个自然月月末，对齐到不晚于该日的最后一个真实交易日。

    先把日期顺延到下一个自然月，再取该月最后一天；不能用上月月末日号被钳到 30/28 的结果当月末，
    最后快照到 ≤ 该月末的最后一个真实交易日。
    """
    next_month = combo_perf.shift_month(as_of, 1)
    last_day = combo_perf.month_end(next_month)
    dates = combo_perf.trading_dates(cfg)
    prior = dates[dates <= pd.Timestamp(last_day)]
    if not len(prior):
        raise WalkforwardError(f"截止 {as_of} 之后没有可用交易日作为评估终点")
    return str(prior[-1].date())


def month_grid(cfg, start="2025-10-31", n=12):
    """12 个选样月网格：返回 [(as_of, eval_end), ...]，全部对齐真实交易日。"""
    out = []
    d = pd.Timestamp(start)
    for _ in range(n):
        me = combo_perf.month_end(d)
        as_of = combo_perf.normalize_as_of(cfg, str(me))
        out.append((as_of, resolve_eval_end(cfg, as_of)))
        d = pd.Timestamp(combo_perf.shift_month(me, 1))
    return out


def _json_safe(obj):
    """NaN/Inf → None，保证 summary.json 合法可复算。"""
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


def window_metrics(daily) -> dict:
    """短窗口指标（无 30 日门槛）：累计收益、年化夏普(rf=0)、最大回撤、天数。"""
    d = np.asarray(daily, dtype=float)
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return {"ret": None, "sharpe": None, "maxdd": None, "days": 0}
    eq = np.cumprod(1.0 + d)
    total = float(eq[-1] - 1.0)
    sd = float(d.std(ddof=1))
    sharpe = float(d.mean() / sd * np.sqrt(252.0)) if sd > 1e-12 else None
    peak = np.maximum.accumulate(eq)
    maxdd = float((eq / peak - 1.0).min())
    return {"ret": total, "sharpe": sharpe, "maxdd": maxdd, "days": int(len(d))}


# ---------- 排序口径 ----------

def class_value(rec: dict, cls: str):
    """取某排序指标值（越大越好）；maxdd 转为 -abs(maxdd)；不可用返回 None。"""
    if cls == "robust":
        return _f(rec.get("robust"))
    if cls == "score":
        return _f(rec.get("score"))
    if cls == "recent_sharpe":
        return _f(rec.get("recent", {}).get("sharpe"))
    if cls == "tail_sharpe":
        return _f(rec.get("tail", {}).get("sharpe"))
    if cls == "sharpe":
        return _f(rec.get("full", {}).get("sharpe"))
    if cls == "annual":
        return _f(rec.get("full", {}).get("annual"))
    if cls == "maxdd":
        v = _f(rec.get("full", {}).get("maxdd"))
        return None if v is None else -abs(v)
    raise WalkforwardError(f"未知排序类：{cls}")


def _sort_key(cand: dict, cls: str):
    v = class_value(cand["raw"], cls)
    return (0 if v is not None else 1, -(v if v is not None else 0.0), cand["key"])


def dedup_pool(records: list[dict]) -> list[dict]:
    """按因子集合去重；同集多参数按 PARAM_RULE 选代表记录。"""
    groups: dict[tuple, list[dict]] = {}
    for rec in records:
        groups.setdefault(tuple(sorted(rec["ids"])), []).append(rec)
    cands = []
    for ids, recs in groups.items():
        def rankkey(r):
            sh = _f(r.get("full", {}).get("sharpe"))
            rb = _f(r.get("robust"))
            return (-(sh if sh is not None else -1e18),
                    -(rb if rb is not None else -1e18),
                    float(r["top_frac"]), int(r["step"]))
        best = sorted(recs, key=rankkey)[0]
        cands.append({"key": "|".join(ids), "ids": list(ids), "raw": best,
                      "mode": best["mode"], "top_frac": float(best["top_frac"]),
                      "step": int(best["step"]), "n_factors": len(ids)})
    return cands


def rank_top(cands: list[dict], cls: str, depth: int) -> list[dict]:
    return sorted(cands, key=lambda c: _sort_key(c, cls))[:depth]


# ---------- 下月窗口实测 ----------

def run_window(eng: Engine, cand: dict, as_of: str, eval_end: str, fee_bp: float):
    """在截止 eval_end 的面板上，于 (as-of, eval_end] 窗口内自建仓并按 step 再平衡。

    首日（as-of 当日）用截至 as-of 的 252 日 IC（shift 20）定权；之后每 step 个交易日按当时
    可得数据再平衡；首日换手 1.0 倍仓位费，之后按 |w-prev_w| 计费；收益从 t+1 起算。
    返回 (窗口指标, 日收益序列 [{date, r}])。
    """
    dates = eng.dates
    T, S = eng.close.shape
    ts_asof, ts_end = pd.Timestamp(as_of), pd.Timestamp(eval_end)
    loc = dates.get_indexer([ts_asof])
    if loc[0] < 0:
        raise WalkforwardError(f"面板中找不到选样日 {as_of}")
    i0 = int(loc[0])
    cols = [eng.ids.index(f) for f in cand["ids"]]
    K = max(2, int(round(S * cand["top_frac"])))
    fee = float(fee_bp) / 1e4
    step = int(cand["step"])
    mode = cand["mode"]
    xzc = eng.xz[:, :, cols]
    series: dict[str, float] = {}
    prev_w = np.zeros(S)
    t = i0
    while t < T:
        lo = max(0, t - TRAIN_WIN - SHIFT)
        hi = max(1, t - SHIFT)
        w = np.nanmean(eng.ic_all[lo:hi][:, cols], axis=0)
        w = np.where(np.isfinite(w), w, 0.0)
        if np.abs(w).sum() <= 0:
            w_f = np.ones(len(cols)) / len(cols)
        elif mode == "sign_equal":
            w_f = np.sign(w) / len(cols)
        else:
            w_f = w / np.abs(w).sum()
        score = np.nansum(xzc[t] * w_f[None, :], axis=1)
        score = np.where(np.isfinite(xzc[t]).any(axis=1), score, np.nan)
        ok = np.isfinite(score)
        if ok.sum() >= K:
            top = np.argsort(-score[ok])[:K]
            idx = np.where(ok)[0][top]
            w = np.zeros(S)
            w[idx] = 1.0 / K
            turn = np.abs(w - prev_w).sum() * fee
            prev_w = w
            seg = slice(t + 1, min(t + 1 + step, T))
            r = np.nansum(np.where(np.isfinite(eng.ret[seg]), eng.ret[seg], 0.0) * w[None, :], axis=1)
            if len(r):
                r[0] -= turn
            for j, rr in enumerate(r):
                series[str(dates[seg.start + j].date())] = float(rr)
        # 当日打分不足 K 只可交易：保持空仓/上期持仓，不写入当日新收益（与生产 _run 的 continue 一致）
        t += step
    daily = [{"date": d, "r": series[d]} for d in sorted(series)]
    # 未来函数硬校验：窗口内每个日收益日期必须 > as_of 且 ≤ eval_end
    for item in daily:
        dt = pd.Timestamp(item["date"])
        if not (ts_asof < dt <= ts_end):
            raise WalkforwardError(f"窗口收益日期越界：{item['date']} 不在 ({as_of}, {eval_end}]")
    return window_metrics([x["r"] for x in daily]), daily


def bench_window(eng: Engine, as_of: str, eval_end: str):
    """同月等权基准：窗口内全部标的天天等权日收益（nanmean，无费用）。"""
    bench = bench_daily({"close": eng.close, "dates": eng.dates})
    dates = eng.dates
    mask = (dates > pd.Timestamp(as_of)) & (dates <= pd.Timestamp(eval_end))
    arr = bench[mask]
    daily = [{"date": str(d.date()), "r": float(v)} for d, v in zip(dates[mask], arr)
             if np.isfinite(v)]
    return window_metrics(arr), daily


def next_metrics(eng: Engine, cand: dict) -> dict:
    """用截止 eval_end 的面板重新 evaluate，取“截至下月末”的同口径指标。"""
    rec = eng.evaluate(cand["ids"], cand["mode"], cand["top_frac"], cand["step"])
    return {
        "full": {k: _f(rec.get("full", {}).get(k)) for k in ("sharpe", "annual", "maxdd")},
        "tail": {"sharpe": _f(rec.get("tail", {}).get("sharpe"))},
        "recent": {"sharpe": _f(rec.get("recent", {}).get("sharpe"))},
        "robust": _f(rec.get("robust", rec.get("score"))),
        "score": _f(rec.get("score")),
    }


# ---------- month 子命令 ----------

def _setup_logger(workdir: Path, month_key: str) -> logging.Logger:
    logdir = workdir / "logs"
    logdir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"wfrank.{month_key}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fh = logging.FileHandler(logdir / f"{month_key}.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def _atomic_write_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def run_month(args) -> int:
    workdir = Path(args.workdir)
    cfg = workbench.cfg_for(args.workbench, cfgmod.load_config())
    as_of = combo_perf.normalize_as_of(cfg, args.as_of)
    eval_end = resolve_eval_end(cfg, as_of)
    month_key = as_of[:7]
    (workdir / "cache").mkdir(parents=True, exist_ok=True)
    (workdir / "searches" / month_key).mkdir(parents=True, exist_ok=True)
    (workdir / "months").mkdir(parents=True, exist_ok=True)
    logger = _setup_logger(workdir, month_key)

    out_json = workdir / "months" / f"{month_key}.json"
    if out_json.exists() and not args.force:
        logger.info("月份 %s 已完成，跳过（--force 可重跑）", month_key)
        return 0

    logger.info("=== walkforward rank 选样月 %s（截止 %s，评估终点 %s）===", month_key, as_of, eval_end)
    cache_path = workdir / "cache" / f"{month_key}.json"
    search_dir = workdir / "searches" / month_key

    # a. 调用生产同款搜索入口；--no-save --write-top 0，全量 cache 导出，报告重定向到 workdir。
    from .combo_search import main as search_main
    argv = [
        "--as-of", as_of, "--workbench", args.workbench,
        "--max-evals", str(args.max_evals), "--seeds", str(args.seeds),
        "--rounds", str(args.rounds), "--fee-bp", str(args.fee_bp),
        "--no-save", "--write-top", "0",
        "--export-cache", str(cache_path), "--report-dir", str(search_dir),
        "--tag", f"wfrank_{month_key}",
    ]
    logger.info("调用 combo_search：%s", " ".join(argv))
    rc = search_main(argv)
    if rc != 0:
        logger.error("combo_search 退出码 %s，中止本月", rc)
        return 2

    cache = json.loads(cache_path.read_text(encoding="utf-8"))
    # g. 未来函数硬校验（选样侧）
    if cache.get("window_end") != as_of:
        raise WalkforwardError(f"cache window_end={cache.get('window_end')} != as_of={as_of}")
    if cache.get("panel_days") is None:
        raise WalkforwardError("cache 缺少 panel_days，无法核验选样面板截止")

    records = cache["records"]
    cands = dedup_pool(records)
    logger.info("cache 记录 %d 条；去重后候选 %d 个；静默因子排除 %d 项",
                len(records), len(cands), len(cache.get("paused", [])))

    # 下月面板：只构建到 eval_end
    eng_next = Engine(cfg, end_date=eval_end, fee_bp=args.fee_bp, max_evals=max(600, len(cands) * 4))
    if str(eng_next.dates[-1].date()) > eval_end:
        raise WalkforwardError(f"下月面板截止 {eng_next.window_end} 晚于评估终点 {eval_end}")
    logger.info("下月面板：%d 天 / 截止 %s", len(eng_next.dates), eng_next.window_end)

    bench_m, bench_daily = bench_window(eng_next, as_of, eval_end)
    logger.info("等权基准：%d 日 收益 %s 夏普 %s 回撤 %s",
                bench_m["days"],
                f"{bench_m['ret']:.4f}" if bench_m["ret"] is not None else "—",
                f"{bench_m['sharpe']:.2f}" if bench_m["sharpe"] is not None else "—",
                f"{bench_m['maxdd']:.4f}" if bench_m["maxdd"] is not None else "—")

    # 逐候选：下月窗口实测 + 截至下月末指标
    for cand in cands:
        w_m, w_daily = run_window(eng_next, cand, as_of, eval_end, args.fee_bp)
        cand["next"] = {**w_m, "daily": w_daily}
        cand["next_metrics"] = next_metrics(eng_next, cand)
        cand["sel"] = {cls: {"top3": False, "top5": False} for cls in CLASS_KEYS}

    # 七类排序 × top3/top5
    selections: dict[str, dict] = {}
    for cls, _label in CLASSES:
        top3 = rank_top(cands, cls, 3)
        top5 = rank_top(cands, cls, 5)
        selections[cls] = {"top3": [c["key"] for c in top3], "top5": [c["key"] for c in top5]}
        for c in top3:
            c["sel"][cls]["top3"] = True
            c["sel"][cls]["top5"] = True
        for c in top5:
            c["sel"][cls]["top5"] = True
        # 类内必须是不同因子集（去重口径保证，这里再显式断言）
        if len({c["key"] for c in top5}) != len(top5):
            raise WalkforwardError(f"排序 {cls} 类内出现重复因子集")

    def overlap(depth: int) -> dict:
        sets = {cls: set(selections[cls][f"top{depth}"]) for cls in CLASS_KEYS}
        union = set().union(*sets.values())
        slots = len(CLASS_KEYS) * depth
        multi = [k for k in union if sum(k in s for s in sets.values()) > 1]
        return {"unique": len(union), "slots": slots, "dup": slots - len(union),
                "overlap_rate": (slots - len(union)) / slots if slots else None,
                "classes_hit_multi": len(multi)}

    payload = {
        "month_key": month_key, "cutoff": as_of, "eval_end": eval_end,
        "search_args": argv, "trials": cache.get("trials"),
        "panel_end_selection": cache.get("window_end"),
        "panel_end_next": eng_next.window_end,
        "pool_records": len(records), "pool_unique": len(cands),
        "param_rule": PARAM_RULE,
        "paused": cache.get("paused", []),
        "bench": {**bench_m, "daily": bench_daily},
        "candidates": [{
            "key": c["key"], "ids": c["ids"], "n_factors": c["n_factors"],
            "mode": c["mode"], "top_frac": c["top_frac"], "step": c["step"],
            "m": {cls: class_value(c["raw"], cls) for cls in CLASS_KEYS},
            "next": c["next"], "next_metrics": c["next_metrics"], "sel": c["sel"],
        } for c in cands],
        "selections": selections,
        "overlap": {"top3": overlap(3), "top5": overlap(5)},
        "version": _version(),
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }
    _atomic_write_json(out_json, payload)
    logger.info("写出 %s（候选 %d，top3 重叠 %d/%d，top5 重叠 %d/%d）",
                out_json, len(cands),
                payload["overlap"]["top3"]["dup"], payload["overlap"]["top3"]["slots"],
                payload["overlap"]["top5"]["dup"], payload["overlap"]["top5"]["slots"])
    return 0


# ---------- aggregate 子命令 ----------

def _load_months(workdir: Path, allow_partial: bool) -> list[dict]:
    months = []
    for p in sorted((workdir / "months").glob("*.json")):
        months.append(json.loads(p.read_text(encoding="utf-8")))
    if len(months) < 12 and not allow_partial:
        raise WalkforwardError(f"月份不齐全：{len(months)}/12；调试可加 --allow-partial")
    return months


def _row_cand(month: dict, cand: dict, cls: str, depth: int, slot: int) -> dict:
    nxt, bench = cand["next"], month["bench"]
    excess_ret = None if nxt["ret"] is None or bench["ret"] is None else nxt["ret"] - bench["ret"]
    excess_sharpe = None if nxt["sharpe"] is None or bench["sharpe"] is None else nxt["sharpe"] - bench["sharpe"]
    return {
        "month_key": month["month_key"], "cutoff": month["cutoff"], "eval_end": month["eval_end"],
        "class": cls, "class_label": dict(CLASSES)[cls], "depth": depth, "slot": slot,
        "ids": " ".join(cand["ids"]), "n_factors": cand["n_factors"], "mode": cand["mode"],
        "top_frac": cand["top_frac"], "step": cand["step"],
        "sel_robust": cand["m"]["robust"], "sel_score": cand["m"]["score"],
        "sel_recent_sharpe": cand["m"]["recent_sharpe"], "sel_tail_sharpe": cand["m"]["tail_sharpe"],
        "sel_sharpe": cand["m"]["sharpe"], "sel_annual": cand["m"]["annual"],
        "sel_maxdd": cand["m"]["maxdd"],
        "next_ret": nxt["ret"], "next_sharpe": nxt["sharpe"], "next_maxdd": nxt["maxdd"],
        "next_days": nxt["days"],
        "bench_ret": bench["ret"], "bench_sharpe": bench["sharpe"], "bench_maxdd": bench["maxdd"],
        "excess_ret": excess_ret, "excess_sharpe": excess_sharpe,
    }


def aggregate(args) -> int:
    workdir = Path(args.workdir)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    months = _load_months(workdir, args.allow_partial)
    if not months:
        raise WalkforwardError("months 目录没有可用 JSON")
    by_month = {m["month_key"]: m for m in months}
    n_months = len(months)

    detail_rows, cand_frames, ic_rows = [], [], []

    for month in months:
        cands = month["candidates"]
        # 候选全池明细（供独立复算）
        cand_rows = []
        for c in cands:
            row = {"month_key": month["month_key"], "cutoff": month["cutoff"],
                   "eval_end": month["eval_end"], "key": c["key"], "ids": " ".join(c["ids"]),
                   "n_factors": c["n_factors"], "mode": c["mode"], "top_frac": c["top_frac"],
                   "step": c["step"]}
            row.update({f"sel_{k}": c["m"][k] for k in CLASS_KEYS})
            row.update({"next_ret": c["next"]["ret"], "next_sharpe": c["next"]["sharpe"],
                        "next_maxdd": c["next"]["maxdd"], "next_days": c["next"]["days"],
                        "bench_ret": month["bench"]["ret"], "bench_sharpe": month["bench"]["sharpe"]})
            cand_rows.append(row)
        cd = pd.DataFrame(cand_rows)
        cand_frames.append(cd)
        cd.to_csv(out / f"candidates_{month['month_key']}.csv", index=False, encoding="utf-8-sig")

        # rank IC：排序指标 vs 下月收益/夏普（全池 Spearman）
        for cls in CLASS_KEYS:
            x = [c["m"][cls] for c in cands]
            for target, tk in (("ret", "ret"), ("sharpe", "sharpe")):
                y = [c["next"][tk] for c in cands]
                pairs = [(a, b) for a, b in zip(x, y) if a is not None and b is not None]
                if len(pairs) >= 3:
                    ic = _spearman([p[0] for p in pairs], [p[1] for p in pairs])
                else:
                    ic = None
                ic_rows.append({"month_key": month["month_key"], "class": cls, "target": target,
                                "n": len(pairs), "ic": ic})

        # detail：每类每深度每槽一行
        for cls, _label in CLASSES:
            for depth in DEPTHS:
                keys = month["selections"][cls][f"top{depth}"]
                cmap = {c["key"]: c for c in cands}
                for slot, key in enumerate(keys, 1):
                    detail_rows.append(_row_cand(month, cmap[key], cls, depth, slot))

    detail = pd.DataFrame(detail_rows)
    detail.to_csv(out / "detail.csv", index=False, encoding="utf-8-sig")
    ic_df = pd.DataFrame(ic_rows)
    ic_df.to_csv(out / "ic.csv", index=False, encoding="utf-8-sig")

    # ic_summary
    ic_sum_rows = []
    for cls in CLASS_KEYS:
        for target in ("ret", "sharpe"):
            sub = ic_df[(ic_df["class"] == cls) & (ic_df["target"] == target) & ic_df["ic"].notna()]
            vals = sub["ic"].astype(float).tolist()
            mean_ic = float(np.mean(vals)) if vals else None
            std_ic = float(np.std(vals, ddof=1)) if len(vals) > 1 else None
            icir = float(mean_ic / std_ic) if mean_ic is not None and std_ic and std_ic > 1e-12 else None
            ic_sum_rows.append({"class": cls, "target": target, "mean_ic": mean_ic, "std_ic": std_ic,
                                "icir": icir, "pos_months": int(sum(v > 0 for v in vals)),
                                "neg_months": int(sum(v < 0 for v in vals)), "n_months": len(vals),
                                "mean_n": float(sub["n"].mean()) if len(sub) else None})
    ic_summary = pd.DataFrame(ic_sum_rows)
    ic_summary.to_csv(out / "ic_summary.csv", index=False, encoding="utf-8-sig")

    # summary：分类分深度的月均表现
    summary_rows = []
    for cls, _label in CLASSES:
        for depth in DEPTHS:
            sub = detail[(detail["class"] == cls) & (detail["depth"] == depth)]
            per_month = sub.groupby("month_key").agg(
                mean_ret=("next_ret", "mean"), bench_ret=("bench_ret", "first"),
                mean_sharpe=("next_sharpe", "mean"), mean_maxdd=("next_maxdd", "mean"),
                mean_nf=("n_factors", "mean")).reset_index()
            per_month["excess"] = per_month["mean_ret"] - per_month["bench_ret"]
            summary_rows.append({
                "class": cls, "depth": depth,
                "mean_ret": _f(per_month["mean_ret"].mean()),
                "mean_bench_ret": _f(per_month["bench_ret"].mean()),
                "mean_excess": _f(per_month["excess"].mean()),
                "median_excess": _f(per_month["excess"].median()),
                "beat_months": int((per_month["excess"] > 0).sum()),
                "pos_ret_months": int((per_month["mean_ret"] > 0).sum()),
                "mean_sharpe": _f(per_month["mean_sharpe"].mean()),
                "worst_ret": _f(per_month["mean_ret"].min()),
                "best_ret": _f(per_month["mean_ret"].max()),
                "mean_maxdd": _f(per_month["mean_maxdd"].mean()),
                "mean_n_factors": _f(per_month["mean_nf"].mean()),
                "n_months": len(per_month),
            })
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out / "summary.csv", index=False, encoding="utf-8-sig")

    # pairwise：A/B 两类在同深度下的月均收益差、胜率、月均序列相关、集合重叠
    def monthly_mean_ret(cls, depth):
        s = detail[(detail["class"] == cls) & (detail["depth"] == depth)]
        return s.groupby("month_key")["next_ret"].mean()

    def monthly_set(cls, depth):
        return {m["month_key"]: set(m["selections"][cls][f"top{depth}"]) for m in months}

    pair_rows = []
    for depth in DEPTHS:
        series = {cls: monthly_mean_ret(cls, depth) for cls in CLASS_KEYS}
        sets = {cls: monthly_set(cls, depth) for cls in CLASS_KEYS}
        for a in CLASS_KEYS:
            for b in CLASS_KEYS:
                if a >= b:
                    continue
                common = sorted(set(series[a].index) & set(series[b].index))
                sa, sb = series[a].loc[common], series[b].loc[common]
                diff = (sa - sb).dropna()
                jacs = []
                for mk in common:
                    A, B = sets[a][mk], sets[b][mk]
                    uni = A | B
                    jacs.append(len(A & B) / len(uni) if uni else 0.0)
                corr = _spearman(sa.tolist(), sb.tolist()) if len(common) >= 3 else None
                pair_rows.append({
                    "depth": depth, "class_a": a, "class_b": b,
                    "mean_diff_pp": _f((diff.mean() * 100.0) if len(diff) else None),
                    "win_months": int((diff > 0).sum()), "n_months": len(common),
                    "corr_monthly": corr, "overlap_mean": _f(np.mean(jacs) if jacs else None),
                })
    pairwise = pd.DataFrame(pair_rows)
    pairwise.to_csv(out / "pairwise.csv", index=False, encoding="utf-8-sig")

    # strong：选样指标 vs 下月末同指标（强者恒强）+ top3 相邻月保持度
    same_metric = {
        "robust": ("robust", None), "score": ("score", None),
        "recent_sharpe": ("recent", "sharpe"), "tail_sharpe": ("tail", "sharpe"),
        "sharpe": ("full", "sharpe"), "annual": ("full", "annual"), "maxdd": ("full", "maxdd"),
    }

    def next_same(cand, cls):
        loc, key = same_metric[cls]
        nm = cand["next_metrics"]
        return nm[loc] if key is None else nm[loc].get(key)

    strong_rows = []
    for cls in CLASS_KEYS:
        same_corrs, sel_vs_sharpe = [], []
        for month in months:
            cands = month["candidates"]
            pairs = [(c["m"][cls], next_same(c, cls)) for c in cands]
            pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
            if len(pairs) >= 3:
                same_corrs.append(_spearman([p[0] for p in pairs], [p[1] for p in pairs]))
            pairs2 = [(c["m"][cls], c["next_metrics"]["full"]["sharpe"]) for c in cands]
            pairs2 = [(a, b) for a, b in pairs2 if a is not None and b is not None]
            if len(pairs2) >= 3:
                sel_vs_sharpe.append(_spearman([p[0] for p in pairs2], [p[1] for p in pairs2]))
        # top3 相邻月 Jaccard
        pers = []
        ordered = [by_month[k] for k in sorted(by_month)]
        for prev, cur in zip(ordered, ordered[1:]):
            A = set(prev["selections"][cls]["top3"])
            B = set(cur["selections"][cls]["top3"])
            uni = A | B
            pers.append(len(A & B) / len(uni) if uni else 0.0)
        strong_rows.append({
            "class": cls,
            "mean_spearman_same_metric": _f(np.mean(same_corrs) if same_corrs else None),
            "pos_months": int(sum(v > 0 for v in same_corrs)),
            "mean_spearman_sel_vs_next_sharpe": _f(np.mean(sel_vs_sharpe) if sel_vs_sharpe else None),
            "topk_persistence": _f(np.mean(pers) if pers else None),
            "n_months": n_months,
        })
    strong = pd.DataFrame(strong_rows)
    strong.to_csv(out / "strong.csv", index=False, encoding="utf-8-sig")

    # overlap 逐月
    ov_rows = []
    for month in months:
        ov = month["overlap"]
        ov_rows.append({
            "month_key": month["month_key"],
            "unique_top3": ov["top3"]["unique"], "slots_top3": ov["top3"]["slots"],
            "dup_top3": ov["top3"]["dup"], "overlap_rate_top3": ov["top3"]["overlap_rate"],
            "unique_top5": ov["top5"]["unique"], "slots_top5": ov["top5"]["slots"],
            "dup_top5": ov["top5"]["dup"], "overlap_rate_top5": ov["top5"]["overlap_rate"],
            "classes_hit_multi": ov["top3"]["classes_hit_multi"],
        })
    overlap_df = pd.DataFrame(ov_rows)
    overlap_df.to_csv(out / "overlap.csv", index=False, encoding="utf-8-sig")

    meta = {
        "n_months": n_months,
        "grid": [{"month_key": m["month_key"], "cutoff": m["cutoff"], "eval_end": m["eval_end"]}
                 for m in months],
        "pool_unique": [m["pool_unique"] for m in months],
        "param_rule": PARAM_RULE,
        "classes": CLASS_KEYS, "depths": list(DEPTHS),
        "version": _version(), "generated_at": datetime.now().isoformat(timespec="seconds"),
        "paused_counts": [len(m.get("paused", [])) for m in months],
    }
    summary_payload = {
        "meta": meta,
        "summary": summary.to_dict(orient="records"),
        "ic_summary": ic_summary.to_dict(orient="records"),
        "pairwise": pairwise.to_dict(orient="records"),
        "strong": strong.to_dict(orient="records"),
        "overlap": overlap_df.to_dict(orient="records"),
    }
    (out / "summary.json").write_text(
        json.dumps(_json_safe(summary_payload), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8")
    print(f"aggregate 完成：{n_months} 个月 → {out}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="walkforward-rank", description="逐月全池排序样本外预测力研究")
    sub = ap.add_subparsers(dest="command", required=True)

    mp = sub.add_parser("month", help="跑单个选样月")
    mp.add_argument("--as-of", required=True, help="选样截止日 YYYY-MM-DD（对齐最后交易日）")
    mp.add_argument("--workdir", required=True, help="研究工作目录（cache/months/logs/searches）")
    mp.add_argument("--workbench", default="wb1")
    mp.add_argument("--max-evals", type=int, default=600)
    mp.add_argument("--seeds", type=int, default=5)
    mp.add_argument("--rounds", type=int, default=6)
    mp.add_argument("--fee-bp", type=float, default=10.0)
    mp.add_argument("--force", action="store_true")

    apg = sub.add_parser("aggregate", help="汇总 months/*.json 出 CSV 与 summary.json")
    apg.add_argument("--workdir", required=True)
    apg.add_argument("--out", required=True)
    apg.add_argument("--allow-partial", action="store_true")

    args = ap.parse_args(argv)
    try:
        if args.command == "month":
            return run_month(args)
        return aggregate(args)
    except WalkforwardError as exc:
        print(f"[walkforward-rank] {exc}", flush=True)
        return 2
    except Exception as exc:  # 兜底：未预期错误也以非零码结束，不伪造结果
        print(f"[walkforward-rank] 未预期错误：{type(exc).__name__}: {exc}", flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
