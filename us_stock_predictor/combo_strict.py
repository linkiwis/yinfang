"""搜索严选：多批自动搜索 → 全量唯一因子集 → 7 指标过滤。

与 combo_search 的分工：
- combo_search 保留原“单次搜索 + top12 榜单 + 可写组合库”；
- 本模块只读 Engine.cache，默认不写 data/factor_packs，结果落在 reports/.../strict_*。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

from . import combo_specs
from . import workbench
from .combo_perf import normalize_as_of
from .combo_search import (Budget, Engine, StopRequested, TimeUp, _json_safe,
                           build_seed_sets, _universe)
from .config import load_config
from .cross_section import MIN_XS
from .strict_report import write_strict_report

METRICS = {
    "robust": {"label": "稳健分", "unit": "score", "op": ">="},
    "score": {"label": "目标分", "unit": "score", "op": ">="},
    "recent_sharpe": {"label": "最近夏普", "unit": "number", "op": ">="},
    "tail_sharpe": {"label": "后40%夏普", "unit": "number", "op": ">="},
    "sharpe": {"label": "全区间夏普", "unit": "number", "op": ">="},
    "annual": {"label": "全区间年化", "unit": "percent", "op": ">="},
    "maxdd": {"label": "最大回撤", "unit": "percent_abs", "op": "<="},
}

BATCH_COLUMNS = [
    "batch", "seed", "seeds", "rounds", "max_evals", "trials_start",
    "trials_end", "new_unique", "unique_total", "new_qualified",
    "qualified_total", "elapsed_sec", "partial",
]
ALL_COLUMNS = [
    "rank", "qualified", "pass_count", "enabled_count", "ids", "n_factors",
    "mode", "top_frac", "step", "k", "robust", "score", "recent_sharpe",
    "tail_sharpe", "sharpe", "annual", "maxdd", "fold_ok", "years",
    "fee_bp", "window_end", "first_batch", "last_batch", "last_seed", "batches",
    "failed_items", "partial",
]


def _finite(value):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def normalize_criteria(raw):
    """把 UI/CLI 的条件转成内部口径。

    annual / maxdd 的输入统一按“百分数”理解：10 表示 10%；
    内部转成 0.10。其它指标保持原数值。
    """
    if isinstance(raw, str):
        raw = json.loads(raw)
    if not isinstance(raw, dict):
        raise ValueError("严选条件必须是 JSON 对象")
    items = []
    for it in raw.get("items") or []:
        if not isinstance(it, dict):
            raise ValueError("严选条件项格式错误")
        key = str(it.get("key") or "")
        if key not in METRICS:
            raise ValueError(f"未知严选指标：{key}")
        try:
            value = float(it.get("value"))
        except (TypeError, ValueError):
            raise ValueError(f"{METRICS[key]['label']} 的阈值必须是数字")
        if key in ("annual", "maxdd"):
            value = value / 100.0
        if key == "maxdd":
            value = abs(value)
        items.append({"key": key, "label": METRICS[key]["label"], "value": value,
                      "op": METRICS[key]["op"], "unit": METRICS[key]["unit"]})
    if not items:
        raise ValueError("至少勾选一条严选条件")
    mode = str(raw.get("mode") or "all")
    if mode not in ("any", "all", "at_least"):
        raise ValueError("严选模式须为 any / all / at_least")
    at_least = int(raw.get("at_least") or 1)
    if at_least < 1 or at_least > len(items):
        raise ValueError("“至少 N 条”的 N 必须在 1 到勾选条数之间")
    return {"items": items, "mode": mode, "at_least": at_least}


def metric_value(rec, key):
    if key == "robust":
        return _finite(rec.get("robust", rec.get("score")))
    if key == "score":
        return _finite(rec.get("score"))
    if key == "recent_sharpe":
        return _finite((rec.get("recent") or {}).get("sharpe"))
    if key == "tail_sharpe":
        return _finite((rec.get("tail") or {}).get("sharpe"))
    if key == "sharpe":
        return _finite((rec.get("full") or {}).get("sharpe"))
    if key == "annual":
        return _finite((rec.get("full") or {}).get("annual"))
    if key == "maxdd":
        v = _finite((rec.get("full") or {}).get("maxdd"))
        return abs(v) if v is not None else None
    raise KeyError(key)


def judge_record(rec, criteria):
    """对单条参数变体做严选判断；返回达标、条数、逐项结果。"""
    details = []
    passed = 0
    for item in criteria["items"]:
        value = metric_value(rec, item["key"])
        ok = value is not None and (value <= item["value"] if item["key"] == "maxdd"
                                    else value >= item["value"])
        if ok:
            passed += 1
        details.append({"key": item["key"], "label": item["label"], "value": value,
                        "threshold": item["value"], "op": item["op"], "ok": bool(ok)})
    mode = criteria["mode"]
    if mode == "any":
        qualified = passed >= 1
    elif mode == "all":
        qualified = passed == len(details)
    else:
        qualified = passed >= criteria["at_least"]
    return {"qualified": bool(qualified), "pass_count": passed,
            "enabled_count": len(details), "details": details}


def _rep_key(rec):
    """同因子集多参数变体的兜底排序：稳健分、目标分、全区间夏普。"""
    return (
        _finite(rec.get("robust", rec.get("score"))) or -1e18,
        _finite(rec.get("score")) or -1e18,
        _finite((rec.get("full") or {}).get("sharpe")) or -1e18,
    )


def choose_representative(records, criteria):
    """同一因子集：优先保留“达标变体”中稳健分最高者；否则保留稳健分最高者。"""
    passing = []
    all_judged = []
    for rec in records:
        verdict = judge_record(rec, criteria)
        all_judged.append((rec, verdict))
        if verdict["qualified"]:
            passing.append((rec, verdict))
    if passing:
        return max(passing, key=lambda x: _rep_key(x[0]))
    return max(all_judged, key=lambda x: _rep_key(x[0]))


def aggregate_rows(engine, criteria, meta):
    """把 Engine.cache 按唯一因子集聚成结果行；不是只取 top12。"""
    groups = {}
    for rec in engine.cache.values():
        ids = tuple(sorted(rec.get("ids") or []))
        if ids:
            groups.setdefault(ids, []).append(rec)
    rows = []
    for ids, recs in groups.items():
        rec, verdict = choose_representative(recs, criteria)
        full = rec.get("full") or {}
        tail = rec.get("tail") or {}
        recent = rec.get("recent") or {}
        m = meta.get(ids, {})
        failed = [d for d in verdict["details"] if not d["ok"]]
        rows.append({
            "qualified": bool(verdict["qualified"]),
            "pass_count": int(verdict["pass_count"]),
            "enabled_count": int(verdict["enabled_count"]),
            "ids": " ".join(ids),
            "n_factors": len(ids),
            "mode": rec.get("mode", "sign_equal"),
            "top_frac": _finite(rec.get("top_frac")),
            "step": int(rec.get("step") or 0),
            "k": int(rec.get("k") or 0),
            "robust": _finite(rec.get("robust", rec.get("score"))),
            "score": _finite(rec.get("score")),
            "recent_sharpe": _finite(recent.get("sharpe")),
            "tail_sharpe": _finite(tail.get("sharpe")),
            "sharpe": _finite(full.get("sharpe")),
            "annual": _finite(full.get("annual")),
            "maxdd": _finite(full.get("maxdd")),
            "fold_ok": int(rec.get("fold_ok") or 0),
            "years": len(rec.get("years") or {}),
            "fee_bp": engine.fee * 1e4,
            "window_end": engine.window_end,
            "first_batch": m.get("first_batch"),
            "last_batch": m.get("last_batch"),
            "last_seed": m.get("last_seed"),
            "batches": ",".join(str(x) for x in m.get("batches", [])),
            "failed_items": "；".join(
                f"{d['label']}{d['op']}{d['value']:.6g}" for d in failed
            ) if failed else "",
            "partial": bool(m.get("partial")),
        })
    rows.sort(key=lambda r: (not r["qualified"], -(r["robust"] or -1e18),
                             -(r["score"] or -1e18), r["ids"]))
    for i, row in enumerate(rows, 1):
        row["rank"] = i
    return rows


def _group_keys(cache):
    return {tuple(sorted(rec.get("ids") or [])) for rec in cache.values()
            if rec.get("ids")}


def _qualified_keys(cache, criteria):
    return {ids for ids, recs in _group_records(cache).items()
            if choose_representative(recs, criteria)[1]["qualified"]}


def _group_records(cache):
    groups = {}
    for rec in cache.values():
        ids = tuple(sorted(rec.get("ids") or []))
        if ids:
            groups.setdefault(ids, []).append(rec)
    return groups


def _write_csv(path, rows, columns=None):
    """写 UTF-8-SIG CSV；候选和批次使用各自的列口径，不能共用候选列。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=columns or ALL_COLUMNS).to_csv(
        path, index=False, encoding="utf-8-sig")


class StrictRunner:
    def __init__(self, engine, criteria, pool, base_ids, args, out_dir):
        self.engine = engine
        self.criteria = criteria
        self.pool = list(pool)
        self.base_ids = list(base_ids)
        self.args = args
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.started = time.monotonic()
        self.deadline = self.started + float(args.time_limit_min) * 60.0
        self.engine.deadline = self.deadline
        self.engine.stop_file = args.stop_file
        self.meta = {}
        self.batches = []
        self.rows = []
        self.stop_reason = ""
        self.partial_batch = False
        self.error = ""
        self.current_batch = 0
        self.current_seed = None
        self.stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.stop_path = Path(args.stop_file) if args.stop_file else None
        # 不在 Runner 初始化时删除 stop.flag：UI 可能在面板加载阶段已写入停止请求。
        self.progress_path = self.out / "progress.jsonl"

    def _progress(self, event, **payload):
        line = {"event": event, "time": round(time.monotonic() - self.started, 3),
                **payload}
        with self.progress_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(_json_safe(line), ensure_ascii=False) + "\n")

    def _time_left(self):
        return self.deadline - time.monotonic()

    def _seen_groups(self, before_keys):
        cache = self.engine.cache
        seen = {tuple(sorted(rec.get("ids") or [])) for key, rec in cache.items()
                if key not in before_keys and rec.get("ids")}
        return seen

    def _refresh_meta(self, seen, batch, seed, partial=False):
        for ids in seen:
            recs = _group_records(self.engine.cache).get(ids, [])
            if not recs:
                continue
            m = self.meta.setdefault(ids, {"first_batch": batch, "last_batch": batch,
                                           "last_seed": seed, "batches": []})
            m["last_batch"] = batch
            m["last_seed"] = seed
            if batch not in m["batches"]:
                m["batches"].append(batch)
            if partial:
                m["partial"] = True
            else:
                m.pop("partial", None)

    def _snapshot(self):
        self.rows = aggregate_rows(self.engine, self.criteria, self.meta)
        _write_csv(self.out / "all_candidates.csv", self.rows)
        _write_csv(self.out / "qualified.csv",
                        [r for r in self.rows if r["qualified"]])

    def _checkpoint(self, batch, seed, partial):
        # 每个 seed 后刷新候选，UI 能看到当前进度；失败不阻断主流程。
        try:
            self._snapshot()
            self._progress("seed", batch=batch, seed=seed, trials=self.engine.trials,
                           unique=len(self.rows), qualified=sum(1 for r in self.rows if r["qualified"]),
                           partial=partial)
        except Exception:
            pass

    def run(self):
        try:
            self._progress("start", target_n=self.args.target_n,
                           time_limit_min=self.args.time_limit_min)
            for batch in range(1, 1000000):
                if self._time_left() <= 0:
                    self.stop_reason = "timeout"
                    break
                if self.stop_path and self.stop_path.exists():
                    self.stop_reason = "stopped"
                    break
                batch_seed = int(self.args.seed_base) + (batch - 1) * int(self.args.seed_step)
                self.current_batch, self.current_seed = batch, batch_seed
                print(f"批次 {batch}：seed={batch_seed}", flush=True)
                trials_start = self.engine.trials
                before_keys = set(self.engine.cache.keys())
                before_qualified = _qualified_keys(self.engine.cache, self.criteria)
                before_groups = _group_keys(self.engine.cache)
                seeds = build_seed_sets(self.engine, self.pool, self.base_ids,
                                        self.args.seeds, batch_seed)
                target_limit = self.engine.trials + int(self.args.max_evals)
                per_seed = max(12, int(self.args.max_evals) // max(1, len(seeds)))
                seen = set()
                batch_aborted = False
                for tag, ids in seeds:
                    if self._time_left() <= 0:
                        raise TimeUp()
                    if self.stop_path and self.stop_path.exists():
                        raise StopRequested()
                    left = target_limit - self.engine.trials
                    if left < 6:
                        break
                    self.engine.max_evals = min(target_limit, self.engine.trials + max(6, min(per_seed, left)))
                    try:
                        cur = self.engine.greedy(ids, self.pool, rounds=self.args.rounds, tag=tag)
                    except Budget:
                        break
                    if cur is not None:
                        seen |= self._seen_groups(before_keys)
                        self._refresh_meta(seen, batch, batch_seed, partial=True)
                        print(f"  [{tag}] {len(cur['ids'])} 因子 score {cur['score']:.2f}"
                              f"（评估 {self.engine.trials} 次）", flush=True)
                    self._checkpoint(batch, batch_seed, partial=True)
                self.engine.max_evals = target_limit
                seen |= self._seen_groups(before_keys)
                self._refresh_meta(seen, batch, batch_seed, partial=False)
                after_groups = _group_keys(self.engine.cache)
                after_qualified = _qualified_keys(self.engine.cache, self.criteria)
                self.rows = aggregate_rows(self.engine, self.criteria, self.meta)
                new_unique = len(after_groups - before_groups)
                new_qualified = len(after_qualified - before_qualified)
                self.batches.append({
                    "batch": batch, "seed": batch_seed, "seeds": len(seeds),
                    "rounds": int(self.args.rounds), "max_evals": int(self.args.max_evals),
                    "trials_start": trials_start, "trials_end": self.engine.trials,
                    "new_unique": new_unique, "unique_total": len(after_groups),
                    "new_qualified": new_qualified,
                    "qualified_total": len(after_qualified),
                    "elapsed_sec": round(time.monotonic() - self.started, 2),
                    "partial": False,
                })
                _write_csv(self.out / "batches.csv", self.batches, BATCH_COLUMNS)
                self._snapshot()
                self._progress("batch", batch=batch, seed=batch_seed,
                               trials=self.engine.trials, unique=len(after_groups),
                               qualified=len(after_qualified),
                               new_unique=new_unique, new_qualified=new_qualified)
                print(f"  批次 {batch} 完成：唯一 {len(after_groups)}，达标 {len(after_qualified)}"
                      f"（新增 {new_qualified}）", flush=True)
                if len(after_qualified) >= int(self.args.target_n):
                    self.stop_reason = "target_reached"
                    break
                if self._time_left() <= 0:
                    self.stop_reason = "timeout"
                    break
        except TimeUp:
            self.stop_reason = "timeout"
            self.partial_batch = True
        except StopRequested:
            self.stop_reason = "stopped"
            self.partial_batch = True
        except Exception as exc:
            self.stop_reason = "error"
            self.error = f"{type(exc).__name__}: {exc}"
            self.partial_batch = True
            print(f"严选异常：{self.error}", flush=True)
        finally:
            if not self.stop_reason:
                self.stop_reason = "no_data"
            if self.partial_batch and self.current_batch:
                try:
                    # 异常/超时可能发生在某个 seed 中间：只给本批尚未登记来源的因子集补 partial，
                    # 不能把前面已完成批次的候选一起标成 partial。
                    missing = {k for k in _group_keys(self.engine.cache) if k not in self.meta}
                    self._refresh_meta(missing, self.current_batch,
                                       self.current_seed or self.args.seed_base, partial=True)
                except Exception:
                    pass
            self._finalize()

    def _finalize(self):
        elapsed = time.monotonic() - self.started
        # 超时/异常时 rows 可能还是上一个 seed 的检查点，必须按最终 cache 重算。
        self._snapshot()
        qualified_n = sum(1 for r in self.rows if r["qualified"])
        summary = {
            "stamp": self.stamp,
            "stop_reason": self.stop_reason,
            "partial_batch": bool(self.partial_batch),
            "error": self.error,
            "target_n": int(self.args.target_n),
            "qualified_n": qualified_n,
            "overshoot": max(0, qualified_n - int(self.args.target_n)),
            "n_unique": len(self.rows),
            "batches": len(self.batches),
            "elapsed_sec": round(elapsed, 2),
            "window_end": self.engine.window_end,
            "criteria": _criteria_for_summary(self.criteria),
            "search": {
                "objective": self.args.objective,
                "recent_days": int(self.args.recent_days),
                "fee_bp": float(self.args.fee_bp),
                "seeds": int(self.args.seeds),
                "rounds": int(self.args.rounds),
                "max_evals": int(self.args.max_evals),
                "min_factors": int(self.args.min_factors),
                "max_factors": int(self.args.max_factors),
                "top_fracs": [float(x) for x in self.args.top_frac.split(",") if x.strip()],
                "steps": [int(x) for x in self.args.step.split(",") if x.strip()],
                "seed_base": int(self.args.seed_base),
                "seed_step": int(self.args.seed_step),
            },
            "outputs": {
                "all_candidates": "all_candidates.csv",
                "qualified": "qualified.csv",
                "batches": "batches.csv",
                "report": "strict_report.html",
                "progress": "progress.jsonl",
            },
        }
        summary = _json_safe(summary)
        (self.out / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        _write_csv(self.out / "all_candidates.csv", self.rows)
        _write_csv(self.out / "qualified.csv", [r for r in self.rows if r["qualified"]])
        _write_csv(self.out / "batches.csv", self.batches, BATCH_COLUMNS)
        try:
            write_strict_report(self.out, summary, self.rows)
        except Exception as exc:
            summary["report_error"] = f"{type(exc).__name__}: {exc}"
            (self.out / "summary.json").write_text(
                json.dumps(_json_safe(summary), ensure_ascii=False, indent=2), encoding="utf-8")
        self._progress("final", stop_reason=self.stop_reason, qualified=qualified_n,
                       unique=len(self.rows), elapsed_sec=round(elapsed, 2),
                       partial_batch=bool(self.partial_batch))
        print(f"输出：{self.out}", flush=True)
        print(f"严选结束：{self.stop_reason}；达标 {qualified_n}/{self.args.target_n}；"
              f"唯一 {len(self.rows)}；用时 {elapsed:.1f}s", flush=True)


def _criteria_for_summary(criteria):
    return {
        "mode": criteria["mode"],
        "at_least": criteria.get("at_least", 1),
        "items": [{"key": it["key"], "label": it["label"], "value": it["value"],
                   "op": it["op"], "unit": it["unit"]} for it in criteria["items"]],
    }


def _parse_list(text, cast):
    return tuple(cast(x) for x in str(text).replace("，", ",").split(",") if x.strip())


def main(argv=None):
    ap = argparse.ArgumentParser(prog="combo-strict", description="搜索严选：多批搜索后按 7 指标过滤")
    ap.add_argument("--objective", default="recent", choices=["recent", "tail40", "full"])
    ap.add_argument("--recent-days", type=int, default=252)
    ap.add_argument("--as-of", default=None)
    ap.add_argument("--seeds", type=int, default=5, help="每批种子组数")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--min-factors", type=int, default=6)
    ap.add_argument("--max-factors", type=int, default=14)
    ap.add_argument("--top-frac", default="0.15,0.25,0.35")
    ap.add_argument("--step", default="10,20")
    ap.add_argument("--fee-bp", type=float, default=10.0)
    ap.add_argument("--max-evals", type=int, default=600, help="每批评估上限")
    ap.add_argument("--seed", dest="seed_base", type=int, default=7)
    ap.add_argument("--seed-step", type=int, default=1)
    ap.add_argument("--target-n", type=int, default=12)
    ap.add_argument("--time-limit-min", type=float, default=30.0)
    ap.add_argument("--mode", default="all", choices=["any", "all", "at_least"])
    ap.add_argument("--at-least", type=int, default=1)
    ap.add_argument("--criteria-json", default=None)
    ap.add_argument("--criteria-file", default=None,
                    help="严选条件 JSON 文件；与 --criteria-json 二选一")
    ap.add_argument("--workbench", default=workbench.DEFAULT_ID)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--stop-file", default=None)
    ap.add_argument("--tag", default="strict")
    args = ap.parse_args(argv)
    if args.seeds < 3 or args.seeds > 10:
        print("每批种子组数须在 3–10 之间。", flush=True)
        return 2
    if args.rounds < 1 or args.rounds > 12:
        print("轮数须在 1–12 之间。", flush=True)
        return 2
    if args.max_evals < 6:
        print("每批评估上限至少为 6。", flush=True)
        return 2
    if args.min_factors < 2 or args.max_factors < 2 or args.min_factors > args.max_factors:
        print("因子数范围无效：需满足 2 ≤ min-factors ≤ max-factors。", flush=True)
        return 2
    if args.target_n < 1:
        print("目标组合数至少为 1。", flush=True)
        return 2
    if args.time_limit_min <= 0:
        print("时间上限必须大于 0 分钟。", flush=True)
        return 2
    try:
        if args.criteria_json and args.criteria_file:
            print("严选条件无效：--criteria-json 与 --criteria-file 只能二选一。", flush=True)
            return 2
        raw_criteria = args.criteria_json
        if args.criteria_file:
            raw_criteria = Path(args.criteria_file).read_text(encoding="utf-8")
        criteria = normalize_criteria(raw_criteria or "")
    except OSError as exc:
        print(f"严选条件文件读取失败：{exc}", flush=True)
        return 2
    except (ValueError, TypeError, json.JSONDecodeError) as exc:
        print(f"严选条件无效：{exc}", flush=True)
        return 2
    if not (args.criteria_json or args.criteria_file):
        criteria["mode"] = args.mode
        criteria["at_least"] = args.at_least

    print("严选启动：读取工作台配置与标的", flush=True)
    from . import config as cfgmod
    cfg = workbench.cfg_for(args.workbench, cfgmod.load_config())
    syms = _universe(cfg)
    if len(syms) < MIN_XS:
        print(f"工作台 {args.workbench} 只有 {len(syms)} 只标的，横截面不足。", flush=True)
        return 2
    try:
        as_of = normalize_as_of(cfg, args.as_of)
    except ValueError as exc:
        print(str(exc), flush=True)
        return 2
    tfs = _parse_list(args.top_frac, float)
    sts = _parse_list(args.step, int)
    print(f"严选启动：构建面板（{len(syms)} 只标的）；面板完成后才开始计时", flush=True)
    try:
        eng = Engine(cfg, args.objective, args.recent_days, args.min_factors, args.max_factors,
                     tfs, sts, args.fee_bp, args.max_evals, args.seed_base,
                     end_date=as_of)
    except ValueError as exc:
        print(str(exc), flush=True)
        return 2
    print("严选启动：筛查因子池", flush=True)
    pool = [r["id"] for r in eng.screen(top_n=26)]
    if len(pool) < args.min_factors:
        print(f"筛查后只剩 {len(pool)} 项，低于 min-factors={args.min_factors}。", flush=True)
        return 2
    specs = combo_specs.load_specs(cfg)
    base_spec = specs.get("cs_sign10") or next(iter(specs.values()), None)
    if not base_spec:
        print("组合库里没有可用基准组合。", flush=True)
        return 2
    base_ids = [f for f in base_spec["factors"] if f not in eng.paused][:args.max_factors]
    if not base_ids:
        print("没有可用的 cs_sign10 基准组合。", flush=True)
        return 2
    print(f"严选启动：因子池 {len(pool)} 项；开始多批搜索", flush=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S") + (f"_{args.tag}" if args.tag else "")
    out = Path(args.out_dir) if args.out_dir else workbench.reports_root(args.workbench) / f"strict_{stamp}"
    runner = StrictRunner(eng, criteria, pool, base_ids, args, out)
    runner.run()
    return 0 if runner.stop_reason in ("target_reached", "timeout", "stopped") else 2


if __name__ == "__main__":
    raise SystemExit(main())
