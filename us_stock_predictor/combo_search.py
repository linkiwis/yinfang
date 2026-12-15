"""自动找搭配：因子筛查 → 贪心加减因子 + 参数自调 → 多段验证 → 落盘组合。

设计目标不是“再多一个报告”，而是把“找新因子、配新组合、多次试验”变成一条能自己跑的链路：
1. 用最近窗口的 RankIC 给 53 个可运行因子排序，剔掉弱因子和高度重复的因子；
2. 从现有组合、强 IC 因子集、随机种子出发，逐轮尝试加/减因子，并对集中度/换仓日做小范围自调；
3. 以“最近 N 日夏普（或后40% / 全区间）”为目标，回撤 −25% 作为硬约束；
4. 对最终候选给出逐年分段表现，避免只看一段；
5. 最优组合写入 data/factor_packs/search_*.json，工作台可直接选。
"""
from __future__ import annotations

from .env import app_root

import argparse
import base64
import html
import io
import itertools
import json
import os
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import combo_specs
from . import factor_runtime
from . import factor_silence
from . import workbench
from .combo_perf import _universe, normalize_as_of
from .cs_combo import metrics
from .cs_screen import build_full_panel
from .factor_pipeline import ic_series, mean_corr, winsor_z
from .cross_section import MIN_XS

ROOT = app_root()
REPORTS = ROOT / "reports"
RECORDS = ROOT / "data" / "experiments" / "index.json"
OBJECTIVES = {"recent": "最近窗口夏普", "tail40": "后40%夏普", "full": "全区间夏普"}
WARMUP = 280
TRAIN_WIN = 252
SHIFT = 20  # cs_combo.block_weights 固定用 20 日窗口错位，与 step 无关


class Budget(Exception):
    """评估次数用尽。"""


class TimeUp(Exception):
    """严选总时间上限到达，停止当前批次。"""


class StopRequested(Exception):
    """用户从 UI 请求停止严选。"""


def _json_safe(obj):
    """把 numpy 标量/数组转成原生类型；NaN/Inf 置 None，保证 JSON 合法。"""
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


def _export_cache(eng, path):
    """把 Engine.cache 全量导出为 JSON；daily/dates 等 numpy 数组一律排除。原子写入。"""
    records = []
    for rec in eng.cache.values():
        records.append({
            "key": [list(rec["ids"]), rec["mode"], float(rec["top_frac"]), int(rec["step"])],
            "ids": list(rec["ids"]), "mode": rec["mode"],
            "top_frac": float(rec["top_frac"]), "step": int(rec["step"]),
            "k": int(rec.get("k") or 0),
            "full": rec.get("full", {}), "tail": rec.get("tail", {}), "recent": rec.get("recent", {}),
            "score": rec["score"], "objective": rec.get("objective"), "penalty": rec.get("penalty"),
            "robust": rec.get("robust", rec["score"]), "years": rec.get("years", {}),
            "fold_ok": int(rec.get("fold_ok") or 0),
        })
    payload = {"window_end": eng.window_end, "trials": eng.trials,
               "panel_days": len(eng.dates), "paused": sorted(eng.paused),
               "n_records": len(records), "records": records}
    payload = _json_safe(payload)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)
    return path


class Engine:
    def __init__(self, cfg, objective="recent", recent_days=252, min_factors=6, max_factors=14,
                 top_fracs=(0.15, 0.25, 0.35), steps=(10, 20), fee_bp=10.0, max_evals=900, seed=7,
                 end_date=None, deadline=None, stop_file=None):
        self.cfg = cfg
        self.syms = _universe(cfg)
        self.workbench_id = str(cfg.get("_workbench") or workbench.DEFAULT_ID)
        self.paused = factor_silence.paused_ids(self.workbench_id)
        allowed = [fid for fid in factor_runtime.supported_ids() if fid not in self.paused]
        # 先在原始日 K 上截断到截止日，再做指标/公司行动/因子；搜索不可能看到之后的行情。
        self.panel = build_full_panel(self.syms, ids=allowed, end_date=end_date)
        self.ids = list(self.panel["ids"])
        self.xz = winsor_z(self.panel["x"])
        self.close = self.panel["close"]
        self.dates = pd.DatetimeIndex(self.panel["dates"])
        if len(self.dates) < WARMUP + 140:
            raise ValueError(f"测试截止 {end_date or '最新'} 只有 {len(self.dates)} 个交易日，"
                             f"不足预热 {WARMUP} 日 + 验证期，无法搜索")
        self.window_end = str(self.dates[-1].date())
        self.fwd = np.full_like(self.close, np.nan)
        self.fwd[:-20] = self.close[20:] / self.close[:-20] - 1.0
        self.ret = np.full_like(self.close, np.nan)
        self.ret[1:] = self.close[1:] / self.close[:-1] - 1.0
        # IC 只取决于因子值与未来收益，与具体组合无关：全表算一次，之后每个组合直接切片取均值
        self.ic_all = ic_series(self.xz, self.fwd)
        self.objective = objective
        self.recent_days = int(recent_days)
        self.min_factors = int(min_factors)
        self.max_factors = int(max_factors)
        self.top_fracs = tuple(float(x) for x in top_fracs)
        self.steps = tuple(int(x) for x in steps)
        self.fee = float(fee_bp) / 1e4
        self.max_evals = int(max_evals)
        self.seed = int(seed)
        self.deadline = deadline
        self.stop_file = str(stop_file) if stop_file else None
        self.cache: dict[tuple, dict] = {}
        self.trials = 0
        self.log: list[dict] = []

    # ---------- 因子筛查 ----------
    def screen(self, top_n=26):
        lo = max(0, len(self.dates) - max(self.recent_days, 260))
        ic = ic_series(self.xz[lo:], self.fwd[lo:])
        stat = []
        for k, fid in enumerate(self.ids):
            col = ic[:, k]
            col = col[np.isfinite(col)]
            m = float(col.mean()) if len(col) else 0.0
            sd = float(col.std(ddof=1)) if len(col) > 2 else 0.0
            stat.append({"id": fid, "ic": m, "ir": m / sd if sd > 1e-9 else 0.0,
                         "abs_ic": abs(m), "n": int(len(col))})
        stat.sort(key=lambda r: -r["abs_ic"])
        # 相关性去重：同一条信息只留 IC 更强的那个
        corr = mean_corr(self.xz[lo:])
        dropped = []
        keep = []
        for row in stat:
            k = self.ids.index(row["id"])
            dup = None
            for j in keep:
                kj = self.ids.index(j["id"])
                if abs(float(corr[k, kj])) > 0.85:
                    dup = j["id"]
                    break
            if dup:
                dropped.append({"id": row["id"], "dup_of": dup,
                                "corr": round(float(corr[k, self.ids.index(dup)]), 3)})
            else:
                keep.append(row)
        self.screen_rows = stat
        self.dropped = dropped
        return keep[:top_n]

    def _run(self, ids, mode, top_frac, step, fee):
        """与 cs_combo.run 同口径，但用预计算 IC 代替每次重算，单次评估从秒级降到亚秒级。"""
        cols = [self.ids.index(f) for f in ids]
        T, S = self.close.shape
        K = max(2, int(round(S * top_frac)))
        prev_w = np.zeros(S)
        daily = np.full(T, np.nan)
        xzc = self.xz[:, :, cols]
        # 与 cs_combo.run 同口径：保留最后一个只到数据末日的短区块，
        # 不让最后 1~step-1 个交易日的收益丢失。
        for t in range(WARMUP, T - 1, step):
            lo = max(0, t - TRAIN_WIN - SHIFT)
            hi = max(1, t - SHIFT)
            seg_ic = self.ic_all[lo:hi][:, cols]
            cnt = np.sum(np.isfinite(seg_ic), axis=0)
            w = np.zeros(len(ids))
            np.divide(np.nansum(seg_ic, axis=0), cnt, out=w, where=cnt > 0)
            w = np.where(np.isfinite(w), w, 0.0)
            if np.abs(w).sum() <= 0:
                w_f = np.ones(len(ids)) / len(ids)
            elif mode == "sign":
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
            r = np.nansum(np.where(np.isfinite(self.ret[seg]), self.ret[seg], 0.0) * w[None, :], axis=1)
            if len(r):
                r[0] -= turn
            daily[seg] = r
        return daily, K

    def _check_stop(self):
        """严选专用：每评估一次检查总时限和停止标志；普通搜索不传 deadline 时无影响。"""
        if self.deadline is not None and time.monotonic() >= float(self.deadline):
            raise TimeUp()
        if self.stop_file and Path(self.stop_file).exists():
            raise StopRequested()

    # ---------- 单次评估 ----------
    def evaluate(self, ids, mode="sign_equal", top_frac=0.25, step=20):
        self._check_stop()
        ids = tuple(sorted(ids))
        silent = [fid for fid in ids if fid in self.paused]
        if silent:
            raise ValueError("组合含静默因子，不能参与自动搜索：" + "、".join(silent))
        key = (ids, mode, float(top_frac), int(step))
        if key in self.cache:
            return self.cache[key]
        if self.trials >= self.max_evals:
            raise Budget()
        self.trials += 1
        if self.trials % 25 == 0:
            print(f"  …已评估 {self.trials} 次", flush=True)
        cs_mode = "sign" if mode == "sign_equal" else "ic"
        daily, K = self._run(list(ids), cs_mode, float(top_frac), int(step), self.fee)
        m = metrics(daily)
        valid = np.isfinite(daily)
        d = daily[valid]
        ds = self.dates[valid]
        if len(d) < 120 or not m:
            return self._empty(key)
        tail = d[int(len(d) * 0.6):]
        recent = d[-self.recent_days:]
        m_tail, m_recent = metrics(tail), metrics(recent)
        if not m_tail or not m_recent:
            return self._empty(key)
        # 逐年分段（最近 4 年）
        years = {}
        for y in sorted(set(ds.year))[-4:]:
            seg = d[np.asarray(ds.year == y)]
            if len(seg) > 40:
                years[int(y)] = float(metrics(seg)["sharpe"])
        fold_ok = sum(1 for v in years.values() if v >= 0.5)
        obj = {"recent": m_recent["sharpe"], "tail40": m_tail["sharpe"], "full": m["sharpe"]}[self.objective]
        penalty = 0.0
        if m["maxdd"] < -0.25:
            penalty += 20.0 * (abs(m["maxdd"]) - 0.25)
        if m["sharpe"] < 0.5:
            penalty += 1.0
        score = float(obj) - penalty
        robust = 0.6 * float(obj) + 0.4 * float(m["sharpe"]) - penalty
        rec = {"key": key, "ids": list(ids), "mode": mode, "top_frac": float(top_frac), "step": int(step),
               "k": K, "full": m, "tail": m_tail, "recent": m_recent,
               "score": score, "objective": float(obj), "penalty": penalty, "robust": float(robust),
               "years": years, "fold_ok": fold_ok, "daily": daily, "dates": ds}
        self.cache[key] = rec
        return rec

    @staticmethod
    def _empty(key):
        return {"key": key, "ids": list(key[0]), "mode": key[1], "top_frac": key[2], "step": key[3],
                "score": -99.0, "objective": -99.0, "penalty": 99.0, "full": {"sharpe": float("nan"),
                "annual": float("nan"), "maxdd": float("nan")}, "tail": {"sharpe": float("nan")},
                "recent": {"sharpe": float("nan")}, "years": {}, "fold_ok": 0,
                "daily": np.full(len(self.dates), np.nan), "dates": self.dates}

    def best_params(self, ids):
        best = None
        for tf, st in itertools.product(self.top_fracs, self.steps):
            r = self.evaluate(ids, "sign_equal", tf, st)
            if best is None or r["score"] > best["score"]:
                best = r
        return best

    # ---------- 贪心 ----------
    def greedy(self, seed_ids, pool_ids, rounds=6, tag="seed"):
        # max_factors 对所有候选都是硬约束；固定种子可能比用户设置的上限长，先截断。
        seed_ids = list(dict.fromkeys(seed_ids))[:self.max_factors]
        cur = self.best_params(seed_ids)
        self.log.append({"tag": tag, "action": "seed", "detail": ",".join(sorted(seed_ids)),
                         "before": None, "after": cur["score"], "ids": ",".join(sorted(seed_ids)),
                         "tf": cur["top_frac"], "step": cur["step"]})
        for r in range(rounds):
            if self.trials >= self.max_evals:
                break
            trials = []
            if len(cur["ids"]) > self.min_factors:
                for f in cur["ids"]:
                    sub = [x for x in cur["ids"] if x != f]
                    try:
                        trials.append(("drop " + f, self.best_params(sub)))
                    except Budget:
                        break
            if len(cur["ids"]) < self.max_factors:
                for f in pool_ids:
                    if f in cur["ids"]:
                        continue
                    sub = list(cur["ids"]) + [f]
                    try:
                        trials.append(("add " + f, self.best_params(sub)))
                    except Budget:
                        break
            if not trials:
                break
            best_act, best_r = max(trials, key=lambda x: x[1]["score"])
            if best_r["score"] <= cur["score"] + 1e-6:
                self.log.append({"tag": tag, "action": "stop", "detail": f"round {r + 1} 无改进",
                                 "before": cur["score"], "after": best_r["score"], "ids": "",
                                 "tf": "", "step": ""})
                break
            self.log.append({"tag": tag, "action": best_act, "detail": f"{'剔除' if 'drop' in best_act else '加入'}"
                             f" {best_act.split(' ', 1)[1]}", "before": cur["score"],
                             "after": best_r["score"], "ids": ",".join(sorted(best_r["ids"])),
                             "tf": best_r["top_frac"], "step": best_r["step"]})
            cur = best_r
        return cur

    def top(self, n=10, dedupe=True):
        """按稳健分取前 n；同一组因子只保留最高稳健分的参数变体。

        evaluate() 会缓存同一组因子的不同 top_frac/step 组合，原实现直接切片会让
        榜单出现多行相同因子集；展示和写组合都只应看到唯一因子集。
        """
        rows = [r for r in self.cache.values() if np.isfinite(r["score"])]
        rows.sort(key=lambda r: (-r.get("robust", r["score"]), -r["score"], -r["full"]["sharpe"]))
        if not dedupe:
            return rows[:n]
        picked = []
        seen = set()
        for r in rows:
            key = tuple(sorted(r["ids"]))
            if key in seen:
                continue
            seen.add(key)
            picked.append(r)
            if len(picked) >= n:
                break
        return picked


def _html(engine, leaders, best, base, out, args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for name in ("Microsoft YaHei", "SimHei"):
        try:
            plt.rcParams["font.family"] = name
            break
        except Exception:
            continue
    plt.rcParams["axes.unicode_minus"] = False

    labels = [f"#{i + 1} {len(r['ids'])}因子" for i, r in enumerate(leaders)]
    vals = [r["objective"] for r in leaders]
    fig, ax = plt.subplots(figsize=(8.6, 2.9), dpi=170)
    bars = ax.bar(range(len(leaders)), vals, color="#1f4e79")
    ax.set_xticks(range(len(leaders)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel(OBJECTIVES[engine.objective])
    ax.grid(axis="y", color="#e2e5e9", lw=0.7)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + (0.03 if v >= 0 else -0.08), f"{v:.2f}",
                ha="center", fontsize=8, color="#1f4e79")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    img = base64.b64encode(buf.getvalue()).decode()

    freq = {}
    for r in leaders:
        for f in r["ids"]:
            freq[f] = freq.get(f, 0) + 1
    freq_rows = "".join(f"<tr><td>{html.escape(k)}</td><td>{v}</td></tr>"
                         for k, v in sorted(freq.items(), key=lambda kv: -kv[1])[:15])

    trs = []
    for i, r in enumerate(leaders, 1):
        yr = " / ".join(f"{y}:{v:.2f}" for y, v in r["years"].items()) or "—"
        trs.append(
            f"<tr><td>{i}</td><td class='ids'>{html.escape(' '.join(r['ids']))}</td>"
            f"<td>{len(r['ids'])}</td><td>{'方向等权' if r['mode'] == 'sign_equal' else '滚动IC'}</td>"
            f"<td>{r['top_frac']:.0%}</td><td>{r['step']}</td>"
            f"<td>{r['full']['annual']:+.2%}</td><td>{r['full']['sharpe']:.2f}</td>"
            f"<td>{r['full']['maxdd']:.1%}</td><td>{r['tail']['sharpe']:.2f}</td>"
            f"<td>{r['recent']['sharpe']:.2f}</td><td>{r['fold_ok']}/{len(r['years'])}</td>"
            f"<td class='score'>{r['score']:.2f}</td><td>{r.get('robust', r['score']):.2f}</td></tr>")
    log_rows = []
    for e in engine.log:
        if e["action"] in ("seed", "stop"):
            continue
        before = "—" if e["before"] is None else f"{e['before']:.2f}"
        log_rows.append(f"<tr><td>{html.escape(e['tag'])}</td><td>{html.escape(e['action'])}</td>"
                        f"<td>{before}</td><td>{e['after']:.2f}</td>"
                        f"<td>{e['tf']}/{e['step']}</td></tr>")
    drop_rows = "".join(f"<tr><td>{html.escape(d['id'])}</td><td>{html.escape(d['dup_of'])}</td>"
                        f"<td>{d['corr']:.2f}</td></tr>" for d in engine.dropped)

    bm = base or {}
    cmp_txt = (f" vs 现有 cs_sign10 {bm['objective']:.2f}" if "objective" in bm else "（本次未跑基准对照）")
    concl = (f"搜索 {engine.trials} 次评估，最优 {len(best['ids'])} 因子组合；"
             f"目标（{OBJECTIVES[engine.objective]}）{best['objective']:.2f}{cmp_txt}；"
             f"全区间夏普 {best['full']['sharpe']:.2f} / 回撤 {best['full']['maxdd']:.1%}")
    page = f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><title>自动找搭配</title>
<style>
body{{margin:0;background:#f6f5f1;color:#1d2126;font-family:"Microsoft YaHei",system-ui}}
.wrap{{max-width:1180px;margin:0 auto;padding:22px 16px 48px}}
h1{{font-size:21px;margin:0 0 3px}} .lead{{color:#6f747b;font-size:12.5px}}
.concl{{background:#fff;border-left:3px solid #1f4e79;padding:9px 12px;margin:12px 0;font-size:13px}}
img{{width:100%;background:#fff;border:1px solid #e4e1d9;margin:8px 0 14px}}
section{{margin-top:26px}} h2{{font-size:15px;margin:0 0 4px;padding-left:9px;border-left:3px solid #1f4e79}}
.note{{font-size:12.5px;color:#747980;margin:2px 0 8px}}
table{{width:100%;border-collapse:collapse;background:#fff;font-size:12px}}
th,td{{padding:7px 8px;border-bottom:1px solid #ecebe6;text-align:right;white-space:nowrap}}
th:nth-child(2),td:nth-child(2),th:nth-child(1),td:nth-child(1){{text-align:left}}
th{{background:#fbfaf7;color:#6f747b;font-weight:500}}
.ids{{font-family:Consolas,monospace;font-size:11px;white-space:normal;max-width:360px}}
.score{{color:#1f4e79;font-weight:600}}
.foot{{margin-top:28px;padding-top:12px;border-top:1px solid #e6e3dc;color:#7b8087;font-size:12px;line-height:1.7}}
</style></head><body><div class="wrap">
<h1>自动找搭配 · {OBJECTIVES[engine.objective]}</h1>
<div class="lead">因子池 {len(engine.ids)} 项（{len(engine.screen_rows)} 项有 IC，{len(engine.dropped)} 项因高度重复被剔）；
候选池 {len(args.pool)} 项；种子 {args.seeds} 组 × 每轮加/减因子；集中度 {engine.top_fracs} · 换仓 {engine.steps}；榜单为唯一因子集（同集只留最高稳健参数）；
上限 {engine.max_evals} 次评估，实际 {engine.trials} 次；本工作台静默 {len(engine.paused)} 项已排除。</div>
<div class="concl">{html.escape(concl)}</div>
<img src="data:image/png;base64,{img}">
<section><h2>候选榜单（前 {len(leaders)} 个唯一因子集）</h2>
<div class="note">目标分 = 目标值 − 回撤/全区间惩罚；稳健分 = 0.6×目标值 + 0.4×全区间夏普 − 惩罚，榜单按稳健分排序，兼顾“当下”和长期。后40%夏普与最近窗口夏普分开列，防止只看一段。同一组因子只保留最高稳健分的参数变体，避免榜单出现重复因子集。</div>
<div style="overflow-x:auto"><table><thead><tr><th>#</th><th>因子</th><th>个数</th><th>权重</th><th>集中度</th>
<th>换仓</th><th>全区间年化</th><th>全区间夏普</th><th>回撤</th><th>后40%夏普</th><th>最近夏普</th>
<th>分段达标</th><th>目标分</th><th>稳健分</th></tr></thead><tbody>{''.join(trs)}</tbody></table></div>
</section>
<section><h2>自动调整记录</h2>
<div class="note">每条是一次被接受的加/减因子动作；每接受一次都会重扫集中度与换仓日。</div>
<table><thead><tr><th>种子</th><th>动作</th><th>改前 score</th><th>改后 score</th><th>集中度/换仓</th></tr></thead>
<tbody>{''.join(log_rows)}</tbody></table>
</section>
<section><h2>被剔除的重复因子（|相关| &gt; 0.85）</h2>
<table><thead><tr><th>因子</th><th>与谁重复</th><th>相关</th></tr></thead><tbody>{drop_rows}</tbody></table>
</section>
<section><h2>候选榜单里出现最多的因子</h2>
<table><thead><tr><th>因子</th><th>出现次数</th></tr></thead><tbody>{freq_rows}</tbody></table>
</section>
<div class="foot">数据截止：{engine.window_end}；搜索只加载该日及以前的日 K，之后的行情没有进入面板。
目标值在最近 {engine.recent_days} 个交易日上计算（或后40%/全区间，按本次选择）；回撤以全区间为约束，
低于 −25% 按超出幅度扣分。分段达标=最近最多 4 个自然年里夏普≥0.5 的年数。搜索与验证用的是同一段历史，
榜单属于样本内择优；分段只做一致性参考，不等于未来收益。因子池仅限本地有公式的 {len(engine.ids)} 项，
目录里另外一千多项没有数据适配器，不能直接进搜索。</div>
</div></body></html>"""
    path = out / "search.html"
    path.write_text(page, encoding="utf-8")
    return path


def build_seed_sets(eng, pool, base_ids, n_seeds, seed):
    """构造一批搜索的起点；与 main 内的顺序保持一致。

    固定起点（当前组合、IC 前 8、IC 前 12）+ 剩余数量的随机起点。
    严选每批只改 seed，因此固定起点会命中缓存，随机起点负责产生新因子集。
    """
    rng = random.Random(int(seed))
    seed_hi = min(eng.max_factors, 12)
    seeds = []
    if base_ids and len(base_ids) >= eng.min_factors:
        seeds.append(("当前组合", list(base_ids)))
    seeds.append(("IC 前 8", pool[:min(8, eng.max_factors)]))
    seeds.append(("IC 前 12", pool[:min(12, eng.max_factors)]))
    random_n = max(0, int(n_seeds) - 3) if seed_hi >= eng.min_factors else 0
    for i in range(random_n):
        k = rng.randint(eng.min_factors, seed_hi)
        seeds.append((f"随机种子{i + 1}", rng.sample(pool, k)))
    return seeds


def main(argv=None):
    ap = argparse.ArgumentParser(prog="combo-search", description="自动搜索因子搭配")
    ap.add_argument("--objective", default="recent", choices=list(OBJECTIVES))
    ap.add_argument("--recent-days", type=int, default=252)
    ap.add_argument("--as-of", default=None, help="搜索截止日 YYYY-MM-DD（会取不晚于该日的最后交易日）")
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--min-factors", type=int, default=6)
    ap.add_argument("--max-factors", type=int, default=14)
    ap.add_argument("--top-frac", default="0.15,0.25,0.35")
    ap.add_argument("--step", default="10,20")
    ap.add_argument("--fee-bp", type=float, default=10.0)
    ap.add_argument("--max-evals", type=int, default=900)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--tag", default="")
    ap.add_argument("--write-top", type=int, default=1, help="写入前 N 名（默认 1）")
    ap.add_argument("--write-rank", default="robust", choices=["robust", "recent", "score", "annual"],
                    help="写入排序口径；recent=最近窗口夏普")
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--export-cache", default=None,
                    help="把本次 Engine.cache 全部评估记录导出为 JSON（排除 daily/dates 数组）")
    ap.add_argument("--report-dir", default=None,
                    help="重定向本次 search 报告目录（默认仍是工作台 reports root）")
    ap.add_argument("--workbench", default=workbench.DEFAULT_ID, help="工作台 ID（wb1 为原工作台）")
    args = ap.parse_args(argv)
    if args.max_evals < 6:
        print("评估上限太小：一组参数就要 6 次评估，请把 --max-evals 至少设为 6。", flush=True)
        return 2
    if args.min_factors < 2 or args.max_factors < 2 or args.min_factors > args.max_factors:
        print("因子数范围无效：需满足 2 ≤ min-factors ≤ max-factors。", flush=True)
        return 2

    from . import config as cfgmod
    cfg = workbench.cfg_for(args.workbench, cfgmod.load_config())
    syms = _universe(cfg)
    if len(syms) < MIN_XS:
        print(f"工作台 {args.workbench} 只有 {len(syms)} 只标的；横截面因子至少需要 {MIN_XS} 只。", flush=True)
        return 2
    try:
        as_of = normalize_as_of(cfg, args.as_of)
    except ValueError as exc:
        print(str(exc), flush=True)
        return 2
    if args.as_of and as_of:
        print(f"搜索截止：请求 {args.as_of} → 对齐交易日 {as_of}", flush=True)
    tfs = tuple(float(x) for x in args.top_frac.split(",") if x.strip())
    sts = tuple(int(x) for x in args.step.split(",") if x.strip())
    try:
        eng = Engine(cfg, args.objective, args.recent_days, args.min_factors, args.max_factors,
                     tfs, sts, args.fee_bp, args.max_evals, args.seed, end_date=as_of)
    except ValueError as exc:
        print(str(exc), flush=True)
        return 2
    print(f"面板：{len(eng.syms)} 只 / {len(eng.ids)} 因子 / {len(eng.dates)} 天 / 截止 {eng.window_end}"
          f"；本工作台静默 {len(eng.paused)} 项已排除", flush=True)
    if len(eng.ids) < args.min_factors:
        print(f"可搜索因子只有 {len(eng.ids)} 项，低于 --min-factors={args.min_factors}；"
              "先在候选库恢复部分静默因子。", flush=True)
        return 2

    pool = [r["id"] for r in eng.screen(top_n=26)]
    args.pool = pool
    print(f"因子筛查：保留 {len(pool)} 项，剔除重复 {len(eng.dropped)} 项", flush=True)
    if len(pool) < args.min_factors:
        print(f"筛查后只剩 {len(pool)} 项，低于 --min-factors={args.min_factors}。", flush=True)
        return 2

    specs = combo_specs.load_specs(cfg)
    base_spec = specs.get("cs_sign10") or next(iter(specs.values()))
    base_ids = [f for f in base_spec["factors"] if f not in eng.paused][:args.max_factors]
    base = None
    if len(base_ids) >= args.min_factors:
        try:
            base = eng.best_params(base_ids)
        except Budget:
            base = None
        if base is not None:
            print(f"基准 cs_sign10：目标 {base['objective']:.2f} 全区间夏普 {base['full']['sharpe']:.2f}", flush=True)
    else:
        print(f"基准 cs_sign10 排除静默因子后只剩 {len(base_ids)} 项，本次不作基准对照。", flush=True)

    seeds = build_seed_sets(eng, pool, base_ids, args.seeds, args.seed)
    leaders = []
    per_seed = max(12, args.max_evals // max(1, len(seeds)))
    for tag, ids in seeds:
        if eng.trials >= args.max_evals:
            break
        left = args.max_evals - eng.trials
        if left < 6:  # 一组参数就 6 次评估，剩余不够就别开新种子
            break
        eng.max_evals = min(args.max_evals, eng.trials + max(6, min(per_seed, left)))
        cur = None
        try:
            cur = eng.greedy(ids, pool, rounds=args.rounds, tag=tag)
        except Budget:
            pass
        if cur is not None:
            leaders.append(cur)
        print(f"  [{tag}] 收到 {len(cur['ids'])} 因子 score {cur['score']:.2f} "
              f"（评估 {eng.trials} 次）", flush=True)
    eng.max_evals = args.max_evals

    leaders = eng.top(12)
    if not leaders:
        print("没有可用候选（评估预算可能过小），请提高 --max-evals。", flush=True)
        return 2
    best = leaders[0]
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S") + (f"_{args.tag}" if args.tag else "")
    prefix = "" if args.workbench == workbench.DEFAULT_ID else f"{args.workbench}_"
    stamp = prefix + stamp
    if args.report_dir:
        out = Path(args.report_dir)
    else:
        out = workbench.reports_root(args.workbench) / f"search_{stamp}"
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for i, r in enumerate(leaders, 1):
        rows.append({"rank": i, "factors": " ".join(r["ids"]), "n_factors": len(r["ids"]),
                     "mode": r["mode"], "top_frac": r["top_frac"], "step": r["step"],
                     "annual": r["full"]["annual"], "sharpe": r["full"]["sharpe"],
                     "maxdd": r["full"]["maxdd"], "tail_sharpe": r["tail"]["sharpe"],
                     "recent_sharpe": r["recent"]["sharpe"], "fold_ok": r["fold_ok"],
                     "score": r["score"], "robust": r.get("robust", r["score"]),
                     "fee_bp": eng.fee * 1e4, "years": len(r["years"]),
                     "window_end": eng.window_end})
    pd.DataFrame(rows).to_csv(out / "results.csv", index=False, encoding="utf-8-sig")

    saved = []
    if not args.no_save:
        # 默认仍写稳健分第 1；--write-top/--write-rank 可写前 N（例如最近夏普前 3）。
        write_pool = list(leaders)
        if args.write_rank == "recent":
            write_pool.sort(key=lambda r: (-(r["recent"]["sharpe"] if np.isfinite(r["recent"]["sharpe"]) else -9e9),
                                           -r.get("robust", r["score"])))
        elif args.write_rank == "score":
            write_pool.sort(key=lambda r: (-(r["score"] if np.isfinite(r["score"]) else -9e9),))
        elif args.write_rank == "annual":
            write_pool.sort(key=lambda r: (-(r["full"]["annual"] if np.isfinite(r["full"]["annual"]) else -9e9),))
        write_rows = write_pool[:max(0, min(int(args.write_top), len(write_pool)))]
        for i, r in enumerate(write_rows, 1):
            pid = f"search_{stamp}" if args.write_top == 1 else f"search_{stamp}_r{i}"
            spec = dict(base_spec)
            spec.update({"id": pid, "name": f"自动搜索·{OBJECTIVES[args.objective]}·{args.write_rank}#{i}",
                         "factors": r["ids"], "weight_mode": r["mode"],
                         "top_frac": r["top_frac"], "rebalance_days": r["step"],
                         "fee_oneway": eng.fee, "priority": 40 + i - 1,
                         "workbench": args.workbench, "window_end": eng.window_end,
                         "selection_rank": args.write_rank,
                         "note": f"自动搜索 {stamp}；工作台 {args.workbench}；截止 {eng.window_end}；"
                                 f"{args.write_rank} 第 {i}；score {r['score']:.2f}；"
                                 f"共评估 {eng.trials} 次"})
            combo_specs.save_spec(spec)
            saved.append(pid)
        if saved:
            RECORDS.parent.mkdir(parents=True, exist_ok=True)
            hist = {"experiments": []}
            if RECORDS.exists():
                try:
                    old_hist = json.loads(RECORDS.read_text(encoding="utf-8"))
                    if isinstance(old_hist, dict) and isinstance(old_hist.get("experiments"), list):
                        hist = old_hist
                    elif isinstance(old_hist, list):
                        hist = {"experiments": old_hist}
                except ValueError:
                    hist = {"experiments": []}
            hist["experiments"].append({"time": stamp, "kind": "search", "objective": args.objective,
                                        "trials": eng.trials, "best": saved[0] if saved else "",
                                        "saved": saved, "selection_rank": args.write_rank,
                                        "window_end": eng.window_end,
                                        "score": round(best["score"], 4), "workbench": args.workbench,
                                        "universe": len(eng.syms),
                                        "factors": best["ids"], "report": str(out)})
            RECORDS.write_text(json.dumps(hist, ensure_ascii=False, indent=2), encoding="utf-8")

    payload = {"args": vars(args), "trials": eng.trials, "window_end": eng.window_end,
               "workbench": args.workbench, "paused": sorted(eng.paused), "saved": saved,
               "best": {k: best[k] for k in ("ids", "mode", "top_frac", "step", "score", "objective",
                                             "fold_ok", "years")},
               "n_unique": len({tuple(sorted(r["ids"])) for r in leaders}),
               "leaders": [{"ids": r["ids"], "mode": r["mode"], "top_frac": r["top_frac"], "step": r["step"],
                            "score": r["score"], "robust": r.get("robust", r["score"]),
                            "annual": r["full"]["annual"], "sharpe": r["full"]["sharpe"],
                            "maxdd": r["full"]["maxdd"], "tail_sharpe": r["tail"]["sharpe"],
                            "recent_sharpe": r["recent"]["sharpe"], "fold_ok": r["fold_ok"]}
                           for r in leaders],
               "screen": eng.screen_rows[:30], "dropped": eng.dropped, "log": eng.log}
    (out / "search.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.export_cache:
        cache_path = _export_cache(eng, args.export_cache)
        print(f"缓存已导出：{cache_path}", flush=True)
    visual = _html(eng, leaders, best, base, out, args)

    print(f"最优：{len(best['ids'])} 因子 · 目标 {best['objective']:.2f} · "
          f"全区间 {best['full']['annual']:+.2%}/{best['full']['sharpe']:.2f}/{best['full']['maxdd']:.1%} · "
          f"最近 {best['recent']['sharpe']:.2f}", flush=True)
    if saved:
        print(f"已写入组合：{', '.join(saved)}（工作台下拉可直接选）", flush=True)
    print("REPORT_PATH=" + str(visual))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

