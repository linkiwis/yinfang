"""搜索严选的 Tk 面板：默认只展示结果；用户点击“写入”后才写组合库。"""
from __future__ import annotations

from .env import app_root

import csv
import json
import math
import os
import queue
import subprocess
import sys
import threading
from datetime import datetime
from pathlib import Path
from tkinter import messagebox, ttk
import tkinter as tk

from . import combo_specs, workbench

ROOT = app_root()

METRICS = [
    ("robust", "稳健分", "≥", ""),
    ("score", "目标分", "≥", ""),
    ("recent_sharpe", "最近夏普", "≥", ""),
    ("tail_sharpe", "后40%夏普", "≥", ""),
    ("sharpe", "全区间夏普", "≥", ""),
    ("annual", "全区间年化", "≥", "%"),
    ("maxdd", "最大回撤", "≤", "%"),
]

DEFAULT = {
    "target": "12", "minutes": "30", "seeds": "5", "rounds": "6", "evals": "600",
    "seed": "7", "seed_step": "1", "min_factors": "6", "max_factors": "14",
    "top_frac": "15,25,35", "step": "10,20", "fee": "10", "recent": "252",
}

# 结果表排序方式：7 个指标一律从高到低；最大回撤为负数，数值越大（越接近 0）越好。
SORT_OPTIONS = {
    "robust": "稳健分",
    "score": "目标分",
    "recent_sharpe": "最近夏普",
    "tail_sharpe": "后40%夏普",
    "sharpe": "全区间夏普",
    "annual": "全区间年化",
    "maxdd": "最大回撤（小者优）",
}


def _metric(row, key):
    try:
        value = float(row.get(key))
    except (TypeError, ValueError):
        return float("-inf")
    return value if math.isfinite(value) else float("-inf")


def sort_rows(rows, key="robust"):
    """按指定指标降序；同分按稳健分降序、原始排名升序。"""
    rows = list(rows)
    return sorted(
        rows,
        key=lambda r: (-_metric(r, key), -_metric(r, "robust"), int(r.get("rank") or 0)),
    )


def _runs(app):
    root = workbench.reports_root(app.workbench_id)
    out = []
    if root.exists():
        for d in root.glob("strict_*"):
            if (d / "summary.json").is_file():
                out.append(d)
    return sorted(out, key=lambda d: d.stat().st_mtime, reverse=True)


def _read_rows(path):
    rows = []
    with (Path(path) / "all_candidates.csv").open(encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            for k in ("n_factors", "step", "k", "fold_ok", "years", "first_batch",
                      "last_batch", "last_seed", "pass_count", "enabled_count", "rank"):
                r[k] = int(float(r.get(k) or 0))
            for k in ("top_frac", "robust", "score", "recent_sharpe", "tail_sharpe",
                      "sharpe", "annual", "maxdd", "fee_bp"):
                r[k] = _optional_float(r.get(k))
            r["qualified"] = str(r.get("qualified") or "").lower() == "true"
            r["partial"] = str(r.get("partial") or "").lower() == "true"
            rows.append(r)
    return rows


def qualified_rows(rows):
    """「全部达标」只允许达标行；候选必须走选中/前3/前5，不能被一键全写。"""
    return [r for r in rows if bool(r.get("qualified"))]


def _optional_float(raw):
    """CSV 空值/NaN 保留为 None；不能改成 0，否则缺失指标会参与排序。"""
    if raw is None or str(raw).strip() == "":
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _fmt(value, digits=2, pct=False, signed=False):
    if value is None:
        return "—"
    try:
        value = float(value)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(value):
        return "—"
    if pct:
        return f"{value:+.{digits}%}" if signed else f"{value:.{digits}%}"
    return f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"


def _num(var, label, low, high, integer=True):
    try:
        raw = float(str(var.get()).strip())
    except (TypeError, ValueError):
        raise ValueError(f"{label}必须填数字")
    if integer and not raw.is_integer():
        raise ValueError(f"{label}必须是整数")
    value = int(raw) if integer else raw
    if not low <= value <= high:
        raise ValueError(f"{label}须在 {low}–{high} 之间")
    return value


def _list(text, label, low, high, integer=True):
    parts = [p.strip().replace("%", "") for p in str(text).replace("，", ",").split(",") if p.strip()]
    if not parts:
        raise ValueError(f"{label}不能为空")
    out = []
    for part in parts:
        try:
            raw = float(part)
        except (TypeError, ValueError):
            raise ValueError(f"{label}只能填数字，用逗号分隔")
        if integer and not raw.is_integer():
            raise ValueError(f"{label}只能填整数，用逗号分隔")
        value = int(raw) if integer else raw
        if not low <= value <= high:
            raise ValueError(f"{label}每项须在 {low}–{high} 之间")
        if value not in out:
            out.append(value)
    return out


def _top_fracs(text):
    # 0.15 和 15 都要接受；先放宽到 0.01，再在下面归一化。
    values = _list(text, "集中度", 0.01, 100, integer=False)
    out = []
    for v in values:
        if 1 < v <= 100:
            v /= 100.0
        if not 0 < v <= 1:
            raise ValueError("集中度须在 0–100% 之间")
        if v not in out:
            out.append(v)
    return out


def row_to_spec(row, stamp, workbench_id, priority=40):
    """把严选结果行转成 combo_specs 规格；不落盘，调用方负责保存。"""
    factors = str(row.get("ids") or "").split()
    if not factors:
        raise ValueError("结果行没有因子")
    mode = str(row.get("mode") or "sign_equal")
    if mode not in combo_specs.VALID_MODES:
        mode = "sign_equal"
    ranked = int(row.get("rank") or 0)
    n_factors = len(factors)
    status = "达标" if bool(row.get("qualified")) else "候选"
    raw_fee = row.get("fee_bp")
    fee_bp = 10.0 if raw_fee in (None, "") else float(raw_fee)
    spec = {
        "id": f"strict_{stamp}_r{ranked}",
        "name": f"搜索严选·{status}#{ranked}·{n_factors}因子·{stamp[:13]}",
        "factors": factors,
        "weight_mode": mode,
        "top_frac": float(row.get("top_frac") or 0.25),
        "rebalance_days": int(row.get("step") or 20),
        "fee_oneway": fee_bp / 1e4,
        "priority": int(priority),
        "workbench": str(workbench_id),
        "window_end": str(row.get("window_end") or ""),
        "selection_rank": "strict_qualified" if bool(row.get("qualified")) else "strict_candidate",
        "note": (f"搜索严选 {stamp} 排名 {ranked}；{status} "
                 f"{int(row.get('pass_count') or 0)}/{int(row.get('enabled_count') or 0)}；"
                 f"稳健分 {float(row.get('robust') or 0):.2f}；目标分 {float(row.get('score') or 0):.2f}；"
                 f"批次 {int(row.get('first_batch') or 0)}-{int(row.get('last_batch') or 0)}；"
                 f"seed {int(row.get('last_seed') or 0)}；截止 {row.get('window_end') or '—'}；"
                 f"样本内筛选，未做样本外验证"),
    }
    return spec


def open_strict_search_dialog(app):
    top = tk.Toplevel(app.win)
    top.title("搜索严选：多批搜索 → 7 项指标过滤")
    top.transient(app.win)
    sw, sh = top.winfo_screenwidth(), top.winfo_screenheight()
    top.geometry(f"{min(1420, sw - 40)}x{min(880, sh - 80)}+34+24")
    top.minsize(980, 700)

    title = ttk.Frame(top)
    title.pack(fill="x", padx=14, pady=(10, 0))
    ttk.Label(title, text="搜索严选", font=("Microsoft YaHei", 15, "bold")).pack(side="left")
    ttk.Label(title, text="每批换 seed，全量唯一因子集入池；达标停，超时也出结果",
              foreground="#6b7785").pack(side="left", padx=(10, 0), pady=(6, 0))
    ttk.Label(top, text="默认搜索口径：目标 最近窗口夏普，窗口 252 日，费用 10bp；"
                        "费用/窗口/目标在全部批次锁定，避免严选阈值不可比。",
              foreground="#6b7785", wraplength=1320).pack(fill="x", padx=14, pady=(2, 5))

    batch = ttk.LabelFrame(top, text="批次参数（搜索前确定；批次间只递增随机种子）")
    batch.pack(fill="x", padx=14, pady=(2, 4))
    vars = {}
    for key, val in DEFAULT.items():
        vars[key] = tk.StringVar(value=val)

    def lab(text, row, col):
        ttk.Label(batch, text=text).grid(row=row, column=col, sticky="w", padx=(5, 2), pady=2)

    def spin(var, low, high, row, col, width=5, inc=1):
        ttk.Spinbox(batch, from_=low, to=high, increment=inc, width=width,
                    textvariable=var).grid(row=row, column=col, sticky="w", padx=(0, 8), pady=2)

    lab("目标组合数", 0, 0); spin(vars["target"], 1, 50, 0, 1, 5)
    lab("时间上限（分钟）", 0, 2); spin(vars["minutes"], 1, 180, 0, 3, 5)
    lab("起始 seed", 0, 4); spin(vars["seed"], 1, 999999, 0, 5, 7)
    lab("种子步长", 0, 6); spin(vars["seed_step"], 1, 1000, 0, 7, 4)
    lab("每批种子组数", 1, 0); spin(vars["seeds"], 3, 10, 1, 1, 4)
    lab("每批轮数", 1, 2); spin(vars["rounds"], 1, 12, 1, 3, 4)
    lab("每批评估上限", 1, 4); spin(vars["evals"], 60, 2000, 1, 5, 6, inc=60)
    lab("因子数", 1, 6); spin(vars["min_factors"], 2, 30, 1, 7, 3)
    ttk.Label(batch, text="到").grid(row=1, column=8, sticky="w")
    spin(vars["max_factors"], 2, 30, 1, 9, 3)
    lab("集中度%（多值）", 2, 0)
    ttk.Entry(batch, textvariable=vars["top_frac"], width=14).grid(row=2, column=1, columnspan=2,
                                                                   sticky="w", padx=(0, 8), pady=2)
    lab("换仓日（多值）", 2, 3)
    ttk.Entry(batch, textvariable=vars["step"], width=10).grid(row=2, column=4, sticky="w",
                                                               padx=(0, 8), pady=2)
    lab("单边费用 bp", 2, 5); spin(vars["fee"], 0, 100, 2, 6, 5)
    lab("最近窗口日", 2, 7); spin(vars["recent"], 60, 756, 2, 8, 5)
    ttk.Label(batch, text="固定口径：目标 最近窗口夏普；集中度可填 15,25,35，也可填 0.15,0.25,0.35；"
                          "换仓日可填 10,20。",
              foreground="#6b7785").grid(row=3, column=0, columnspan=10, sticky="w", padx=5, pady=(2, 0))

    crit = ttk.LabelFrame(top, text="严选条件（默认不勾选；至少勾 1 条并填阈值）")
    crit.pack(fill="x", padx=14, pady=(2, 4))
    checked = {}
    thresholds = {}
    for i, (key, label, op, unit) in enumerate(METRICS):
        row = i // 2
        col0 = (i % 2) * 3
        var = tk.BooleanVar(value=False)
        checked[key] = var
        ttk.Checkbutton(crit, text=label, variable=var).grid(row=row, column=col0, sticky="w",
                                                             padx=(6, 2), pady=2)
        ttk.Label(crit, text=op).grid(row=row, column=col0 + 1, sticky="w")
        val = tk.StringVar(value="")
        thresholds[key] = val
        ttk.Entry(crit, textvariable=val, width=10).grid(row=row, column=col0 + 2, sticky="w",
                                                          padx=(0, 3), pady=2)
        if unit:
            ttk.Label(crit, text=unit, foreground="#6b7785").grid(row=row, column=col0 + 3, sticky="w")

    mode = tk.StringVar(value="all")
    mrow = 4
    ttk.Label(crit, text="达标模式").grid(row=mrow, column=0, sticky="w", padx=(6, 2), pady=(7, 2))
    ttk.Radiobutton(crit, text="任一满足", variable=mode, value="any").grid(row=mrow, column=1, sticky="w")
    ttk.Radiobutton(crit, text="全部满足", variable=mode, value="all").grid(row=mrow, column=2, sticky="w")
    ttk.Radiobutton(crit, text="至少", variable=mode, value="at_least").grid(row=mrow, column=3, sticky="w")
    at_least = tk.StringVar(value="2")
    ttk.Spinbox(crit, from_=1, to=7, width=4, textvariable=at_least).grid(row=mrow, column=4, sticky="w")
    ttk.Label(crit, text="条", foreground="#6b7785").grid(row=mrow, column=5, sticky="w")

    bar = ttk.Frame(top)
    bar.pack(fill="x", padx=14, pady=(4, 2))
    start_btn = ttk.Button(bar, text="开始严选")
    start_btn.pack(side="left")
    stop_btn = ttk.Button(bar, text="停止", state="disabled")
    stop_btn.pack(side="left", padx=6)
    report_btn = ttk.Button(bar, text="打开报告", state="disabled")
    report_btn.pack(side="left", padx=6)
    ttk.Button(bar, text="恢复设计默认", command=lambda: reset_defaults()).pack(side="left", padx=6)
    only_q = tk.BooleanVar(value=True)
    ttk.Checkbutton(bar, text="仅显示达标", variable=only_q).pack(side="left", padx=(14, 0))
    status = ttk.Label(bar, text="等待设置严选条件", foreground="#6b7785")
    status.pack(side="left", padx=12)

    sort_var = tk.StringVar(value=SORT_OPTIONS["robust"])
    writebar = ttk.Frame(top)
    writebar.pack(fill="x", padx=14, pady=(2, 2))
    ttk.Label(writebar, text="排序").pack(side="left")
    sort_box = ttk.Combobox(writebar, state="readonly", width=14,
                            values=list(SORT_OPTIONS.values()), textvariable=sort_var)
    sort_box.pack(side="left", padx=(4, 10))
    write_sel_btn = ttk.Button(writebar, text="写入选中为组合")
    write_sel_btn.pack(side="left")
    write_top3_btn = ttk.Button(writebar, text="写入前3名")
    write_top3_btn.pack(side="left", padx=(6, 0))
    write_top5_btn = ttk.Button(writebar, text="写入前5名")
    write_top5_btn.pack(side="left", padx=(6, 0))
    write_all_btn = ttk.Button(writebar, text="写入全部严选达标组合")
    write_all_btn.pack(side="left", padx=(6, 0))
    ttk.Label(writebar, text="前3/前5按当前排序和视图；全部严选达标组合只写达标行；点击确认后落库。",
              foreground="#6b7785").pack(side="left", padx=8)

    histbar = ttk.Frame(top)
    histbar.pack(fill="x", padx=14, pady=(2, 3))
    ttk.Label(histbar, text="严选历史").pack(side="left")
    run_box = ttk.Combobox(histbar, state="readonly", width=46)
    run_box.pack(side="left", padx=6)
    summary_lbl = ttk.Label(histbar, text="", foreground="#6b7785")
    summary_lbl.pack(side="left", padx=10)

    body = ttk.Frame(top)
    body.pack(fill="both", expand=True, padx=14, pady=(2, 4))
    cols = ("rank", "q", "ids", "n", "tf", "step", "robust", "score", "recent", "tail",
            "sharpe", "annual", "mdd", "pass", "batch", "seed")
    heads = {"rank": ("#", 28), "q": ("达标", 38), "ids": ("因子", 260), "n": ("个数", 32),
             "tf": ("集中度", 44), "step": ("换仓", 34), "robust": ("稳健分", 54),
             "score": ("目标分", 54), "recent": ("最近", 50), "tail": ("后40%", 50),
             "sharpe": ("全区间", 58), "annual": ("年化", 54), "mdd": ("回撤", 54),
             "pass": ("达标项", 54), "batch": ("批次", 42), "seed": ("seed", 50)}
    tree = ttk.Treeview(body, columns=cols, show="headings", height=9)
    for c in cols:
        title, width = heads[c]
        tree.heading(c, text=title)
        tree.column(c, width=width, minwidth=30, anchor="w" if c == "ids" else "center")
    ys = ttk.Scrollbar(body, orient="vertical", command=tree.yview)
    xs = ttk.Scrollbar(body, orient="horizontal", command=tree.xview)
    tree.configure(yscrollcommand=ys.set, xscrollcommand=xs.set)
    tree.pack(side="left", fill="both", expand=True)
    ys.pack(side="right", fill="y")
    xs.pack(side="bottom", fill="x")
    tree.tag_configure("qualified", foreground="#1f7a4d")

    state = {"rows": [], "dir": None, "proc": None, "running": False,
             "after_id": None, "q": queue.Queue(), "cancelled": False, "last_stdout": ""}

    def current_sort_key():
        label = sort_var.get()
        return next((k for k, v in SORT_OPTIONS.items() if v == label), "robust")

    def visible_rows():
        rows = state["rows"]
        return [r for r in rows if r["qualified"]] if only_q.get() else list(rows)

    def reset_defaults():
        for key, val in DEFAULT.items():
            vars[key].set(val)
        for key, _, _, _ in METRICS:
            checked[key].set(False)
            thresholds[key].set("")
        mode.set("all")
        at_least.set("2")
        status.config(text="已恢复设计默认；严选条件仍需填写")

    def fill():
        selected = sort_rows(visible_rows(), current_sort_key())
        tree.delete(*tree.get_children())
        for r in selected:
            tree.insert("", "end", iid=str(r["rank"]), tags=("qualified",) if r["qualified"] else (), values=(
                r["rank"], "✓" if r["qualified"] else "", r["ids"], r["n_factors"],
                _fmt(r["top_frac"], 0, pct=True), r["step"],
                _fmt(r["robust"]), _fmt(r["score"]),
                _fmt(r["recent_sharpe"]), _fmt(r["tail_sharpe"]), _fmt(r["sharpe"]),
                _fmt(r["annual"], pct=True, signed=True), _fmt(r["maxdd"], pct=True),
                f"{r['pass_count']}/{r['enabled_count']}",
                r["last_batch"] or r["first_batch"] or "—", r["last_seed"] or "—"))
        if only_q.get() and not selected and state["rows"]:
            status.config(text="没有达标组合；取消“仅显示达标”可查看全部候选")

    def load_run(name):
        path = next((d for d in _runs(app) if d.name == name), None)
        if not path:
            return
        state["dir"] = path
        state["rows"] = []
        try:
            state["rows"] = _read_rows(path)
            meta = json.loads((path / "summary.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            fill()
            messagebox.showwarning("读取失败", str(exc), parent=top)
            return
        fill()
        q = meta.get("qualified_n", 0); target = meta.get("target_n", "—")
        reason = {"target_reached": "达到目标", "timeout": "时间到",
                  "stopped": "手动停止", "error": "异常", "no_data": "无候选"}.get(
                      meta.get("stop_reason", ""), meta.get("stop_reason", ""))
        note = " · 部分批次" if meta.get("partial_batch") else ""
        summary_lbl.config(text=f"达标 {q}/{target} · 唯一 {meta.get('n_unique', len(state['rows']))}"
                                f" · {reason}{note}")
        write_all_btn.config(text=f"写入全部严选达标组合（{q}）")
        report_btn.config(state="normal" if (path / "strict_report.html").exists() else "disabled")
        only_q.set(True) if q else only_q.set(False)
        fill()

    def refresh_runs(pick_latest=False):
        runs = _runs(app)
        run_box.configure(values=[d.name for d in runs])
        if runs and (pick_latest or not run_box.get()):
            run_box.set(runs[0].name)
            load_run(runs[0].name)

    def build_criteria():
        items = []
        for key, label, op, unit in METRICS:
            if not checked[key].get():
                continue
            if not str(thresholds[key].get()).strip():
                raise ValueError(f"{label} 已勾选但阈值为空")
            try:
                value = float(str(thresholds[key].get()).strip())
            except (TypeError, ValueError):
                raise ValueError(f"{label} 阈值必须是数字")
            if key == "maxdd":
                if not 0 <= value <= 100:
                    raise ValueError("最大回撤阈值须在 0–100% 之间")
            elif key == "annual":
                if not -100 <= value <= 100:
                    raise ValueError("全区间年化阈值须在 -100–100% 之间")
            items.append({"key": key, "value": value})
        if not items:
            raise ValueError("至少勾选一条严选条件")
        if mode.get() == "at_least":
            n = _num(at_least, "至少 N 条", 1, len(items))
            if n > len(items):
                raise ValueError("至少 N 条不能大于已勾选条数")
            return {"items": items, "mode": "at_least", "at_least": n}
        return {"items": items, "mode": mode.get()}

    def write_rows(rows, source):
        if state["running"]:
            messagebox.showwarning("严选运行中", "等当前运行停止并载入结果后再写入。", parent=top)
            return
        if not rows:
            messagebox.showwarning("没有可写结果", "先载入一次严选结果。", parent=top)
            return
        app._refresh_silence()
        silent = set(getattr(app, "silent", set()))
        bad = [r for r in rows if silent.intersection(str(r.get("ids") or "").split())]
        if bad:
            labels = "、".join(f"#{r.get('rank')}" for r in bad[:6])
            messagebox.showwarning(
                "含静默因子",
                f"以下结果含已暂停因子，不能写入：{labels}\n请先恢复因子或改选其他行。",
                parent=top)
            return
        stamp = state["dir"].name
        for prefix in ("strict_ui_", "strict_"):
            if stamp.startswith(prefix):
                stamp = stamp[len(prefix):]
                break
        qualified_n = sum(1 for r in rows if r.get("qualified"))
        if not messagebox.askyesno(
                "写入组合",
                f"将把 {len(rows)} 套（达标 {qualified_n} / 候选 {len(rows) - qualified_n}）"
                f"写入 data/factor_packs。\n"
                f"写入后可在工作台组合库选到；不会自动加入计划或实测。\n\n继续？",
                parent=top):
            return
        if len(rows) > 50:
            if not messagebox.askyesno(
                    "大批量写入",
                    f"本次将写入 {len(rows)} 套，超过 50 套。\n"
                    f"请确认这是有意的批量操作；写入后不会自动加入计划或实测。\n\n继续？",
                    parent=top):
                return
        saved = []
        errors = []
        for i, row in enumerate(rows):
            try:
                spec = row_to_spec(row, stamp, app.workbench_id, priority=40 + i)
                combo_specs.save_spec(spec)
                saved.append(spec["id"])
            except Exception as exc:
                errors.append(f"#{row.get('rank')}: {type(exc).__name__}: {exc}")
        if saved:
            app._reload_specs()
            status.config(text=f"已写入 {len(saved)} 套；工作台组合库可直接选。")
        if errors:
            messagebox.showwarning(
                "部分写入失败",
                "已写入：" + ("、".join(saved) or "无") + "\n失败：" + "\n".join(errors[:8]),
                parent=top)
        elif saved:
            messagebox.showinfo(
                "已写入组合",
                f"写入 {len(saved)} 套（来源 {source}）。\n"
                f"可在工作台组合库选到；需要实测请走「单/多组合实测」。",
                parent=top)

    def write_selected():
        sel = tree.selection()
        if not sel:
            messagebox.showwarning("未选中", "先在结果表里选中至少一行。", parent=top)
            return
        rank_map = {str(r["rank"]): r for r in state["rows"]}
        rows = [rank_map[i] for i in sel if i in rank_map]
        write_rows(rows, "选中行")

    def write_top(n):
        rows = sort_rows(visible_rows(), current_sort_key())[:n]
        if not rows:
            messagebox.showwarning("没有可写结果", "当前视图没有组合；请先载入结果。", parent=top)
            return
        write_rows(rows, f"前{n}名（{sort_var.get()}·当前视图）")

    def write_top3():
        write_top(3)

    def write_top5():
        write_top(5)

    def write_all_strict():
        rows = sort_rows(qualified_rows(state["rows"]), current_sort_key())
        if not rows:
            messagebox.showwarning("没有达标组合", "当前结果没有达标行；候选不通过「写入全部严选达标组合」写入。", parent=top)
            return
        write_rows(rows, "当前全部严选达标组合")

    def start():
        if state["running"]:
            return
        try:
            target = _num(vars["target"], "目标组合数", 1, 50)
            minutes = _num(vars["minutes"], "时间上限", 1, 180)
            seeds = _num(vars["seeds"], "每批种子组数", 3, 10)
            rounds = _num(vars["rounds"], "每批轮数", 1, 12)
            evals = _num(vars["evals"], "每批评估上限", 60, 2000)
            seed = _num(vars["seed"], "起始 seed", 1, 999999)
            seed_step = _num(vars["seed_step"], "种子步长", 1, 1000)
            min_n = _num(vars["min_factors"], "最小因子数", 2, 30)
            max_n = _num(vars["max_factors"], "最大因子数", 2, 30)
            if min_n > max_n:
                raise ValueError("最小因子数不能大于最大因子数")
            recent = _num(vars["recent"], "最近窗口日", 60, 756)
            fee = _num(vars["fee"], "单边费用", 0, 100, integer=False)
            tfs = _top_fracs(vars["top_frac"].get())
            steps = _list(vars["step"].get(), "换仓日", 1, 60)
            criteria = build_criteria()
        except (TypeError, ValueError) as exc:
            messagebox.showwarning("参数无效", str(exc), parent=top)
            return
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out = workbench.reports_root(app.workbench_id) / f"strict_ui_{stamp}"
        out.mkdir(parents=True, exist_ok=True)
        criteria_file = out / "criteria_input.json"
        criteria_file.write_text(json.dumps(criteria, ensure_ascii=False, indent=2), encoding="utf-8")
        stop_file = out / "stop.flag"
        try:
            stop_file.unlink()
        except OSError:
            pass
        cmd = [sys.executable, "-B", "-X", "utf8", "-m", "us_stock_predictor.combo_strict",
               "--objective", "recent", "--seeds", str(seeds), "--rounds", str(rounds),
               "--max-evals", str(evals), "--seed", str(seed), "--seed-step", str(seed_step),
               "--min-factors", str(min_n), "--max-factors", str(max_n),
               "--top-frac", ",".join(f"{v:g}" for v in tfs),
               "--step", ",".join(str(v) for v in steps), "--fee-bp", f"{fee:g}",
               "--recent-days", str(recent), "--target-n", str(target),
               "--time-limit-min", str(minutes), "--criteria-file", str(criteria_file),
               "--workbench", app.workbench_id, "--out-dir", str(out), "--stop-file", str(stop_file),
               "--tag", "ui_strict"]
        if getattr(app, "window_end", None):
            cmd += ["--as-of", app.window_end]
        state.update(dir=out, rows=[], last_stdout="")

        def ui_log(line):
            try:
                with (out / "ui_run.log").open("a", encoding="utf-8") as fh:
                    fh.write(str(line).rstrip("\n") + "\n")
            except OSError:
                pass

        ui_log("CMD " + " ".join(cmd))
        summary_lbl.config(text=f"运行中：每批 {seeds}×{rounds}×{evals}；目标 {target}；上限 {minutes} 分钟")
        status.config(text="启动中…")
        start_btn.config(state="disabled")
        stop_btn.config(state="normal")
        report_btn.config(state="disabled")
        flags = 0x08000000 if os.name == "nt" else 0
        try:
            proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE, text=True, encoding="utf-8",
                                    errors="replace", creationflags=flags)
        except Exception as exc:
            start_btn.config(state="normal"); stop_btn.config(state="disabled")
            ui_log(f"START_ERROR {type(exc).__name__}: {exc}")
            messagebox.showwarning("启动失败", str(exc), parent=top)
            return
        state.update(proc=proc, running=True, cancelled=False)
        stop_file_path = stop_file

        def pump(stream, tag):
            for line in iter(stream.readline, ""):
                if line:
                    ui_log(f"[{tag}] {line}")
                    state["q"].put((tag, line.rstrip("\n")))
            try:
                stream.close()
            except OSError:
                pass

        threading.Thread(target=pump, args=(proc.stdout, "out"), daemon=True).start()
        threading.Thread(target=pump, args=(proc.stderr, "err"), daemon=True).start()

        def waiter():
            code = proc.wait()
            state["q"].put(("done", code))

        threading.Thread(target=waiter, daemon=True).start()

        def poll():
            if not top.winfo_exists():
                return
            try:
                while True:
                    tag, payload = state["q"].get_nowait()
                    if tag == "done":
                        ui_log(f"[done] exit={payload}")
                        state["running"] = False
                        state["proc"] = None
                        start_btn.config(state="normal")
                        stop_btn.config(state="disabled")
                        if (out / "summary.json").exists():
                            refresh_runs(pick_latest=True)
                            status.config(text="严选完成；结果已载入")
                        else:
                            status.config(text=f"运行结束（exit={payload}），未找到 summary.json")
                        return
                    if tag == "out":
                        state["last_stdout"] = payload
                        if payload.startswith("严选启动：构建面板"):
                            status.config(text="正在构建数据面板（完成后开始计搜索时限）…")
                        elif payload.startswith("严选启动：筛查因子池"):
                            status.config(text="正在筛查因子池…")
                        elif payload.startswith("严选启动：因子池"):
                            status.config(text=payload.replace("严选启动：", ""))
                        elif payload.startswith(("批次 ", "严选结束", "输出：", "严选异常")):
                            status.config(text=payload)
                    elif tag == "err":
                        status.config(text=(payload[:160] or "运行中…"))
            except queue.Empty:
                pass
            state["after_id"] = top.after(200, poll)

        top.after(200, poll)

    def stop():
        if not state["running"]:
            return
        state["cancelled"] = True
        try:
            (state["dir"] / "stop.flag").write_text("stop", encoding="utf-8")
        except OSError:
            pass
        status.config(text="已请求停止；当前评估结束后落盘…")
        stop_btn.config(state="disabled")

    def open_report():
        path = state["dir"]
        rep = path / "strict_report.html" if path else None
        if rep and rep.exists():
            try:
                os.startfile(str(rep))
            except OSError as exc:
                messagebox.showwarning("打开失败", str(exc), parent=top)
        else:
            messagebox.showinfo("报告未生成", "完成一次严选后再打开报告。", parent=top)

    def on_close():
        if state["running"]:
            if not messagebox.askyesno("严选运行中", "停止并关闭窗口？", parent=top):
                return
            stop()
            proc = state["proc"]

            def _term():
                try:
                    if proc and proc.poll() is None:
                        proc.terminate()
                except Exception:
                    pass

            if proc:
                top.after(1200, _term)
        if state["after_id"] is not None:
            try:
                top.after_cancel(state["after_id"])
            except Exception:
                pass
        top.destroy()

    start_btn.config(command=start)
    stop_btn.config(command=stop)
    write_sel_btn.config(command=write_selected)
    write_top3_btn.config(command=write_top3)
    write_top5_btn.config(command=write_top5)
    write_all_btn.config(command=write_all_strict)
    def on_sort(_event=None):
        fill()
        status.config(text=f"排序：{sort_var.get()}；前3/前5按当前排序和视图")

    sort_box.bind("<<ComboboxSelected>>", on_sort)
    report_btn.config(command=open_report)
    run_box.bind("<<ComboboxSelected>>", lambda _e: load_run(run_box.get()))
    only_q.trace_add("write", lambda *_a: fill())
    top.protocol("WM_DELETE_WINDOW", on_close)
    refresh_runs()
    top.update_idletasks()
    # 批次参数 + 7 项严选条件占掉大部分高度，结果表至少留 4–5 行。
    h0 = min(sh - 60, max(1020, top.winfo_reqheight() + 12))
    top.geometry(f"{min(1420, sw - 40)}x{h0}+34+24")
