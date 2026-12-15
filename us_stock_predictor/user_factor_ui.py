"""「自定义因子」对话框：写表达式 → 试算 → 保存 → 进入因子池。

只做界面与调用；表达式解析、求值、存取都在 user_factors 模块里。
"""
from __future__ import annotations

import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np
import pandas as pd

from . import user_factors as uf

MUTED = "#6b665e"
TEXT = "#33312c"

TIPS = """可用列：open high low close volume amount（缺列自动为空）
派生列：tp=(o+h+l+c)/4  hl2=(h+l)/2  ohlc4  vwap  ret  logret

时序（沿每只票的历史）：ts_mean ts_std ts_sum ts_max ts_min ts_median
  ts_shift ts_delta ts_pct ts_rank ts_zscore ts_argmax ts_argmin ts_corr ts_cov
截面（同一交易日跨标的）：cs_rank cs_demean cs_zscore cs_scale
逐元素：abs sqrt log exp sign maximum minimum where clip

例：ts_mean(close,20)/close-1
    (close-ts_min(low,20))/(ts_max(high,20)-ts_min(low,20)+1e-12)
    -cs_rank(ts_mean(volume,5)/ts_mean(volume,60))"""

EXAMPLES = [
    "ts_mean(close, 20) / close - 1",
    "(close - ts_min(low, 20)) / (ts_max(high, 20) - ts_min(low, 20) + 1e-12)",
    "-cs_rank(ts_mean(volume, 5) / ts_mean(volume, 60))",
    "log(volume) - ts_mean(log(volume), 50)",
    "ts_corr(ret, volume, 20)",
]


def sample_panel(limit: int = 6):
    return uf.sample_panel(limit)


def open_dialog(parent):
    """打开对话框；parent 是 FactorLibrary 实例（保存后刷新卡片）。"""
    host = parent.win if hasattr(parent, "win") else parent
    win = tk.Toplevel(host)
    win.title("自定义因子 · 用自己的公式")
    win.geometry("1040x720")
    win.minsize(940, 620)
    win.transient(host)

    head = tk.Frame(win)
    head.pack(fill="x", padx=16, pady=(12, 6))
    tk.Label(head, text="把自己研究好的因子写成一行表达式，保存后就能在因子池里选中、跑组合与回测。",
             font=("Microsoft YaHei", 10, "bold"), fg=TEXT).pack(anchor="w")
    tk.Label(head, text="不执行任意代码：只认下面列出的列名与函数，其他写法会被直接拒绝。",
             fg=MUTED, font=("Microsoft YaHei", 8)).pack(anchor="w", pady=(2, 0))

    body = tk.Frame(win)
    body.pack(fill="both", expand=True, padx=16)
    body.grid_rowconfigure(0, weight=1)
    body.grid_columnconfigure(0, weight=3, minsize=470)
    body.grid_columnconfigure(1, weight=2, minsize=400)

    # ---------------- 左：已有因子 ----------------
    left = tk.Frame(body)
    left.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
    left.grid_rowconfigure(1, weight=1)
    left.grid_columnconfigure(0, weight=1)
    tk.Label(left, text="已加入的因子", fg=MUTED, font=("Microsoft YaHei", 8)).grid(
        row=0, column=0, sticky="w", pady=(0, 3))

    cols = ("id", "name", "expr")
    tree = ttk.Treeview(left, columns=cols, show="headings", height=14)
    for key, label, width in (("id", "ID", 132), ("name", "名称", 130), ("expr", "表达式", 320)):
        tree.heading(key, text=label)
        tree.column(key, width=width, anchor="w", stretch=(key == "expr"))
    tree.grid(row=1, column=0, sticky="nsew")
    bar = ttk.Scrollbar(left, orient="vertical", command=tree.yview)
    bar.grid(row=1, column=1, sticky="ns")
    tree.configure(yscrollcommand=bar.set)

    list_btns = tk.Frame(left)
    list_btns.grid(row=2, column=0, columnspan=2, sticky="w", pady=(6, 0))
    ttk.Button(list_btns, text="删除选中", command=lambda: remove()).pack(side="left")

    # ---------------- 右：表单 ----------------
    right = tk.Frame(body)
    right.grid(row=0, column=1, sticky="nsew")

    tk.Label(right, text="名称（1–30 字）", fg=MUTED, font=("Microsoft YaHei", 8)).pack(anchor="w")
    name_var = tk.StringVar()
    name_entry = ttk.Entry(right, textvariable=name_var)
    name_entry.pack(fill="x", pady=(1, 6))

    tk.Label(right, text="表达式", fg=MUTED, font=("Microsoft YaHei", 8)).pack(anchor="w")
    expr_box = tk.Text(right, height=4, wrap="word", font=("Consolas", 10), undo=True)
    expr_box.pack(fill="x", pady=(1, 6))

    tk.Label(right, text="说明（可选）", fg=MUTED, font=("Microsoft YaHei", 8)).pack(anchor="w")
    note_box = ttk.Entry(right)
    note_box.pack(fill="x", pady=(1, 6))

    ops = tk.Frame(right)
    ops.pack(fill="x", pady=(2, 4))
    ttk.Button(ops, text="填示例", width=8, command=lambda: _set_expr(
        EXAMPLES[len(tree.get_children()) % len(EXAMPLES)])).pack(side="left")
    ttk.Button(ops, text="检查语法", width=9, command=lambda: check()).pack(side="left", padx=4)
    ttk.Button(ops, text="本地试算", width=9, command=lambda: trial()).pack(side="left")

    result = tk.Text(right, height=10, wrap="word", foreground="#4a463f",
                     font=("Consolas", 9), relief="flat", background="#faf8f4",
                     padx=6, pady=4)
    result.pack(fill="both", expand=True, pady=(4, 0))

    def _set_expr(text):
        expr_box.delete("1.0", "end")
        expr_box.insert("1.0", text)

    def _current():
        # 直接读控件内容：无论用户手输还是程序回填都能拿到
        return name_entry.get().strip(), expr_box.get("1.0", "end").strip(), note_box.get().strip()

    def _say(text):
        result.delete("1.0", "end")
        result.insert("1.0", text)

    def check():
        _, expr, _ = _current()
        try:
            uf.compile_expr(expr)
        except uf.ExprError as exc:
            _say("写法有问题：" + str(exc))
            return
        _say("语法通过。再点「本地试算」确认能算出值。")

    def trial():
        _, expr, _ = _current()
        try:
            uf.compile_expr(expr)
        except uf.ExprError as exc:
            _say("写法有问题：" + str(exc))
            return
        panel, symbols = sample_panel()
        if panel is None:
            _say("本地还没有行情数据。先到首页「导入行情 CSV」，再回来试算。")
            return
        try:
            stats = uf.test_expr(expr, panel, symbols)
        except uf.ExprError as exc:
            _say("试算失败：" + str(exc))
            return
        lines = [f"数据：{len(symbols)} 只 × {panel['close'].shape[0]} 个交易日（{', '.join(symbols)}）",
                 f"有效值 {stats['有效']} / {stats['总数']}（{stats['有效率'] * 100:.1f}%）",
                 f"取值范围 {stats['截面最小']} ～ {stats['截面最大']}",
                 "最新一日截面："]
        lines += [f"  {k:<8s} {v}" for k, v in stats["最新截面"].items()]
        if stats["有效率"] < 0.3:
            lines.append("提示：有效率偏低，多半是窗口太长或数据太短，把窗口调小再试。")
        _say("\n".join(lines))

    def save():
        name, expr, note = _current()
        if not name:
            _say("先给因子起个名字（1–30 字），再保存。")
            return
        try:
            ok, msg, fid = uf.add(name, expr, note)
        except uf.ExprError as exc:
            _say("写法有问题：" + str(exc))
            return
        if not ok:
            _say("保存失败：" + msg)
            return
        refresh_list()
        name_var.set("")
        expr_box.delete("1.0", "end")
        note_box.delete(0, "end")
        _say(f"已保存 {fid}。关掉本窗口后它就在候选库里，可选中并加入组合。")
        try:
            parent._reload_taxonomy()
        except Exception:
            pass

    def remove():
        picked = tree.selection()
        if not picked:
            _say("先在左边选中一个因子。")
            return
        fid = picked[0]
        if not messagebox.askyesno("删除", f"确定删除 {fid}？", parent=win):
            return
        ok, msg = uf.remove(fid)
        if not ok:
            _say("删除失败：" + msg)
            return
        refresh_list()
        _say(f"已删除 {fid}")
        try:
            parent._reload_taxonomy()
        except Exception:
            pass

    def refresh_list():
        tree.delete(*tree.get_children())
        for fid, row in uf.items().items():
            tree.insert("", "end", iid=fid, values=(fid, row.get("name", ""), row.get("expr", "")))

    save_row = tk.Frame(right)
    save_row.pack(fill="x", pady=(8, 0))
    tk.Button(save_row, text="保存因子", command=save, bg="#2f5b8a", fg="white",
              activebackground="#24486d", activeforeground="white",
              relief="flat", padx=16, pady=3, cursor="hand2").pack(side="left")

    foot = tk.Frame(win)
    foot.pack(fill="x", padx=16, pady=(8, 10))
    tip = tk.Text(foot, height=7, wrap="word", foreground=MUTED, font=("Consolas", 8),
                  relief="flat", background="#f6f3ec", padx=6, pady=4)
    tip.pack(side="left", fill="both", expand=True)
    tip.insert("1.0", TIPS)
    tip.configure(state="disabled")
    ttk.Button(foot, text="关闭", command=win.destroy).pack(side="right", padx=(10, 0))

    refresh_list()
    _say("右边写表达式 → 点「本地试算」确认有值 → 填名称 → 保存。")
    return win