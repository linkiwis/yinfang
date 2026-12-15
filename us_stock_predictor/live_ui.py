"""组合工作台的「实盘版」对话框：当前组合、前向模拟、换仓日立即出新仓。"""
from __future__ import annotations

from .env import app_root

import os
import subprocess
import sys
import threading
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import messagebox, ttk

from . import combo_live, combo_perf, factor_silence, workbench

ROOT = app_root()
MUTED = "#7a7f86"
GREEN = "#28694f"


def _pct(v):
    try:
        return f"{float(v):+.2%}"
    except (TypeError, ValueError):
        return "—"


def _open(path: str) -> None:
    try:
        os.startfile(path)
    except OSError as exc:
        messagebox.showwarning("打开失败", f"{path}\n{exc}")


def open_live_dialog(owner) -> None:
    """owner 为 FactorLibrary；只使用当前组合，按工作台隔离账本。"""
    if not getattr(owner, "pack_id", ""):
        messagebox.showinfo("没有组合", "先选一个组合。", parent=owner.win)
        return
    wid = owner.workbench_id
    pid = owner.pack_id
    label = f"{owner.pack_name}（{pid}）"
    cfg = workbench.cfg_for(wid, owner.cfg)
    try:
        latest = str(combo_perf.latest_trading_date(cfg).date())
    except Exception as exc:
        messagebox.showwarning("没有行情", f"无法确定最新交易日：{exc}", parent=owner.win)
        return
    record = combo_live.latest_state(pid, wid)

    top = tk.Toplevel(owner.win)
    top.title("实盘版 · 前向模拟")
    top.transient(owner.win)
    top.geometry("760x470+70+50")
    top.minsize(680, 450)

    head = ttk.Frame(top)
    head.pack(fill="x", padx=14, pady=(12, 0))
    ttk.Label(head, text=label, font=("Microsoft YaHei", 13, "bold")).pack(side="left")
    ttk.Label(top, text="前向模拟 · 不接券商 · 不下真单", foreground=GREEN).pack(
        anchor="w", padx=14, pady=(0, 2))

    ttk.Label(
        top, foreground=MUTED, wraplength=720, justify="left",
        text=("每个换仓日收盘用当日及以前数据生成新仓，下一交易日开始计收益；到换仓日当天就出仓，"
              "不等待整段收益走完。首仓可以是接当前持仓，也可以从最新交易日新开。"),
    ).pack(fill="x", padx=14, pady=(2, 8))

    now = ttk.Frame(top)
    now.pack(fill="x", padx=14)
    ttk.Label(now, text=f"本地行情最新交易日：{latest}", foreground=GREEN).pack(side="left")
    ttk.Label(now, text="实盘账本按工作台隔离；刷新只追加，不重写起始日。", foreground=MUTED).pack(
        side="left", padx=12)

    rec_box = ttk.LabelFrame(top, text="当前账本")
    rec_box.pack(fill="x", padx=14, pady=(8, 6))
    info_var = tk.StringVar()
    hold_var = tk.StringVar()
    ttk.Label(rec_box, textvariable=info_var, wraplength=700, justify="left").pack(
        fill="x", padx=10, pady=(7, 2))
    ttk.Label(rec_box, textvariable=hold_var, foreground=MUTED, wraplength=700,
              justify="left").pack(fill="x", padx=10, pady=(0, 7))

    start_box = ttk.LabelFrame(top, text="新起账本（已有账本时，主按钮自动续跑；选最新/指定日期则新建）")
    start_box.pack(fill="x", padx=14, pady=4)
    start_var = tk.StringVar(value="current")
    for value, text in (("current", "接当前持仓（按历史换仓网格，推荐）"),
                        ("latest", "最新交易日开首仓（零持有起步）")):
        ttk.Radiobutton(start_box, text=text, value=value, variable=start_var).pack(
            anchor="w", padx=9, pady=2)
    date_row = ttk.Frame(start_box)
    date_row.pack(fill="x", padx=9, pady=(0, 6))
    ttk.Radiobutton(date_row, text="指定日期", value="date", variable=start_var).pack(side="left")
    date_var = tk.StringVar(value=latest)
    ttk.Entry(date_row, textvariable=date_var, width=14).pack(side="left", padx=6)
    ttk.Label(date_row, text="YYYY-MM-DD；非交易日会回退到之前最近交易日", foreground=MUTED).pack(
        side="left", padx=4)

    status_var = tk.StringVar(
        value="已有账本时主按钮直接续跑；要新起点，选最新/指定日期后再生成。")
    ttk.Label(top, textvariable=status_var, foreground=MUTED, wraplength=720).pack(
        fill="x", padx=14, pady=(4, 0))

    btns = ttk.Frame(top)
    btns.pack(fill="x", padx=14, pady=(10, 12))
    run_btn = ttk.Button(btns, text="生成实盘")
    run_btn.pack(side="right")
    open_btn = ttk.Button(btns, text="打开报告")
    open_btn.pack(side="right", padx=6)
    ttk.Button(btns, text="关闭", command=top.destroy).pack(side="right", padx=6)

    state = {"done": False, "code": 0, "report": "", "log": None, "run_id": ""}

    def spec_matches() -> bool:
        if not record:
            return False
        try:
            saved = owner.specs.get(pid) or {}
            return record.get("spec_fingerprint") == combo_live.spec_fingerprint(saved, wid)
        except Exception:
            return False

    def refresh_record(run_id=None):
        nonlocal record
        record = (combo_live.load_state(run_id) if run_id
                  else combo_live.latest_state(pid, wid))
        if not record:
            if run_id:
                info_var.set(f"找不到刚落盘的账本 {run_id}；不会自动挂到别的账本。")
            else:
                info_var.set(f"还没有实盘账本。首仓会从「{latest}」以前最近的换仓日算起。")
            hold_var.set("")
            open_btn.state(["disabled"])
            run_btn.config(text="生成实盘")
            return
        cur = record["current"]
        info_var.set(
            f"首仓换仓日 {record['start']} · 当前建仓 {cur['signal_date']} · "
            f"已持有 {cur['held_days']}/{record['step']} 日 · 数据截止 {record['data_as_of']} · "
            f"当前区块 {_pct(cur['block_ret'])}\n"
            f"首仓以来 {_pct(record['metrics'].get('total'))} · 等权基准 "
            f"{_pct(record.get('bench_total'))} · 刷新 {record.get('refresh_count', 1)} 次"
        )
        hold_var.set("当前持仓：" + "、".join(cur["holdings"]))
        report = str(record.get("report_visual") or "")
        open_btn.state(["!disabled"] if report and Path(report).exists() else ["disabled"])
        if spec_matches():
            run_btn.config(text=("刷新到最新（续跑）" if start_var.get() == "current"
                                 else "新建/重建实盘"))
        else:
            run_btn.config(text="组合已改：新建账本")

    def sync_run_label(*_):
        if record and spec_matches() and start_var.get() == "current":
            run_btn.config(text="刷新到最新（续跑）")
        elif record and not spec_matches():
            run_btn.config(text="组合已改：新建账本")
        elif record:
            run_btn.config(text="新建/重建实盘")
        else:
            run_btn.config(text="生成实盘")

    start_var.trace_add("write", sync_run_label)

    def poll():
        if not top.winfo_exists():
            return
        if state["done"]:
            run_btn.state(["!disabled"])
            if state["code"] != 0:
                status_var.set(f"结束（exit={state['code']}），见日志：{state['log']}")
                messagebox.showwarning(
                    "实盘版未完成",
                    f"请查看日志：{state['log']}\n最新数据 {latest}；"
                    "若提示历史不足，请先刷新行情。",
                    parent=top)
                return
            status_var.set(f"完成（exit=0），报告：{state['report'] or '—'}")
            target = str(state.get("run_id") or "")
            if not target and state["report"]:
                target = Path(state["report"]).parent.name
            refresh_record(target or None)
            if target and not record:
                status_var.set(f"完成（exit=0），但账本 {target} 未读回；报告：{state['report'] or '—'}")
            if state["report"] and Path(state["report"]).exists():
                _open(state["report"])
                try:
                    owner.detail_var.set(f"实盘版已更新：{state['report']}")
                except Exception:
                    pass
        else:
            top.after(250, poll)

    def run(refresh: bool):
        picked = pid
        blocked = factor_silence.blocked(wid, list((owner.specs.get(picked) or {}).get("factors") or []))
        if blocked:
            messagebox.showwarning(
                "组合含静默因子",
                "下列因子已暂停，不能做实盘：\n" + "、".join(blocked[:8]), parent=top)
            return
        if refresh:
            if not record:
                messagebox.showinfo("没有账本", "先点「生成实盘」建第一本账。", parent=top)
                return
            cmd = [sys.executable, "-B", str(ROOT / "main.py"), "combo-live",
                   "--pack", picked, "--workbench", wid, "--refresh",
                   "--run-id", record["run_id"]]
            action = "刷新到最新"
        else:
            mode = start_var.get()
            if mode == "current":
                start = ""
            elif mode == "latest":
                start = "latest"
            else:
                start = date_var.get().strip()
                if not start:
                    messagebox.showwarning("缺少日期", "指定日期不能为空。", parent=top)
                    return
            if record and spec_matches() and not messagebox.askyesno(
                    "新建账本",
                    "已有实盘账本。这次会新建/重建一个账本；想继续旧账本，"
                    "请把起点切回「接当前持仓」再点主按钮。\n\n仍要新建/重建吗？",
                    parent=top):
                return
            cmd = [sys.executable, "-B", str(ROOT / "main.py"), "combo-live",
                   "--pack", picked, "--workbench", wid]
            if start:
                cmd += ["--start", start]
            action = "生成实盘"

        status_var.set(f"正在{action}（{picked}）…")
        log = ROOT / "reports" / f"combo_live_{datetime.now():%Y%m%d_%H%M%S}.log"
        state.update(done=False, code=0, report="", log=log,
                     run_id=(record["run_id"] if refresh and record else ""))
        run_btn.state(["disabled"])

        def work():
            flags = 0x08000000 if os.name == "nt" else 0
            try:
                proc = subprocess.run(
                    cmd, capture_output=True, text=True, encoding="utf-8",
                    errors="replace", creationflags=flags, cwd=str(ROOT),
                )
                text = (proc.stdout or "") + (proc.stderr or "")
                code = proc.returncode
            except Exception as exc:
                text = f"启动失败：{exc}"
                code = -1
            try:
                log.write_text(text, encoding="utf-8")
            except OSError:
                pass
            report = ""
            run_id = ""
            for line in text.splitlines():
                if line.startswith("REPORT_PATH="):
                    report = line.split("=", 1)[1].strip()
                elif line.startswith("RUN_ID="):
                    run_id = line.split("=", 1)[1].strip()
            state.update(done=True, code=code, report=report, run_id=run_id)

        threading.Thread(target=work, daemon=True).start()
        top.after(250, poll)

    run_btn.config(command=lambda: run(
        refresh=bool(spec_matches() and start_var.get() == "current")))
    open_btn.config(command=lambda: (
        _open(record["report_visual"])
        if record and record.get("report_visual") and Path(record["report_visual"]).exists()
        else None))
    refresh_record()
    top.update_idletasks()
