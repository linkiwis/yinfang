# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Yinfang Authors
#
# 本文件属于「因坊」，以 GNU AGPL v3.0 或更新版本发布，全文见项目根目录 LICENSE。
"""美股预测软件 · 桌面启动器（tkinter，pythonw 无黑窗启动）。

主面板：
  常用操作：导入行情 CSV / 用本地数据重算
  管理工具：标的池、自动定时、板块轮动、因子池（含组合工作台）
  说明：组合的挑选与实测统一收敛到「因子池 → 组合工作台」，主面板不再保留重复入口。
"""
from __future__ import annotations

from datetime import datetime
import os
import queue
import re
import subprocess
import sys
import threading
import webbrowser
from pathlib import Path

import tkinter as tk
from tkinter import font as tkfont
from tkinter import messagebox, simpledialog, ttk

from us_stock_predictor.env import (FROZEN, app_root, cli_prefix, force_utf8,
                                    hide_console, is_dispatch, run_dispatch)
from us_stock_predictor.bootstrap import ensure_runtime_files

ROOT = app_root()
sys.path.insert(0, str(ROOT))
from us_stock_predictor.home_appearance import APPEARANCES, load_appearance, save_appearance

_BROWSER_CANDIDATES = (
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files (x86)\Lenovo\SLBrowser\SLBrowser.exe",
)


def _find_browser():
    """按 Chrome → Edge → 联想 的顺序找可用浏览器；都没有则返回 None。"""
    for path in _BROWSER_CANDIDATES:
        if os.path.exists(path):
            return path
    return None


def open_page(uri):
    """用本机可用浏览器打开报告；都没有时回退系统默认关联程序。"""
    exe = _find_browser()
    if exe:
        try:
            subprocess.Popen([exe, str(uri)])
            return
        except Exception:
            pass
    webbrowser.open(uri)

PY = sys.executable
TASK_CLOSE = "USStockPredictor_Close"
TASK_INTRA = "USStockPredictor_Intraday"
CREATE_NO_WINDOW = 0x08000000

try:
    from us_stock_predictor.changelog import current_version
    VERSION = current_version()
except Exception:
    VERSION = ""


KIND_LABEL = {"vector": "技术因子", "ml": "机器学习", "derived": "集成合成"}


def kind_label(spec: dict) -> str:
    """模型类型标签；插件模型加“插件·”前缀。"""
    base = KIND_LABEL.get(spec.get("kind"), str(spec.get("kind", "")))
    if str(spec.get("source", "")).startswith("plugin"):
        base = "插件·" + base
    return base


def credit_scores() -> dict:
    """零重依赖读取每个模型的“当前信用分”（纯 csv/json，界面秒开）。

    优先取 credit_history 中该模型最新一条合成总分（能力分+实盘分）；
    尚无实盘历史时回退 capability.json 的能力分。读不到返回空 dict。
    """
    import csv
    import json
    scores: dict = {}
    # 优先级：current_credit（每跑必更新的最新合成：能力分+单科加分+实盘分）
    #        > capability.json（纯能力分）> credit_history.csv（节流历史，仅兜底）
    def _fill(path, overwrite):
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
            for m, v in (d.get("models") or {}).items():
                if isinstance(v, dict) and v.get("score") is not None:
                    if overwrite or m not in scores:
                        scores[m] = round(float(v["score"]), 1)
        except Exception:
            pass
    base = ROOT / "data" / "credit"
    _fill(base / "current_credit.json", True)
    _fill(base / "capability.json", False)
    hist = base / "credit_history.csv"
    try:
        with open(hist, encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                sv = (row.get("score") or "").strip()
                if sv and row.get("model_id") not in scores:
                    try:
                        scores[row["model_id"]] = round(float(sv), 1)
                    except Exception:
                        pass
    except Exception:
        pass
    return scores


def sort_by_credit(ids, scores):
    """仅用于"显示排序"：信用分降序、无分排末尾，同分保持原顺序（稳定）。
    不改变底层启用集/预测顺序——保存与计算仍用 registry 的 catalog/enabled 顺序。"""
    sc = scores or {}

    def key(pair):
        i, m = pair
        v = sc.get(m)
        return (0, -v, i) if isinstance(v, (int, float)) else (1, 0, i)

    return [m for _, m in sorted(enumerate(ids), key=key)]


def specialist_marks() -> dict:
    """读 capability.json 的单科尖子结果：{mid:{n,domains,tops,bonus}}，供界面打 ★。"""
    import json
    marks = {}
    p = ROOT / "data" / "credit" / "capability.json"
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        for m, v in (d.get("models") or {}).items():
            if isinstance(v, dict) and v.get("specialties"):
                marks[m] = {
                    "n": int(v.get("n_specialties") or len(v["specialties"])),
                    "domains": v.get("specialist_domains") or [],
                    "tops": [f"{x.get('name') or x.get('symbol')}·{x.get('tier', '')}"
                             for x in v["specialties"][:3]],
                    "bonus": v.get("specialist_bonus", 0)}
    except Exception:
        pass
    return marks


# ---------------------------------------------------------------- 统一可滚动区域 / 鼠标滚轮
_WHEEL_TARGETS = []   # (toplevel/root, canvas)，指针在哪个窗口就滚哪个画布
_WHEEL_BOUND = False


def bind_mousewheel(win, canvas):
    """让 win 内任意子控件上的鼠标滚轮都滚动 canvas。

    用单一全局分发器 + 指针归属判断（替代旧的 Canvas Enter/Leave bind_all：
    旧法鼠标移到文字/按钮上会触发 Canvas Leave 而解绑，导致在内容上滚不动）。
    多窗口共存互不干扰，窗口销毁自动从分发表移除；Text 日志框保留自身内部滚动。
    """
    global _WHEEL_BOUND
    _WHEEL_TARGETS.append((win, canvas))
    if not _WHEEL_BOUND:
        def _wheel(e):
            w = getattr(e, "widget", None)
            if w is None:
                return
            try:
                if w.winfo_class() == "Text":   # 多行日志框自己滚，不带动外层画布
                    return
            except Exception:
                return
            cur = w
            while cur is not None:
                for tw, tc in _WHEEL_TARGETS:
                    if cur is tw:
                        try:
                            tc.yview_scroll(int(-1 * (e.delta / 120)), "units")
                        except Exception:
                            pass
                        return
                cur = getattr(cur, "master", None)
        canvas.bind_all("<MouseWheel>", _wheel)
        _WHEEL_BOUND = True

    def _destroy(e=None):
        if e is not None and getattr(e, "widget", None) is not win:
            return
        try:
            _WHEEL_TARGETS.remove((win, canvas))
        except (ValueError, AttributeError):
            pass
    win.bind("<Destroy>", _destroy)


def make_scrollable(win, bg="#f5f6f8", inner_bg=None):
    """在 win 内建占满的可滚动区域（Canvas + 垂直滚动条 + 内层 Frame）。

    返回 (body, canvas)：内容 pack/grid 到 body，超出视口即可上下滚动；
    body 宽度跟随画布，滚动区域随内容自动更新。
    """
    outer = tk.Frame(win, bg=bg)
    outer.pack(fill="both", expand=True)
    canvas = tk.Canvas(outer, bg=bg, highlightthickness=0,
                       borderwidth=0, yscrollincrement=32)
    vsb = tk.Scrollbar(outer, orient="vertical", command=canvas.yview)
    canvas.configure(yscrollcommand=vsb.set)
    vsb.pack(side="right", fill="y")
    canvas.pack(side="left", fill="both", expand=True)
    body = tk.Frame(canvas, bg=inner_bg or bg)
    wid = canvas.create_window((0, 0), window=body, anchor="nw")
    body.bind("<Configure>",
              lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
    canvas.bind("<Configure>",
                lambda e: canvas.itemconfigure(wid, width=e.width))
    bind_mousewheel(win, canvas)
    return body, canvas


class Launcher:

    def __init__(self, root: tk.Tk):
        self.win = root
        self.root = ROOT  # 供子窗口读取数据目录
        self.q: queue.Queue = queue.Queue()
        self.busy = False
        self.mgr = None
        root.title("因坊 · 离线因子研究与组合回测")
        _sh = root.winfo_screenheight()
        root.geometry(f"490x{min(880, max(560, _sh - 90))}")
        root.resizable(False, True)  # 水平固定、纵向可拉伸（主页内容可超出，靠滚动条/滚轮）
        self._appearance = load_appearance(ROOT)
        self._home_widgets = []
        palette = APPEARANCES[self._appearance]
        root.attributes("-topmost", True)
        root.after(2500, lambda: root.attributes("-topmost", False))
        fb = ("Microsoft YaHei", 11, "bold")
        fs = ("Microsoft YaHei", 9)

        def styled(role, widget):
            self._home_widgets.append((widget, role))
            return widget

        body, canvas = make_scrollable(root, bg=palette.background)
        for widget in (root, canvas.master, canvas, body):
            styled("background", widget)
        content = styled("background", tk.Frame(body))
        content.pack(fill="x", padx=20, pady=(16, 0))

        header = styled("background", tk.Frame(content))
        header.pack(fill="x", pady=(0, 12))
        styled("heading", tk.Label(header, text="因坊",
                                  font=("Microsoft YaHei", 19, "bold"))).pack(side="left")
        self.appearance_button = styled("tool", tk.Menubutton(
            header, font=fs, relief="flat", padx=7, pady=3, takefocus=True))
        self.appearance_button.pack(side="right")
        menu = styled("menu", tk.Menu(self.appearance_button, tearoff=False, font=fs))
        self.appearance_button.config(menu=menu)
        for name, style in APPEARANCES.items():
            menu.add_command(label=style.label, command=lambda selected=name: self._set_appearance(selected))
        if VERSION:
            styled("muted", tk.Label(header, text=f"v{VERSION}", font=fs)).pack(side="right", padx=(0, 7))

        card = styled("card", tk.Frame(content, highlightthickness=1))
        card.pack(fill="x")
        card.columnconfigure(1, weight=1)
        self.run_hint = tk.Label(card, text="就绪", font=fs, padx=8, pady=2)
        self.run_hint.grid(row=0, column=1, sticky="e", padx=12, pady=(9, 2))
        self.home_values = []
        for row, label in enumerate(("行情截止", "上次报告"), 1):
            styled("card_muted", tk.Label(card, text=label, font=fs)).grid(
                row=row, column=0, sticky="w", padx=12, pady=(3, 8))
            value = styled("card_value", tk.Label(card, text="—", font=fb, anchor="e", wraplength=260))
            value.grid(row=row, column=1, sticky="ew", padx=12, pady=(3, 8))
            self.home_values.append(value)

        def section(title):
            styled("heading", tk.Label(content, text=title, font=fb, anchor="w")).pack(
                fill="x", pady=(13, 3))
            frame = styled("background", tk.Frame(content))
            frame.pack(fill="x")
            for column in (0, 1):
                frame.columnconfigure(column, weight=1, uniform="tiles")
            return frame

        def tile(frame, row, column, title, action, *, primary=False):
            button = styled("primary" if primary else "tile", tk.Button(
                frame, text=title, command=action, font=fb, wraplength=190))
            button.grid(row=row, column=column, sticky="ew", padx=3)
            return button

        daily = section("常用操作")
        self.b7 = tile(daily, 0, 0, "导入行情 CSV", self.import_csv, primary=True)
        self.b6 = tile(daily, 0, 1, "重算（用本地数据）", lambda: self.run_cmd(
            ["refresh"], "refresh", btn=self.b6, busy_text="计算中…请稍候"))

        ai = section("智能助手")
        self.b_chat = tile(ai, 0, 0, "Agent 聊天", self.open_agent_chat)
        self.b_models = tile(ai, 0, 1, "模型管理", self.open_agent_models)

        tools = section("管理工具")
        self.b4 = tile(tools, 0, 0, "标的池", self.open_manager)
        self.b3 = tile(tools, 0, 1, "自动定时", self.toggle_schedule)
        self.sector_button = tile(tools, 1, 0, "板块轮动", lambda: self.run_cmd(
            ["sector-rotation"], "sector_rotation", btn=self.sector_button, busy_text="生成中…"))
        self.b_update = tile(tools, 1, 1, "检查更新", self.open_update)
        tile(tools, 2, 0, "因子池 / 组合工作台", self.open_factor_pool).grid_configure(columnspan=2)

        utilities = styled("background", tk.Frame(content))
        utilities.pack(fill="x", pady=(7, 0))
        for label, action in (("打开项目文件夹", self.open_folder),):
            styled("tool", tk.Button(utilities, text=label, command=action, font=fs, relief="flat")).pack(
                side="left", padx=(0, 8))
        self.status = styled("muted", tk.Label(content, font=fs, anchor="w"))
        self.status.pack(fill="x", pady=(2, 8))

        self.log_button = styled("log_button", tk.Button(content, text="运行日志 ▸", font=fb,
                                 relief="flat", anchor="w", padx=10, pady=7, command=self._toggle_log))
        self.log_button.pack(fill="x")
        self.log = styled("log", tk.Text(content, height=10, font=("Consolas", 9), relief="flat"))
        self.rearm = styled("muted", tk.Label(content, text="仅供学习研究，观点不构成投资建议。", font=fs))
        self._apply_appearance()
        self.rearm.pack(pady=(6, 0))
        # AGPL-3.0 第 0 条 Appropriate Legal Notices：交互界面须显示版权与许可信息
        self.legal = styled("muted", tk.Label(
            content, text="© 2026 Yinfang Authors · 以 AGPL-3.0 发布 · 查看许可",
            font=fs, cursor="hand2"))
        self.legal.pack(pady=(0, 6))
        self.legal.bind("<Button-1>", lambda _e: self.open_license())
        # 隐蔽重新激活：1.6 秒内连点此行 5 下 → 重新弹出访问口令门
        self._rearm_clicks = []
        self.rearm.bind("<Button-1>", self._rearm_click)
        self._echo("就绪。可在标的池搜索、添加或分析标的。")
        self.refresh_task_status()
        self._poll_home()
        self.win.after(150, self._drain)

    # ----------------------------------------------------------- 通用
    def _apply_appearance(self):
        palette = APPEARANCES[self._appearance]
        styles = {
            "background": dict(bg=palette.background),
            "heading": dict(bg=palette.background, fg=palette.text),
            "muted": dict(bg=palette.background, fg=palette.muted),
            "card": dict(bg=palette.panel, highlightbackground=palette.border, highlightcolor=palette.border),
            "card_muted": dict(bg=palette.panel, fg=palette.muted),
            "card_value": dict(bg=palette.panel, fg=palette.text),
            "tool": dict(bg=palette.background, fg=palette.muted, activebackground=palette.hover,
                         activeforeground=palette.text),
            "menu": dict(bg=palette.panel, fg=palette.text, activebackground=palette.hover,
                         activeforeground=palette.text),
            "primary": dict(bg=palette.accent, fg="white", activebackground=palette.accent_hover,
                            activeforeground="white", disabledforeground="white", relief="flat", borderwidth=0,
                            highlightthickness=0, height=palette.tile_height),
            "tile": dict(bg=palette.tile, fg=palette.text, activebackground=palette.hover,
                         activeforeground=palette.text, disabledforeground=palette.muted,
                         relief="solid" if palette.outline else "flat", borderwidth=int(palette.outline),
                         highlightthickness=0, height=palette.tile_height),
            "log_button": dict(bg=palette.panel, fg=palette.text, activebackground=palette.hover,
                               activeforeground=palette.text),
            "log": dict(bg=palette.log_bg, fg=palette.log_text, insertbackground=palette.log_text,
                        selectbackground=palette.accent, selectforeground="white"),
        }
        for widget, role in self._home_widgets:
            widget.config(**styles[role])
            if role in ("tile", "primary"):
                widget.grid_configure(pady=palette.gap)
        self.appearance_button.config(text=f"外观 · {palette.label} ▾")
        self._paint_run_badge(self.run_hint.cget("text") == "运行中")

    def _set_appearance(self, name: str):
        if name == self._appearance:
            return
        self._appearance = name
        self._apply_appearance()
        try:
            save_appearance(ROOT, name)
        except OSError:
            messagebox.showwarning("外观设置", "已切换外观，当前设置无法保存。", parent=self.win)

    def _paint_run_badge(self, busy: bool):
        palette = APPEARANCES[self._appearance]
        self.run_hint.config(text="运行中" if busy else "就绪",
                             bg=palette.hover if busy else palette.tile,
                             fg=palette.text if busy else palette.muted)

    def _echo(self, s: str):
        display = s.replace("股票", "标的").replace("单股", "单个标的").replace("个股", "单个标的")
        self.log.insert("end", display + "\n")
        self.log.see("end")

    def _toggle_log(self):
        if self.log.winfo_manager():
            self._hide_log()
        else:
            self._guard(self._show_log)

    def _show_log(self):
        self.log.pack(fill="x", after=self.log_button, pady=(4, 0))
        self.log_button.config(text="运行日志 ▾")

    def _hide_log(self):
        self.log.pack_forget()
        self.log_button.config(text="运行日志 ▸")

    def _latest(self, name: str) -> Path | None:
        p = ROOT / "reports" / name
        return p if p.exists() else None

    # ----------------------------------------------------------- 访问门 / 伪装
    def _guard(self, on_real):
        """统一访问门：真解锁→执行真实动作；伪装中→开 demo；未解锁→弹口令门。
        假口令/找回错在门内静默进 demo（表现与成功一致），全程不报错。"""
        from us_stock_predictor import security
        st = security.access_status()
        if st == "real":
            on_real()
        elif st == "duress":
            self._open_demo()
        else:
            self.refresh_run_hint()

            def on_unlock():
                self.refresh_run_hint()
                on_real()

            SecurityGate(self, on_unlock, self._open_demo)

    def _open_demo(self):
        """打开内置伪装（演示）报告：固定历史样例、可点选、不联网、不触真数据。"""
        try:
            self.refresh_run_hint()
            from us_stock_predictor.demo_report import render_demo_html
            p = render_demo_html(ROOT / "reports" / "demo.html")
            open_page(p.as_uri())
        except Exception:
            pass

    def _rearm_click(self, _e=None):
        """隐蔽手势：1.6 秒内连点底部免责行 5 次，按当前状态分流：
        - 真实(real)中：立即重新上锁（clear_session，切断一切真实访问）并转入 demo；
        - 未解锁/伪装(locked/duress)中：重新调出访问口令门，输真口令恢复、输错仍 demo。"""
        import time
        from us_stock_predictor import security
        now = time.monotonic()
        self._rearm_clicks = [t for t in self._rearm_clicks if now - t < 1.6]
        self._rearm_clicks.append(now)
        if len(self._rearm_clicks) >= 5:
            self._rearm_clicks = []
            if security.access_status() == "real":
                # 主动上锁：结束真实会话；此后再进必须口令、错则静默 demo
                security.clear_session()
                self._echo("已重新上锁，再次进入需访问口令。")
                self._open_demo()
            else:
                SecurityGate(self,
                             on_real=self._open_real_report,
                             on_duress=self._open_demo)

    def open_report(self):
        self._guard(self._open_real_report)

    def open_gray(self):
        def show():
            from us_stock_predictor.gray_window import open_window
            open_window(self.win)
        self._guard(show)

    def open_gray_index(self):
        def show():
            from us_stock_predictor.gray_center import refresh
            open_page(refresh().as_uri())
        self._guard(show)

    def _open_real_report(self):
        p = self._latest("latest.html")
        if p:
            open_page(p.as_uri())
        else:
            self._echo("还没有报告，请先点“立即运行”。")

    def open_backtest(self):
        self._guard(self._open_real_backtest)

    def _open_real_backtest(self):
        # 模型对比页（五模型历史命中率+实盘正确率）；逐级回退
        for name in ("latest_models.html", "latest_live.html",
                     "latest_backtest.html"):
            p = self._latest(name)
            if p:
                open_page(p.as_uri())
                return
        cands = sorted((ROOT / "reports").glob("*/models.html"), reverse=True)
        if cands:
            open_page(cands[0].as_uri())
        else:
            self._echo("还没有模型对比报告，运行一次后自动生成。")

    def open_live(self):
        self._guard(self._open_real_live)

    def _open_real_live(self):
        p = self._latest("latest_live.html")
        if p:
            open_page(p.as_uri())
        else:
            self._echo("还没有实盘跟踪记录，运行一次后自动生成。")

    def open_credit(self):
        self._guard(self._open_real_credit)

    def _open_real_credit(self):
        p = self._latest("latest_credit.html")
        if p:
            open_page(p.as_uri())
        else:
            self._echo("还没有模型信用分汇总，运行一次后自动生成。")

    def open_performance(self):
        self._guard(self._open_real_performance)

    def _open_real_performance(self):
        from us_stock_predictor.config import load_config
        from us_stock_predictor.performance_report import latest_profile_batches, profile_file
        profile = load_config().get("active_profile") or "默认"
        candidates = list(dict.fromkeys((profile, "默认")))
        batches = latest_profile_batches(ROOT / "reports", candidates)
        for name in candidates:
            if name in batches:
                open_page((batches[name] / profile_file("models", name)).as_uri())
                return
        self._echo("还没有完整的模型表现报告，运行一次后自动生成。")

    def open_run_mode(self):
        if self.busy:
            self._echo("已有任务在运行，请稍候。")
            return
        self._guard(lambda: RunModeWindow(self))

    def open_model_switcher(self):
        self._guard(self._open_real_model_switcher)

    def _open_real_model_switcher(self):
        try:
            if getattr(self, "switcher", None) and self.switcher.win.winfo_exists():
                self.switcher.win.lift()
                return
        except tk.TclError:
            pass
        self.switcher = ModelSwitcher(self)

    def open_strategy_pool(self):
        self._guard(self._open_real_strategy_pool)

    def open_agent_chat(self):
        def open_window():
            from us_stock_predictor.agent_chat_ui import AgentChat
            w = getattr(self, "agent_chat", None)
            if w and w.win.winfo_exists():
                w.win.lift()
                return
            self.agent_chat = AgentChat(self)
        self._guard(open_window)

    def open_agent_models(self):
        def open_window():
            from us_stock_predictor.agent_models_ui import ModelManager
            w = getattr(self, "model_mgr", None)
            if w and w.win.winfo_exists():
                w.win.lift()
                return
            self.model_mgr = ModelManager(self)
        self._guard(open_window)

    def open_agent_persona(self):
        def open_window():
            from us_stock_predictor.agent_persona_ui import PersonaWindow
            w = getattr(self, "persona_win", None)
            if w and w.win.winfo_exists():
                w.win.lift()
                return
            self.persona_win = PersonaWindow(self)
        self._guard(open_window)

    def open_update(self):
        def open_window():
            from us_stock_predictor.update_ui import UpdateWindow
            w = getattr(self, "update_win", None)
            if w and w.win.winfo_exists():
                w.win.lift()
                return
            self.update_win = UpdateWindow(self)
        self._guard(open_window)

    def open_license(self):
        def show():
            import webbrowser
            from tkinter import messagebox
            url = "https://github.com/linkiwis/yinfang/blob/main/LICENSE"
            ok = messagebox.askyesno(
                "许可与版权",
                "因坊（Yinfang） v" + (VERSION or "") + "\n"
                "© 2026 Yinfang Authors\n\n"
                "以 GNU AGPL-3.0 发布：可自由使用、修改、分发（含收费分发）；\n"
                "但修改后若通过网络向他人提供服务，须公开修改后的完整源码。\n\n"
                "本程序不附带任何行情数据，不提供数据下载能力；\n"
                "导入数据的来源合法性由使用者自行负责。\n"
                "回测与统计基于历史数据，不构成投资建议。\n\n"
                "是否打开浏览器查看许可全文？",
                parent=self.win,
            )
            if ok:
                try:
                    webbrowser.open(url)
                except Exception:
                    pass
        self._guard(show)

    def open_factor_pool(self):
        def open_window():
            from us_stock_predictor.factor_lib_ui import FactorLibrary
            pool = getattr(self, 'factor_pool', None)
            if pool and pool.win.winfo_exists():
                pool.win.lift()
                return
            self.factor_pool = FactorLibrary(self)
        self._guard(open_window)

    def open_factor_batch(self):
        def open_window():
            from us_stock_predictor.factor_batch_window import FactorBatchWindow
            window=getattr(self,'factor_batch_window',None)
            if window and window.win.winfo_exists():
                window.win.lift()
                return
            self.factor_batch_window=FactorBatchWindow(self)
        self._guard(open_window)

    def open_launch_pool(self, kind):
        self._guard(lambda: LaunchPoolWindow(self, kind))

    def _open_real_strategy_pool(self):
        from us_stock_predictor.strategy_window import StrategyComboWindow
        try:
            pool = getattr(self, "strategy_pool", None)
            if pool and pool.win.winfo_exists():
                pool.win.lift()
                return
        except tk.TclError:
            pass
        self.strategy_pool = StrategyComboWindow(self, make_scrollable)

    def _strategy_saved(self):
        self.refresh_run_hint()
        switcher = getattr(self, "switcher", None)
        if switcher and switcher.win.winfo_exists():
            switcher.reload_enabled()

    def import_csv(self):
        """选择本地 CSV 并导入（软件版的数据入口）。"""
        from tkinter import filedialog

        paths = filedialog.askopenfilenames(
            title="选择行情 CSV（可多选）",
            filetypes=[("CSV 行情文件", "*.csv"), ("所有文件", "*.*")])
        if not paths:
            return
        self._show_log()
        self.run_cmd(["import-csv", *paths], "import", btn=self.b7, busy_text="导入中…")

    def open_folder(self):
        self._guard(lambda: os.startfile(ROOT))  # type: ignore[attr-defined]

    def open_fund_center(self):
        self._guard(self._open_real_fund_center)

    def _open_real_fund_center(self):
        try:
            if getattr(self, "fund_center", None) and self.fund_center.win.winfo_exists():
                self.fund_center.win.lift()
                return
        except tk.TclError:
            pass
        self.fund_center = FundCenterWindow(self)

    # ----------------------------------------------------------- 子进程
    def run_cmd(self, args: list[str], kind: str, btn=None, busy_text="运行中…"):
        from us_stock_predictor import security
        st = security.access_status()
        if st == "duress":
            # 伪装态：不联网、不跑真流程，静默进 demo（表现如常）
            self._open_demo()
            return
        if st == "locked":
            # 未解锁：先弹页面验证码门；真验证码后继续原命令，错则进 demo
            SecurityGate(self,
                         lambda: self.run_cmd(args, kind, btn, busy_text),
                         self._open_demo)
            return
        # 内层运行验证码：立即运行(once)当天首次再验证一次，不通过无法运行
        if args and args[0] == "once" and not security.run_verified_today():
            RunCodeGate(self,
                        on_ok=lambda: self.run_cmd(args, kind, btn, busy_text))
            return
        self._run_cmd_locked(args, kind, btn, busy_text)

    def _run_cmd_locked(self, args: list[str], kind: str, btn=None,
                        busy_text="运行中…"):
        if self.busy:
            self._echo("已有任务在运行，请稍候。")
            return
        self.busy = True
        self.refresh_run_hint()
        btn_text = None
        if btn is not None:
            try:
                btn_text = btn.cget("text")
                btn.config(state="disabled", text=busy_text)
            except tk.TclError:
                btn = None
        self._echo(f"$ python main.py {' '.join(args)}")
        threading.Thread(target=self._worker,
                         args=(args, kind, btn, btn_text), daemon=True).start()

    def _worker(self, args, kind, btn, btn_text):
        path = None
        refresh_msg = None
        try:
            env = dict(os.environ, PYTHONIOENCODING="utf-8",
                       PYTHONUTF8="1")  # 强制子进程 UTF-8，避免中文路径标记乱码
            proc = subprocess.Popen(
                cli_prefix(*args), cwd=str(ROOT), env=env,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace",
                creationflags=CREATE_NO_WINDOW)
            assert proc.stdout is not None
            for line in proc.stdout:
                line = line.rstrip()
                self.q.put(("log", line))
                if line.startswith("REPORT_PATH="):
                    path = line.split("=", 1)[1].strip()
                elif line.startswith("HTML 报告：") and not path:
                    path = line.split("：", 1)[1].strip()
                elif line.startswith("REFRESH_DONE="):
                    refresh_msg = line.split("=", 1)[1].strip()
            code = proc.wait()
        except Exception as e:
            self.q.put(("log", f"运行失败：{e!r}"))
            code, path = 1, None
        # 兜底：单股分析即使没解析到路径，也打开 latest_single 重定向页
        if code == 0 and path is None and kind.startswith("analyze"):
            cand = ROOT / "reports" / "latest_single.html"
            if cand.exists():
                path = str(cand)
        self.q.put(("done", kind, code, path, btn, btn_text, refresh_msg))

    # ----------------------------------------------------------- 定时
    def toggle_schedule(self):
        self._guard(self._toggle_schedule_real)

    SCHEDULES = ((TASK_CLOSE, "06:10"), (TASK_INTRA, "22:10"))

    def _toggle_schedule_real(self):
        if self._task_registered():
            self._run_schtasks(remove=True)
        else:
            self._run_schtasks(remove=False)

    def _runner_bat(self) -> Path:
        """生成供计划任务调用的批处理（避免 schtasks 引号嵌套问题）。"""
        bat = ROOT / "定时重算.bat"
        if FROZEN:
            cmd = f'"{sys.executable}" --cli refresh'
        else:
            cmd = f'"{sys.executable}" "{ROOT / "main.py"}" refresh'
        bat.write_text(
            "@echo off\r\n"
            f'cd /d "{ROOT}"\r\n'
            "if not exist logs mkdir logs\r\n"
            f'{cmd} >> logs\\scheduler.log 2>&1\r\n',
            encoding="gbk")
        return bat

    def _run_schtasks(self, remove: bool):
        action = "正在注销自动定时…" if remove else "正在注册自动定时（工作日 06:10 / 22:10）…"
        self._echo(action)

        def job():
            bat = self._runner_bat()
            for name, hhmm in self.SCHEDULES:
                if remove:
                    cmd = ["schtasks", "/delete", "/tn", name, "/f"]
                else:
                    cmd = ["schtasks", "/create", "/tn", name,
                           "/tr", f'"{bat}"', "/sc", "weekly",
                           "/d", "MON,TUE,WED,THU,FRI", "/st", hhmm, "/f"]
                r = subprocess.run(cmd, capture_output=True, creationflags=CREATE_NO_WINDOW)
                out = (r.stdout or b"").decode("gbk", "replace") + \
                      (r.stderr or b"").decode("gbk", "replace")
                for line in out.splitlines():
                    if line.strip():
                        self.q.put(("log", line.strip()))
                if r.returncode != 0:
                    self.q.put(("log", f"{name} 操作失败（返回码 {r.returncode}），"
                                       "可能需要以管理员身份运行。"))
            self.q.put(("sched",))
        threading.Thread(target=job, daemon=True).start()

    def _run_ps(self, script: str, msg: str):
        self._echo(msg)

        def job():
            r = subprocess.run(
                ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
                 "-File", str(ROOT / script)], cwd=str(ROOT),
                capture_output=True, text=True, encoding="gbk", errors="replace",
                creationflags=CREATE_NO_WINDOW)
            for line in (r.stdout or "").splitlines():
                self.q.put(("log", line))
            if r.returncode != 0:
                self.q.put(("log", (r.stderr or "脚本执行失败").strip()))
            self.q.put(("sched",))
        threading.Thread(target=job, daemon=True).start()

    def _task_registered(self, names=(TASK_CLOSE, TASK_INTRA)) -> bool:
        """两个计划任务都存在才算完整开启；缺任一个视为未完整开启（引导重新注册补全）。"""
        for name in names:
            r = subprocess.run(["schtasks", "/query", "/tn", name],
                               capture_output=True, creationflags=CREATE_NO_WINDOW)
            if r.returncode != 0:
                return False
        return True

    def refresh_task_status(self):
        enabled = self._task_registered()
        self.status.config(text=f"自动定时 {'已开启' if enabled else '未开启'} · 工作日 06:10 / 22:10")

    # --------------------------------------------- 今日刷新提示（方案C）
    def refresh_run_hint(self) -> bool:
        """首页状态只在真实会话中展示；伪装和锁定状态共用空白。"""
        from us_stock_predictor import security

        visible = security.access_status() == "real"
        if visible:
            from us_stock_predictor.config import load_config
            from us_stock_predictor.datastore import data_as_of
            from us_stock_predictor.run_lock import is_locked

            as_of = data_as_of() or "—"
            values = (as_of, self._home_report_time())
            busy = self.busy or is_locked()
        else:
            values = ("—", "—")
            busy = False
            if self.log.winfo_manager():
                self._hide_log()
        for widget, text in zip(self.home_values, values):
            widget.config(text=text)
        self._paint_run_badge(busy)
        return visible

    def _poll_home(self):
        try:
            self.refresh_run_hint()
        finally:
            self.win.after(4000, self._poll_home)

    def _home_report_time(self) -> str:
        pointer = ROOT / "reports" / "latest.html"
        try:
            link = re.search(r"url=\./(\d{8}_\d{6}(?:_\d+)?/report\.html)", pointer.read_text(encoding="utf-8"))
            if link:
                report = pointer.parent / link.group(1)
                return datetime.fromtimestamp(report.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
        except (OSError, UnicodeError, ValueError):
            pass
        return "—"

    # ----------------------------------------------------------- 管理窗口
    def open_manager(self):
        self._guard(self._open_real_manager)

    def _open_real_manager(self):
        if self.mgr is not None and tk.Toplevel.winfo_exists(self.mgr.win):
            self.mgr.win.lift()
            return
        self.mgr = ManageWindow(self)

    # ----------------------------------------------------------- 主循环
    def _drain(self):
        try:
            while True:
                item = self.q.get_nowait()
                tag = item[0]
                if tag == "log":
                    self._echo(item[1])
                elif tag == "sched":
                    self.refresh_task_status()
                elif tag == "done":
                    _, kind, code, path, btn, btn_text, refresh_msg = item
                    self.busy = False
                    visible = self.refresh_run_hint()
                    if btn is not None:
                        try:
                            btn.config(state="normal",
                                      text=btn_text or btn.cget("text"))
                        except tk.TclError:
                            pass
                    if not visible:
                        continue
                    if code == 0:
                        self._echo("任务完成。")
                        if kind == "refresh":
                            messagebox.showinfo(
                                "数据刷新完成",
                                refresh_msg or "已用本地数据重算完成。")
                        elif kind == "import":
                            self._show_log()
                            messagebox.showinfo(
                                "导入完成",
                                "行情已写入 data\\store。请查看日志确认每只标的的行数；"
                                "若有标的被跳过，多半是列名未识别或文件为空。")
                        elif kind == "sector_rotation":
                            if path:
                                open_page(Path(path).as_uri())
                            else:
                                self._echo("板块轮动尚未生成，请在当前任务结束后再打开。")
                        elif path and kind.startswith("analyze"):
                            self._echo(f"正在打开预测报告：{path}")
                            open_page(Path(path).as_uri())
                            if self.mgr is not None:
                                try:
                                    sym = kind.split(":", 1)[1] if ":" in kind else ""
                                    self.mgr._set(
                                        f"{sym} 预测完成，报告已在浏览器弹出。")
                                except tk.TclError:
                                    pass
                        elif kind == "combo":
                            if path:
                                self._echo(f"正在打开组合回测报告：{path}")
                                open_page(Path(path).as_uri())
                            else:
                                self._echo("组合回测已完成，但没有解析到报告路径。")
                        elif kind == "once":
                            self.open_report()
                        if kind in ("add", "remove") and self.mgr:
                            self.mgr.refresh_after_change()
                    else:
                        self._echo(f"任务结束（退出码 {code}），请看日志。")
                        if kind == "refresh":
                            messagebox.showwarning(
                                "数据刷新未完全成功",
                                (refresh_msg or "刷新过程中出现失败，请看主窗口日志；"
                                                "已有本地缓存，仍可正常分析。"))
                        elif kind.startswith("analyze") and self.mgr is not None:
                            try:
                                self.mgr._set("分析失败，请看主窗口日志。")
                            except tk.TclError:
                                pass
        except queue.Empty:
            pass
        self.win.after(150, self._drain)


class ManageWindow:
    """股票搜索 + 股票池增删 + 单股分析。"""

    def __init__(self, app: Launcher):
        self.app = app
        self.q: queue.Queue = queue.Queue()
        self.result_rows: list[dict] = []
        win = tk.Toplevel(app.win)
        self.win = win
        win.title("搜索 / 管理标的池")
        win.geometry("680x720")
        win.resizable(False, True)
        win.configure(bg="#f5f6f8")
        fs = tkfont.Font(family="Microsoft YaHei", size=9)
        fb = tkfont.Font(family="Microsoft YaHei", size=10, weight="bold")

        # 底部状态提示固定，其余内容放入可上下滚动区域（股票多/搜索结果多时可滑动）
        self.mstatus = tk.Label(win, text="", font=fs, bg="#f5f6f8", fg="#555",
                                anchor="w")
        self.mstatus.pack(side="bottom", fill="x", padx=16, pady=(0, 8))
        body, _sv = make_scrollable(win, bg="#f5f6f8")

        tk.Label(body, text="搜索标的（代码 / 中文名 / 拼音）",
                 font=fb, bg="#f5f6f8", anchor="w").pack(fill="x", padx=16, pady=(12, 2))
        srow = tk.Frame(body, bg="#f5f6f8")
        srow.pack(fill="x", padx=16)
        self.kw = tk.Entry(srow, font=("Microsoft YaHei", 11))
        self.kw.pack(side="left", fill="x", expand=True, ipady=3)
        self.kw.bind("<Return>", lambda e: self.do_search())
        tk.Button(srow, text="搜索", font=fb, bg="#5e35b1", fg="white",
                  relief="flat", command=self.do_search).pack(side="left", padx=(8, 0))
        self.search_hint = tk.Label(body, text="", font=fs, bg="#f5f6f8",
                                    fg="#888", anchor="w")
        self.search_hint.pack(fill="x", padx=16, pady=(2, 4))

        self.result_box = tk.Frame(body, bg="#ffffff", relief="solid", borderwidth=1)
        self.result_box.pack(fill="x", padx=16)
        tk.Label(self.result_box, text="搜索结果会显示在这里，点“加入标的池”添加",
                 font=fs, bg="#ffffff", fg="#aaa").pack(pady=10)

        tk.Label(body, text="也可直接按代码添加（自动联网校验，别名可选）",
                 font=fs, bg="#f5f6f8", fg="#666", anchor="w").pack(
            fill="x", padx=16, pady=(10, 2))
        arow = tk.Frame(body, bg="#f5f6f8")
        arow.pack(fill="x", padx=16)
        tk.Label(arow, text="代码", font=fs, bg="#f5f6f8").pack(side="left")
        self.code_e = tk.Entry(arow, width=8, font=("Consolas", 11))
        self.code_e.pack(side="left", padx=(4, 8), ipady=2)
        tk.Label(arow, text="别名", font=fs, bg="#f5f6f8").pack(side="left")
        self.alias_e = tk.Entry(arow, width=18, font=("Microsoft YaHei", 10))
        self.alias_e.pack(side="left", padx=(4, 8), ipady=2)
        tk.Button(arow, text="➕ 添加", font=fb, bg="#2e7d32", fg="white",
                  relief="flat", command=self.do_add_direct).pack(side="left")

        tk.Label(body, text="当前标的池（可逐项分析或移除）",
                 font=fb, bg="#f5f6f8", anchor="w").pack(
            fill="x", padx=16, pady=(12, 2))
        list_wrap = tk.Frame(body, bg="#ffffff", relief="solid", borderwidth=1)
        list_wrap.pack(fill="x", padx=16, pady=(0, 12))
        self.pool_box = tk.Frame(list_wrap, bg="#ffffff")
        self.pool_box.pack(fill="x", padx=6, pady=6)

        self.render_pool()
        win.after(120, self._drain)
        win.protocol("WM_DELETE_WINDOW", self._close)

    def _close(self):
        self.app.mgr = None
        self.win.destroy()

    def _set(self, msg):
        self.mstatus.config(text=msg)

    # ---------- 搜索（进程内调用，线程防卡） ----------
    def do_search(self):
        kw = self.kw.get().strip()
        if not kw:
            return
        self.search_hint.config(text="搜索中…")
        threading.Thread(target=self._search_worker, args=(kw,), daemon=True).start()

    def _search_worker(self, kw):
        try:
            from us_stock_predictor.data_feed import search_stocks
            rows = search_stocks(kw, 10)
            self.q.put(("search", rows))
        except Exception as e:
            self.q.put(("search_err", repr(e)))

    def render_results(self, rows):
        for w in self.result_box.winfo_children():
            w.destroy()
        self.result_rows = rows
        from us_stock_predictor import watchlist as wl
        existing = wl.symbols()
        if not rows:
            tk.Label(self.result_box, text="未搜索到，可换关键词或用下方“按代码添加”",
                     font=("Microsoft YaHei", 9), bg="#ffffff",
                     fg="#c0392b").pack(pady=10)
            return
        for r in rows:
            row = tk.Frame(self.result_box, bg="#ffffff")
            row.pack(fill="x", padx=8, pady=2)
            tk.Label(row, text=f"{r['symbol']:<7}", font=("Consolas", 10, "bold"),
                     bg="#ffffff", fg="#1f4e9c", width=8, anchor="w").pack(side="left")
            tk.Label(row, text=r["name"][:18], font=("Microsoft YaHei", 9),
                     bg="#ffffff", width=20, anchor="w").pack(side="left")
            tk.Label(row, text=r.get("exchange", ""), font=("Microsoft YaHei", 8),
                     bg="#ffffff", fg="#888", width=11, anchor="w").pack(side="left")
            if r["symbol"] in existing:
                tk.Label(row, text="已在标的池", font=("Microsoft YaHei", 8),
                         bg="#ffffff", fg="#888").pack(side="right", padx=6)
            else:
                tk.Button(row, text="➕ 加入标的池", font=("Microsoft YaHei", 8),
                          relief="flat", bg="#e8f3ea", fg="#2e7d32",
                          command=lambda s=r["symbol"]: self.do_add(s)).pack(
                    side="right", padx=4)

    # ---------- 增删 / 单股分析（走 main.py 子进程） ----------
    def do_add(self, symbol: str, aliases: str = "", btn=None):
        args = ["add", symbol] + ([aliases] if aliases.strip() else [])
        self._set(f"正在添加 {symbol}（联网校验中）…")
        self.app.run_cmd(args, "add", btn=btn, busy_text="添加中…")

    def do_add_direct(self):
        sym = self.code_e.get().strip().upper()
        if not sym:
            self._set("请输入标的代码")
            return
        aliases = self.alias_e.get().strip()
        self.do_add(sym, aliases)
        self.code_e.delete(0, "end")
        self.alias_e.delete(0, "end")

    def do_remove(self, symbol: str, btn=None):
        self._set(f"正在移除 {symbol}…")
        self.app.run_cmd(["remove", symbol], "remove", btn=btn, busy_text="移除中…")

    def do_analyze(self, symbol: str, btn=None):
        self._set(f"正在分析标的 {symbol}（含回测，完成后自动打开报告）…")
        self.app.run_cmd(["analyze", symbol], f"analyze:{symbol}",
                         btn=btn, busy_text="分析中…")

    def refresh_after_change(self):
        self.render_pool()
        if self.kw.get().strip():
            self.do_search()
        self._set("操作完成。")

    def render_pool(self):
        for w in self.pool_box.winfo_children():
            w.destroy()
        from us_stock_predictor import watchlist as wl
        items = wl.list_watchlist()
        head = tk.Frame(self.pool_box, bg="#eef1f6")
        head.pack(fill="x")
        for txt, wdt in (("代码", 9), ("名称/别名", 34), ("操作", 24)):
            tk.Label(head, text=txt, font=("Microsoft YaHei", 9, "bold"),
                     bg="#eef1f6", width=wdt, anchor="w").pack(side="left", padx=4, pady=2)
        for item in items:
            sym = item["symbol"]
            al = ",".join(item.get("aliases", []))
            row = tk.Frame(self.pool_box, bg="#ffffff")
            row.pack(fill="x", pady=1)
            tk.Label(row, text=sym, font=("Consolas", 10, "bold"), bg="#ffffff",
                     fg="#1f4e9c", width=9, anchor="w").pack(side="left", padx=4)
            tk.Label(row, text=al[:30], font=("Microsoft YaHei", 9), bg="#ffffff",
                     width=34, anchor="w").pack(side="left")
            btns = tk.Frame(row, bg="#ffffff")
            btns.pack(side="left")
            b_ana = tk.Button(btns, text="分析此标的", font=("Microsoft YaHei", 8),
                              relief="flat", bg="#e7f0fb", fg="#1f4e9c")
            b_ana.config(command=lambda s=sym, b=b_ana: self.do_analyze(s, b))
            b_ana.pack(side="left", padx=3)
            b_rm = tk.Button(btns, text="✖ 移除", font=("Microsoft YaHei", 8),
                             relief="flat", bg="#fdecea", fg="#c0392b")
            b_rm.config(command=lambda s=sym, b=b_rm: self.do_remove(s, b))
            b_rm.pack(side="left", padx=3)

    # ---------- 自己的消息泵（子进程结果走 app.q，搜索结果走本 q） ----------
    def _drain(self):
        try:
            while True:
                tag, *rest = self.q.get_nowait()
                if tag == "search":
                    rows = rest[0]
                    self.render_results(rows)
                    self.search_hint.config(
                        text=f"找到 {len(rows)} 条（数据来自公开行情接口）")
                elif tag == "search_err":
                    self.search_hint.config(text="搜索失败：" + rest[0])
        except queue.Empty:
            pass
        if self.win.winfo_exists():
            self.win.after(150, self._drain)


class RunModeWindow:
    """选择立即运行的模式：全模型积累 / 各股best模型(衰减加权+安全垫) / 指定模型 / 每股自选。"""

    MODES = [
        ("all_enabled", "按启动集运行（仅当前策略组合）",
         "按所选启动集运行预测和仓控，其他策略组合可查看上次报告。"),
        ("all_profiles", "全策略组合积累模式",
         "各策略组合用自己的启用集运行并分别出报告，行情、新闻及相同计算在本批共享。需要比较各组的新结果时使用。"),
        ("best", "各标的 best 模型", "按分标的、分模型的命中率，为每个标的从启用集选择命中率最高的模型"),
        ("single", "指定同一个模型", "使用所选启用模型对全部标的出主评级"),
        ("custom", "自定义：每个标的自由选模型", "下方在启用集内为每个标的分别选模型，选好点“开始运行”，各自用所选模型预测"),
    ]

    def __init__(self, app: Launcher):
        self.app = app
        # 下拉只列“启用集”模型（含已启用插件），全集在模型池窗口管理
        try:
            from us_stock_predictor import launch_sets as _LS, model_registry as _R
            from us_stock_predictor.config import load_config as _lc
            _cat = _R.catalog(force_reload=True)
            self.launch_cfg = _lc()
            self.profile = self.launch_cfg.get("active_profile") or "默认"
            self.model_ids = list(_R.enabled_ids(_LS.resolve(self.launch_cfg)))
            _labs = [_cat[m].get("short") or m for m in self.model_ids]
            _seen = set()
            self.model_labels = []
            for _m, _lb in zip(self.model_ids, _labs):
                if _lb in _seen:
                    _lb = f"{_lb}·{_m}"
                _seen.add(_lb)
                self.model_labels.append(_lb)
            self.id_by_label = {lb: m for m, lb in
                                zip(self.model_ids, self.model_labels)}
        except Exception:
            self.model_ids = ["ensemble"]
            self.model_labels = ["集成投票"]
            self.id_by_label = {"集成投票": "ensemble"}
        self.default_label = next(
            (lab for mid, lab in zip(self.model_ids, self.model_labels)
             if mid == "ensemble"), self.model_labels[0])
        win = tk.Toplevel(app.win)
        self.win = win
        win.title("选择运行模式")
        win.geometry("620x560")
        win.minsize(560, 360)
        win.configure(bg="#f5f6f8")
        try:
            win.iconbitmap(default=str(ROOT / "app.ico"))
        except Exception:
            pass
        fb = tkfont.Font(family="Microsoft YaHei", size=12, weight="bold")
        fs = tkfont.Font(family="Microsoft YaHei", size=9)

        # 可滚动区域（Canvas + Scrollbar + 内层 Frame）
        canvas = tk.Canvas(win, bg="#f5f6f8", highlightthickness=0,
                           yscrollincrement=40)
        sb = tk.Scrollbar(win, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        body = tk.Frame(canvas, bg="#f5f6f8")
        wid = canvas.create_window((0, 0), window=body, anchor="nw")
        body.bind("<Configure>",
                  lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>",
                    lambda e: canvas.itemconfigure(wid, width=e.width))

        bind_mousewheel(win, canvas)

        def _cleanup():
            win.destroy()
        win.protocol("WM_DELETE_WINDOW", _cleanup)
        self._cleanup = _cleanup

        tk.Label(body, text="立即运行 · 选择模式", font=("Microsoft YaHei", 14, "bold"),
                 bg="#f5f6f8", fg="#1f2d3d").pack(pady=(10, 4))

        self.var = tk.StringVar(value="all_enabled")
        self.model_var = tk.StringVar(value=self.default_label)
        self.launch_var = tk.StringVar(value="")
        if hasattr(self, "launch_cfg"):
            from us_stock_predictor import launch_sets as _LS
            launch_row = ttk.Frame(body)
            launch_row.pack(fill="x", padx=24, pady=(6, 2))
            ttk.Label(launch_row, text="本次启动集").pack(side="left", padx=(0, 8))
            self.launch_var.set(_LS.default_set(self.launch_cfg, self.profile))
            self.launch_box = ttk.Combobox(launch_row, state="readonly", textvariable=self.launch_var,
                                           values=_LS.set_names(self.launch_cfg), width=20)
            self.launch_box.pack(side="left")
            self.launch_box.bind("<<ComboboxSelected>>", self._sync)
            self.launch_summary = tk.Label(body, bg="#f5f6f8", fg="#263d54",
                                           justify="left", wraplength=550, anchor="w")
            self.launch_summary.pack(fill="x", padx=24, pady=(2, 8))
        for mid, title, desc in self.MODES:
            row = tk.Frame(body, bg="#f5f6f8")
            row.pack(fill="x", padx=20, pady=2)
            tk.Radiobutton(row, text=title, variable=self.var, value=mid,
                           font=fb, bg="#f5f6f8", anchor="w",
                           command=self._sync).pack(anchor="w")
            tk.Label(row, text="　" + desc, font=fs, bg="#f5f6f8",
                     fg="#666", wraplength=540, justify="left").pack(anchor="w")

        # single 总下拉
        self.single_row = tk.Frame(body, bg="#f5f6f8")
        self.single_row.pack(fill="x", padx=24, pady=(2, 0))
        tk.Label(self.single_row, text="指定模型：", font=fs, bg="#f5f6f8").pack(side="left")
        self.om = tk.OptionMenu(self.single_row, self.model_var, *self.model_labels)
        self.om.pack(side="left")

        # custom 每股矩阵
        tk.Label(body, text="每个标的选模型（仅“自定义”模式生效）：",
                 font=fs, bg="#f5f6f8", fg="#0f7b4f").pack(anchor="w", padx=24, pady=(6, 0))
        self.matrix = tk.Frame(body, bg="#f5f6f8")
        self.matrix.pack(fill="both", padx=24, pady=2)
        self.pick_vars: dict = {}
        try:
            from us_stock_predictor.config import load_config
            from us_stock_predictor.launch_sets import watchlist_for
            raw = load_config()
            wl = watchlist_for(raw, raw.get("active_profile") or "默认")
        except Exception:
            wl = []
        for i, w in enumerate(wl):
            sym = w["symbol"].upper()
            alias = "、".join(w.get("aliases", []))
            r = tk.Frame(self.matrix, bg="#f5f6f8")
            r.pack(fill="x", pady=1)
            tk.Label(r, text=f"{sym}　{alias}", font=fs, bg="#f5f6f8",
                     width=22, anchor="w").pack(side="left")
            v = tk.StringVar(value=self.default_label)
            self.pick_vars[sym] = v
            tk.OptionMenu(r, v, *self.model_labels).pack(side="left")

        btns = tk.Frame(body, bg="#f5f6f8")
        btns.pack(pady=10)
        tk.Button(btns, text="开始运行", font=fb, bg="#e67e22", fg="white",
                  relief="flat", padx=20, command=self._go).pack(side="left", padx=10)
        tk.Button(btns, text="取消", font=fb, bg="#90a4ae", fg="white",
                  relief="flat", padx=20, command=_cleanup).pack(side="left")
        self._sync()

    def _set_state(self, widget, on: bool):
        try:
            widget.config(state="normal" if on else "disabled")
        except tk.TclError:
            pass

    def _sync(self, _event=None):
        m = self.var.get()
        self._set_state(self.om, m == "single")
        for r in self.matrix.winfo_children():
            for wdg in r.winfo_children():
                self._set_state(wdg, m == "custom")
        if not hasattr(self, "launch_box"):
            return
        # 指定模型与自选模式沿用本组常用启动集，确保下拉里的模型可选。
        can_choose = m in ("all_enabled", "best")
        self.launch_box.config(state="readonly" if can_choose else "disabled")
        from us_stock_predictor import launch_sets as ls
        if m == "all_profiles":
            self.launch_summary.config(text="各策略组合使用自己保存的常用启动集。")
            return
        name = self.launch_var.get() if can_choose else ls.default_set(self.launch_cfg, self.profile)
        try:
            plan = ls.resolve(self.launch_cfg, name)["_launch_plan"]
        except ValueError as exc:
            self.launch_summary.config(text=str(exc))
            return
        sizing = ls.catalog(ls.SIZING)
        prediction = ls.catalog(ls.PREDICTION)
        forecast = "、".join(prediction[mid]["name"] for mid in plan[ls.PREDICTION])
        shown = "、".join(sizing[mid]["name"] for mid in plan[ls.SIZING]) or "本次只跑预测"
        extras = sorted(set(plan["dependencies"].values()) - set(plan[ls.SIZING]))
        details = "。额外计算基础目标：" + "、".join(sizing[mid]["name"] for mid in extras) if extras else ""
        for mid, reason in plan["unavailable_predictions"].items():
            details += f"。{prediction[mid]['name']}不可用（{reason}）"
        if not plan["publish"]:
            details += "。本次独立回验，日常跟踪、基金和旧影子记录沿用原有来源"
        members = "、".join(ls.symbol_ids(self.launch_cfg, self.profile))
        self.launch_summary.config(text=f"参与标的　{members}\n"
                                        f"预测 {len(plan[ls.PREDICTION])} 个　{forecast}\n"
                                        f"仓控 {len(plan[ls.SIZING])} 个　{shown}{details}")

    def _go(self):
        sel = self.var.get()
        if sel == "all_enabled":
            mode, scope = "all", "enabled"
        else:
            # all_profiles/best/single/custom：mode 直接透传给 main.py
            mode, scope = sel, "enabled"
        args = ["once", "--mode", mode, "--scope", scope]
        if mode != "all_profiles" and getattr(self, "profile", None):
            args += ["--profile", self.profile]
        if sel in ("all_enabled", "best") and self.launch_var.get():
            args += ["--launch-set", self.launch_var.get()]
        if mode == "single":
            args += ["--model", self.id_by_label.get(self.model_var.get(),
                                                     self.model_var.get())]
        elif mode == "custom":
            pick = ",".join(f"{k}={self.id_by_label.get(v.get(), v.get())}"
                           for k, v in self.pick_vars.items())
            args += ["--pick", pick]
        self._cleanup()
        self.app._echo(f"$ python main.py {' '.join(args)}")
        self.app.run_cmd(args, "once", btn=self.app.b2,
                         busy_text="运行中…请稍候")


class LaunchPoolWindow:
    """两种模型各自编辑，选中的启动集把两栏合在一次运行里。"""

    def __init__(self, app, kind):
        from us_stock_predictor import launch_sets as ls
        from us_stock_predictor.config import load_config
        self.app, self.kind, self.ls, self.load = app, kind, ls, load_config
        self.win = tk.Toplevel(app.win)
        title = "预测模型池" if kind == ls.PREDICTION else "仓控模型池"
        self.win.title(title)
        self.win.geometry("810x670")
        self.win.minsize(640, 430)
        cfg = self.load()
        self.profile = tk.StringVar(value=cfg.get("active_profile") or "默认")
        self.launch = tk.StringVar(value=ls.default_set(cfg, self.profile.get()))
        head = ttk.Frame(self.win, padding=10)
        head.pack(fill="x")
        ttk.Label(head, text=title, font=("Microsoft YaHei", 13, "bold")).pack(anchor="w")
        selectors = ttk.Frame(head)
        selectors.pack(fill="x", pady=6)
        ttk.Label(selectors, text="策略组合").pack(side="left")
        profiles = ttk.Combobox(selectors, state="readonly", values=ls.profile_names(cfg),
                                textvariable=self.profile, width=12)
        profiles.pack(side="left", padx=(5, 12))
        ttk.Label(selectors, text="启动集").pack(side="left")
        self.set_box = ttk.Combobox(selectors, state="readonly", values=ls.set_names(cfg),
                                    textvariable=self.launch, width=20)
        self.set_box.pack(side="left", padx=5)
        self.saved_profile, self.saved_set = self.profile.get(), self.launch.get()
        profiles.bind("<<ComboboxSelected>>", self._select)
        self.set_box.bind("<<ComboboxSelected>>", self._select)
        actions = ttk.Frame(head)
        actions.pack(fill="x")
        for text, action in (("保存勾选", self._save), ("复制为新启动集", self._create),
                             ("复制到本组合日常", self._default), ("刷新名单", self._select)):
            ttk.Button(actions, text=text, command=action).pack(side="left", padx=(0, 5))
        self.note = ttk.Label(head, wraplength=740, justify="left")
        self.note.pack(fill="x", pady=(6, 0))
        self.rows, _ = make_scrollable(self.win, inner_bg="#ffffff")
        ttk.Label(self.win, text="勾选仅影响当前启动集。右侧显示模型加入的启动集。"
                  "归档前需移出所有启动集，仍有依赖时会列出原因。", wraplength=620).pack(padx=10, pady=8)
        self.vars = {}
        self.previous = []
        self._render()

    def _render(self):
        cfg = self.load()
        profile, name = self.profile.get(), self.launch.get()
        self.saved_profile, self.saved_set = profile, name
        self.set_box.config(values=self.ls.set_names(cfg))
        self.previous = self.ls.selections(cfg, profile, name)[self.kind]
        for child in self.rows.winfo_children():
            child.destroy()
        self.vars = {}
        archived = self.ls.archived(cfg, self.kind)
        catalog = self.ls.catalog(self.kind)
        for mid, spec in catalog.items():
            row = ttk.Frame(self.rows, padding=(8, 5))
            row.pack(fill="x")
            chosen = tk.BooleanVar(value=mid in self.previous)
            self.vars[mid] = chosen
            box = ttk.Checkbutton(row, text=f"{spec['name']}（{mid}）", variable=chosen)
            box.grid(row=0, column=0, sticky="w")
            joined = self.ls.memberships(cfg, profile, self.kind, mid)
            label = "已归档" if mid in archived else "、".join(joined) or "备用"
            ttk.Label(row, text=label, wraplength=210).grid(row=0, column=1, sticky="w", padx=8)
            ttk.Button(row, text="加入模型池" if mid in archived else "归档",
                       command=lambda model=mid, restore=mid in archived: self._archive(model, not restore)
                       ).grid(row=0, column=2, sticky="e")
            row.columnconfigure(0, weight=1)
            if mid in archived:
                box.state(["disabled"])
            desc = spec.get("desc", "")
            if spec.get("base_method"):
                desc += f" 基础模型：{catalog[spec['base_method']]['name']}。"
            roles = [name for name, model in self.ls.ROLES.items()
                     if self.kind == self.ls.SIZING and model == mid]
            if roles:
                desc += " 固定用途：" + "、".join(roles) + "。"
            if desc:
                ttk.Label(row, text=desc, wraplength=590, justify="left").grid(
                    row=1, column=0, columnspan=3, sticky="w", padx=(18, 0))
        self.note.config(text=f"「{name}」已选 {len(self.previous)} 个。"
                              f"「{profile}」常用启动集为「{self.ls.default_set(cfg, profile)}」。")

    def _ids(self):
        return [mid for mid, var in self.vars.items() if var.get()]

    def _can_leave(self):
        return set(self._ids()) == set(self.previous) or messagebox.askyesno(
            "尚未保存", "当前勾选尚未保存。放弃改动并继续？", parent=self.win)

    def _select(self, _event=None):
        if self._can_leave():
            self._render()
        else:
            self.profile.set(self.saved_profile)
            self.launch.set(self.saved_set)

    def _result(self, result):
        ok, message = result
        if ok:
            self._render()
            self.note.config(text=message)
            self.app._strategy_saved()
        else:
            messagebox.showerror("设置未保存", message, parent=self.win)

    def _save(self):
        self._result(self.ls.save_selection(self.saved_profile, self.saved_set, self.kind,
                                           self._ids(), previous=self.previous))

    def _create(self):
        if not self._can_leave():
            return
        name = simpledialog.askstring("复制启动集", "输入新的启动集名称", parent=self.win)
        if name is not None:
            result = self.ls.create_set(self.profile.get(), self.launch.get(), name)
            if result[0]:
                self.launch.set(name.strip())
            self._result(result)

    def _default(self):
        if self._can_leave():
            self._result(self.ls.set_default(self.profile.get(), self.launch.get()))

    def _archive(self, mid, archive):
        if self._can_leave():
            self._result(self.ls.set_archived(self.kind, mid, archive))


class ModelSwitcher:
    """切换当前预测模型：单选各模型，写入 config.active_model。"""

    def __init__(self, app: Launcher):
        self.app = app
        win = tk.Toplevel(app.win)
        self.win = win
        win.title("切换预测模型")
        win.geometry("620x640")
        win.minsize(560, 420)
        win.configure(bg="#f5f6f8")
        try:
            win.iconbitmap(default=str(ROOT / "app.ico"))
        except Exception:
            pass
        tk.Label(win, text="切换预测模型（仅显示启用集，点选即切换）",
                 font=("Microsoft YaHei", 13, "bold"),
                 bg="#f5f6f8").pack(pady=(14, 2))
        tk.Label(win, text="日常预测/报告只使用启用集模型；点下方“模型池”可勾选启用或停用更多模型（含第三方插件）",
                 font=("Microsoft YaHei", 9), bg="#f5f6f8", fg="#666").pack(pady=(0, 2))
        # 当前模型用纯 json 读，零重依赖，窗口秒开
        self.q: "queue.Queue" = queue.Queue()
        self.busy = False
        try:
            import json
            cur = json.loads((ROOT / "config.json").read_text(encoding="utf-8")).get(
                "active_model", "ensemble")
        except Exception:
            cur = "ensemble"
        self.var = tk.StringVar(value=cur)
        holder = tk.Frame(win, bg="#f5f6f8")
        holder.pack(fill="both", expand=True, padx=16, pady=10)
        canvas = tk.Canvas(holder, bg="#ffffff", highlightthickness=0,
                           relief="solid", borderwidth=1, yscrollincrement=40)
        vsb = tk.Scrollbar(holder, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=vsb.set)
        vsb.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        self.box = tk.Frame(canvas, bg="#ffffff")
        _wid = canvas.create_window((0, 0), window=self.box, anchor="nw")
        self.box.bind("<Configure>",
                      lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>",
                    lambda e: canvas.itemconfigure(_wid, width=e.width))

        bind_mousewheel(win, canvas)

        def _on_close():
            win.destroy()
        self._on_close = _on_close
        win.protocol("WM_DELETE_WINDOW", _on_close)
        self.loading = tk.Label(self.box, text="",
                                font=("Microsoft YaHei", 10), bg="#ffffff", fg="#1f4e9c")
        self.loading.pack(pady=30)
        self._spin = ("◜", "◠", "◝", "◞", "◡", "◟")
        self._tick = 0
        self._loading_alive = True
        self._animate_loading()
        self.hint = tk.Label(win, text="", font=("Microsoft YaHei", 10),
                             bg="#f5f6f8", fg="#0f7b4f")
        self.hint.pack(pady=2)
        btns = tk.Frame(win, bg="#f5f6f8")
        btns.pack(pady=(0, 12))
        self.pool_btn = tk.Button(btns, text="🧩 模型池", font=("Microsoft YaHei", 9),
                                  bg="#8e44ad", fg="white", relief="flat",
                                  command=self.open_pool)
        self.pool_btn.pack(side="left", padx=6)
        tk.Button(btns, text="查看模型表现中心", font=("Microsoft YaHei", 9),
                  bg="#1f4e9c", fg="white", relief="flat",
                  command=app.open_performance).pack(side="left", padx=6)
        tk.Button(btns, text="关闭", font=("Microsoft YaHei", 9),
                  relief="flat", bg="#cfd9ea", command=self._on_close).pack(side="left")
        # 后台线程加载模型元数据（避免在界面线程 import pandas/numpy 造成卡顿）
        threading.Thread(target=self._load_models, daemon=True).start()
        self.win.after(120, self._drain)

    def _animate_loading(self):
        if not getattr(self, "_loading_alive", False):
            return
        ch = self._spin[self._tick % len(self._spin)]
        dots = "·" * (self._tick % 4)
        self.loading.config(text=f"{ch} 正在加载模型列表{dots}")
        self._tick += 1
        if self.win.winfo_exists():
            self.win.after(180, self._animate_loading)

    def _load_models(self):
        try:
            from us_stock_predictor import model_registry as R
            from us_stock_predictor.config import load_config
            cat = R.catalog(force_reload=True)
            from us_stock_predictor.launch_sets import resolve
            en = R.enabled_ids(resolve(load_config()))
            self.q.put(("models", cat, en, credit_scores(), specialist_marks()))
        except Exception as e:
            self.q.put(("load_err", repr(e)))

    def _build_list(self, cat, en, scores, marks=None):
        marks = marks or {}
        self._loading_alive = False
        self.loading.destroy()
        cur = self.var.get()
        if cur not in en and en:
            cur = next((mid for mid in ("ensemble", "rule") if mid in en), en[0])
            self.var.set(cur)
        try:
            self.pool_btn.config(text=f"🧩 模型池（{len(en)}/{len(cat)}）")
        except Exception:
            pass
        for mid in sort_by_credit(en, scores):
            sp = cat[mid]
            row = tk.Frame(self.box, bg="#ffffff")
            row.pack(fill="x", padx=12, pady=7)
            tk.Radiobutton(row, variable=self.var, value=mid, bg="#ffffff",
                           command=self._pick).pack(side="left", anchor="n")
            txt = tk.Frame(row, bg="#ffffff")
            txt.pack(side="left", fill="x", expand=True)
            mark = "（当前主模型）" if mid == cur else ""
            tk.Label(txt, text=f"{sp['name']}（{mid}）{mark}",
                     font=("Microsoft YaHei", 10, "bold"), bg="#ffffff",
                     anchor="w", justify="left").pack(fill="x")
            if sp.get("desc"):
                tk.Label(txt, text=sp["desc"], font=("Microsoft YaHei", 9),
                         bg="#ffffff", fg="#555", anchor="w", justify="left",
                         wraplength=520).pack(fill="x")
            sc = scores.get(mid)
            sc_txt = f"{sc:.0f}" if isinstance(sc, (int, float)) else "—"
            sc_fg = "#0f7b4f" if isinstance(sc, (int, float)) and sc >= 55 else (
                "#c87f0a" if isinstance(sc, (int, float)) else "#999")
            extra = f"　风格：{sp['style']}" if sp.get("style") else ""
            line = tk.Frame(txt, bg="#ffffff")
            line.pack(fill="x")
            tk.Label(line, text=f"类型：{kind_label(sp)}", font=("Microsoft YaHei", 8),
                     bg="#ffffff", fg="#1f4e9c", anchor="w").pack(side="left")
            tk.Label(line, text=f"　信用分：{sc_txt}", font=("Microsoft YaHei", 8, "bold"),
                     bg="#ffffff", fg=sc_fg, anchor="w").pack(side="left")
            _mk = marks.get(mid)
            if _mk:
                tk.Label(line, text=f"　🏅单科尖子×{_mk['n']}", font=("Microsoft YaHei", 8, "bold"),
                         bg="#ffffff", fg="#b8860b", anchor="w").pack(side="left")
            if extra.strip():
                tk.Label(line, text=extra, font=("Microsoft YaHei", 8),
                         bg="#ffffff", fg="#0f7b4f", anchor="w").pack(side="left")

    def open_pool(self):
        self.app.open_launch_pool("prediction")

    def reload_enabled(self):
        """模型池保存后，重建启用集列表，并同步可能被回退的主模型。"""
        try:
            import json
            cur = json.loads((ROOT / "config.json").read_text(encoding="utf-8")).get(
                "active_model", "ensemble")
            self.var.set(cur)
        except Exception:
            pass
        for w in self.box.winfo_children():
            w.destroy()
        self.loading = tk.Label(self.box, text="",
                                font=("Microsoft YaHei", 10), bg="#ffffff", fg="#1f4e9c")
        self.loading.pack(pady=30)
        self._tick = 0
        self._loading_alive = True
        self._animate_loading()
        threading.Thread(target=self._load_models, daemon=True).start()

    def _pick(self):
        if self.busy:
            return
        mid = self.var.get()
        self.busy = True
        self.hint.config(text="正在切换…", fg="#888")
        self.win.update_idletasks()
        threading.Thread(target=self._do_switch, args=(mid,), daemon=True).start()

    def _do_switch(self, mid):
        try:
            from us_stock_predictor import watchlist as wl
            ok, msg = wl.set_active_model(mid)
            self.q.put(("switched", ok, msg))
        except Exception as e:
            self.q.put(("switched", False, repr(e)))

    def _drain(self):
        try:
            while True:
                tag, *rest = self.q.get_nowait()
                if tag == "models":
                    self._build_list(rest[0], rest[1], rest[2],
                                      rest[3] if len(rest) > 3 else None)
                elif tag == "load_err":
                    self._loading_alive = False
                    self.loading.config(text="模型列表加载失败：" + rest[0], fg="#c0392b")
                elif tag == "switched":
                    ok, msg = rest
                    self.hint.config(text=("✓ " + msg) if ok else ("✗ " + msg),
                                     fg="#0f7b4f" if ok else "#c0392b")
                    self.app._echo(msg)
                    self.busy = False
        except queue.Empty:
            pass
        if self.win.winfo_exists():
            self.win.after(150, self._drain)


class RunCodeGate:
    """运行验证码（内层，当天）：真实界面内当天首次“立即运行”再输一次验证码；
    正确→当天放行；错误→不能运行、可重试；取消→不运行。"""

    def __init__(self, app, on_ok):
        from us_stock_predictor import security
        self.app = app
        self.on_ok = on_ok
        self._sec = security
        win = tk.Toplevel(app.win)
        self.win = win
        win.title("运行验证码")
        win.geometry("400x250")
        win.configure(bg="#f5f6f8")
        win.transient(app.win)
        try:
            win.iconbitmap(default=str(ROOT / "app.ico"))
        except Exception:
            pass
        tk.Label(win, text="🔑 运行验证码", font=("Microsoft YaHei", 15, "bold"),
                 bg="#f5f6f8", fg="#1f4e9c").pack(pady=(18, 2))
        tk.Label(win, text="当天首次“立即运行”，请输入运行验证码",
                 font=("Microsoft YaHei", 10), bg="#f5f6f8", fg="#555").pack()
        box = tk.Frame(win, bg="#f5f6f8")
        box.pack(pady=12)
        self.var = tk.StringVar()
        ent = tk.Entry(box, textvariable=self.var, show="*",
                       font=("Microsoft YaHei", 14), justify="center", width=14)
        ent.pack(ipady=4)
        ent.focus_set()
        ent.bind("<Return>", lambda _e: self._confirm())
        self.msg = tk.Label(win, text="", font=("Microsoft YaHei", 9),
                            bg="#f5f6f8", fg="#c0392b")
        self.msg.pack()
        btns = tk.Frame(win, bg="#f5f6f8")
        btns.pack(pady=6)
        tk.Button(btns, text="确认运行", font=("Microsoft YaHei", 10, "bold"),
                  bg="#e67e22", fg="white", relief="flat", padx=20,
                  command=self._confirm).pack(side="left", padx=6)
        tk.Button(btns, text="取消", font=("Microsoft YaHei", 10),
                  relief="flat", bg="#90a4ae", fg="white", padx=18,
                  command=self._cancel).pack(side="left", padx=6)
        win.grab_set()

    def _confirm(self):
        code = self.var.get()
        if not code.strip():
            self.msg.config(text="请输入运行验证码")
            return
        if self._sec.authorize_run(code):
            self.win.destroy()
            self.on_ok()
        else:
            self.var.set("")
            self.msg.config(text="验证码不正确，无法运行，可重试")

    def _cancel(self):
        self.win.destroy()


class SecurityGate:
    """页面验证码（外层，90 分钟）：真验证码进真实界面；错误输入静默进伪装 demo。"""

    def __init__(self, app, on_real, on_duress):
        from us_stock_predictor import security
        self.app = app
        self.on_real = on_real
        self.on_duress = on_duress
        self._sec = security
        win = tk.Toplevel(app.win)
        self.win = win
        win.title("页面验证码")
        win.geometry("400x260")
        win.configure(bg="#f5f6f8")
        win.transient(app.win)
        try:
            win.iconbitmap(default=str(ROOT / "app.ico"))
        except Exception:
            pass
        tk.Label(win, text="🔒 页面验证码", font=("Microsoft YaHei", 15, "bold"),
                 bg="#f5f6f8", fg="#1f4e9c").pack(pady=(18, 2))
        tk.Label(win, text="请输入页面验证码（90 分钟内有效）",
                 font=("Microsoft YaHei", 10), bg="#f5f6f8", fg="#555").pack()
        box = tk.Frame(win, bg="#f5f6f8")
        box.pack(pady=14)
        self.var = tk.StringVar()
        ent = tk.Entry(box, textvariable=self.var, show="*", font=("Microsoft YaHei", 14),
                       justify="center", width=14)
        ent.pack(ipady=4)
        ent.focus_set()
        ent.bind("<Return>", lambda _e: self._confirm())
        self.msg = tk.Label(win, text="", font=("Microsoft YaHei", 9),
                            bg="#f5f6f8", fg="#c0392b")
        self.msg.pack()
        btns = tk.Frame(win, bg="#f5f6f8")
        btns.pack(pady=8)
        tk.Button(btns, text="确认运行", font=("Microsoft YaHei", 10, "bold"),
                  bg="#ef9444", fg="white", relief="flat", padx=22,
                  command=self._confirm).pack(side="left", padx=6)
        tk.Button(btns, text="遗忘找回？", font=("Microsoft YaHei", 9),
                  relief="flat", bg="#cfd9ea",
                  command=self._recover).pack(side="left", padx=6)
        win.grab_set()

    def _confirm(self):
        r = self._sec.authenticate(self.var.get())
        if r == "empty":
            self.msg.config(text="请输入访问口令")
            return
        # real / duress 都“正常关闭窗口并进入”，界面动作完全一致；
        # 区别仅在 real 执行真实动作、duress 打开伪装 demo，全程不提示错误。
        self.win.destroy()
        if r == "real":
            self.on_real()
        else:
            self.on_duress()

    def _recover(self):
        self.win.destroy()
        RecoveryWindow(self.app, self.on_real, self.on_duress)


class RecoveryWindow:
    """遗忘找回：答对显示原验证码/改码并放行；答错静默进伪装 demo（不报错）。"""

    def __init__(self, app, on_real, on_duress):
        from us_stock_predictor import security
        self.app = app
        self.on_real = on_real
        self.on_duress = on_duress
        self._sec = security
        win = tk.Toplevel(app.win)
        self.win = win
        win.title("找回运行验证码")
        win.geometry("420x320")
        win.configure(bg="#f5f6f8")
        win.transient(app.win)
        try:
            win.iconbitmap(default=str(ROOT / "app.ico"))
        except Exception:
            pass
        tk.Label(win, text="🔑 找回运行验证码", font=("Microsoft YaHei", 14, "bold"),
                 bg="#f5f6f8", fg="#1f4e9c").pack(pady=(14, 4))
        self.body = tk.Frame(win, bg="#f5f6f8")
        self.body.pack(fill="both", expand=True, padx=20)
        win.grab_set()
        self._stage_question()

    def _clear(self):
        for w in self.body.winfo_children():
            w.destroy()

    def _stage_question(self):
        """密保问题验证。"""
        self._clear()
        b = self.body
        q = self._sec.security_question()
        tk.Label(b, text="请回答密保问题以找回验证码：", font=("Microsoft YaHei", 10),
                 bg="#f5f6f8").pack(anchor="w", pady=(4, 6))
        tk.Label(b, text=q, font=("Microsoft YaHei", 13, "bold"),
                 bg="#f5f6f8", fg="#1f4e9c").pack(anchor="w")
        self.ans_var = tk.StringVar()
        ent = tk.Entry(b, textvariable=self.ans_var, width=16,
                       font=("Microsoft YaHei", 12), justify="center")
        ent.pack(anchor="w", pady=8)
        ent.focus_set()
        ent.bind("<Return>", lambda _e: self._check_answer())
        self.ans_msg = tk.Label(b, text="", font=("Microsoft YaHei", 9),
                                bg="#f5f6f8", fg="#c0392b")
        self.ans_msg.pack(anchor="w")
        tk.Button(b, text="下一步", font=("Microsoft YaHei", 10, "bold"),
                  bg="#ef9444", fg="white", relief="flat", padx=18,
                  command=self._check_answer).pack(anchor="w", pady=6)

    def _check_answer(self):
        r = self._sec.authenticate_recovery(self.ans_var.get())
        if r == "empty":
            self.ans_msg.config(text="请输入答案")
            return
        if r == "recover_ok":
            self._stage_done()
        else:
            # 答案错误：不提示，静默进伪装 demo（与找回成功的关闭动作一致）
            self.win.destroy()
            self.on_duress()

    def _stage_done(self):
        """身份确认：显示原验证码，可保留或改新码，随后放行。"""
        self._clear()
        self.win.geometry("420x360")
        b = self.body
        cur = self._sec.current_code()
        tk.Label(b, text="✓ 身份已验证", font=("Microsoft YaHei", 11, "bold"),
                 bg="#f5f6f8", fg="#0f7b4f").pack(anchor="w", pady=4)
        tk.Label(b, text=f"当前运行验证码：{cur}",
                 font=("Microsoft YaHei", 12, "bold"), bg="#f5f6f8", fg="#1f4e9c").pack(anchor="w", pady=6)
        tk.Label(b, text="可保留原验证码，或设置一个新验证码：",
                 font=("Microsoft YaHei", 9), bg="#f5f6f8").pack(anchor="w")
        self.new_var = tk.StringVar()
        tk.Entry(b, textvariable=self.new_var, width=16, font=("Microsoft YaHei", 11),
                 show="*").pack(anchor="w", pady=4)
        self.done_msg = tk.Label(b, text="", font=("Microsoft YaHei", 9),
                                 bg="#f5f6f8", fg="#c0392b")
        self.done_msg.pack(anchor="w")
        row = tk.Frame(b, bg="#f5f6f8")
        row.pack(anchor="w", pady=8)
        tk.Button(row, text="保留原验证码并运行", font=("Microsoft YaHei", 10, "bold"),
                  bg="#3d9140", fg="white", relief="flat", padx=12,
                  command=lambda: self._finish(cur)).pack(side="left", padx=4)
        tk.Button(row, text="设为新验证码并运行", font=("Microsoft YaHei", 10),
                  bg="#1f4e9c", fg="white", relief="flat", padx=12,
                  command=self._set_new).pack(side="left", padx=4)

    def _set_new(self):
        new = self.new_var.get().strip()
        if not new:
            self.done_msg.config(text="请输入新验证码，或点“保留原验证码”")
            return
        try:
            self._sec.set_new_code(new)
        except Exception as e:
            self.done_msg.config(text=f"设置失败：{e!r}")
            return
        self._finish(new)

    def _finish(self, code):
        # 身份已验证（答对时已建立 90 分钟真会话），放行真实动作
        self._sec.verify_code(code)
        self.win.destroy()
        self.on_real()


class FundCenterWindow:
    """二次基金预测入口：查看报告 / 立即更新 / 基金模型池（全局一套）。"""

    def __init__(self, app: Launcher):
        self.app = app
        self.q = queue.Queue()
        self.win = tk.Toplevel()
        self.win.title("二次基金预测")
        self.win.geometry("520x360")
        self.win.configure(bg="#f5f6f8")
        self.win.transient(app.win)

        tk.Label(self.win, text="💰 二次基金预测", font=("Microsoft YaHei", 16, "bold"),
                 bg="#f5f6f8", anchor="w").pack(fill="x", padx=18, pady=(16, 4))
        tk.Label(self.win,
                 text="把每个策略组合的 kelly_conf5 净值当一只基金，用原模型对净值再做 walk-forward，\n"
                      "判断该策略当下是否可信。基金池与标的池使用各自的数据和模型配置。",
                 font=("Microsoft YaHei", 9), bg="#f5f6f8", fg="#666",
                 justify="left", anchor="w").pack(fill="x", padx=18)

        btns = tk.Frame(self.win, bg="#f5f6f8")
        btns.pack(fill="x", padx=18, pady=14)
        tk.Button(btns, text="📊 查看最新基金报告", font=("Microsoft YaHei", 11, "bold"),
                  bg="#1f4e9c", fg="white", relief="flat", height=2,
                  command=self.open_report).pack(fill="x", pady=4)
        self.update_btn = tk.Button(btns, text="🔄 立即更新（基于现有净值重算回测+报告）",
                                    font=("Microsoft YaHei", 11, "bold"), bg="#e67e22",
                                    fg="white", relief="flat", height=2,
                                    command=self.update_now)
        self.update_btn.pack(fill="x", pady=4)
        tk.Button(btns, text="🧩 基金模型池（全局一套勾选）", font=("Microsoft YaHei", 11, "bold"),
                  bg="#0f7b4f", fg="white", relief="flat", height=2,
                  command=self.open_pool).pack(fill="x", pady=4)

        self.hint = tk.Label(self.win, text="", font=("Microsoft YaHei", 9),
                             bg="#f5f6f8", fg="#555", wraplength=470, justify="left")
        self.hint.pack(fill="x", padx=18)
        self.win.after(200, self._drain)

    def open_report(self):
        from us_stock_predictor.fund_service import FUND_REPORT_ROOT
        root = FUND_REPORT_ROOT
        runs = sorted([d for d in root.iterdir()
                       if d.is_dir() and d.name[:8].isdigit() and (d / "index.html").exists()],
                      reverse=True) if root.exists() else []
        if runs:
            open_page((runs[0] / "index.html").as_uri())
            return
        p = root / "latest_fund.html"
        if p.exists():
            open_page(p.as_uri())
        else:
            self.hint.config(text="还没有基金报告，请先点“立即更新”。", fg="#c0392b")

    def open_pool(self):
        FundModelPoolWindow(self.app)

    def update_now(self):
        if getattr(self, "_running", False):
            return
        self._running = True
        self.update_btn.config(state="disabled", text="更新中…请稍候")
        self.hint.config(text="正在重算各基金回测并渲染报告…", fg="#888")
        threading.Thread(target=self._worker, daemon=True).start()

    def _worker(self):
        try:
            result = subprocess.run(cli_prefix("fund-update"), cwd=ROOT,
                                    env=dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1"),
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                    encoding="utf-8", errors="replace", creationflags=CREATE_NO_WINDOW)
            lines = result.stdout.splitlines()
            path = next((line.removeprefix("FUND_REPORT_PATH=") for line in reversed(lines)
                         if line.startswith("FUND_REPORT_PATH=")), "")
            if result.returncode == 0 and path:
                self.q.put(("ok", path))
            else:
                self.q.put(("err", "\n".join(lines[-2:]) or f"进程退出码 {result.returncode}"))
        except Exception as e:
            self.q.put(("err", repr(e)))

    def _drain(self):
        try:
            while True:
                tag, val = self.q.get_nowait()
                self._running = False
                self.update_btn.config(state="normal",
                                       text="🔄 立即更新（基于现有净值重算回测+报告）")
                if tag == "ok":
                    self.hint.config(text=f"✓ 已更新：{val}", fg="#0f7b4f")
                    self.app._echo("基金二次预测已更新。")
                else:
                    self.hint.config(text="更新失败：" + val, fg="#c0392b")
        except queue.Empty:
            pass
        if self.win.winfo_exists():
            self.win.after(250, self._drain)


class FundModelPoolWindow:
    """基金模型池：全局一套勾选，写 fund_config.json，不碰股票 config。"""

    def __init__(self, app: Launcher):
        self.app = app
        self.q = queue.Queue()
        self.win = tk.Toplevel()
        self.win.title("基金模型池（全局一套）")
        self.win.geometry("620x600")
        self.win.configure(bg="#f5f6f8")
        self.vars = {}

        head = tk.Frame(self.win, bg="#f5f6f8")
        head.pack(fill="x", padx=14, pady=10)
        tk.Label(head, text="🧩 基金模型池 · 全局一套（所有基金共用）",
                 font=("Microsoft YaHei", 13, "bold"), bg="#f5f6f8",
                 anchor="w").pack(side="left")
        quick = tk.Frame(self.win, bg="#f5f6f8")
        quick.pack(fill="x", padx=14)
        tk.Button(quick, text="全选", font=("Microsoft YaHei", 9), relief="flat",
                  command=lambda: self._set_all(True)).pack(side="left")
        tk.Button(quick, text="全不选", font=("Microsoft YaHei", 9), relief="flat",
                  command=lambda: self._set_all(False)).pack(side="left", padx=6)
        tk.Button(quick, text="恢复默认", font=("Microsoft YaHei", 9), relief="flat",
                  command=self._reset_default).pack(side="left")

        scroll = make_scrollable(self.win)
        self.box = scroll[0]
        self.loading = tk.Label(self.box, text="正在加载…", bg="#fff", font=("Microsoft YaHei", 10))
        self.loading.pack(pady=20)
        self.count = tk.Label(self.win, text="", font=("Microsoft YaHei", 9, "bold"),
                              bg="#f5f6f8", fg="#8a5a00")
        self.count.pack(fill="x", padx=14, pady=(6, 0))
        btns = tk.Frame(self.win, bg="#f5f6f8")
        btns.pack(fill="x", padx=14, pady=8)
        tk.Button(btns, text="保存基金启用集", font=("Microsoft YaHei", 10, "bold"),
                  bg="#0f7b4f", fg="white", relief="flat", command=self._save).pack(side="left")
        tk.Button(btns, text="取消", font=("Microsoft YaHei", 10),
                  bg="#90a4ae", fg="white", relief="flat",
                  command=self.win.destroy).pack(side="left", padx=8)
        threading.Thread(target=self._load, daemon=True).start()
        self.win.after(200, self._drain)

    def _load(self):
        try:
            from us_stock_predictor import model_registry as R
            from us_stock_predictor import fund_pool as FP
            cat = R.catalog(force_reload=True)
            order = R.catalog_order(cat)
            en = set(FP.current_enabled())
            self.q.put(("data", cat, order, en))
        except Exception as e:
            self.q.put(("err", repr(e)))

    def _build(self, cat, order, en):
        self.loading.destroy()
        self.cat, self.order = cat, order
        for mid in order:
            sp = cat[mid]
            var = tk.BooleanVar(value=mid in en)
            self.vars[mid] = var
            row = tk.Frame(self.box, bg="#ffffff")
            row.pack(fill="x", padx=10, pady=5)
            tk.Checkbutton(row, variable=var, bg="#ffffff",
                           command=self._update_count).pack(side="left", anchor="n")
            txt = tk.Frame(row, bg="#ffffff")
            txt.pack(side="left", fill="x", expand=True)
            tk.Label(txt, text=f"{sp.get('name', mid)}（{mid}）",
                     font=("Microsoft YaHei", 10, "bold"), bg="#ffffff",
                     anchor="w").pack(side="left")
            if sp.get("desc"):
                tk.Label(txt, text=sp["desc"], font=("Microsoft YaHei", 8),
                         bg="#ffffff", fg="#666", anchor="w", justify="left",
                         wraplength=480).pack(fill="x")
        self._update_count()

    def _set_all(self, val):
        for v in self.vars.values():
            v.set(val)
        self._update_count()

    def _reset_default(self):
        for mid, v in self.vars.items():
            v.set(bool(self.cat.get(mid, {}).get("default_enabled", True)))
        self._update_count()

    def _update_count(self):
        n = sum(1 for v in self.vars.values() if v.get())
        self.count.config(text=f"基金启用 {n} / 模型池共 {len(self.vars)} 个")

    def _save(self):
        ids = [m for m in self.order if self.vars[m].get()]
        if not ids:
            messagebox.showwarning("无法保存", "至少保留 1 个模型。", parent=self.win)
            return
        threading.Thread(target=self._do_save, args=(ids,), daemon=True).start()

    def _do_save(self, ids):
        try:
            from us_stock_predictor import fund_pool as FP
            ok, msg = FP.set_enabled(ids)
            self.q.put(("saved", ok, msg))
        except Exception as e:
            self.q.put(("saved", False, repr(e)))

    def _drain(self):
        try:
            while True:
                tag, *rest = self.q.get_nowait()
                if tag == "data":
                    self._build(rest[0], rest[1], rest[2])
                elif tag == "err":
                    self.loading.config(text="加载失败：" + rest[0], fg="#c0392b")
                elif tag == "saved":
                    ok, msg = rest
                    if ok:
                        self.app._echo(msg)
                        self.win.destroy()
                    else:
                        messagebox.showwarning("保存失败", msg, parent=self.win)
        except queue.Empty:
            pass
        if self.win.winfo_exists():
            self.win.after(250, self._drain)


def main():
    win = tk.Tk()
    Launcher(win)
    win.mainloop()


def _main() -> None:
    """入口：子进程分发优先，否则启动图形界面。"""
    force_utf8()
    ensure_runtime_files()
    run_dispatch()
    hide_console()
    main()


if __name__ == "__main__":
    _main()
