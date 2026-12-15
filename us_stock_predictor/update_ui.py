# -*- coding: utf-8 -*-
"""版本更新检查窗口。

设计取向：软件本体离线运行，这里是一次**由用户发起**的联网动作。
- 只读取 GitHub 公开的 Release 元信息，不上传任何本地内容
- 超时 3 秒，失败给出可读原因，不影响主界面
- 「启动时自动检查」默认关闭，勾选后每 check_interval_days 天查一次
"""
from __future__ import annotations

import json
import threading
import tkinter as tk
import webbrowser

from . import update_check as uc
from .config import CONFIG_PATH

BG = "#f5f6f8"
CARD = "#ffffff"
PRIMARY = "#17458f"
MUTED = "#666666"
OK = "#2f8f5b"
WARN = "#b06a00"
LINE = "#dfe3e8"
FONT = ("Microsoft YaHei", 10)
FONT_B = ("Microsoft YaHei", 10, "bold")
FONT_T = ("Microsoft YaHei", 13, "bold")
FONT_S = ("Microsoft YaHei", 9)


def _read_raw_config() -> dict:
    """读用户 config.json 原始内容；不存在或损坏时返回空 dict。

    这里刻意不用 load_config()：那会合并默认值，写回时把大量默认项
    落进用户文件，属于污染。
    """
    try:
        return json.loads(CONFIG_PATH.read_text(encoding="utf-8-sig"))
    except Exception:
        return {}


def _write_update_flag(key: str, value) -> None:
    """只改 config.update.<key>，其余字段原样保留。"""
    data = _read_raw_config()
    if not data:
        return
    up = data.setdefault("update", {})
    up[key] = value
    try:
        CONFIG_PATH.write_text(
            json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8"
        )
    except Exception:
        pass


class UpdateWindow:
    """app 需提供 .win 与 .root。"""

    def __init__(self, app):
        self.app = app
        self.root = app.root
        self.win = tk.Toplevel(app.win)
        self.win.title("检查更新")
        self.win.geometry("560x430")
        self.win.minsize(520, 400)
        self.win.configure(bg=BG)
        self.win.transient(app.win)
        try:
            self.win.iconbitmap(default=str(self.root / "app.ico"))
        except Exception:
            pass

        self._busy = False
        self._url = uc.RELEASE_PAGE
        self._build()

        # 用户开了「启动时自动检查」且到了间隔，进窗口即查一次
        cfg = _read_raw_config()
        if uc.should_check_on_start(cfg):
            self.win.after(200, self.do_check)

    # ---------------- 界面
    def _build(self):
        head = tk.Frame(self.win, bg=BG)
        head.pack(fill="x", padx=16, pady=(12, 6))
        tk.Label(head, text="版本更新", font=FONT_T, bg=BG).pack(side="left")
        tk.Label(head, text="  仅在你点击时联网查询", font=FONT_S,
                 bg=BG, fg=MUTED).pack(side="left")

        card = tk.Frame(self.win, bg=CARD, highlightbackground=LINE,
                        highlightthickness=1)
        card.pack(fill="x", padx=16, pady=(0, 8))

        row = tk.Frame(card, bg=CARD)
        row.pack(fill="x", padx=14, pady=(12, 4))
        tk.Label(row, text="当前版本", font=FONT, bg=CARD, fg=MUTED).pack(side="left")
        tk.Label(row, text=f"v{uc.current_version()}", font=FONT_B,
                 bg=CARD, fg=PRIMARY).pack(side="left", padx=(10, 0))

        self.result = tk.Label(card, text="尚未检查", font=FONT_B, bg=CARD,
                               anchor="w", justify="left", wraplength=500)
        self.result.pack(fill="x", padx=14, pady=(6, 4))

        self.detail = tk.Label(card, text="", font=FONT_S, bg=CARD, fg=MUTED,
                               anchor="w", justify="left", wraplength=500)
        self.detail.pack(fill="x", padx=14, pady=(0, 10))

        btns = tk.Frame(self.win, bg=BG)
        btns.pack(fill="x", padx=16)
        self.check_btn = tk.Button(btns, text="立即检查", font=FONT_B,
                                   bg=PRIMARY, fg="white", relief="flat",
                                   padx=16, pady=6, command=self.do_check,
                                   cursor="hand2")
        self.check_btn.pack(side="left")
        self.dl_btn = tk.Button(btns, text="打开发布页", font=FONT,
                                bg=CARD, fg=PRIMARY, relief="flat",
                                highlightbackground=LINE, highlightthickness=1,
                                padx=14, pady=6, command=self._open_release,
                                cursor="hand2")
        self.dl_btn.pack(side="left", padx=(8, 0))

        self.auto = tk.BooleanVar(value=bool(
            (_read_raw_config().get("update") or {}).get("check_on_start")))
        tk.Checkbutton(
            self.win, text="启动时自动检查（默认关闭；开启后每 7 天最多查一次）",
            variable=self.auto, font=FONT_S, bg=BG, fg=MUTED,
            activebackground=BG, selectcolor=CARD, anchor="w",
            command=self._toggle_auto,
        ).pack(fill="x", padx=16, pady=(12, 2))

        note = tk.Frame(self.win, bg=BG)
        note.pack(fill="both", expand=True, padx=16, pady=(2, 10))
        tk.Label(
            note,
            text=("说明：此处只查询 GitHub 上公开的版本号，不发送任何本机数据。\n"
                  "下载新版后，先退出程序，再用新 exe 覆盖旧文件；\n"
                  "你的 config.json、已导入行情、API Key、历史报告都不会被改动。"),
            font=FONT_S, bg=BG, fg=MUTED, justify="left", anchor="w",
            wraplength=500,
        ).pack(fill="x")

    # ---------------- 动作
    def _toggle_auto(self):
        _write_update_flag("check_on_start", bool(self.auto.get()))

    def _open_release(self):
        try:
            webbrowser.open(self._url or uc.RELEASE_PAGE)
        except Exception:
            pass

    def do_check(self):
        if self._busy:
            return
        self._busy = True
        self.check_btn.config(state="disabled", text="检查中…")
        self.result.config(text="正在连接 GitHub…", fg=MUTED)
        self.detail.config(text="")
        threading.Thread(target=self._worker, daemon=True).start()

    def _worker(self):
        try:
            res = uc.check()
        except Exception as e:  # 理论上 check() 不抛，兜底
            res = {"status": "error", "current": uc.current_version(),
                   "error": str(e), "url": uc.RELEASE_PAGE}
        try:
            self.win.after(0, lambda: self._render(res))
        except Exception:
            pass

    def _render(self, res):
        self._busy = False
        try:
            self.check_btn.config(state="normal", text="立即检查")
        except Exception:
            return

        status = res.get("status")
        self._url = res.get("url") or uc.RELEASE_PAGE

        if status == "update":
            self.result.config(text=f"发现新版本：{res['latest']}", fg=OK)
            pub = res.get("published") or ""
            lines = []
            if pub:
                lines.append(f"发布时间：{pub}")
            notes = (res.get("notes") or "").strip()
            if notes:
                lines.append(notes.splitlines()[0][:120])
            lines.append("下载后退出程序，用新 exe 覆盖旧文件即可，数据不会丢。")
            self.detail.config(text="\n".join(lines), fg=MUTED)
            # 记录已提示，避免启动时反复弹同一条
            _write_update_flag("skipped_version", res["latest"])
        elif status == "latest":
            self.result.config(text=f"已是最新版本（v{res['current']}）", fg=OK)
            self.detail.config(
                text=f"远端最新：{res.get('latest') or '—'}", fg=MUTED)
        else:
            self.result.config(text="检查失败", fg=WARN)
            self.detail.config(
                text=f"{res.get('error') or '未知错误'}\n"
                     "软件本身不受影响，可稍后重试，或直接打开 GitHub 发布页查看。",
                fg=MUTED)