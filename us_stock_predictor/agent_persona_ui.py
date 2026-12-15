# -*- coding: utf-8 -*-
"""助手身份设置：预设身份、系统提示词、工具权限。"""
from __future__ import annotations

import tkinter as tk

from . import agent_client, agent_store, agent_tools

BG = "#f5f6f8"
CARD = "#ffffff"
PRIMARY = "#17458f"
MUTED = "#666666"
LINE = "#dfe3e8"
FONT = ("Microsoft YaHei", 10)
FONT_B = ("Microsoft YaHei", 10, "bold")
FONT_T = ("Microsoft YaHei", 13, "bold")
FONT_S = ("Microsoft YaHei", 9)


class PersonaWindow:
    """app 需提供 .win 与 .root。"""

    def __init__(self, app):
        self.app = app
        self.root = app.root
        self.win = tk.Toplevel(app.win)
        self.win.title("助手身份 · 提示词与工具权限")
        self.win.geometry("960x700")
        self.win.minsize(860, 600)
        self.win.configure(bg=BG)
        try:
            self.win.iconbitmap(default=str(self.root / "app.ico"))
        except Exception:
            pass

        self.settings = agent_store.load_settings(self.root)
        self.current_pid = self.settings.get("persona_id", "research")

        head = tk.Frame(self.win, bg=BG)
        head.pack(fill="x", padx=16, pady=(12, 4))
        tk.Label(head, text="助手身份", font=FONT_T, bg=BG).pack(side="left")
        tk.Label(head, text="  决定 Agent 以什么角色说话、能碰哪些功能",
                 font=FONT_S, bg=BG, fg=MUTED).pack(side="left")

        body = tk.Frame(self.win, bg=BG)
        body.pack(fill="both", expand=True, padx=16, pady=(4, 8))
        body.columnconfigure(0, weight=0)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)

        # ---------- 左：预设
        left = tk.Frame(body, bg=CARD, highlightbackground=LINE, highlightthickness=1, width=250)
        left.grid(row=0, column=0, sticky="ns", padx=(0, 12))
        left.grid_propagate(False)
        tk.Label(left, text="预设身份", font=FONT_B, bg=CARD, anchor="w").pack(
            fill="x", padx=12, pady=(10, 6))
        self.listbox = tk.Listbox(left, font=FONT, relief="flat", activestyle="none",
                                  highlightthickness=0, selectbackground="#dbe6f5",
                                  selectforeground="#111", bg=CARD)
        self.listbox.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        self.listbox.bind("<<ListboxSelect>>", self._on_pick)
        for p in agent_store.PERSONAS:
            self.listbox.insert("end", p["name"])
        for i, p in enumerate(agent_store.PERSONAS):
            if p["id"] == self.current_pid:
                self.listbox.selection_set(i)

        # ---------- 右：提示词与开关
        right = tk.Frame(body, bg=CARD, highlightbackground=LINE, highlightthickness=1)
        right.grid(row=0, column=1, sticky="nsew")
        right.rowconfigure(2, weight=1)
        right.columnconfigure(0, weight=1)

        top = tk.Frame(right, bg=CARD)
        top.grid(row=0, column=0, sticky="ew", padx=14, pady=(12, 2))
        self.lb_desc = tk.Label(top, text="", font=FONT_S, bg=CARD, fg=MUTED, anchor="w",
                                wraplength=620, justify="left")
        self.lb_desc.pack(fill="x")

        tk.Label(right, text="系统提示词（发给模型的开场设定，可直接改）", font=FONT_B,
                 bg=CARD, anchor="w").grid(row=1, column=0, sticky="ew", padx=14, pady=(8, 2))

        tw = tk.Frame(right, bg=CARD)
        tw.grid(row=2, column=0, sticky="nsew", padx=14)
        tw.rowconfigure(0, weight=1)
        tw.columnconfigure(0, weight=1)
        self.prompt = tk.Text(tw, font=FONT, wrap="word", relief="solid", bd=1,
                              padx=10, pady=8, height=12)
        sb = tk.Scrollbar(tw, orient="vertical", command=self.prompt.yview)
        self.prompt.configure(yscrollcommand=sb.set)
        self.prompt.grid(row=0, column=0, sticky="nsew")
        sb.grid(row=0, column=1, sticky="ns")

        opts = tk.Frame(right, bg=CARD)
        opts.grid(row=3, column=0, sticky="ew", padx=14, pady=(10, 2))
        self.var_tools = tk.BooleanVar(value=bool(self.settings.get("use_tools", True)))
        tk.Checkbutton(opts, text="允许 Agent 调用本地工具（读数据、跑统计）",
                       variable=self.var_tools, font=FONT_S, bg=CARD,
                       command=self._sync_tool_state).pack(anchor="w")
        self.var_confirm = tk.BooleanVar(value=bool(self.settings.get("confirm_writes", True)))
        self.chk_confirm = tk.Checkbutton(
            opts, text="写操作（改配置、增删标的）执行前先问我", variable=self.var_confirm,
            font=FONT_S, bg=CARD)
        self.chk_confirm.pack(anchor="w")
        tk.Label(opts, text="关掉确认后 Agent 可以不经询问直接改配置，不建议这么设。",
                 font=("Microsoft YaHei", 8), bg=CARD, fg="#b02a2a").pack(anchor="w", padx=(20, 0))

        nums = tk.Frame(right, bg=CARD)
        nums.grid(row=4, column=0, sticky="ew", padx=14, pady=(6, 2))
        tk.Label(nums, text="单次提问最多工具轮次", font=FONT_S, bg=CARD).pack(side="left")
        self.e_rounds = tk.Entry(nums, font=FONT_S, width=5, relief="solid", bd=1)
        self.e_rounds.insert(0, str(self.settings.get("max_rounds", 6)))
        self.e_rounds.pack(side="left", padx=(6, 18))
        tk.Label(nums, text="对话携带历史条数", font=FONT_S, bg=CARD).pack(side="left")
        self.e_hist = tk.Entry(nums, font=FONT_S, width=5, relief="solid", bd=1)
        self.e_hist.insert(0, str(self.settings.get("history_limit", 20)))
        self.e_hist.pack(side="left", padx=(6, 0))

        btns = tk.Frame(right, bg=CARD)
        btns.grid(row=5, column=0, sticky="ew", padx=14, pady=(10, 4))
        tk.Button(btns, text="保存", font=FONT_B, bg=PRIMARY, fg="white", relief="flat",
                  padx=18, pady=5, cursor="hand2", command=self._save).pack(side="left")
        tk.Button(btns, text="恢复该身份默认提示词", font=FONT_S, bg="#eef2f7", fg=PRIMARY,
                  relief="flat", padx=12, pady=5, cursor="hand2",
                  command=self._reset_prompt).pack(side="left", padx=(8, 0))
        tk.Button(btns, text="预览最终提示词", font=FONT_S, bg="#eef2f7", fg="#333",
                  relief="flat", padx=12, pady=5, cursor="hand2",
                  command=self._preview).pack(side="left", padx=(8, 0))

        self.status = tk.Label(right, text="", font=FONT_S, bg=CARD, fg=MUTED,
                               anchor="w", wraplength=640, justify="left")
        self.status.grid(row=6, column=0, sticky="ew", padx=14, pady=(0, 10))

        self._fill(self.current_pid)
        self._sync_tool_state()

    # ------------------------------------------------------------
    def _persona(self, pid):
        return agent_store.PERSONA_BY_ID.get(pid) or agent_store.PERSONAS[0]

    def _on_pick(self, _evt=None):
        sel = self.listbox.curselection()
        if not sel:
            return
        pid = agent_store.PERSONAS[sel[0]]["id"]
        if pid != self.current_pid and self.prompt.get("1.0", "end").strip():
            saved = agent_store.load_settings(self.root)
            if saved.get("persona_id") == self.current_pid:
                self.status.config(text="切换身份会替换提示词，改了记得先保存。")
        self.current_pid = pid
        self._fill(pid)

    def _fill(self, pid):
        p = self._persona(pid)
        self.lb_desc.config(text=f"{p['name']}：{p['desc']}")
        self.prompt.delete("1.0", "end")
        settings = agent_store.load_settings(self.root)
        if settings.get("persona_id") == pid and settings.get("system_prompt"):
            text = settings["system_prompt"]
        else:
            text = p["prompt"]
        self.prompt.insert("1.0", text)

    def _reset_prompt(self):
        p = self._persona(self.current_pid)
        self.prompt.delete("1.0", "end")
        self.prompt.insert("1.0", p["prompt"])
        self.status.config(text=f"已恢复「{p['name']}」的默认提示词，记得点保存。")

    def _sync_tool_state(self):
        if self.var_tools.get():
            self.chk_confirm.config(state="normal")
        else:
            self.chk_confirm.config(state="disabled")

    def _collect(self) -> dict:
        try:
            rounds = max(1, min(20, int(self.e_rounds.get() or 6)))
        except ValueError:
            rounds = 6
        try:
            hist = max(4, min(60, int(self.e_hist.get() or 20)))
        except ValueError:
            hist = 20
        return {
            "persona_id": self.current_pid,
            "system_prompt": self.prompt.get("1.0", "end").strip(),
            "use_tools": bool(self.var_tools.get()),
            "confirm_writes": bool(self.var_confirm.get()),
            "max_rounds": rounds,
            "history_limit": hist,
        }

    def _save(self):
        s = self._collect()
        if not s["system_prompt"]:
            self.status.config(text="提示词不能为空。")
            return
        agent_store.save_settings(self.root, s)
        self.status.config(text=f"已保存（身份：{self._persona(self.current_pid)['name']}）。新对话生效。")

    def _preview(self):
        s = self._collect()
        full = agent_client.build_system_prompt(self.root, s["system_prompt"])
        w = tk.Toplevel(self.win)
        w.title("最终提示词预览")
        w.geometry("760x620")
        w.configure(bg=BG)
        tk.Label(w, text="下面是实际发给模型的内容（身份提示词 + 当前研究状态）",
                 font=FONT_S, bg=BG, fg=MUTED).pack(anchor="w", padx=12, pady=(10, 4))
        txt = tk.Text(w, font=FONT, wrap="word", padx=10, pady=8)
        txt.pack(fill="both", expand=True, padx=12, pady=(0, 8))
        txt.insert("1.0", full)
        txt.configure(state="disabled")

        tools_txt = "\n\n【可用工具】\n" + agent_tools.catalog_text() if s["use_tools"] else "\n\n【工具已关闭】"
        txt.configure(state="normal")
        txt.insert("end", tools_txt)
        txt.configure(state="disabled")
        tk.Label(w, text=f"共 {len(tools_txt)} 字符的工具说明，写操作确认："
                         f"{'开启' if s['confirm_writes'] else '关闭'}",
                 font=FONT_S, bg=BG, fg=MUTED).pack(anchor="w", padx=12, pady=(0, 8))