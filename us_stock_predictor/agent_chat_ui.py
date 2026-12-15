# -*- coding: utf-8 -*-
"""Agent 聊天窗口：按助手身份对话，可调用本地工具。"""
from __future__ import annotations

import queue
import threading
import tkinter as tk
from tkinter import messagebox, ttk

from . import agent_client, agent_store

BG = "#f5f6f8"
CARD = "#ffffff"
PRIMARY = "#17458f"
MUTED = "#666666"
LINE = "#dfe3e8"
FONT = ("Microsoft YaHei", 10)
FONT_B = ("Microsoft YaHei", 10, "bold")
FONT_T = ("Microsoft YaHei", 13, "bold")
FONT_S = ("Microsoft YaHei", 9)


class AgentChat:
    """对话窗口。app 需提供 .win（父窗口）与 .root（数据目录）。"""

    def __init__(self, app):
        self.app = app
        self.root = app.root
        self.win = tk.Toplevel(app.win)
        self.win.title("Agent 聊天 · 因坊")
        self.win.geometry("880x780")
        self.win.minsize(720, 580)
        self.win.configure(bg=BG)
        try:
            self.win.iconbitmap(default=str(self.root / "app.ico"))
        except Exception:
            pass

        self.history: list[dict] = []
        self.items: list[dict] = []
        self.current_id = ""
        self.busy = False
        self._stop = threading.Event()
        self.q: queue.Queue = queue.Queue()
        self._confirm_event = threading.Event()
        self._confirm_answer = False

        self.win.columnconfigure(0, weight=1)
        self.win.rowconfigure(1, weight=1)

        # ---------------- 顶栏
        top = tk.Frame(self.win, bg=BG)
        top.grid(row=0, column=0, sticky="ew", padx=14, pady=(10, 6))
        tk.Label(top, text="Agent 聊天", font=FONT_T, bg=BG).pack(side="left")

        self.var_model = tk.StringVar()
        self.cmb = ttk.Combobox(top, textvariable=self.var_model, state="readonly",
                                font=FONT, width=24)
        self.cmb.pack(side="left", padx=(12, 0))
        self.cmb.bind("<<ComboboxSelected>>", self._on_pick)

        self.b_persona = tk.Button(top, text="身份", font=FONT_S, bg="#eef2f7", fg=PRIMARY,
                                   relief="flat", padx=10, pady=3, cursor="hand2",
                                   command=self._open_persona)
        self.b_persona.pack(side="left", padx=(8, 0))
        tk.Button(top, text="模型管理", font=FONT_S, bg="#eef2f7", fg=PRIMARY, relief="flat",
                  padx=10, pady=3, cursor="hand2",
                  command=self._open_models).pack(side="left", padx=(6, 0))
        tk.Button(top, text="新对话", font=FONT_S, bg="#eef2f7", fg="#333", relief="flat",
                  padx=10, pady=3, cursor="hand2",
                  command=self._new_chat).pack(side="left", padx=(6, 0))

        # ---------------- 消息区
        wrap = tk.Frame(self.win, bg=CARD, highlightbackground=LINE, highlightthickness=1)
        wrap.grid(row=1, column=0, sticky="nsew", padx=14, pady=(0, 8))
        wrap.rowconfigure(0, weight=1)
        wrap.columnconfigure(0, weight=1)
        self.txt = tk.Text(wrap, bg=CARD, relief="flat", wrap="word", font=FONT,
                           height=10, padx=12, pady=10, spacing1=2, spacing3=6,
                           state="disabled", cursor="arrow")
        vsb = tk.Scrollbar(wrap, orient="vertical", command=self.txt.yview)
        self.txt.configure(yscrollcommand=vsb.set)
        self.txt.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        self.txt.tag_config("who_user", foreground=PRIMARY, font=FONT_B, spacing1=10)
        self.txt.tag_config("who_bot", foreground="#2a7a3b", font=FONT_B, spacing1=10)
        self.txt.tag_config("body", foreground="#222222", lmargin1=2, lmargin2=2)
        self.txt.tag_config("meta", foreground="#999999", font=("Microsoft YaHei", 8))
        self.txt.tag_config("tool", foreground="#7a5c00", font=("Microsoft YaHei", 8),
                            lmargin1=14, lmargin2=14)
        self.txt.tag_config("err", foreground="#b02a2a", font=FONT)

        # ---------------- 输入区
        bottom = tk.Frame(self.win, bg=BG)
        bottom.grid(row=2, column=0, sticky="ew", padx=14, pady=(0, 4))
        bottom.columnconfigure(0, weight=1)
        self.entry = tk.Text(bottom, height=3, font=FONT, relief="solid", bd=1,
                             wrap="word", padx=8, pady=6)
        self.entry.grid(row=0, column=0, sticky="ew")
        self.entry.bind("<Control-Return>", lambda e: (self._send(), "break")[1])
        self.entry.bind("<Return>", self._on_return)

        side = tk.Frame(bottom, bg=BG)
        side.grid(row=0, column=1, sticky="ns", padx=(8, 0))
        self.b_send = tk.Button(side, text="发送", font=FONT_B, bg=PRIMARY, fg="white",
                                relief="flat", width=7, pady=9, cursor="hand2",
                                command=self._send)
        self.b_send.pack(fill="x")
        self.b_stop = tk.Button(side, text="停止", font=FONT_S, bg="#fdeaea", fg="#b02a2a",
                                relief="flat", width=7, pady=3, cursor="hand2",
                                command=self._cancel)

        # ---------------- 状态栏
        self.status = tk.Label(self.win, text="", font=FONT_S, bg=BG, fg=MUTED,
                               anchor="w", wraplength=820, justify="left")
        self.status.grid(row=3, column=0, sticky="ew", padx=14)
        tk.Label(self.win,
                 text="工具读取的是本机数据；写操作会先征得你同意。内容由大模型生成，"
                      "可能出错，不构成投资建议。",
                 font=("Microsoft YaHei", 8), bg=BG, fg="#999").grid(
            row=4, column=0, sticky="ew", padx=14, pady=(0, 8))

        self.win.protocol("WM_DELETE_WINDOW", self._close)
        self._refresh_persona_label()
        self._reload_models()
        self.win.after(80, self._poll)

    # ------------------------------------------------------------ 身份与模型
    def _refresh_persona_label(self):
        s = agent_store.load_settings(self.root)
        p = agent_store.PERSONA_BY_ID.get(s.get("persona_id"), {})
        name = p.get("name", "研究助手")
        self.b_persona.config(text=f"身份 · {name}")
        self._use_tools = bool(s.get("use_tools", True))
        self._confirm_writes = bool(s.get("confirm_writes", True))
        self._max_rounds = int(s.get("max_rounds", 6) or 6)
        self._hist_limit = int(s.get("history_limit", 20) or 20)

    def _reload_models(self):
        data = agent_store.load(self.root)
        self.items = data["items"]
        names = [f"{it.get('name','')} · {it.get('model','')}" for it in self.items]
        self.cmb["values"] = names
        if not names:
            self.var_model.set("")
            self._say("no_model")
            return
        default_id = data.get("default_id", "")
        idx = 0
        for i, it in enumerate(self.items):
            if it.get("id") == default_id:
                idx = i
                break
        self.cmb.current(idx)
        self.current_id = self.items[idx].get("id", "")
        if not self.history:
            self._say("hello")

    def _on_pick(self, _evt=None):
        i = self.cmb.current()
        if 0 <= i < len(self.items):
            it = self.items[i]
            self.current_id = it.get("id", "")
            self.status.config(text=f"当前模型：{it.get('name','')} · {it.get('model','')}")

    def _current(self) -> dict | None:
        for it in self.items:
            if it.get("id") == self.current_id:
                return it
        return self.items[0] if self.items else None

    # ------------------------------------------------------------ 渲染
    def _write(self, text: str, *tags):
        self.txt.configure(state="normal")
        self.txt.insert("end", text, tags or ("body",))
        self.txt.see("end")
        self.txt.configure(state="disabled")

    def _say(self, kind: str):
        if kind == "no_model":
            self._write("还没有配置任何模型。\n", "who_bot")
            self._write("点右上角「模型管理」新增一个接入（DeepSeek、豆包、通义、OpenAI 等都可，"
                        "也支持自定义地址），填好地址、模型名和 API Key 并保存后，"
                        "就能在左侧下拉里选到。\n", "body")
            self.status.config(text="尚未配置模型接入")
        elif kind == "hello":
            it = self._current()
            s = agent_store.load_settings(self.root)
            p = agent_store.PERSONA_BY_ID.get(s.get("persona_id"), {})
            tools_on = "可调用工具" if s.get("use_tools") else "工具已关闭"
            self._write(f"当前身份：{p.get('name','研究助手')}（{tools_on}）\n", "who_bot")
            self._write("可以直接问，比如：\n"
                        "· 帮我看看现在的标的池和数据质量有没有问题\n"
                        "· 我的组合最近表现怎么样，最该改哪一块\n"
                        "· 动量类和反转类因子，在我这种持仓周期上哪个更可靠？\n", "body")
            if it:
                self.status.config(text=f"当前模型：{it.get('name','')} · {it.get('model','')}")

    def _new_chat(self):
        if self.busy:
            self.status.config(text="请先停止当前回复")
            return
        self.history.clear()
        self.txt.configure(state="normal")
        self.txt.delete("1.0", "end")
        self.txt.configure(state="disabled")
        self._say("hello" if self.items else "no_model")

    # ------------------------------------------------------------ 发送
    def _on_return(self, evt):
        if evt.state & 0x0004:
            self._send()
            return "break"
        return None

    def _send(self):
        if self.busy:
            return
        text = self.entry.get("1.0", "end").strip()
        if not text:
            return
        item = self._current()
        if not item:
            self._say("no_model")
            return
        if not agent_store.ready(item):
            self.status.config(text="该接入还没填 API Key 或地址不完整，点「模型管理」补全后再试。")
            return
        self.entry.delete("1.0", "end")
        self.history.append({"role": "user", "content": text})
        self._write("你\n", "who_user")
        self._write(text + "\n", "body")

        self.busy = True
        self._stop.clear()
        self.b_send.config(state="disabled")
        self.b_stop.pack(fill="x", pady=(6, 0))
        self.status.config(text="正在思考…")

        settings = agent_store.load_settings(self.root)
        system = agent_client.build_system_prompt(self.root, settings.get("system_prompt"))
        messages = [{"role": "system", "content": system}] + self.history[-self._hist_limit:]

        run_item = dict(item)
        run_item["_root"] = str(self.root)
        allow_tools = bool(settings.get("use_tools", True))
        max_rounds = int(settings.get("max_rounds", 6) or 6)
        confirm_writes = bool(settings.get("confirm_writes", True))

        def confirm_cb(name, prev):
            if not confirm_writes:
                return True
            self._confirm_event.clear()
            self.q.put(("confirm", (name, prev)))
            self._confirm_event.wait(timeout=180)
            return self._confirm_answer

        def on_event(kind, payload):
            self.q.put(("event", (kind, payload)))

        def work():
            try:
                full = agent_client.chat_with_tools_stream(
                    run_item, messages,
                    on_delta=lambda s: self.q.put(("delta", s)),
                    on_event=on_event,
                    confirm=confirm_cb,
                    stop=self._stop.is_set,
                    max_rounds=max_rounds,
                    allow_tools=allow_tools)
                self.q.put(("done", full))
            except RuntimeError as e:
                self.q.put(("error", str(e)))
            except Exception as e:
                self.q.put(("error", f"{type(e).__name__}: {e}"))

        threading.Thread(target=work, daemon=True).start()

    def _finish(self):
        self.busy = False
        self.b_send.config(state="normal")
        self.b_stop.pack_forget()

    def _cancel(self):
        self._stop.set()
        self._confirm_answer = False
        self._confirm_event.set()
        self.status.config(text="已停止。")

    def _poll(self):
        try:
            while True:
                kind, val = self.q.get_nowait()
                if kind == "delta":
                    self._write(val, "body")
                elif kind == "event":
                    self._render_event(*val)
                elif kind == "confirm":
                    name, prev = val
                    self.status.config(text="等待你确认写操作…")
                    ans = messagebox.askyesno(
                        "Agent 请求修改", f"Agent 想执行一次写操作：\n\n{prev}\n\n允许吗？",
                        parent=self.win)
                    self._confirm_answer = bool(ans)
                    self._write(f"   {'已允许' if ans else '已拒绝'}：{prev}\n", "tool")
                    self._confirm_event.set()
                elif kind == "done":
                    val = (val or "").strip()
                    if val:
                        self.history.append({"role": "assistant", "content": val})
                        self._write("\n", "body")
                    else:
                        self._write("（模型没有返回内容）\n", "meta")
                    self._finish()
                    self.status.config(text="完成")
                elif kind == "error":
                    self._write(f"\n[出错] {val}\n", "err")
                    if self.history and self.history[-1]["role"] == "user":
                        self.history.pop()
                    self._finish()
                    self.status.config(text="调用失败，可点「模型管理」检查地址与 Key")
        except queue.Empty:
            pass
        except Exception:
            pass
        try:
            self.win.after(60, self._poll)
        except Exception:
            pass

    def _render_event(self, kind, payload):
        if kind == "tool_call":
            name = payload.get("name", "")
            args = payload.get("args") or {}
            risk = payload.get("risk", "ro")
            arg_txt = ", ".join(f"{k}={v}" for k, v in args.items() if v != "")
            tag = "写" if risk == "rw" else "读"
            self._write(f"→ [{tag}] {name}({arg_txt})\n", "tool")
            self.status.config(text=f"正在调用 {name} …")
        elif kind == "tool_result":
            name = payload.get("name", "")
            ok = payload.get("ok")
            txt = str(payload.get("text") or "")
            first = txt.strip().splitlines()[0][:60] if txt.strip() else ""
            mark = "✓" if ok else "✗"
            self._write(f"   {mark} {name}：{first}\n", "tool")
        elif kind == "notice":
            self._write(f"   · {payload}\n", "tool")

    # ------------------------------------------------------------ 其它
    def _open_models(self):
        try:
            self.app.open_agent_models()
            self.win.after(500, self._refresh_after_models)
        except Exception:
            pass

    def _open_persona(self):
        try:
            self.app.open_agent_persona()
            self.win.after(600, self._refresh_persona_label)
        except Exception:
            pass

    def _refresh_after_models(self):
        before = self.current_id
        self._reload_models()
        for i, it in enumerate(self.items):
            if it.get("id") == before:
                self.cmb.current(i)
                self.current_id = before
                break

    def _close(self):
        self._stop.set()
        try:
            self.win.destroy()
        except Exception:
            pass