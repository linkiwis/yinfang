# -*- coding: utf-8 -*-
"""模型管理窗口：配置大模型接入（服务商、地址、Key），支持测试连通与设默认。"""
from __future__ import annotations

import threading
import tkinter as tk
from tkinter import messagebox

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


def _icon(win, root):
    try:
        win.iconbitmap(default=str(root / "app.ico"))
    except Exception:
        pass


class ModelManager:
    """模型接入管理。app 需提供 .win 与 .root。"""

    def __init__(self, app):
        self.app = app
        self.root = app.root
        win = tk.Toplevel(app.win)
        self.win = win
        win.title("模型管理 · 大模型接入")
        win.geometry("940x660")
        win.minsize(860, 560)
        win.configure(bg=BG)
        _icon(win, self.root)

        self.data = agent_store.load(self.root)
        self.current_id = ""

        head = tk.Frame(win, bg=BG)
        head.pack(fill="x", padx=16, pady=(12, 4))
        tk.Label(head, text="模型管理", font=FONT_T, bg=BG).pack(side="left")
        tk.Label(head, text="  配置后可在此对话；Key 只保存在本机，使用系统加密",
                 font=FONT_S, bg=BG, fg=MUTED).pack(side="left")
        tk.Button(head, text="助手身份设置 →", font=FONT_S, bg="#eef2f7", fg=PRIMARY,
                  relief="flat", padx=10, pady=2, cursor="hand2",
                  command=self._open_persona).pack(side="right")

        body = tk.Frame(win, bg=BG)
        body.pack(fill="both", expand=True, padx=16, pady=(4, 8))

        # ---------------- 左：列表
        left = tk.Frame(body, bg=CARD, highlightbackground=LINE, highlightthickness=1)
        left.pack(side="left", fill="both", expand=False, padx=(0, 12))
        left.configure(width=292)
        left.pack_propagate(False)

        bar = tk.Frame(left, bg=CARD)
        bar.pack(fill="x", padx=8, pady=(8, 4))
        self.add_btn = tk.Menubutton(bar, text="＋ 新增接入", font=FONT_B, relief="flat",
                                     bg="#eef2f7", fg=PRIMARY, padx=10, pady=4, cursor="hand2")
        menu = tk.Menu(self.add_btn, tearoff=False, font=FONT)
        for p in agent_store.PRESETS:
            menu.add_command(label=p["name"],
                             command=lambda pv=p["provider"]: self._add(pv))
        self.add_btn.config(menu=menu)
        self.add_btn.pack(side="left")

        self.lst = tk.Listbox(left, font=FONT, relief="flat", activestyle="none",
                              highlightthickness=0, selectbackground="#dbe6f5",
                              selectforeground="#111111", bg=CARD)
        self.lst.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        self.lst.bind("<<ListboxSelect>>", self._on_select)

        # ---------------- 右：表单
        right = tk.Frame(body, bg=CARD, highlightbackground=LINE, highlightthickness=1)
        right.pack(side="left", fill="both", expand=True)
        form = tk.Frame(right, bg=CARD)
        form.pack(fill="both", expand=True, padx=16, pady=14)
        form.columnconfigure(1, weight=1)

        r = 0

        def label(text, hint=""):
            nonlocal r
            box = tk.Frame(form, bg=CARD)
            box.grid(row=r, column=0, sticky="ne", padx=(0, 10), pady=(8, 0))
            tk.Label(box, text=text, font=FONT, bg=CARD, fg="#333").pack(anchor="e")
            if hint:
                tk.Label(box, text=hint, font=("Microsoft YaHei", 8), bg=CARD,
                         fg="#999").pack(anchor="e")

        def entry(show=None):
            nonlocal r
            e = tk.Entry(form, font=FONT, relief="solid", bd=1, bg="#fff", show=show)
            e.grid(row=r, column=1, sticky="ew", pady=(8, 0))
            r += 1
            return e

        label("名称")
        self.e_name = entry()

        label("协议", "openai 或 anthropic")
        self.e_proto = tk.StringVar(value="openai")
        self.proto_menu = tk.OptionMenu(form, self.e_proto, "openai", "anthropic")
        self.proto_menu.config(font=FONT, width=12, anchor="w", relief="solid", bd=1,
                               highlightthickness=0)
        self.proto_menu.grid(
            row=r, column=1, sticky="w", pady=(8, 0))
        r += 1

        label("接口地址", "填到 /v1 即可")
        self.e_url = entry()

        label("模型名", "如 deepseek-chat")
        self.e_model = entry()

        label("API Key", "留空＝不修改")
        kf = tk.Frame(form, bg=CARD)
        kf.grid(row=r, column=1, sticky="ew", pady=(8, 0))
        self.e_key = tk.Entry(kf, font=FONT, relief="solid", bd=1, bg="#fff", show="•")
        self.e_key.pack(side="left", fill="x", expand=True)
        self.show_key = tk.BooleanVar(value=False)
        tk.Checkbutton(kf, text="显示", variable=self.show_key, font=FONT_S, bg=CARD,
                       command=self._toggle_key).pack(side="left", padx=(6, 0))
        r += 1

        self.key_state = tk.Label(form, text="", font=FONT_S, bg=CARD, fg=MUTED,
                                  wraplength=400, justify="left", anchor="w")
        self.key_state.grid(row=r, column=1, sticky="w", pady=(2, 0))
        r += 1

        label("温度", "0 严谨 ~ 2 发散")
        tf = tk.Frame(form, bg=CARD)
        tf.grid(row=r, column=1, sticky="w", pady=(8, 0))
        self.e_temp = tk.Spinbox(tf, from_=0.0, to=2.0, increment=0.1, width=6,
                                 font=FONT, relief="solid", bd=1)
        self.e_temp.pack(side="left")
        tk.Label(tf, text="   最大回复 tokens", font=FONT, bg=CARD).pack(side="left")
        self.e_maxtok = tk.Entry(tf, font=FONT, width=8, relief="solid", bd=1)
        self.e_maxtok.pack(side="left", padx=(6, 0))
        r += 1

        label("其它")
        of = tk.Frame(form, bg=CARD)
        of.grid(row=r, column=1, sticky="w", pady=(8, 0))
        self.var_stream = tk.BooleanVar(value=True)
        tk.Checkbutton(of, text="流式输出", variable=self.var_stream, font=FONT_S,
                       bg=CARD).pack(side="left")
        tk.Label(of, text="  超时(秒)", font=FONT, bg=CARD).pack(side="left")
        self.e_timeout = tk.Entry(of, font=FONT, width=6, relief="solid", bd=1)
        self.e_timeout.pack(side="left", padx=(4, 0))
        r += 1

        tk.Frame(form, bg=CARD).grid(row=r, column=0, columnspan=2, pady=(6, 0))
        r += 1

        btns = tk.Frame(form, bg=CARD)
        btns.grid(row=r, column=0, columnspan=2, sticky="w", pady=(6, 0))
        self.b_save = tk.Button(btns, text="保存", font=FONT_B, bg=PRIMARY, fg="white",
                                relief="flat", padx=16, pady=5, cursor="hand2",
                                command=self._save)
        self.b_save.pack(side="left")
        self.b_test = tk.Button(btns, text="测试连接", font=FONT, bg="#eef2f7", fg=PRIMARY,
                                relief="flat", padx=12, pady=5, cursor="hand2",
                                command=self._test)
        self.b_test.pack(side="left", padx=(8, 0))
        self.b_def = tk.Button(btns, text="设为默认", font=FONT, bg="#eef2f7", fg="#333",
                               relief="flat", padx=12, pady=5, cursor="hand2",
                               command=self._set_default)
        self.b_def.pack(side="left", padx=(8, 0))
        self.b_del = tk.Button(btns, text="删除", font=FONT, bg="#fdeaea", fg="#b02a2a",
                               relief="flat", padx=12, pady=5, cursor="hand2",
                               command=self._delete)
        self.b_del.pack(side="left", padx=(8, 0))
        r += 1

        self.status = tk.Label(form, text="", font=FONT_S, bg=CARD, fg=MUTED,
                               wraplength=580, justify="left", anchor="w")
        self.status.grid(row=r, column=0, columnspan=2, sticky="ew", pady=(8, 0))

        self._reload()

    # ------------------------------------------------------------ 内部
    def _toggle_key(self):
        self.e_key.config(show="" if self.show_key.get() else "•")

    def _reload(self, keep=None):
        self.data = agent_store.load(self.root)
        self.lst.delete(0, "end")
        default_id = self.data.get("default_id", "")
        for it in self.data["items"]:
            star = "★ " if it.get("id") == default_id else "   "
            self.lst.insert("end", f"{star}{it.get('name', '未命名')}")
        target = keep or self.current_id
        for i, it in enumerate(self.data["items"]):
            if it.get("id") == target:
                self.lst.selection_clear(0, "end")
                self.lst.selection_set(i)
                self.lst.see(i)
                self._fill(it)
                return
        if self.data["items"]:
            self.lst.selection_set(0)
            self._fill(self.data["items"][0])
        else:
            self._clear_form()

    def _clear_form(self):
        self.current_id = ""
        for e in (self.e_name, self.e_url, self.e_model, self.e_key):
            e.delete(0, "end")
        self.e_proto.set("openai")
        self.e_temp.delete(0, "end"); self.e_temp.insert(0, "0.6")
        self.e_maxtok.delete(0, "end"); self.e_maxtok.insert(0, "2048")
        self.e_timeout.delete(0, "end"); self.e_timeout.insert(0, "120")
        self.var_stream.set(True)
        self.key_state.config(text="点左上「＋ 新增接入」开始", fg=MUTED)

    def _fill(self, it):
        self.current_id = it.get("id", "")
        self.e_name.delete(0, "end"); self.e_name.insert(0, it.get("name", ""))
        self.e_proto.set(it.get("protocol", "openai"))
        self.e_url.delete(0, "end"); self.e_url.insert(0, it.get("base_url", ""))
        self.e_model.delete(0, "end"); self.e_model.insert(0, it.get("model", ""))
        self.e_key.delete(0, "end")
        self.e_temp.delete(0, "end"); self.e_temp.insert(0, str(it.get("temperature", 0.6)))
        self.e_maxtok.delete(0, "end"); self.e_maxtok.insert(0, str(it.get("max_tokens", 2048)))
        self.e_timeout.delete(0, "end"); self.e_timeout.insert(0, str(it.get("timeout", 120)))
        self.var_stream.set(bool(it.get("stream", True)))
        stored = it.get("key_enc", "")
        if stored:
            key = agent_store.decrypt(stored)
            enc = "已加密" if agent_store.is_encrypted(stored) else "明文"
            self.key_state.config(text=f"已保存 {agent_store.mask(key)}（{enc}）",
                                  fg="#2a7a3b" if key else "#b02a2a")
        else:
            self.key_state.config(text="尚未填写 Key（本地 Ollama 类端点可留空）", fg=MUTED)
        self.status.config(text="")

    def _on_select(self, _evt=None):
        sel = self.lst.curselection()
        if not sel:
            return
        it = self.data["items"][sel[0]]
        self._fill(it)

    def _add(self, provider: str):
        item = agent_store.new_item(provider)
        agent_store.upsert(self.root, item)
        self._reload(keep=item["id"])
        self.status.config(text=f"已新增「{item['name']}」，填写地址与 Key 后点保存。", fg=MUTED)

    def _collect(self) -> dict | None:
        if not self.current_id:
            messagebox.showinfo("提示", "请先在左侧选择或新增一个接入。", parent=self.win)
            return None
        item = agent_store.get(self.root, self.current_id) or {}
        name = self.e_name.get().strip()
        url = self.e_url.get().strip()
        model = self.e_model.get().strip()
        if not name:
            messagebox.showwarning("缺名称", "请填写名称，例如「DeepSeek」。", parent=self.win)
            return None
        if not url:
            messagebox.showwarning("缺地址", "请填写接口地址，例如 https://api.deepseek.com/v1",
                                   parent=self.win)
            return None
        if not model:
            messagebox.showwarning("缺模型名", "请填写模型名，例如 deepseek-chat。", parent=self.win)
            return None
        try:
            temp = max(0.0, min(2.0, float(self.e_temp.get() or 0.6)))
        except ValueError:
            temp = 0.6
        try:
            maxtok = max(64, min(32000, int(float(self.e_maxtok.get() or 2048))))
        except ValueError:
            maxtok = 2048
        try:
            timeout = max(10, min(600, int(float(self.e_timeout.get() or 120))))
        except ValueError:
            timeout = 120
        typed_key = self.e_key.get().strip()
        item.update({
            "name": name,
            "protocol": self.e_proto.get() or "openai",
            "base_url": url,
            "model": model,
            "temperature": round(temp, 2),
            "max_tokens": maxtok,
            "timeout": timeout,
            "stream": bool(self.var_stream.get()),
        })
        if typed_key:
            item["key_enc"] = agent_store.encrypt(typed_key)
        item.setdefault("key_enc", "")
        return item

    def _save(self):
        item = self._collect()
        if not item:
            return
        agent_store.upsert(self.root, item)
        self.e_key.delete(0, "end")
        self._reload(keep=item["id"])
        self.status.config(text="已保存。", fg="#2a7a3b")

    def _set_default(self):
        if not self.current_id:
            return
        agent_store.set_default(self.root, self.current_id)
        self._reload(keep=self.current_id)
        self.status.config(text="已设为默认接入。", fg="#2a7a3b")

    def _delete(self):
        if not self.current_id:
            return
        it = agent_store.get(self.root, self.current_id) or {}
        if not messagebox.askyesno("删除确认",
                                   f"确定删除「{it.get('name','')}」这条接入配置？\n保存的 Key 一并清除。",
                                   parent=self.win):
            return
        agent_store.remove(self.root, self.current_id)
        self.current_id = ""
        self._reload()
        self.status.config(text="已删除。", fg=MUTED)

    def _test(self):
        item = self._collect()
        if not item:
            return
        self.b_test.config(state="disabled", text="测试中…")
        self.status.config(text="正在连接…", fg=MUTED)

        def work():
            ok, msg = agent_client.test(item)

            def done():
                self.b_test.config(state="normal", text="测试连接")
                self.status.config(text=("✓ " if ok else "✗ ") + msg,
                                   fg="#2a7a3b" if ok else "#b02a2a")
            try:
                self.win.after(0, done)
            except Exception:
                pass

        threading.Thread(target=work, daemon=True).start()

    def _open_persona(self):
        try:
            self.app.open_agent_persona()
        except Exception as e:
            messagebox.showinfo("提示", f"打开失败：{e}", parent=self.win)
