"""三库因子界面：观察库（2008 只读体检）/ 候选库（53 建档卡片）/ 组合工作台（实际成员）。

设计口径（2026-11-20）：
- 等级直接用 factor_taxonomy 的原评级 A/B/C/D/E，不做好中低二次映射；
- 越可能进组合的库，标签越细、操作越省事；观察库故意保持廉价列表，不做卡片彩标；
- 候选库、工作台用 Canvas 自绘才能给单元格上色（ttk.Treeview 做不到）。
"""
from __future__ import annotations

from .env import app_root

import json
import os
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog, ttk

from .env import cli_prefix, module_prefix
from . import combo_plan
from . import live_ui
from . import combo_perf
from .combo_progress import format_progress
from . import combo_specs
from . import factor_catalog
from . import factor_observation
from . import factor_playbook
from . import factor_pool as fp
from . import factor_registry
from . import factor_retest
from . import factor_silence
from . import strict_search_ui
from . import factor_tags
from . import observation_curation
from . import observation_retest
from . import workbench
from .config import load_config

ROOT = app_root()


def _fmt_dur(sec: float) -> str:
    sec = max(0, int(round(float(sec))))
    m, s = divmod(sec, 60)
    return f"{m}分{s:02d}秒" if m else f"{s}秒"
PACK_FILE = ROOT / "data" / "factor_packs" / "cs_sign10.json"

GRADE_COLORS = {"A": "#1f4e79", "B": "#2f7fa3", "C": "#b98b2e",
                "D": "#b4622f", "E": "#9c3a3a", "未评": "#8a8f96"}
GRADE_ORDER = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4, "未评": 5}
BG, PANEL, LINE, TEXT, MUTED = "#f6f5f1", "#ffffff", "#e4e1d9", "#1d2126", "#7a7f86"
CHIP_LINE, CHIP_FG = "#dcd8cf", "#5a5f66"
MODE_UI = {"仅方向等权": "sign_equal", "滚动IC加权": "ic", "自定义权重": "custom"}
MODE_CODE = {v: k for k, v in MODE_UI.items()}


def grade_of(fid: str) -> str:
    return str(factor_tags.info(fid).get("原评级") or "未评")


def _window_title_bar(parent, title):
    bar = ttk.Frame(parent)
    bar.pack(fill="x", padx=12, pady=(10, 4))
    ttk.Label(bar, text=title, font=("Microsoft YaHei", 15, "bold")).pack(side="left")
    return bar


class FactorLibrary:
    """三库主窗口。app 为 launcher 的 App（可选，独立打开时为 None）。"""

    def __init__(self, app=None, pack_id="cs_sign10"):
        self.app = app
        self.pack_id = pack_id
        self.win = tk.Toplevel(app.win) if app is not None else tk.Tk()
        self.win.title("因子库 · 观察库 / 候选库 / 组合工作台")
        self.win.geometry("1180x820")
        self.win.minsize(1040, 700)
        self.win.configure(bg=BG)
        self.cfg = load_config()
        self.style = ttk.Style(self.win)
        self.style.configure("Lib.Treeview", rowheight=27, font=("Microsoft YaHei", 10))
        self.style.configure("Lib.Treeview.Heading", font=("Microsoft YaHei", 9, "bold"))
        self.catalog = factor_catalog.factors()
        self.tax_base = {f["id"]: f for f in factor_retest.base_payload().get("factors", []) if f.get("id")}
        self.tax = dict(self.tax_base)
        self.tax_meta = {"updated": factor_retest.base_payload().get("updated", ""), "scope": "baseline"}
        self.tax_date = str(self.tax_meta.get("updated") or "")
        self.tax_base_date = self.tax_date
        self.workbenches = workbench.load_all(self.cfg)
        self.workbench_id = workbench.DEFAULT_ID
        self.specs = combo_specs.load_specs(self.cfg, wid=self.workbench_id)
        self.window_end = None
        self.silent = set()
        self.returned = set()
        self.returned_rows = {}
        self._cand_sel = set()
        self.obs_ratings = {}
        self.obs_meta = {}
        self._reload_taxonomy()
        if self.pack_id not in self.specs:
            self.pack_id = next(iter(self.specs), "cs_sign10")
        self._load_pack()
        self.detail_var = tk.StringVar(value="")
        self._build()

    # ---------- 数据 ----------

    def _load_pack(self):
        spec = self.specs.get(self.pack_id) or {}
        self.pack_name = spec.get("name", self.pack_id)
        self.members = list(spec.get("factors", []))
        self.weight_mode = spec.get("weight_mode", "sign_equal")
        self.weights = dict(spec.get("weights") or {})
        self.priority = int(spec.get("priority", 50))

    def _date_text(self, raw=None):
        raw = str((self.tax_date if raw is None else raw) or "")
        return f"{raw[0:4]}-{raw[4:6]}-{raw[6:8]}" if len(raw) >= 8 and raw[:8].isdigit() else "—"

    def _playbook_payload(self):
        payload = dict(getattr(self, "tax_meta", {}) or {})
        payload["factors"] = self.tax
        return payload

    def _grade(self, fid):
        return str(self.tax.get(fid, {}).get("原评级") or "未评")

    def _tax_status_text(self):
        meta = getattr(self, "tax_meta", {}) or {}
        obs = getattr(self, "obs_meta", {}) or {}
        promoted = int(meta.get("observation_promoted") or obs.get("promoted_count") or 0)
        raw_promoted = int(meta.get("observation_raw_promoted") or 0)
        waiting = sum(1 for fid in self.tax if not factor_registry.is_runnable(fid))
        tail = "全部已接执行器" if waiting == 0 else f"待适配 {waiting} 项只读"
        extra = ""
        if promoted:
            if raw_promoted > promoted:
                extra = f" · 观察库晋级 {promoted}/{raw_promoted} 项（已去重，{tail}）"
            else:
                extra = f" · 观察库晋级 {promoted} 项（{tail}）"
        silent = len(getattr(self, "silent", set()) & set(self.tax))
        usable = max(0, len(self.tax) - silent)
        silence = f" · 可选{usable}/静默{silent}" if silent else " · 无静默"
        ret = len(getattr(self, "returned", set()))
        if ret:
            silence += f" · 观察库{ret}"
        if meta.get("scope") == "workbench":
            return (f"评级：本工作台 {meta.get('symbols', '?')}只 · "
                    f"{self._date_text()} 重测 · 候选{len(self.tax)}项" + extra + silence)
        if meta.get("stale"):
            return "评级：原27只基线 · 标的池改过，旧评级已存档，需重测" + extra + silence
        return "评级：原27只基线 · 未按本工作台重测" + extra + silence

    def _reload_taxonomy(self):
        data = factor_retest.effective(self.workbench_id)
        self.tax_meta = data
        all_rows = {f["id"]: f for f in data.get("factors", []) if f.get("id")}
        self.returned = factor_silence.returned_ids(self.workbench_id)
        self.returned_rows = {fid: all_rows[fid] for fid in self.returned if fid in all_rows}
        self.tax = {fid: f for fid, f in all_rows.items() if fid not in self.returned}
        self.silent = factor_silence.paused_ids(self.workbench_id)
        try:
            from .user_factors import items as _uf_items
            for _fid, _row in _uf_items().items():
                if _fid in self.tax:
                    continue
                self.tax[_fid] = {"id": _fid, "中文名": _row.get("name") or _fid,
                                  "风格": "自定义", "家族": "自定义", "数据依赖": "价量",
                                  "窗口档": "—", "原评级": "—", "来源": "用户自定义",
                                  "生产状态": "自定义", "表达式": _row.get("expr", "")}
        except Exception:
            pass
        self._cand_sel = {x for x in getattr(self, "_cand_sel", set()) if x in self.tax}
        self.tax_date = str(data.get("updated") or "")
        self._reload_observation()
        try:
            factor_playbook.sync(self.workbench_id, table=self._playbook_payload())
        except Exception:
            pass
        # 自定义因子排到最前，刚加完就能看见
        _mine = {k: v for k, v in self.tax.items() if str(k).startswith("USER_")}
        if _mine:
            self.tax = {**_mine, **{k: v for k, v in self.tax.items() if not str(k).startswith("USER_")}}
        if hasattr(self, "nb"):
            try:
                self.nb.tab(self.tab_cand, text=f"候选库 {len(self.tax)}")
            except Exception:
                pass
        if hasattr(self, "cand_canvas"):
            self._draw_cards()
            if getattr(self, "_cand_selected", None) not in self.tax:
                self._cand_selected = None
                if hasattr(self, "cand_play_btn"):
                    self.cand_play_btn.state(["disabled"])
        if hasattr(self, "cand_counts"):
            self._update_cand_counts()
        if hasattr(self, "tax_status"):
            self.tax_status.config(text=self._tax_status_text())
        if hasattr(self, "sel_tree"):
            self._refresh_work()

    def _reload_observation(self):
        self.obs_ratings = factor_observation.ratings(self.workbench_id)
        self.obs_meta = factor_observation.load(self.workbench_id) or {}
        if hasattr(self, "obs_tree"):
            try:
                self._obs_page(self.obs_page)
            except Exception:
                pass

    def _update_cand_counts(self):
        counts = {g: 0 for g in "ABCDE"}
        for fid in self.tax:
            g = self._grade(fid)
            counts[g] = counts.get(g, 0) + 1
        silent = len(self.silent & set(self.tax))
        self.cand_counts.config(text=" · ".join(f"{g} {counts[g]}" for g in "ABCDE") + f" · 静默 {silent}")
        if hasattr(self, "cand_silence_btn"):
            self.cand_silence_btn.config(text=f"只看静默库（{silent}）")
        if hasattr(self, "cand_style_counts"):
            self.cand_style_counts.config(text=self._style_summary_text())

    def _style_summary_text(self):
        counts = {}
        for f in self.tax.values():
            style = str(f.get("风格") or "其他")
            counts[style] = counts.get(style, 0) + 1
        order = list(observation_curation.STYLE_ORDER)
        parts = [f"{s}{counts[s]}" for s in order if counts.get(s)]
        other = sorted(set(counts) - set(order))
        parts.extend(f"{s}{counts[s]}" for s in other)
        return "风格：" + " · ".join(parts) + "（每类≤30）"

    # ---------- 结构 ----------

    def _build(self):
        head = _window_title_bar(self.win, "因子库")
        ttk.Label(head, text="观察库只读体检 · 候选库是进组合的唯一来源 · 组合与报告按工作台隔离",
                  foreground=MUTED).pack(side="left", padx=(12, 0))
        wbar = ttk.Frame(self.win)
        wbar.pack(fill="x", padx=12, pady=(0, 4))
        ttk.Label(wbar, text="工作台").pack(side="left")
        self.wb_box = ttk.Combobox(wbar, state="readonly", width=38, values=self._wb_labels())
        self.wb_box.set(self._wb_label(self.workbench_id))
        self.wb_box.pack(side="left", padx=6)
        self.wb_box.bind("<<ComboboxSelected>>", self._switch_workbench)
        ttk.Button(wbar, text="新建工作台", command=self._new_workbench).pack(side="left", padx=2)
        ttk.Button(wbar, text="改名", command=self._rename_workbench).pack(side="left", padx=2)
        ttk.Button(wbar, text="删除", command=self._delete_workbench).pack(side="left", padx=2)
        ttk.Button(wbar, text="标的池", command=self._edit_symbols).pack(side="left", padx=2)
        ttk.Button(wbar, text="基金取数", command=lambda: self._fund_fetch_dialog()).pack(side="left", padx=2)
        self.wb_info = ttk.Label(wbar, text=self._wb_info_text(), foreground=MUTED)
        self.wb_info.pack(side="left", padx=10)

        self.nb = ttk.Notebook(self.win)
        self.nb.pack(fill="both", expand=True, padx=12, pady=(0, 10))
        self.tab_obs = ttk.Frame(self.nb)
        self.tab_cand = ttk.Frame(self.nb)
        self.tab_work = ttk.Frame(self.nb)
        self.nb.add(self.tab_obs, text=f"观察库 {len(self.catalog)}")
        self.nb.add(self.tab_cand, text=f"候选库 {len(self.tax)}")
        self.nb.add(self.tab_work, text="组合工作台")
        self._build_obs()
        self._build_cand()
        self._build_work()

    # ---------- 多工作台 ----------

    def _wb_labels(self):
        return [workbench.label(self.workbenches[k]) for k in self.workbenches]

    def _wb_label(self, wid):
        doc = self.workbenches.get(wid) or {}
        return workbench.label(doc) if doc else wid

    def _wb_from_label(self, text):
        return text.rsplit("（", 1)[-1].split("·")[0].strip() if "（" in text else text

    def _wb_info_text(self):
        doc = self.workbenches.get(self.workbench_id) or {}
        root = workbench.reports_root(self.workbench_id)
        try:
            shown = root.relative_to(ROOT).as_posix()
        except ValueError:
            shown = str(root)
        n = len(doc.get("symbols") or [])
        if n < 8:
            risk = f" · 少于8只，无法做横截面回测"
        elif n < 10:
            risk = " · 少于10只，集中度风险高"
        else:
            risk = ""
        return f"{n} 只标的{risk} · 报告目录 {shown}/"

    def _switch_workbench(self, _=None):
        wid = self._wb_from_label(self.wb_box.get())
        if wid not in self.workbenches:
            return
        self.workbench_id = wid
        self._reload_taxonomy()
        self._reload_specs()
        if self.pack_id and self.pack_id in self.specs:
            self._load_pack()
            self.mode_box.set(MODE_CODE.get(self.weight_mode, "仅方向等权"))
            self.prio_var.set(str(self.priority))
            self._refresh_work_params()
            self._refresh_work()
        self.wb_info.config(text=self._wb_info_text())
        self.detail_var.set(f"已切到 {self._wb_label(wid)}；组合已按工作台隔离，下拉只显示本工作台的组合。"
                            f"{self._tax_status_text()}；候选库重测 53 项基线，70 项观察晋级保留原评级；"
                            f"静默 {len(self.silent & set(self.tax))} 项不参与生成/实测/搜索/重测。")

    def _reload_workbenches(self):
        self.workbenches = workbench.load_all(self.cfg)
        if self.workbench_id not in self.workbenches:
            self.workbench_id = workbench.DEFAULT_ID
        self.wb_box.configure(values=self._wb_labels())
        self.wb_box.set(self._wb_label(self.workbench_id))
        self.wb_info.config(text=self._wb_info_text())

    def _new_workbench(self):
        name = simpledialog.askstring("新建工作台", "工作台名称：", parent=self.win)
        if not name or not name.strip():
            return
        copy = messagebox.askyesno(
            "起始标的", f"是否复制当前工作台的 {len(self.workbenches[self.workbench_id].get('symbols') or [])} 只标的？\n"
                        "选「否」则从空池开始。原工作台数据不受影响。", parent=self.win)
        symbols = list(self.workbenches[self.workbench_id].get("symbols") or []) if copy else []
        doc = workbench.create(name.strip(), symbols, self.cfg)
        self.workbench_id = doc["id"]
        self._reload_workbenches()
        self._reload_taxonomy()
        self._reload_specs()
        self.detail_var.set(f"已新建 {workbench.label(doc)}；点「标的池」调整标的，"
                            f"之后实测结果写到 {workbench.reports_root(doc['id']).relative_to(ROOT).as_posix()}/。")

    def _rename_workbench(self):
        doc = dict(self.workbenches.get(self.workbench_id) or {})
        if not doc:
            return
        name = simpledialog.askstring("重命名工作台", "新的工作台名称（id 不变）：",
                                      initialvalue=str(doc.get("name") or ""), parent=self.win)
        if name is None:
            return
        name = name.strip()
        if not name or name == doc.get("name"):
            return
        try:
            workbench.rename(self.workbench_id, name)
        except Exception as exc:
            messagebox.showwarning("改名失败", str(exc), parent=self.win)
            return
        self._reload_workbenches()
        self.detail_var.set(f"工作台已改名：{doc.get('name')} → {name}（id 仍为 {self.workbench_id}）。")

    def _delete_workbench(self):
        wid = self.workbench_id
        if wid == workbench.DEFAULT_ID:
            messagebox.showwarning("不能删除", "wb1 是默认工作台，沿用 reports/ 历史数据，不能删除。",
                                   parent=self.win)
            return
        doc = dict(self.workbenches.get(wid) or {})
        n_specs = len(combo_specs.load_specs(self.cfg, wid=wid))
        msg = (f"确定删除工作台 {workbench.label(doc)}？\n\n"
               f"它名下 {n_specs} 套组合（若有）会一并移入 data/factor_packs/_deleted 备份；\n"
               f"该工作台的报告目录 {workbench.reports_root(wid).relative_to(ROOT).as_posix()}/ 会保留。\n\n"
               f"此操作可逆：备份文件都在 _deleted 目录，需要恢复可手动移回。")
        if not messagebox.askyesno("删除工作台", msg, parent=self.win):
            return
        backup = []
        try:
            backup = combo_specs.delete_workbench_specs(wid)
            workbench.delete(wid)
        except Exception as exc:
            if backup:
                try:
                    combo_specs.restore_spec_files(backup)
                except Exception as restore_exc:
                    exc = f"{exc}；回滚也失败：{restore_exc}"
            messagebox.showwarning("删除失败", f"工作台未能删除：{exc}", parent=self.win)
            return
        self.workbench_id = workbench.DEFAULT_ID
        self._reload_workbenches()
        self._reload_taxonomy()
        self._reload_specs()
        self.detail_var.set(f"已删除工作台 {doc.get('name')}；{len(backup)} 个规格文件移入 _deleted，"
                            f"报告目录保留。已切回 {self._wb_label(self.workbench_id)}。")

    def _edit_symbols(self):
        doc = dict(self.workbenches.get(self.workbench_id) or {})
        if not doc:
            return
        top = tk.Toplevel(self.win)
        top.title(f"标的池 · {doc.get('name')}")
        top.transient(self.win)
        top.geometry("760x700+40+40")
        top.minsize(700, 620)
        top.resizable(True, True)
        ttk.Label(top, text=f"{doc.get('name')}（{doc['id']}）· 只影响本工作台，不会改 config.json 里的主股票池。",
                  foreground=MUTED, wraplength=620).pack(fill="x", padx=12, pady=(10, 4))
        wrap = ttk.Frame(top)
        wrap.pack(fill="both", expand=True, padx=12)
        box = tk.Listbox(wrap, selectmode="extended", height=16, width=60)
        ys = ttk.Scrollbar(wrap, orient="vertical", command=box.yview)
        box.configure(yscrollcommand=ys.set)
        box.pack(side="left", fill="both", expand=True)
        ys.pack(side="right", fill="y")
        for sym in doc.get("symbols") or []:
            box.insert("end", sym)
        row = ttk.Frame(top)
        row.pack(fill="x", padx=12, pady=6)
        ttk.Label(row, text="代码（逗号/空格分隔）").pack(side="left")
        codes_var = tk.StringVar()
        ttk.Entry(row, textvariable=codes_var, width=30).pack(side="left", padx=6)
        add_btn = ttk.Button(row, text="添加并补数据")
        add_btn.pack(side="left", padx=2)
        ttk.Button(row, text="移除选中", command=lambda: [box.delete(i) for i in reversed(box.curselection())]
                   ).pack(side="left", padx=2)
        pool_row = ttk.Frame(top)
        pool_row.pack(fill="x", padx=12, pady=(0, 2))
        ttk.Label(pool_row, text="本地股票池").pack(side="left")
        pool_var = tk.StringVar()
        pool_box = ttk.Combobox(pool_row, textvariable=pool_var, state="readonly", width=22)
        pool_box.pack(side="left", padx=6)
        ttk.Button(pool_row, text="加入池", command=lambda: add_pool_code()).pack(side="left", padx=2)
        pool_tip = ttk.Label(pool_row, text="", foreground=MUTED)
        pool_tip.pack(side="left", padx=8)
        status = ttk.Label(top, text="", foreground=MUTED)
        status.pack(fill="x", padx=12)
        state = {"busy": False, "done": True, "msg": ""}

        # 本地股票池候选：config 主股票池 + data/store 已有日线的代码，去掉已在池里的
        pool = set()
        for w in (self.cfg.get("watchlist") or []):
            s = str(w.get("symbol") or "").upper()
            if s:
                pool.add(s)
        try:
            from . import datastore as _ds
            pool |= {f.stem.split("_")[0].upper() for f in _ds.STORE_DIR.glob("*_daily.csv")}
        except Exception:
            pass
        pool -= set(doc.get("symbols") or [])
        pool_vals = sorted(pool)
        pool_box.configure(values=pool_vals)
        pool_tip.config(text=f"{len(pool_vals)} 只可选（config 股票池 + data/store 本地日线）")

        def add_pool_code():
            code = (pool_var.get() or "").strip().upper()
            if not code:
                return
            if code in (doc.get("symbols") or []):
                pool_tip.config(text=f"{code} 已在池里")
                return
            doc["symbols"] = list(dict.fromkeys((doc.get("symbols") or []) + [code]))
            refresh_list()
            pool_box.configure(values=[v for v in pool_vals if v != code])
            state.update(busy=True, done=False, msg=f"补数据：{code}")
            status.config(text=state["msg"])
            add_btn.config(state="disabled")

            def work_one():
                from . import data_feed
                notes = []
                local = _ds.load_kline(code)
                if local is not None and len(local) >= 300:
                    notes.append(f"{code} 本地已有 {len(local)} 行")
                else:
                    try:
                        df = data_feed.get_daily_kline(code, 1200, force_refresh=True)
                        notes.append(f"{code} 补到 {0 if df is None else len(df)} 行")
                    except Exception as exc:
                        notes.append(f"{code} 补数据失败：{exc}")
                state.update(busy=False, done=True, msg="；".join(notes))

            threading.Thread(target=work_one, daemon=True).start()
            top.after(400, poll)

        def refresh_list():
            box.delete(0, "end")
            for sym in sorted(set(doc.get("symbols") or [])):
                box.insert("end", sym)

        def apply_codes():
            extra = [c.strip().upper() for c in codes_var.get().replace("，", ",").replace(",", " ").split()
                     if c.strip()]
            if not extra:
                return
            bad = [c for c in extra if not __import__("re").fullmatch(r"[A-Z][A-Z0-9]{0,9}", c)]
            if bad:
                messagebox.showwarning("代码无效", "这些不是有效美股代码：" + ", ".join(bad), parent=top)
                return
            new = list(dict.fromkeys((doc.get("symbols") or []) + extra))
            codes_var.set("")
            doc["symbols"] = new
            refresh_list()
            state.update(busy=True, done=False, msg=f"补数据：{', '.join(extra)}")
            status.config(text=state["msg"])
            add_btn.config(state="disabled")

            def work():
                from . import data_feed, datastore
                notes = []
                for sym in extra:
                    local = datastore.load_kline(sym)
                    if local is not None and len(local) >= 300:
                        notes.append(f"{sym} 本地已有 {len(local)} 行")
                        continue
                    try:
                        df = data_feed.get_daily_kline(sym, 1200, force_refresh=True)
                        notes.append(f"{sym} 补到 {0 if df is None else len(df)} 行")
                    except Exception as exc:
                        notes.append(f"{sym} 补数据失败：{exc}")
                state.update(busy=False, done=True, msg="；".join(notes))

            def poll():
                if not top.winfo_exists():
                    return
                if state["done"]:
                    status.config(text=state["msg"])
                    add_btn.config(state="normal")
                else:
                    status.config(text=state["msg"] + "（后台补数据中，可先关窗口）")
                    top.after(400, poll)

            threading.Thread(target=work, daemon=True).start()
            top.after(400, poll)

        add_btn.config(command=apply_codes)
        btns = ttk.Frame(top)
        btns.pack(fill="x", padx=12, pady=10)

        def save_close():
            old_syms = set(doc.get("symbols") or [])
            doc["symbols"] = sorted(set([box.get(i) for i in range(box.size())]))
            workbench.save(doc)
            self.workbenches = workbench.load_all(self.cfg)
            self.wb_box.configure(values=self._wb_labels())
            self.wb_box.set(self._wb_label(self.workbench_id))
            self.wb_info.config(text=self._wb_info_text())
            staled = factor_retest.mark_stale(self.workbench_id) if old_syms != set(doc["symbols"]) else False
            self._reload_taxonomy()
            extra = "标的池变了，旧因子评级已移到 stale/ 存档，需点「重测本工作台评级」。" if staled else ""
            self.detail_var.set(f"{doc.get('name')}：{len(doc['symbols'])} 只标的已保存；"
                                f"该工作台的历史报告不会被覆盖。{extra}")
            top.destroy()

        ttk.Button(btns, text="保存并关闭", command=save_close).pack(side="right")
        ttk.Button(btns, text="关闭", command=top.destroy).pack(side="right", padx=6)

        # 底部控件先锚定，避免列表 expand 把按钮挤出窗口
        for widget in (btns, status, pool_row, row):
            widget.pack_forget()
        btns.pack(side="bottom", fill="x", padx=12, pady=(6, 10))
        status.pack(side="bottom", fill="x", padx=12)
        pool_row.pack(side="bottom", fill="x", padx=12, pady=(0, 2))
        row.pack(side="bottom", fill="x", padx=12, pady=6)
        wrap.pack_forget()
        wrap.pack(fill="both", expand=True, padx=12)

    # ---------- 观察库 ----------

    def _build_obs(self):
        bar = ttk.Frame(self.tab_obs)
        bar.pack(fill="x", pady=6)
        ttk.Label(bar, text="搜索").pack(side="left")
        self.obs_query = tk.StringVar()
        entry = ttk.Entry(bar, textvariable=self.obs_query, width=34)
        entry.pack(side="left", padx=6)
        self.obs_query.trace_add("write", lambda *_: self._obs_page(0))
        self.obs_only = tk.BooleanVar(value=False)
        ttk.Checkbutton(bar, text="只看已建档", variable=self.obs_only,
                        command=lambda: self._obs_page(0)).pack(side="left", padx=6)
        self.obs_restore_btn = ttk.Button(bar, text="放回候选库", state="disabled",
                                          command=self._restore_from_obs)
        self.obs_restore_btn.pack(side="left", padx=6)
        self.obs_count = ttk.Label(bar, text="")
        self.obs_count.pack(side="left", padx=10)
        ttk.Button(bar, text="下一页", command=lambda: self._obs_turn(1)).pack(side="right")
        ttk.Button(bar, text="上一页", command=lambda: self._obs_turn(-1)).pack(side="right", padx=4)
        self.obs_page_label = ttk.Label(bar, text="")
        self.obs_page_label.pack(side="right", padx=8)

        wrap = ttk.Frame(self.tab_obs)
        wrap.pack(fill="both", expand=True)
        cols = ("id", "name", "family", "status", "grade", "date", "signal")
        self.obs_tree = ttk.Treeview(wrap, columns=cols, show="headings", height=18, style="Lib.Treeview")
        for key, title, width in (("id", "ID", 140), ("name", "名称", 175), ("family", "来源家族", 115),
                                  ("status", "状态", 110), ("grade", "自动评级", 65),
                                  ("date", "最近体检", 98), ("signal", "异动信号", 88)):
            self.obs_tree.heading(key, text=title)
            self.obs_tree.column(key, width=width, anchor="w", stretch=False)
        sb = ttk.Scrollbar(wrap, command=self.obs_tree.yview)
        self.obs_tree.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.obs_tree.pack(fill="both", expand=True)
        self.obs_tree.tag_configure("built", foreground=TEXT)
        self.obs_tree.tag_configure("auto", foreground="#2f6f8f")
        self.obs_tree.tag_configure("raw", foreground=MUTED)
        self.obs_tree.tag_configure("returned", foreground="#8a4a3a")
        self.obs_tree.bind("<<TreeviewSelect>>", self._obs_detail)
        ttk.Label(self.tab_obs,
                  text="观察库不做卡片；自动评级来自工作台实测：A/B 晋级候选库（需询问），C 只贴标签，D/E 留在观察库。候选库放回的因子标「已回观察库」，选中后可「放回候选库」。",
                  foreground=MUTED).pack(fill="x", pady=(4, 0))
        self.obs_page = 0
        self._obs_ids = []
        self._obs_page(0)

    def _obs_rows(self):
        q = self.obs_query.get().strip().casefold()
        only = self.obs_only.get()
        ids = []
        for fid, row in self.catalog.items():
            if only and fid not in self.tax_base:
                continue
            text = f"{fid} {row.get('name', '')} {row.get('category', '')}".casefold()
            if q and not all(w in text for w in q.split()):
                continue
            ids.append(fid)
        return sorted(ids)

    def _obs_page(self, page):
        self._obs_ids = self._obs_rows()
        size = 100
        pages = max(1, (len(self._obs_ids) + size - 1) // size)
        page = min(max(0, page), pages - 1)
        self.obs_page = page
        chunk = self._obs_ids[page * size:(page + 1) * size]
        self.obs_tree.delete(*self.obs_tree.get_children())
        returned = getattr(self, "returned", set())
        for fid in chunk:
            row = self.catalog.get(fid, {})
            built = fid in self.tax_base
            auto = self.obs_ratings.get(fid, {})
            if fid in returned:
                rr = self.returned_rows.get(fid) or {}
                g = str(rr.get("原评级") or auto.get("原评级") or "")
                status = f"已回观察库 {g}"
                date = self._date_text(self.tax_date if rr
                                       else str(self.obs_meta.get("updated") or ""))
                tag = "returned"
            elif built:
                g = self._grade(fid)
                status = f"已建档 {g}"
                date = self._date_text(self.tax_base_date)
                tag = "built"
            elif auto.get("状态") == "已测":
                g = str(auto.get("原评级") or "")
                status = f"自动 {g}"
                date = self._date_text(str(self.obs_meta.get("updated") or ""))
                tag = "auto"
            else:
                g = ""
                status = "未建档"
                date = "—"
                tag = "raw"
            self.obs_tree.insert("", "end", iid=fid,
                                 values=(fid, row.get("name", ""), row.get("category", ""),
                                         status, g, date, "—"),
                                 tags=(tag,))
        auto_counts = factor_observation.counts(self.workbench_id)
        self.obs_count.config(
            text=(f"已建档 {len(self.tax_base)} / 目录 {len(self.catalog)} · "
                  f"自动 A{auto_counts['A']}/B{auto_counts['B']}/C{auto_counts['C']}/"
                  f"D{auto_counts['D']}/E{auto_counts['E']}"))
        self.obs_page_label.config(text=f"匹配 {len(self._obs_ids)} · 第 {page + 1}/{pages} 页")

    def _obs_turn(self, delta):
        self._obs_page(self.obs_page + delta)

    def _obs_detail(self, _=None):
        sel = self.obs_tree.selection()
        if not sel:
            return
        fid = sel[0]
        row = self.catalog.get(fid, {})
        returned = getattr(self, "returned", set())
        if hasattr(self, "obs_restore_btn"):
            if fid in returned:
                self.obs_restore_btn.state(["!disabled"])
            else:
                self.obs_restore_btn.state(["disabled"])
        if fid in returned:
            rr = self.returned_rows.get(fid) or {}
            g = str(rr.get("原评级") or self.obs_ratings.get(fid, {}).get("原评级") or "")
            lines = [f"已回观察库（{g}级）",
                     "从候选库放回，档案保留；不参与批量生成、实测、搜索与评级重测。",
                     "观察库全量实测继续给它评级；点上方「放回候选库」可恢复。"]
            for key in ("IC中性", "t中性", "分层单调", "分段一致", "Q5-Q1"):
                if rr.get(key) is not None:
                    lines.append(f"{key}：{rr[key]}")
            body = "\n".join(lines)
        elif fid in self.tax_base:
            body = factor_tags.full(fid)
        elif self.obs_ratings.get(fid, {}).get("状态") == "已测":
            body = factor_observation.full(fid, self.workbench_id)
        else:
            body = "未建档：仅存在于目录，未做过分级与相关性检验。"
        self.detail_var.set(f"{row.get('name', fid)}（{fid}）\n{body}")

    def _restore_from_obs(self):
        """观察库「放回候选库」：恢复已放回观察库的因子。"""
        sel = self.obs_tree.selection()
        if not sel:
            messagebox.showwarning("未选中因子", "先在观察库列表选中一项「已回观察库」因子。",
                                   parent=self.win)
            return
        fid = sel[0]
        if fid not in getattr(self, "returned", set()):
            messagebox.showwarning("无需操作",
                                   "该因子不在「已回观察库」名单里；只有已放回观察库的因子才能放回候选库。",
                                   parent=self.win)
            return
        label = self.catalog.get(fid, {}).get("name") or fid
        if not messagebox.askyesno(
                "放回候选库",
                f"把「{label}」（{fid}）放回候选库？\n\n"
                "恢复后重新进入候选库展示，参与批量生成、单/多组合实测、自动找搭配、"
                "搜索与评级重测。",
                parent=self.win):
            return
        try:
            factor_silence.resume(self.workbench_id, fid)
        except Exception as exc:
            messagebox.showwarning("恢复失败", str(exc), parent=self.win)
            return
        self._reload_taxonomy()
        self.detail_var.set(f"已把「{label}」（{fid}）放回候选库。")

    # ---------- 候选库 ----------

    def _build_cand(self):
        bar = ttk.Frame(self.tab_cand)
        bar.pack(fill="x", pady=6)
        self.cand_grade = tk.StringVar(value="全部")
        for g in ("全部", "A", "B", "C", "D", "E"):
            ttk.Radiobutton(bar, text=g, value=g, variable=self.cand_grade,
                            command=self._draw_cards).pack(side="left", padx=(0, 6))
        self.cand_style = tk.StringVar(value="全部")
        styles = ["全部"] + sorted({str(v.get("风格") or "其他") for v in self.tax.values()})
        box = ttk.Combobox(bar, textvariable=self.cand_style, values=styles, state="readonly", width=10)
        box.pack(side="left", padx=(10, 4))
        box.bind("<<ComboboxSelected>>", lambda _: self._draw_cards())
        counts = {g: 0 for g in "ABCDE"}
        for fid in self.tax:
            counts[self._grade(fid)] = counts.get(self._grade(fid), 0) + 1
        self.cand_counts = ttk.Label(bar, text=" · ".join(f"{g} {counts[g]}" for g in "ABCDE"),
                                     foreground=MUTED)
        self.cand_counts.pack(side="left", padx=10)
        stylebar = ttk.Frame(self.tab_cand)
        stylebar.pack(fill="x", padx=(4, 0))
        self.cand_style_counts = ttk.Label(stylebar, text=self._style_summary_text(),
                                           foreground=MUTED, font=("Microsoft YaHei", 8))
        self.cand_style_counts.pack(side="left")
        taxbar = ttk.Frame(self.tab_cand)
        taxbar.pack(fill="x", pady=(0, 4))
        self.tax_status = ttk.Label(taxbar, text=self._tax_status_text(), foreground=MUTED)
        self.tax_status.pack(side="left", padx=(0, 8))
        self.retest_btn = tk.Button(taxbar, text="重测本工作台评级", command=self._retest_factors,
                                    bg="#f4f2ec", fg="#33312c", activeforeground="#33312c",
                                    activebackground="#e6e2d8", relief="groove",
                                    bd=1, padx=10, pady=1, cursor="hand2")
        self.retest_btn.pack(side="left", padx=(8, 0))
        self.obs_retest_btn = tk.Button(taxbar, text="测观察库全量", command=self._retest_observation,
                                        bg="#f4f2ec", fg="#33312c", activeforeground="#33312c",
                                        activebackground="#e6e2d8", relief="groove",
                                        bd=1, padx=10, pady=1, cursor="hand2")
        self.obs_retest_btn.pack(side="left", padx=(8, 0))
        self.user_factor_btn = tk.Button(taxbar, text="＋ 自定义因子", command=self._open_user_factors,
                                         bg="#eef4f9", fg="#2f5b8a", activeforeground="#2f5b8a",
                                         activebackground="#dde9f5", relief="groove",
                                         bd=1, padx=10, pady=1, cursor="hand2")
        self.user_factor_btn.pack(side="left", padx=(8, 0))
        self.return_btn = tk.Button(taxbar, text="放回观察库", command=self._return_selected_to_obs,
                                    bg="#f4f2ec", fg="#33312c", activeforeground="#33312c",
                                    activebackground="#e6e2d8", relief="groove",
                                    bd=1, padx=10, pady=1, cursor="hand2")
        self.return_btn.pack(side="left", padx=(8, 0))
        playbar = ttk.Frame(self.tab_cand)
        playbar.pack(fill="x", pady=(2, 0))
        self.cand_play_btn = ttk.Button(playbar, text="查看因子说明书",
                                        command=self._open_candidate_playbook, state="disabled")
        self.cand_play_btn.pack(side="left")
        ttk.Label(playbar, text="选中卡片后可打开；Ctrl+点选卡片可多选，再点「放回观察库」移回观察库",
                  foreground=MUTED, font=("Microsoft YaHei", 8)).pack(side="left", padx=8)
        self.cand_only_silent = tk.BooleanVar(value=False)
        self.cand_silence_btn = ttk.Checkbutton(
            playbar, text=f"只看静默库（{len(self.silent & set(self.tax))}）",
            variable=self.cand_only_silent, command=self._draw_cards)
        self.cand_silence_btn.pack(side="right")

        self.cand_detail = tk.Text(self.tab_cand, height=4, wrap="word", relief="flat", bg="#fbfaf7")
        self.cand_detail.pack(fill="x", pady=(2, 0))
        self.cand_detail.insert("1.0", "点一张卡片看详情；选中后点上方「查看因子说明书」。")
        self.cand_detail.configure(state="disabled")

        body = ttk.Frame(self.tab_cand)
        self.cand_canvas = tk.Canvas(body, bg=PANEL, highlightthickness=0)
        sb = ttk.Scrollbar(body, orient="vertical", command=self.cand_canvas.yview)
        self.cand_canvas.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.cand_canvas.pack(side="left", fill="both", expand=True)
        self.cand_canvas.bind("<Configure>", lambda _: self._draw_cards())
        self.cand_canvas.bind("<MouseWheel>", lambda e: self.cand_canvas.yview_scroll(int(-e.delta / 120), "units"))
        body.pack(side="top", fill="both", expand=True)
        self._cand_selected = None
        self._cand_sel = set()
        self._playbook_win = None

    def _cards_data(self):
        g = self.cand_grade.get()
        st = self.cand_style.get()
        silent = set(getattr(self, "silent", set()))
        only_silent = bool(self.cand_only_silent.get()) if hasattr(self, "cand_only_silent") else False
        rows = [v for v in self.tax.values()
                if (g == "全部" or self._grade(v["id"]) == g)
                and (st == "全部" or str(v.get("风格") or "其他") == st)
                and (not only_silent or v["id"] in silent)]
        style_order = {s: i for i, s in enumerate(observation_curation.STYLE_ORDER)}
        rows.sort(key=lambda v: (v["id"] in silent,
                                 0 if str(v["id"]).startswith("USER_") else 1,
                                 style_order.get(str(v.get("风格") or "其他"), 99),
                                 GRADE_ORDER.get(self._grade(v["id"]), 9),
                                 -abs(v.get("IC中性") or 0)))
        out = []
        for v in rows:
            v = dict(v)
            v["静默"] = v["id"] in silent
            if factor_registry.is_runnable(v["id"]) or str(v["id"]).startswith("USER_"):
                v["可执行"] = True
                v["执行状态"] = "已接执行器"
                if v.get("数据依赖") in (None, "", "—", "研究值"):
                    v["数据依赖"] = ("OHLCV+同日截面" if v["id"] in factor_registry.CROSS_SCOPE
                                     else "OHLCV+成交额" if v["id"] == "a360_vwap_29" else "OHLCV")
            out.append(v)
        return out

    def _open_user_factors(self):
        """打开「自定义因子」对话框：写表达式、试算、保存。"""
        from . import user_factor_ui
        user_factor_ui.open_dialog(self)

    def _draw_cards(self, *_):
        c = self.cand_canvas
        c.delete("all")
        viewport = max(760, min(c.winfo_width(), self.win.winfo_width() - 60,
                                self.win.winfo_screenwidth() - 80))
        width = min(viewport, 1100)
        cols = 1 if self.win.winfo_width() < 1300 else 2
        cw = (width - 30) // cols
        ch = 104
        rows = self._cards_data()
        for i, f in enumerate(rows):
            x = 12 + (i % cols) * (cw + 10)
            y = 10 + (i // cols) * (ch + 10)
            self._draw_card(x, y, cw, ch, f)
        total = 10 + ((len(rows) + cols - 1) // cols) * (ch + 10)
        c.configure(scrollregion=(0, 0, width, total))
        if not rows:
            c.create_text(width / 2, 60, text="该筛选下没有因子", fill=MUTED)

    def _draw_card(self, x, y, w, h, f):
        c = self.cand_canvas
        fid = f["id"]
        paused = fid in self.silent
        picked = fid in getattr(self, "_cand_sel", set())
        tag = f"card:{fid}"
        fill = "#fbf7f3" if paused else ("#e8eef6" if picked else PANEL)
        edge = "#d3b8ae" if paused else ("#4a7fb5" if picked else LINE)
        c.create_rectangle(x, y, x + w, y + h, outline=edge, fill=fill, tags=(tag, "card"))
        grade = self._grade(fid)
        title = f"{fid}  ·  {grade}级" + ("  ·  已静默" if paused else "") + ("  ·  已选中" if picked else "")
        c.create_text(x + 10, y + 16, text=title, anchor="w",
                      fill="#9c6b5e" if paused else MUTED,
                      font=("Consolas", 9), tags=(tag, "card"))
        c.create_text(x + 10, y + 40, text=f.get("中文名") or fid, anchor="w", fill=TEXT,
                      font=("Microsoft YaHei", 10, "bold"), tags=(tag, "card"))
        bx = x + min(w, 860) - 34
        color = GRADE_COLORS.get(grade, "#8a8f96")
        c.create_rectangle(bx, y + 8, bx + 24, y + 26,
                           fill=color, outline=color, width=1, tags=(tag, "card"))
        c.create_text(bx + 12, y + 17, text=grade, fill="white",
                      font=("Microsoft YaHei", 8, "bold"), tags=(tag, "card"))
        # 每张卡片独立的暂停/恢复按钮；点击该按钮不再触发卡片选择。
        btn_tag = f"silence:{fid}"
        btn2 = bx - 6
        btn1 = btn2 - 58
        c.create_rectangle(btn1, y + 8, btn2, y + 26, outline="#c99b88" if paused else "#cfc9bd",
                           fill="#efe2dc" if paused else "#f4f2ec", width=1, tags=(btn_tag,))
        c.create_text((btn1 + btn2) / 2, y + 17, text="恢复使用" if paused else "暂停使用",
                      fill="#8a4a3a" if paused else "#5a5148",
                      font=("Microsoft YaHei", 8), tags=(btn_tag,))
        c.tag_bind(btn_tag, "<Button-1>", lambda _e, k=fid: self._on_silence_button(_e, k))
        c.tag_raise(btn_tag)
        chips = [str(f.get("风格") or "—"), f"来源 {f.get('家族') or '—'}",
                 str(f.get("数据依赖") or "—"), self._win_text(f.get("窗口档"))]
        if f.get("来源") == "观察库自动评级":
            chips.append("观察晋级" if factor_registry.is_runnable(fid) else "观察晋级·待适配")
        cx = x + 10
        for text in chips:
            tw = 12 + len(text) * 11
            if cx + tw > x + w - 10:
                break
            c.create_rectangle(cx, y + 52, cx + tw, y + 70, outline=CHIP_LINE, fill=fill, tags=(tag, "card"))
            c.create_text(cx + tw / 2, y + 61, text=text, fill=CHIP_FG,
                          font=("Microsoft YaHei", 8), tags=(tag, "card"))
            cx += tw + 5
        ic = f.get("IC中性")
        q = f.get("Q5-Q1")
        parts = []
        if isinstance(ic, (int, float)):
            parts.append(f"IC {ic:+.3f}")
        if isinstance(q, (int, float)):
            parts.append(f"Q5−Q1 {q:+.2f}")
        red = str(f.get("冗余") or "")
        if red and red not in ("无", "唯一", "None", "none", "—"):
            parts.append(red.replace("重复于 ", "冗余:"))
        c.create_text(x + 10, y + 86, text=" · ".join(parts) or "—", anchor="w", fill=MUTED,
                      font=("Microsoft YaHei", 8), tags=(tag, "card"))
        c.tag_bind(tag, "<Button-1>", lambda _e, k=fid: self._pick_card(_e, k))
        c.tag_bind(tag, "<Double-Button-1>", lambda _e, k=fid: self._add_to_pack([k]))

    def _refresh_silence(self):
        """从磁盘重新读取当前工作台静默/退回集合，避免外部改动后 UI 用旧集合放行。"""
        self.silent = factor_silence.paused_ids(self.workbench_id)
        self.returned = factor_silence.returned_ids(self.workbench_id)
        return self.silent

    def _on_silence_button(self, _event, fid):
        self._toggle_silence(fid)
        return "break"

    def _toggle_silence(self, fid):
        """候选卡片按钮：先弹功能受限警告，再写入当前工作台静默库。"""
        self._refresh_silence()
        f = self.tax.get(fid) or {}
        label = f.get("中文名") or fid
        if fid in self.silent:
            if not messagebox.askyesno(
                    "恢复使用",
                    f"恢复「{label}」（{fid}）？\n\n恢复后该因子重新进入批量生成、单/多组合实测、"
                    "自动找搭配和评级重测的可选范围。当前工作台："
                    f"{self.workbenches.get(self.workbench_id, {}).get('name') or self.workbench_id}。",
                    parent=self.win):
                return
            try:
                factor_silence.resume(self.workbench_id, fid)
            except Exception as exc:
                messagebox.showwarning("恢复失败", str(exc), parent=self.win)
                return
            self.silent.discard(fid)
            msg = f"已恢复「{label}」（{fid}）；重新参与后续生成、实测、搜索与重测。"
        else:
            warn = (
                f"暂停「{label}」（{fid}）？\n\n"
                "暂停后：\n"
                "1. 因子仍保留在候选库，评级和历史档案不动，转入当前工作台的候选静默库。\n"
                "2. 批量生成、单/多组合实测、自动找搭配不会选择、统计或计算该因子。\n"
                "3. 本工作台评级重测会跳过它，保留暂停前的评级。\n"
                "4. 已保存组合若包含它，实测会被直接拒绝；加入/保存组合时也会被拦截。\n"
                "5. 静默状态按工作台保存，点卡片上的「恢复使用」才会重新参与。\n\n"
                "确认暂停使用？")
            if not messagebox.askyesno("暂停使用 · 功能受限警告", warn, icon="warning",
                                       default="no", parent=self.win):
                return
            try:
                factor_silence.pause(self.workbench_id, fid, note="候选卡片手动暂停")
            except Exception as exc:
                messagebox.showwarning("暂停失败", str(exc), parent=self.win)
                return
            self.silent.add(fid)
            msg = f"已暂停「{label}」（{fid}）；已转入当前工作台候选静默库，不参与生成/实测/搜索/重测。"
        self._draw_cards()
        self._update_cand_counts()
        self.tax_status.config(text=self._tax_status_text())
        if getattr(self, "_cand_selected", None) == fid:
            self._pick_card(None, fid)
        self.detail_var.set(msg)

    def _return_selected_to_obs(self):
        """候选库手动「放回观察库」：选中卡片后移回观察库，不删档案。"""
        sel = {x for x in getattr(self, "_cand_sel", set()) if x in self.tax}
        if not sel and getattr(self, "_cand_selected", None) in self.tax:
            sel = {self._cand_selected}
        if not sel:
            messagebox.showwarning("未选中因子",
                                   "先在候选库点选卡片（Ctrl+点选可多选），再点「放回观察库」。",
                                   parent=self.win)
            return
        self._refresh_silence()
        old_ids = sorted(x for x in sel if x.startswith("OLD"))
        pickable = [x for x in sel if x not in old_ids and x not in self.silent]
        if not pickable:
            messagebox.showwarning("生产因子不能放回",
                                   "OLD1~OLD8 是已入生产因子，不放回观察库；请选择非 OLD 因子。",
                                   parent=self.win)
            return
        names = "、".join(str(self.tax.get(x, {}).get("中文名") or x) for x in pickable[:12])
        more = f" 等{len(pickable)}项" if len(pickable) > 12 else ""
        msg = (f"把 {len(pickable)} 项因子放回观察库：{names}{more}。\n\n"
               "放回后：\n"
               "1. 移出候选库展示，不再参与批量生成、单/多组合实测、自动找搭配、搜索与评级重测；\n"
               "2. 不删除档案；在观察库可见并标「已回观察库」，观察库全量实测继续给它评级；\n"
               "3. 之后可在观察库选中它点「放回候选库」恢复。\n\n"
               "确认放回观察库？")
        if old_ids:
            msg = f"（OLD 生产因子 {len(old_ids)} 项已跳过，不放回）\n\n" + msg
        if not messagebox.askyesno("放回观察库", msg, icon="warning", default="no", parent=self.win):
            return
        for fid in pickable:
            try:
                factor_silence.return_to_obs(self.workbench_id, fid, note="候选库手动放回观察库")
            except Exception as exc:
                messagebox.showwarning("放回失败", str(exc), parent=self.win)
                return
        self._cand_sel = set()
        self._reload_taxonomy()
        self.detail_var.set(f"已放回观察库 {len(pickable)} 项：{names}{more}。"
                            "档案保留，可从观察库「放回候选库」。")

    def _retest_factors(self):
        if getattr(self, "_retest_busy", False):
            return
        doc = self.workbenches.get(self.workbench_id) or {}
        n = len(doc.get("symbols") or [])
        if n < 8:
            messagebox.showwarning("标的不足", f"本工作台只有 {n} 只标的；横截面至少 8 只，先到「标的池」补。",
                                   parent=self.win)
            return
        self._refresh_silence()
        base_ids = factor_retest.candidate_ids()
        silent_n = len([fid for fid in base_ids if fid in self.silent])
        active_n = max(0, len(base_ids) - silent_n)
        if active_n <= 0:
            messagebox.showwarning("候选库全部静默",
                                   "本工作台候选库基线项全部处于暂停使用状态；请先恢复至少一项再重测。",
                                   parent=self.win)
            return
        if not messagebox.askyesno(
                "重测候选池评级",
                f"只重测候选库 {len(base_ids)} 项基线（{silent_n} 项静默跳过，保留暂停前评级；"
                f"70 项观察晋级保留原评级），标的={n} 只，工作台={doc.get('name') or self.workbench_id}。\n"
                "不改观察库 2008 条，不覆盖原 27 只基线；结果写本工作台。\n"
                "8~12 只时只做规模中性化，少于 15 只不重算冗余/正交。现在开始？",
                parent=self.win):
            return
        wid = self.workbench_id
        before = {fid: str(v.get("原评级") or "")
                  for fid, v in self.tax.items() if fid in base_ids and fid not in self.silent}
        self._retest_busy = True
        self.retest_btn.config(state="disabled")
        self.tax_status.config(text=f"评级：重测中…（后台跑 {active_n} 项，静默 {silent_n} 项跳过）")
        q = queue.Queue()

        def worker():
            try:
                proc = subprocess.run(
                    cli_prefix() + [
                     "factor-retest", "--workbench", wid],
                    cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8")
                q.put((proc.returncode, (proc.stdout or "") + (proc.stderr or "")))
            except Exception as exc:
                q.put((-1, str(exc)))

        threading.Thread(target=worker, daemon=True).start()

        def poll():
            try:
                code, out = q.get_nowait()
            except queue.Empty:
                if self.win.winfo_exists():
                    self.win.after(500, poll)
                return
            self._retest_busy = False
            if not self.win.winfo_exists():
                return
            self.retest_btn.config(state="normal")
            drops = None
            paused_de: list[str] = []
            paused_c: list[str] = []
            if code == 0 and self.workbench_id == wid:
                payload = factor_retest.load(wid)
                drops = factor_retest.grade_drops(before, payload or {}) if payload else None
                if drops:
                    # D/E 直接剔除 = 放回观察库（不删档案，可恢复）
                    for fid, old, new in drops["to_de"]:
                        factor_silence.return_to_obs(
                            wid, fid, note="重测掉级D/E，自动放回观察库；档案保留，可放回候选库")
                        paused_de.append(f"{fid} {old}→{new}")
                    # C 级询问：确认后放回观察库，否则保留并标注新评级
                    if drops["to_c"]:
                        shown = "、".join(f"{f}{o}→{n}" for f, o, n in drops["to_c"][:12])
                        more = f" 等{len(drops['to_c'])}项" if len(drops["to_c"]) > 12 else ""
                        if messagebox.askyesno(
                                "C 级询问",
                                f"以下因子从 A/B 掉到 C：{shown}{more}。\n\n"
                                "是否放回观察库？\n是 = 放回观察库（不删除；不参与生成/实测/搜索/重测，"
                                "可放回候选库）；否 = 保留在候选库，仅标注新评级。",
                                parent=self.win):
                            for fid, old, new in drops["to_c"]:
                                factor_silence.return_to_obs(
                                    wid, fid, note="重测掉级C，经询问确认放回观察库；可恢复")
                                paused_c.append(f"{fid} {old}→{new}")
                    self._reload_taxonomy()
            elif self.workbench_id == wid:
                self._reload_taxonomy()
            if code == 0:
                parts = [f"{wid} 候选池重测完成；{self._tax_status_text()}。"]
                if paused_de:
                    parts.append(f"掉级D/E自动放回观察库 {len(paused_de)} 项（不删档案，可放回候选库）。")
                if drops and drops["to_c"]:
                    if paused_c:
                        parts.append(f"掉级C经询问已放回观察库 {len(paused_c)} 项。")
                    else:
                        parts.append(f"{len(drops['to_c'])} 项掉到C，已按你的选择保留并标注新评级。")
                if drops and drops["old_prod_drops"]:
                    shown = "、".join(f"{f}{o}→{n}" for f, o, n in drops["old_prod_drops"][:6])
                    parts.append(f"生产因子（OLD）掉级只提示不自动处理：{shown}。")
                if drops and drops["not_retested"]:
                    parts.append(f"{len(drops['not_retested'])} 项未参与重测"
                                 "（暂停/已放回观察库，评级沿用旧表，不计为掉级）。")
                if drops is not None and not paused_de and not (drops["to_c"] or drops["old_prod_drops"]):
                    parts.append("本次无掉级变动。")
                parts.append("观察库、原27只基线、历史报告均未动。")
                self.detail_var.set("".join(parts))
            else:
                if self.workbench_id == wid:
                    self.tax_status.config(text="评级：重测失败，仍用原表")
                messagebox.showwarning("重测失败", (out or "无输出")[-1200:], parent=self.win)

        self.win.after(500, poll)

    def _retest_observation(self):
        if getattr(self, "_retest_busy", False):
            return
        doc = self.workbenches.get(self.workbench_id) or {}
        n = len(doc.get("symbols") or [])
        if n < 8:
            messagebox.showwarning("标的不足", f"本工作台只有 {n} 只标的；横截面至少 8 只。",
                                   parent=self.win)
            return
        try:
            missing = observation_retest.missing_symbols(doc.get("symbols") or [])
        except Exception:
            missing = []
        if missing:
            shown = "、".join(missing[:10]) + (" 等" if len(missing) > 10 else "")
            messagebox.showwarning(
                "标的池超出研究池",
                f"本工作台标的池含 {len(missing)} 只旧研究池没有的标的：{shown}。\n"
                "观察库 2000 条因子值只在旧研究池（20261115_pool33）上计算，"
                "这些标的没有研究值；实测只能测 OLD1~8 等当前面板因子，"
                "几秒完成、候选库没变化就是这个原因。\n\n"
                "请先到「标的池」移出这些标的，再回来实测。", parent=self.win)
            return
        prev_meta = self.obs_meta or {}
        last_dur = prev_meta.get("duration_sec")
        if isinstance(last_dur, (int, float)) and last_dur > 0:
            eta = (f"上次全量实测 {prev_meta.get('measured_count', '—')} 项用时约 "
                   f"{_fmt_dur(last_dur)}；本次预计约 {_fmt_dur(last_dur * 1.1)}。")
        else:
            eta = "首次实测较慢，预计约 4~8 分钟（以后按上次实际耗时估算）。"
        if not messagebox.askyesno(
                "测观察库全量",
                f"观察库 {len(self.catalog)} 条全部按工作台 {doc.get('name') or self.workbench_id} 实测。\n"
                "测完后，新 A/B 级先与现有候选库自动查重（同系列 + |r|≥0.95 近重复，"
                "含 53 基线与已晋级项），重复项留观察库不询问；"
                "通过查重的新 A/B 级再询问：加入候选库还是留在观察库；"
                "C 只贴标签不晋级；D/E 留观察库。\n"
                f"{eta}\n需要读取旧研究库的 2000 条因子值，耗时较长；现在开始？",
                parent=self.win):
            return
        wid = self.workbench_id
        prior_ids = set(self.tax)
        self._retest_busy = True
        self._obs_retest_t0 = time.time()
        self.retest_btn.config(state="disabled")
        if hasattr(self, "obs_retest_btn"):
            self.obs_retest_btn.config(state="disabled")
        self.tax_status.config(text="观察库：全量实测中… 已用 00:00")
        q = queue.Queue()

        def worker():
            try:
                proc = subprocess.run(
                    cli_prefix() + [
                     "factor-observation-retest", "--workbench", wid],
                    cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8")
                q.put((proc.returncode, (proc.stdout or "") + (proc.stderr or "")))
            except Exception as exc:
                q.put((-1, str(exc)))

        threading.Thread(target=worker, daemon=True).start()

        def poll():
            try:
                code, out = q.get_nowait()
            except queue.Empty:
                if self.win.winfo_exists():
                    el = max(0, int(time.time() - getattr(self, "_obs_retest_t0", time.time())))
                    self.tax_status.config(
                        text=f"观察库：全量实测中… 已用 {el // 60:02d}:{el % 60:02d}")
                    self.win.after(700, poll)
                return
            self._retest_busy = False
            if not self.win.winfo_exists():
                return
            self.retest_btn.config(state="normal")
            if hasattr(self, "obs_retest_btn"):
                self.obs_retest_btn.config(state="normal")
            try:
                self._obs_retest_finish(code, out, wid, prior_ids)
            except Exception as exc:
                import traceback
                if self.workbench_id == wid:
                    self.tax_status.config(text="观察库：实测完成但收尾出错")
                messagebox.showwarning(
                    "观察库收尾出错",
                    f"{exc}\n\n{traceback.format_exc(limit=6)[-1200:]}", parent=self.win)

        self.win.after(700, poll)

    def _obs_retest_finish(self, code, out, wid, prior_ids):
        refused: list[str] = []
        if code in (0, 3) and self.workbench_id == wid:
            base_ids = set(factor_retest.candidate_ids())
            new_rows = factor_observation.new_promotions(wid, prior_ids, base_ids)
            if new_rows:
                cur = observation_curation.load(wid) or {}
                if "kept_ids" in cur:
                    note = "（与候选库已有因子不重合、已通过相关性查重）"
                else:
                    note = "（注意：晋级查重档案缺失，本列表未与候选库查重过滤）"
                shown = "、".join(f"{r['id']}（{r.get('原评级')}）" for r in new_rows[:12])
                more = f" 等{len(new_rows)}项" if len(new_rows) > 12 else ""
                if not messagebox.askyesno(
                        "观察库晋级询问",
                        f"本次实测发现 {len(new_rows)} 个新 A/B 级因子{note}：{shown}{more}。\n\n"
                        "是否加入候选库？\n是 = 加入（自动按同系列/相关性去重，每风格≤30）；"
                        "否 = 全部留在观察库（暂停晋级，之后可在静默库恢复）。",
                        parent=self.win):
                    for r in new_rows:
                        factor_silence.pause(
                            wid, r["id"], note="观察库晋级询问：选择不加入，留在观察库；可恢复")
                        refused.append(r["id"])
        if self.workbench_id == wid:
            self._reload_taxonomy()
        if code in (0, 3):
            m = self.obs_meta or {}
            promoted = sum(1 for f in self.tax.values()
                           if f.get("来源") == "观察库自动评级")
            parts = [f"观察库实测完成：测 {m.get('measured_count', 0)}/{m.get('catalog_count', 0)}，"
                     f"候选库现有晋级 {promoted} 项。"]
            dur = m.get("duration_sec")
            if isinstance(dur, (int, float)) and dur > 0:
                parts.append(f"本次用时约 {_fmt_dur(dur)}。")
            cur = observation_curation.load(wid) or {}
            if "kept_ids" in cur:
                parts.append(
                    f"晋级查重：{cur.get('raw_promoted', 0)} 项候选 → 保留 {cur.get('kept', 0)} 项"
                    f"（与现有候选库重复 {cur.get('dropped_vs_candidate', 0)} 项已留观察库）。")
            miss = m.get("missing_count")
            total = m.get("catalog_count") or 0
            if total and isinstance(miss, int) and miss / max(1, total) > 0.5:
                parts.append(
                    f"注意：{miss}/{total} 项因子值缺失未实测（标的池含旧研究池没有的标的时会出现）。")
            if refused:
                parts.append(f"按你的选择不加入 {len(refused)} 项，已暂停并留在观察库（静默库可恢复）。")
            self.detail_var.set("".join(parts))
            if code == 3:
                if self.workbench_id == wid:
                    self.tax_status.config(text="观察库：评级完成，但晋级查重失败")
                messagebox.showwarning("晋级查重失败", (out or "无输出")[-1200:], parent=self.win)
        else:
            if self.workbench_id == wid:
                self.tax_status.config(text="观察库：实测失败，仍用原表")
            messagebox.showwarning("观察库实测失败", (out or "无输出")[-1200:], parent=self.win)

    @staticmethod
    def _win_text(v):
        v = str(v or "")
        for k in ("短", "中", "长"):
            if v.startswith(k):
                return k + "窗"
        return "—"

    def _pick_card(self, event, fid):
        ctrl = bool(getattr(event, "state", 0) & 0x0004)
        sel = set(getattr(self, "_cand_sel", set()) or set())
        if ctrl:
            if fid in sel:
                sel.discard(fid)
            else:
                sel.add(fid)
        else:
            sel = {fid}
        self._cand_sel = {x for x in sel if x in self.tax}
        self._cand_selected = fid
        if hasattr(self, "cand_play_btn"):
            self.cand_play_btn.state(["!disabled"])
        f = self.tax.get(fid, {})
        lines = [f"{f.get('中文名', fid)}（{fid}）", factor_tags.full(fid, table=self.tax)]
        if len(self._cand_sel) > 1:
            shown = "、".join(str(self.tax.get(x, {}).get("中文名") or x)
                              for x in sorted(self._cand_sel)[:8])
            more = f" 等{len(self._cand_sel)}项" if len(self._cand_sel) > 8 else ""
            lines.insert(0, f"已选中 {len(self._cand_sel)} 项：{shown}{more}"
                            "（Ctrl+点选加减；点「放回观察库」处理选中项）")
        if fid in self.silent:
            lines.insert(1, "静默状态：已暂停（不参与批量生成、单/多组合实测、自动找搭配和评级重测；"
                            "已保存组合含它会拒绝实测）")
        try:
            doc = factor_playbook.sync(self.workbench_id, table=self._playbook_payload())
            item = (doc.get("factors") or {}).get(fid) or {}
            formula = (item.get("制作逻辑") or {}).get("公式")
            if formula:
                lines.append(f"公式：{formula}")
        except Exception:
            pass
        for key in ("IC原", "IC中性", "t中性", "分层单调", "Q5-Q1", "分段一致", "正交后IC"):
            if f.get(key) is not None:
                lines.append(f"{key}：{f[key]}")
        lines.append("→ 点下方「查看因子说明书」看分类、制作逻辑、计算排列和备注。")
        self.cand_detail.configure(state="normal")
        self.cand_detail.delete("1.0", "end")
        self.cand_detail.insert("1.0", "\n".join(lines))
        self.cand_detail.configure(state="disabled")
        self._draw_cards()

    def _open_candidate_playbook(self):
        fid = getattr(self, "_cand_selected", None)
        if not fid:
            messagebox.showinfo("先选因子", "先在候选库点一张卡片，再打开因子说明书。", parent=self.win)
            return
        self._show_playbook(fid)

    def _show_playbook(self, fid):
        """独立说明书窗口：自动内容 + 个人备注；重建说明书不覆盖备注。"""
        try:
            doc = factor_playbook.sync(self.workbench_id, table=self._playbook_payload())
        except Exception as exc:
            messagebox.showwarning("说明书生成失败", str(exc), parent=self.win)
            return
        item = (doc.get("factors") or {}).get(fid)
        if not item:
            messagebox.showwarning("说明书缺失", f"{fid} 不在当前候选说明书里；先刷新候选库。", parent=self.win)
            return
        if getattr(self, "_playbook_win", None) is not None:
            try:
                if self._playbook_win.winfo_exists():
                    self._playbook_win.destroy()
            except Exception:
                pass
        win = tk.Toplevel(self.win)
        self._playbook_win = win
        win.title(f"因子说明书 · {fid}")
        win.geometry("940x640")
        win.minsize(760, 600)
        win.configure(bg=BG)
        head = ttk.Frame(win)
        head.pack(fill="x", padx=14, pady=(12, 4))
        ttk.Label(head, text=f"{item.get('中文名') or fid}（{fid}）",
                  font=("Microsoft YaHei", 15, "bold")).pack(side="left")
        grade = str((item.get("分类标签") or {}).get("等级") or "未评")
        ttk.Label(head, text=f"{grade}级 · {item.get('风格') or '—'}",
                  foreground=GRADE_COLORS.get(grade, "#8a8f96"),
                  font=("Microsoft YaHei", 10, "bold")).pack(side="left", padx=10)
        status = ttk.Label(head, text="", foreground=MUTED)
        status.pack(side="right")

        # 底部操作条先占位，页签区再填充剩余空间，避免按钮被挤出窗口。
        foot = ttk.Frame(win)
        foot.pack(side="bottom", fill="x", padx=14, pady=(0, 40))

        nb = ttk.Notebook(win)
        nb.pack(fill="both", padx=14, pady=6)
        from tkinter import scrolledtext
        tabs = {}
        for key, title in (("overview", "分类与评级"), ("logic", "制作逻辑"),
                           ("calc", "计算与排列"), ("notes", "我的备注")):
            frame = ttk.Frame(nb)
            nb.add(frame, text=title)
            if key == "notes":
                note_box = scrolledtext.ScrolledText(frame, wrap="word", bg="#fffdf8",
                                                     relief="flat", font=("Microsoft YaHei", 10))
            else:
                note_box = scrolledtext.ScrolledText(frame, wrap="word", bg="#fffdf8",
                                                     relief="flat", font=("Microsoft YaHei", 10))
                note_box.configure(state="disabled")
            note_box.pack(fill="both", expand=True)
            tabs[key] = note_box
        notes_path = factor_playbook.notes_path(self.workbench_id)
        source_path = (item.get("来源") or {}).get("源码") or (item.get("来源") or {}).get("定义文档") or ""

        def set_readonly(box, text):
            box.configure(state="normal")
            box.delete("1.0", "end")
            box.insert("1.0", text)
            box.configure(state="disabled")

        def load_content(force=False):
            nonlocal doc, item
            if force:
                doc = factor_playbook.sync(self.workbench_id, table=self.tax, force=True)
                item = (doc.get("factors") or {}).get(fid) or item
            set_readonly(tabs["overview"], factor_playbook.overview_text(item))
            set_readonly(tabs["logic"], factor_playbook.logic_text(item))
            set_readonly(tabs["calc"], factor_playbook.calc_text(item))
            try:
                note = factor_playbook.read_note(self.workbench_id, fid)
            except Exception:
                note = ""
            tabs["notes"].delete("1.0", "end")
            tabs["notes"].insert("1.0", note)

        def save_note():
            try:
                factor_playbook.save_note(self.workbench_id, fid, tabs["notes"].get("1.0", "end-1c"))
                status.config(text="备注已保存到本地 notes；重开说明书会保留。")
            except Exception as exc:
                messagebox.showwarning("备注保存失败", str(exc), parent=win)

        def refresh():
            try:
                load_content(force=True)
                status.config(text="已按当前因子目录/评级重建自动说明；备注未改动。")
            except Exception as exc:
                messagebox.showwarning("刷新失败", str(exc), parent=win)

        def open_source():
            p = Path(source_path) if source_path else None
            if not p or not p.exists():
                messagebox.showinfo("没有可打开文件", "该因子没有本地定义/源码路径。", parent=win)
                return
            try:
                os.startfile(str(p))
            except Exception as exc:
                messagebox.showwarning("打开失败", str(exc), parent=win)

        load_content()
        ttk.Button(foot, text="保存备注", command=save_note).pack(side="left")
        ttk.Button(foot, text="刷新自动说明", command=refresh).pack(side="left", padx=6)
        src_btn = ttk.Button(foot, text="打开定义/源码", command=open_source)
        src_btn.pack(side="left", padx=6)
        if not source_path or not Path(source_path).exists():
            src_btn.state(["disabled"])
        ttk.Label(foot, text=f"备注文件：{notes_path}", foreground=MUTED,
                  font=("Microsoft YaHei", 8)).pack(side="left", padx=10)
        ttk.Button(foot, text="关闭", command=win.destroy).pack(side="right")

    # ---------- 组合工作台 / 测试时间窗 ----------

    def _window_text(self):
        return f"截止 {self.window_end}" if self.window_end else "截止 全部"

    def _time_window_dialog(self):
        cfg = workbench.cfg_for(self.workbench_id, self.cfg)
        try:
            latest = str(combo_perf.latest_trading_date(cfg).date())
        except Exception as exc:
            messagebox.showwarning("没有行情", f"无法确定 {self.workbench_id} 的最新交易日：\n{exc}",
                                   parent=self.win)
            return
        cur = self.window_end or latest
        top = tk.Toplevel(self.win)
        top.title("调整测试交易时间窗")
        top.transient(self.win)
        top.geometry("540x260+60+60")
        ttk.Label(top, text="只改变搜索/实测的截止日；截止日之后的行情不会加载，不会参与因子、IC、换仓或收益计算。",
                  foreground=MUTED, wraplength=500).pack(fill="x", padx=14, pady=(12, 4))
        ttk.Label(top, text=f"本工作台最新交易日：{latest}；当前：{self._window_text()}",
                  font=("Microsoft YaHei", 10, "bold")).pack(fill="x", padx=14, pady=(2, 8))
        row = ttk.Frame(top)
        row.pack(fill="x", padx=14, pady=4)
        ttk.Label(row, text="截止日").pack(side="left")
        date_var = tk.StringVar(value=cur)
        ttk.Entry(row, textvariable=date_var, width=14).pack(side="left", padx=6)
        status = ttk.Label(top, text="", foreground=MUTED, wraplength=500)
        status.pack(fill="x", padx=14, pady=(4, 0))

        def apply(value=None):
            raw = date_var.get().strip() if value is None else str(value)
            try:
                norm = combo_perf.normalize_as_of(cfg, raw)
            except ValueError as exc:
                messagebox.showwarning("日期不可用", str(exc), parent=top)
                return
            if norm is None:
                norm = latest
            if norm >= latest:
                self.window_end = None
                date_var.set(latest)
                status.config(text="使用全部历史（最新交易日）")
            else:
                self.window_end = norm
                date_var.set(norm)
                status.config(text=f"已设为 {norm}；自动找搭配/实测将只使用该日及以前数据")
            self.window_label.config(text=self._window_text())
            self.detail_var.set(f"测试时间窗：{self._window_text()}；切换后重新搜索/实测才会生效。")

        def shift(months):
            raw = date_var.get().strip() or latest
            try:
                base = combo_perf.parse_as_of(raw)
                target = combo_perf.month_end(combo_perf.shift_month(base.date(), months))
                norm = combo_perf.normalize_as_of(cfg, target)
            except Exception as exc:
                messagebox.showwarning("日期不可用", str(exc), parent=top)
                return
            if norm is None:
                norm = latest
            self.window_end = None if norm >= latest else norm
            date_var.set(norm)
            self.window_label.config(text=self._window_text())
            status.config(text=f"{'-' if months < 0 else '+'}{abs(months)} 月 → {norm}")
            self.detail_var.set(f"测试时间窗：{self._window_text()}；切换后重新搜索/实测才会生效。")

        btns = ttk.Frame(top)
        btns.pack(fill="x", padx=14, pady=(12, 10))
        ttk.Button(btns, text="−1 月", command=lambda: shift(-1)).pack(side="left")
        ttk.Button(btns, text="+1 月", command=lambda: shift(1)).pack(side="left", padx=6)
        ttk.Button(btns, text="最新", command=lambda: apply(latest)).pack(side="left", padx=(14, 0))
        ttk.Button(btns, text="应用", command=apply).pack(side="right")
        ttk.Button(btns, text="关闭", command=top.destroy).pack(side="right", padx=6)
        top.update_idletasks()

    def _build_work(self):
        bar = ttk.Frame(self.tab_work)
        bar.pack(fill="x", pady=(6, 0))
        ttk.Label(bar, text="组合").pack(side="left")
        self.pack_box = ttk.Combobox(bar, state="readonly", width=30, values=self._spec_labels())
        self.pack_box.set(self._spec_label(self.pack_id))
        self.pack_box.pack(side="left", padx=6)
        self.pack_box.bind("<<ComboboxSelected>>", self._switch_pack)
        ttk.Button(bar, text="新建", command=self._new_pack).pack(side="left", padx=2)
        ttk.Button(bar, text="重命名", command=self._rename_pack).pack(side="left", padx=2)
        ttk.Button(bar, text="删除", command=self._delete_pack).pack(side="left", padx=2)
        self.window_label = ttk.Label(bar, text=self._window_text(), foreground=MUTED)
        self.window_label.pack(side="left", padx=6)
        self.work_count = ttk.Label(bar, text="", foreground=MUTED)
        self.work_count.pack(side="left", padx=10)
        ttk.Button(bar, text="保存组合", command=self._save_pack).pack(side="right")

        bar_ops = ttk.Frame(self.tab_work)
        bar_ops.pack(fill="x", pady=(4, 0))
        ttk.Button(bar_ops, text="批量生成", command=self._batch_generate_dialog).pack(side="left", padx=2)
        ttk.Button(bar_ops, text="单/多组合实测", command=self._batch_run_dialog).pack(side="left", padx=2)
        ttk.Button(bar_ops, text="实盘版", command=lambda: live_ui.open_live_dialog(self)).pack(side="left", padx=2)
        ttk.Button(bar_ops, text="持仓", command=self._holdings_dialog).pack(side="left", padx=2)
        ttk.Button(bar_ops, text="筹码拥挤度", command=self._crowding_dialog).pack(side="left", padx=2)
        ttk.Button(bar_ops, text="自动找搭配", command=self._search_dialog).pack(side="left", padx=2)
        ttk.Button(bar_ops, text="搜索严选", command=lambda: strict_search_ui.open_strict_search_dialog(self)).pack(side="left", padx=2)
        ttk.Button(bar_ops, text="测试时间窗", command=self._time_window_dialog).pack(side="left", padx=2)
        ttk.Button(bar_ops, text="虚拟实盘评估", command=self._virtual_eval_dialog).pack(side="left", padx=2)

        bar2 = ttk.Frame(self.tab_work)
        bar2.pack(fill="x", pady=(4, 4))
        ttk.Label(bar2, text="权重模式").pack(side="left")
        self.mode_box = ttk.Combobox(bar2, state="readonly", width=14,
                                     values=tuple(MODE_UI))
        self.mode_box.set(MODE_CODE.get(self.weight_mode, "仅方向等权"))
        self.mode_box.pack(side="left", padx=6)
        self.mode_box.bind("<<ComboboxSelected>>", self._on_mode_change)
        ttk.Label(bar2, text="优先级").pack(side="left", padx=(10, 0))
        self.prio_var = tk.StringVar(value=str(self.priority))
        ttk.Spinbox(bar2, from_=0, to=99, width=4, textvariable=self.prio_var).pack(side="left", padx=4)
        ttk.Button(bar2, text="改权重", command=lambda: self._edit_weights(force=True)).pack(side="left", padx=6)
        ttk.Label(bar2, text="次序决定合成顺序；权重按 |w| 归一；上限回撤 −25% · 实测 −21.6%",
                  foreground=MUTED).pack(side="left", padx=8)

        bar3 = ttk.Frame(self.tab_work)
        bar3.pack(fill="x", pady=(0, 4))
        spec = self.specs.get(self.pack_id) or {}
        ttk.Label(bar3, text="集中度").pack(side="left")
        self.tf_var = tk.StringVar(value=f"{float(spec.get('top_frac') or 0.25):.2f}")
        ttk.Spinbox(bar3, from_=0.05, to=0.50, increment=0.05, width=5,
                    textvariable=self.tf_var).pack(side="left", padx=4)
        ttk.Label(bar3, text="换仓日").pack(side="left", padx=(8, 0))
        self.st_var = tk.StringVar(value=str(int(spec.get("rebalance_days") or 20)))
        ttk.Spinbox(bar3, from_=5, to=60, increment=5, width=5,
                    textvariable=self.st_var).pack(side="left", padx=4)
        ttk.Label(bar3, text="费率bp").pack(side="left", padx=(8, 0))
        self.fee_var = tk.StringVar(value=f"{float(spec.get('fee_oneway') or 0.001) * 1e4:.0f}")
        ttk.Spinbox(bar3, from_=0, to=30, increment=1, width=5,
                    textvariable=self.fee_var).pack(side="left", padx=4)
        ttk.Button(bar3, text="研究台（参数网格 / 单因子剔除）",
                   command=self._research_dialog).pack(side="left", padx=(12, 0))

        body = ttk.Panedwindow(self.tab_work, orient="horizontal")
        body.pack(fill="both", expand=True)
        left = ttk.Frame(body)
        right = ttk.Frame(body)
        body.add(left, weight=2)
        body.add(right, weight=3)

        ttk.Label(left, text="已选（顺序即合成顺序）").pack(anchor="w")
        cols = ("dir", "weight", "grade")
        self.sel_tree = ttk.Treeview(left, columns=cols, show="tree headings", height=16, style="Lib.Treeview")
        self.sel_tree.heading("#0", text="因子")
        self.sel_tree.column("#0", width=210)
        for key, title, width in (("dir", "方向", 50), ("weight", "权重", 60), ("grade", "等级", 50)):
            self.sel_tree.heading(key, text=title)
            self.sel_tree.column(key, width=width, anchor="center")
        for g, color in (("A", "#eaf1f7"), ("B", "#eef5f9"), ("C", "#faf2e0"),
                         ("D", "#fbeae4"), ("E", "#f8e4e2"), ("未评", "#f0f0f0")):
            self.sel_tree.tag_configure(f"g{g}", background=color)
        self.sel_tree.pack(fill="both", expand=True)
        btns = ttk.Frame(left)
        btns.pack(fill="x", pady=4)
        for text, cmd in (("上移", lambda: self._move(-1)), ("下移", lambda: self._move(1)),
                          ("移除", self._remove)):
            ttk.Button(btns, text=text, command=cmd).pack(side="left", padx=2)

        rbar = ttk.Frame(right)
        rbar.pack(fill="x")
        self.work_src = tk.StringVar(value="候选库")
        for text in ("候选库", "观察库"):
            ttk.Radiobutton(rbar, text=text, value=text, variable=self.work_src,
                            command=self._fill_avail).pack(side="left")
        self.work_query = tk.StringVar()
        ttk.Entry(rbar, textvariable=self.work_query, width=24).pack(side="left", padx=6)
        self.work_query.trace_add("write", lambda *_: self._fill_avail())
        self.avail_tree = ttk.Treeview(right, columns=("grade", "style"), show="tree headings", height=16, style="Lib.Treeview")
        self.avail_tree.heading("#0", text="未选")
        self.avail_tree.column("#0", width=250)
        self.avail_tree.heading("grade", text="等级")
        self.avail_tree.column("grade", width=50, anchor="center")
        self.avail_tree.heading("style", text="风格")
        self.avail_tree.column("style", width=80)
        for g, color in (("A", "#eaf1f7"), ("B", "#eef5f9"), ("C", "#faf2e0"),
                         ("D", "#fbeae4"), ("E", "#f8e4e2"), ("未评", "#f0f0f0")):
            self.avail_tree.tag_configure(f"g{g}", background=color)
        self.avail_tree.pack(fill="both", expand=True)
        abtn = ttk.Frame(right)
        abtn.pack(fill="x", pady=4)
        ttk.Button(abtn, text="加入 →", command=self._add_selected).pack(side="left")
        self.work_note = ttk.Label(right, text=f"超 30 项、重复因子会拦截；静默 {len(self.silent & set(self.tax))} 项不可加入或实测。", foreground=MUTED)
        self.work_note.pack(anchor="w")

        self.detail_label = ttk.Label(self.tab_work, textvariable=self.detail_var, foreground=MUTED, wraplength=1100)
        self.detail_label.pack(fill="x", pady=(6, 0))
        self._refresh_work()

    def _refresh_work(self):
        self.sel_tree.delete(*self.sel_tree.get_children())
        n = max(1, len(self.members))
        for i, fid in enumerate(self.members):
            f = self.tax.get(fid, {})
            name = f.get("中文名") or self.catalog.get(fid, {}).get("name", fid)
            direction = str(f.get("方向") or "—")
            g = self._grade(fid) if fid in self.tax else "未评"
            if self.weight_mode == "custom":
                wt = f"{self.weights.get(fid, 0.0):+.2f}"
            elif self.weight_mode == "ic":
                wt = "IC"
            else:
                wt = f"{100 / n:.1f}%"
            self.sel_tree.insert("", "end", iid=fid, text=f"{i + 1}  {name}（{fid}）",
                                 values=("反" if direction.startswith("反") else "正", wt, g),
                                 tags=(f"g{g}",))
        self.work_count.config(text=f"已选 {len(self.members)} / 30 · 优先级 {self.priority}")
        self._fill_avail()

    def _fill_avail(self):
        self.avail_tree.delete(*self.avail_tree.get_children())
        q = self.work_query.get().strip().casefold()
        src = self.work_src.get()
        if src == "候选库":
            pool = [v for v in self.tax.values() if v["id"] not in getattr(self, "silent", set())]
        else:
            pool = [{"id": k, "name": v.get("name", ""), "category": v.get("category", "")}
                    for k, v in self.catalog.items()]
        pool.sort(key=lambda f: (GRADE_ORDER.get(self._grade(f["id"]) if f["id"] in self.tax else "未评", 9),
                                 -abs(f.get("IC中性") or 0)))
        shown = 0
        for f in pool:
            fid = f["id"] if "id" in f else f.get("id")
            if not fid or fid in self.members:
                continue
            label = f"{f.get('中文名') or f.get('name', '')}（{fid}）"
            if q and not all(w in f"{fid} {label} {f.get('风格', '')} {f.get('category', '')}".casefold() for w in q.split()):
                continue
            g = self._grade(fid) if fid in self.tax else "未评"
            self.avail_tree.insert("", "end", iid=fid, text=label,
                                   values=(g, f.get("风格") or f.get("category", "")), tags=(f"g{g}",))
            shown += 1
            if src == "观察库" and shown >= 200:
                break

    def _add_selected(self):
        ids = list(self.avail_tree.selection())
        self._add_to_pack(ids)

    def _add_to_pack(self, ids):
        self._refresh_silence()
        ids = [i for i in ids if i]
        if not ids:
            return
        silent = [i for i in ids if i in self.silent]
        if silent:
            messagebox.showwarning(
                "因子已暂停",
                f"{len(silent)} 项因子已转入当前工作台静默库，不能加入组合：\n"
                + "、".join(silent[:8]) + ("…" if len(silent) > 8 else "")
                + "\n先到候选卡片点「恢复使用」，再重新加入。",
                parent=self.win)
            ids = [i for i in ids if i not in silent]
            if not ids:
                return
        blocked = [i for i in ids if i in self.tax and not factor_registry.is_runnable(i)]
        if blocked:
            messagebox.showwarning(
                "待执行适配",
                f"{len(blocked)} 项观察库晋级因子当前没有执行器，只做候选展示，暂不能加入组合：\n"
                + "、".join(blocked[:8]) + ("…" if len(blocked) > 8 else ""),
                parent=self.win)
            ids = [i for i in ids if i not in blocked]
        unseen = [i for i in ids if i not in self.tax]
        if unseen:
            ok = messagebox.askyesno("未建档因子", f"{len(unseen)} 项未建档，加入后可能无法执行。继续？", parent=self.win)
            if not ok:
                return
        merged = list(dict.fromkeys(self.members + ids))
        if len(merged) > 30:
            messagebox.showwarning("超出上限", "组合上限 30 项。", parent=self.win)
            return
        self.members = merged
        self._refresh_work()
        self.detail_var.set(f"已加入 {len(ids)} 项，记得点「保存组合」。")

    def _remove(self):
        drop = set(self.sel_tree.selection())
        if not drop:
            return
        self.members = [m for m in self.members if m not in drop]
        self._refresh_work()

    def _move(self, delta):
        sel = self.sel_tree.selection()
        if not sel:
            return
        fid = sel[0]
        i = self.members.index(fid) if fid in self.members else -1
        j = i + delta
        if i < 0 or not 0 <= j < len(self.members):
            return
        self.members[i], self.members[j] = self.members[j], self.members[i]
        self._refresh_work()
        self.sel_tree.selection_set(fid)

    def _save_pack(self):
        self._refresh_silence()
        silent = [fid for fid in self.members if fid in self.silent]
        if silent:
            messagebox.showwarning(
                "组合含静默因子",
                f"当前组合含 {len(silent)} 项已暂停因子，不能保存/实测：\n"
                + "、".join(silent[:8]) + ("…" if len(silent) > 8 else "")
                + "\n请先在候选库恢复使用，或把成员移除。",
                parent=self.win)
            return
        previous = deepcopy(fp.state(self.cfg))
        spec = {"id": self.pack_id, "name": self.pack_name, "factors": list(self.members),
                "weight_mode": self.weight_mode, "weights": dict(self.weights),
                "top_frac": float(self.tf_var.get()),
                "rebalance_days": int(float(self.st_var.get())),
                "fee_oneway": float(self.fee_var.get()) / 1e4,
                "priority": int(self.prio_var.get() or 50), "workbench": self.workbench_id,
                "note": "界面保存"}
        try:
            path = combo_specs.save_spec(spec)
        except Exception as exc:
            messagebox.showwarning("规格未写入", f"{exc}", parent=self.win)
            return
        ok, msg = fp.save_pack(self.pack_name, self.members, pack_id=self.pack_id, previous=previous,
                               workbench_id=self.workbench_id)
        self.cfg = load_config()
        self.specs = combo_specs.load_specs(self.cfg, wid=self.workbench_id)
        self.pack_box.configure(values=self._spec_labels())
        self.pack_box.set(self._spec_label(self.pack_id))
        if ok:
            self.detail_var.set(f"已保存：{len(self.members)} 项 → {path.name}（同时更新注册表）。")
        else:
            messagebox.showwarning("注册表未更新", str(msg), parent=self.win)

    # ---------- 多组合：切换 / 权重 / 优先级 / 批量 ----------

    def _reload_specs(self):
        self.cfg = load_config()
        self.specs = combo_specs.load_specs(self.cfg, wid=self.workbench_id)
        if not self.specs:
            self.pack_id = ""
            self.pack_name = ""
            self.members = []
            self.weight_mode = "sign_equal"
            self.weights = {}
            self.priority = 50
            self.pack_box.configure(values=())
            self.pack_box.set("")
            self.mode_box.set(MODE_CODE.get("sign_equal", "仅方向等权"))
            self.prio_var.set("50")
            self._refresh_work_params()
            return
        if self.pack_id not in self.specs:
            self.pack_id = next(iter(self.specs))
            self._load_pack()
        self.pack_box.configure(values=self._spec_labels())
        self.pack_box.set(self._spec_label(self.pack_id))

    def _spec_labels(self):
        return [self._spec_label(pid) for pid in self.specs]

    def _spec_label(self, pid):
        spec = self.specs.get(pid) or {}
        return f"{spec.get('name', pid)}（{pid}）"

    def _spec_from_label(self, label):
        return label.rsplit("（", 1)[-1].rstrip("）") if "（" in label else label

    def _switch_pack(self, _=None):
        pid = self._spec_from_label(self.pack_box.get())
        if pid not in self.specs:
            return
        self.pack_id = pid
        self._load_pack()
        self.mode_box.set(MODE_CODE.get(self.weight_mode, "仅方向等权"))
        self.prio_var.set(str(self.priority))
        self._refresh_work_params()
        self._refresh_work()

    def _refresh_work_params(self):
        spec = self.specs.get(self.pack_id) or {}
        if hasattr(self, "tf_var"):
            self.tf_var.set(f"{float(spec.get('top_frac') or 0.25):.2f}")
            self.st_var.set(str(int(spec.get("rebalance_days") or 20)))
            self.fee_var.set(f"{float(spec.get('fee_oneway') or 0.001) * 1e4:.0f}")

    def _on_mode_change(self, _=None):
        mode = MODE_UI.get(self.mode_box.get(), "sign_equal")
        if mode == "custom" and not self._edit_weights(force=True):
            self.mode_box.set(self.weight_mode)
            return
        self.weight_mode = mode
        self._refresh_work()

    def _edit_weights(self, force=False):
        if not self.members:
            return False
        top = tk.Toplevel(self.win)
        top.title("自定义因子权重")
        top.transient(self.win)
        top.grab_set()
        ttk.Label(top, text="权重可正可负；运行时按 |w| 归一，只影响打分排序。").pack(fill="x", padx=12, pady=(10, 4))
        body = ttk.Frame(top)
        body.pack(fill="both", expand=True, padx=12)
        entries = {}
        for i, fid in enumerate(self.members):
            ttk.Label(body, text=fid, width=22).grid(row=i, column=0, sticky="w", pady=2)
            var = tk.StringVar(value=str(self.weights.get(fid, 1.0)))
            ttk.Entry(body, textvariable=var, width=10).grid(row=i, column=1, padx=6)
            entries[fid] = var
        result = {"ok": False}

        def ok():
            vals = {}
            try:
                for fid, var in entries.items():
                    vals[fid] = float(var.get())
            except ValueError:
                messagebox.showwarning("权重无效", "权重必须是数字。", parent=top)
                return
            self.weights = vals
            result["ok"] = True
            top.destroy()

        def equal():
            for fid, var in entries.items():
                var.set("1.0")

        btns = ttk.Frame(top)
        btns.pack(fill="x", padx=12, pady=8)
        ttk.Button(btns, text="确定", command=ok).pack(side="right")
        ttk.Button(btns, text="取消", command=top.destroy).pack(side="right", padx=6)
        ttk.Button(btns, text="全设 1", command=equal).pack(side="left")
        top.wait_window()
        return result["ok"]

    def _rename_pack(self):
        spec = dict(self.specs.get(self.pack_id) or {})
        if not spec:
            messagebox.showwarning("没有组合", "当前下拉里没有可重命名的组合。", parent=self.win)
            return
        old_name = str(spec.get("name") or self.pack_id)
        name = simpledialog.askstring("重命名组合", "新的组合名称（id 不变）：",
                                      initialvalue=old_name, parent=self.win)
        if name is None:
            return
        name = name.strip()
        if not name or name == old_name:
            return
        spec["name"] = name
        spec["workbench"] = self.workbench_id
        try:
            path = combo_specs.save_spec(spec)
        except Exception as exc:
            messagebox.showwarning("改名未写入", f"{exc}", parent=self.win)
            return
        self.pack_name = name
        self.specs = combo_specs.load_specs(self.cfg, wid=self.workbench_id)
        self.pack_box.configure(values=self._spec_labels())
        self.pack_box.set(self._spec_label(self.pack_id))
        self.detail_var.set(f"已改名：{old_name} → {name}（id 仍为 {self.pack_id}，{path.name}）。")

    def _delete_pack(self):
        spec = dict(self.specs.get(self.pack_id) or {})
        if not spec:
            messagebox.showwarning("没有组合", "当前下拉里没有可删除的组合。", parent=self.win)
            return
        pid = self.pack_id
        name = str(spec.get("name") or pid)
        if fp.is_protected(pid):
            messagebox.showwarning(
                "组合只读",
                f"「{name}」（{pid}）是内置/榜单/基准组合，不能删除。",
                parent=self.win)
            return
        used = [p for p in (self.cfg.get("profiles") or {})
                if fp.binding(self.cfg, p) == pid]
        if used:
            messagebox.showwarning(
                "仍被使用",
                f"组合仍被策略引用：{'、'.join(used)}。\n请先在其他策略里改掉引用再删除。",
                parent=self.win)
            return
        if not messagebox.askyesno(
                "删除组合",
                f"确定从工作台删除「{name}」（{pid}）？\n\n"
                "会从组合下拉移除，并清理 config.json / registry.json。\n"
                "独立组合 JSON 会移到 data/factor_packs/_deleted 备份；只存在于计划里的组合会从计划成员中剔除。\n"
                "未保存的当前改动会丢失；历史实测报告和已有结果不受影响。",
                parent=self.win):
            return
        backup = []
        try:
            backup = combo_specs.delete_spec_files(pid)
        except Exception as exc:
            if backup:
                try:
                    combo_specs.restore_spec_files(backup)
                except Exception as restore_exc:
                    exc = f"{exc}；回滚也失败：{restore_exc}"
            messagebox.showwarning("删除失败", f"组合文件未能清理：{exc}", parent=self.win)
            return
        previous = deepcopy(fp.state(self.cfg))
        ok, msg = fp.delete_pack(pid, previous=previous)
        if not ok:
            try:
                combo_specs.restore_spec_files(backup)
            except Exception as restore_exc:
                msg = f"{msg}；组合文件回滚也失败：{restore_exc}"
            messagebox.showwarning("删除未完成", str(msg), parent=self.win)
            return
        self.cfg = load_config()
        self.specs = combo_specs.load_specs(self.cfg, wid=self.workbench_id)
        if self.specs:
            if self.pack_id not in self.specs:
                self.pack_id = next(iter(self.specs))
            self._load_pack()
            self.pack_box.configure(values=self._spec_labels())
            self.pack_box.set(self._spec_label(self.pack_id))
            self.mode_box.set(MODE_CODE.get(self.weight_mode, "仅方向等权"))
            self.prio_var.set(str(self.priority))
            self._refresh_work_params()
        else:
            self.pack_id = ""
            self.pack_name = ""
            self.members = []
            self.weight_mode = "sign_equal"
            self.weights = {}
            self.priority = 50
            self.pack_box.configure(values=())
            self.pack_box.set("")
            self.mode_box.set(MODE_CODE.get("sign_equal", "仅方向等权"))
            self.prio_var.set("50")
            self._refresh_work_params()
        self._refresh_work()
        moved = any(str(r.get("mode")) == "move" for r in backup)
        if moved:
            backup_note = "组合/空计划文件已移入 data/factor_packs/_deleted 备份。"
        elif backup:
            backup_note = "已从计划成员中移除，原计划副本在 data/factor_packs/_deleted 备份。"
        else:
            backup_note = "没有独立组合 JSON，已清理 config.json / registry.json。"
        self.detail_var.set(f"已删除「{name}」（{pid}）；{backup_note}")

    def _new_pack(self):
        self._refresh_silence()
        silent = [fid for fid in self.members if fid in self.silent]
        if silent:
            messagebox.showwarning(
                "组合含静默因子",
                "新建组合会复制当前成员；下列因子已暂停，不能带入新组合：\n"
                + "、".join(silent[:8]) + ("…" if len(silent) > 8 else "")
                + "\n请先在候选库恢复使用，或把成员移除。", parent=self.win)
            return
        name = simpledialog.askstring("新建组合", "组合名称：", parent=self.win)
        if not name:
            return
        pid = "pack_" + datetime.now().strftime("%H%M%S")
        spec = {"id": pid, "name": name.strip(), "factors": list(self.members),
                "weight_mode": self.weight_mode, "weights": dict(self.weights),
                "top_frac": 0.25, "rebalance_days": 20, "fee_oneway": 0.001,
                "priority": 50, "workbench": self.workbench_id,
                "note": "界面新建（复制当前成员）"}
        combo_specs.save_spec(spec)
        self.pack_id = pid
        self._reload_specs()
        self.pack_box.set(self._spec_label(pid))
        self._load_pack()
        self.mode_box.set(MODE_CODE.get(self.weight_mode, "仅方向等权"))
        self.prio_var.set(str(self.priority))
        self._refresh_work()
        self.detail_var.set(f"已新建「{name}」（复制 {len(self.members)} 项）；改完点保存。")

    def _batch_generate_dialog(self):
        silent = set(self._refresh_silence())
        top = tk.Toplevel(self.win)
        top.title("批量生成组合草案")
        top.transient(self.win)
        top.grab_set()
        fields = [("等级（逗号）", "B,C"), ("风格（空=全部）", ""), ("每套因子数", "10"),
                  ("生成套数", "5"), ("前缀", "trial")]
        vars = {}
        for i, (label, default) in enumerate(fields):
            ttk.Label(top, text=label).grid(row=i, column=0, sticky="w", padx=12, pady=4)
            var = tk.StringVar(value=default)
            ttk.Entry(top, textvariable=var, width=28).grid(row=i, column=1, padx=8)
            vars[label] = var
        ttk.Label(top, text="权重模式").grid(row=len(fields), column=0, sticky="w", padx=12, pady=4)
        mode_var = tk.StringVar(value="sign_equal")
        ttk.Combobox(top, textvariable=mode_var, values=("sign_equal", "ic", "custom"),
                     state="readonly", width=25).grid(row=len(fields), column=1, padx=8)
        ttk.Label(top, text=f"当前工作台静默 {len(silent & set(self.tax))} 项，生成池已自动排除；"
                            "若允许池不足会直接报错。", foreground=MUTED).grid(
            row=len(fields) + 1, column=0, columnspan=2, sticky="w", padx=12, pady=(2, 0))

        def run():
            fresh = set(factor_silence.paused_ids(self.workbench_id))
            try:
                specs = combo_plan.generate(
                    grades=[g.strip() for g in vars["等级（逗号）"].get().split(",") if g.strip()],
                    styles=[s.strip() for s in vars["风格（空=全部）"].get().split(",") if s.strip()],
                    size=int(vars["每套因子数"].get()), count=int(vars["生成套数"].get()),
                    prefix=vars["前缀"].get().strip() or "trial", weight_mode=mode_var.get(), table=self.tax,
                    paused=fresh)
                for s in specs:
                    s["workbench"] = self.workbench_id
                path = combo_specs.save_plan(vars["前缀"].get().strip() or "trial", specs)
            except Exception as exc:
                messagebox.showwarning("生成失败", str(exc), parent=top)
                return
            self._reload_specs()
            self.detail_var.set(f"已生成 {len(specs)} 套草案 → {path.name}；可在「单/多组合实测」里勾选。")
            top.destroy()

        btns = ttk.Frame(top)
        btns.grid(row=len(fields) + 2, column=0, columnspan=2, sticky="ew", padx=12, pady=10)
        ttk.Button(btns, text="生成", command=run).pack(side="right")
        ttk.Button(btns, text="取消", command=top.destroy).pack(side="right", padx=6)
        top.wait_window()

    def _batch_run_dialog(self):
        self._reload_specs()
        self._refresh_silence()
        top = tk.Toplevel(self.win)
        top.title("单 / 多组合实测")
        top.transient(self.win)
        top.geometry("620x460+80+80")
        ttk.Label(top, text="勾选要跑的组合（按住 Ctrl 可多选；多套会出横向对比）。"
                            "含候选静默因子的组合不可实测，列表里已隐藏。").pack(fill="x", padx=12, pady=(10, 4))
        hide_note = tk.StringVar(value="")
        ttk.Label(top, textvariable=hide_note, foreground="#9c6b5e").pack(fill="x", padx=12)
        tbar = ttk.Frame(top)
        tbar.pack(fill="x", padx=12, pady=(0, 2))
        ttk.Label(tbar, text=f"测试截止：{self._window_text()}", foreground="#28694f").pack(side="left")
        ttk.Button(tbar, text="调整测试时间窗", command=self._time_window_dialog).pack(side="left", padx=8)
        listwrap = ttk.Frame(top)
        listwrap.pack(fill="both", expand=True, padx=12)
        box = tk.Listbox(listwrap, selectmode="extended", height=12, width=64)
        paused = set(self.silent)
        all_ids = list(self.specs)
        hidden = [pid for pid in all_ids
                  if set((self.specs.get(pid) or {}).get("factors") or []) & paused]
        ids = [pid for pid in all_ids if pid not in hidden]
        if hidden:
            hide_note.set(f"已隐藏 {len(hidden)} 套含静默因子的组合："
                          + "、".join(hidden[:6]) + ("…" if len(hidden) > 6 else ""))
        for pid in ids:
            box.insert("end", self._spec_label(pid))
        ys = ttk.Scrollbar(listwrap, orient="vertical", command=box.yview)
        box.configure(yscrollcommand=ys.set)
        box.pack(side="left", fill="both", expand=True)
        ys.pack(side="right", fill="y")
        if self.pack_id in ids:
            i = ids.index(self.pack_id)
            box.selection_set(i)
            box.see(i)
        rank_var = tk.StringVar(value="优先级")
        rank_map = {"优先级": "priority", "夏普": "sharpe", "年化": "annual", "最大回撤": "maxdd",
                    "卡玛": "calmar", "后40%年化": "oos_annual", "后40%夏普": "oos_sharpe",
                    "后40%回撤": "oos_maxdd"}
        row = ttk.Frame(top)
        row.pack(fill="x", padx=12, pady=6)
        ttk.Label(row, text="排序").pack(side="left")
        ttk.Combobox(row, textvariable=rank_var, values=tuple(rank_map), state="readonly",
                     width=16).pack(side="left", padx=6)
        ttk.Button(row, text="全选", command=lambda: box.selection_set(0, "end")).pack(side="left", padx=(12, 2))
        ttk.Button(row, text="全清", command=lambda: box.selection_clear(0, "end")).pack(side="left", padx=2)
        status = ttk.Label(top, text=f"共 {len(ids)} 套可选", foreground=MUTED)
        status.pack(fill="x", padx=12)

        btns = ttk.Frame(top)
        btns.pack(fill="x", padx=12, pady=10)
        run_btn = ttk.Button(btns, text="开始实测")
        if not ids:
            run_btn.config(state="disabled")
        state = {"done": False, "code": 0, "report": "", "log": None}

        def done():
            if not top.winfo_exists():
                return
            status.config(text=f"结束（exit={state['code']}），日志 {state['log'].name if state['log'] else '—'}")
            report = state["report"]
            if report and Path(report).exists():
                try:
                    os.startfile(report)
                except OSError:
                    pass
                self.detail_var.set(f"实测完成：{report}")
            else:
                self.detail_var.set(f"实测结束但没拿到报告，见日志 {state['log']}")

        def poll():
            if not top.winfo_exists():
                return
            if state["done"]:
                run_btn.config(state="normal")
                done()
            else:
                top.after(200, poll)

        def run():
            picked = [ids[i] for i in box.curselection()]
            fresh = set(factor_silence.paused_ids(self.workbench_id))
            bad = [pid for pid in picked if set((self.specs.get(pid) or {}).get("factors") or []) & fresh]
            if bad:
                messagebox.showwarning("组合含静默因子",
                                       "下列组合在对话框打开后新增了静默成员，不能实测：\n"
                                       + "、".join(bad[:8]), parent=top)
                return
            if not picked:
                messagebox.showwarning("没有可跑组合",
                                       "先勾选至少一套；含静默因子的组合不会出现在可选列表里。",
                                       parent=top)
                return
            cmd = cli_prefix() + [ "combo", "--packs", ",".join(picked),
                   "--rank-by", rank_map[rank_var.get()], "--workbench", self.workbench_id]
            if self.window_end:
                cmd += ["--as-of", self.window_end]
            status.config(text=f"正在跑（截止 {self.window_end or '全部'}）：" + ", ".join(picked))
            log = ROOT / "reports" / f"batch_run_{datetime.now():%Y%m%d_%H%M%S}.log"
            state.update(done=False, code=0, report="", log=log)
            run_btn.config(state="disabled")

            def work():
                flags = 0x08000000 if os.name == "nt" else 0
                try:
                    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                                          errors="replace", creationflags=flags)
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
                for line in text.splitlines():
                    if line.startswith("REPORT_PATH="):
                        report = line.split("=", 1)[1].strip()
                state.update(done=True, code=code, report=report)

            threading.Thread(target=work, daemon=True).start()
            top.after(200, poll)

        run_btn.config(command=run)
        if not ids:
            run_btn.config(state="disabled")
        run_btn.pack(side="right")
        ttk.Button(btns, text="关闭", command=top.destroy).pack(side="right", padx=6)

    def _current_spec(self):
        """把界面当前成员/参数收成一份 spec；改过但没保存也会参与对比。"""
        try:
            top_frac = float(self.tf_var.get())
        except (ValueError, tk.TclError):
            top_frac = 0.25
        try:
            rebalance = int(float(self.st_var.get()))
        except (ValueError, tk.TclError):
            rebalance = 20
        try:
            fee = float(self.fee_var.get()) / 1e4
        except (ValueError, tk.TclError):
            fee = 0.001
        try:
            priority = int(self.prio_var.get() or 50)
        except (ValueError, tk.TclError):
            priority = 50
        spec = dict(self.specs.get(self.pack_id) or {})
        spec.update({"id": self.pack_id, "name": self.pack_name or self.pack_id,
                     "factors": list(self.members), "weight_mode": self.weight_mode,
                     "weights": dict(self.weights), "top_frac": top_frac,
                     "rebalance_days": rebalance, "fee_oneway": fee, "priority": priority,
                     "workbench": self.workbench_id})
        return spec

    def _fund_fetch_dialog(self, top_n=10, on_done=None):
        """独立取数窗口：SEC 13F 前 10/20 基金持仓；后台线程 + 主线程轮询。"""
        from . import fund_holdings as fh

        win = tk.Toplevel(self.win)
        win.title("美国基金 13F 持仓取数")
        win.transient(self.win)
        win.geometry("640x460+120+100")
        win.columnconfigure(0, weight=1)
        win.rowconfigure(3, weight=1)
        ttk.Label(win, text="按 SEC 13F 最新季报取候选机构前 10/20 的持仓；首次下载约 2–5 分钟，缓存 24 小时。",
                  foreground=MUTED, wraplength=600).grid(row=0, column=0, sticky="w", padx=14, pady=(12, 4))
        bar = ttk.Frame(win)
        bar.grid(row=1, column=0, sticky="ew", padx=14, pady=4)
        var = tk.IntVar(value=int(top_n if top_n in (10, 20) else 10))
        ttk.Label(bar, text="取前").pack(side="left")
        ttk.Radiobutton(bar, text="10 只", value=10, variable=var).pack(side="left", padx=2)
        ttk.Radiobutton(bar, text="20 只", value=20, variable=var).pack(side="left", padx=2)
        status = ttk.Label(win, text="等待开始", foreground=MUTED, wraplength=610)
        status.grid(row=2, column=0, sticky="w", padx=14, pady=(2, 4))
        body = ttk.Frame(win)
        body.grid(row=3, column=0, sticky="nsew", padx=14)
        body.columnconfigure(0, weight=1)
        body.rowconfigure(0, weight=1)
        log = tk.Text(body, wrap="word", height=14, state="disabled", font=("Microsoft YaHei", 9))
        ys = ttk.Scrollbar(body, orient="vertical", command=log.yview)
        log.configure(yscrollcommand=ys.set)
        log.grid(row=0, column=0, sticky="nsew")
        ys.grid(row=0, column=1, sticky="ns")

        def append(msg):
            log.configure(state="normal")
            log.insert("end", f"{datetime.now():%H:%M:%S}  {msg}\n")
            log.see("end")
            log.configure(state="disabled")

        q: queue.Queue = queue.Queue()
        running = {"v": False}
        state = {"snap": None}

        def start():
            if running["v"]:
                return
            req = int(var.get())
            running["v"] = True
            run_btn.config(state="disabled")
            status.config(text=f"正在取前 {req} 只基金持仓…")
            append(f"开始：前 {req} 只")
            symbols = list((self.workbenches.get(self.workbench_id) or {}).get("symbols") or [])

            def worker():
                try:
                    snap = fh.fetch_snapshot(req, refresh=True,
                                             progress=lambda m: q.put(("p", m)),
                                             symbols=symbols)
                    q.put(("done", snap))
                except Exception as exc:
                    q.put(("err", f"{type(exc).__name__}: {exc}"))

            threading.Thread(target=worker, daemon=True).start()

            def poll():
                try:
                    if not win.winfo_exists():
                        return
                except tk.TclError:
                    return
                try:
                    while True:
                        kind, payload = q.get_nowait()
                        if kind == "p":
                            status.config(text=str(payload))
                            append(str(payload))
                        elif kind == "done":
                            snap = payload
                            state["snap"] = snap
                            running["v"] = False
                            run_btn.config(state="normal")
                            status.config(text=f"完成：{snap['fund_count']} 只 · 报告期 {snap['as_of']}")
                            append(f"完成：{snap['fund_count']} 只基金")
                            for f in snap["funds"]:
                                append(f"{f.get('short') or f.get('name')} · "
                                       f"{(f.get('filing') or {}).get('report_date','')} · "
                                       f"${float(f.get('total_value') or 0)/1e9:.1f}B")
                            for w in snap.get("warnings") or []:
                                append("提示：" + w)
                            if on_done:
                                try:
                                    on_done(snap)
                                except Exception as exc:
                                    append(f"回调失败：{exc}")
                        elif kind == "err":
                            running["v"] = False
                            run_btn.config(state="normal")
                            status.config(text="取数失败；可直接重试，缓存不会覆盖")
                            append("失败：" + str(payload))
                except queue.Empty:
                    pass
                win.after(150, poll)

            poll()

        run_btn = ttk.Button(bar, text="开始取数", command=start)
        run_btn.pack(side="left", padx=(18, 4))
        def open_cache():
            fh.CACHE.mkdir(parents=True, exist_ok=True)
            os.startfile(str(fh.CACHE))
        ttk.Button(bar, text="打开缓存目录", command=open_cache).pack(side="left", padx=4)
        foot = ttk.Frame(win)
        foot.grid(row=4, column=0, sticky="ew", padx=14, pady=(6, 12))
        ttk.Label(foot, text="只读公开数据，不上传本地文件。", foreground=MUTED).pack(side="left")
        ttk.Button(foot, text="关闭", command=win.destroy).pack(side="right")

    def _crowding_dialog(self):
        """所选组合 vs 前 N 基金筹码 / 已保存组合因子重合。"""
        from . import combo_holdings
        from . import fund_holdings as fh

        try:
            hold = combo_holdings.load(self.pack_id, wid=self.workbench_id)
        except (FileNotFoundError, ValueError) as exc:
            messagebox.showwarning("没有持仓数据", f"{exc}\n先点「单/多组合实测」跑一次。", parent=self.win)
            return

        spec = self._current_spec()
        specs = combo_specs.load_specs(self.cfg, wid=self.workbench_id)
        specs[self.pack_id] = spec

        win = tk.Toplevel(self.win)
        win.title(f"筹码拥挤度 · {spec['name']}")
        win.transient(self.win)
        win.geometry("1060x730+50+40")
        win.columnconfigure(0, weight=1)
        win.rowconfigure(2, weight=1)
        ttk.Label(win, text=f"{spec['name']}（{self.pack_id}）· 工作台 {self._wb_label(self.workbench_id)}",
                  font=("Microsoft YaHei", 11, "bold")).grid(row=0, column=0, sticky="w", padx=14, pady=(10, 2))
        ttk.Label(win, text=f"持仓 {hold['current']['k']} 只 · 最新建仓 {hold['current']['start']} · "
                            "对比口径：前 N 基金是否持有 + 基金平均权重分位；风格为因子风格构成，不等于市场风格拥挤度。",
                  foreground=MUTED, wraplength=1000).grid(row=1, column=0, sticky="w", padx=14, pady=(0, 6))

        nb = ttk.Notebook(win)
        nb.grid(row=2, column=0, sticky="nsew", padx=12, pady=4)

        def make_tree(parent, cols, widths, heads):
            frame = ttk.Frame(parent)
            tree = ttk.Treeview(frame, columns=cols, show="headings", height=14)
            for c, w, h in zip(cols, widths, heads):
                tree.heading(c, text=h)
                tree.column(c, width=w, anchor="w" if h in ("代码", "发行人", "股票", "基金", "组合", "共同因子", "前十持仓") else "center")
            ys = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
            tree.configure(yscrollcommand=ys.set)
            tree.grid(row=0, column=0, sticky="nsew")
            ys.grid(row=0, column=1, sticky="ns")
            frame.rowconfigure(0, weight=1)
            frame.columnconfigure(0, weight=1)
            tree.tag_configure("hi", foreground="#9c3a3a", background="#f8e4e2")
            tree.tag_configure("mid", foreground="#b98b2e", background="#faf2e0")
            return frame, tree

        tab0 = ttk.Frame(nb)
        nb.add(tab0, text="总览")
        overview = tk.Text(tab0, wrap="word", state="disabled", font=("Microsoft YaHei", 9))
        overview.pack(fill="both", expand=True, padx=6, pady=6)

        tab1 = ttk.Frame(nb)
        nb.add(tab1, text="持仓对比")
        frame1, tree1 = make_tree(tab1, ("sym", "name", "holders", "cover", "avg", "pct", "light"),
                                  (80, 220, 110, 70, 105, 85, 50),
                                  ("代码", "发行人", "持有基金", "覆盖率", "基金均权", "拥挤分位", "灯"))
        frame1.pack(fill="both", expand=True, padx=4, pady=6)

        tab2 = ttk.Frame(nb)
        nb.add(tab2, text="基金清单")
        frame2, tree2 = make_tree(tab2, ("fund", "date", "value", "top"),
                                  (120, 95, 110, 520), ("基金", "报告期", "13F市值", "前十持仓"))
        frame2.pack(fill="both", expand=True, padx=4, pady=6)

        tab3 = ttk.Frame(nb)
        nb.add(tab3, text="因子撞车")
        frame3, tree3 = make_tree(tab3, ("peer", "overlap", "common"),
                                  (220, 110, 560), ("组合", "因子重合度", "共同因子"))
        frame3.pack(fill="both", expand=True, padx=4, pady=6)

        tab4 = ttk.Frame(nb)
        nb.add(tab4, text="因子频率")
        frame4, tree4 = make_tree(tab4, ("fid", "used", "share"), (260, 100, 100),
                                  ("因子", "出现组合数", "占比"))
        frame4.pack(fill="both", expand=True, padx=4, pady=6)

        state = {"snap": fh.load_snapshot(10), "comp": None}

        def set_overview(text):
            overview.configure(state="normal")
            overview.delete("1.0", "end")
            overview.insert("1.0", text)
            overview.configure(state="disabled")

        def render(snap=None):
            snap = snap or state["snap"]
            if not snap:
                set_overview("本地还没有基金持仓缓存。点下方「取数 / 刷新」先取前 10 或前 20 基金。")
                return
            try:
                comp = fh.compare(snap, hold["current"]["holdings"], spec=spec,
                                  all_specs=specs, pack_id=self.pack_id)
            except Exception as exc:
                set_overview(f"对比失败：{exc}")
                return
            state["snap"] = snap
            state["comp"] = comp
            tree1.delete(*tree1.get_children())
            for r in sorted(comp["rows"], key=lambda x: (-x["holder_ratio_pct"], -x["avg_fund_weight_pct"])):
                tree1.insert("", "end", values=(r["symbol"], r["name"],
                                                f"{r['holder_count']}/{r['fund_count']}",
                                                f"{r['holder_ratio_pct']:.0f}%",
                                                f"{r['avg_fund_weight_pct']:.2f}%",
                                                f"{r['crowd_percentile']:.0f}", r["light"]),
                             tags=("hi" if r["light"] == "高" else "mid" if r["light"] == "中" else ()))
            tree2.delete(*tree2.get_children())
            for f in snap.get("funds") or []:
                top = " · ".join(f"{x['name']} {x['weight_pct']:.1f}%" for x in (f.get("top") or [])[:5])
                tree2.insert("", "end", values=(f.get("short") or f.get("name"),
                                                (f.get("filing") or {}).get("report_date", ""),
                                                f"${float(f.get('total_value') or 0)/1e9:.1f}B", top))
            tree3.delete(*tree3.get_children())
            for p in comp["peers"][:12]:
                tree3.insert("", "end", values=(p["name"], f"{p['overlap_pct']:.1f}%",
                                                "、".join(p["common"][:10])))
            tree4.delete(*tree4.get_children())
            for fp in comp.get("factor_popularity") or []:
                tree4.insert("", "end", values=(fp["id"], f"{fp['used']}/{fp['total']}",
                                                 f"{fp['share_pct']:.0f}%"))
            style = "、".join(f"{x['style']} {x['share_pct']:.1f}%" for x in comp["style"]["mix"]) or "—"
            lines = [
                f"组合 {comp['name']}（{comp['pack_id']}）",
                f"基金口径：{snap.get('source')} · 前 {snap.get('fund_count')} 只 · 报告期 {snap.get('as_of')}",
                "",
                f"组合加权覆盖率：{comp['weighted_coverage_pct']:.1f}%（前N基金是否持有）",
                f"基金平均权重：{comp['weighted_avg_fund_weight_pct']:.2f}%",
                f"相对拥挤分位：{comp['weighted_crowd_percentile']:.0f}（0 冷门 / 100 最拥挤）",
                f"零覆盖权重：{comp['zero_coverage_weight_pct']:.1f}%",
                f"因子风格构成：{style}",
                f"风格集中度 HHI：{comp['style']['hhi']:.3f}",
                f"与已有组合最大因子重合：{comp['peer_max_overlap_pct']:.1f}%",
                "因子使用频率（前5）：" + ("、".join(
                    f"{x['id']} {x['used']}/{x['total']}" for x in (comp.get('factor_popularity') or [])[:5]) or "—"),
                "",
                "读法：覆盖率越高，组合持仓越容易被这些基金同时持有；基金平均权重分位越高，"
                "说明该股在这些基金里越重；零覆盖高说明持仓不在这些基金重仓表。",
                "13F 只含多头、季度滞后约 45 天；不是实时 ETF 持仓，也不是官方基金 AUM 排名。",
            ]
            if snap.get("warnings"):
                lines += ["", "提示："] + [f"- {w}" for w in snap["warnings"]]
            if comp["peer_max_overlap_pct"] >= 80:
                lines.append("- 与已有组合因子重合 ≥80%，先确认是不是重复保存。")
            if comp["weighted_coverage_pct"] >= 75:
                lines.append("- 组合被前N基金广泛持有，筹码重叠偏高。")
            if comp["zero_coverage_weight_pct"] >= 40:
                lines.append("- 较多持仓不在前N基金重仓表，可能是冷门/小盘暴露。")
            set_overview("\n".join(lines))

        bar = ttk.Frame(win)
        bar.grid(row=3, column=0, sticky="ew", padx=14, pady=(4, 10))
        top_var = tk.IntVar(value=int((state["snap"] or {}).get("fund_count") or 10))
        ttk.Label(bar, text="取前").pack(side="left")
        ttk.Radiobutton(bar, text="10 只", value=10, variable=top_var).pack(side="left")
        ttk.Radiobutton(bar, text="20 只", value=20, variable=top_var).pack(side="left", padx=(0, 8))
        status = ttk.Label(bar, text="", foreground=MUTED)
        status.pack(side="left", padx=6)

        def fetch():
            self._fund_fetch_dialog(int(top_var.get()), on_done=lambda snap: (state.update(snap=snap), render(snap)))

        def switch_top():
            snap = fh.load_snapshot(int(top_var.get()))
            state["snap"] = snap
            if not snap:
                status.config(text=f"缓存里不足前 {top_var.get()} 只，先取数")
            else:
                status.config(text=f"已载入 {snap['fund_count']} 只")
            render(snap)

        def export():
            if not state.get("comp"):
                messagebox.showwarning("没有对比结果", "先有基金缓存并完成一次对比。", parent=win)
                return
            out = workbench.reports_root(self.workbench_id) / f"fund_crowding_{datetime.now():%Y%m%d_%H%M%S}" / "fund_crowding.html"
            try:
                path = fh.render_html(state["snap"], state["comp"], out, self._wb_label(self.workbench_id))
            except OSError as exc:
                messagebox.showwarning("生成失败", str(exc), parent=win)
                return
            status.config(text=f"已生成 {path}")
            try:
                os.startfile(path)
            except OSError:
                pass

        ttk.Button(bar, text="取数 / 刷新", command=fetch).pack(side="left", padx=4)
        ttk.Button(bar, text="切到前 N", command=switch_top).pack(side="left", padx=4)
        ttk.Button(bar, text="重新对比", command=lambda: render()).pack(side="left", padx=4)
        ttk.Button(bar, text="生成 HTML 报告", command=export).pack(side="right")
        ttk.Button(bar, text="关闭", command=win.destroy).pack(side="right", padx=6)
        render()
        if not state["snap"]:
            status.config(text="没有缓存，点「取数 / 刷新」")

    def _holdings_dialog(self):
        from us_stock_predictor.combo_holdings import load, render_html

        try:
            data = load(self.pack_id, wid=self.workbench_id)
        except (FileNotFoundError, ValueError) as exc:
            messagebox.showwarning("没有持仓数据", f"{exc}\n先点「单/多组合实测」跑一次。", parent=self.win)
            return

        top = tk.Toplevel(self.win)
        top.title("组合持仓")
        top.transient(self.win)
        top.geometry("1020x680+60+60")
        top.columnconfigure(0, weight=1)
        top.rowconfigure(3, weight=1)
        ttk.Label(top, text=f"{data['name']}（{data['pack_id']}）", font=("Microsoft YaHei", 11, "bold")
                  ).grid(row=0, column=0, sticky="w", padx=14, pady=(12, 2))
        cur = data["current"]
        progress_text = format_progress(data.get("progress"), short=True)
        ttk.Label(top, foreground=MUTED,
                  text=f"最新建仓 {cur['start']} · {progress_text}"
                  ).grid(row=1, column=0, sticky="w", padx=14, pady=(0, 2))
        ttk.Label(top, foreground=MUTED,
                  text=(f"{cur['k']} 只 / 池 {data['universe'] or '—'} · 单票 {data['weight']:.1%} · "
                        f"本期换手 {cur['turnover']:.2f} · 本期收益 {cur['ret']:+.2%} · 共 {data['stats']['blocks']} 期")
                  ).grid(row=2, column=0, sticky="w", padx=14, pady=(0, 8))

        nb = ttk.Notebook(top)
        nb.grid(row=3, column=0, sticky="nsew", padx=12, pady=4)

        def sheet(parent, cols, widths, heads):
            frame = ttk.Frame(parent)
            tree = ttk.Treeview(frame, columns=cols, show="headings", height=15)
            for c, w, h in zip(cols, widths, heads):
                tree.heading(c, text=h)
                tree.column(c, width=w, anchor="w" if h in ("持仓明细", "新进", "剔除", "代码", "首次", "最近") else "center")
            ys = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
            xs = ttk.Scrollbar(frame, orient="horizontal", command=tree.xview)
            tree.configure(yscrollcommand=ys.set, xscrollcommand=xs.set)
            tree.grid(row=0, column=0, sticky="nsew")
            ys.grid(row=0, column=1, sticky="ns")
            xs.grid(row=1, column=0, sticky="ew")
            frame.rowconfigure(0, weight=1)
            frame.columnconfigure(0, weight=1)
            tree.tag_configure("pos", foreground="#276749")
            tree.tag_configure("neg", foreground="#9c3a2a")
            tree.tag_configure("new", foreground="#276749")
            return frame, tree

        # 当前持仓
        tab1 = ttk.Frame(nb)
        nb.add(tab1, text="当前持仓")
        frame1, tree1 = sheet(tab1, ("code", "weight", "tag"), (110, 120, 100), ("代码", "权重", "状态"))
        side = ttk.Frame(tab1)
        side.pack(side="bottom", fill="x", padx=6, pady=(0, 6))
        ttk.Label(side, text="本期新进：" + ("、".join(cur["added"]) or "—"),
                  foreground="#276749").pack(anchor="w")
        ttk.Label(side, text="本期剔除：" + ("、".join(cur["removed"]) or "—"),
                  foreground="#9c3a2a").pack(anchor="w")
        frame1.pack(fill="both", expand=True, padx=4, pady=6)
        for sym in cur["holdings"]:
            tag = "新进" if sym in cur["added"] else "续持"
            tree1.insert("", "end", values=(sym, f"{data['weight']:.2%}", tag),
                         tags=("new",) if tag == "新进" else ())

        # 最近 N 期
        tab2 = ttk.Frame(nb)
        nb.add(tab2, text="最近持仓")
        frame2, tree2 = sheet(tab2, ("date", "k", "turn", "ret", "holdings"),
                              (95, 50, 55, 75, 430), ("建仓日", "只数", "换手", "区块收益", "持仓明细"))
        frame2.pack(fill="both", expand=True, padx=4, pady=6)
        for b in reversed(data["blocks"][-10:]):
            tree2.insert("", "end", values=(b["start"], b["k"], f"{b['turnover']:.2f}",
                                            f"{b['ret']:+.2%}", " ".join(b["holdings"])),
                         tags=("pos" if b["ret"] >= 0 else "neg",))

        # 总历史
        tab3 = ttk.Frame(nb)
        nb.add(tab3, text=f"总历史（{data['stats']['blocks']} 期）")
        bar = ttk.Frame(tab3)
        bar.pack(fill="x", padx=4, pady=(6, 2))
        ttk.Label(bar, text="过滤").pack(side="left")
        q_var = tk.StringVar()
        ttk.Entry(bar, textvariable=q_var, width=26).pack(side="left", padx=6)
        ttk.Label(bar, text="输入股票代码 / 日期", foreground=MUTED).pack(side="left")
        frame3, tree3 = sheet(tab3, ("n", "date", "k", "turn", "ret", "add", "drop", "holdings"),
                              (34, 80, 42, 46, 64, 92, 92, 280),
                              ("期", "建仓日", "只数", "换手", "区块收益", "新进", "剔除", "持仓明细"))
        frame3.pack(fill="both", expand=True, padx=4, pady=(0, 6))

        def fill_history(kw=""):
            tree3.delete(*tree3.get_children())
            shown = 0
            for b in reversed(data["blocks"]):
                text = " ".join([b["start"], *b["holdings"], *b["added"], *b["removed"]])
                if kw and kw.lower() not in text.lower():
                    continue
                tree3.insert("", "end", values=(b["n"], b["start"], b["k"], f"{b['turnover']:.2f}",
                                                f"{b['ret']:+.2%}", " ".join(b["added"]) or "—",
                                                " ".join(b["removed"]) or "—", " ".join(b["holdings"])),
                             tags=("pos" if b["ret"] >= 0 else "neg",))
                shown += 1
            bar_count.config(text=f"显示 {shown} 期")

        bar_count = ttk.Label(bar, text="", foreground=MUTED)
        bar_count.pack(side="left", padx=8)
        q_var.trace_add("write", lambda *_: fill_history(q_var.get().strip()))
        fill_history()

        # 个股档案
        tab4 = ttk.Frame(nb)
        nb.add(tab4, text=f"个股档案（{len(data['book'])} 只）")
        frame4, tree4 = sheet(tab4, ("sym", "count", "first", "last", "now"),
                              (110, 90, 110, 110, 80), ("代码", "持有期数", "首次", "最近", "当前"))
        frame4.pack(fill="both", expand=True, padx=4, pady=6)
        for r in data["book"]:
            tree4.insert("", "end", values=(r["symbol"], r["count"], r["first"], r["last"],
                                            "持有" if r["now"] else "—"),
                         tags=("new",) if r["now"] else ())

        foot = ttk.Frame(top)
        foot.grid(row=3, column=0, sticky="ew", padx=14, pady=(4, 12))
        status = ttk.Label(foot, text="等权 1/K，未计资金规模；区块收益已扣费用。", foreground=MUTED)
        status.pack(side="left")

        def export():
            try:
                path = render_html(data, recent=8)
            except OSError as exc:
                messagebox.showwarning("生成失败", str(exc), parent=top)
                return
            status.config(text=f"已生成：{path}")
            try:
                os.startfile(path)
            except OSError:
                pass

        ttk.Button(foot, text="关闭", command=top.destroy).pack(side="right")
        ttk.Button(foot, text="生成 HTML 报告", command=export).pack(side="right", padx=8)

    def _research_dialog(self):
        top = tk.Toplevel(self.win)
        top.title("研究台：参数网格 / 单因子剔除")
        top.transient(self.win)
        top.geometry("520x360+160+120")
        top.resizable(False, False)
        top.grab_set()
        ttk.Label(top, text="同一批因子扫参数，或逐项剔除看谁在拖后腿；结果页可排序、可过滤。",
                  foreground=MUTED).pack(fill="x", padx=14, pady=(12, 8))
        body = ttk.Frame(top)
        body.pack(fill="both", expand=True, padx=14)
        body.columnconfigure(0, minsize=120)
        body.columnconfigure(1, weight=1)

        fields = [("集中度（逗号）", "0.15,0.25,0.35"), ("换仓日（逗号）", "10,20"),
                  ("费率bp（逗号）", self.fee_var.get())]
        vars = {}
        for i, (label, default) in enumerate(fields):
            ttk.Label(body, text=label).grid(row=i, column=0, sticky="w", pady=5)
            var = tk.StringVar(value=default)
            ttk.Entry(body, textvariable=var, width=28).grid(row=i, column=1, sticky="w", pady=5)
            vars[label] = var
        ttk.Label(body, text="配权方式").grid(row=len(fields), column=0, sticky="w", pady=5)
        mode_frame = ttk.Frame(body)
        mode_frame.grid(row=len(fields), column=1, sticky="w")
        sign_var = tk.BooleanVar(value=True)
        ic_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(mode_frame, text="仅方向等权", variable=sign_var).pack(side="left")
        ttk.Checkbutton(mode_frame, text="滚动IC", variable=ic_var).pack(side="left", padx=10)
        drop_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(body, text="同时做逐因子剔除（更慢）",
                        variable=drop_var).grid(row=len(fields) + 1, column=0, columnspan=2, sticky="w", pady=5)
        rank_var = tk.StringVar(value="夏普")
        rank_map = {"夏普": "sharpe", "年化": "annual", "最大回撤": "maxdd", "卡玛": "calmar",
                    "后40%年化": "oos_annual", "后40%夏普": "oos_sharpe", "后40%回撤": "oos_maxdd"}
        row = ttk.Frame(body)
        row.grid(row=len(fields) + 2, column=0, columnspan=2, sticky="w", pady=5)
        ttk.Label(row, text="排序").pack(side="left")
        ttk.Combobox(row, textvariable=rank_var, values=tuple(rank_map), state="readonly",
                     width=16).pack(side="left", padx=8)
        status = ttk.Label(body, text="", foreground=MUTED, wraplength=460)
        status.grid(row=len(fields) + 3, column=0, columnspan=2, sticky="w", pady=(4, 0))

        def run():
            if str(run_btn.cget("state")) == "disabled":
                return
            self._refresh_silence()
            silent = [fid for fid in self.members if fid in self.silent]
            if silent:
                messagebox.showwarning(
                    "组合含静默因子",
                    "研究台会使用当前组合成员；下列因子已暂停，先在候选库恢复或移除：\n"
                    + "、".join(silent[:8]) + ("…" if len(silent) > 8 else ""),
                    parent=top)
                return
            modes = []
            if sign_var.get():
                modes.append("sign_equal")
            if ic_var.get():
                modes.append("ic")
            if not modes:
                messagebox.showwarning("至少选一种配权", "请勾选配权方式。", parent=top)
                return
            cmd = cli_prefix() + [ "combo-research",
                   "--base", self.pack_id,
                   "--top-frac", vars["集中度（逗号）"].get(),
                   "--step", vars["换仓日（逗号）"].get(),
                   "--fee-bp", vars["费率bp（逗号）"].get(),
                   "--mode", ",".join(modes), "--rank-by", rank_map[rank_var.get()],
                   "--workbench", self.workbench_id]
            if drop_var.get():
                cmd.append("--drop-one")
            run_btn.config(state="disabled")
            status.config(text="运行中，窗口可关，报告完成后自动打开。")
            log = ROOT / "reports" / f"research_run_{datetime.now():%Y%m%d_%H%M%S}.log"
            result_q = queue.Queue()

            def work():
                flags = 0x08000000 if os.name == "nt" else 0
                proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                                      errors="replace", creationflags=flags)
                text = (proc.stdout or "") + (proc.stderr or "")
                try:
                    log.write_text(text, encoding="utf-8")
                except OSError:
                    pass
                report = ""
                for line in text.splitlines():
                    if line.startswith("REPORT_PATH="):
                        report = line.split("=", 1)[1].strip()
                result_q.put((proc.returncode, report, log))

            def done(code, report, logpath):
                try:
                    if top.winfo_exists():
                        run_btn.config(state="normal")
                        status.config(text=f"结束（exit={code}）")
                except Exception:
                    pass
                if report and Path(report).exists():
                    try:
                        os.startfile(report)
                    except OSError:
                        pass
                    self.detail_var.set(f"研究台完成：{report}")
                else:
                    self.detail_var.set(f"研究台失败或无报告，见 {logpath}")

            def poll():
                try:
                    if not top.winfo_exists():
                        return
                except Exception:
                    return
                try:
                    item = result_q.get_nowait()
                except queue.Empty:
                    top.after(200, poll)
                    return
                done(*item)

            threading.Thread(target=work, daemon=True).start()
            top.after(200, poll)

        btns = ttk.Frame(top)
        btns.pack(fill="x", padx=14, pady=10)
        ttk.Button(btns, text="关闭", command=top.destroy).pack(side="right")
        run_btn = ttk.Button(btns, text="开始", command=run)
        run_btn.pack(side="right", padx=8)

    # ---------- 自动找搭配 ----------

    def _search_runs(self):
        rows = []
        for d in workbench.report_dirs(self.workbench_id, "search_*"):
            if (d / "results.csv").exists():
                rows.append(d)
        rows.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return rows

    def _search_read(self, path):
        import csv
        with (path / "results.csv").open(encoding="utf-8-sig", newline="") as fh:
            rows = list(csv.DictReader(fh))
        for r in rows:
            for k in ("rank", "n_factors", "step", "fold_ok", "years"):
                r[k] = int(float(r.get(k) or 0))
            for k in ("annual", "sharpe", "maxdd", "tail_sharpe", "recent_sharpe", "score", "robust",
                      "top_frac", "fee_bp"):
                r[k] = float(r.get(k) or (10.0 if k == "fee_bp" else 0))
        # 旧报告可能包含同一因子集的多个参数变体；历史展示也只保留首次出现的最高排名。
        unique = []
        seen = set()
        for r in rows:
            key = tuple(sorted(r["factors"].split()))
            if key in seen:
                continue
            seen.add(key)
            unique.append(r)
        return unique, len(rows)

    def _search_dialog(self):
        top = tk.Toplevel(self.win)
        top.title("自动找搭配：筛查 → 搜索 → 自调 → 分段验证")
        top.transient(self.win)
        sw, sh = top.winfo_screenwidth(), top.winfo_screenheight()
        top.geometry(f"{min(1440, sw - 60)}x{min(840, sh - 120)}+30+20")
        ttk.Label(top, text="程序自己找：按最近窗口 RankIC 筛因子并剔除高度重复项，从多个种子出发逐轮加/减因子，"
                            "每接受一次改动就重扫集中度与换仓日，最后按目标排名并做逐年分段。"
                            "同一参数、截止日和随机种子会复现同一批结果；换随机种子可换一批局部搜索结果。",
                  foreground=MUTED, wraplength=1370).pack(fill="x", padx=14, pady=(10, 4))
        tbar = ttk.Frame(top)
        tbar.pack(fill="x", padx=14, pady=(0, 2))
        ttk.Label(tbar, text=f"测试截止：{self._window_text()}", foreground="#28694f").pack(side="left")
        ttk.Button(tbar, text="调整测试时间窗", command=self._time_window_dialog).pack(side="left", padx=8)
        ttk.Label(tbar, text="搜索只加载截止日及以前行情；搜索完成后按榜单排序，再点下方写入按钮。",
                  foreground=MUTED).pack(side="left", padx=8)

        ctl = ttk.Frame(top)
        ctl.pack(fill="x", padx=14, pady=2)
        obj_map = {"最近窗口夏普": "recent", "后40%夏普": "tail40", "全区间夏普": "full"}
        ttk.Label(ctl, text="目标").pack(side="left")
        obj_var = tk.StringVar(value="最近窗口夏普")
        ttk.Combobox(ctl, textvariable=obj_var, values=tuple(obj_map), state="readonly",
                     width=13).pack(side="left", padx=4)
        ttk.Label(ctl, text="种子组数").pack(side="left", padx=(8, 0))
        seeds_var = tk.StringVar(value="5")
        ttk.Spinbox(ctl, from_=3, to=10, width=3, textvariable=seeds_var).pack(side="left", padx=4)
        ttk.Label(ctl, text="轮数").pack(side="left", padx=(8, 0))
        rounds_var = tk.StringVar(value="6")
        ttk.Spinbox(ctl, from_=1, to=12, width=3, textvariable=rounds_var).pack(side="left", padx=4)
        ttk.Label(ctl, text="评估上限").pack(side="left", padx=(8, 0))
        evals_var = tk.StringVar(value="600")
        ttk.Spinbox(ctl, from_=60, to=2000, increment=60, width=5, textvariable=evals_var).pack(side="left", padx=4)
        ttk.Label(ctl, text="随机种子").pack(side="left", padx=(8, 0))
        seed_var = tk.StringVar(value="7")
        ttk.Spinbox(ctl, from_=1, to=999999, width=7, textvariable=seed_var).pack(side="left", padx=4)
        run_btn = ttk.Button(ctl, text="开始搜索")
        run_btn.pack(side="left", padx=(12, 0))

        adv = ttk.Frame(top)
        adv.pack(fill="x", padx=14, pady=(2, 0))
        ttk.Label(adv, text="因子数").pack(side="left")
        min_var = tk.StringVar(value="6")
        ttk.Spinbox(adv, from_=2, to=30, width=3, textvariable=min_var).pack(side="left", padx=4)
        ttk.Label(adv, text="到").pack(side="left")
        max_var = tk.StringVar(value="14")
        ttk.Spinbox(adv, from_=2, to=30, width=3, textvariable=max_var).pack(side="left", padx=4)
        ttk.Label(adv, text="集中度%").pack(side="left", padx=(10, 0))
        top_var = tk.StringVar(value="15,25,35")
        ttk.Entry(adv, textvariable=top_var, width=13).pack(side="left", padx=4)
        ttk.Label(adv, text="换仓日").pack(side="left", padx=(10, 0))
        step_var = tk.StringVar(value="10,20")
        ttk.Entry(adv, textvariable=step_var, width=9).pack(side="left", padx=4)
        ttk.Label(adv, text="单边费用bp").pack(side="left", padx=(10, 0))
        fee_var = tk.StringVar(value="10")
        ttk.Spinbox(adv, from_=0, to=100, width=5, textvariable=fee_var).pack(side="left", padx=4)
        ttk.Label(adv, text="最近窗口日").pack(side="left", padx=(10, 0))
        recent_var = tk.StringVar(value="252")
        ttk.Spinbox(adv, from_=60, to=756, width=5, textvariable=recent_var).pack(side="left", padx=4)
        ttk.Label(top, text="集中度和换仓日可填多个值，用逗号分隔；集中度可填 15,25,35，也可填 0.15,0.25,0.35。",
                  foreground=MUTED).pack(fill="x", padx=14, pady=(0, 2))

        hbar = ttk.Frame(top)
        hbar.pack(fill="x", padx=14, pady=(4, 2))
        ttk.Label(hbar, text="历史搜索").pack(side="left")
        run_box = ttk.Combobox(hbar, state="readonly", width=42)
        run_box.pack(side="left", padx=6)
        ttk.Label(hbar, text="排序").pack(side="left", padx=(14, 0))
        sort_map = {"稳健分": "robust", "目标分": "score", "最近夏普": "recent_sharpe", "后40%夏普": "tail_sharpe",
                    "全区间夏普": "sharpe", "全区间年化": "annual", "回撤小": "maxdd"}
        sort_var = tk.StringVar(value="稳健分")
        ttk.Combobox(hbar, textvariable=sort_var, values=tuple(sort_map), state="readonly",
                     width=11).pack(side="left", padx=4)
        status = ttk.Label(hbar, text="", foreground=MUTED)
        status.pack(side="left", padx=10)

        body = ttk.Frame(top)
        body.pack(fill="both", expand=True, padx=14, pady=4)
        cols = ("rank", "ids", "n", "tf", "step", "mode", "annual", "sharpe", "mdd",
                "tail", "recent", "folds", "score", "robust")
        heads = {"rank": ("#", 24), "ids": ("因子", 150), "n": ("个数", 30), "tf": ("集中度", 42),
                 "step": ("换仓", 30), "mode": ("权重", 46), "annual": ("年化", 52),
                 "sharpe": ("夏普", 36), "mdd": ("回撤", 40), "tail": ("后40%", 40),
                 "recent": ("最近", 36), "folds": ("分段", 32), "score": ("目标分", 40),
                 "robust": ("稳健分", 40)}
        tree = ttk.Treeview(body, columns=cols, show="headings", height=8)
        for c in cols:
            title, w = heads[c]
            tree.heading(c, text=title)
            tree.column(c, width=w, minwidth=40, anchor="w" if c == "ids" else "center")
        ys = ttk.Scrollbar(body, orient="vertical", command=tree.yview)
        xs = ttk.Scrollbar(body, orient="horizontal", command=tree.xview)
        tree.configure(yscrollcommand=ys.set, xscrollcommand=xs.set)
        tree.pack(side="left", fill="both", expand=True)
        ys.pack(side="right", fill="y")
        xs.pack(side="bottom", fill="x")
        cache = {"rows": [], "dir": None}

        def fill(select_first=False):
            key = sort_map.get(sort_var.get(), "robust")
            rows = sorted(cache["rows"], key=lambda r: r.get(key, 0.0), reverse=True)
            tree.delete(*tree.get_children())
            for r in rows:
                tree.insert("", "end", iid=str(r["rank"]), values=(
                    r["rank"], " ".join(r["factors"].split()), r["n_factors"],
                    f"{r['top_frac']:.0%}", r["step"],
                    "方向等权" if r["mode"] == "sign_equal" else "滚动IC",
                    f"{r['annual']:+.2%}", f"{r['sharpe']:.2f}", f"{r['maxdd']:.1%}",
                    f"{r['tail_sharpe']:.2f}", f"{r['recent_sharpe']:.2f}",
                    f"{r['fold_ok']}/{max(r['years'], 1)}", f"{r['score']:.2f}",
                    f"{r.get('robust', r['score']):.2f}"))
            if select_first and rows:
                tree.selection_set(str(rows[0]["rank"]))
                tree.see(str(rows[0]["rank"]))

        def load_run(name):
            path = next((d for d in self._search_runs() if d.name == name), None)
            if not path:
                return
            cache["dir"] = path
            rows, raw_count = self._search_read(path)
            cache["rows"] = rows
            fill(select_first=True)
            try:
                meta = json.loads((path / "search.json").read_text(encoding="utf-8"))
                seed = (meta.get("args") or {}).get("seed")
            except (OSError, ValueError):
                seed = None
            raw_note = f"（原 {raw_count} 行）" if raw_count != len(rows) else ""
            status.config(text=f"{len(rows)} 个唯一组合{raw_note} · {path.name}"
                                + (f" · seed {seed}" if seed is not None else ""))

        def refresh_runs(pick_latest=False):
            runs = self._search_runs()
            run_box.configure(values=[d.name for d in runs])
            if runs and (pick_latest or not run_box.get()):
                run_box.set(runs[0].name)
                load_run(runs[0].name)

        run_box.bind("<<ComboboxSelected>>", lambda _e: load_run(run_box.get()))
        sort_var.trace_add("write", lambda *_a: fill())

        def _int_field(var, label, low, high):
            try:
                raw = float(str(var.get()).strip())
            except (TypeError, ValueError):
                raise ValueError(f"{label}须为整数")
            if not raw.is_integer():
                raise ValueError(f"{label}须为整数")
            value = int(raw)
            if not low <= value <= high:
                raise ValueError(f"{label}须在 {low}–{high} 之间")
            return value

        def _int_list(text, label, low, high):
            parts = [p.strip() for p in str(text).replace("，", ",").split(",") if p.strip()]
            if not parts:
                raise ValueError(f"{label}不能为空")
            values = []
            for part in parts:
                try:
                    raw = float(part)
                except (TypeError, ValueError):
                    raise ValueError(f"{label}只能填整数，用逗号分隔")
                if not raw.is_integer():
                    raise ValueError(f"{label}只能填整数，用逗号分隔")
                value = int(raw)
                if not low <= value <= high:
                    raise ValueError(f"{label}每项须在 {low}–{high} 之间")
                if value not in values:
                    values.append(value)
            return ",".join(str(v) for v in values)

        def _top_fracs(text):
            parts = [p.strip().rstrip("%") for p in str(text).replace("，", ",").split(",") if p.strip()]
            if not parts:
                raise ValueError("集中度不能为空")
            values = []
            for part in parts:
                try:
                    value = float(part)
                except (TypeError, ValueError):
                    raise ValueError("集中度只能填数字，用逗号分隔")
                if 1 < value <= 100:
                    value /= 100.0
                if not 0 < value <= 1:
                    raise ValueError("集中度须在 0–100% 之间")
                key = round(value, 6)
                if key not in values:
                    values.append(key)
            return ",".join(f"{v:g}" for v in values)

        def start():
            try:
                seeds_n = _int_field(seeds_var, "种子组数", 3, 10)
                rounds_n = _int_field(rounds_var, "轮数", 1, 12)
                evals_n = _int_field(evals_var, "评估上限", 60, 2000)
                seed_n = _int_field(seed_var, "随机种子", 1, 999999)
                min_n = _int_field(min_var, "最小因子数", 2, 30)
                max_n = _int_field(max_var, "最大因子数", 2, 30)
                if min_n > max_n:
                    raise ValueError("最小因子数不能大于最大因子数")
                tf_text = _top_fracs(top_var.get())
                step_text = _int_list(step_var.get(), "换仓日", 1, 60)
                try:
                    fee = float(str(fee_var.get()).strip())
                except (TypeError, ValueError):
                    raise ValueError("单边费用须为数字")
                if not 0 <= fee <= 100:
                    raise ValueError("单边费用须在 0–100bp 之间")
                recent_n = _int_field(recent_var, "最近窗口日", 60, 756)
            except (TypeError, ValueError) as exc:
                messagebox.showwarning("参数无效", str(exc), parent=top)
                return
            cmd = module_prefix("us_stock_predictor.combo_search") + [
                   "--objective", obj_map[obj_var.get()], "--seeds", str(seeds_n),
                   "--rounds", str(rounds_n), "--max-evals", str(evals_n),
                   "--seed", str(seed_n), "--recent-days", str(recent_n),
                   "--min-factors", str(min_n), "--max-factors", str(max_n),
                   "--top-frac", tf_text, "--step", step_text, "--fee-bp", f"{fee:g}",
                   "--tag", "ui", "--workbench", self.workbench_id, "--no-save"]
            if self.window_end:
                cmd += ["--as-of", self.window_end]
            run_btn.config(state="disabled")
            status.config(text=f"搜索中（截止 {self.window_end or '全部'}；{min_n}-{max_n} 因子；"
                                f"集中度 {tf_text}；换仓 {step_text}；上限 {evals_n} 次评估，约数分钟）…")
            log = ROOT / "reports" / f"search_run_{datetime.now():%Y%m%d_%H%M%S}.log"

            state = {"done": False, "text": "", "best": ""}

            def work():
                flags = 0x08000000 if os.name == "nt" else 0
                try:
                    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                                          errors="replace", creationflags=flags, cwd=str(ROOT))
                    text = (proc.stdout or "") + (proc.stderr or "")
                except Exception as exc:
                    text = f"启动失败：{exc}"
                try:
                    log.write_text(text, encoding="utf-8")
                except OSError:
                    pass
                best = ""
                for line in text.splitlines():
                    if line.startswith("最优："):
                        best = line.strip()
                state.update(done=True, text=text, best=best)

            def poll():
                if not top.winfo_exists():
                    return
                if state["done"]:
                    done(state["text"], state["best"], log)
                else:
                    top.after(200, poll)

            def done(text, best, logpath):
                try:
                    if not top.winfo_exists():
                        return
                    run_btn.config(state="normal")
                    refresh_runs(pick_latest=True)
                    if best:
                        status.config(text=best)
                    else:
                        status.config(text=f"未产出榜单，见 {logpath.name}")
                except Exception:
                    pass

            threading.Thread(target=work, daemon=True).start()
            top.after(200, poll)

        def write_rows(pick, k=1, rank_by="rank"):
            if not cache["rows"]:
                messagebox.showwarning("没有榜单", "先跑一次搜索。", parent=top)
                return
            stamp = cache["dir"].name.replace("search_", "")
            rows = pick if isinstance(pick, list) else [pick]
            saved = []
            for i, r in enumerate(rows):
                pid = f"auto_{stamp}_r{r['rank']}"
                spec = {"id": pid, "name": f"自动搜索#{r['rank']}·{r['n_factors']}因子·{stamp[:13]}",
                        "factors": r["factors"].split(),
                        "weight_mode": r["mode"], "top_frac": r["top_frac"],
                        "rebalance_days": r["step"], "fee_oneway": r["fee_bp"] / 1e4,
                        "priority": 40 + i, "workbench": self.workbench_id,
                        "window_end": self.window_end or (r.get("window_end") or ""),
                        "selection_rank": rank_by,
                        "note": f"自动搜索 {stamp} 排名 {r['rank']}；工作台 {self.workbench_id}；"
                                f"截止 {self.window_end or '全部'}；score {r['score']:.2f}"}
                combo_specs.save_spec(spec)
                saved.append(pid)
            self._reload_specs()
            messagebox.showinfo("已写入组合", "写入并刷新下拉：" + chr(10) + chr(10).join(saved), parent=top)
            status.config(text=f"已写入 {len(saved)} 套，工作台组合下拉可直接选。")

        def write_one():
            sel = tree.selection()
            if not sel:
                messagebox.showwarning("未选中", "先在榜单里点一行。", parent=top)
                return
            row = next((r for r in cache["rows"] if str(r["rank"]) == sel[0]), None)
            if row:
                write_rows(row)

        def write_top5():
            write_rows(sorted(cache["rows"], key=lambda r: -r.get("robust", r["score"]))[:5], rank_by="robust")

        def write_top3_recent():
            rows = sorted(
                cache["rows"],
                key=lambda r: (
                    -(float(r.get("recent_sharpe")) if str(r.get("recent_sharpe", "")).strip() else -9e9),
                    -float(r.get("robust", r["score"])),
                ),
            )[:3]
            write_rows(rows, rank_by="recent_sharpe")

        def open_report():
            if cache["dir"] and (cache["dir"] / "search.html").exists():
                try:
                    os.startfile(cache["dir"] / "search.html")
                except OSError:
                    pass
            else:
                messagebox.showwarning("没有报告", "先跑一次搜索。", parent=top)

        run_btn.config(command=start)
        btm = ttk.Frame(top)
        btm.pack(fill="x", padx=14, pady=(4, 10))
        ttk.Button(btm, text="写入选中为组合", command=write_one).pack(side="left")
        ttk.Button(btm, text="写入前3名（最近夏普）", command=write_top3_recent).pack(side="left", padx=8)
        ttk.Button(btm, text="写入前 5 名", command=write_top5).pack(side="left", padx=8)
        ttk.Button(btm, text="打开报告", command=open_report).pack(side="left")
        ttk.Label(btm, text="写入后可回工作台用「单/多组合实测」批量验证。", foreground=MUTED).pack(side="left", padx=12)
        ttk.Button(btm, text="关闭", command=top.destroy).pack(side="right")
        top.update_idletasks()
        h0 = min(sh - 80, max(760, top.winfo_reqheight() + 16))
        top.geometry(f"{min(1440, sw - 60)}x{h0}+30+20")
        refresh_runs()

    # ---------- 虚拟实盘评估 ----------

    def _virtual_eval_dialog(self):
        """独立窗口：调用 us_stock_predictor.virtual_eval CLI；后台线程 + 队列 + after 轮询。

        复用缓存目录只读；UI 不直接写 data/factor_packs、data/workbench*、
        reports/search_*、reports/walkforward_*，产物只由 CLI 落到
        data/virtual_eval/<run_id> 与 reports/virtual_eval/<run_id>。
        """
        top = tk.Toplevel(self.win)
        top.title("虚拟实盘评估：7 类排序账户 · 逐月历史回退")
        top.transient(self.win)
        top.geometry("760x680+120+60")
        top.minsize(700, 620)

        SORT_OPTIONS = [
            ("robust", "稳健分（对照）"),
            ("score", "目标分"),
            ("recent_sharpe", "最近窗口夏普"),
            ("tail_sharpe", "后40%夏普"),
            ("sharpe", "全区间夏普"),
            ("annual", "全区间年化"),
            ("maxdd", "最大回撤"),
        ]
        DEPTH_OPTIONS = [("3", "top3 主账户"), ("5", "top5 敏感性账户")]

        title_bar = ttk.Frame(top)
        title_bar.pack(fill="x", padx=14, pady=(10, 2))
        ttk.Label(title_bar, text="虚拟实盘评估",
                  font=("Microsoft YaHei", 15, "bold"), foreground=TEXT).pack(side="left")
        ttk.Label(title_bar, text="7 类排序账户 · 逐月历史回退",
                  foreground=MUTED).pack(side="left", padx=(10, 0), pady=(7, 0))
        ttk.Label(top, text="只通过 CLI 写入 data/virtual_eval 与 reports/virtual_eval，"
                            "不改动日常自动找搭配流程。",
                  foreground=MUTED, wraplength=720).pack(fill="x", padx=14, pady=(2, 4))

        form = ttk.Frame(top)
        form.pack(fill="x", padx=14, pady=2)

        ttk.Label(form, text="开始日期").grid(row=0, column=0, sticky="w", pady=5)
        start_var = tk.StringVar(value="2025-10-31")
        ttk.Entry(form, textvariable=start_var, width=14).grid(row=0, column=1, sticky="w", pady=5)
        ttk.Label(form, text="结束日期").grid(row=0, column=2, sticky="w", padx=(12, 0), pady=5)
        end_var = tk.StringVar(value="2026-09-30")
        ttk.Entry(form, textvariable=end_var, width=14).grid(row=0, column=3, sticky="w", pady=5)

        sort_frame = ttk.LabelFrame(form, text="7 类排序（默认全选）")
        sort_frame.grid(row=1, column=0, columnspan=4, sticky="ew", pady=6)
        sort_vars = {}
        for i, (key, label) in enumerate(SORT_OPTIONS):
            var = tk.BooleanVar(value=True)
            sort_vars[key] = var
            ttk.Checkbutton(sort_frame, text=label, variable=var).grid(
                row=i // 2, column=i % 2, sticky="w", padx=12, pady=3)

        depth_frame = ttk.LabelFrame(form, text="深度")
        depth_frame.grid(row=2, column=0, columnspan=4, sticky="ew", pady=6)
        depth_vars = {}
        for key, label in DEPTH_OPTIONS:
            var = tk.BooleanVar(value=True)
            depth_vars[key] = var
            ttk.Checkbutton(depth_frame, text=label, variable=var).pack(
                side="left", padx=12, pady=3)

        budget_frame = ttk.LabelFrame(form, text="预算")
        budget_frame.grid(row=3, column=0, columnspan=4, sticky="ew", pady=6)
        budget_var = tk.StringVar(value="quick")
        ttk.Radiobutton(budget_frame, text="快速", value="quick",
                        variable=budget_var).pack(side="left", padx=12)
        ttk.Radiobutton(budget_frame, text="标准", value="standard",
                        variable=budget_var).pack(side="left", padx=(0, 12))
        ttk.Label(budget_frame, text="快速=120 次评估/月，标准=600 次评估/月；复用选样缓存时预算不生效",
                  foreground=MUTED).pack(side="left", padx=6)

        ttk.Label(form, text="复用选样缓存").grid(row=4, column=0, sticky="w", pady=5)
        reuse_var = tk.StringVar(value="")
        ttk.Entry(form, textvariable=reuse_var, width=44).grid(
            row=4, column=1, columnspan=2, sticky="we", pady=5)

        def browse_reuse():
            picked = filedialog.askdirectory(parent=top, title="选择选样缓存目录（只读）")
            if picked:
                reuse_var.set(picked)

        ttk.Button(form, text="浏览…", command=browse_reuse).grid(
            row=4, column=3, sticky="w", padx=(8, 0), pady=5)
        ttk.Label(form, text="留空则不复用；示例 reports\\walkforward_rank_20261122_work（只读，不写入）",
                  foreground=MUTED).grid(row=5, column=1, columnspan=3, sticky="w", pady=(0, 4))

        ttk.Label(form, text="工作台").grid(row=6, column=0, sticky="w", pady=5)
        wb_doc = self.workbenches.get(self.workbench_id) or {}
        wb_count = len(wb_doc.get("symbols") or [])
        wb_text = f"{self.workbench_id}（{wb_count} 只）" if wb_doc else self.workbench_id
        ttk.Label(form, text=wb_text, foreground=TEXT).grid(
            row=6, column=1, sticky="w", pady=5)
        ttk.Label(form, text="运行 ID").grid(row=6, column=2, sticky="w", padx=(12, 0), pady=5)
        runid_var = tk.StringVar(value="")
        ttk.Entry(form, textvariable=runid_var, width=18).grid(row=6, column=3, sticky="w", pady=5)

        progress = ttk.Progressbar(top, mode="determinate", maximum=100)
        progress.pack(fill="x", padx=14, pady=(6, 2))
        status = ttk.Label(top, text="就绪", foreground=MUTED)
        status.pack(fill="x", padx=14)

        log_wrap = ttk.Frame(top)
        log_wrap.pack(fill="both", expand=True, padx=14, pady=4)
        log_text = tk.Text(log_wrap, height=8, wrap="word", state="disabled",
                           font=("Consolas", 9))
        log_ys = ttk.Scrollbar(log_wrap, orient="vertical", command=log_text.yview)
        log_text.configure(yscrollcommand=log_ys.set)
        log_text.pack(side="left", fill="both", expand=True)
        log_ys.pack(side="right", fill="y")

        btns = ttk.Frame(top)
        btns.pack(fill="x", padx=14, pady=(0, 10))
        run_btn = ttk.Button(btns, text="开始评估")
        cancel_btn = ttk.Button(btns, text="取消", state="disabled")
        resume_btn = ttk.Button(btns, text="断点续跑", state="disabled")
        report_btn = ttk.Button(btns, text="打开报告", state="disabled")
        close_btn = ttk.Button(btns, text="关闭")
        run_btn.pack(side="left")
        cancel_btn.pack(side="left", padx=6)
        resume_btn.pack(side="left", padx=6)
        report_btn.pack(side="left", padx=6)
        close_btn.pack(side="right")

        state = {"proc": None, "q": queue.Queue(), "running": False, "cancelled": False,
                 "run_id": "", "report_path": "", "report_dir": "", "data_dir": "",
                 "code": 0, "after_id": None}

        def append_log(line):
            log_text.config(state="normal")
            log_text.insert("end", line.rstrip() + "\n")
            lines = int(log_text.index("end-1c").split(".")[0])
            if lines > 200:
                log_text.delete("1.0", f"{lines - 200}.0")
            log_text.see("end")
            log_text.config(state="disabled")

        def expected_report():
            rid = state["run_id"] or runid_var.get().strip()
            if state["report_path"]:
                cand = Path(state["report_path"])
                if cand.is_dir():
                    cand = cand / "report.html"
                return cand if cand.exists() else None
            if rid:
                html = ROOT / "reports" / "virtual_eval" / rid / "report.html"
                return html if html.exists() else None
            return None

        def refresh_report_btn():
            rep = expected_report()
            report_btn.config(state="normal" if rep and rep.exists() else "disabled")

        def update_resume_btn():
            can = bool((state["run_id"] or runid_var.get().strip())) and not state["running"]
            resume_btn.config(state="normal" if can else "disabled")

        def set_running_ui(running):
            run_btn.config(state="disabled" if running else "normal")
            cancel_btn.config(state="normal" if running else "disabled")
            if not running:
                update_resume_btn()

        def to_int(text):
            try:
                return int(float(text))
            except (TypeError, ValueError):
                return None

        def parse_stdout(line):
            if not line:
                return
            if line.startswith("PROGRESS "):
                kv = {}
                for part in line[len("PROGRESS "):].split():
                    if "=" in part:
                        k, v = part.split("=", 1)
                        kv[k] = v
                done = to_int(kv.get("done"))
                total = to_int(kv.get("total"))
                if total:
                    try:
                        if int(progress.cget("maximum")) != total:
                            progress.config(maximum=total)
                    except (tk.TclError, ValueError):
                        progress.config(maximum=total)
                if done is not None:
                    progress.config(value=done)
                phase = kv.get("phase", "")
                msg = kv.get("msg", "")
                status.config(text=" · ".join(x for x in (phase, msg) if x))
                append_log(line)
                return
            if line.startswith("RUN_ID="):
                state["run_id"] = line.split("=", 1)[1].strip()
                if not runid_var.get().strip():
                    runid_var.set(state["run_id"])
                append_log(line)
                update_resume_btn()
                return
            if line.startswith("DATA_DIR="):
                state["data_dir"] = line.split("=", 1)[1].strip()
                append_log(line)
                return
            if line.startswith("REPORT_DIR="):
                state["report_dir"] = line.split("=", 1)[1].strip()
                append_log(line)
                return
            if line.startswith("REPORT_PATH="):
                state["report_path"] = line.split("=", 1)[1].strip()
                append_log(line)
                refresh_report_btn()
                return
            append_log(line)

        def handle(msg):
            kind, payload = msg[0], msg[1]
            if kind == "out":
                parse_stdout(payload)
            elif kind == "err":
                append_log(f"[stderr] {payload}")
            elif kind == "done":
                state["code"] = payload
                state["running"] = False
                state["proc"] = None

        def finish():
            set_running_ui(False)
            refresh_report_btn()
            update_resume_btn()
            if state["cancelled"]:
                status.config(text="已取消（可用同一运行 ID 断点续跑）")
            elif state["code"] == 0:
                status.config(text="完成")
            else:
                status.config(text=f"失败（exit={state['code']}），日志见上方；报告可能未生成")

        def poll():
            if not top.winfo_exists():
                return
            try:
                while True:
                    handle(state["q"].get_nowait())
            except queue.Empty:
                pass
            if state["running"]:
                state["after_id"] = top.after(200, poll)
            else:
                finish()

        def start_proc(cmd):
            flags = 0x08000000 if os.name == "nt" else 0
            try:
                proc = subprocess.Popen(
                    cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                    text=True, encoding="utf-8", errors="replace", creationflags=flags)
            except Exception as exc:
                append_log(f"启动失败：{exc}")
                state.update(running=False, code=-1, proc=None)
                status.config(text=f"启动失败：{exc}")
                set_running_ui(False)
                return
            state["proc"] = proc
            state["running"] = True
            state["cancelled"] = False
            set_running_ui(True)

            def pump(stream, tag):
                for line in iter(stream.readline, ""):
                    if line:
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
            state["after_id"] = top.after(200, poll)

        def validate():
            start = start_var.get().strip()
            end = end_var.get().strip()
            try:
                s = datetime.strptime(start, "%Y-%m-%d")
                e = datetime.strptime(end, "%Y-%m-%d")
            except ValueError:
                messagebox.showwarning("日期格式", "开始/结束日期需为 YYYY-MM-DD。", parent=top)
                return None
            if not s < e:
                messagebox.showwarning("日期区间", "开始日期必须早于结束日期。", parent=top)
                return None
            sorts = [k for k, v in sort_vars.items() if v.get()]
            if not sorts:
                messagebox.showwarning("未选排序", "至少勾选一类排序账户。", parent=top)
                return None
            depths = [k for k, v in depth_vars.items() if v.get()]
            if not depths:
                messagebox.showwarning("未选深度", "至少勾选 top3 或 top5。", parent=top)
                return None
            reuse = reuse_var.get().strip()
            if reuse:
                rp = Path(reuse)
                if not rp.is_absolute():
                    rp = ROOT / reuse
                if not rp.is_dir():
                    messagebox.showwarning("缓存目录不存在",
                                           f"复用选样缓存目录不存在：{rp}", parent=top)
                    return None
            return start, end, sorts, depths, reuse

        def build_run_cmd(start, end, sorts, depths, reuse):
            cmd = module_prefix("us_stock_predictor.virtual_eval") + [
                   "run",
                   "--start", start, "--end", end,
                   "--budget", budget_var.get(),
                   "--sorts", ",".join(sorts),
                   "--depths", ",".join(depths),
                   "--workbench", self.workbench_id,
                   "--fee-bp", "10"]
            rid = runid_var.get().strip()
            if reuse:
                rp = Path(reuse)
                if not rp.is_absolute():
                    rp = ROOT / reuse
                cmd += ["--reuse-months", str(rp)]
            if rid:
                cmd += ["--run-id", rid]
            return cmd

        def start_run():
            parsed = validate()
            if not parsed:
                return
            start, end, sorts, depths, reuse = parsed
            cmd = build_run_cmd(start, end, sorts, depths, reuse)
            append_log("$ " + " ".join(cmd))
            status.config(text="启动中…")
            start_proc(cmd)

        def resume_run():
            rid = state["run_id"] or runid_var.get().strip()
            if not rid:
                messagebox.showwarning("缺少运行 ID", "请先填写运行 ID，或等待首次运行自动捕获。",
                                       parent=top)
                return
            cmd = module_prefix("us_stock_predictor.virtual_eval") + [
                   "resume", "--run-id", rid]
            append_log("$ " + " ".join(cmd))
            status.config(text="断点续跑中…")
            start_proc(cmd)

        def cancel_run():
            proc = state["proc"]
            if proc and state["running"]:
                state["cancelled"] = True
                try:
                    proc.terminate()
                except OSError:
                    pass
                status.config(text="正在取消…")

        def open_report():
            rep = expected_report()
            if rep and rep.exists():
                try:
                    os.startfile(str(rep))
                except OSError as exc:
                    messagebox.showwarning("打开失败", str(exc), parent=top)
            else:
                messagebox.showinfo("报告尚未生成", "报告尚未生成；完成后可再点「打开报告」。",
                                    parent=top)

        def on_close():
            proc = state["proc"]
            if proc and state["running"]:
                try:
                    proc.terminate()
                    try:
                        proc.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                except OSError:
                    pass
            if state["after_id"] is not None:
                try:
                    top.after_cancel(state["after_id"])
                except Exception:
                    pass
            top.destroy()

        run_btn.config(command=start_run)
        cancel_btn.config(command=cancel_run)
        resume_btn.config(command=resume_run)
        report_btn.config(command=open_report)
        close_btn.config(command=on_close)
        top.protocol("WM_DELETE_WINDOW", on_close)
        def _on_runid_change():
            update_resume_btn()
            refresh_report_btn()

        runid_var.trace_add("write", lambda *_a: _on_runid_change())
        update_resume_btn()
        top.update_idletasks()


    def focus(self):
        self.win.deiconify()
        self.win.lift()
        self.win.focus_force()


def open_window(app=None, pack_id="cs_sign10"):
    win = FactorLibrary(app=app, pack_id=pack_id)
    win.focus()
    return win


if __name__ == "__main__":
    open_window().win.mainloop()
