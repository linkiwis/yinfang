"""启动器中的策略组合编辑页。三栏作为一次保存提交。"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import tkinter as tk
from tkinter import messagebox, simpledialog, ttk

from . import launch_sets as ls, model_pool, factor_pool
from .config import load_config
from .home_appearance import APPEARANCES


class StrategyComboWindow:
    LABELS = {ls.SYMBOLS: "参与标的", ls.PREDICTION: "预测模型", ls.SIZING: "仓控模型", ls.FACTOR: "因子组合"}

    def __init__(self, app, make_scrollable):
        self.app = app
        self.p = p = APPEARANCES.get(app._appearance, APPEARANCES["ocean"])
        self.win = tk.Toplevel(app.win, bg=p.background)
        self.win.title("策略组合管理")
        self.win.geometry("1060x700")
        self.win.minsize(830, 540)
        self.win.protocol("WM_DELETE_WINDOW", self._close)
        self._pool = ThreadPoolExecutor(max_workers=1)
        self._sync_future = None
        self._poll_after = None
        self._closed = False
        self.win.bind('<Destroy>', self._destroyed)

        page = tk.Frame(self.win, bg=p.background, padx=14, pady=12)
        page.pack(fill="both", expand=True)
        tk.Label(page, text="策略组合管理", bg=p.background, fg=p.text,
                 font=("Microsoft YaHei", 17, "bold")).pack(anchor="w")
        tk.Label(page, text="独立选择标的、预测、仓控及一套因子组合。测验前100已接入；其他组合按实际公式校验运行。",
                 bg=p.background, fg=p.muted, font=("Microsoft YaHei", 10)).pack(anchor="w", pady=(3, 10))
        split = tk.Frame(page, bg=p.background)
        split.pack(fill="both", expand=True)
        left = tk.Frame(split, bg=p.panel, width=245, highlightbackground=p.border, highlightthickness=1)
        left.pack(side="left", fill="y", padx=(0, 10))
        left.pack_propagate(False)
        right = tk.Frame(split, bg=p.panel, highlightbackground=p.border, highlightthickness=1)
        right.pack(side="left", fill="both", expand=True)
        actions = tk.Frame(left, bg=p.panel, padx=8, pady=8)
        actions.pack(side="bottom", fill="x")
        for i, (label, command) in enumerate((("新建组合", self._create), ("复制组合", self._copy),
                                              ("改名", self._rename), ("移除", self._remove))):
            self._button(actions, label, command).grid(row=i // 2, column=i % 2, sticky="ew", padx=2, pady=2)
        for column in range(2):
            actions.columnconfigure(column, weight=1)
        self.sidebar, _ = make_scrollable(left, bg=p.panel)
        self.heading = tk.Label(right, bg=p.panel, fg=p.text, font=("Microsoft YaHei", 14, "bold"), anchor="w")
        self.heading.pack(fill="x", padx=12, pady=(9, 5))
        tabs = tk.Frame(right, bg=p.panel)
        tabs.pack(fill="x", padx=10)
        self.tabs = {}
        for kind, label in self.LABELS.items():
            button = self._button(tabs, label, lambda value=kind: self._tab(value))
            button.pack(side="left", fill="x", expand=True, padx=2)
            self.tabs[kind] = button
        filters = tk.Frame(right, bg=p.panel)
        filters.pack(fill="x", padx=12, pady=8)
        self.query, self.only_selected = tk.StringVar(), tk.BooleanVar()
        self.sector = tk.StringVar(value="全部板块")
        tk.Label(filters, text="搜索", bg=p.panel, fg=p.text).pack(side="left")
        tk.Entry(filters, textvariable=self.query, bg=p.tile, fg=p.text, insertbackground=p.text,
                 relief="flat").pack(side="left", fill="x", expand=True, padx=(6, 8), ipady=4)
        self.sector_box = ttk.Combobox(filters, textvariable=self.sector, state="readonly", width=13)
        self.sector_box.bind("<<ComboboxSelected>>", lambda _event: self._render_rows())
        self.only_box = tk.Checkbutton(filters, text="只看已选", variable=self.only_selected, command=self._render_rows,
                                      bg=p.panel, fg=p.text, activebackground=p.panel,
                                      activeforeground=p.text, selectcolor=p.tile)
        self.only_box.pack(side="left")

        ranks = tk.Frame(right, bg=p.panel, padx=12)
        ranks.pack(fill="x")
        self.trial_sync_button = self._button(ranks, "同步实测前100", self._sync_trials)
        self.trial_sync_button.pack(side="left")
        self.rank_note = tk.StringVar(value="同步只更新可选目录；当前勾选、运行组合及未保存改动保持不变。")
        tk.Label(ranks, textvariable=self.rank_note, bg=p.panel, fg=p.muted,
                 anchor="w", justify="left", wraplength=430).pack(side="left", padx=7, fill="x", expand=True)

        footer = tk.Frame(right, bg=p.panel, padx=12, pady=8)
        footer.pack(side="bottom", fill="x")
        self.help = tk.Label(footer, bg=p.panel, fg=p.muted, justify="left", anchor="w", wraplength=530)
        self.help.pack(fill="x", pady=(0, 6))
        self._button(footer, "保存组合", self._save, primary=True).pack(side="left")
        self._button(footer, "设为运行组合", self._activate).pack(side="left", padx=7)
        self._button(footer, "重载已保存设置", self._reload).pack(side="left")
        self.rows, _ = make_scrollable(right, bg=p.panel)
        self.kind = ls.SYMBOLS
        self.query.trace_add("write", lambda *_: self._render_rows())
        active, _ = model_pool.list_profiles()
        self._load(active)

    def _button(self, parent, text, command, primary=False):
        p = self.p
        return tk.Button(parent, text=text, command=command, relief="flat", cursor="hand2",
                         font=("Microsoft YaHei", 9), padx=8, pady=5,
                         bg=p.accent if primary else p.tile, fg="white" if primary else p.text,
                         activebackground=p.accent_hover if primary else p.hover,
                         activeforeground="white" if primary else p.text)

    def _load(self, profile):
        from .sector_rotation import SECTORS, _categories
        self.cfg, self.profile = load_config(), profile
        self.previous = ls.setup(self.cfg, profile, include_factors=True)
        self.selected = {kind: set(ids) for kind, ids in self.previous.items()}
        self.stock_meta = {w["symbol"].upper(): "、".join(w.get("aliases") or ())
                           for w in self.cfg["watchlist"]}
        categories = _categories(self.cfg)
        self.stock_sectors = {sym: ("其他标的" if categories.get(sym) == "OTHER"
                                    else SECTORS.get(categories.get(sym), "未归类"))
                              for sym in self.stock_meta}
        self.sector_box.config(values=("全部板块", *sorted(set(self.stock_sectors.values()))))
        self.sector.set("全部板块")
        for child in self.sidebar.winfo_children():
            child.destroy()
        active = self.cfg.get("active_profile") or "默认"
        for item in ls.profile_names(self.cfg):
            saved = ls.setup(self.cfg, item)
            title = f"{item}    · 当前运行" if item == active else item
            subtitle = "  ·  ".join(f"{len(saved[kind])} 个{label}"
                                    for kind, label in ((ls.SYMBOLS, "标的"), (ls.PREDICTION, "预测"), (ls.SIZING, "仓控")))
            button = self._button(self.sidebar, f"{title}\n{subtitle}",
                                  lambda value=item: self._select(value), primary=item == profile)
            button.config(anchor="w", justify="left", wraplength=208)
            button.pack(fill="x", padx=8, pady=(8, 0))
        self._tab(self.kind)

    def _tab(self, kind):
        self.kind = kind
        if kind == ls.SYMBOLS:
            self.sector_box.pack(side="left", before=self.only_box, padx=(0, 6))
        else:
            self.sector_box.pack_forget()
        if self.query.get():
            self.query.set("")
        else:
            self._render_rows()

    def _entries(self):
        if self.kind == ls.SYMBOLS:
            known = self.stock_meta
            for sym, alias in known.items():
                yield sym, f"{sym}  {alias}", self.stock_sectors[sym]
        elif self.kind == ls.FACTOR:
            known = factor_pool.packs(self.cfg)
            archived = factor_pool.archived(self.cfg, 'packs')
            for mid, spec in known.items():
                if (mid not in archived and not spec.get('retired')) or mid in self.selected[self.kind]:
                    prefix = '已归档。' if mid in archived else ''
                    if spec.get('retired'):
                        prefix += '已退出前100；当前已选组合保留可运行，不自动替换。'
                    yield mid, spec['name'], prefix + spec['desc']
        else:
            known = ls.catalog(self.kind)
            archived = ls.archived(self.cfg, self.kind)
            for mid, spec in known.items():
                if mid not in archived or mid in self.selected[self.kind]:
                    desc = "已归档，请取消勾选" if mid in archived else spec.get("desc", "")
                    yield mid, f"{spec['name']}  ({mid})", desc
        for mid in sorted(self.selected[self.kind] - set(known)):
            yield mid, mid, "已不可用，请取消勾选"

    def _render_rows(self):
        p = self.p
        for widget in self.rows.winfo_children():
            widget.destroy()
        self._checks = []
        query = self.query.get().strip().casefold()
        selected = self.selected[self.kind]
        for mid, title, detail in self._entries():
            if query and query not in f"{title} {detail}".casefold():
                continue
            if self.only_selected.get() and mid not in selected:
                continue
            if (self.kind == ls.SYMBOLS and self.sector.get() != "全部板块"
                    and detail != self.sector.get()):
                continue
            row = tk.Frame(self.rows, bg=p.tile, padx=7, pady=3)
            row.pack(fill="x", padx=12, pady=2)
            var = tk.BooleanVar(value=mid in selected)
            self._checks.append(var)
            tk.Checkbutton(row, text=title, variable=var, bg=p.tile, fg=p.text,
                           activebackground=p.hover, activeforeground=p.text, selectcolor=p.panel,
                           anchor="w", font=("Microsoft YaHei", 10),
                           command=lambda item=mid, checked=var: self._toggle(item, checked.get())
                           ).pack(fill="x")
            if detail:
                tk.Label(row, text=detail, bg=p.tile, fg=p.muted, anchor="w",
                         justify="left", wraplength=510).pack(fill="x", padx=(24, 0))
        if not self._checks:
            tk.Label(self.rows, text="没有符合当前筛选的条目", bg=p.panel, fg=p.muted).pack(pady=16)
        self._summarize()

    def _toggle(self, mid, checked):
        selected = self.selected[self.kind]
        if checked:
            if self.kind == ls.FACTOR:
                selected.clear()
            selected.add(mid)
        else:
            selected.discard(mid)
        if self.only_selected.get() or self.kind == ls.FACTOR:
            self._render_rows()
        else:
            self._summarize()

    def _summarize(self):
        p = self.p
        self.heading.config(text=f"{self.profile}    {'有待保存的改动' if self._dirty() else '已保存'}")
        for kind, button in self.tabs.items():
            active = kind == self.kind
            button.config(text=f"{self.LABELS[kind]}  {len(self.selected[kind])}",
                          bg=p.accent if active else p.tile, fg="white" if active else p.text)
        sizing = self.selected[ls.SIZING]
        catalog = ls.catalog(ls.SIZING)
        hidden = {catalog[mid].get("base_method") for mid in sizing if mid in catalog} - sizing - {None}
        message = "标的和预测至少各选一项；因子组合选一套。前100组合可运行，历史测验收益与本次运行收益分开。研究组合只替换逻辑回归分支。"
        chosen = self.selected.get(ls.FACTOR, {factor_pool.DEFAULT})
        if len(chosen)==1:
            try:factor_pool.validate(self.cfg,next(iter(chosen)),running=True)
            except ValueError as exc:message+=' 当前选择不可运行：'+str(exc)
        reference = (self.cfg.get("launch_sets") or {}).get("reference_symbols", self.stock_meta)
        if self.selected[ls.SYMBOLS] != set(reference):
            message += " 本名单单独回验，原日常跟踪和基金沿用原名单。"
        if hidden:
            message += " 仅用于基础目标：" + "、".join(catalog.get(mid, {}).get("name", mid) for mid in sorted(hidden)) + "。"
        self.help.config(text=message)

    def _dirty(self):
        return any(ids != set(self.previous[kind]) for kind, ids in self.selected.items())

    def _can_leave(self):
        return not self._dirty() or messagebox.askyesno("尚未保存", "放弃当前改动并继续？", parent=self.win)

    def _select(self, profile):
        if profile != self.profile and self._can_leave():
            self._load(profile)

    def _reload(self):
        if self._can_leave():
            active, profiles = model_pool.list_profiles()
            self._load(self.profile if self.profile in profiles else active)

    def _sync_trials(self):
        if self._closed:
            return
        if self._sync_future is not None:
            self.rank_note.set('实测前100正在同步，请等待当前操作完成。')
            return
        try:
            from .factor_leaderboard import sync_top100
        except ImportError as exc:
            self.rank_note.set('实测总榜尚未安装：'+str(exc))
            return
        self.rank_note.set('正在核对总榜并同步前100；未保存的四栏勾选保持不变。')
        self.trial_sync_button.config(state='disabled')
        self._sync_future = self._pool.submit(sync_top100)
        self._poll_after = self.win.after(100, self._poll_trials)

    def _poll_trials(self):
        self._poll_after = None
        if self._closed:
            return
        if not self._sync_future.done():
            self._poll_after = self.win.after(100, self._poll_trials)
            return
        future, self._sync_future = self._sync_future, None
        self.trial_sync_button.config(state='normal')
        try:
            result = future.result()
            # Packs are loaded from the shared published catalog in _entries.
            # Do not call _load: it would discard the unsaved four-column form.
            self._render_rows()
            catalog = result.get('catalog', result)
            changed = f"新增 {catalog['added_count']} 组，" if 'added_count' in catalog else ''
            retired = f"本次退出前100 {catalog['retired_count']} 组；" if 'retired_count' in catalog else ''
            self.rank_note.set(f"已同步 {catalog.get('top_count', result.get('top100_count', 0))} 组；{changed}{retired}退榜数据保留，当前勾选及运行组合不变。")
        except Exception as exc:
            self.rank_note.set('实测前100未同步，原目录及当前勾选保留：'+str(exc))
            messagebox.showwarning('实测榜单未同步', str(exc), parent=self.win)

    def _close(self):
        if self._can_leave():
            self._shutdown()
            self.win.destroy()

    def _shutdown(self):
        if getattr(self, '_closed', False):
            return
        self._closed = True
        if getattr(self, '_poll_after', None):
            try:
                self.win.after_cancel(self._poll_after)
            except tk.TclError:
                pass
            self._poll_after = None
        if getattr(self, '_pool', None) is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)

    def _destroyed(self, event):
        if event.widget is self.win:
            self._shutdown()

    def _result(self, result, profile=None):
        ok, message = result
        if not ok:
            messagebox.showwarning("设置未保存", message, parent=self.win)
            return
        self._load(profile or self.profile)
        self.help.config(text=message)
        self.app._echo(message)
        self.app._strategy_saved()

    def _save(self):
        self._result(ls.save_setup(self.profile, self.selected, previous=self.previous))

    def _activate(self):
        if self._dirty():
            messagebox.showwarning("先保存组合", "请先保存四栏设置，再设为运行组合。", parent=self.win)
            return
        self._result(model_pool.set_active_profile(self.profile))

    def _copy(self):
        if self._dirty():
            messagebox.showwarning("先保存组合", "复制使用已保存的四栏设置。", parent=self.win)
            return
        name = simpledialog.askstring("复制策略组合", "输入新组合名称", parent=self.win)
        if name:
            self._result(model_pool.copy_profile(self.profile, name), name.strip())

    def _create(self):
        if self._can_leave() and (name := simpledialog.askstring("新建策略组合", "输入新名称", parent=self.win)):
            self._result(model_pool.create_profile(name), name.strip())

    def _rename(self):
        if self._can_leave() and (name := simpledialog.askstring("重命名策略组合", "输入新名称", parent=self.win)):
            self._result(model_pool.rename_profile(self.profile, name), name.strip())

    def _remove(self):
        if not self._can_leave() or not messagebox.askyesno(
                "移除策略组合", f"从列表移除「{self.profile}」？历史数据和报告仍保留。", parent=self.win):
            return
        result = model_pool.delete_profile(self.profile)
        profile = model_pool.list_profiles()[0] if result[0] else None
        self._result(result, profile)
