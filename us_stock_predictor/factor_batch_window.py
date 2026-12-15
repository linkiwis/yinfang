"""Desktop controls for local, frozen-input model5 batch trials.

The UI never calculates performance or edits config. Numerical work, ranking,
snapshot validation and resume checks belong to factor_batch.
"""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import date
from hashlib import sha256
from math import comb
from pathlib import Path
from queue import Empty, Queue
import random
import threading
import tkinter as tk
from tkinter import messagebox, simpledialog, ttk
import webbrowser

from . import factor_pool as fp, factor_registry, factor_silence, launch_sets
from .config import load_config


def generated_specs(factor_ids, count, minimum=5, maximum=30, seed=20261116):
    """Fixed-seed member sampling; IDs depend on ordered members, never rank."""
    ids=list(dict.fromkeys(factor_ids))
    count,minimum,maximum,seed=map(int,(count,minimum,maximum,seed))
    if not 1<=count<=1000:raise ValueError('生成数量须为1～1000组')
    if not 5<=minimum<=maximum<=30:raise ValueError('每组成员须为5～30项，最小值不能大于最大值')
    if maximum>len(ids):raise ValueError(f'只有{len(ids)}个可运行因子，成员上限不能超过可用数量')
    if count>sum(comb(len(ids),n) for n in range(minimum,maximum+1)):
        raise ValueError('所需不同组合数量超过可生成的成员集合数量')
    rng=random.Random(seed);seen=set();result=[]
    for _ in range(max(1000,count*100)):
        indexes=tuple(sorted(rng.sample(range(len(ids)),rng.randint(minimum,maximum))))
        if indexes in seen:continue
        seen.add(indexes);members=[ids[i] for i in indexes]
        digest=sha256('\n'.join(members).encode()).hexdigest()[:16]
        result.append({'id':'gen_'+digest,'name':f'新组合{len(members)}项_{digest[:8]}',
                       'factors':members,'transform':'原样','generation':{'seed':seed,'minimum':minimum,'maximum':maximum}})
        if len(result)==count:return result
    raise ValueError('可用组合接近用尽，未凑满数量；请扩大成员范围或减少数量')


def parse_symbols(text,allowed):
    symbols=list(dict.fromkeys(word.strip().upper() for word in text.replace('，',',').replace(' ', ',').split(',') if word.strip()))
    if not symbols:raise ValueError('至少选择一个标的')
    missing=set(symbols)-set(allowed)
    if missing:raise ValueError('标的不在已支持的本地参考池：'+'、'.join(sorted(missing)))
    return symbols


def date_window(start,end):
    try:a,b=date.fromisoformat(start.strip()),date.fromisoformat(end.strip())
    except ValueError:raise ValueError('日期须为YYYY-MM-DD') from None
    if a>=b:raise ValueError('开始日期须早于结束日期')
    return a.isoformat(),b.isoformat()


class TrialQueue:
    def __init__(self):self.rows={}
    def add(self,specs):
        proposed=deepcopy(self.rows)
        for spec in specs:
            ident=spec['id'];row=deepcopy(spec)
            old=proposed.get(ident)
            if old and (old['factors']!=row['factors'] or old.get('transform','原样')!=row.get('transform','原样')):
                raise ValueError('队列中相同ID的成员不同：'+ident)
            proposed[ident]=row
        added=len(proposed)-len(self.rows);self.rows=proposed;return added
    def remove(self,idents):
        for ident in idents:self.rows.pop(ident,None)
    def snapshot(self):return deepcopy(list(self.rows.values()))


def progress_text(state):
    total=state.get('total',0);done=state.get('completed',0);failed=state.get('failed',0)
    labels={'ready':'待运行','running':'运行中','stopping':'停止后续任务中','stopped':'已停止后续任务',
            'paused':'已停止后续任务','completed':'已完成','complete':'已完成','failed':'失败','interrupted':'已中断，可检查后继续'}
    text=f"{state.get('batch_id',state.get('id',''))} · {labels.get(state.get('status'),state.get('status','未知'))} · 完成 {done}/{total} · 失败 {failed}"
    if state.get('current'):text+=' · 当前 '+str(state['current'])
    if state.get('elapsed_seconds') is not None:text+=f" · 累计耗时 {float(state['elapsed_seconds']):.0f}秒"
    if state.get('estimated_remaining_seconds') is not None:text+=f" · 估计剩余 {float(state['estimated_remaining_seconds']):.0f}秒（仅估算）"
    if state.get('error'):text+='\n'+str(state['error'])
    return text


class FactorBatchWindow:
    def __init__(self,app):
        self.app=app;self.win=tk.Toplevel(app.win);self.win.title('本机组合批量实测 · 仓控模型7')
        self.win.geometry('1240x850');self.win.minsize(1020,720)
        self._pool=ThreadPoolExecutor(max_workers=1);self._future=None;self._after=None
        self._closed=False;self._closing=threading.Event();self._stop_event=threading.Event();self._events=Queue()
        self._active_batch=None;self._operation=None;self.queue=TrialQueue();self._batch_rows={}
        from .home_appearance import APPEARANCES
        self.palette=APPEARANCES.get(getattr(app,'_appearance','ocean'),APPEARANCES['ocean'])
        self.win.configure(bg=self.palette.background)
        ttk.Label(self.win,text='本机组合批量实测 · 置信度综合凯利模型7',font=('Microsoft YaHei',17,'bold')).pack(anchor='w',padx=14,pady=(10,4))
        ttk.Label(self.win,text='同一批冻结标的、预测模型、交易日期与费用。复用软件当前预测 → best → 模型7（kelly_conf7 执行层）→ 结算流程。旧研究排名不混入本榜。',wraplength=1180).pack(anchor='w',padx=14)
        options=ttk.LabelFrame(self.win,text='整批共用设置（创建后冻结，界面改动不影响正在运行的批次）');options.pack(fill='x',padx=12,pady=8)
        self.start=tk.StringVar(value='2025-01-02');self.end=tk.StringVar();self.workers=tk.StringVar(value='6')
        self.sort=tk.StringVar(value='夏普优先');self.symbols=tk.StringVar();self.query=tk.StringVar()
        for label,var,width in [('开始日期',self.start,12),('结束日期',self.end,12),('计算进程',self.workers,4)]:
            ttk.Label(options,text=label).pack(side='left',padx=(8,3));ttk.Entry(options,textvariable=var,width=width).pack(side='left')
        ttk.Label(options,text='排名').pack(side='left',padx=(12,3));ttk.Combobox(options,textvariable=self.sort,values=('夏普优先','年化优先'),state='readonly',width=10).pack(side='left')
        row=ttk.Frame(self.win);row.pack(fill='x',padx=12)
        ttk.Label(row,text='参与标的').pack(side='left');ttk.Entry(row,textvariable=self.symbols).pack(side='left',fill='x',expand=True,padx=7)
        ttk.Button(row,text='全部33',command=lambda:self.symbols.set(','.join(self.reference))).pack(side='left')
        ttk.Button(row,text='当前策略标的',command=self.use_current_symbols).pack(side='left',padx=4)
        self.model_note=ttk.Label(self.win,wraplength=1180);self.model_note.pack(fill='x',padx=14,pady=(4,7))
        panes=ttk.Panedwindow(self.win,orient='horizontal');panes.pack(fill='both',expand=True,padx=12)
        candidates=ttk.LabelFrame(panes,text='已有可运行因子组合');queued=ttk.LabelFrame(panes,text='本批测试队列（不写当前策略配置）')
        panes.add(candidates,weight=1);panes.add(queued,weight=1)
        bar=ttk.Frame(candidates);bar.pack(fill='x',padx=6,pady=5)
        ttk.Label(bar,text='搜索').pack(side='left');ttk.Entry(bar,textvariable=self.query).pack(side='left',fill='x',expand=True,padx=5)
        ttk.Button(bar,text='重载目录',command=self.reload_catalog).pack(side='left')
        self.available=self._tree(candidates,('count','rank'),(('count','成员数',65),('rank','测验排名',70)))
        buttons=ttk.Frame(candidates);buttons.pack(fill='x',padx=5,pady=5)
        ttk.Button(buttons,text='加入所选',command=self.add_selected).pack(side='left')
        ttk.Button(buttons,text='加入前100',command=self.add_top100).pack(side='left',padx=4)
        ttk.Button(buttons,text='加入当前可见',command=self.add_visible).pack(side='left')
        self.catalog_note=ttk.Label(candidates,wraplength=540);self.catalog_note.pack(fill='x',padx=7,pady=(0,5))
        self.queued=self._tree(queued,('count','origin'),(('count','成员数',65),('origin','来源',100)))
        self.available.bind('<Double-1>',lambda _:self.add_selected())
        self.queued.bind('<<TreeviewSelect>>',self.show_members)
        buttons=ttk.Frame(queued);buttons.pack(fill='x',padx=5,pady=5)
        ttk.Button(buttons,text='移除所选',command=self.remove_selected).pack(side='left')
        ttk.Button(buttons,text='清空队列',command=self.clear_queue).pack(side='left',padx=4)
        ttk.Button(buttons,text='生成新组合',command=self.generate).pack(side='left')
        self.queue_note=ttk.Label(queued,wraplength=540);self.queue_note.pack(fill='x',padx=7,pady=(0,5))
        self.members=ttk.Label(self.win,wraplength=1180);self.members.pack(fill='x',padx=14,pady=5)
        history=ttk.Frame(self.win);history.pack(fill='x',padx=12,pady=5)
        ttk.Label(history,text='历史批次').pack(side='left');self.history=tk.StringVar()
        self.history_box=ttk.Combobox(history,textvariable=self.history,state='readonly',width=60);self.history_box.pack(side='left',fill='x',expand=True,padx=6)
        self.history_box.bind('<<ComboboxSelected>>',lambda _:self.show_history())
        ttk.Button(history,text='刷新历史',command=self.reload_history).pack(side='left')
        self.note=tk.StringVar(value='先选组合加入队列，再开始本机测试。准备期不计交易，所有组合保留同一交易窗口内的空仓日。')
        ttk.Label(self.win,textvariable=self.note,wraplength=1180,justify='left').pack(fill='x',padx=14,pady=5)
        self.progress=ttk.Progressbar(self.win,mode='determinate');self.progress.pack(fill='x',padx=14,pady=3)
        actions=ttk.Frame(self.win);actions.pack(fill='x',padx=12,pady=(4,10))
        self.begin_button=ttk.Button(actions,text='开始本机批测',command=self.start_new);self.begin_button.pack(side='left')
        self.stop_button=ttk.Button(actions,text='停止后续任务',command=self.stop,state='disabled');self.stop_button.pack(side='left',padx=5)
        self.resume_button=ttk.Button(actions,text='继续所选批次',command=self.resume);self.resume_button.pack(side='left')
        self.verify_button=ttk.Button(actions,text='单组复核',command=self.verify);self.verify_button.pack(side='left',padx=5)
        ttk.Label(actions,text='停止会等待当前运行项完成；窗口关闭也会请求停止后续任务。').pack(side='right',padx=10)
        ranks=ttk.Frame(self.win);ranks.pack(fill='x',padx=12,pady=(0,10))
        ttk.Button(ranks,text='本批排名',command=self.open_ranking).pack(side='left')
        self.overall_button=ttk.Button(ranks,text='总排名',command=self.open_overall);self.overall_button.pack(side='left',padx=5)
        self.sync_top_button=ttk.Button(ranks,text='同步总榜前100',command=self.sync_top100);self.sync_top_button.pack(side='left')
        ttk.Label(ranks,text='总榜合并所选批次相同口径的历史实测、按组合去重；同步后可在因子池和策略组合选择，当前绑定不变。',wraplength=760).pack(side='left',padx=10)
        self.query.trace_add('write',lambda *_:self.render_available());self.win.protocol('WM_DELETE_WINDOW',self.close)
        self.win.bind('<Destroy>',self._destroyed)
        self.reload_catalog(initial=True);self.render_queue();self.reload_history()

    def _tree(self,parent,columns,headers):
        frame=ttk.Frame(parent);frame.pack(fill='both',expand=True,padx=5,pady=3)
        tree=ttk.Treeview(frame,columns=columns,show='tree headings',selectmode='extended',height=11)
        tree.heading('#0',text='组合名称 / ID');tree.column('#0',width=300,minwidth=200)
        for key,label,width in headers:tree.heading(key,text=label);tree.column(key,width=width,minwidth=50)
        scroll=ttk.Scrollbar(frame,command=tree.yview);tree.configure(yscrollcommand=scroll.set)
        scroll.pack(side='right',fill='y');tree.pack(fill='both',expand=True)
        return tree

    def backend(self):
        from . import factor_batch
        return factor_batch

    def _show_error(self,exc):
        self.note.set(str(exc));messagebox.showwarning('批量实测未执行',str(exc),parent=self.win)

    def reload_catalog(self,initial=False):
        try:
            from .factor_runtime import SPEC
            from . import factor_catalog,datastore
            self.cfg=load_config();self.reference=list(SPEC['reference_symbols'])
            self.workbench_id=str(getattr(self.app,'workbench_id','wb1') or 'wb1')
            self.silent=factor_silence.paused_ids(self.workbench_id)
            self.catalog=fp.packs(self.cfg);self.runnable={};unavailable=0
            for ident,spec in self.catalog.items():
                if spec.get('retired'):continue
                if set(spec.get('factors') or []) & self.silent:
                    unavailable+=1;continue
                try:fp.validate(self.cfg,ident,running=True)
                except ValueError:unavailable+=1;continue
                self.runnable[ident]=spec
            self.top_ids=list(factor_catalog.bundle()['top_ids'])
            self.factor_ids=[fid for fid in factor_registry.runnable_ids()
                             if fid not in fp.archived(self.cfg,'factors') and fid not in self.silent]
            self.render_available()
            self.catalog_note.config(text=f'可运行 {len(self.runnable)} 组；不可运行/已归档 {unavailable} 组未列入。'
                                          f'当前工作台静默 {len(self.silent)} 项已从目录和生成池排除；'
                                          '左侧测验排名只用于找组合，不是本批成绩。')
            resolved=launch_sets.resolve(self.cfg);self.model_ids=list(resolved['enabled_models'])
            self.model_note.config(text=f"预测名单固定为当前配置的{len(self.model_ids)}项："+'、'.join(self.model_ids)+'。仓控固定模型7（kelly_conf7 执行层）。')
            if initial:
                self.symbols.set(','.join(self.reference));last=[]
                for symbol in self.reference:
                    frame=datastore.load_kline(symbol)
                    if frame is not None and not frame.empty:last.append(str(frame.date.max())[:10])
                if last:self.end.set(min(last))
        except (ValueError,OSError,ImportError,KeyError) as exc:self._show_error(exc)

    def render_available(self):
        if not hasattr(self,'runnable') or self._closed:return
        self.available.delete(*self.available.get_children());words=self.query.get().casefold().split()
        for ident,spec in self.runnable.items():
            haystack=(ident+' '+spec.get('name','')+' '+' '.join(spec['factors'])).casefold()
            if not all(word in haystack for word in words):continue
            self.available.insert('', 'end',iid=ident,text=f"{spec.get('name',ident)} ({ident})",values=(len(spec['factors']),spec.get('rank') or '—'))

    def _specs(self,idents):
        missing=[ident for ident in idents if ident not in self.runnable]
        if missing:raise ValueError('这些组合当前不可运行：'+'、'.join(missing[:8]))
        return [{'id':ident,'name':self.runnable[ident].get('name',ident),'factors':list(self.runnable[ident]['factors']),
                 'transform':self.runnable[ident].get('transform','原样')} for ident in idents]

    def add_selected(self):self.add_ids(list(self.available.selection()))
    def add_visible(self):self.add_ids(list(self.available.get_children()))
    def add_top100(self):self.add_ids(self.top_ids)
    def add_ids(self,idents):
        try:
            if not idents:raise ValueError('请先选择要加入测试的组合')
            self.queue.add(self._specs(idents));self.render_queue()
        except ValueError as exc:self._show_error(exc)

    def render_queue(self):
        self.queued.delete(*self.queued.get_children())
        for ident,spec in self.queue.rows.items():
            self.queued.insert('', 'end',iid=ident,text=f"{spec.get('name',ident)} ({ident})",values=(len(spec['factors']),'固定seed生成' if spec.get('generation') else '已有组合'))
        self.queue_note.config(text=f'已排队 {len(self.queue.rows)} 组。新生成组合只加入本次快照，不会改当前策略或历史排名。')
    def remove_selected(self):self.queue.remove(self.queued.selection());self.render_queue()
    def clear_queue(self):self.queue=TrialQueue();self.render_queue()
    def show_members(self,_=None):
        selected=self.queued.selection()
        if selected:
            spec=self.queue.rows[selected[0]];self.members.config(text=selected[0]+'：'+'、'.join(spec['factors']))

    def generate(self):
        silent=factor_silence.paused_ids(str(getattr(self,'workbench_id','wb1') or 'wb1'))
        self.factor_ids=[fid for fid in self.factor_ids if fid not in silent]
        if len(self.factor_ids)<5:
            messagebox.showwarning('可用因子不足',
                                   f'当前工作台静默 {len(silent)} 项，已实现、未归档且未静默的因子只有 '
                                   f'{len(self.factor_ids)} 项，至少需要 5 项。',parent=self.win)
            return
        win=tk.Toplevel(self.win);win.title('生成本批新因子组合');win.geometry('480x310')
        values={key:tk.StringVar(value=value) for key,value in [('count','20'),('minimum','5'),('maximum','30'),('seed','20261116')]}
        for key,label in [('count','生成数量（最多1000）'),('minimum','每组最少因子'),('maximum','每组最多因子'),('seed','随机种子（同值可复现）')]:
            row=ttk.Frame(win);row.pack(fill='x',padx=12,pady=5);ttk.Label(row,text=label).pack(side='left');ttk.Entry(row,textvariable=values[key],width=15).pack(side='right')
        ttk.Label(win,text=f'只从当前{len(self.factor_ids)}个已实现、未归档且未静默的因子取成员。\n不同组合不会被解释成独立统计证据；运行后才有成绩。',wraplength=450).pack(padx=12,pady=8)
        def submit():
            try:
                specs=generated_specs(self.factor_ids,**{k:v.get() for k,v in values.items()})
                added=self.queue.add(specs);self.render_queue();self.note.set(f'已加入{added}个新组合；重复成员组合不重复加入。');win.destroy()
            except (ValueError,TypeError) as exc:messagebox.showwarning('未生成',str(exc),parent=win)
        ttk.Button(win,text='生成并加入队列',command=submit).pack(pady=8)

    def use_current_symbols(self):
        try:self.symbols.set(','.join(w['symbol'].upper() for w in launch_sets.watchlist_for(self.cfg,self.cfg['active_profile'])))
        except (KeyError,ValueError) as exc:self._show_error(exc)

    def request_settings(self):
        start,end=date_window(self.start.get(),self.end.get())
        try:workers=int(self.workers.get())
        except ValueError:raise ValueError('计算进程须为1～12整数') from None
        if not 1<=workers<=12:raise ValueError('计算进程须为1～12整数')
        symbols=parse_symbols(self.symbols.get(),self.reference)
        if not self.queue.rows:raise ValueError('测试队列为空')
        silent=factor_silence.paused_ids(str(getattr(self,'workbench_id','wb1') or 'wb1'))
        bad=[ident for ident,spec in self.queue.rows.items() if set(spec.get('factors') or []) & silent]
        if bad:raise ValueError('队列含静默因子，不能开始批测；先移除这些组合：'+'、'.join(bad[:8]))
        cfg=deepcopy(self.cfg);known={w['symbol'].upper():w for w in cfg['watchlist']}
        cfg['watchlist']=[deepcopy(known.get(symbol,{'symbol':symbol,'aliases':[]})) for symbol in symbols]
        cfg['enabled_models']=list(self.model_ids)
        # Backend takes this shared watchlist as the batch's explicit symbols;
        # it must not re-resolve a saved profile and overwrite this selection.
        cfg.pop('_launch_plan',None)
        return cfg,self.queue.snapshot(),start,end,workers,'sharpe' if self.sort.get()=='夏普优先' else 'ann'

    def _set_busy(self,busy):
        for button in (self.begin_button,self.resume_button,self.verify_button):button.config(state='disabled' if busy else 'normal')
        for name in ('overall_button','sync_top_button'):
            button=getattr(self,name,None)
            if button is not None:button.config(state='disabled' if busy else 'normal')
        self.stop_button.config(state='normal' if busy and self._operation in ('new','resume') else 'disabled')

    def start_new(self):
        if self._future is not None:return
        try:settings=self.request_settings();self.backend()
        except (ValueError,ImportError,OSError) as exc:self._show_error(exc);return
        self._active_batch=None;self._stop_event.clear();self._operation='new';self._set_busy(True)
        self.note.set('正在冻结本地输入和批次设置；未出现成绩前不会填入研究榜指标。')
        self._future=self._pool.submit(self._create_and_run,settings);self._schedule_poll()

    def _create_and_run(self,settings):
        cfg,specs,start,end,workers,sort_by=settings;backend=self.backend()
        ident=backend.create_batch(cfg,specs,start,end,workers=workers,sort_by=sort_by)
        self._events.put(('created',ident))
        if self._closing.is_set() or self._stop_event.is_set():return {'batch_id':ident,'status':'ready'}
        result=backend.run_batch(ident)
        return {'batch_id':ident,'result':result}

    def selected_batch(self):
        label=self.history.get();ident=self._batch_rows.get(label)
        if not ident:raise ValueError('请先选择一个历史批次')
        return ident

    def resume(self):
        if self._future is not None:return
        try:ident=self.selected_batch();self.backend()
        except (ValueError,ImportError) as exc:self._show_error(exc);return
        self._active_batch=ident;self._operation='resume';self._stop_event.clear();self._set_busy(True)
        self._future=self._pool.submit(self.backend().run_batch,ident);self._schedule_poll()

    def stop(self):
        if self._operation not in ('new','resume'):return
        self._stop_event.set()
        if self._active_batch:
            try:self.backend().request_stop(self._active_batch)
            except (ValueError,OSError) as exc:self._show_error(exc);return
        self.note.set('已请求停止后续任务；当前运行项及已开始的共享计算完成后退出，可继续此批次。')

    def verify(self):
        if self._future is not None:return
        try:ident=self.selected_batch()
        except ValueError as exc:self._show_error(exc);return
        recipe=simpledialog.askstring('单组独立复核','输入本批次已完成组合ID；将独立重算，并核对模型7仓位、账本和指标。',parent=self.win)
        if not recipe:return
        self._active_batch=ident;self._operation='verify';self._set_busy(True)
        self.note.set('正在独立重算单组，与已完成的批测账本逐项核对。')
        self._future=self._pool.submit(self.backend().verify_trial,ident,recipe.strip());self._schedule_poll()

    def _schedule_poll(self):
        if not self._closed:self._after=self.win.after(300,self._poll)

    def _poll(self):
        self._after=None
        if self._closed:return
        while True:
            try:kind,value=self._events.get_nowait()
            except Empty:break
            if kind=='created':
                self._active_batch=value;self.reload_history(select=value)
                if self._stop_event.is_set():self.backend().request_stop(value)
        if self._active_batch and self._operation in ('new','resume'):
            try:
                state=self.backend().status(self._active_batch);self.note.set(progress_text(state))
                self.progress.config(maximum=max(1,state.get('total',1)),value=state.get('completed',0)+state.get('failed',0))
            except (ValueError,OSError) as exc:self.note.set('读取进度暂不可用：'+str(exc))
        if self._future is None:return
        if not self._future.done():self._schedule_poll();return
        future=self._future;self._future=None
        try:
            result=future.result()
            if self._operation=='verify':
                passed=bool(result.get('passed')) if isinstance(result,dict) else False
                self.note.set(('独立复核通过：' if passed else '独立复核未通过：')+str(result))
            elif self._operation=='overall':
                path=Path(result['index_path'])
                if not path.is_file():raise ValueError('总榜页面未生成，请查看总榜生成错误')
                webbrowser.open(path.resolve().as_uri())
                self.note.set(f"总排名已更新：同口径 {result.get('ranked',0)} 个不同组合，前100收录 {result.get('top100_count',0)} 组。不同口径分榜；池目录需点击同步。")
            elif self._operation=='sync_top100':
                catalog=result.get('catalog',result);self.reload_catalog()
                added=f"新增 {catalog['added_count']} 组，" if 'added_count' in catalog else ''
                retired=f"本次退出前100 {catalog['retired_count']} 组；" if 'retired_count' in catalog else ''
                self.note.set(f"实测前100已同步 {catalog.get('top_count',result.get('top100_count',0))} 组；{added}{retired}退榜数据保留，当前策略绑定不变。因子池和策略组合管理可重新载入目录。")
            elif self._active_batch:
                self.note.set(progress_text(self.backend().status(self._active_batch)))
            result_data=result.get('result',result) if isinstance(result,dict) else {}
            if result_data.get('overall_warning'):
                self.note.set(self.note.get()+'\n计算已保存，总榜暂未刷新，可手动刷新：'+str(result_data['overall_warning']))
        except Exception as exc:
            self.note.set('本次操作未完成：'+str(exc));self.app._echo('组合批测：'+str(exc))
        target=getattr(self,'_rank_batch',None) if self._operation in ('overall','sync_top100') else self._active_batch
        self._set_busy(False);self.reload_history(select=target)

    def reload_history(self,select=None):
        try:rows=self.backend().list_batches()
        except (ImportError,ValueError,OSError) as exc:self.note.set('批次记录未读取：'+str(exc));return
        self._batch_rows={}
        for row in rows:
            ident=row.get('batch_id',row.get('id',''))
            if not ident:continue
            label=f"{ident} · {row.get('status','未知')} · {row.get('completed',0)}/{row.get('total',0)}"
            self._batch_rows[label]=ident
        self.history_box.config(values=list(self._batch_rows))
        target=select or self._active_batch
        if target:
            label=next((key for key,value in self._batch_rows.items() if value==target),None)
            if label:self.history.set(label)
        elif self._batch_rows and self.history.get() not in self._batch_rows:self.history.set(next(iter(self._batch_rows)))

    def show_history(self):
        if self._future is not None:return
        try:self.note.set(progress_text(self.backend().status(self.selected_batch())))
        except (ValueError,OSError) as exc:self._show_error(exc)

    def open_ranking(self):
        try:
            ident=self.selected_batch();folder=Path(self.backend().batch_dir(ident));path=folder/'index.html'
            if not path.is_file():raise ValueError('该批次尚无可浏览排名，先开始或继续计算')
            webbrowser.open(path.resolve().as_uri())
        except (ValueError,OSError) as exc:self._show_error(exc)

    def _start_rank_operation(self,operation):
        if self._closed:return
        if self._future is not None:
            self.note.set('已有操作正在运行，请等待完成后再刷新或同步总榜。');return
        try:
            from . import factor_leaderboard
            batch_id=self._batch_rows.get(self.history.get())
            action=factor_leaderboard.refresh if operation=='overall' else factor_leaderboard.sync_top100
            self._rank_batch=batch_id;self._operation=operation;self._set_busy(True)
            self.note.set('正在后台核对同口径历史实测并'+('生成总排名；不会启动组合计算。' if operation=='overall' else '同步前100；不改当前策略选择。'))
            self._future=self._pool.submit(action,batch_id=batch_id);self._schedule_poll()
        except (ImportError,ValueError,OSError) as exc:
            self._set_busy(False);self._show_error(exc)

    def open_overall(self):self._start_rank_operation('overall')
    def sync_top100(self):self._start_rank_operation('sync_top100')

    def close(self,*,destroy=True):
        if self._closed:return
        self._closing.set()
        if self._future is not None and self._operation in ('new','resume'):
            self._stop_event.set()
            if self._active_batch:
                try:self.backend().request_stop(self._active_batch)
                except (ValueError,OSError):pass
        self._closed=True
        if self._after:
            try:self.win.after_cancel(self._after)
            except tk.TclError:pass
            self._after=None
        self._pool.shutdown(wait=False,cancel_futures=True)
        if destroy:self.win.destroy()

    def _destroyed(self,event):
        if event.widget is self.win and not self._closed:self.close(destroy=False)
