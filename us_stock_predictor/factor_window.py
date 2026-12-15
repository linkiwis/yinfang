"""Paged factor catalog and editor. Search and paging never reload the catalog."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import math
import tkinter as tk
from tkinter import ttk, messagebox, simpledialog
from . import factor_pool as fp, factor_silence
from .config import load_config

ALL = '全部'


def search_text(key, row):
    return (' '.join(str(row.get(k, '')) for k in
                     ('name', 'family', 'status', 'desc', 'source', 'scope', 'rank'))+' '+key+' '+
            ' '.join(row.get('factors',()))).casefold()


def filtered_ids(rows, index, query='', *, status=ALL, family=ALL,
                 archived=(), include_archived=False, exclude=(), retained=()):
    words=query.casefold().split(); hidden=set(archived); excluded=set(exclude); retained=set(retained)
    return [key for key,row in rows.items()
            if key not in excluded and (include_archived or key not in hidden)
            and (include_archived or not row.get('retired') or key in retained)
            and (status==ALL or row.get('status')==status)
            and (family==ALL or row.get('family',row.get('transform',''))==family)
            and all(word in index[key] for word in words)]


def page_slice(ids, page, size):
    size=max(1,int(size));pages=max(1,math.ceil(len(ids)/size));page=min(max(0,int(page)),pages-1)
    return ids[page*size:(page+1)*size],page,pages


class MemberSelection:
    """Ordered member set independent of visible search/page rows."""
    def __init__(self, ids=()):self.ids=list(dict.fromkeys(ids))
    def add(self, ids, limit):
        proposed=list(dict.fromkeys(self.ids+list(ids)))
        if len(proposed)>limit:return False
        self.ids=proposed;return True
    def remove(self, ids):
        drop=set(ids);self.ids=[fid for fid in self.ids if fid not in drop]


def detail_text(mode, key, row, factors):
    lines=[f"{row.get('name',key)} · ID：{key}",
           f"状态：{row.get('status','未知')} · 分类：{row.get('family',row.get('transform','未分类'))}",row.get('desc','')]
    for field,label in (('scope','作用域'),('source','来源'),('evidence','检验记录'),('rank','当前测验排名'),('revision','名单版本')):
        if row.get(field) is not None:lines.append(f'{label}：{row[field]}')
    if row.get('retired'):lines.append('已退出当前前100：定义与已有策略绑定保留，不自动换成另一组。')
    if row.get('managed_pack'):lines.append('榜单管理组合：在独立名单更新；修改成员请复制为自定义组合。')
    if mode=='packs':
        lines.append(f"成员（{len(row['factors'])}项）：")
        lines.extend(f"  {fid} · {factors.get(fid,{}).get('name',fid)}" for fid in row['factors'])
        metrics=row.get('metrics') or row.get('research_metrics')
        if metrics:
            def metric(key,pct=False):
                value=metrics.get(key)
                return '—' if value is None else (f'{float(value):.2%}' if pct else f'{float(value):.3f}')
            lines.append('测验历史指标：年化 '+metric('ann',True)+'；夏普 '+metric('sharpe')+'；卡玛 '+metric('calmar')+'；最大回撤 '+metric('dd',True))
        lines.append('说明：排名和测验收益属于历史研究，不是当前策略的新收益；能否运行以执行器校验为准。')
    return '\n'.join(str(v) for v in lines if v)


class FactorPoolWindow:
    def __init__(self,app):
        self.app=app;self.win=tk.Toplevel(app.win);self.win.title('因子池与因子组合')
        self.win.geometry('1180x800');self.win.minsize(980,650)
        self._pool=ThreadPoolExecutor(max_workers=1);self._sync_future=None
        self._closed=False;self._render_after=None;self._poll_after=None;self.page=0
        from .home_appearance import APPEARANCES
        palette=APPEARANCES.get(getattr(app,'_appearance','ocean'),APPEARANCES['ocean'])
        self.win.configure(bg=palette.background)
        style=ttk.Style(self.win)
        style.configure('Factors.Treeview',background=palette.panel,fieldbackground=palette.panel,foreground=palette.text,rowheight=27)
        style.map('Factors.Treeview',background=[('selected',palette.accent)],foreground=[('selected','white')])
        ttk.Label(self.win,text='因子池与因子组合',font=('Microsoft YaHei',17,'bold')).pack(anchor='w',padx=16,pady=10)
        self.summary=ttk.Label(self.win,wraplength=1100);self.summary.pack(anchor='w',padx=16)
        bar=ttk.Frame(self.win);bar.pack(fill='x',padx=12,pady=8)
        self.mode=tk.StringVar(value='packs');self.query=tk.StringVar();self.show_archived=tk.BooleanVar()
        self.status_filter=tk.StringVar(value=ALL);self.family_filter=tk.StringVar(value=ALL);self.page_size=tk.StringVar(value='100')
        for label,mode in [('因子组合','packs'),('全部因子','factors')]:
            ttk.Radiobutton(bar,text=label,variable=self.mode,value=mode,command=self.change_mode).pack(side='left')
        ttk.Label(bar,text='搜索ID/名称/分类/说明').pack(side='left',padx=(12,4))
        ttk.Entry(bar,textvariable=self.query).pack(side='left',fill='x',expand=True)
        ttk.Checkbutton(bar,text='含归档/榜外',variable=self.show_archived,command=self.reset_page).pack(side='left',padx=8)
        filters=ttk.Frame(self.win);filters.pack(fill='x',padx=12,pady=(0,7))
        ttk.Label(filters,text='状态').pack(side='left')
        self.status_box=ttk.Combobox(filters,textvariable=self.status_filter,state='readonly',width=18)
        self.status_box.pack(side='left',padx=5);self.status_box.bind('<<ComboboxSelected>>',lambda _:self.reset_page())
        ttk.Label(filters,text='分类/处理').pack(side='left',padx=(10,0))
        self.family_box=ttk.Combobox(filters,textvariable=self.family_filter,state='readonly',width=24)
        self.family_box.pack(side='left',padx=5);self.family_box.bind('<<ComboboxSelected>>',lambda _:self.reset_page())
        ttk.Label(filters,text='每页').pack(side='left',padx=(12,0))
        size=ttk.Combobox(filters,textvariable=self.page_size,values=(50,100,200),state='readonly',width=5)
        size.pack(side='left',padx=5);size.bind('<<ComboboxSelected>>',lambda _:self.reset_page())
        self.prev_button=ttk.Button(filters,text='上一页',command=lambda:self.turn(-1));self.prev_button.pack(side='right')
        self.next_button=ttk.Button(filters,text='下一页',command=lambda:self.turn(1));self.next_button.pack(side='right',padx=5)
        self.page_label=ttk.Label(filters);self.page_label.pack(side='right',padx=10)
        table=ttk.Frame(self.win);table.pack(fill='both',expand=True,padx=12)
        self.tree=ttk.Treeview(table,columns=('status','family','count','rank','detail'),show='tree headings',selectmode='browse',style='Factors.Treeview')
        self.tree.heading('#0',text='名称 / ID');self.tree.column('#0',width=290)
        for key,title,width in [('status','状态',110),('family','分类/处理',130),('count','成员数',60),('rank','测验排名',65),('detail','说明',300)]:
            self.tree.heading(key,text=title);self.tree.column(key,width=width)
        scroll=ttk.Scrollbar(table,command=self.tree.yview);self.tree.configure(yscrollcommand=scroll.set)
        scroll.pack(side='right',fill='y');self.tree.pack(fill='both',expand=True)
        detail=ttk.Frame(self.win);detail.pack(fill='x',padx=12,pady=8)
        self.info=tk.Text(detail,height=7,wrap='word',state='disabled')
        scroll=ttk.Scrollbar(detail,command=self.info.yview);self.info.configure(yscrollcommand=scroll.set)
        scroll.pack(side='right',fill='y');self.info.pack(fill='x',expand=True)
        self.tree.bind('<<TreeviewSelect>>',self.detail)
        buttons=ttk.Frame(self.win);buttons.pack(fill='x',padx=12,pady=(0,8))
        for label,cmd in [('新建组合',lambda:self.edit()),('复制组合',lambda:self.edit(copy=True)),('编辑组合',lambda:self.edit(copy=False)),('登记新因子',self.add),('归档/恢复',self.archive),('重载目录',lambda:self.reload(sync=False))]:
            ttk.Button(buttons,text=label,command=cmd).pack(side='left',padx=3)
        self.sync_button=ttk.Button(buttons,text='同步名单CSV',command=lambda:self.sync_top100(silent=False));self.sync_button.pack(side='right',padx=3)
        self.trial_sync_button=ttk.Button(buttons,text='同步实测前100',command=self.sync_trials);self.trial_sync_button.pack(side='right',padx=3)
        self.sync_note=tk.StringVar(value='登记不等于已验证；只计算实际选择的组合，不会一次运行全部因子。')
        ttk.Label(self.win,textvariable=self.sync_note,wraplength=1100).pack(fill='x',padx=16,pady=(0,8))
        self.query.trace_add('write',self.schedule_render);self.win.protocol('WM_DELETE_WINDOW',self.close)
        self.win.bind('<Destroy>',self._destroyed);self.reload()

    def close(self):
        if self._closed:return
        self._cancel_callbacks()
        self._closed=True;self._pool.shutdown(wait=False,cancel_futures=True);self.win.destroy()

    def _cancel_callbacks(self):
        for attr in ('_render_after','_poll_after'):
            ident=getattr(self,attr,None)
            if ident:
                try:self.win.after_cancel(ident)
                except tk.TclError:pass
                setattr(self,attr,None)

    def _destroyed(self,event):
        if event.widget is self.win and not self._closed:
            self._cancel_callbacks()
            self._closed=True;self._pool.shutdown(wait=False,cancel_futures=True)

    def reload(self,*,sync=True):
        if self._closed:return
        try:
            self.cfg=load_config();self.previous=deepcopy(fp.state(self.cfg))
            self.workbench_id=str(getattr(self.app,'workbench_id','wb1') or 'wb1')
            self.silent=factor_silence.paused_ids(self.workbench_id)
            self.catalogs={'factors':fp.factors(self.cfg),'packs':fp.packs(self.cfg)}
            self.indices={kind:{key:search_text(key,row) for key,row in rows.items()} for kind,rows in self.catalogs.items()}
            self.archives={kind:fp.archived(self.cfg,kind) for kind in self.catalogs}
            self.summary.config(text=f"已登记 {len(self.catalogs['factors'])} 个因子、{len(self.catalogs['packs'])} 个组合。登记、历史入榜和实际可运行是不同状态，请查看说明；当前工作台静默 {len(self.silent)} 项不参与选择。")
            self.change_mode()
            if sync:self.sync_top100(silent=True)
        except (ValueError,OSError) as exc:messagebox.showwarning('因子目录未载入',str(exc),parent=self.win)

    def change_mode(self):
        rows=self.catalogs[self.mode.get()];self.status_filter.set(ALL);self.family_filter.set(ALL)
        self.status_box.configure(values=[ALL]+sorted({str(r.get('status','')) for r in rows.values()}-{''}))
        self.family_box.configure(values=[ALL]+sorted({str(r.get('family',r.get('transform',''))) for r in rows.values()}-{''}))
        self.reset_page()

    def schedule_render(self,*_):
        if self._render_after:self.win.after_cancel(self._render_after)
        self._render_after=self.win.after(120,self.reset_page)

    def reset_page(self):self._render_after=None;self.page=0;self.render()
    def turn(self,delta):self.page+=delta;self.render()

    def render(self):
        if not hasattr(self,'catalogs') or self._closed:return
        self.tree.delete(*self.tree.get_children());mode=self.mode.get();self.rows=self.catalogs[mode]
        retained=set(((getattr(self,'cfg',{}) or {}).get('launch_sets') or {}).get(fp.KEY,{}).values()) if mode=='packs' else set()
        ids=filtered_ids(self.rows,self.indices[mode],self.query.get(),status=self.status_filter.get(),family=self.family_filter.get(),archived=self.archives[mode],include_archived=self.show_archived.get(),retained=retained)
        shown,self.page,pages=page_slice(ids,self.page,self.page_size.get())
        for key in shown:
            r=self.rows[key];archived=key in self.archives[mode]
            state='已归档' if archived else ('榜外保留' if r.get('retired') else r.get('status','未知'))
            self.tree.insert('', 'end',iid=key,text=f"{r.get('name',key)} ({key})",values=(state,r.get('family',r.get('transform','')),len(r['factors']) if mode=='packs' else '—',r.get('rank') or '—',r.get('desc','')[:220]))
        self.page_label.config(text=f'匹配 {len(ids)} / {len(self.rows)} 条 · {self.page+1}/{pages}页')
        self.prev_button.config(state='normal' if self.page else 'disabled');self.next_button.config(state='normal' if self.page+1<pages else 'disabled')
        self._set_detail('选择一项查看完整定义、研究来源和组合成员。')

    def selected(self):return next(iter(self.tree.selection()),None)
    def _set_detail(self,text):
        self.info.config(state='normal');self.info.delete('1.0','end');self.info.insert('1.0',text);self.info.config(state='disabled')
    def detail(self,_=None):
        key=self.selected()
        if key:self._set_detail(detail_text(self.mode.get(),key,self.rows[key],self.catalogs['factors']))
    def result(self,result):
        ok,msg=result
        if ok:self.reload(sync=False);self.app._echo(msg)
        else:messagebox.showwarning('未保存',msg,parent=self.win)

    def sync_top100(self,*,silent=False):
        if self._closed:return
        if self._sync_future is not None:
            if not silent:self.sync_note.set('榜单同步正在进行，请等待当前操作完成。')
            return
        try:from .factor_catalog import sync_top100
        except ImportError:self.sync_note.set('榜单同步适配器尚未安装，保留当前组合。');return
        self.sync_note.set('正在检查本地可更新榜单；历史指标不会替代当前收益。')
        self._set_sync_busy(True);self._sync_future=self._pool.submit(sync_top100)
        def poll():
            self._poll_after=None
            if self._closed:return
            if not self._sync_future.done():self._poll_after=self.win.after(100,poll);return
            future=self._sync_future;self._sync_future=None;self._set_sync_busy(False)
            try:
                result=future.result();self.reload(sync=False)
                self.sync_note.set(f"本地榜单：前100有 {result.get('top_count',0)} 组，累计保留 {result.get('total_managed',0)} 组；版本 {result.get('revision','未知')}。落榜保留，当前绑定不自动切换。")
            except Exception as exc:
                self.sync_note.set('榜单更新未完成，保留旧组合：'+str(exc))
                if not silent:messagebox.showwarning('榜单未更新',str(exc),parent=self.win)
        self._poll_after=self.win.after(100,poll)

    def _set_sync_busy(self,busy):
        for name in ('sync_button','trial_sync_button'):
            button=getattr(self,name,None)
            if button is not None:button.config(state='disabled' if busy else 'normal')

    def sync_trials(self):
        """Publish the selected model5 cohort without touching any strategy form."""
        if self._closed:return
        if self._sync_future is not None:
            self.sync_note.set('榜单同步正在进行，请等待当前操作完成。');return
        try:from .factor_leaderboard import sync_top100
        except ImportError as exc:
            self.sync_note.set('实测总榜尚未安装：'+str(exc));return
        self.sync_note.set('正在核对同口径实测总榜并同步前100；现有策略选择保持不变。')
        self._set_sync_busy(True);self._sync_future=self._pool.submit(sync_top100)
        def poll():
            self._poll_after=None
            if self._closed:return
            if not self._sync_future.done():self._poll_after=self.win.after(100,poll);return
            future=self._sync_future;self._sync_future=None;self._set_sync_busy(False)
            try:
                result=future.result();self.reload(sync=False)
                catalog=result.get('catalog',result)
                added=f"新增 {catalog['added_count']} 组，" if 'added_count' in catalog else ''
                retired=f"本次退出前100 {catalog['retired_count']} 组；" if 'retired_count' in catalog else ''
                self.sync_note.set(f"实测前100已同步：当前 {catalog.get('top_count',result.get('top100_count',0))} 组，{added}{retired}累计保留 {catalog.get('total_managed','—')} 组。退榜记录保留，当前绑定不自动切换；策略组合管理可选择新组合。")
            except Exception as exc:
                self.sync_note.set('实测前100未同步，保留原名单：'+str(exc))
                messagebox.showwarning('实测榜单未同步',str(exc),parent=self.win)
        self._poll_after=self.win.after(100,poll)

    def add(self):
        name=simpledialog.askstring('登记新因子','名称（仅登记，不执行公式）',parent=self.win)
        if not name:return
        formula=simpledialog.askstring('说明/公式','填写定义、数据要求和来源',parent=self.win)
        if formula:self.result(fp.add_factor(name,formula,previous=self.previous))
    def archive(self):
        key=self.selected()
        if key:self.result(fp.set_archived(self.mode.get(),key,key not in self.archives[self.mode.get()],previous=self.previous))

    def edit(self,copy=None):
        key=self.selected() if copy is not None else None
        if copy is not None and (not key or self.mode.get()!='packs'):
            messagebox.showinfo('选择组合','请在因子组合页选一项',parent=self.win);return
        spec=self.catalogs['packs'].get(key,{})
        if copy is False and (spec.get('managed_pack') or key not in fp.state(self.cfg).get('packs',{})):
            messagebox.showinfo('此组合只读','内置或榜单管理组合请先复制；榜单组合由独立名单更新。',parent=self.win);return
        win=tk.Toplevel(self.win);win.title('编辑研究因子组合');win.geometry('1050x720');win.minsize(900,600)
        name=tk.StringVar(value=spec.get('name','')+(' 副本' if copy else ''));method=tk.StringVar(value=spec.get('transform','原样'))
        ttk.Label(win,text='名称').pack(anchor='w',padx=12,pady=(8,0));ttk.Entry(win,textvariable=name).pack(fill='x',padx=12)
        ttk.Label(win,text='处理方式：PCA/代表去重仅保存研究预设，不代表已有执行器。').pack(anchor='w',padx=12)
        ttk.Combobox(win,textvariable=method,values=('原样','代表去重','PCA'),state='readonly').pack(fill='x',padx=12)
        query=tk.StringVar();ttk.Label(win,text='搜索可选因子；添加、移除用下方按钮；换页和清除搜索不丢已选成员。').pack(anchor='w',padx=12,pady=(8,0))
        ttk.Entry(win,textvariable=query).pack(fill='x',padx=12)
        silent=set(factor_silence.paused_ids(self.workbench_id))
        ttk.Label(win,text=f'当前工作台静默 {len(silent)} 项已从可选列表排除；恢复使用后才会重新出现。',
                  foreground='#8a4a3a').pack(anchor='w',padx=12,pady=(4,0))
        panes=ttk.Panedwindow(win,orient='horizontal');panes.pack(fill='both',expand=True,padx=12,pady=8)
        left=ttk.Frame(panes);right=ttk.Frame(panes);panes.add(left,weight=3);panes.add(right,weight=2)
        from . import factor_tags
        available=ttk.Treeview(left,columns=('name','tags','status'),show='tree headings',selectmode='extended')
        available.heading('#0',text='因子ID');available.column('#0',width=120)
        available.heading('name',text='名称');available.column('name',width=170)
        available.heading('tags',text='标签 风格·等级·窗口·类型·方向');available.column('tags',width=230)
        available.heading('status',text='状态');available.column('status',width=70)
        selected=ttk.Treeview(right,columns=('name','tags'),show='tree headings',selectmode='extended')
        selected.heading('#0',text='已选ID（保持顺序）');selected.column('#0',width=120)
        selected.heading('name',text='名称');selected.column('name',width=150)
        selected.heading('tags',text='标签');selected.column('tags',width=210)
        for parent,tree in ((left,available),(right,selected)):
            scroll=ttk.Scrollbar(parent,command=tree.yview);tree.configure(yscrollcommand=scroll.set)
            scroll.pack(side='right',fill='y');tree.pack(fill='both',expand=True)
        members=MemberSelection(spec.get('factors',[]));rows=self.catalogs['factors'];index=self.indices['factors'];page=[0]
        from .backtest import MAX_FACTORS
        controls=ttk.Frame(win);controls.pack(fill='x',padx=12)
        count=ttk.Label(controls);count.pack(side='left')
        prev=ttk.Button(controls,text='候选上一页');prev.pack(side='right')
        nxt=ttk.Button(controls,text='候选下一页');nxt.pack(side='right',padx=5)
        def draw():
            available.delete(*available.get_children());selected.delete(*selected.get_children())
            ids=[fid for fid in filtered_ids(rows,index,query.get(),archived=self.archives['factors'],exclude=members.ids) if fid not in silent]
            shown,page[0],pages=page_slice(ids,page[0],100)
            for fid in shown:available.insert('','end',iid=fid,text=fid,
                values=(rows[fid].get('name',fid),factor_tags.compact(fid),rows[fid].get('status','')))
            for fid in members.ids:selected.insert('','end',iid=fid,text=fid,
                values=(f"{rows.get(fid,{}).get('name',fid)}（{fid}）",factor_tags.compact(fid)))
            count.config(text=f'已选 {len(members.ids)}/{MAX_FACTORS} 项 · 可选匹配 {len(ids)} 条 · 静默 {len(silent)} 项不可选 · {page[0]+1}/{pages}页')
            prev.config(state='normal' if page[0] else 'disabled');nxt.config(state='normal' if page[0]+1<pages else 'disabled')
        def turn(delta):page[0]+=delta;draw()
        prev.config(command=lambda:turn(-1));nxt.config(command=lambda:turn(1))
        def search(*_):page[0]=0;draw()
        query.trace_add('write',search)
        def add():
            chosen=list(available.selection())
            blocked=[fid for fid in chosen if fid in silent]
            if blocked:
                messagebox.showwarning('因子已暂停',f'{len(blocked)} 项因子已转入当前工作台静默库，不能加入组合：\n'+'、'.join(blocked[:8])+'\n先到候选库点「恢复使用」，再重新加入。',parent=win);return
            if not members.add(chosen,MAX_FACTORS):
                messagebox.showwarning('成员数量超限',f'每组最多{MAX_FACTORS}项，请先移除成员。',parent=win);return
            draw()
        def remove():members.remove(selected.selection());draw()
        available.bind('<Double-1>',lambda _:add());selected.bind('<Double-1>',lambda _:remove())
        available.bind('<Control-a>',lambda _:(available.selection_set(available.get_children()),'break')[1])
        selected.bind('<Control-a>',lambda _:(selected.selection_set(selected.get_children()),'break')[1])
        ttk.Button(controls,text='添加选中 →',command=add).pack(side='left',padx=8)
        ttk.Button(controls,text='← 移除选中',command=remove).pack(side='left')
        ttk.Label(win,text='Ctrl/Shift可多选，Ctrl+A只选当前页。已选成员独立保存；保存仍检查公式、作用域和数量。',wraplength=1000).pack(fill='x',padx=12,pady=8)
        previous=deepcopy(self.previous)
        def save():
            result=fp.save_pack(name.get(),members.ids,method.get(),key if copy is False else None,previous=previous,workbench_id=self.workbench_id)
            self.result(result)
            if result[0]:win.destroy()
        ttk.Button(win,text='保存研究组合',command=save).pack(pady=(0,10));draw()
