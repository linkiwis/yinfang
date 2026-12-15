"""Tk controls for the file-based gray registry; no browser write API."""
def open_window(parent):
    import tkinter as tk
    from tkinter import ttk,messagebox,simpledialog
    from concurrent.futures import ThreadPoolExecutor
    import webbrowser
    from . import gray_center as gray
    win=tk.Toplevel(parent);win.title('研究版本管理 · 灰度隔离');win.geometry('930x540')
    ttk.Label(win,text='各版本冻结输入与结果。归档仅隐藏，文件保留；运行只做已审核的本地重算。',wraplength=900).pack(padx=15,pady=10)
    tree=ttk.Treeview(win,columns=('name','status','reason'),show='tree headings');tree.heading('#0',text='版本ID')
    for key,label in [('name','名称'),('status','状态'),('reason','验证原因')]:tree.heading(key,text=label)
    tree.pack(fill='both',expand=True,padx=15)
    note=tk.StringVar(value='请选择版本；未运行版本没有绩效。');ttk.Label(win,textvariable=note,wraplength=900).pack(padx=15,pady=10)
    pool=ThreadPoolExecutor(max_workers=1);buttons=[]
    def refresh():
        gray.refresh();tree.delete(*tree.get_children())
        for m in gray.manifests():tree.insert('', 'end',iid=m['version_id'],text=m['version_id'],values=(m['name'],m['status'],m['reason']))
    def selected():
        if not tree.selection():raise ValueError('请先选择一个版本')
        return tree.selection()[0]
    def act(fn):
        try:fn();refresh()
        except Exception as e:messagebox.showerror('灰度操作未完成',str(e),parent=win)
    def add():
        ident=simpledialog.askstring('新增版本','唯一版本ID（字母数字下划线横线）',parent=win)
        if ident is None:return
        name=simpledialog.askstring('名称','版本名称',initialvalue=ident,parent=win)
        if name is None:return
        kind=simpledialog.askstring('试验适配器','snapshot=冻结浏览；rf3=现金基准3%；cost2=双倍成本；d1=概率校准；framework_v2=资格选模与执行框架对照',initialvalue='snapshot',parent=win)
        if kind is None:return
        reason=simpledialog.askstring('验证原因','要验证什么、为什么测试？',parent=win)
        if not reason:return
        gray.create(ident,name,kind,reason)
    def run():
        ident=selected()
        for b in buttons:b.configure(state='disabled')
        note.set('本地计算中；不会下载数据或改正式组合。')
        future=pool.submit(gray.run,ident)
        def poll():
            if not win.winfo_exists():return
            if not future.done():win.after(250,poll);return
            for b in buttons:b.configure(state='normal')
            try:future.result();note.set('运行完成，可查看版本首页与独立指标。')
            except Exception as e:note.set('运行拒绝或失败：'+str(e))
            refresh()
        win.after(250,poll)
    row=ttk.Frame(win);row.pack(pady=10)
    for text,fn in [('新增版本',add),('查看版本',lambda:webbrowser.open(gray.fence(gray.version(selected()),'index.html').as_uri())),('运行所选',run),('归档（保留数据）',lambda:gray.archive(selected())),('恢复到列表',lambda:gray.archive(selected(),True)),('验证备份',lambda:note.set(f'已暂存还原核对{gray.restore_check(selected())}文件，正式写入0')),('打开灰度中心',lambda:webbrowser.open(gray.refresh().as_uri()))]:
        b=ttk.Button(row,text=text,command=lambda f=fn:act(f));b.pack(side='left',padx=3);buttons.append(b)
    refresh()
    win.protocol('WM_DELETE_WINDOW',lambda:(pool.shutdown(wait=False,cancel_futures=True),win.destroy()))
    return win
