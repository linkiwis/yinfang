from .env import app_root
"""Local gray control plane. Only audited adapters, never the shared pipeline."""
from copy import deepcopy
from contextlib import contextmanager
from datetime import datetime,timezone
from hashlib import sha256
from html import escape
from pathlib import Path
import json,os,re,threading

ROOT=app_root();GRAY=ROOT/'research/gray'
PRESETS={'snapshot':('冻结基线浏览',{},1.),'rf3':('现金基准3%对照',{'risk_free_rate_annual':.03},1.),'cost2':('双倍交易成本压力',{},2.),
         'd1':('D1分组概率校准与仓控对照',{},1.),
         'framework_v2':('框架V2资格选模与执行对照',{},1.)}
_LOCK=threading.RLock()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def hashfile(p):return sha256(Path(p).read_bytes()).hexdigest()
def fence(root,relative):
    root=Path(root).resolve();p=(root/relative).resolve();p.relative_to(root)
    return p
def version(ident):
    if not isinstance(ident,str) or not re.fullmatch('[A-Za-z0-9][A-Za-z0-9_-]{0,63}',ident):raise ValueError('版本ID仅支持字母数字下划线横线，最长64字符')
    return fence(GRAY,ident)
def write(root,name,text):
    p=fence(root,name);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=fence(root,name+'.tmp');tmp.write_text(text,encoding='utf-8');tmp.replace(p)
def put(root,name,value):write(root,name,json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False))
def signature():
    files=[ROOT/'config.json',ROOT/'VERSION',*sorted((ROOT/'us_stock_predictor').glob('*.py')),*sorted((ROOT/'models_plugins').glob('*.py'))]
    return sha256(''.join(str(p.relative_to(ROOT))+hashfile(p) for p in files).encode()).hexdigest()
def protected(except_version=None):
    from .run_lock import _LOCK_PATH
    paths=[ROOT/'config.json',ROOT/'manifest.csv',ROOT/'launcher.py',*list((ROOT/'us_stock_predictor').glob('*.py')),*list((ROOT/'models_plugins').glob('*.py'))]
    paths += [p for folder in ('data','reports') for p in (ROOT/folder).rglob('*') if p.is_file()]
    if GRAY.exists():
        paths += [p for d in GRAY.iterdir() if d.is_dir() and d!=except_version for p in d.rglob('*') if p.is_file()]
    # The existing process lock is runtime coordination, not a signal/data file;
    # Windows prevents reading its locked byte while this runner holds it.
    result={}
    for p in paths:
        if not p.is_file() or p==_LOCK_PATH:continue
        key=str(p.relative_to(ROOT));stat=p.stat()
        # Historical reports are immutable outputs; inventory the entire tree
        # without re-reading 6GB of unchanged images for every small experiment.
        historical=p.is_relative_to(ROOT/'reports') and p.parent!=ROOT/'reports'
        result[key]=f'inventory:{stat.st_size}:{stat.st_mtime_ns}' if historical else 'sha256:'+hashfile(p)
    return result
def baseline():
    for p in sorted((ROOT/'reports').glob('*/results.json'),reverse=True):
        d=read(p)
        # Executable research profiles have independent data and must not replace the formal baseline.
        if (d.get('run_meta',{}).get('launch_set') or {}).get('publish') is False:continue
        if d.get('results') and all('returns' in r and 'sentiment' in r and 'total_score' in r.get('prediction',{}) for r in d['results']):return p,d
    raise ValueError('没有完整正式分析快照，请先正常生成一次报告')
def manifests():
    result=[]
    if GRAY.exists():
        for d in sorted(GRAY.iterdir()):
            if d.is_dir() and (d/'manifest.json').is_file():
                version(d.name);m=read(d/'manifest.json');assert m['version_id']==d.name;result.append(m)
    return result

def framework_baseline(cfg):
    """Freeze the current profile, including isolated profiles; never relabel it formal."""
    active=cfg.get('active_profile')
    for p in sorted((ROOT/'reports').glob('*/results.json'),key=lambda x:x.stat().st_mtime_ns,reverse=True):
        d=read(p);plan=d.get('run_meta',{}).get('launch_set') or {}
        if plan.get('profile')!=active:continue
        if d.get('results') and all('returns' in r and 'sentiment' in r and 'total_score' in r.get('prediction',{}) for r in d['results']):return p,d
    raise ValueError('当前策略组合没有完整报告，请先运行当前组合')
def result_text(results):
    if results.get('kind')=='framework_v2':
        return f"框架V2历史重算：最新{results['qualified_latest']}/{results['stocks']}标的有合格模型；同窗绩效与压力结果见本版，真实前瞻信号0条"
    if results.get('kind')=='d1':
        p=results['universes']['all']['probability']['metrics']
        selected='guarded' if 'guarded' in p else 'grouped'
        return f"D1概率误差Brier {p[selected]['brier']:.4f}（原始 {p['raw']['brier']:.4f}）；仓控70%/60%门槛及去MUU对照见本版；真实前瞻信号0条"
    def pct(k):return '待运行' if results.get(k) is None else f'{results[k]:.2%}'
    sharpe='待运行' if results.get('sharpe') is None else f"{results['sharpe']:.3f}"
    return f"模型5净年化 {pct('net_annual')} · 超额夏普 {sharpe} · 最大回撤 {pct('max_drawdown')} · 真实前瞻信号 {results.get('signals',0)}条"
def refresh():
    with _LOCK:
        entries=[];cards=[]
        for m in manifests():
            ident=m['version_id'];entries.append({k:m[k] for k in ('version_id','name','status','created_at','baseline','reason')}|{'page':ident+'/index.html'})
            if m['status']=='archived':continue
            status={'ready':'尚未运行','concluded':'历史重算完成','archived':'已归档'}.get(m['status'],m['status'])
            cards.append('<article><h2><a href="'+ident+'/index.html">'+escape(m['name'])+'</a></h2><p>'+escape(ident+' · '+status)+'</p><p>'+escape(m['reason'])+'</p><p>'+escape(result_text(m['results']))+'</p></article>')
        put(GRAY,'registry.json',{'updated_at':datetime.now(timezone.utc).isoformat(),'versions':entries})
        body=''.join(cards) or '<p>尚无启用的灰度版本。请在启动器 → 研究版本管理中新建；归档文件仍保留，可恢复。</p>'
        write(GRAY,'gray_index.html','<!doctype html><html lang="zh"><meta charset="utf-8"><title>灰度测试中心</title><style>body{font:16px system-ui;background:#edf2f7;color:#26384c;max-width:1150px;margin:35px auto;line-height:1.8}article{background:white;padding:18px;margin:14px 0;border-left:5px solid #3684ba}a{color:#176298}</style><h1>灰度测试 · 研究版本中心</h1><p>各版本独立冻结输入和结果；只读浏览，不自动下单。新建、运行、归档、恢复请使用启动器的“研究版本管理”。网页不通过file协议写入JSON。</p><p><a href="../../reports/latest.html">返回正式报告</a></p>'+body+'<p>说明：显示的是研究历史结果，尚未运行时无绩效。归档只从此处隐藏，不删除数据。</p></html>')
    return GRAY/'gray_index.html'
def _create(ident,name,preset='snapshot',reason='验证独立研究流程'):
    with _LOCK:
        root=version(ident)
        if root.exists():raise ValueError('版本ID已存在，禁止覆盖；请使用新ID')
        if preset not in PRESETS:raise ValueError('未审核的研究适配器不可运行')
        from .config import load_config
        from . import launch_sets,daily_best
        cfg=deepcopy(load_config())
        source,d=framework_baseline(cfg) if preset=='framework_v2' else baseline()
        plan=d['run_meta'].get('launch_set')
        if not plan:raise ValueError('基线缺参与名单，不能猜测关联数据')
        active=plan['profile'];scfg=launch_sets.signal_config(launch_sets.resolve({**cfg,'active_profile':active}))
        if scfg['_launch_plan']['symbols']!=plan['symbols'] or scfg['enabled_models']!=plan['prediction']:raise ValueError('正式配置与报告名单不同，请先更新正式报告')
        if scfg['_launch_plan'].get('factor_combination','original8')!=plan.get('factor_combination','original8'):raise ValueError('正式配置与报告因子组合不同，请先更新正式报告')
        frames=daily_best.best_dir(scfg)/'frames'
        if preset=='framework_v2':
            # Replaying an existing report must use its recorded namespace,
            # not a newly calculated key after this very code change.
            from .daily_snapshots import current
            key=plan.get('signal_key','');scope=plan.get('scope_version','')
            if not re.fullmatch('[0-9a-f]{24}',key) or scope!='model-scope-v1':raise ValueError('冻结报告缺少可核对的信号命名空间')
            recorded=fence(ROOT/'data/best/profiles',f'{active}/{scope}/{key}')
            frames=current(recorded)/'frames'
        asof=d['run_meta'].get('best_date') or str(d['results'][0]['snapshot'].get('date','未知'))
        import csv
        for sym in plan['symbols']:
            path=frames/f'{sym}.csv'
            if not path.is_file():raise ValueError('基线输入不完整，请先运行该策略组合生成对应日度帧：'+str(path))
            with path.open(encoding='utf-8-sig',newline='') as stream:dates=[r['date'] for r in csv.DictReader(stream)]
            if not dates or dates[-1]!=asof:raise ValueError('报告和当前日度帧日期不同，请先完整刷新正式报告再冻结版本')
        files={'data/baseline.json':source,'data/base_config.json':ROOT/'config.json'}
        for sym in plan['symbols']:
            if not re.fullmatch('[A-Za-z0-9.-]+',sym):raise ValueError('非法标的代码')
            files[f'data/frames/{sym}.csv']=frames/f'{sym}.csv'
            if preset!='framework_v2':files[f'{sym}_chart.png']=source.parent/f'{sym}_chart.png'
        for p in files.values():
            p.resolve().relative_to(ROOT)
            if not p.is_file():raise ValueError('基线输入不完整：'+str(p))
        root.mkdir(parents=True);inputs={}
        for rel,p in files.items():
            dst=fence(root,rel);dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes(p.read_bytes());inputs[rel]=hashfile(dst)
        asof=d['run_meta'].get('best_date') or str(d['results'][0]['snapshot'].get('date','未知'))
        _,overrides,scale=PRESETS[preset]
        m={'version_id':ident,'name':name,'created_at':datetime.now(timezone.utc).isoformat(),'adapter':preset,
           'baseline':{'version':(ROOT/'VERSION').read_text().strip(),'run_id':d['run_meta']['run_id'],'data_as_of':asof,'code_signature':signature()},
           'reason':reason,'changes':[{'type':'parameter','target':k,'before':cfg.get(k),'after':v,'why':reason} for k,v in overrides.items()]+([{'type':'execution','target':'cost_scale','before':1.,'after':scale,'why':reason}] if scale!=1 else []),
           'status':'ready','results':{'signals':0,'net_annual':None,'sharpe':None,'max_drawdown':None},'notes':'冻结预测只读展示；仅重新计算本版仓控指标，未重训预测，不是新前瞻记录。','input_hashes':inputs}
        if preset=='framework_v2':
            from .selection_framework import POLICY
            m['selection_policy']=deepcopy(POLICY)
            m['changes']=[{'type':'framework','target':'选模/共识/仓控历史接口','before':'历史命中排序与强制候选',
                           'after':'历史Brier基准资格、允许全观望、仅合格基础模型共识、次日成交收益及费用','why':reason}]
            m['notes']='仅重算冻结历史预测；不重训、不做D1校准、不构成独立前瞻验证。未通过门槛必须允许不交易。'
            m['baseline']['source_report']=str(source.relative_to(ROOT))
            m['baseline']['source_frames']=str(frames.relative_to(ROOT))
            m['baseline']['version']='冻结报告历史；执行代码'+(ROOT/'VERSION').read_text().strip()
        if preset=='d1':
            from .gray_d1 import POLICY
            m['changes']=[{'type':'calibration','target':'best输出的概率解释与独立仓控验证','before':'未校准原始输出',
                           'after':'按来源分组、历史基率收缩、60日期间冻结校准','why':reason}]
            m['calibration_policy']=deepcopy(POLICY)
            m['notes']='D1仅在本版拟合校准映射，保留原始分数；校准反向则观望。原70%门槛与固定60%试验门槛分开重算，不反向修改正式best或仓控。'
        put(root,'manifest.json',m);put(root,'backup/manifest.json',inputs)
        import zipfile
        with zipfile.ZipFile(fence(root,'backup/inputs.zip'),'w',zipfile.ZIP_DEFLATED) as z:
            for rel in inputs:z.write(fence(root,rel),rel)
        render(root,m,d);refresh();return m
def render(root,m,d):
    if m.get('adapter')=='framework_v2':
        from .gray_framework import render as render_framework
        return render_framework(root,m,d)
    if m.get('adapter')=='d1':
        from .gray_d1 import render as render_d1
        return render_d1(root,m,d)
    from .report import render_html
    value=deepcopy(d)
    for r in value['results']:
        for a in r['sentiment'].get('articles',[]):a['time']=datetime.fromisoformat(a['time']) if isinstance(a['time'],str) else a['time'];a['url']='#'
    baseline_text=f"{m['baseline']['version']} / 批次{m['baseline']['run_id']} / 行情{m['baseline']['data_as_of']} / 签名前12位{m['baseline']['code_signature'][:12]}"
    changes='；'.join(f"{x['target']}：{x['before']} → {x['after']}（{x['why']}）" for x in m['changes']) or '不改参数，冻结基线对照'
    banner='<section style="background:#fff1cd;border:2px solid #bf8734;padding:18px;margin:12px"><h2>灰度测试版本 · '+escape(m['name']+' / '+m['version_id'])+'</h2><p>基线：'+escape(baseline_text)+'</p><p>原因：'+escape(m['reason'])+'</p><p>改动：'+escape(changes)+'</p><p>结果：'+escape(result_text(m['results']))+'</p><p>'+escape(m['notes'])+'</p><p>仅供研究，不影响正式组合，不自动下单。<a href="../gray_index.html">返回灰度中心</a> · <a href="../../../reports/latest.html">返回正式报告</a></p></section>'
    html=render_html(value['results'],value['market_sentiment'],value['run_meta'],value['quotes'],value['generated_at'],value.get('model_credibility'),page_context={'data_as_of':m['baseline']['data_as_of'],'gray_link':'../gray_index.html'})
    html=re.sub(r'(<body[^>]*>)',lambda match:match[1]+banner,html,count=1)
    write(root,'index.html',html)
    rows=''.join('<tr><td>'+escape(sid)+'</td><td>'+str(metrics.get('ann'))+'</td><td>'+str(metrics.get('sharpe'))+'</td><td>'+str(metrics.get('dd'))+'</td></tr>' for sid,metrics in m['results'].get('methods',{}).items())
    write(root,'performance.html','<!doctype html><meta charset="utf-8"><h1>本版本独立仓控结果</h1><p>'+escape(result_text(m['results']))+'</p><table><tr><th>方法</th><th>净年化</th><th>超额夏普</th><th>最大回撤</th></tr>'+rows+'</table><p>表下说明：kelly_conf5为模型5、kelly_conf7为模型7；比例值0.10表示10%，均为同窗口扣费历史重算，无新前瞻信号。</p><a href="index.html">返回版本</a>')
    write(root,'backtest.html','<!doctype html><meta charset="utf-8"><p>本版本没有重跑预测回测，沿用冻结预测浏览；不展示正式回测冒充灰度成绩。</p><a href="index.html">返回版本</a>')
def _run(ident):
    root=version(ident);lock=fence(root,'run.lock')
    fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    try:
        m=read(fence(root,'manifest.json'))
        if m['status']=='archived':raise ValueError('已归档版本请先恢复')
        if m['baseline']['code_signature']!=signature():raise ValueError('基线代码/配置已变；旧版保留，请另建版本')
        for rel,h in m['input_hashes'].items():
            if hashfile(fence(root,rel))!=h:raise ValueError('冻结输入已变，拒绝混用')
        before=protected(root)
        from .sizing_daily import run_daily_walkforward
        import pandas as pd,numpy as np
        cfg=deepcopy(read(fence(root,'data/base_config.json')));d=read(fence(root,'data/baseline.json'));plan=d['run_meta']['launch_set']
        cfg['watchlist']=[w for w in cfg['watchlist'] if w['symbol'] in plan['symbols']];cfg['enabled_models']=plan['prediction']
        _,overrides,scale=PRESETS[m['adapter']];cfg.update(deepcopy(overrides))
        frames={s:pd.read_csv(fence(root,f'data/frames/{s}.csv')) for s in plan['symbols']}
        if m['adapter']=='d1':
            from .gray_d1 import evaluate
            m['results']=evaluate(root,cfg,frames)
            put(root,'data/results.json',m['results'])
        elif m['adapter']=='framework_v2':
            from .gray_framework import evaluate
            m['results']=evaluate(root,cfg,frames)
            put(root,'data/results.json',m['results'])
        else:
            wf=run_daily_walkforward(cfg,frames,1,methods=['kelly_conf5','kelly_conf7'],market=False,cost_scale=scale)
            metrics={k:{a:float(v) if np.isfinite(v) else None for a,v in wf['metrics'][k].items()} for k in ('kelly_conf5','kelly_conf7')}
            for k in metrics:
                p=fence(root,f'data/{k}_ledger.csv');wf['ledgers'][k].to_csv(p,index=False)
            put(root,'data/results.json',metrics)
            m['results']={'signals':0,'historical_intervals':len(wf['dates'])-1,'net_annual':metrics['kelly_conf5']['ann'],'sharpe':metrics['kelly_conf5']['sharpe'],'max_drawdown':metrics['kelly_conf5']['dd'],'methods':metrics}
        put(root,'data/effective_config.json',cfg)
        m['status']='concluded'
        after=protected(root)
        if before!=after:raise ValueError('隔离检查发现版本外文件变化；保留证据，勿把本次结果当验收通过')
        render(root,m,d)
        import gzip
        inventory=json.dumps(before,ensure_ascii=False,sort_keys=True).encode()
        with gzip.open(fence(root,'backup/outside_inventory.json.gz'),'wb') as f:f.write(inventory)
        put(root,'isolation.json',{'passed':True,'protected_files':len(before),'inventory_sha256':sha256(inventory).hexdigest(),'policy':'content SHA256 for formal data/config/code/entries/other versions; size+mtime_ns inventory for every historical report file','outside_changes':0})
        put(root,'manifest.json',m);return m
    finally:os.close(fd);lock.unlink()
def create(ident,name,preset='snapshot',reason='验证独立研究流程'):
    from .run_lock import exclusive
    with exclusive():return _create(ident,name,preset,reason)
def run(ident):
    from .run_lock import exclusive
    with exclusive():return _run(ident)
def restore_check(ident):
    import zipfile
    root=version(ident);m=read(fence(root,'backup/manifest.json'))
    with zipfile.ZipFile(fence(root,'backup/inputs.zip')) as z:
        if set(z.namelist())!=set(m):raise ValueError('备份清单不符')
        for rel,h in m.items():
            p=fence(root,'backup/verified_restore/'+rel);p.parent.mkdir(parents=True,exist_ok=True)
            data=z.read(rel)
            if sha256(data).hexdigest()!=h:raise ValueError('备份内容不符')
            p.write_bytes(data)
    put(root,'backup/restore_verification.json',{'files':len(m),'formal_writes':0});return len(m)
def archive(ident,enabled=False):
    with _LOCK:
        root=version(ident)
        if (root/'run.lock').exists():raise ValueError('运行中不能归档或恢复')
        m=read(fence(root,'manifest.json'));m['status']=('concluded' if (root/'data/results.json').exists() else 'ready') if enabled else 'archived'
        put(root,'manifest.json',m);render(root,m,read(fence(root,'data/baseline.json')));refresh()
