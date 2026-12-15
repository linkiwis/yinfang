"""Local batch queue for the configured sizing model (kelly_conf7 since 8.19.1).

Frozen inputs, bounded workers, resumable results. Historical kelly_conf5
batches stay readable and rank inside their own cohort; only the current
method may be resumed.

No global config/profile/registry edits and no network. Production computation
is delegated to factor_trial_engine, not a separate research strategy.
"""
from concurrent.futures import wait,FIRST_COMPLETED
from copy import deepcopy
from datetime import datetime
from hashlib import sha256
from html import escape
from pathlib import Path
from uuid import uuid4
import json,math,os,re,tempfile,traceback,time,logging
import numpy as np
import pandas as pd

from .config import ROOT_DIR
from . import factor_trial_engine as engine
from . import factor_batch_io as batch_io
from .sizing_methods import SIZING_METHODS

DIRECTORY=ROOT_DIR/'data/factor_trials'
RESULT_FILES=('ledger.csv','targets.npz','result.json','signals.npz')
SUCCESS_STATES={'completed','no_trades','all_fallback'}
CONTRACT_FIELDS=('start','end','effective_end','workers','sort_by','method','models','symbols','reference_symbols','total','calculation_signature')


def batch_dir(ident):
    if not isinstance(ident,str) or not re.fullmatch('[A-Za-z0-9][A-Za-z0-9_-]{0,95}',ident):raise ValueError('批次ID非法')
    root=DIRECTORY.resolve();path=(root/ident).resolve();path.relative_to(root)
    return path


def _read(path):return json.loads(batch_io.read_text(path))
def _hash(path):return sha256(batch_io.read_bytes(path)).hexdigest()


def _put(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    raw=json.dumps(engine._clean(value),ensure_ascii=False,indent=2,allow_nan=False).encode()
    fd,temp=tempfile.mkstemp(dir=path.parent,prefix='.batch_',suffix='.tmp')
    try:
        with os.fdopen(fd,'wb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
        batch_io.replace(temp,path)
    finally:
        if os.path.exists(temp):os.unlink(temp)


def _csv(path,frame):
    path=Path(path);temp=path.with_suffix(path.suffix+'.tmp')
    frame.to_csv(temp,index=False);batch_io.replace(temp,path)


def _day(value):
    if not isinstance(value,str) or not re.fullmatch(r'\d{4}-\d{2}-\d{2}',value):raise ValueError('日期格式须YYYY-MM-DD')
    return pd.Timestamp(datetime.strptime(value,'%Y-%m-%d')).normalize()


def create_batch(cfg,pack_specs,start,end,workers=6,sort_by='sharpe'):
    from .run_lock import exclusive
    from . import factor_runtime,datastore,factor_pool,corporate_actions
    if sort_by not in ('sharpe','ann'):raise ValueError('排序只能选择夏普或年化')
    workers=int(workers)
    if not 1<=workers<=12:raise ValueError('本机计算进程须1～12，建议6')
    start_day,end_day=_day(start),_day(end)
    if start_day>=end_day:raise ValueError('开始日期必须早于结束日期')
    recipes=deepcopy(list(pack_specs))
    if not 1<=len(recipes)<=1000:raise ValueError('每批须1～1000组')
    seen=set();sets=set();supported=set(factor_runtime.supported_ids());archived=factor_pool.archived(cfg,'factors')
    for recipe in recipes:
        ident=recipe.get('id','');fids=recipe.get('factors')
        if not re.fullmatch('[A-Za-z0-9][A-Za-z0-9_-]{0,95}',ident) or ident in seen:raise ValueError('组合ID非法或重复：'+str(ident))
        if not isinstance(fids,list) or not 5<=len(fids)<=30 or len(set(fids))!=len(fids):raise ValueError('每组须5～30个不重复成员：'+ident)
        if set(fids)-supported or set(fids)&archived:raise ValueError('组合含未实现或已归档因子：'+ident)
        if recipe.get('transform','原样')!='原样':raise ValueError('批测当前只支持原样组合')
        key=tuple(sorted(fids))
        if key in sets:raise ValueError('队列有相同成员集合，拒绝重复计数组合：'+ident)
        if ident=='original8' and fids!=[f'OLD{i}' for i in range(1,9)]:raise ValueError('原8 ID不得更换成员')
        seen.add(ident);sets.add(key);recipe.setdefault('name',ident);recipe['transform']='原样'
    frozen=deepcopy(cfg);frozen.pop('_factor_runtime',None);frozen.pop('_launch_plan',None)
    watch=list(dict.fromkeys(w['symbol'].upper() for w in frozen['watchlist']))
    reference=list(factor_runtime.SPEC['reference_symbols'])
    if not watch or set(watch)-set(reference):raise ValueError('当前执行器仅支持固定33标的参考池及其子集')
    from .model_registry import enabled_ids
    models=list(frozen.get('enabled_models') or enabled_ids(frozen))
    if not models:raise ValueError('批测至少需要一个预测模型')
    if any(r['id']!='original8' for r in recipes) and 'logreg' not in models:
        raise ValueError('当前因子执行器作用于逻辑回归；预测名单须包含logreg，否则新组合不会参与本次选模')
    frozen['enabled_models']=models
    frozen['_launch_plan']={'name':'本机批测','profile':frozen.get('active_profile','默认'),
        'prediction':models,'sizing':[engine.METHOD],'symbols':watch,'factor_combination':'original8','publish':False}
    frozen['_factor_trial_end']=str(end_day.date())
    with exclusive():
        bars={}
        for sym in reference:
            frame=datastore.load_kline(sym)
            if frame is None or frame.empty:raise ValueError('缺少本地参考行情：'+sym+'；请先手动刷新数据')
            frame=frame.copy(deep=True);frame['date']=pd.to_datetime(frame.date)
            frame=frame.loc[frame.date<=end_day].reset_index(drop=True)
            if frame.empty or not frame.date.is_unique or not frame.date.is_monotonic_increasing:raise ValueError('行情日期为空、重复或倒序：'+sym)
            if set(('open','high','low','close','volume'))-set(frame):raise ValueError('行情字段不完整：'+sym)
            if not np.isfinite(frame.close.to_numpy(float)).all() or (frame.close<=0).any():raise ValueError('行情收盘价无效：'+sym)
            bars[sym]=frame
        effective_end=bars[reference[0]].date.iloc[-1]
        for sym,frame in bars.items():
            if frame.date.iloc[-1]<effective_end:raise ValueError('参考行情未齐到共同结束日：'+sym)
            bars[sym]=frame.loc[frame.date<=effective_end].reset_index(drop=True)
        if start_day>=effective_end:raise ValueError('本地行情不足以覆盖所选交易区间')
        n=int(frozen.get('backtest',{}).get('years',3)*252)+80
        if start_day<bars[reference[0]].date.tail(n).iloc[0]:raise ValueError('交易起点早于当前软件回看日历；请调整日期或回看年数')
        ident=datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid4().hex[:8]
        root=batch_dir(ident);root.mkdir(parents=True)
        _put(root/'inputs/config.json',frozen)
        hashes={'config.json':_hash(root/'inputs/config.json')}
        for sym,frame in bars.items():
            p=root/f'inputs/bars/{sym}.csv';p.parent.mkdir(exist_ok=True);frame.to_csv(p,index=False)
            hashes['bars/'+sym+'.csv']=_hash(p)
        _put(root/'inputs/recipes.json',recipes);hashes['recipes.json']=_hash(root/'inputs/recipes.json')
        _put(root/'inputs/actions.json',corporate_actions.FORWARD_SPLITS);hashes['actions.json']=_hash(root/'inputs/actions.json')
        manifest={'schema':2,'batch_id':ident,'created_at':datetime.now().astimezone().isoformat(),
            'status':'ready','start':start,'end':end,'effective_end':str(effective_end.date()),
            'workers':workers,'sort_by':sort_by,'method':engine.METHOD,'models':models,'symbols':watch,
            'reference_symbols':reference,'total':len(recipes),'completed':0,'failed':0,'current':'','error':'',
            'software_signature':engine.code_signature(),'hashes':hashes,'results':{},
            'contract':'frozen local input/fresh reconstruction/common cash start/next-close execution; not issued signals'}
        from .factor_calculation_identity import signature as calculation_signature
        manifest['calculation_signature']=calculation_signature()
        _put(root/'inputs/settings.json',{key:manifest[key] for key in CONTRACT_FIELDS})
        hashes['settings.json']=_hash(root/'inputs/settings.json')
        _put(root/'manifest.json',manifest);_render(root,manifest)
        return ident


def _validate(root,m,*,allow_historical=False):
    # Read-only ranking may inspect old complete frozen results. Execution and
    # independent recomputation retain the strict current-software requirement.
    if not allow_historical and engine.code_signature()!=m['software_signature']:raise ValueError('软件代码或版本已变化；旧结果可查看，续跑需新建批次')
    for relative,h in m['hashes'].items():
        path=(root/'inputs'/relative).resolve();path.relative_to((root/'inputs').resolve())
        if _hash(path)!=h:raise ValueError('冻结输入变化，拒绝混用：'+relative)
    if 'settings.json' not in m['hashes']:raise ValueError('旧批次缺少冻结运行合同，仅可查看，请新建批次')
    settings=_read(root/'inputs/settings.json')
    if any(m.get(k)!=settings.get(k) for k in CONTRACT_FIELDS):raise ValueError('批次运行合同与冻结设置不一致，拒绝混用')
    recipes={r['id']:r for r in _read(root/'inputs/recipes.json')}
    if len(recipes)!=m['total']:raise ValueError('批次数量与冻结定义不一致')
    batch_method=m.get('method')
    if batch_method not in SIZING_METHODS:raise ValueError('批次仓控模型未注册：'+str(batch_method))
    # 只读并榜按批次自身口径校验；续跑/复核才要求与当前口径一致，
    # 这样模型7 上线后旧模型5 批次仍能进各自 cohort，不会被清空。
    if not allow_historical and batch_method!=engine.METHOD:
        raise ValueError('批次仓控模型与当前口径不一致；旧批次可查看，续跑需新建批次')
    results=m.get('results',{})
    if not isinstance(results,dict) or set(results)-set(recipes):raise ValueError('结果ID与冻结队列不一致')
    for rid,result in results.items():
        if result.get('status')=='failed':continue
        _check_record(recipes[rid],result,batch_method)
        hashes=m.get('result_hashes',{}).get(rid,{})
        if set(hashes)!=set(RESULT_FILES):raise ValueError('完成结果缺少完整文件哈希，不能作为已完成成绩：'+rid)
        for name,h in hashes.items():
            path=(root/'trials'/rid/name).resolve();path.relative_to((root/'trials').resolve())
            if not path.is_file() or _hash(path)!=h:raise ValueError('已完成账本或结果变化，拒绝续跑混用：'+rid+'/'+name)
        if _read(root/'trials'/rid/'result.json')!=engine._clean(result):raise ValueError('批次结果与已校验结果文件不一致：'+rid)
    completed=sum(r.get('status')!='failed' for r in results.values())
    failed=len(results)-completed
    if m.get('completed')!=completed or m.get('failed')!=failed:raise ValueError('完成/失败计数与实际结果不一致')
    snapshot=m.get('shared_snapshot')
    if snapshot is not None:
        shared=root/'shared';ready=shared/'ready.json'
        if _hash(ready)!=snapshot.get('ready_sha256'):raise ValueError('共享底稿上下文变化，拒绝混用')
        meta=_read(ready);_check_shared_context(root,m,meta)
        if allow_historical and meta.get('code_signature')!=m.get('software_signature'):
            raise ValueError('共享底稿与原批次软件版本不一致，不能进入总榜')
        if meta.get('hashes')!=snapshot.get('hashes'):raise ValueError('共享底稿文件清单变化')
        for relative,h in snapshot['hashes'].items():
            path=(shared/relative).resolve();path.relative_to(shared.resolve())
            if _hash(path)!=h:raise ValueError('冻结共享底稿变化：'+relative)
    elif completed:raise ValueError('完成结果缺少共享底稿快照，仅可查看，不能续跑混用')


def _check_shared_context(root,m,meta):
    expected={'end':m['effective_end'],'watch':m['symbols'],'reference_symbols':m['reference_symbols'],
              'prediction_models':m['models'],'actions':_read(root/'inputs/actions.json')}
    if any(meta.get(k)!=v for k,v in expected.items()):raise ValueError('共享底稿的日期、模型、名单或复权规则与冻结输入不一致')
    if not isinstance(meta.get('hashes'),dict):raise ValueError('共享底稿缺少文件哈希清单')


def _check_record(recipe,result,method=None):
    expected=method or engine.METHOD
    if not isinstance(result,dict) or result.get('id')!=recipe['id']:raise ValueError('计算结果ID与冻结组合不一致')
    if result.get('status') not in SUCCESS_STATES or result.get('method')!=expected:
        raise ValueError('计算结果状态或仓控模型错误，必须为'+expected)
    if not isinstance(result.get('metrics'),dict):raise ValueError('批测结果缺少指标字典')


def _failed_result(recipe,error,previous=None):
    row={'id':recipe['id'],'name':recipe['name'],'method':engine.METHOD,'status':'failed',
         'ranking_eligible':False,'error':str(error)}
    if isinstance(previous,dict) and previous.get('traceback'):row['traceback']=previous['traceback']
    return row


def status(ident):
    m=_read(batch_dir(ident)/'manifest.json')
    row={key:m.get(key) for key in ('batch_id','created_at','status','completed','failed','total','current','error','start','end')}
    elapsed=float(m.get('elapsed_seconds',0))
    if m['status']=='running' and m.get('heartbeat_at'):
        elapsed+=max(0,time.time()-pd.Timestamp(m['heartbeat_at']).timestamp())
    processed=m['completed']+m['failed']
    row['elapsed_seconds']=elapsed
    row['estimated_remaining_seconds']=elapsed*(m['total']-processed)/processed if processed else None
    return row


def list_batches():
    if not DIRECTORY.exists():return []
    result=[]
    for p in sorted(DIRECTORY.glob('*/manifest.json'),reverse=True):
        try:result.append(status(p.parent.name))
        except (OSError,ValueError):continue
    return result


def request_stop(ident):
    root=batch_dir(ident)
    if not (root/'manifest.json').is_file():raise ValueError('批次不存在')
    _put(root/'stop.request',{'requested_at':datetime.now().astimezone().isoformat()})


def _worker(cfg,recipe,shared,dest,start,end):
    try:return engine.run_trial(cfg,recipe,shared,dest,start,end)
    except Exception as exc:
        error={'id':recipe['id'],'name':recipe['name'],'status':'failed','ranking_eligible':False,
               'error':str(exc),'traceback':traceback.format_exc()}
        _put(Path(dest)/'failure.json',error);return error


def _refresh_leaderboard(ident,state):
    """Derived ranking failure never turns a completed calculation into failure."""
    if state.get('status')!='completed':return state
    try:
        from .factor_leaderboard import refresh
        return {**state,'overall':refresh(batch_id=ident)}
    except Exception as exc:
        logging.getLogger(__name__).warning('本批计算已保存，总榜刷新暂未完成：%s',exc)
        return {**state,'overall_warning':str(exc)}


def run_batch(ident):
    from .run_lock import exclusive
    from .batch_compute import local_pool
    root=batch_dir(ident)
    with exclusive():
        m=_read(root/'manifest.json');_validate(root,m)
        if m['status']=='completed' and not m['failed']:return _refresh_leaderboard(ident,status(ident))
        if m['status'] in ('paused','interrupted','failed','completed'):(root/'stop.request').unlink(missing_ok=True)
        if (root/'stop.request').exists():
            m.update(status='paused',current='');_put(root/'manifest.json',m);_render(root,m);return status(ident)
        cfg=_read(root/'inputs/config.json');recipes=_read(root/'inputs/recipes.json')
        began=time.monotonic();previous_elapsed=float(m.get('elapsed_seconds',0))
        def save():
            m['elapsed_seconds']=previous_elapsed+time.monotonic()-began
            m['heartbeat_at']=datetime.now().astimezone().isoformat();_put(root/'manifest.json',m)
        attempt={'started_at':datetime.now().astimezone().isoformat(),'phase':'shared','status':'running'}
        m.setdefault('attempts',[]).append(attempt)
        m.update(status='running',current='构建本地共享概率',error='');save();_render(root,m)
        try:
            bars={s:pd.read_csv(root/f'inputs/bars/{s}.csv',float_precision='round_trip') for s in m['reference_symbols']}
            with engine.frozen_actions(_read(root/'inputs/actions.json')):
                shared=engine.build_shared(cfg,bars,root/'shared',workers=m['workers'],end=m['effective_end'])
            shared=Path(shared)
            if shared.resolve()!=(root/'shared').resolve():raise ValueError('计算共享目录越出本批路径')
            meta=_read(shared/'ready.json');_check_shared_context(root,m,meta)
            m['shared_snapshot']={'ready_sha256':_hash(shared/'ready.json'),'hashes':meta['hashes']}
            attempt['phase']='trials'
            save()
            pending=[r for r in recipes if r['id'] not in m['results'] or m['results'][r['id']].get('status')=='failed']
            with local_pool(m['workers']) as pool:
                active={};iterator=iter(pending);exhausted=False
                while active or not exhausted:
                    stopped=(root/'stop.request').exists()
                    if stopped:exhausted=True
                    while not exhausted and len(active)<m['workers']:
                        try:recipe=next(iterator)
                        except StopIteration:exhausted=True;break
                        path=root/'trials'/recipe['id']
                        f=pool.submit(_worker,cfg,recipe,str(shared),str(path),m['start'],m['effective_end'])
                        active[f]=recipe
                    m['current']='、'.join(r['id'] for r in active.values());save()
                    if not active:break
                    done,_=wait(active,timeout=.5,return_when=FIRST_COMPLETED)
                    for future in done:
                        recipe=active.pop(future)
                        dest=root/'trials'/recipe['id']
                        result=None;hashes=None
                        try:
                            result=future.result()
                            if isinstance(result,dict) and result.get('status')=='failed':
                                result=_failed_result(recipe,result.get('error','运行失败'),result)
                            else:
                                _check_record(recipe,result)
                                hashes={name:_hash(dest/name) for name in RESULT_FILES}
                                if _read(dest/'result.json')!=engine._clean(result):raise ValueError('返回结果与磁盘结果文件不一致')
                        except Exception as exc:result=_failed_result(recipe,exc,result)
                        # A success and its complete audit hashes commit together.
                        # File/read failure must never leave an unhashed success.
                        if result['status']=='failed':
                            _put(dest/'failure.json',result);m.setdefault('result_hashes',{}).pop(recipe['id'],None)
                        else:m.setdefault('result_hashes',{})[recipe['id']]=hashes
                        m['results'][recipe['id']]=result
                    m['completed']=sum(r.get('status')!='failed' for r in m['results'].values())
                    m['failed']=sum(r.get('status')=='failed' for r in m['results'].values())
                    save()
                    if done:_render(root,m)
            m.update(status='paused' if len(m['results'])<m['total'] else 'completed',current='')
        except BaseException as exc:
            attempt.update(status='interrupted',finished_at=datetime.now().astimezone().isoformat(),
                           error_type=type(exc).__name__,error=str(exc),traceback=traceback.format_exc())
            m.update(status='interrupted',current='',error=type(exc).__name__+': '+str(exc))
            save();_render(root,m);raise
        attempt.update(status=m['status'],phase='finished',finished_at=datetime.now().astimezone().isoformat())
        save();_render(root,m)
        return _refresh_leaderboard(ident,status(ident))


def _eligible(r,method=None):
    expected=method or engine.METHOD
    metrics=r.get('metrics') or {}
    return bool(r.get('status')=='completed' and r.get('method')==expected and r.get('ranking_eligible') is True
                and isinstance(metrics,dict) and all(isinstance(metrics.get(k),(int,float)) and not isinstance(metrics[k],bool)
                and math.isfinite(metrics[k]) for k in ('ann','sharpe')))


def ranked_results(m,sort_by=None):
    key=sort_by or m['sort_by'];other='ann' if key=='sharpe' else 'sharpe'
    if key not in ('ann','sharpe'):raise ValueError('未知排名方式')
    excluded=m.get('ranking_exclusions',{})
    method=m.get('method')
    return sorted([r for r in m['results'].values() if _eligible(r,method) and r['id'] not in excluded],key=lambda r:(-r['metrics'][key],-r['metrics'][other],r['id']))


def _archive_exports(root):
    files=[root/name for name in ('top100.csv','top100_source.json') if (root/name).is_file()]
    if not files:return
    destination=root/'exports_history'/(datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid4().hex[:8])
    destination.mkdir(parents=True)
    for path in files:path.rename(destination/path.name)
    _put(destination/'reason.json',{'reason':'当前有效完整结果不足100项，撤回旧导出；保留历史文件，不作为当前榜单'})


def _render(root,m):
    recipes={r['id']:r for r in _read(root/'inputs/recipes.json')}
    rows=[];ranking=ranked_results(m)
    for rank,result in enumerate(ranking,1):
        row={'rank':rank,'variant':result['id'],'factor_count':len(recipes[result['id']]['factors']),
             'factors':', '.join(recipes[result['id']]['factors']),'cost_scale':1,**result['metrics']}
        rows.append(row)
    _csv(root/'ranking.csv',pd.DataFrame(rows,columns=list(dict.fromkeys(['rank','variant','factors','factor_count','cost_scale','ann','sharpe','calmar','dd']+[k for r in rows for k in r]))))
    # Only a complete, sufficiently large test can export a real top100.
    export=[dict(r) for r in rows if r['variant'] not in ('original8','research48','research44','pca8')]
    if m['status']=='completed' and len(export)>=100 and len(m['results'])==m['total']:
        for i,r in enumerate(export[:100],1):r['rank']=i
        _csv(root/'top100.csv',pd.DataFrame(export[:100]))
        _put(root/'top100_source.json',{'schema':1,'source':str(root/'top100.csv'),
             'source_sha256':_hash(root/'top100.csv'),'batch_id':m['batch_id'],'method':m['method'],
             'start':m['start'],'end':m['effective_end'],'symbols':m['symbols'],'models':m['models'],
             'sort_by':m['sort_by'],'history_kind':engine.HISTORY,'software_signature':m['software_signature'],
             'note':'本机冻结行情共同现金起点，按'+str(m['method'])+'净年化/超额夏普排序；不是独立盲测或未来保证'})
    else:_archive_exports(root)
    def value(x,pct=False):return '—' if x is None else (f'{x:.2%}' if pct else f'{x:.3f}')
    html_rows=[]
    for rank,r in enumerate(ranking,1):
        metrics=r['metrics'];coverage=r.get('coverage',{})
        html_rows.append('<tr data-ann="'+str(metrics['ann'])+'" data-sharpe="'+str(metrics['sharpe'])+'"><td class="rank">'+str(rank)+'</td><td><a href="trials/'+r['id']+'/report.html">'+escape(r['name'])+'</a></td><td>'+value(metrics['ann'],True)+'</td><td>'+value(metrics['sharpe'])+'</td><td>'+value(metrics.get('calmar'))+'</td><td>'+value(metrics.get('dd'),True)+'</td><td>'+value(coverage.get('applied_ratio'),True)+'</td></tr>')
    ranked_ids={r['id'] for r in ranking}
    excluded=[r for r in m['results'].values() if r['id'] not in ranked_ids]
    errors=''.join('<li>'+escape(r['id']+'：'+r.get('status','未知')+' '+m.get('ranking_exclusions',{}).get(r['id'],r.get('error','无有效交易/无新因子应用/夏普不可计算')))+'</li>' for r in excluded)
    text='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>本机组合实测排名</title><style>body{font:16px/1.8 system-ui;background:#eef3f8;color:#263c53;max-width:1250px;margin:30px auto}section{background:white;padding:24px}table{border-collapse:collapse;width:100%}td,th{padding:9px;border:1px solid #ccd7e2}button{padding:8px}a{color:#146aa5}</style><section>'''
    text+='<h1>本机组合批测 · 置信度综合凯利模型7</h1><p>'+escape(m['batch_id']+' · '+m['status'])+'；完成 '+str(m['completed'])+'，失败 '+str(m['failed'])+' / '+str(m['total'])+'</p>'
    text+='<p>统一请求窗口 '+escape(m['start'])+'～'+escape(m['end'])+'；冻结行情结束 '+escape(m['effective_end'])+'；标的 '+str(len(m['symbols']))+'；预测模型 '+escape('、'.join(m['models']))+'</p>'
    text+='<p>软件当前真实预测→best选模→仓控模型7（kelly_conf7 执行层）→次日收盘结算。使用本机冻结行情fresh重建；不是旧研究排名、旧增量报告或实际已发信号。</p>'
    text+='<button onclick="sortRows(\'sharpe\')">夏普优先</button> <button onclick="sortRows(\'ann\')">年化优先</button><table id="ranking"><thead><tr><th>排名</th><th>组合</th><th>净年化</th><th>超额夏普</th><th>卡玛</th><th>最大回撤</th><th>新因子应用比例</th></tr></thead><tbody>'+''.join(html_rows)+'</tbody></table>'
    text+='<p>表下说明：默认按'+('夏普' if m['sort_by']=='sharpe' else '年化')+'优先、另一指标次序，原始精度排序；页面按钮只改变显示顺序，CSV使用批次设定顺序。年化按实际日历，夏普扣冻结配置利率；共同现金起点，空仓日不删除。全程回退旧分支、无交易、零波动及失败不混入有效排名。应用比例不等于预测正确率；早期回退仍计入该窗口的真实总收益。排名仅代表这一历史窗口。</p>'
    text+='<p><a href="ranking.csv">有效排名CSV</a> · <a href="manifest.json">完整批次与全部结果</a> · <a href="inputs/recipes.json">因子成员快照</a></p><h2>未进入有效排名</h2><ul>'+errors+'</ul>'
    text+='<p>'+escape(m.get('error',''))+'</p></section><script>function sortRows(k){let b=document.querySelector("#ranking tbody"),o=k==="ann"?"sharpe":"ann";[...b.rows].sort((a,c)=>Number(c.dataset[k])-Number(a.dataset[k])||Number(c.dataset[o])-Number(a.dataset[o])).forEach((r,i)=>{r.querySelector(".rank").textContent=i+1;b.appendChild(r)});}</script></html>'
    p=root/'index.html';batch_io.atomic_text(p,text)


def verify_trial(ident,recipe_id):
    from .run_lock import exclusive
    root=batch_dir(ident)
    with exclusive():
        m=_read(root/'manifest.json');_validate(root,m)
        original=m['results'].get(recipe_id)
        if not original or original.get('status')=='failed':raise ValueError('先选择一个已完成的组合')
        recipe=next(r for r in _read(root/'inputs/recipes.json') if r['id']==recipe_id)
        cfg=_read(root/'inputs/config.json');folder=root/'verification'/recipe_id/uuid4().hex[:8]
        old=root/'trials'/recipe_id
        result={'passed':True,'batch_id':ident,'recipe_id':recipe_id,'atol':1e-12,
                'basis':'独立重算软件compute_probabilities和新组合LR，不复用共享预测；同输入fresh历史与共同窗口'}
        try:
            repeated=engine.run_trial(cfg,recipe,root/'shared',folder,m['start'],m['effective_end'],direct=True)
            a=pd.read_csv(old/'ledger.csv',float_precision='round_trip');b=pd.read_csv(folder/'ledger.csv',float_precision='round_trip')
            pd.testing.assert_frame_equal(a,b,rtol=0,atol=1e-12)
            with np.load(old/'targets.npz') as x,np.load(folder/'targets.npz') as y:
                np.testing.assert_allclose(x['targets'],y['targets'],rtol=0,atol=1e-12)
            for key in ('ann','sharpe','dd','calmar','total'):
                av=original['metrics'].get(key);bv=repeated['metrics'].get(key)
                if av is None or bv is None:
                    if av!=bv:raise AssertionError('指标缺值不同：'+key)
                elif not math.isclose(av,bv,rel_tol=0,abs_tol=1e-12):raise AssertionError('指标不同：'+key)
        except Exception as exc:result.update(passed=False,error=str(exc),error_type=type(exc).__name__)
        _put(folder/'comparison.json',result)
        m.setdefault('verifications',{}).setdefault(recipe_id,[]).append({**result,'path':str((folder/'comparison.json').relative_to(root))})
        if result['passed']:m.setdefault('ranking_exclusions',{}).pop(recipe_id,None)
        else:m.setdefault('ranking_exclusions',{})[recipe_id]='独立复核未通过，暂停有效排名：'+result.get('error','未知错误')
        _put(root/'manifest.json',m);_render(root,m)
        _refresh_leaderboard(ident,{'status':'completed'})
        return result
