"""Local frozen/fresh factor trials using the production prediction and sizing path.

No network, formal signal writes or registry edits. All prices, corp-action
rules and base forecasts belong to one batch. Reuse only changes the redundant
calculation of unchanged model forecasts, never selection or settlement logic.
"""
from __future__ import annotations

from .env import app_root
from contextlib import contextmanager
from copy import deepcopy
from hashlib import sha256
from html import escape
from pathlib import Path
import json,re,time
from importlib.metadata import version,PackageNotFoundError
import numpy as np
import pandas as pd

from . import backtest,corporate_actions as ca,daily_best,factor_runtime,pipeline
from . import sizing_ledger as ledger
from .trading_cost import one_way_bps
from . import factor_batch_io as batch_io

# 2026-11-17 使用方指定：批测按仓控模型7（kelly_conf7）排名，不再用模型5。
# kelly_conf7 的仓位函数与 kelly_conf5 是同一实现，差异全在 execution 层：
# model7_targets 归零缓冲 1 日、同向微调 <1 个百分点沿用旧目标、新开空单须连续 3 日确认。
# 因此结算必须 hold_missing=True——plans 整行 NaN 表示当日无新调仓单，沿用漂移后的原仓。
# 换口径后与模型5 的历史总榜不可同榜（method 是合同字段）。
METHOD='kelly_conf7'
HISTORY='frozen-fresh-reconstructed-v1'


def _clean(value):
    if isinstance(value,dict):return {k:_clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [_clean(v) for v in value]
    if isinstance(value,(float,np.floating)):return float(value) if np.isfinite(value) else None
    if isinstance(value,np.integer):return int(value)
    if isinstance(value,np.bool_):return bool(value)
    return value


def _write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    text=json.dumps(_clean(value),ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)
    batch_io.atomic_text(path,text)


def _read(path):return json.loads(batch_io.read_text(path))
def _hash(path):return sha256(batch_io.read_bytes(path)).hexdigest()


def _shared_hashes(meta):
    """Read legacy Windows separators without rewriting an immutable ready.json."""
    hashes={}
    for raw,value in meta['hashes'].items():
        if not isinstance(raw,str):raise ValueError('共享文件路径必须为字符串')
        key=raw.replace('\\','/')
        if ':' in key or any(part in ('','.','..') for part in key.split('/')):
            raise ValueError('共享文件路径越界或无效：'+raw)
        if key in hashes:raise ValueError('共享文件清单有重复路径：'+key)
        hashes[key]=value
    return hashes


def code_signature():
    root=app_root()
    files=[root/'VERSION',*sorted((root/'us_stock_predictor').glob('*.py')),
        *sorted((root/'us_stock_predictor').glob('*.json')),*sorted((root/'models_plugins').glob('*.py'))]
    h=sha256()
    for path in files:h.update(str(path.relative_to(root)).encode());h.update(path.read_bytes())
    for name in ('numpy','pandas','scipy','scikit-learn'):
        try:value=version(name)
        except PackageNotFoundError:value='missing'
        h.update((name+'='+value).encode())
    return h.hexdigest()


@contextmanager
def frozen_actions(actions):
    """Process-local rules; restore even when a trial fails."""
    saved=ca.FORWARD_SPLITS
    try:
        ca.FORWARD_SPLITS=deepcopy(actions)
        yield
    finally:ca.FORWARD_SPLITS=saved


def _base_config(cfg):
    result=deepcopy(cfg);result.pop('_factor_runtime',None)
    result.setdefault('_launch_plan',{})['factor_combination']='original8'
    result['_launch_plan'].pop('factor_spec',None)
    return result


def trial_config(cfg,recipe):
    """A per-task recipe snapshot, including generated recipes not in the pool."""
    recipe=deepcopy(recipe);ident=recipe.get('id','')
    if not re.fullmatch('[A-Za-z0-9][A-Za-z0-9_-]{0,95}',ident):raise ValueError('组合ID非法')
    members=recipe.get('factors',[])
    if not isinstance(members,list) or len(set(members))!=len(members):raise ValueError('组合成员必须为无重复列表')
    if not 1<=len(members)<=30:raise ValueError('组合须1～30成员')
    if recipe.get('transform','原样')!='原样':raise ValueError('批测仅支持原样因子组合')
    if set(members)-set(factor_runtime.supported_ids()):raise ValueError('组合含尚未实现的因子')
    if ident=='original8' and members!=[f'OLD{i}' for i in range(1,9)]:raise ValueError('原8 ID不得更换成员')
    result=deepcopy(cfg);result.pop('_factor_runtime',None)
    result.setdefault('_launch_plan',{}).update(factor_combination=ident,
        factor_spec={'id':ident,'factors':members,'transform':'原样'},publish=False,sizing=[METHOD])
    result.setdefault('performance',{})['parallel_workers']=1
    return result


def _base_worker(task):
    symbol,cfg,btcfg,bar_path,dest,actions=task
    local=pd.read_csv(bar_path,float_precision='round_trip');local['date']=pd.to_datetime(local['date'])
    with frozen_actions(actions):frame=daily_best.compute_probabilities(symbol,cfg,btcfg,local=local)
    frame.to_csv(dest,index=False)
    return symbol


def build_shared(cfg,bars,folder,workers=6,*,end=None):
    """Freeze local raw bars and one unchanged-model forecast frame per asset.

    bars must include the 33-reference panel even if the trading subset is smaller.
    No start-date cropping is done; training/warm-up history is retained.
    """
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    ready=folder/'ready.json'
    if ready.exists():
        meta=verify_shared(folder)
        if json.dumps(_clean(cfg),sort_keys=True)!=json.dumps(_read(folder/'config.json'),sort_keys=True):raise ValueError('共享目录已属于另一份冻结配置')
        wanted_end=end or cfg.get('_factor_trial_end')
        if wanted_end is not None and str(pd.Timestamp(wanted_end).normalize().date())!=meta['end']:raise ValueError('共享目录冻结结束日不同')
        frozen_hashes=_shared_hashes(meta)
        for symbol in meta['reference_symbols']:
            if symbol not in bars:raise ValueError('共享目录需要同一参考行情')
            frame=bars[symbol].copy(deep=True);dates=pd.to_datetime(frame.date)
            frame=frame.loc[dates<=pd.Timestamp(meta['end'])].copy().reset_index(drop=True)
            frame['date']=pd.to_datetime(frame.date).dt.strftime('%Y-%m-%d')
            relative=f'bars/{symbol}.csv'
            if relative not in frozen_hashes:raise ValueError('共享行情缺少冻结哈希：'+relative)
            if sha256(frame.to_csv(index=False).encode()).hexdigest()!=frozen_hashes[relative]:
                raise ValueError('共享目录已冻结其他行情：'+symbol)
        return str(folder)
    if int(cfg.get('backtest',{}).get('main_horizon',20))!=20:raise ValueError('本机批测固定20日预测期限')
    watch=list(dict.fromkeys(w['symbol'].upper() for w in cfg['watchlist']))
    references=list(factor_runtime.SPEC['reference_symbols'])
    if set(watch)-set(references):raise ValueError('因子运行暂限原33参考池的标的')
    if set(references)-set(bars):raise ValueError('缺少33参考池冻结行情')
    if not watch:raise ValueError('交易标的不能为空')
    end_day=pd.Timestamp(end or cfg.get('_factor_trial_end') or min(pd.to_datetime(bars[s]['date']).max() for s in watch)).normalize()
    if end_day.tzinfo is not None:raise ValueError('结束日期不得带时区')
    (folder/'bars').mkdir(exist_ok=True);(folder/'base').mkdir(exist_ok=True)
    hashes={};normalized={}
    for symbol in references:
        if not re.fullmatch('[A-Za-z0-9.-]+',symbol):raise ValueError('非法参考池代码')
        frame=bars[symbol].copy(deep=True)
        if not {'date','open','high','low','close','volume'}<=set(frame):raise ValueError(symbol+' 缺行情字段')
        dates=pd.DatetimeIndex(pd.to_datetime(frame['date']))
        if dates.tz is not None or dates.hasnans or not dates.is_unique or not dates.is_monotonic_increasing:raise ValueError(symbol+' 日期需无重复且升序')
        frame=frame.loc[dates<=end_day].copy().reset_index(drop=True)
        if frame.empty:raise ValueError(symbol+' 截至结束日无行情')
        frame['date']=pd.to_datetime(frame['date']).dt.strftime('%Y-%m-%d')
        path=folder/'bars'/f'{symbol}.csv';frame.to_csv(path,index=False);hashes[path.relative_to(folder).as_posix()]=_hash(path)
        normalized[symbol]=frame
    # Preserve the complete source config separately; base forecasts force only
    # original8 so that ML/ensemble may later be replaced by the selected pack.
    _write(folder/'config.json',cfg);hashes['config.json']=_hash(folder/'config.json')
    actions=deepcopy(ca.FORWARD_SPLITS);base_cfg=_base_config(cfg)
    btcfg={**backtest.DEFAULT_BTCFG,**cfg.get('backtest',{})}
    tasks=[(s,base_cfg,btcfg,str(folder/'bars'/f'{s}.csv'),str(folder/'base'/f'{s}.csv'),actions) for s in watch]
    workers=max(1,min(int(workers),6,len(watch)))
    if workers==1:
        for task in tasks:_base_worker(task)
    else:
        from .batch_compute import local_pool
        with local_pool(workers) as executor:list(executor.map(_base_worker,tasks))
    for s in watch:
        relative=f'base/{s}.csv';hashes[relative]=_hash(folder/relative)
    _write(ready,{'schema':1,'code_signature':code_signature(),'history_kind':HISTORY,'watch':watch,'reference_symbols':references,
        'end':str(end_day.date()),'actions':actions,'hashes':hashes,
        'prediction_models':list(cfg['enabled_models']),'frame_window_rows':int(btcfg['years']*252)+80,
        'base_training':'production daily_best.compute_probabilities with original8',
        'warning':'Fresh reconstructed history, not immutable issued predictions or an old incremental report'})
    return str(folder)


def verify_shared(folder):
    folder=Path(folder);meta=_read(folder/'ready.json')
    if meta.get('schema')!=1 or meta.get('history_kind')!=HISTORY:raise ValueError('本批共享底稿格式无效')
    if meta.get('code_signature')!=code_signature():raise ValueError('计算代码已变，请新建批次，不能把旧共享概率用于新算法')
    for rel,h in _shared_hashes(meta).items():
        path=(folder/rel).resolve();path.relative_to(folder.resolve())
        if _hash(path)!=h:raise ValueError('冻结共享输入被改动：'+rel)
    return meta


def _load_bars(folder,meta):
    result={}
    for symbol in meta['reference_symbols']:
        frame=pd.read_csv(Path(folder)/'bars'/f'{symbol}.csv',float_precision='round_trip')
        frame['date']=pd.to_datetime(frame['date']);result[symbol]=frame
    return result


def run_trial(cfg,recipe,shared_path,folder,start,end,*,direct=False):
    """Run one recipe through real forecast/best/sizing execution, then same-cash settlement.

    direct=True independently recomputes all model forecasts from frozen bars.
    It is the fresh single-run comparator, not the historical incremental store.
    """
    began=time.perf_counter();shared_path=Path(shared_path);folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    meta=verify_shared(shared_path);source_cfg=_read(shared_path/'config.json')
    if json.dumps(_clean(cfg),sort_keys=True)!=json.dumps(source_cfg,sort_keys=True):raise ValueError('调用配置与本批冻结配置不同')
    start_day=pd.Timestamp(start).normalize();end_day=pd.Timestamp(end).normalize()
    if start_day.tzinfo is not None or end_day.tzinfo is not None or end_day<start_day:raise ValueError('交易日期区间无效')
    if end_day>pd.Timestamp(meta['end']):raise ValueError('交易结束日超出冻结行情终点')
    local=trial_config(source_cfg,recipe);bars=_load_bars(shared_path,meta)
    if set(w['symbol'].upper() for w in local['watchlist'])!=set(meta['watch']):raise ValueError('交易名单与共享底稿不同')
    btcfg={**backtest.DEFAULT_BTCFG,**local.get('backtest',{})};frames={}
    with frozen_actions(meta['actions']):
        # Always prepare from the frozen inputs; a generated recipe is neither
        # registered globally nor allowed to borrow current live datastore bars.
        local=factor_runtime.prepare(local,raw=bars,cache_root=(folder/'factor_cache' if direct else shared_path/'factor_cache'),recipe=recipe,end=meta['end'])
        for symbol in meta['watch']:
            if direct:frame=daily_best.compute_probabilities(symbol,local,btcfg,local=bars[symbol])
            else:
                frame=pd.read_csv(shared_path/'base'/f'{symbol}.csv',float_precision='round_trip')
                frame=daily_best.apply_factor_probabilities(frame,local,symbol)
            frames[symbol]=daily_best._assign_best(frame,local['enabled_models'],int(btcfg['min_train']))
        wf=pipeline._run_sizing_selection(local,frames,[METHOD],{},market=False)
    # Never crop each branch by its first trade. Historical prep remains available
    # for decisions; only the accounting window resets common starting capital.
    dates,rows,returns=ledger.align_frames(frames,wf['watch'])
    if start_day<dates[0]:raise ValueError('交易起点早于本批可用日历，不能静默缩短共同窗口')
    lo=int(dates.searchsorted(start_day));hi=int(dates.searchsorted(end_day,side='right'))
    if hi-lo<2:raise ValueError('指定日期内不足两个结算日期')
    grid=dates[lo:hi];rates=np.array([one_way_bps(local,s)*1e-4 for s in wf['watch']])
    nav,book,held,parts=ledger.settle(grid,rows[lo:hi],returns[lo:hi-1],wf['targets'][METHOD][lo:hi],rates,delay=1,
        hold_missing=True)
    metrics=ledger.metrics(grid,nav,book,float(local.get('risk_free_rate_annual',0)))
    book.to_csv(folder/'ledger.csv',index=False)
    np.savez_compressed(folder/'targets.npz',targets=wf['targets'][METHOD][lo:hi],
        dates=grid.strftime('%Y-%m-%d').to_numpy(dtype=str),symbols=np.array(wf['watch']),held=held,contributions=parts)
    # Audit the changed LR and actual best path, without duplicating all 21
    # unchanged-model probability frames for every factor combination.
    signals={}
    for j,(symbol,frame) in enumerate(frames.items()):
        signals[f's{j}_dates']=frame.date.to_numpy(dtype=str)
        for column in ('best','best_prob','best_dir','consensus_p','ml_prob','ml_dir','factor_applied'):
            if column in frame:
                signals[f's{j}_{column}']=frame[column].fillna('' if column=='best' else np.nan).to_numpy(dtype=str if column=='best' else None)
    np.savez_compressed(folder/'signals.npz',**signals)
    active=np.abs(held).sum(axis=1)>1e-12
    first=int(np.flatnonzero(active)[0]) if active.any() else None
    coverage_by_symbol={};applied_pairs=0;total_pairs=0
    # Signals formed on the final two dates cannot acquire a return inside this
    # next-close ledger window. Count only formation dates that can be executed.
    eligible_last=grid[-3] if len(grid)>=3 else None
    for symbol,frame in frames.items():
        signal_dates=pd.to_datetime(frame.date)
        in_window=(signal_dates>=grid[0])&(signal_dates<=eligible_last) if eligible_last is not None else np.zeros(len(frame),bool)
        flags=frame['factor_applied'].fillna(False).to_numpy(bool) if 'factor_applied' in frame else np.zeros(len(frame),bool)
        n=int(np.asarray(in_window).sum());a=int((flags&np.asarray(in_window)).sum())
        coverage_by_symbol[symbol]={'applied_pairs':a,'total_pairs':n,'ratio':float(a/n) if n else None}
        applied_pairs+=a;total_pairs+=n
    all_fallback=recipe['id']!='original8' and applied_pairs==0
    result={'id':recipe['id'],'name':recipe.get('name',recipe['id']),'factors':list(recipe['factors']),
        'method':METHOD,'metrics':metrics,'full_metrics':wf['metrics'][METHOD],
        'elapsed_seconds':time.perf_counter()-began,'history_kind':HISTORY,
        'execution_policy':wf.get('sizing_history_policy'),'direct_recompute':bool(direct),
        'coverage':{'stocks':len(frames),'nonempty_prediction_frames':sum(not f.empty for f in frames.values()),
                    'accounting_intervals':len(book),'active_intervals':int(active.sum()),
                    'active_days':int(active.sum()),'cash_only_intervals':int((~active).sum()),
                    'applied_pairs':applied_pairs,'total_pairs':total_pairs,
                    'applied_ratio':float(applied_pairs/total_pairs) if total_pairs else None,
                    'per_symbol':coverage_by_symbol,
                    'pair_definition':'signal formation inside window with next-close entry and at least one return before end'},
        'dates':{'requested_start':str(start_day.date()),'requested_end':str(end_day.date()),
                 'actual_start':str(grid[0].date()),'actual_end':str(grid[-1].date()),
                 'preparation_start':str(dates[0].date()),
                 'first_held_interval':str(grid[first].date()) if first is not None else None},
        'ranking_eligible':bool(not all_fallback and active.any() and np.isfinite(metrics['ann']) and np.isfinite(metrics['sharpe'])),
        'status':'all_fallback' if all_fallback else 'completed' if active.any() else 'no_trades',
        'note':'本机冻结输入fresh重建；不是旧增量报告或真实已发信号。首笔交易前空仓日保留；现金/借券计息沿现有账本为0。'}
    result=_clean(result);_write(folder/'result.json',result)
    _write(folder/'effective_config.json',local)
    _render(folder,result)
    return result


def _render(folder,result):
    m=result['metrics'];date=result['dates']
    def number(key,pct=False):
        v=m.get(key);return '—' if v is None else (f'{v:.2%}' if pct else f'{v:.3f}')
    page='<!doctype html><html lang="zh"><meta charset="utf-8"><title>本机组合实测</title><style>body{font:16px/1.8 system-ui;max-width:1100px;margin:30px auto;color:#20384f}td,th{border:1px solid #ccd5df;padding:10px}table{border-collapse:collapse}</style>'
    page+='<h1>'+escape(result['name'])+' · 模型7本机实测</h1><p>ID：'+escape(result['id'])+'；实际结算 '+escape(date['actual_start'])+'～'+escape(date['actual_end'])+'</p>'
    page+='<table><tr><th>累计净收益</th><th>年化</th><th>超额夏普</th><th>卡玛</th><th>最大回撤</th></tr><tr>'+''.join('<td>'+number(k,p)+'</td>' for k,p in [('total',True),('ann',True),('sharpe',False),('calmar',False),('dd',True)])+'</tr></table>'
    page+='<p>表下说明：复用软件当前预测、best选模、仓控模型7（kelly_conf7 执行层）及次日收盘结算入口；整批共同现金起点，空仓日不删除。年化按实际日历，夏普扣配置利率。无交易或波动不足不得当成正常达标成绩。不是对旧增量帧的复用，也不表示未来收益。</p>'
    page+='<p>准备期起点：'+escape(date['preparation_start'])+'；首次实际持有区间：'+escape(date['first_held_interval'] or '无交易')+'。准备期继续用于训练与仓控历史，不以每组首笔交易分别缩短排名日期。</p>'
    page+='<p>成员：'+escape('、'.join(result['factors']))+'</p><p><a href="ledger.csv">逐日账本</a> · <a href="result.json">完整指标</a> · <a href="effective_config.json">冻结运行配置</a></p></html>'
    batch_io.atomic_text(Path(folder)/'report.html',page)
