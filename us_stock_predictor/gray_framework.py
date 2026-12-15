"""Existing gray manager adapter: actual selector, consensus and sizing replay."""
from html import escape
import numpy as np
import pandas as pd
from .selection_framework import POLICY,qualified_frame


def clean(x):
    if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
    if isinstance(x,list):return [clean(v) for v in x]
    if isinstance(x,(np.floating,float)):return float(x) if np.isfinite(x) else None
    if isinstance(x,np.integer):return int(x)
    return x


def evaluate(root,cfg,frames):
    from . import gray_center as gray,sizing_daily,sizing_ledger as ledger
    from .trading_cost import one_way_bps
    changed={};audits=[]
    for symbol,source in frames.items():
        changed[symbol],a=qualified_frame(source,cfg['enabled_models'],cfg,symbol);audits.append(a)
        target=gray.fence(root,f'data/framework_frames/{symbol}.csv');target.parent.mkdir(parents=True,exist_ok=True);changed[symbol].to_csv(target,index=False)
    pd.concat(audits,ignore_index=True).to_csv(gray.fence(root,'data/selection_audit.csv'),index=False)
    methods={};walks={}
    for name,f in [('legacy',frames),('framework_v2',changed)]:
        wf=sizing_daily.run_daily_walkforward(cfg,f,1,methods=['kelly_conf5'],market=False)
        book=wf['ledgers']['kelly_conf5'];book.to_csv(gray.fence(root,f'data/{name}_ledger.csv'),index=False)
        methods[name]=wf['metrics']['kelly_conf5'];walks[name]=wf
    watch=walks['legacy']['watch']
    dates,rows,returns=ledger.align_frames(frames,watch);window_rows=[]
    available=(rows>=0).astype(float)
    equal=.7*available/np.maximum(available.sum(axis=1,keepdims=True),1)
    plans={name:wf['targets']['kelly_conf5'] for name,wf in walks.items()}
    plans['fixed_equal_long70']=equal
    # Same cash reset/date/fees for each branch; no per-branch first-trade cropping.
    for name,targets in plans.items():
        rates=np.array([one_way_bps(cfg,s)*1e-4 for s in watch])
        for label,start in [('since2025',int(dates.searchsorted(pd.Timestamp('2025-01-02')))),('latest80',max(0,len(dates)-81))]:
            for cost,delay in [(1,1),(2,1),(1,2)]:
                nav,book,_,_=ledger.settle(dates[start:],rows[start:],returns[start:],targets[start:],rates*cost,delay=delay)
                m=ledger.metrics(dates[start:],nav,book,cfg.get('risk_free_rate_annual',0));m.update(branch=name,window=label,cost=cost,delay=delay)
                window_rows.append(m)
    pd.DataFrame(window_rows).to_csv(gray.fence(root,'data/common_window_metrics.csv'),index=False)
    latest={s:{'chosen':str(f.best.iloc[-1]),'eligible_count':int(f.eligible_count.iloc[-1]),'direction':int(f.best_dir.iloc[-1])} for s,f in changed.items()}
    return clean({'kind':'framework_v2','signals':0,'policy':POLICY,'methods':methods,'windows':window_rows,
                  'latest':latest,'stocks':len(frames),'qualified_latest':sum(v['eligible_count']>0 for v in latest.values()),
                  'history_kind':'frozen reconstructed model probabilities, not actual issued predictions',
                  'no_predictor_retraining':True,'no_D1_calibration':True})


def render(root,m,d):
    from . import gray_center as gray
    r=m.get('results',{});rows=[]
    for name,mm in r.get('methods',{}).items():
        def fmt(key,percentage=False):
            x=mm.get(key);return '—' if x is None else (f'{x:.2%}' if percentage else f'{x:.3f}')
        rows.append('<tr><td>'+escape(name)+'</td><td>'+fmt('ann',True)+'</td><td>'+fmt('sharpe')+'</td><td>'+fmt('dd',True)+'</td></tr>')
    body='<p>尚未运行，没有绩效。</p>' if not rows else '<table><tr><th>分支</th><th>年化</th><th>超额夏普</th><th>最大回撤</th></tr>'+''.join(rows)+'</table><p>说明：同一冻结输入、日历及成本；以上为完整重建历史，含共同准备期。共同2025起点、最近80日、双费用和额外延迟另见下方CSV。不是独立前瞻验证。</p>'
    text='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>现有框架粗改V2</title><style>body{font:16px/1.8 system-ui;background:#edf2f7;color:#203c55;max-width:1150px;margin:30px auto}section{background:white;padding:25px;border-radius:12px}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccd8e5;padding:10px}a{color:#146ca0}</style><section>'''
    text+='<h1>'+escape(m['name'])+'</h1><p>'+escape(m['version_id'])+' · 历史框架对照，真实前瞻信号0条</p>'
    text+='<p>已实现：历史基准资格筛选→无合格则观望→合格基础模型单次共识→次日成交20日收益与实际往返费→原仓控5结算。未拟合D1校准、未重训21模型。</p>'+body
    window_rows=[]
    names={'legacy':'旧选模＋模型5','framework_v2':'新资格选模＋模型5','fixed_equal_long70':'固定70%等权做多'}
    for mm in r.get('windows',[]):
        def val(key,pct=False):
            v=mm.get(key);return '—' if v is None else (f'{v:.2%}' if pct else f'{v:.3f}')
        window_rows.append('<tr><td>'+escape(names[mm['branch']])+'</td><td>'+escape(mm['window'])+'</td><td>'+str(mm['cost'])+'倍 / '+str(mm['delay'])+'日</td><td>'+val('ann',True)+'</td><td>'+val('sharpe')+'</td><td>'+val('calmar')+'</td><td>'+val('dd',True)+'</td></tr>')
    if window_rows:
        text+='<h2>共同起点与压力对照</h2><table><tr><th>方法</th><th>窗口</th><th>费用/成交延迟</th><th>年化</th><th>超额夏普</th><th>卡玛</th><th>最大回撤</th></tr>'+''.join(window_rows)+'</table><p>表下说明：since2025为2025-01-02起，latest80为最近80个已结算交易区间；每一格从相同现金净值重新结算，不删除观望日。费用倍数作用于实际换仓账本；延迟1日为次日收盘成交，2日为再延迟一天。固定70%做多为简单基准，未匹配动态风险，也不假设选股能力。短仓历史费用保留原0.5%往返下限；借券可得性和真实借费未验证。年化使用实际日历天数，夏普扣配置现金基准；无波动时夏普留空。20日标签重叠，资格门槛不是独立显著性证明。</p>'
    text+='<p><a href="data/common_window_metrics.csv">共同起点与压力表</a> · <a href="data/selection_audit.csv">逐日选模/观望原因</a> · <a href="data/results.json">完整结果</a> · <a href="../gray_index.html">灰度中心</a></p></section></html>'
    gray.write(root,'index.html',text)
