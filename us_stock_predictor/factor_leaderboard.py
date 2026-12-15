"""Persistent local leaderboards, grouped by comparable frozen inputs.

The sizing method is part of the cohort contract, so kelly_conf5 and
kelly_conf7 batches never share a ranking.

Only committed complete batches are read. Repeated tests never get counted as
new candidates and conflicting scores are not cherry-picked. Automatic refresh
writes derived views only; publishing the selected top100 is a separate manual
operation shared by the factor-pool and strategy-management windows.
"""
from __future__ import annotations
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime,timezone
from hashlib import sha256
from html import escape
from pathlib import Path
from uuid import uuid4
import json,math,os,re,shutil,threading
import pandas as pd

from .config import ROOT_DIR
from . import factor_batch as batch,factor_batch_io as io
from . import factor_calculation_identity as calculation

DIRECTORY=ROOT_DIR/'data/factor_leaderboard'
_LOCK=threading.RLock()
_ID=re.compile('[0-9a-f]{24}')
_CONTROLS={'original8','research48','research44','pca8'}
_PARAMETERS=('model','backtest','trading_cost','risk_free_rate_annual','trading_days_per_year')


def _read(path):return json.loads(io.read_text(path))
def _hash(path):return sha256(io.read_bytes(path)).hexdigest()
def _json(value):return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)
def _put(path,value):io.atomic_text(path,_json(value))


@contextmanager
def _exclusive():
    from .run_lock import _try_lock_fd,_unlock_fd
    if not _LOCK.acquire(blocking=False):raise RuntimeError('总榜正在刷新，请稍后重试')
    stream=None
    try:
        DIRECTORY.mkdir(parents=True,exist_ok=True)
        stream=(DIRECTORY/'refresh.lock').open('a+b');stream.seek(0)
        if not _try_lock_fd(stream.fileno()):raise RuntimeError('另一个窗口正在刷新总榜，请稍后重试')
        try:yield
        finally:stream.seek(0);_unlock_fd(stream.fileno())
    finally:
        if stream is not None:stream.close()
        _LOCK.release()


def _safe(folder,relative):
    path=(folder/relative).resolve();path.relative_to(folder.resolve());return path


def _current():
    pointer=_read(DIRECTORY/'current.json');revision=pointer.get('revision','')
    if not _ID.fullmatch(revision):raise ValueError('总榜版本指针无效')
    folder=DIRECTORY/'versions'/revision
    if _hash(folder/'manifest.json')!=pointer.get('sha256'):raise ValueError('总榜版本校验失败，请重新刷新')
    doc=_read(folder/'manifest.json')
    for rel,value in doc['hashes'].items():
        if _hash(_safe(folder,rel))!=value:raise ValueError('总榜派生文件校验失败：'+rel)
    selected=pointer.get('selected_cohort')
    if selected not in doc['cohorts']:raise ValueError('总榜所选口径不存在')
    return folder,doc,selected


def overview_path():
    """The currently committed immutable page; never an unfinished render."""
    return _current()[0]/'index.html'


def _contract(root,m):
    cfg=_read(root/'inputs/config.json')
    bars={str(k).replace('\\','/'):v for k,v in m['hashes'].items() if str(k).replace('\\','/').startswith('bars/')}
    return {'calculation_signature':calculation.for_batch(m),'method':m['method'],
        'start':m['start'],'end':m['end'],'effective_end':m['effective_end'],
        'models':m['models'],'symbols':m['symbols'],'reference_symbols':m['reference_symbols'],
        'bars':bars,'actions':_read(root/'inputs/actions.json'),
        'parameters':{k:cfg.get(k) for k in _PARAMETERS}}


def _equal_metrics(a,b):
    for key in set(a)|set(b):
        x,y=a.get(key),b.get(key)
        if isinstance(x,(int,float)) and not isinstance(x,bool) and isinstance(y,(int,float)) and not isinstance(y,bool):
            if not math.isclose(x,y,rel_tol=0,abs_tol=1e-12):return False
        elif x!=y:return False
    return True


def _merge(cohort):
    by_id={};conflicts=[]
    for row in cohort.pop('records'):
        by_id.setdefault(row['id'],[]).append(row)
    clean=[]
    for ident,tests in sorted(by_id.items()):
        tests.sort(key=lambda r:(r['created_at'],r['source_batch']))
        first=tests[0]
        if any(r['factors']!=first['factors'] or r['transform']!=first['transform'] or not _equal_metrics(r['metrics'],first['metrics']) for r in tests[1:]):
            conflicts.append({'ids':[ident],'batches':[r['source_batch'] for r in tests],
                'reason':'同ID定义或成绩不一致，已剔除，未挑较高成绩'})
            continue
        latest=deepcopy(tests[-1]);latest['batches']=[r['source_batch'] for r in tests]
        clean.append(latest)
    by_members={}
    for row in clean:
        key=(row['id'] in _CONTROLS,row['transform'],tuple(sorted(row['factors'])))
        by_members.setdefault(key,[]).append(row)
    rows=[];controls=[]
    for members in by_members.values():
        members.sort(key=lambda r:r['id']);first=members[0]
        if any(not _equal_metrics(r['metrics'],first['metrics']) for r in members[1:]):
            conflicts.append({'ids':[r['id'] for r in members],
                'batches':sorted({b for r in members for b in r['batches']}),
                'reason':'同成员集合成绩不同，已剔除，未挑较高成绩'})
            continue
        first['aliases']=[r['id'] for r in members[1:]]
        first['batches']=sorted({b for r in members for b in r['batches']})
        (controls if first['id'] in _CONTROLS else rows).append(first)
    rows.sort(key=lambda r:(-r['metrics']['sharpe'],-r['metrics']['ann'],r['id']))
    for rank,row in enumerate(rows,1):row['rank']=rank
    cohort.update(rows=rows,controls=controls,conflicts=conflicts,ranked=len(rows),
        top100_count=min(100,len(rows)),duplicate_tests=cohort['eligible_tests']-len(rows)-len(controls))


def _collect():
    cohorts={};skipped=[];batch_cohorts={}
    for path in sorted(batch.DIRECTORY.glob('*/manifest.json')):
        # Parse and fingerprint the same committed bytes. An independent review
        # can atomically replace a manifest while refresh scans other batches.
        raw=io.read_bytes(path);m=json.loads(raw);before=sha256(raw).hexdigest();ident=path.parent.name
        if m.get('status')!='completed' or m.get('schema')!=2:
            skipped.append({'batch_id':ident,'status':m.get('status'),'reason':'未完成或旧版合同，保留原报告，未并榜'})
            continue
        root=batch.batch_dir(ident)
        try:batch._validate(root,m,allow_historical=True)
        except Exception as exc:raise ValueError('批次校验失败，保留上次总榜：'+ident+'；'+str(exc)) from exc
        contract=_contract(root,m);cid=sha256(_json(contract).encode()).hexdigest()[:24]
        group=cohorts.setdefault(cid,{'cohort_id':cid,'contract':contract,'sources':[],
            'records':[],'eligible_tests':0,'source_manifest_hashes':{}})
        recipes={r['id']:r for r in _read(root/'inputs/recipes.json')}
        ranked=batch.ranked_results(m);group['eligible_tests']+=len(ranked)
        group['source_manifest_hashes'][ident]=before
        group['sources'].append({'batch_id':ident,'created_at':m.get('created_at',''),
            'software_signature':m['software_signature'],'eligible':len(ranked),'total':m['total']})
        batch_cohorts[ident]=cid
        for result in ranked:
            recipe=recipes[result['id']]
            group['records'].append({'id':result['id'],'name':recipe.get('name',result['id']),
                'factors':list(recipe['factors']),'transform':recipe.get('transform','原样'),
                'metrics':deepcopy(result['metrics']),'source_batch':ident,'created_at':m.get('created_at',''),
                'generated':bool(recipe.get('generation')) or result['id'].startswith('gen_')})
        if before!=_hash(path):raise ValueError('读取期间批次已变化，请重新刷新：'+ident)
    for group in cohorts.values():_merge(group)
    return cohorts,skipped,batch_cohorts


def _label(group):
    c=group['contract']
    return f"{c['start']}～{c['effective_end']} · {len(c['symbols'])}标的 · {len(c['models'])}预测 · {group['ranked']}组"


def _metadata(group):
    c=group['contract']
    return {'schema':1,'kind':'local-model5-leaderboard','cohort_id':group['cohort_id'],
        'calculation_signature':c['calculation_signature'],'source_batches':[s['batch_id'] for s in group['sources']],
        'source_manifest_hashes':group['source_manifest_hashes'],'method':c['method'],'start':c['start'],
        'end':c['effective_end'],'symbols':c['symbols'],'models':c['models'],'sort_by':'sharpe',
        'history_kind':'frozen-fresh-reconstructed-v1','note':'本机同口径模型7总榜；重复测试去重，历史开发筛选，不是独立盲测'}


def _csv_rows(rows):
    return [{'rank':r['rank'],'variant':r['id'],'name':r['name'],'factor_count':len(r['factors']),
        'factors':', '.join(r['factors']),'cost_scale':1,'source_batch':r['source_batch'],
        'all_batches':', '.join(r['batches']),**r['metrics']} for r in rows]


_CSS='body{font:16px/1.75 system-ui;background:#edf3f8;color:#243d54;max-width:1450px;margin:24px auto;padding:0 14px}section{background:white;padding:22px;border-radius:10px}table{border-collapse:collapse;width:100%}th,td{padding:8px;border:1px solid #ccd8e3}a{color:#126aa5}input,button{padding:7px}small{color:#546a7f}summary{cursor:pointer}.note{padding:12px;background:#e8f1f8;margin:12px 0}'


def _page(title,body):return '<!doctype html><html lang="zh"><meta charset="utf-8"><title>'+escape(title)+'</title><style>'+_CSS+'</style><section>'+body+'</section></html>'
def _relative(target,base):return escape(Path(os.path.relpath(target,base)).as_posix(),quote=True)
def _value(number,percent=False):return '—' if number is None or not math.isfinite(number) else (f'{number:.2%}' if percent else f'{number:.6f}')


def _render_cohort(folder,final_folder,group):
    folder.mkdir(parents=True,exist_ok=True);rows=group['rows'];c=group['contract']
    flat=_csv_rows(rows)
    columns=['rank','variant','name','factor_count','factors','cost_scale','ann','sharpe','calmar','dd','source_batch','all_batches']
    frame=pd.DataFrame(flat).reindex(columns=list(dict.fromkeys(columns+[k for row in flat for k in row])))
    frame.to_csv(folder/'ranking.csv',index=False,encoding='utf-8-sig')
    exportable=len(rows)>=100 and not group['conflicts']
    if exportable:
        frame.iloc[:100].to_csv(folder/'top100.csv',index=False,encoding='utf-8-sig')
        meta=_metadata(group);meta['source_sha256']=_hash(folder/'top100.csv');_put(folder/'top100_source.json',meta)
    _put(folder/'ranking.json',group)
    from .factor_pool import factors
    from .config import load_config
    catalog=factors(load_config());fids=sorted({f for row in rows for f in row['factors']})
    details='<h1>本口径因子说明</h1><p><a href="index.html">返回总榜</a></p>'
    for fid in fids:
        spec=catalog.get(fid,{})
        details+='<h2 id="'+escape(fid,quote=True)+'">'+escape(fid+' · '+spec.get('name',fid))+'</h2><p>分类：'+escape(spec.get('family','未分类'))+'</p><p>'+escape(spec.get('desc','暂无说明'))+'</p>'
    details+='<p>说明：可执行表示已有本机实现，不能据此认定因子有独立预测优势。</p>'
    io.atomic_text(folder/'factors.html',_page('总榜因子说明',details))
    body='<h1>本机模型7总榜</h1><p>'+escape(_label(group))+'</p><p><a href="../../index.html">所有口径与当前同步目标</a> · <a href="ranking.csv">全部排名CSV</a> · <a href="ranking.json">来源与核验信息</a> · <a href="factors.html">因子分类说明</a></p>'
    if exportable:body+='<p><a href="top100.csv">当前前100 CSV</a>；因子池或策略管理点“手动同步实测前100”才发布，排名刷新不会更换策略。</p>'
    else:body+='<p class="note">'+('存在成绩/定义冲突，暂停前100发布，请核对下方记录。' if group['conflicts'] else '本口径不足100个有效新组合，保留当前因子池名单。')+'</p>'
    body+='<p>计算身份：'+escape(str(c['calculation_signature']))+'；同组已验证行情、复权、费用、模型、日期和参数。重复测试不重复计数，未挑较高成绩。</p><label>查找 <input id="query" placeholder="组合名称、ID或因子ID"></label> <label><input type="checkbox" id="new-only">只看生成组合</label><p id="count">显示'+str(len(rows))+'组</p><table><thead><tr><th>总排名</th><th>组合</th><th>年化</th><th>超额夏普</th><th>卡玛</th><th>最大回撤</th><th>因子数</th><th>成员/说明</th></tr></thead><tbody>'
    for row in rows:
        m=row['metrics'];source=batch.batch_dir(row['source_batch'])/'trials'/row['id']/'report.html'
        members='、'.join('<a href="factors.html#'+escape(fid,quote=True)+'">'+escape(fid)+'</a>' for fid in row['factors'])
        body+='<tr data-generated="'+str(row['generated']).lower()+'"><td>'+str(row['rank'])+'</td><td><a href="'+_relative(source,final_folder)+'">'+escape(row['name'])+'</a><br><small>'+escape(row['id'])+'</small></td><td>'+_value(m.get('ann'),True)+'</td><td>'+_value(m.get('sharpe'))+'</td><td>'+_value(m.get('calmar'))+'</td><td>'+_value(m.get('dd'),True)+'</td><td>'+str(len(row['factors']))+'</td><td><details><summary>查看</summary>'+members+'</details></td></tr>'
    body+='</tbody></table><p>表下说明：按超额夏普降序、年化次序、ID排序；年化按实际日历，包含共同交易窗空仓日及冻结费用。原8等内置对照单列，不占新组合前100名额。退榜组合保留历史与原绑定，不表示自动删除。筛选保留总名次。各口径不得混排，历史筛选结果不等于未来收益。</p>'
    if group['controls']:
        body+='<h2>内置对照（不占前100）</h2><table><tr><th>名称</th><th>年化</th><th>夏普</th></tr>'+''.join('<tr><td>'+escape(r['name'])+'</td><td>'+_value(r['metrics'].get('ann'),True)+'</td><td>'+_value(r['metrics'].get('sharpe'))+'</td></tr>' for r in group['controls'])+'</table><p>说明：对照只用于比较，不计入可同步的新组合名额。</p>'
    if group['conflicts']:body+='<h2>待核对冲突</h2><ul>'+''.join('<li>'+escape('、'.join(r['ids'])+'：'+r['reason'])+'</li>' for r in group['conflicts'])+'</ul>'
    body+='<h2>来源批次</h2><ul>'+''.join('<li><a href="'+_relative(batch.batch_dir(s['batch_id'])/'index.html',final_folder)+'">'+escape(s['batch_id'])+'</a> · 有效'+str(s['eligible'])+'组 · 软件签名'+escape(s['software_signature'][:12])+'</li>' for s in group['sources'])+'</ul>'
    body+='''<script>function filter(){let q=document.getElementById('query').value.trim().toLowerCase(),only=document.getElementById('new-only').checked,n=0;document.querySelectorAll('tbody tr').forEach(r=>{let show=(!only||r.dataset.generated==='true')&&r.textContent.toLowerCase().includes(q);r.hidden=!show;if(show)n++;});document.getElementById('count').textContent='显示'+n+'组（保留总名次）';}document.getElementById('query').addEventListener('input',filter);document.getElementById('new-only').addEventListener('change',filter);</script>'''
    io.atomic_text(folder/'index.html',_page('本机模型7总榜',body))


def _overview(cohorts,selected,skipped):
    body='<h1>本机模型7总排名</h1><p>同口径完成批次自动累计；重复测试去重。因子池/策略管理手动同步前100，当前策略选择不变。</p>'
    body+='<p class="note">当前手动同步目标：'+escape(_label(cohorts[selected]))+'。在批测窗口选择对应历史批次后刷新总榜可切换目标；仅浏览网页不会改同步目标。</p><table><tr><th>口径</th><th>有效新组合</th><th>来源批次</th><th>前100</th></tr>'
    for cid,g in sorted(cohorts.items(),key=lambda item:max((s['created_at'] for s in item[1]['sources']),default=''),reverse=True):
        body+='<tr><td><a href="cohorts/'+cid+'/index.html">'+escape(_label(g))+('</a>（当前）' if cid==selected else '</a>')+'</td><td>'+str(g['ranked'])+'</td><td>'+str(len(g['sources']))+'</td><td>'+('存在冲突，未发布' if g['conflicts'] else '可手动同步' if g['ranked']>=100 else '不足100，保留原名单')+'</td></tr>'
    body+='</table><p>表下说明：相同标的/模型/交易日窗/行情/费用/复权及经校验的计算身份才合并。纯界面升级经数值源码验证可沿用旧结果，未知版本另列；原批次签名和历史文件不会改写。</p>'
    if skipped:body+='<h2>未并入完成总榜的批次</h2><ul>'+''.join('<li>'+escape(s['batch_id']+'：'+s['reason'])+'</li>' for s in skipped)+'</ul>'
    return _page('本机模型7总排名',body)


def _result(folder,doc,selected):
    g=doc['cohorts'][selected]
    return {'index_path':str(folder/'index.html'),'cohort_path':str(folder/'cohorts'/selected/'index.html'),
        'cohort_id':selected,'cohort_label':_label(g),'cohorts':len(doc['cohorts']),'ranked':g['ranked'],
        'top100_count':g['top100_count'],'conflicts':len(g['conflicts']),'revision':doc['revision'],
        'source_batches':[s['batch_id'] for s in g['sources']]}


def refresh(batch_id=None):
    """Rebuild grouped derived views; never publish the factor catalog here."""
    with _exclusive():
        try:previous=_current()
        except (OSError,ValueError,KeyError,TypeError):previous=None
        cohorts,skipped,batch_cohorts=_collect()
        if not cohorts:raise ValueError('尚无通过完整合同及产物校验的已完成批次，保留原总榜')
        if batch_id is not None:
            batch.batch_dir(batch_id)
            if batch_id not in batch_cohorts:raise ValueError('所选批次未完成或无有效新合同，尚不能进入完成总榜')
            selected=batch_cohorts[batch_id]
        elif previous and previous[2] in cohorts:selected=previous[2]
        else:selected=max(cohorts,key=lambda cid:max((s['created_at'] for s in cohorts[cid]['sources']),default=''))
        core={'cohorts':cohorts,'skipped':skipped,'selected_cohort':selected}
        semantic=sha256(_json(core).encode()).hexdigest()
        if previous and previous[1].get('semantic_sha256')==semantic:return _result(*previous)
        revision=semantic[:24];versions=DIRECTORY/'versions';versions.mkdir(exist_ok=True)
        final=versions/revision
        if final.exists():
            # Preserve an orphaned/older complete revision; a new pointer must
            # never rewrite files that may already be open in a browser.
            revision=sha256((semantic+uuid4().hex).encode()).hexdigest()[:24];final=versions/revision
        pending=versions/(revision+'.'+uuid4().hex+'.tmp');pending.mkdir()
        try:
            for cid,g in cohorts.items():_render_cohort(pending/'cohorts'/cid,final/'cohorts'/cid,g)
            io.atomic_text(pending/'index.html',_overview(cohorts,selected,skipped))
            hashes={p.relative_to(pending).as_posix():_hash(p) for p in pending.rglob('*') if p.is_file()}
            doc={'schema':1,'revision':revision,'semantic_sha256':semantic,
                'created_at':datetime.now(timezone.utc).isoformat(),**core,'hashes':hashes}
            _put(pending/'manifest.json',doc)
            pending.rename(final)
            _put(DIRECTORY/'current.json',{'schema':1,'revision':revision,'sha256':_hash(final/'manifest.json'),'selected_cohort':selected})
        except BaseException:
            if pending.is_dir() and pending.parent.resolve()==versions.resolve():shutil.rmtree(pending)
            raise
        # Stable convenience link is a derived view only. Readers used by UI
        # receive the committed immutable path above, not an unfinished file.
        try:io.atomic_text(DIRECTORY/'index.html','<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="0;url=versions/'+revision+'/index.html">')
        except OSError:pass
        return _result(final,doc,selected)


def sync_top100(batch_id=None):
    """Manually publish the selected cohort; never change strategy bindings."""
    result=refresh(batch_id)
    # Bind this operation to the immutable selection just returned. A second
    # window may refresh another cohort while publication waits for run_lock.
    folder=Path(result['index_path']).parent;doc=_read(folder/'manifest.json')
    selected=result['cohort_id'];group=doc['cohorts'][selected]
    if group['conflicts']:raise ValueError('本口径存在重复定义/成绩冲突，未发布，保留当前因子池')
    if group['ranked']<100:raise ValueError('本口径仅有'+str(group['ranked'])+'个有效新组合，不足100，保留当前因子池')
    source=folder/'cohorts'/selected/'top100.csv';meta=_read(source.with_name('top100_source.json'))
    from .factor_catalog import publish_ranking
    published=publish_ranking(source,meta)
    return {**result,**published,'catalog':published,'index_path':result['index_path']}
