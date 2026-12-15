from .env import app_root
"""Versioned local factor metadata and managed ranking packs. No executable text.

Edit top100.csv, then sync: validate the entire list before a single pointer swap.
Removed packs stay available by ID; existing IDs may never change their members.
User-created packs live separately in factor_pack_store.
"""
from pathlib import Path
from copy import deepcopy
from datetime import datetime,timezone
from hashlib import sha256
from uuid import uuid4
import csv,io,json,math,os,re,tempfile,threading
from . import factor_batch_io as batch_io

ROOT=app_root()
DIRECTORY=ROOT/'data/factor_catalog'
CATALOG=DIRECTORY/'factors.json'
RANKING=DIRECTORY/'top100.csv'
POINTER=DIRECTORY/'active.json'
_cache={};_lock=threading.RLock()


def read_cached(path):
    if not path.exists():return None
    stat=path.stat();key=(str(path),stat.st_mtime_ns,stat.st_size)
    with _lock:
        if key not in _cache:
            value=json.loads(path.read_text(encoding='utf-8'))
            for k in list(_cache):
                if k[0]==str(path):del _cache[k]
            _cache[key]=value
        return deepcopy(_cache[key])


def factors():
    doc=read_cached(CATALOG)
    if not CATALOG.exists():return {}
    if not isinstance(doc,dict) or doc.get('schema')!=1 or not isinstance(doc.get('factors'),dict) or doc.get('count')!=len(doc['factors']):
        raise ValueError('因子目录结构或数量校验失败，不返回空因子池')
    return (doc or {}).get('factors',{})


def bundle():
    pointer=read_cached(POINTER)
    if not POINTER.exists():
        if any((DIRECTORY/'versions').glob('*/bundle.json')):raise ValueError('榜单指针缺失，历史版本仍在，请先恢复指针')
        return {'packs':{},'top_ids':[],'revision':''}
    if not isinstance(pointer,dict):raise ValueError('榜单指针结构损坏')
    revision=pointer.get('revision','')
    if not re.fullmatch('[0-9a-f]{24}',revision):raise ValueError('榜单版本指针无效')
    path=DIRECTORY/'versions'/revision/'bundle.json'
    doc=read_cached(path)
    if not doc or doc.get('revision')!=revision:raise ValueError('榜单版本缺失或损坏；保留原文件，不返回空榜')
    if sha256(path.read_bytes()).hexdigest()!=pointer.get('sha256'):raise ValueError('榜单版本校验不符')
    return doc


def managed_packs():
    d=bundle();top=set(d['top_ids']);rows={}
    for pid,spec in d['packs'].items():
        r=dict(spec);r['managed_pack']=True;r['retired']=pid not in top
        if r['retired']:r['rank']=None;r['status']='榜单外保留'
        rows[pid]=r
    return rows


def ranking_status():
    d=bundle()
    return {'top_count':len(d['top_ids']),'total_managed':len(d['packs']),
            'revision':d['revision'],'source':str(RANKING),'changed':False}


def _atomic(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=path.parent,prefix='.catalog_',suffix='.tmp')
    try:
        with os.fdopen(fd,'wb') as f:f.write(data);f.flush();os.fsync(f.fileno())
        batch_io.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)


def _ranking_input(source):
    raw=source.read_bytes();source_hash=sha256(raw).hexdigest()
    metadata=read_cached(DIRECTORY/'top100_source.json')
    if metadata is None:metadata={}
    if not isinstance(metadata,dict):raise ValueError('榜单来源说明结构无效')
    if metadata and metadata.get('source_sha256')!=source_hash:
        metadata={'note':'名单CSV已更新，来源说明尚未匹配；本版只依据当前CSV，原来源不能沿用'}
    meta_hash=sha256(json.dumps(metadata,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    return raw,source_hash,metadata,meta_hash


def _metadata_hash(metadata):
    return sha256(json.dumps(metadata,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()


def _unchanged(current,source_hash,meta_hash):
    return (current.get('schema')==2 and current.get('source_sha256')==source_hash
            and current.get('source_meta_sha256')==meta_hash)


def _build_bundle(raw,metadata,source,current):
    """Validate the entire input before any source mirror or pointer is changed."""
    rows=list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))
    if len(rows)!=100:raise ValueError('前100榜单须恰好100行，拒绝发布空榜或半份文件')
    definitions=factors();entries={};ranks=set()
    local=(metadata.get('kind')=='local-model5-leaderboard'
           or metadata.get('source_type')=='local-model5-leaderboard')
    for row in rows:
        pid=row.get('variant','').strip()
        if not re.fullmatch('[A-Za-z][A-Za-z0-9_-]{0,95}',pid) or pid in entries:raise ValueError('组合ID非法或重复：'+pid)
        try:rank=int(row['rank'])
        except (KeyError,ValueError):raise ValueError('排名须为1～100整数') from None
        if rank not in range(1,101) or rank in ranks:raise ValueError('排名须为不重复1～100')
        ranks.add(rank)
        fids=[s.strip() for s in row.get('factors','').split(',') if s.strip()]
        if not 5<=len(fids)<=30 or len(set(fids))!=len(fids):raise ValueError('榜单组合成员须5～30项且不重复：'+pid)
        if set(fids)-definitions.keys():raise ValueError('榜单含未注册因子：'+pid)
        try:count=int(row.get('factor_count',len(fids)))
        except (TypeError,ValueError):raise ValueError('成员数量与factor_count不符：'+pid) from None
        if count!=len(fids):raise ValueError('成员数量与factor_count不符：'+pid)
        if row.get('transform','原样')!='原样':raise ValueError('榜单仅能发布已支持的原样组合：'+pid)
        old=current['packs'].get(pid)
        if old and old['factors']!=fids:raise ValueError('同一组合ID不能更换成员，请使用新ID：'+pid)
        if pid in ('original8','research48','research44','pca8'):raise ValueError('榜单不可覆盖系统内置ID：'+pid)
        if pid=='r15_drop_002':
            from .factor_runtime import SPEC
            if fids!=SPEC['factors']:raise ValueError('榜单不得改写原r15组合')
        metrics={}
        for key in ('ann','sharpe','calmar','dd'):
            try:value=float(row[key])
            except (KeyError,TypeError,ValueError):raise ValueError('榜单绩效缺失：'+key) from None
            if not math.isfinite(value):raise ValueError('榜单绩效不得为NaN/无穷')
            metrics[key]=value
        if row.get('cost_scale') and float(row['cost_scale'])!=1.:raise ValueError('榜单须使用单倍费用口径')
        name=(row.get('name') or (old or {}).get('name') or pid).strip() or pid
        entries[pid]={'name':name,'factors':fids,'transform':'原样',
            'status':'本机实测前100' if local else '榜单研究候选',
            'rank':rank,'metrics':metrics,'source':str(source.relative_to(ROOT)) if source.is_relative_to(ROOT) else source.name,
            'desc':('本机软件模型7同口径历史重建实测排名，非独立盲测或真实实发收益。'
                    if local else '历史研究测验排名；不能当作当前软件收益或独立验证。')
                   +'组合ID与成员固定，落榜保留。'}
    packs={**current['packs'],**entries}
    from .config import load_config
    from .factor_pack_store import load
    cfg=load_config()
    user_ids=set(((cfg.get('factor_pool') or {}).get('packs') or {}))|set(load().get('packs',{}))
    if user_ids&set(packs):raise ValueError('榜单ID与用户组合冲突，请使用不同ID：'+'、'.join(sorted(user_ids&set(packs))))
    if len(packs)>10000:raise ValueError('管理历史已达10000组，需先显式整理历史，禁止自动删除')
    source_hash=sha256(raw).hexdigest();meta_hash=_metadata_hash(metadata)
    revision=sha256((current['revision']+source_hash+meta_hash).encode()).hexdigest()[:24]
    return {'schema':2,'revision':revision,'parent':current['revision'],'source_sha256':source_hash,
        'source_metadata':metadata,'source_meta_sha256':meta_hash,
        'created_at':datetime.now(timezone.utc).isoformat(),
        'top_ids':sorted(entries,key=lambda x:entries[x]['rank']),'packs':packs}


def _result(doc,current,changed):
    return {'top_count':len(doc['top_ids']),'total_managed':len(doc['packs']),
            'revision':doc['revision'],'source':str(RANKING),'changed':changed,
            'added_count':len(set(doc['top_ids'])-set(current['packs'])) if changed else 0,
            'retired_count':len(set(current['top_ids'])-set(doc['top_ids'])) if changed else 0}


def _commit_pointer(doc):
    """The one visible commit point; existing readers use only this pointer."""
    data=json.dumps(doc,ensure_ascii=False,sort_keys=True,indent=1,allow_nan=False).encode()
    target=DIRECTORY/'versions'/doc['revision']/'bundle.json'
    _atomic(target,data)
    try:_atomic(POINTER,json.dumps({'revision':doc['revision'],'sha256':sha256(data).hexdigest()}).encode())
    except BaseException:
        # On a first publication, an uncommitted bundle must not be mistaken for
        # a lost historical pointer. Preserve it outside the committed tree.
        if not doc['parent'] and target.exists():
            saved=DIRECTORY/'uncommitted_versions'/(doc['revision']+'_'+uuid4().hex+'.json')
            saved.parent.mkdir(parents=True,exist_ok=True)
            batch_io.replace(target,saved)
            target.parent.rmdir()
        raise


def sync_top100(source=None):
    """Synchronize the user's editable local CSV; does not scan trial batches."""
    from .run_lock import exclusive
    source=Path(source) if source else RANKING
    raw,source_hash,metadata,meta_hash=_ranking_input(source)
    current=bundle()
    if _unchanged(current,source_hash,meta_hash):return _result(current,current,False)
    with exclusive(),_lock:
        raw,source_hash,metadata,meta_hash=_ranking_input(source);current=bundle()
        if _unchanged(current,source_hash,meta_hash):return _result(current,current,False)
        doc=_build_bundle(raw,metadata,source,current)
        if _ranking_input(source)[1:]!=(source_hash,metadata,meta_hash):raise ValueError('同步期间榜单又被修改，保留原版本，请重新更新')
        _commit_pointer(doc)
        return _result(doc,current,True)


def _check_manifest_sources(metadata):
    """A completed ranking can become stale after an independent recheck."""
    expected=metadata.get('source_manifest_hashes',{})
    if not isinstance(expected,dict):raise ValueError('来源批次哈希清单结构无效')
    for ident,wanted in expected.items():
        if not isinstance(ident,str) or not re.fullmatch('[A-Za-z0-9][A-Za-z0-9_-]{0,95}',ident):
            raise ValueError('来源批次ID非法')
        path=(ROOT/'data/factor_trials'/ident/'manifest.json').resolve()
        path.relative_to((ROOT/'data/factor_trials').resolve())
        try:actual=sha256(batch_io.read_bytes(path)).hexdigest()
        except OSError:raise ValueError('来源批次已变化或不可读，请刷新总榜：'+ident) from None
        if actual!=wanted:raise ValueError('来源批次已变化，请刷新总榜：'+ident)


def publish_ranking(source_csv,metadata):
    """Publish a validated total-ranking top100 with one global run lock.

    Flat CSV/source metadata are editable mirrors. Preserve their previous
    bytes in source_history, update the mirrors, then swap the active pointer.
    On a write failure, restore touched mirrors and keep the old active bundle.
    No strategy binding, user pack, factor definition or source batch is edited.
    """
    from .run_lock import exclusive
    source=Path(source_csv)
    if not isinstance(metadata,dict):raise ValueError('榜单来源说明结构无效')
    metadata=deepcopy(metadata)
    # Do not invoke sync_top100 here: it takes the same non-reentrant run lock.
    with exclusive(),_lock:
        raw=batch_io.read_bytes(source);source_hash=sha256(raw).hexdigest()
        if metadata.get('source_sha256',source_hash)!=source_hash:raise ValueError('总榜CSV与来源哈希不一致，请刷新总榜')
        metadata['source_sha256']=source_hash
        meta_hash=_metadata_hash(metadata);_check_manifest_sources(metadata)
        current=bundle()
        if _unchanged(current,source_hash,meta_hash):return _result(current,current,False)
        doc=_build_bundle(raw,metadata,source,current)
        meta_path=DIRECTORY/'top100_source.json'
        snapshots={p:(batch_io.read_bytes(p) if p.exists() else None) for p in (RANKING,meta_path)}
        history=DIRECTORY/'source_history'/(datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')+'_'+uuid4().hex[:8])
        for path,previous in snapshots.items():
            if previous is not None:_atomic(history/path.name,previous)
        _atomic(history/'publication.json',json.dumps({'previous_revision':current['revision'],
            'next_revision':doc['revision'],'source':str(source),'source_sha256':source_hash},ensure_ascii=False,indent=2).encode())
        written=[]
        try:
            _atomic(RANKING,raw);written.append(RANKING)
            _atomic(meta_path,json.dumps(metadata,ensure_ascii=False,indent=2,allow_nan=False).encode());written.append(meta_path)
            if batch_io.read_bytes(source)!=raw:raise ValueError('发布期间总榜CSV已变化，保留原版本，请刷新总榜')
            _check_manifest_sources(metadata)
            _commit_pointer(doc)
        except BaseException:
            for path in reversed(written):
                if snapshots[path] is None:path.unlink(missing_ok=True)
                else:_atomic(path,snapshots[path])
            raise
        return {**_result(doc,current,True),'source_history':str(history)}
