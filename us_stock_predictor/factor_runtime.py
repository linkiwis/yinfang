"""Executable, fixed r15 pack. Local OHLCV only; no research-cache predictions are loaded."""
from __future__ import annotations
import json
import hashlib
import re
from pathlib import Path
import numpy as np
import pandas as pd
from . import factor_operators as op
from .config import DATA_DIR
from .safeio import atomic_write_text

SPEC_PATH = Path(__file__).with_name('r15_factor_pack.json')
SPEC = json.loads(SPEC_PATH.read_text(encoding='utf-8'))
PACK = SPEC['id']


def selected(cfg):
    from .factor_pool import binding, DEFAULT
    return (cfg.get('_launch_plan') or {}).get('factor_combination', binding(cfg, cfg.get('active_profile', '默认'))) != DEFAULT


def signature():
    h = hashlib.sha256(SPEC_PATH.read_bytes())
    for name in ('factor_runtime.py', 'factor_zoo_runtime.py', 'factor_candidate_runtime.py', 'factor_learning.py', 'factor_operators.py', 'ml_model.py', 'indicators.py', 'backtest.py', 'corporate_actions.py'):
        h.update(Path(__file__).with_name(name).read_bytes())
    return h.hexdigest()[:24]


def _legacy_features(panel, old, ids=None):
    """Exact tested definitions, including partial windows and price proxies; preserve IDs.

    ids: 可选因子 ID 列表（1–30）。None 时用 SPEC['factors']（r15 原始 28 项），行为不变。
    传入列表时按列表顺序出列；没有执行公式的 ID 直接报错，不静默补零。
    """
    o,h,l,c,v = (np.asarray(panel[k],float) for k in ('open','high','low','close','volume'))
    def roll(a,n,how):
        r=pd.DataFrame(a).rolling(n,min_periods=2)
        return getattr(r,how)().to_numpy()
    def zscore(a):
        d=pd.DataFrame(a);return d.sub(d.mean(axis=1),axis=0).div(d.std(axis=1,ddof=1).where(lambda x:x>0),axis=0).to_numpy()
    ret=np.full_like(c,np.nan);ret[1:]=c[1:]/c[:-1]-1
    change=op.delta(c);positive=np.maximum(change,0);negative=np.maximum(-change,0)
    denominator=op.ts_sum(np.abs(change),20)
    # BAB/HML retain their tested OHLCV proxy meanings; HML is NOT book-to-market.
    rd=pd.DataFrame(c).pct_change(fill_method=None)
    market=pd.DataFrame(np.repeat(rd.mean(axis=1).to_numpy()[:,None],c.shape[1],axis=1))
    beta=rd.rolling(252,min_periods=252).cov(market)/(market.rolling(252,min_periods=252).std(ddof=1)**2).where(lambda x:x>0)
    dv=np.zeros_like(v);dv[1:]=v[1:]-v[:-1]
    arg=pd.DataFrame(c).rolling(90,min_periods=2).apply(lambda a:float(np.argmax(a))/max(1,len(a)-1),raw=True).to_numpy()
    out={
        'vol_rvup_20':np.sqrt(roll(np.where(ret>0,ret*ret,0.),20,'mean')),
        'qlib158_vstd20':op.safe_div(op.ts_std(v,20),v),
        'qlib158_klen':op.safe_div(h-l,o),
        'dist_upfr_60':roll((ret>0).astype(float),60,'mean'),
        'a360_close_46':op.safe_div(c,op.delay(c,46)),
        'path_dddur_120':roll((c<roll(c,120,'max')).astype(float),120,'mean'),
        'qlib158_imin10':op.ts_argmin(l,10)/10.,
        'path_lo_120':c/roll(l,120,'min')-1,
        'ma_dist_13':c/roll(c,13,'mean')-1,
        'academic_bab':zscore(-beta.to_numpy()),
        'vp_pvdiv_60':roll(((ret>0)&(dv<0)).astype(float),60,'mean'),
        'qlib158_sumd20':op.safe_div(op.ts_sum(positive,20),denominator)-op.safe_div(op.ts_sum(negative,20),denominator),
        'academic_hml':zscore(-op.safe_div(op.delta(c,252),op.delay(c,252)+1e-12*np.sign(op.delay(c,252)))),
        'vp_pvcorr_20':(pd.DataFrame(c).rolling(20,min_periods=2).cov(pd.DataFrame(v))/(pd.DataFrame(c).rolling(20,min_periods=2).std()*pd.DataFrame(v).rolling(20,min_periods=2).std())).to_numpy(),
        'qlib158_ksft':op.safe_div(2*c-h-l,o),
        'dist_amax_90':arg,
        'alpha101_054':-op.safe_div((l-c)*np.power(o,5.),(l-h)*np.power(c,5.)),
        'qlib158_rsqr20':op.ts_rsquare(c,20),
        'gtja191_126':(c+h+l)/3.,
        'ch_brk_78':roll((c>=roll(h,78,'max')*.999).astype(float),78,'sum')/78.,
        # The tested adapter parses kup2 as family kup, window 2: denominator is OPEN.
        'qlib158_kup2':op.safe_div(h-np.maximum(o,c),o),
    }
    for n in (10,60):
        pc=op.delay(c);up=roll(np.maximum(h-pc,0),n,'sum');dn=roll(np.maximum(pc-l,0),n,'sum')
        out[f'lib_cr_{n}']=np.where(dn>0,up/dn*100.,np.nan)
    for j in range(c.shape[1]):
        s=pd.Series(c[:,j]);d=s.diff();g=d.clip(lower=0).ewm(com=9,adjust=True).mean();loss=(-d).clip(lower=0).ewm(com=9,adjust=True).mean()
        cmo=(100*(g-loss)/(g+loss).replace(0,np.nan)).to_numpy()
        e26=s.ewm(span=26,adjust=True,ignore_na=False).mean()
        ppo=(100*(s.ewm(span=12,adjust=True,ignore_na=False).mean()-e26)/e26.replace(0,np.nan)).to_numpy()
        e12=s.ewm(span=12,adjust=True,ignore_na=False).mean()
        macd=e12-e26;sig=macd.ewm(span=9,adjust=True,ignore_na=False).mean()
        hist=(macd-sig).to_numpy()
        for key,vals in [('finta_cmo9',cmo),('finta_ppo',ppo),('finta_macd_hist',hist)]:
            if key not in out:out[key]=np.full_like(c,np.nan)
            out[key][:,j]=vals
    tsr=pd.DataFrame(l).rolling(9,min_periods=9).apply(lambda a:float((a[-1]>=a).mean()),raw=True).to_numpy()
    out['alpha101_004']=-tsr
    for i in range(8):out[f'OLD{i+1}']=old[:,:,i]
    for i in range(8):out[f'OLD{i+1}']=old[:,:,i]
    use=list(ids) if ids else list(SPEC['factors'])
    missing=[n for n in use if n not in out]
    if missing:raise ValueError('这些因子没有执行公式，不能进入矩阵：'+'、'.join(missing))
    return np.stack([out[n] for n in use],axis=2).astype('float32')


def supported_ids():
    """Only IDs with actual local formulas; registering metadata is insufficient."""
    from .factor_zoo_runtime import supported_ids as extensions
    from .factor_candidate_runtime import supported_ids as candidates
    return list(dict.fromkeys(list(SPEC['factors'])+[f'OLD{i}' for i in range(1,9)]+['alpha101_004','finta_macd_hist']+extensions()+candidates()))


def features(panel,old,ids=None):
    """Build exactly selected columns, retain legacy formulas before extensions."""
    from .factor_zoo_runtime import features_subset,supported_ids as extensions
    from .factor_candidate_runtime import features_subset as candidate_features,supported_ids as candidate_ids
    use=list(SPEC['factors']) if ids is None else list(ids)
    user=[fid for fid in use if str(fid).startswith('USER_')]
    missing=[fid for fid in use if fid not in supported_ids() and str(fid) not in user]
    if missing:raise ValueError('这些因子没有执行公式，不能进入矩阵：'+'、'.join(missing))
    if not use:raise ValueError('因子组合不能为空')
    extra=set(extensions());cand=set(candidate_ids())
    legacy=[fid for fid in use if fid not in extra and fid not in cand and str(fid) not in user]
    added=[fid for fid in use if fid in extra]
    candidate=[fid for fid in use if fid in cand];columns={}
    if legacy:
        matrix=_legacy_features(panel,old,legacy)
        columns.update({fid:matrix[:,:,i] for i,fid in enumerate(legacy)})
    if added:
        matrix=features_subset(panel,old,added)
        columns.update({fid:matrix[:,:,i] for i,fid in enumerate(added)})
    if candidate:
        matrix=candidate_features(panel,old,candidate)
        columns.update({fid:matrix[:,:,i] for i,fid in enumerate(candidate)})
    if user:
        from .user_factors import evaluate_ids as _user_cols
        columns.update(_user_cols(panel,user))
    return np.stack([columns[fid] for fid in use],axis=2).astype('float32')


def predict_stock(x, old, y):
    from .factor_learning import fit_predict
    result=np.full(len(y),np.nan);trace=[]
    valid=np.isfinite(old).all(axis=1)&np.isfinite(y)
    for start in range(SPEC['start_index'],len(y),60):
        tr=np.arange(max(0,start-524),start-20);tr=tr[valid[tr]]
        inner=start-80;it=np.arange(max(0,inner-524),inner-20);it=it[valid[it]]
        iv=np.arange(inner,start-20);iv=iv[valid[iv]]
        test=np.arange(start,min(start+60,len(y)));test=test[np.isfinite(old[test]).all(axis=1)]
        if len(tr)<120 or not len(test):continue
        settings={'lr_l2':1.,'lr_lr':.3,'lr_epochs':400};losses=[]
        for l2 in (.1,1.,10.):
            if len(it)<120 or len(iv)<40:continue
            settings['lr_l2']=l2;p,_=fit_predict(x[it],(y[it]>0).astype(float),x[iv],'all',0,settings)
            losses.append(np.mean((p-(y[iv]>0))**2))
        settings['lr_l2']=(.1,1.,10.)[int(np.argmin(losses))] if losses else 1.
        result[test],_=fit_predict(x[tr],(y[tr]>0).astype(float),x[test],'all',0,settings)
        trace.append({'start':start,'last_maturity':int(tr.max()+20),'l2':settings['lr_l2']})
    return result,trace


def prepare(cfg,*,raw=None,cache_root=None,recipe=None,end=None):
    """One immutable local snapshot for all selected symbols; cross-section fixed at original33."""
    if not selected(cfg):return cfg
    from .factor_pool import validate, binding, packs
    pack=(cfg.get('_launch_plan') or {}).get('factor_combination',binding(cfg,cfg.get('active_profile','默认')))
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,127}',pack):raise ValueError('因子组合ID含非法路径字符')
    if recipe is None:validate(cfg,pack,running=True)
    elif recipe.get('id')!=pack:raise ValueError('批测因子定义与启动组合ID不符')
    if int(cfg.get('backtest',{}).get('main_horizon',20)) != 20:
        raise ValueError('r15_drop_002固定预测20交易日，不可与其他期限混用')
    extra={w['symbol'].upper() for w in cfg.get('watchlist',[])}-set(SPEC['reference_symbols'])
    if extra:raise ValueError('r15_drop_002尚未验证参考池外标的：'+'、'.join(sorted(extra)))
    from . import datastore,corporate_actions as ca
    from .indicators import add_indicators
    from .backtest import factor_matrix
    from .safeio import frame_fingerprint
    watch=SPEC['reference_symbols']
    if raw is None:raw={s:datastore.load_kline(s) for s in watch}
    else:
        missing=set(watch)-set(raw)
        if missing:raise ValueError('冻结参考行情缺失：'+'、'.join(sorted(missing)))
        raw={s:raw[s].copy(deep=True) for s in watch}
    if end is not None:
        end_day=pd.Timestamp(end).normalize()
        raw={s:f.loc[pd.to_datetime(f['date'])<=end_day].reset_index(drop=True) for s,f in raw.items()}
    if any(f is None or f.empty for f in raw.values()):raise ValueError('r15_drop_002需要完整33标的本地参考池，请先补齐行情；不会写空或借用其他因子组合')
    snapshot=(cfg.get('_launch_plan') or {}).get('factor_spec')
    if snapshot is not None and snapshot.get('id')!=pack:raise ValueError('因子组合快照ID与启动名单不同')
    definition=recipe if recipe is not None else snapshot if snapshot is not None else packs(cfg)[pack]
    spec_factors=list(definition['factors'])
    from .backtest import MAX_FACTORS
    if not 1<=len(spec_factors)<=MAX_FACTORS or len(set(spec_factors))!=len(spec_factors):raise ValueError('因子组合快照为空、超限或有重复成员')
    if definition.get('transform','原样')!='原样':raise ValueError('此因子处理方式尚未接入执行器')
    _user=[f for f in spec_factors if str(f).startswith('USER_')]
    missing=set(spec_factors)-set(supported_ids())-set(_user)
    if missing:raise ValueError('组合含未实现因子：'+'、'.join(sorted(missing)))
    stamp={'version':signature(),'pack':pack,'factors':spec_factors,'transform':definition.get('transform','原样'),'model':cfg['model'],'bars':{s:frame_fingerprint(f) for s,f in raw.items()},'ca':{s:ca.fingerprint(s) for s in watch},'end':str(pd.Timestamp(end).date()) if end is not None else None}
    key=hashlib.sha256(json.dumps(stamp,sort_keys=True,default=str).encode()).hexdigest()[:24]
    folder=(Path(cache_root) if cache_root is not None else DATA_DIR/'factor_runtime')/pack/key;marker=folder/'ready.json'
    if not marker.exists() or not all((folder/f'{s}.json').is_file() for s in watch):
        folder.mkdir(parents=True,exist_ok=True)
        dates=pd.DatetimeIndex(SPEC['reference_dates'])
        if end is not None:dates=dates[dates<=pd.Timestamp(end).normalize()]
        # Continue the original US trading calendar, rather than adding crypto/weekend-only rows.
        newer=sorted({pd.Timestamp(d) for d in raw[watch[0]].date if pd.Timestamp(d)>dates[-1]})
        dates=dates.append(pd.DatetimeIndex(newer));fields=('open','high','low','close','volume')+(('amount',) if all('amount' in raw[s] for s in watch) else ());panel={k:np.full((len(dates),len(watch)),np.nan) for k in fields};old=np.full((*panel['close'].shape,8),np.nan)
        for j,s in enumerate(watch):
            f=ca.apply_adjustments(raw[s].copy(),s);f['date']=pd.to_datetime(f.date);f=f.set_index('date').reindex(dates)
            for k in panel:panel[k][:,j]=f[k].to_numpy(float)
            old[:,j]=factor_matrix(add_indicators(f.rename_axis('date').reset_index(),cfg['model']))
        with np.errstate(all='ignore'):x=features(panel,old,spec_factors)
        close=panel['close'];y=np.full_like(close,np.nan);y[:-20]=close[20:]/close[:-20]-1
        for j,s in enumerate(watch):
            pr,trace=predict_stock(x[:,j],old[:,j],y[:,j]);atomic_write_text(folder/f'{s}.json',json.dumps({'dates':dates.strftime('%Y-%m-%d').tolist(),'prob':[float(v) if np.isfinite(v) else None for v in pr],'trace':trace}))
        atomic_write_text(marker,json.dumps(stamp,ensure_ascii=False,default=str))
    return {**cfg,'_factor_runtime':{'id':pack,'key':key,'directory':str(folder),'factors':spec_factors,'definition':signature()}}


def probabilities(cfg,sym,dates):
    prepared=cfg if cfg.get('_factor_runtime') else prepare(cfg)
    payload=json.loads((Path(prepared['_factor_runtime']['directory'])/f'{sym.upper()}.json').read_text(encoding='utf-8'))
    series=pd.Series(payload['prob'],index=pd.to_datetime(payload['dates']),dtype=float)
    return series.reindex(pd.to_datetime(dates)).to_numpy()
