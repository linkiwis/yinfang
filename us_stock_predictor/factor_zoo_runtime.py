"""Static extensions for the first top100's tested definitions.

These formulas reproduce this project's frozen research adapters, including
their documented simplifications; they do not claim original-library identity.
No formula text is evaluated and no historical values/predictions are loaded.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from . import factor_operators as op
from . import factor_zoo_c13 as c13

IDS=('alpha101_004','alpha101_023','finta_macd_hist','cdl_tristar','path_under_90','qlib158_klow2','qlib158_rsqr5')+c13.IDS


def supported_ids():
    return list(IDS)


def _shift(x,n):
    result=np.full(x.shape,np.nan)
    if n<len(x):result[n:]=x[:-n]
    return result


def _compute(panel,fid):
    o,h,l,c=(np.asarray(panel[k],float) for k in ('open','high','low','close'))
    if fid in c13.IDS:
        # C 级候选（2026-11-17 接线）：逐式平移研究层适配器，数值另有一致性测试。
        return c13._compute(panel,fid)
    if fid=='alpha101_004':return -op.ts_rank(op.cs_rank(l),9)
    if fid=='alpha101_023':
        # Tested adapter's exact operation order and NaN-comparison behavior.
        # Research slices columns with advanced indexing (Fortran layout).
        # Contiguous time windows preserve its sum rounding at the strict < gate.
        h=np.asfortranarray(h)
        return np.where((op.ts_sum(h,20)/20.0)<h,-op.delta(h,2),0.0)
    if fid=='finta_macd_hist':
        d=pd.DataFrame(c);m=d.ewm(span=12,adjust=True,ignore_na=False).mean()-d.ewm(span=26,adjust=True,ignore_na=False).mean()
        return ((m-m.ewm(span=9,adjust=True,ignore_na=False).mean())/d.replace(0,np.nan)).replace([np.inf,-np.inf],np.nan).to_numpy()
    if fid=='cdl_tristar':
        def doji(offset):
            oo,hh,ll,cc=(a if offset==0 else _shift(a,offset) for a in (o,h,l,c))
            rng=hh-ll
            return (rng>0)&(np.abs(cc-oo)<=.1*rng)
        # Simplified three-doji definition, not full TA-Lib pattern semantics.
        return np.where(doji(2)&doji(1)&doji(0),100.,0.)
    if fid=='path_under_90':
        ma=pd.DataFrame(c).rolling(90,min_periods=2).mean().to_numpy()
        return pd.DataFrame((c<ma).astype(float)).rolling(90,min_periods=2).mean().to_numpy()
    if fid=='qlib158_klow2':
        # The tested adapter parses klow2 as klow/2; denominator is OPEN.
        return op.safe_div(np.minimum(o,c)-l,o)
    if fid=='qlib158_rsqr5':return op.ts_rsquare(c,5)
    raise ValueError('这些因子没有执行公式，不能进入矩阵：'+str(fid))


def features_subset(panel,old,ids):
    """Only calculate requested extension IDs, ordered date×asset×factor float32."""
    ids=list(ids)
    missing=[fid for fid in ids if fid not in IDS]
    if missing:raise ValueError('这些因子没有执行公式，不能进入矩阵：'+'、'.join(missing))
    shape=np.asarray(panel['close']).shape
    if len(shape)!=2 or any(np.asarray(panel[k]).shape!=shape for k in ('open','high','low','volume')):
        raise ValueError('因子面板必须为相同形状的日期×标的二维矩阵')
    if not ids:return np.empty((*shape,0),dtype='float32')
    return np.stack([_compute(panel,fid) for fid in ids],axis=2).astype('float32')


features=features_subset
