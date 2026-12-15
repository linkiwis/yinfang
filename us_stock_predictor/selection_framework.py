"""Executable coarse replacement for the selection/consensus/sizing interface.

Does not train or calibrate a predictor. Admission is a historical screen, not a
claim of statistical significance. Used by the explicit framework_v2 gray adapter.
"""
import numpy as np
import pandas as pd
from .kelly_sizing import _col

POLICY={'id':'framework_v2','horizon':20,'prediction_maturity':20,'execution_maturity':21,
        'history':252,'minimum_pairs':126,'minimum_block_pairs':20,'minimum_skill':.02,
        'minimum_improving_blocks':2,'maximum_mean_bias':.10,
        'probability_candidates':['logreg','nn','nb','knn','lda','rda'],
        'consensus':'only eligible base predictors once; no derived ensemble duplicate',
        'no_eligible':'no model, neutral direction, zero sizing; no forced winner',
        'qualification':'historical screen only, not validated calibration or blind confirmation'}


def qualified_frame(source,ids,cfg,symbol):
    frame=source.copy();n=len(frame);forward=frame.fwd20.to_numpy(float)
    truth=np.where(np.isfinite(forward),(forward>0).astype(float),np.nan)
    # Baseline prediction at origin j could only use outcomes known before j.
    history=pd.Series(truth);count=history.rolling(252,min_periods=1).count().shift(21)
    base=((history.rolling(252,min_periods=1).sum().shift(21)+1)/(count+2)).fillna(.5).to_numpy()
    candidates=[m for m in POLICY['probability_candidates'] if m in ids and _col(m)+'_prob' in frame]
    probs={m:frame[_col(m)+'_prob'].to_numpy(float) for m in candidates}
    best=np.full(n,'',dtype=object);bp=np.full(n,np.nan);bd=np.zeros(n,int);mean=np.full(n,.5);scores=np.full(n,np.nan);counts=np.zeros(n,int);audit=[]
    for i in range(n):
        stop=max(0,i-20+1);start=max(0,stop-252);eligible=[]
        for mid in candidates:
            if not np.isfinite(probs[mid][i]) or not 0<=probs[mid][i]<=1:continue
            p=probs[mid][start:stop];y=truth[start:stop];b=base[start:stop]
            mask=np.isfinite(p)&(p>=0)&(p<=1)&np.isfinite(y);nn=int(mask.sum())
            if nn<POLICY['minimum_pairs']:continue
            loss=float(np.mean((p[mask]-y[mask])**2));reference=min(float(np.mean((b[mask]-y[mask])**2)),.25)
            blocks=0
            for chunk in np.array_split(np.arange(len(p)),3):
                mm=mask[chunk]
                if mm.sum()>=POLICY['minimum_block_pairs']:
                    pp,yy,bb=p[chunk][mm],y[chunk][mm],b[chunk][mm]
                    blocks+=int(np.mean((pp-yy)**2)<min(np.mean((bb-yy)**2),.25))
            bias=float(np.mean(p[mask]-y[mask]));skill=1-loss/reference if reference>1e-12 else -np.inf
            if skill>=POLICY['minimum_skill'] and blocks>=POLICY['minimum_improving_blocks'] and abs(bias)<=POLICY['maximum_mean_bias']:
                eligible.append((mid,loss,skill,nn))
        counts[i]=len(eligible)
        if eligible:
            mid,loss,skill,nn=min(eligible,key=lambda x:x[1]);best[i]=mid;bp[i]=probs[mid][i]
            bd[i]=int(frame[_col(mid)+'_dir'].iloc[i]);mean[i]=float(np.mean([probs[m][i] for m,_,_,_ in eligible]));scores[i]=skill
        audit.append({'symbol':symbol,'date':str(frame.date.iloc[i])[:10],'eligible':','.join(t[0] for t in eligible),
                      'chosen':best[i],'eligible_count':len(eligible),'skill':float(scores[i]) if np.isfinite(scores[i]) else None,
                      'state':'historically_qualified' if eligible else 'abstain','evidence':'not independent confirmation'})
    frame['best']=best;frame['best_prob']=bp;frame['best_dir']=bd;frame['best_decay']=np.nan
    frame['consensus_p']=mean;frame['eligible_count']=counts;frame['framework_policy']='framework_v2'
    from .sizing_history import prepare_frame
    frame=prepare_frame(frame,cfg,symbol)
    return frame,pd.DataFrame(audit)
