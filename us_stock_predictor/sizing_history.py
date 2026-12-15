"""Warehouse history aligned to next-close execution, without changing predictors.

Labels belong to signal t: enter at t+1 close, exit at t+21 close. The label is
therefore usable only at t+21. Transaction-cost estimates follow config; short
history retains the old cost floor until real borrow data is available.
"""
import numpy as np
from .trading_cost import one_way_bps
from .sizing_methods import SHORT_COST

POLICY='execution20-v1'


def prepare_frame(frame,cfg,symbol):
    result=frame.copy(deep=True);step=frame['step_ret'].to_numpy(float);n=len(step)
    forward=np.full(n,np.nan)
    if n>20:
        windows=np.lib.stride_tricks.sliding_window_view(step[1:],20)
        valid=np.isfinite(windows).all(axis=1)&(windows>=-1).all(axis=1)
        values=np.full(len(windows),np.nan)
        values[valid]=np.prod(1+windows[valid],axis=1)-1
        forward[:len(values)]=values
    result['execution_fwd20']=forward
    result['execution_long_cost']=2*one_way_bps(cfg,symbol)*1e-4
    result['execution_short_cost']=max(SHORT_COST,2*one_way_bps(cfg,symbol)*1e-4)
    return result


def prepare_frames(frames,cfg):
    return {symbol:prepare_frame(frame,cfg,symbol) for symbol,frame in frames.items()}
