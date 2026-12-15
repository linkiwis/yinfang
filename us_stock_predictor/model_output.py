"""把同一日度底稿的模型输出交给报告，禁止在展示侧重新拟合另一套模型。

prob20 保留旧字段名以兼容存量页面；output_kind/probability_verified 明确其证据状态。
评分落在0～1不能证明它已是校准的上涨概率。
"""
from __future__ import annotations
import math
from .kelly_sizing import _col
from .predictor import rating_of

# 固定公式/温度映射/投票占比，未拟合可兑现的概率分布。
SCORE_MODELS = frozenset(('rule','momentum','meanrev','ensemble','ada','svm',
                          'donchian','gbrt','kalman','ridge','perceptron','pcr','trendconf'))
OUTPUT_VERSION = 'daily-output-v1'


def predictions_from_daily(row, model_ids, *, expected_date, cfg=None, catalog=None):
    """只读本次scope内的日度末点；不联网、不训练、不补用周度/短历史预测。"""
    if row is None:
        raise ValueError('本次缺少日度模型底稿，请重新运行，不拼接其他日期的预测')
    date = str(row.get('date', ''))[:10]
    if not date or date != str(expected_date)[:10]:
        raise ValueError(f'模型底稿日期{date or "缺失"}与行情日期{expected_date}不同，停止拼接')
    if int(((cfg or {}).get('backtest') or {}).get('main_horizon',20)) != 20:
        raise ValueError('当前日度模型与仓控只支持20交易日；60日研究结果不能混入')
    if catalog is None:
        from .model_registry import catalog as get_catalog
        catalog = get_catalog()
    result = {}
    factor_id = ((cfg or {}).get('_factor_runtime') or {}).get('id')
    for mid in model_ids:
        column = 'rule_score' if mid == 'rule' else _col(mid)+'_prob'
        value = row.get(column)
        if value is None:
            continue
        probability = float(value) / (100 if mid == 'rule' else 1)
        if not math.isfinite(probability):
            continue  # 缺失可观测；不得临时调用另一套训练器补概率。
        if not 0 <= probability <= 1:
            raise ValueError(f'{mid}日度输出不在0～1范围')
        direction = row.get(_col(mid)+'_dir')
        if direction is None or not math.isfinite(float(direction)) or float(direction) not in (-1,0,1):
            raise ValueError(f'{mid}缺少有效日度方向，不从页面评级反推方向')
        meta = catalog.get(mid,{})
        name = meta.get('name',mid)
        kind = 'direction_score' if mid in SCORE_MODELS else 'model_probability_estimate'
        label = '方向信号分' if kind == 'direction_score' else '未经校准的上涨概率估计'
        number = f'{probability*100:.1f}/100' if kind == 'direction_score' else f'{probability*100:.1f}%'
        reason = f'{name}20交易日{label} {number}；数值大小不等于已验证的预测正确率。'
        if mid == 'logreg' and factor_id:
            applied = row.get('factor_applied')
            # Older frames may not expose coverage. Never claim all rows used a new pack.
            if applied is not None and not bool(applied):
                reason += f' 因子组合{factor_id}本日未覆盖，保留原8因子分支。'
            else:
                reason += f' 当前因子组合：{factor_id}；具体覆盖以日度底稿为准。'
        score = round(probability*100,1)
        result[mid] = {'model_id':mid,'model_name':name,'prob20':round(probability,4),
                       'score':score,'direction':int(direction),'rating':rating_of(score),'reasons':[reason],
                       'signal_date':date,'horizon':20,'output_kind':kind,'probability_verified':False,
                       'output_source':OUTPUT_VERSION}
    return result
