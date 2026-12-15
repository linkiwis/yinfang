"""Explicit D1 gray adapter. All writes go through the gray version fence."""
from __future__ import annotations

from copy import deepcopy
from html import escape
import numpy as np
import pandas as pd

from . import probability_calibration as cal
from . import sizing_daily, sizing_execution, sizing_ledger
from .kelly_sizing import _shrink_pb
from .sizing_methods import KELLY5_STOCK_CAP, KELLY_SHORT_CAP, LONG_COST, SHORT_COST
from .trading_cost import one_way_bps

POLICY = {'horizon': cal.HORIZON, 'fit_every_dates': cal.BLOCK, 'history_dates': cal.HISTORY,
          'min_training_dates': cal.MIN_DATES, 'min_group_dates': cal.GROUP_DATES,
          'min_group_records': cal.GROUP_ROWS, 'shrink_dates': cal.SHRINK_DATES,
          'local_prior_dates': cal.LOCAL_PRIOR_DATES, 'warehouse_probability': 'guarded',
          'warehouse_gates': [.70, .60], 'warehouse_warmup': 60,
          'direction': 'retain original direction or neutralize; never reverse',
          'consensus': 'original technical consensus sign; not a calibrated probability',
          'historical_pb': 'recomputed from strictly matured calibrated decision stream',
          'new_base_models_or_factors': False, 'forward_signals': 0}


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    return value


def direction_weight(direction, p_up, consensus, history_returns, gate):
    """Model5-style half Kelly with coherent calibrated direction, no abs reversal."""
    if not np.isfinite(p_up) or direction == 0:
        return 0.0
    q = p_up if direction > 0 else 1 - p_up
    if q < gate or direction * (p_up - .5) <= 0 or direction * (consensus - .5) <= 0:
        return 0.0
    rr = np.asarray(history_returns, float)
    rr = rr[np.isfinite(rr)]
    p, b, n = _shrink_pb(rr)
    if n < 15 or b <= 0:
        return 0.0
    base = max((b * p - (1 - p)) / b, 0.0) * .5
    weight = base * max(2 * (q - .5), 0.0)
    return min(weight, KELLY5_STOCK_CAP) if direction > 0 else -min(weight, KELLY_SHORT_CAP)


def targets(frames, watch, grid_rows, observations, gate):
    lookup = {s: g.set_index('frame_row') for s, g in observations.groupby('symbol')}
    output = np.zeros(grid_rows.shape)
    groups = sizing_execution._groups([sizing_daily._asset(s) for s in watch])
    arrays = {}
    for s in watch:
        fr = frames[s]
        p = np.full(len(fr), np.nan)
        d = np.zeros(len(fr), int)
        sub = lookup.get(s)
        if sub is not None:
            p[sub.index] = sub.guarded
            d[sub.index] = sub.cal_dir
        arrays[s] = (p, d, fr.fwd20.to_numpy(float), fr.consensus_p.to_numpy(float))
    for day, row in enumerate(grid_rows):
        for j, (s, t) in enumerate(zip(watch, row)):
            if t < 0:
                continue
            p, d, fwd, consensus = arrays[s]
            # Strict j + H < t maturity, including at refit boundaries.
            end = max(0, t - cal.HORIZON)
            hist = fwd[:end][d[:end] == d[t]] if d[t] else np.empty(0)
            rr = hist - LONG_COST if d[t] > 0 else -hist - SHORT_COST
            output[day, j] = direction_weight(d[t], p[t], consensus[t], rr, gate)
        output[day] = sizing_execution._limit_plan(output[day], groups)
    return output


def probability_summary(rows, grid_length):
    good = rows[(rows.maturity < grid_length - 1) & rows.y.notna()].copy()
    methods = ['raw', 'global_pava', 'grouped', 'guarded', 'prior', 'frequency']
    common = good[good[methods].notna().all(axis=1)].copy()
    if common.empty:
        raise ValueError('尚无校准后严格兑现的共同评估样本')
    summary = {m: cal.probability_metrics(common[m], common.y) for m in methods}
    high = common[(common.raw_dir != 0) & (np.where(common.raw_dir > 0, common.raw, 1 - common.raw) >= .7)]
    cohorts = {}
    for method in methods:
        q = np.where(high.raw_dir > 0, high[method], 1 - high[method])
        cohorts[method] = {'n': len(high), 'mean_q': float(np.mean(q)) if len(q) else None,
                           'actual_hit': float(np.mean(high.raw_dir * high.fwd20 > 0)) if len(q) else None}
    accepted = common[(common.cal_dir != 0) &
                      (np.where(common.cal_dir > 0, common.guarded, 1 - common.guarded) >= .7)]
    high_after = {'n': len(accepted),
                  'mean_q': float(np.where(accepted.cal_dir > 0, accepted.guarded, 1 - accepted.guarded).mean()) if len(accepted) else None,
                  'actual_hit': float((accepted.cal_dir * accepted.fwd20 > 0).mean()) if len(accepted) else None}
    directional = []
    for direction, group in high.groupby('raw_dir'):
        directional.append({'direction': int(direction), 'n': len(group),
                            'raw_q': float(np.where(group.raw_dir > 0, group.raw, 1 - group.raw).mean()),
                            'calibrated_q': float(np.where(group.raw_dir > 0, group.guarded, 1 - group.guarded).mean()),
                            'actual_hit': float((group.raw_dir * group.fwd20 > 0).mean())})
    # Paired 40-date circular blocks, keeping all same-day instruments together.
    by_date = common.assign(delta=(common.guarded - common.y) ** 2 - (common.raw - common.y) ** 2).groupby('index').delta.agg(['sum', 'count'])
    rng = np.random.default_rng(20261113)
    draws, n = [], len(by_date)
    values = by_date.to_numpy()
    if n >= 80:
        for _ in range(1000):
            ix = ((rng.integers(n, size=int(np.ceil(n / 40)))[:, None] + np.arange(40)) % n).ravel()[:n]
            total = values[ix].sum(axis=0)
            draws.append(total[0] / total[1])
    interval = list(np.quantile(draws, [.025, .975])) if draws else None
    grouped = []
    common['year'] = common.date.dt.year
    for kind in ('symbol', 'model', 'asset_group', 'fold', 'raw_dir', 'year'):
        for key, group in common.groupby(kind):
            for method in methods:
                m = cal.probability_metrics(group[method], group.y)
                grouped.append({'group_kind': kind, 'group': str(key), 'method': method,
                                **{k: v for k, v in m.items() if k != 'bins'}})
    return common, {'metrics': summary, 'raw_high_fixed_cohort': cohorts,
                    'raw_high_by_direction': directional,
                    'calibrated_high_q': high_after, 'brier_delta_block95': interval,
                    'first': str(common.date.min().date()), 'last': str(common.date.max().date()),
                    'evaluation_dates': common['index'].nunique(), 'strata': grouped}


def evaluate_universe(root, cfg, frames, name):
    from .gray_center import fence, put
    watch = list(frames)
    dates, records, trace = cal.walk_forward(frames)
    grid, row_indices, returns = sizing_ledger.align_frames(frames, watch)
    if not dates.equals(grid):
        raise ValueError('校准与仓控日期网格不一致')
    common, probability = probability_summary(records, len(grid))
    local = deepcopy(cfg)
    local['watchlist'] = [w for w in local['watchlist'] if w['symbol'] in watch]
    baseline = sizing_daily.run_daily_walkforward(local, frames, 1, methods=['kelly_conf5'], market=False)
    plans = {'raw_model5': baseline['targets']['kelly_conf5']}
    for gate in POLICY['warehouse_gates']:
        plans[f'd1_gate{int(round(gate * 100))}'] = targets(frames, watch, row_indices, records, gate)
    budget = np.maximum(plans['d1_gate60'], 0).sum(axis=1)
    available = row_indices >= 0
    uniform = available * np.divide(budget, available.sum(axis=1), out=np.zeros(len(grid)), where=available.sum(axis=1) > 0)[:, None]
    groups = sizing_execution._groups([sizing_daily._asset(s) for s in watch])
    plans['gate60_long_budget_uniform'] = np.array([sizing_execution._limit_plan(row, groups) for row in uniform])
    lo = int(trace[0]['start_index']) + POLICY['warehouse_warmup']
    if len(grid) - lo < 21:
        raise ValueError('校准后仓控共同评估不足20个完整区间')
    rates = np.array([one_way_bps(local, s) * 1e-4 for s in watch])
    metrics, yearly = {}, []
    for method, plan in plans.items():
        for scale in (1., 2.):
            nav, ledger, _, _ = sizing_ledger.settle(grid[lo:], row_indices[lo:], returns[lo:], plan[lo:], rates * scale)
            values = sizing_ledger.metrics(grid[lo:], nav, ledger, local.get('risk_free_rate_annual', .043))
            values.update({'average_long': float(ledger.long_weight.mean()), 'average_short': float(ledger.short_weight.mean()),
                           'cash_days': int(((ledger.long_weight + ledger.short_weight) < 1e-12).sum()),
                           'intervals': len(ledger), 'first': str(grid[lo].date()), 'last': str(grid[-1].date())})
            key = method if scale == 1 else method + '_cost2'
            metrics[key] = values
            ledger.to_csv(fence(root, f'data/d1/{name}/{key}_ledger.csv'), index=False)
            pd.DataFrame(plan, index=grid, columns=watch).to_csv(fence(root, f'data/d1/{name}/{method}_targets.csv')) if scale == 1 else None
            for year, group in ledger.groupby(pd.to_datetime(ledger.end_date).dt.year):
                dd = pd.DatetimeIndex([group.start_date.iloc[0], *group.end_date])
                nn = np.r_[1., np.cumprod(1 + group.net_return)]
                yearly.append({'method': key, 'year': int(year), **sizing_ledger.metrics(dd, nn, group, local.get('risk_free_rate_annual', .043))})
    records['date'] = records.date.dt.strftime('%Y-%m-%d')
    records.to_csv(fence(root, f'data/d1/{name}/probabilities.csv'), index=False)
    pd.DataFrame(probability['strata']).to_csv(fence(root, f'data/d1/{name}/strata.csv'), index=False)
    put(root, f'data/d1/{name}/training_trace.json', clean(trace))
    put(root, f'data/d1/{name}/yearly.json', clean(yearly))
    # Explicit fold coverage; the last partial block is never described as a full 60-day test.
    probability['folds'] = [{'fold': int(k), 'evaluated_dates': g['index'].nunique(), 'n': len(g),
                              'complete_60_dates': g['index'].nunique() == 60} for k, g in common.groupby('fold')]
    latest = records[records['index'] == records['index'].max()].to_dict('records')
    return clean({'symbols': watch, 'probability': probability, 'methods': metrics, 'latest': latest})


def evaluate(root, cfg, frames):
    from .gray_center import fence, put
    if int(cfg.get('backtest', {}).get('main_horizon', 20)) != cal.HORIZON:
        raise ValueError('D1当前只接受20日期限；其他期限须另建校准协议，不能混用标签')
    all_results = {}
    for name, subset in [('all', frames), ('no_MUU', {s: f for s, f in frames.items() if s != 'MUU'})]:
        fence(root, f'data/d1/{name}').mkdir(parents=True, exist_ok=True)
        all_results[name] = evaluate_universe(root, cfg, subset, name)
    result = {'kind': 'd1', 'signals': 0, 'policy': POLICY, 'universes': all_results}
    put(root, 'data/d1/results.json', result)
    put(root, 'data/d1/policy.json', POLICY)
    return result


def render(root, manifest, baseline):
    from .gray_center import write
    values = manifest['results']
    def table(headers, rows):
        return '<div class="scroll"><table><thead><tr>' + ''.join('<th>' + escape(h) + '</th>' for h in headers) + '</tr></thead><tbody>' + ''.join('<tr>' + ''.join('<td>' + escape(str(c)) + '</td>' for c in row) + '</tr>' for row in rows) + '</tbody></table></div>'
    def num(x, percent=False):
        return '—' if x is None else f'{x:.2%}' if percent else f'{x:.4f}'
    labels = {'raw': '原始分数/概率输出', 'global_pava': '原式合并PAVA对照', 'grouped': 'D1分组收缩校准',
              'guarded': 'D1局部证据收缩（本版仓控采用）',
              'prior': '当时类型历史频率', 'frequency': '当时单商品历史频率'}
    method_labels = {'raw_model5': '原模型5', 'd1_gate70': 'D1＋原70%门槛', 'd1_gate60': 'D1＋固定60%试验门槛',
                     'gate60_long_budget_uniform': '与60%版同总多头预算均摊'}
    body = '<h1>D1 · 概率校准灰度验证</h1><p>' + escape(manifest['name']) + ' / ' + escape(manifest['version_id']) + '</p>'
    body += '<p>仅使用本版冻结真实预测；原始分数与校准概率分列。旧best选模保留；校准反向时观望，未自动反手。历史按时间向前评估，真实前瞻信号0条，未改正式策略。</p>'
    if 'universes' in values:
        primary = values['universes']['all']
        pm = primary['probability']['metrics']
        selected = 'guarded' if 'guarded' in pm else 'grouped'
        if pm[selected]['brier'] > min(pm['global_pava']['brier'], pm['prior']['brier']):
            body += '<p class="verdict">本轮结论：分组校准降低了原始概率误差，但没有超过简单合并PAVA或类型频率对照，不能认定复杂方法更好。</p>'
        if primary['methods']['d1_gate60']['ann'] < primary['methods']['raw_model5']['ann']:
            body += '<p class="verdict">仓控结果：固定60%试验门槛的年化低于原模型5；本版保留研究，不替换正式仓控，也不按结果继续调门槛追收益。</p>'
    if 'universes' not in values:
        body += '<p>尚未运行，请在研究版本管理中运行本版；当前没有校准成绩。</p>'
    for universe, result in values.get('universes', {}).items():
        p = result['probability']
        body += '<h2>' + ('全部参与商品' if universe == 'all' else '去MUU，重新拟合校准并重算仓控') + '</h2>'
        body += '<p>概率评估：' + p['first'] + '～' + p['last'] + '；每次拟合只用此前已严格兑现标签，冻结60交易日期；最后不足60日的分块单独标明。</p>'
        body += table(['方法', '共同记录', '概率误差Brier↓', '对数误差↓', '十档校准差↓', '上涨区分AUC'],
                      [[labels[k], m['n'], num(m['brier']), num(m['logloss']), num(m['ece10'], True), num(m['auc'])] for k, m in p['metrics'].items()])
        body += '<p class="note">表下解释：三种误差越小越好；AUC约0.5表示没有明显方向区分。所有方法使用同一批兑现记录；20日结果重叠，同日商品相关，行数不等于独立试验次数。概率更诚实不等于预测更准确或收益更高。</p>'
        cohort = p['raw_high_fixed_cohort']
        body += table(['固定原高把握队列', '记录数', '平均方向把握', '同队列实际命中'],
                      [[labels[k], m['n'], num(m['mean_q'], True), num(m['actual_hit'], True)] for k, m in cohort.items()])
        body += '<p class="note">表下解释：始终按原始方向把握≥70%筛选同一队列，避免校准后高概率记录减少就声称问题治愈。做多把握=P↑，做空=1−P↑；实际命中仍按原方向兑现。校准后的新高把握队列统计另存JSON，不能混换分母。</p>'
        body += table(['原高把握队列的方向', '记录数', '原始平均把握', 'D1平均把握', '实际方向命中'],
                      [['做多' if r['direction'] > 0 else '做空', r['n'], num(r['raw_q'], True),
                            num(r['calibrated_q'], True), num(r['actual_hit'], True)] for r in p.get('raw_high_by_direction', [])])
        body += '<p class="note">表下解释：分别查看多空偏差，避免两侧相反误差在汇总时互相抵消；队列仍按原始方向筛选。</p>'
        body += table(['仓控规则', '净年化', '超额夏普', '卡玛', '最大回撤', '平均多头', '空仓区间'],
                      [[method_labels.get(k.removesuffix('_cost2'), k) + ('／双倍费用' if k.endswith('_cost2') else ''),
                        num(m['ann'], True), num(m['sharpe']), num(m['calmar']), num(m['dd'], True), num(m['average_long'], True), m['cash_days']]
                       for k, m in result['methods'].items()])
        first = result['methods']['raw_model5']
        body += '<p class="note">表下解释：共同仓控窗口' + first['first'] + '～' + first['last'] + '，所有规则同日从现金开始，次日收盘成交并扣费用；现金收益0，超额夏普基准取冻结配置。校准先积累60日历史再比较，空仓日照计。70%是原门槛敏感度，60%是事先固定的试验规则，未按收益寻找最佳门槛；两者都重建校准决策历史p/b，保留原技术共识的方向过滤。均摊只匹配总多头预算，风险及空头不相同。空头缺真实借券约束；不能当可执行承诺。逐年、费用翻倍和逐笔账本见数据目录。</p>'
        if universe == 'all':
            body += '<h2>最新商品逐项对照</h2>'
            body += table(['商品', '原best', '原始P↑', 'D1校准P↑', '原方向', '校准后方向', '校准来源'],
                          [[r['symbol'], r['model'], num(r['raw'], True), num(r.get('guarded', r['grouped']), True),
                            {1: '做多', -1: '做空', 0: '观望'}[r['raw_dir']],
                            {1: '做多', -1: '做空', 0: '观望'}[r['cal_dir']],
                            {'asset_and_model': '同类型＋来源模型', 'asset_type': '同类型回退', 'global_fallback': '全体收缩回退',
                             'insufficient_history': '历史不足，未校准'}[r['calibration_level']]] for r in result['latest']])
            body += '<p class="note">表下解释：P↑始终表示20日期限上涨概率，低于50%偏空；原始输出可能只是技术分数映射。局部证据版按当前概率所在PAVA块的历史日期数向全体历史基率收缩，固定先验400日期，不是硬设概率上限，也不把日期数当独立样本量。校准方向仅保留或拒绝原方向，不按此表直接决定最终仓位。当前尾部尚未兑现，不能拿来计算命中率。历史不足显示—，不拿原始分数冒充已校准。</p>'
    body += '<p><a href="data/d1/results.json">完整结果JSON</a> · <a href="data/d1/all/probabilities.csv">逐日原始/校准概率CSV</a> · <a href="data/d1/all/training_trace.json">拟合时点与兑现证明</a></p>'
    body += '<p><a href="../gray_index.html">返回灰度中心</a> · <a href="../../../reports/latest.html">返回正式报告</a></p>'
    html = '<!doctype html><html lang="zh"><meta charset="utf-8"><title>D1概率校准灰度验证</title><style>body{font:15px system-ui;line-height:1.8;background:#e9eef4;color:#25374b;max-width:1320px;margin:30px auto;padding:0 20px}h1,h2{color:#155879}table{border-collapse:collapse;width:100%;background:white}th,td{padding:9px;border-bottom:1px solid #d6e0e9;text-align:left;white-space:nowrap}th{background:#d9e8f0}.scroll{overflow:auto}.note{font-size:13px;color:#465c70;margin-bottom:28px}a{color:#146a84}</style>' + body + '</html>'
    for name in ('index.html', 'performance.html', 'backtest.html'):
        write(root, name, html)
