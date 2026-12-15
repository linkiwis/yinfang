"""模型可信度（样本外回测）报告渲染：HTML + Markdown。"""
from __future__ import annotations

import html

LEVEL_COLOR = {"高": "#c0392b", "中": "#e67e22", "低": "#7f8c8d", "样本不足": "#999"}


def _esc(s):
    return html.escape(str(s))


def _pct(x, nd=1):
    return "—" if x is None else f"{x*100:.{nd}f}%"


def render_backtest_html(bt_all: dict, generated_at: str) -> str:
    pooled = bt_all["pooled"]
    syms = bt_all["symbols"]
    cfg = bt_all["btcfg"]
    color = LEVEL_COLOR.get(pooled.get("credibility_level"), "#666")

    head_cards = f"""
    <div class='cards'>
      <div class='card'><div class='cap'>整体模型可信度</div>
        <div class='big' style='color:{color}'>{pooled.get('credibility_level','—')}</div>
        <div class='dim'>基于 {pooled.get('n_points',0)} 个样本外检验点</div></div>
      <div class='card'><div class='cap'>规则模型方向命中率</div>
        <div class='big'>{_pct(pooled.get('rule_hit_rate'))}</div>
        <div class='dim'>95%置信下界 {_pct(pooled.get('rule_lo'))}，有效 {pooled.get('rule_n',0)} 点</div></div>
      <div class='card'><div class='cap'>机器学习命中率（逻辑回归）</div>
        <div class='big'>{_pct(pooled.get('ml_hit_rate'))}</div>
        <div class='dim'>逻辑回归(L2)，walk-forward 滚动训练</div></div>
      <div class='card'><div class='cap'>神经网络命中率（MLP）</div>
        <div class='big'>{_pct(pooled.get('nn_hit_rate'))}</div>
        <div class='dim'>8-12-6-1 全连接非线性；有效 {pooled.get('nn_n',0)} 点（冷启动门槛更高）</div></div>
      <div class='card'><div class='cap'>同期无脑做多胜率</div>
        <div class='big'>{_pct(pooled.get('base_up_rate'))}</div>
        <div class='dim'>跑赢该值才算有方向判断能力</div></div>
    </div>"""

    secs = []
    for sym, bt in syms.items():
        if "error" in bt:
            secs.append(f"<h2>{sym} 回测失败：{_esc(bt['error'])}</h2>")
            continue
        c = LEVEL_COLOR.get(bt["credibility"]["level"], "#666")
        rating_rows = "".join(
            f"<tr><td>{b['rating']}</td><td class='r'>{b['n']}</td>"
            f"<td class='r'>{_pct(b['win_rate'])}</td>"
            f"<td class='r'>{_pct(b['avg_ret'],2)}</td>"
            f"<td class='r'>{_pct(b['median_ret'],2)}</td></tr>"
            for b in bt.get("by_rating", []))
        calib_rows = "".join(
            f"<tr><td>{b['bucket']}</td><td class='r'>{b['n']}</td>"
            f"<td class='r'>{_pct(b['up_rate'])}</td>"
            f"<td class='r'>{_pct(b['avg_ret'],2)}</td></tr>"
            for b in bt.get("ml_calib", []))
        contrib = bt.get("ml_contrib", [])
        contrib_rows = "".join(
            f"<tr><td>{x['factor']}</td><td class='r' style='color:"
            f"{'#c0392b' if x['direction']=='利多' else '#1e8449'}'>"
            f"{x['weight']:+.3f}（{x['direction']}）</td></tr>" for x in contrib)
        lp = bt.get("latest_ml_prob", {})
        nnp = bt.get("latest_nn_prob", {})
        tsc = bt.get("test_score", {}) or {}
        tsl = tsc.get("logreg") or {}
        tsn = tsc.get("nn") or {}
        secs.append(f"""
<h2>{_esc(bt.get('name',sym))}（{sym}）
<span style='font-size:15px;color:{c}'>可信度 {bt['credibility']['level']} ｜
当下20日上涨概率：逻辑回归 {_pct(lp.get(str(cfg['main_horizon'])) or lp.get(cfg['main_horizon']))}，
神经网络 {_pct(nnp.get(str(cfg['main_horizon'])) or nnp.get(cfg['main_horizon']))}</span></h2>
<div class='grid2'>
<div><table class='kv'>
<tr><th>检验区间</th><td class='r'>{bt['span'][0]} ~ {bt['span'][1]}（{bt['n_points']} 点，每 {cfg['step']} 日一点）</td></tr>
<tr><th>规则命中率/下界</th><td class='r'>{_pct(bt['rule_hit_rate'])} / {_pct(bt['rule_lo'])}（{bt['rule_n']} 个非中性点）</td></tr>
<tr><th>逻辑回归命中率/下界</th><td class='r'>{_pct(bt['ml_hit_rate'])} / {_pct(bt['ml_lo'])}（{bt['ml_n']} 点）</td></tr>
<tr><th>神经网络命中率/下界</th><td class='r'>{_pct(bt.get('nn_hit_rate'))} / {_pct(bt.get('nn_lo'))}（{bt.get('nn_n',0)} 点）</td></tr>
<tr><th>样本外测试评分<br>(对数损失/Brier，越小越准)</th><td class='r'>逻辑 {tsl.get('logloss','—')}/{tsl.get('brier','—')}；神经网络 {tsn.get('logloss','—')}/{tsn.get('brier','—')}</td></tr>
<tr><th>无脑做多胜率</th><td class='r'>{_pct(bt['base_up_rate'])}</td></tr>
<tr><th>行情数据源</th><td class='r'>{_esc(bt.get('data_source','—'))}</td></tr>
</table>
<details open><summary><b>五档评级历史表现</b></summary>
<table class='fac'><tr><th>评级</th><th>样本</th><th>胜率</th><th>平均20日收益</th><th>中位数</th></tr>{rating_rows}</table></details>
<details><summary><b>ML 概率分桶校准</b></summary>
<table class='fac'><tr><th>ML 概率区间</th><th>样本</th><th>实际上涨比例</th><th>平均收益</th></tr>{calib_rows}</table></details>
<details><summary><b>ML 因子权重（标准化后）</b></summary>
<table class='fac'><tr><th>因子</th><th>权重/方向</th></tr>{contrib_rows}</table></details>
<div class='dim'>可信度判定依据：{'；'.join(_esc(x) for x in bt['credibility']['reasons'])}</div>
</div>
<div><img src='{sym}_bt.png' style='max-width:100%;border:1px solid #ddd;border-radius:6px'></div>
</div>""")

    return f"""<!DOCTYPE html><html lang='zh-CN'><head><meta charset='utf-8'>
<title>模型可信度与预测成功率回测 {generated_at}</title>
<style>
body{{font-family:'Microsoft YaHei',Arial,sans-serif;margin:0;background:#f5f6f8;color:#222;line-height:1.55}}
.wrap{{max-width:1080px;margin:0 auto;padding:24px}}
h1{{font-size:23px;margin:0 0 6px}} h2{{margin-top:26px;border-bottom:2px solid #ddd;padding-bottom:6px;font-size:18px}}
.dim{{color:#888;font-size:12px}}
table{{border-collapse:collapse;width:100%;background:#fff;margin:8px 0;font-size:13px}}
th,td{{border:1px solid #e3e5ea;padding:6px 8px;text-align:left}} th{{background:#f0f2f5}}
.r{{text-align:right}} .fac td:nth-child(2),.fac td:nth-child(3),.fac td:nth-child(4),.fac td:nth-child(5){{text-align:right}}
.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px;margin:14px 0}}
.card{{background:#fff;border:1px solid #e3e5ea;border-radius:8px;padding:12px}}
.cap{{color:#777;font-size:12.5px}} .big{{font-size:26px;font-weight:700;margin:4px 0}}
.grid2{{display:grid;grid-template-columns:1fr 1.15fr;gap:14px;align-items:start}}
.banner{{background:#fdecea;border:1px solid #f5c6cb;color:#8a1f11;padding:8px 14px;border-radius:6px;font-size:12.5px;margin:10px 0}}
.method{{background:#fff;border-left:4px solid #1f4e9c;padding:10px 14px;font-size:12.5px;border-radius:4px;margin:12px 0}}
summary{{cursor:pointer;margin:6px 0}}
</style></head><body><div class='wrap'>
<h1>预测模型可信度检验报告（Walk-Forward 样本外回测）</h1>
<div class='dim'>生成时间 {generated_at} ｜ 回测窗口 {cfg['years']} 年 ｜ 检验步长 {cfg['step']} 个交易日 ｜ 主预测周期 {cfg['main_horizon']} 个交易日 ｜ 特征：8 个技术因子 ｜ 机器学习：纯 numpy 逻辑回归 + 神经网络 MLP（ReLU/Adam/早停）</div>
<div class='banner'>重要提示：历史样本外表现不代表未来；当命中率未显著超过“无脑做多胜率”、或置信下界低于 50% 时，说明模型在该标的上方向优势不足，应降低参考权重。本报告不构成投资建议。</div>
{head_cards}
<img src='pooled_bt.png' style='max-width:100%;border:1px solid #ddd;border-radius:6px;margin:6px 0'>
<div class='method'><b>检验方法</b>：每个检验点只用当时已兑现的数据——规则模型用截至当日的行情评分；ML 模型只用当日之前的样本滚动训练后再预测当日方向，杜绝前视偏差。历史新闻无法回溯，故回测只检验技术面（历史情绪按中性处理）；新浪备源为未复权价格。神经网络为 8→12→6→1 两层隐藏层 MLP（ReLU+Adam+早停），与逻辑回归同特征同标签、walk-forward 滚动训练（每 10 个检验点重训一次、训练样本≥120 才启用，前期记为缺失）；对数损失/Brier 越小代表概率校准越准。累计收益曲线按相邻检验点间隔（每 5 个交易日调仓）拼接、无重叠复利，与买入持有完全可比。可信度等级：高=样本≥100 且规则命中≥56%、置信下界&gt;50%、ML≥55%；中=样本≥60 且规则或 ML≥53%、下界≥47%；低=样本≥40；其余为样本不足。<b>交易成本（E1）</b>：累计收益与五档评级收益均为扣费后净口径——事件驱动换手扣费（开/平各半个往返、反手 1 完整往返、同向不扣），买入持有只在起点扣一次开仓；期末不强制平仓（约偏乐观半个往返）。往返成本：普通股 8bp、宽基ETF 6bp、杠杆ETF 20bp、商品ETF 18bp、BTC 80bp；命中率/能力分不受成本影响。</div>
{''.join(secs)}
</div></body></html>"""


def render_backtest_markdown(bt_all: dict, generated_at: str) -> str:
    p = bt_all["pooled"]
    lines = ["# 预测模型可信度检验报告（Walk-Forward 样本外回测）", "",
             f"- 生成时间：{generated_at}",
             f"- 整体可信度：**{p.get('credibility_level')}**（{p.get('n_points')} 个检验点）",
             f"- 规则命中率：{_pct(p.get('rule_hit_rate'))}（下界 {_pct(p.get('rule_lo'))}）",
             f"- 逻辑回归命中率：{_pct(p.get('ml_hit_rate'))}；神经网络命中率：{_pct(p.get('nn_hit_rate'))}（{p.get('nn_n',0)} 点）；无脑做多胜率：{_pct(p.get('base_up_rate'))}",
             "", "> 历史样本外表现不代表未来，不构成投资建议。", ""]
    for sym, bt in bt_all["symbols"].items():
        if "error" in bt:
            lines += [f"## {sym} 回测失败：{bt['error']}", ""]
            continue
        lp = bt.get("latest_ml_prob", {})
        nnp = bt.get("latest_nn_prob", {})
        lines += [f"## {bt.get('name',sym)}（{sym}）— 可信度 {bt['credibility']['level']}",
                  f"- 区间 {bt['span'][0]} ~ {bt['span'][1]}，{bt['n_points']} 点",
                  f"- 规则命中 {_pct(bt['rule_hit_rate'])}（下界 {_pct(bt['rule_lo'])}），"
                  f"逻辑回归 {_pct(bt['ml_hit_rate'])}，神经网络 {_pct(bt.get('nn_hit_rate'))}（{bt.get('nn_n',0)} 点），基准做多胜率 {_pct(bt['base_up_rate'])}",
                  f"- 当下20日上涨概率：逻辑回归 {lp.get(20) or lp.get('20')}，神经网络 {nnp.get(20) or nnp.get('20')}",
                  "", "| 评级 | 样本 | 胜率 | 平均20日收益 | 中位数 |",
                  "|---|---:|---:|---:|---:|"]
        for b in bt.get("by_rating", []):
            lines.append(f"| {b['rating']} | {b['n']} | {_pct(b['win_rate'])} | "
                         f"{_pct(b['avg_ret'],2)} | {_pct(b['median_ret'],2)} |")
        lines.append("")
    return "\n".join(lines) + "\n"
