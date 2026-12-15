# -*- coding: utf-8 -*-
"""仓控模型总表现：risk / risk_live / risk_credit 三页渲染。"""
from __future__ import annotations
from colorsys import hsv_to_rgb
from html import escape
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from . import charting  # noqa: F401  # 导入即统一配置 matplotlib 中文字体（曲线标题/图例）
from .performance_report import tab_bar
from .sizing_methods import (SIZING_METHODS, default_method,
                              CONF_MIN, CONF_MID_GATE, KELLY_STOCK_CAP, KELLY_SHORT_CAP)
from .daily_best import current_best
from .sizing_ledger import RISK_LOOKBACK, WINDOWS
from .sizing_validation import COMPARATORS
from .sizing_daily import _ctx_day, SNAP_MIN_N
from .sizing_tracker import (HOLD_D as TRACKING_DAYS, SIZING_MODEL,
                             EXECUTION_POLICY, VERIFICATION_POLICY)
from .predictor import RATING_BANDS
from .model_registry import spec
from pathlib import Path

_POSITION_STATUS = {
    "建议": ("给出多头仓位", "positive"), "建议做空": ("给出空头仓位", "negative"),
    "无正期望": ("模型未给仓位", "neutral"), "做空无优势": ("模型未给仓位", "neutral"),
    "样本不足": ("样本不足", "warning"), "低换手调整": ("与模型5目标不同", "info"),
    "暂缓建仓": ("暂缓建仓", "warning"), "沿用持仓": ("沿用持仓", "info"),
    "维持空仓": ("维持空仓", "neutral"),
}

_MODEL_COLORS = dict(zip(SIZING_METHODS, ("#146b54", "#2e6da4", "#7d3c98", "#9b601f", "#117a8b",
                                       "#a93226", "#3d812f", "#52617c", "#b02e70")))
_COMPARE_COLORS = {"best": "#c08a2e", "bh": "#8a949e", "bh_risk": "#497681"}


def _model_color(sid):
    if sid in _MODEL_COLORS:
        return _MODEL_COLORS[sid]
    index = list(SIZING_METHODS).index(sid)
    rgb = hsv_to_rgb(index * .618034 % 1, .72, .73)
    return "#" + "".join(f"{round(value * 255):02x}" for value in rgb)


def _tag(label, tone="neutral"):
    return f"<span class='report-tag tag-{tone}'>{escape(label)}</span>"


def _gate_cell(value, passed):
    if passed is None:
        return f"{value} {_tag('不适用')}"
    return f"{value} " + (_tag("通过", "positive") if passed else _tag("未通过", "negative"))


def _rating_note():
    bands = []
    for i, (lower, name) in enumerate(RATING_BANDS):
        rule = f"P ≥ {lower}%" if i == 0 else f"{lower}% ≤ P < {RATING_BANDS[i - 1][0]}%"
        bands.append(f"{name}（{escape(rule)}）")
    return ("<div class='note'><b>纯技术评级</b>　P 为上涨概率。" + "、".join(bands)
            + "。评级随预测概率变化，仓位以「建议仓位」为准。</div>")


def _curve_fig(wf: dict, only_sid=None):
    """构造净值曲线图：only_sid=None 画全部方法（总图），否则只画该方法＋两基准。"""
    fig, ax = plt.subplots(figsize=(10.5, 4.9), dpi=110)
    x = range(wf["weeks"])
    if only_sid is None:
        for sid in wf["sizing_ids"]:
            ax.plot(x, wf["curves"][sid], color=_model_color(sid), lw=2.1,
                    label=wf["names"][sid])
    else:
        ax.plot(x, wf["curves"][only_sid], color=_model_color(only_sid), lw=2.4,
                label=wf["names"][only_sid])
        base = SIZING_METHODS[only_sid].get("base_method")
        if base in wf["curves"]:
            ax.plot(x, wf["curves"][base], color=_model_color(base), lw=1.4, ls="--",
                    label=wf["names"][base] + "（对照）")
    ax.plot(x, wf["curves"]["best"], color=_COMPARE_COLORS["best"], lw=1.4, ls="--",
            label="best等权(基准)")
    ax.plot(x, wf["curves"]["bh"], color=_COMPARE_COLORS["bh"], lw=1.4, ls=":",
            label=wf["names"]["bh"])
    if "bh_risk" in wf["curves"] and only_sid in (None, "kelly_conf5"):
        ax.plot(x, wf["curves"]["bh_risk"], color=_COMPARE_COLORS["bh_risk"], lw=1.4, ls="-.",
                label=wf["names"]["bh_risk"])
    if only_sid == "kelly_conf5":
        for sid, color in (("spy", "#bd6064"), ("kelly_equal", "#646ca2")):
            if sid in wf["curves"]:
                ax.plot(x, wf["curves"][sid], color=color, lw=1.4, ls="--", label=wf["names"][sid])
    ax.axhline(1.0, color="#a8b3bd", lw=0.9, ls="--")
    unit = "交易日" if wf.get("period") == "daily" else "周"
    title = "仓控模型净值总览" if only_sid is None else f"{wf['names'][only_sid]}净值曲线"
    ax.set_title(title, fontsize=12)
    ax.set_ylabel("累计净值（起点 1.00）")
    ax.set_xlabel(unit)
    if wf.get("dates") and len(wf["dates"]) == len(x):
        ticks = np.linspace(0, len(x) - 1, min(5, len(x)), dtype=int)
        ax.set_xticks(ticks, [wf["dates"][i] for i in ticks])
    ax.legend(loc="upper left", fontsize=9.5, framealpha=.9, ncol=2)
    ax.grid(alpha=.2)
    fig.tight_layout()
    return fig


def plot_sizing_curves(wf: dict, path: Path):
    """总图（全部方法）存 path；并为每个方法生成单图 sizing_curve_{sid}.png。
    返回单图路径列表（供 manifest 登记）。"""
    fig = _curve_fig(wf)
    fig.savefig(path); plt.close(fig)
    single_paths = []
    for sid in wf["sizing_ids"]:
        sp = path.parent / f"sizing_curve_{sid}.png"
        f2 = _curve_fig(wf, only_sid=sid)
        f2.savefig(sp); plt.close(f2)
        single_paths.append(sp)
    return single_paths


_CSS = """
body{margin:0;background:#f4f3ee;color:#1a1b1c;font-family:'Segoe UI','Microsoft YaHei',Arial,sans-serif}
.wrap{max-width:1180px;margin:0 auto;padding:18px 20px 60px}
h1{font-size:21px;margin:6px 0 10px}
h3{font-size:16px}
.refreshbar{font-size:12px;color:#555;background:#fff;border:1px solid #e3e7ee;border-radius:8px;padding:8px 12px;margin-bottom:12px}
table.grid{border-collapse:collapse;width:100%;background:#fff;font-size:12.5px;font-variant-numeric:tabular-nums}
table.grid th,table.grid td{border:1px solid #e0e8f0;padding:7px 9px;text-align:center}
table.grid th{background:#edf3fa;color:#263d54}
table.grid tr:nth-child(odd) td{background:#f8fafd}
.tablewrap{overflow-x:auto}
table.grid td.compare-logic{text-align:left;min-width:310px;line-height:1.55;vertical-align:top}
.logic-item+.logic-item{margin-top:5px}
.logic-item b{margin-right:6px;color:#243d52}
.position-weight{white-space:nowrap}
.position-help p{margin:0}
.position-help p+p{margin-top:6px}
.report-tag{display:inline-block;white-space:nowrap;border-radius:4px;padding:1px 5px;font-size:11px;font-weight:650}
.tag-positive{background:#e4f4ed;color:#146547}.tag-negative{background:#faeae8;color:#a33328}
.tag-warning{background:#f9edda;color:#83530d}.tag-info{background:#e4eef9;color:#245984}
.tag-neutral{background:#edf0f3;color:#4c5a68}
.return-positive{color:#146547}.return-negative{color:#a33328}.return-neutral,.return-missing{color:#526170}
.return-positive,.return-negative,.return-neutral,.return-missing{white-space:nowrap}
.label-group{margin-top:4px}
.metric-name{font-size:12px;color:#526170}
.metric-value{font-size:25px;font-weight:700;margin:4px 0}
.risk-curve{width:100%;max-width:1080px;border:1px solid #e3e7ee;border-radius:8px;background:#fff}
.curve-toggles{display:flex;flex-wrap:wrap;gap:5px 14px;margin:8px 0;font-size:12px}
.curve-toggles label{border-left:4px solid;padding-left:5px}
.note{background:#fff;border:1px solid #e3e7ee;border-radius:8px;padding:10px 14px;font-size:12.5px;color:#444;line-height:1.6;margin:10px 0}
.ok{background:#f1f8f3;border:1px solid #cfe6d6;border-radius:8px;padding:9px 13px;font-size:12.5px;line-height:1.7;margin:9px 0}
.cards{display:flex;gap:10px;flex-wrap:wrap}
.card{flex:1 1 200px;background:#fff;border:1px solid #e3e7ee;border-radius:10px;padding:12px 14px}
"""


def _position_label(weight):
    if weight == 0:
        return "空仓 0.0%"
    side = "多头" if weight > 0 else "空头"
    magnitude = f"{abs(weight):.1%}"
    if magnitude == "0.0%":
        return f"{side}（不足 0.1%）"
    sign = "+" if weight > 0 else "−"
    return f"{side} {sign}{magnitude}"


def _position_table_from_snap(wf, sid, consensus=None):
    """表①【仓控模型 sid 专属】：该模型在最新交易日的“末点快照”（wf['snaps'][sid]）。

    与该模型表②（分窗口累计）、表③（单模型净值曲线）是同一次日度推演的三种呈现：
    表①当日快照 / 表②区间累计 / 表③全程曲线，模型、方向、概率、仓位口径完全一致。
    """
    if sid == "risk_budget8":
        return _model8_position_table(wf)
    snap = (wf.get("snaps") or {}).get(sid) or {}
    watch = wf["watch"]
    meta = SIZING_METHODS.get(sid, {})
    low_turnover = bool(meta.get("base_method"))
    is_conf = sid.startswith("kelly_conf")
    consensus = consensus or {}
    rows = []
    for sym in watch:
        v = snap.get(sym)
        if not v:
            continue
        pc = f"{v['p']*100:.0f}%" if v.get("p") is not None else "—"
        bc = f"{v['b']:.2f}" if v.get("b") is not None else "—"
        status = v["status"]
        display_status, tone = _POSITION_STATUS.get(status, (status, "neutral"))
        rt = v.get("rating")
        mcell = _mname(v["model"]) + (f"（{rt}）" if rt else "")
        f = v["f"]
        weight_tone = "positive" if f > 0 else ("negative" if f < 0 else "neutral")
        rawt = (f" title='组合折减前 {v['raw']*100:.1f}%'"
                if v.get("raw") is not None else "")
        if "base_target" in v:
            rawt = f" title='模型5同日目标 {v['base_target']:.2%}'"
        # ---- 方向 / 方向概率 / 方向坚定度 / 全模型共识：四道透明门（为何给仓/被卡一目了然）----
        D = int(v.get("dir", 0) or 0)
        P = float(v.get("prob") if v.get("prob") is not None else 0.5)
        if D > 0:
            dcell = _tag("看多", "positive")
        elif D < 0:
            dcell = _tag("看空", "negative")
        else:
            dcell = _tag("中性")
        q = P if D > 0 else 1.0 - P
        conv = abs(q - 0.5) * 2.0
        if D == 0:
            pcell = _gate_cell("—", None)
        elif is_conf:
            pcell = f"{q:.2%}"
        else:
            pcell = _gate_cell(f"{q:.2%}", q >= CONF_MIN)
        if is_conf and D != 0:
            ccell = _gate_cell(f"{conv:.3f}", conv >= CONF_MID_GATE)
            mp = consensus.get(sym, v.get("mean_p"))
            if mp is None or not np.isfinite(mp):
                gcell = f"— {_tag('共识缺失', 'warning')}"
            elif sym not in consensus and mp == .5:
                gcell = f"50.0% {_tag('原值缺失', 'warning')}"
            else:
                gcell = _gate_cell(f"{mp:.3%}", (mp - .5) * D > 0)
        else:
            ccell = gcell = _gate_cell("—", None)
        rows.append(
            f"<tr><td class='sym' style='text-align:center'>{sym}</td>"
            f"<td style='text-align:left'>{mcell}</td>"
            f"<td>{dcell}</td><td>{pcell}</td><td>{ccell}</td><td>{gcell}</td>"
            f"<td>{pc}</td><td>{bc}</td><td>{v['n']}</td>"
            f"<td class='position-weight'{rawt}>{_tag(_position_label(f), weight_tone)}</td>"
            f"<td class='kamt' data-f='{f:.6f}'>—</td>"
            f"<td>{_tag(display_status, tone)}</td></tr>")
    total_long = sum(v["f"] for v in snap.values() if v["f"] > 0)
    total_short = sum(-v["f"] for v in snap.values() if v["f"] < 0)
    net = total_long - total_short
    cash = 1.0 - net
    secmap = {}
    for v in snap.values():
        if v["f"] > 0:
            secmap.setdefault(v["sector"], []).append(v["sym"])
    sec = "、".join(
        f"{name} {sum(snap[x]['f'] for x in xs)*100:.0f}%"
        for name, xs in secmap.items())
    js = (
        "<script>(function(){var root=document.getElementById('poswrap_" + sid + "');if(!root)return;"
        "var inp=document.getElementById('kellyTotal_" + sid + "');if(!inp)return;"
        "function fmt(x){if(!isFinite(x))return '—';return x.toLocaleString(undefined,{maximumFractionDigits:0});}"
        "function calc(){var T=parseFloat(inp.value);var ok=isFinite(T)&&T>0;"
        "root.querySelectorAll('.kamt').forEach(function(td){"
        "td.textContent=ok?fmt(T*parseFloat(td.getAttribute('data-f'))):'—';});"
        "['kellyLongAmt_" + sid + "','kellyShortAmt_" + sid + "','kellyCashAmt_" + sid + "'].forEach(function(id){var e=document.getElementById(id);"
        "if(e)e.textContent=ok?fmt(T*parseFloat(e.getAttribute('data-f'))):'—';});}"
        "inp.value='';inp.addEventListener('input',calc);calc();})();</script>")
    help_text = (
        "<div class='note position-help'><p><b>怎么看仓位</b>　best 是当天选中的预测模型。"
        "「best 预测方向」显示它判断的看多、看空或中性。"
        "看「建议仓位」判断仓控结果。多头 +12% 和空头 −4% 分别表示占组合资金 12% 的多头、4% 的空头。"
        "空仓 0% 表示目标为空，有旧仓时对应退出，原本空仓时对应继续空仓。</p>")
    if low_turnover:
        help_text += (
            "<p><b>怎么看仓位处理</b>　「与模型5目标不同」表示本模型给出的非零目标与模型5当天的目标不同。"
            "这行是否成交取决于执行日的持仓与整组调仓指令。「沿用持仓」「维持空仓」表示整组没有新调仓单。"
            "「暂缓建仓」表示模型5给出非零目标，本模型把这只的目标设为 0%。</p>")
    if is_conf:
        help_text += (
            f"<p><b>通过标准</b>　看多方向概率取上涨概率 P，看空取 1−P。方向坚定度为 2×|P−50%|，达到 {CONF_MID_GATE:.2f} 即通过。"
            "新口径共识取已选且当天可用的预测模型的平均上涨概率，规则模型评分折成概率，best 概率只计一次。"
            "看多须严格大于 50%，看空须严格小于 50%，等于 50% 未通过。"
            "「原值缺失」表示只拿到取整后的 50%，因此无法判断是否过线。</p>")
    else:
        help_text += f"<p><b>通过标准</b>　看多取上涨概率 P，看空取 1−P，方向概率至少 {CONF_MIN:.0%}。坚定度与共识门不适用。</p>"
    help_text += (
        f"<p><b>处理状态</b>　「样本不足」表示用于判断的同向历史信号少于 {SNAP_MIN_N} 条。"
        f"「观望」可由方向中性、用于状态判断的方向概率低于 {CONF_MIN:.0%}，或组合折减至零触发。"
        "「模型未给仓位」表示该规则返回零仓位，可结合概率、坚定度、共识和样本数检查。"
        "门槛按原始值判断，显示值经过四舍五入。</p>"
        "<p><b>样本列</b>　p 为同向历史胜率，样本少时向 50% 调整。"
        "b 为平均盈利与平均亏损幅度的比值，上限 2。n 为同向历史样本数。</p></div>")
    table = (
        "<div id='poswrap_" + sid + "'>"
        "<div class='ok' style='background:#fbfaf4;border-color:#e6ddc4'>"
        "总资金（单位自定，元/美元皆可）："
        "<input id='kellyTotal_" + sid + "' type='number' min='0' step='any' autocomplete='off' "
        "style='margin:0 6px;padding:4px 8px;width:150px;border:1px solid #bbb;border-radius:5px'>"
        "<span style='color:#888'>填入后下表自动换算每股金额；刷新即清空、后台不保存</span></div>"
        "<div class='tablewrap'><table class='grid cf'>"
        "<tr><th>股票</th><th>best 模型（纯技术方向档）</th><th>best 预测方向</th>"
        "<th>方向概率</th><th>方向坚定度conv</th><th>全模型共识mean_p</th>"
        "<th>p(收缩)</th><th>b(≤2)</th>"
        "<th>n</th><th>建议仓位</th><th>对应金额</th><th>仓位处理</th></tr>"
        + "".join(rows) + "</table></div>"
        + help_text
        + f"<div class='ok'>多头总仓 <b>{total_long*100:.1f}%</b>"
          f"（<span id='kellyLongAmt_{sid}' data-f='{total_long:.6f}'>—</span>）、"
          f"空头总敞口 <b>{total_short*100:.1f}%</b>"
          f"（<span id='kellyShortAmt_{sid}' data-f='{total_short:.6f}'>—</span>）、"
          f"净敞口 <b>{net*100:.1f}%</b>、现金 <b>{cash*100:.1f}%</b>"
          f"（<span id='kellyCashAmt_{sid}' data-f='{cash:.6f}'>—</span>）；板块(多)：{sec}</div>")
    if sid == default_method():
        note = (
            "<div class='note'><b>分数凯利怎样定仓位</b>　使用已走完 20 个交易日的同向历史信号。"
            "按胜率与盈亏比算出正的凯利仓位，取四分之一，再按预测概率缩放。"
            f"单股多头上限 {KELLY_STOCK_CAP:.0%}，空头上限 {KELLY_SHORT_CAP:.0%}。"
            "组合继续限制板块多头 40%、总多头 70%、总空头 30%。"
            "悬停建议仓位可看组合折减前的比例。</div>" + _rating_note())
    elif low_turnover:
        note = (f"<div class='note'>{meta['desc']}「沿用持仓」显示截至信号日的模拟持仓，"
                "代表本次没有新调仓单。持有时市价可能使仓位短暂超过目标限额。"
                "悬停仓位可查同日模型5目标。</div>" + _rating_note())
    else:
        note = (
            "<div class='note'><b>本模型表①口径</b>：" + meta.get("desc", "") +
            "每股目标仓位同样过当前 best 方向/概率门、板块/总仓折减；金额换算纯前端、"
            "刷新即清空、后台不保存。与本模型表②③同源。</div>" + _rating_note())
    return table + note + js + "</div>"


def _model8_position_table(wf):
    """模型8不使用best置信门；单独说明内部预算、组内分配及最终多头。"""
    sid = "risk_budget8"
    snap = wf.get("snaps", {}).get(sid) or {}
    rows = []
    for sym in wf["watch"]:
        v = snap.get(sym)
        if not v:
            continue
        mu = v.get("expected_net20")
        vol = v.get("vol_annual")
        direction = {1: "看多", -1: "看空", 0: "中性"}.get(v.get("dir"), "未知")
        rows.append("<tr><td>" + escape(sym) + "</td><td>" + escape(v["sector"]) + "</td>"
            + f"<td>{_pct(v['group_budget'])}</td><td>{_pct(mu) if mu is not None else '—'}</td>"
            + f"<td>{v['train_n']}</td><td>{_pct(vol) if vol is not None else '—'}</td>"
            + f"<td>{escape(direction)} {_tag('仅供对照')}</td>"
            + f"<td class='position-weight'>{_tag(_position_label(v['f']), 'positive' if v['f'] > 0 else 'neutral')}</td>"
            + f"<td class='kamt' data-f='{v['f']:.6f}'>—</td><td>{escape(v['status'])}</td></tr>")
    total = sum(v["f"] for v in snap.values())
    return (f"<div id='poswrap_{sid}'><div class='ok'>总资金（单位自定）："
            f"<input id='kellyTotal_{sid}' type='number' min='0' autocomplete='off' "
            "style='width:150px;margin:0 8px'>填入后换算金额，刷新清空，后台不保存。</div>"
            "<div class='tablewrap'><table class='grid model8-position'><tr><th>商品</th><th>原资产分组</th>"
            "<th>该组预算</th><th>内部20日净收益估计</th><th>本票训练记录</th>"
            "<th>历史年化波动估计</th><th>best方向对照</th><th>建议仓位</th><th>对应金额</th><th>仓位处理</th></tr>"
            + "".join(rows) + "</table></div>"
            "<div class='note position-help'><p><b>怎样读这张表</b>　先看组预算，再看最终建议仓位。"
            "同一组预算会在多行重复显示，不能把重复的组预算相加。正数只表示做多，0表示空仓或退出；模型8不做空。</p>"
            "<p><b>预算从哪里来</b>　内部简易回归用5/20/60日动量、20/60日波动，"
            "每21个交易日更新，最多504日已兑现记录，至少80条才估本票收益。"
            "训练目标是下一交易日收盘买入、持有20区间后的净收益，标签成熟需21日；扣预估往返成本。"
            "该估计不是best概率，不是承诺收益，也不替代预测模型池。</p>"
            "<p><b>怎样分配</b>　保持组预算，在组内所有有数据的商品中，按过去63日波动及共同涨跌分配；"
            "相关性估计向独立波动收缩50%，至少40个组合区间才计算，之前按组内等额。"
            "因此本票收益估计为负或不足80条，仍可能因组预算获得多头；不是只买原best看多的名单。</p>"
            "<p><b>目标限制和风险</b>　单票30%、原资产组40%、总多头70%，余额现金。"
            "这是原粗资产分类，不是11板块新限制，部分ETF也在旧个股组；单成员组无法做组内分散。"
            "新上市短历史、突然跳空和共同下跌可能使估计失效；持有后的价格漂移可能暂超目标比例。</p>"
            "<p><b>与best的关系</b>　best方向只作旁证，不参与模型8入场门；出现best看空而模型8给多头是规则差异。"
            "训练记录有20日期限重叠，不代表同样数量的独立证据。先看本组合实测的收益/回撤取舍，不能套用19标的历史数字。</p></div>"
            + f"<div class='ok'>目标多头 {total:.1%}；目标空头 0.0%；现金 {1-total:.1%}。仓位和曲线使用同一次计算。</div>"
            + f"<script>(function(){{var root=document.getElementById('poswrap_{sid}');"
              f"var input=document.getElementById('kellyTotal_{sid}');input.value='';"
              "input.addEventListener('input',function(){var t=parseFloat(input.value);"
              "root.querySelectorAll('.kamt').forEach(function(td){td.textContent=isFinite(t)&&t>0?"
              "(t*parseFloat(td.dataset.f)).toLocaleString(undefined,{maximumFractionDigits:0}):'—';});});})();</script></div>")


def _mname(mid):
    """预测模型统一展示名＝注册全称（与主报告一致；不用 short，避免两页对不上）。"""
    return (spec(mid) or {}).get("name", mid)


def _curve_window(curve, w):
    seg = curve[-(w+1):]
    return seg[-1]/seg[0]-1 if len(seg) > 1 else np.nan


def _pct(x, digits=1):
    return f"{x:+.{digits}%}" if x is not None and np.isfinite(x) else "—"


def _ratio(x):
    return f"{x:.2f}" if x is not None and np.isfinite(x) else "—"


def _turnover(x):
    return f"{x:.2f} 倍" if x is not None and np.isfinite(x) else "—"


def _return_value(value, digits=2, *, label=False):
    if value is None or not np.isfinite(value):
        return "<span class='return-missing'>—</span>"
    if value > 0:
        tone, outcome = "positive", "盈利"
    elif value < 0:
        tone, outcome = "negative", "亏损"
    else:
        tone, outcome = "neutral", "持平"
    number = f"{value:+.{digits}%}" if value else f"{0:.{digits}%}"
    tag = f" {_tag(outcome, tone)}" if label else ""
    return f"<span class='return-{tone}'>{number}</span>{tag}"


def _window_table(wf, sid) -> str:
    """动态口径【仓控模型 sid 专属】：该模型跟随【当时 best】与当时仓位逐期连乘，取分窗口累计。
    日度(period='daily')：每个交易日跟随、窗口 63/126/252；周度：每周、4/12/52。"""
    from collections import Counter
    from .sizing_daily import Q1, H1, Y1
    daily = wf.get("period") == "daily"
    name = wf["names"][sid]
    settled = bool(wf.get("ledger_version"))
    ck = wf["curves"][sid]
    window_key = {count: field for field, count in WINDOWS.items()}
    perweek, watch, besthist = ((wf.get("perweeks") or {}).get(sid),
                                wf["watch"], wf["besthist"])
    if daily:
        wins = [("近一季度(63交易日)", Q1), ("近半年(126交易日)", H1),
                ("近一年(252交易日)", Y1)]
        unit, recent, blabel = "每个交易日", 12, "每日滚动 best（非单一模型）"
    else:
        wins = [("近4周(≈20日)", 4), ("近12周(≈60日)", 12), ("近52周(≈1年)", 52)]
        unit, recent, blabel = "每周", 12, "每周滚动 best（非单一模型）"

    rows = []
    for s in watch:
        cc = Counter(_mname(x) for x in besthist[s][-recent:])
        detail = "、".join(f"{k}×{v}" for k, v in cc.most_common(3))
        bcell = (f"<div style='font-size:11px'>{blabel}</div>"
                 f"<div style='font-size:10px;color:#888'>近{recent}期：{detail}</div>")
        tds = []
        for _, w in wins:
            arr = np.asarray(perweek[s], float)[-w:]
            if settled:
                v = float(arr @ ck[-w - 1:-1] / ck[-w - 1]) if len(arr) == w else np.nan
            else:
                v = float(np.prod(1+arr)-1) if len(arr) else np.nan
            tds.append(f"<td>{_return_value(v)}</td>")
        rows.append(
            f"<tr><td style='text-align:center'>{s}</td>"
            f"<td style='text-align:left'>{bcell}</td>" + "".join(tds) + "</tr>")

    def sumrow(label, key):
        tds = []
        for _, w in wins:
            v = (wf["metrics"][key][window_key[w]] if settled
                 else _curve_window(wf["curves"][key], w))
            tds.append(f"<td><b>{_return_value(v)}</b></td>")
        return (f"<tr style='background:#f4f6fa'><td colspan='2' style='text-align:right'>"
                f"<b>{label}</b></td>" + "".join(tds) + "</tr>")
    head_best = f"{name}{unit}跟随的 best（滚动、会变）"
    if settled:
        note = ("<div class='note'><b>怎么看收益表</b>　逐股数字是对组合净收益的贡献，含交易费。"
                "例如单股 +1.20% 表示把组合收益提高 1.20 个百分点。"
                "正值增加收益，负值拖累收益，0.00% 表示贡献为零。"
                "逐股原值相加等于组合合计。只取完整结算区间，样本不足显示 —。"
                "最新仓位建议等到下一交易日收盘模拟执行，结算后才计入表现。</div>")
    elif daily:
        note = (
            f"<div class='note'><b>【{name}·每日跟随 best 分窗口累计 · 口径】</b>"
            "本表是<b>动态</b>口径，回答“该模型<b>每个交易日</b>跟着当天 best 走，"
            "近一季度 / 半年 / 1年实际累计多少”：每个历史交易日用<b>当时选出的 best</b>"
            "（best 每天重选、可能换人）与当时该模型仓位，"
            "逐日 <code>(1＋仓位×次日行情−换手成本)</code> 连乘。<b>best 列＝每日"
            "滚动选择的 best（不是固定某一个模型、更不是一个模型用到死）</b>，"
            "小字给近 12 个交易日 best 明细。组合合计＝该动态策略在各窗口的真实累计，"
            "<b>与表①（当日末点快照）、表③ 单模型曲线同源</b>——同一次日度推演，"
            "表①给当天、本表给窗口数字、③给全程形状，数据均取自每日 best 帧 data/best/frames。"
            "日度数据可一直连乘到最近已收盘日，比周度（停在约 3 个月前）更新。</div>")
    else:
        note = (
            f"<div class='note'><b>【{name}策略·跟随 best 分窗口累计 · 口径】</b>"
            "本表是<b>动态</b>口径，回答“该模型每周跟着 best 走，近 20 日 / 60 日 / 1年实际累计多少”："
            "每个历史周用<b>当时选出的 best</b>（每周可能换人）与当时仓位，"
            "逐周 <code>(1＋仓位×周行情−换手成本)</code> 连乘。<b>best 列＝每周滚动选择的 best"
            "（不是固定某一个模型、更不是一个模型用到死）</b>，小字给近12周 best 明细。"
            "组合合计＝该动态策略在各窗口的真实累计，<b>与③ 单模型曲线同源</b>"
            "（本表给窗口数字、③给全程形状）。每股为独立连乘口径；组合合计按统一净值（含复利）计算。</div>")
    table = (
        "<div class='tablewrap' style='overflow-x:auto'><table class='grid'>"
        f"<tr><th>股票</th><th>{head_best}</th>"
        + "".join(f"<th>{lab}</th>" for lab, _ in wins) + "</tr>"
        + "".join(rows)
        + sumrow(f"{name} · 组合合计（动态滚动）", sid)
        + sumrow(wf["names"]["bh"] + " 对照", "bh")
        + "</table></div>" + note)
    return table


def _bh_note_block(wf):
    """「无脑做多（基准）」详细操作 + 优缺点 + 口径；数字动态取 wf，不硬编码。"""
    if wf.get("ledger_version"):
        return ("<h3>基准怎么构造</h3><div class='note'>固定等权给每只股票预留等额资金，"
                "覆盖开始前的份额留现金。每天把漂移后的仓位调回目标，按单程费率计费。"
                "best 等权只持有当期看多的股票。"
                f"等权＋现金每天用已结算的最近 {RISK_LOOKBACK} 个区间，"
                "把模型5波动除以固定等权波动，得到 0% 至 100% 的等权配置比例，余额留现金。"
                "模型5同信号等权保留标的、方向及板块多空额度，用来检验板块内仓位大小。"
                "SPY 总回报按除息日将发行人分派加回。个股侧沿用日度帧价格收益，"
                "宽基总回报用于衡量机会成本。同风险匹配以事前估计为准，实现波动可能不同。</div>")
    b = wf["metrics"]["bh"]
    n_stock = len(wf.get("watch") or [])
    def pct(x):
        return f"{x*100:+.1f}%"
    w0 = 1.0 / max(n_stock, 1)
    return (
        "<h3 style='margin:26px 0 4px'>公共 · 「无脑做多（基准）」详细操作与优缺点"
        "<span style='font-size:12px;color:#887;font-weight:400'>（本报告期夏普最高）</span></h3>"
        "<div class='note' style='padding:14px 16px'>"
        "<div style='font-size:13px;margin-bottom:6px'><b>一、具体操作（被动基准，全程不做仓位管理）</b></div>"
        "<ul style='margin:4px 0 12px 18px;padding:0;line-height:1.75'>"
        f"<li><b>等权分配</b>：{n_stock} 只股票各 <code>1/{n_stock} ≈ {w0:.1%}</code> 权重，买入后不再主观选股；</li>"
        "<li><b>永远满仓</b>：权重和恒为 100%，<b>从不留现金、不做空、不加杠杆</b>；</li>"
        "<li><b>不看任何信号</b>：不使用预测模型的方向 / 概率 / 评级，<b>不做择时、不主动调仓</b>；</li>"
        "<li><b>每日回到等权</b>：每天收盘再平衡回各 1/N（涨多的减一点、跌多的补一点）；</li>"
        "<li><b>低换手、不扣择时成本</b>：仅再平衡的微小换手，基准净值不扣单程交易费。</li>"
        "</ul>"
        "<div class='cards'>"
        "<div class='card' style='border-color:#bfe0cb;background:#f4faf6'>"
        "<b style='color:#0f7b4f'>二、优点</b>"
        "<ul style='margin:6px 0 0 16px;padding:0;line-height:1.7'>"
        "<li>规则极简、零预测依赖，不会因择时 / 模型失误而踏空；</li>"
        f"<li>单边上涨 / 强牛市收益与夏普最高：本报告期总收益 <b>{pct(b['total'])}</b>、"
        f"年化 <b>{pct(b['ann'])}</b>、夏普 <b>{b['sharpe']:.2f}</b>；</li>"
        "<li>等权多股自带分散、低换手，几乎无交易成本；</li>"
        "<li>完全透明、可机械执行，无参数过拟合。</li>"
        "</ul></div>"
        "<div class='card' style='border-color:#eccaca;background:#fdf5f5'>"
        "<b style='color:#c0392b'>三、缺点</b>"
        "<ul style='margin:6px 0 0 16px;padding:0;line-height:1.7'>"
        f"<li>最大回撤全场最深（<b>{pct(b['dd'])}</b>），熊市 / 拐点零防御、全程硬扛；</li>"
        "<li>只在上涨有效，下跌年（如 2008、2022 类行情）会大亏、夏普快速恶化；</li>"
        "<li>满仓账面波动与心理压力大，实盘容易在底部割肉、拿不住；</li>"
        "<li>高夏普是“特定历史＋牛市”的结果、不代表未来，定位是对照标尺而非推荐操作。</li>"
        "</ul></div>"
        "</div>"
        "<div style='margin-top:10px;font-size:12px;color:#666;line-height:1.6'><b>口径提醒</b>："
        "本报告夏普＝日收益均值 / 标准差 × √252，<b>无风险利率按 0</b>；该基准不扣换手成本，"
        "主动方法扣单程成本，各列口径各自一致、可横向比较。</div>"
        "</div>")


def _risk_match_block(wf):
    comp = wf.get("risk_comparison")
    if not comp:
        return ""
    rows = []
    for sid in COMPARATORS:
        if sid not in comp:
            continue
        x = comp[sid]
        rows.append(f"<tr><td>{wf['names'][sid]}</td><td>{_return_value(x['ann'])}</td>"
                    f"<td>{_pct(x['vol'])}</td><td>{_pct(x['dd'])}</td>"
                    f"<td>{_ratio(x['sharpe'])}</td><td>{_turnover(x['turnover'])}</td></tr>")
    gap = comp["kelly_conf5"]["vol"] - comp["bh_risk"]["vol"]
    gap_text = f"模型5实现波动减基准为 {gap * 100:+.2f} 个百分点。" if np.isfinite(gap) else ""
    return ("<h3>模型5与波动匹配基准 · 完整对照的共同区间</h3>"
            f"<div class='note'>{comp['start']} 至 {comp['end']}，"
            f"{comp['kelly_conf5']['days']} 个结算区间。从估计可以用于成交时开始比较。"
            f"年化波动为区间实际实现值。{gap_text}</div><div class='tablewrap'><table class='grid'>"
            "<tr><th>方案</th><th>日历年化</th><th>年化波动</th><th>最大回撤</th>"
            "<th>超额夏普</th><th>累计换手</th></tr>" + "".join(rows) + "</table></div>"
            "<div class='note'><b>怎么看波动对照</b>　年化波动衡量收益起伏，数值越高起伏越大。"
            "最大回撤衡量从历史高点下跌的最深幅度，越负表示跌得越深。"
            "累计换手 1.00 倍相当于各区间成交额占期初净值的比例合计为 100%。</div>")


def _shadow_block(wf):
    if wf.get("shadow_error"):
        return "<div class='note'>影子记录待核对。" + escape(wf["shadow_error"]) + "</div>"
    shadow = wf.get("shadow_status")
    if not shadow:
        return ""
    title = "新口径影子记录" if shadow.get("series") else "冻结后的影子记录"
    info = (f"<h3>{title}</h3><div class='note'>"
            f"起点 {shadow['origin']}，已收集 {shadow['recorded_signals']} 条信号，"
            f"已兑现 {shadow['sessions_since_first_execution']} 个持有区间。"
            f"首轮复盘在 {shadow['checkpoint_sessions']} 个区间。"
            f"漏跑 {shadow['missing_signals']} 个信号日，截止后才记录 {shadow['late_signals']} 条。"
            "这些日期沿用原持仓。历史回放和冻结后样本分别计数。</div>")
    if not shadow["sessions_since_first_execution"]:
        return info
    lines = []
    for sid, metrics in shadow["metrics"].items():
        name = wf["names"].get(sid, "SPY 价格（影子记录）")
        lines.append(f"<tr><td>{name}</td><td>{_return_value(metrics['total'])}</td>"
                     f"<td>{_pct(metrics['dd'])}</td><td>{_pct(metrics['vol'])}</td>"
                     f"<td>{_ratio(metrics['sharpe'])}</td></tr>")
    return (info + "<div class='tablewrap'><table class='grid'><tr><th>冻结对照</th><th>累计收益</th>"
            "<th>最大回撤</th><th>年化波动</th><th>超额夏普</th></tr>" + "".join(lines) + "</table></div>"
            "<div class='note'><b>怎么看冻结对照</b>　表中只统计冻结后已经结算的持有区间。"
            "累计收益大于 0 为盈利，等于 0 为持平，小于 0 为亏损。— 表示指标暂不可计算。</div>")


_LOW_TURNOVER_LOGIC = {
    "kelly_conf6": (
        ("比较对象", "逐只比较模型5当天的目标仓位与信号日收盘后的模拟持仓。模拟持仓已计入价格漂移和当日已成交的旧指令。"),
        ("同向微调", "差距小于 3.5 个百分点时暂缓该标的调仓。达到门槛时采用新的目标。"
         "例如持有 12%，目标 14% 暂缓，目标 16% 则提交调整。"),
        ("优先处理", "开仓、清仓、翻向，或发现持仓超过单股、板块或组合限额时，会触发调仓。新开空单仍需满足下方的三日确认。"),
    ),
    "kelly_conf7": (
        ("比较对象", "逐只比较模型5当天的目标仓位与本模型上次提交的目标。同向差距小于 1 个百分点时沿用旧目标。"),
        ("一天缓冲", "上一笔目标非零时，若模型5目标首次归零，但当天 best 方向与旧目标同向，保留旧目标一个信号日。"
         "下一信号日目标仍为零时提交清仓。若该日恢复同向目标，则按 1 个百分点规则判断。"),
        ("方向变化", "目标归零且 best 已转中性或反向时，当天信号即可提交退出。"
         "例如上次多头目标 12%，今天目标为零且 best 仍看多，可缓冲一天。"),
    ),
}


def _launch_note(plan):
    if not plan:
        return ""
    pending = [f"{SIZING_METHODS[sid]['name']} 使用 {SIZING_METHODS[base]['name']}"
               for sid, base in plan["dependencies"].items() if base not in plan["sizing"]]
    note = f"<div class='note'><b>启动集</b>　{escape(plan['name'])} · 策略组合 {escape(plan['profile'])}。"
    if plan.get("symbols"):
        note += f"参与标的 {len(plan['symbols'])} 只　" + escape("、".join(plan["symbols"])) + "。"
    unavailable = plan.get("unavailable_predictions", {})
    if unavailable:
        note += "预测模型不可用：" + escape("、".join(f"{_mname(mid)}（{why}）" for mid, why in unavailable.items())) + "。"
    if pending:
        note += "仅为计算基础目标调用：" + escape("、".join(pending)) + "。"
    if not plan["publish"]:
        note += "本次为独立回验，日常跟踪、基金和旧影子记录继续使用各自的日常来源。"
    elif "kelly_conf5" not in plan["sizing"]:
        note += "本次没有单独结算模型 5，基金与旧影子记录沿用上次数据。"
    return note + "</div>"


def render_risk_unavailable(page, plan, reason):
    title = {"risk": "仓控模型总表现", "risk_live": "仓控跟踪记录", "risk_credit": "仓控信用分"}[page]
    return ("<!DOCTYPE html><html><head><meta charset='utf-8'><style>" + _CSS +
            "</style></head><body>" + tab_bar(page) + f"<div class='wrap'><h1>{title}</h1>"
            + _launch_note(plan) + f"<div class='note'>{escape(reason)}</div></div></body></html>")


def _interactive_overview(wf):
    """模型较多时，直接在报告中勾选曲线。所有曲线沿用同一坐标范围。"""
    models = wf["sizing_ids"]
    comparators = [sid for sid in _COMPARE_COLORS if sid in wf["curves"]]
    selected = set(models[:3] + ["bh"])
    ids = [*models, *comparators]
    dates = wf["dates"]
    low = min(1.0, *(float(np.min(wf["curves"][sid])) for sid in ids))
    high = max(1.0, *(float(np.max(wf["curves"][sid])) for sid in ids))
    span = max(.01, high - low)

    def y(value):
        return 350 - 320 * (value - low) / span

    buttons, lines = [], []
    for i, sid in enumerate(ids):
        label = escape(wf["names"][sid])
        color = _COMPARE_COLORS[sid] if sid in comparators else _model_color(sid)
        on = sid in selected
        buttons.append(f"<label style='border-color:{color}'><input type='checkbox' data-series='nav-{i}'"
                       f"{' checked' if on else ''}> {label}</label>")
        points = " ".join(f"{65 + j * 900 / max(1, len(dates) - 1):.1f},{y(value):.1f}"
                          for j, value in enumerate(wf["curves"][sid]))
        dashed = " stroke-dasharray='6 4'" if sid in comparators else ""
        hidden = "" if on else " style='display:none'"
        lines.append(f"<polyline id='nav-{i}' fill='none' stroke='{color}' stroke-width='2'"
                     f"{dashed}{hidden} points='{points}'><title>{label}</title></polyline>")
    return (
        "<div class='curve-toggles' id='curve-toggles'>" + "".join(buttons) + "</div>"
        "<svg class='risk-curve' viewBox='0 0 1000 390' role='img' aria-label='仓控模型累计净值'>"
        f"<path d='M65 30V350H965 M65 {y(1):.1f}H965' fill='none' stroke='#9aa7b1'/>"
        f"<text x='10' y='35' font-size='13'>{high:.2f}</text>"
        f"<text x='10' y='350' font-size='13'>{low:.2f}</text>"
        f"<text x='970' y='{y(1) + 4:.1f}' font-size='13'>1.00</text>"
        f"<text x='65' y='375' font-size='13'>{escape(dates[0])}</text>"
        f"<text x='890' y='375' font-size='13'>{escape(dates[-1])}</text>"
        + "".join(lines) + "</svg>"
        "<div class='note'>默认显示前三个仓控模型与固定等权。勾选或取消可对比其他曲线。"
        "横轴是结算日期，纵轴是累计净值，1.00 表示起点。实线是仓控模型，虚线是基准。</div>"
        "<script>document.getElementById('curve-toggles').addEventListener('change',function(e){"
        "var target=e.target.dataset.series;if(target){document.getElementById(target).style.display="
        "e.target.checked?'':'none';}});</script>")


def render_risk_html(active_model, generated_at, data_as_of,
                     scope_ids, results=None, wf=None, frames=None) -> str:
    # 仓控只用日度数据（wf 日度推演、frames 日度 best）；不接收、不读取周度 bt_all。
    _cur, best_date = current_best(frames)
    m = wf["metrics"]
    sids = wf["sizing_ids"]
    plan = wf.get("launch_plan")
    source = "experiment" if plan and not plan["publish"] else "daily"
    daily = wf.get("period") == "daily"
    # 复用计算目标时的日度口径，避免用已四舍五入的仓位快照判断 50% 边界。
    consensus = {}
    if daily and wf.get("dates"):
        required = {"date", "best", "best_dir", "best_prob", "fwd20", "step_ret"}
        for sym, frame in (frames or {}).items():
            if (sym in _cur and required.issubset(frame.columns)
                    and str(frame["date"].iloc[-1])[:10] == wf["dates"][-1]
                    and pd.notna(frame["best_dir"].iloc[-1])):
                consensus[sym] = _ctx_day(frame, len(frame) - 1)[1]["mean_p"]
    missing = [sym for sym in wf.get("watch", []) if sym not in _cur]
    signal_note = ("<div class='note'>无有效日度信号：" + escape("、".join(missing)) + "。</div>"
                   if frames is not None and missing else "")

    # ---- 仓控模型切换按钮（点击在本页直接切换面板：display 显隐，不跳转/不滚动/不高亮）----
    _tabparts = ["<div class='mtabs' role='tablist' "
                 "style='display:flex;flex-wrap:wrap;gap:8px;margin:14px 0 6px'>"]
    for _j, _sid in enumerate(sids):
        _on = _j == 0
        _tabparts.append(
            "<button type='button' class='mtab' data-target='panel_" + _sid + "' "
            "style='padding:8px 14px;border:1px solid #cfd6dd;border-radius:8px;cursor:pointer;"
            "font-size:13px;background:" + ("#1f6f4a" if _on else "#fff") +
            ";color:" + ("#fff" if _on else "#1A1B1C") + ";'>" + wf["names"][_sid] + "</button>")
    _tabparts.append("</div>")
    search = ("<label>查找仓控模型 <input id='sizing-search' type='search' "
              "placeholder='输入名称或模型编号'></label>") if len(sids) > 9 else ""
    model_tabs = search + "".join(_tabparts) + (
        "<div class='note' style='margin-top:2px'>点上方模型按钮，在<b>本页直接切换</b>该仓控模型的"
        "专属表（当前仓位 / 分窗口累计 / 单模型曲线），不跳页、不滚动；模型之间独立成块、互不混淆。</div>")

    # ---- 每个模型一个面板：① 当前仓位 ② 分窗口累计 ③ 单模型曲线（均该模型专属）----
    _panels = []
    for _j, _sid in enumerate(sids):
        _nm = wf["names"][_sid]
        _show = "block" if _j == 0 else "none"
        _source_note = ("（分组预算与风险分配；best仅作对照）" if _sid == "risk_budget8" else
                        "（该模型对每日 best；与②③同源）")
        _window_title = "本模型分窗口累计收益" if _sid == "risk_budget8" else "跟随 best 分窗口累计收益"
        _window_note = "本模型逐日目标、扣费连乘" if _sid == "risk_budget8" else f"{'每日' if daily else '每周'}当时 best、滚动连乘"
        _cnote = (
            "<div class='note'><b>回验口径</b>：每个历史交易日只用当时<b>已兑现</b>"
            "（滞后约 20 个交易日）的行情滚动选 best【预测模型】（每天重选、会换人），"
            f"再由【{_nm}】定仓位，持有到次日赚 <code>仓位×次日 step_ret</code>、换手扣单程成本，"
            "逐日连乘成净值——无前瞻，且能一直算到最近已收盘日。<b>本曲线与表①（当日快照）、"
            "表②（分窗口数字）同源</b>——同一次日度推演。上涨段主动控仓绝对收益可能低于满仓，"
            "价值在控回撤/波动，下跌震荡段才抗跌。</div>") if daily else (
            "<div class='note'><b>回验口径</b>：每个历史周用当时已兑现行情选 best、由该模型定仓位，"
            "逐周连乘、无前瞻；价值在控回撤，下跌震荡段才抗跌。</div>")
        if wf.get("ledger_version"):
            _cnote = ("<div class='note'><b>怎么看净值曲线</b>　横轴是交易日，纵轴是从 1.00 起算的累计净值。"
                      "实线是本模型，其他线型对应图例中的对照方案，浅灰水平线标出起点 1.00。"
                      "收盘信号在下一交易日收盘模拟成交。"
                      "持有收益与交易费逐日结算，当前仓位建议单独显示。</div>")
        _panels.append(
            "<div id='panel_" + _sid + "' class='mpanel' style='display:" + _show + "'>"
            f"<h3 style='margin:8px 0 4px'>【{_nm} · 专属】① 当前仓位建议 · 当日快照"
            + _source_note + "</h3>"
            + _position_table_from_snap(wf, _sid, consensus)
            + f"<h3 style='margin:20px 0 4px'>【{_nm} · 专属】② {_window_title}（{_window_note}）</h3>"
            + _window_table(wf, _sid)
            + f"<h3 style='margin:20px 0 4px'>【{_nm} · 专属】③ 该模型 walk-forward 净值曲线"
              "（严格无前瞻）</h3>"
            + f"<img class='risk-curve' src='sizing_curve_{_sid}.png' alt='{escape(_nm)}净值曲线'>"
            + _cnote + "</div>")
    panels_html = "".join(_panels)

    chead = ("<tr><th>仓控模型</th><th>核心思路</th><th>全程总收益</th><th>日历年化</th>"
             "<th>最大回撤</th><th>超额夏普</th><th>卡玛</th><th>近一年</th><th>累计换手</th></tr>")
    descriptions = {"kelly_equal": "沿用模型5信号，板块内分方向等权",
                    "best": "看多信号等权", "bh": "固定等权，扣除交易费",
                    "bh_risk": "按过去波动匹配模型5，余额留现金",
                    "cash": "全程现金，模拟利息为 0", "spy": "宽基机会成本"}
    crows = []
    for sid in (*sids, *descriptions):
        if sid not in m:
            continue
        x = m[sid]
        group = (_tag("对照基准") if sid in descriptions else
                 _tag("研究模型", "info") if sid in _LOW_TURNOVER_LOGIC or SIZING_METHODS[sid].get("portfolio_method")
                 else _tag("仓控模型"))
        description = descriptions[sid] if sid in descriptions else SIZING_METHODS[sid]["desc"]
        logic = _LOW_TURNOVER_LOGIC.get(sid)
        if sid == "risk_budget8":
            logic = (("预算来源", "用已兑现的次日成交20日净收益作简易回归，先形成原资产分组预算；不是模型5目标。"),
                     ("组内分配", "同一组预算内，所有有数据的商品均可参与，按过去63日波动和共同涨跌重新分配；单成员组无从分散。"),
                     ("交易含义", "仅做多、余额现金；不使用best方向和70%置信门，因此可买入best看空标的。单票30%、原组40%、总多头70%。"),
                     ("效果边界", "降低波动/回撤可能伴随年化下降；旧分组较粗，短历史和突发共同下跌会影响估计。回测优势尚未完成未来验证。"))
        if logic:
            detail = "".join(f"<div class='logic-item'><b>{escape(label)}</b>{escape(body)}</div>"
                             for label, body in logic)
            description_cell = f"<td class='compare-logic'>{detail}</td>"
        else:
            description_cell = f"<td style='font-size:10.5px;color:#555'>{escape(description)}</td>"
        crows.append(
            f"<tr><td style='text-align:left'><b>{wf['names'][sid]}</b><div class='label-group'>{group}</div></td>"
            + description_cell +
            f"<td>{_return_value(x['total'])}</td><td>{_return_value(x['ann'])}</td>"
            f"<td>{_pct(x['dd'])}</td><td>{_ratio(x['sharpe'])}</td>"
            f"<td>{_ratio(x['calmar'])}</td><td>{_return_value(x['y1'])}</td>"
            f"<td>{_turnover(x.get('turnover'))}</td></tr>")
    ledger_note = ""
    if wf.get("ledger_version"):
        ledger_note = (f"<div class='note'>已结算 {len(wf['dates']) - 1} 个区间，"
                       f"{wf['dates'][0]} 至 {wf['dates'][-1]}。年化按实际日历跨度。"
                       f"超额夏普采用固定年化 {wf['rf_annual']:.2%} 的现金基准利率及日收益样本标准差。"
                       "模拟现金计息和借券费均为 0，交易费按实际换仓金额计入。样本不足或波动为零显示 —。"
                       "成交采用下一交易日收盘价模拟。</div>")
        if wf.get('sizing_history_policy')=='execution20-v1':
            ledger_note += (
                "<div class='note'><b>仓控历史口径：次日成交对齐</b>　信号日t的历史收益按t+1收盘进入、t+21收盘结束计算，"
                "到t+21才用于仓控的胜率和盈亏比。多头预估往返费取配置单程费×2，空头保留原0.5%费用下限。"
                "这是仓控历史口径修正，未重训预测模型；预测本身仍为信号日收盘起20日。"
                "原选模名单、共识和70%方向坚定度门槛保留。历史样本有重叠，不等于同样数量的独立交易。</div>")
    low_turnover_note = ""
    if any(sid in _LOW_TURNOVER_LOGIC for sid in sids):
        low_turnover_note = (
            "<div class='note'><b>模型 6、7 共用的成交口径</b>　新开空单要求模型5连续三个交易日给出负目标。"
            "收盘形成的订单在下一交易日收盘模拟成交。整组无新调仓单时沿用随价格漂移的持仓，换手和交易费为零。"
            "若组内有标的触发调仓，其余标的也可能因价格漂移或组合限额发生成交。</div>")
    compare_note = (
        "<div class='note'><b>怎么看横向对比</b>　仓控模型给出仓位建议。研究模型是待独立跟踪验证的模型6、7。"
        "对照基准用于比较信号、仓位分配、波动或机会成本。标签表示用途。"
        "最大回撤越负表示从历史高点跌得越深。卡玛＝日历年化 ÷ 最大回撤绝对值。"
        "累计换手 1.00 倍相当于各区间成交额占期初净值的比例合计为 100%。"
        "— 表示样本不足或指标不可计算。</div>")
    compare_block = ("<h3>公共 · 仓控模型横向对比</h3>"
                     "<div class='tablewrap'><table class='grid'>" + chead + "".join(crows)
                     + "</table></div>" + compare_note + low_turnover_note + ledger_note
                     + _risk_match_block(wf) + _shadow_block(wf))
    overview_curve = (
        "<h3>公共 · 全部仓控模型净值总览</h3>"
        "<img class='risk-curve' src='sizing_curve.png' alt='全部仓控模型净值曲线'>"
        "<div class='note'><b>怎么看净值总览</b>　横轴是结算日期。实线是仓控模型，其他线型是对照基准。"
        "每个模型在总图和单图使用同一颜色。浅灰水平线标出起点 1.00，"
        "例如净值 1.20 表示较起点累计增加 20%。具体年化、回撤和换手见下方横向对比。</div>")
    if len(sids) > 9 and wf.get("dates"):
        overview_curve = "<h3>公共 · 仓控模型净值对比</h3>" + _interactive_overview(wf)
    # ---- tab 切换脚本：朴素 display 显隐，不滚动、不跳转、不高亮 ----
    tab_js = (
        "<script>(function(){var btns=document.querySelectorAll('.mtab');"
        "function activate(t){btns.forEach(function(b){var on=b.getAttribute('data-target')===t;"
        "b.style.background=on?'#1f6f4a':'#fff';b.style.color=on?'#fff':'#1A1B1C';});"
        "document.querySelectorAll('.mpanel').forEach(function(p){"
        "p.style.display=(p.id===t)?'block':'none';});}"
        "btns.forEach(function(b){b.addEventListener('click',function(){"
        "activate(b.getAttribute('data-target'));});});"
        "var search=document.getElementById('sizing-search');"
        "if(search)search.addEventListener('input',function(){var q=search.value.trim().toLowerCase();"
        "btns.forEach(function(b){var label=b.textContent+' '+b.getAttribute('data-target');"
        "b.style.display=label.toLowerCase().includes(q)?'':'none';});});})();</script>")
    return (
        "<!DOCTYPE html><html><head><meta charset='utf-8'><style>" + _CSS +
        f"</style></head><body data-sizing-source='{source}'>" + tab_bar("risk") + "<div class='wrap'>"
        "<h1>🛡️ 仓控模型总表现 · 模型对比 / 仓控风险率</h1>"
        "<div class='refreshbar'>🔄 刷新：%s　·　📈 行情截止：%s　·　"
        "🧩 每日best最新：<b>%s</b>　·　"
        "仓控模型决定<b>仓位大小与多空</b>，与管方向的预测模型是两类对象</div>"
        "<div class='note'>当前共有 <b>%d 个仓控模型</b>（%s）；它们读取每股 best 预测模型的"
        "方向与概率，各自给出建议仓位。每个模型有独立仓位表、收益表和曲线。</div>"
        % (generated_at, data_as_of, best_date or "—", len(sids),
           "、".join(wf["names"][s] for s in sids))
        + _launch_note(plan)
        + signal_note
        + model_tabs
        + panels_html
        + overview_curve
        + compare_block
        + _bh_note_block(wf)
        + tab_js
        + "</div></body></html>")


# ---------------- 仓控信用分计算 ----------------
_CREDIT_DD_BANDS = ((.05, 20), (.10, 13), (.15, 5), (.20, -2), (.25, -10))
_CREDIT_DD_FLOOR = -20
_CREDIT_GAIN_HIGH = .02
_CREDIT_LOSS_LOW = -.05
_CREDIT_HISTORY_WEIGHT = 10


def _current_tracking_records(live_summary):
    """只接受同策略组合、当前模型和成交/验证口径；匿名历史不能补算成当前模型5。"""
    profile = live_summary.get("profile")
    if not isinstance(profile, str) or not profile.strip():
        return []
    return [r for r in live_summary.get("records", [])
            if r.get("profile") == profile and r.get("model") == SIZING_MODEL
            and r.get("execution_policy") == EXECUTION_POLICY
            and r.get("verification_policy") == VERIFICATION_POLICY]


def _sizing_credit(wf: dict, live_summary: dict) -> dict:
    m = wf["metrics"][default_method()]
    sh = min(max(m["sharpe"], 0), 2)/2 if np.isfinite(m["sharpe"]) else .5
    dd_abs = abs(m["dd"])
    dd_part = next((points for cap, points in _CREDIT_DD_BANDS if dd_abs <= cap),
                   _CREDIT_DD_FLOOR)
    ann_part = 5 if m["ann"] > 0 else -5
    raw = 50 + (sh*25-12.5) + dd_part + ann_part
    raw = max(5, min(95, raw))
    # 真实样本分（已验证4周实际收益）
    actuals = [r["actual"] for r in _current_tracking_records(live_summary)
               if r.get("verified") == 1 and r.get("actual") is not None
               and np.isfinite(r["actual"])]
    n = len(actuals)
    live_score = None
    if actuals:
        def one(r):
            return 80 if r > _CREDIT_GAIN_HIGH else 60 if r >= 0 else 35 if r >= _CREDIT_LOSS_LOW else 15
        live_score = sum(one(r) for r in actuals)/len(actuals)
    K = _CREDIT_HISTORY_WEIGHT
    final = raw if live_score is None else (K*raw+n*live_score)/(K+n)
    return {"final": round(final, 1), "raw": round(raw, 1),
            "sharpe_part": round(sh*25-12.5, 1),
            "dd_part": dd_part, "ann_part": ann_part,
            "n_verified": n, "live_score": live_score,
            "sharpe": m["sharpe"], "dd": m["dd"], "ann": m["ann"]}


def render_risk_live_html(generated_at, data_as_of, live_summary) -> str:
    recs = live_summary.get("records", [])
    current = _current_tracking_records(live_summary)
    current_verified = sum(r.get("verified") == 1 for r in current)
    rows = []
    for r in reversed(recs):
        act = r["actual"]
        if not r["verified"]:
            status = _tag("未回验", "neutral")
        elif act is None or not np.isfinite(act):
            status = _tag("回验收益缺失", "warning")
        else:
            status = _tag("已回验", "info")
        cell = _return_value(act if r["verified"] else None, 3, label=True)
        mid = r.get("model", "")
        model_name = SIZING_METHODS.get(mid, {}).get("name", mid or "来源未标记")
        current_policy = (r.get("execution_policy") == EXECUTION_POLICY
                          and r.get("verification_policy") == VERIFICATION_POLICY)
        policy = "次日收盘成交 · 固定持有20段" if current_policy else "旧口径/未标记"
        source_match = bool(live_summary.get("profile")) and r.get("profile") == live_summary["profile"]
        if mid == SIZING_MODEL and current_policy and source_match:
            eligibility = _tag("当前评分样本" if r["verified"] and act is not None and np.isfinite(act)
                               else "当前口径 · 待可用回验", "info")
        else:
            eligibility = _tag("不入当前评分", "neutral")
        rows.append(
            f"<tr><td>{r['date']}</td><td>{r['long']*100:.1f}%</td>"
            f"<td>{r['short']*100:.1f}%</td><td>{r['net']*100:.1f}%</td>"
            f"<td>{r['cash']*100:.1f}%</td><td>{status}</td><td>{cell}</td>"
            f"<td>{escape(str(r.get('profile') or '旧记录·来源未标记'))}</td>"
            f"<td>{escape(model_name)}</td><td title='{escape(str(r.get('verification_policy', '未标记')))}'>"
            f"{policy}</td><td>{eligibility}</td></tr>")
    table = (
        "<div class='tablewrap' style='overflow-x:auto'><table class='grid'>"
        "<tr><th>日期</th><th>多头总仓</th><th>空头总敞口</th><th>净敞口</th>"
        f"<th>现金</th><th>回验状态</th><th>固定持有 {TRACKING_DAYS} 段的模拟收益</th>"
        "<th>策略组合来源</th><th>记录模型</th><th>成交/回验口径</th><th>当前信用分</th></tr>"
        + ("".join(rows) if rows else
           "<tr><td colspan='11' style='color:#526170;padding:18px'>"
           "仓控模型自 v8.9.0 起随每次运行记录，当前还没有快照，"
           "运行一次“立即运行/定时”后开始积累</td></tr>")
        + "</table></div>")
    return (
        "<!DOCTYPE html><html><head><meta charset='utf-8'><style>" + _CSS +
        "</style></head><body>" + tab_bar("risk_live") + "<div class='wrap'>"
        "<h1>📈 仓控模型 · 跟踪记录</h1>"
        f"<div class='refreshbar'>🔄 刷新：{generated_at}　·　📈 行情截止：{data_as_of}</div>"
        f"<div class='note'>当前跟踪模型为 <b>{SIZING_METHODS[SIZING_MODEL]['name']}</b>。"
        f"当前策略组合：<b>{escape(str(live_summary.get('profile') or '未选择来源'))}</b>。"
        "每次运行保存当天的仓位建议，以后续行情回验。"
        f"当前模型及新口径 {len(current)} 条，已标记回验 {current_verified} 条；"
        f"全部历史 {len(recs)} 条，其中 {len(recs) - len(current)} 条其他组合、其他模型、旧口径或来源未知记录不入当前评分。</div>"
        + table +
        f"<div class='note'><b>怎么看跟踪表</b>　新口径以信号日为 t，t+1 交易日收盘成交，"
        f"到 t+21 收盘回验，完整使用 t+1→t+21 的 {TRACKING_DAYS} 段收益，"
        "扣除单程开仓费用，不扣期末平仓费用。这是单次建议的固定股数持有检验，"
        "每日动态调仓模型的资金曲线需到仓控总表现查看。多头和空头列都按规模显示，净敞口＝多头总仓减空头总敞口，"
        "现金＝100% 减净敞口。<br>"
        "旧已回验数值保留并标为旧口径，不重新计算、不进入当前信用分；"
        "已标记策略组合来源的未回验记录完整到期后按新口径验证，记录模型仍保留原名；"
        "来源未标记的旧记录只保留展示，不用当前组合的行情和费用猜测补验。<br>"
        "「已回验」表示已有收益数值，收益大于 0 为盈利，等于 0 为持平，小于 0 为亏损。"
        "「未回验」表示没有完成回验，可能是持有期未满、行情不足或当天没有持仓。"
        "「回验收益缺失」表示有回验标记但没有可用收益。— 表示无可用收益。</div></div></body></html>")


def render_risk_credit_html(generated_at, data_as_of, credit: dict) -> str:
    c = credit
    mode = (_tag("仅历史回验") if c["live_score"] is None else
            _tag("历史与跟踪合成", "info"))
    dd_rules = []
    for i, (cap, points) in enumerate(_CREDIT_DD_BANDS):
        lower = f"{_CREDIT_DD_BANDS[i - 1][0]:.0%} &lt; " if i else ""
        dd_rules.append(f"{lower}回撤 ≤ {cap:.0%} 得 {points:+d} 分")
    dd_rules.append(f"回撤 &gt; {_CREDIT_DD_BANDS[-1][0]:.0%} 得 {_CREDIT_DD_FLOOR:+d} 分")

    def row(label, val, rule):
        return f"<tr><td>{label}</td><td>{val}</td><td class='compare-logic'>{rule}</td></tr>"

    parts = (
        "<div class='cards' style='margin:10px 0'>"
        "<div class='card'><div class='metric-name'>仓控信用分（0–100）</div>"
        f"<div class='metric-value'>{c['final']:.1f}</div>{mode}</div>"
        "<div class='card'><div class='metric-name'>历史回验基础分</div>"
        f"<div class='metric-value'>{c['raw']:.1f}</div>"
        f"<div class='metric-name'>历史分的权重相当于 {_CREDIT_HISTORY_WEIGHT} 条样本</div></div>"
        "<div class='card'><div class='metric-name'>跟踪记录已回验</div>"
        f"<div class='metric-value'>{c['n_verified']} 条</div></div></div>")
    comp_table = (
        "<div class='tablewrap' style='overflow-x:auto'><table class='grid'>"
        "<tr><th>评分组成</th><th>指标或得分</th><th>判定标准</th></tr>"
        + row("夏普", f"{_ratio(c['sharpe'])} · {c['sharpe_part']:+.1f} 分",
              "夏普先限制在 0 至 2，再按 12.5 × (夏普 − 1) 加减分。"
              "夏普 0 得 −12.5 分，1 得 0 分，2 得 +12.5 分。夏普缺失时记 0 分。")
        + row("最大回撤", f"{_pct(c['dd'])} · {c['dd_part']:+d} 分",
              "按回撤的绝对值分档。" + "。".join(dd_rules) + "。回撤缺失时按最低档计。")
        + row("日历年化", f"{_pct(c['ann'])} · {c['ann_part']:+d} 分",
              "日历年化大于 0 得 +5 分，零、负值或缺失得 −5 分。")
        + row(f"跟踪样本分（{TRACKING_DAYS} 个交易日）",
              f"{c['live_score']:.1f} 分" if c["live_score"] is not None else "—",
              f"逐条打分再取平均。收益 &gt; {_CREDIT_GAIN_HIGH:.0%} 得 80 分。"
              f"0% ≤ 收益 ≤ {_CREDIT_GAIN_HIGH:.0%} 得 60 分。"
              f"{_CREDIT_LOSS_LOW:.0%} ≤ 收益 &lt; 0% 得 35 分。"
              f"收益 &lt; {_CREDIT_LOSS_LOW:.0%} 得 15 分。")
        + "</table></div>")
    return (
        "<!DOCTYPE html><html><head><meta charset='utf-8'><style>" + _CSS +
        "</style></head><body>" + tab_bar("risk_credit") + "<div class='wrap'>"
        "<h1>⭐ 仓控模型 · 信用分</h1>"
        f"<div class='refreshbar'>🔄 刷新：{generated_at}　·　📈 行情截止：{data_as_of}</div>"
        f"<div class='note'>本页汇总 <b>{SIZING_METHODS[default_method()]['name']}</b> 的历史回验和同策略组合、同模型新口径跟踪样本。"
        "跟踪部分仅使用明确标记次日收盘成交、完整持有20段且收益有效的已回验记录，"
        "其他策略组合、旧模型、旧成交口径及来源未标记记录不计入当前评分。</div>"
        + parts + comp_table +
        "<div class='note'><b>怎么看信用分</b>　历史基础分从 50 分起，加上夏普、回撤和年化三项，结果限制在 5 至 95 分。"
        "「仅历史回验」表示还没有可用的跟踪收益，最终分等于历史基础分。"
        f"「历史与跟踪合成」按历史基础分权重 {_CREDIT_HISTORY_WEIGHT}、跟踪样本均分权重为已回验条数求加权平均。"
        "跟踪样本越多，跟踪均分对最终分的影响越大。</div></div></body></html>")
