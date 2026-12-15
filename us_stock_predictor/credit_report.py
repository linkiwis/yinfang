"""模型信用分汇总页（credit.html）：网页版信用分总览。

按模型分别展示，**严格按信用分计算层级组织、并标注重要程度**：
  第①层 初始判断（能力核心 + 实盘分合成，主体，重要程度 高）
  第②层 二次修正（概率校准 + 5日即时战绩，重要程度 中）
  第③层 专长加分（单科尖子，封顶 +8，重要程度 中）
  —— 最终算式小结 ——
  综合诊断（强势/弱势/可改进，解读层）
  边界声明（信用分不干预业务）。
数据来自 credit_score.maybe_score 的合成 scores + build_capability 的能力分明细。
"""
from __future__ import annotations

import html

from .performance_report import tab_bar, profile_file, current_profile


def _esc(s) -> str:
    return html.escape(str(s)) if s is not None else "—"


def _p0(v):
    return f"{v*100:.0f}%" if isinstance(v, (int, float)) else "—"


def _s0(v):
    return f"{v*100:+.0f}" if isinstance(v, (int, float)) else "—"


def _info(mid, cat):
    sp = (cat or {}).get(mid, {})
    return {"name": sp.get("name", mid), "short": sp.get("short", mid),
            "style": sp.get("style", ""), "desc": sp.get("desc", "")}


def _layer(title, color, bg, imp, imp_bg, imp_fg, rows):
    """层级卡片：左色条 + 层标题（含重要程度徽章）+ 行。"""
    body = "".join(f"<div class='lr'>{r}</div>" for r in rows)
    return (f"<div class='layer' style='border-left-color:{color};background:{bg}'>"
            f"<div class='lt'><span style='color:{color};font-weight:700'>{title}</span>"
            f"<span class='imp' style='background:{imp_bg};color:{imp_fg}'>{imp}</span></div>"
            f"{body}</div>")


def _diag_block(strong, weak, improve):
    return (
        "<div class='blk'><h3 style='background:#eef2f7;color:#33475b'>综合诊断 · 强势 / 弱势 / 可改进（解读层，不参与计分）</h3>"
        "<div class='bd'>"
        f"<div class='row okc'><b>强势：</b>{('；'.join(strong) if strong else '暂无突出强项')}</div>"
        f"<div class='row badc'><b>弱势：</b>{('；'.join(weak) if weak else '暂无明显弱项')}</div>"
        f"<div class='row infoc'><b>可改进：</b>{'；'.join(improve)}</div>"
        "</div></div>")


def _model_panel(mid, c, cp, cat):
    inf = _info(mid, cat)
    sc, lvl, delta = c.get("score"), c.get("level", "—"), c.get("delta")

    head = (
        f"<div class='phead'><div class='pn'>{_esc(inf['name'])}</div>"
        f"<div class='psub'>{_esc(inf['style'])}{('　' + _esc(inf['desc']) if inf['desc'] else '')}</div>"
        f"<div class='pscore'><span class='big'>{('%.0f' % sc) if isinstance(sc,(int,float)) else '—'}</span>"
        f"<span class='lv'>分　{_esc(lvl)}</span>")
    if isinstance(delta, (int, float)):
        ar = "▲" if delta > 0 else ("▼" if delta < 0 else "—")
        co = "#2e7d32" if delta > 0 else ("#c0392b" if delta < 0 else "#888")
        head += f"<span class='dl' style='color:{co}'>{ar}{abs(delta):.1f}</span>"
    head += "</div></div>"  # 闭合 pscore 与 phead（原仅一个，phead 未闭合致非首面板切换时塌陷）

    n = cp.get("n") or 0
    specs = c.get("specialties") or cp.get("specialties") or []
    doms = c.get("specialist_domains") or cp.get("specialist_domains") or []
    bonus = c.get("specialist_bonus", cp.get("specialist_bonus", 0)) or 0
    raw, base, shr = cp.get("raw_hit"), cp.get("base_up_rate"), cp.get("shrunk_hit")
    caladj, rh = (cp.get("calib_adj") or 0), cp.get("recent_hit")
    live, nv, w = c.get("live"), c.get("n_verified", 0), c.get("live_weight", 0)
    acc = c.get("accuracy")
    cap_final = c.get("capability")
    short_adj = c.get("short_adj", 0) or 0
    sa, nsh, nshc = c.get("short_accuracy"), c.get("n_short", 0), c.get("n_short_correct", 0)

    # ---------- 第①层 初始判断（主体，高） ----------
    l1 = []
    if n < 20:
        l1.append(f"<span class='warnc'>回测有效方向样本仅 {n}（&lt;20），能力核心暂缺，避免小样本封神。</span>")
    else:
        edge = (shr - base) if isinstance(shr, (int, float)) else (raw - base)
        sc_hit = 50 + edge * 100
        l1.append(f"<b>能力核心（回测先验）：方向命中 {_p0(raw)}（贝叶斯收缩 {_p0(shr)}） vs 无脑做多基准 {_p0(base)}</b>")
        l1.append(f"<span class='{'okc' if edge>=0 else 'badc'}'>→ 超额 {_s0(edge)}，能力核心 {sc_hit:.0f} 分（=50 + 超额×100）。</span>")
    if live is None:
        l1.append("<span class='mutec'>实盘 20 日验证未到期，主体暂以能力分为准（冷启动）。</span>")
    else:
        l1.append(f"<b>实盘分（跟踪后验）：命中 {acc:.0f}%（收缩 {live:.0f}），已验证 {nv} 次。</b>")
        l1.append(f"<span class='mutec'>→ 实盘权重 w={w:.2f}（n/(n+20)）；实盘越多越以实盘为准，旧模型不适应新行情会被拉低。</span>")
    L1 = _layer("第①层 · 初始判断（信用分主体）", "#0f7b4f", "#f4faf6",
                "重要程度：高", "#e6f4ea", "#0f5132", l1)

    # ---------- 第②层 二次修正（中） ----------
    l2 = []
    if n >= 20:
        if caladj:
            cg = caladj > 0
            l2.append(f"<span class='{'okc' if cg else 'badc'}'><b>概率校准 {caladj:+.1f}</b>"
                      f"（logloss {cp.get('logloss')} / Brier {cp.get('brier')}）："
                      f"{'概率可信加分' if cg else '过度自信/失准扣分'}，作用于能力核心。</span>")
        else:
            l2.append("<span class='mutec'>概率校准 0（非概率模型或无校准数据）。</span>")
    if sa is None or nsh < 1:
        l2.append("<span class='mutec'>5日即时战绩：首批尚未兑现（满 5 个交易日出第一条）。</span>")
    else:
        gain = nsh / (nsh + 8)
        l2.append(f"<span class='{'okc' if short_adj>=0 else 'badc'}'><b>5日即时战绩 {short_adj:+.1f}</b>"
                  f"（命中 {sa:.0f}% {nshc}/{nsh}、样本增益 {gain:.2f}、动态封顶 {3*gain:.1f}），作用于最终分；单次仅 ±0.2，防 2/2=100% 假象。</span>")
    L2 = _layer("第②层 · 二次修正（有限调整）", "#1a5fb4", "#f4f8fd",
                "重要程度：中", "#e8f0fb", "#14508f", l2)

    # ---------- 第③层 专长加分（单科尖子，中） ----------
    l3 = []
    if bonus > 0 and specs:
        l3.append(f"<b>单科尖子加分 +{bonus:.0f}（封顶 +8），作用于能力分：</b>")
        for s in specs[:6]:
            l3.append(f"· {_esc(s.get('name') or s.get('symbol'))}【{_esc(s.get('tier'))}】"
                      f"命中 {_p0(s.get('hit'))} vs 基准 {_p0(s.get('base'))}，超额 {_s0(s.get('edge'))}（n={s.get('n')}）")
        if doms:
            l3.append(f"领域认定：{_esc('、'.join(doms))}（同板块≥2只扛柱子）")
    else:
        l3.append("<span class='mutec'>单科尖子 0（需 n≥40、超额≥5pp、排名第1、近期未失效）。</span>")
    L3 = _layer("第③层 · 专长加分（单科尖子）", "#b8860b", "#fdf9f0",
                "重要程度：中", "#f6efdc", "#7a5a00", l3)

    # ---------- 最终算式小结 ----------
    if isinstance(sc, (int, float)):
        p = []
        if live is not None and isinstance(cap_final, (int, float)):
            base_total = w * live + (1 - w) * cap_final
            p.append(f"合成主体 <b>{base_total:.0f}</b>（= {w:.2f}×实盘{live:.0f} + {1-w:.2f}×能力{cap_final:.0f}）")
        elif isinstance(cap_final, (int, float)):
            p.append(f"合成主体 <b>{cap_final:.0f}</b>（冷启动 = 能力分）")
        p.append(f"5日战绩 <b>{short_adj:+.1f}</b>")
        p.append(f"= <b style='color:#8e44ad'>最终 {sc:.0f} 分</b>")
        formula = "<div class='formula'>" + "；".join(p) + "</div>"
    else:
        formula = "<div class='formula mutec'>样本积累中，暂无法合成最终分。</div>"

    # ---------- 综合诊断（解读层） ----------
    strong, weak, improve = [], [], []
    if specs:
        strong.append("单科尖子：" + "、".join(
            f"{_esc(s.get('name') or s.get('symbol'))}({_esc(s.get('tier'))})" for s in specs[:4]))
    if doms:
        strong.append("领域专家：" + _esc("、".join(doms)))
    if isinstance(rh, (int, float)) and rh >= 0.55:
        strong.append(f"近期（近60检验点）命中 {rh*100:.0f}%，状态在线")
    if isinstance(raw, (int, float)) and isinstance(base, (int, float)) and raw < base:
        weak.append(f"全样本跑不赢无脑做多基准（{raw*100:.0f}% vs {base*100:.0f}%）")
    if isinstance(rh, (int, float)) and rh < 0.5:
        weak.append(f"近期命中仅 {rh*100:.0f}%，可能走弱/股性变化")
    if caladj < 0:
        weak.append("概率校准为负（过度自信）")
    if n < 20:
        weak.append("有效样本不足、能力分暂缺")
    if caladj < 0:
        improve.append("重训 ML（“重训ML跑分”）改善概率校准")
    if isinstance(rh, (int, float)) and rh < 0.5:
        improve.append("近期失效：关注股性变化，可用全模型积累模式观察其它模型")
    if n < 20:
        improve.append("样本不足：多跑“全模型积累模式”积累样本外数据")
    if not improve:
        improve.append("暂无明显短板；继续跟踪实盘、定期重训以适配新行情")
    diag = _diag_block(strong, weak, improve)

    boundary = ("<div class='boundary'><b>边界声明：</b>信用分仅用于展示与模型池 / 切换页排序，"
                "不读入业务模块、<b>不干预 best 选模、不做硬门控、不自动停用模型</b>；best 由回测衰减命中率独立选取。</div>")

    return f"<div class='cpanel' id='cp_{mid}'>{head}{L1}{L2}{L3}{formula}{diag}{boundary}</div>"


def render_credit_html(credit: dict, capability: dict, generated_at: str,
                       data_as_of: str = "—", model_catalog: dict | None = None) -> str:
    credit = credit or {}
    capability = capability or {}

    def score_of(m):
        v = (credit.get(m) or {}).get("score")
        if v is None:
            v = (capability.get(m) or {}).get("score")
        return v

    ids = list(credit.keys())
    for m in capability:
        if m not in ids:
            ids.append(m)
    if model_catalog:
        ids = [m for m in ids if m in model_catalog]
    ids = [m for _, m in sorted(
        enumerate(ids),
        key=lambda pair: ((0, -score_of(pair[1]), pair[0])
                          if isinstance(score_of(pair[1]), (int, float))
                          else (1, 0, pair[0])))]

    tabs, panels = [], []
    for i, m in enumerate(ids):
        v = score_of(m)
        vs = f"{v:.0f}" if isinstance(v, (int, float)) else "—"
        sel = " selected" if i == 0 else ""
        tabs.append(
            f"<a class='ctab{sel}' id='tab_{m}' onclick=\"showCredit('{m}')\">"
            f"{_esc(_info(m, model_catalog)['name'])} {vs}</a>")
        panels.append(_model_panel(m, credit.get(m, {}), capability.get(m, {}), model_catalog))
    if ids:  # 首个面板默认显示（无 JS 也可见），其余由 showCredit 切换
        panels[0] = panels[0].replace(
            f"<div class='cpanel' id='cp_{ids[0]}'>",
            f"<div class='cpanel show' id='cp_{ids[0]}'>", 1)
    # 朴素同页切换：点按钮只隐藏/显示对应面板，不滚动、不跳锚点、页面不乱跳

    return f"""<!DOCTYPE html><html lang='zh-CN'><head><meta charset='utf-8'>
<title>模型信用分汇总 · {generated_at}</title>
<style>
body{{font-family:'Microsoft YaHei',sans-serif;margin:0;background:#f5f6f8;color:#1f2d3d}}
.wrap{{max-width:1000px;margin:0 auto;padding:20px}}
h1{{font-size:22px;margin:6px 0}}
.refreshbar{{background:#eef4fb;border:1px solid #b9cdea;color:#274c77;border-radius:6px;padding:8px 12px;font-size:12px;margin:10px 0;line-height:1.6}}
.note{{font-size:12.5px;color:#555;line-height:1.7;background:#fff;border:1px solid #e3e7ee;border-radius:8px;padding:10px 12px}}
.tabs{{display:flex;flex-wrap:wrap;gap:6px;margin:14px 0}}
.ctab{{padding:8px 14px;border:1px solid #d4dae5;border-radius:8px;background:#eef1f6;cursor:pointer;font-size:12.5px;font-weight:600;color:#333;text-decoration:none;display:inline-block}}
.ctab:hover{{background:#8e44ad;color:#fff;border-color:#8e44ad}}
.ctab.selected{{background:#8e44ad;color:#fff;border-color:#8e44ad}}
.cpanel{{display:none;margin:18px 0}}
.cpanel.show{{display:block}}
.phead{{background:#fff;border:1px solid #e3e7ee;border-radius:8px;padding:12px 14px;margin-bottom:6px}}
.pn{{font-size:17px;font-weight:700}} .psub{{font-size:11.5px;color:#888;margin:3px 0 6px}}
.big{{font-size:30px;font-weight:700;color:#8e44ad}} .lv{{font-size:13px;font-weight:600;color:#444;margin-left:6px}}
.dl{{font-size:12px;font-weight:600;margin-left:10px}}
.layer{{border-left:4px solid #0f7b4f;border-radius:0 8px 8px 0;padding:8px 12px;margin:9px 0}}
.lt{{display:flex;justify-content:space-between;align-items:center;font-size:13px;margin-bottom:3px}}
.imp{{border-radius:9px;padding:1px 9px;font-size:11px;font-weight:700}}
.lr{{font-size:12.5px;line-height:1.55;padding:2px 0}}
.formula{{background:#fff;border:1px dashed #c9a7dd;border-radius:8px;padding:9px 12px;margin:10px 0;font-size:12.5px;line-height:1.7;color:#333}}
.blk{{border:1px solid #e3e7ee;border-radius:8px;margin:9px 0;background:#fff;overflow:hidden}}
.blk h3{{margin:0;padding:8px 12px;font-size:13px;text-align:left}}
.bd{{padding:6px 12px 9px}}
.row{{font-size:12.5px;line-height:1.55;padding:3px 0;text-align:left}}
.okc{{color:#1d6b43}} .badc{{color:#a63232}} .warnc{{color:#9a6a00}}
.mutec{{color:#999}} .infoc{{color:#1f4e9c}}
.boundary{{background:#eef6ef;border:1px solid #cfe6d4;color:#2c5e3c;border-radius:8px;padding:9px 12px;font-size:12.5px;line-height:1.7;margin:10px 0}}
a{{color:#1f4e9c}}
</style></head><body>{tab_bar('credit')}<div class='wrap'>
<h1>模型信用分汇总</h1>
<div class='refreshbar'>🔄 报告刷新：{generated_at}　·　📈 行情数据截止：{data_as_of}（最近收盘交易日）　·　每次运行自动重算，latest 入口始终指向最新批次</div>
<div class='note'>本页按信用分<b>计算层级</b>呈现（第①层初始主体 → 第②层二次修正 → 第③层专长加分），并标注各因素<b>重要程度</b>；其后为综合诊断与边界声明。信用分仅用于展示与排序，<b>不干预 best 选模、不做硬门控、不自动停用模型</b>。点击下方模型按钮切换。</div>
<div class='tabs'>{''.join(tabs)}</div>
{''.join(panels)}
<div class='note'>相关页面：<a href='{profile_file("models", current_profile())}'>模型对比 / 预测正确率</a> · <a href='{profile_file("live", current_profile())}'>实盘跟踪记录</a>。仅供学习研究，模型观点不构成投资建议。</div>
</div>
<script>
function showCredit(m){{
  document.querySelectorAll('.cpanel').forEach(function(p){{p.classList.toggle('show', p.id==='cp_'+m);}});
  document.querySelectorAll('.ctab').forEach(function(t){{t.classList.toggle('selected', t.id==='tab_'+m);}});
}}
</script>
</body></html>"""
