"""报告渲染：单文件 HTML（内联样式）+ Markdown。

HTML 主报告支持「模型视角切换」：顶部按钮可在 主评级融合视角 与 6 个独立模型
（rule/logreg/momentum/meanrev/ensemble）之间切换；切换后全标总览表与个股详情
均改为该模型对全部股票的评级/方向/20日概率/评分/观点，并按该模型评分重排。
数据一次性渲染，纯 CSS + 原生 JS 切换，离线单文件可用。
"""
from __future__ import annotations

import html

from .model_registry import catalog_order

RATING_COLOR = {
    "强烈看多": "#c0392b", "看多": "#e67e22", "中性": "#7f8c8d",
    "看空": "#27ae60", "强烈看空": "#1e8449",
}

# 模型按钮 / 窄列里用的短名
SHORT = {
    "rule": "规则多因子", "logreg": "逻辑回归", "nn": "神经网络", "momentum": "动量",
    "meanrev": "均值回归", "ensemble": "集成投票",
}


def _pct(x, nd=2):
    return "—" if x is None else f"{x*100:+.{nd}f}%"


def _num(x, nd=2):
    return "—" if x is None else f"{x:.{nd}f}"


def _esc(s):
    return html.escape(str(s))


def _overview_rows(results, quotes):
    rows = []
    for r in sorted(results, key=lambda x: -(x["prediction"]["total_score"] or 0)):
        sym = r["symbol"]
        q = quotes.get(sym, {})
        p = r["prediction"]
        price = q.get("price") or r["snapshot"]["close"]
        chg = q.get("pct_chg")
        rows.append({
            "sym": sym, "name": r["name"], "price": price, "chg": chg,
            "rating": p["rating"], "total": p["total_score"],
            "tech": p["tech_score"], "sent": p["sentiment_score"],
            "conf": p["confidence_label"], "target": p["target_price"],
            "stop": p["stop_price"], "rr": p["risk_reward"],
            "upside": p.get("upside_pct"), "downside": p.get("downside_pct"),
            "ml20": p.get("ml_prob_20d"), "ml60": p.get("ml_prob_60d"),
            "cred": p.get("model_credibility"),
            "model_note": r.get("used_model_note", ""),
        })
    return rows


def _active_model(results) -> str:
    for r in results:
        p = r.get("prediction", {})
        if p.get("active_model_name"):
            return p["active_model_name"]
    return "规则多因子打分"


def _dir_label(d) -> str:
    try:
        return {1: "看多", 0: "中性", -1: "看空"}.get(int(d), "—")
    except (TypeError, ValueError):
        return "—"


def _model_ids(results) -> list[str]:
    """报告中实际存在预测值的模型（按模型池 catalog 顺序，含第三方插件）。"""
    have = set()
    for r in results:
        have |= set((r["prediction"].get("model_predictions") or {}).keys())
    order = catalog_order()
    oset = set(order)
    return [m for m in order if m in have] + [m for m in sorted(have) if m not in oset]


def _model_names(results) -> dict[str, str]:
    names = {}
    for r in results:
        for mid, m in (r["prediction"].get("model_predictions") or {}).items():
            names.setdefault(mid, m.get("model_name") or SHORT.get(mid, mid))
    return names


def _prob_txt(prob) -> str:
    return f"{prob*100:.0f}%" if isinstance(prob, (int, float)) else "—"


def _pick_conf(p: dict):

    """best 模式下挂在主评级 pred 上的选用可信度量化（仅主评级视角有值）。"""

    return p.get("pick_conf")





def _pick_badge(p: dict) -> str:

    """总览/标题处的小徽章（四级可信度）。"""

    pc = _pick_conf(p)

    if not pc:

        return ""

    return (f"<span style='display:inline-block;margin-left:6px;padding:1px 7px;border-radius:9px;"

            f"font-size:11px;color:#fff;background:{pc['color']};white-space:nowrap'>"

            f"{pc['badge']}{_esc(pc['tier_name'])}</span>")





def _pc_pct(x, nd=1) -> str:

    return f"{x*100:.{nd}f}%" if isinstance(x, (int, float)) else "—"





def _pc_pp(x, nd=1) -> str:

    return f"{x*100:+.{nd}f}pp" if isinstance(x, (int, float)) else "—"





def _conf_cell(p: dict) -> str:

    """置信度单元格：与选用可信度联动着色（lucky 红/caution 橙/robust 绿/consensus 蓝）。"""

    pc = _pick_conf(p)

    lab = p.get("confidence_label", "")

    if pc:

        return f"<td class='r' style='color:{pc['color']};font-weight:700'>{lab}</td>"

    return f"<td class='r'>{lab}</td>"





def _pick_conf_block(p: dict) -> str:

    """个股详情的“best 选用可信度”量化块（仅主评级融合视角显示）。"""

    pc = _pick_conf(p)

    if not pc:

        return ""

    col = pc["color"]

    rn = pc.get("recent_n") if isinstance(pc.get("recent_n"), int) else 0

    if isinstance(pc.get("recent"), (int, float)) and rn >= 20:

        rec_txt = f"{_pc_pct(pc['recent'])}（{rn}）"

    else:

        rec_txt = f"样本不足（{rn}&lt;20）"

    rows = [

        ("衰减加权命中", _pc_pct(pc.get("decay"))),

        ("近60检验点命中", rec_txt),

        ("3年全样本命中", f"{_pc_pct(pc.get('hit3y'))}（{pc.get('n3y')}）"),

        ("无脑做多基准", _pc_pct(pc.get("base"))),

        ("超额 edge", _pc_pp(pc.get("edge"))),

        ("Bonferroni 校正 p", _pc_pct(pc.get("p_adj"))),

        ("Wilson 命中下界", _pc_pct(pc.get("wilson_lo"))),

        ("多模型期望虚高", _pc_pp(pc.get("inflate"))),

    ]

    tds = "".join(f"<tr><th>{k}</th><td class='r'>{v}</td></tr>" for k, v in rows)

    rbc = p.get("rating_before_conf")

    adj_head = ""

    if rbc and rbc != p.get("rating"):

        adj_head = (f"<div style='margin-top:5px;color:{col};font-weight:700'>"

                    f"已按选用可信度把评级由「{_esc(rbc)}」保守收档为「{_esc(p.get('rating', ''))}」、"

                    f"方向暂置中性（不翻转模型信号，仅降风险敞口）。</div>")

    adj = p.get("conf_adj_note", "")

    return (

        f"<div class='mv' data-m='active' style='margin:6px 0 10px;padding:9px 12px;border:1px solid {col};"

        f"border-radius:8px;background:{col}14;font-size:12.5px'>"

        f"<div style='font-weight:700;color:{col};font-size:13.5px'>best 选用可信度：{pc['badge']} {_esc(pc['tier_name'])}"

        f"<span class='dim' style='font-weight:400;margin-left:8px'>（同台 {pc.get('M')} 个候选模型；不拒绝模型，"

        f"仅标记随机极值/假冠军风险）</span></div>"

        f"<table class='fac' style='margin:6px 0;display:inline-table;min-width:560px'>{tds}</table>"

        f"<div class='dim'>{_esc(pc.get('label', ''))}</div>"

        f"{adj_head}<div style='margin-top:3px'>{_esc(adj)}</div></div>")





def _model_compare_html(p: dict, view_mid: str | None = None) -> str:
    """五模型当下预测对照表：每个模型一行，主评级模型高亮（全模型积累时五模型均独立记录）。"""
    mp = p.get("model_predictions") or {}
    if not mp:
        return ""
    active = p.get("active_model")
    rows = []
    for mid, m in mp.items():
        is_active = (mid == active)
        rcol = RATING_COLOR.get(m.get("rating", ""), "#333")
        prob = m.get("prob20")
        prob_txt = _prob_txt(prob)
        bg = "background:#fff2dc;" if is_active else ""
        tag = "<b>★ 主评级</b>" if is_active else ""
        rows.append(
            f"<tr class='cmprow' data-mcm='{mid}' style='{bg}'><td>{tag} <b>{_esc(m.get('model_name', mid))}</b></td>"
            f"<td class='r' style='color:{rcol};font-weight:700'>{_esc(m.get('rating', '—'))}</td>"
            f"<td class='r'>{_dir_label(m.get('direction', 0))}</td>"
            f"<td class='r'>{prob_txt}</td>"
            f"<td class='r'>{m.get('score', '—')}</td></tr>")
    return (
        "<details open><summary><b>各模型当下预测对照"
        "（各模型独立判断、分别记录并跟踪命中率）</b></summary>"
        "<table class='cmp' style='font-size:12.5px;margin-top:6px'>"
        "<tr><th>模型</th><th>评级</th><th>方向</th><th>20日上涨概率</th><th>评分(0-100)</th></tr>"
        + "".join(rows) + "</table></details>")


def _model_compare_md(p: dict) -> list[str]:
    """Markdown 版五模型对照表，返回行列表（★=本股主评级）。"""
    mp = p.get("model_predictions") or {}
    if not mp:
        return []
    active = p.get("active_model")
    out = ["", "**各模型当下预测对照**（★=本股主评级；各模型均独立记录并分别跟踪命中率）：", "",
           "| 模型 | 评级 | 方向 | 20日上涨概率 | 评分 |",
           "|---|---|---|---:|---:|"]
    for mid, m in mp.items():
        is_active = (mid == active)
        prob = m.get("prob20")
        pt = _prob_txt(prob)
        name = ("★ " if is_active else "") + str(m.get("model_name", mid)) + ("（主评级）" if is_active else "")
        out.append(f"| {name} | {m.get('rating', '—')} | {_dir_label(m.get('direction', 0))} | {pt} | {m.get('score', '—')} |")
    return out


# ---- 模型视角切换所用的静态 CSS / JS（普通字符串，单花括号，注入 f-string）----
_HTML_STYLE = """
body{font-family:'Microsoft YaHei',Arial,sans-serif;margin:0;background:#f5f6f8;color:#222;line-height:1.55}
.wrap{max-width:1080px;margin:0 auto;padding:24px}
h1{font-size:24px;margin:0 0 6px} .dim{color:#888;font-size:12px}
table{border-collapse:collapse;width:100%;background:#fff;margin:8px 0;font-size:13px}
th,td{border:1px solid #e3e5ea;padding:6px 8px;text-align:left}
th{background:#f0f2f5} .r{text-align:right}
.view{background:#fff8e6;border-left:4px solid #f0ad4e;padding:10px 14px;margin:10px 0;font-size:13.5px;border-radius:4px}
.grid{display:grid;grid-template-columns:1fr 1.2fr;gap:14px;align-items:start}
.kv td:first-child{color:#555} .fac td:nth-child(2),.fac td:nth-child(3){text-align:right}
.news li{margin:4px 0;font-size:13px} a{color:#2c5aa0;text-decoration:none} a:hover{text-decoration:underline}
.banner{background:#fdecea;border:1px solid #f5c6cb;color:#8a1f11;padding:8px 14px;border-radius:6px;font-size:12.5px;margin:10px 0}
.cred{background:#eef4ff;border:1px solid #c7d8f5;color:#234;padding:9px 14px;border-radius:6px;font-size:13px;margin:10px 0}
.cred a{color:#1f4e9c}
summary{cursor:pointer;margin:8px 0} h2{margin-top:26px;border-bottom:2px solid #ddd;padding-bottom:6px}
/* 模型视角切换 */
.mswitch{background:#fff;border:1px solid #d8e0ee;border-radius:10px;padding:12px 14px;margin:12px 0}
.mswitch .mslab{font-weight:700;font-size:14px;margin-right:6px}
.mbtn{background:#eef2f8;border:1px solid #cfd9ea;border-radius:18px;padding:7px 15px;margin:4px 6px 4px 0;font-family:inherit;font-size:13px;font-weight:700;color:#1f4e9c;cursor:pointer}
.mbtn:hover{border-color:#1f4e9c}
.mbtn.on{background:#0f7b4f;color:#fff;border-color:#0f7b4f}
.mbtn small{display:block;font-weight:400;font-size:10.5px;opacity:.85}
.mcur{font-size:12.5px;color:#555;margin:2px 0 0}
.mv{display:none!important}
/*__MODEL_VIEW_CSS__*/
"""

_HTML_SCRIPT = """
function setModel(m){
  document.body.className = document.body.className.replace(/\\bview-[a-z]+/g,'').trim() + ' view-' + m;
  document.querySelectorAll('.mbtn').forEach(function(b){ b.classList.toggle('on', b.getAttribute('data-m')===m); });
  var nm='',sub='';
  var on=document.querySelector('.mbtn[data-m="'+m+'"]');
  if(on){ nm=on.getAttribute('data-fullname')||on.textContent; }
  var c=document.getElementById('curModel'); if(c && nm) c.textContent=nm;
  var s=document.getElementById('curModelSub');
  if(s){ s.textContent = (m==='active')
    ? '主评级（融合情绪后的最终采用结论）；目标价/止损/技术/情绪列均为此口径。'
    : ('当前为「'+nm+'」模型对全部股票的独立预测（纯模型分，未融合情绪）；技术/情绪/目标价/止损列仍为客观值或主评级口径。'); }
  function scoreOf(el){ var v=parseFloat(el.getAttribute('data-score-'+m)); return isNaN(v)?-1:v; }
  function sortWithin(parentSel,itemSel){
    var p=document.querySelector(parentSel); if(!p) return;
    var items=Array.prototype.slice.call(p.querySelectorAll(itemSel));
    items.sort(function(a,b){ return scoreOf(b)-scoreOf(a); });
    items.forEach(function(it){ p.appendChild(it); });
  }
  sortWithin('#ovbody','tr.orow');
  sortWithin('#secbody','div.stksec');
  if(location.hash !== '#m-'+m){ history.replaceState(null,'','#m-'+m); }
}
window.addEventListener('DOMContentLoaded',function(){
  var h=(location.hash||'').replace('#m-','');
  var valid=Array.prototype.slice.call(document.querySelectorAll('.mbtn')).some(function(b){return b.getAttribute('data-m')===h;});
  setModel(valid?h:'active');
});
"""


def render_html(results, market_sent, run_meta: dict, quotes: dict,
                generated_at: str, cred: dict | None = None, *, page_context=None) -> str:
    page_context = page_context or {}
    try:
        from . import datastore as _ds
        _as_of = page_context.get('data_as_of') or _ds.data_as_of() or "—"
    except Exception:
        _as_of = "—"
    mids = _model_ids(results)
    names = _model_names(results)
    # 各模型视角的显隐/高亮 CSS 按 ORDER 动态生成（新增模型无需再改这里）
    _lines = ['body.view-%s .mv[data-m="%s"]{display:revert!important}' % (m, m)
              for m in (["active"] + mids)]
    _lines.append("table.cmp tr.cmprow{background:transparent}")
    _lines.append(",\n".join('body.view-%s table.cmp tr.cmprow[data-mcm="%s"]' % (m, m)
                             for m in mids) + "{background:#e7f4ec!important}")
    model_view_css = "\n".join(_lines)
    active_mid = next((r["prediction"].get("active_model") for r in results
                       if r["prediction"].get("active_model")), "ensemble")

    # ---- 全标总览行（评级/评分/概率/模型列做六视角 span，tr 带各模型评分用于重排）----
    trs = []
    for r in sorted(results, key=lambda x: -(x["prediction"]["total_score"] or 0)):
        sym = r["symbol"]
        q = quotes.get(sym, {})
        p = r["prediction"]
        mp = p.get("model_predictions") or {}
        price = q.get("price") or r["snapshot"]["close"]
        chg = _pct((q.get("pct_chg") or 0) / 100) if q.get("pct_chg") is not None else "—"
        ml20, ml60 = p.get("ml_prob_20d"), p.get("ml_prob_60d")
        ml_active = (f"{ml20*100:.0f}%/{ml60*100:.0f}%" if ml20 is not None and ml60 is not None else "—")

        score_attrs = f"data-score-active='{p['total_score']}'"
        for mid in mids:
            score_attrs += f" data-score-{mid}='{(mp.get(mid) or {}).get('score', -1)}'"

        # 评级（各视角，自带颜色）
        rating_spans = f"<span class='mv' data-m='active' style='color:{RATING_COLOR.get(p['rating'], '#333')};font-weight:700'>{p['rating']}</span>"
        for mid in mids:
            m = mp.get(mid) or {}
            rc = RATING_COLOR.get(m.get("rating", ""), "#333")
            rating_spans += (f"<span class='mv' data-m='{mid}' style='color:{rc};font-weight:700'>"
                             f"{_esc(m.get('rating', '—'))}<br><span class='dim' style='font-size:11px'>{_dir_label(m.get('direction', 0))}</span></span>")
        # 模型 / 方向列
        raw_note = r.get("used_model_note", "") or ""
        if raw_note in ("默认模型", "默认", ""):
            # 全模型积累模式：直接显示该股实际主评级模型短名，而不是含糊的“默认模型”
            note_active = p.get("active_model_name", "默认")
        else:
            note_active = raw_note
        model_spans = f"<span class='mv dim' data-m='active' style='font-size:11px'>{_esc(note_active)}{_pick_badge(p)}</span>"
        for mid in mids:
            star = "★ " if mid == active_mid else ""
            model_spans += (f"<span class='mv' data-m='{mid}' style='font-size:11.5px;font-weight:700'>"
                            f"{star}{_esc((mp.get(mid) or {}).get('model_name', mid))}</span>")
        # 综合分 / 模型评分
        score_spans = f"<span class='mv' data-m='active'>{_num(p['total_score'], 1)}</span>"
        for mid in mids:
            score_spans += f"<span class='mv' data-m='{mid}'>{(mp.get(mid) or {}).get('score', '—')}</span>"
        # ML / 模型 20 日概率
        prob_spans = f"<span class='mv' data-m='active'>{ml_active}<br><span class='dim'>20日/60日</span></span>"
        for mid in mids:
            prob_spans += (f"<span class='mv' data-m='{mid}'>{_prob_txt((mp.get(mid) or {}).get('prob20'))}"
                           f"<br><span class='dim'>20日</span></span>")

        trs.append(f"""<tr class='orow' data-sym='{sym}' {score_attrs}>
<td><b>{sym}</b><br><span class='dim'>{_esc(r['name'])}</span></td>
<td class='r'>{price:.2f}<br><span class='dim'>{chg}</span></td>
<td>{rating_spans}</td>
<td class='r'>{model_spans}</td>
<td class='r'>{score_spans}</td>
<td class='r'>{p['tech_score']}</td>
<td class='r'>{p['sentiment_score']}</td>
{_conf_cell(p)}
<td class='r'>{prob_spans}</td>
<td class='r'>{_num(p['target_price'])}<br><span class='dim'>{_pct(p.get('upside_pct'))}</span></td>
<td class='r'>{_num(p['stop_price'])}<br><span class='dim'>{_pct(p.get('downside_pct'))}</span></td>
<td class='r'>{_num(p['risk_reward'])}<br><span class='dim'>净 {_num(p.get('risk_reward_net'))}</span></td></tr>""")

    # ---- 个股详情（每只股票包进 .stksec，带各模型评分用于切换后重排）----
    sections = []
    for r in sorted(results, key=lambda x: -(x["prediction"]["total_score"] or 0)):
        p, st, rs = r["prediction"], r["sentiment"], r["returns"]
        mp = p.get("model_predictions") or {}
        fac_rows = "".join(
            f"<tr><td>{_esc(f['factor'])}</td>"
            f"<td class='r'>{f['value']:+.2f}</td>"
            f"<td class='r'>{f['weight']:.2f}</td>"
            f"<td>{_esc(f['detail'])}</td></tr>" for f in p["factors"])
        news_rows = ""
        for a in st["articles"][:8]:
            news_rows += (f"<li><span class='dim'>{a['time'].strftime('%m-%d %H:%M')} "
                          f"[{_esc(a['media'])}] 情绪{a['sent_score']:+.1f}</span> "
                          f"<a href='{_esc(a['url'])}' target='_blank'>{_esc(a['title'])}</a></li>")
        if not news_rows:
            news_rows = "<li class='dim'>时间窗内未检索到公司专属新闻</li>"
        sc = r.get("scenario_20") or {}
        sc60 = r.get("scenario_60") or {}

        score_attrs = f"data-score-active='{p['total_score']}'"
        for mid in mids:
            score_attrs += f" data-score-{mid}='{(mp.get(mid) or {}).get('score', -1)}'"

        # h2 标题评级行（六视角）
        head_spans = (f"<span class='mv' data-m='active' style='font-size:15px;color:{RATING_COLOR.get(p['rating'], '#333')}'>"
                      f"{p['rating']} · 综合 {_num(p['total_score'], 1)} · 置信度{p['confidence_label']}{_pick_badge(p)}</span>")
        for mid in mids:
            m = mp.get(mid) or {}
            rc = RATING_COLOR.get(m.get("rating", ""), "#333")
            head_spans += (f"<span class='mv' data-m='{mid}' style='font-size:15px;color:{rc}'>"
                           f"{_esc(m.get('rating', '—'))} · {_esc(m.get('model_name', mid))}评分 {m.get('score', '—')} · "
                           f"方向{_dir_label(m.get('direction', 0))} · 20日概率{_prob_txt(m.get('prob20'))}</span>")

        # 主评级模型徽章行（六视角）
        note = r.get("used_model_note", "")
        badge_active = (f"<span style='display:inline-block;background:#eef5ff;border:1px solid #4a90d9;color:#1a5fb4;"
                        f"border-radius:12px;padding:2px 12px;font-size:12px'>本股主评级模型：<b>{_esc(p.get('active_model_name', '规则多因子打分'))}</b>"
                        + (("　｜　" + _esc(note)) if note and note != "默认模型" else "") + "</span>")
        badge_views = f"<span class='mv' data-m='active'>{badge_active}</span>"
        for mid in mids:
            star = "　★ 本股主评级模型" if mid == active_mid else ""
            badge_views += (f"<span class='mv' data-m='{mid}'><span style='display:inline-block;background:#eafaf1;"
                            f"border:1px solid #0f7b4f;color:#0f7b4f;border-radius:12px;padding:2px 12px;font-size:12px'>"
                            f"正在查看模型视角：<b>{_esc(names.get(mid, mid))}</b>{star}</span></span>")

        # 模型观点（六视角：active 用融合 view，其余用各模型 reasons）
        view_views = f"<div class='mv' data-m='active'><b>模型观点：</b>{_esc(p['view'])}</div>"
        for mid in mids:
            m = mp.get(mid) or {}
            lis = "".join(f"<li>{_esc(x)}</li>" for x in (m.get("reasons") or [])) or "<li class='dim'>—</li>"
            view_views += (f"<div class='mv' data-m='{mid}'><b>{_esc(names.get(mid, mid))} 观点：</b>"
                           f"<ul style='margin:4px 0 0 18px;padding:0'>{lis}</ul></div>")

        sections.append(f"""
<div class='stksec' data-sym='{r['symbol']}' {score_attrs}>
<h2 id='{r['symbol']}'>{_esc(r['name'])}（{r['symbol']}） {head_spans}</h2>
<div style='margin:4px 0 8px'>{badge_views}</div>
{_pick_conf_block(p)}
<div class='view'>{view_views}</div>
{_model_compare_html(p)}
<div class='grid'>
<div><table class='kv'>
<tr><th>指标</th><th>数值</th></tr>
<tr><td>最新收盘（{r['snapshot']['date']}）</td><td class='r'>{r['snapshot']['close']:.2f}</td></tr>
<tr><td>5日 / 20日 / 60日收益</td><td class='r'>{_pct(rs.get('ret_5d'))} / {_pct(rs.get('ret_20d'))} / {_pct(rs.get('ret_60d'))}</td></tr>
<tr><td>年初至今 / 近一年</td><td class='r'>{_pct(rs.get('ret_ytd'))} / {_pct(rs.get('ret_252d'))}</td></tr>
<tr><td>年化收益 / 年化波动</td><td class='r'>{_pct(rs.get('annual_return'))} / {_pct(rs.get('annual_volatility'))}</td></tr>
<tr><td>夏普 / Calmar</td><td class='r'>{_num(rs.get('sharpe'))} / {_num(rs.get('calmar'))}</td></tr>
<tr><td>最大回撤（区间）</td><td class='r'>{_pct(rs.get('max_drawdown'))}（{rs.get('mdd_span', '—')}）</td></tr>
<tr><td>Beta / 年化Alpha / 与基准相关性</td><td class='r'>{_num(rs.get('beta'))} / {_pct(rs.get('alpha_annual'))} / {_num(rs.get('corr_spy'))}</td></tr>
<tr><td>20日支撑 / 压力</td><td class='r'>{p['support_20d']} / {p['resist_20d']}</td></tr>
<tr><td>目标空间 / 止损空间</td><td class='r'>{_pct(p.get('upside_pct'))} / {_pct(p.get('downside_pct'))}（盈亏比 {p['risk_reward']}）</td></tr>
<tr><td>ML 上涨概率(20日/60日)</td><td class='r'>{_pct(p.get('ml_prob_20d'), 0) if p.get('ml_prob_20d') is not None else '—'} / {_pct(p.get('ml_prob_60d'), 0) if p.get('ml_prob_60d') is not None else '—'}（本评级历史胜率 {_pct(p.get('hist_rating_winrate'), 0) if p.get('hist_rating_winrate') is not None else '—'}）</td></tr>
<tr><td>20日持有上涨概率(扣费后,统计估计)</td><td class='r'>{_pct(sc.get('p_up'), 1)}，净期望{_pct(sc.get('expected_return'))}<br><span class='dim'>毛期望 {_pct(sc.get('expected_return_gross'))}（已扣一次往返）</span></td></tr>
<tr><td>60日持有上涨概率(统计估计)</td><td class='r'>{_pct(sc60.get('p_up'), 1)}，期望{_pct(sc60.get('expected_return'))}</td></tr>
</table></div>
<div><img src='{r['symbol']}_chart.png' style='max-width:100%;border:1px solid #ddd;border-radius:6px'></div>
</div>
<details open><summary><b>技术因子明细</b></summary>
<table class='fac'><tr><th>因子</th><th>多空值[-1,1]</th><th>权重</th><th>解读</th></tr>{fac_rows}</table></details>
<details open><summary><b>相关新闻（近窗 {st['n_articles']} 条，情绪 {st['label']} {st['score']:+.0f}）</b>　｜　新闻影响分 <b style="color:{'#1a9850' if st.get('news_impact',0)>0 else ('#d73027' if st.get('news_impact',0)<0 else '#555')}">{st.get('news_impact_label','中性')} {st.get('news_impact',0):+.0f}</b>（{st.get('n_sources',0)}源交叉·同向{int(st.get('news_agreement',0)*100)}%·最新{((str(int(st['freshest_age_hours']))+'h') if isinstance(st.get('freshest_age_hours'),(int,float)) else '—')}）</summary>
<div class='dim' style='font-size:12px;margin:2px 0'>新闻对评级：{_esc(str(p.get('news_adj_note','新闻中性，维持原评级')))}；修正前 {p.get('rating_before_news','—')} → <b>{p.get('rating','—')}</b></div>
<ul class='news'>{news_rows}</ul></details>
</div>
""")

    # ---- 模型视角切换按钮条 ----
    active_name = _active_model(results)
    btns = [f"<button type='button' class='mbtn' data-m='active' data-fullname='{_esc(active_name)}（主评级融合）' onclick=\"setModel('active')\">★ 主评级融合<small>软件最终采用</small></button>"]
    for mid in mids:
        nm = names.get(mid, mid)
        btns.append(f"<button type='button' class='mbtn' data-m='{mid}' data-fullname='{_esc(nm)}' onclick=\"setModel('{mid}')\">"
                    f"{_esc(nm)}</button>")
    switcher = (
        "<div class='mswitch'><span class='mslab'>模型视角切换：</span>"
        + "".join(btns)
        + "<div class='mcur'>点选某个模型，全标总览与个股详情即切换为<b>该模型对全部股票的独立预测</b>，并按该模型评分从高到低重排；各模型预测彼此独立、分别记录跟踪。</div>"
          "<div class='mcur' id='curModelSub'></div></div>")

    cred_banner = ""
    if cred and cred.get("level"):
        cmap = {"高": "#c0392b", "中": "#e67e22", "低": "#7f8c8d", "样本不足": "#999"}
        cc = cmap.get(cred["level"], "#666")
        cred_banner = f"""<div class='cred'>模型可信度（{cred.get('n', 0)} 个历史样本外检验点）：
<b style='color:{cc}'>{cred['level']}</b> ｜ 规则方向命中率 <b>{_pct(cred.get('rule_hit'))}</b>、
机器学习命中率 <b>{_pct(cred.get('ml_hit'))}</b>、同期无脑做多胜率 {_pct(cred.get('base_up'))} ｜
<a href='backtest.html'>查看预测成功率日期曲线与回测详情 →</a></div>"""

    # 大盘新闻来源/权威/新鲜度（透明化：判断新闻是否实时、来源是否权威、是否在用本地缓存）
    _ns = market_sent.get('n_sources', 0); _na = market_sent.get('n_authority', 0)
    _ne = market_sent.get('n_en', 0); _ft = market_sent.get('freshest_time', '')
    _fa = market_sent.get('freshest_age_hours')
    _parts = []
    if _ns: _parts.append(f'独立来源 <b>{_ns}</b> 家')
    if _na: _parts.append(f'国际权威CNBC/MarketWatch <b>{_na}</b> 条')
    if _ne: _parts.append(f'英文 {_ne} 条')
    _fresh = (f'，最新新闻 {_ft}' + (f'（{_fa:.0f}小时前）' if _fa is not None else '')) if _ft else ''
    _warn = ("<span style='color:#c0392b;font-weight:bold'>　⚠ 在线新闻源可能受限，含本地缓存，新闻或非最新</span>"
             if (_fa is not None and _fa > 12) else '')
    news_meta_html = ('（' + '，'.join(_parts) + _fresh + '）' + _warn) if (_parts or _warn) else ''

    return f"""<!DOCTYPE html><html lang='zh-CN'><head><meta charset='utf-8'>
<title>美股预测分析报告 {run_meta['run_id']}</title>
<style>{_HTML_STYLE.replace('/*__MODEL_VIEW_CSS__*/', model_view_css)}</style></head><body class='view-active'><div class='wrap'>
<h1>美股市场扫描与预测分析报告</h1>
<div id='factor-pack-context' class='dim'>因子组合：<b>{_esc((run_meta.get('factor_pack') or {}).get('name', '原版8因子'))}</b> ｜ {_esc((run_meta.get('factor_pack') or {}).get('description', '原版算法'))}。{'规则技术分仍为原8；28因子作用于逻辑回归及相关集成、best和仓控。' if run_meta.get('factor_pack') else ''}</div>
<div class='dim'>运行批次 {run_meta['run_id']} ｜ 生成时间 {generated_at} ｜ 行情截止 {_as_of} ｜ 日度best截止 {run_meta.get('best_date') or '—'} ｜ 当前预测模型：<b id='curModel' style='color:#0f7b4f'>{_esc(active_name)}</b> ｜ 数据源：东方财富(行情/中文新闻)、腾讯/新浪(快照)、CNBC/MarketWatch(国际权威英文新闻) ｜ 基准：{run_meta.get('benchmark', 'SPY')} ｜ 运行模式：{run_meta.get('run_mode', '全模型积累模式')} ｜ 启动集：{_esc((run_meta.get('launch_set') or {}).get('name', '—'))} ｜ <a href='performance.html'>模型表现中心</a> ｜ <a href='{_esc(page_context.get("gray_link", "../../research/gray/gray_index.html"))}'>灰度测试</a></div>
<div class='banner'>风险提示：本报告由规则模型+机器学习基于公开数据自动生成，仅供学习研究，<b>不构成任何投资建议</b>，历史表现与统计概率不代表未来收益。市场有风险，决策需谨慎。</div>
{cred_banner}
{switcher}
<h2>一、全标的总览</h2>
<p>大盘新闻情绪：<b>{market_sent.get('label', '—')}（{market_sent.get('score', 0):+.0f}）</b>，新闻影响 <b style="color:{'#1a9850' if market_sent.get('news_impact',0)>0 else ('#d73027' if market_sent.get('news_impact',0)<0 else '#555')}">{market_sent.get('news_impact_label','中性')} {market_sent.get('news_impact',0):+.0f}</b>，
近窗共 {market_sent.get('n_articles', 0)} 条美股全局新闻 {news_meta_html}</p>
<table><thead><tr><th>标的</th><th>现价/涨跌</th><th>评级/方向</th><th>当前模型</th><th>模型评分</th><th>技术分</th><th>情绪分</th><th>置信度</th><th>上涨概率</th><th>目标价</th><th>止损价</th><th>盈亏比</th></tr></thead>
<tbody id='ovbody'>{''.join(trs)}</tbody></table>
<div style='margin:12px 0 22px;padding:13px 16px;border:1px solid #d9d8d2;border-radius:11px;background:#fbfaf6;font-size:12.5px;line-height:1.65'>
<div style='font-weight:700;font-size:14px;margin-bottom:5px'>评级 / 置信度：按“初始判断 → 二次修正 → 模型覆盖 → 三次收档”分层说明</div>
<div class='dim' style='margin-bottom:7px'>计算严格按下列层级顺序执行。重要程度：<b style='color:#0f5132'>高</b>＝决定或替换主体数值；<b style='color:#1a5fb4'>中</b>＝在主体上做有限修正 / 封顶；<b style='color:#666'>仅提示</b>＝不改数值。</div>

<div style='border-left:4px solid #0f7b4f;padding:8px 11px;margin:8px 0;background:#fff;border-radius:0 8px 8px 0'>
<div style='font-weight:700;color:#0f5132'>第①层 · 初始判断（主体）　<span style='background:#e6f4ea;color:#0f5132;border-radius:9px;padding:1px 8px;font-size:11px'>重要程度：高</span></div>
<div style='margin-top:3px'><b>评级主体</b> = 技术分×0.7 + 情绪分×0.3：</div>
<div>· 技术分（权重 .7，<b>高</b>）：8 因子加权——均线 .22、MACD .15、RSI .13、动量 .15、KDJ .10、布林 .10、量价 .10、52周 .05（各因子取值 ±1）。</div>
<div>· 情绪分（权重 .3，<b>中</b>）= 50 + 新闻情绪聚合分/2。</div>
<div style='margin-top:3px'><b>置信度主体</b> = .5 因子方向一致性（<b>高</b>）+ .3 综合分偏离中性（<b>中</b>）+ .2 新闻充分度（<b>低</b>）。</div>
</div>

<div style='border-left:4px solid #1a5fb4;padding:8px 11px;margin:8px 0;background:#fff;border-radius:0 8px 8px 0'>
<div style='font-weight:700;color:#14508f'>第②层 · 二次修正（在初始主体上有限调整）　<span style='background:#e8f0fb;color:#14508f;border-radius:9px;padding:1px 8px;font-size:11px'>重要程度：中</span></div>
<div style='margin-top:3px'>· <b>新闻护栏 → 评级</b>：仅多源交叉、≤24h 且 |影响分|≥35 时给 ±≤8 的同向修正；技术与新闻强对立时减半。</div>
<div>· <b>ML 印证 → 置信度</b>：规则与机器学习方向一致 ×1.12（封顶 .95）、显著分歧 ×0.72（保底 .08）。</div>
</div>

<div style='border-left:4px solid #0f6b6b;padding:8px 11px;margin:8px 0;background:#fff;border-radius:0 8px 8px 0'>
<div style='font-weight:700;color:#0a5b5b'>第③层 · 模型覆盖（切换 / 选中模型时）　<span style='background:#e2f2f1;color:#0a5b5b;border-radius:9px;padding:1px 8px;font-size:11px'>重要程度：高（会替换主体）</span></div>
<div style='margin-top:3px'>· <b>评级</b>：用该模型技术评分替换规则技术分、与情绪分按 .7/.3 重算（情绪始终融合）。</div>
<div>· <b>置信度</b>：重算为 .6 模型概率坚定度 + .4 融合偏离（.08~.95）。</div>
<div class='dim'>选中 rule（规则多因子）时本层不触发、数值保持第①②层结果；模型数据不足时在本层兜底回退 ensemble/rule 并标注。</div>
</div>

<div style='border-left:4px solid #b8860b;padding:8px 11px;margin:8px 0;background:#fff;border-radius:0 8px 8px 0'>
<div style='font-weight:700;color:#7a5a00'>第④层 · 三次收档（best 选用可信度，仅 best 模式）　<span style='background:#f6efdc;color:#7a5a00;border-radius:9px;padding:1px 8px;font-size:11px'>重要程度：中</span></div>
<div style='margin-top:3px'>· ⚠️ 黄（待确认）：置信度封顶「中」≤0.65，不改方向。</div>
<div>· 🚨 红（疑似运气冠军）：置信度强制「低」≤0.39；若方向概率也不坚定（|p−0.5|&lt;0.15）再把评级收档一档、方向置中性。</div>
<div>· ✅ 绿（稳健实证）/ 🔀 蓝（共识集成）：不封顶、不调整。</div>
</div>

<div style='border-left:4px solid #999;padding:8px 11px;margin:8px 0;background:#fff;border-radius:0 8px 8px 0'>
<div style='font-weight:700;color:#555'>贯穿项 · 不进入上述任何层级的计算　<span style='background:#eee;color:#555;border-radius:9px;padding:1px 8px;font-size:11px'>重要程度：仅提示</span></div>
<div style='margin-top:3px'>· <b>信用分（能力分 + 实盘分 + 5日早警战绩）不读入业务模块</b>：不影响①~④任何数值，不干预 best 选模、不门控、不停用，仅用于模型池 / 切换页排序与展示（best 依据的是回测衰减命中率）。</div>
<div>· 🛑 连续失灵 / ⚠️ 可能失灵：只标记、不自动换模型、不改数值。</div>
<div>· 🏅 单科尖子：仅计入回测能力分，不直接改当下评级。</div>
<div>· 评级档位阈值（60/40）与方向阈值（55/45）不同，55~60 会“评级中性、目标价已偏多”，属过渡状态而非错误。</div>
</div>

<div style='font-weight:700;color:#444;margin-top:9px'>标记 / 符号速查（符号 | 含义 | 所处层级 / 是否改数值）</div>
<table style='border-collapse:collapse;margin-top:3px;font-size:12px'>
<tr style='background:#f0efe9'><th style='text-align:left;padding:3px 8px'>符号</th><th style='text-align:left;padding:3px 8px'>含义</th><th style='text-align:left;padding:3px 8px'>层级 / 是否改数值</th></tr>
<tr><td style='padding:3px 8px'>✅ 稳健实证</td><td style='padding:3px 8px'>多重比较校正通过、超额显著、近期不失效</td><td style='padding:3px 8px'>④ 否</td></tr>
<tr><td style='padding:3px 8px'>⚠️ 待确认</td><td style='padding:3px 8px'>“当前模型”徽章位：领先但不显著 / 样本少</td><td style='padding:3px 8px'>④ 置信度封顶中</td></tr>
<tr><td style='padding:3px 8px'>🚨 疑似运气冠军</td><td style='padding:3px 8px'>领先可能是多模型同台的随机极值</td><td style='padding:3px 8px'>④ 强制低 / 可能收档</td></tr>
<tr><td style='padding:3px 8px'>🔀 共识集成</td><td style='padding:3px 8px'>等权集成、分散选错单一模型风险</td><td style='padding:3px 8px'>④ 否</td></tr>
<tr><td style='padding:3px 8px'>🛑 / ⚠️ 失灵</td><td style='padding:3px 8px'>连续失灵 / 可能失灵（警报位，与“待确认”同图、位置不同义不同）</td><td style='padding:3px 8px'>贯穿 否</td></tr>
<tr><td style='padding:3px 8px'>🏅 单科尖子</td><td style='padding:3px 8px'>某股 / 板块经统计验证的专长</td><td style='padding:3px 8px'>贯穿 仅入能力分</td></tr>
<tr><td style='padding:3px 8px'>★</td><td style='padding:3px 8px'>当前实际采用 / best 将选用模型（两处同义）</td><td style='padding:3px 8px'>③ 选用标记</td></tr>
<tr><td style='padding:3px 8px'>▲ / ▼</td><td style='padding:3px 8px'>近60命中相对长期显著升 / 降（z 检验 p&lt;0.05）</td><td style='padding:3px 8px'>贯穿 否</td></tr>
<tr><td style='padding:3px 8px'>⏳ 等待验证</td><td style='padding:3px 8px'>预测已记录、5 / 20 日窗口未到期</td><td style='padding:3px 8px'>贯穿 —</td></tr>
<tr><td style='padding:3px 8px'>🔄 / 📈</td><td style='padding:3px 8px'>报告刷新时间 / 行情截止交易日</td><td style='padding:3px 8px'>贯穿 —</td></tr>
<tr><td style='padding:3px 8px'>⚠ 在线源受限</td><td style='padding:3px 8px'>新闻含本地缓存、可能非最新</td><td style='padding:3px 8px'>贯穿 否</td></tr>
<tr><td style='padding:3px 8px'>【…回退…】</td><td style='padding:3px 8px'>请求模型数据不足、已改用可用模型</td><td style='padding:3px 8px'>③ 按回退后口径</td></tr>
<tr><td style='padding:3px 8px'>legacy / dyn</td><td style='padding:3px 8px'>多模型体系前旧记录 / 已剔除模型，仅归档</td><td style='padding:3px 8px'>贯穿 否</td></tr>
</table>
<div class='dim' style='margin-top:7px'>总原则：评级 / 方向根本依据始终是第①层“技术 + 情绪”综合分；除第④层 best 徽章的置信度封顶（及红牌方向不坚定时收档）外，不翻转模型原始信号、不自动停用模型。</div>
</div>
<h2>二、个股详情</h2>
<div id='secbody'>{''.join(sections)}</div>
</div>
<script>{_HTML_SCRIPT}</script></body></html>"""


def render_markdown(results, market_sent, run_meta: dict, quotes: dict,
                    generated_at: str, cred: dict | None = None) -> str:
    try:
        from . import datastore as _dsm
        _as_of_md = _dsm.data_as_of() or "—"
    except Exception:
        _as_of_md = "—"
    cred_line = ""
    if cred and cred.get("level"):
        cred_line = (f"- **模型可信度：{cred['level']}**（{cred.get('n', 0)} 个历史样本外检验点；"
                     f"规则命中 {_pct(cred.get('rule_hit'))}、ML 命中 {_pct(cred.get('ml_hit'))}、"
                     f"无脑做多 {_pct(cred.get('base_up'))}；详见 backtest.md）")
    lines = [f"# 美股市场扫描与预测分析报告 {run_meta['run_id']}", "",
             f"- 生成时间：{generated_at}",
             f"- 因子组合：{(run_meta.get('factor_pack') or {}).get('name', '原版8因子')}；{(run_meta.get('factor_pack') or {}).get('description', '原版算法')}",
             f"- 行情截止：{_as_of_md}（最近收盘交易日）",
             f"- 数据源：东方财富（K线/中文新闻）、腾讯/新浪（实时快照）、CNBC/MarketWatch（国际权威英文新闻）；基准 {run_meta.get('benchmark', 'SPY')}",
             cred_line,
             f"- 大盘新闻情绪：**{market_sent.get('label', '—')}（{market_sent.get('score', 0):+.0f}）**；新闻影响 **{market_sent.get('news_impact_label','中性')} {market_sent.get('news_impact',0):+.0f}**，"
             f"近窗 {market_sent.get('n_articles', 0)} 条；独立来源 {market_sent.get('n_sources', 0)} 家"
             + (f"，国际权威CNBC/MarketWatch {market_sent.get('n_authority', 0)} 条、英文 {market_sent.get('n_en', 0)} 条" if market_sent.get('n_en') else "")
             + (f"；最新新闻 {market_sent.get('freshest_time','')}" if market_sent.get('freshest_time') else "")
             + ("；⚠在线源可能受限、含本地缓存" if (market_sent.get('freshest_age_hours') or 0) > 12 else ""),
             "", "> 风险提示：规则模型+机器学习自动生成，仅供学习研究，不构成投资建议。", "",
             "## 全标的总览", "",
             "| 标的 | 现价 | 评级 | 综合 | 技术 | 情绪 | ML概率20/60 | 目标价(空间) | 止损(空间) | 盈亏比 |",
             "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for x in _overview_rows(results, quotes):
        price = x["price"]
        ml = (f"{x['ml20']*100:.0f}%/{x['ml60']*100:.0f}%"
              if x["ml20"] is not None and x["ml60"] is not None else "—")
        lines.append(f"| {x['sym']} {x['name']} | {price:.2f} | {x['rating']} | "
                     f"{_num(x['total'], 1)} | {x['tech']} | {x['sent']} | {ml} | "
                     f"{_num(x['target'])}（{_pct(x['upside'])}） | "
                     f"{_num(x['stop'])}（{_pct(x['downside'])}） | {_num(x['rr'])} |")
    for r in sorted(results, key=lambda x: -(x["prediction"]["total_score"] or 0)):
        p, st, rs = r["prediction"], r["sentiment"], r["returns"]
        lines += ["", f"## {r['name']}（{r['symbol']}）— {p['rating']}（综合 {_num(p['total_score'], 1)}，置信度{p['confidence_label']}）", "",
                  f"**模型观点**：{p['view']}"]
        lines += _model_compare_md(p)
        _pc = _pick_conf(p)
        if _pc:
            _rn = _pc.get("recent_n") if isinstance(_pc.get("recent_n"), int) else 0
            _rec = _pc_pct(_pc.get("recent")) if isinstance(_pc.get("recent"), (int, float)) and _rn >= 20 else f"样本不足({_rn})"
            lines += ["",
                      f"**best 选用可信度：{_pc['badge']} {_pc['tier_name']}**（衰减命中 {_pc_pct(_pc.get('decay'))}"
                      f"｜近60 {_rec}｜3年 {_pc_pct(_pc.get('hit3y'))}({_pc.get('n3y')})"
                      f"｜无脑基准 {_pc_pct(_pc.get('base'))}｜超额edge {_pc_pp(_pc.get('edge'))}"
                      f"｜Bonferroni p {_pc_pct(_pc.get('p_adj'))}｜Wilson下界 {_pc_pct(_pc.get('wilson_lo'))}"
                      f"｜期望虚高 {_pc_pp(_pc.get('inflate'))}｜候选 {_pc.get('M')} 模型）",
                      f"- {_pc.get('label', '')}",
                      f"- {p.get('conf_adj_note', '')}"]
        lines += ["",
                  "| 收益/风险指标 | 值 |", "|---|---:|",
                  f"| 5日/20日/60日 | {_pct(rs.get('ret_5d'))} / {_pct(rs.get('ret_20d'))} / {_pct(rs.get('ret_60d'))} |",
                  f"| 年初至今/近一年 | {_pct(rs.get('ret_ytd'))} / {_pct(rs.get('ret_252d'))} |",
                  f"| 年化收益/年化波动 | {_pct(rs.get('annual_return'))} / {_pct(rs.get('annual_volatility'))} |",
                  f"| 夏普/Calmar | {_num(rs.get('sharpe'))} / {_num(rs.get('calmar'))} |",
                  f"| 最大回撤 | {_pct(rs.get('max_drawdown'))}（{rs.get('mdd_span', '—')}） |",
                  f"| Beta/年化Alpha/相关性 | {_num(rs.get('beta'))} / {_pct(rs.get('alpha_annual'))} / {_num(rs.get('corr_spy'))} |",
                  f"| 目标价/止损/盈亏比 | {p['target_price']}（{_pct(p.get('upside_pct'))}） / {p['stop_price']}（{_pct(p.get('downside_pct'))}） / {p['risk_reward']} |",
                  "", "**技术因子**：" + "；".join(
                      f"{f['factor']} {f['value']:+.2f}" for f in p["factors"]),
                  "", f"**近窗新闻（{st['n_articles']} 条，情绪 {st['label']} {st['score']:+.0f}）｜新闻影响分：{st.get('news_impact_label','中性')} {st.get('news_impact',0):+.0f}（{st.get('n_sources',0)}源交叉、同向{int(st.get('news_agreement',0)*100)}%）**：",
                  f"- 新闻对评级：{p.get('news_adj_note','新闻中性，维持原评级')}；修正前 {p.get('rating_before_news','—')} → **{p.get('rating','—')}**"]
        for a in st["articles"][:8]:
            lines.append(f"- {a['time'].strftime('%m-%d %H:%M')} [{a['media']}] "
                         f"[{a['title']}]({a['url']})")
        if not st["articles"]:
            lines.append("- 时间窗内未检索到公司专属新闻")
    return "\n".join(lines) + "\n"
