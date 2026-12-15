"""模型对比页：六种模型方法论、历史回测命中率、近期实盘正确率，一屏对比并可进入各模型记录。"""
from __future__ import annotations

import html
import json
from .models import MODELS
from .backtest import best_pick, pick_confidence
from .performance_report import tab_bar, profile_file, current_profile


def _esc(s) -> str:
    return html.escape(str(s)) if s is not None else "—"


def _pct(v):
    return f"{v*100:.1f}%" if isinstance(v, (int, float)) else "—"


def _trend(p_long, n_long, p_rec, n_rec, z_thr=1.96):
    """近期相对长期命中率的两比例 z 检验；仅近期样本>=30 且 p<0.05 才给 'up'/'down'，否则 ''。"""
    import math
    if not isinstance(p_rec, (int, float)) or not n_rec or n_rec < 30 or not n_long:
        return ""
    if not isinstance(p_long, (int, float)):
        return ""
    p = (p_long * n_long + p_rec * n_rec) / (n_long + n_rec)
    se = math.sqrt(max(p * (1 - p) * (1.0 / n_long + 1.0 / n_rec), 1e-12))
    if se <= 0:
        return ""
    if abs(p_rec - p_long) / se < z_thr:
        return ""
    return "up" if p_rec > p_long else "down"


_TIER_ICON = {"robust": "✅", "caution": "⚠️", "lucky": "🚨", "consensus": "🔀"}

_TIER_NAME = {"robust": "⚠️ 旧版稳健标签·待复核", "caution": "⚠️ 待确认",

              "lucky": "🚨 疑似运气冠军", "consensus": "🔀 共识集成"}

_TIER_CLS = {"robust": "bp", "caution": "bp-c", "lucky": "bp-l", "consensus": "bp-e"}





def _pp(v):

    return f"{v*100:.1f}%" if isinstance(v, (int, float)) else "—"





def _sp(v):

    return f"{v*100:+.1f}pp" if isinstance(v, (int, float)) else "—"





def _confidence_block(conf_rows, symbols, info):

    """best 选用可信度清单 + 假冠军警示条（不拒绝模型，只透明标记）。"""

    rows, warns, nrob = [], [], 0

    for sym, nm, pc in conf_rows:

        if not pc:

            continue

        ch, t = pc.get("chosen"), pc.get("tier")

        decay = (symbols.get(sym, {}).get("decay_hit") or {}).get(ch)

        rows.append(

            "<tr><td class='sym'>{} {}</td><td>{}</td><td class='t-{}'>{}</td>"

            "<td>{}</td><td>{} <small>({})</small></td><td>{} <small>({})</small></td>"

            "<td>{}</td><td>{}</td><td>{}</td></tr>".format(

                _esc(sym), _esc(nm), _esc(info(ch).get("name", ch)), t, _TIER_NAME.get(t, t),

                f"{decay*100:.1f}%" if isinstance(decay, (int, float)) else "—",

                _pp(pc.get("chosen_hit")), pc.get("chosen_n", "—"),

                _pp(pc.get("chosen_recent")), pc.get("chosen_recent_n", "—"),

                _pp(pc.get("base")), _sp(pc.get("chosen_edge")), _pp(pc.get("chosen_p_adj"))))

        rn = lambda m: _esc(info(m).get("name", m))

        if pc.get("shielded"):

            warns.append(

                "<div class='warn'>🚨 <b>{} {}</b>：裸衰减冠军【{}】3 年命中率 {}（样本 {}）、相对无脑基准 {}，"

                "Bonferroni 校正 p={}；在 {} 个模型比较中，命中率第一名期望虚高约 {}（随机极值）。"

                "未过 5pp 安全垫/多重校正，<b>本股改采共识集成</b>；该裸冠军的预测仍保留在全模型结果中可查，不做隐藏。</div>".format(

                    _esc(sym), _esc(nm), rn(pc.get("raw_champ")), _pp(pc.get("raw_hit")), pc.get("raw_n", "—"),

                    _sp(pc.get("raw_edge")), _pp(pc.get("raw_p_adj")), pc.get("M"), _sp(pc.get("raw_inflate"))))

        elif t == "lucky":

            warns.append(

                "<div class='warn'>🚨 <b>{} {}</b>：采用【{}】但其领先不显著（超额 {}，Bonferroni p={}，"

                "Wilson 下界 {} 对基准 {}），疑似运气冠军（{} 个模型比较期望虚高约 {}），谨慎参考、以风控/集成为准；"

                "模型不被拒绝，预测照常给出并标记。</div>".format(

                    _esc(sym), _esc(nm), rn(ch), _sp(pc.get("chosen_edge")), _pp(pc.get("chosen_p_adj")),

                    _pp(pc.get("chosen_lo")), _pp(pc.get("base")), pc.get("M"), _sp(pc.get("chosen_inflate"))))

        elif t == "caution":

            warns.append(

                "<div class='caut'>⚠️ <b>{} {}</b>：【{}】单模型口径领先（超额 {}，3 年命中 {}），"

                "M={}，独立样本近似p_adj={}仅作参考；20日标签重叠，预测优势仍待时间依赖检验。</div>".format(

                    _esc(sym), _esc(nm), rn(ch), _sp(pc.get("chosen_edge")), _pp(pc.get("chosen_hit")),

                    pc.get("M"), _pp(pc.get("chosen_p_adj"))))

        elif t == "robust":

            nrob += 1

            warns.append(

                "<div class='caut'>⚠️ <b>{} {}</b>：【{}】旧版稳健标签待复核，尚未取得时间依赖检验证据（历史超额 {}）。</div>".format(

                    _esc(sym), _esc(nm), rn(ch), _sp(pc.get("chosen_edge"))))

        _sa = pc.get("streak_alert")
        if _sa:
            _sev = _sa.get("level") == "severe"
            warns.append(
                "<div class='{}'>{} <b>{} {}</b>：当天 best 采用【{}】，但该模型近 {} 次在该股的已验证判断中"
                "<b>连续 {} 次失误</b>、近期收缩命中率约 {}%；{}。模型不被拒绝、不自动替换，仅区别标记。</div>".format(
                    "stsev" if _sev else "stwarn", "🛑" if _sev else "⚠️",
                    _esc(sym), _esc(nm), rn(ch), _sa.get("n"), _sa.get("streak"),
                    _sa.get("recent_hit"),
                    "判断力可能技术性失灵、或股性已大幅变化，需谨慎使用" if _sev
                    else "判断力可能走弱/股性变化，请留意"))
    if not rows:

        return ""

    return (

        "<h3 style='margin:18px 0 4px'>best 选用可信度（不拒绝模型，但标记随机极值/假冠军风险）</h3>"

        "<div class='tablewrap'><table class='grid cf'><tr><th>股票</th><th>最终采用</th><th>可信度</th>"

        "<th>衰减命中</th><th>3年命中(样本)</th><th>近60(样本)</th><th>无脑基准</th><th>超额edge</th>"

        "<th>独立近似p（仅参考）</th></tr>" + "".join(rows) + "</table></div>"

        "<div class='note' style='margin-top:4px'><b>best 冠军（各股“最终采用”模型）的判定条件：</b>"
        "① <b>资格条件</b>：该股有效方向数 <b>≥20</b>，样本不足的模型不参与；"
        "② <b>首要条件</b>：在合格模型中，<b>指数衰减加权命中率最高</b>者居首（半衰期 60 个检验点≈1.2 年，越近的对错权重越高、旧行情缓慢降权）；该判定<b>不看</b>信用分、新闻、成本、预警；"
        "③ <b>非集成模型当选条件</b>：衰减命中第一若不是集成，必须比集成<b>高出 ≥5pp</b> 才采用，否则回退用集成（领先不显著、不轻易偏离已分散的集成）；"
        "④ <b>并列裁决条件</b>：前几名衰减命中相差 <b>不足 3pp</b> 视为并列，并列者按<b>扣费后净超额</b>高者当选（成本仅在此处作参考、不门控）；"
        "⑤ <b>冷启动条件</b>：所有候选样本都不足（次新股）时，默认采用集成。选出的冠军在命中率表标 <b>★</b>，并打上下表的可信度标记——<b>只标记、不拒绝、不改预测</b>。</div>"

        "<div class='note' style='margin-top:4px'><b>标签与证据限制</b>：edge是历史命中率差；20日标签重叠，表中p值/Wilson下界使用独立样本近似，不能作为实证稳健或真实预测概率证明。近期合格另须至少40个有效方向观察，缺失不算通过。"
        "<b style='color:#3d6fb4'>🔀 共识集成</b>＝最终采用的是集成（集成本身命中最高／被 5pp 安全垫挡回／次新股冷启动）；"
        "<b>旧版稳健标签</b>仅保留历史识别；新计算在依赖检验未建立前不再授予该标签；"
        "<b style='color:#b9770e'>⚠️ 待确认</b>＝有领先迹象但证据不完整：①无有效统计（样本不足）；或②（p_raw&lt;0.05 且 edge&gt;2pp）；或（edge≥5pp 且 recent_ok）但样本&lt;40／未过 Bonferroni；"
        "<b style='color:#c0392b'>🚨 疑似运气冠军</b>＝兜底：领先不显著（超额小／不显著／近期失效），可能是多模型比较中的随机极值。四档只标记、不拒绝模型、不改预测。</div>"

        "<div class='note' style='margin-top:4px'>旧版稳健标签 {nrob} 只，均待复核；🔀为派生集成，成员相关，不能由平均直接推断更安全。逐只说明如下：</div>"

        + "".join(warns)).format(nrob=nrob)





def _load_all_profile_frames():
    """读 data/best/profiles/*/ 下所有组合的 frames 与 best_date。
    返回 {组合名: (frames_dict, best_date_str, conf_dict)}。"""
    from .daily_best import BEST_ROOT
    import pandas as pd
    root = BEST_ROOT / "profiles"
    out = {}
    if not root.exists():
        return out
    for pdir in sorted(root.iterdir()):
        if not pdir.is_dir():
            continue
        fdir = pdir / "frames"
        frames = {}
        if fdir.exists():
            for f in fdir.glob("*.csv"):
                try:
                    frames[f.stem] = pd.read_csv(f)
                except OSError:
                    pass
        best_date = None
        if frames:
            dates = []
            for fr in frames.values():
                if "date" in fr.columns and len(fr):
                    dates.append(str(fr["date"].max()))
            if dates:
                best_date = max(dates)
        conf = {}
        cj = pdir / "current_confidence.json"
        if cj.exists():
            try:
                conf = json.loads(cj.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                conf = {}
        out[pdir.name] = (frames, best_date, conf)
    return out


def _daily_hit_block(daily_frames, daily_conf, ids, info, best_date):
    """日度 best 命中率主表（v8.9.13 起＝全软件唯一选模口径；数据来自本地 data/best/frames，零联网）。"""
    import numpy as np
    from .kelly_sizing import _col
    if not daily_frames:
        return ""
    LAG = 20
    head = "".join(f"<th>{_esc(info(m)['name'])}</th>" for m in ids)
    rows = []
    for sym in sorted(daily_frames.keys()):
        fr = daily_frames[sym]
        if fr is None or not len(fr) or "fwd20" not in fr.columns:
            continue
        fr = fr.sort_values("date").reset_index(drop=True)
        k = len(fr) - 1 - LAG
        fwd = fr["fwd20"].to_numpy(float)
        best_last = fr["best"].iloc[-1] if "best" in fr.columns else None
        cells = []
        for m in ids:
            dc = f"{_col(m)}_dir"
            if dc not in fr.columns:
                cells.append("<td>—</td>")
                continue
            d = fr[dc].to_numpy(float)

            def hit_in(i0, i1):
                dd, ff = d[i0:i1], fwd[i0:i1]
                v = (dd != 0) & ~np.isnan(ff)
                nv = int(v.sum())
                if not nv:
                    return None, nv
                return float(np.mean(np.sign(ff[v]) == dd[v])), nv

            hitH, nH = hit_in(0, k + 1)
            hitR, nR = hit_in(max(0, k + 1 - 60), k + 1)
            is_best = (m == best_last)
            tier = ((daily_conf or {}).get(sym) or {}).get("tier") if is_best else None
            star = (f"<span class='star'>★</span>"
                    f"<span class='bdg bdg-{tier}'>{_TIER_ICON.get(tier,'')}</span>") \
                if is_best else ""
            cls = _TIER_CLS.get(tier, "") if is_best else ""
            lh = (f"<div class='lh'>{star}{hitH*100:.0f}%</div>" if nH >= 60
                  else f"<div class='lh'>{star}<span class='na'>样本不足({nH})</span></div>")
            sub = (f"<div class='rc'>近60 {hitR*100:.0f}%({nR})</div>" if nR >= 20
                   else f"<div class='na'>近期样本不足({nR})</div>")
            cells.append(f"<td class='{cls}'>{lh}{sub}</td>")
        rows.append(
            f"<tr><td class='sym'><span class='tk'>{sym}</span></td>{''.join(cells)}</tr>")
    _min = 96 + len(ids) * 92
    note = (
        "<div class='note'><b>【日度命中率主表·选模口径】怎么读：</b>"
        f"日度 best 最新日期 <b>{best_date or '—'}</b>，数据全部来自本地 <code>data/best/profiles/&lt;策略组合名称&gt;/frames/</code>"
        "（零联网，最近窗口会重新计算）。每格<b>上行＝过去约3年日度全样本方向命中率、下行＝近60交易日命中率</b>"
        "（括号为该窗口有效方向数），口径＝该模型当日方向对随后持有20交易日实际涨跌（fwd20）是否判对；金色 <b>★</b>＝当日为该股选用的"
        "日度 best 模型，其后徽章是日度选用可信度（✅稳健实证/⚠️待确认/🚨疑似运气冠军/🔀共识集成，四级条件见本页最下方可信度表）。"
        "<b>重叠样本限制</b>：日度持有20日，相邻标签共有19个交易区间；观察数不等于独立样本数，几个百分点差距需要检验；"
        "本页历史来自滚动窗口重建，刷新后旧预测可能改变，不能等同逐日实际发出的信号流水。"
        "故本表<b>不按相邻日命中率差标▲▼</b>；日度20日标签实际重叠，Wilson下界与Bonferroni的独立样本近似不能判定差距真实，仍须时间依赖检验——"
        "<b>徽章是历史提示，不能替代能力检验</b>。选模按衰减命中率（半衰期252交易日）、有效方向≥100、集成安全垫5pp，"
        "不足3个百分点的并列按扣费净超额裁决；信用分、新闻和预警不进入该日度排序。</div>")
    return (
        "<h3 style='margin:18px 0 4px'>分股票 × 分模型 日度命中率（选模主表：上行＝3年日度全样本，下行＝近60交易日，★＝当日日度best）</h3>"
        f"<div class='tablewrap'><table class='grid hittab' style='min-width:{_min}px'>"
        "<tr><th class='h-sym'>股票</th>" + head + "</tr>" + "".join(rows) + "</table></div>" + note)


def render_models_html(bt_all: dict, live: dict, active_model: str,
                       generated_at: str, credit: dict | None = None,
                       scope_ids=None, model_catalog=None,
                       run_scope=None, data_as_of: str = '—',
                       results=None, daily_frames=None, daily_conf=None,
                       best_date: str | None = None) -> str:
    pooled = bt_all.get("pooled", {})
    symbols = bt_all.get("symbols", {})
    weekly_link = "详细历史回测见 <a href='backtest.html'>可信度/成功率曲线报告</a>。"
    weekly_chart = ("<img class='cmp' src='model_compare.png' alt='预测模型历史命中率对比'>"
                    "<div class='note'>图中各条对应周度研究回测的样本外命中率，包含研究底座中的模型和基准。"
                    "本次实际运行名单见上方。</div>")
    if scope_ids is not None:
        ids = list(scope_ids)
    else:
        from .config import load_config
        from .model_registry import enabled_ids
        ids = enabled_ids(load_config())
    cat = model_catalog or {}
    _HK = {"rule": "rule_hit_rate", "logreg": "ml_hit_rate", "nn": "nn_hit_rate",
           "momentum": "mom_hit_rate", "meanrev": "mr_hit_rate", "ensemble": "ens_hit_rate"}
    _NK = {"rule": "rule_n", "logreg": "ml_n", "nn": "nn_n", "momentum": "mom_n",
           "meanrev": "mr_n", "ensemble": "ens_n"}

    def hkey(m):
        return _HK.get(m, f"{m}_hit_rate")

    def nkey(m):
        return _NK.get(m, f"{m}_n")

    def info(m):
        if m in MODELS:
            return MODELS[m]
        sp = cat.get(m, {})
        return {"name": sp.get("name", m), "short": sp.get("short", m),
                "style": sp.get("style", "第三方插件"),
                "desc": sp.get("desc", "第三方插件模型，按统一口径参与回测与对比"),
                "ref": sp.get("ref", "第三方插件")}

    recent = pooled.get("recent_hit", {}) or {}

    # 模型卡片（仅本次 scope：启用集或全池）
    cards = []
    for mid in ids:
        mi = info(mid)
        hist = pooled.get(hkey(mid))
        n = pooled.get(nkey(mid))
        rec = recent.get(mid)
        rec_txt = f"{rec*100:.1f}%" if isinstance(rec, (int, float)) else "—"
        lov = live.get(mid, {}).get("overall", {})
        lacc = lov.get("accuracy")
        activev = mid == active_model
        c = (credit or {}).get(mid) or {}
        csc = c.get("score")
        sa = c.get("short_accuracy")
        sa_txt = f"{sa:.0f}%" if sa is not None else "积累中"
        _adj = c.get("short_adj") or 0
        if _adj:
            sa_txt += f"（短期调整{_adj:+.0f}）"
        _sps = c.get("specialties") or []
        if _sps:
            _dom = ("<b>领域专家·" + "、".join(_esc(x) for x in (c.get("specialist_domains") or []))
                    + "</b>　") if c.get("specialist_domains") else ""
            _tops = "、".join(
                f"{_esc(x['name'])}·{_esc(x.get('tier', ''))}牌 "
                f"{x['hit']*100:.0f}%（基准{x['base']*100:.0f}%）" for x in _sps[:3])
            spec_html = (f"<div class='spec'>🏅{_dom}单科尖子：{_tops}"
                         f"<small>（能力分 +{c.get('specialist_bonus',0) or 0:.0f}）</small></div>")
        else:
            spec_html = ""
        if csc is not None:
            credit_html = (f"信用分<br><b class='cr'>{csc:.0f}</b>"
                           f"<small>（{_esc(c.get('level',''))}）</small>"
                           f"<br><small class='csa'>5日早警 {sa_txt}</small>")
        else:
            credit_html = (f"信用分<br><b class='cr'>—</b>"
                           f"<small>（积累中）</small>"
                           f"<br><small class='csa'>5日早警 {sa_txt}</small>")
        cards.append(
            f"<div class='card {'on' if activev else ''}'>"
            f"<div class='ct'>{_esc(mi['name'])}{'　<span class=tag>当前主模型</span>' if activev else ''}</div>"
            f"<div class='style'>{_esc(mi.get('style',''))}</div>"
            f"<div class='desc'>{_esc(mi.get('desc',''))}</div>"
            f"<div class='ref'>参考：{_esc(mi.get('ref',''))}</div>"
            f"{spec_html}"
            f"<div class='nums'><span>历史命中率<br><b>{_pct(hist)}</b><small>（{n or 0} 点）</small></span>"
            f"<span>近60检验点<br><b>{rec_txt}</b><small>（近期）</small></span>"
            f"<span>实盘正确率<br><b>{(f'{lacc:.1f}%' if lacc is not None else '待积累')}</b>"
            f"<small>（已验证 {lov.get('n_verified',0)}）</small></span>"
            f"<span class='crd'>{credit_html}</span></div>"
            f"<a class='go' href='{profile_file('live', current_profile())}#model={mid}'>查看该模型实盘记录/信用分曲线 →</a></div>")

    # 每股 × 模型命中率表（仅本次 scope；best 高亮候选也限定 scope）
    syms = sorted(symbols.keys())
    head = "".join(f"<th>{_esc(info(m)['name'])}</th>" for m in ids)

    # ---- U1：扣费净收益三层表（3年/近60/近20）+ 冠军偏差预警 ----
    def _fmt(v):
        return f"{v*100:+.0f}%" if isinstance(v, (int, float)) else "—"

    def _net_cell(mid, cs, star, champ_display, champ_level):
        stt = cs.get(mid)
        if not stt:
            return "<td class='netc'>—</td>"
        _is_champ = mid == champ_display
        if mid == star:
            mark = "<span class='star'>★</span>"
        elif _is_champ and champ_level == "robust":
            mark = "<span class='up'>▲</span>"
        elif _is_champ and champ_level == "caution":
            mark = "<span class='up up-warn'>▲</span>"
        else:
            mark = ""

        def line(v, x, cls):
            if isinstance(x, (int, float)):
                c = "#0f7b4f" if x > 0 else "#c0392b"
            else:
                c = "#666"
            return (f"<div class='{cls}' style='color:{c}'>{_fmt(v)}"
                    f"<small style='color:#aaa'> ({_fmt(x)})</small></div>")

        cls = []
        if mid == star:
            cls.append("nb-star")
        if _is_champ:
            cls.append("nb-robust" if champ_level == "robust" else "nb-champ-warn")
        return ("<td class='netc {}'>{}{}{}{}</td>".format(
            " ".join(cls), mark,
            line(stt.get("net_return"), stt.get("net_excess"), "n3"),
            line(stt.get("near60_net"), stt.get("near60_excess"), "n60"),
            line(stt.get("near20_net"), stt.get("near20_excess"), "n20")))

    net_rows, dev_warns = [], []
    robust_items, caution_items, cancel_items = [], [], []
    for sym in syms:
        st = symbols.get(sym) or {}
        cs = st.get("cost_stats") or {}
        star = best_pick(st, candidates=ids)[0] if isinstance(st, dict) else None

        # 近60收益最高者（纯按净收益率）+ 5pp 领先集团
        ranked = sorted(ids, key=lambda m: (cs.get(m) or {}).get("near60_net", -9.0), reverse=True)
        max60 = (cs.get(ranked[0]) or {}).get("near60_net", -9.0) if cs else -9.0
        group = [m for m in ranked
                 if isinstance((cs.get(m) or {}).get("near60_net"), (int, float))
                 and (cs.get(m) or {}).get("near60_net") >= max60 - 0.05]

        def _verdict(m):
            csm = cs.get(m) or {}
            h60 = (st.get("recent_hit") or {}).get(m)
            n60 = (st.get("recent_n") or {}).get(m, 0) or 0
            net3, net20 = csm.get("net_return"), csm.get("near20_net")
            cancel = []
            if h60 is None:
                cancel.append(f"近60有效方向仅 {n60}(<20)，方向能力无法证实")
            elif h60 < 0.50:
                cancel.append(f"近60方向命中仅 {h60*100:.0f}%(<50%)，高收益不靠方向判断")
            if isinstance(net20, (int, float)) and net20 <= -0.05:
                cancel.append(f"近20净 {net20*100:+.0f}%，已明显回调/疑似爆仓")
            if isinstance(net3, (int, float)) and net3 <= -0.25:
                cancel.append(f"3年净 {net3*100:+.0f}%，长期失效")
            if cancel:
                return "cancel", cancel
            short = []
            if h60 < 0.60:
                short.append(f"近60方向命中 {h60*100:.0f}%(未达60%)")
            if isinstance(net20, (int, float)) and net20 < 0.05:
                if net20 < 0:
                    short.append(f"近20净 {net20*100:+.0f}%(小幅回调)")
                else:
                    short.append(f"近20净 {net20*100:+.0f}%(未达5%)")
            if isinstance(net3, (int, float)) and net3 < 0:
                short.append(f"3年净 {net3*100:+.0f}%(长期小负)")
            if short:
                return "caution", short
            return "robust", []

        champ_raw = ranked[0] if cs else None
        # 集团内稳健者优先，其次还行；全 cancel 则不标
        champ_display, champ_level, champ_rs = None, None, []
        first_caution = None
        for m in group:
            vd, rs = _verdict(m)
            if vd == "cancel":
                continue
            if vd == "robust":
                champ_display, champ_level, champ_rs = m, "robust", []
                break
            if first_caution is None:
                first_caution = (m, "caution", rs)
        if champ_display is None and first_caution is not None:
            champ_display, champ_level, champ_rs = first_caution

        cells = "".join(_net_cell(m, cs, star, champ_display, champ_level) for m in ids)
        bhc = cs.get("bh") or {}
        bhcell = ("<td class='netc bh'><div class='n3'>{}</div><div class='n60'>{}</div>"
                  "<div class='n20'>{}</div></td>".format(
                      _fmt(bhc.get("net_return")), _fmt(bhc.get("near60_net")),
                      _fmt(bhc.get("near20_net"))))
        net_rows.append(f"<tr><th>{_esc(sym)}</th>{cells}{bhcell}</tr>")

        # ▲ 三档说明（信用分仅参考、不决定档位）
        def _csc(m):
            return (credit or {}).get(m, {}).get("score")
        if champ_display is not None:
            csm = cs.get(champ_display) or {}
            h60 = (st.get("recent_hit") or {}).get(champ_display)
            csc = _csc(champ_display)
            ref = f"信用{csc:.0f}" if csc is not None else "信用NA"
            tail = ""
            if champ_raw != champ_display:
                tail = ("原近60最高【{}】{} 不达标已取消，改标当前模型；".format(
                    _esc(info(champ_raw).get("name", champ_raw)),
                    _fmt((cs.get(champ_raw) or {}).get("near60_net"))))
            if champ_level == "robust":
                robust_items.append(
                    "<div class='chrobust'>✅ <b>{}</b>：▲【{}】近60 {}，方向命中 {:.0f}%、近20 {}、3年 {}（{}）；{}方向与收益路径均稳健，<b>标记可信</b>。</div>".format(
                        _esc(sym), _esc(info(champ_display).get("name", champ_display)),
                        _fmt(csm.get("near60_net")), (h60 or 0) * 100,
                        _fmt(csm.get("near20_net")), _fmt(csm.get("net_return")), ref, tail))
            else:
                caution_items.append(
                    "<div class='chwarn'>⚠️ <b>{}</b>：▲【{}】近60 {}，{}{}（{}）；大方向未崩、<b>保留标记</b>，但有上述短板，领先可能含运气，留意回调。</div>".format(
                        _esc(sym), _esc(info(champ_display).get("name", champ_display)),
                        _fmt(csm.get("near60_net")), tail, "；".join(champ_rs), ref))
        if champ_display is None and champ_raw:
            _, rs = _verdict(champ_raw)
            csc = _csc(champ_raw)
            ref = f"信用{csc:.0f}" if csc is not None else ""
            cancel_items.append(
                "<div class='chcancel'>🚫 <b>{}</b>：近60收益最高【{}】{}，{}；<b>已取消 ▲</b>，高收益疑似运气/爆仓风险。</div>".format(
                    _esc(sym), _esc(info(champ_raw).get("name", champ_raw)),
                    _fmt((cs.get(champ_raw) or {}).get("near60_net")),
                    "；".join(rs) + (f"（{ref}）" if ref else "")))

        # 冠军偏差预警（★best vs 近60收益最高者，gap>10pp）
        if champ_raw and star and champ_raw != star:
            gap = ((cs.get(champ_raw) or {}).get("near60_net", 0)
                   - (cs.get(star) or {}).get("near60_net", 0))
            if isinstance(gap, (int, float)) and gap > 0.10:
                dev_warns.append(
                    "<div class='devw'>⚠️ <b>{}</b>：★best 选用【{}】近60净 {}，但近60收益最高【{}】{}"
                    "（高出 {}）。属<b>风格/股性可能切换</b>的突发信号，请人工核查模型是否失灵；"
                    "<b>系统不自动换模型</b>（样本外验证：追近期高收益换手高、打脸多，净收益更差）。</div>".format(
                        _esc(sym), _esc(info(star).get("name", star)),
                        _fmt((cs.get(star) or {}).get("near60_net")),
                        _esc(info(champ_raw).get("name", champ_raw)),
                        _fmt((cs.get(champ_raw) or {}).get("near60_net")), _fmt(gap)))
    net_table = (
        "<h3 style='margin:20px 0 4px'>分股票×分模型 扣费净收益率（上行3年 / 中行近60 / 下行近20；★best选用，▲近60收益最高者，括号＝相对无脑做多的超额率）</h3>"
        "<div class='tablewrap'><table class='grid nettab'><tr><th>股票</th>" + head
        + "<th>无脑做多</th></tr>" + "".join(net_rows) + "</table></div>"
        + "<h4 style='margin:14px 0 2px;color:#444'>▲ 收益最高者三档资格校验（只标记、不干预选模；信用分仅参考）</h4>"
        + ("".join(
            "<div class='tierh tiergood'>✅ 稳健档（{}）：方向命中≥60% 且近20净≥5%、3年净≥0，▲可信</div>".format(len(robust_items))
            + "".join(robust_items)
            + "<div class='tierh tierwarn'>⚠️ 还行档（{}）：方向命中≥50%、近20净>-5%、3年净>-25%，▲保留+警示</div>".format(len(caution_items))
            + "".join(caution_items)
            + "<div class='tierh tiercancel'>🚫 取消档（{}）：方向命中<50%、近20净≤-5%或3年净≤-25%，已取消▲</div>".format(len(cancel_items))
            + "".join(cancel_items)))
        + ("" if not dev_warns else
           "<h4 style='margin:14px 0 2px;color:#b9770e'>冠军偏差预警（★best 与近60收益最高者偏离>10pp，只标记、不自动换模型）</h4>"
           + "".join(dev_warns))
        + "<div class='note'><b>【净收益率表】口径说明</b>：表内全部为<b>收益率/损失率（%，占投入资金比例）</b>，每只股票按<b>相同本金、初始净值1</b>计，股内各模型同成本对比，可直接比百分比、不依赖具体投多少钱；"
        "事件驱动换手扣费——开/平各半个往返、反手 1 个完整往返、同向不扣，期末不强制平仓（约偏乐观半个往返）。"
        "<b>往返成本（占资金百分比，约0.1%~0.2%量级、按品种取合理比率）</b>：普通股 0.08%、宽基ETF 0.06%、杠杆ETF(MUU) 0.20%、商品ETF(BNO) 0.18%、BTC 0.80%（单程为一半）。"
        "<b>三行</b>：3年全样本 / 近60检验点 / 近20检验点（短窗对突变更敏感）；括号净超额＝该窗口净收益−同期无脑做多。"
        "<b>▲＝近60收益最高者</b>（≠best 冠军，勿混淆），按鲁棒性分三档：<b>✅稳健</b>（绿▲）＝近60方向命中≥60% 且近20净≥5% 且3年净≥0；<b>⚠️还行</b>（橙▲）＝未达稳健但方向命中≥50%、近20净>-5%、3年净>-25%，保留标记并列短板；<b>🚫取消</b>（不标▲）＝方向命中<50%/有效方向<20、近20净≤-5%或3年净≤-25%（疑似运气/爆仓/明显回调）。5pp领先集团内稳健者优先、其次还行，全不合格则不标。<b>模型整体信用分仅展示参考、不决定档位</b>（信用不绑架能力评估）。"
        "<b>▲收益最高者≠★best</b>且高出>10pp 时另给偏差预警：best 按衰减命中率（非按已实现收益）选模，事后被超越是常态，"
        "预警只提示风格可能切换、供人工核查。严格样本外滚动回测：在模型间自动切换（含缩短半衰期追风格）净收益更差、换手更高，"
        "固定等权集成最鲁棒；命中率与能力分始终不扣费、跨版本可比。</div>")
    rows = []
    conf_rows = []
    for sym in syms:
        st = symbols[sym]
        if "error" in st:
            continue
        rec_hit = st.get("recent_hit") or {}
        rec_n = st.get("recent_n") or {}
        pc = pick_confidence(st, candidates=ids)
        chosen = pc["chosen"] if pc else None
        tier = (pc or {}).get("tier")
        conf_rows.append((sym, st.get("name", ""), pc))
        cells = []
        for m in ids:
            long = st.get(hkey(m)); nlong = st.get(nkey(m), 0) or 0
            rec = rec_hit.get(m); nrec = rec_n.get(m, 0) or 0
            cls = []
            if nlong >= 20 and isinstance(long, (int, float)) and long >= 0.55:
                cls.append("g")
            star = ""
            if chosen == m:
                cls.append(_TIER_CLS.get(tier, "bp"))
                star = (f"<span class='star'>★</span><span class='bdg bdg-{tier}'>"
                        f"{_TIER_ICON.get(tier, '')}</span>")
            if nlong < 20:
                lh = f"<div class='lh'>{star}<span class='na'>样本不足({nlong})</span></div>"
            else:
                lh = f"<div class='lh'>{star}{_pct(long)}</div>"
            if isinstance(rec, (int, float)) and nrec >= 20:
                t = _trend(long, nlong, rec, nrec)
                arr = ("<span class='up'>▲</span>" if t == "up"
                       else ("<span class='down'>▼</span>" if t == "down" else ""))
                sub = f"<div class='rc'>近60 {rec*100:.1f}%({nrec}) {arr}</div>"
            else:
                sub = f"<div class='na'>近期样本不足({nrec})</div>"
            cells.append(f"<td class='{' '.join(cls)}'>{lh}{sub}</td>")
        _np = int(st.get("n_points") or 0)

        if 0 < _np < 50:

            _small = ("<div class='na' style='margin-top:2px'>样本不足·上市晚（仅 "

                      + str(_np) + " 个检验点，各模型命中率不按大样本解读）</div>")

        else:

            _small = ""

        rows.append(f"<tr><td class='sym'><span class='tk'>{sym}</span><span class='nm'>{_esc(st.get('name',''))}</span>{_small}</td>{''.join(cells)}"
                    f"<td>{_pct(st.get('base_up_rate'))}</td></tr>")
    _table_min = 96 + len(ids) * 92 + 72
    table = (
        f"<div class='tablewrap'><table class='grid hittab' style='min-width:{_table_min}px'>"
        "<tr><th class='h-sym'>股票</th>" + head +
        "<th class='h-bh'>无脑做多</th></tr>" + "".join(rows) + "</table></div>") if rows else ""
    hit_note = (
        "<div class='note'><b>【命中率表】怎么读：</b>"
        "每格上行是过去 3 年 walk-forward 全样本命中率，下行是近 60 个检验点命中率（括号为该窗口有效方向数）；"
        "近期有效方向 &lt;20 时不显示百分比、只标“样本不足”，避免 2/2=100% 这类小样本假象；"
        "总检验点不足 50 的上市晚标的（如 MUU）整行标“样本不足”，其各模型命中率不按大样本解读；"
        "▲/▼ 仅在近期样本≥30 且相对长期差异通过两比例 z 检验（p&lt;0.05）时标注。"
        "金色 <b>★</b> 是 best（各股 best 模型）模式将为该股选用的模型：按<b>指数衰减加权命中率</b>"
        "（半衰期 60 检验点≈1.2 年，旧行情缓慢降权）排序、有效方向≥20 才入选，"
        "且冠军须比等权集成高 5pp 以上才偏离、否则用集成（集成安全垫）。"
        "walk-forward 样本外检验：该稳健口径命中率约 52%、换手最低，明显优于直接用近60命中率选股（约 46.6%，易追噪声），追平固定集成；"
        "但全部技术模型整体仍可能跑不赢“无脑做多”基准，仅供学习研究，不构成投资建议。"
        "<b>选用可信度（模型越多越要看，详见下方『best 选用可信度』表）</b>：M 个模型同台，命中率第一名期望虚高≈se·Φ⁻¹(1−1/M)"
        "（近60、M=60 时可达约 13.7pp），裸按命中率选会选到随机极值；系统<b>不拒绝任何模型、预测照常给出</b>，"
        "但对每只股标记待确认/疑似运气/派生集成；独立近似p_adj=min(M·p,1)仅供参考，重叠标签尚未支持稳健实证结论，"
        "被安全垫挡下的裸冠军在下方可信度表点名、其预测仍保留可查。</div>")
    scope_label = "模型池全集" if run_scope == "all" else "当前启用集"
    _names = " / ".join(info(m).get("name", m) for m in ids)
    conf_block = _confidence_block(conf_rows, symbols, info)
    # 日度 best 表（本组合；不同组合通过顶部组合标签整页跳转，不在单文件内切换）
    daily_block = _daily_hit_block(daily_frames, daily_conf, ids, info, best_date)


    return f"""<!DOCTYPE html><html lang='zh-CN'><head><meta charset='utf-8'>
<title>模型对比 · {generated_at}</title>
<style>
body{{font-family:'Microsoft YaHei',sans-serif;margin:0;background:#f5f6f8;color:#1f2d3d}}
.wrap{{max-width:1100px;margin:0 auto;padding:20px}}
h1{{font-size:22px;margin:6px 0}}
.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:12px;margin:14px 0}}
.card{{background:#fff;border:1px solid #e3e7ee;border-radius:8px;padding:14px}}
.card.on{{border:2px solid #0f7b4f;box-shadow:0 0 0 2px #e3f5ec}}
.ct{{font-size:15px;font-weight:700}} .tag{{background:#0f7b4f;color:#fff;font-size:11px;padding:2px 7px;border-radius:10px;font-weight:400}}
.style{{color:#0f7b4f;font-size:12px;margin:4px 0}} .desc{{font-size:12.5px;color:#444;line-height:1.65;min-height:52px}}
.ref{{font-size:11.5px;color:#888;margin:6px 0}}
.spec{{background:#fff7e6;border:1px solid #f0d48a;color:#8a5a00;border-radius:6px;padding:5px 8px;font-size:11px;line-height:1.55;margin:6px 0}}
.spec small{{color:#a8782c}}
.nums{{display:flex;gap:18px;margin:8px 0;font-size:12px;color:#666}} .nums b{{font-size:18px;color:#1f4e9c}} .nums small{{color:#999}}
.nums .crd{{border-left:1px solid #e3e7ee;padding-left:18px}} .nums .cr{{color:#c0392b}} .nums .csa{{color:#e67e22}}
a.go{{display:inline-block;margin-top:8px;background:#1f4e9c;color:#fff;font-size:12.5px;text-decoration:none;font-weight:600;padding:7px 12px;border-radius:6px}}
a.go:hover{{background:#173d7a}}
img.cmp{{width:100%;background:#fff;border:1px solid #e3e7ee;border-radius:8px;padding:8px;box-sizing:border-box}}
.tablewrap{{overflow-x:auto;background:#fff;border:1px solid #e3e7ee;border-radius:8px;margin-top:8px}}
table.grid{{border-collapse:collapse;width:100%;background:#fff;font-size:12.5px}}
table.grid th,table.grid td{{border:1px solid #e3e7ee;padding:6px 8px;text-align:center}}
table.grid th{{background:#eef2f8}} td.sym{{text-align:left;font-weight:600}} td.g{{color:#0f7b4f;font-weight:700}}
table.grid td{{vertical-align:middle;line-height:1.35}}
.lh{{font-weight:600}} td.g .lh{{color:#0f7b4f}}
.rc{{font-size:10.5px;color:#1f4e9c;margin-top:3px;white-space:nowrap}}
.na{{font-size:10px;color:#b0b6c0;margin-top:3px;white-space:nowrap}}
td.bp{{background:#fdf6e3;box-shadow:inset 0 0 0 2px #d4a72c}} .star{{color:#d4a72c;font-weight:700}}
.up{{color:#0f7b4f;font-weight:700}} .down{{color:#c0392b;font-weight:700}}
td.bp-c{{background:#fff4e5;box-shadow:inset 0 0 0 2px #e6a23c}}
td.bp-l{{background:#fdecea;box-shadow:inset 0 0 0 2px #c0392b}}
td.bp-e{{background:#eef4fb;box-shadow:inset 0 0 0 2px #3d6fb4}}
.bdg{{font-size:11px}}
/* 命中率表：固定布局，股票列收窄，代码/全名/样本说明分行，模型列等宽 */
table.hittab{{table-layout:fixed}}
table.hittab th.h-sym,table.hittab td.sym{{width:96px}}
table.hittab th.h-bh{{width:72px}}
table.hittab td.sym{{text-align:center;padding:5px 6px;vertical-align:middle}}
table.hittab td.sym .tk{{font-size:13px;font-weight:700}}
table.hittab td.sym .nm{{display:block;font-size:10px;color:#888;font-weight:400;line-height:1.3;white-space:normal;text-align:center}}
table.hittab td.sym .na{{white-space:normal;font-size:9.5px;line-height:1.3;margin-top:2px;text-align:center}}
table.hittab .rc{{white-space:normal;font-size:10px;line-height:1.3}}
table.hittab .na{{white-space:normal;font-size:10px;line-height:1.3}}
table.cf td,table.cf th{{font-size:11.5px;padding:5px 6px}}
.cf .t-robust{{color:#0f7b4f;font-weight:700}}.cf .t-caution{{color:#b9770e;font-weight:700}}
.cf .t-lucky{{color:#c0392b;font-weight:700}}.cf .t-consensus{{color:#3d6fb4;font-weight:700}}
.cf .t-short{{color:#1e8449;font-weight:700}}
.warn{{background:#fdecea;border:1px solid #e6a39b;color:#922b21;border-radius:6px;padding:6px 9px;font-size:11px;line-height:1.6;margin:5px 0}}
.caut{{background:#fff7e6;border:1px solid #f0d48a;color:#8a5a00;border-radius:6px;padding:6px 9px;font-size:11px;line-height:1.6;margin:5px 0}}
.ok{{background:#e9f7ef;border:1px solid #aedfc4;color:#1d6b43;border-radius:6px;padding:6px 9px;font-size:11px;line-height:1.6;margin:5px 0}}
.stsev{{background:#fde2e0;border:2px solid #d93025;color:#7b1410;border-radius:6px;padding:7px 10px;font-size:11px;line-height:1.6;margin:6px 0;font-weight:600}}
.stwarn{{background:#fdeedd;border:1.5px solid #ed8600;color:#8a4b00;border-radius:6px;padding:6px 9px;font-size:11px;line-height:1.6;margin:5px 0;font-weight:600}}
.note{{font-size:12px;color:#666;line-height:1.7;margin-top:12px}} a{{color:#1f4e9c}}
.refreshbar{{background:#eef4fb;border:1px solid #b9cdea;color:#274c77;border-radius:6px;padding:8px 12px;font-size:12px;margin:10px 0;line-height:1.6}}
.nettab td.netc{{font-size:11px;padding:4px 6px;line-height:1.4}}
.katbl{{border-collapse:collapse;font-size:12px;width:100%;min-width:1500px}}
.katbl th,.katbl td{{border:1px solid #e3e7ee;padding:4px 6px;text-align:center;white-space:nowrap}}
.katbl thead th{{background:#f4f6fa}}
.katbl td:first-child,.katbl th:first-child{{text-align:left;font-weight:600;background:#fafbfd;position:sticky;left:0;z-index:2}}
.nettab .n3{{font-weight:700;font-size:11.5px}} .nettab .n60,.nettab .n20{{font-size:10.5px;margin-top:1px}}
.nettab .n20{{color:#666}} .nettab small{{font-weight:400}}
.nettab td.nb-star{{background:#fdf6e3;box-shadow:inset 0 0 0 2px #d4a72c}}
.nettab td.nb-champ{{box-shadow:inset 0 0 0 1.5px #0f7b4f}}
.nettab td.bh div{{color:#555;font-weight:600}}
.devw{{background:#fff7e6;border:1px solid #f0d48a;color:#8a5a00;border-radius:6px;padding:6px 9px;font-size:11px;line-height:1.6;margin:5px 0}}
.up-warn{{color:#e67e22 !important}}
.nettab td.nb-champ-warn{{box-shadow:inset 0 0 0 1.5px #e67e22}}
.chwarn{{background:#fdeedd;border:1px solid #f0b57a;color:#9a5a00;border-radius:6px;padding:6px 9px;font-size:11px;line-height:1.6;margin:5px 0}}
.chcancel{{background:#fdecea;border:1px solid #e6a39b;color:#922b21;border-radius:6px;padding:6px 9px;font-size:11px;line-height:1.6;margin:5px 0;font-weight:600}}
.nettab td.nb-robust{{box-shadow:inset 0 0 0 1.5px #27ae60}}
.chrobust{{background:#e8f8f0;border:1px solid #8fd6b0;color:#1e6b43;border-radius:6px;padding:6px 9px;font-size:11px;line-height:1.6;margin:5px 0}}
.tierh{{font-size:12px;font-weight:700;margin:9px 0 2px}}
.tiergood{{color:#1e8449}}.tierwarn{{color:#b9770e}}.tiercancel{{color:#922b21}}
</style></head><body>{tab_bar('models')}<div class='wrap'>
<h1>预测模型对比（多模型容错 + 等权集成体系 · {len(ids)} 个模型，{scope_label}）</h1>
<div class='refreshbar'>🔄 报告刷新：{generated_at}　·　📈 行情数据截止：{data_as_of}（最近收盘交易日）　·　🧩 日度best截止：{best_date or '—'}　·　每次运行自动重算，latest 入口始终指向最新批次</div>
<div class='note'>本页 {len(ids)} 个模型（{_names}）方法论各异、互为容错；<b>集成投票</b>把启用集内当下可用的规则/逻辑回归/动量/均值回归部件动态等权平均（停用某部件自动裁剪），神经网络为非线性模型、冷启动样本门槛更高，<b>单独成列、默认不并入集成</b>以避免小样本污染共识；逻辑回归与神经网络均为 walk-forward 滚动训练，可用 <code>main.py retrain</code> 重置训练/测试集重新跑分；第三方插件按统一口径并列对比；命中率按各模型
样本外结果统计。切换启用模型在桌面启动器「切换预测模型」。
历史命中率来自过去 3 年 walk-forward 样本外回测，“近60检验点”为近期窗口命中率，实盘正确率与<b>信用分</b>来自 <a href='{profile_file("live", current_profile())}'>实盘跟踪页</a>
（每 3 天按真实已验证结果自动重评，样本少时向 50 收缩）。
{weekly_link if symbols else '本次没有周度研究回测。'}当前主模型：<b>{_esc(info(active_model).get('name',active_model))}</b>；本页按{scope_label}（{len(ids)} 个）展示，停用/未启用模型不在日常预测与 best 候选内。</div>
<div class='cards'>{''.join(cards)}</div>
{weekly_chart if symbols else ''}
{daily_block}
<div class='refreshbar' style='background:#f4f4f5;border-color:#d8dade;color:#6a6d73;margin-top:18px'>📚 以下为<b>周度回测口径（研究对照；自 v8.9.13 起不再用于选模）</b>：选模一律以上方【日度命中率主表】★为准；以下保留周度数值供横向研究，其 ★ 为周度口径、可能与日度 best 不同。</div>
<h3 style='margin:12px 0 4px'>分股票 × 分模型 命中率（周度对照：上行＝3年全样本，下行＝近60检验点，★＝周度best）</h3>
{table}
{hit_note}
{net_table}
{conf_block}
</div></body></html>"""
