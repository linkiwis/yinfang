"""实盘预测跟踪报告 HTML：先选模型、再选股票，不同模型的记录与曲线完全分开。"""
from __future__ import annotations

import html
from .models import MODELS
from .performance_report import tab_bar, profile_file, current_profile

DIRECTION_CN = {1: "看多", -1: "看空", 0: "中性"}


def _esc(s) -> str:
    return html.escape(str(s)) if s is not None else ""


def render_live_html(summary: dict, generated_at: str,
                     backtest_link: str = "models.html",
                     credit: dict | None = None,
                     credit_img: str = "credit_history.png",
                     scope_ids=None, model_catalog=None,
                     data_as_of: str = '—') -> str:
    # 模型清单以注册中心为准（内置 + 已安装插件，天然排除 legacy 旧归档）；
    # scope_ids 给定时只显示该范围（enabled=启用集日常；all=模型池全集积累）。
    from . import model_registry as _registry
    catalog = model_catalog or _registry.catalog()
    order = _registry.catalog_order(catalog)
    want0 = list(scope_ids) if scope_ids is not None else order
    # scope_ids 是调用方按注册中心算出的权威范围；元数据在 catalog 或确有跟踪记录即展示，
    # 仅把完全未知的 id 过滤掉（避免对 catalog_order 二次筛选造成漏显示）。
    want = [m for m in want0 if m in catalog or m in summary]
    model_ids = [m for m in want if m in summary]

    # 当前在册股票集合（watchlist + benchmark）：实盘页把"已下架历史股"分组灰显并标注，
    # 历史记录与曲线图仍保留可查，只是不与当前池混淆（C3：不删数据，仅渲染层分组）。
    try:
        from .watchlist import symbols as _wl
        from .config import load_config as _load_cfg
        _ACTIVE_SET = set(_wl()) | {_load_cfg().get("benchmark", "SPY")}
    except Exception:
        _ACTIVE_SET = None

    # ---- 顶部：模型信用分总览（与模型对比页联动）----
    credit_cards = []
    for mid in model_ids:
        if mid == "legacy":
            continue
        c = (credit or {}).get(mid) or {}
        sc = c.get("score")
        lvl = c.get("level", "—")
        nv = c.get("n_verified", 0)
        delta = c.get("delta")
        if sc is not None:
            score_html = (f"<b>{sc:.0f}</b><small>分</small>"
                          f"<br><span class='lv'>{_esc(lvl)}</span>")
            delta_html = ""
            if isinstance(delta, (int, float)):
                arrow = "▲" if delta > 0 else ("▼" if delta < 0 else "—")
                col = "#2e7d32" if delta > 0 else ("#c0392b" if delta < 0 else "#888")
                delta_html = f"<small style='color:{col}'>{arrow} {abs(delta):.1f}</small>"
        else:
            score_html = "<b>—</b><small>分</small><br><span class='lv'>积累中</span>"
            delta_html = ""
        sa = c.get("short_accuracy")
        sa_txt = f"{sa:.0f}%" if sa is not None else "积累中"
        _adj = c.get("short_adj") or 0
        if _adj:
            sa_txt += f"（短期调整{_adj:+.0f}）"
        credit_cards.append(
            f"<button class='ccard' onclick=\"showModel('{mid}')\">"
            f"<span class='cname'>{_esc(catalog.get(mid,{}).get('name') or MODELS.get(mid,{}).get('name',mid))}</span>"
            f"<span class='cscore'>{score_html}</span>"
            f"<small>已验证 {nv} 次</small>{delta_html}"
            f"<br><small class='cshort'>5日早警 {sa_txt}</small></button>")
    credit_bar = (
        "<div class='creditbar'>"
        "<div class='ctitle'>模型信用分总览（每 1 个交易日按实盘已验证结果自动重评、追加一个节点；样本少时用贝叶斯收缩向 50 收敛，不夸大小样本运气）</div>"
        "<div class='crow'>" + "".join(credit_cards) + "</div>"
        "<div class='czbar'><span class='czlab'>走势图：</span>"
        "<button type='button' class='czbtn' onclick='czoom(-1)'>－</button>"
        "<button type='button' class='czbtn' onclick='czoom(1)'>＋</button>"
        "<button type='button' class='czbtn' onclick='czoom(0)'>重置</button>"
        "<span class='czhint'>日期多时横向拖动查看，＋/－ 缩放横纵轴</span></div>"
        f"<div class='cimgwrap'><img id='creditImg' src='{_esc(credit_img)}' class='cimg'></div>"
        "<div class='cnote'>信用分 = 能力分(回测先验)与实盘分按样本量加权合成；5日早警以“即时战绩分”参与（v8.0.8：从第 1 次兑现就计分、单次约 ±0.2，强收缩 + 样本增益 + 动态封顶防小样本假象）；"
        "信用分历史自 v8.1.9 起<b>每交易日追加一个节点</b>（跟随报告刷新；周末/非交易日不追加、同一交易日多次运行不重复记；起点为在册模型实盘跟踪首日 2026-09-16，历史节点已按 predict_log 回放重建）。"
        "图中<b style='color:#b3261e'>红色竖线</b>＝信用分判定规则变更日（09-22 v7.0 贝叶斯体系、09-24 v8.0.8 早警即时STA；本图统一按最新规则回放，红线仅标示历史变更、截断前后）。"
        f"<a href='{profile_file("credit", current_profile())}'>→ 模型信用分页（各模型加减分缘由）</a>　"
        f"<a href='{profile_file("models", current_profile())}'>→ 查看模型方法论与历史回测命中率</a></div></div>"
    )

    model_btns, model_blocks = [], []
    for mi, mid in enumerate(model_ids):
        mdata = summary[mid]
        _sp = catalog.get(mid, {})
        minfo = {"name": _sp.get("name") or mdata.get("model_name", mid),
                 "short": _sp.get("short") or mid,
                 "style": _sp.get("style") or "",
                 "desc": _sp.get("desc") or ""}
        ov = mdata["overall"]
        acc = ov["accuracy"]
        acc_s = f"{acc:.0f}%" if acc is not None else "待验证"
        sh = ov.get("short_accuracy")
        sh_s = f"5日早警{sh:.0f}%" if sh is not None else "5日早警—"
        model_btns.append(
            f"<button class='mdl' id='mbtn_{mid}' onclick=\"showModel('{mid}')\">"
            f"{_esc(minfo.get('name', mid))}<small>{acc_s} · {sh_s} · "
            f"{ov['n_verified']}/{ov['n_records']}</small></button>")

        _all_syms = sorted(mdata["per_symbol"].keys())
        if _ACTIVE_SET is not None:
            _act_syms = [s for s in _all_syms if s in _ACTIVE_SET]
            _ret_syms = [s for s in _all_syms if s not in _ACTIVE_SET]
        else:
            _act_syms, _ret_syms = _all_syms, []
        sym_order = _act_syms + _ret_syms
        sym_btns, sym_panels = [], []
        for si, sym in enumerate(sym_order):
            info = mdata["per_symbol"][sym]
            sacc = f"{info['accuracy']:.0f}%" if info["accuracy"] is not None else "待验证"
            sh = info.get("short_accuracy")
            ssh = f"· 5日{sh:.0f}%" if sh is not None else ""
            is_ret = _ACTIVE_SET is not None and sym not in _ACTIVE_SET
            if _ret_syms and si == len(_act_syms):
                sym_btns.append(
                    "<div style='flex-basis:100%;font-size:11px;color:#999;"
                    "padding:4px 2px;border-top:1px dashed #ccc;margin-top:4px'>"
                    "—— 已下架历史（仅留存可查，不在当前股票池）——</div>")
            _cls = "stk retired" if is_ret else "stk"
            _tag = "<small style='color:#c0392b;font-weight:700'>已下架</small>" if is_ret else ""
            sym_btns.append(
                f"<button class='{_cls}' id='{mid}_{sym}_btn' onclick=\"showSym('{mid}','{sym}')\">"
                f"{_tag}{sym}<small>{_esc(info['name'])}<br>{sacc} {ssh}</small></button>")
            rows_html = []
            for row in list(reversed(info["rows"]))[:10]:
                v, correct = row["verified"], row.get("correct", "")
                if v == 1 and str(correct) in ("1",):
                    mark = "<span style='color:#2e7d32'>✓ 正确</span>"
                elif v == 1 and str(correct) == "0":
                    mark = "<span style='color:#c0392b'>✗ 错误</span>"
                else:
                    mark = "<span style='color:#999'>⏳ 等待验证</span>"
                try:
                    d = DIRECTION_CN.get(int(float(row["direction"])), "—")
                except (ValueError, TypeError):
                    d = "—"
                ml = row.get("ml_prob_20d")
                ml_s = f"{float(ml)*100:.0f}%" if ml not in (None, "", "nan") and str(ml) != "nan" else "—"
                ret = row.get("future_ret", "")
                rows_html.append(
                    f"<tr><td>{_esc(row['predict_date'])}</td>"
                    f"<td>{_esc(row['rating'])}</td><td>{d}</td>"
                    f"<td>{float(row['total_score']):.1f}</td><td>{ml_s}</td>"
                    f"<td>{float(row['close_at_predict']):.2f}</td>"
                    f"<td>{(f'{float(ret):+.1f}%' if ret not in (None,'') and str(ret)!='nan' else '—')}</td>"
                    f"<td>{mark}</td></tr>")
            table = (
                "<table class='rec'><tr><th>预测日</th><th>评级</th><th>方向</th><th>模型分</th>"
                "<th>20日上涨概率</th><th>当时收盘</th><th>20日后收益</th><th>判定</th></tr>"
                + "".join(rows_html) + "</table>") if rows_html else "<p>暂无记录。</p>"
            acc_txt = f"{info['accuracy']:.1f}%" if info["accuracy"] is not None else "—"
            sh = info.get("short_accuracy")
            sh_txt = f"，5日早警 {sh:.1f}%（{info.get('n_short',0)} 次）" if sh is not None else "，5日早警待积累"
            _ret_tag = " <span style='color:#c0392b;font-size:12px'>[已下架历史]</span>" if is_ret else ""
            sym_panels.append(
                f"<div class='panel' id='{mid}_{sym}' style=\"{'display:block' if si==0 else 'display:none'}\">"
                f"<h3>{_esc(info['name'])}（{sym}）{_ret_tag}　记录 {info['n_records']} 条，"
                f"主周期(20日) {info['n_verified']} 条正确率 {acc_txt}{sh_txt}</h3>"
                f"<img src='{mid}_{sym}_live.png' style='max-width:100%;border:1px solid #ddd;border-radius:6px'>"
                f"{table}</div>")

        model_blocks.append(
            f"<div class='mblock' id='model_{mid}' style=\"{'display:block' if mi==0 else 'display:none'}\">"
            f"<div class='mhead'><b>{_esc(minfo.get('name', mid))}</b>"
            f"<span class='mstyle'>{_esc(minfo.get('style',''))}</span>"
            f"<span class='mdesc'>{_esc(minfo.get('desc',''))}</span>"
            f"<span class='mstat'>总记录 {ov['n_records']}｜主周期20日 {ov['n_verified']}｜"
            f"整体正确率 {(f'{acc:.1f}%' if acc is not None else '待积累')}｜"
            f"5日早警 {(f'{sh:.1f}%' if (sh:=ov.get('short_accuracy')) is not None else '待积累')}</span></div>"
            f"<div class='toolbar'>{''.join(sym_btns) or '暂无股票记录'}</div>"
            f"{''.join(sym_panels)}</div>")

    return f"""<!DOCTYPE html><html lang='zh-CN'><head><meta charset='utf-8'>
<title>实盘预测跟踪 · 多模型 · {generated_at}</title>
<style>
body{{font-family:'Microsoft YaHei',sans-serif;margin:0;background:#f5f6f8;color:#1f2d3d}}
.wrap{{max-width:1080px;margin:0 auto;padding:20px}}
h1{{font-size:22px;margin:6px 0}}
.modelbar{{background:#fff;border:1px solid #e3e7ee;border-radius:8px;padding:10px;display:flex;flex-wrap:wrap;gap:8px;margin:10px 0}}
button.mdl{{background:#eef2f8;border:1px solid #cfd9ea;border-radius:6px;padding:9px 14px;font-family:inherit;cursor:pointer;font-size:14px;font-weight:700;color:#1f4e9c}}
button.mdl small{{display:block;font-size:10px;font-weight:400;color:#666;margin-top:2px}}
button.mdl.active{{background:#0f7b4f;color:#fff;border-color:#0f7b4f}} button.mdl.active small{{color:#dff3e8}}
.mblock{{background:transparent}}
.mhead{{background:#fff;border:1px solid #e3e7ee;border-radius:8px;padding:10px 14px;margin-top:12px;font-size:14px}}
.mstyle{{color:#0f7b4f;font-size:12px;margin-left:10px}} .mdesc{{display:block;color:#666;font-size:12px;margin-top:4px;line-height:1.6}}
.mstat{{float:right;color:#1f4e9c;font-weight:700;font-size:13px}}
.toolbar{{background:#fff;border:1px solid #e3e7ee;border-radius:8px;padding:10px;display:flex;flex-wrap:wrap;gap:8px;margin:10px 0}}
button.stk{{background:#eef2f8;border:1px solid #cfd9ea;border-radius:6px;padding:8px 12px;font-family:inherit;cursor:pointer;font-size:14px;font-weight:700;color:#1f4e9c}}
button.stk small{{display:block;font-size:10px;font-weight:400;color:#666;margin-top:2px}}
button.stk.active{{background:#1f4e9c;color:#fff;border-color:#1f4e9c}} button.stk.active small{{color:#dbe6f7}}
button.stk.retired{{background:#f1f1f1;border-color:#ddd;color:#9a9a9a}} button.stk.retired small{{color:#aaa}}
.panel{{background:#fff;border:1px solid #e3e7ee;border-radius:8px;padding:16px;margin-top:10px}}
.panel h3{{margin:0 0 10px;font-size:16px}}
table.rec{{border-collapse:collapse;width:100%;margin-top:10px;font-size:13px}}
table.rec th,table.rec td{{border:1px solid #e3e7ee;padding:5px 8px;text-align:center}}
table.rec th{{background:#eef2f8}}
.note{{font-size:12px;color:#666;line-height:1.7;margin-top:12px}} a{{color:#1f4e9c}}
.creditbar{{background:#fff;border:1px solid #e3e7ee;border-radius:8px;padding:12px;margin:10px 0}}
.ctitle{{font-size:13px;font-weight:700;color:#1f2d3d;margin-bottom:8px}}
.crow{{display:flex;flex-wrap:wrap;gap:8px}}
button.ccard{{flex:1;min-width:130px;background:#f7f9fc;border:1px solid #d8e0ee;border-radius:8px;padding:8px 10px;font-family:inherit;cursor:pointer;text-align:center}}
.ccard .cname{{display:block;font-size:12px;font-weight:700;color:#1f4e9c}}
.ccard .cscore{{display:block;font-size:22px;color:#1f2d3d;margin:2px 0}}
.ccard .cscore small{{font-size:11px;color:#888}}
.ccard .lv{{font-size:11px;color:#0f7b4f;font-weight:700}}
.ccard small{{font-size:10px;color:#666}} .ccard .cshort{{color:#e67e22}}
.cnote{{font-size:12px;color:#666;margin-top:8px}}
.cimgwrap{{overflow-x:auto;margin-top:10px;border:1px solid #e3e7ee;border-radius:6px}}
.cimg{{display:block;width:100%;min-width:280px;border-radius:6px}}
.czbar{{display:flex;align-items:center;flex-wrap:wrap;gap:6px;margin-top:10px;font-size:12px}}
.czlab{{font-weight:700;color:#1f2d3d}}
.czbtn{{background:#eef2f8;border:1px solid #cfd9ea;border-radius:5px;padding:2px 10px;font-family:inherit;font-size:13px;cursor:pointer;color:#1f4e9c}}
.czbtn:hover{{background:#e0e8f4}}
.czhint{{color:#888;margin-left:4px}}
.refreshbar{{background:#eef4fb;border:1px solid #b9cdea;color:#274c77;border-radius:6px;padding:8px 12px;font-size:12px;margin:10px 0;line-height:1.6}}
</style></head><body>{tab_bar('live')}<div class='wrap'>
<h1>实盘预测跟踪 · 多模型分开记录</h1>
<div class='refreshbar'>🔄 报告刷新：{generated_at}　·　📈 行情数据截止：{data_as_of}（最近收盘交易日）　·　每次运行自动重算，latest 入口始终指向最新批次</div>
<div class='note'>每次运行把<b>每个模型</b>对每只股票当日的首次判断落库（方向/模型分/上涨概率/当时收盘），
满 <b>5 个交易日</b>先做短周期早警回验、满 <b>20 个交易日</b>做正式主验证。先在下方选择模型，再点股票按钮查看——
不同模型数据彼此独立、不混在一起。（v3.1 前的旧单模型记录 legacy 已归档不展示。）
模型方法论对比与历史回测见 <a href='{_esc(backtest_link)}'>模型对比页</a>。</div>
{credit_bar}
<div class='modelbar'>{''.join(model_btns)}</div>
{''.join(model_blocks)}
<div class='note'>仅供学习研究，历史正确率不代表未来收益，不构成投资建议。生成时间：{generated_at}</div>
</div>
<script>
let cz=100;
const FIT_PX=1300;  // 基础图宽(约11in×110dpi)；PNG 更宽＝交易日多，按固有宽度显示、可横向拖动
function cfitWidth(){{
  const w=document.querySelector('.cimgwrap'), im=document.getElementById('creditImg');
  const nat=(im&&im.naturalWidth)||0;
  return nat>FIT_PX ? nat : w.clientWidth;
}}
function capply(){{
  const im=document.getElementById('creditImg');
  if(im) im.style.width=Math.round(cfitWidth()*cz/100)+'px';
}}
function czoom(d){{
  if(d===0){{cz=100;}} else {{cz=Math.max(40,Math.min(400,cz+d*25));}}
  capply();
}}
window.addEventListener('resize',()=>{{if(cz===100)capply();}});
(function cinit(){{
  const im=document.getElementById('creditImg');
  if(im){{im.addEventListener('load',capply);capply();}}
}})();
function showModel(m){{
  document.querySelectorAll('.mblock').forEach(b=>b.style.display='none');
  document.getElementById('model_'+m).style.display='block';
  document.querySelectorAll('button.mdl').forEach(b=>b.classList.remove('active'));
  document.getElementById('mbtn_'+m).classList.add('active');
  location.hash='model='+m;
}}
function showSym(m,s){{
  const blk=document.getElementById('model_'+m);
  blk.querySelectorAll('.panel').forEach(p=>p.style.display='none');
  document.getElementById(m+'_'+s).style.display='block';
  blk.querySelectorAll('button.stk').forEach(b=>b.classList.remove('active'));
  document.getElementById(m+'_'+s+'_btn').classList.add('active');
}}
(function init(){{
  const hm=location.hash.match(/model=([\\w]+)/);
  const m=hm?hm[1]:{{json_first}};
  showModel(m);
}})();
</script></body></html>""".replace("{json_first}", repr(model_ids[0]) if model_ids else "'rule'")
