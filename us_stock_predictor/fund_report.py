"""二次基金预测 · 独立报告渲染（与股票报告物理分开，自包含、离线可开）。

产出（reports/fund/{run_id}/）：
- index.html            基金总览：所有基金卡片 + 综合可信信号；
- fund_{组合}.html       每只基金详情：净值曲线(SVG)、当前可信判断、各模型当前概率、
                         历史 walk-forward 命中率、best 模型高亮；
- latest_fund.html      重定向到最新总览（写在 reports/fund/）。

视觉语言与系统一致（暖白/卡片/圆角/黄底标签），但导航独立，不引用股票 tab_bar。
"""
from __future__ import annotations

import html as _h

from . import fund_store as FS

_CSS = """
body{font-family:'Microsoft YaHei',sans-serif;margin:0;background:#f5f6f8;color:#1f2d3d}
.wrap{max-width:1100px;margin:0 auto;padding:20px}
h1{font-size:22px;margin:6px 0}h2{font-size:17px;margin:18px 0 8px}
.bar{position:sticky;top:0;z-index:60;background:#fff;border-bottom:1px solid #e3e7ee;padding:10px 14px}
.bar .tt{font-size:15px;font-weight:700;margin-bottom:8px}
.pills{display:flex;flex-wrap:wrap;gap:8px;background:linear-gradient(90deg,#fdf3d8,#fef9ec);
  border:1px solid #ecd9a0;border-radius:8px;padding:8px 10px}
.pill{font-size:13px;padding:7px 13px;border-radius:16px;text-decoration:none;
  background:#fff;border:1px solid #d8c896;color:#7a5f16}
.pill.act{background:#c0392b;color:#fff;border-color:#c0392b;font-weight:700}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:12px;margin:14px 0}
.card{background:#fff;border:1px solid #e3e7ee;border-radius:10px;padding:14px}
.card.ct{border:2px solid #1f4e9c}
.ct2{font-size:16px;font-weight:700}.sub{font-size:11.5px;color:#888;margin-top:2px}
.nums{display:flex;gap:16px;margin:10px 0;flex-wrap:wrap}
.nums div{border-left:1px solid #e3e7ee;padding-left:12px}
.nums b{font-size:18px}.nums small{display:block;color:#999;font-size:11px}
.up{color:#0f7b4f;font-weight:700}.down{color:#c0392b;font-weight:700}
.tag{font-size:11px;padding:2px 8px;border-radius:10px;color:#fff;font-weight:400}
.sig{border-radius:8px;padding:9px 12px;font-size:12.5px;line-height:1.6;margin:8px 0;font-weight:600}
.sig.ok{background:#e8f8f0;border:1px solid #8fd6b0;color:#1e6b43}
.sig.warn{background:#fdeedd;border:1px solid #f0b57a;color:#8a4b00}
.sig.bad{background:#fdecea;border:1px solid #e6a39b;color:#922b21}
.tablewrap{overflow-x:auto;background:#fff;border:1px solid #e3e7ee;border-radius:10px;margin-top:8px}
table{border-collapse:collapse;width:100%;font-size:12.5px}
th,td{border:1px solid #e3e7ee;padding:6px 9px;text-align:center}
th{background:#eef2f8}td.l{text-align:left}
td.bp{background:#fdf6e3;box-shadow:inset 0 0 0 2px #d4a72c;font-weight:700}
a{color:#1f4e9c;text-decoration:none}.note{font-size:12px;color:#666;line-height:1.7;margin-top:12px}
.refreshbar{background:#eef4fb;border:1px solid #b9cdea;border-radius:8px;padding:8px 12px;font-size:12px;margin:10px 0}
svg{width:100%;height:260px;background:#fff;border:1px solid #e3e7ee;border-radius:10px}
"""


def _model_names() -> dict:
    from .model_registry import catalog
    return {m: v.get("name", m) for m, v in catalog().items()}


def _drawdown(nav) -> float:
    import numpy as np
    v = np.asarray(nav["nav"], dtype=float)
    peak = np.maximum.accumulate(v)
    return float(v[-1] / peak[-1] - 1.0)


def _signal(best_mid: str, latest: dict, drawdown: float) -> tuple[str, str, str]:
    """返回 (级别 ok/warn/bad, 标题, 说明)。"""
    p = latest.get(best_mid)
    p = float(p) if isinstance(p, (int, float)) else 0.5
    if p >= 0.6 and drawdown > -0.12:
        return "ok", "可信 · 可继续跟随", (
            f"best 模型当前20日上涨概率 {p:.0%}（≥60%），回撤 {drawdown:.1%} 尚浅，"
            "策略净值形态健康，二次预测支持继续跟随。")
    if p <= 0.4 or drawdown <= -0.20:
        return "bad", "警惕 · 策略失效风险", (
            f"best 模型当前概率 {p:.0%}（≤40%）或回撤已达 {drawdown:.1%}，"
            "净值处于弱势，二次预测提示该策略当下可信度低，应谨慎/降低依赖。")
    return "warn", "中性 · 观察", (
        f"best 模型当前概率 {p:.0%}、回撤 {drawdown:.1%}，信号不明确，"
        "建议维持但密切观察，等待概率重新站上 60%。")


def _fund_bar(current: str, profiles: list[str]) -> str:
    pills = []
    for p in profiles:
        cls = "pill act" if p == current else "pill"
        pills.append(f"<a class='{cls}' href='fund_{_h.escape(p)}.html'>💰 {_h.escape(p)}</a>")
    return ("<div class='bar'><div class='tt'>💰 二次基金预测中心"
            "<span style='font-size:11.5px;font-weight:400;color:#888;margin-left:8px;'>"
            "把 kelly_conf5 策略净值当股票再预测，判断当下是否可信</span></div>"
            f"<div class='pills'>{''.join(pills)}</div></div>")


def _nav_svg(nav) -> str:
    """纯 SVG 净值曲线（离线、无外部依赖）。"""
    import numpy as np
    v = np.asarray(nav["nav"], dtype=float)
    n = len(v)
    W, H, pad = 1040, 240, 28
    lo, hi = float(v.min()), float(v.max())
    rng = max(hi - lo, 1e-9)

    def X(i):
        return pad + (W - 2 * pad) * i / max(n - 1, 1)

    def Y(val):
        return H - pad - (H - 2 * pad) * (val - lo) / rng

    pts = " ".join(f"{X(i):.1f},{Y(v[i]):.1f}" for i in range(n))
    base = Y(1.0) if lo <= 1.0 <= hi else Y(lo)
    return (
        f"<svg viewBox='0 0 {W} {H}' preserveAspectRatio='none'>"
        f"<line x1='{pad}' y1='{base:.1f}' x2='{W-pad}' y2='{base:.1f}' "
        "stroke='#c0392b' stroke-dasharray='5 4' stroke-width='1'/>"
        f"<polyline points='{pts}' fill='none' stroke='#1f4e9c' stroke-width='2'/></svg>")


def render_detail(profile: str, stats: dict, nav, profiles: list[str]) -> str:
    names = _model_names()
    dd = _drawdown(nav)
    lvl, title, desc = _signal(stats["fund_best"], stats["latest"], dd)
    best = stats["fund_best"]
    latest = stats["latest"]
    decay = stats["decay_hit"]

    # 当前概率表（按概率排序）
    rows = []
    for mid, p in sorted(latest.items(), key=lambda kv: -(kv[1] or 0)):
        cls = "bp" if mid == best else ""
        pv = f"{p:.0%}" if isinstance(p, (int, float)) else "—"
        mark = " ⭐best" if mid == best else ""
        rows.append(f"<tr><td class='l'>{_h.escape(names.get(mid,mid))}{mark}</td>"
                    f"<td class='{cls}'>{pv}</td></tr>")
    # 历史命中率表
    hrows = []
    for mid, v in sorted(decay.items(), key=lambda kv: -(kv[1] or 0)):
        cls = "bp" if mid == best else ""
        vv = f"{v:.1%}" if isinstance(v, (int, float)) else "—"
        hrows.append(f"<tr><td class='l'>{_h.escape(names.get(mid,mid))}</td>"
                     f"<td class='{cls}'>{vv}</td></tr>")
    return f"""<!DOCTYPE html><html lang='zh-CN'><head><meta charset='utf-8'>
<title>基金 {_h.escape(profile)} · 二次预测</title><style>{_CSS}</style></head><body>
{_fund_bar(profile, profiles)}<div class='wrap'>
<h1>💰 基金 FUND_{_h.escape(profile)} <span class='sub'>（对应策略组合「{_h.escape(profile)}」的 kelly_conf5 净值）</span></h1>
<div class='refreshbar'>检验点 {stats['n_points']} 个 · 基准上涨率 {stats['base_up_rate']:.1%} ·
最新净值 {nav['nav'].iloc[-1]:.3f} · 数据截至 {_h.escape(str(nav['date'].iloc[-1]))}</div>
<h2>基金净值走势（红虚线=净值 1.0 起点）</h2>{_nav_svg(nav)}
<h2>二次预测 · 当前可信判断</h2>
<div class='sig {lvl}'><b>{_h.escape(title)}</b><br>{_h.escape(desc)}</div>
<h2>各模型当前 20 日上涨概率</h2>
<div class='tablewrap'><table><tr><th>模型</th><th>当前概率</th></tr>{''.join(rows)}</table></div>
<h2>各模型 walk-forward 衰减命中率（历史可信度）</h2>
<div class='tablewrap'><table><tr><th>模型</th><th>衰减命中率</th></tr>{''.join(hrows)}</table></div>
<p class='note'>说明：基金仅一条净值、无成交量，KDJ/ATR/量能类指标退化；二次预测识别的是
"策略净值是否处于失效/回撤状态"，不能预判底层股票的突发利空。结果为统计研究，不构成投资建议。</p>
</div></body></html>"""


def _signal_legend() -> str:
    """总览卡片信号的判定口径说明（三档阈值）。"""
    def chip(txt, bg, fg, bd):
        return (f"<span style='display:inline-block;padding:3px 9px;border-radius:6px;"
                f"background:{bg};color:{fg};border:1px solid {bd};font-weight:700;"
                f"white-space:nowrap;'>{txt}</span>")

    rows = [
        (chip("可信 · 可继续跟随", "#e8f8f0", "#1e6b43", "#8fd6b0"),
         "概率 ≥60% <b>且</b> 回撤 &lt;12%", "净值形态健康，二次预测支持继续跟"),
        (chip("中性 · 观察", "#fdeedd", "#8a4b00", "#f0b57a"),
         "介于两者之间（概率约 40%~60%、回撤未达 20%）", "信号不明确，维持但密切观察"),
        (chip("警惕 · 策略失效风险", "#fdecea", "#922b21", "#e6a39b"),
         "概率 ≤40% <b>或</b> 回撤 ≥20%", "当下可信度低，应谨慎/降低依赖"),
    ]
    trs = "".join(f"<tr><td>{a}</td><td class='l'>{b}</td><td class='l'>{c}</td></tr>"
                  for a, b, c in rows)
    return f"""<div class='tablewrap' style='padding:12px 14px;'>
<div style='font-size:13.5px;font-weight:700;margin-bottom:6px;'>卡片信号怎么看（不是单一技术指标，而是综合判定灯）</div>
<p style='font-size:12px;color:#555;line-height:1.7;margin:0 0 9px;'>
每只基金卡片上的信号由两个量按固定阈值综合判定：<b>best 模型当前 20 日上涨概率</b>
（模型对当前净值点的预测）与 <b>当前回撤</b>（最新净值较历史最高点的跌幅）。共分三档：</p>
<table style='font-size:12px;'><tr><th>信号</th><th>触发条件</th><th>含义</th></tr>{trs}</table>
<p class='note' style='margin:10px 0 0;'>概率、回撤均为模型对净值序列的统计输出，属研究参考而非买卖指令；
二次预测无法预判底层股票突发利空。</p></div>"""


def render_overview(items: list[dict], profiles: list[str]) -> str:
    """items: [(profile, stats, nav)]。"""
    cards = []
    for profile, stats, nav in items:
        dd = _drawdown(nav)
        lvl, title, _ = _signal(stats["fund_best"], stats["latest"], dd)
        names = _model_names()
        ret = float(nav["nav"].iloc[-1]) - 1.0
        p = stats["latest"].get(stats["fund_best"])
        ps = f"{p:.0%}" if isinstance(p, (int, float)) else "—"
        cards.append(f"""<div class='card'><div class='ct2'>💰 FUND_{_h.escape(profile)}</div>
<div class='sub'>对应策略组合「{_h.escape(profile)}」 · {stats['n_points']} 检验点</div>
<div class='nums'>
<div><b>{nav['nav'].iloc[-1]:.3f}</b><small>最新净值</small></div>
<div class='{'up' if ret>=0 else 'down'}'><b>{ret:+.1%}</b><small>累计收益</small></div>
<div class='down'><b>{dd:.1%}</b><small>当前回撤</small></div></div>
<div class='sub'>best 模型：{_h.escape(names.get(stats['fund_best'],stats['fund_best']))} · 当前概率 {ps}</div>
<div class='sig {lvl}'>{_h.escape(title)}</div>
<a class='pill' style='display:inline-block;margin-top:6px;' href='fund_{_h.escape(profile)}.html'>查看完整报告 →</a>
</div>""")
    return f"""<!DOCTYPE html><html lang='zh-CN'><head><meta charset='utf-8'>
<title>二次基金预测总览</title><style>{_CSS}</style></head><body>
<div class='bar'><div class='tt'>💰 二次基金预测中心 · 总览</div>
<div class='pills'>{''.join(f"<a class='pill' href='fund_{_h.escape(p)}.html'>💰 {_h.escape(p)}</a>" for p in profiles)}</div></div>
<div class='wrap'><h1>二次基金预测总览（{len(items)} 只基金）</h1>
<div class='refreshbar'>每只基金对应一个策略组合的 kelly_conf5 策略净值；用原模型对净值再预测，
判断该策略当下是否可信。点击卡片进入单只基金完整报告。</div>
<div class='cards'>{''.join(cards)}</div>
{_signal_legend()}</div></body></html>"""
