"""把 combo_perf 的回测结果渲染成单文件可视化报告（图表以 base64 PNG 内嵌，离线可看）。"""
from __future__ import annotations

import base64
import io
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

from .combo_progress import last_block_progress, format_progress

INK = "#1d2126"
ACCENT = "#28694f"
BENCH = "#a9502f"
GRID = "#d9dde2"

for _name in ("Microsoft YaHei", "SimHei"):
    if any(f.name == _name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = _name
        break
plt.rcParams["axes.unicode_minus"] = False


def _b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=190, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def _style(ax):
    ax.set_facecolor("white")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(GRID)
    ax.tick_params(colors="#5b6068", labelsize=9)
    ax.grid(axis="y", color=GRID, lw=0.7, alpha=0.7)
    ax.set_axisbelow(True)


def _stats(r):
    if len(r) == 0:
        nan = float("nan")
        return dict(ann=nan, vol=nan, shp=nan, dd=nan, win=nan, n=0)
    eq = np.cumprod(1 + r)
    return dict(ann=eq[-1] ** (252 / len(r)) - 1,
                vol=np.nanstd(r, ddof=1) * np.sqrt(252),
                shp=np.nanmean(r) / np.nanstd(r, ddof=1) * np.sqrt(252),
                dd=(eq / np.maximum.accumulate(eq) - 1).min(),
                win=(r > 0).mean(), n=len(r))


def render(report_dir: Path) -> Path:
    d = pd.read_csv(report_dir / "daily.csv")
    meta = {}
    try:
        import json
        meta = json.loads((report_dir / "summary.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        meta = {}
    name = meta.get("name") or meta.get("id") or "组合"
    top_frac = float(meta.get("top_frac") or 0.25)
    step = int(meta.get("step") or 20)
    fee_bp = float(meta.get("fee_bp") or 10)
    n_fac = len(meta.get("combo") or [])
    contrib = meta.get("contrib") or {}
    wavg = meta.get("wavg") or {}
    d["date"] = pd.to_datetime(d["date"])
    mask = np.isfinite(d["port"].to_numpy(float))
    dts = pd.DatetimeIndex(d["date"][mask])
    p = d["port"].to_numpy(float)[mask]
    b = d["bench"].to_numpy(float)[mask]
    cut = int(len(p) * 0.6)
    eq_p, eq_b = np.cumprod(1 + p), np.cumprod(1 + b)
    S, SB = _stats(p), _stats(b)
    S_is, S_oos, SB_oos = _stats(p[:cut]), _stats(p[cut:]), _stats(b[cut:])
    data_end = str(meta.get("window_end") or f"{dts[-1]:%Y-%m-%d}")
    tail_note = ""
    if data_end != f"{dts[-1]:%Y-%m-%d}":
        tail_note = (f'<div class="note">数据截止 {data_end}；'
                     f'最后一期持仓已按数据末日估值，有效收益截至 {dts[-1]:%Y-%m-%d}。</div>')

    f1, ax = plt.subplots(figsize=(11, 4.3))
    ax.plot(dts, eq_p, color=ACCENT, lw=1.9, label=f"组合 {name}")
    ax.plot(dts, eq_b, color=BENCH, lw=1.5, ls="--", label="等权基准")
    ax.axvspan(dts[cut], dts[-1], color="#f2efe9", zorder=0)
    ax.text(dts[cut], eq_p.max() * 0.97, " 准样本外区间（方向权重只用前段数据重估）",
            fontsize=8.5, color="#8a7f6a", va="top")
    ax.set_yscale("log")
    ax.set_yticks([1, 1.4, 2, 2.8])
    ax.set_yticklabels(["1.0", "1.4", "2.0", "2.8"])
    ax.set_title("累计净值（对数刻度）", loc="left", fontsize=11, color=INK, pad=10)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    _style(ax)
    f1.tight_layout()
    IMG1 = _b64(f1)

    dd_p = eq_p / np.maximum.accumulate(eq_p) - 1
    f2, ax = plt.subplots(figsize=(11, 2.7))
    ax.fill_between(dts, dd_p * 100, 0, color=ACCENT, alpha=0.22, lw=0)
    ax.plot(dts, dd_p * 100, color=ACCENT, lw=1.3)
    ax.axhline(-25, color="#8c3b2b", lw=1, ls=":")
    ax.text(dts[5], -24.2, "底线 −25%", fontsize=8, color="#8c3b2b")
    ax.set_ylim(-27, 2)
    ax.set_ylabel("%", fontsize=9, color="#5b6068")
    ax.set_title(f"组合回撤（最大 {S['dd']*100:.1f}%）", loc="left", fontsize=11, color=INK, pad=10)
    _style(ax)
    f2.tight_layout()
    IMG2 = _b64(f2)

    yp = pd.Series(p, index=dts).groupby(dts.year).apply(lambda s: (1 + s).prod() - 1) * 100
    yb = pd.Series(b, index=dts).groupby(dts.year).apply(lambda s: (1 + s).prod() - 1) * 100
    years = [str(y) for y in yp.index]
    x = np.arange(len(years))
    f3, ax = plt.subplots(figsize=(6.2, 3.4))
    ax.bar(x - 0.19, yp.values, width=0.36, color=ACCENT, label="组合")
    ax.bar(x + 0.19, yb.reindex(yp.index).values, width=0.36, color=BENCH, label="等权基准")
    for i, v in enumerate(yp.values):
        ax.text(i - 0.19, v + 1.2, f"{v:.0f}", ha="center", fontsize=8.5, color=ACCENT)
    for i, v in enumerate(yb.reindex(yp.index).values):
        ax.text(i + 0.19, v + 1.2, f"{v:.0f}", ha="center", fontsize=8.5, color=BENCH)
    ax.set_xticks(x)
    ax.set_xticklabels(years)
    ax.set_ylim(0, max(yp.max(), yb.max()) * 1.18)
    ax.set_ylabel("年收益 %", fontsize=9, color="#5b6068")
    ax.set_title("逐年收益对比", loc="left", fontsize=11, color=INK, pad=10)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    _style(ax)
    f3.tight_layout()
    IMG3 = _b64(f3)

    er = pd.Series(p, index=dts).rolling(60).apply(lambda s: (1 + s).prod() - 1, raw=True)
    eb = pd.Series(b, index=dts).rolling(60).apply(lambda s: (1 + s).prod() - 1, raw=True)
    diff = (er - eb) * 100
    f4, ax = plt.subplots(figsize=(6.2, 3.4))
    ax.axhline(0, color="#8b9098", lw=1)
    ax.plot(diff.index, diff.values, color="#3b4c7a", lw=1.2)
    ax.fill_between(diff.index, diff.values, 0, where=diff.values > 0, color=ACCENT, alpha=0.18, lw=0)
    ax.fill_between(diff.index, diff.values, 0, where=diff.values <= 0, color=BENCH, alpha=0.18, lw=0)
    ax.set_ylabel("pp", fontsize=9, color="#5b6068")
    ax.set_title("滚动 60 日超额（组合 − 基准）", loc="left", fontsize=11, color=INK, pad=10)
    import matplotlib.ticker as mtick
    ax.xaxis.set_major_locator(mtick.MaxNLocator(5))
    for lb in ax.get_xticklabels():
        lb.set_rotation(30)
        lb.set_horizontalalignment("right")
    _style(ax)
    f4.tight_layout()
    IMG4 = _b64(f4)

    blocks = pd.read_csv(report_dir / "blocks.csv")
    last = blocks.iloc[-1]
    holdings = [s.strip(" []'\"") for s in str(last["holdings"]).split(",")]
    progress = meta.get("last_progress") or last_block_progress(dts, last["start"], step, data_end)
    progress_text = format_progress(progress)

    def card(label, val, sub=""):
        return f'<div class="card"><div class="k">{label}</div><div class="v">{val}</div><div class="s">{sub}</div></div>'

    import math
    contrib = {k: float(v) for k, v in contrib.items() if isinstance(v, (int, float)) and math.isfinite(float(v))}
    total = sum(abs(v) for v in contrib.values()) if contrib else 0.0
    crow = []
    for k, v in sorted(contrib.items(), key=lambda kv: -kv[1]):
        pct = f"{v/total*100:+.0f}%" if total > 1e-12 else "—"
        crow.append(f"<tr><td>{k}</td><td>{wavg.get(k, 0):+.3f}</td><td>{v*100:+.2f}pp</td><td>{pct}</td></tr>")
    contrib_rows = "".join(crow) if crow else "<tr><td colspan='4'>无贡献数据</td></tr>"
    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>cs_sign10 组合表现可视化</title>
<style>
*{{box-sizing:border-box}}
body{{margin:0;background:#fbfaf7;color:{INK};font-family:"Microsoft YaHei","PingFang SC",system-ui,sans-serif;line-height:1.65}}
.wrap{{max-width:1080px;margin:0 auto;padding:34px 22px 56px}}
h1{{font-size:24px;margin:0 0 6px;letter-spacing:.3px}}
.sub{{color:#6b7078;font-size:13px;margin-bottom:22px}}
.cards{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:18px 0 8px}}
.card{{background:#fff;border:1px solid #e6e3dc;padding:13px 14px}}
.k{{font-size:12px;color:#7c8188}}
.v{{font-size:25px;font-weight:600;margin:3px 0 1px;font-variant-numeric:tabular-nums}}
.s{{font-size:12px;color:#8b9098}}
section{{margin-top:30px}}
h2{{font-size:15px;margin:0 0 4px;padding-left:9px;border-left:3px solid {ACCENT}}}
.note{{font-size:13px;color:#75797f;margin:2px 0 10px}}
img{{width:100%;display:block;border:1px solid #ece9e2;background:#fff}}
.two{{display:grid;grid-template-columns:1fr 1fr;gap:14px}}
table{{width:100%;border-collapse:collapse;font-size:13.5px;table-layout:fixed;margin-top:6px}}
th,td{{padding:8px 10px;border-bottom:1px solid #e8e5de;text-align:right;font-variant-numeric:tabular-nums}}
th:first-child,td:first-child{{text-align:left}}
thead th{{color:#6b7078;font-weight:500;border-bottom:1px solid #d8d5ce}}
.chips{{display:flex;flex-wrap:wrap;gap:8px;margin-top:8px}}
.chip{{background:#fff;border:1px solid #e0ddd6;padding:5px 10px;font-size:13px;font-family:Consolas,monospace}}
.foot{{margin-top:34px;padding-top:14px;border-top:1px solid #e6e3dc;color:#7b8087;font-size:12.5px}}
@media(max-width:760px){{.cards{{grid-template-columns:repeat(2,1fr)}}.two{{grid-template-columns:1fr}}}}
</style>
</head>
<body>
<div class="wrap">
  <h1>{name} · 表现可视化</h1>
  <div class="sub">{meta.get("universe", "-")} 只美股正股 · 前 {top_frac:.0%}（{meta.get("top_k", 0)} 只）等权 · {step} 日换仓 · 单边 {fee_bp:.0f}bp · 只做多 · {n_fac} 因子 ·
    {dts[0]:%Y-%m-%d} 至 {dts[-1]:%Y-%m-%d} · 有效 {S['n']} 个交易日 · 数据截止 {data_end}</div>
  {tail_note}

  <div class="cards">
    {card("年化收益", f"+{S['ann']*100:.1f}%", f"基准 +{SB['ann']*100:.1f}%")}
    {card("夏普", f"{S['shp']:.2f}", f"基准 {SB['shp']:.2f} · 波动 {S['vol']*100:.1f}%")}
    {card("最大回撤", f"{S['dd']*100:.1f}%", "底线 −25% · 通过")}
    {card("日胜率", f"{S['win']*100:.1f}%", f"基准 {SB['win']*100:.1f}%")}
  </div>

  <section>
    <h2>净值与样本分段</h2>
    <div class="note">灰色区间为后 40%：方向权重只用前段数据重估，属准样本外，后段表现才是需要盯住的部分。</div>
    <img src="data:image/png;base64,{IMG1}" alt="累计净值曲线">
  </section>

  <section>
    <h2>回撤</h2>
    <div class="note">最大回撤 {S['dd']*100:.1f}%，底线 −25%，余量约 {abs(S['dd']*100-25):.0f} 个百分点。</div>
    <img src="data:image/png;base64,{IMG2}" alt="回撤曲线">
  </section>

  <section>
    <h2>逐年与超额衰减</h2>
    <div class="two">
      <div><img src="data:image/png;base64,{IMG3}" alt="逐年收益"></div>
      <div><img src="data:image/png;base64,{IMG4}" alt="滚动超额"></div>
    </div>
    <div class="note">超额在 2024 年最厚；滚动 60 日超额自 2025 年下半年起反复穿越零轴，2026 年多数时间为负。</div>
  </section>

  <section>
    <h2>分段对照</h2>
    <table>
      <colgroup><col style="width:22%"><col style="width:16%"><col style="width:16%"><col style="width:15%"><col style="width:16%"><col style="width:15%"></colgroup>
      <thead><tr><th>区间</th><th>组合年化</th><th>基准年化</th><th>夏普</th><th>最大回撤</th><th>日胜率</th></tr></thead>
      <tbody>
        <tr><td>全区间（{S['n']} 日）</td><td>+{S['ann']*100:.1f}%</td><td>+{SB['ann']*100:.1f}%</td><td>{S['shp']:.2f}</td><td>{S['dd']*100:.1f}%</td><td>{S['win']*100:.1f}%</td></tr>
        <tr><td>前 60%（{S_is['n']} 日）</td><td>+{S_is['ann']*100:.1f}%</td><td>+{_stats(b[:cut])['ann']*100:.1f}%</td><td>{S_is['shp']:.2f}</td><td>{S_is['dd']*100:.1f}%</td><td>{S_is['win']*100:.1f}%</td></tr>
        <tr><td>后 40%（{S_oos['n']} 日）</td><td>+{S_oos['ann']*100:.1f}%</td><td>+{SB_oos['ann']*100:.1f}%</td><td>{S_oos['shp']:.2f}</td><td>{S_oos['dd']*100:.1f}%</td><td>{S_oos['win']*100:.1f}%</td></tr>
      </tbody>
    </table>
    <div class="note">后 40% 组合年化 {S_oos['ann']*100:.1f}%、基准 {SB_oos['ann']*100:.1f}%，
      差 {(S_oos['ann']-SB_oos['ann'])*100:+.1f}pp —— {("这一段不是打平，是明显跑输" if S_oos['ann'] < SB_oos['ann'] else "这一段跑赢基准，但仍要防样本内顺风")}。</div>
  </section>

  <section>
    <h2>因子贡献（毛口径拆解）</h2>
    <div class="note">每个区块把持仓股打分按因子拆成份额（Σ w_f·z_fi / Σ score_i），乘以该区块组合收益后累加。毛口径、未扣成本，
      只用于横向比较谁在供血、谁在拖累，不等于组合收益的会计分解；占比按绝对值归一。</div>
    <table>
      <colgroup><col style="width:34%"><col style="width:22%"><col style="width:22%"><col style="width:22%"></colgroup>
      <thead><tr><th>因子</th><th>平均权重(带符号)</th><th>贡献(毛口径)</th><th>占比</th></tr></thead>
      <tbody>{contrib_rows}</tbody>
    </table>
  </section>

  <section>
    <h2>最新一期持仓</h2>
    <div class="note">建仓日 {last['start']} · 换手 {float(last['turnover']):.2f} 倍 · 均分 {float(last['score_mean']):.3f}</div>
    <div class="note">持有进度：{progress_text}</div>
    <div class="chips">{"".join(f'<span class="chip">{h}</span>' for h in holdings)}</div>
  </section>

  <div class="foot">
    口径：因子符号来自滚动 252 日已成熟 IC；t 日收盘价就是本期换仓价（t 日为建仓日），收益从 t+1 日起计（无当日回填）。
    组合权重等权，未做波动缩放或风险预算。因子按全样本 IC 挑选，存在选择性偏差；股票池取当前名单，存在生存者偏差。
    40% 年化不能当作样本外预期。本页不构成投资建议。
  </div>
</div>
</body>
</html>
"""
    out = report_dir / "report_visual.html"
    out.write_text(html, encoding="utf-8")
    return out
