"""组合实测：按 spec（因子/权重模式/仓位/优先级）跑单个或多个组合，出详细报告与横向对比。

口径：默认前 25% 等权、20 日换仓、单边 10bp、只做多；权重方向只用已成熟数据。
单组合：reports/combo_perf_<时间戳>/（report.md / summary.json / daily.csv / blocks.csv / report_visual.html）
多组合：reports/combo_batch_<时间戳>/（compare.md / compare.csv / compare_visual.html）+ 各自子报告
"""
from __future__ import annotations

import argparse
import calendar
import html
import json
import sys
from datetime import datetime, date
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as cfgmod
from . import datastore
from . import factor_silence
from . import workbench
from .combo_specs import load_specs
from .combo_progress import last_block_progress, format_progress
from .cs_combo import run, metrics, bench_daily
from .cs_screen import build_full_panel, UNIVERSE_EXCLUDE
from .factor_pipeline import winsor_z
from .cross_section import MIN_XS

MODE_CN = {"sign_equal": "仅方向等权", "ic": "滚动 IC 加权", "custom": "自定义权重"}
RANK_KEYS = {"sharpe": "sharpe", "annual": "annual", "maxdd": "maxdd", "calmar": "calmar"}


def parse_as_of(value):
    """把 --as-of/界面输入解析为交易日；空值表示使用全部历史。"""
    if value is None or not str(value).strip():
        return None
    ts = pd.Timestamp(str(value).strip())
    if ts.tzinfo is not None:
        ts = ts.tz_convert(None)
    return ts.normalize()


def trading_dates(cfg):
    """工作台标的池的交易日并集（只读本地日 K，不建因子面板）。"""
    idx = set()
    for sym in _universe(cfg):
        raw = datastore.load_kline(sym)
        if raw is None or raw.empty or "date" not in raw.columns:
            continue
        idx |= set(pd.to_datetime(raw["date"]).dt.normalize())
    if not idx:
        raise ValueError("工作台没有可用行情，无法确定测试时间窗")
    return pd.DatetimeIndex(sorted(idx))


def latest_trading_date(cfg):
    return trading_dates(cfg)[-1]


def normalize_as_of(cfg, value):
    """把请求日期对齐到“不晚于该日”的最后一个真实交易日，避免周末/节假日空窗。

    返回 YYYY-MM-DD；空值返回 None（全部历史）。请求日早于本地数据起点时报错。
    """
    ts = parse_as_of(value)
    if ts is None:
        return None
    dates = trading_dates(cfg)
    prior = dates[dates <= ts]
    if not len(prior):
        raise ValueError(f"测试截止日 {ts.date()} 早于本地行情起点 {dates[0].date()}")
    return str(prior[-1].date())


def shift_month(day, months):
    """自然月加减；目标月没有该日时取月末（如 1/31 + 1 月 → 2/28）。"""
    base = pd.Timestamp(day).date() if not isinstance(day, date) else day
    y = base.year + (base.month - 1 + int(months)) // 12
    m = (base.month - 1 + int(months)) % 12 + 1
    d = min(base.day, calendar.monthrange(y, m)[1])
    return date(y, m, d)


def month_end(day):
    """返回该自然月的最后一天；测试时间窗按钮用它落到月末交易日。"""
    d = pd.Timestamp(day).date() if not isinstance(day, date) else day
    return date(d.year, d.month, calendar.monthrange(d.year, d.month)[1])



def yearly(daily, dates):
    d = pd.Series(daily, index=pd.to_datetime(dates))
    out = {}
    for y, s in d.groupby(d.index.year):
        s = s.dropna()
        if len(s) < 20:
            continue
        out[int(y)] = {"days": int(len(s)), "total": float((1 + s).prod() - 1),
                       "annual": float((1 + s).prod() ** (252 / len(s)) - 1)}
    return out


def _universe(cfg):
    allow = bool(cfg.get("_allow_all_symbols"))
    return [w["symbol"].upper() for w in cfg.get("watchlist", [])
            if allow or w["symbol"].upper() not in UNIVERSE_EXCLUDE]


def evaluate(spec: dict, cfg=None, syms=None, panel=None, xz=None, bench=None, as_of=None) -> dict:
    """跑一个 spec，返回指标、日收益、区块与元数据（不落盘）。

    panel/xz/bench 可外部传入并复用：同一批因子扫参数时只建一次截面，避免重复加载行情。
    as_of 非空时，若传入 panel，panel 的最后日期不得晚于 as_of；面板构建也会在原始日 K 上先截断，
    保证短窗口测试不读截止日之后的行情。panel 的 ids 可以是 spec 的超集，内部按 spec 顺序切片。
    """
    cfg = cfg or cfgmod.load_config()
    syms = syms or _universe(cfg)
    ids_req = [str(f) for f in spec.get("factors", [])]
    wid = str(spec.get("_workbench") or cfg.get("_workbench") or workbench.DEFAULT_ID)
    paused = factor_silence.blocked(wid, ids_req)
    if paused:
        raise ValueError(
            f"组合「{spec.get('id') or spec.get('name') or '—'}」含静默因子："
            + "、".join(paused)
            + f"；请先在候选库恢复使用，或从组合中移除。工作台={wid}"
        )
    as_of_ts = parse_as_of(as_of if as_of is not None else spec.get("_as_of"))
    if panel is None:
        panel = build_full_panel(syms, ids=ids_req, end_date=as_of_ts)
        xz = winsor_z(panel["x"])
        bench = bench_daily(panel)
    else:
        p_dates = pd.to_datetime(panel["dates"]).normalize()
        if as_of_ts is not None and len(p_dates) and p_dates[-1] > as_of_ts:
            raise ValueError(f"传入面板截止 {p_dates[-1].date()} 晚于测试截止 {as_of_ts.date()}，拒绝前视")
        ids_all = list(panel.get("ids") or [])
        missing = [f for f in ids_req if f not in ids_all]
        if missing:
            raise ValueError("传入面板缺少组合因子：" + "、".join(missing))
        if ids_all != ids_req:
            cols = [ids_all.index(f) for f in ids_req]
            panel = dict(panel)
            panel["ids"] = list(ids_req)
            panel["x"] = panel["x"][:, :, cols]
            if xz is not None:
                xz = xz[:, :, cols]
        if xz is None:
            xz = winsor_z(panel["x"])
        if bench is None:
            bench = bench_daily(panel)
    ids = panel["ids"]
    dates = pd.to_datetime(panel["dates"])
    window_end = str(dates[-1].date()) if len(dates) else ""
    if as_of_ts is not None and len(dates) and dates[-1] > as_of_ts:
        raise ValueError(f"面板截止 {dates[-1].date()} 晚于测试截止 {as_of_ts.date()}，拒绝前视")

    mode = {"sign_equal": "sign", "ic": "ic", "custom": "custom"}.get(spec.get("weight_mode"), "sign")
    custom = None
    if mode == "custom":
        wmap = spec.get("weights") or {}
        custom = np.array([float(wmap.get(fid, 0.0)) for fid in ids], dtype=float)
        if not np.isfinite(custom).all():
            custom = np.where(np.isfinite(custom), custom, 0.0)

    daily, blocks, K = run(panel, xz, ids, top_frac=float(spec.get("top_frac") or 0.25),
                           mode=mode, step=int(spec.get("rebalance_days") or 20),
                           fee=float(spec.get("fee_oneway") or 0.001), custom=custom)
    if bench is None:
        bench = bench_daily(panel)
    m = metrics(daily)
    if not m:
        n = int(np.isfinite(daily).sum())
        nan = float("nan")
        m = {"days": n, "total": nan, "annual": nan, "vol": nan,
             "sharpe": nan, "maxdd": nan, "win": nan}

    valid = np.flatnonzero(np.isfinite(daily))
    if len(valid) > 60:
        cut = valid[int(len(valid) * 0.6)]
        m_is = metrics(daily[valid[0]:cut])
        m_oos = metrics(daily[cut:valid[-1] + 1])
        b_is = metrics(bench[valid[0]:cut])
        b_oos = metrics(bench[cut:valid[-1] + 1])
    else:
        m_is = m_oos = b_is = b_oos = {}

    yr = yearly(daily, dates)
    yb = yearly(bench, dates)
    active_blocks = [b for b in blocks if not b.get("pending")]
    turnover = float(np.mean([b.get("turnover", 0) for b in active_blocks])) if active_blocks else 0.0
    nblk = max(1, len(active_blocks))
    contrib, wsum = {}, {}
    for b in active_blocks:
        ret_i = float(b.get("ret") or 0.0)
        for fid, sh in (b.get("contrib") or {}).items():
            contrib[fid] = contrib.get(fid, 0.0) + float(sh) * ret_i
        for fid, wv in (b.get("weights") or {}).items():
            wsum[fid] = wsum.get(fid, 0.0) + float(wv)
    wavg = {k: v / nblk for k, v in wsum.items()}
    if m:
        m["calmar"] = float(m["annual"] / abs(m["maxdd"])) if m["maxdd"] else float("nan")
    return {"spec": spec, "ids": ids, "panel": panel, "daily": daily, "bench": bench,
            "blocks": blocks, "K": K, "dates": dates, "m": m, "mb": metrics(bench[valid]) if len(valid) else {},
            "is": m_is, "oos": m_oos, "b_is": b_is, "b_oos": b_oos,
            "yearly": yr, "yearly_bench": yb, "turnover": turnover,
            "contrib": contrib, "wavg": wavg, "window_end": window_end}


def _write_single(r: dict, out: Path, stamp: str) -> Path:
    spec, m, mb = r["spec"], r["m"], r["mb"]
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(r["blocks"]).to_csv(out / "blocks.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({"date": r["dates"], "port": r["daily"], "bench": r["bench"]}).to_csv(
        out / "daily.csv", index=False, encoding="utf-8-sig")
    valid = np.flatnonzero(np.isfinite(r["daily"]))
    eff_start = str(r["dates"][valid[0]].date()) if len(valid) else None
    eff_end = str(r["dates"][valid[-1]].date()) if len(valid) else None
    last = r["blocks"][-1] if r["blocks"] else {}
    progress = last_block_progress(
        r["dates"], last.get("start"), int(spec.get("rebalance_days") or 20), r.get("window_end")
    ) if last else {}
    r["progress"] = progress
    summary = {"id": spec["id"], "name": spec.get("name", spec["id"]), "combo": r["ids"],
               "weight_mode": spec.get("weight_mode"), "top_frac": spec.get("top_frac"),
               "step": spec.get("rebalance_days"), "fee_bp": float(spec.get("fee_oneway", 0.001)) * 1e4,
               "priority": spec.get("priority"), "universe": len(r["panel"]["symbols"]),
               "workbench": spec.get("_workbench") or workbench.DEFAULT_ID,
               "window_end": r.get("window_end"),
               "effective_start": eff_start, "effective_end": eff_end,
               "effective_days": int(len(valid)),
               "universe_symbols": list(r["panel"]["symbols"]),
               "top_k": r["K"], "full": m, "bench_full": mb,
               "in_sample": r["is"], "oos_tail40": r["oos"],
               "yearly_port": r["yearly"], "yearly_bench": r["yearly_bench"],
               "avg_turnover": r["turnover"], "contrib": r.get("contrib") or {},
               "wavg": r.get("wavg") or {}, "last_block": last,
               "last_progress": progress}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    L = [f"# {spec.get('name', spec['id'])} · 纯组合实测", "",
         f"因子（{len(r['ids'])}）：{', '.join(r['ids'])}",
         f"权重模式：{MODE_CN.get(spec.get('weight_mode'), spec.get('weight_mode'))}",
         f"持仓：前 {float(spec.get('top_frac', 0.25)):.0%}（{r['K']} 只）等权、每 {int(spec.get('rebalance_days', 20))} 日换仓、"
         f"单边 {float(spec.get('fee_oneway', 0.001))*1e4:.0f}bp、只做多",
         f"平均换手：{r['turnover']:.2f}（单边仓位比例，1.0 = 全换）",
         f"有效收益：{eff_start or '—'} ～ {eff_end or '—'}，有效 {m['days']} 日，{len(r['blocks'])} 个换仓区块",
         f"数据截止：{r.get('window_end') or '—'}；t 日收盘价就是本期换仓价（t 日为建仓日），收益从 t+1 起计；数据末日到期仓标待生效",
         "", "## 全区间", "",
         "| | 年化 | 波动 | 夏普 | 最大回撤 | 日胜率 |", "|---|---:|---:|---:|---:|---:|",
         f"| 组合 | {m['annual']:+.2%} | {m['vol']:.2%} | {m['sharpe']:.2f} | {m['maxdd']:.1%} | {m['win']:.1%} |",
         f"| 等权基准 | {mb.get('annual', float('nan')):+.2%} | {mb.get('vol', float('nan')):.2%} | "
         f"{mb.get('sharpe', float('nan')):.2f} | {mb.get('maxdd', float('nan')):.1%} | {mb.get('win', float('nan')):.1%} |",
         "", "## 分段（后 40% 权重只用前段数据重估）", "",
         "| 区间 | 组合年化 | 组合夏普 | 组合回撤 | 基准年化 |", "|---|---:|---:|---:|---:|"]
    if r["is"] and r["oos"]:
        L += [f"| 前 60% | {r['is']['annual']:+.2%} | {r['is']['sharpe']:.2f} | {r['is']['maxdd']:.1%} | {r['b_is']['annual']:+.2%} |",
              f"| 后 40% | {r['oos']['annual']:+.2%} | {r['oos']['sharpe']:.2f} | {r['oos']['maxdd']:.1%} | {r['b_oos']['annual']:+.2%} |"]
    L += ["", "## 逐年", "", "| 年份 | 组合 | 基准 |", "|---|---:|---:|"]
    for y in sorted(r["yearly"]):
        L.append(f"| {y} | {r['yearly'][y]['total']:+.2%} | {r['yearly_bench'].get(y, {}).get('total', float('nan')):+.2%} |")
    L += ["", "## 最新一期持仓", "",
          f"{last.get('start', '-')}：{', '.join(last.get('holdings', []))}",
          f"持有进度：{format_progress(progress)}", ""]
    if last.get("weights"):
        L += ["## 最新一期因子权重", "", "| 因子 | 权重 |", "|---|---:|"]
        L += [f"| {k} | {v:+.3f} |" for k, v in sorted(last["weights"].items())]
        L.append("")
    if r.get("contrib"):
        tot = sum(r["contrib"].values())
        L += ["## 因子贡献（按区块打分份额 × 区块收益，未扣成本的相对分解）", "",
              "| 因子 | 平均权重 | 累计贡献 | 占比 |", "|---|---:|---:|---:|"]
        for k, v in sorted(r["contrib"].items(), key=lambda kv: -kv[1]):
            pct = v / tot if abs(tot) > 1e-12 else float("nan")
            L.append(f"| {k} | {r['wavg'].get(k, 0):+.3f} | {v*100:+.2f}pp | {pct:+.0%} |")
        L.append("")
    L += [f"底线（回撤不差于 −25%）：{m['maxdd']:.1%} → {'通过' if m['maxdd'] > -0.25 else '不通过'}", ""]
    (out / "report.md").write_text("\n".join(L), encoding="utf-8")
    from .combo_report import render as render_visual
    return render_visual(out)


def _compare_html(rows: list[dict], out: Path) -> Path:
    """横向对比页：净值曲线 + 指标表（离线单文件）。"""
    import base64
    import io
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    for name in ("Microsoft YaHei", "SimHei"):
        try:
            plt.rcParams["font.family"] = name
            break
        except Exception:
            continue
    plt.rcParams["axes.unicode_minus"] = False
    shown = rows[:12]
    fig, ax = plt.subplots(figsize=(10.5, 5.0), dpi=180)
    for i, r in enumerate(shown, 1):
        daily = r["daily"]
        valid = np.isfinite(daily)
        if not valid.any():
            continue
        eq = np.cumprod(1 + daily[valid])
        ax.plot(r["dates"][valid], eq, lw=1.4, label=f"#{i} {r['spec']['id']}（{r['m']['sharpe']:.2f}）")
    ax.set_ylabel("净值（起点=1）")
    ax.margins(x=0)
    locator = mdates.YearLocator()
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    ax.legend(fontsize=6.8, frameon=False, ncol=1, loc="center left", bbox_to_anchor=(1.01, 0.5))
    ax.grid(axis="y", color="#e2e5e9", lw=0.7)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.subplots_adjust(right=0.70)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    img = base64.b64encode(buf.getvalue()).decode()

    head = ["#", "组合", "优先级", "因子数", "权重", "年化", "夏普", "回撤", "后40%年化", "后40%夏普", "换手", "持有进度"]
    trs = []
    for i, r in enumerate(rows, 1):
        sp = r["spec"]
        name_cell = (f"{html.escape(str(sp.get('name', sp['id'])))}"
                     f"<br><span class='id'>{html.escape(str(sp['id']))}</span>")
        prog = r.get("progress") or {}
        cells = [str(i), name_cell, str(sp.get("priority")), str(len(r["ids"])),
                 html.escape(str(MODE_CN.get(sp.get("weight_mode"), sp.get("weight_mode")))),
                 f"{r['m']['annual']:+.2%}", f"{r['m']['sharpe']:.2f}", f"{r['m']['maxdd']:.1%}",
                 f"{r['oos'].get('annual', float('nan')):+.2%}",
                 f"{r['oos'].get('sharpe', float('nan')):.2f}", f"{r['turnover']:.2f}",
                 html.escape(format_progress(prog, short=True))]
        tds = "".join(f"<td>{c}</td>" for c in cells)
        trs.append(f"<tr>{tds}</tr>")
    # 组合间相关性：同一天收益的皮尔逊相关；用来判断多组合是不是真分散
    corr_block = ""
    try:
        import pandas as pd
        idx = pd.DatetimeIndex(rows[0]["dates"])
        frame = {}
        for r in rows:
            d = np.asarray(r["daily"], dtype=float)
            frame[r["spec"]["id"]] = pd.Series(d[:len(idx)], index=idx)
        cm = pd.DataFrame(frame).corr(min_periods=60)
        cm.to_csv(out / "compare_corr.csv", encoding="utf-8-sig")
        ids = list(cm.columns)
        head_c = "".join(f"<th>{html.escape(str(i))}</th>" for i in ids)
        body_c = []
        for i in ids:
            cells = []
            for j in ids:
                v = cm.loc[i, j]
                if i == j:
                    cells.append("<td class='diag'>1.00</td>")
                elif not np.isfinite(v):
                    cells.append("<td>—</td>")
                else:
                    alpha = min(0.55, abs(float(v)) * 0.75)
                    color = f"rgba(192,86,58,{alpha:.2f})" if v > 0 else f"rgba(47,111,147,{alpha:.2f})"
                    cells.append(f"<td style='background:{color}'>{v:.2f}</td>")
            body_c.append(f"<tr><td class='lbl'>{html.escape(str(i))}</td>{''.join(cells)}</tr>")
        corr_block = (f"<h2>组合间日收益相关性</h2>"
                      f"<div class='hint'>同一天收益的皮尔逊相关，样本不足 60 天记 —。红色越深越同涨同跌，"
                      f"蓝色越深越互补；两个组合都是 1.00 说明它们其实是同一批股票。</div>"
                      f"<div class='tw'><table class='corr'><thead><tr><th class='lbl'>组合</th>{head_c}</tr></thead>"
                      f"<tbody>{''.join(body_c)}</tbody></table></div>")
    except Exception as exc:
        corr_block = f"<div class='hint'>相关性矩阵计算失败：{html.escape(str(exc))}</div>"

    page = f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover"><link rel="icon" type="image/svg+xml" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'%3E%3Crect width='64' height='64' rx='14' fill='%231f4e79'/%3E%3Ctext x='32' y='44' font-size='34' text-anchor='middle' fill='white'%3EC%3C/text%3E%3C/svg%3E"><title>多组合对比</title>
<style>body{{margin:0;background:#f6f5f1;font-family:"Microsoft YaHei",system-ui;color:#1d2126}}
.wrap{{max-width:1160px;margin:0 auto;padding:24px 18px 50px}}
h1{{font-size:20px;margin:0 0 4px}} .lead{{color:#6f747b;font-size:12.5px;margin-bottom:14px}}
table{{width:100%;border-collapse:collapse;background:#fff;font-size:12.5px}}
.tw{{overflow-x:auto}}
table.main{{min-width:1080px}}
th,td{{padding:8px 10px;border-bottom:1px solid #ecebe6;text-align:right}}
th:first-child,td:first-child,th:nth-child(2),td:nth-child(2),th:nth-child(3),td:nth-child(3){{text-align:left}}
th{{background:#fbfaf7;color:#6f747b;font-weight:500}}
.id{{color:#8b9097;font-size:11px;font-family:Consolas,monospace}}
img{{width:100%;background:#fff;border:1px solid #e4e1d9;margin:10px 0 16px}}
h2{{font-size:15px;margin:26px 0 3px}} .hint{{color:#6f747b;font-size:12px;margin-bottom:8px}}
table.corr{{width:max-content;min-width:100%;font-size:12px}} table.corr th,table.corr td{{text-align:center;padding:7px 6px}}
table.corr .lbl{{text-align:left;font-family:Consolas,monospace;font-size:11.5px;background:#fff}}
table.corr .diag{{background:#f1efe8;color:#8b9097}}
</style></head><body><div class="wrap">
<h1>多组合实测对比</h1>
<div class="lead">净值曲线只画排序前 12 个组合，避免 52 条线堆叠；完整明细见下表。按优先级排序；年化与回撤为全区间，后 40% 为分段准样本外。各组合的逐年、分段与持仓见各自子报告。</div>
<img src="data:image/png;base64,{img}">
<div class='tw'><table class='main'><thead><tr>{''.join(f'<th>{h}</th>' for h in head)}</tr></thead><tbody>{''.join(trs)}</tbody></table></div>
{corr_block}
</div></body></html>"""
    path = out / "compare_visual.html"
    path.write_text(page, encoding="utf-8")
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(prog="combo", description="组合实测（单/多组合）")
    ap.add_argument("--packs", default="cs_sign10", help="组合 ID，逗号分隔；all = 全部可执行规格")
    ap.add_argument("--rank-by", default="priority",
                    choices=["priority", "sharpe", "annual", "maxdd", "calmar",
                             "oos_annual", "oos_sharpe", "oos_maxdd"],
                    help="priority=按优先级；oos_=后40%%分段指标")
    ap.add_argument("--top-frac", type=float, default=None)
    ap.add_argument("--step", type=int, default=None)
    ap.add_argument("--fee-bp", type=float, default=None)
    ap.add_argument("--as-of", default=None, help="测试截止日 YYYY-MM-DD（会取不晚于该日的最后交易日）")
    ap.add_argument("--workbench", default=workbench.DEFAULT_ID, help="工作台 ID（wb1 为原工作台）")
    args, _unknown = ap.parse_known_args(sys.argv[1:] if argv is None else argv)

    cfg = workbench.cfg_for(args.workbench, cfgmod.load_config())
    syms = _universe(cfg)
    if len(syms) < MIN_XS:
        print(f"工作台 {args.workbench} 只有 {len(syms)} 只标的；横截面因子至少需要 {MIN_XS} 只，"
              f"请先在「标的池」补到 {MIN_XS} 只以上。")
        return 2
    try:
        as_of = normalize_as_of(cfg, args.as_of)
    except ValueError as exc:
        print(str(exc))
        return 2
    if args.as_of and as_of:
        print(f"测试截止：请求 {args.as_of} → 对齐交易日 {as_of}")
    specs = load_specs(cfg)
    want = [x.strip() for x in str(args.packs).split(",") if x.strip()]
    if want == ["all"]:
        # 组合按工作台隔离：all 只跑本工作台的组合；指定 id 仍按原语义执行
        chosen = [s for s in specs.values()
                  if s["factors"] and (s.get("workbench") or "wb1") == args.workbench]
    else:
        chosen = [specs[i] for i in want if i in specs]
    missing = [i for i in want if i not in specs]
    if missing:
        print("未找到组合：", ", ".join(missing))
    if not chosen:
        print("没有可跑的组合规格")
        return 2

    for spec in chosen:
        spec["_workbench"] = args.workbench
        spec["_as_of"] = as_of
        if args.top_frac is not None:
            spec["top_frac"] = args.top_frac
        if args.step is not None:
            spec["rebalance_days"] = args.step
        if args.fee_bp is not None:
            spec["fee_oneway"] = args.fee_bp / 1e4

    paused = factor_silence.paused_ids(args.workbench)
    screened, blocked_specs = [], []
    for spec in chosen:
        hit = factor_silence.blocked(args.workbench, spec.get("factors", []))
        if hit:
            blocked_specs.append((spec["id"], hit))
        else:
            screened.append(spec)
    if blocked_specs:
        for sid, hit in blocked_specs:
            print(f"[{sid}] 已拒绝实测：组合含静默因子 {', '.join(hit)}；先恢复或移除。")
    chosen = screened
    if not chosen:
        print(f"没有可跑的组合：选中的组合都含静默因子（本工作台静默 {len(paused)} 项）")
        return 2

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = workbench.reports_root(args.workbench)
    results = []
    for spec in chosen:
        try:
            r = evaluate(spec, cfg, as_of=as_of)
        except Exception as exc:
            print(f"[{spec['id']}] 失败：{exc}")
            continue
        days = int((r.get("m") or {}).get("days") or 0)
        if days < 30:
            _d = r.get("dates")
            dates = [x.strftime("%Y-%m-%d") if hasattr(x, "strftime") else str(x)[:10] for x in _d] if _d is not None and len(_d) else []
            span = f"{dates[0]} ～ {dates[-1]}" if len(dates) >= 2 else "—"
            syms = len(r.get("panel", {}).get("symbols") or [])
            print(f"[{spec['id']}] 数据不足，未生成报告。")
            print(f"    当前可用标的 {syms} 只，数据区间 {span}，有效收益 {days} 天。")
            print(f"    本组合含 250 日回看类因子，至少要 250 个交易日才能真正算出信号，"
                  f"加换仓周期后建议 750 行以上。")
            print(f"    建议：每只标的导入 3 年以上日线，且尽量覆盖同一时间区间。")
            continue
        out = base / (f"combo_perf_{stamp}" if len(chosen) == 1 else f"combo_perf_{stamp}_{spec['id']}")
        try:
            visual = _write_single(r, out, stamp)
        except Exception as exc:
            print(f"[{spec['id']}] 报告生成失败：{exc}（数据可能有异常值或列缺失）")
            continue
        r["visual"], r["dir"] = visual, out
        results.append(r)
        print(f"[{spec['id']}] 年化 {r['m']['annual']:+.2%} 夏普 {r['m']['sharpe']:.2f} "
              f"回撤 {r['m']['maxdd']:.1%} 后40% {r['oos'].get('annual', float('nan')):+.2%} → {out}")

    if not results:
        return 1

    if args.rank_by != "priority":
        key = args.rank_by

        def _rk(r):
            src = r.get("oos") or {} if key.startswith("oos_") else r["m"]
            k2 = key[4:] if key.startswith("oos_") else key
            v = src.get(k2)
            if v is None:
                return -9e9
            return -abs(v) if k2 == "maxdd" else v

        results.sort(key=_rk, reverse=True)
    else:
        results.sort(key=lambda r: (int(r["spec"].get("priority") or 50), -r["m"]["sharpe"]))

    if len(results) == 1:
        r = results[0]
        print("REPORT_PATH=" + str(r["visual"]))
        return 0

    batch = base / f"combo_batch_{stamp}"
    batch.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, r in enumerate(results, 1):
        s = r["spec"]
        rows.append({"rank": i, "id": s["id"], "name": s.get("name"), "priority": s.get("priority"),
                     "weight_mode": s.get("weight_mode"), "n_factors": len(r["ids"]),
                     "annual": r["m"]["annual"], "sharpe": r["m"]["sharpe"], "maxdd": r["m"]["maxdd"],
                     "oos_annual": r["oos"].get("annual"), "oos_sharpe": r["oos"].get("sharpe"),
                     "turnover": r["turnover"],
                     "held_days": (r.get("progress") or {}).get("held_days"),
                     "planned_days": (r.get("progress") or {}).get("planned_days"),
                     "next_signal_date": (r.get("progress") or {}).get("next_signal_date"),
                     "next_signal_estimated": (r.get("progress") or {}).get("next_signal_estimated"),
                     "report": str(r["dir"].relative_to(batch)) if str(r["dir"]).startswith(str(batch)) else str(r["dir"])})
    pd.DataFrame(rows).to_csv(batch / "compare.csv", index=False, encoding="utf-8-sig")
    L = [f"# 多组合实测对比（{stamp}）", "",
         f"工作台：{args.workbench} · 股票池：{len(_universe(cfg))} 只；测试截止：{as_of or '全部历史'}；排序："
         f"{ {'priority': '优先级', 'sharpe': '夏普', 'annual': '年化', 'maxdd': '最大回撤', 'calmar': '卡玛', 'oos_annual': '后40%年化', 'oos_sharpe': '后40%夏普', 'oos_maxdd': '后40%回撤'}.get(args.rank_by, args.rank_by) }", "",
         "| # | 组合 | 优先级 | 因子数 | 权重 | 年化 | 夏普 | 回撤 | 后40%年化 | 后40%夏普 | 换手 | 持有进度 |",
         "|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|"]
    for i, r in enumerate(results, 1):
        s = r["spec"]
        L.append(f"| {i} | {s['id']} | {s.get('priority')} | {len(r['ids'])} | "
                 f"{MODE_CN.get(s.get('weight_mode'), s.get('weight_mode'))} | {r['m']['annual']:+.2%} | "
                 f"{r['m']['sharpe']:.2f} | {r['m']['maxdd']:.1%} | "
                 f"{r['oos'].get('annual', float('nan')):+.2%} | "
                 f"{r['oos'].get('sharpe', float('nan')):.2f} | {r['turnover']:.2f} | "
                 f"{format_progress(r.get('progress'), short=True)} |")
    L += ["", "各组合的逐年、分段、持仓与权重见子目录 report.md / report_visual.html。"]
    (batch / "compare.md").write_text("\n".join(L), encoding="utf-8")
    visual = _compare_html(results, batch)
    print("对比报告：", batch / "compare.md")
    print(f"HTML 对比：{visual}")
    print("REPORT_PATH=" + str(visual))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


