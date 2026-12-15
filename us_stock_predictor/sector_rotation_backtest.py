"""B34 independent monthly sector rotation replay. Reads local inputs only."""
from __future__ import annotations

import io
import json

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd

from . import sizing_ledger
from .config import RAW_DIR, REPORTS_DIR
from .safeio import atomic_write_csv, atomic_write_text
from .sector_rotation import _split_adjusted

DATA = RAW_DIR / "sector_etf"
REPORT = REPORTS_DIR / "sector_rotation" / "backtest" / "sector_rotation_backtest.html"
ARCHIVE = RAW_DIR.parents[1] / "research" / "benchmark_data"
CORE = ("XLK", "XLY", "XLP", "XLE", "XLF", "XLV", "XLI", "XLB", "XLU")
SECTORS = (*CORE, "XLRE", "XLC")
NAMES = {"A": "满仓 SPY", "B": "当时板块等权", "C": "12 月动量前 3",
         "D": "6 月动量前 3", "E": "6 月动量＋SPY 趋势"}
FEE = .002
WARMUP = 250
XLF_EVENT = pd.Timestamp("2016-09-19")
XLF_SHARES = .139146
XLRE_GAPS = pd.DatetimeIndex(["2015-10-14", "2015-11-02", "2015-11-25", "2015-11-27",
                              "2015-12-07", "2016-01-25", "2016-02-16"])


def prices():
    series = {}
    for symbol in ("SPY", *SECTORS):
        file = DATA / "backtest_history" / f"{symbol}_sina.csv"
        close = pd.read_csv(file, parse_dates=["date"]).set_index("date")["close"]
        if not close.index.is_unique or not close.index.is_monotonic_increasing:
            raise ValueError(f"{symbol} 历史日期重复或乱序")
        if not np.isfinite(close).all() or (close <= 0).any():
            raise ValueError(f"{symbol} 收盘价无效")
        series[symbol] = _split_adjusted(close, symbol)
    grid = series["SPY"].index
    if grid[0] != pd.Timestamp("2010-01-04") or grid[-1] < pd.Timestamp("2026-11-06"):
        raise ValueError("SPY 历史未覆盖 2010-01-04 至 2026-11-06")
    for symbol in SECTORS:
        observed = series[symbol].index
        required = grid if symbol in CORE else grid[grid >= observed[0]]
        missing = required.difference(observed)
        if len(observed.difference(required)) or len(missing.difference(XLRE_GAPS if symbol == "XLRE" else [])):
            raise ValueError(f"{symbol} 与 SPY 实际交易日不一致")
    frame = pd.DataFrame(series, index=grid)
    # Adjust one verified in-kind distribution. Ordinary cash dividends are excluded.
    xlf, xlre = frame.loc[XLF_EVENT, ["XLF", "XLRE"]]
    frame.loc[frame.index < XLF_EVENT, "XLF"] *= xlf / (xlf + XLF_SHARES * xlre)
    if frame.pct_change(fill_method=None).abs().max().max() > .30:
        raise ValueError("存在未解释的单日价格跳变")
    return frame


def total_return_archive():
    series = {}
    for symbol in ("SPY", *CORE):
        file = ARCHIVE / f"{symbol.lower()}_2018_2022_yahoo.json"
        data = json.loads(file.read_bytes())["chart"]["result"][0]
        days = pd.to_datetime(data["timestamp"], unit="s", utc=True).tz_convert("America/New_York")
        close = data["indicators"]["adjclose"][0]["adjclose"]
        series[symbol] = pd.Series(close, index=days.tz_localize(None).normalize())
    frame = pd.DataFrame(series).loc["2018":"2022"]
    if not frame.index.is_unique or not frame.index.is_monotonic_increasing or not np.isfinite(frame).all().all():
        raise ValueError("本地总回报档案存在缺日、重复或无效值")
    return frame


def month_end_signals(close):
    dates, columns = close.index, list(close.columns)
    sectors = columns[1:]
    plans = {key: np.full(close.shape, np.nan) for key in NAMES}
    monthly = close.groupby(dates.to_period("M"), sort=False).tail(1).index
    # A month still in progress has no signal. The final date has no next execution day.
    monthly = monthly[monthly < dates[-1]]
    ma = close.SPY.rolling(200).mean()
    momentum = {n: close[sectors].shift(21) / close[sectors].shift(n) - 1 for n in (250, 126)}
    records, exits = [], []
    previous = {key: {} for key in NAMES}
    for day in monthly:
        i = dates.get_loc(day)
        targets = {key: {} for key in NAMES}
        if i >= WARMUP:
            available = close.loc[day, sectors].dropna().index
            targets["A"] = {"SPY": 1.}
            targets["B"] = dict.fromkeys(available, 1. / len(available))
            for key, lag in (("C", 250), ("D", 126)):
                ranking = momentum[lag].loc[day].dropna().sort_values(ascending=False, kind="stable")
                if len(ranking) >= 3:
                    targets[key] = dict.fromkeys(ranking.index[:3], 1. / 3)
            if pd.notna(ma.loc[day]) and close.SPY.loc[day] >= ma.loc[day]:
                targets["E"] = targets["D"]
            if previous["E"] and not targets["E"]:
                exits.append(day)
        for key, weights in targets.items():
            execution = i + 1
            if key != "A" or (weights and not previous[key]):
                assets = list(previous[key].keys() | weights.keys())
                while close.iloc[execution][assets].isna().any():
                    execution += 1
                plans[key][execution - 1] = [weights.get(symbol, 0.) for symbol in columns]
            previous[key] = weights
            records.extend({"signal_date": day.date(), "execution_date": dates[execution].date(), "strategy": key,
                            "symbol": symbol, "target_weight": weight}
                           for symbol, weight in (weights or {"CASH": 1.}).items())
    return plans, pd.DataFrame(records), exits, ma


def replay(close):
    plans, positions, exits, ma = month_end_signals(close)
    grid = close.index
    valued = close.ffill()  # Only for marking held positions during observed gaps, never for signals or execution.
    ret = valued.pct_change(fill_method=None).iloc[1:].fillna(0.).to_numpy()
    rows = np.where(valued.notna(), np.arange(len(grid))[:, None], -1)
    nav = {}
    for key, plan in plans.items():
        curve, _, held, _ = sizing_ledger.settle(grid, rows, ret, plan, np.full(len(close.columns), FEE),
                                                 delay=1, hold_missing=True)
        assert (held >= 0).all() and (held.sum(axis=1) <= 1 + 1e-10).all()
        assert np.all(held[rows[:-1] < 0] == 0)
        nav[key] = curve
    return pd.DataFrame(nav, index=grid), positions, exits, ma


def annual_returns(nav):
    end = nav.groupby(nav.index.year).last()
    prior = end.shift().fillna(nav.iloc[0])
    return end / prior - 1


def metrics(nav, spy, start=None, end=None):
    # The prior close anchors split periods so the first session's return is included.
    stop = len(nav) if end is None else nav.index.searchsorted(end, side="right")
    begin = 0 if start is None else max(0, nav.index.searchsorted(start) - 1)
    curve = nav.iloc[begin:stop]
    daily = curve.pct_change().iloc[1:]
    annual = annual_returns(curve).loc[lambda d: d.index >= (start.year if start else curve.index[0].year)]
    stats = {}
    for key in NAMES:
        book = pd.DataFrame({"net_return": daily[key], "turnover": 0.})
        stats[key] = {**sizing_ledger.metrics(curve.index, curve[key].to_numpy(), book, 0.),
                      "correlation": daily[key].corr(spy.reindex(curve.index).pct_change()) if daily[key].std() else np.nan,
                      "positive_years": float((annual[key] > 0).mean())}
    return stats


def false_exits(spy, exits, ma):
    results = []
    for day in exits:
        limit = day + pd.Timedelta(days=30)
        window = spy.loc[day:limit]
        recovered = window.iloc[1:].loc[lambda p: p >= ma.reindex(p.index)].index
        recovery = recovered[0] if len(recovered) else None
        trough = window if recovery is None else window.loc[:recovery]
        drawdown = (trough / trough.cummax() - 1).min()
        state = ("假信号" if recovery is not None and drawdown >= -.10 else
                 "待满 30 天" if limit > spy.index[-1] and recovery is None else "其余")
        results.append((day.date(), recovery.date() if recovery is not None else "—", pct(drawdown), state))
    return results


def pct(n):
    return f"{n:.2%}" if np.isfinite(n) else "—"


def num(n):
    return f"{n:.3f}" if np.isfinite(n) else "—"


def html_table(headers, rows, explanation):
    head = "".join(f"<th>{h}</th>" for h in headers)
    body = "".join(f"<tr{' class=stress' if row[0] in (2020, 2022) else ''}>"
                   + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows)
    return f"<div class=scroll><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div><p class=note>{explanation}</p>"


def chart(nav):
    fig, ax = plt.subplots(figsize=(11, 4.8), layout="constrained")
    for key, label in zip(NAMES, ("SPY", "Equal weight", "12-month", "6-month", "6-month + filter")):
        ax.plot(nav.index, nav[key], label=f"{key} {label}", linewidth=1.5)
    ax.set(yscale="log", ylabel="NAV (log scale)", xlabel="US trading date")
    ax.grid(alpha=.25, which="both")
    ax.legend(loc="upper left")
    image = io.StringIO()
    fig.savefig(image, format="svg")
    plt.close(fig)
    svg = image.getvalue()
    return svg[svg.index("<svg"):]


def write_report(close, nav, exits, ma):
    split = pd.Timestamp("2019-01-01")
    windows = {"全样本": metrics(nav, close.SPY),
               "训练段 2010–2018": metrics(nav, close.SPY, end=split - pd.Timedelta(days=1)),
               "验证段 2019–至今": metrics(nav, close.SPY, start=split)}
    comparison = html_table(("区间", "策略", "净年化", "夏普", "最大回撤", "卡玛", "与 SPY 日收益相关", "正收益年度占比"),
                            [(window, f"{key} {NAMES[key]}", pct(m["ann"]), num(m["sharpe"]), pct(m["dd"]),
                              num(m["calmar"]), num(m["correlation"]), pct(m["positive_years"]))
                             for window, stats in windows.items() for key, m in stats.items()],
                            "净年化按自然日折算。夏普采用日收益、252 日年化和 0% 无风险利率。卡玛为年化除以最大回撤绝对值。正收益年度占比纳入本年截至数据末日。")
    annual = annual_returns(nav)
    year_table = html_table(("年份", *NAMES), [(year, *(pct(r[key]) for key in NAMES)) for year, r in annual.iterrows()],
                            "2020、2022 年加粗。2026 为截至数据末日的部分年度。每年从上年末净值起算。")
    ex = false_exits(close.SPY, exits, ma)
    exit_table = html_table(("触发日", "30 日内站回均线", "期间最大回撤", "结果"), ex,
                            "只数月末由持仓切为空仓。30 天按自然日，站回观察到首次收盘重新达到 200 日均线。期间峰谷回撤不超过 10% 归为假信号。")
    archive = total_return_archive()
    same_price = close.loc[archive.index, archive.columns]
    sensitivity = {}
    for label, frame in (("同窗价格收益", same_price), ("同窗分红再投资", archive)):
        curve, _, _, _ = replay(frame)
        sensitivity[label] = metrics(curve, frame.SPY, start=split)
    sensitivity_table = html_table(("2019–2022 九板块同窗", "A 夏普", "B 夏普", "C 夏普", "D 夏普", "E 夏普"),
                                   [(name, *(num(values[key]["sharpe"]) for key in NAMES))
                                    for name, values in sensitivity.items()],
                                   "两行使用相同交易日、九只 ETF 和相同规则。分红再投资只覆盖这个子窗口，用来检查数据口径对相对排名的影响。")
    train, test = list(windows.values())[1:]
    winner = max(NAMES, key=lambda key: test[key]["sharpe"])
    active = max("CDE", key=lambda key: test[key]["sharpe"])
    chosen = max("CD", key=lambda key: train[key]["sharpe"])
    beats = "、".join(key for key in "CDE" if test[key]["sharpe"] > test["B"]["sharpe"]) or "无"
    beats_return = "、".join(key for key in "CDE" if test[key]["ann"] > test["B"]["ann"]) or "无"
    delta = test["E"]["dd"] - test["D"]["dd"]
    advantages = annual.loc[2019:, active] - annual.loc[2019:, "A"]
    e_advantage = annual.loc[2019:, "E"] - annual.loc[2019:, "D"]
    positives = "、".join(map(str, advantages[advantages > 0].index)) or "无"
    best_year, worst_year = advantages.idxmax(), advantages.idxmin()
    active_delta = test[active]["sharpe"] - test["A"]["sharpe"]
    page = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>B34 板块轮动策略历史回测</title><style>
body{{font:16px/1.55 system-ui,sans-serif;color:#162235;background:#f1f5f9;margin:0}}main{{max-width:1120px;margin:auto;padding:24px}}
section{{background:white;padding:20px;margin:18px 0;border-radius:12px}}h1,h2{{line-height:1.2}}.scroll{{overflow:auto}}
table{{border-collapse:collapse;width:100%}}th,td{{padding:8px;border-bottom:1px solid #e3e9f0;text-align:right;white-space:nowrap}}th:first-child,td:first-child{{text-align:left}}th,.stress{{background:#e8f0fa}}.stress{{font-weight:bold}}
.note{{color:#46566a;font-size:.94rem}}svg{{max-width:100%;height:auto}}figure{{margin:0}}</style></head><body><main>
<h1>B34 板块轮动策略历史回测</h1><p>{close.index[0].date()} 至 {close.index[-1].date()} · {len(close)} 个交易日 · 五条固定规则</p>
<section><h2>数据与成交口径</h2><p>行情由既有新浪接口取得，XLRE、XLC 分别从 {close.XLRE.first_valid_index().date()}、{close.XLC.first_valid_index().date()} 纳入。B 在每次再平衡时等权持有已上市的板块。C、D、E 只排名达到各自历史长度的板块。使用真实历史 ETF 价格，板块成分变化包含在 ETF 行情中；板块集合仍按今天选定的 11 只，存在事后选池偏差。</p>
<p><strong>全段为价格收益近似。</strong>调整已知拆股及 2016 年 XLF 特殊实物分派，普通现金分红缺失。分红高低会影响绝对收益，也可能改变排名，完整总回报需要额外数据。<a href="https://www.sec.gov/Archives/edgar/data/1419828/000110465916148813/a16-17821_38424b3.htm">XLF 分派公告资料</a></p>
<p>五组统一预热 250 个交易日并持现金，之后每月最后一个已完成交易日出信号，下一交易日收盘近似开盘成交。每买入或卖出 1 元按 0.2% 扣费，现金收益 0%，A 建仓一次后持有。E 的趋势开关在月末判断。XLRE 早期缺 7 根日线，持仓估值沿用上一有效价。涉及缺报价的成交顺延到所需报价齐全的交易日。</p></section>
<section><h2>三段总表</h2>{comparison}</section>
<section><h2>五条净值曲线</h2><figure>{chart(nav)}<figcaption class=note>横轴为交易日期，纵轴为初始 1.0 的扣费净值，使用对数坐标。相同竖直距离代表相同的比例变化。</figcaption></figure></section>
<section><h2>分年度净收益</h2>{year_table}</section>
<section><h2>E 的趋势退出与假信号</h2><p>共触发 {len(ex)} 次退出，假信号 {sum(r[-1] == '假信号' for r in ex)} 次，待满 30 天 {sum(r[-1] == '待满 30 天' for r in ex)} 次。</p>{exit_table}</section>
<section><h2>分红口径交叉核对</h2>{sensitivity_table}</section>
<section><h2>结论与适用范围</h2>
<ul><li>训练段仅在 C、D 之间按夏普选出 {chosen}（C {num(train['C']['sharpe'])}，D {num(train['D']['sharpe'])}），验证段仍完整报告五条预设规则。</li>
<li>验证段夏普最高为 {winner}（{num(test[winner]['sharpe'])}），比 SPY 高 {num(test[winner]['sharpe'] - test['A']['sharpe'])}。主动策略中 {active} 最高（{num(test[active]['sharpe'])}），与 SPY 差 {active_delta:+.3f}。主动策略高于等权 B 的净年化为 {beats_return}，夏普为 {beats}。</li>
<li>E 相对 D 的最大回撤改善 {delta * 100:+.2f} 个百分点。E 对 D 的年度净收益差在 2020 年为 {e_advantage.loc[2020] * 100:+.2f} 个百分点，2022 年为 {e_advantage.loc[2022] * 100:+.2f} 个百分点。</li>
<li>{active} 在验证段领先 SPY 的年份为 {positives}。领先最多的是 {best_year}（{advantages.loc[best_year] * 100:+.2f} 个百分点），差距最不利的是 {worst_year}（{advantages.loc[worst_year] * 100:+.2f} 个百分点）。</li>
<li>2019–2022 九板块同窗纳入分红后，C 的夏普由 {num(sensitivity['同窗价格收益']['C']['sharpe'])} 变为 {num(sensitivity['同窗分红再投资']['C']['sharpe'])}，SPY 由 {num(sensitivity['同窗价格收益']['A']['sharpe'])} 变为 {num(sensitivity['同窗分红再投资']['A']['sharpe'])}。该子窗口的日期与板块覆盖范围均比全段窄。</li></ul>
<p>本报告保留五条 ETF 策略的历史对照。板块轮动仪表盘仅展示历史相对强弱和仓位快照，模型 5 继续按既有冻结参数独立积累影子记录。</p></section></main></body></html>"""
    atomic_write_text(REPORT, page)


def main():
    close = prices()
    nav, positions, exits, ma = replay(close)
    write_report(close, nav, exits, ma)
    atomic_write_csv(DATA / "backtest_monthly_positions.csv", positions)
    atomic_write_csv(DATA / "backtest_daily_nav.csv", nav.rename_axis("date").reset_index())
    print(REPORT)


if __name__ == "__main__":
    main()
