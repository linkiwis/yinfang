"""matplotlib 出图：价格均线 + 成交量 + 回撤三联图（无中文环境自动回退英文）。"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import pickle
import shutil
from tempfile import NamedTemporaryFile
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np
import pandas as pd

_FONT_OK = False
for cand in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf",
             "/System/Library/Fonts/PingFang.ttc"):
    if Path(cand).exists():
        fm.fontManager.addfont(cand)
        plt.rcParams["font.sans-serif"] = [fm.FontProperties(fname=cand).get_name()]
        plt.rcParams["axes.unicode_minus"] = False
        _FONT_OK = True
        break

L = {} if _FONT_OK else {
    "title": "{name} ({sym}) — Price / MA / Volume / Drawdown",
    "price": "Price & MA", "vol": "Volume", "dd": "Drawdown",
    "target": "Target", "stop": "Stop", "ma20": "MA20", "ma60": "MA60"}
if _FONT_OK:
    L = {"title": "{name}（{sym}）价格均线 / 成交量 / 回撤",
         "price": "价格与均线", "vol": "成交量", "dd": "回撤",
         "target": "目标价", "stop": "止损价", "ma20": "MA20", "ma60": "MA60"}


def plot_stock_panel(df: pd.DataFrame, pred: dict, out_path: Path) -> Path:
    d = df.tail(130).copy()
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1, 1.2]})
    x = range(len(d))
    axes[0].plot(x, d["close"], color="#222", lw=1.4, label="Close")
    if "ma20" in d:
        axes[0].plot(x, d["ma20"], color="#1f77b4", lw=1, label=L["ma20"])
    if "ma60" in d:
        axes[0].plot(x, d["ma60"], color="#ff7f0e", lw=1, label=L["ma60"])
    if pred.get("target_price") is not None:
        axes[0].axhline(pred["target_price"], color="#d62728", ls="--", lw=1, label=L["target"])
    if pred.get("stop_price") is not None:
        axes[0].axhline(pred["stop_price"], color="#2ca02c", ls="--", lw=1, label=L["stop"])
    axes[0].set_title(L["title"].format(name=pred["name"], sym=pred["symbol"]))
    axes[0].set_ylabel(L["price"])
    axes[0].legend(loc="upper left", ncol=5, fontsize=8)
    axes[0].grid(alpha=0.25)

    colors = ["#d62728" if c >= o else "#2ca02c"
              for c, o in zip(d["close"], d["open"])]
    axes[1].bar(x, d["volume"], color=colors, width=0.8)
    axes[1].set_ylabel(L["vol"])
    axes[1].grid(alpha=0.25)

    cum_max = d["close"].cummax()
    dd = d["close"] / cum_max - 1
    axes[2].fill_between(x, dd * 100, 0, color="#8c564b", alpha=0.5)
    axes[2].set_ylabel(L["dd"] + ("(%)" if not _FONT_OK else "(%)"))
    axes[2].grid(alpha=0.25)

    ticks = np.linspace(0, len(d) - 1, 8, dtype=int)
    axes[2].set_xticks(ticks)
    axes[2].set_xticklabels([d["date"].iloc[i].strftime("%m-%d") for i in ticks], rotation=0)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return out_path


def _date_ticks(n: int, dates: list, k: int = 8):
    idx = np.linspace(0, n - 1, k, dtype=int)
    return idx, [str(dates[i])[2:] for i in idx]


def plot_backtest_panel(bt: dict, out_path: Path) -> Path:
    """个股回测三联图：滚动成功率日期曲线 / 累计收益对比 / 五档评级平均收益。"""
    roll = bt.get("rolling", [])
    eq = bt.get("equity", [])
    fig, axes = plt.subplots(3, 1, figsize=(11, 9.5),
                             gridspec_kw={"height_ratios": [1.3, 1.1, 0.9]})

    # 1) 预测成功率日期曲线
    ax = axes[0]
    if roll:
        dates = [r["date"] for r in roll]
        xr = range(len(roll))
        rv = [r["rule"] if r["rule"] is not None else np.nan for r in roll]
        mv = [r["ml"] if r["ml"] is not None else np.nan for r in roll]
        ax.plot(xr, [v * 100 if v == v else np.nan for v in rv],
                color="#1f4e9c", lw=1.6, label="规则模型滚动成功率")
        ax.plot(xr, [v * 100 if v == v else np.nan for v in mv],
                color="#e67e22", lw=1.6, label="机器学习滚动成功率")
        ax.axhline(50, color="#999", ls="--", lw=1, label="50% 随机线")
        base = bt.get("base_up_rate")
        if base:
            ax.axhline(base * 100, color="#c0392b", ls=":", lw=1.2,
                       label=f"同期无脑做多胜率 {base*100:.0f}%")
        ti, tl = _date_ticks(len(roll), dates)
        ax.set_xticks(ti); ax.set_xticklabels(tl)
        ax.set_ylim(20, 90)
    ax.set_ylabel("成功率(%)")
    ax.set_title(f"{bt.get('name','')}（{bt.get('symbol','')}）样本外预测成功率随日期变化"
                 f"（{bt.get('span',['',''])[0]} ~ {bt.get('span',['',''])[1]}，"
                 f"滚动窗口40个检验点）", fontsize=12)
    ax.legend(loc="lower left", ncol=4, fontsize=8)
    ax.grid(alpha=0.25)

    # 2) 累计收益对比（每 step 日调仓，非重叠拼接，与买入持有可比）
    ax = axes[1]
    if eq:
        dates = [e["date"] for e in eq]
        ax.plot(range(len(eq)), [e["rule"] * 100 for e in eq],
                color="#1f4e9c", lw=1.5, label="按规则方向（扣费后）")
        ax.plot(range(len(eq)), [e["ml"] * 100 for e in eq],
                color="#e67e22", lw=1.5, label="按ML方向（扣费后）")
        ax.plot(range(len(eq)), [e["bh"] * 100 for e in eq],
                color="#7f8c8d", lw=1.3, ls="--", label="买入持有（扣费后）")
        ax.axhline(0, color="#bbb", lw=0.8)
        ti, tl = _date_ticks(len(eq), dates)
        ax.set_xticks(ti); ax.set_xticklabels(tl)
    ax.set_ylabel("累计净收益(%)")
    ax.legend(loc="upper left", ncol=3, fontsize=8)
    ax.grid(alpha=0.25)

    # 3) 五档评级的平均 20 日净收益（扣费后）
    ax = axes[2]
    br = bt.get("by_rating", [])
    if br:
        labels = [b["rating"] + f"\n(n={b['n']})" for b in br]
        vals = [b["avg_ret"] * 100 for b in br]
        colors = ["#c0392b" if v >= 0 else "#2ca02c" for v in vals]
        bars = ax.bar(range(len(br)), vals, color=colors, width=0.6)
        ax.axhline(0, color="#888", lw=0.8)
        ax.set_xticks(range(len(br))); ax.set_xticklabels(labels, fontsize=9)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:+.1f}%",
                    ha="center", va="bottom" if v >= 0 else "top", fontsize=8)
    ax.set_ylabel("平均20日净收益(%)")
    ax.grid(alpha=0.25, axis="y")

    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return out_path


def plot_pooled_backtest(pooled: dict, per_symbol: dict, out_path: Path) -> Path:
    """全股票池汇总：滚动成功率曲线 + 各股规则/ML 命中率对比基准。"""
    fig, axes = plt.subplots(2, 1, figsize=(11, 7),
                             gridspec_kw={"height_ratios": [1.25, 1]})
    ax = axes[0]
    roll = pooled.get("rolling", [])
    if roll:
        dates = [r["date"] for r in roll]
        ax.plot(range(len(roll)),
                [(r["rule"] * 100) if r["rule"] is not None else np.nan for r in roll],
                color="#1f4e9c", lw=1.8, label="规则模型")
        ax.plot(range(len(roll)),
                [(r["ml"] * 100) if r["ml"] is not None else np.nan for r in roll],
                color="#e67e22", lw=1.8, label="机器学习")
        ax.axhline(50, color="#999", ls="--", lw=1)
        base = pooled.get("base_up_rate")
        if base:
            ax.axhline(base * 100, color="#c0392b", ls=":", lw=1.3,
                       label=f"无脑做多胜率 {base*100:.0f}%")
        ti, tl = _date_ticks(len(roll), dates)
        ax.set_xticks(ti); ax.set_xticklabels(tl)
        ax.set_ylim(25, 85)
    ax.set_ylabel("滚动成功率(%)")
    ax.set_title(f"全股票池样本外预测成功率日期曲线（整体可信度："
                 f"{pooled.get('credibility_level','—')}，"
                 f"规则 {pooled.get('rule_hit_rate',0)*100:.1f}% / "
                 f"ML {pooled.get('ml_hit_rate',0)*100:.1f}%）", fontsize=12)
    ax.legend(loc="lower left", ncol=4, fontsize=9)
    ax.grid(alpha=0.25)

    ax = axes[1]
    syms = [s for s, v in per_symbol.items() if "error" not in v]
    if syms:
        rh = [per_symbol[s].get("rule_hit_rate", 0) * 100 for s in syms]
        mh = [per_symbol[s].get("ml_hit_rate", 0) * 100 for s in syms]
        bx = np.arange(len(syms)); w = 0.38
        ax.bar(bx - w / 2, rh, w, color="#1f4e9c", label="规则命中率")
        ax.bar(bx + w / 2, mh, w, color="#e67e22", label="ML 命中率")
        if base:
            ax.axhline(base * 100, color="#c0392b", ls=":", lw=1.3, label="无脑做多基准")
        ax.set_xticks(bx); ax.set_xticklabels(syms)
        ax.set_ylabel("命中率(%)"); ax.set_ylim(0, 100)
        ax.legend(loc="upper right", ncol=3, fontsize=8)
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return out_path


def plot_model_compare(pooled: dict, out_path: Path) -> Path:
    """各模型历史 walk-forward 命中率对比（含无脑做多基准与等权集成）。"""
    # 模型显示名统一从注册中心取【全称】（与各报告表一致；不硬编码短名，避免两页对不上）
    items = []
    try:
        from . import model_registry as _reg
        _core = [("rule", "rule_hit_rate", "#1f4e9c"),
                 ("logreg", "ml_hit_rate", "#e67e22"),
                 ("nn", "nn_hit_rate", "#2c3e50"),
                 ("momentum", "mom_hit_rate", "#8e44ad"),
                 ("meanrev", "mr_hit_rate", "#16a085"),
                 ("ensemble", "ens_hit_rate", "#c0392b")]
        for _mid, _pk, _col in _core:
            items.append(((_reg.spec(_mid) or {}).get("name", _mid),
                          pooled.get(_pk), _col))
        _palette = ["#27ae60", "#2980b9", "#d35400", "#138d90",
                    "#a04060", "#7f8c8d"]
        _plug = [m for m in _reg.catalog_order()
                 if str(_reg.spec(m).get("source", "")).startswith("plugin:")]
        for _k, _mid in enumerate(_plug):
            items.append(((_reg.spec(_mid) or {}).get("name", _mid),
                          pooled.get(f"{_mid}_hit_rate"),
                          _palette[_k % len(_palette)]))
    except Exception:
        items = [(n, pooled.get(k), c) for n, k, c in
                 [("规则多因子打分", "rule_hit_rate", "#1f4e9c"),
                  ("逻辑回归（机器学习）", "ml_hit_rate", "#e67e22"),
                  ("神经网络 MLP（深度学习）", "nn_hit_rate", "#2c3e50"),
                  ("动量趋势跟随", "mom_hit_rate", "#8e44ad"),
                  ("均值回归（超买超卖反转）", "mr_hit_rate", "#16a085"),
                  ("集成投票（四模型等权）", "ens_hit_rate", "#c0392b")]]
    items = [(n, v, c) for n, v, c in items if v is not None]
    fig, ax = plt.subplots(figsize=(10, 4.4))
    names = [x[0] for x in items]
    vals = [x[1] * 100 for x in items]
    cols = [x[2] for x in items]
    bars = ax.bar(range(len(items)), vals, color=cols, width=0.6)
    base = pooled.get("base_up_rate")
    if base:
        ax.axhline(base * 100, color="#555", ls=":", lw=1.4,
                   label=f"无脑做多基准 {base*100:.1f}%")
    ax.axhline(50, color="#aaa", ls="--", lw=1)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}%",
                ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_xticks(range(len(items)))
    ax.set_xticklabels(names, fontsize=8.5, rotation=40, ha="right")
    ax.set_ylabel("样本外方向命中率(%)")
    ax.set_ylim(0, max(max(vals) + 12, (base or 0) * 100 + 8))
    n = pooled.get("n_points", 0)
    ax.set_title(f"各预测模型历史 walk-forward 命中率对比（全池 {n} 个样本外检验点）",
                 fontsize=12)
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return out_path


def plot_live_curve(sym: str, name: str, dates: list, cum: list, roll: list,
                    accuracy: float | None, n_records: int, n_verified: int,
                    out_path: Path) -> Path:
    """单只股票的实盘预测正确率日期曲线（累计 + 近10次滚动）。"""
    fig, ax = plt.subplots(figsize=(11, 4.2))
    title = (f"{name}（{sym}）实盘预测正确率 — 已验证 {n_verified}/{n_records} 次，"
             f"累计 {accuracy:.1f}%" if accuracy is not None else
             f"{name}（{sym}）实盘预测正确率 — 已记录 {n_records} 次，"
             f"尚未满 {20} 个交易日验证期")
    if dates and cum:
        x = range(len(dates))
        ax.plot(x, cum, "-o", color="#1f4e9c", lw=1.8, ms=4, label="累计正确率")
        if len(roll) == len(dates) and len(roll) > 1:
            ax.plot(x, roll, "--", color="#e67e22", lw=1.4, label="近10次滚动正确率")
        ax.axhline(50, color="#999", ls="--", lw=1)
        ti, tl = _date_ticks(len(dates), dates)
        ax.set_xticks(ti); ax.set_xticklabels(tl)
        ax.set_ylim(0, 100)
        for xi, yi in zip(x, cum):
            ax.annotate(f"{yi:.0f}", (xi, yi), textcoords="offset points",
                        xytext=(0, 6), ha="center", fontsize=8, color="#1f4e9c")
        ax.legend(loc="lower left", fontsize=9)
    else:
        ax.text(0.5, 0.5, "暂无已验证预测：需满 20 个交易日后才会出现数据点",
                ha="center", va="center", fontsize=12, color="#888",
                transform=ax.transAxes)
        ax.set_xticks([]); ax.set_yticks([])
    ax.set_ylabel("正确率(%)")
    ax.set_title(title, fontsize=12)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return out_path


def render_live_curve(args: tuple, out_path: Path, cache_dir: Path | None = None) -> bool:
    """按完整绘图输入在本批次内复用 PNG。返回 True 表示使用了已完成的图。"""
    if cache_dir is not None:
        style = (matplotlib.__version__, tuple(plt.rcParams["font.sans-serif"]),
                 plt.rcParams["axes.unicode_minus"])
        # pickle 只用于计算内容指纹，不读取或执行外部序列化文件。
        digest = hashlib.sha256(pickle.dumps((style, args), protocol=4)).hexdigest()
        cached = cache_dir / f"{digest}.png"
        lock = cache_dir / f"{digest}.lock"
        deadline = time.monotonic() + 8
        try:
            while True:
                if cached.is_file():
                    shutil.copyfile(cached, out_path)
                    return True
                try:
                    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                except FileExistsError:
                    if time.monotonic() >= deadline:
                        break
                    time.sleep(.05)
                    continue
                os.close(fd)
                try:
                    # 等锁期间其他进程可能已出图。PNG 写完才公开，读者只会读到完整文件。
                    if cached.is_file():
                        shutil.copyfile(cached, out_path)
                        return True
                    with NamedTemporaryFile(dir=cache_dir, suffix=".png", delete=False) as tmp:
                        temp = Path(tmp.name)
                    try:
                        plot_live_curve(*args, temp)
                        temp.replace(cached)
                    finally:
                        temp.unlink(missing_ok=True)
                    shutil.copyfile(cached, out_path)
                    return False
                finally:
                    lock.unlink(missing_ok=True)
        except OSError:
            # 缓存目录不可写等情况仍可在组合目录正常出图。
            pass
    plot_live_curve(*args, out_path)
    return False


CREDIT_COLORS = {
    # 内置 6
    "rule": "#1f4e9c", "logreg": "#2e7d32", "nn": "#17a2b8",
    "momentum": "#e67e22", "meanrev": "#8e44ad", "ensemble": "#c0392b",
    # 插件（v8.3 / v8.4）
    "knn": "#a67c00", "svm": "#0fb9b1", "ar": "#785028",
    "nb": "#eb3b8d", "ada": "#576574",
    # 插件（v8.6）
    "ridge": "#54a0ff", "lda": "#cd947a", "perceptron": "#5f27cd",
    "pcr": "#7bed9f", "gbrt": "#ff6b35",
    "rda": "#1a5276", "hmm": "#b7791f",
}


# 信用分“判定规则”历史变更日（走势图红色截断提示）：(交易日, 竖排小字)
CREDIT_RULE_CHANGES = [
    ("2026-09-22", "v7.0 贝叶斯收缩·能力/实盘合成体系"),
    ("2026-09-24", "v8.0.8 早警取消10样本硬门·即时STA"),
]


def plot_credit_history(history_rows: list, model_names: dict, out_path: Path) -> Path:
    """各模型信用分随交易日变化的折线图（数据来自 credit_history.csv）。

    - 横轴按交易日 trade_date；图宽随交易日数自适应（日期多→图更宽，配合 HTML 横向滚动）。
    - CREDIT_RULE_CHANGES 中的判定规则变更日画红色竖线 + 竖排小字，截断前后。
    - 口径诚实：本图统一按“当前最新规则”回放各历史日（口径一致、无未来函数地使用兑现数据），
      红竖线仅标示“历史上规则在该日变更”，不代表前段真的按旧规则重算。
    """
    rows = [r for r in history_rows if r.get("score") not in (None, "")]

    def _td(x):
        td = x.get("trade_date")
        try:
            s = str(td)
        except Exception:
            s = ""
        if not s or s.lower() == "nan" or s == "<NA>":
            s = str(x["scored_at"])[:10]
        return s

    all_days = sorted({_td(r) for r in rows})
    fig_w = max(11.0, len(all_days) * 0.62)
    fig, ax = plt.subplots(figsize=(fig_w, 4.4))
    if rows:
        by_m = {}
        for r in sorted(rows, key=lambda x: _td(x)):
            by_m.setdefault(r["model_id"], []).append((_td(r), float(r["score"])))
        for mid, pts in by_m.items():
            ax.plot([p[0] for p in pts], [p[1] for p in pts], "-o", lw=1.8, ms=4,
                    color=CREDIT_COLORS.get(mid, "#555"),
                    label=model_names.get(mid, mid))
        ax.axhline(50, color="#999", ls="--", lw=1)
        for cd, clab in CREDIT_RULE_CHANGES:
            if cd in all_days:
                xi = all_days.index(cd)
                ax.axvline(x=xi, color="#d23b3b", lw=1.4, zorder=1)
                ax.text(xi + 0.12, 74.3, clab, rotation=90, fontsize=6.6,
                        color="#b3261e", va="top", ha="left")
        ax.set_ylim(35, 75)
        ax.set_ylabel("信用分")
        ax.set_title("模型信用分随交易日变化（贝叶斯收缩，样本少时向 50 收敛）｜红竖线＝判定规则变更日"
                     "（本图统一按最新规则回放，红线仅标示历史变更）", fontsize=11)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20),
                  fontsize=7.5, ncol=4, frameon=False)
        fig.autofmt_xdate(rotation=30)
    else:
        ax.text(0.5, 0.5,
                "暂无信用分数据：需预测满 20 个交易日并完成首次回验后才会出现曲线点",
                ha="center", va="center", fontsize=12, color="#888",
                transform=ax.transAxes)
        ax.set_xticks([]); ax.set_yticks([])
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return out_path
