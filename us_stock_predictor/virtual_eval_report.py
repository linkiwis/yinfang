"""虚拟实盘评估系统 · 独立报告模块（virtual_eval/1）。

只读 ``data/virtual_eval/<run_id>/`` 的账户数据，把它渲染成自包含 HTML + Markdown +
PNG；只写 ``reports/virtual_eval/<run_id>/``。

公开契约::

    def render(run_dir: Path, out_dir: Path) -> dict

返回 ``{"html":..., "md":..., "png":[...], "run_id":..., "accounts":...}``。

约束：
- 不修改 run 数据；不写 ``reports/search_*`` / ``reports/walkforward_*`` / data 下任何目录。
- 所有数字均由 CSV/JSON 计算，不在脚本内手填结果。
- HTML 0 个外部 ``<script src>`` / ``<link href>`` / 远程 ``<img src>``，图片 base64 内嵌。
"""
from __future__ import annotations

from .env import app_root

import base64
import html
import io
import json
import math
import os
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import TwoSlopeNorm

ROOT = app_root()
BENCH_ID = "bench_cs_sign10"

# 与 walkforward_rank.CLASSES 对齐的中文类别名（本地镜像，避免报告模块依赖上游运行时）
CLASS_LABELS: dict[str, str] = {
    "robust": "稳健分",
    "score": "目标分",
    "recent_sharpe": "最近窗口夏普",
    "tail_sharpe": "后40%夏普",
    "sharpe": "全区间夏普",
    "annual": "全区间年化",
    "maxdd": "最大回撤(越接近0越好)",
}

# 视觉：浅米白背景、深墨绿 / 砖红强调，避免靛紫
INK = "#1d2126"
ACCENT = "#28694f"
ACCENT_SOFT = "#3f8a6b"
BENCH = "#a9502f"
GRID = "#d9dde2"
BG = "#fbfaf7"
LINE_PALETTE = ["#28694f", "#3f8a6b", "#6fa88a", "#8a7f3f",
                "#b08d3e", "#7a6a55", "#5b7a6e"]

REQUIRED_FILES = (
    "manifest.json",
    "daily/daily.csv",
    "daily/nav_wide.csv",
    "metrics/summary.csv",
    "metrics/monthly.csv",
    "trades/account_trades.csv",
    "trades/sleeve_rebalances.csv",
)

BANNED_PARTS = ("search_", "walkforward", "factor_packs", "factor_silence",
                "factor_trials", "workbench", "factor_catalog", "factor_leaderboard",
                "factor_playbook")

for _name in ("Microsoft YaHei", "SimHei", "PingFang SC"):
    if any(f.name == _name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = _name
        break
plt.rcParams["axes.unicode_minus"] = False


class report_error(ValueError):
    """报告数据缺失 / 口径校验失败；不生成半成品。"""


# ---------- 基础工具 ----------

def _read_release_version() -> str:
    try:
        return (ROOT / "VERSION").read_text(encoding="utf-8").strip()
    except OSError:
        return "unknown"


def _is_nan(x) -> bool:
    return x is None or (isinstance(x, float) and not math.isfinite(x))


def _fmt_pct(x, digits: int = 1, sign: bool = True) -> str:
    if _is_nan(x):
        return "—"
    v = float(x) * 100.0
    return f"{v:+.{digits}f}%" if sign else f"{v:.{digits}f}%"


def _fmt_num(x, digits: int = 2) -> str:
    if _is_nan(x):
        return "—"
    return f"{float(x):.{digits}f}"


def _fmt_pp(x, digits: int = 2) -> str:
    if _is_nan(x):
        return "—"
    return f"{float(x) * 100:+.{digits}f}pp"


def _esc(v) -> str:
    return html.escape(str(v), quote=True)


def _sha_short(sha: str, n: int = 16) -> str:
    s = str(sha or "")
    return s[:n] + ("…" if len(s) > n else "")


# ---------- 输入加载与校验 ----------

def _check_files(run_dir: Path) -> None:
    missing = [rel for rel in REQUIRED_FILES if not (run_dir / rel).exists()]
    if missing:
        raise report_error(f"run 数据不完整，缺少：{', '.join(missing)}（{run_dir}）")


def _load_inputs(run_dir: Path) -> dict:
    if not run_dir.exists():
        raise report_error(f"run 目录不存在：{run_dir}")
    _check_files(run_dir)

    try:
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise report_error(f"manifest.json 无法解析：{exc}") from exc

    status = str(manifest.get("status") or "")
    if status != "completed":
        raise report_error(
            f"run 状态为 {status or '未知'}，尚未 completed；不生成半成品报告（{run_dir}）")

    summary = pd.read_csv(run_dir / "metrics" / "summary.csv")
    monthly = pd.read_csv(run_dir / "metrics" / "monthly.csv")
    daily = pd.read_csv(run_dir / "daily" / "daily.csv")
    wide = pd.read_csv(run_dir / "daily" / "nav_wide.csv")
    trades = pd.read_csv(run_dir / "trades" / "account_trades.csv")
    rebal = pd.read_csv(run_dir / "trades" / "sleeve_rebalances.csv")

    return {"manifest": manifest, "summary": summary, "monthly": monthly,
            "daily": daily, "wide": wide, "trades": trades, "rebal": rebal}


def _validate(data: dict) -> None:
    man = data["manifest"]
    summary, monthly, daily, wide = data["summary"], data["monthly"], data["daily"], data["wide"]
    accounts = list(man.get("accounts") or [])
    if not accounts:
        raise report_error("manifest.accounts 为空")

    # 基准账户必须存在
    if BENCH_ID not in accounts:
        raise report_error(f"基准账户 {BENCH_ID} 不在 manifest.accounts 中")
    if BENCH_ID not in set(summary["account"]):
        raise report_error(f"summary.csv 缺少基准账户 {BENCH_ID}")

    # 15 行：14 策略账户 + 基准；账户集合与 manifest 一致
    if len(summary) != len(accounts):
        raise report_error(f"summary 行数 {len(summary)} 与 manifest 账户数 {len(accounts)} 不一致")
    if set(summary["account"]) != set(accounts):
        raise report_error("summary.csv 账户集合与 manifest.accounts 不一致")
    if set(monthly["account"]) != set(accounts):
        raise report_error("monthly.csv 账户集合与 manifest.accounts 不一致")
    if set(daily["account"]) != set(accounts):
        raise report_error("daily.csv 账户集合与 manifest.accounts 不一致")
    wide_cols = set(wide.columns) - {"date"}
    if wide_cols != set(accounts):
        raise report_error("nav_wide.csv 账户列与 manifest.accounts 不一致")

    bench_rows = summary[summary["account"] == BENCH_ID]
    if not (bench_rows["bench_id"] == BENCH_ID).all():
        raise report_error("summary.csv 基准标记 bench_id 不一致")

    n_months = int(summary.iloc[0]["n_months"])
    if len(monthly) != len(accounts) * n_months:
        raise report_error(
            f"monthly 行数 {len(monthly)} != 账户数 {len(accounts)} × 月数 {n_months}")

    # 日期单调、净值为正
    daily["date"] = pd.to_datetime(daily["date"])
    for acc, grp in daily.groupby("account"):
        grp = grp.sort_values("date")
        if not grp["date"].is_monotonic_increasing:
            raise report_error(f"账户 {acc} 日净值日期非单调递增")
        if (grp["nav"] <= 0).any():
            raise report_error(f"账户 {acc} 存在非正净值")

    # 月超额可复算：excess = ret - bench_ret
    mm = monthly.copy()
    mm["excess_calc"] = mm["ret"] - mm["bench_ret"]
    err = (mm["excess"] - mm["excess_calc"]).abs().max()
    if pd.notna(err) and err > 1e-9:
        raise report_error(f"monthly.csv 月超额不可复算，最大偏差 {err:.3e}")

    # 月收益可由日收益分段连乘复算（按 manifest 网格）
    grid = [(g["as_of"], g["eval_end"]) for g in man.get("grid") or []]
    if not grid:
        raise report_error("manifest.grid 为空")
    daily_by = {acc: grp.sort_values("date") for acc, grp in daily.groupby("account")}
    monthly_by = {(r["account"], r["month"]): r for _, r in monthly.iterrows()}
    for acc, grp in daily_by.items():
        for as_of, eval_end in grid:
            seg = grp[(grp["date"] > pd.Timestamp(as_of)) & (grp["date"] <= pd.Timestamp(eval_end))]
            rets = seg["ret"].dropna().to_numpy(float)
            if len(rets) == 0:
                continue
            seg_ret = float(np.prod(1.0 + rets) - 1.0)
            row = monthly_by.get((acc, as_of))
            if row is None:
                raise report_error(f"monthly.csv 缺少 {acc} {as_of}")
            if not _is_nan(row["ret"]) and abs(seg_ret - float(row["ret"])) > 1e-8:
                raise report_error(
                    f"月收益不可复算：{acc} {as_of} daily={seg_ret:.6f} monthly={row['ret']:.6f}")

    # 网格月份与 monthly 一致
    grid_months = [a for a, _ in grid]
    if sorted(monthly["month"].unique()) != sorted(grid_months):
        raise report_error("monthly.csv 月份与 manifest.grid 不一致")


# ---------- 图表 ----------

def _b64_png(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _style_ax(ax):
    ax.set_facecolor("white")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(GRID)
    ax.tick_params(colors="#5b6068", labelsize=9)
    ax.grid(axis="y", color=GRID, lw=0.7, alpha=0.7)
    ax.set_axisbelow(True)


def _nav_frame(data: dict, depth_tag: str) -> pd.DataFrame:
    wide = data["wide"].copy()
    wide["date"] = pd.to_datetime(wide["date"])
    wide = wide.sort_values("date").set_index("date")
    cols = [c for c in wide.columns if c.endswith(depth_tag)] + [BENCH_ID]
    frame = wide[cols]
    # 归一到首日净值 = 1
    frame = frame / frame.iloc[0]
    return frame


def _nav_chart(data: dict, depth_tag: str, title: str) -> tuple[bytes, str]:
    frame = _nav_frame(data, depth_tag)
    fig, ax = plt.subplots(figsize=(11, 4.4))
    strategy_cols = [c for c in frame.columns if c != BENCH_ID]
    for i, col in enumerate(strategy_cols):
        ax.plot(frame.index, frame[col], lw=1.4, color=LINE_PALETTE[i % len(LINE_PALETTE)],
                label=col)
    ax.plot(frame.index, frame[BENCH_ID], lw=2.1, color=BENCH, ls="--",
            label=BENCH_ID, zorder=5)
    ax.axhline(1.0, color=GRID, lw=0.8, zorder=0)
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=10)
    ax.set_ylabel("归一净值（首日=1）", fontsize=9, color="#5b6068")
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper left")
    _style_ax(ax)
    fig.tight_layout()
    b64 = _b64_png(fig)
    raw = base64.b64decode(b64)
    return raw, b64


def _excess_heatmap(data: dict) -> tuple[bytes, str]:
    monthly = data["monthly"].copy()
    man = data["manifest"]
    accounts = [a for a in man["accounts"] if a != BENCH_ID]
    months = sorted(monthly["month"].unique())
    mat = np.full((len(accounts), len(months)), np.nan)
    for i, acc in enumerate(accounts):
        for j, mk in enumerate(months):
            row = monthly[(monthly["account"] == acc) & (monthly["month"] == mk)]
            if len(row):
                mat[i, j] = float(row.iloc[0]["excess"])
    mat_pp = mat * 100.0

    vmax = float(np.nanmax(np.abs(mat_pp))) if np.isfinite(mat_pp).any() else 1.0
    vmax = max(vmax, 1.0)
    fig, ax = plt.subplots(figsize=(max(6.5, 1.35 * len(months) + 3.2), 0.52 * len(accounts) + 1.6))
    cmap = plt.get_cmap("RdYlGn")
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    im = ax.imshow(mat_pp, cmap=cmap, norm=norm, aspect="auto")
    ax.set_xticks(range(len(months)))
    ax.set_xticklabels([m[2:] for m in months], fontsize=9)
    ax.set_yticks(range(len(accounts)))
    ax.set_yticklabels(accounts, fontsize=8.5)
    for i in range(len(accounts)):
        for j in range(len(months)):
            v = mat_pp[i, j]
            if not np.isfinite(v):
                continue
            color = "#1d2126"
            ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=8, color=color)
    ax.set_title("月度超额（账户月收益 − 基准月收益，pp）", loc="left", fontsize=12, color=INK, pad=10)
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cbar.ax.tick_params(labelsize=8, colors="#5b6068")
    fig.tight_layout()
    b64 = _b64_png(fig)
    raw = base64.b64decode(b64)
    return raw, b64


# ---------- 汇总派生 ----------

def _summary_map(data: dict) -> dict[str, pd.Series]:
    return {r["account"]: r for _, r in data["summary"].iterrows()}


def _conclusion(data: dict) -> dict:
    s = data["summary"]
    strat = s[s["account"] != BENCH_ID].copy()
    bench = s[s["account"] == BENCH_ID].iloc[0]
    n_months = int(s.iloc[0]["n_months"])

    best = strat.sort_values("annual", ascending=False).iloc[0]
    worst = strat.sort_values("annual", ascending=True).iloc[0]
    n_excess_pos = int((strat["mean_monthly_excess"] > 0).sum())
    n_beat_half = int((strat["win_month_beat"] > n_months / 2.0).sum())
    n_eq_half = int((strat["win_month_beat"] == n_months / 2.0).sum())

    return {
        "bench": bench, "best": best, "worst": worst,
        "n_strategy": len(strat), "n_months": n_months,
        "n_excess_pos": n_excess_pos, "n_beat_half": n_beat_half,
        "n_eq_half": n_eq_half,
    }


def _source_max_evals(source: str) -> "int | None":
    """从复用源目录的 months 文档读取上一轮 --max-evals；读不到则返回 None。"""
    if not source:
        return None
    try:
        p = Path(source)
        mdir = p / "months"
        if not mdir.exists():
            return None
        files = sorted(mdir.glob("*.json"))
        if not files:
            return None
        doc = json.loads(files[0].read_text(encoding="utf-8"))
        args = doc.get("search_args") or []
        if "--max-evals" in args:
            return int(args[args.index("--max-evals") + 1])
    except (OSError, ValueError, IndexError, TypeError):
        return None
    return None


def _provenance(data: dict) -> str:
    """选样来源与重算口径说明（fresh / reused）。"""
    man = data["manifest"]
    src = man.get("selection_source") or {}
    mode = str(src.get("mode") or "")
    source = str(src.get("source") or "")
    if mode == "reused":
        evals = _source_max_evals(source)
        evals_txt = f"，max-evals {evals}" if evals else ""
        return ("选样复用上一轮 walkforward_rank 搜索缓存（reused" + evals_txt +
                "；源路径与逐月文件指纹见运行信息）；sleeve 组合与账户净值均为本 run 独立重算，"
                "未复用历史净值序列。")
    return ("选样为本 run 当月现场搜索（fresh），端到端独立生成；"
            "sleeve 与账户净值在本 run 内连续重算。")


def _trades_agg(data: dict) -> pd.DataFrame:
    t = data["trades"]
    if t is None or len(t) == 0:
        return pd.DataFrame(columns=["account", "month", "buy", "drop", "rebalance", "cost"])
    months = sorted(t["month"].unique())
    recent = months[-2:]
    t = t[t["month"].isin(recent)].copy()
    t["cost"] = pd.to_numeric(t["cost"], errors="coerce").fillna(0.0)
    counts = t.groupby(["account", "month", "action"]).size().unstack(fill_value=0)
    for act in ("buy", "drop", "rebalance"):
        if act not in counts.columns:
            counts[act] = 0
    cost = t.groupby(["account", "month"])["cost"].sum()
    out = counts[["buy", "drop", "rebalance"]].copy()
    out["cost"] = cost
    return out.reset_index().sort_values(["month", "account"])


def _rebal_sample(data: dict, cap: int = 40) -> pd.DataFrame:
    r = data["rebal"]
    if r is None or len(r) == 0:
        return pd.DataFrame()
    months = sorted(r["month"].unique())
    latest = months[-1]
    samp = r[r["month"] == latest].head(cap).copy()
    return samp


def _account_defs(run_dir: Path, data: dict) -> list[dict]:
    """从 months/<YYYY-MM>.json 读取最新一期各账户 sleeve 定义。"""
    man = data["manifest"]
    months_dir = run_dir / "months"
    docs = sorted(months_dir.glob("*.json"))
    if not docs:
        return []
    latest = docs[-1]
    try:
        doc = json.loads(latest.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    defs = []
    for acc, info in (doc.get("accounts") or {}).items():
        sleeves = []
        for sl in info.get("sleeves") or []:
            sleeves.append({
                "rank": sl.get("rank"),
                "n_factors": sl.get("n_factors"),
                "mode": sl.get("mode"),
                "top_frac": sl.get("top_frac"),
                "step": sl.get("step"),
                "select_metric": sl.get("select_metric"),
                "weight": sl.get("weight"),
                "ids": sl.get("ids") or [],
            })
        defs.append({"account": acc, "class": info.get("class"),
                     "depth": info.get("depth"), "sleeves": sleeves})
    order = {a: i for i, a in enumerate(man["accounts"])}
    defs.sort(key=lambda d: order.get(d["account"], 999))
    return defs


def _file_inventory(run_dir: Path) -> list[dict]:
    rows = []
    skip_dirs = {"cache"}
    for p in sorted(run_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(run_dir)
        if rel.parts[0] in skip_dirs:
            continue
        rows.append({"rel": str(rel).replace("\\", "/"),
                     "abs": str(p.resolve()), "size": p.stat().st_size})
    cache_n = len(list((run_dir / "cache").rglob("*"))) if (run_dir / "cache").exists() else 0
    if cache_n:
        rows.append({"rel": "cache/（搜索缓存与 sleeve 缓存，共 %d 个条目）" % cache_n,
                     "abs": str((run_dir / "cache").resolve()), "size": None})
    return rows


# ---------- HTML 渲染 ----------

def _meta_items(man: dict, release: str) -> list[tuple[str, str]]:
    prm = man.get("params") or {}
    src = man.get("selection_source") or {}
    sorts = prm.get("sorts") or []
    depths = prm.get("depths") or []
    ver_base = str(man.get("version") or "unknown")
    if ver_base == release:
        ver_text = f"版本 {release}"
    else:
        ver_text = f"研究数据基线 {ver_base}，发布 {release}"
    source_mode = {"fresh": "fresh（当月现场搜索）", "reused": "reused（复用既有选样）"}.get(
        str(src.get("mode")), str(src.get("mode")))
    source_path = str(src.get("source") or "—")
    src_files = src.get("files") or {}
    src_txt = f"{source_mode}"
    if source_path != "—":
        src_txt += f"；源路径：{source_path}"
    if src_files:
        src_txt += "；文件指纹：" + "，".join(f"{k}={_sha_short(v, 12)}" for k, v in sorted(src_files.items()))
    grid = man.get("grid") or []
    span = f"{grid[0]['as_of']} → {grid[-1]['eval_end']}" if grid else "—"
    return [
        ("run_id", str(man.get("run_id"))),
        ("状态", str(man.get("status"))),
        ("版本", ver_text),
        ("评估区间", span),
        ("预算", f"{prm.get('budget', '—')}（max_evals={prm.get('max_evals', '—')}, "
                f"seeds={prm.get('seeds', '—')}, rounds={prm.get('rounds', '—')}）"),
        ("排序类 / 深度", f"{len(sorts)} 类（{', '.join(sorts)}）；top{', top'.join(str(d) for d in depths)}"),
        ("费用口径", str(man.get("fee_basis") or "—")),
        ("选样来源", src_txt),
    ]


def _summary_table_rows(data: dict) -> str:
    man = data["manifest"]
    smap = _summary_map(data)
    rows = []
    for acc in man["accounts"]:
        r = smap[acc]
        is_bench = acc == BENCH_ID
        cls = str(r["class"])
        label = "基准" if is_bench else CLASS_LABELS.get(cls, cls)
        n = int(r["n_months"])
        win_pos = f"{int(r['win_month_pos'])}/{n}"
        win_beat = f"{int(r['win_month_beat'])}/{n}"
        tr = r.get("turnover_total_annual")
        cls_attr = ' class="bench-row"' if is_bench else ""
        rows.append(
            f"<tr{cls_attr}><td class='acc'>{_esc(acc)}<span class='sub'>{_esc(label)}</span></td>"
            f"<td>{_fmt_pct(r['annual'])}</td><td>{_fmt_num(r['sharpe'])}</td>"
            f"<td>{_fmt_pct(r['maxdd'])}</td><td>{win_pos}</td><td>{win_beat}</td>"
            f"<td>{_fmt_pp(r['mean_monthly_ret'])}</td><td>{_fmt_pp(r['mean_monthly_excess'])}</td>"
            f"<td>{_fmt_num(r['ir_monthly'])}</td><td>{_fmt_num(tr)}×</td>"
            f"<td>{_fmt_pct(r['total_return'])}</td></tr>")
    return "\n".join(rows)


def _monthly_long_rows(data: dict) -> str:
    man = data["manifest"]
    m = data["monthly"].sort_values(["account", "month"])
    order = {a: i for i, a in enumerate(man["accounts"])}
    m["ord"] = m["account"].map(order)
    m = m.sort_values(["ord", "month"])
    rows = []
    for _, r in m.iterrows():
        cls = "bench-row" if r["account"] == BENCH_ID else ""
        rows.append(
            f"<tr class='{cls}'><td class='acc'>{_esc(r['account'])}</td><td>{_esc(r['month'])}</td>"
            f"<td>{_fmt_pct(r['ret'])}</td><td>{_fmt_pct(r['bench_ret'])}</td>"
            f"<td>{_fmt_pp(r['excess'])}</td></tr>")
    return "\n".join(rows)


def _trades_rows_html(agg: pd.DataFrame) -> str:
    if len(agg) == 0:
        return "<tr><td colspan='6'>无账户调仓记录</td></tr>"
    rows = []
    for _, r in agg.iterrows():
        rows.append(
            f"<tr><td class='acc'>{_esc(r['account'])}</td><td>{_esc(r['month'])}</td>"
            f"<td>{int(r['buy'])}</td><td>{int(r['drop'])}</td><td>{int(r['rebalance'])}</td>"
            f"<td>{_fmt_num(r['cost'], 5)}</td></tr>")
    return "\n".join(rows)


def _rebal_rows_html(samp: pd.DataFrame) -> str:
    if len(samp) == 0:
        return "<tr><td colspan='7'>无 sleeve 再平衡记录</td></tr>"
    rows = []
    for _, r in samp.iterrows():
        holdings = _esc(str(r["holdings"]))
        rows.append(
            f"<tr><td class='acc'>{_esc(r['account'])}</td><td>{_esc(r['date'])}</td>"
            f"<td class='hold'>{holdings}</td><td>{_fmt_num(r['turnover'], 2)}</td>"
            f"<td>{_fmt_pct(r['ret'])}</td><td>{_fmt_num(r['weight'], 3)}</td>"
            f"<td class='hold'>{_esc(str(r['sleeve'])[:60])}</td></tr>")
    return "\n".join(rows)


def _appendix_fingerprint(data: dict) -> str:
    man = data["manifest"]
    pf = man.get("panel_fingerprint") or {}
    cf = man.get("code_fingerprint") or {}
    parts = [
        f"<li>面板：{pf.get('n_symbols', '—')} 只标的 × {pf.get('n_days', '—')} 个交易日 × "
        f"{pf.get('n_factors', '—')} 因子；窗口终点 {pf.get('window_end', '—')}；"
        f"组成 {_esc(pf.get('composition', '—'))}</li>",
        f"<li>close sha256：<code>{_esc(pf.get('close_sha256', '—'))}</code></li>",
        f"<li>xz(winsor_z) sha256：<code>{_esc(pf.get('xz_sha256', '—'))}</code></li>",
    ]
    if cf:
        parts.append("<li>代码指纹：<ul>" + "".join(
            f"<li><code>{_esc(k)}</code> = <code>{_sha_short(v, 20)}</code></li>"
            for k, v in sorted(cf.items())) + "</ul></li>")
    return "<ul>" + "".join(parts) + "</ul>"


def _appendix_defs_html(defs: list[dict]) -> str:
    if not defs:
        return "<p>无月份选样文档。</p>"
    blocks = []
    for d in defs:
        sl = d["sleeves"]
        label = CLASS_LABELS.get(str(d["class"]), str(d["class"]))
        blocks.append(
            f"<details class='acc-def'><summary><span class='acc'>{_esc(d['account'])}</span> "
            f"<span class='sub'>{_esc(label)} · top{_esc(d['depth'])} · {len(sl)} 个 sleeve</span></summary>"
            "<div class='table-wrap'><table><thead><tr><th>槽位</th><th>因子数</th><th>权重模式</th><th>top_frac</th>"
            "<th>step</th><th>选样指标</th><th>权重</th><th>因子</th></tr></thead><tbody>")
        for s in sl:
            blocks.append(
                f"<tr><td>{_esc(s['rank'])}</td><td>{_esc(s['n_factors'])}</td>"
                f"<td>{_esc(s['mode'])}</td><td>{_esc(s['top_frac'])}</td><td>{_esc(s['step'])}</td>"
                f"<td>{_fmt_num(s['select_metric'], 4)}</td><td>{_fmt_num(s['weight'], 3)}</td>"
                f"<td class='hold'>{_esc(', '.join(str(x) for x in (s['ids'] or [])))}</td></tr>")
        blocks.append("</tbody></table></div></details>")
    return "\n".join(blocks)


def _render_html(run_dir: Path, data: dict, pngs: dict[str, tuple[bytes, str]], generated_at: str) -> str:
    man = data["manifest"]
    release = _read_release_version()
    concl = _conclusion(data)
    agg = _trades_agg(data)
    samp = _rebal_sample(data)
    defs = _account_defs(run_dir, data)
    inventory = _file_inventory(run_dir)

    meta = _meta_items(man, release)
    meta_html = "".join(
        f"<div class='meta-item'><div class='k'>{_esc(k)}</div><div class='v'>{_esc(v)}</div></div>"
        for k, v in meta)

    bench = concl["bench"]
    best, worst = concl["best"], concl["worst"]
    n_months = concl["n_months"]
    half_n = n_months // 2
    if n_months <= 3:
        caveat = "本轮为短窗口 quick 探索性运行，样本月份有限，结果不能外推为实盘预期。"
    else:
        caveat = (f"本轮为 {n_months} 个月窗口探索性研究，多重比较未校正，标的池与样本有限，"
                  "结果不外推长期。")
    provenance = _provenance(data)

    cards = f"""
    <div class="cards">
      <div class="card"><div class="k">基准 {_esc(BENCH_ID)} · 年化</div>
        <div class="v">{_fmt_pct(bench['annual'])}</div>
        <div class="s">夏普 {_fmt_num(bench['sharpe'])} · 最大回撤 {_fmt_pct(bench['maxdd'])}</div></div>
      <div class="card"><div class="k">策略最优（按年化）</div>
        <div class="v">{_esc(best['account'])}</div>
        <div class="s">年化 {_fmt_pct(best['annual'])} · 夏普 {_fmt_num(best['sharpe'])}</div></div>
      <div class="card"><div class="k">策略最弱（按年化）</div>
        <div class="v">{_esc(worst['account'])}</div>
        <div class="s">年化 {_fmt_pct(worst['annual'])} · 夏普 {_fmt_num(worst['sharpe'])}</div></div>
      <div class="card"><div class="k">月均超额为正 / 跑赢过半</div>
        <div class="v">{concl['n_excess_pos']} / {concl['n_strategy']}</div>
        <div class="s">月均超额正 {concl['n_excess_pos']}/{concl['n_strategy']}；跑赢基准 &gt;{half_n}/{concl['n_months']}：{concl['n_beat_half']} / {concl['n_strategy']}（{concl['n_eq_half']} 个账户恰 {half_n}/{concl['n_months']}，按半数计）</div></div>
    </div>"""

    inv_rows = "".join(
        f"<tr><td class='hold'>{_esc(r['rel'])}</td><td class='hold'>{_esc(r['abs'])}</td>"
        f"<td>{'—' if r['size'] is None else r['size']}</td></tr>"
        for r in inventory)

    css = f"""
*{{box-sizing:border-box}}
body{{margin:0;background:{BG};color:{INK};font-family:"Microsoft YaHei","PingFang SC",system-ui,sans-serif;line-height:1.65}}
.wrap{{max-width:1180px;margin:0 auto;padding:34px 22px 56px}}
h1{{font-size:25px;margin:0 0 6px;letter-spacing:.3px}}
.sub{{color:#6b7078;font-size:13px;margin-bottom:20px}}
.meta{{display:grid;grid-template-columns:repeat(2,1fr);gap:12px;margin:16px 0}}
.meta-item{{background:#fff;border:1px solid #e6e3dc;padding:11px 13px}}
.meta-item .k{{font-size:12px;color:#7c8188}}
.meta-item .v{{font-size:13.5px;margin-top:2px;font-variant-numeric:tabular-nums;word-break:break-word}}
.cards{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:18px 0 8px}}
.card{{background:#fff;border:1px solid #e6e3dc;padding:13px 14px}}
.card .k{{font-size:12px;color:#7c8188}}
.card .v{{font-size:21px;font-weight:600;margin:3px 0 1px;font-variant-numeric:tabular-nums}}
.card .s{{font-size:12px;color:#8b9098}}
section{{margin-top:32px}}
h2{{font-size:16px;margin:0 0 6px;padding-left:9px;border-left:3px solid {ACCENT}}}
.note{{font-size:13px;color:#75797f;margin:4px 0 10px}}
.warn{{background:#f7efe9;border:1px solid #e8d3c6;padding:10px 13px;font-size:13px;color:#7a4632;margin:10px 0}}
.imgbox{{background:#fff;border:1px solid #ece9e2;padding:10px;margin:10px 0}}
.imgbox img{{width:100%;display:block}}
.table-wrap{{overflow-x:auto;border:1px solid #ece9e2;background:#fff}}
table{{width:100%;border-collapse:collapse;font-size:13px;table-layout:auto}}
th,td{{padding:8px 10px;border-bottom:1px solid #e8e5de;text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}}
th:first-child,td:first-child{{text-align:left}}
thead th{{color:#6b7078;font-weight:500;border-bottom:1px solid #d8d5ce}}
td.acc{{font-family:Consolas,monospace;font-size:12.5px}}
td.acc .sub{{display:block;font-size:11px;color:#8b9098;font-family:inherit}}
td.hold{{white-space:normal;max-width:340px;font-size:12px}}
.bench-row{{background:#f4ece6}}
.bench-row td.acc{{color:{BENCH};font-weight:600}}
details{{margin:8px 0}}
summary{{cursor:pointer;font-size:13px;color:{ACCENT};margin:6px 0}}
.acc-def{{border:1px solid #e6e3dc;background:#fff;padding:10px 13px;margin:8px 0}}
.acc-def summary .sub{{color:#8b9098;font-size:12px;margin-left:6px}}
ul{{margin:6px 0;padding-left:20px}}
li{{margin:4px 0;font-size:13.5px}}
code{{font-family:Consolas,monospace;font-size:12px;word-break:break-all}}
.foot{{margin-top:36px;padding-top:14px;border-top:1px solid #e6e3dc;color:#7b8087;font-size:12.5px}}
@media(max-width:900px){{.cards{{grid-template-columns:repeat(2,1fr)}}.meta{{grid-template-columns:1fr}}}}
@media(max-width:520px){{.wrap{{padding:20px 13px 40px}}.cards{{grid-template-columns:1fr}}h1{{font-size:20px}}}}
"""

    html_doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>虚拟实盘实战评估报告 · {_esc(man['run_id'])}</title>
<style>{css}</style>
</head>
<body>
<div class="wrap">
  <h1>虚拟实盘实战评估报告</h1>
  <div class="sub">run_id：{_esc(man['run_id'])} · 生成时间 {_esc(generated_at)} · 契约 {_esc(man.get('contract_version', '—'))}</div>

  <section>
    <h2>运行信息</h2>
    <div class="meta">{meta_html}</div>
  </section>

  <section>
    <h2>核心结论</h2>
    {cards}
    <div class="note">排序口径：最优 / 最弱按 <b>年化收益</b> 排列（夏普并列参考）；月胜率(跑赢基准) 按账户月收益 &gt; 基准月收益的月数统计。以下仅陈述本轮数据，不宣称策略实盘有效或无效。</div>
    <div class="warn">{_esc(caveat)} 本报告不构成投资建议。</div>
  </section>

  <section>
    <h2>账户总表（15 行：14 策略账户 + 基准）</h2>
    <div class="note">表格列较多，移动端可左右滑动查看。</div>
    <div class="table-wrap">
    <table>
      <thead><tr><th>账户</th><th>年化</th><th>夏普</th><th>最大回撤</th><th>月胜率(正)</th>
      <th>月胜率(跑赢)</th><th>平均月收益</th><th>平均月超额</th><th>IR(月)</th>
      <th>年化总换手</th><th>总收益</th></tr></thead>
      <tbody>
      {_summary_table_rows(data)}
      </tbody>
    </table>
    </div>
  </section>

  <section>
    <h2>净值走势（归一到首日 = 1）</h2>
    <div class="imgbox"><img src="data:image/png;base64,{pngs['nav_top3'][1]}" alt="top3 账户净值曲线"></div>
    <div class="imgbox"><img src="data:image/png;base64,{pngs['nav_top5'][1]}" alt="top5 账户净值曲线"></div>
    <div class="imgbox"><img src="data:image/png;base64,{pngs['monthly_excess'][1]}" alt="月度超额热力图"></div>
  </section>

  <section>
    <h2>逐月账户收益与基准对照</h2>
    <div class="note">表格列较多，移动端可左右滑动查看。</div>
    <details open>
      <summary>展开 / 收起逐月明细（{len(data['monthly'])} 行）</summary>
      <div class="table-wrap">
      <table>
        <thead><tr><th>账户</th><th>月份</th><th>账户月收益</th><th>基准月收益</th><th>月超额</th></tr></thead>
        <tbody>
        {_monthly_long_rows(data)}
        </tbody>
      </table>
      </div>
    </details>
  </section>

  <section>
    <h2>持仓 / 交易证据（最近 1–2 个月）</h2>
    <div class="note">费用口径：sleeve 内部按 step 再平衡的股票级换手费 <b>已含在 sleeve 日收益</b> 内；账户层只在月初调仓时按成交额单边 fee_bp 另计一次调仓费，<b>两层费用不重复计</b>。下表为账户层月初调仓汇总。</div>
    <div class="table-wrap">
    <table>
      <thead><tr><th>账户</th><th>月份</th><th>买入笔数</th><th>剔除笔数</th><th>再平衡笔数</th><th>账户调仓成本</th></tr></thead>
      <tbody>
      {_trades_rows_html(agg)}
      </tbody>
    </table>
    </div>
    <div class="note" style="margin-top:14px">sleeve 股票持仓 / 内部换手示例（最新一期，最多 {len(samp)} 行）：</div>
    <div class="table-wrap">
    <table>
      <thead><tr><th>账户</th><th>再平衡日</th><th>持仓股票</th><th>sleeve 换手</th><th>sleeve 收益</th><th>账户权重</th><th>sleeve 因子集</th></tr></thead>
      <tbody>
      {_rebal_rows_html(samp)}
      </tbody>
    </table>
    </div>
  </section>

  <section>
    <h2>方法与边界</h2>
    <ul>
      <li><b>sleeve 账户模型</b>：每个账户对应一个排序类，月初按该类 topN 选组合，N 个 sleeve 之间资金等权分配；每个 sleeve 用组合实测在评估期内连续运行。</li>
      <li><b>月初等权调仓</b>：账户月初按 sleeve 当前净值折算份额并调回等权目标；sleeve 在月内按自身 step 连续运行再平衡。</li>
      <li><b>基准</b>：{_esc(BENCH_ID)}（cs_sign10 十股篮子），<b>不是</b>上一轮全池等权基准；首日建仓计 10bp，之后不主动月调仓。</li>
      <li><b>选样与重算</b>：{_esc(provenance)}</li>
      <li><b>费用口径</b>：sleeve 内部按 step 再平衡的股票级单边换手费已含在 sleeve 日收益；账户层月初调仓按成交额单边 fee_bp 另计一次，两层费用不重复计。</li>
      <li><b>无未来函数</b>：选样面板截止 ≤ 选样日 as_of；sleeve 有效收益日期不晚于评估终点；月度窗口为 (as_of, eval_end]，t+1 起算。</li>
      <li><b>数据隔离</b>：报告只读 <code>data/virtual_eval/&lt;run_id&gt;/</code>，只写 <code>reports/virtual_eval/&lt;run_id&gt;/</code>，不触碰其他研究目录。</li>
      <li><b>与 smoke 对照</b>：另有 3 个月 fresh quick smoke 为独立端到端验证，预算低、样本短，结果不能外推；本报告数字仅对应本轮窗口。</li>
      <li><b>边界</b>：探索性研究，多重比较未做校正；标的池 27 只、样本月份有限；结果仅描述本轮窗口，不外推长期，<b>不构成投资建议</b>。</li>
    </ul>
  </section>

  <section>
    <h2>附录 A · 文件清单与绝对路径</h2>
    <div class="table-wrap">
    <table>
      <thead><tr><th>文件（相对 run 目录）</th><th>绝对路径</th><th>字节</th></tr></thead>
      <tbody>{inv_rows}</tbody>
    </table>
    </div>
  </section>

  <section>
    <h2>附录 B · 指纹摘要</h2>
    {_appendix_fingerprint(data)}
  </section>

  <section>
    <h2>附录 C · 账户定义（最新一期 sleeve）</h2>
    {_appendix_defs_html(defs)}
  </section>

  <section>
    <h2>附录 D · 指标公式</h2>
    <ul>
      <li>总收益 = 期末净值 / 期初净值 − 1</li>
      <li>年化收益 = (1 + 总收益)^(252 / 有效交易日数) − 1</li>
      <li>夏普 = 日均收益 / 日收益标准差(ddof=1) × √252</li>
      <li>最大回撤 = min(累计净值 / 历史峰值 − 1)</li>
      <li>月胜率(正) = 月收益 &gt; 0 的月数 / 总月数；月胜率(跑赢) = 月收益 &gt; 基准月收益的月数 / 总月数</li>
      <li>月超额 = 账户月收益 − 基准月收益；平均月超额 = 月超额算术平均</li>
      <li>IR(月) = 月均超额 / 月超额标准差(ddof=1) × √12</li>
      <li>年化总换手 = (账户层单边月均换手 + sleeve 内部月均换手) × 12</li>
    </ul>
  </section>

  <div class="foot">本报告由 virtual_eval_report 自动生成；版本 {_esc(release)} · 生成时间 {_esc(generated_at)}；数字全部来自 run 目录下的 CSV / JSON，未手工填写。研究产物，不构成投资建议。</div>
</div>
</body>
</html>"""
    return html_doc


def _assert_self_contained(html_doc: str) -> None:
    if re.search(r"<script\s+src", html_doc, re.I):
        raise report_error("HTML 含外部 <script src>")
    if re.search(r"<link\s+href", html_doc, re.I):
        raise report_error("HTML 含外部 <link href>")
    if re.search(r"https?://", html_doc):
        raise report_error("HTML 含外部 URL（http/https）")
    for m in re.finditer(r"<img[^>]+src=\"([^\"]*)\"", html_doc):
        if not m.group(1).startswith("data:image/"):
            raise report_error(f"图片非 base64 内嵌：{m.group(1)[:40]}")
    n_svg = len(re.findall(r"<svg", html_doc, re.I))
    if n_svg > 2:
        raise report_error(f"内联 SVG 数量 {n_svg} 超过 2 个")


# ---------- Markdown 渲染 ----------

def _render_md(data: dict, generated_at: str) -> str:
    man = data["manifest"]
    release = _read_release_version()
    concl = _conclusion(data)
    smap = _summary_map(data)
    prm = man.get("params") or {}
    src = man.get("selection_source") or {}
    ver_base = str(man.get("version") or "unknown")
    ver_text = f"研究数据基线 {ver_base}，发布 {release}" if ver_base != release else f"版本 {release}"
    grid = man.get("grid") or []
    span = f"{grid[0]['as_of']} → {grid[-1]['eval_end']}" if grid else "—"

    L: list[str] = []
    L.append(f"# 虚拟实盘实战评估报告 · {man['run_id']}")
    L.append("")
    L.append(f"> 状态：{man.get('status')} · 生成时间 {generated_at} · 契约 {man.get('contract_version', '—')} · {ver_text}")
    L.append(f"> 评估区间：{span}；预算 {prm.get('budget', '—')}；选样来源：{src.get('mode')}"
             f"{('；源路径 ' + str(src.get('source'))) if src.get('source') else ''}")
    L.append("")

    b = concl["bench"]
    half_n = concl["n_months"] // 2
    L.append("## 核心结论")
    L.append("")
    L.append(f"- 基准 {BENCH_ID}：年化 {_fmt_pct(b['annual'])}，夏普 {_fmt_num(b['sharpe'])}，"
             f"最大回撤 {_fmt_pct(b['maxdd'])}。")
    L.append(f"- 策略最优（按年化）：**{concl['best']['account']}**，年化 {_fmt_pct(concl['best']['annual'])}，"
             f"夏普 {_fmt_num(concl['best']['sharpe'])}。")
    L.append(f"- 策略最弱（按年化）：**{concl['worst']['account']}**，年化 {_fmt_pct(concl['worst']['annual'])}，"
             f"夏普 {_fmt_num(concl['worst']['sharpe'])}。")
    L.append(f"- 月均超额为正：{concl['n_excess_pos']}/{concl['n_strategy']}；"
             f"跑赢基准 >{half_n}/{concl['n_months']}：{concl['n_beat_half']} / {concl['n_strategy']}"
             f"（{concl['n_eq_half']} 个账户恰 {half_n}/{concl['n_months']}，按半数计）。")
    L.append("")
    L.append("> 仅陈述本轮数据，不宣称策略实盘有效或无效；探索性研究，多重比较未校正，"
             "样本月份有限，不构成投资建议。")
    L.append("")

    L.append("## 账户总表")
    L.append("")
    L.append("> 表格列较多，移动端可左右滑动查看。")
    L.append("")
    L.append("| 账户 | 年化 | 夏普 | 最大回撤 | 月胜率(正) | 月胜率(跑赢) | 平均月收益 | 平均月超额 | IR(月) | 年化总换手 | 总收益 |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for acc in man["accounts"]:
        r = smap[acc]
        n = int(r["n_months"])
        L.append(
            f"| {acc} | {_fmt_pct(r['annual'])} | {_fmt_num(r['sharpe'])} | {_fmt_pct(r['maxdd'])} | "
            f"{int(r['win_month_pos'])}/{n} | {int(r['win_month_beat'])}/{n} | "
            f"{_fmt_pp(r['mean_monthly_ret'])} | {_fmt_pp(r['mean_monthly_excess'])} | "
            f"{_fmt_num(r['ir_monthly'])} | {_fmt_num(r.get('turnover_total_annual'))}× | "
            f"{_fmt_pct(r['total_return'])} |")
    L.append("")

    L.append("## 逐月收益对照")
    L.append("")
    L.append("> 表格列较多，移动端可左右滑动查看。")
    L.append("")
    L.append("| 账户 | 月份 | 账户月收益 | 基准月收益 | 月超额 |")
    L.append("|---|---|---:|---:|---:|")
    order = {a: i for i, a in enumerate(man["accounts"])}
    m = data["monthly"].copy()
    m["ord"] = m["account"].map(order)
    m = m.sort_values(["ord", "month"])
    for _, r in m.iterrows():
        L.append(f"| {r['account']} | {r['month']} | {_fmt_pct(r['ret'])} | "
                 f"{_fmt_pct(r['bench_ret'])} | {_fmt_pp(r['excess'])} |")
    L.append("")

    agg = _trades_agg(data)
    L.append("## 账户调仓汇总（最近 1–2 个月）")
    L.append("")
    if len(agg):
        L.append("| 账户 | 月份 | 买入 | 剔除 | 再平衡 | 调仓成本 |")
        L.append("|---|---|---:|---:|---:|---:|")
        for _, r in agg.iterrows():
            L.append(f"| {r['account']} | {r['month']} | {int(r['buy'])} | {int(r['drop'])} | "
                     f"{int(r['rebalance'])} | {_fmt_num(r['cost'], 5)} |")
    else:
        L.append("无账户调仓记录。")
    L.append("")
    L.append("> sleeve 内部再平衡费用已含在日收益；账户层另计月初调仓费，两层不重复计费。")
    L.append("")

    provenance = _provenance(data)
    L.append("## 方法与边界")
    L.append("")
    L.append("- sleeve 账户模型：月初按类别 topN 选组合，N 个 sleeve 之间资金等权分配，sleeve 在评估期连续运行。")
    L.append("- 月初等权调仓；sleeve 月内按自身 step 再平衡。")
    L.append(f"- 基准 {BENCH_ID}（cs_sign10 十股篮子），不是上一轮全池等权基准；首日建仓 10bp 后不主动月调仓。")
    L.append(f"- 选样与重算：{provenance}")
    L.append("- 费用口径：sleeve 内部 step 再平衡的股票级单边换手费已含在日收益；账户月初调仓按成交额单边 fee_bp 另计，两层不重复计。")
    L.append("- 无未来函数：选样面板截止 ≤ as_of；收益窗口 (as_of, eval_end]，t+1 起算。")
    L.append("- 数据隔离：只读 run 目录，只写 reports/virtual_eval/<run_id>/。")
    L.append("- 与 smoke 对照：另有 3 个月 fresh quick smoke 为独立端到端验证，预算低、样本短，结果不能外推；本报告数字仅对应本轮窗口。")
    L.append("- 探索性研究：多重比较未校正，27 只标的、样本月份有限，不外推长期，不构成投资建议。")
    L.append("")

    pf = man.get("panel_fingerprint") or {}
    L.append("## 附录 · 指纹摘要")
    L.append("")
    L.append(f"- 面板：{pf.get('n_symbols', '—')} 只 × {pf.get('n_days', '—')} 日 × "
             f"{pf.get('n_factors', '—')} 因子；窗口终点 {pf.get('window_end', '—')}")
    L.append(f"- close_sha256：`{pf.get('close_sha256', '—')}`")
    L.append(f"- xz_sha256：`{pf.get('xz_sha256', '—')}`")
    L.append("")
    L.append("## 附录 · 指标公式")
    L.append("")
    L.append("- 年化 = (1+总收益)^(252/交易日数) − 1；夏普 = 日均收益/日波动 × √252；最大回撤 = min(累计净值/峰值 − 1)。")
    L.append("- 月超额 = 账户月收益 − 基准月收益；IR(月) = 月均超额/月超额标准差 × √12；年化总换手 = (账户+ sleeve 月均单边换手) × 12。")
    L.append("")
    return "\n".join(L)


# ---------- 路径守卫 ----------

def _assert_out_dir(out_dir: Path, run_id: str) -> Path:
    out = Path(out_dir).resolve()
    rep_root = (ROOT / "reports" / "virtual_eval").resolve()
    expected = (rep_root / run_id).resolve()
    if out != expected:
        raise report_error(f"out_dir 必须是 {expected}，收到 {out}")
    parts = [p.lower() for p in out.parts]
    for banned in BANNED_PARTS:
        if any(banned in part for part in parts):
            raise report_error(f"out_dir 命中禁止目录片段 {banned}：{out}")
    data_root = (ROOT / "data").resolve()
    if data_root in out.parents or out == data_root:
        raise report_error(f"out_dir 不得落在 data 目录下：{out}")
    return out


# ---------- 主入口 ----------

def render(run_dir: Path, out_dir: Path) -> dict:
    """渲染 run 报告。返回约定 dict；数据缺失 / 校验失败抛 report_error。"""
    run_dir = Path(run_dir)
    data = _load_inputs(run_dir)
    _validate(data)

    man = data["manifest"]
    run_id = str(man["run_id"])
    if run_id != run_dir.name:
        raise report_error(f"manifest.run_id {run_id} 与目录名 {run_dir.name} 不一致")

    out = _assert_out_dir(Path(out_dir), run_id)
    out.mkdir(parents=True, exist_ok=True)

    # 图表：PNG 落盘 + base64 内嵌
    pngs: dict[str, tuple[bytes, str]] = {}
    pngs["nav_top3"] = _nav_chart(data, "_top3", "top3 策略账户净值 vs 基准")
    pngs["nav_top5"] = _nav_chart(data, "_top5", "top5 策略账户净值 vs 基准")
    pngs["monthly_excess"] = _excess_heatmap(data)

    generated_at = datetime.now().isoformat(timespec="seconds")
    html_doc = _render_html(run_dir, data, pngs, generated_at)
    _assert_self_contained(html_doc)
    md_doc = _render_md(data, generated_at)

    # 落盘（先写临时文件再替换，避免半成品）
    def _write(name: str, text: str | bytes) -> Path:
        target = out / name
        tmp = target.with_suffix(target.suffix + ".tmp")
        if isinstance(text, bytes):
            tmp.write_bytes(text)
        else:
            tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, target)
        return target

    html_path = _write("report.html", html_doc)
    md_path = _write("report.md", md_doc)
    png_paths: list[str] = []
    for key, (raw, _b64) in pngs.items():
        png_paths.append(str(_write(f"{key}.png", raw)))

    return {
        "html": str(html_path),
        "md": str(md_path),
        "png": png_paths,
        "run_id": run_id,
        "accounts": list(man["accounts"]),
    }


if __name__ == "__main__":
    # 直接调试：python -m us_stock_predictor.virtual_eval_report <run_id>
    import sys

    rid = sys.argv[1] if len(sys.argv) > 1 else ""
    run_dir = ROOT / "data" / "virtual_eval" / rid
    out_dir = ROOT / "reports" / "virtual_eval" / rid
    res = render(run_dir, out_dir)
    print(json.dumps(res, ensure_ascii=False, indent=2))
