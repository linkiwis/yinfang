"""候选执行层数值对齐检查（研究值当 oracle，不参与生产计算）。

用途：
- 在 2026-11-15 的 33 标的 / 964 天冻结面板上，逐项比较候选运行时与研究值；
- 生成 JSON + Markdown 报告，列出每项覆盖率、最大相对误差和异常单元格；
- 只做验证，不修改候选库、不改评级、不覆盖研究值。
"""
from __future__ import annotations

from .env import app_root

import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import corporate_actions as ca
from . import datastore
from . import factor_candidate_runtime as runtime
from . import factor_catalog

ROOT = app_root()
LEGACY_ROOT = Path(os.environ.get("GUSHI_LEGACY_ROOT") or (ROOT / "_legacy"))
PANEL = LEGACY_ROOT / "research" / "results" / "20261115_pool33" / "panel.npz"
REPORTS = ROOT / "reports"

REL_TOL = 5e-4
MAX_OUTLIER_FRACTION = 0.005


def _panel(dates: pd.DatetimeIndex, watch: list[str]):
    fields = ("open", "high", "low", "close", "volume", "amount")
    panel = {k: np.full((len(dates), len(watch)), np.nan) for k in fields}
    for j, sym in enumerate(watch):
        raw = datastore.load_kline(sym)
        if raw is None or raw.empty:
            continue
        adj = ca.apply_adjustments(raw.copy(), sym)
        adj["date"] = pd.to_datetime(adj["date"])
        frame = adj.set_index("date").reindex(dates)
        for key in panel:
            panel[key][:, j] = frame[key].to_numpy(float)
    return panel


def _values(fid: str, watch: list[str]):
    """研究值文件按 watch 代码对列；文件不存在返回 None。"""
    meta = factor_catalog.factors().get(fid) or {}
    raw = str(meta.get("values") or "").strip()
    if not raw:
        return None, "catalog 无 values"
    path = Path(raw)
    if not path.is_absolute():
        path = LEGACY_ROOT / raw
    if not path.is_file():
        return None, "研究值文件缺失"
    z = np.load(path, allow_pickle=True)
    x = np.asarray(z["X"], float)
    source_watch = [str(s) for s in z["watch"]] if "watch" in z.files else watch
    missing = [s for s in watch if s not in source_watch]
    if missing:
        return None, "研究值缺少标的：" + "、".join(missing[:5])
    order = [source_watch.index(s) for s in watch]
    return x[:, order], ""


def _compare(fid: str, panel, ref):
    got = runtime._compute(panel, fid).astype(float)
    both = np.isfinite(got) & np.isfinite(ref)
    only_got = np.isfinite(got) & ~np.isfinite(ref)
    only_ref = ~np.isfinite(got) & np.isfinite(ref)
    if int(both.sum()) == 0:
        return {"状态": "无法比较", "共同有效格": 0, "研究独有格": int(only_ref.sum()),
                "运行时独有格": int(only_got.sum()), "最大相对误差": None,
                "异常格数": 0, "异常格占比": None, "异常位置": []}
    diff = np.abs(got[both] - ref[both])
    scale = np.maximum(np.abs(ref[both]), np.nanmedian(np.abs(ref[both])))
    denom = np.where(scale > 0, scale, 1.0)
    rel = np.where(diff == 0, 0.0, diff / denom)
    bad = rel > REL_TOL
    rows, cols = np.where(both)
    bad_positions = []
    for k in np.where(bad)[0][:20]:
        r, c = int(rows[k]), int(cols[k])
        bad_positions.append({"日期": str(PANEL_DATES[r].date()), "标的": PANEL_WATCH[c],
                              "运行时": float(got[r, c]), "研究值": float(ref[r, c]),
                              "相对误差": float(rel[k])})
    fraction = float(bad.sum()) / max(1, int(both.sum()))
    max_rel = float(rel.max())
    if int(only_ref.sum()) > 0.02 * max(1, int(both.sum())):
        status = "覆盖不足"
    elif fraction <= MAX_OUTLIER_FRACTION and max_rel <= 0.01:
        status = "对齐"
    elif fraction <= MAX_OUTLIER_FRACTION:
        status = "对齐（含历史修订）"
    else:
        status = "需复核"
    return {"状态": status, "共同有效格": int(both.sum()), "研究独有格": int(only_ref.sum()),
            "运行时独有格": int(only_got.sum()), "最大相对误差": max_rel,
            "异常格数": int(bad.sum()), "异常格占比": fraction, "异常位置": bad_positions}


def run() -> dict:
    global PANEL_DATES, PANEL_WATCH
    panel_npz = np.load(PANEL, allow_pickle=True)
    dates = pd.DatetimeIndex(panel_npz["dates"])
    watch = [str(s) for s in panel_npz["watch"]]
    PANEL_DATES, PANEL_WATCH = dates, watch
    panel = _panel(dates, watch)
    rows = []
    for fid in runtime.IDS:
        ref, reason = _values(fid, watch)
        if ref is None:
            rows.append({"id": fid, "状态": "研究值缺失", "原因": reason})
            continue
        row = {"id": fid, **_compare(fid, panel, ref)}
        rows.append(row)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    REPORTS.mkdir(parents=True, exist_ok=True)
    payload = {"schema": 1, "generated": datetime.now().isoformat(timespec="seconds"),
               "panel": str(PANEL), "start": str(dates[0].date()), "end": str(dates[-1].date()),
               "symbols": len(watch), "factors": len(rows), "rows": rows}
    (REPORTS / f"candidate_runtime_{stamp}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# 候选执行层数值对齐", "",
             f"- 面板：{PANEL}", f"- 区间：{dates[0].date()} ~ {dates[-1].date()}，{len(watch)} 只",
             f"- 候选项：{len(rows)}；对齐阈值：相对误差 ≤ {REL_TOL:.0e}，异常格占比 ≤ {MAX_OUTLIER_FRACTION:.2%}", "",
             "| 因子 | 状态 | 共同有效 | 研究独有 | 运行时独有 | 最大相对误差 | 异常格 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        if row["状态"] == "研究值缺失":
            lines.append(f"| {row['id']} | 研究值缺失 | - | - | - | - | - |")
            continue
        max_rel = "-" if row["最大相对误差"] is None else f"{row['最大相对误差']:.3g}"
        frac = "-" if row["异常格占比"] is None else f"{row['异常格占比']:.3%}"
        lines.append(f"| {row['id']} | {row['状态']} | {row['共同有效格']} | {row['研究独有格']} | "
                     f"{row['运行时独有格']} | {max_rel} | {row['异常格数']}（{frac}） |")
    (REPORTS / f"candidate_runtime_{stamp}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return payload


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="factor-candidate-check", description="候选执行层与研究值逐项对齐")
    ap.parse_args(argv)
    payload = run()
    status = {}
    for row in payload["rows"]:
        status[row["状态"]] = status.get(row["状态"], 0) + 1
    print(f"{payload['factors']} 项；{status}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
