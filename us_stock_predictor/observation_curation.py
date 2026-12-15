"""观察库 A/B 晋级项的去重、风格归类与每风格上限。

只处理“观察库自动评级”里晋升到候选库的新增项，不动 53 项人工基线：
1. 与候选库已有因子对比：同序列（如候选库已有 a360_close_46，则本批 a360_close_28/30/33
   不再加入）、以及 |相关系数| >= 0.95 的近重复（对比对象含 53 基线 + 已晋级项）；
2. 本批内部再按同序列、|r|>=0.95 近重复去重，保留评分更高的一只；
3. 按风格归类，候选库总风格数（基线 + 已晋级 + 新增）每类上限 30；
4. 输出 `data/observation_taxonomy/<wid>_curated.json` 供候选库读取。

C 级不进候选，仍留在观察库；D/E 也不动。这里只改候选展示集，不改写 2008 条原始评级档案。
"""
from __future__ import annotations

from .env import app_root

import argparse
import json
import os
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = app_root()
STORE = ROOT / "data" / "observation_taxonomy"
LEGACY_ROOT = Path(os.environ.get("GUSHI_LEGACY_ROOT") or (ROOT / "_legacy"))

STYLE_CAP = 30
STYLE_ORDER = ("趋势", "量价", "反转", "形态", "区间", "摆动", "波动",
               "量能", "风险", "动量", "价格水平", "其他")
CHINESE_STYLES = set(STYLE_ORDER)
STYLE_BY_FAMILY = {
    "trend": "趋势", "trend_speed": "趋势", "reversal": "反转", "distribution": "反转",
    "path": "区间", "path_timing": "区间", "path_shape": "形态",
    "price_volume": "量价", "volume_divergence": "量价", "energy": "量价",
    "oscillator": "摆动", "momentum": "动量", "candle_geometry": "形态",
    "cross_section": "风险", "alpha101": "反转", "alpha360": "价格水平",
    "relative_position": "波动", "channel": "趋势", "gtja191": "量价",
}
SERIES_RE = re.compile(r"^(a360|path|dist|qlib158|ch|ma|cg|vp|xa|lib)_([a-z0-9]+?)(?:_\d+)?$")
CORR_MIN = 0.95
CORR_MIN_PERIODS = 15000


def _now() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _read(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def load(wid: str) -> dict | None:
    return _read(STORE / f"{wid}_curated.json")


def _style_of(row: dict) -> str:
    raw = str(row.get("风格") or "")
    fid = str(row.get("id") or "")
    fam = str(row.get("家族") or raw)
    if raw in CHINESE_STYLES:
        return raw
    if fid.startswith("a360_"):
        return "价格水平"
    if fid.startswith("path_"):
        return "形态" if fid.startswith("path_shape") else "区间"
    if fid.startswith("dist_"):
        return "反转"
    if fid.startswith("ch_"):
        if any(k in fid for k in ("width", "sqz", "boll", "kelt")):
            return "波动"
        return "趋势"
    if fid.startswith(("ma_", "cg_")):
        return "趋势"
    if fid.startswith(("vp_", "volume_")):
        return "量价"
    if fid.startswith("xa_"):
        return "动量" if "relmom" in fid else "风险"
    if fid.startswith("qlib158_"):
        metric = fid[len("qlib158_"):]
        if metric.startswith("beta") or metric.startswith("rsqr"):
            return "风险"
        if metric.startswith(("vstd", "std", "vol")):
            return "波动"
        if metric.startswith("roc"):
            return "反转"
        if metric.startswith(("sumn", "sump")):
            return "量价"
        if metric.startswith("klen"):
            return "形态"
        if metric.startswith("ma"):
            return "趋势"
        return "区间"
    if fid.startswith("lib_"):
        if any(k in fid for k in ("adxr", "aroon", "kst", "tsi")):
            return "趋势"
        return "摆动"
    if fid.startswith("gtja191_"):
        return "量价"
    if fid.startswith("alpha101_"):
        return "反转"
    return STYLE_BY_FAMILY.get(fam, raw if raw in CHINESE_STYLES else "其他")


def series_key(fid: str) -> str | None:
    """同一公式只差窗口的归为一组；gtja191/alpha101 的编号是不同公式，不合并。"""
    if fid.startswith(("gtja191_", "alpha101_")):
        return None
    m = SERIES_RE.match(fid)
    if not m:
        return None
    return f"{m.group(1)}_{m.group(2)}"


def _quality(row: dict) -> tuple:
    return (
        0 if str(row.get("原评级") or "") == "A" else 1,
        -abs(float(row.get("IC中性") or 0)),
        -float(row.get("t中性") or 0),
        -float(row.get("分层单调") or 0),
        -float(row.get("分段一致") or 0),
        -float(row.get("覆盖") or 0),
    )


def _base_rows() -> list[dict]:
    from . import factor_retest
    return list(factor_retest.base_payload().get("factors", []))


def _matrix(ids: list[str], syms: list[str]) -> tuple[list[str], object] | None:
    """读取去重项的因子值，返回二维相关矩阵；缺研究值时返回 None，不阻断系列去重。"""
    try:
        import numpy as np
        import pandas as pd
        from . import factor_catalog
    except Exception:
        return None
    cat = factor_catalog.factors()
    arrs, good = [], []
    for fid in ids:
        raw = str((cat.get(fid) or {}).get("values") or "")
        path = Path(raw) if raw else None
        if path is not None and not path.is_absolute():
            path = LEGACY_ROOT / path
        if path is None or not path.exists():
            continue
        try:
            z = np.load(path, allow_pickle=True)
            x = np.asarray(z["X"], float)
            w = [str(v) for v in z["watch"]]
            cols = [w.index(s) for s in syms]
            arrs.append(x[:, cols].reshape(-1))
            good.append(fid)
        except Exception:
            continue
    if len(arrs) < 2:
        return None
    mat = np.vstack(arrs).T
    corr = pd.DataFrame(mat).corr(min_periods=CORR_MIN_PERIODS).to_numpy().copy()
    np.fill_diagonal(corr, 0.0)
    return good, corr


def _corr_dedupe(rows: list[dict], syms: list[str],
                ref_ids: list[str] | None = None) -> tuple[list[dict], list[dict]]:
    """本批内部 + 与候选库已有因子（ref_ids）做 |r|>=0.95 近重复去重。

    ref_ids 视为已保留的锚点：本批新项与任一锚点 |r|>=CORR_MIN 即丢弃
    （阶段记「相关性（候选库）」），避免高相关因子重复进入候选库。
    """
    refs = [str(r) for r in (ref_ids or []) if str(r)]
    all_ids = list(dict.fromkeys(refs + [r["id"] for r in rows]))
    mat = _matrix(all_ids, syms)
    if mat is None:
        return rows, []
    ids, corr = mat
    order = sorted(rows, key=_quality)
    kept, dropped = [], []
    kept_ids = [fid for fid in refs if fid in ids]   # 已有候选库因子 = 锚点
    for r in order:
        hit = None
        if r["id"] in ids:
            i = ids.index(r["id"])
            for k in kept_ids:
                v = abs(float(corr[i, ids.index(k)]))
                if v >= CORR_MIN:
                    hit = (k, v)
                    break
        if hit:
            dropped.append({
                "id": r["id"], "风格": r.get("风格"), "原评级": r.get("原评级"),
                "阶段": "相关性（候选库）",
                "原因": f"与候选库已有 {hit[0]} 近重复 |r|={hit[1]:.3f}",
                "保留": hit[0], "相关系数": round(float(hit[1]), 4),
            })
        else:
            kept.append(r)
            if r["id"] in ids:
                kept_ids.append(r["id"])
    return kept, dropped


def curate(wid: str, write: bool = True) -> dict:
    from . import factor_observation
    from . import factor_silence
    obs = factor_observation.load(wid)
    if not obs:
        raise FileNotFoundError(f"缺少观察库评级：{STORE / (wid + '.json')}")
    base = _base_rows()
    base_ids = {str(f.get("id")) for f in base if f.get("id")}
    paused = factor_silence.paused_ids(wid)
    syms = [str(s) for s in (obs.get("symbol_list") or [])]
    raw = []
    for row in obs.get("factors", []):
        if row.get("id") in base_ids:
            continue
        if row.get("id") in paused:      # 暂停/退回观察库的因子不晋级，留在观察库
            continue
        if row.get("状态") != "已测" or str(row.get("原评级") or "") not in ("A", "B"):
            continue
        r = dict(row)
        r["原风格"] = str(r.get("风格") or "")
        r["风格"] = _style_of(r)
        r["晋级状态"] = "待去重"
        raw.append(r)
    style_before = Counter(r["风格"] for r in raw)

    # 0) 候选库已有因子 = 查重锚点：53 基线 + 已晋级项（全部保留为锚点）。
    #    已晋级项若本轮仍为 A/B，直接保持晋级（受保护，不被重测静默移除），
    #    其余新晋级项与全部锚点查重（同序列 + |r|>=0.95），重复的留观察库。
    prev = load(wid) or {}
    prev_kept = [str(f) for f in (prev.get("kept_ids") or []) if str(f)]
    raw_ids = {r["id"] for r in raw}
    protected_ids = {f for f in prev_kept if f in raw_ids}
    anchor_ids = [f for f in dict.fromkeys(sorted(base_ids) + prev_kept)]
    ref_series = {series_key(fid) for fid in anchor_ids}
    protected_rows = [r for r in raw if r["id"] in protected_ids]
    for r in protected_rows:
        r["晋级状态"] = "已晋级保持"
    candidates = [r for r in raw if r["id"] not in protected_ids]

    # 1) 同序列窗口去重（先与候选库已有同系列对比，再组内比；已晋级项不参与）
    groups = defaultdict(list)
    for r in candidates:
        groups[series_key(r["id"]) or f"single:{r['id']}"].append(r)
    series_kept, dropped = [], []
    for key, rows in groups.items():
        if key in ref_series:
            for r in rows:
                dropped.append({
                    "id": r["id"], "风格": r["风格"], "原评级": r.get("原评级"),
                    "阶段": "同序列（候选库）",
                    "原因": f"候选库已有同系列 {key}，不重复加入",
                    "保留": key, "相关系数": None,
                })
            continue
        best = min(rows, key=_quality)
        series_kept.append(best)
        for r in rows:
            if r is best:
                continue
            dropped.append({
                "id": r["id"], "风格": r["风格"], "原评级": r.get("原评级"),
                "阶段": "同序列", "原因": f"同序列 {key} 的窗口重复，保留 {best['id']}",
                "保留": best["id"], "相关系数": None,
            })

    # 2) 近重复相关去重（本批候选 + 与候选库已有因子；已晋级项不参与对比也不被剔除）
    corr_kept, corr_dropped = _corr_dedupe(series_kept, syms, ref_ids=anchor_ids)
    dropped.extend(corr_dropped)

    # 3) 风格上限：候选库总量（53 基线 + 已晋级 + 新增）每类不超过 30
    base_counts = Counter(str(f.get("风格") or "其他") for f in base)
    for fid, st in (prev.get("styles_by_id") or {}).items():
        if str(fid) not in base_ids:
            base_counts[str(st or "其他")] += 1
    by_style = defaultdict(list)
    for r in corr_kept:
        by_style[r["风格"]].append(r)
    final, cap_dropped = [], []
    for style, rows in by_style.items():
        cap = max(0, STYLE_CAP - int(base_counts.get(style, 0)))
        rows.sort(key=_quality)
        final.extend(rows[:cap])
        for r in rows[cap:]:
            cap_dropped.append({
                "id": r["id"], "风格": style, "原评级": r.get("原评级"),
                "阶段": "风格上限", "原因": f"风格 {style} 超过 {STYLE_CAP} 条，保留评分更高项",
                "保留": None, "相关系数": None,
            })
    dropped.extend(cap_dropped)

    for r in final:
        r["晋级状态"] = "已去重"
        r["风格上限"] = STYLE_CAP
    final.extend(protected_rows)
    for r in protected_rows:
        r["风格上限"] = STYLE_CAP
    final.sort(key=lambda r: (
        STYLE_ORDER.index(r["风格"]) if r["风格"] in STYLE_ORDER else len(STYLE_ORDER),
        0 if str(r.get("原评级")) == "A" else 1,
        -abs(float(r.get("IC中性") or 0)),
    ))
    style_after = Counter(r["风格"] for r in final)
    style_info = {}
    for style in sorted(set(base_counts) | set(style_before) | set(style_after),
                        key=lambda s: STYLE_ORDER.index(s) if s in STYLE_ORDER else 99):
        style_info[style] = {
            "baseline": int(base_counts.get(style, 0)),
            "new_before": int(style_before.get(style, 0)),
            "new_after": int(style_after.get(style, 0)),
            "total": int(base_counts.get(style, 0)) + int(style_after.get(style, 0)),
            "cap": STYLE_CAP,
        }

    doc = {
        "updated": _now(),
        "workbench": wid,
        "source_updated": str(obs.get("updated") or ""),
        "source": str(STORE / f"{wid}.json"),
        "catalog_count": int(obs.get("catalog_count") or len(obs.get("factors", []))),
        "raw_promoted": len(raw),
        "kept": len(final),
        "dropped": len(dropped),
        "style_cap": STYLE_CAP,
        "policy": "已晋级项保持晋级（重测不被静默移除）；新晋级项先与候选库已有因子"
                   "（53 基线 + 已晋级）查重：同系列不重复加入、|r|>=0.95 近重复剔除；"
                   "本批内部再按同序列、|r|>=0.95 去重；按风格归类，候选库总量每风格<=30；"
                   "C/D/E不动；静默库中（晋级询问选不加入、放回观察库）的观察因子不晋级",
        "corr_dropped": len(corr_dropped),
        "dropped_vs_candidate": sum(1 for d in dropped if "候选库" in str(d.get("阶段") or "")),
        "styles": style_info,
        "styles_by_id": {r["id"]: r["风格"] for r in final},
        "kept_ids": [r["id"] for r in final],
        "kept_rows": [{
            "id": r["id"], "中文名": r.get("中文名"), "风格": r["风格"],
            "原评级": r.get("原评级"), "IC中性": r.get("IC中性"),
            "t中性": r.get("t中性"), "分层单调": r.get("分层单调"),
            "分段一致": r.get("分段一致"), "覆盖": r.get("覆盖"),
            "可执行": r.get("可执行"), "执行状态": r.get("执行状态"),
        } for r in final],
        "dropped_rows": dropped,
    }
    if write:
        save(wid, doc)
    return doc


def save(wid: str, doc: dict) -> Path:
    STORE.mkdir(parents=True, exist_ok=True)
    path = STORE / f"{wid}_curated.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="观察库晋级项去重与风格归类")
    ap.add_argument("--workbench", default="wb1", help="工作台 ID")
    ap.add_argument("--no-write", action="store_true", help="只打印摘要，不写文件")
    args = ap.parse_args(argv)
    doc = curate(args.workbench, write=not args.no_write)
    print(f"晋级去重完成：{args.workbench} · {doc['raw_promoted']} -> {doc['kept']} · "
          f"去掉 {doc['dropped']}（同序列+相关性+风格上限）")
    for s, v in doc["styles"].items():
        print(f"{s}: 基线{v['baseline']} + 新增{v['new_after']} = {v['total']}（上限{v['cap']}）")
    print(f"STORE={STORE / (args.workbench + '_curated.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
