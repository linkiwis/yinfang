"""观察库全量因子在指定工作台上的实测评级。

口径与 `factor_retest.compute` 一致：
- 同一工作台标的池、同一日期轴、20 日主预测期；
- 逐日 MAD 3 倍截尾 + z-score；
- 行业哑变量 + 成交额对数代理中性化；
- RankIC、五分层单调、四段稳定性、覆盖；
- 终评 A/B/C/D/E 使用 `factor_pipeline.grade` 的同一阈值。

数据来源：
- 2000 条观察库因子的 `values_current33.npz` 来自旧研究库
  `旧研究库(legacy)/research/...`，按工作台标的子集重排；
- OLD1~OLD8 用当前工作台面板的 8 个原因子；
- 行情/成交额用当前工作台面板，日期与旧研究面板逐日对齐。

结果写 `data/observation_taxonomy/<wid>.json`，不覆盖 `data/factor_taxonomy.json`。
"""
from __future__ import annotations

from .env import app_root

import argparse
import json
import os
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as cfgmod
from . import factor_catalog
from . import factor_observation
from . import factor_registry
from . import factor_retest
from . import workbench
from .cross_section import MIN_XS, forward_return
from .cs_screen import build_full_panel
from .factor_pipeline import (HORIZONS, MAIN_H, SECTOR, _spearman, grade, ic_stats,
                              layer_returns, stable_count, winsor_z)
from .factor_taxonomy import GRADE_MAP

ROOT = app_root()
LEGACY_ROOT = Path(os.environ.get("GUSHI_LEGACY_ROOT") or (ROOT / "_legacy"))
POOL_PANEL = LEGACY_ROOT / "research" / "results" / "20261115_pool33" / "panel.npz"
CHUNK = 200


def _now() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _load_pool():
    if not POOL_PANEL.exists():
        raise FileNotFoundError(f"找不到旧研究面板：{POOL_PANEL}")
    z = np.load(POOL_PANEL, allow_pickle=True)
    return z["dates"], [str(x) for x in z["watch"]], z


def _catalog_rows():
    return list(factor_catalog.factors().items())


def missing_symbols(syms) -> list[str]:
    """工作台标的池里不在旧研究池（20261115_pool33）的标的。

    观察库 2000 条因子值只在旧研究池上计算；含池外标的（如 SPY）时，
    全部研究值因子都会「值缺失」，只剩 OLD1~8 当前面板因子可测。
    """
    _, watch, _ = _load_pool()
    uni = {str(x).upper() for x in watch}
    return [str(s).upper() for s in syms if str(s).upper() not in uni]


def _value_path(row: dict) -> Path | None:
    raw = str(row.get("values") or "").strip()
    if not raw:
        return None
    p = Path(raw)
    if not p.is_absolute():
        p = LEGACY_ROOT / p
    return p


def _factor_values(row: dict, fid: str, watch: list[str], syms: list[str], T: int,
                   panel_x: np.ndarray, panel_ids: list[str]) -> np.ndarray:
    """返回 T×S 因子值；找不到就抛错，不补零。"""
    if fid in {f"OLD{i}" for i in range(1, 9)}:
        if fid not in panel_ids:
            raise KeyError(f"当前面板缺少 {fid}")
        return np.asarray(panel_x[:T, :, panel_ids.index(fid)], float)
    path = _value_path(row)
    if path is None or not path.exists():
        raise FileNotFoundError(f"缺少因子值：{fid} -> {path}")
    z = np.load(path, allow_pickle=True)
    x = np.asarray(z["X"], float)
    w = [str(v) for v in z["watch"]]
    if x.shape[0] != T:
        raise ValueError(f"{fid} 日期长度不一致：{x.shape[0]} != {T}")
    cols = [w.index(s) for s in syms]
    return x[:, cols]


def _rank_corr_batch(v: np.ndarray, y: np.ndarray) -> np.ndarray:
    """v: S×F，y: S；按相同缺失掩码分组做秩相关。"""
    S, F = v.shape
    out = np.full(F, np.nan)
    ok_y = np.isfinite(y)
    if ok_y.sum() < MIN_XS:
        return out
    mask = ok_y[:, None] & np.isfinite(v)
    groups: dict[bytes, list[int]] = {}
    for k in range(F):
        groups.setdefault(mask[:, k].tobytes(), []).append(k)
    for sig, cols in groups.items():
        rows = mask[:, cols[0]]
        if rows.sum() < MIN_XS:
            continue
        r = pd.DataFrame(v[rows][:, cols]).rank(axis=0).to_numpy(float)
        ry = pd.Series(y[rows]).rank().to_numpy(float)
        rc = r - r.mean(axis=0, keepdims=True)
        ryc = ry - ry.mean()
        den = np.sqrt((rc ** 2).sum(axis=0) * (ryc ** 2).sum())
        out[cols] = np.divide(rc.T @ ryc, den, out=np.full(len(cols), np.nan), where=den > 0)
    return out


def _ic_series_fast(xz: np.ndarray, fwd: np.ndarray) -> np.ndarray:
    T, S, F = xz.shape
    ic = np.full((T, F), np.nan)
    for t in range(T):
        ic[t] = _rank_corr_batch(xz[t], fwd[t])
    return ic


def _neutralize_fast(xz: np.ndarray, panel: dict):
    """行业哑变量 + 成交额对数；与 factor_pipeline.neutralize 同口径。"""
    T, S, F = xz.shape
    close, vol = panel["close"], panel["volume"]
    dv = np.log(np.where(close * vol > 0, close * vol, np.nan))
    sectors = sorted({SECTOR.get(s, "OTHER") for s in panel["symbols"]})
    base = np.zeros((S, len(sectors) - 1))
    for j, s in enumerate(panel["symbols"]):
        idx = sectors.index(SECTOR.get(s, "OTHER"))
        if idx > 0:
            base[j, idx - 1] = 1.0
    out = np.full_like(xz, np.nan)
    need = 1 + base.shape[1] + 1 + 3
    for t in range(T):
        d = dv[t]
        if not np.isfinite(d).any():
            continue
        d = np.where(np.isfinite(d), d, np.nanmedian(d))
        dz = (d - d.mean()) / (d.std() + 1e-12)
        design = np.column_stack([np.ones(S), base, dz])
        v = xz[t]
        valid = np.isfinite(v)
        counts = valid.sum(axis=0)
        full = counts == S
        # 全部有效的列一次求解；有缺口的列逐列按有效行回归。
        idx = np.where(full)[0]
        if len(idx):
            block = v[:, idx]
            beta, *_ = np.linalg.lstsq(design, block, rcond=None)
            r = block - design @ beta
            sd = r.std(axis=0)
            for j, k in enumerate(idx):
                if sd[j] > 0:
                    out[t, :, k] = r[:, j] / sd[j]
        for k in np.where((counts >= need) & ~full)[0]:
            m = valid[:, k]
            beta, *_ = np.linalg.lstsq(design[m], v[m, k], rcond=None)
            r = v[m, k] - design[m] @ beta
            sd = r.std()
            if sd > 0:
                out[t, m, k] = r / sd
    return out


def _mono(layers: np.ndarray) -> float:
    diffs = np.diff(layers, axis=1)
    if np.isfinite(diffs).sum() == 0:
        return np.nan
    pos = np.nanmean(np.sign(diffs) > 0)
    return float(max(pos, 1 - pos))


def _style_of(cat: str, name: str) -> str:
    text = f"{cat} {name}".casefold()
    for key, val in (("趋势", "趋势"), ("反转", "反转"), ("摆动", "摆动"), ("波动", "波动"),
                     ("量价", "量价"), ("量能", "量能"), ("形态", "形态"), ("区间", "区间"),
                     ("风险", "风险"), ("质量", "质量"), ("价值", "价值"), ("成长", "成长"),
                     ("动量", "动量"), ("波动率", "波动")):
        if key in text:
            return val
    return str(cat or "其他")


def _row_from_metrics(fid: str, meta: dict, g: str, icn, tn, mono, stable, spread,
                      cov, ic_raw: dict, fwd20: np.ndarray) -> dict:
    style = _style_of(str(meta.get("category") or ""), str(meta.get("name") or ""))
    runnable = bool(factor_registry.is_runnable(fid))
    return {
        "id": fid,
        "中文名": meta.get("name") or fid,
        "风格": style,
        "风格细分": meta.get("category") or "观察库",
        "家族": meta.get("category") or "观察库",
        "窗口": None,
        "窗口档": "待核",
        "计算类型": "研究值",
        "数据依赖": "研究值",
        "等级": GRADE_MAP.get(g, "低"),
        "原评级": g,
        "方向": "正向" if (np.isfinite(icn) and icn > 0) else "反向",
        "IC原": round(float(ic_stats(ic_raw[MAIN_H])[0]), 4)
                if np.isfinite(ic_stats(ic_raw[MAIN_H])[0]) else None,
        "IC中性": round(float(icn), 4) if np.isfinite(icn) else None,
        "t中性": round(float(tn), 2) if np.isfinite(tn) else None,
        "分层单调": round(float(mono), 2) if np.isfinite(mono) else None,
        "Q5-Q1": round(float(spread) * 100, 2) if np.isfinite(spread) else None,
        "分段一致": int(stable) if np.isfinite(stable) else 0,
        "IC_1日": round(float(ic_stats(ic_raw[1])[0]), 4)
                 if np.isfinite(ic_stats(ic_raw[1])[0]) else None,
        "IC_5日": round(float(ic_stats(ic_raw[5])[0]), 4)
                 if np.isfinite(ic_stats(ic_raw[5])[0]) else None,
        "IC_10日": round(float(ic_stats(ic_raw[10])[0]), 4)
                  if np.isfinite(ic_stats(ic_raw[10])[0]) else None,
        "IC_20日": round(float(ic_stats(ic_raw[20])[0]), 4)
                  if np.isfinite(ic_stats(ic_raw[20])[0]) else None,
        "作用期限": "未知",
        "覆盖": round(float(cov), 3),
        "覆盖档": "全覆盖" if cov >= 0.9 else ("部分覆盖" if cov >= 0.6 else "低覆盖"),
        "冗余": "未判定",
        "正交后IC": None,
        "正交化": "未做",
        "生产状态": ("候选（观察库晋级）" if g in ("A", "B") else
                   ("观察库 C" if g == "C" else "观察库")),
        "评分": round(abs(float(icn)) * 100, 1) if np.isfinite(icn) else 0.0,
        "状态": "已测",
        "来源": "观察库自动评级",
        "评级依据": "wb1 27只 / 964天 / 20日",
        "可执行": runnable,
        "执行状态": "可执行" if runnable else "待执行适配",
        "候选": g in ("A", "B"),
    }


def compute(wid: str = "wb1", save: bool = True, chunk: int = CHUNK,
            limit: int | None = None) -> dict:
    warnings.filterwarnings("ignore", message="Mean of empty slice", category=RuntimeWarning)
    warnings.filterwarnings("ignore", message="Degrees of freedom <= 0 for slice", category=RuntimeWarning)
    t_start = time.time()
    doc_wb = workbench.load(wid)
    syms = [str(s).upper() for s in doc_wb.get("symbols") or []]
    if len(syms) < MIN_XS:
        raise ValueError(f"工作台 {wid} 只有 {len(syms)} 只标的，横截面至少需要 {MIN_XS} 只")
    missing = missing_symbols(syms)
    if missing:
        raise ValueError(
            f"标的池包含 {len(missing)} 只旧研究池没有的标的（{'、'.join(missing)}）；"
            "观察库 2000 条因子值只在旧研究池（20261115_pool33）上计算，"
            "无法按本工作台标的实测。请先在「标的池」移出这些标的再测。")

    old_dates, old_watch, _ = _load_pool()
    T = len(old_dates)
    panel_ids = factor_retest.candidate_ids()
    panel = build_full_panel(syms, ids=panel_ids)
    if len(panel["symbols"]) != len(syms):
        raise ValueError(f"工作台 {len(syms)} 只，但本地行情只够 {len(panel['symbols'])} 只")
    # 当前面板到 2026-11-20；旧研究值到 2026-11-12，按日期对齐后截前 964 行。
    current_dates = [str(d.date()) for d in panel["dates"]]
    old_date_text = [str(d.astype("datetime64[D]")) for d in old_dates]
    try:
        idx = [current_dates.index(d) for d in old_date_text]
    except ValueError as exc:
        raise ValueError("当前面板与旧研究面板日期不能逐日对齐") from exc
    panel = {
        "dates": panel["dates"][idx],
        "symbols": panel["symbols"],
        "close": panel["close"][idx],
        "volume": panel["volume"][idx],
        "x": panel["x"][idx],
    }
    fwd = {h: forward_return(panel["close"], h) for h in HORIZONS}

    rows = _catalog_rows()
    ids = [fid for fid, _ in rows]
    panel_x = panel["x"]
    out_rows = []
    for start in range(0, len(rows), max(1, chunk)):
        block = rows[start:start + max(1, chunk)]
        raw = np.full((T, len(syms), len(block)), np.nan, float)
        good = []
        for j, (fid, meta) in enumerate(block):
            try:
                raw[:, :, j] = _factor_values(meta, fid, old_watch, syms, T, panel_x, panel_ids)
                good.append(j)
            except Exception as exc:
                out_rows.append({
                    "id": fid, "中文名": meta.get("name") or fid,
                    "风格": _style_of(str(meta.get("category") or ""), str(meta.get("name") or "")),
                    "家族": meta.get("category") or "观察库", "等级": "未评", "原评级": "",
                    "状态": "值缺失", "原因": str(exc)[:160],
                    "可执行": bool(factor_registry.is_runnable(fid)),
                    "执行状态": "可执行" if factor_registry.is_runnable(fid) else "待执行适配",
                })
        if not good:
            continue
        raw = raw[:, :, good]
        block = [block[j] for j in good]
        cov = np.isfinite(raw).sum(axis=(0, 1)) / (T * len(syms))
        xz = winsor_z(raw)
        ic_raw = {h: _ic_series_fast(xz, fwd[h]) for h in HORIZONS}
        xz_neu = _neutralize_fast(xz, panel)
        ic_neu = _ic_series_fast(xz_neu, fwd[MAIN_H])
        layers = layer_returns(xz_neu, fwd[MAIN_H])
        mono = np.array([_mono(layers[k:k + 1]) for k in range(len(block))])
        parts = np.array_split(np.arange(T), 4)
        stable = stable_count(ic_neu, parts)
        for k, (fid, meta) in enumerate(block):
            icn = ic_stats(ic_neu[:, k])[0]
            tn = ic_stats(ic_neu[:, k])[2]
            g = grade(icn, tn, mono[k], stable[k], cov[k])
            spread = layers[k, -1] - layers[k, 0]
            row = _row_from_metrics(fid, meta, g, icn, tn, mono[k], stable[k],
                                    spread, cov[k], {h: ic_raw[h][:, k] for h in HORIZONS}, fwd[MAIN_H])
            row["作用期限"] = (
                "中长(20日仍在增强)" if np.isfinite(row.get("IC_1日") or np.nan)
                and np.isfinite(row.get("IC_20日") or np.nan)
                and abs(row["IC_20日"]) >= 2 * abs(row["IC_1日"]) and abs(row["IC_20日"]) > 0 else
                ("短(集中在1-5日)" if np.isfinite(row.get("IC_1日") or np.nan)
                 and np.isfinite(row.get("IC_20日") or np.nan)
                 and abs(row["IC_1日"]) >= 2 * abs(row["IC_20日"]) and abs(row["IC_1日"]) > 0 else "均衡"))
            out_rows.append(row)
        if limit and len([r for r in out_rows if r.get("状态") == "已测"]) >= limit:
            break

    # 按目录顺序稳定输出
    order = {fid: i for i, (fid, _) in enumerate(rows)}
    out_rows.sort(key=lambda r: order.get(str(r.get("id")), 10 ** 9))
    counts = {g: 0 for g in "ABCDE"}
    for r in out_rows:
        g = str(r.get("原评级") or "")
        if g in counts:
            counts[g] += 1
    promoted = [r["id"] for r in out_rows if r.get("状态") == "已测" and r.get("候选")]
    c_tagged = [r["id"] for r in out_rows if r.get("状态") == "已测" and r.get("原评级") == "C"]
    stamp = _now()
    meta = {
        "updated": stamp,
        "duration_sec": round(time.time() - t_start, 1),
        "scope": "observation",
        "workbench": wid,
        "workbench_name": doc_wb.get("name") or wid,
        "symbols": len(syms),
        "symbol_list": syms,
        "days": int(T),
        "start": old_date_text[0],
        "end": old_date_text[-1],
        "catalog_count": len(rows),
        "source_values": str(LEGACY_ROOT / "research"),
        "source_panel": str(POOL_PANEL),
        "universe_scope": "观察库全量；2000条研究值按wb1 27只子集，OLD1~OLD8用当前面板",
        "thresholds": {"A": "|IC|>=0.04,t>=4,mono>=0.8,stable>=3",
                       "B": "|IC|>=0.025,t>=3,mono>=0.6,stable>=2",
                       "C": "|IC|>=0.015,t>=2", "D": "其余", "E": "IC不可算"},
        "policy": "A/B晋级前由界面询问加入或留在观察库（不加入写静默库）；C只贴C标签不晋级；D/E留观察库",
        "counts": counts,
        "promoted_count": len(promoted),
        "promoted_ids": promoted,
        "c_tagged_count": len(c_tagged),
        "c_tagged_ids": c_tagged,
        "measured_count": sum(1 for r in out_rows if r.get("状态") == "已测"),
        "missing_count": sum(1 for r in out_rows if r.get("状态") != "已测"),
    }
    payload = dict(meta, factors=out_rows)
    if save:
        factor_observation.save(wid, payload)
        out_dir = ROOT / "reports" / f"observation_retest_{stamp}"
        out_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(out_rows).to_csv(out_dir / "observation_retest.csv",
                                      index=False, encoding="utf-8-sig")
        (out_dir / "summary.json").write_text(
            json.dumps({k: v for k, v in meta.items() if k not in ("promoted_ids", "c_tagged_ids")},
                       ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def summary(payload: dict) -> str:
    c = payload.get("counts") or {}
    return (f"{payload.get('workbench')} · {payload.get('symbols')}只 · {payload.get('days')}天 · "
            f"测 {payload.get('measured_count')}/{payload.get('catalog_count')} · "
            f"A{c.get('A', 0)}/B{c.get('B', 0)}/C{c.get('C', 0)}/D{c.get('D', 0)}/E{c.get('E', 0)} · "
            f"晋级 {payload.get('promoted_count', 0)}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="factor-observation-retest",
                                 description="观察库全量因子按工作台实测评级")
    ap.add_argument("--workbench", default=workbench.DEFAULT_ID, help="工作台 ID")
    ap.add_argument("--chunk", type=int, default=CHUNK, help="每批因子数")
    args = ap.parse_args(argv)
    try:
        payload = compute(args.workbench, chunk=args.chunk)
    except Exception as exc:
        print(f"观察库评级失败：{exc}")
        return 2
    print("观察库评级完成：" + summary(payload))
    if payload["measured_count"] < payload["catalog_count"] * 0.5:
        print(f"警告：{payload['missing_count']}/{payload['catalog_count']} 项因子值缺失未实测；"
              "标的池含旧研究池外的标的时会出现，请先移出再测。")
    try:
        from . import observation_curation
        doc = observation_curation.curate(args.workbench, write=True)
        print(f"晋级去重完成：{doc['raw_promoted']} -> {doc['kept']} · "
              f"去掉 {doc['dropped']}（同序列/相关性/风格上限）")
        print("CURATED_PATH=" + str(observation_curation.STORE / f"{args.workbench}_curated.json"))
    except Exception as exc:
        print(f"晋级去重失败：{exc}")
        print("STORE_PATH=" + str(factor_observation.STORE / f"{args.workbench}.json"))
        return 3
    print("STORE_PATH=" + str(factor_observation.STORE / f"{args.workbench}.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
