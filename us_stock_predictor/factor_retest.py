"""按工作台重测候选池因子评级。

只重算候选库已建档的 53 项，不动观察库 2008 条，也不覆盖原 27 只基线
`data/factor_taxonomy.json`。结果按工作台存到
`data/workbench_taxonomy/<wid>.json`。

口径：
- 同一套因子在某个工作台的标的池上重新算 IC、分层、分段、中性化与终检；
- 标的池不足 8 只直接拒绝；8~12 只时行业哑变量放不下，只做“规模中性化”；
- 标的少于 15 只时不做相关性冗余与正交化（样本不够，标为未做）；
- 生产状态只保留 OLD1~OLD8 的“已入生产”，其余按本次评级给候选/淘汰，不写回生产配置。

标的池被修改后，旧评级不会自动冒充新评级：`mark_stale` 把它移到
`data/workbench_taxonomy/stale/`，界面回退到基线并提示“已过期，需重测”。

重测后评级变动的处理口径（8.33.4，由界面执行，见 `grade_drops`）：
- 非 OLD 因子掉到 D/E：自动暂停（写静默库，档案不删，可恢复）；
- 非 OLD 因子从 A/B 掉到 C：弹窗询问，确认后暂停，否则保留并标注新评级；
- OLD1~OLD8 是已入生产因子，掉级只提示，不自动暂停。
"""
from __future__ import annotations

from .env import app_root

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as cfgmod
from . import factor_observation
from . import factor_silence
from . import workbench
from .cross_section import MIN_XS, forward_return
from .cs_screen import build_full_panel
from .factor_pipeline import (HORIZONS, MAIN_H, SECTOR, _spearman, grade, ic_series,
                              ic_stats, mean_corr, orthogonalize, stable_count, winsor_z)
from .factor_taxonomy import GRADE_MAP, META, horizon_tag, redundancy, window_bucket

ROOT = app_root()
BASE_TAX = ROOT / "data" / "factor_taxonomy.json"
STORE = ROOT / "data" / "workbench_taxonomy"
STALE = STORE / "stale"
CORR_CUT = 0.70
SMALL_SECTOR_MAX = 12          # 标的少于等于此数时，行业哑变量放不下，只做规模中性化
REDUNDANCY_MIN = 15            # 少于 15 只不重算相关性冗余
ORTH_MIN = 13                  # 正交化至少需要的标的数（8 个基准 + 5）


def _now() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _atomic_write(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def base_payload() -> dict:
    try:
        return json.loads(BASE_TAX.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"updated": "", "factors": []}


def candidate_ids() -> list[str]:
    """候选库就是基线档案里的 53 项；观察库 2008 条不在这里。"""
    return [f["id"] for f in base_payload().get("factors", []) if f.get("id")]


def load(wid: str) -> dict | None:
    path = STORE / f"{wid}.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def stale_info(wid: str) -> dict | None:
    path = STALE / f"{wid}.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def effective(wid: str) -> dict:
    """当前该用的评级表：有本工作台结果就用，否则回退基线，并标 fallback/stale。

    观察库 A/B 晋级项只追加到展示表，不写回基线，也不参与 53 项重测。
    """
    per = load(wid)
    if per:
        per["scope"] = "workbench"
        return factor_observation.merge_into(per, wid)
    base = base_payload()
    base.setdefault("factors", [])
    base["scope"] = "baseline"
    base["fallback"] = True
    base["stale"] = stale_info(wid) is not None
    return factor_observation.merge_into(base, wid)


def mark_stale(wid: str) -> bool:
    """标的池改了：把旧评级移到 stale/，不删除，也不继续冒充当前评级。"""
    path = STORE / f"{wid}.json"
    if not path.exists():
        return False
    STALE.mkdir(parents=True, exist_ok=True)
    dest = STALE / f"{wid}.json"
    path.replace(dest)
    return True


def _neutralize_dynamic(xz, panel):
    """行业哑变量 + 规模；小池只做规模中性化，返回 (残差, 口径说明)。"""
    T, S, F = xz.shape
    close, vol = panel["close"], panel["volume"]
    dv = np.log(np.where(close * vol > 0, close * vol, np.nan))
    sectors = sorted({SECTOR.get(s, "OTHER") for s in panel["symbols"]})
    size_only = S <= SMALL_SECTOR_MAX or S < len(sectors) + 3
    if size_only:
        base = np.zeros((S, 0))
        mode = f"仅规模中性化（{S}只，行业哑变量放不下）"
    else:
        base = np.zeros((S, len(sectors) - 1))
        for j, s in enumerate(panel["symbols"]):
            idx = sectors.index(SECTOR.get(s, "OTHER"))
            if idx > 0:
                base[j, idx - 1] = 1.0
        mode = f"行业哑变量 + 规模（{len(sectors)}个行业组）"
    out = np.full_like(xz, np.nan)
    need = 1 + base.shape[1] + 1 + 3          # 截距 + 行业 + 规模 + 最少残差样本
    for t in range(T):
        d = dv[t]
        d = np.where(np.isfinite(d), d, np.nanmedian(d))
        dz = (d - d.mean()) / (d.std() + 1e-12)
        X = np.column_stack([np.ones(S), base, dz])
        for k in range(F):
            v = xz[t, :, k]
            m = np.isfinite(v)
            if m.sum() < need:
                continue
            beta, *_ = np.linalg.lstsq(X[m], v[m], rcond=None)
            r = v[m] - X[m] @ beta
            sd = r.std()
            if sd > 0:
                out[t, m, k] = r / sd
    return out, mode


def _layers_dynamic(xz, fwd, n=5):
    """五分层；小池放宽每组最少样本，但会注明每层只有 1~2 只。"""
    T, S, F = xz.shape
    min_obs = n * 2 if S >= 15 else max(n, 5)
    acc = np.zeros((F, n)); cnt = np.zeros((F, n))
    for t in range(T):
        y = fwd[t]
        for k in range(F):
            v = xz[t, :, k]
            m = np.isfinite(v) & np.isfinite(y)
            if m.sum() < min_obs:
                continue
            idx = np.argsort(v[m])
            for g in range(n):
                sel = idx[g * len(idx) // n:(g + 1) * len(idx) // n]
                if len(sel) == 0:
                    continue
                acc[k, g] += y[m][sel].mean(); cnt[k, g] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        return acc / np.where(cnt > 0, cnt, np.nan)


def _mono(layers):
    diffs = np.diff(layers, axis=1)
    if np.isfinite(diffs).sum() == 0:
        return np.nan
    sign = np.sign(diffs)
    pos = np.nanmean(sign > 0)
    return float(max(pos, 1 - pos))


def compute(wid: str, cfg: dict | None = None, save: bool = True) -> dict:
    doc_wb = workbench.load(wid)
    syms = [str(s).upper() for s in doc_wb.get("symbols") or []]
    if len(syms) < MIN_XS:
        raise ValueError(f"工作台 {wid} 只有 {len(syms)} 只标的，横截面至少需要 {MIN_XS} 只")
    ids_all = candidate_ids()
    if not ids_all:
        raise ValueError("候选库为空，先有 data/factor_taxonomy.json")
    paused = factor_silence.paused_ids(wid)
    silent_base = [fid for fid in ids_all if fid in paused]
    ids = [fid for fid in ids_all if fid not in paused]
    if not ids:
        raise ValueError("候选库 53 项基线全部处于暂停使用状态；先恢复至少一项再重测")
    cfg = workbench.cfg_for(wid, cfg or cfgmod.load_config())
    panel = build_full_panel(syms, ids=ids)
    if len(panel["symbols"]) < MIN_XS:
        raise ValueError(f"工作台 {wid} 有 {len(syms)} 只代码，但本地行情只够 {len(panel['symbols'])} 只")
    T, S, F = panel["x"].shape
    raw = panel["x"]
    cov = np.isfinite(raw).sum(axis=(0, 1)) / (T * S)
    xz = winsor_z(raw)

    fwd = {h: forward_return(panel["close"], h) for h in HORIZONS}
    ic_raw = ic_series(xz, fwd[MAIN_H])
    decay = {h: np.nanmean(ic_series(xz, fwd[h]), axis=0) for h in HORIZONS}
    layers_raw = _layers_dynamic(xz, fwd[MAIN_H])
    mono_raw = np.array([_mono(layers_raw[k:k + 1]) for k in range(F)])

    parts = np.array_split(np.arange(T), 4)
    seg_raw = np.array([[np.nanmean(ic_raw[p, k]) for k in range(F)] for p in parts])
    stable_raw = stable_count(ic_raw, parts)

    xz_neu, neu_mode = _neutralize_dynamic(xz, panel)
    ic_neu = ic_series(xz_neu, fwd[MAIN_H])
    layers_neu = _layers_dynamic(xz_neu, fwd[MAIN_H])
    mono_neu = np.array([_mono(layers_neu[k:k + 1]) for k in range(F)])
    seg_neu = np.array([[np.nanmean(ic_neu[p, k]) for k in range(F)] for p in parts])
    stable_neu = stable_count(ic_neu, parts)

    # 相关冗余：样本够才做；不足 15 只不拿 8 个点硬判“重复”
    corr = None
    red = {}
    if S >= REDUNDANCY_MIN:
        corr = mean_corr(xz_neu)
        red = redundancy(corr, ids)
        red_mode = f"按本工作台 {S} 只重算"
    else:
        red_mode = f"未重算（{S}只样本不足），显示原27只基线值"

    # 正交化：27 只原流程用 8 个基准因子；小池放不下 8+ 列，标为未做
    old_ids = [f"OLD{i}" for i in range(1, 9) if f"OLD{i}" in ids]
    orth = None
    orth_mode = "未做（标的不足）"
    if S >= ORTH_MIN and len(old_ids) >= 2:
        old_idx = [ids.index(f) for f in old_ids]
        base_xz = xz_neu[:, :, old_idx]
        orth = ic_series(orthogonalize(xz_neu, base_xz, ids, old_ids), fwd[MAIN_H])
        orth_mode = f"对 {len(old_ids)} 个 OLD 基准正交"

    base_rows = {f["id"]: f for f in base_payload().get("factors", []) if f.get("id")}
    computed = {}
    for k, fid in enumerate(ids):
        old = base_rows.get(fid, {})
        icn = ic_stats(ic_neu[:, k])[0]
        tn = ic_stats(ic_neu[:, k])[2]
        g = grade(icn, tn, mono_neu[k], stable_neu[k], cov[k])
        spread = layers_neu[k, -1] - layers_neu[k, 0]
        row = dict(old)
        row.update({
            "id": fid,
            "等级": GRADE_MAP.get(g, "低"),
            "原评级": g,
            "方向": "正向" if (np.isfinite(icn) and icn > 0) else "反向",
            "IC原": round(float(ic_stats(ic_raw[:, k])[0]), 4) if np.isfinite(ic_stats(ic_raw[:, k])[0]) else None,
            "IC中性": round(float(icn), 4) if np.isfinite(icn) else None,
            "t中性": round(float(tn), 2) if np.isfinite(tn) else None,
            "分层单调": round(float(mono_neu[k]), 2) if np.isfinite(mono_neu[k]) else None,
            "Q5-Q1": round(float(spread) * 100, 2) if np.isfinite(spread) else None,
            "分段一致": int(stable_neu[k]) if np.isfinite(stable_neu[k]) else 0,
            "IC_1日": round(float(decay[1][k]), 4) if np.isfinite(decay[1][k]) else None,
            "IC_5日": round(float(decay[5][k]), 4) if np.isfinite(decay[5][k]) else None,
            "IC_10日": round(float(decay[10][k]), 4) if np.isfinite(decay[10][k]) else None,
            "IC_20日": round(float(decay[20][k]), 4) if np.isfinite(decay[20][k]) else None,
            "作用期限": horizon_tag(decay[1][k], decay[20][k]),
            "覆盖": round(float(cov[k]), 3),
            "覆盖档": "全覆盖" if cov[k] >= 0.9 else ("部分覆盖" if cov[k] >= 0.6 else "低覆盖"),
            "正交后IC": (round(float(ic_stats(orth[:, k])[0]), 4)
                        if orth is not None and np.isfinite(ic_stats(orth[:, k])[0]) else None),
            "正交化": orth_mode,
            "冗余": (f"重复于 {red[fid][0]}" if red.get(fid) and red[fid][0] else
                    ("唯一" if fid in red else f"{old.get('冗余') or '未判定'}（原27只基线）")),
            "冗余口径": red_mode,
            "生产状态": "已入生产" if fid.startswith("OLD") else ("候选" if g in ("A", "B", "C") else "淘汰"),
            "评分": round(abs(float(icn)) * 100, 1) if np.isfinite(icn) else 0.0,
            "静默": False,
            "静默说明": "",
        })
        row["分层数"] = int(layers_neu.shape[1])
        computed[fid] = row

    prior_rows = {f["id"]: f for f in (load(wid) or {}).get("factors", []) if f.get("id")}
    silent_entries = factor_silence.entries(wid)
    rows = []
    for fid in ids_all:
        if fid not in paused:
            rows.append(computed[fid])
            continue
        row = dict(prior_rows.get(fid) or base_rows.get(fid) or {"id": fid})
        note = ("已放回观察库：保留评级，本次不参与重测"
                if fid in factor_silence.returned_ids(wid)
                else "暂停使用：保留暂停前评级，本次不参与重测")
        row.update({
            "id": fid,
            "静默": True,
            "静默时间": ((silent_entries.get(fid) or {}).get("at", "")
                        or (factor_silence.returned_entries(wid).get(fid) or {}).get("at", "")),
            "静默说明": note,
        })
        rows.append(row)

    stamp = _now()
    meta = {
        "updated": stamp,
        "scope": "workbench",
        "workbench": wid,
        "workbench_name": doc_wb.get("name") or wid,
        "symbols": len(panel["symbols"]),
        "symbol_list": list(panel["symbols"]),
        "days": int(T),
        "start": str(panel["dates"][0].date()),
        "end": str(panel["dates"][-1].date()),
        "candidate_count": len(ids_all),
        "tested_count": len(ids),
        "silent_skipped": len(silent_base),
        "silent_ids": silent_base,
        "universe_scope": (f"候选池 {len(ids_all)} 项；静默 {len(silent_base)} 项跳过并保留暂停前评级；"
                           "观察库 2008 条未参与"),
        "neutralization": neu_mode,
        "orthogonalization": orth_mode,
        "redundancy": red_mode,
        "base_taxonomy": base_payload().get("updated", ""),
        "notes": ("8~12 只时行业哑变量放不下，只做规模中性化；少于 15 只不重算冗余/正交，"
                  "评级仅供参考。" if S < 15 else ""),
    }
    payload = dict(meta, factors=rows)
    if save:
        _atomic_write(STORE / f"{wid}.json", payload)
        if STALE.exists() and (STALE / f"{wid}.json").exists():
            (STALE / f"{wid}.json").unlink()
    return payload


def grade_drops(before: dict[str, str], payload: dict,
               base_ids: list[str] | None = None) -> dict:
    """对比重测前后评级，返回掉级清单；OLD 生产因子单独列出，不自动暂停。

    before: {因子ID: 重测前评级}；payload: compute() 刚写出的结果。
    返回 {"to_de": [(id,旧,新)], "to_c": [(id,旧,新)],
          "old_prod_drops": [(id,旧,新)], "improved": int, "same": int,
          "not_retested": [id]}。

    静默行（compute 写入的 `静默=True` 行，即暂停/放回观察库、本次未参与重测的项）
    一律计入 not_retested：它们的「原评级」是沿用旧档案的值，不能当成本次新结论，
    否则会在状态栏误报「掉级自动放回 N 项」并虚增 improved。
    """
    base_ids = base_ids or candidate_ids()
    rows = {str(f.get("id")): f for f in payload.get("factors", []) if f.get("id")}
    out = {"to_de": [], "to_c": [], "old_prod_drops": [], "improved": 0,
           "same": 0, "not_retested": []}
    for fid in base_ids:
        row = rows.get(fid) or {}
        new = str(row.get("原评级") or "")
        old = str(before.get(fid) or "")
        # 静默行是沿用旧档案评级，不代表本次重测结论 → 计入未重测
        if row.get("静默") is True or not new:
            out["not_retested"].append(fid)
            continue
        if new == old:
            out["same"] += 1
            continue
        item = (fid, old, new)
        rank = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4}
        if fid.startswith("OLD"):
            # OLD1~OLD8 是生产因子：任何降级都只提示，不自动放回观察库。
            # 基线里 OLD 存在 C/D 评级（如 OLD1=C），C→D 这类也要保护，不能落进 to_de。
            if rank.get(new, 9) > rank.get(old, 9):
                out["old_prod_drops"].append(item)
            else:
                out["improved"] += 1     # 回升或不降级变化
        elif new in ("D", "E") and old not in ("D", "E"):
            out["to_de"].append(item)
        elif new == "C" and old in ("A", "B"):
            out["to_c"].append(item)
        else:
            out["improved"] += 1         # 回升或其他非掉级变化
    return out


def summary(payload: dict) -> str:
    counts = {g: 0 for g in "ABCDE"}
    for f in payload.get("factors", []):
        counts[str(f.get("原评级") or "E")] = counts.get(str(f.get("原评级") or "E"), 0) + 1
    silent = int(payload.get("silent_skipped") or 0)
    return (f"{payload.get('workbench')} · {payload.get('symbols')}只 · {payload.get('days')}天 · "
            f"A{counts['A']}/B{counts['B']}/C{counts['C']}/D{counts['D']}/E{counts['E']}"
            + (f" · 静默{silent}项跳过（保留前评级）" if silent else ""))


def main(argv=None):
    import warnings
    warnings.filterwarnings("ignore", message="Mean of empty slice", category=RuntimeWarning)
    warnings.filterwarnings("ignore", message="Degrees of freedom <= 0 for slice", category=RuntimeWarning)
    ap = argparse.ArgumentParser(prog="factor-retest", description="按工作台重测候选池因子评级")
    ap.add_argument("--workbench", default=workbench.DEFAULT_ID, help="工作台 ID；只重测候选池 53 项")
    args = ap.parse_args(argv)
    try:
        payload = compute(args.workbench)
    except Exception as exc:
        print(f"重测失败：{exc}")
        return 2
    print("候选池重测完成：" + summary(payload))
    print(f"中性化：{payload['neutralization']}；正交：{payload['orthogonalization']}；冗余：{payload['redundancy']}")
    print("RATING_PATH=" + str(STORE / f"{args.workbench}.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
