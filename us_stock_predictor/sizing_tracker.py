# -*- coding: utf-8 -*-
"""仓控建议快照：信号次日收盘成交，固定持有20段收盘收益后回验。

与预测模型的 live_tracker 平行、但对象是“组合层面的仓位建议”（每组合每信号日一条）。
- record_snapshot：追加当日建议（每股 best/目标仓位、组合多空净现金），同日不重复；
- verify_snapshots：信号日为t，t+1收盘成交，t+21收盘回验；只使用完整的
  step_ret[t+1:t+21]（20段收益），含单程开仓成本，不模拟日内或每日重新调仓。
旧已回验值锁定并标为legacy；无策略组合来源的旧记录不猜归属、不自动补验。
零联网；不读周度 bt；原子写。
"""
from __future__ import annotations

from .env import app_root
import json
import numpy as np
import pandas as pd
from pathlib import Path
from .safeio import atomic_write_csv
from .trading_cost import one_way_bps, BP
from .datastore import trading_sessions

SIZING_DIR = app_root()/"data"/"sizing"
LOG_CSV = SIZING_DIR/"sizing_log.csv"
SIZING_MODEL = "kelly_conf5"   # 2026-11-16 使用方指定：默认主仓控模型改为模型5
HOLD_D = 20
EXECUTION_POLICY = "next_close_t1_v1"
VERIFICATION_POLICY = "fixed_20d_t1_t21_oneway_v2"
LEGACY_EXECUTION_POLICY = "legacy_same_close_v1"
LEGACY_VERIFICATION_POLICY = "legacy_t0_t20_v1"
COLS = ["date", "sizing_model", "long_total", "short_total", "net", "cash",
        "positions", "verified", "actual_4w", "verify_date",
        "execution_policy", "verification_policy", "profile"]


def _profile(value) -> str:
    """空来源仍为空，禁止把匿名历史默认归入当前组合。"""
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def _read() -> pd.DataFrame:
    SIZING_DIR.mkdir(parents=True, exist_ok=True)
    if not LOG_CSV.exists():
        return pd.DataFrame(columns=COLS)
    df = pd.read_csv(LOG_CSV)
    for c in COLS:
        if c not in df.columns:
            df[c] = np.nan
    # 缺版本的历史行只补标签，不重算已经回验的收益。
    for col, legacy in (("execution_policy", LEGACY_EXECUTION_POLICY),
                        ("verification_policy", LEGACY_VERIFICATION_POLICY)):
        df[col] = df[col].fillna(legacy).replace("", legacy).astype(object)
    for col in ("long_total", "short_total", "net", "cash", "actual_4w"):
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    df["verified"] = pd.to_numeric(df["verified"], errors="coerce").fillna(0).astype(int)
    # verify_date 装日期字符串：空值时 read_csv 推断为 float，统一转 object 以便写入
    df["verify_date"] = df["verify_date"].astype(object)
    df["profile"] = df["profile"].map(_profile).astype(object)
    return df[COLS]


def _write(df: pd.DataFrame) -> None:
    SIZING_DIR.mkdir(parents=True, exist_ok=True)
    atomic_write_csv(LOG_CSV, df)


def record_snapshot(rows: list[dict], sectors: dict,
                    total_long: float, total_short: float,
                    net: float, cash: float, date: str, *, profile=None) -> None:
    """rows: 日度 wf['snap'] 衍生的每股行（含 sym/mid/f）。

    同组合、同模型、同日未回验的快照覆盖更新；已回验历史锁定。
    旧调用未提供profile可保留匿名记录，但匿名记录不进入任何组合当前评分。
    """
    df = _read()
    positions = {r["sym"]: {"bm": r["mid"], "f": round(float(r["f"]), 5)}
               for r in rows}
    rec = {
        "date": date, "sizing_model": SIZING_MODEL, "profile": _profile(profile),
        "long_total": round(float(total_long), 5),
        "short_total": round(float(total_short), 5),
        "net": round(float(net), 5), "cash": round(float(cash), 5),
        "positions": json.dumps(positions, ensure_ascii=False),
        "verified": 0, "actual_4w": np.nan, "verify_date": np.nan,
        "execution_policy": EXECUTION_POLICY,
        "verification_policy": VERIFICATION_POLICY}
    hit = df.index[(df["date"] == date) & (df["sizing_model"] == SIZING_MODEL)
                   & (df["profile"] == rec["profile"])].tolist()
    if hit:
        if (df.loc[hit, "verified"] == 1).any():
            return                       # 已回验，历史锁定
        df = df.drop(index=hit).reset_index(drop=True)
    df.loc[len(df)] = rec
    _write(df)


def _verification_segment(frame: pd.DataFrame, date: str, today: pd.Timestamp):
    """返回t+1→t+21的20段收益；缺信号日、交易日、收益或到期日一律不验证。"""
    if frame is None or not {"date", "step_ret"}.issubset(frame.columns):
        return None
    try:
        dates = pd.DatetimeIndex(pd.to_datetime(frame["date"], errors="coerce")).normalize()
        signal = pd.Timestamp(date).normalize()
    except (TypeError, ValueError):
        return None
    if dates.hasnans or dates.has_duplicates or not dates.is_monotonic_increasing:
        return None
    matches = np.flatnonzero(dates == signal)
    if not len(matches):
        return None  # 不能把缺失的信号日偷偷顺延成下一个交易日。
    t0 = int(matches[0])
    end = t0 + 1 + HOLD_D
    if end >= len(frame) or dates[end] > today:
        return None
    held_dates = dates[t0:end + 1]
    expected = sorted(trading_sessions(signal.date(), dates[end].date()))
    if list(held_dates.date) != expected:
        return None  # 中间缺一天时，不允许把第22日冒充第21日。
    seg = pd.to_numeric(frame["step_ret"].iloc[t0 + 1:end], errors="coerce").to_numpy(float)
    if len(seg) != HOLD_D or not np.isfinite(seg).all() or (seg < -1).any():
        return None
    return seg


def verify_snapshots(cfg: dict, today: str, frame_loader, *, profile=None) -> None:
    """只用当前组合的费用/行情回验同来源快照，不处理来源未知或其他组合的记录。"""
    profile = _profile(profile if profile is not None else cfg.get("active_profile"))
    if not profile:
        return
    df = _read()
    if df.empty:
        return
    try:
        cutoff = pd.Timestamp(today).normalize()
    except (TypeError, ValueError):
        return
    if pd.isna(cutoff):
        return
    changed = False
    for idx, row in df.iterrows():
        if row["profile"] != profile or int(row["verified"]) == 1:
            continue
        try:
            positions = json.loads(row["positions"])
        except (TypeError, ValueError):
            continue
        if not isinstance(positions, dict):
            continue
        total = 0.0
        ok, have = True, False
        for sym, spec in positions.items():
            try:
                fv = float(spec["f"])
            except (KeyError, TypeError, ValueError):
                ok = False
                break
            if not np.isfinite(fv):
                ok = False
                break
            if abs(fv) < 1e-9:
                continue
            try:
                seg = _verification_segment(frame_loader(sym), row["date"], cutoff)
            except (OSError, KeyError, TypeError, ValueError):
                seg = None
            if seg is None:
                ok = False
                break
            # 固定仓位 f 持有20交易日：f×累计日收益 − 开仓 one_way 成本
            total += fv*float(np.prod(1+seg)-1)
            total -= abs(fv)*one_way_bps(cfg, sym)*BP
            have = True
        if ok and have and np.isfinite(total):
            df.loc[idx, ["verified", "actual_4w", "verify_date",
                         "execution_policy", "verification_policy"]] = [
                1, round(total, 5), today, EXECUTION_POLICY, VERIFICATION_POLICY]
            changed = True
    if changed:
        _write(df)


def build_sizing_summary(profile=None) -> dict:
    """保留全部历史；当前评分只认明确来源的同组合、同模型及同成交/回验口径。"""
    profile = _profile(profile)
    df = _read()
    recs = []
    for _, r in df.iterrows():
        recs.append({
            "date": r["date"], "long": float(r["long_total"]), "profile": r["profile"],
            "model": str(r.get("sizing_model", "")),
            "execution_policy": r["execution_policy"],
            "verification_policy": r["verification_policy"],
            "short": float(r["short_total"]), "net": float(r["net"]),
            "cash": float(r["cash"]),
            "verified": int(r["verified"]),
            "actual": (float(r["actual_4w"])
                       if pd.notna(r["actual_4w"]) else None)})
    n_ver = sum(x["verified"] == 1 for x in recs)
    def actuals_of(records):
        return [x["actual"] for x in records
                if x["verified"] == 1 and x["actual"] is not None and np.isfinite(x["actual"])]

    actuals = actuals_of(recs)
    mix = {}
    for x in recs:
        mix[x["model"]] = mix.get(x["model"], 0) + 1
    current = [x for x in recs if profile and x["profile"] == profile and x["model"] == SIZING_MODEL
               and x["execution_policy"] == EXECUTION_POLICY
               and x["verification_policy"] == VERIFICATION_POLICY]
    current_actuals = actuals_of(current)
    groups = {}
    for rec in recs:
        key = (rec["model"], rec["execution_policy"], rec["verification_policy"], rec["profile"])
        groups.setdefault(key, []).append(rec)
    group_summaries = []
    for key, rows in groups.items():
        values = actuals_of(rows)
        group_summaries.append({
            "model": key[0], "execution_policy": key[1], "verification_policy": key[2], "profile": key[3],
            "n": len(rows), "n_verified": sum(x["verified"] == 1 for x in rows),
            "mean_actual": float(np.mean(values)) if values else None})
    return {"records": recs, "n": len(recs), "n_verified": n_ver,
            "mean_actual": (float(np.mean(actuals)) if actuals else None),
            "model": SIZING_MODEL, "profile": profile,
            "execution_policy": EXECUTION_POLICY, "verification_policy": VERIFICATION_POLICY,
            "current_records": current, "current_n": len(current),
            "current_n_verified": sum(x["verified"] == 1 for x in current),
            "current_mean_actual": float(np.mean(current_actuals)) if current_actuals else None,
            "groups": group_summaries,
            "models": mix}
