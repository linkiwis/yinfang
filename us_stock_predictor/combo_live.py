"""组合实盘版（前向模拟）：每个换仓日立即给出新仓，下一交易日起逐日估值。

与 combo_perf 的区别：
- 实盘版有明确的“起始换仓日”，从该日起按 step 个交易日换仓；
- 到达换仓日当天就生成新仓（即使后面还没有行情），并标记为待生效；
- 报告只展示起始日之后的仓位、进度和已实现收益，不把整段回测伪装成实盘；
- 每刷新一次都用本地最新收盘数据追加，不接券商、不下真单。

数据落：
- data/combo_live/<run_id>.json
- reports/combo_live/<run_id>/（wb1）或 reports/workbenches/<wid>/combo_live/<run_id>/
"""
from __future__ import annotations

from .env import app_root

import argparse
import hashlib
import html
import json
import math
import os
import re
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as cfgmod
from . import factor_silence
from . import workbench
from .combo_perf import _universe
from .combo_specs import load_specs
from .cs_combo import WARMUP, block_weights, bench_daily
from .cs_screen import build_full_panel
from .factor_pipeline import winsor_z
from .cross_section import MIN_XS, forward_return

ROOT = app_root()
LIVE_DIR = ROOT / "data" / "combo_live"
REPORT_NAME = "combo_live"

MODE_MAP = {"sign_equal": "sign", "ic": "ic", "custom": "custom"}
STATUS_CN = {"pending": "首仓待生效", "open": "持仓中", "closed": "本段已满"}


# ---------------------------------------------------------------- 基础 IO

def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            fh.write(text)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.unlink(tmp)
            except OSError:
                pass


def _atomic_write_json(path: Path, obj: dict) -> None:
    _atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=1, default=str))


def _atomic_write_csv(df, path: Path) -> None:
    """先写临时文件再替换，避免刷新/中断时留下半截 CSV。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    try:
        df.to_csv(tmp, index=False, encoding="utf-8-sig")
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.unlink(tmp)
            except OSError:
                pass


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _fmt_pct(v, signed=True):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(x):
        return "—"
    return f"{x:+.2%}" if signed else f"{x:.2%}"


def _fmt_num(v, nd=2):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return "—"
    return "—" if not math.isfinite(x) else f"{x:.{nd}f}"


def _num(spec: dict, key: str, default: float) -> float:
    """保留合法的 0（例如 0bp 费率）；只有缺失/空值才回退默认。"""
    v = spec.get(key)
    if v is None or v == "":
        return float(default)
    return float(v)


# ---------------------------------------------------------------- 规格/路径

def spec_fingerprint(spec: dict, wid: str) -> str:
    """只把会影响实盘仓位的参数纳入指纹；改名字/优先级不算新策略。"""
    payload = {
        "wid": str(wid),
        "factors": list(spec.get("factors") or []),
        "weight_mode": spec.get("weight_mode") or "sign_equal",
        "weights": {str(k): float(v) for k, v in (spec.get("weights") or {}).items()},
        "top_frac": _num(spec, "top_frac", 0.25),
        "rebalance_days": int(_num(spec, "rebalance_days", 20)),
        "fee_oneway": _num(spec, "fee_oneway", 0.001),
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:8]


def make_run_id(pack_id: str, start: str, fp: str) -> str:
    safe = re.sub(r"[^0-9A-Za-z_.-]+", "_", str(pack_id))[:48] or "pack"
    return f"live_{safe}_{start}_{fp}"


def _valid_run_id(run_id: str) -> bool:
    rid = str(run_id or "")
    if not re.fullmatch(r"[0-9A-Za-z_.-]+", rid):
        return False
    return rid not in (".", "..")


def _state_ok(doc) -> bool:
    """检查账本是否有完整结构；避免别的 JSON/半截文件被当成实盘账本。"""
    if not isinstance(doc, dict) or doc.get("schema") != "combo_live/1":
        return False
    for key in ("run_id", "pack_id", "workbench", "start", "start_mode",
                "spec_fingerprint", "step", "data_as_of", "current", "blocks", "daily", "metrics"):
        if key not in doc:
            return False
    if not _valid_run_id(str(doc.get("run_id") or "")):
        return False
    if not str(doc.get("pack_id") or "").strip():
        return False
    if not str(doc.get("workbench") or "").strip():
        return False
    if str(doc.get("start_mode") or "") not in ("current", "latest", "date"):
        return False
    try:
        step = int(doc.get("step"))
    except (TypeError, ValueError):
        return False
    if step < 1:
        return False
    if not isinstance(doc.get("current"), dict) or not isinstance(doc.get("metrics"), dict):
        return False
    cur = doc["current"]
    for key in ("signal_date", "effective_date", "held_days", "planned_days",
                "days_left", "holdings", "block_ret"):
        if key not in cur:
            return False
    if not isinstance(cur.get("holdings"), list):
        return False
    if not isinstance(doc.get("blocks"), list) or not isinstance(doc.get("daily"), list):
        return False
    if not doc["blocks"] or not doc["daily"]:
        return False
    if not isinstance(doc["daily"][-1], dict) or "equity" not in doc["daily"][-1]:
        return False
    return True


def state_path(run_id: str) -> Path:
    if not _valid_run_id(run_id):
        raise ValueError("非法实盘 run_id")
    return LIVE_DIR / f"{str(run_id)}.json"


def load_state(run_id: str) -> dict | None:
    path = state_path(run_id)
    if not path.exists():
        return None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return doc if _state_ok(doc) else None


def latest_state(pack_id: str | None = None, wid: str | None = None) -> dict | None:
    """按 updated_at 找最近一次实盘记录；用于界面继续跟踪而不是每次新建。"""
    rows: list[dict] = []
    if not LIVE_DIR.exists():
        return None
    for path in LIVE_DIR.glob("*.json"):
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not _state_ok(doc):
            continue
        if path.name != f"{doc.get('run_id')}.json":
            continue
        if pack_id and doc.get("pack_id") != pack_id:
            continue
        if wid and doc.get("workbench") != wid:
            continue
        rows.append(doc)
    if not rows:
        return None
    return max(rows, key=lambda d: str(d.get("updated_at") or ""))


# ---------------------------------------------------------------- 起始日

def current_signal_index(n_days: int, step: int) -> int:
    """接当前持仓：按历史同一换仓网格，取 <= 数据末日的最后一个换仓日。"""
    if n_days <= WARMUP:
        raise ValueError(f"行情只有 {n_days} 个交易日，不足以形成第 {WARMUP} 日后的换仓信号")
    if step < 1:
        raise ValueError("换仓周期必须 >= 1 个交易日")
    return WARMUP + ((n_days - 1 - WARMUP) // int(step)) * int(step)


def resolve_start(panel: dict, start, step: int) -> tuple[int, str, str]:
    """返回 (起始索引, 实际换仓日, 模式)。空/current=接当前持仓，latest=最新交易日开新仓。"""
    dates = pd.DatetimeIndex(panel["dates"]).normalize()
    n = len(dates)
    raw = str(start or "").strip()
    low = raw.lower()
    if low in ("", "current", "auto"):
        idx, mode = current_signal_index(n, step), "current"
    elif low == "latest":
        idx, mode = n - 1, "latest"
    else:
        ts = pd.Timestamp(raw).normalize()
        if ts > dates[-1]:
            raise ValueError(f"起始日 {ts.date()} 晚于本地行情末日 {dates[-1].date()}；"
                             "要用最新交易日请选 latest")
        prior = dates[dates <= ts]
        if not len(prior):
            raise ValueError(f"起始日 {ts.date()} 早于本地行情起点 {dates[0].date()}")
        idx = int(dates.get_loc(prior[-1]))
        mode = "date"
    if idx < WARMUP:
        raise ValueError(
            f"起始日 {dates[idx].date()} 距历史起点不足 {WARMUP} 个交易日，"
            "无法按 252 日成熟 IC 建仓"
        )
    if idx >= n:
        raise ValueError("起始日超出本地行情末日")
    return idx, str(dates[idx].date()), mode


# ---------------------------------------------------------------- 核心前向循环

def run_anchored(panel: dict, xz, ids, start_idx: int, top_frac: float = 0.25,
                 step: int = 20, fee: float = 0.001, mode: str = "sign",
                 custom=None):
    """从 start_idx 起按 step 生成新仓。

    与 cs_combo.run 的差别：
    - 循环包含数据末日；若末日正好是换仓日，也生成一条 held_days=0 的待生效仓；
    - 不在“后面还能排满完整周期”时才建仓，到点就出仓；
    - 首仓从现金开始，因此首期换手按全额买入计一次单边成本。
    """
    close = np.asarray(panel["close"], dtype=float)
    T, S = close.shape
    if start_idx < 0 or start_idx >= T:
        raise ValueError("起始索引越界")
    if step < 1:
        raise ValueError("换仓周期必须 >= 1 个交易日")
    fwd = forward_return(close, 20)
    ret = np.full_like(close, np.nan)
    ret[1:] = close[1:] / close[:-1] - 1.0

    K = max(1, min(S, int(round(S * float(top_frac)))))
    prev_w = np.zeros(S, dtype=float)
    daily = np.full(T, np.nan)
    blocks: list[dict] = []

    for t in range(start_idx, T, step):
        w_f = block_weights(xz, fwd, ids, t, mode=mode, custom=custom)
        score = np.nansum(xz[t] * w_f[None, :], axis=1)
        score = np.where(np.isfinite(xz[t]).any(axis=1), score, np.nan)
        ok = np.isfinite(score)
        if ok.sum() < K:
            raise ValueError(
                f"{pd.Timestamp(panel['dates'][t]).date()} 可评分股票只有 {int(ok.sum())} 只，"
                f"不足持仓 {K} 只；暂不生成新仓"
            )
        top = np.argsort(-score[ok])[:K]
        idx = np.where(ok)[0][top]
        w = np.zeros(S, dtype=float)
        w[idx] = 1.0 / K
        gross_turn = float(np.abs(w - prev_w).sum())
        fee_cost = gross_turn * fee
        prev_w = w

        seg = slice(t + 1, min(t + 1 + int(step), T))
        r = np.nansum(
            np.where(np.isfinite(ret[seg]), ret[seg], 0.0) * w[None, :], axis=1
        )
        if len(r):
            r[0] -= fee_cost
            daily[seg] = r

        denom = float(np.sum(score[idx]))
        if abs(denom) > 1e-12:
            shares = {
                ids[j]: float(np.nansum(w_f[j] * xz[t][idx, j]) / denom)
                for j in range(len(ids))
            }
        else:
            shares = {fid: 0.0 for fid in ids}
        blocks.append({
            "t": int(t),
            "start": str(pd.Timestamp(panel["dates"][t]).date()),
            "holdings": [panel["symbols"][i] for i in idx],
            "weights": {ids[j]: round(float(w_f[j]), 4) for j in range(len(ids))},
            "turnover": round(gross_turn, 2),
            "fee_cost": float(fee_cost),
            "held_days": int(len(r)),
            "ret": float(np.nansum(r)) if len(r) else 0.0,
            "contrib": {k: round(float(v), 4) for k, v in shares.items()},
        })
    if not blocks:
        raise ValueError("起始日之后没有生成任何仓位")
    return daily, blocks, K


# ---------------------------------------------------------------- 报告数据

def _range_stats(values) -> dict:
    v = np.asarray([float(x) for x in values if x is not None], dtype=float)
    v = v[np.isfinite(v)]
    if not len(v):
        return {"days": 0, "total": None, "maxdd": None, "win": None,
                "annual": None, "vol": None, "sharpe": None}
    eq = np.cumprod(1 + v)
    eq = np.concatenate([[1.0], eq])
    dd = float((eq / np.maximum.accumulate(eq) - 1).min())
    total = float(eq[-1] - 1)
    out = {"days": int(len(v)), "total": total, "maxdd": dd,
           "win": float((v > 0).mean()), "annual": None, "vol": None, "sharpe": None}
    if len(v) >= 30:
        out["annual"] = float(eq[-1] ** (252 / len(v)) - 1)
        out["vol"] = float(v.std(ddof=1) * np.sqrt(252))
        out["sharpe"] = (float(v.mean() / v.std(ddof=1) * np.sqrt(252))
                         if v.std(ddof=1) > 0 else None)
    return out


def _block_view(block: dict, daily, dates, step: int, panel: dict) -> dict:
    t = int(block["t"])
    T = len(dates)
    seg = daily[t + 1:min(t + 1 + int(step), T)]
    seg_valid = np.isfinite(seg)
    held = int(seg_valid.sum())
    part = seg[seg_valid]
    block_ret = float(np.prod(1 + part) - 1) if len(part) else 0.0
    if t + 1 < T:
        effective = str(pd.Timestamp(dates[t + 1]).date())
        effective_est = False
    else:
        effective = str((pd.Timestamp(dates[t]) + pd.offsets.BDay(1)).date())
        effective_est = True
    status = "pending" if held == 0 else ("closed" if held >= int(step) else "open")
    holdings = []
    close = np.asarray(panel["close"], dtype=float)
    last_i = T - 1
    for sym in block["holdings"]:
        try:
            j = list(panel["symbols"]).index(sym)
        except ValueError:
            continue
        entry = float(close[t, j])
        last = float(close[last_i, j])
        ret_since = (last / entry - 1.0) if np.isfinite(entry) and entry != 0 else None
        holdings.append({
            "symbol": sym,
            "weight": 1.0 / max(1, len(block["holdings"])),
            "entry_close": entry if np.isfinite(entry) else None,
            "last_close": last if np.isfinite(last) else None,
            "ret_since_signal": ret_since,
        })
    out = {k: v for k, v in block.items() if k != "t"}
    out.update({
        "signal_date": block["start"],
        "effective_date": effective,
        "effective_estimated": effective_est,
        "held_days": held,
        "planned_days": int(step),
        "days_left": max(0, int(step) - held),
        "block_ret": block_ret,
        "status": status,
        "status_cn": STATUS_CN.get(status, status),
        "holding_detail": holdings,
    })
    return out


def _daily_rows(panel: dict, daily, bench, blocks: list[dict], start_idx: int) -> list[dict]:
    dates = pd.DatetimeIndex(panel["dates"])
    rows: list[dict] = []
    equity = 1.0
    block_starts = [(int(b["t"]), b["start"]) for b in blocks]
    for i in range(start_idx, len(dates)):
        port = daily[i] if np.isfinite(daily[i]) else None
        b = (bench[i] if bench is not None and np.isfinite(bench[i]) else None) if i > start_idx else None
        if i > start_idx and port is not None:
            equity *= 1.0 + float(port)
        bt = ""
        for t, s in block_starts:
            if t <= i:
                bt = s
            else:
                break
        rows.append({
            "date": str(dates[i].date()),
            "port": float(port) if port is not None else None,
            "bench": float(b) if b is not None else None,
            "equity": float(equity),
            "block_start": bt,
        })
    return rows


# ---------------------------------------------------------------- 构建状态

def _load_panel(spec: dict, cfg: dict, end=None):
    syms = _universe(cfg)
    if len(syms) < MIN_XS:
        raise ValueError(f"工作台只有 {len(syms)} 只标的；横截面因子至少需要 {MIN_XS} 只")
    ids = [str(f) for f in spec.get("factors", [])]
    end_ts = pd.Timestamp(end).normalize() if end else None
    panel = build_full_panel(syms, ids=ids, end_date=end_ts)
    xz = winsor_z(panel["x"])
    return panel, xz, bench_daily(panel)


def build_live(pack_id: str, wid: str = workbench.DEFAULT_ID, start=None, end=None,
               cfg: dict | None = None, spec: dict | None = None,
               panel: dict | None = None, xz=None, existing: dict | None = None,
               write: bool = True) -> dict:
    """生成/刷新一次实盘状态。panel/xz 仅供测试注入。"""
    if existing is not None:
        if not _state_ok(existing):
            raise ValueError("已有实盘账本格式不完整，不能续跑")
        if str(existing.get("pack_id")) != str(pack_id):
            raise ValueError(f"账本属于组合 {existing.get('pack_id')}，不是 {pack_id}")
        if str(existing.get("workbench")) != str(wid):
            raise ValueError(f"账本属于工作台 {existing.get('workbench')}，不是 {wid}")
        if not str(start or "").strip():
            start = existing.get("start")
    cfg = cfg or workbench.cfg_for(wid, cfgmod.load_config())
    if spec is None:
        specs = load_specs(cfg)
        if pack_id not in specs:
            raise ValueError(f"未找到组合 {pack_id}")
        spec = specs[pack_id]
    spec = dict(spec)
    spec["_workbench"] = wid
    ids_req = [str(f) for f in spec.get("factors", [])]
    if not ids_req:
        raise ValueError(f"组合 {pack_id} 没有因子")
    hit = factor_silence.blocked(wid, ids_req)
    if hit:
        raise ValueError(f"组合 {pack_id} 含静默因子：{'、'.join(hit)}；请先恢复或移除")

    fp = spec_fingerprint(spec, wid)
    if existing and existing.get("spec_fingerprint") != fp:
        raise ValueError("组合规格已变化（因子/权重/集中度/换仓日/费率）；请新建实盘，不要续跑旧账本")

    bench = None
    if panel is None:
        panel, xz, bench = _load_panel(spec, cfg, end=end)
    if xz is None:
        xz = winsor_z(panel["x"])
    if bench is None:
        bench = bench_daily(panel)
    dates = pd.DatetimeIndex(panel["dates"]).normalize()
    T = len(dates)
    step = int(_num(spec, "rebalance_days", 20))
    fee = _num(spec, "fee_oneway", 0.001)
    start_idx, start_date, start_mode = resolve_start(panel, start, step)
    if existing:
        if str(existing.get("start")) != start_date:
            raise ValueError(
                f"续跑必须沿用原起始日 {existing.get('start')}，不能改成 {start_date}；"
                "要换起点请新建实盘")
        # 续跑时保留原来的“接当前持仓/最新”语义，避免把状态改写成普通日期。
        start_mode = str(existing.get("start_mode") or start_mode)

    daily, raw_blocks, K = run_anchored(
        panel, xz, list(panel["ids"]), start_idx,
        top_frac=_num(spec, "top_frac", 0.25),
        step=step, fee=fee,
        mode=MODE_MAP.get(spec.get("weight_mode"), "sign"),
        custom=(np.array([float((spec.get("weights") or {}).get(fid, 0.0))
                          for fid in panel["ids"]], dtype=float)
                if spec.get("weight_mode") == "custom" else None),
    )
    blocks = [_block_view(b, daily, dates, step, panel) for b in raw_blocks]
    current = blocks[-1]
    rows = _daily_rows(panel, daily, bench, raw_blocks, start_idx)
    stats = _range_stats([r["port"] for r in rows if r.get("port") is not None])
    bench_vals = [r["bench"] for r in rows if r.get("bench") is not None]
    bench_total = None
    if bench_vals:
        bench_total = float(np.prod(1 + np.asarray(bench_vals, dtype=float)) - 1)

    run_id = str(existing.get("run_id")) if existing and existing.get("run_id") \
        else make_run_id(pack_id, start_date, fp)
    now = _now()
    created = str(existing.get("created_at")) if existing and existing.get("created_at") else now
    count = int(existing.get("refresh_count") or 0) + 1 if existing else 1
    prev_end = str(existing.get("data_as_of")) if existing else ""
    new_days = 0
    if prev_end:
        try:
            new_days = int((dates > pd.Timestamp(prev_end)).sum())
        except Exception:
            new_days = 0
    history = list(existing.get("refreshes") or []) if existing else []
    history.append({"at": now, "data_as_of": str(dates[-1].date()), "new_days": new_days})
    history = history[-30:]

    current = dict(current)
    current["action"] = (
        "首仓已生成，等待下一交易日行情" if current["held_days"] == 0
        else ("继续持有，等待下一换仓日" if current["held_days"] < step
              else "本段已满，下一交易日生成新仓")
    )
    state = {
        "schema": "combo_live/1",
        "run_id": run_id,
        "pack_id": pack_id,
        "name": spec.get("name") or pack_id,
        "workbench": wid,
        "start": start_date,
        "start_mode": start_mode,
        "spec_fingerprint": fp,
        "spec": {
            "id": pack_id, "name": spec.get("name") or pack_id,
            "factors": list(spec.get("factors") or []),
            "weight_mode": spec.get("weight_mode") or "sign_equal",
            "weights": spec.get("weights") or {},
            "top_frac": _num(spec, "top_frac", 0.25),
            "rebalance_days": step,
            "fee_oneway": fee,
        },
        "universe": len(panel["symbols"]),
        "universe_symbols": list(panel["symbols"]),
        "data_as_of": str(dates[-1].date()),
        "created_at": created,
        "updated_at": now,
        "refresh_count": count,
        "new_days": new_days,
        "refreshes": history,
        "K": K,
        "step": step,
        "fee_bp": fee * 1e4,
        "current": current,
        "blocks": blocks,
        "daily": rows,
        "metrics": stats,
        "bench_total": bench_total,
    }
    if not write:
        return state

    out = workbench.reports_root(wid) / REPORT_NAME / run_id
    out.mkdir(parents=True, exist_ok=True)
    state["report_dir"] = str(out)
    state["report_md"] = str(out / "report.md")
    state["report_visual"] = str(out / "report_visual.html")

    daily_df = pd.DataFrame(rows)
    _atomic_write_csv(daily_df, out / "daily.csv")
    block_rows = []
    for i, b in enumerate(blocks, 1):
        block_rows.append({
            "period": i,
            "signal_date": b["signal_date"],
            "effective_date": b["effective_date"],
            "planned_days": b["planned_days"],
            "held_days": b["held_days"],
            "status": b["status"],
            "turnover": b["turnover"],
            "block_ret": b["block_ret"],
            "holdings": ",".join(b["holdings"]),
            "weights": json.dumps(b["weights"], ensure_ascii=False),
        })
    _atomic_write_csv(pd.DataFrame(block_rows), out / "blocks.csv")
    _atomic_write_text(out / "report.md", render_markdown(state))
    _atomic_write_text(out / "report_visual.html", render_html(state))
    _atomic_write_json(state_path(run_id), state)
    return state


def refresh_live(pack_id: str, wid: str = workbench.DEFAULT_ID, run_id: str | None = None,
                 end=None, cfg: dict | None = None, write: bool = True) -> dict:
    """续跑：固定起始日，只向数据末日延长；新换仓日会自动追加新仓。"""
    if run_id:
        st = load_state(run_id)
        if st is None:
            raise ValueError(f"找不到可续跑的实盘账本 {run_id}（可能已删除或格式不完整）")
    else:
        st = latest_state(pack_id, wid)
    if st is None:
        return build_live(pack_id, wid, start=None, end=end, cfg=cfg, write=write)
    if st.get("pack_id") != pack_id:
        raise ValueError(f"实盘记录属于 {st.get('pack_id')}，不是 {pack_id}")
    if wid and st.get("workbench") != wid:
        raise ValueError(f"实盘记录属于工作台 {st.get('workbench')}，不是 {wid}")
    return build_live(pack_id, wid, start=st.get("start"), end=end,
                      cfg=cfg, existing=st, write=write)


# ---------------------------------------------------------------- 渲染

def _sparkline(rows: list[dict]) -> str:
    vals = [float(r["equity"]) for r in rows if r.get("equity") is not None]
    if len(vals) < 2:
        return '<div class="empty">首仓刚生成，至少需要 2 个交易日才能画净值曲线。</div>'
    w, h, pad = 960, 190, 18
    lo, hi = min(vals), max(vals)
    if hi - lo < 1e-9:
        hi = lo + 1e-9
    pts = []
    for i, v in enumerate(vals):
        x = pad + (w - pad * 2) * (i / (len(vals) - 1))
        y = h - pad - (h - pad * 2) * ((v - lo) / (hi - lo))
        pts.append((x, y))
    d = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    return (f'<svg class="spark" viewBox="0 0 {w} {h}" role="img" aria-label="实盘净值曲线">'
            f'<line x1="{pad}" y1="{h-pad}" x2="{w-pad}" y2="{h-pad}" stroke="#d9dde2"/>'
            f'<polyline points="{d}" fill="none" stroke="#28694f" stroke-width="2.4"/></svg>')


def render_markdown(state: dict) -> str:
    c = state["current"]
    name = state["name"]
    start_mode = {"current": "接当前持仓", "latest": "最新交易日开首仓",
                  "date": "指定日期"}.get(state.get("start_mode"), state.get("start_mode"))
    L = [
        f"# {name} · 实盘跟踪（前向模拟）",
        "",
        f"> 不接券商、不下真单。数据截止 **{state['data_as_of']}**；首仓换仓日 **{state['start']}**（{start_mode}）。",
        "",
        "## 当前仓位",
        "",
        f"- 组合：`{state['pack_id']}`（{len(state['spec']['factors'])} 因子）",
        f"- 仓位：前 {state['spec']['top_frac']:.0%}（{state['K']} 只）等权、每 {state['step']} 日换仓、"
        f"单边 {state['fee_bp']:.0f}bp、只做多",
        f"- 换仓日：{c['signal_date']}；生效日：{c['effective_date'] or '下一交易日（待数据）'}{'（预计）' if c.get('effective_estimated') else ''}",
        f"- 计划持有：{c['planned_days']} 个交易日；已实现 {c['held_days']} 日；剩余 {c['days_left']} 日",
        f"- 状态：{c['status_cn']}（{c['action']}）",
        f"- 当前区块收益：{_fmt_pct(c['block_ret'])}；首仓以来：{_fmt_pct(state['metrics'].get('total'))}；"
        f"等权基准：{_fmt_pct(state.get('bench_total'))}",
        f"- 本段换手：{c['turnover']:.2f}；"
        + (f"首仓成本：{c['fee_cost']:.2%}" if c["held_days"] else
           f"首仓成本：{c['fee_cost']:.2%}（等首个收益日计入）"),
        "",
        "## 当前持仓",
        "",
        "| 代码 | 目标权重 | 换仓日收盘 | 最新收盘 | 建仓日以来 |",
        "|---|---:|---:|---:|---:|",
    ]
    for h in c.get("holding_detail") or []:
        L.append(f"| {h['symbol']} | {h['weight']:.2%} | {_fmt_num(h.get('entry_close'), 2)} | "
                 f"{_fmt_num(h.get('last_close'), 2)} | {_fmt_pct(h.get('ret_since_signal'))} |")
    L += ["", "## 最近日收益", "", "| 日期 | 组合日收益 | 等权基准 | 净值 | 当前区块 |",
          "|---|---:|---:|---:|---|"]
    for r in state["daily"][-12:]:
        L.append(f"| {r['date']} | {_fmt_pct(r.get('port'))} | {_fmt_pct(r.get('bench'))} | "
                 f"{_fmt_num(r.get('equity'), 3)} | {r.get('block_start') or '—'} |")
    L += ["", "## 换仓历史", "",
          "| 期 | 换仓日 | 生效日 | 持有 | 区间收益 | 状态 | 持仓 |",
          "|---|---|---|---:|---:|---|---|"]
    for i, b in enumerate(state["blocks"], 1):
        L.append(f"| {i} | {b['signal_date']} | {b['effective_date'] or '待数据'} | "
                 f"{b['held_days']}/{b['planned_days']} | {_fmt_pct(b['block_ret'])} | "
                 f"{b['status_cn']} | {', '.join(b['holdings'])} |")
    L += [
        "",
        "## 口径",
        "",
        "- 每个换仓日使用该日收盘及以前的数据计算目标仓，收益从下一交易日起计，不使用之后行情。",
        "- 首仓从现金建仓，按全额换手计一次单边成本；后续按实际换手计成本。",
        "- 未到下一换仓日时继续持有；到换仓日当天就出新的目标仓，未实现收益按最新收盘估值。",
        "- 这是前向模拟，不是券商成交回报；未计滑点、冲击成本、税费差异，也不构成投资建议。",
    ]
    return "\n".join(L)


def render_html(state: dict) -> str:
    c = state["current"]
    name = html.escape(str(state["name"]))
    top_frac = float(state["spec"]["top_frac"])
    step = int(state["step"])
    fee_bp = float(state["fee_bp"])
    current_ret = c["block_ret"]
    total = state["metrics"].get("total")
    bench = state.get("bench_total")
    held, plan = int(c["held_days"]), int(c["planned_days"])
    progress = min(100.0, 100.0 * held / max(1, plan))
    status = html.escape(str(c["status_cn"]))
    action = html.escape(str(c["action"]))
    start_mode = {"current": "接当前持仓", "latest": "最新交易日开首仓",
                  "date": "指定日期"}.get(state.get("start_mode"), state.get("start_mode"))
    holding_rows = []
    for h in c.get("holding_detail") or []:
        holding_rows.append(
            f"<tr><td>{html.escape(str(h['symbol']))}</td>"
            f"<td>{h['weight']:.2%}</td>"
            f"<td>{_fmt_num(h.get('entry_close'), 2)}</td>"
            f"<td>{_fmt_num(h.get('last_close'), 2)}</td>"
            f"<td class='{ 'pos' if (h.get('ret_since_signal') or 0) >= 0 else 'neg' }'>"
            f"{_fmt_pct(h.get('ret_since_signal'))}</td></tr>"
        )
    while len(holding_rows) < max(1, state["K"]):
        holding_rows.append("<tr><td colspan='5'>—</td></tr>")
    block_rows = []
    for i, b in enumerate(state["blocks"], 1):
        block_rows.append(
            f"<tr><td>{i}</td><td>{b['signal_date']}</td>"
            f"<td>{b['effective_date'] or '待数据'}</td>"
            f"<td>{b['held_days']}/{b['planned_days']} 日</td>"
            f"<td class='{ 'pos' if b['block_ret'] >= 0 else 'neg' }'>{_fmt_pct(b['block_ret'])}</td>"
            f"<td>{html.escape(str(b['status_cn']))}</td>"
            f"<td class='hold'>{html.escape(', '.join(b['holdings']))}</td></tr>"
        )
    daily_rows = []
    for r in state["daily"][-12:]:
        daily_rows.append(
            f"<tr><td>{r['date']}</td>"
            f"<td class='{ 'pos' if (r.get('port') or 0) >= 0 else 'neg' }'>{_fmt_pct(r.get('port'))}</td>"
            f"<td>{_fmt_pct(r.get('bench'))}</td>"
            f"<td>{_fmt_num(r.get('equity'), 3)}</td>"
            f"<td>{r.get('block_start') or '—'}</td></tr>"
        )
    cards = [
        ("当前净值", _fmt_num(
            (state["daily"][-1]["equity"] if state["daily"] else 1.0), 3),
         f"首仓以来 {_fmt_pct(total)}"),
        ("当前区块", _fmt_pct(current_ret), f"建仓 {c['signal_date']} · 换手 {c['turnover']:.2f}"),
        ("持有进度", f"{held}/{plan} 日", f"剩余 {c['days_left']} 个交易日"),
        ("数据截止", state["data_as_of"], f"下次换仓还需 {c['days_left']} 个交易日"),
    ]
    card_html = "".join(
        f"<div class='card'><div class='k'>{html.escape(k)}</div>"
        f"<div class='v'>{html.escape(str(v))}</div>"
        f"<div class='s'>{html.escape(str(s))}</div></div>" for k, v, s in cards)
    page = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{name} · 实盘跟踪</title>
<style>
*{{box-sizing:border-box}}
body{{margin:0;background:#fbfaf7;color:#1d2126;font-family:"Microsoft YaHei","PingFang SC",system-ui,sans-serif;line-height:1.65}}
.wrap{{max-width:1080px;margin:0 auto;padding:34px 22px 56px}}
h1{{font-size:24px;margin:0 0 6px;letter-spacing:.3px}}
.sub{{color:#6b7078;font-size:13px;margin-bottom:8px}}
.badge{{display:inline-block;background:#28694f;color:#fff;font-size:12px;padding:3px 9px;margin-bottom:16px}}
.cards{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:18px 0 8px}}
.card{{background:#fff;border:1px solid #e6e3dc;padding:13px 14px}}
.k{{font-size:12px;color:#7c8188}} .v{{font-size:25px;font-weight:600;margin:3px 0 1px;font-variant-numeric:tabular-nums}}
.s{{font-size:12px;color:#8b9098}}
section{{margin-top:28px}} h2{{font-size:15px;margin:0 0 4px;padding-left:9px;border-left:3px solid #28694f}}
.note{{font-size:13px;color:#75797f;margin:2px 0 10px}}
.progress{{background:#eeece5;height:10px;margin:9px 0 5px}} .progress span{{display:block;height:10px;background:#28694f}}
.row{{display:flex;justify-content:space-between;color:#6b7078;font-size:12.5px}}
.spark{{width:100%;background:#fff;border:1px solid #ece9e2}}
table{{width:100%;border-collapse:collapse;font-size:13px;table-layout:fixed;margin-top:6px}}
th,td{{padding:8px 9px;border-bottom:1px solid #e8e5de;text-align:right;font-variant-numeric:tabular-nums;vertical-align:top}}
th:first-child,td:first-child{{text-align:left}}
thead th{{color:#6b7078;font-weight:500;border-bottom:1px solid #d8d5ce}}
td.hold{{text-align:left;font-family:Consolas,monospace;font-size:11.5px;word-break:break-word}}
.pos{{color:#28694f}} .neg{{color:#a9502f}}
.chips{{display:flex;flex-wrap:wrap;gap:8px;margin-top:8px}}
.chip{{background:#fff;border:1px solid #e0ddd6;padding:5px 10px;font-size:13px;font-family:Consolas,monospace}}
.status{{background:#fff;border:1px solid #e6e3dc;padding:12px 14px;margin-top:8px}}
.empty{{background:#fff;border:1px solid #ece9e2;padding:24px;text-align:center;color:#8b9098}}
.foot{{margin-top:34px;padding-top:14px;border-top:1px solid #e6e3dc;color:#7b8087;font-size:12.5px}}
@media(max-width:760px){{.cards{{grid-template-columns:repeat(2,1fr)}}}}
</style></head><body><div class="wrap">
<h1>{name} · 实盘跟踪</h1>
<div class="sub">{state['universe']} 只股票池 · 前 {top_frac:.0%}（{state['K']} 只）等权 · 每 {step} 日换仓 · 单边 {fee_bp:.0f}bp · 只做多 ·
首仓换仓日 {state['start']}（{html.escape(str(start_mode))}） · 数据截止 {state['data_as_of']}</div>
<div class="badge">前向模拟 · 不接券商 · 不下真单 · 不使用未来数据</div>
<div class="cards">{card_html}</div>
<section>
  <h2>仓位进度</h2>
  <div class="progress"><span style="width:{progress:.1f}%"></span></div>
  <div class="row"><span>已持有 {held} 个交易日</span><span>计划 {plan} 个交易日 · 剩余 {c['days_left']} 日</span></div>
  <div class="status"><b>{status}</b> · {action}<br>
  换仓日 {c['signal_date']} 收盘建仓；生效日 {c['effective_date'] or '下一交易日（待数据）'}{'（预计）' if c.get('effective_estimated') else ''}；到下一换仓日收盘后生成新仓，下一交易日生效。</div>
</section>
<section><h2>净值</h2><div class="note">首仓起点=1.0；实线为按日收盘估值的组合净值，样本较短时不年化。</div>{_sparkline(state['daily'])}</section>
<section><h2>当前持仓</h2>
<div class="note">目标权重为等权，现金 0；建仓日以来按收盘价估算，未计滑点与税费差异。</div>
<table><thead><tr><th>代码</th><th>目标权重</th><th>换仓日收盘</th><th>最新收盘</th><th>建仓日以来</th></tr></thead><tbody>{''.join(holding_rows)}</tbody></table>
</section>
<section><h2>换仓历史</h2>
<table><thead><tr><th>期</th><th>换仓日</th><th>生效日</th><th>持有</th><th>区间收益</th><th>状态</th><th>持仓</th></tr></thead><tbody>{''.join(block_rows)}</tbody></table>
</section>
<section><h2>最近日收益</h2>
<table><thead><tr><th>日期</th><th>组合</th><th>等权基准</th><th>净值</th><th>当前区块</th></tr></thead><tbody>{''.join(daily_rows)}</tbody></table>
</section>
<div class="foot">
口径：每个换仓日只用当日收盘及以前的行情计算目标仓，收益从下一交易日起计；到换仓日当天就生成新目标仓，未到下一换仓日继续持有。
首仓从现金建仓，按全额换手计一次单边成本；后续按实际换手计成本。前向模拟不接券商，未计滑点、冲击成本、税费差异。
组合来自历史筛选，存在样本内选择偏差；本页不构成投资建议。
</div>
</div></body></html>"""
    return page


# ---------------------------------------------------------------- CLI

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="combo-live", description="组合实盘版（前向模拟，不接券商）")
    ap.add_argument("--pack", required=True, help="组合 ID")
    ap.add_argument("--workbench", default=workbench.DEFAULT_ID)
    ap.add_argument("--start", default=None,
                    help="起始换仓日 YYYY-MM-DD；留空=接当前持仓；latest=最新交易日开首仓")
    ap.add_argument("--end", default=None, help="数据截止日，默认本地最新交易日")
    ap.add_argument("--refresh", action="store_true", help="续跑已有实盘，向最新数据延长")
    ap.add_argument("--run-id", default=None)
    args, _ = ap.parse_known_args(sys.argv[1:] if argv is None else argv)
    if args.refresh and args.start:
        print("--refresh 与 --start 不能同时使用；续跑会沿用原起始日。")
        return 2
    try:
        if args.refresh:
            st = refresh_live(args.pack, args.workbench, run_id=args.run_id, end=args.end)
            print(f"已刷新：{st['pack_id']} · 数据截止 {st['data_as_of']} · "
                  f"当前持有 {st['current']['held_days']}/{st['step']} 日")
        else:
            st = build_live(args.pack, args.workbench, start=args.start, end=args.end)
            print(f"已生成实盘：{st['pack_id']} · 首仓换仓日 {st['start']} · 数据截止 {st['data_as_of']}")
    except Exception as exc:
        print(f"实盘版失败：{exc}")
        return 2
    print(f"当前持仓：{', '.join(st['current']['holdings'])}")
    print(f"计划持有 {st['step']} 日；已实现 {st['current']['held_days']} 日；"
          f"剩余 {st['current']['days_left']} 日；当前区块 {_fmt_pct(st['current']['block_ret'])}")
    print("RUN_ID=" + str(st["run_id"]))
    print("REPORT_PATH=" + str(st["report_visual"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
