"""从真实运行时间冻结纸面信号。市场结果与信号分别保存，漏跑日延续已有仓位。"""
from __future__ import annotations

from .env import app_root

from datetime import date, datetime, time, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from . import sizing_ledger as ledger
from .sizing_validation import local_spy
from .trading_cost import one_way_bps

PROJECT = app_root()
SHADOW_ROOT = PROJECT / "research/results/20261107_b/shadow"
SCOPED_SHADOW_ROOT = PROJECT / "research/results/model_scope_v1/shadow"
IDS = ("kelly_conf5", "kelly_equal", "best", "bh", "bh_risk", "cash")
NY = ZoneInfo("America/New_York")
POLICY = "recorded-next-close-v1"


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _put_once(path, value):
    """同卷一次提交完整文件。并发或重跑保留最先写入的快照。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp = Path(tmp.name)
        tmp.write(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2).encode("utf-8"))
    try:
        if os.name == "nt":
            os.rename(temp, path)  # Windows 的 rename 在目标存在时失败。
        else:
            os.link(temp, path)
        return True
    except FileExistsError:
        return False
    finally:
        temp.unlink(missing_ok=True)


def _profile_dir(cfg, root):
    name = str(cfg.get("active_profile") or "默认")
    if name in (".", "..") or any(c in name for c in '\\/:*?"<>|'):
        raise ValueError("影子记录组合名无效")
    return Path(root) / name


def signature(cfg):
    from .shadow_compat import EQUIVALENT_8111, VERIFIED_BATCH
    from .sizing_model8_compat import legacy_sources

    settings = {key: cfg.get(key) for key in ("enabled_models", "model", "backtest", "trading_cost",
                                               "risk_free_rate_annual", "benchmark")}
    settings["symbols"] = [w["symbol"] for w in cfg["watchlist"]]
    from .factor_pool import binding
    settings['factor_combination'] = (cfg.get('_launch_plan') or {}).get(
        'factor_combination', binding(cfg, cfg.get('active_profile','默认')))
    runtime = cfg.get('_factor_runtime') or {}
    # 不纳入随新行情每日改变的缓存key/目录，否则前瞻记录每天都会失配。
    settings['factor_definition'] = {k: runtime.get(k) for k in ('id','definition')}
    files = ("sizing_daily", "sizing_methods", "sizing_validation", "sizing_ledger", "sizing_shadow", "daily_best",
             "daily_snapshots", "launch_sets",
             "models", "model_registry", "ml_model", "nn_model", "backtest", "indicators",
             "corporate_actions", "trading_cost", "kelly_sizing", "credit_score", "predictor",
             "model_output", "factor_runtime", "factor_learning", "factor_operators", "factor_pool")
    paths = [PROJECT / "us_stock_predictor" / f"{name}.py" for name in files]
    paths += sorted((PROJECT / "models_plugins").glob("*.py"))
    paths.append(PROJECT/'us_stock_predictor/r15_factor_pack.json')
    hashes = {p.name: sha256(data).hexdigest() for p, data in legacy_sources(paths)}
    batch_paths = [PROJECT / "us_stock_predictor" / name for name in VERIFIED_BATCH]
    batch_hashes = {p.name: sha256(data).hexdigest() for p, data in legacy_sources(batch_paths)}
    # 仅这次经过逐项对账的调度重排兼容原冻结指纹。后续任一源码变化仍触发保护。
    compatible = (batch_hashes == VERIFIED_BATCH and
                  all(hashes.get(name) == pair[0] for name, pair in EQUIVALENT_8111.items()))
    digest = sha256(json.dumps(settings, sort_keys=True, ensure_ascii=False).encode("utf-8"))
    for p in paths:
        digest.update(p.name.encode("utf-8"))
        value = EQUIVALENT_8111[p.name][1] if compatible and p.name in EQUIVALENT_8111 else hashes[p.name]
        digest.update(bytes.fromhex(value))
    if not compatible:
        for name, value in batch_hashes.items():
            digest.update(name.encode("utf-8"))
            digest.update(bytes.fromhex(value))
    return digest.hexdigest()


def _before_execution(recorded_at, execution_day):
    # 普通收盘为纽约 16:00，短市可提前至 13:00。保守用 13:00 防事后补写。
    cutoff = datetime.combine(date.fromisoformat(execution_day), time(13), NY)
    return datetime.fromisoformat(recorded_at) < cutoff


def initialize(cfg, wf, frames, *, root=SHADOW_ROOT, now=None):
    now = now or datetime.now(timezone.utc)
    folder = _profile_dir(cfg, root)
    _put_once(folder / "freeze.json", {"policy": POLICY, "created_at": now.isoformat(),
              "origin": wf["dates"][-1], "signature": signature(cfg), "watch": wf["watch"],
              "rf_annual": wf["rf_annual"], "ids": list(IDS),
              "rates": [one_way_bps(cfg, s) * 1e-4 for s in wf["watch"]],
              "spy_rate": one_way_bps(cfg, "SPY") * 1e-4,
              "checkpoint_sessions": 60, "relative_volatility_tolerance": .10})
    return record(cfg, wf, frames, root=root, now=now)


def record_scoped(cfg, wf, frames, *, root=SCOPED_SHADOW_ROOT, now=None):
    """启用新口径前瞻记录。仅接受实际运行时最新已收盘的行情和新口径帧。"""
    from .datastore import latest_closed_trading_day
    now = now or datetime.now(timezone.utc)
    latest = wf["dates"][-1]
    if latest != latest_closed_trading_day(now).isoformat():
        raise ValueError("新影子记录等待最新已收盘行情")
    if now < datetime.combine(date.fromisoformat(latest), time(16), NY):
        raise ValueError("新影子记录等待收盘确认时点")
    if (not all(sid in wf["targets"] for sid in IDS)
            or not all(sym in frames and "consensus_p" in frames[sym] for sym in wf["watch"])):
        raise ValueError("新影子记录需要模型5、对照账本和新口径日度帧")
    folder = _profile_dir(cfg, root)
    if (folder / "freeze.json").is_file():
        status = record(cfg, wf, frames, root=root, now=now)
    else:
        status = initialize(cfg, wf, frames, root=root, now=now)
    return {**status, "series": "有效预测名单 v1"}


def record(cfg, wf, frames, *, root=SHADOW_ROOT, now=None):
    """接收常规运行的最新信号，只在收盘后实际观察时写入。"""
    now = now or datetime.now(timezone.utc)
    folder = _profile_dir(cfg, root)
    freeze_path = folder / "freeze.json"
    if not freeze_path.is_file():
        return None
    freeze = _json(freeze_path)
    if freeze["signature"] != signature(cfg) or wf["watch"] != freeze["watch"]:
        raise ValueError("影子配置或代码已改变，原冻结记录继续保留")
    grid, rows, returns = ledger.align_frames(frames, freeze["watch"])
    dates = grid.strftime("%Y-%m-%d").tolist()
    if dates != wf["dates"]:
        raise ValueError("影子输入与已结算日历不一致")
    latest = dates[-1]
    normal_close = datetime.combine(date.fromisoformat(latest), time(16), NY)
    if now < normal_close:
        raise ValueError("最新影子信号尚未到保守收盘确认时点")
    signal = {sid: wf["targets"][sid][-1].tolist() for sid in freeze["ids"]}
    marks = sorted((folder / "market").glob("*.json"))
    last = marks[-1].stem if marks else freeze["origin"]
    if last not in dates:
        raise ValueError("影子市场记录和现有行情缺少衔接日")
    start = dates.index(last)
    spy = local_spy(grid[start:], total=False) if start < len(dates) - 1 else None
    for i in range(start, len(dates) - 1):
        _put_once(folder / "market" / f"{dates[i + 1]}.json",
                  {"start": dates[i], "end": dates[i + 1], "observed_at": now.isoformat(),
                   "returns": returns[i].tolist(), "available": (rows[i] >= 0).tolist(),
                   "spy_price_return": float(spy[0][i - start]) if spy is not None else None})
    _put_once(folder / "signals" / f"{latest}.json",
              {"date": latest, "recorded_at": now.isoformat(), "targets": signal})
    return review(folder)


def review(folder):
    """复算已兑现记录。实际时间晚于成交截止的历史信号自动排除。"""
    folder = Path(folder)
    freeze = _json(folder / "freeze.json")
    marks = [_json(p) for p in sorted((folder / "market").glob("*.json"))]
    signals = {p.stem: _json(p) for p in (folder / "signals").glob("*.json")}
    dates = [freeze["origin"]] + [m["end"] for m in marks]
    if any(m["start"] != day for m, day in zip(marks, dates)):
        raise ValueError("影子市场记录缺少区间")
    n, assets = len(marks), len(freeze["watch"])
    targets = {sid: np.full((n + 1, assets), np.nan) for sid in freeze["ids"]}
    executed_days, late, missed = [], 0, 0
    for i in range(n - 1):
        sig = signals.get(dates[i])
        if sig is None:
            missed += 1
        elif not _before_execution(sig["recorded_at"], dates[i + 1]):
            late += 1
        else:
            executed_days.append(i + 1)
            for sid, arr in targets.items():
                arr[i] = sig["targets"][sid]
    moves = np.array([m["returns"] for m in marks]).reshape(n, assets)
    rows = np.full((n + 1, assets), -1)
    for i, m in enumerate(marks):
        rows[i] = np.where(m["available"], 0, -1)
    grid = pd.DatetimeIndex(dates)
    first = executed_days[0] if executed_days else n
    result = {}
    for sid, weights in targets.items():
        curve, book, _, _ = ledger.settle(grid, rows, moves, weights, np.array(freeze["rates"]), hold_missing=True)
        m = ledger.metrics(grid[first:], curve[first:], book.iloc[first:], freeze["rf_annual"])
        result[sid] = {k: float(v) if np.isfinite(v) else None for k, v in m.items()}
    market = [m.get("spy_price_return") for m in marks]
    if market and all(x is not None for x in market):
        market_target = np.full((n + 1, 1), np.nan)
        market_target[[day - 1 for day in executed_days], 0] = 1.
        curve, book, _, _ = ledger.settle(grid, np.arange(n + 1)[:, None], np.array(market)[:, None],
                                         market_target, np.array([freeze["spy_rate"]]), hold_missing=True)
        m = ledger.metrics(grid[first:], curve[first:], book.iloc[first:], freeze["rf_annual"])
        result["spy_price"] = {k: float(v) if np.isfinite(v) else None for k, v in m.items()}
    active_vol, base_vol = result["kelly_conf5"]["vol"], result["bh_risk"]["vol"]
    vol_gap = (active_vol / base_vol - 1) if active_vol is not None and base_vol else None
    return {"frozen_at": freeze["created_at"], "origin": dates[0], "as_of": dates[-1],
            "recorded_signals": len(signals), "settled_signals": len(executed_days),
            "late_signals": late, "missing_signals": missed, "sessions_since_first_execution": n - first,
            "checkpoint_sessions": freeze["checkpoint_sessions"],
            "checkpoint_reached": n - first >= freeze["checkpoint_sessions"],
            "realized_volatility_gap_ratio": vol_gap,
            "volatility_within_tolerance": (abs(vol_gap) <= freeze["relative_volatility_tolerance"]
                                            if vol_gap is not None else None), "metrics": result}
