"""组合区块进度：当前建仓日、已持有交易日、下一换仓日与生效日。

口径与 cs_combo 一致：t 日收盘价就是本期建仓/换仓价，t 日不是“信号日”，
而是当前建仓日；收益从 t+1 起计，t 日本身不算第 1 个持有日。
下一个换仓日优先取本地已落库的第 t+step 个交易日；本地数据不够时
用工作日推算并标记 estimated，页面必须显示“预计”。
"""
from __future__ import annotations

import pandas as pd


def _date_index(values) -> pd.DatetimeIndex:
    if isinstance(values, pd.DatetimeIndex):
        idx = values
    else:
        idx = pd.DatetimeIndex(pd.to_datetime(list(values)))
    return pd.DatetimeIndex(idx).normalize().drop_duplicates().sort_values()


def _next_effective(dts: pd.DatetimeIndex, next_ts: pd.Timestamp, end_ts: pd.Timestamp) -> tuple[pd.Timestamp, bool]:
    """给定日期之后第一个交易日；本地没有落库时按工作日推算并标预计。"""
    following = dts[dts > next_ts]
    if len(following) and following[0] <= end_ts:
        return following[0], False
    return next_ts + pd.offsets.BDay(1), True


def last_block_progress(dates, start, step, data_end=None) -> dict:
    """返回最后一个区块的进度。

    dates: 本地交易日序列（含当前建仓日和数据末日）
    start: 最后一个区块的建仓日（t 日收盘换仓）
    step: 换仓天数
    data_end: 数据截止日；省略时取 dates[-1]
    """
    step = max(1, int(step or 1))
    dts = _date_index(dates)
    if not len(dts) or not start:
        return {
            "held_days": 0,
            "planned_days": step,
            "days_left": step,
            "status": "unknown",
            "start_date": None,
            "effective_date": None,
            "effective_estimated": True,
            "next_signal_date": None,
            "next_signal_estimated": True,
            "next_effective_date": None,
            "next_effective_estimated": True,
        }

    start_ts = pd.Timestamp(start).normalize()
    end_ts = pd.Timestamp(data_end).normalize() if data_end else dts[-1]
    if end_ts > dts[-1]:
        end_ts = dts[-1]

    after = dts[(dts > start_ts) & (dts <= end_ts)]
    held = min(step, int(len(after)))
    status = "pending" if held <= 0 else ("open" if held < step else "closed")

    pos = int(dts.searchsorted(start_ts, side="left"))
    next_pos = pos + step
    if pos < len(dts) and dts[pos] == start_ts and next_pos < len(dts):
        next_ts = dts[next_pos]
        estimated = bool(next_ts > end_ts)
    else:
        need = max(1, step - held)
        next_ts = end_ts + pd.offsets.BDay(need)
        estimated = True

    current_eff, current_eff_estimated = _next_effective(dts, start_ts, end_ts)
    next_eff, next_eff_estimated = _next_effective(dts, next_ts, end_ts)

    return {
        "held_days": int(held),
        "planned_days": int(step),
        "days_left": max(0, int(step) - int(held)),
        "status": status,
        "start_date": start_ts.date().isoformat(),
        "effective_date": current_eff.date().isoformat(),
        "effective_estimated": bool(current_eff_estimated),
        "next_signal_date": next_ts.date().isoformat(),
        "next_signal_estimated": bool(estimated),
        "next_effective_date": next_eff.date().isoformat(),
        "next_effective_estimated": bool(next_eff_estimated),
    }


def _short_date(value: str | None) -> str:
    if not value:
        return "待下一交易日"
    text = str(value)
    return text[5:10] if len(text) >= 10 else text


def format_progress(progress: dict | None, short: bool = False) -> str:
    """给页面用的一句话；short=True 时日期只显示 MM-DD。"""
    if not progress:
        return ""
    held = int(progress.get("held_days") or 0)
    planned = int(progress.get("planned_days") or 0)
    status = str(progress.get("status") or "")
    nxt = progress.get("next_signal_date")

    if status == "pending":
        start = progress.get("start_date")
        eff = progress.get("effective_date")
        start_text = _short_date(start) if short else (start or "待下一交易日")
        eff_text = _short_date(eff) if short else (eff or "待下一交易日")
        eff_suffix = "（预计）" if bool(progress.get("effective_estimated", True)) and eff else ""
        next_text = _short_date(nxt) if short else (nxt or "")
        next_suffix = "（预计）" if bool(progress.get("next_signal_estimated", True)) and nxt else ""
        next_bit = f" · 下次换仓 {next_text}{next_suffix}" if next_text else ""
        return f"本期 {start_text} 收盘建仓 · {eff_text} 生效{eff_suffix}{next_bit}"

    if status == "closed":
        nxt_text = _short_date(nxt) if short else (nxt or "待下一交易日")
        nxt_est = bool(progress.get("next_signal_estimated", True))
        nxt_suffix = "（预计）" if nxt_est and nxt else ""
        eff = progress.get("next_effective_date")
        if not eff and nxt:
            eff = (pd.Timestamp(nxt) + pd.offsets.BDay(1)).date().isoformat()
        eff_text = _short_date(eff) if short else (eff or "待下一交易日")
        estimated = bool(progress.get("next_effective_estimated", True))
        suffix = "（预计）" if estimated and eff else ""
        return f"已持有 {held}/{planned} 日 · {nxt_text} 收盘换仓{nxt_suffix} · {eff_text} 生效{suffix}"

    nxt_text = _short_date(nxt) if short else (nxt or "待下一交易日")
    estimated = bool(progress.get("next_signal_estimated"))
    suffix = "（预计）" if estimated and nxt else ""
    return f"已持有 {held}/{planned} 日 · 下一换仓 {nxt_text}{suffix}"
