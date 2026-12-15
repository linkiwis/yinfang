"""候选因子静默库：按工作台保存“暂停使用 / 退回观察库”状态。

两种状态都不删除档案，只是让因子不再进入批量生成、单/多组合实测、
自动找搭配和本工作台评级重测。状态落在 `data/factor_silence/<wid>.json`，
与工作台一一对应。

- `paused`：暂停使用——因子仍留在候选库（「只看静默库」可见），恢复后重新参与。
- `returned`：退回观察库——因子移出候选库展示，回到观察库列表（标「已回观察库」），
  可随时「放回候选库」恢复；观察库全量实测仍会继续给它评级。

拦截口径统一走 `paused_ids()`（两者并集），所有下游无需区分。
"""
from __future__ import annotations

from .env import app_root

import json
from datetime import datetime
from pathlib import Path

from . import safeio

ROOT = app_root()
STORE = ROOT / "data" / "factor_silence"
SCHEMA = 2


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _valid_wid(wid: str | None) -> str:
    value = str(wid or "wb1").strip()
    if not value or "/" in value or "\\" in value or value in (".", ".."):
        raise ValueError(f"非法工作台 ID：{wid!r}")
    return value


def path(wid: str) -> Path:
    return STORE / f"{_valid_wid(wid)}.json"


def _empty(wid: str) -> dict:
    return {"schema": SCHEMA, "workbench": _valid_wid(wid), "updated": "",
            "paused": {}, "returned": {}}


def _clean_map(raw) -> dict[str, dict]:
    out: dict[str, dict] = {}
    if not isinstance(raw, dict):
        return out
    for fid, item in raw.items():
        key = str(fid or "").strip()
        if not key:
            continue
        if item is True:
            item = {}
        if not isinstance(item, dict):
            item = {}
        out[key] = {
            "at": str(item.get("at") or ""),
            "note": str(item.get("note") or "手动暂停"),
        }
    return out


def _clean(doc: dict, wid: str) -> dict:
    out = _empty(wid)
    if not isinstance(doc, dict):
        return out
    out["updated"] = str(doc.get("updated") or "")
    out["paused"] = _clean_map(doc.get("paused"))
    out["returned"] = _clean_map(doc.get("returned"))
    return out


def load(wid: str) -> dict:
    """读取本工作台静默表；损坏文件隔离后回退 .bak，不静默清空。"""
    wid = _valid_wid(wid)
    p = path(wid)
    if not p.exists():
        return _empty(wid)
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
        # 语法合法但结构不对（根节点不是对象、paused 不是对象）同样视为损坏，
        # 否则会被当成空表并在下一次写入时静默覆盖原文件。
        if not isinstance(doc, dict):
            raise ValueError("静默库根节点不是对象")
        if not isinstance(doc.get("paused", {}), dict):
            raise ValueError("静默库 paused 不是对象")
        return _clean(doc, wid)
    except (OSError, ValueError):
        safeio.quarantine(p)
        bak = safeio.bak_path(p)
        if bak.exists():
            try:
                doc = json.loads(bak.read_text(encoding="utf-8"))
                return _clean(doc, wid)
            except (OSError, ValueError):
                pass
        return _empty(wid)


def save(doc: dict, wid: str) -> Path:
    wid = _valid_wid(wid)
    clean = _clean(doc, wid)
    clean["updated"] = clean.get("updated") or _now()
    p = path(wid)
    safeio.atomic_write_text(p, json.dumps(clean, ensure_ascii=False, indent=1) + "\n")
    return p


def paused_only_ids(wid: str) -> set[str]:
    """仅「暂停使用」的因子。"""
    return set(load(wid).get("paused", {}))


def returned_ids(wid: str) -> set[str]:
    """「退回观察库」的因子。"""
    return set(load(wid).get("returned", {}))


def paused_ids(wid: str) -> set[str]:
    """拦截口径：暂停 + 退回观察库 的并集（所有不可用因子）。"""
    doc = load(wid)
    return set(doc.get("paused", {})) | set(doc.get("returned", {}))


def entries(wid: str) -> dict[str, dict]:
    return dict(load(wid).get("paused", {}))


def returned_entries(wid: str) -> dict[str, dict]:
    return dict(load(wid).get("returned", {}))


def is_paused(wid: str, fid: str) -> bool:
    return str(fid) in paused_ids(wid)


def is_returned(wid: str, fid: str) -> bool:
    return str(fid) in returned_ids(wid)


def pause(wid: str, fid: str, note: str = "手动暂停") -> dict:
    """暂停一个因子；已暂停则保持原时间，不重复写入。"""
    wid = _valid_wid(wid)
    fid = str(fid or "").strip()
    if not fid:
        raise ValueError("因子 ID 不能为空")
    doc = load(wid)
    if fid not in doc["paused"]:
        doc["paused"][fid] = {"at": _now(), "note": str(note or "手动暂停")}
        doc["updated"] = _now()
        save(doc, wid)
    return doc


def return_to_obs(wid: str, fid: str, note: str = "放回观察库") -> dict:
    """把因子放回观察库：移出候选库展示、拦截使用，但不删档案。

    观察库全量实测仍会继续给它评级；可随时 resume 放回候选库。
    """
    wid = _valid_wid(wid)
    fid = str(fid or "").strip()
    if not fid:
        raise ValueError("因子 ID 不能为空")
    doc = load(wid)
    if fid not in doc["returned"]:
        doc["returned"][fid] = {"at": _now(), "note": str(note or "放回观察库")}
        doc["paused"].pop(fid, None)
        doc["updated"] = _now()
        save(doc, wid)
    return doc


def resume(wid: str, fid: str) -> dict:
    """恢复使用：同时清除暂停与退回观察库状态，因子重新进入候选库。"""
    wid = _valid_wid(wid)
    fid = str(fid or "").strip()
    doc = load(wid)
    changed = False
    if fid in doc["paused"]:
        doc["paused"].pop(fid, None)
        changed = True
    if fid in doc["returned"]:
        doc["returned"].pop(fid, None)
        changed = True
    if changed:
        doc["updated"] = _now()
        save(doc, wid)
    return doc


def toggle(wid: str, fid: str, note: str = "手动暂停") -> tuple[bool, dict]:
    """返回 (操作后是否不可用, 最新表)。"""
    if is_paused(wid, fid):
        return False, resume(wid, fid)
    return True, pause(wid, fid, note=note)


def filter_ids(wid: str, ids) -> list[str]:
    """按原顺序返回未被静默/退回的因子 ID。"""
    silent = paused_ids(wid)
    return [str(fid) for fid in ids if str(fid) not in silent]


def blocked(wid: str, ids) -> list[str]:
    """返回与静默库相交的因子 ID（去重保序）。"""
    silent = paused_ids(wid)
    return [str(fid) for fid in dict.fromkeys(str(x) for x in ids) if str(fid) in silent]


def summary(wid: str) -> dict:
    doc = load(wid)
    paused = doc.get("paused", {})
    returned = doc.get("returned", {})
    return {"workbench": _valid_wid(wid),
            "count": len(paused) + len(returned),
            "paused_count": len(paused), "returned_count": len(returned),
            "updated": doc.get("updated", ""),
            "ids": list(paused) + list(returned)}
