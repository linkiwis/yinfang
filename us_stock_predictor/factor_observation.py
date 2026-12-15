"""观察库自动评级档案：按工作台实测后给观察库因子贴 A/B/C/D/E 标签。

存储与候选档案分开：
- `data/factor_taxonomy.json` 仍是 53 项人工候选基线，不改写；
- `data/observation_taxonomy/<wid>.json` 保存观察库全量评级；
- 新出现的 A/B 级由界面询问“加入候选库还是留在观察库”，选不加入则写入
  静默库，本模块按静默过滤，不再晋级展示；已暂停或退回观察库的因子不再
  重复询问；C 级只贴标签；D/E 留在观察库。
  观察库晋级项若没有执行器，只做只读展示，不能加入组合。
"""
from __future__ import annotations

from .env import app_root

import json
from pathlib import Path

ROOT = app_root()
STORE = ROOT / "data" / "observation_taxonomy"


def _read(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def load(wid: str) -> dict | None:
    return _read(STORE / f"{wid}.json")


def ratings(wid: str) -> dict:
    doc = load(wid) or {}
    return {str(f.get("id")): f for f in doc.get("factors", []) if f.get("id")}


def info(fid: str, wid: str) -> dict:
    return ratings(wid).get(str(fid), {})


def grade(fid: str, wid: str) -> str:
    return str(info(fid, wid).get("原评级") or "")


def counts(wid: str) -> dict:
    out = {g: 0 for g in "ABCDE"}
    for row in ratings(wid).values():
        g = str(row.get("原评级") or "")
        if g in out:
            out[g] += 1
    return out


def _curated(wid: str) -> dict | None:
    """读取晋级去重档案；档案缺失或评级日期变了，就在内存重建一次。"""
    try:
        from . import observation_curation
        doc = observation_curation.load(wid)
        if doc and doc.get("source_updated") == str((load(wid) or {}).get("updated") or ""):
            return doc
        return observation_curation.curate(wid, write=False)
    except Exception:
        return None


def promoted_rows(wid: str, base_ids: set[str]) -> list[dict]:
    """A/B 级、已实测、且不在 53 项人工基线里的观察库因子。

    如果已有晋级去重档案，只返回去重后的 kept；风格用档案里的归类。
    被暂停（静默库）或退回观察库的观察库因子不晋级展示——用户选“不加入”
    或“放回观察库”后在这里过滤。
    """
    try:
        from . import factor_silence
        paused = factor_silence.paused_ids(wid)
    except Exception:
        paused = set()
    cur = _curated(wid)
    if cur is not None and "kept_ids" in cur:
        rows = []
        all_rows = ratings(wid)
        for fid in cur.get("kept_ids", []):
            if fid in paused:
                continue
            row = all_rows.get(str(fid))
            if not row or row.get("状态") != "已测":
                continue
            r = dict(row)
            r["原风格"] = str(row.get("风格") or "")
            r["风格"] = str(cur.get("styles_by_id", {}).get(fid) or row.get("风格") or "其他")
            r["晋级状态"] = "已去重"
            r["风格上限"] = int(cur.get("style_cap") or 30)
            rows.append(r)
        return rows
    out = []
    for row in ratings(wid).values():
        if row.get("id") in base_ids:
            continue
        if row.get("id") in paused:
            continue
        if row.get("状态") != "已测":
            continue
        if str(row.get("原评级") or "") not in ("A", "B"):
            continue
        out.append(dict(row))
    return out


def new_promotions(wid: str, prior_ids: set[str],
                   base_ids: set[str] | None = None) -> list[dict]:
    """本次观察库评级中新出现的、通过晋级去重的 A/B 项。

    只在 curation 的 kept 里找：与候选库已有因子（53 基线 + 已晋级）同系列或
    |r|>=0.95 近重复的重复项、以及被暂停/退回观察库的已决定项都不会再询问。
    """
    if base_ids is None:
        from . import factor_retest
        base_ids = {f["id"] for f in factor_retest.base_payload().get("factors", [])
                    if f.get("id")}
    try:
        from . import factor_silence
        decided = factor_silence.paused_ids(wid)
    except Exception:
        decided = set()
    cur = _curated(wid)
    allowed = set(cur.get("kept_ids") or []) if cur is not None else None
    out = []
    for row in ratings(wid).values():
        fid = str(row.get("id") or "")
        if fid in base_ids or fid in prior_ids or fid in decided:
            continue
        if allowed is not None and fid not in allowed:
            continue
        if row.get("状态") != "已测":
            continue
        if str(row.get("原评级") or "") not in ("A", "B"):
            continue
        out.append(dict(row))
    out.sort(key=lambda r: (0 if r.get("原评级") == "A" else 1, -abs(float(r.get("IC中性") or 0))))
    return out


def merge_into(payload: dict, wid: str) -> dict:
    """把观察库 A/B 晋级项追加到候选表；不覆盖基线原行。"""
    if not payload:
        return payload
    base_rows = list(payload.get("factors", []))
    base_ids = {str(f.get("id")) for f in base_rows if f.get("id")}
    extra = promoted_rows(wid, base_ids)
    if not extra:
        return payload
    out = dict(payload)
    out["factors"] = base_rows + extra
    cur = _curated(wid) or {}
    out["observation_promoted"] = len(extra)
    out["observation_raw_promoted"] = int(cur.get("raw_promoted") or len(extra))
    out["observation_deduped"] = bool(cur.get("kept_ids"))
    out["observation_workbench"] = wid
    return out


def full(fid: str, wid: str) -> str:
    row = info(fid, wid)
    if not row:
        return "该因子未做本工作台自动评级。"
    keep = ["中文名", "风格", "原风格", "家族", "等级", "原评级", "方向", "作用期限",
            "覆盖档", "IC中性", "t中性", "分层单调", "分段一致", "状态",
            "晋级状态", "风格上限", "可执行", "执行状态", "评级依据"]
    lines = [f"{k}：{row.get(k, '—')}" for k in keep if row.get(k) not in (None, "", "—")]
    return "\n".join(lines)


def save(wid: str, payload: dict) -> Path:
    STORE.mkdir(parents=True, exist_ok=True)
    path = STORE / f"{wid}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)
    return path
