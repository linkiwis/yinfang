"""因子标签读取：把 data/factor_taxonomy.json 的 12 维标签压缩成列表里能看的一行。

维度（顺序固定）：风格 / 等级 / 窗口档 / 计算类型 / 方向 / 冗余。
没有建档的因子（2008 条 catalog 里绝大多数）返回空串，界面上显示 —。
"""
from __future__ import annotations

from .env import app_root

import json
from functools import lru_cache
from pathlib import Path

TAXONOMY = app_root() / "data" / "factor_taxonomy.json"

def _win(v):
    v = str(v or "")
    for k in ("短", "中", "长"):
        if v.startswith(k):
            return k
    return "—"
_LVL = {"高": "高", "中": "中", "低": "低", "淘汰": "淘汰"}
_DIR = {"正向": "正", "反向": "反", "中性": "中"}


@lru_cache(maxsize=1)
def _table() -> dict:
    try:
        raw = json.loads(TAXONOMY.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return {f.get("id"): f for f in raw.get("factors", []) if f.get("id")}


def info(fid: str) -> dict:
    return _table().get(str(fid).upper(), {}) or _table().get(fid, {}) or {}


def compact(fid: str) -> str:
    """一行标签，例如「区间 · 中 · 短 · 时序 · 反」。"""
    f = (table or {}).get(fid) or info(fid)
    if not f:
        return "—"
    bits = [
        f.get("风格") or "—",
        _LVL.get(f.get("等级"), f.get("等级") or "—") + "级",
        _win(f.get("窗口档")) + "窗",
        f.get("计算类型") or "—",
        _DIR.get(f.get("方向"), f.get("方向") or "—"),
    ]
    red = str(f.get("冗余") or "")
    if red and red not in ("无", "唯一", "none", "None", "—"):
        bits.append(red.replace("重复于 ", "重复:") if red.startswith("重复于") else "冗余")
    return " · ".join(bits)


def label(fid: str, name: str | None = None) -> str:
    """名字带上标签：「上行波动占比（vol_rvup_20）｜ 波动 · 中 · 短 · 时序 · 正」。"""
    f = (table or {}).get(fid) or info(fid)
    nm = name or f.get("中文名") or fid
    t = compact(fid)
    return f"{nm}（{fid}）｜ {t}" if t and t != "—" else f"{nm}（{fid}）"


def full(fid: str, table: dict | None = None) -> str:
    """详情面板用的多行全标签。"""
    f = dict((table or {}).get(fid) or info(fid) or {})
    if not f:
        return "该因子未建档（仅存在于因子目录，未做过分级与相关性检验）。"
    # 执行状态以运行层为准，避免历史档案的“可执行:false”压过新接的执行器
    from . import factor_registry
    if factor_registry.is_runnable(fid):
        f["可执行"] = True
        f["执行状态"] = "已接执行器"
        if f.get("数据依赖") in (None, "", "—", "研究值"):
            if fid in factor_registry.CROSS_SCOPE:
                f["数据依赖"] = "OHLCV+同日截面"
            elif fid == "a360_vwap_29":
                f["数据依赖"] = "OHLCV+成交额"
            else:
                f["数据依赖"] = "OHLCV"
    keep = ["中文名", "风格", "原风格", "风格细分", "家族", "窗口档", "计算类型", "数据依赖",
            "等级", "原评级", "方向", "作用期限", "覆盖档", "冗余", "生产状态",
            "状态", "晋级状态", "风格上限", "可执行", "执行状态", "评级依据"]
    lines = []
    for k in keep:
        v = f.get(k, "—")
        if v in (None, "", "—"):
            continue
        if k == "可执行":
            v = "是" if v in (True, "是", "true", "True", 1) else "否"
        lines.append(f"{k}：{v}")
    if f.get("评分") is not None:
        lines.append(f"评分：{f.get('评分')}")
    return "\n".join(lines)

