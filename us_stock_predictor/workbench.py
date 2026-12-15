"""多工作台：每个工作台一套标的池与独立报告目录。

设计：
- 工作台1（wb1）固定映射原有 27 只可回测标的，报告仍写在 reports/ 根下，历史数据不迁移；
- 工作台2、3…（wb2、wb3…）各自保存标的池，报告写在 reports/workbenches/<id>/；
- 组合规格（data/factor_packs/*.json）带 workbench 标记按工作台隔离，只能在本工作台发现和修改；
  历史无标记规格默认归属 wb1。
"""
from __future__ import annotations

from .env import app_root

import json
from copy import deepcopy
from datetime import datetime
from pathlib import Path

ROOT = app_root()
WB_DIR = ROOT / "data" / "workbenches"
DEFAULT_ID = "wb1"


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _cfg_symbols(cfg: dict) -> list[str]:
    from .cs_screen import UNIVERSE_EXCLUDE
    seen = []
    for w in cfg.get("watchlist", []):
        sym = str(w.get("symbol") or "").upper()
        if not sym or sym in UNIVERSE_EXCLUDE or sym in seen:
            continue
        seen.append(sym)
    return seen


def _atomic_write(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def ensure(cfg: dict | None = None) -> dict:
    """保证 wb1 存在；只用当前配置初始化，不改写已有文件。"""
    WB_DIR.mkdir(parents=True, exist_ok=True)
    path = WB_DIR / f"{DEFAULT_ID}.json"
    if path.exists():
        return load(DEFAULT_ID)
    if cfg is None:
        from .config import load_config
        cfg = load_config()
    symbols = _cfg_symbols(cfg)
    doc = {"id": DEFAULT_ID, "name": f"工作台1 · 现有{len(symbols)}只", "symbols": symbols,
           "created": _now(), "note": "原工作台，沿用 reports/ 根目录历史数据", "default": True}
    _atomic_write(path, doc)
    return doc


def load(wid: str) -> dict:
    path = WB_DIR / f"{wid}.json"
    if not path.exists():
        # 软件版：首次运行没有工作台文件时自动落到默认工作台，不中断流程
        if str(wid) == DEFAULT_ID:
            return ensure()
        return {"id": str(wid), "name": str(wid), "symbols": [], "created": _now()}
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc.setdefault("id", wid)
    doc.setdefault("symbols", [])
    return doc


def load_all(cfg: dict | None = None) -> dict[str, dict]:
    ensure(cfg)
    out = {}
    for path in sorted(WB_DIR.glob("*.json")):
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        wid = str(doc.get("id") or path.stem)
        doc.setdefault("symbols", [])
        out[wid] = doc
    return out


def save(doc: dict) -> Path:
    wid = str(doc["id"])
    doc["symbols"] = list(dict.fromkeys(str(s).upper() for s in doc.get("symbols") or [] if str(s).strip()))
    doc.setdefault("created", _now())
    path = WB_DIR / f"{wid}.json"
    _atomic_write(path, doc)
    return path


def create(name: str, symbols: list[str] | None = None, cfg: dict | None = None) -> dict:
    existing = load_all(cfg)
    n = 1
    while f"wb{n}" in existing:
        n += 1
    wid = f"wb{n}"
    symbols = list(symbols or [])
    doc = {"id": wid, "name": name.strip() or f"工作台{n}", "symbols": symbols,
           "created": _now(), "note": "新建工作台，报告独立存放"}
    save(doc)
    return doc


def set_symbols(wid: str, symbols: list[str]) -> dict:
    doc = load(wid)
    doc["symbols"] = symbols
    save(doc)
    return doc


def rename(wid: str, name: str) -> dict:
    """改名只改显示名，id 不变；组合规格/报告目录都按 id 关联，不受影响。"""
    doc = load(wid)
    doc["name"] = (name or "").strip() or doc.get("name") or wid
    save(doc)
    return doc


def delete(wid: str) -> Path:
    """删除工作台：wb1 是默认工作台，拒绝删除；文件移入 _deleted 可恢复。

    只删工作台 json，报告目录与组合规格由调用方决定如何处理。
    """
    if wid == DEFAULT_ID:
        raise ValueError("默认工作台 wb1 不能删除")
    path = WB_DIR / f"{wid}.json"
    if not path.exists():
        raise FileNotFoundError(f"工作台不存在：{wid}")
    backup_dir = WB_DIR / "_deleted"
    backup_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    dest = backup_dir / f"{stamp}_{wid}.json"
    n = 1
    while dest.exists():
        dest = backup_dir / f"{stamp}_{n}_{wid}.json"
        n += 1
    path.rename(dest)
    return dest


def cfg_for(wid: str | None, cfg: dict | None = None) -> dict:
    """返回把 watchlist 换成该工作台标的池的配置副本，不写 config.json。"""
    if cfg is None:
        from .config import load_config
        cfg = load_config()
    if not wid:
        return cfg
    doc = load(wid)
    known = {str(w.get("symbol") or "").upper(): w for w in cfg.get("watchlist", [])}
    watch = []
    for sym in doc.get("symbols", []):
        s = str(sym).upper()
        item = deepcopy(known.get(s)) or {"symbol": s, "aliases": []}
        item["symbol"] = s
        watch.append(item)
    local = deepcopy(cfg)
    local["watchlist"] = watch
    # 自定义工作台允许 ETF/基准类代码，不再套用原 27 只的排除表
    local["_allow_all_symbols"] = wid != DEFAULT_ID
    local["_workbench"] = wid
    return local


def reports_root(wid: str | None = None) -> Path:
    """工作台1沿用 reports/；其他工作台独立子目录，历史数据不动。"""
    if not wid or wid == DEFAULT_ID:
        return ROOT / "reports"
    return ROOT / "reports" / "workbenches" / wid


def report_dirs(wid: str | None, pattern: str) -> list[Path]:
    root = reports_root(wid)
    if not root.exists():
        return []
    return sorted(root.glob(pattern))


def label(doc: dict) -> str:
    return f"{doc.get('name') or doc['id']}（{doc['id']} · {len(doc.get('symbols') or [])}只）"
