"""因子组合注册表：独立落盘，带版本、血缘、哈希与编译校验。

落点：data/factor_packs/registry.json

与 factor_pool 的关系：
- 内置组合（original8 / research48 / research44 / pca8 / r15 包）仍由代码提供，不进注册表；
- 注册表只存"用户新建/复制出来的组合"，避免 config.json 膨胀；
- 首次加载时若注册表不存在，自动从 cfg['factor_pool']['packs'] 迁移一次，不丢数据。

上限：单组 ≤ MAX_FACTORS，全局 ≤ MAX_PACKS；超限拒绝。
"""
from __future__ import annotations

from .env import app_root

import hashlib
import json
import os
import tempfile
import time
from pathlib import Path

MAX_FACTORS = 30
MAX_PACKS = 3000

_ROOT = app_root()
PATH = _ROOT / "data" / "factor_packs" / "registry.json"


def factors_hash(transform: str, fids) -> str:
    """同一套因子 + 同一处理方式 → 同一哈希；同名不同内容可区分。"""
    raw = (transform or "原样") + "\n" + "\n".join(sorted(fids))
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


def _empty() -> dict:
    return {"version": 1, "updated_at": "", "packs": {}}


def _read_file() -> dict:
    if not PATH.exists():
        return _empty()
    try:
        doc = json.loads(PATH.read_text(encoding="utf-8"))
    except (OSError,ValueError) as exc:
        raise ValueError('用户因子组合注册表损坏，拒绝按空库覆盖：'+str(PATH)) from exc
    if not isinstance(doc, dict) or not isinstance(doc.get('packs'),dict):
        raise ValueError('用户因子组合注册表结构无效，拒绝按空库覆盖')
    doc.setdefault("version", 1)
    doc.setdefault("packs", {})
    return doc


def _write_file(doc: dict) -> None:
    """原子写：同目录临时文件 + os.replace，避免半截文件。"""
    PATH.parent.mkdir(parents=True, exist_ok=True)
    doc["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    txt = json.dumps(doc, ensure_ascii=False, indent=1, sort_keys=True)
    fd, tmp = tempfile.mkstemp(dir=str(PATH.parent), prefix=".registry_", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(txt)
        os.replace(tmp, PATH)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


def _migrate_from_cfg(cfg) -> dict:
    """把 cfg 里尚未进注册表的 packs 搬进来；只搬一次，不改 cfg。"""
    doc = _read_file()
    legacy = ((cfg or {}).get("factor_pool") or {}).get("packs", {}) or {}
    moved = 0
    for pid, spec in legacy.items():
        if pid in doc["packs"]:
            continue
        fids = list(dict.fromkeys(spec.get("factors", []) or []))
        doc["packs"][pid] = {
            "name": spec.get("name", pid),
            "factors": fids,
            "transform": spec.get("transform", "原样"),
            "status": spec.get("status", "研究"),
            "parent": spec.get("parent", ""),
            "created": spec.get("created", ""),
            "factors_hash": factors_hash(spec.get("transform", "原样"), fids),
            "note": spec.get("desc", ""),
            "source": "migrated_from_config",
        }
        moved += 1
    if moved:
        _write_file(doc)
    return doc


def load(cfg=None) -> dict:
    """读注册表；不存在或为空时尝试从 cfg 迁移一次。"""
    doc = _read_file()
    if not doc["packs"] and cfg is not None:
        doc = _migrate_from_cfg(cfg)
    return doc


def save(doc: dict) -> None:
    if len(doc.get("packs", {})) > MAX_PACKS:
        raise ValueError(f"组合数 {len(doc['packs'])} 超过上限 {MAX_PACKS}")
    _write_file(doc)


def remove(pack_id: str) -> bool:
    """从注册表移除一个组合；不存在返回 False，不迁移、不碰 config。"""
    doc = _read_file()
    if pack_id not in doc["packs"]:
        return False
    del doc["packs"][pack_id]
    save(doc)
    return True


def upsert(pack_id: str, spec: dict, *, parent: str = "", cfg=None,
           allow_overwrite: bool = False) -> dict:
    """新增或更新一个组合；同名不同内容靠 factors_hash 区分，不做静默覆盖。"""
    doc = load(cfg)
    fids = list(dict.fromkeys(spec.get("factors", []) or []))
    if len(fids) > MAX_FACTORS:
        raise ValueError(f"组合含 {len(fids)} 项，超过 {MAX_FACTORS} 上限")
    transform = spec.get("transform", "原样")
    h = factors_hash(transform, fids)
    old = doc["packs"].get(pack_id)
    if old is not None and old.get("factors_hash") == h and not allow_overwrite:
        return doc
    if old is None and len(doc["packs"]) >= MAX_PACKS:
        raise ValueError(f"用户组合数已达上限 {MAX_PACKS}；归档不删除记录，请先备份并显式整理历史")
    if old is not None and old.get("factors_hash") != h and not allow_overwrite:
        raise ValueError(
            f"组合 {pack_id} 已存在且内容不同（旧哈希 {old.get('factors_hash')}，"
            f"新哈希 {h}）；改组合请新建版本或显式允许覆盖")
    doc["packs"][pack_id] = {
        "name": spec.get("name", pack_id),
        "factors": fids,
        "transform": transform,
        "status": spec.get("status", "研究"),
        "parent": parent or (old or {}).get("parent", ""),
        "created": (old or {}).get("created") or time.strftime("%Y-%m-%d"),
        "factors_hash": h,
        "note": spec.get("note", spec.get("desc", "")),
    }
    save(doc)
    return doc


def compile_pack(pack_id: str, *, spec=None, scope_ctx: str = "stock",
                 cfg=None) -> dict:
    """编译校验：可执行性、作用域、数量上限。返回 {'ok','problems','spec'}。"""
    from . import factor_registry as reg
    if spec is None:
        doc = load(cfg)
        spec = doc["packs"].get(pack_id)
        if spec is None:
            return {"ok": False, "problems": [f"未注册:{pack_id}"], "spec": None}
    res = reg.check(spec.get("factors", []), scope_ctx=scope_ctx, limit=MAX_FACTORS)
    return {"ok": res["ok"], "problems": res["problems"], "spec": spec}
