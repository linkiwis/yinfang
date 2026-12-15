"""组合规格（combo spec）：把「哪些因子、怎么配权、多少仓、优先级」统一成一份可执行定义。

来源三处，按优先级合并（后者覆盖前者）：
1. config.json 的 factor_pool.packs（历史内置/研究档）；
2. data/factor_packs/registry.json（用户注册表，只有成员与名称）；
3. data/factor_packs/*.json（完整规格，含 weight_mode / weights / top_frac / priority）。

字段：
- weight_mode: sign_equal（仅方向等权）| ic（滚动 252 日 IC 均值加权）| custom（用户给定权重）
- weights: 仅 custom 用，{因子ID: 权重}，可为负；运行时按 |w| 归一
- top_frac: 前百分之几持仓，默认 0.25（激进集中）
- rebalance_days: 换仓天数，默认 20
- fee_oneway: 单边费率，默认 0.001
- priority: 越小越先跑、越先展示（0 最高）
"""
from __future__ import annotations

from .env import app_root

import json
import os
import shutil
import tempfile
from datetime import datetime
from pathlib import Path

from .config import load_config

ROOT = app_root()
PACK_DIR = ROOT / "data" / "factor_packs"

DEFAULTS = {"weight_mode": "sign_equal", "top_frac": 0.25, "rebalance_days": 20,
            "fee_oneway": 0.001, "priority": 50, "note": ""}
VALID_MODES = {"sign_equal", "ic", "custom"}


def _from_file(path: Path) -> list[dict]:
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if isinstance(doc, dict) and isinstance(doc.get("packs"), list):
        return [p for p in doc["packs"] if isinstance(p, dict) and p.get("id")]
    if isinstance(doc, dict) and doc.get("factors"):
        pid = doc.get("id") or path.stem
        return [dict(doc, id=pid)]
    return []


def _normalize(spec: dict, pack_id: str, origin: str) -> dict:
    out = dict(DEFAULTS)
    out.update({k: v for k, v in spec.items() if v is not None})
    out["id"] = pack_id
    out["name"] = spec.get("name") or pack_id
    out["factors"] = list(dict.fromkeys(spec.get("factors") or []))
    mode = str(out.get("weight_mode") or "sign_equal")
    if mode not in VALID_MODES:
        mode = "sign_equal"
    out["weight_mode"] = mode
    if mode == "custom":
        w = out.get("weights") or {}
        if isinstance(w, list):
            w = {fid: float(x) for fid, x in zip(out["factors"], w)}
        out["weights"] = {k: float(v) for k, v in dict(w).items()}
    out["top_frac"] = float(out.get("top_frac") or 0.25)
    out["rebalance_days"] = int(out.get("rebalance_days") or 20)
    out["fee_oneway"] = float(out.get("fee_oneway") or 0.001)
    out["priority"] = int(out.get("priority") if out.get("priority") is not None else 50)
    out["origin"] = origin
    return out


def load_specs(cfg=None, wid=None) -> dict[str, dict]:
    """按优先级合并三处来源；wid 非空时只返回该工作台的组合。

    - 历史规格没有 workbench 字段，默认归属 wb1（原工作台），只在 wb1 可见；
    - 新保存的组合带 workbench 标记，只能在其所属工作台被发现/修改；
    - wid=None（CLI/后端显式指定组合 ID 的场景）返回全部规格。
    """
    cfg = cfg or load_config()
    rows: dict[str, dict] = {}

    legacy = ((cfg.get("factor_pool") or {}).get("packs") or {})
    for pid, spec in legacy.items():
        rows[pid] = _normalize(spec, pid, "config")

    try:
        from . import factor_pack_store as store
        reg = store.load(cfg)
        for pid, spec in (reg.get("packs") or {}).items():
            base = rows.get(pid, {})
            merged = dict(base)
            merged.update({k: v for k, v in spec.items() if v is not None})
            rows[pid] = _normalize(merged, pid, base.get("origin") or "registry")
    except Exception:
        pass

    for path in sorted(PACK_DIR.glob("*.json")):
        for spec in _from_file(path):
            pid = spec["id"]
            base = rows.get(pid, {})
            merged = dict(base)
            merged.update(spec)
            rows[pid] = _normalize(merged, pid, "file")

    # 历史规格默认归属 wb1；按工作台过滤
    for spec in rows.values():
        if not spec.get("workbench"):
            spec["workbench"] = "wb1"
    if wid:
        rows = {pid: s for pid, s in rows.items() if (s.get("workbench") or "wb1") == wid}
    return rows


def ordered(specs: dict[str, dict], rank_by: str = "priority") -> list[dict]:
    vals = list(specs.values())
    if rank_by == "priority":
        return sorted(vals, key=lambda s: (s["priority"], s["id"]))
    return sorted(vals, key=lambda s: (s["priority"], s["id"]))


def save_spec(spec: dict) -> Path:
    """写单个完整规格到 data/factor_packs/<id>.json（不写注册表）。"""
    pid = spec["id"]
    doc = _normalize(spec, pid, "file")
    path = PACK_DIR / f"{pid}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def save_plan(prefix: str, specs: list[dict]) -> Path:
    """把一批草案写成 data/factor_packs/plan_<prefix>.json，供批量实测直接引用。"""
    path = PACK_DIR / f"plan_{prefix}.json"
    doc = {"id": f"plan_{prefix}", "name": f"批量草案 {prefix}",
           "created": "", "packs": [_normalize(s, s["id"], "plan") for s in specs]}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def _atomic_write_text(path: Path, text: str) -> None:
    """同目录临时文件 + os.replace，避免写一半留下坏 JSON。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.",
                               suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.unlink(tmp)
            except OSError:
                pass


def _backup_path(path: Path) -> Path:
    """为待删除规格生成不冲突的 _deleted 备份名。"""
    backup_dir = PACK_DIR / "_deleted"
    backup_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    dest = backup_dir / f"{stamp}_{path.name}"
    n = 1
    while dest.exists():
        dest = backup_dir / f"{stamp}_{n}_{path.name}"
        n += 1
    return dest


def delete_spec_files(pack_id: str) -> list[dict]:
    """从 data/factor_packs 的单组合/plan 文件里删除一个组合。

    只处理规格文件，不动 registry.json；返回可用于回滚的记录。
    单组合文件整体移到 _deleted；plan 文件先备份原文件，再重写剩余成员；
    若 plan 被删空，则整体移入 _deleted。调用方随后再清 config/registry。
    """
    records: list[dict] = []
    for path in sorted(PACK_DIR.glob("*.json")):
        if path.name == "registry.json":
            continue
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(doc, dict):
            continue
        if isinstance(doc.get("packs"), list):
            rows = [p for p in doc["packs"]
                    if not (isinstance(p, dict) and p.get("id") == pack_id)]
            if len(rows) == len(doc["packs"]):
                continue
            if not rows:
                backup = _backup_path(path)
                shutil.move(str(path), str(backup))
                records.append({"path": str(path), "backup": str(backup), "mode": "move"})
                continue
            backup = _backup_path(path)
            shutil.copy2(path, backup)
            records.append({"path": str(path), "backup": str(backup), "mode": "copy"})
            updated = dict(doc)
            updated["packs"] = rows
            _atomic_write_text(
                path, json.dumps(updated, ensure_ascii=False, indent=1))
            continue
        if str(doc.get("id") or path.stem) == pack_id:
            backup = _backup_path(path)
            shutil.move(str(path), str(backup))
            records.append({"path": str(path), "backup": str(backup), "mode": "move"})
    return records


def restore_spec_files(records: list[dict]) -> None:
    """按 delete_spec_files 的记录回滚文件（config/registry 失败时使用）。"""
    for rec in reversed(records):
        path = Path(rec["path"])
        backup = Path(rec["backup"])
        if not backup.exists():
            continue
        if rec.get("mode") == "move":
            if path.exists():
                raise ValueError(f"回滚目标已存在，拒绝覆盖：{path}")
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(backup), str(path))
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(backup, path)
            backup.unlink(missing_ok=True)


def delete_workbench_specs(wid: str) -> list[dict]:
    """删除工作台时归档它的组合规格：workbench 标记等于 wid 的文件移入 _deleted。

    只处理 data/factor_packs 下的文件（不动 registry.json 与 config.json），
    返回可回滚记录；plan 文件只剔除该工作台成员，其他工作台的成员保留。
    """
    records: list[dict] = []
    for path in sorted(PACK_DIR.glob("*.json")):
        if path.name == "registry.json":
            continue
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(doc, dict):
            continue
        if isinstance(doc.get("packs"), list):
            rows = [p for p in doc["packs"]
                    if not (isinstance(p, dict) and (p.get("workbench") or "wb1") == wid)]
            if len(rows) == len(doc["packs"]):
                continue
            if not rows:
                backup = _backup_path(path)
                shutil.move(str(path), str(backup))
                records.append({"path": str(path), "backup": str(backup), "mode": "move"})
                continue
            backup = _backup_path(path)
            shutil.copy2(path, backup)
            records.append({"path": str(path), "backup": str(backup), "mode": "copy"})
            updated = dict(doc)
            updated["packs"] = rows
            _atomic_write_text(path, json.dumps(updated, ensure_ascii=False, indent=1))
            continue
        if (doc.get("workbench") or "wb1") == wid:
            backup = _backup_path(path)
            shutil.move(str(path), str(backup))
            records.append({"path": str(path), "backup": str(backup), "mode": "move"})
    return records
