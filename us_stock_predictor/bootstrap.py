"""首次运行与版本升级时的出厂资源释放。

单文件（onefile）打包后，exe 旁边的 data/、config.json、models_plugins/ 都不存在，
用户不该先解压一堆文件才能用。这里在启动时把内置的一份出厂资源复制出去。

三层保护，确保升级不损坏用户数据：

1. **用户数据永不覆盖**：config.json、data/store、data/agent、reports、logs 一律只补缺失。
2. **纯出厂素材可随版本更新**：data/factor_taxonomy.json 等列在 SEED_MANAGED 里的资源，
   在 seed_version 提升时会被覆盖——但被覆盖的原文件先进备份目录。
3. **升级前备份配置**：应用版本变化时，先把 config.json 复制成带旧版本号的 .bak。

幂等：每次启动都调，版本没变时只做「补缺失」，几乎零成本。
"""
from __future__ import annotations

import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

from .env import FROZEN, app_root

#: 需要释放的条目（相对根目录）
SEED_ITEMS = [
    "config.json",
    "config.example.json",
    "使用说明.txt",
    "NOTICE.txt",
    "models_plugins",
    "data/factor_taxonomy.json",
    "data/factor_packs/cs_sign10.json",
    "data/factor_packs/registry.json",
    "data/raw/sector_etf/symbol_to_sector.csv",
]

#: 空的目录骨架（用户往里放数据）
SKELETON_DIRS = [
    "data/store",
    "data/raw",
    "data/cache",
    "reports",
    "logs",
]

#: 纯出厂素材：用户不该手改，seed_version 提升时允许覆盖（覆盖前自动备份）。
#: 注意：config.json、models_plugins 不在此列（前者是用户数据，后者允许用户加插件）。
#: 文档类（使用说明 / NOTICE / 示例配置）纳入覆盖，否则老用户升级后看不到新功能说明。
SEED_MANAGED = [
    "data/factor_taxonomy.json",
    "data/factor_packs/cs_sign10.json",
    "data/factor_packs/registry.json",
    "data/raw/sector_etf/symbol_to_sector.csv",
    "使用说明.txt",
    "NOTICE.txt",
    "config.example.json",
]

#: 种子侧的文件名（放在 _seed/ 根）
SEED_VERSION_NAME = "seed_version.json"

#: 用户侧的记录位置（相对根目录）
TARGET_VERSION_REL = "data/seed_version.json"

#: 应用版本记录，用于判断「这次是不是换了新版 exe」
APP_VERSION_REL = "data/.last_app_version"

#: 备份根目录（相对根目录）
BACKUP_DIR_REL = "data/_seed_backup"


def seed_root() -> Path:
    """出厂资源所在目录：打包后在内置临时目录，源码时在项目根。"""
    if FROZEN:
        base = getattr(sys, "_MEIPASS", None)
        if base:
            return Path(base) / "seed"
    return app_root() / "_seed"


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _write_json(path: Path, data: dict) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8"
        )
    except Exception:
        pass


def _seed_version(source: Path) -> int:
    """读种子包自己的版本号，缺省 1（老包无此文件时按 1 处理）。"""
    data = _read_json(source / SEED_VERSION_NAME)
    try:
        return int(data.get("seed_version") or 1)
    except Exception:
        return 1


def _applied_version(target: Path) -> int:
    """读用户目录已释放的种子版本，0 表示从未记录（老用户或首次运行）。"""
    data = _read_json(target / TARGET_VERSION_REL)
    try:
        return int(data.get("seed_version") or 0)
    except Exception:
        return 0


def _stamp() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def _backup_file(target: Path, rel: str, tag: str) -> bool:
    """把用户目录里的某个文件复制进备份目录，返回是否真的备份了。"""
    src = target / rel
    if not src.exists():
        return False
    dst = target / BACKUP_DIR_REL / tag / rel
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        return True
    except Exception:
        return False


def _same_content(a: Path, b: Path) -> bool:
    """按字节比较两个文件，用于判断用户是否改过出厂素材。"""
    try:
        if a.stat().st_size != b.stat().st_size:
            return False
        return a.read_bytes() == b.read_bytes()
    except Exception:
        return False


def _backup_config_on_new_app(target: Path) -> str:
    """应用版本变化时备份 config.json，返回备份文件名（没做则空串）。"""
    from .changelog import current_version

    cur = current_version()
    mark = target / APP_VERSION_REL
    try:
        prev = mark.read_text(encoding="utf-8").strip() if mark.exists() else ""
    except Exception:
        prev = ""

    if not cur:
        return ""
    if prev and prev != cur:
        cfg = target / "config.json"
        if cfg.exists():
            bak = target / f"config.json.v{prev}.bak"
            try:
                shutil.copy2(cfg, bak)
                bak_name = bak.name
            except Exception:
                bak_name = ""
        else:
            bak_name = ""
    else:
        bak_name = ""

    if prev != cur:
        try:
            mark.parent.mkdir(parents=True, exist_ok=True)
            mark.write_text(cur, encoding="utf-8")
        except Exception:
            pass
    return bak_name


def ensure_runtime_files(verbose: bool = False) -> list[str]:
    """释放/更新出厂资源，返回本次实际发生变化的条目列表。"""
    target = app_root()
    source = seed_root()
    created: list[str] = []

    for sub in SKELETON_DIRS:
        d = target / sub
        if not d.exists():
            d.mkdir(parents=True, exist_ok=True)

    if not source.exists():
        return created

    # 换新版 exe → 先备份用户配置
    bak = _backup_config_on_new_app(target)
    if bak:
        created.append(f"[升级备份] {bak}")

    new_v = _seed_version(source)
    old_v = _applied_version(target)
    upgrading = new_v > old_v
    stamp = _stamp() if upgrading else ""

    for item in SEED_ITEMS:
        src = source / item
        dst = target / item
        if not src.exists():
            continue

        if src.is_dir():
            if dst.exists():
                # 目录已存在时只补缺失文件（不删、不覆盖）
                for f in src.rglob("*"):
                    if f.is_file():
                        rel = f.relative_to(src)
                        if not (dst / rel).exists():
                            (dst / rel).parent.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(f, dst / rel)
                            created.append(f"{item}/{rel.as_posix()}")
            else:
                shutil.copytree(src, dst,
                                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
                created.append(item + "/")
            continue

        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            created.append(item)
            continue

        # 已存在 + 版本提升 + 属于纯出厂素材 → 覆盖，但先备份用户那份
        if upgrading and item in SEED_MANAGED and not _same_content(src, dst):
            if _backup_file(target, item, stamp):
                try:
                    shutil.copy2(src, dst)
                    created.append(f"{item} [已更新，旧版见 {BACKUP_DIR_REL}/{stamp}]")
                except Exception:
                    pass

    if upgrading:
        _write_json(
            target / TARGET_VERSION_REL,
            {
                "seed_version": new_v,
                "applied_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "from": old_v,
                "changes": created,
            },
        )
    elif old_v == 0:
        # 首次运行：只记录，不当作升级
        _write_json(
            target / TARGET_VERSION_REL,
            {
                "seed_version": new_v,
                "applied_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "from": 0,
                "changes": created,
            },
        )

    if verbose and created:
        print(f"[bootstrap] 已释放/更新 {len(created)} 项出厂资源")
    return created