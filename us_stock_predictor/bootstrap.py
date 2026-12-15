"""首次运行的出厂资源释放。

单文件（onefile）打包后，exe 旁边的 data/、config.json、models_plugins/ 都不存在，
用户不该先解压一堆文件才能用。这里在启动时把内置的一份出厂资源复制出去：

- 只复制**不存在**的文件，绝不覆盖用户已改过的配置与已有数据
- 幂等：每次启动都调，几乎零成本
- 源码运行时同样可用（种子目录取项目根的 _seed）
"""
from __future__ import annotations

import shutil
import sys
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


def seed_root() -> Path:
    """出厂资源所在目录：打包后在内置临时目录，源码时在项目根。"""
    if FROZEN:
        base = getattr(sys, "_MEIPASS", None)
        if base:
            return Path(base) / "seed"
    return app_root() / "_seed"


def ensure_runtime_files(verbose: bool = False) -> list[str]:
    """把缺失的出厂资源复制到应用目录，返回实际补出的条目。"""
    target = app_root()
    source = seed_root()
    created: list[str] = []

    for sub in SKELETON_DIRS:
        d = target / sub
        if not d.exists():
            d.mkdir(parents=True, exist_ok=True)

    if not source.exists():
        return created

    for item in SEED_ITEMS:
        src = source / item
        dst = target / item
        if not src.exists():
            continue
        if src.is_dir():
            if dst.exists():
                # 目录已存在时只补缺失文件
                for f in src.rglob("*"):
                    if f.is_file():
                        rel = f.relative_to(src)
                        if not (dst / rel).exists():
                            (dst / rel).parent.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(f, dst / rel)
                            created.append(f"{item}/{rel.as_posix()}")
            else:
                shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
                created.append(item + "/")
        else:
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                created.append(item)

    if verbose and created:
        print(f"[bootstrap] 已释放 {len(created)} 项出厂资源")
    return created