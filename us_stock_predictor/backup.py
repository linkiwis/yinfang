"""数据灾难恢复备份：把核心累积数据打包成带时间戳的 zip，防目录误删/磁盘故障。

与 safeio 的单文件 .bak 互补：
- .bak：防“写坏/逻辑覆盖”，自动、只留上一好版本；
- backup：防“整个 data 目录丢失/损坏/换电脑”，手动或定期执行，保留最近 N 份。

用法：python main.py backup            # 打包并按保留策略清理旧包
可配合 Windows 计划任务每周跑一次（与自动分析相互独立）。
"""
from __future__ import annotations

import logging
import zipfile
from datetime import datetime
from pathlib import Path

from .config import ROOT_DIR, DATA_DIR, CONFIG_PATH
from .safeio import is_uncommitted_artifact
from .sizing_shadow import SCOPED_SHADOW_ROOT, SHADOW_ROOT

log = logging.getLogger("backup")

BACKUP_DIR = ROOT_DIR / "backups"
KEEP_BACKUPS = 7

# 需要备份的核心数据（相对项目根；文件或目录均可）
_BACKUP_TARGETS = [
    CONFIG_PATH,
    ROOT_DIR / "VERSION",
    DATA_DIR / "live_tracker",   # 实盘预测日志（最核心、不可重建）
    DATA_DIR / "credit",         # 模型信用分历史
    DATA_DIR / "store",          # 本地日K/新闻数据仓（可重建但费时）
    DATA_DIR / "backtest",       # 回测缓存（可重建，打包便于换机）
    DATA_DIR / "best",           # 各组合选模记录、日度帧和可信度
    DATA_DIR / "fund",           # 基金模型配置、净值和回测
    DATA_DIR / "sizing",         # 仓控跟踪快照
    DATA_DIR / "raw" / "sector_etf",  # 板块分类、轮动历史与日线缓存
    SHADOW_ROOT,                # 冻结与影子信号，依赖实际记录时间
    SCOPED_SHADOW_ROOT,
]


def backup_data(keep: int = KEEP_BACKUPS) -> Path:
    """打包核心数据到 backups/data_backup_时间戳.zip，返回路径；保留最近 keep 份。"""
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = BACKUP_DIR / f"data_backup_{ts}.zip"
    n = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for target in _BACKUP_TARGETS:
            if not target.exists():
                continue
            if target.is_file():
                z.write(target, target.relative_to(ROOT_DIR))
                n += 1
            else:
                for f in target.rglob("*"):
                    if (f.is_file() and not is_uncommitted_artifact(f)
                            and not any(is_uncommitted_artifact(parent)
                                        for parent in f.relative_to(target).parents)):
                        z.write(f, f.relative_to(ROOT_DIR))
                        n += 1
    log.info("数据备份完成：%s（%d 个文件）", out.name, n)
    # 保留最近 keep 份，删除更旧的
    olds = sorted(BACKUP_DIR.glob("data_backup_*.zip"), reverse=True)
    for old in olds[keep:]:
        try:
            old.unlink()
            log.info("清理旧备份：%s", old.name)
        except Exception as e:
            log.warning("删除旧备份失败 %s: %r", old.name, e)
    return out
