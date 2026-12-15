"""逐日数据按完整批次提交，读取端通过单一指针选择一套文件。"""
from __future__ import annotations

from contextlib import contextmanager
import json
import logging
from pathlib import Path
import re
import shutil
from uuid import uuid4

from .safeio import atomic_write_text, bak_path

log = logging.getLogger(__name__)
POINTER = "current_snapshot.json"
_ID = re.compile(r"[0-9a-f]{32}")


def _complete(base: Path, row):
    try:
        ident = row["id"]
        symbols = row["symbols"]
        if not isinstance(ident, str) or not _ID.fullmatch(ident):
            return None
        store = base / "snapshots"
        folder = store / ident
        if (store.resolve().parent != base.resolve() or folder.resolve().parent != store.resolve()
                or not isinstance(symbols, list) or not symbols):
            return None
        files = [folder / name for name in ("daily_best.csv", "daily_best.json", "current_confidence.json")]
        for sym in symbols:
            if not isinstance(sym, str) or not re.fullmatch(r"[A-Za-z0-9.\-]+", sym):
                return None
            files.append(folder / "frames" / f"{sym}.csv")
        if all(p.is_file() and p.stat().st_size for p in files):
            return folder
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def _selected(base: Path, pointer: Path):
    try:
        return _complete(base, json.loads(pointer.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return None


def current(base: Path) -> Path:
    """若当前指针不可用，优先取上次提交，再回落到旧平铺数据。"""
    pointer = base / POINTER
    return _selected(base, pointer) or _selected(base, bak_path(pointer)) or base


def _discard(store: Path, folder: Path):
    # 只处理本模块生成的快照目录。旧版平铺文件永远不在清理范围内。
    if (folder.exists() and _ID.fullmatch(folder.name.removesuffix(".tmp")) and folder.parent == store and
            folder.resolve().parent == store.resolve() and not folder.is_symlink()):
        try:
            shutil.rmtree(folder)
        except OSError as exc:
            log.warning("清理旧日度快照 %s 失败：%s", folder.name, exc)


@contextmanager
def stage(base: Path, symbols):
    store = base / "snapshots"
    store.mkdir(parents=True, exist_ok=True)
    if store.resolve().parent != base.resolve() or store.is_symlink():
        raise OSError("日度快照目录指向了其他位置")
    folder = store / uuid4().hex
    pending = folder.with_suffix(".tmp")
    (pending / "frames").mkdir(parents=True)
    pointer = base / POINTER
    old = current(base)
    try:
        yield pending
        pending.rename(folder)
        # 只有完整写出帧、日志、配置摘要和可信度后，才让读端看见这次提交。
        row = {"id": folder.name, "symbols": list(symbols)}
        if _complete(base, row) != folder:
            raise OSError("本次日度快照文件不完整")
        payload = json.dumps(row, ensure_ascii=False)
        if _selected(base, pointer) is None and old != base:
            backup = bak_path(pointer)
            # 指针损坏时保住上次有效备份，避免原子写辅助函数把坏指针覆盖到 .bak。
            atomic_write_text(pointer, backup.read_text(encoding="utf-8"))
        atomic_write_text(pointer, payload)
    except BaseException:
        _discard(store, pending)
        if current(base) != folder:
            if folder.exists():
                _discard(store, folder)
        raise
    try:
        for item in store.iterdir():
            if item.is_dir() and item not in (old, folder):
                _discard(store, item)
    except OSError as exc:
        log.warning("列出历史日度快照失败：%s", exc)
