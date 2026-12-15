"""跨进程单实例锁：防止“手动立即运行”与“Windows 计划任务”并发，
导致重复爬取（加重被限流风险）、同一批数据文件竞争写入。

实现要点（安全、不产生死锁）：
- Windows 用标准库 msvcrt 对锁文件加排他字节锁（非阻塞）；
  类 Unix 用 fcntl。锁绑定在进程持有的文件句柄上，**进程正常退出或崩溃时
  由操作系统自动释放**，不会残留死锁，也不需要手工清理。
- 锁不可用时停止本次写操作，避免运行与改名同时改动数据目录。
- 只在会联网爬取/写数据的运行入口（once / refresh / analyze / schedule /
  backtest / credit）获取一次；同一进程内部的函数调用不会重复加锁。
"""
from __future__ import annotations

import logging
import os
import sys
from contextlib import contextmanager

from .config import CACHE_DIR

log = logging.getLogger("run_lock")

_LOCK_PATH = CACHE_DIR / "run.lock"
_holder = None  # 保持文件句柄存活，进程结束即释放


class AlreadyRunning(RuntimeError):
    """已有另一个运行实例持锁。"""


def _try_lock_fd(fd: int) -> bool:
    """对打开的文件句柄尝试非阻塞排他锁；成功 True，被占用 False。"""
    try:
        if sys.platform.startswith("win"):
            import msvcrt
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False  # 锁被占用（Windows 常表现为 PermissionError，仍是 OSError 子类）


def _unlock_fd(fd: int) -> None:
    try:
        if sys.platform.startswith("win"):
            import msvcrt
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_UN)
    except OSError:
        pass


def _open_locked():
    _LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(_LOCK_PATH, os.O_CREAT | os.O_RDWR)
    f = os.fdopen(fd, "r+b")
    try:
        f.seek(0)
        if not _try_lock_fd(f.fileno()):
            raise AlreadyRunning("另一个运行实例正在进行")
        f.seek(0)
        f.write(f"pid={os.getpid()}\n".encode())
        f.truncate()
        f.flush()
        return f
    except BaseException:
        f.close()
        raise


def acquire() -> bool:
    """持有写入锁直到进程结束。"""
    global _holder
    if _holder is None:
        _holder = _open_locked()
        log.info("已获取单实例锁 pid=%s", os.getpid())
    return True


@contextmanager
def exclusive():
    """短操作使用同一把锁，退出后释放。"""
    if _holder is not None:
        raise AlreadyRunning("另一个运行实例正在进行")
    with _open_locked():
        yield


def is_locked() -> bool:
    """非阻塞探测当前是否已有实例持锁（不改变对方持锁状态）。"""
    try:
        if not _LOCK_PATH.exists():
            return False
        with open(_LOCK_PATH, "r+b") as f:
            f.seek(0)
            if _try_lock_fd(f.fileno()):
                _unlock_fd(f.fileno())
                return False
            return True
    except Exception:
        return False
