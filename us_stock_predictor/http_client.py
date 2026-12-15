"""HTTP 客户端（软件版·离线）。

软件版刻意不包含任何网络请求实现：http_get 一律抛错，
避免误触发联网行为，也便于审计「本发行版无取数能力」。
"""
from __future__ import annotations

import logging
from contextlib import contextmanager

log = logging.getLogger("http_client")


class OfflineNetworkError(RuntimeError):
    """软件版已禁用联网。"""


def configure(*args, **kwargs):
    """保留接口以兼容入口的 configure(**network_cfg) 调用，不做任何事。"""
    return None


def network_pause_active() -> bool:
    return False


@contextmanager
def polite_access():
    yield


def defer_host(*args, **kwargs):
    return None


def _polite_get(*args, **kwargs):
    return http_get(*args[0] if args else "", *args[1:], **kwargs)


def http_get(url, *args, **kwargs):
    raise OfflineNetworkError(
        "软件版不包含取数功能，禁止联网请求。"
        "如需更新行情，请用主界面「导入行情 CSV」导入本地 CSV。")


def _host_pause_until(url=None):
    return 0
