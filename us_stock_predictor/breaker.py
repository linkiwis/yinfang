"""进程内简单熔断器：主源连续失败后“断开”一段时间，期间直接走备源；到期自动半开试探。"""
from __future__ import annotations

import time

_state = {"until": 0.0}


def is_broken() -> bool:
    return time.time() < _state["until"]


def trip(seconds: float = 240) -> None:
    _state["until"] = max(_state["until"], time.time() + seconds)


def reset() -> None:
    _state["until"] = 0.0


def remain() -> float:
    return max(0.0, _state["until"] - time.time())
