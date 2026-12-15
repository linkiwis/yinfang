"""定时调度：内置常驻循环；生产无人值守建议配合 Windows 任务计划（见 register_windows_task.ps1）。"""
from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta

log = logging.getLogger("scheduler")


def next_run_time(now: datetime, times: list[str], weekdays_only: bool) -> datetime:
    """根据 HH:MM 时刻列表计算下一次触发时间。"""
    candidates = []
    for day_offset in range(0, 8):
        day = now + timedelta(days=day_offset)
        if weekdays_only and day.weekday() >= 5:
            continue
        for hm in times:
            hh, mm = map(int, hm.split(":"))
            cand = day.replace(hour=hh, minute=mm, second=0, microsecond=0)
            if cand > now:
                candidates.append(cand)
    return min(candidates)


def run_forever(cfg: dict, job) -> None:
    """常驻循环：到配置时刻执行 job()，异常不退出。"""
    times = cfg["schedule"]["times"]
    weekdays_only = cfg["schedule"].get("weekdays_only", True)
    log.info("调度器启动，每日时刻 %s（仅工作日=%s）", times, weekdays_only)
    while True:
        nxt = next_run_time(datetime.now(), times, weekdays_only)
        wait = (nxt - datetime.now()).total_seconds()
        log.info("下次运行：%s（%.0f 分钟后）", nxt.strftime("%Y-%m-%d %H:%M"), wait / 60)
        time.sleep(max(1, wait))
        try:
            job()
        except Exception:
            log.exception("本次定时任务执行失败，将继续等待下一时段")
        time.sleep(65)  # 防止同一分钟重复触发
