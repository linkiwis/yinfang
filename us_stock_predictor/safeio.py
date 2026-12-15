"""安全 IO：原子写 + 写前滚动备份(.bak) + 读损坏隔离抢救并回退备份。

解决的单点风险：
- 直接覆盖写时若进程在写一半崩溃 / 断电，会留下截断损坏的文件；
- 旧实现“读取失败就返回空表”，下一次写入会用空表把损坏但可抢救的原件永久覆盖。

本模块统一提供：
- atomic_write_text/atomic_write_csv：写前把现存好文件复制成 ``.bak``（上一好版本），
  再写 ``.tmp`` 并 os.replace 原子替换；崩溃最多丢失“这一次新增”，可从 .bak 回滚；
- read_csv_or_recover：读取失败时先把坏文件改名 ``.corrupt-时间戳`` 保留现场，
  再尝试读 .bak，都不行才返回空表——绝不静默销毁原件；
- backup_existing / quarantine：供其它写路径复用。
"""
from __future__ import annotations

import datetime as _dt
from hashlib import sha256
import logging
import os
import re
import shutil
from pathlib import Path

log = logging.getLogger("safeio")
_QUARANTINED = re.compile(r"\.corrupt-\d{8}_\d{6}$", re.IGNORECASE)


def is_uncommitted_artifact(path: Path) -> bool:
    """识别不能作为已提交数据分发或备份的临时与隔离文件。"""
    return path.suffix.lower() in {".tmp", ".corrupt"} or bool(_QUARANTINED.search(path.name))


def frame_fingerprint(frame):
    """数值、列名、类型、顺序及索引均参加缓存校验。"""
    import pandas as pd
    h = sha256(repr((list(frame.columns), list(map(str, frame.dtypes)))).encode("utf-8"))
    h.update(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes())
    return h.hexdigest()


def bak_path(path: Path | str) -> Path:
    path = Path(path)
    return path.with_name(path.name + ".bak")


def backup_existing(path: Path | str) -> bool:
    """写前把现存非空文件复制为 .bak（上一好版本）。失败不阻断主流程。"""
    path = Path(path)
    try:
        if path.exists() and path.stat().st_size > 0:
            shutil.copy2(path, bak_path(path))
            return True
    except Exception as e:  # 备份失败不应让主写入崩掉
        log.warning("备份 %s 失败: %r", path.name, e)
    return False


def quarantine(path: Path | str) -> Path | None:
    """把损坏文件改名 .corrupt-时间戳 保留现场，返回新路径。"""
    path = Path(path)
    ts = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    q = path.with_name(f"{path.name}.corrupt-{ts}")
    try:
        path.rename(q)
        log.warning("损坏文件已隔离保留: %s", q.name)
        return q
    except Exception as e:
        log.warning("隔离损坏文件 %s 失败: %r", path.name, e)
        return None


def atomic_write_text(path: Path | str, text: str, encoding: str = "utf-8") -> None:
    """写前备份 + 临时文件 + 原子替换（文本）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    backup_existing(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding=encoding)
    os.replace(tmp, path)


def atomic_write_csv(path: Path | str, df, encoding: str = "utf-8-sig", **kwargs) -> None:
    """写前备份 + 临时文件 + 原子替换（pandas DataFrame）。"""
    import pandas as pd  # noqa: F401（确保调用方环境有 pandas）
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    backup_existing(path)
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False, encoding=encoding, **kwargs)
    os.replace(tmp, path)


def read_csv_or_recover(path: Path | str, *, empty, parse_dates=None,
                        encoding: str = "utf-8-sig", required_cols=None,
                        normalizer=None):
    """安全读 CSV。

    - 正常：返回 pandas 读出的表（可传 normalizer 做补列/排序）；
    - 主文件损坏：隔离坏文件 → 尝试 .bak → .bak 正常则恢复并告警；
    - 主文件缺失但 .bak 在（如被误删）：从 .bak 恢复；
    - 都没有/都坏：返回 ``empty``（由调用方给定的空表）。
    """
    import pandas as pd
    path = Path(path)
    bak = bak_path(path)
    parse_kwargs = {"encoding": encoding}
    if parse_dates:
        parse_kwargs["parse_dates"] = parse_dates

    def _load(p: Path):
        df = pd.read_csv(p, **parse_kwargs)
        if required_cols and not all(c in df.columns for c in required_cols):
            raise ValueError(f"缺少必需列: {set(required_cols) - set(df.columns)}")
        return normalizer(df) if normalizer else df

    if not path.exists():
        if bak.exists():
            try:
                df = _load(bak)
                log.warning("主文件缺失，已从 .bak 恢复 %s", path.name)
                shutil.copy2(bak, path)
                return df
            except Exception:
                pass
        return empty
    try:
        return _load(path)
    except Exception as e:
        log.warning("读取 %s 失败: %r，尝试备份恢复", path.name, e)
        quarantine(path)
        if bak.exists():
            try:
                df = _load(bak)
                log.warning("已从上一好版本 .bak 恢复 %s", path.name)
                shutil.copy2(bak, path)
                return df
            except Exception as e2:
                log.warning(".bak 也无法读取 %s: %r", path.name, e2)
        return empty
