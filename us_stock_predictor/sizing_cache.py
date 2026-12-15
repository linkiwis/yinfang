"""组合仓控结果的本机缓存。只缓存纯计算结果，影子与基金更新仍走正常入口。"""
import base64
import gzip
from hashlib import sha256
import json
import logging
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import pandas as pd

from .config import ROOT_DIR
from .safeio import frame_fingerprint
from .sizing_daily import run_daily_walkforward
from .sizing_ledger import LEDGER_VERSION

log = logging.getLogger(__name__)
CACHE_DIR = ROOT_DIR / ".preview" / "sizing-cache"


def _key(cfg, frames):
    watch = list(dict.fromkeys(w["symbol"] for w in cfg["watchlist"]))
    inputs = {
        "frames": [(s, frame_fingerprint(frames[s]) if s in frames else None) for s in watch],
        "costs": cfg.get("trading_cost"), "rf": cfg.get("risk_free_rate_annual"),
        "models": cfg.get("enabled_models"), "numpy": np.__version__, "pandas": pd.__version__,
        "ledger_version": LEDGER_VERSION,
    }
    h = sha256(json.dumps(inputs, ensure_ascii=False, sort_keys=True).encode("utf-8"))
    # Include the actual local files read by the comparison and every calculation dependency.
    sources = [Path(__file__).with_name(f"{name}.py") for name in (
        "sizing_cache", "safeio", "sizing_daily", "sizing_ledger", "sizing_validation", "sizing_methods", "sizing_execution",
        "trading_cost", "kelly_sizing", "credit_score", "predictor", "sizing_model8", "sizing_history")]
    sources += [ROOT_DIR / "data/store/SPY_daily.csv",
                ROOT_DIR / "research/benchmark_data/spy_distributions_ssga.json"]
    for path in sources:
        h.update(path.name.encode("utf-8"))
        h.update(sha256(path.read_bytes()).digest() if path.is_file() else b"missing")
    return h.hexdigest()


def _encode(value):
    # JSON 只解码数据。二进制数组保留浮点逐位精度与 datetime64 类型。
    if isinstance(value, np.ndarray) and not value.dtype.hasobject:
        return {"__array__": base64.b64encode(value.tobytes()).decode("ascii"),
                "dtype": value.dtype.str, "shape": value.shape}
    if isinstance(value, pd.DataFrame) and isinstance(value.index, pd.RangeIndex):
        return {"__frame__": [(c, value[c].to_numpy()) for c in value.columns],
                "index": [value.index.start, value.index.stop, value.index.step]}
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"仓控缓存不支持 {type(value).__name__}")


def _decode(obj):
    if "__array__" in obj:
        dtype = np.dtype(obj["dtype"])
        if dtype.hasobject:
            raise ValueError("仓控缓存只接受纯数据数组")
        raw = base64.b64decode(obj["__array__"], validate=True)
        return np.frombuffer(raw, dtype=dtype).reshape(obj["shape"]).copy()
    if "__frame__" in obj:
        return pd.DataFrame(dict(obj["__frame__"]), index=pd.RangeIndex(*obj["index"]))
    return obj


def cached_walkforward(cfg, frames, *, method_workers=None, status=None):
    start = perf_counter()
    profile = str(cfg.get("active_profile") or "默认")
    key, path = None, None
    try:
        key = _key(cfg, frames)
        path = CACHE_DIR / (sha256(profile.encode("utf-8")).hexdigest() + ".json.gz")
        if path.is_file():
            with gzip.open(path, "rt", encoding="utf-8") as f:
                # 先校验输入指纹，失效时无需解码整个文件。
                if f.readline().strip() == key:
                    wf = json.load(f, object_hook=_decode)
                    if wf["ledger_version"] == LEDGER_VERSION and wf["dates"]:
                        if status is not None:
                            status.update(hit=True, seconds=perf_counter() - start)
                        log.info("组合 %s 仓控结算复用，%.2f 秒", profile, perf_counter() - start)
                        return wf
    except (OSError, ValueError, KeyError, TypeError, EOFError, OverflowError) as exc:
        log.warning("组合 %s 仓控缓存读取失败，重新结算：%s", profile, exc)

    wf = run_daily_walkforward(cfg, frames, method_workers=method_workers,history_policy='execution20')
    if key is not None and path is not None:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=path.parent, delete=False) as f:
                tmp = Path(f.name)
            try:
                payload = json.dumps(wf, default=_encode, ensure_ascii=False, separators=(",", ":"))
                with gzip.open(tmp, "wt", compresslevel=1, encoding="utf-8") as f:
                    f.write(key + "\n")
                    f.write(payload)
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)
        except (OSError, ValueError, TypeError) as exc:
            log.warning("组合 %s 仓控缓存写入失败，继续使用计算结果：%s", profile, exc)
    if status is not None:
        status.update(hit=False, seconds=perf_counter() - start)
    log.info("组合 %s 仓控结算重算，%.2f 秒", profile, perf_counter() - start)
    return wf
