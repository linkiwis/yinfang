"""用户自定义因子：受限表达式引擎。

用户写一行表达式，例如::

    ts_mean(close, 20) / close - 1
    (close - ts_min(low, 20)) / (ts_max(high, 20) - ts_min(low, 20) + 1e-12)
    -cs_rank(ts_mean(volume, 5) / ts_mean(volume, 60))

系统用 ast 白名单解析后在【面板】上向量化求值：
panel[k] 形如 (T, N)，T=交易日、N=标的。
ts_* 沿时间轴（每只票自己的历史），cs_* 沿截面（同一交易日各票之间）。

安全边界（有意为之，不要放宽）：
- 不 import、不 eval/exec 任意代码、不访问属性、不读写文件；
- 只认白名单里的列名与函数，表达式 ≤400 字符、AST 节点 ≤160；
- 求值异常一律转成可读的中文错误，不把 traceback 甩给用户。
"""
from __future__ import annotations

import ast
import numpy as np
import pandas as pd

MAX_LEN = 400
MAX_NODES = 160
MAX_WINDOW = 500
FID_PREFIX = "USER_"

# 可直接引用的价量列（panel 缺列时该列整列 nan，不报错，便于试算提示）
BASE_COLUMNS = ("open", "high", "low", "close", "volume", "amount")
# 派生列
DERIVED = ("tp", "hl2", "ohlc4", "vwap", "ret", "logret")

_CACHE: dict[str, ast.Expression] = {}


class ExprError(ValueError):
    """表达式不合法或算不出来时抛出的可读错误。"""


# --------------------------------------------------------------------------
# 基础运算
# --------------------------------------------------------------------------

def _arr(x) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    if a.ndim == 0:
        raise ExprError("这里需要一个序列，不是单个数字")
    if a.ndim == 1:
        a = a[:, None]
    return a


def _safe_div(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        r = np.divide(a, b)
    return np.where(np.isfinite(r), r, np.nan)


def _clean(x):
    a = np.asarray(x, dtype=float)
    with np.errstate(invalid="ignore", over="ignore"):
        return np.where(np.isfinite(a), a, np.nan)


def _win(n) -> int:
    try:
        v = int(round(float(np.asarray(n, dtype=float).ravel()[0])))
    except Exception:
        raise ExprError("窗口参数必须是整数常量") from None
    if not 1 <= v <= MAX_WINDOW:
        raise ExprError(f"窗口需在 1–{MAX_WINDOW} 之间，当前 {v}")
    return v


def _roll(x, n, how, **kw):
    a = _arr(x)
    return getattr(pd.DataFrame(a).rolling(_win(n), min_periods=2), how)(**kw).to_numpy()


# --------------------------------------------------------------------------
# 函数白名单
# --------------------------------------------------------------------------

FUNCS: dict[str, object] = {}


def _reg(name):
    def deco(fn):
        FUNCS[name] = fn
        return fn
    return deco


# --- 逐元素 ---
@_reg("abs")
def _abs(x):
    return np.abs(_arr(x))


@_reg("sqrt")
def _sqrt(x):
    return _clean(np.sqrt(np.abs(_arr(x))))


@_reg("log")
def _log(x):
    return _clean(np.log(np.abs(_arr(x))))


@_reg("exp")
def _exp(x):
    return _clean(np.exp(np.clip(_arr(x), -50, 50)))


@_reg("sign")
def _sign(x):
    return np.sign(_arr(x))


@_reg("maximum")
def _maximum(a, b):
    return np.fmax(a, b)


@_reg("minimum")
def _minimum(a, b):
    return np.fmin(a, b)


@_reg("where")
def _where(cond, a, b):
    return np.where(np.asarray(cond, dtype=bool), a, b)


@_reg("clip")
def _clip(x, lo, hi):
    return np.clip(_arr(x), float(lo), float(hi))


# --- 时序（axis=0） ---
@_reg("ts_mean")
def _ts_mean(x, n):
    return _roll(x, n, "mean").astype(float)


@_reg("ts_std")
def _ts_std(x, n):
    return _roll(x, n, "std").astype(float)


@_reg("ts_sum")
def _ts_sum(x, n):
    return _roll(x, n, "sum").astype(float)


@_reg("ts_max")
def _ts_max(x, n):
    return _roll(x, n, "max").astype(float)


@_reg("ts_min")
def _ts_min(x, n):
    return _roll(x, n, "min").astype(float)


@_reg("ts_median")
def _ts_median(x, n):
    return _roll(x, n, "median").astype(float)


@_reg("ts_shift")
def _ts_shift(x, n):
    a = _arr(x)
    k = _win(n) if n is not None else 1
    out = np.full_like(a, np.nan)
    if k < a.shape[0]:
        out[k:] = a[:-k]
    return out


@_reg("ts_delta")
def _ts_delta(x, n):
    a = _arr(x)
    k = _win(n)
    out = np.full_like(a, np.nan)
    if k < a.shape[0]:
        out[k:] = a[k:] - a[:-k]
    return out


@_reg("ts_pct")
def _ts_pct(x, n):
    a = _arr(x)
    k = _win(n)
    prev = np.full_like(a, np.nan)
    if k < a.shape[0]:
        prev[k:] = a[:-k]
    return _safe_div(a, prev) - 1.0


@_reg("ts_rank")
def _ts_rank(x, n):
    a = _arr(x)
    return pd.DataFrame(a).rolling(_win(n), min_periods=2).rank(pct=True).to_numpy()


@_reg("ts_zscore")
def _ts_zscore(x, n):
    a = _arr(x)
    df = pd.DataFrame(a)
    w = df.rolling(_win(n), min_periods=2)
    sd = w.std().to_numpy()
    return _safe_div(a - w.mean().to_numpy(), sd)


@_reg("ts_argmax")
def _ts_argmax(x, n):
    a = _arr(x)
    return pd.DataFrame(a).rolling(_win(n), min_periods=2).apply(
        lambda z: float(np.argmax(z)) / max(1, len(z) - 1), raw=True).to_numpy()


@_reg("ts_argmin")
def _ts_argmin(x, n):
    a = _arr(x)
    return pd.DataFrame(a).rolling(_win(n), min_periods=2).apply(
        lambda z: float(np.argmin(z)) / max(1, len(z) - 1), raw=True).to_numpy()


@_reg("ts_corr")
def _ts_corr(x, y, n):
    a, b = _arr(x), _arr(y)
    w = _win(n)
    da, db = pd.DataFrame(a), pd.DataFrame(b)
    cov = da.rolling(w, min_periods=3).cov(db).to_numpy()
    den = (da.rolling(w, min_periods=3).std().to_numpy()
           * db.rolling(w, min_periods=3).std().to_numpy())
    return _safe_div(cov, den)


@_reg("ts_cov")
def _ts_cov(x, y, n):
    a, b = _arr(x), _arr(y)
    return pd.DataFrame(a).rolling(_win(n), min_periods=3).cov(pd.DataFrame(b)).to_numpy()


# --- 截面（axis=1） ---
@_reg("cs_rank")
def _cs_rank(x):
    return pd.DataFrame(_arr(x)).rank(axis=1, pct=True).to_numpy()


@_reg("cs_demean")
def _cs_demean(x):
    a = _arr(x)
    return a - np.nanmean(a, axis=1, keepdims=True)


@_reg("cs_zscore")
def _cs_zscore(x):
    a = _arr(x)
    mu = np.nanmean(a, axis=1, keepdims=True)
    sd = np.nanstd(a, axis=1, ddof=1, keepdims=True)
    return _safe_div(a - mu, sd)


@_reg("cs_scale")
def _cs_scale(x):
    a = _arr(x)
    den = np.nansum(np.abs(a), axis=1, keepdims=True)
    return _safe_div(a, den)


# --------------------------------------------------------------------------
# 解析与求值
# --------------------------------------------------------------------------

_ALLOWED_NODES = (
    ast.Expression, ast.BinOp, ast.UnaryOp, ast.Call, ast.Name, ast.Constant,
    ast.Compare, ast.BoolOp, ast.IfExp, ast.Load,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod,
    ast.USub, ast.UAdd, ast.Not, ast.And, ast.Or,
    ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE,
)


def _check(tree: ast.Expression):
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODES):
            raise ExprError(f"不支持的写法：{type(node).__name__}（只允许四则运算、比较和白名单函数）")
        if isinstance(node, ast.Name):
            if node.id.startswith("_") or node.id not in FUNCS and node.id not in BASE_COLUMNS + DERIVED:
                hint = "函数名" if node.id.endswith(("mean", "std", "rank")) else "列名"
                raise ExprError(f"未知{hint}：{node.id}")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in FUNCS:
                raise ExprError("只能调用白名单内的函数")
            if node.keywords:
                raise ExprError("函数不支持关键字参数，按位置写即可")
            if len(node.args) > 4:
                raise ExprError("参数过多")
        if isinstance(node, ast.Constant) and not isinstance(node.value, (int, float, bool)):
            raise ExprError("只支持数字常量")


def compile_expr(expr: str) -> ast.Expression:
    """把表达式解析成 AST，不合法时抛 ExprError。"""
    text = (expr or "").strip()
    if not text:
        raise ExprError("表达式为空")
    if len(text) > MAX_LEN:
        raise ExprError(f"表达式过长（{len(text)} 字符，上限 {MAX_LEN}）")
    if text in _CACHE:
        return _CACHE[text]
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        raise ExprError(f"语法错误：{exc.msg}") from None
    if sum(1 for _ in ast.walk(tree)) > MAX_NODES:
        raise ExprError("表达式过于复杂，请拆成更短的式子")
    _check(tree)
    _CACHE[text] = tree
    return tree


def columns_of(panel: dict) -> dict:
    """把面板展开成可引用的列，缺失列给整块 nan。"""
    shape = np.asarray(panel["close"]).shape
    cols = {}
    for name in BASE_COLUMNS:
        value = panel.get(name)
        cols[name] = np.asarray(value, dtype=float) if value is not None else np.full(shape, np.nan)
    o, h, l, c = cols["open"], cols["high"], cols["low"], cols["close"]
    cols["tp"] = (o + h + l + c) / 4.0
    cols["hl2"] = (h + l) / 2.0
    cols["ohlc4"] = (h + l + c + o) / 4.0
    cols["vwap"] = _safe_div(cols["amount"], cols["volume"])
    cols["vwap"] = np.where(np.isfinite(cols["vwap"]), cols["vwap"], cols["tp"])
    prev = np.full_like(c, np.nan)
    if c.shape[0] > 1:
        prev[1:] = c[:-1]
    cols["ret"] = _safe_div(c, prev) - 1.0
    cols["logret"] = _clean(np.log(_safe_div(c, prev)))
    return cols


def _eval(node, ctx: dict):
    if isinstance(node, ast.Expression):
        return _eval(node.body, ctx)
    if isinstance(node, ast.Constant):
        return float(node.value)
    if isinstance(node, ast.Name):
        if node.id in ctx:
            return ctx[node.id]
        raise ExprError(f"列 {node.id} 当前不可用")
    if isinstance(node, ast.UnaryOp):
        value = _eval(node.operand, ctx)
        if isinstance(node.op, ast.USub):
            return -np.asarray(value, dtype=float)
        if isinstance(node.op, ast.UAdd):
            return np.asarray(value, dtype=float)
        return np.logical_not(value)
    if isinstance(node, ast.BinOp):
        a = np.asarray(_eval(node.left, ctx), dtype=float)
        b = np.asarray(_eval(node.right, ctx), dtype=float)
        if isinstance(node.op, ast.Add):
            return a + b
        if isinstance(node.op, ast.Sub):
            return a - b
        if isinstance(node.op, ast.Mult):
            return a * b
        if isinstance(node.op, ast.Div):
            return _safe_div(a, b)
        if isinstance(node.op, ast.Pow):
            with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
                return _clean(np.power(a, np.clip(b, -8, 8)))
        return _clean(np.mod(a, np.where(b == 0, np.nan, b)))
    if isinstance(node, ast.Compare):
        left = _eval(node.left, ctx)
        out = True
        for op, comparator in zip(node.ops, node.comparators):
            right = _eval(comparator, ctx)
            if isinstance(op, ast.Gt):
                out = np.greater(left, right)
            elif isinstance(op, ast.GtE):
                out = np.greater_equal(left, right)
            elif isinstance(op, ast.Lt):
                out = np.less(left, right)
            elif isinstance(op, ast.LtE):
                out = np.less_equal(left, right)
            elif isinstance(op, ast.Eq):
                out = np.equal(left, right)
            else:
                out = np.not_equal(left, right)
            left = right
        return out
    if isinstance(node, ast.BoolOp):
        values = [_eval(v, ctx) for v in node.values]
        out = values[0]
        for value in values[1:]:
            out = np.logical_and(out, value) if isinstance(node.op, ast.And) else np.logical_or(out, value)
        return out
    if isinstance(node, ast.IfExp):
        return np.where(np.asarray(_eval(node.test, ctx), dtype=bool),
                        _eval(node.body, ctx), _eval(node.orelse, ctx))
    if isinstance(node, ast.Call):
        return FUNCS[node.func.id](*[_eval(a, ctx) for a in node.args])
    raise ExprError(f"不支持的写法：{type(node).__name__}")


def evaluate(expr: str, panel: dict) -> np.ndarray:
    """在面板上算出因子值，形状与 close 一致；算不出有效值时报错。"""
    import warnings
    tree = compile_expr(expr)
    ctx = columns_of(panel)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            out = _eval(tree, ctx)
    except ExprError:
        raise
    except ZeroDivisionError:
        raise ExprError("表达式里出现除以 0") from None
    except Exception as exc:  # noqa: BLE001 - 统一转可读错误
        raise ExprError(f"表达式算不出来：{exc}") from None
    arr = np.asarray(out, dtype=float)
    shape = np.asarray(panel["close"]).shape
    if arr.ndim == 0:
        arr = np.full(shape, float(arr))
    elif arr.ndim == 1:
        arr = np.repeat(arr[:, None], shape[1], axis=1) if arr.shape[0] == shape[0] else np.repeat(arr[None, :], shape[0], axis=0)
    if arr.shape != shape:
        raise ExprError(f"结果形状 {arr.shape} 与面板 {shape} 不一致，检查是否混用了时序与截面函数")
    arr = _clean(arr)
    if not np.isfinite(arr).any():
        raise ExprError("该表达式在当前数据上没有任何有效值，检查列名、窗口或是否全被除零")
    return arr


def test_expr(expr: str, panel: dict, symbols=None) -> dict:
    """试算：返回有效值统计，供界面展示。"""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        arr = evaluate(expr, panel)
    finite = np.isfinite(arr)
    total = int(finite.size)
    valid = int(finite.sum())
    stats = {
        "总数": total, "有效": valid,
        "有效率": round(valid / total, 4) if total else 0.0,
        "截面最小": round(float(np.nanmin(arr)), 6),
        "截面最大": round(float(np.nanmax(arr)), 6),
        "最新截面": {},
    }
    last = arr[-1]
    names = list(symbols or [])
    for i, value in enumerate(np.ravel(last)):
        if np.isfinite(value):
            label = names[i] if i < len(names) else f"#{i + 1}"
            stats["最新截面"][label] = round(float(value), 6)
    return stats


# --------------------------------------------------------------------------
# 存取（写 config.json 的 factor_pool.custom_factors）
# --------------------------------------------------------------------------

def items(cfg: dict | None = None) -> dict:
    if cfg is None:
        from .config import load_config
        cfg = load_config()
    return dict(((cfg.get("factor_pool") or {}).get("custom_factors") or {}))


def is_valid_row(row: dict | None) -> bool:
    """登记项是否带可执行表达式（老版本只有说明的条目返回 False）。"""
    if not isinstance(row, dict):
        return False
    expr = str(row.get("expr") or "").strip()
    if not expr:
        return False
    try:
        compile_expr(expr)
        return True
    except ExprError:
        return False


def add(name: str, expr: str, note: str = "", *, previous=None):
    """新增一个自定义因子；返回 (ok, message, fid)。"""
    label = (name or "").strip()
    text = (expr or "").strip()
    if not label or len(label) > 30 or not label.isprintable():
        return False, "名称需为 1–30 个可显示字符", ""
    compile_expr(text)  # 语法不合法直接抛 ExprError 给界面
    from datetime import datetime
    from uuid import uuid4
    from . import factor_pool as fp
    fid = FID_PREFIX + uuid4().hex[:8].upper()

    def edit(cfg, state):
        rows = state.setdefault("custom_factors", {})
        if any(str(r.get("name") or "").casefold() == label.casefold() for r in rows.values()):
            raise ValueError("因子名称重复")
        if any(str(r.get("expr") or "").strip() == text for r in rows.values()):
            raise ValueError("这个表达式已经存在")
        rows[fid] = {"name": label, "desc": note.strip() or text, "expr": text,
                     "family": "自定义", "status": "可运行",
                     "created": datetime.now().strftime("%Y-%m-%d %H:%M")}

    ok, msg = fp._edit(edit, f"已加入自定义因子「{label}」", previous)
    return ok, msg, (fid if ok else "")


def remove(fid: str, *, previous=None):
    from . import factor_pool as fp

    def edit(cfg, state):
        rows = state.setdefault("custom_factors", {})
        if fid not in rows:
            raise ValueError("该因子不存在")
        used = [pid for pid, row in (state.get("packs") or {}).items() if fid in (row.get("factors") or [])]
        if used:
            raise ValueError("仍被组合使用，先移出：" + "、".join(used))
        rows.pop(fid, None)

    return fp._edit(edit, f"已删除自定义因子 {fid}", previous)


def evaluate_ids(panel: dict, ids) -> dict:
    """批量算自定义因子列，供 factor_runtime.features 拼接。"""
    rows = items()
    out = {}
    for fid in ids:
        row = rows.get(fid)
        if not isinstance(row, dict):
            raise ValueError(f"未知自定义因子：{fid}（可能在另一个工作台或已被删除）")
        if not is_valid_row(row):
            raise ValueError(f"自定义因子 {fid} 没有可执行表达式")
        out[fid] = evaluate(row["expr"], panel)
    return out


def sample_panel(limit: int = 6):
    """取本地已有行情拼一个小面板（试算/CLI 共用）；无数据返回 (None, [])。"""
    from . import datastore
    from .factor_runtime import SPEC

    frames = {}
    for symbol in SPEC["reference_symbols"]:
        try:
            frame = datastore.load_kline(symbol)
        except Exception:
            continue
        if frame is None or not len(frame):
            continue
        frames[symbol] = frame.set_index(pd.to_datetime(frame["date"]))
        if len(frames) >= limit:
            break
    if not frames:
        return None, []
    symbols = list(frames)
    index = None
    for symbol in symbols:
        index = frames[symbol].index if index is None else index.union(frames[symbol].index)
    keys = ("open", "high", "low", "close", "volume", "amount")
    panel = {key: np.full((len(index), len(symbols)), np.nan) for key in keys}
    for j, symbol in enumerate(symbols):
        frame = frames[symbol].reindex(index)
        for key in keys:
            if key in frame.columns:
                panel[key][:, j] = pd.to_numeric(frame[key], errors="coerce").to_numpy()
    return panel, symbols


def main(argv=None):
    """命令行自检：`--modul us_stock_predictor.user_factors [list|test|selftest]`。"""
    import sys as _sys
    args = list(_sys.argv[1:] if argv is None else argv)
    cmd = args[0] if args else "list"

    if cmd == "list":
        rows = items()
        if not rows:
            print("还没有自定义因子。")
            return 0
        for fid, row in rows.items():
            print(f"{fid}  {row.get('name','')}  {row.get('expr','')}")
        return 0

    if cmd == "test" and len(args) >= 2:
        expr = " ".join(args[1:])
        panel, symbols = sample_panel()
        if panel is None:
            print("本地没有行情数据，先把 CSV 导入 data/store 再试。")
            return 2
        try:
            stats = test_expr(expr, panel, symbols)
        except ExprError as exc:
            print("试算失败：" + str(exc))
            return 1
        print(f"标的 {len(symbols)} 只 × {panel['close'].shape[0]} 日")
        print(f"有效值 {stats['有效']}/{stats['总数']}（{stats['有效率']*100:.1f}%）")
        print(f"范围 {stats['截面最小']} ～ {stats['截面最大']}")
        return 0

    if cmd == "selftest":
        panel, symbols = sample_panel()
        ok = True
        if panel is None:
            print("[skip] 无本地行情，跳过求值用例")
        else:
            cases = ["ts_mean(close, 20) / close - 1",
                     "-cs_rank(ts_mean(volume, 5) / ts_mean(volume, 60))",
                     "ts_corr(ret, volume, 20)"]
            for expr in cases:
                try:
                    test_expr(expr, panel, symbols)
                    print(f"[ok] {expr}")
                except Exception as exc:
                    ok = False
                    print(f"[fail] {expr} -> {exc}")
        bad = ["__import__('os').system('echo hi')", "close[0]", "eval('1+1')",
               "close.real", "foo(close)"]
        for expr in bad:
            try:
                compile_expr(expr)
                ok = False
                print(f"[leak] 未拦截 {expr}")
            except ExprError:
                print(f"[blocked] {expr}")
        print("结果：" + ("全部通过" if ok else "存在失败项"))
        return 0 if ok else 1

    print("用法：user_factors [list | test <表达式> | selftest]")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
