# -*- coding: utf-8 -*-
"""Agent 可调用的本地工具。

设计原则：
1. 只读工具（ro）自动执行；写工具（rw）必须由用户在界面上确认后才执行。
2. 全部走文件与轻量解析，不 import pandas 等重模块，避免拖慢界面。
3. 任何异常都不外抛，转为可读的错误文本交还给模型。
4. 输出统一截断，防止把上下文撑爆。
"""
from __future__ import annotations

import csv
import json
import math
import pathlib
import re

MAX_CHARS = 4000
WRITE_KEYS = {"lookback_days", "risk_free_rate_annual", "active_model",
              "benchmark", "trading_days_per_year", "report_language"}


# ------------------------------------------------------------------ 小工具

def _cfg(root) -> dict:
    try:
        return json.loads((pathlib.Path(root) / "config.json").read_text(encoding="utf-8-sig"))
    except Exception:
        return {}


def _clip(text: str, limit: int = MAX_CHARS) -> str:
    text = str(text)
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n…（已截断，共 {len(text)} 字符）"


def _store(root) -> pathlib.Path:
    return pathlib.Path(root) / "data" / "store"


def _csv_rows(path: pathlib.Path) -> list[list[str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.reader(f))


def _num(x, default=0.0) -> float:
    try:
        v = float(x)
        return v if math.isfinite(v) else default
    except Exception:
        return default


def _strip_html(text: str) -> str:
    text = re.sub(r"(?is)<(script|style).*?</\1>", " ", text)
    text = re.sub(r"(?s)<[^>]+>", " ", text)
    text = re.sub(r"&nbsp;", " ", text)
    text = re.sub(r"&lt;", "<", text)
    text = re.sub(r"&gt;", ">", text)
    text = re.sub(r"&amp;", "&", text)
    return re.sub(r"[ \t]+", " ", re.sub(r"\n{3,}", "\n\n", text)).strip()


# ------------------------------------------------------------------ 只读工具

def t_watchlist(root, args):
    cfg = _cfg(root)
    wl = cfg.get("watchlist") or []
    if not wl:
        return "标的池为空。"
    lines = [f"标的池 {len(wl)} 只（基准 {cfg.get('benchmark','—')}，当前模型 {cfg.get('active_model','—')}）："]
    for row in wl:
        if isinstance(row, dict):
            lines.append(f"- {row.get('symbol','')}  别名：{row.get('alias') or '—'}")
        else:
            lines.append(f"- {row}")
    return "\n".join(lines)


def t_config_summary(root, args):
    cfg = _cfg(root)
    keep = {
        "active_model": "当前预测模型",
        "benchmark": "基准",
        "lookback_days": "回看天数",
        "trading_days_per_year": "年交易日",
        "risk_free_rate_annual": "无风险利率",
        "pipeline_mode": "流水线模式",
        "report_language": "报告语言",
    }
    lines = ["当前配置："]
    for k, label in keep.items():
        if k in cfg:
            lines.append(f"- {label}（{k}）= {cfg[k]}")
    for sec in ("model", "backtest", "trading_cost", "factor_pool", "prediction_layer"):
        v = cfg.get(sec)
        if isinstance(v, dict):
            brief = ", ".join(f"{kk}={vv}" for kk, vv in list(v.items())[:8]
                              if not isinstance(vv, (dict, list)))
            lines.append(f"- {sec}：{brief or '（略）'}")
    wl = cfg.get("watchlist") or []
    lines.append(f"- 标的池：{len(wl)} 只")
    return "\n".join(lines)


def _load_factors(root) -> list[dict]:
    p = pathlib.Path(root) / "data" / "factor_taxonomy.json"
    try:
        d = json.loads(p.read_text(encoding="utf-8-sig"))
    except Exception:
        return []
    fs = d.get("factors") if isinstance(d, dict) else d
    return fs if isinstance(fs, list) else []


def _grade_norm(v: str) -> str:
    """等级归一：高/A/3 → 高；中/B/2 → 中；低/C/1 → 低。"""
    v = (v or "").strip().upper()
    if v in ("高", "A", "S", "3"):
        return "高"
    if v in ("中", "B", "2"):
        return "中"
    if v in ("低", "C", "D", "1"):
        return "低"
    return v


def t_list_factors(root, args):
    fs = _load_factors(root)
    if not fs:
        return "没有找到因子库文件 data/factor_taxonomy.json。"
    style = (args.get("style") or "").strip()
    grade = (args.get("grade") or "").strip().upper()
    limit = int(args.get("limit") or 30)
    rows = []
    for f in fs:
        if style and style not in str(f.get("风格", "")) and style not in str(f.get("风格细分", "")):
            continue
        if grade and _grade_norm(str(f.get("等级", ""))) != _grade_norm(grade):
            continue
        rows.append(f)
    head = f"因子库共 {len(fs)} 个"
    if style or grade:
        head += f"，筛选后 {len(rows)} 个（风格={style or '不限'}，等级={grade or '不限'}）"
    lines = [head + "："]
    for f in rows[:limit]:
        lines.append(
            f"- {f.get('id')} 「{f.get('中文名','')}」 风格={f.get('风格','')}/{f.get('风格细分','')} "
            f"窗口={f.get('窗口','')} 等级={f.get('等级','')} 方向={f.get('方向','')} "
            f"IC中性={f.get('IC中性','')} t={f.get('t中性','')} 覆盖={f.get('覆盖','')}")
    if len(rows) > limit:
        lines.append(f"…还有 {len(rows) - limit} 个未列出，可提高 limit 或加筛选条件。")
    return "\n".join(lines)


def t_factor_detail(root, args):
    fid = str(args.get("factor_id") or "").strip()
    if not fid:
        return "需要提供 factor_id。"
    for f in _load_factors(root):
        if str(f.get("id")) == fid or str(f.get("中文名")) == fid:
            lines = [f"因子 {f.get('id')} 「{f.get('中文名','')}」"]
            for k, v in f.items():
                if k in ("id", "中文名"):
                    continue
                lines.append(f"  {k}: {v}")
            return "\n".join(lines)
    return f"没有找到因子 {fid}，可用 list_factors 查看全部 id。"


def t_list_reports(root, args):
    base = pathlib.Path(root) / "reports"
    if not base.exists():
        return "reports 目录还不存在（尚未生成过报告）。"
    files = sorted([p for p in base.rglob("*") if p.is_file()],
                   key=lambda p: p.stat().st_mtime, reverse=True)
    if not files:
        return "reports 目录为空，尚未生成报告。"
    lines = [f"共 {len(files)} 个报告文件（按时间倒序，最多列 20 个）："]
    for p in files[:20]:
        import datetime
        ts = datetime.datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
        lines.append(f"- {p.relative_to(base).as_posix()}  {p.stat().st_size // 1024} KB  {ts}")
    return "\n".join(lines)


def t_read_report(root, args):
    name = str(args.get("name") or "").strip()
    if not name:
        return "需要提供报告文件名，可用 list_reports 查看。"
    base = (pathlib.Path(root) / "reports").resolve()
    target = (base / name).resolve()
    if not str(target).startswith(str(base)):
        return "路径不合法。"
    if not target.exists():
        return f"找不到报告 {name}。"
    try:
        raw = target.read_text(encoding="utf-8", errors="replace")
    except Exception as e:
        return f"读取失败：{e}"
    if target.suffix.lower() in (".html", ".htm"):
        raw = _strip_html(raw)
    return _clip(raw, int(args.get("max_chars") or 3000))


def t_tail_log(root, args):
    base = pathlib.Path(root) / "logs"
    if not base.exists():
        return "logs 目录不存在。"
    files = sorted([p for p in base.glob("*.log")], key=lambda p: p.stat().st_mtime, reverse=True)
    if not files:
        return "没有日志文件。"
    n = min(int(args.get("lines") or 60), 300)
    try:
        lines = files[0].read_text(encoding="utf-8", errors="replace").splitlines()
    except Exception as e:
        return f"读取失败：{e}"
    return f"{files[0].name}（最后 {n} 行）：\n" + "\n".join(lines[-n:])


def t_check_data(root, args):
    store = _store(root)
    if not store.exists():
        return "data/store 不存在，还没有导入任何行情。"
    files = sorted(store.glob("*.csv"))
    if not files:
        return "data/store 为空，请先导入行情 CSV。"
    need = ["date", "open", "close", "high", "low", "volume"]
    lines = [f"共 {len(files)} 个 CSV："]
    problems = []
    for p in files:
        try:
            rows = _csv_rows(p)
        except Exception as e:
            problems.append(f"{p.name} 读取失败：{e}")
            continue
        if not rows:
            problems.append(f"{p.name} 是空文件")
            continue
        header = [h.strip().lower() for h in rows[0]]
        missing = [c for c in need if c not in header]
        body = rows[1:]
        first = body[0][0] if body else "—"
        last = body[-1][0] if body else "—"
        lines.append(f"- {p.stem}: {len(body)} 行，{first} → {last}"
                     + (f"，缺列 {missing}" if missing else ""))
        if missing:
            problems.append(f"{p.stem} 缺列 {missing}")
        if len(body) < 120:
            problems.append(f"{p.stem} 只有 {len(body)} 行，样本偏少")
    if problems:
        lines.append("\n需要留意：")
        lines.extend("- " + x for x in problems[:12])
    return "\n".join(lines)


def t_symbol_stats(root, args):
    sym = str(args.get("symbol") or "").strip().upper()
    if not sym:
        return "需要提供 symbol，例如 AAPL。"
    p = _store(root) / f"{sym}_daily.csv"
    if not p.exists():
        alt = _store(root) / f"{sym}.csv"
        p = alt if alt.exists() else p
    if not p.exists():
        return f"没有 {sym} 的数据文件。"
    try:
        rows = _csv_rows(p)
    except Exception as e:
        return f"读取失败：{e}"
    if len(rows) < 3:
        return f"{sym} 数据行数不足。"
    header = [h.strip().lower() for h in rows[0]]
    try:
        ci = header.index("close")
        di = header.index("date")
        vi = header.index("volume") if "volume" in header else None
    except ValueError:
        return f"{sym} 缺少 date/close 列。"
    series = []
    for r in rows[1:]:
        try:
            series.append((r[di], _num(r[ci]), _num(r[vi]) if vi is not None else 0.0))
        except Exception:
            continue
    window = int(args.get("window") or 252)
    series = series[-window:] if window > 0 else series
    if len(series) < 3:
        return f"{sym} 有效数据不足。"
    closes = [c for _, c, _ in series if c > 0]
    if len(closes) < 3:
        return f"{sym} 收盘价数据异常。"
    rets = [closes[i] / closes[i - 1] - 1 for i in range(1, len(closes)) if closes[i - 1] > 0]
    total = closes[-1] / closes[0] - 1
    mean = sum(rets) / len(rets)
    var = sum((r - mean) ** 2 for r in rets) / max(1, len(rets) - 1)
    vol = math.sqrt(var) * math.sqrt(252)
    peak = -1e18
    mdd = 0.0
    for c in closes:
        peak = max(peak, c)
        if peak > 0:
            mdd = min(mdd, c / peak - 1)
    avg_vol = sum(v for _, _, v in series) / len(series)
    return (f"{sym} 近 {len(series)} 个交易日（{series[0][0]} → {series[-1][0]}）\n"
            f"- 区间收益：{total*100:.2f}%\n"
            f"- 年化波动：{vol*100:.2f}%\n"
            f"- 区间最大回撤：{mdd*100:.2f}%\n"
            f"- 日均成交量：{avg_vol:,.0f}\n"
            f"- 最新收盘：{closes[-1]:.2f}\n"
            f"注：用日收盘价直接计算，未计分红与拆股调整。")


def t_portfolio_metrics(root, args):
    base = pathlib.Path(root) / "reports"
    if not base.exists():
        return "还没有报告目录，先跑一次组合回测。"
    cands = []
    for p in base.rglob("*"):
        if p.is_file() and p.suffix.lower() in (".json", ".md", ".txt"):
            cands.append(p)
    cands = sorted(cands, key=lambda p: p.stat().st_mtime, reverse=True)[:5]
    if not cands:
        return "报告目录里没有可解析的指标文件（json/md/txt）。"
    out = []
    for p in cands[:3]:
        try:
            raw = p.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        if p.suffix.lower() == ".json":
            try:
                d = json.loads(raw)
                keys = ("annual", "sharpe", "mdd", "max_drawdown", "cagr", "win_rate", "calmar")
                picked = {k: v for k, v in (d.items() if isinstance(d, dict) else [])
                          if any(s in str(k).lower() for s in keys)}
                out.append(f"{p.name}: {json.dumps(picked, ensure_ascii=False)[:600] if picked else _clip(raw, 600)}")
            except Exception:
                out.append(f"{p.name}: {_clip(raw, 600)}")
        else:
            out.append(f"{p.name}: {_clip(raw, 600)}")
    return "最近的指标相关文件：\n" + "\n\n".join(out)


# ------------------------------------------------------------------ 写工具

def t_set_config(root, args):
    key = str(args.get("key") or "").strip()
    val = args.get("value")
    if key not in WRITE_KEYS:
        return f"不允许修改 {key}。可改项：{', '.join(sorted(WRITE_KEYS))}"
    p = pathlib.Path(root) / "config.json"
    cfg = _cfg(root)
    old = cfg.get(key)
    if isinstance(old, (int, float)) and not isinstance(old, bool):
        try:
            val = type(old)(float(val))
        except Exception:
            return f"{key} 需要数值，收到 {val!r}。"
    cfg[key] = val
    p.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    return f"已把 {key} 从 {old!r} 改为 {val!r}。"


def t_pool_add(root, args):
    sym = str(args.get("symbol") or "").strip().upper()
    alias = str(args.get("alias") or "").strip()
    if not sym:
        return "需要提供 symbol。"
    p = pathlib.Path(root) / "config.json"
    cfg = _cfg(root)
    wl = cfg.get("watchlist") or []
    exists = any((r.get("symbol") if isinstance(r, dict) else r) == sym for r in wl)
    if exists:
        return f"{sym} 已在标的池中。"
    wl.append({"symbol": sym, "alias": alias} if alias else {"symbol": sym, "alias": ""})
    cfg["watchlist"] = wl
    p.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    return f"已加入 {sym}，标的池现有 {len(wl)} 只。"


def t_pool_remove(root, args):
    sym = str(args.get("symbol") or "").strip().upper()
    if not sym:
        return "需要提供 symbol。"
    p = pathlib.Path(root) / "config.json"
    cfg = _cfg(root)
    wl = cfg.get("watchlist") or []
    keep = [r for r in wl if (r.get("symbol") if isinstance(r, dict) else r) != sym]
    if len(keep) == len(wl):
        return f"{sym} 不在标的池中。"
    if not keep:
        return "不能把标的池清空。"
    cfg["watchlist"] = keep
    p.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    return f"已移除 {sym}，标的池现有 {len(keep)} 只。"


# ------------------------------------------------------------------ 注册表

def _schema(props: dict, required: list[str]) -> dict:
    return {"type": "object", "properties": props, "required": required}


TOOLS = [
    {"name": "watchlist", "risk": "ro", "fn": t_watchlist,
     "desc": "查看当前标的池、每只的别名、基准与当前预测模型。",
     "schema": _schema({}, [])},
    {"name": "config_summary", "risk": "ro", "fn": t_config_summary,
     "desc": "查看软件当前的关键配置：模型、基准、回看天数、成本、因子池开关等。",
     "schema": _schema({}, [])},
    {"name": "list_factors", "risk": "ro", "fn": t_list_factors,
     "desc": "列出因子库中的因子及其评级、IC、t 值、覆盖度。可按风格或等级筛选。",
     "schema": _schema({
         "style": {"type": "string",
                   "description": "风格关键词，取值：趋势、反转、摆动、波动、形态、区间、量价、量能、风险、价格水平；留空为不限"},
         "grade": {"type": "string",
                   "description": "等级，取值：高、中、低；留空为不限"},
         "limit": {"type": "integer", "description": "最多返回多少条，默认 30"},
     }, [])},
    {"name": "factor_detail", "risk": "ro", "fn": t_factor_detail,
     "desc": "查看单个因子的全部统计字段（IC 原值/中性、t 值、分层单调、分段一致、覆盖、冗余等）。",
     "schema": _schema({"factor_id": {"type": "string", "description": "因子 id 或中文名"}},
                       ["factor_id"])},
    {"name": "list_reports", "risk": "ro", "fn": t_list_reports,
     "desc": "列出 reports 目录里的报告文件、大小与生成时间。",
     "schema": _schema({}, [])},
    {"name": "read_report", "risk": "ro", "fn": t_read_report,
     "desc": "读取指定报告的内容（HTML 会自动去标签）。用于分析回测结果与诊断报告。",
     "schema": _schema({
         "name": {"type": "string", "description": "报告文件名，可带子目录"},
         "max_chars": {"type": "integer", "description": "最多读取多少字符，默认 3000"},
     }, ["name"])},
    {"name": "tail_log", "risk": "ro", "fn": t_tail_log,
     "desc": "读取最新日志的末尾若干行，用于排查报错。",
     "schema": _schema({"lines": {"type": "integer", "description": "行数，默认 60"}}, [])},
    {"name": "check_data", "risk": "ro", "fn": t_check_data,
     "desc": "检查 data/store 里每个行情 CSV 的行数、日期范围、必需列是否齐全，指出数据质量问题。",
     "schema": _schema({}, [])},
    {"name": "symbol_stats", "risk": "ro", "fn": t_symbol_stats,
     "desc": "用本地行情算单只标的的区间收益、年化波动、最大回撤与日均量。",
     "schema": _schema({
         "symbol": {"type": "string", "description": "标的代码，如 AAPL"},
         "window": {"type": "integer", "description": "回看交易日数，默认 252"},
     }, ["symbol"])},
    {"name": "portfolio_metrics", "risk": "ro", "fn": t_portfolio_metrics,
     "desc": "从最近生成的报告里提取组合指标（年化、夏普、回撤等），用于评估策略表现。",
     "schema": _schema({}, [])},
    {"name": "set_config", "risk": "rw", "fn": t_set_config,
     "desc": "修改某项配置。仅允许改：lookback_days、risk_free_rate_annual、active_model、"
             "benchmark、trading_days_per_year、report_language。改动会影响后续计算。",
     "schema": _schema({
         "key": {"type": "string", "description": "配置项名"},
         "value": {"type": "string", "description": "新值"},
     }, ["key", "value"])},
    {"name": "pool_add", "risk": "rw", "fn": t_pool_add,
     "desc": "往标的池新增一只标的。",
     "schema": _schema({
         "symbol": {"type": "string"},
         "alias": {"type": "string", "description": "可选的中文别名"},
     }, ["symbol"])},
    {"name": "pool_remove", "risk": "rw", "fn": t_pool_remove,
     "desc": "从标的池移除一只标的。",
     "schema": _schema({"symbol": {"type": "string"}}, ["symbol"])},
]

BY_NAME = {t["name"]: t for t in TOOLS}


def specs(protocol: str = "openai") -> list[dict]:
    """按协议产出工具声明。"""
    if protocol == "anthropic":
        return [{"name": t["name"], "description": t["desc"], "input_schema": t["schema"]}
                for t in TOOLS]
    return [{"type": "function",
             "function": {"name": t["name"], "description": t["desc"], "parameters": t["schema"]}}
            for t in TOOLS]


def is_write(name: str) -> bool:
    t = BY_NAME.get(name)
    return bool(t and t["risk"] == "rw")


def preview(name: str, args: dict) -> str:
    """给用户看的确认文案。"""
    if name == "set_config":
        return f"修改配置 {args.get('key')} → {args.get('value')}"
    if name in ("pool_add", "pool_remove"):
        return f"{'加入' if name == 'pool_add' else '移除'}标的 {args.get('symbol')}"
    return f"执行 {name} {json.dumps(args, ensure_ascii=False)}"


def run(root, name: str, args: dict) -> tuple[bool, str]:
    """执行工具，返回 (是否成功, 文本结果)。"""
    t = BY_NAME.get(name)
    if not t:
        return False, f"没有名为 {name} 的工具。可用：{', '.join(BY_NAME)}"
    try:
        out = t["fn"](root, args or {})
        return True, _clip(out)
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def catalog_text() -> str:
    """给模型看的工具清单说明（无 function calling 的服务可退化为文本描述）。"""
    lines = []
    for t in TOOLS:
        lines.append(f"- {t['name']}（{'写操作' if t['risk']=='rw' else '只读'}）：{t['desc']}")
    return "\n".join(lines)