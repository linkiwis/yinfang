"""本地行情 CSV 导入（软件内置，不依赖外部脚本）。

供三种入口共用：
- 命令行：`main.py import-csv <文件或目录> [--symbol AAPL] [--dry-run]`
- 启动器：「导入行情 CSV」按钮
- 源码用户：`工具/导入行情.py`（转调本模块）
"""
from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

from .config import STORE_DIR

COLS = ["date", "open", "close", "high", "low", "volume",
        "amount", "amplitude", "pct_chg", "change", "turnover"]

ALIASES = {
    "date": ["date", "datetime", "time", "timestamp", "日期", "时间", "交易日期", "trade_date"],
    "open": ["open", "开盘", "开盘价", "open_price"],
    "close": ["close", "收盘", "收盘价", "close_price", "最新价", "adj close", "adj_close",
              "adjusted_close"],
    "high": ["high", "最高", "最高价", "high_price"],
    "low": ["low", "最低", "最低价", "low_price"],
    "volume": ["volume", "vol", "成交量", "volume_shares"],
    "amount": ["amount", "成交额", "turnover_value", "成交金额", "value"],
    "amplitude": ["amplitude", "振幅"],
    "pct_chg": ["pct_chg", "pct_change", "change_pct", "涨跌幅", "pct", "chg_pct"],
    "change": ["change", "涨跌额", "price_change", "chg"],
    "turnover": ["turnover", "turnover_rate", "换手率"],
}
REQUIRED = ("date", "open", "close", "high", "low", "volume")


def _norm(s: str) -> str:
    return str(s or "").strip().lower().replace("_", " ").replace("-", " ")


def _build_map(header: list[str]) -> dict[str, int]:
    idx, normed = {}, [_norm(h) for h in header]
    for std, cands in ALIASES.items():
        for c in cands:
            if _norm(c) in normed:
                idx[std] = normed.index(_norm(c))
                break
    return idx


def _to_f(x):
    try:
        return float(str(x).replace(",", "").strip())
    except Exception:
        return None


def _read_csv(path: Path) -> tuple[list[str], list[list[str]]]:
    raw = path.read_bytes()
    text = None
    for enc in ("utf-8-sig", "utf-8", "gbk", "latin-1"):
        try:
            text = raw.decode(enc)
            break
        except Exception:
            continue
    if text is None:
        raise ValueError(f"无法识别编码：{path.name}")
    rows = [r for r in csv.reader(text.splitlines()) if any(str(c).strip() for c in r)]
    if not rows:
        raise ValueError(f"空文件：{path.name}")
    return rows[0], rows[1:]


def _parse_date(s: str):
    s = str(s or "").strip()
    if not s:
        return None
    s = s.split(" ")[0].split("T")[0]
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%Y%m%d", "%m/%d/%Y", "%d/%m/%Y"):
        try:
            return datetime.strptime(s, fmt).strftime("%Y-%m-%d")
        except Exception:
            continue
    return s if len(s) == 10 else None


def convert(path: Path, symbol: str) -> list[dict]:
    header, rows = _read_csv(path)
    m = _build_map(header)
    missing = [c for c in REQUIRED if c not in m]
    if missing:
        raise ValueError(f"{path.name}: 缺少必要列 {missing}（识别到的表头：{header}）")

    recs = []
    for r in rows:
        if len(r) <= max(m.values()):
            continue
        d = _parse_date(r[m["date"]])
        def _val(key):
            return _to_f(r[m[key]]) if key in m else None

        o, c, h, l, v = (_val("open"), _val("close"), _val("high"),
                         _val("low"), _val("volume"))
        if not d or c is None:
            continue
        recs.append({
            "date": d,
            "open": o if o is not None else c,
            "close": c,
            "high": h if h is not None else max(o or c, c),
            "low": l if l is not None else min(o or c, c),
            "volume": v or 0.0,
            "amount": _to_f(r[m["amount"]]) if "amount" in m else None,
            "amplitude": _to_f(r[m["amplitude"]]) if "amplitude" in m else None,
            "pct_chg": _to_f(r[m["pct_chg"]]) if "pct_chg" in m else None,
            "change": _to_f(r[m["change"]]) if "change" in m else None,
            "turnover": _to_f(r[m["turnover"]]) if "turnover" in m else None,
        })

    recs.sort(key=lambda x: x["date"])
    prev = None
    for rec in recs:
        if rec["change"] is None:
            rec["change"] = (rec["close"] - prev["close"]) if prev else 0.0
        if rec["pct_chg"] is None:
            rec["pct_chg"] = ((rec["close"] - prev["close"]) / prev["close"] * 100
                              if prev and prev["close"] else 0.0)
        if rec["amplitude"] is None:
            rec["amplitude"] = ((rec["high"] - rec["low"]) / prev["close"] * 100
                                if prev and prev["close"] else 0.0)
        if rec["amount"] is None:
            rec["amount"] = rec["close"] * rec["volume"]
        if rec["turnover"] is None:
            rec["turnover"] = 0.0
        prev = rec
    return recs


def _merge(dst: Path, recs: list[dict]) -> tuple[int, int]:
    old = {}
    if dst.exists():
        try:
            with dst.open("r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    if row.get("date"):
                        old[row["date"]] = row
        except Exception:
            old = {}
    added = 0
    for rec in recs:
        if rec["date"] not in old:
            added += 1
        old[rec["date"]] = {k: rec[k] for k in COLS}
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        for d in sorted(old):
            w.writerow(old[d])
    return added, len(old)


def import_paths(sources, symbol: str | None = None,
                 dry_run: bool = False, log=print) -> int:
    """导入一个或多个 CSV/目录，返回成功文件数。"""
    files: list[Path] = []
    for src in sources:
        p = Path(src).expanduser()
        if p.is_dir():
            files.extend(sorted(x for x in p.rglob("*")
                                if x.suffix.lower() in (".csv", ".txt")))
        elif p.is_file():
            files.append(p)
        else:
            log(f"[跳过] 路径不存在：{p}")

    if not files:
        log("没有找到可导入的 CSV 文件。")
        return 0

    ok = 0
    for f in files:
        sym = (symbol or f.stem).upper().strip().replace("_DAILY", "").replace(".US", "")
        try:
            recs = convert(f, sym)
        except Exception as e:
            log(f"[跳过] {e}")
            continue
        if not recs:
            log(f"[跳过] {f.name}: 没有有效数据行")
            continue
        dst = STORE_DIR / f"{sym}_daily.csv"
        span = f"{recs[0]['date']} ~ {recs[-1]['date']}"
        if dry_run:
            log(f"[检查] {sym}: {len(recs)} 行 {span}")
        else:
            added, total = _merge(dst, recs)
            log(f"[写入] {sym}: +{added} 行（共 {total} 行）{span}")
        ok += 1

    log(f"完成：{ok}/{len(files)} 个文件" + ("（试运行，未写入）" if dry_run else ""))
    if ok and not dry_run:
        log(f"数据目录：{STORE_DIR}")
        log("提示：至少 260 个交易日才能跑完整回测，建议导入 3 年以上。")
    return ok


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="import-csv", description="导入本地行情 CSV")
    ap.add_argument("source", nargs="+", help="CSV 文件或目录，可多个")
    ap.add_argument("--symbol", help="指定代码（单文件时用；默认取文件名）")
    ap.add_argument("--dry-run", action="store_true", help="只检查不写入")
    args = ap.parse_args(argv)
    ok = import_paths(args.source, args.symbol, args.dry_run)
    print(f"IMPORT_DONE={ok}")
    return 0 if ok else 1