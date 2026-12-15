"""基金持仓取数与组合拥挤度。

数据口径：
- 基金 = 美国大型 13F-HR 申报机构（基金/资管），不是实时 ETF 持仓；
- 每只基金取 SEC EDGAR 最新一份 13F-HR，按统一后的持仓总市值排序；
- 持仓按发行人名称聚合；13F 的 value 有美元/千美元两种历史口径，用 value/shares 价格中位数识别后统一为美元；
- 只使用公开数据，不登录、不上传任何本地组合或标的。
"""
from __future__ import annotations

from .env import app_root

import json
from functools import lru_cache
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable

# 软件版不联网：已移除 requests 依赖（原为 SEC/OpenFIGI 取数所用）

from . import factor_tags, workbench
from .safeio import atomic_write_text

ROOT = app_root()
CACHE = ROOT / "data" / "fund_holdings"


class OfflineDataError(RuntimeError):
    """软件版未内置取数功能。"""
MANAGER_DIR = CACHE / "managers"
NAME_CACHE = CACHE / "name_cache.json"
# 软件版不联网：SEC 请求头已移除

# 候选机构：只用于“按最新 13F 总市值排序”的候选池，不是官方 AUM 排名。
# 前 10/20 是这些候选机构里的前 10/20；名字、CIK、报告期、总市值均在界面展示。
MANAGERS = [
    {"id": "blackrock", "name": "BlackRock, Inc.", "short": "BlackRock", "cik": "0002012383"},
    {"id": "vanguard", "name": "Vanguard Group", "short": "Vanguard", "cik": "0000102909"},
    {"id": "state_street", "name": "State Street", "short": "State Street", "cik": "0000093751"},
    {"id": "fidelity", "name": "Fidelity / FMR", "short": "Fidelity", "cik": "0000315066"},
    {"id": "capital_world", "name": "Capital World Investors", "short": "Capital World", "cik": "0001422848"},
    {"id": "trow", "name": "T. Rowe Price", "short": "T. Rowe", "cik": "0000080255"},
    {"id": "jpmorgan", "name": "JPMorgan Chase", "short": "JPMorgan", "cik": "0000019617"},
    {"id": "morgan_stanley", "name": "Morgan Stanley", "short": "Morgan Stanley", "cik": "0000895421"},
    {"id": "goldman", "name": "Goldman Sachs", "short": "Goldman", "cik": "0000886982"},
    {"id": "bofa", "name": "Bank of America", "short": "BofA", "cik": "0000070858"},
    {"id": "wellington", "name": "Wellington Management", "short": "Wellington", "cik": "0000902219"},
    {"id": "geode", "name": "Geode Capital", "short": "Geode", "cik": "0001214717"},
    {"id": "northern", "name": "Northern Trust", "short": "Northern Trust", "cik": "0000073124"},
    {"id": "invesco", "name": "Invesco", "short": "Invesco", "cik": "0000914208"},
    {"id": "schwab", "name": "Charles Schwab IM", "short": "Schwab", "cik": "0000884546"},
    {"id": "ameriprise", "name": "Ameriprise", "short": "Ameriprise", "cik": "0000820027"},
    {"id": "bny", "name": "BNY Mellon", "short": "BNY", "cik": "0001390777"},
    {"id": "wells", "name": "Wells Fargo", "short": "Wells Fargo", "cik": "0000072971"},
    {"id": "dimensional", "name": "Dimensional Fund Advisors", "short": "Dimensional", "cik": "0000354204"},
    {"id": "ubs", "name": "UBS Asset Management", "short": "UBS AM", "cik": "0001114446"},
    {"id": "deutsche", "name": "Deutsche Bank", "short": "Deutsche", "cik": "0000948046"},
]

# 常见标的的发行人全名；用于没有 OpenFIGI 或离线时匹配。新增标的会优先走 OpenFIGI。
ALIASES = {
    "AAPL": "APPLE INC", "MSFT": "MICROSOFT CORP", "NVDA": "NVIDIA CORP",
    "AMZN": "AMAZON.COM INC", "GOOGL": "ALPHABET INC", "GOOG": "ALPHABET INC",
    "META": "META PLATFORMS INC", "TSLA": "TESLA INC", "SONY": "SONY GROUP CORP",
    "TSM": "TAIWAN SEMICONDUCTOR MANUFACTURING CO LTD", "BRK.B": "BERKSHIRE HATHAWAY INC",
    "JPM": "JPMORGAN CHASE & CO", "BAC": "BANK OF AMERICA CORP", "WFC": "WELLS FARGO & CO",
    "GS": "GOLDMAN SACHS GROUP INC", "MS": "MORGAN STANLEY", "V": "VISA INC",
    "MA": "MASTERCARD INC", "HD": "HOME DEPOT INC", "COST": "COSTCO WHOLESALE CORP",
    "WMT": "WALMART INC", "PG": "PROCTER & GAMBLE CO", "KO": "COCA COLA CO",
    "PEP": "PEPSICO INC", "JNJ": "JOHNSON & JOHNSON", "LLY": "ELI LILLY & CO",
    "UNH": "UNITEDHEALTH GROUP INC", "ABBV": "ABBVIE INC", "MRK": "MERCK & CO INC",
    "ORCL": "ORACLE CORP", "CRM": "SALESFORCE INC", "ADBE": "ADOBE INC",
    "AVGO": "BROADCOM INC", "AMD": "ADVANCED MICRO DEVICES INC", "INTC": "INTEL CORP",
    "QCOM": "QUALCOMM INC", "TXN": "TEXAS INSTRUMENTS INC", "NFLX": "NETFLIX INC",
    "DIS": "WALT DISNEY CO", "XOM": "EXXON MOBIL CORP", "CVX": "CHEVRON CORP",
    "GOLD": "BARRICK GOLD CORP", "MMM": "3M CO", "CAT": "CATERPILLAR INC",
    "BA": "BOEING CO", "GE": "GENERAL ELECTRIC CO", "IBM": "IBM CORP",
    "SPY": "SPDR S&P 500 ETF TRUST", "QQQ": "INVESCO QQQ TRUST SERIES 1",
    "IWM": "ISHARES RUSSELL 2000 ETF", "VTI": "VANGUARD TOTAL STOCK MARKET ETF",
    "VOO": "VANGUARD S&P 500 ETF", "IVV": "ISHARES CORE S&P 500 ETF",
}

SUFFIXES = {
    "THE", "INC", "INCORPORATED", "CORP", "CORPORATION", "CO", "COMPANY", "LTD", "LIMITED",
    "PLC", "TRUST", "FUND", "ETF", "CLASS", "CL", "CAP", "STK", "STOCK", "COMMON",
    "SHARES", "SHARE", "SH", "NEW", "DEL", "SPONSORED", "ADR", "ADS", "ORD", "SERIES",
    "GROUP", "HOLDINGS", "HOLDING", "INTL", "INTERNATIONAL",
}
GENERIC = {"ETF", "FUND", "TRUST", "INDEX", "SERIES", "ISHARES", "VANGUARD", "SPDR", "INVESCO"}


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _p(msg: str, progress: Callable[[str], None] | None) -> None:
    if progress:
        try:
            progress(msg)
        except Exception:
            pass


def _get(url: str, timeout: int = 20, retries: int = 2):
    """软件版不联网：SEC 取数已移除，仅使用本地缓存（data/fund_holdings）。"""
    raise OfflineDataError(
        f"软件版不包含 13F 在线取数功能。请把已有的基金持仓缓存放到 "
        f"data/fund_holdings/ 后重试。原请求地址：{url}")


def _get_json(url: str) -> dict:
    r = _get(url)
    return r.json()


def _get_xml(url: str) -> ET.Element:
    r = _get(url)
    return ET.fromstring(r.content)


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _text(node: ET.Element, name: str) -> str:
    for child in node:
        if _local(child.tag) == name:
            return (child.text or "").strip()
    return ""


def normalize_name(name: str) -> str:
    s = re.sub(r"[^A-Z0-9& ]", " ", (name or "").upper())
    s = s.replace("&", " AND ")
    tokens = [t for t in s.split() if t and t not in SUFFIXES and len(t) > 1]
    if not tokens:
        tokens = [t for t in s.split() if t]
    return " ".join(tokens)


def _match_key(name: str) -> str:
    return normalize_name(name)


def _latest_filing(cik: str) -> dict:
    raise OfflineDataError(
        "软件版不包含 13F 在线取数功能；请把基金持仓缓存放入 data/fund_holdings/ 后重试。")
    data = {}  # 不可达，保留结构便于阅读
    recent = data["filings"]["recent"]
    rows = [{k: recent[k][i] for k in recent} for i in range(len(recent["form"]))]
    candidates = [r for r in rows if str(r.get("form", "")).startswith("13F-HR")]
    if not candidates:
        raise FileNotFoundError(f"{cik} 没有 13F-HR 申报")
    row = max(candidates, key=lambda r: (r.get("filingDate", ""), r.get("accessionNumber", "")))
    accession = row["accessionNumber"].replace("-", "")
    primary = row.get("primaryDocument") or "primary_doc.xml"
    # SEC 的 primaryDocument 有时是 XSL 展示路径（如 xslForm13F_X02/primary_doc.xml），
    # 原始 XML 实际在归档根目录，直接取文件名。
    if "/" in primary:
        primary = primary.rsplit("/", 1)[-1]
    base = ""  # 软件版不联网：归档地址不再构造
    return {
        "accession": row["accessionNumber"],
        "filing_date": row.get("filingDate", ""),
        "report_date": row.get("reportDate", ""),
        "primary_url": f"{base}/{primary}",
        "index_url": f"{base}/index.json",
        "base_url": base,
    }


def _cover_total(filing: dict) -> int:
    try:
        root = _get_xml(filing["primary_url"])
        for node in root.iter():
            if _local(node.tag) == "tableValueTotal" and (node.text or "").strip():
                return int(float(node.text.strip()))
    except Exception:
        pass
    return 0


def _info_url(filing: dict) -> str:
    index = _get_json(filing["index_url"])
    items = (index.get("directory") or {}).get("item") or []
    xmls = []
    for item in items:
        name = str(item.get("name") or "")
        if not name.lower().endswith(".xml") or "primary_doc" in name.lower():
            continue
        try:
            size = int(item.get("size") or 0)
        except ValueError:
            size = 0
        low = name.lower()
        score = 3 if ("infotable" in low or "13f" in low or "form13f" in low) else 1
        xmls.append((score, size, name))
    if not xmls:
        raise FileNotFoundError(f"13F 目录没有信息表 XML：{filing['index_url']}")
    xmls.sort(reverse=True)
    return f"{filing['base_url']}/{xmls[0][2]}"


def _parse_info(xml: ET.Element) -> tuple[list[dict], int]:
    """把 13F information table 聚合到发行人层级，返回 (positions, total_value)。"""
    rows = []
    for node in xml.iter():
        if _local(node.tag) != "infoTable":
            continue
        name = _text(node, "nameOfIssuer")
        cusip = _text(node, "cusip")
        title = _text(node, "titleOfClass")
        try:
            value = int(float(_text(node, "value") or 0))
        except ValueError:
            value = 0
        shares = 0
        for child in node:
            if _local(child.tag) == "shrsOrPrnAmt":
                try:
                    shares = int(float(_text(child, "sshPrnamt") or 0))
                except ValueError:
                    shares = 0
                break
        if name and value > 0:
            rows.append({"name": name.strip(), "cusip": cusip, "title": title, "value": value,
                         "shares": shares})
    agg: dict[str, dict] = {}
    for r in rows:
        key = _match_key(r["name"]) or r["name"].upper()
        rec = agg.setdefault(key, {"key": key, "name": r["name"], "cusip": r["cusip"],
                                   "title": r["title"], "value": 0, "shares": 0})
        rec["value"] += r["value"]
        rec["shares"] += r["shares"]
        if not rec.get("name") or len(r["name"]) > len(rec["name"]):
            rec["name"] = r["name"]
        if r["cusip"] and not rec.get("cusip"):
            rec["cusip"] = r["cusip"]
    positions = sorted(agg.values(), key=lambda x: -x["value"])
    return positions, sum(x["value"] for x in positions)


def _guess_value_scale(positions: list[dict]) -> int:
    """13F 的 <value> 有美元也有千美元两种历史口径，用价格中位数识别。
    正常股价 5~2000 美元；若 value/shares 中位数 < 2，说明是千美元。"""
    ratios = []
    for p in positions[:60]:
        try:
            v, sh = float(p.get("value") or 0), float(p.get("shares") or 0)
        except (TypeError, ValueError):
            continue
        if v > 0 and sh > 0:
            ratios.append(v / sh)
    if not ratios:
        return 1
    ratios.sort()
    med = ratios[len(ratios) // 2]
    return 1000 if med < 2 else 1


def _apply_scale(doc: dict) -> dict:
    """把缓存里的千美元口径统一乘到美元；幂等，靠 value_scale 标记。"""
    positions = doc.get("positions") or []
    if not positions:
        return doc
    if doc.get("value_scale"):
        return doc
    scale = _guess_value_scale(positions)
    if scale != 1:
        for p in positions:
            p["value"] = int(float(p.get("value") or 0) * scale)
        doc["total_value"] = int(sum(float(p.get("value") or 0) for p in positions))
    doc["value_scale"] = scale
    return doc


def _manager_path(mid: str) -> Path:
    return MANAGER_DIR / f"{mid}.json"


def load_manager(mid: str) -> dict | None:
    path = _manager_path(mid)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def save_manager(mid: str, doc: dict) -> None:
    atomic_write_text(_manager_path(mid), json.dumps(doc, ensure_ascii=False, indent=1))


def _ensure_manager(mgr: dict, refresh: bool, progress=None, need_positions: bool = False) -> dict:
    """返回一只基金的缓存；need_positions=False 时只查 cover page，用于排名。"""
    mid = mgr["id"]
    old = load_manager(mid)
    if old and not refresh and old.get("checked_at"):
        try:
            age = time.time() - datetime.strptime(old["checked_at"], "%Y-%m-%d %H:%M:%S").timestamp()
        except Exception:
            age = 999999
        if age < 24 * 3600 and old.get("filing") and old.get("total_value"):
            if not need_positions or old.get("positions"):
                if old.get("positions") and not old.get("value_scale"):
                    old = _apply_scale(old)
                    save_manager(mid, old)
                return old
    filing = _latest_filing(mgr["cik"])
    total = _cover_total(filing)
    same = old and old.get("filing", {}).get("accession") == filing["accession"]
    if same and old.get("positions") and not refresh:
        old["checked_at"] = _now()
        old = _apply_scale(old)
        save_manager(mid, old)
        return old
    if not need_positions:
        doc = {
            "id": mid, "name": mgr["name"], "short": mgr["short"], "cik": mgr["cik"],
            "filing": filing, "total_value": total, "positions": [],
            "checked_at": _now(), "source": "SEC EDGAR 13F-HR",
        }
        save_manager(mid, doc)
        return doc
    _p(f"{mgr['short']}：下载 13F 信息表…", progress)
    info_url = _info_url(filing)
    positions, sum_value = _parse_info(_get_xml(info_url))
    scale = _guess_value_scale(positions)
    if scale != 1:
        for p in positions:
            p["value"] = int(float(p.get("value") or 0) * scale)
        sum_value *= scale
    doc = {
        "id": mid, "name": mgr["name"], "short": mgr["short"], "cik": mgr["cik"],
        "filing": filing, "info_url": info_url,
        "total_value": sum_value,
        "positions": positions, "value_scale": scale,
        "checked_at": _now(),
        "source": "SEC EDGAR 13F-HR",
    }
    save_manager(mid, doc)
    return doc


def _ranked(refresh=False, progress=None) -> list[dict]:
    docs = []
    for i, mgr in enumerate(MANAGERS, 1):
        _p(f"检查基金 {i}/{len(MANAGERS)}：{mgr['short']}", progress)
        try:
            doc = _ensure_manager(mgr, refresh, progress, need_positions=True)
            if doc and doc.get("total_value"):
                docs.append(doc)
        except Exception as exc:
            _p(f"{mgr['short']} 跳过：{exc}", progress)
    docs.sort(key=lambda d: -int(d.get("total_value") or 0))
    return docs


def _build_snapshot(ranked: list[dict], top_n: int) -> dict:
    selected = ranked[:top_n]
    if not selected:
        raise RuntimeError("没有取到任何可用 13F 持仓；检查网络或 SEC 访问")
    agg: dict[str, dict] = {}
    fund_maps: dict[str, dict[str, float]] = {}
    for fund in selected:
        total = float(fund.get("total_value") or 0) or 1.0
        fmap = {}
        for p in fund.get("positions") or []:
            key = p.get("key") or _match_key(p.get("name", ""))
            fmap[key] = fmap.get(key, 0.0) + float(p.get("value") or 0) / total
            rec = agg.setdefault(key, {"key": key, "name": p.get("name", ""),
                                       "value": 0.0, "holders": []})
            rec["value"] += float(p.get("value") or 0)
            if fund["id"] not in rec["holders"]:
                rec["holders"].append(fund["id"])
        fund_maps[fund["id"]] = fmap
    total_all = sum(float(x["value"]) for x in agg.values()) or 1.0
    aggregate = []
    for rec in agg.values():
        avg = sum(fund_maps.get(f["id"], {}).get(rec["key"], 0.0) for f in selected)
        avg /= max(1, len(selected))
        aggregate.append({
            "key": rec["key"], "name": rec["name"], "value": rec["value"],
            "weight_pct": rec["value"] / total_all * 100,
            "holders": list(rec["holders"]), "holder_count": len(rec["holders"]),
            "avg_fund_weight": avg * 100,
        })
    aggregate.sort(key=lambda x: -x["value"])
    funds = []
    for fund in selected:
        positions = sorted(fund.get("positions") or [], key=lambda x: -float(x.get("value") or 0))
        top = []
        for p in positions[:10]:
            top.append({"name": p.get("name", ""), "value": float(p.get("value") or 0),
                        "weight_pct": float(p.get("value") or 0) / (float(fund.get("total_value") or 0) or 1) * 100})
        funds.append({k: fund.get(k) for k in ("id", "name", "short", "cik", "filing",
                                               "total_value", "info_url", "checked_at")} | {"top": top})
    dates = sorted({f.get("filing", {}).get("report_date", "") for f in selected if f.get("filing")})
    warnings = []
    if len(dates) > 1:
        warnings.append("跨报告期：" + "、".join(dates) + "；不同季度持仓直接相加，覆盖率和合计仅供参考。")
    return {
        "generated_at": _now(), "top_n": top_n, "requested_top": top_n,
        "source": "SEC EDGAR 13F-HR（季度申报，约滞后 45 天）",
        "as_of": dates[-1] if dates else "",
        "report_dates": dates,
        "funds": funds, "aggregate": aggregate,
        "fund_count": len(selected), "warnings": warnings,
    }


def load_snapshot(top_n: int = 10) -> dict | None:
    """只读本地缓存拼快照；没有足够缓存返回 None。"""
    docs = []
    for mgr in MANAGERS:
        doc = load_manager(mgr["id"])
        if doc and doc.get("total_value") and doc.get("positions"):
            docs.append(doc)
    if not docs:
        return None
    docs.sort(key=lambda d: -int(d.get("total_value") or 0))
    try:
        snap = _build_snapshot(docs, top_n)
        if len(snap["funds"]) < top_n:
            snap["warnings"].append(f"只取到 {len(snap['funds'])} 只基金（请求 {top_n} 只）")
        return snap
    except Exception:
        return None


def fetch_snapshot(top_n: int = 10, refresh: bool = False, progress=None,
                   symbols: Iterable[str] = ()) -> dict:
    """更新/取前 top_n 基金持仓；缓存命中时不重复下载。"""
    _p("检查候选基金的最新 13F…", progress)
    ranked = _ranked(refresh=refresh, progress=progress)
    if not ranked:
        raise RuntimeError("没有取到任何可用 13F；请检查网络后重试")
    # 先按 cover page 市值排名，只给入选的前 N 只下载完整 information table。
    selected = ranked[:top_n]
    by_id = {m["id"]: m for m in MANAGERS}
    for doc in selected:
        mgr = by_id.get(doc["id"])
        if not mgr:
            continue
        full = _ensure_manager(mgr, refresh, progress, need_positions=True)
        for k in ("positions", "info_url", "total_value", "filing"):
            doc[k] = full.get(k)
    snap = _build_snapshot(selected, top_n)
    if len(snap["funds"]) < top_n:
        snap["warnings"].append(f"只取到 {len(snap['funds'])} 只基金（请求 {top_n} 只）")
    # 名称映射只影响后续组合匹配，不阻断持仓取数
    try:
        ensure_names(list(symbols), progress=progress)
    except Exception:
        pass
    return snap


# ---------------------------------------------------------------- name mapping

def _load_name_cache() -> dict:
    try:
        return json.loads(NAME_CACHE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _save_name_cache(cache: dict) -> None:
    atomic_write_text(NAME_CACHE, json.dumps(cache, ensure_ascii=False, indent=1))
    canonical_name.cache_clear()


@lru_cache(maxsize=8192)
def canonical_name(symbol: str) -> str:
    sym = (symbol or "").upper()
    cache = _load_name_cache()
    if cache.get(sym):
        return cache[sym]
    return ALIASES.get(sym, sym)


def ensure_names(symbols: Iterable[str], progress=None) -> dict:
    """补齐标的发行人名称；优先本地别名，其次 OpenFIGI，失败保留代码。"""
    cache = _load_name_cache()
    out = {}
    todo = []
    for sym in symbols:
        s = str(sym or "").upper()
        if not s:
            continue
        if cache.get(s) or s in ALIASES:
            out[s] = cache.get(s) or ALIASES[s]
        else:
            todo.append(s)
    if todo:
        for i, sym in enumerate(todo, 1):
            _p(f"映射发行人名称 {i}/{len(todo)}：{sym}", progress)
            # 软件版不联网：跳过 OpenFIGI 名称映射，直接使用本地别名表
            out[sym] = cache.get(sym) or ALIASES.get(sym, sym)
        _save_name_cache(cache)
    return out


# ---------------------------------------------------------------- compare

_NAME_STOP = {"CO", "LTD", "INC", "CORP", "CORPORATION", "COMPANY", "HOLDINGS", "HLDGS",
              "GROUP", "PLC", "SA", "NV", "AG", "ADR", "SPONSORED", "CLASS", "COM", "THE", "NEW"}


def _name_tokens(name: str) -> list[str]:
    raw = re.findall(r"[A-Z0-9]+", str(name or "").upper())
    return [t for t in raw if t not in _NAME_STOP and len(t) >= 2]


def _token_match(a: str, b: str) -> bool:
    if a == b:
        return True
    # 13F 发行人名常被截断（如 MANUFACTURING -> MANUFAC），允许 >=4 字符的前缀互配。
    return min(len(a), len(b)) >= 4 and (a.startswith(b) or b.startswith(a))


def _find_aggregate(key: str, aggregate: list[dict]) -> dict | None:
    idx = {a["key"]: a for a in aggregate}
    if key in idx:
        return idx[key]
    kt = _name_tokens(key)
    if not kt:
        return None
    best = None
    for a in aggregate:
        at = _name_tokens(a["key"])
        if not at:
            continue
        if kt == at:
            return a
        if len(kt) < 2 or len(at) < 2:
            continue
        # 双向 token 覆盖（含截断前缀），避免短名（如 ETF 名）挂到更长发行人。
        if (all(any(_token_match(t, x) for x in at) for t in kt)
                and all(any(_token_match(x, t) for t in kt) for x in at)):
            score = sum(1 for t in kt if any(_token_match(t, x) for x in at))
            if best is None or score > best[0]:
                best = (score, a)
    return best[1] if best else None


def factor_style_mix(spec: dict | None) -> dict:
    spec = spec or {}
    factors = list(spec.get("factors") or [])
    weights = spec.get("weights") or {}
    styles: dict[str, float] = {}
    for fid in factors:
        try:
            info = factor_tags.info(fid) or {}
        except Exception:
            info = {}
        style = str(info.get("风格") or "其他")
        w = abs(float(weights.get(fid, 1.0))) if weights else 1.0
        styles[style] = styles.get(style, 0.0) + (w or 1.0)
    total = sum(styles.values()) or 1.0
    out = [{"style": k, "weight": v, "share_pct": v / total * 100}
           for k, v in sorted(styles.items(), key=lambda kv: -kv[1])]
    hhi = sum((x["share_pct"] / 100.0) ** 2 for x in out)
    return {"mix": out, "hhi": hhi, "top_style": out[0]["style"] if out else "—",
            "top_share_pct": out[0]["share_pct"] if out else 0.0}


def _peer_overlap(spec_id: str, spec: dict, all_specs: dict[str, dict] | None) -> list[dict]:
    base = set(spec.get("factors") or [])
    peers = []
    for pid, other in (all_specs or {}).items():
        if pid == spec_id:
            continue
        of = set(other.get("factors") or [])
        if not base or not of:
            continue
        common = base & of
        union = base | of
        jac = len(common) / len(union) if union else 0.0
        peers.append({"id": pid, "name": other.get("name") or pid,
                      "overlap_pct": jac * 100, "common": sorted(common),
                      "common_count": len(common), "union_count": len(union)})
    peers.sort(key=lambda x: (-x["overlap_pct"], x["name"]))
    return peers


def compare(snapshot: dict, symbols: Iterable[str], spec: dict | None = None,
            all_specs: dict[str, dict] | None = None, pack_id: str = "") -> dict:
    """把当前组合持仓和前 N 基金聚合持仓对比，返回可直接给 UI/报告的结果。"""
    symbols = [str(s).upper() for s in symbols if str(s).strip()]
    weights = {s: 1.0 / len(symbols) for s in symbols} if symbols else {}
    aggregate = snapshot.get("aggregate") or []
    funds = snapshot.get("funds") or []
    rows = []
    crowd_pcts = []
    # 全部基金持仓的相对拥挤分位：组合股票按“前N基金平均权重”排序。
    all_avg = sorted(float(a.get("avg_fund_weight") or 0) for a in aggregate)
    def pct_of(v: float) -> float:
        if not all_avg:
            return 0.0
        import bisect
        return bisect.bisect_right(all_avg, v) / len(all_avg) * 100
    for sym in symbols:
        name = canonical_name(sym)
        key = _match_key(name)
        rec = _find_aggregate(key, aggregate)
        if rec:
            holders = list(rec.get("holders") or [])
            avg_w = float(rec.get("avg_fund_weight") or 0)
            agg_w = float(rec.get("weight_pct") or 0)
            rank_pct = pct_of(avg_w)
            matched_name = rec.get("name") or name
        else:
            holders, avg_w, agg_w, rank_pct, matched_name = [], 0.0, 0.0, 0.0, name
        holder_ratio = len(holders) / max(1, len(funds)) if funds else 0.0
        if holder_ratio >= 0.75 and rank_pct >= 75:
            light = "高"
        elif holder_ratio >= 0.4 or rank_pct >= 60:
            light = "中"
        else:
            light = "低"
        fund_names = [f.get("short") or f.get("name") for f in funds if f.get("id") in holders]
        rows.append({
            "symbol": sym, "name": matched_name, "weight_pct": weights.get(sym, 0) * 100,
            "holders": fund_names, "holder_count": len(holders), "fund_count": len(funds),
            "holder_ratio_pct": holder_ratio * 100, "avg_fund_weight_pct": avg_w,
            "aggregate_weight_pct": agg_w, "crowd_percentile": rank_pct, "light": light,
            "matched": bool(rec),
        })
    total_w = sum(weights.values()) or 1.0
    weighted_coverage = sum(weights[r["symbol"]] * r["holder_ratio_pct"] / 100 for r in rows) / total_w * 100
    weighted_avg = sum(weights[r["symbol"]] * r["avg_fund_weight_pct"] for r in rows) / total_w
    weighted_crowd = sum(weights[r["symbol"]] * r["crowd_percentile"] for r in rows) / total_w
    zero_w = sum(weights[r["symbol"]] for r in rows if not r["matched"]) / total_w * 100
    style = factor_style_mix(spec)
    peers = _peer_overlap(pack_id, spec or {}, all_specs)
    max_peer = peers[0]["overlap_pct"] if peers else 0.0
    factor_pop = []
    base_factors = list((spec or {}).get("factors") or [])
    others = {pid: other for pid, other in (all_specs or {}).items() if pid != pack_id}
    all_count = len(others)
    for fid in base_factors:
        used = sum(1 for other in others.values() if fid in (other.get("factors") or []))
        factor_pop.append({"id": fid, "used": used, "total": all_count,
                           "share_pct": (used / all_count * 100 if all_count else 0.0)})
    factor_pop.sort(key=lambda x: (-x["used"], x["id"]))
    return {
        "pack_id": pack_id, "name": (spec or {}).get("name") or pack_id,
        "symbols": symbols, "rows": rows,
        "fund_count": len(funds),
        "weighted_coverage_pct": weighted_coverage,
        "weighted_avg_fund_weight_pct": weighted_avg,
        "weighted_crowd_percentile": weighted_crowd,
        "zero_coverage_weight_pct": zero_w,
        "style": style,
        "peers": peers,
        "peer_max_overlap_pct": max_peer,
        "factor_popularity": factor_pop,
        "alerts": [],
    }


def render_html(snapshot: dict, comp: dict, path: Path, workbench_name: str = "") -> Path:
    import html as H
    path.parent.mkdir(parents=True, exist_ok=True)
    def esc(v):
        return H.escape(str(v))
    def money(v):
        v = float(v or 0)
        return f"${v/1e9:.2f}B" if v >= 1e9 else f"${v/1e6:.1f}M"
    rows = comp.get("rows") or []
    funds = snapshot.get("funds") or []
    styles = comp.get("style", {}).get("mix") or []
    peers = comp.get("peers") or []
    alerts = []
    if comp.get("peer_max_overlap_pct", 0) >= 80:
        alerts.append("因子组合与已有组合高度重合，先检查是否只是重复保存。")
    if comp.get("weighted_coverage_pct", 0) >= 75:
        alerts.append("当前持仓被前N基金广泛持有，筹码重叠偏高。")
    if comp.get("zero_coverage_weight_pct", 0) >= 40:
        alerts.append("较多持仓不在前N基金重仓表，可能是冷门/小盘暴露。")
    if snapshot.get("warnings"):
        alerts.extend(snapshot["warnings"])
    rows_html = "".join(
        f"<tr><td>{esc(r['symbol'])}</td><td>{esc(r['name'])}</td><td class='r'>{r['weight_pct']:.1f}%</td>"
        f"<td class='r'>{r['holder_count']}/{r['fund_count']}</td><td class='r'>{r['holder_ratio_pct']:.0f}%</td>"
        f"<td class='r'>{r['avg_fund_weight_pct']:.2f}%</td><td class='r'>{r['crowd_percentile']:.0f}</td>"
        f"<td class='{ 'hi' if r['light']=='高' else 'mid' if r['light']=='中' else '' }'>{r['light']}</td></tr>"
        for r in sorted(rows, key=lambda x: (-x['holder_ratio_pct'], -x['avg_fund_weight_pct']))
    )
    agg_rows = "".join(
        f"<tr><td>{i+1}</td><td>{esc(a['name'])}</td><td class='r'>{money(a['value'])}</td>"
        f"<td class='r'>{a['weight_pct']:.2f}%</td><td class='r'>{a['avg_fund_weight']:.2f}%</td>"
        f"<td class='r'>{a['holder_count']}/{len(funds)}</td></tr>"
        for i, a in enumerate((snapshot.get('aggregate') or [])[:20])
    )
    fund_html = ""
    for f in funds:
        top = " · ".join(f"{esc(x['name'])} {x['weight_pct']:.1f}%" for x in (f.get("top") or [])[:5])
        fund_html += (f"<tr><td>{esc(f.get('short') or f.get('name'))}</td>"
                      f"<td>{esc((f.get('filing') or {}).get('report_date',''))}</td>"
                      f"<td class='r'>{money(f.get('total_value'))}</td><td>{top}</td></tr>")
    style_html = "".join(f"<tr><td>{esc(x['style'])}</td><td class='r'>{x['share_pct']:.1f}%</td></tr>" for x in styles)
    peer_html = "".join(f"<tr><td>{esc(x['name'])}</td><td class='r'>{x['overlap_pct']:.1f}%</td><td>{esc('、'.join(x['common'][:8]))}</td></tr>" for x in peers[:8])
    pop_html = "".join(f"<tr><td>{esc(x['id'])}</td><td class='r'>{x['used']}/{x['total']}</td><td class='r'>{x['share_pct']:.0f}%</td></tr>" for x in (comp.get('factor_popularity') or []))
    warn = "".join(f"<li>{esc(a)}</li>" for a in alerts) or "<li>未触发明显拥挤预警</li>"
    html_text = f"""<!doctype html><html lang="zh"><head><meta charset="utf-8"><title>基金筹码拥挤度</title>
<style>
body{{margin:0;background:#f6f5f1;color:#1d2126;font-family:"Microsoft YaHei",system-ui;line-height:1.55}}
.wrap{{max-width:1180px;margin:0 auto;padding:24px}}
h1{{font-size:24px;margin:0 0 4px}} .muted{{color:#7a7f86;font-size:12.5px}}
.cards{{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin:16px 0}}
.card{{background:#fff;border:1px solid #e4e1d9;border-radius:8px;padding:12px}}
.k{{font-size:12px;color:#7a7f86}} .v{{font-size:22px;font-weight:700;margin-top:2px}}
table{{width:100%;border-collapse:collapse;background:#fff;margin:8px 0 18px}}
th,td{{border-bottom:1px solid #ece9e2;padding:7px 8px;font-size:12.5px;text-align:left}}
th{{background:#f3f1ec;color:#555}} .r{{text-align:right;font-variant-numeric:tabular-nums}}
.hi{{background:#f8e4e2;color:#9c3a3a;font-weight:700}} .mid{{background:#faf2e0;color:#b98b2e}}
ul{{background:#fff;border:1px solid #e4e1d9;border-radius:8px;padding:10px 16px;margin:8px 0}}
.note{{color:#7a7f86;font-size:12px;margin-top:8px}}
</style></head><body><div class="wrap">
<h1>基金筹码拥挤度 · {esc(comp.get('name') or '')}</h1>
<div class="muted">工作台 {esc(workbench_name)} · 基金口径：{esc(snapshot.get('source',''))} · 报告期 {esc(snapshot.get('as_of',''))} · 生成 {esc(snapshot.get('generated_at',''))}</div>
<div class="cards">
<div class="card"><div class="k">组合加权覆盖率</div><div class="v">{comp.get('weighted_coverage_pct',0):.0f}%</div></div>
<div class="card"><div class="k">基金平均权重</div><div class="v">{comp.get('weighted_avg_fund_weight_pct',0):.2f}%</div></div>
<div class="card"><div class="k">相对拥挤分位</div><div class="v">{comp.get('weighted_crowd_percentile',0):.0f}</div></div>
<div class="card"><div class="k">零覆盖权重</div><div class="v">{comp.get('zero_coverage_weight_pct',0):.0f}%</div></div>
</div>
<h2>组合持仓 vs 前 {snapshot.get('fund_count',0)} 基金</h2>
<table><thead><tr><th>代码</th><th>发行人</th><th>组合权重</th><th>持有基金</th><th>覆盖</th><th>基金均权</th><th>拥挤分位</th><th>灯</th></tr></thead><tbody>{rows_html}</tbody></table>
<h2>前 {snapshot.get('fund_count',0)} 基金重仓股 Top 20</h2>
<table><thead><tr><th>#</th><th>发行人</th><th>合计市值</th><th>占前N合计</th><th>基金平均权重</th><th>持有人数</th></tr></thead><tbody>{agg_rows}</tbody></table>
<h2>基金清单</h2>
<table><thead><tr><th>基金</th><th>报告期</th><th>13F市值</th><th>前5大持仓</th></tr></thead><tbody>{fund_html}</tbody></table>
<h2>风格构成</h2>
<table><thead><tr><th>风格</th><th>因子权重占比</th></tr></thead><tbody>{style_html}</tbody></table>
<div class="note">风格集中度 HHI {comp.get('style',{}).get('hhi',0):.3f}；这是组合自身因子风格集中，不是市场风格拥挤度的直接测量。</div>
<h2>因子被已有组合使用频率</h2>
<table><thead><tr><th>因子</th><th>出现组合数</th><th>占比</th></tr></thead><tbody>{pop_html or '<tr><td colspan=3>无因子</td></tr>'}</tbody></table>
<h2>因子组合撞车</h2>
<table><thead><tr><th>已有组合</th><th>因子Jaccard重合</th><th>共同因子</th></tr></thead><tbody>{peer_html or '<tr><td colspan=3>没有其他可比较组合</td></tr>'}</tbody></table>
<h2>提示</h2><ul>{warn}</ul>
<div class="note">数据来源：SEC EDGAR 13F-HR（公开季报）。13F 只含申报机构的多头持仓，通常滞后约 45 天；不是实时 ETF 持仓，也不含空头/衍生品。前N是按候选机构最新申报总市值排序，不是官方基金AUM排名。</div>
</div></body></html>"""
    path.write_text(html_text, encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    import argparse
    from . import combo_holdings
    ap = argparse.ArgumentParser(description="取美国前10/20基金 13F 持仓并对比组合")
    ap.add_argument("--top", type=int, choices=(10, 20), default=10)
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--pack", default=None)
    ap.add_argument("--workbench", default=workbench.DEFAULT_ID)
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args(argv)
    snap = fetch_snapshot(args.top, refresh=args.refresh)
    print(f"基金 {snap['fund_count']} 只 · 报告期 {snap['as_of']} · 来源 {snap['source']}")
    for f in snap["funds"]:
        print(f"- {f['short']}: {(f.get('filing') or {}).get('report_date','')} "
              f"${float(f.get('total_value') or 0)/1e9:.2f}B")
    if args.pack:
        try:
            hold = combo_holdings.load(args.pack, wid=args.workbench)
        except Exception as exc:
            print(f"组合持仓读取失败：{exc}")
            return 2
        try:
            from . import combo_specs
            specs = combo_specs.load_specs()
            spec = specs.get(args.pack)
        except Exception:
            specs, spec = {}, None
        comp = compare(snap, hold["current"]["holdings"], spec=spec,
                       all_specs=specs, pack_id=args.pack)
        print(f"组合 {args.pack}：覆盖率 {comp['weighted_coverage_pct']:.1f}% "
              f"均权 {comp['weighted_avg_fund_weight_pct']:.2f}% "
              f"相对分位 {comp['weighted_crowd_percentile']:.0f}")
        if args.report:
            out = workbench.reports_root(args.workbench) / f"fund_crowding_{datetime.now():%Y%m%d_%H%M%S}" / "fund_crowding.html"
            render_html(snap, comp, out, workbench.label({"id": args.workbench}))
            print(f"REPORT={out}")
    return 0
