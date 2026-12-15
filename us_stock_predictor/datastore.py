"""本地数据仓（data/store）：累积未复权日 K 与新闻，支持增量更新与离线兜底。

设计要点
- 日 K 统一存**未复权** OHLCV（真实历史价，不随除权事件变动），因此可安全地按日期增量拼接；
  前复权价会在每次除权后整体改写历史，不适合本地累积。拆股日在未复权序列上表现为价格跳空。
- 首次运行全量拉取并落库；之后运行若本地已覆盖最近收盘的美股交易日则直接读库、不再请求网络；
  仅当存在缺口时才发起短窗口增量请求并合并去重；网络全部失败且本地有数据时用本地库兜底。
- 新闻按 url 去重累积（保留约 60 天），网络失败时按时间窗口/关键词从本地库回退。
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, date
from zoneinfo import ZoneInfo

import pandas as pd

from .config import STORE_DIR

log = logging.getLogger("datastore")

KLINE_COLS = ["date", "open", "close", "high", "low", "volume", "amount",
              "amplitude", "pct_chg", "change", "turnover"]
_NEWS_KEEP_DAYS = 60
_META_PATH = STORE_DIR / "_refresh_meta.json"
_NY = ZoneInfo("America/New_York")

# NYSE 全休市日（静态表，覆盖 2023-2027；到期需顺延补充）。仅用于推断“最近已收盘交易日”，
# 历史日K本身来自行情源（源里天然不含休市日），故此处只需近期节假日。
_NYSE_HOLIDAYS = {
  # 2023
  "2023-01-02","2023-01-16","2023-02-20","2023-04-07","2023-05-29","2023-06-19",
  "2023-07-04","2023-09-04","2023-11-23","2023-12-25",
  # 2024
  "2024-01-01","2024-01-15","2024-02-19","2024-03-29","2024-05-27","2024-06-19",
  "2024-07-04","2024-09-02","2024-11-28","2024-12-25",
  # 2025
  "2025-01-01","2025-01-20","2025-02-17","2025-04-18","2025-05-26","2025-06-19",
  "2025-07-04","2025-09-01","2025-11-27","2025-12-25","2025-01-09",  # 卡特全国哀悼日临时休市（周四，拜登行政令14133，NYSE/Nasdaq全休）
  # 2026
  "2026-01-01","2026-01-19","2026-02-16","2026-04-03","2026-05-25","2026-06-19",
  "2026-07-03","2026-09-07","2026-11-26","2026-12-25",
  # 2027（best-effort）
  "2027-01-01","2027-01-18","2027-02-15","2027-03-26","2027-05-31","2027-06-18",
  "2027-07-05","2027-09-06","2027-11-25","2027-12-24",
}

# 美股提前收盘（13:00 ET）日：独立日前后、感恩节后周五、圣诞前夜（落工作日）。按年顺延。
_EARLY_CLOSE = {
  "2023-07-03","2023-11-24",
  "2024-07-03","2024-11-29","2024-12-24",
  "2025-07-03","2025-11-28","2025-12-24",
  "2026-11-27","2026-12-24",
  "2027-07-02","2027-11-26",
}


# ---------------- 日 K ----------------

def kline_path(symbol: str):
    return STORE_DIR / f"{symbol.upper()}_daily.csv"


def load_kline(symbol: str) -> pd.DataFrame | None:
    p = kline_path(symbol)
    if not p.exists():
        return None
    try:
        df = pd.read_csv(p, parse_dates=["date"])
        if df.empty:
            return None
        df = df.sort_values("date").reset_index(drop=True)
        return df
    except Exception as e:
        log.warning("本地K线读取失败 %s: %r，尝试 .bak 恢复", symbol, e)
        from .safeio import quarantine, bak_path
        quarantine(p)
        b = bak_path(p)
        if b.exists():
            try:
                df = pd.read_csv(b, parse_dates=["date"])
                if not df.empty:
                    import shutil
                    shutil.copy2(b, p)
                    return df.sort_values("date").reset_index(drop=True)
            except Exception:
                pass
        return None


def upsert_kline(symbol: str, df_new: pd.DataFrame) -> pd.DataFrame:
    """合并新拉取的日 K 与本地库，按日期去重（同日以新数据覆盖）后落盘，返回全量。"""
    old = load_kline(symbol)
    cols = [c for c in KLINE_COLS if c in df_new.columns]
    dfn = df_new[cols].copy()
    if old is not None:
        dfn = pd.concat([old.reindex(columns=cols), dfn], ignore_index=True)
    dfn["date"] = pd.to_datetime(dfn["date"])
    dfn = (dfn.drop_duplicates(subset="date", keep="last")
              .sort_values("date").reset_index(drop=True))
    # 安全护栏：只保留“已收盘交易日”的日K，剔除行情源在盘中提前返回的当日未收盘浮动线
    #（不同源更新时点不同，如腾讯在美东盘中即给出当日线；未收盘线的close仍在跳动，纳入会污染指标/评级/回测）。
    try:
        _cutoff = pd.Timestamp(latest_closed_trading_day())
        _ndrop = int((dfn["date"] > _cutoff).sum())
        if _ndrop:
            log.info("%s 剔除 %d 根晚于最新收盘日 %s 的盘中/未收盘日K", symbol, _ndrop, _cutoff.date())
        dfn = dfn[dfn["date"] <= _cutoff].reset_index(drop=True)
    except Exception:
        log.exception("盘中K线截断异常，保留合并结果")
    from .safeio import atomic_write_csv
    atomic_write_csv(kline_path(symbol), dfn)  # 写前备份 .bak + 原子替换
    return dfn


def kline_last_date(symbol: str):
    df = load_kline(symbol)
    if df is None or df.empty:
        return None
    return df["date"].max().date()


def data_as_of():
    """扫描本地日K仓，返回所有股票中最新的交易日（行情数据截止日，YYYY-MM-DD），无则 None。

    纯标准库只读每个文件尾部最后一行，不加载 pandas，供报告顶部“数据截止”标记快速取用。
    """
    mx = None
    try:
        for f in STORE_DIR.glob("*_daily.csv"):
            try:
                with open(f, "rb") as fh:
                    fh.seek(0, 2); size = fh.tell()
                    fh.seek(max(0, size - 256))
                    tail = fh.read().decode("utf-8", "ignore")
                ls = [ln for ln in tail.strip().splitlines() if ln.strip()]
                if not ls:
                    continue
                d = ls[-1].split(",", 1)[0].strip()
                if len(d) == 10 and d > (mx or ""):
                    mx = d
            except Exception:
                continue
    except Exception:
        return None
    return mx


def latest_closed_trading_day(now: datetime | None = None) -> date:
    """按美东时间返回最近一个应已收盘(16:00 ET)的美股交易日（排除周末与 NYSE 休市日）。"""
    ny = (now or datetime.now(_NY)).astimezone(_NY)
    d = ny.date()
    _close_hm = (13, 0) if d.isoformat() in _EARLY_CLOSE else (16, 0)
    if (ny.hour, ny.minute) < _close_hm:
        d = d - timedelta(days=1)
    while d.weekday() >= 5 or d.isoformat() in _NYSE_HOLIDAYS:  # 周末/NYSE休市日
        d = d - timedelta(days=1)
    return d


def trading_sessions(start: date, end: date) -> set[date]:
    """现有美股收盘日历在闭区间内的会话。"""
    return {day.date() for day in pd.bdate_range(start, end)
            if day.strftime("%Y-%m-%d") not in _NYSE_HOLIDAYS}


# ---------------- 刷新节流元数据 ----------------

def _load_meta() -> dict:
    try:
        return json.loads(_META_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_meta(meta: dict) -> None:
    tmp = _META_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(_META_PATH)


def checked_today(symbol: str) -> bool:
    """该股票今天是否已成功刷新到最新（成功才全天跳过；失败仅短时冷却）。"""
    rec = _load_meta().get(symbol.upper())
    return bool(rec and rec.get("checked_on") == datetime.now(_NY).date().isoformat()
                and rec.get("was_fresh"))


def last_check(symbol: str) -> dict | None:
    return _load_meta().get(symbol.upper())


def mark_checked(symbol: str, last_date, was_fresh: bool = False, *, expected_date=None,
                 full_lookback: int = 0) -> None:
    meta = _load_meta()
    meta[symbol.upper()] = {
        **(meta.get(symbol.upper()) or {}),
        "checked_on": datetime.now(_NY).date().isoformat(),
        "checked_at": datetime.now().isoformat(timespec="seconds"),
        "last_date": str(last_date) if last_date is not None else "",
        "was_fresh": bool(was_fresh),
        "expected_date": str(expected_date) if expected_date is not None else "",
        "full_lookback": full_lookback,
    }
    _save_meta(meta)


def history_complete(symbol: str) -> bool:
    """该标的“有效历史已达源上限”标记（配合 data_quality.min_valid_date，R23/R24）。"""
    return bool((_load_meta().get(symbol.upper()) or {}).get("history_complete"))


def set_history_complete(symbol: str, complete: bool) -> None:
    meta = _load_meta()
    rec = meta.get(symbol.upper()) or {}
    rec["history_complete"] = bool(complete)
    meta[symbol.upper()] = rec
    _save_meta(meta)


# ---------------- 新闻 ----------------

def news_path(scope: str):
    safe = "".join(ch for ch in str(scope) if ch.isalnum() or ch in ("_", "-")) or "market"
    return STORE_DIR / f"news_{safe}.jsonl"


# 英文媒体（lang=en），与 news_feed.MEDIA_TIER / 各 RSS 源一致；不在此集合的中文快讯按 zh 处理。
_EN_MEDIA = {"CNBC", "MarketWatch", "IBD", "TheStreet", "Seeking Alpha", "Kiplinger",
             "CoinTelegraph", "NewsBTC", "CoinJournal"}
# tier1 国际权威/通讯社级（权重更高、计入权威条数），其余英文研究源与中文持牌源为 tier2。
_TIER1_MEDIA = {"CNBC", "MarketWatch", "CoinTelegraph"}


def _media_lang_tier(media: str) -> tuple[str, int]:
    """按媒体名反推 (lang, tier)，用于补齐在线未携带字段或老缓存缺失字段。"""
    m = (media or "").strip()
    return ("en" if m in _EN_MEDIA else "zh", 1 if m in _TIER1_MEDIA else 2)


def _article_to_row(a: dict) -> dict:
    t = a.get("time")
    return {
        "time": t.isoformat() if isinstance(t, datetime) else str(t or ""),
        "title": a.get("title", ""), "summary": a.get("summary", ""),
        "media": a.get("media", ""), "url": a.get("url", ""),
        "keyword": a.get("keyword", ""),
        # 持久化 lang/tier，保证“在线抓取”与“读本地缓存”两条路径送入情绪聚合的结构完全一致
        "lang": (a.get("lang") or _media_lang_tier(a.get("media", ""))[0]),
        "tier": a.get("tier") if a.get("tier") is not None else _media_lang_tier(a.get("media", ""))[1],
    }


def append_news(scope: str, articles: list[dict]) -> int:
    """按 url（无 url 则用正文前缀）去重累积新闻，保留近 N 天，返回写入后总条数。"""
    if not articles:
        return 0
    p = news_path(scope)
    rows: dict[str, dict] = {}
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
                rows[r.get("url") or r.get("summary", "")[:40]] = r
            except Exception:
                continue
    cutoff = datetime.now() - timedelta(days=_NEWS_KEEP_DAYS)
    added = 0
    for a in articles:
        r = _article_to_row(a)
        try:
            if datetime.fromisoformat(r["time"]) < cutoff:
                continue
        except Exception:
            pass
        key = r.get("url") or r.get("summary", "")[:40]
        if key not in rows:
            added += 1
        rows[key] = r
    ordered = sorted(rows.values(), key=lambda x: x.get("time", ""), reverse=True)
    from .safeio import atomic_write_text
    atomic_write_text(p, "\n".join(json.dumps(r, ensure_ascii=False) for r in ordered))
    log.info("新闻库[%s] 新增 %d / 共 %d 条", scope, added, len(ordered))
    return len(ordered)


def load_news(scope: str, cutoff: datetime, keywords: list[str] | None = None,
              limit: int = 60) -> list[dict]:
    """从本地新闻库读取 cutoff 之后的文章；keywords 非空时按标题/正文命中过滤。"""
    p = news_path(scope)
    if not p.exists():
        return []
    out: list[dict] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
            dt = datetime.fromisoformat(r.get("time", ""))
        except Exception:
            continue
        if dt < cutoff:
            continue
        text = (r.get("title", "") + r.get("summary", ""))
        if keywords:
            hit = next((k for k in keywords if k and k in text), None)
            if not hit:
                continue
            r = {**r, "keyword": hit}
        else:
            r = {**r, "keyword": r.get("keyword", "市场快讯")}
        _lang, _tier = _media_lang_tier(r.get("media", ""))
        if not r.get("lang"):
            r["lang"] = _lang
        if r.get("tier") is None:
            r["tier"] = _tier
        r["time"] = dt
        r["age_hours"] = round((datetime.now() - dt).total_seconds() / 3600, 1)
        out.append(r)
    out.sort(key=lambda x: x["time"], reverse=True)
    return out[:limit]


# ---------------- 新闻刷新节流（TTL 本地优先，仿日K checked_today） ----------------

def _news_meta_key(scope: str) -> str:
    safe = "".join(ch for ch in str(scope) if ch.isalnum() or ch in ("_", "-")) or "market"
    return f"__news__{safe}"


def news_last_check(scope: str) -> dict | None:
    """该范围（market 或个股代码）上次【成功】联网刷新新闻的记录。"""
    return _load_meta().get(_news_meta_key(scope))


def news_is_fresh(scope: str, ttl_hours: float, min_count: int = 0,
                  lookback_hours: float = 72) -> bool:
    """新闻是否可直接用本地缓存：TTL 内成功刷新过，【且】本地库近窗口实际可用条数达标。

    - ttl_hours<=0：不启用节流（每次联网，旧行为）。
    - 条数按本地库近 lookback_hours 小时【实时】统计，而非上次新爬条数——热门股大部分新闻
      早已在库、本次新增很少，若按“本次新增”判定会把库内数据充足的股票误判为缺失而重复联网。
    - 近窗口确实凑不够 min_count 的（冷门股或上次在线失败），TTL 内仍会补爬，熔断恢复后即转新鲜。
    """
    try:
        ttl_hours = float(ttl_hours or 0)
    except Exception:
        return False
    if ttl_hours <= 0:
        return False
    rec = news_last_check(scope)
    if not rec or not rec.get("checked_at"):
        return False
    try:
        age_h = (datetime.now() - datetime.fromisoformat(rec["checked_at"])).total_seconds() / 3600.0
    except Exception:
        return False
    if age_h > ttl_hours:
        return False
    if min_count:
        try:
            have = len(load_news(scope, datetime.now() - timedelta(hours=float(lookback_hours)),
                                 limit=1_000_000))
        except Exception:
            have = 0
        if have < int(min_count):
            return False
    return True


def mark_news_checked(scope: str, count: int) -> None:
    """记录该范围新闻本次【成功】联网刷新的时间与条数（失败不写，以便尽快重试）。"""
    meta = _load_meta()
    meta[_news_meta_key(scope)] = {
        "checked_at": datetime.now().isoformat(timespec="seconds"),
        "count": int(count),
    }
    _save_meta(meta)


def _attempt_meta_key(scope: str) -> str:
    return f"__attempt__{scope}"


def mark_news_attempt(scope: str) -> None:
    """记录该范围最近一次【已尝试在线补爬】的时间（无论成功与否、条数多少都记），
    用于冷门股长期条数凑不足时的“补爬冷却”，避免每次运行都重复联网、反复撞源站超时。"""
    meta = _load_meta()
    meta[_attempt_meta_key(scope)] = {
        "attempted_at": datetime.now().isoformat(timespec="seconds")}
    _save_meta(meta)


def news_last_attempt(scope: str):
    """返回该范围最近一次在线补爬尝试时间（datetime），无记录返回 None。"""
    rec = _load_meta().get(_attempt_meta_key(scope)) or {}
    try:
        return datetime.fromisoformat(rec.get("attempted_at", ""))
    except Exception:
        return None


def news_should_fetch(scope: str, ttl_hours: float, min_count: int = 0,
                      lookback_hours: float = 72, cooldown_hours: float = 0.0) -> bool:
    """决定某 scope 本次是否需要联网补爬：
    - 本地已新鲜（TTL 内且条数达标）→ False（直接读本地）；
    - 不新鲜（多为冷门股条数不足）但距上次在线尝试仍在冷却窗内 → False（本次接受本地、不重复联网）；
    - 从未尝试 / 冷却已过 / TTL=0 → True（联网补爬）。
    手动强刷（force）由调用方绕过本函数。"""
    if news_is_fresh(scope, ttl_hours, min_count, lookback_hours):
        return False
    try:
        cd = float(cooldown_hours or 0)
    except Exception:
        cd = 0.0
    if cd > 0:
        at = news_last_attempt(scope)
        if at is not None and (datetime.now() - at).total_seconds() / 3600.0 < cd:
            return False
    return True


def enpool_fetch_due(cooldown_hours: float) -> bool:
    """英文权威 RSS 共用池是否到了可再次拉取的时间（独立冷却）。
    冷门股条数不足本不该导致每次运行都把 IBD/Kiplinger 整池拉一遍并反复超时，
    故共用池单独按最近尝试时间节流；返回 True 才允许拉取。"""
    try:
        cd = float(cooldown_hours or 0)
    except Exception:
        cd = 0.0
    if cd <= 0:
        return True
    at = news_last_attempt("_enpool")
    return (at is None) or ((datetime.now() - at).total_seconds() / 3600.0 >= cd)
