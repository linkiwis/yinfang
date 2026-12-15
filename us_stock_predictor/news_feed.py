"""新闻数据层（软件版·离线）。

本模块不抓取任何网络新闻，所有 fetch_* 均返回空列表。
情绪因子在软件版中按「无新闻」处理（中性），不影响技术面计算。
"""
from __future__ import annotations

import logging

log = logging.getLogger("news_feed")


EN_NAMES = {
    "AAPL": ["Apple"], "MSFT": ["Microsoft"], "NVDA": ["Nvidia"], "TSLA": ["Tesla"],
    "AMZN": ["Amazon"], "GOOGL": ["Google", "Alphabet"], "META": ["Meta", "Facebook"],
    "AVGO": ["Broadcom"], "AMD": ["AMD"], "BTC": ["Bitcoin"], "SPY": ["S&P", "SPY"],
    "EWY": ["South Korea", "Korean"], "BNO": ["crude oil", "oil prices"], "MUU": ["MUU"],
}


CRYPTO_SYMBOLS = {"BTC"}


CRYPTO_TERMS = {
    "BTC": ["bitcoin", "btc", "binance", "okx", "crypto", "cryptocurrency", "ethereum",
            "stablecoin", "spot etf", "fed rate", "sec "]
}


MEDIA_TIER = {"CNBC": 1, "MarketWatch": 1,
             "IBD": 2, "TheStreet": 2, "Seeking Alpha": 2, "Kiplinger": 2,
             "CoinTelegraph": 1, "NewsBTC": 2, "CoinJournal": 2,
             "东方财富": 2, "新浪财经7x24": 2, "华尔街见闻": 2, "金十数据": 2}


def media_tier(media: str) -> int:
    return MEDIA_TIER.get((media or "").strip(), 2)


def _filter_pool(keywords: list[str], pool: list[dict], en_terms: list[str] | None = None) -> list[dict]:
    """中文条目按中文关键词命中；英文权威条目按 ticker/英文名(词边界)命中。"""
    en_terms = [t.lower() for t in (en_terms or []) if t]
    out = []
    for a in pool:
        text = a["title"] + a.get("summary", "")
        if a.get("lang") == "en":
            low = text.lower()
            for t in en_terms:
                hit = (re.search(r"\b" + re.escape(t) + r"\b", low) is not None) if t.isalpha() else (t in low)
                if hit:
                    out.append({**a, "keyword": t})
                    break
        else:
            for kw in keywords:
                if kw and kw in text:
                    out.append({**a, "keyword": kw})
                    break
    return out


def _strip_html(s: str) -> str:
    return re.sub(r"<[^>]+>", "", s or "").replace("&nbsp;", " ").strip()


def _to_local_naive(dt):
    """RFC822(UTC) 转本机时区 naive，与中文源 datetime.now() 口径统一。"""
    if dt is None:
        return None
    if dt.tzinfo is not None:
        dt = dt.astimezone().replace(tzinfo=None)
    return dt


def _empty(*args, **kwargs):
    return []


def fetch_news(*args, **kwargs):
    return []


def fetch_market_pool(*args, **kwargs):
    return []


def fetch_crypto_pool(*args, **kwargs):
    return []


def fetch_authority_pool(*args, **kwargs):
    return []


def fetch_stock_english_pool(*args, **kwargs):
    return []


def fetch_sina_live_pool(*args, **kwargs):
    return []


def fetch_wallstreetcn_pool(*args, **kwargs):
    return []


def fetch_jin10_pool(*args, **kwargs):
    return []


def fetch_article_text(url, *args, **kwargs):
    """软件版不抓取正文，返回空串。"""
    return ""
