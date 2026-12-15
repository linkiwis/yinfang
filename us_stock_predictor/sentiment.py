"""中文金融情绪分析：词典法，可解释、无外部依赖。

- 利多/利空词表带权重；否定词翻转；程度副词放大。
- 多条新闻按时间指数衰减加权，输出 -100 ~ +100 的情绪分与命中词频。
注意：词典法是规则基线，结果用于辅助判断而非结论；可在 analyze_text 处
替换为大模型/金融情绪模型接口。
"""
from __future__ import annotations

import math
import re
from collections import Counter
from datetime import datetime

# 词 -> 权重（1 普通，1.5~2 强信号）
POSITIVE = {
    "上涨": 1, "走高": 1, "反弹": 1, "回升": 1, "拉升": 1.2, "走强": 1.2,
    "大涨": 1.6, "飙升": 1.8, "暴涨": 2, "领涨": 1.5,
    "创新高": 1.8, "新高": 1.2, "突破": 1.3, "牛市": 1.5, "看多": 1.4,
    "利好": 1.5, "利多": 1.3, "超预期": 1.7, "好于预期": 1.7, "强劲": 1.3,
    "增长": 1.2, "大增": 1.6, "攀升": 1, "增持": 1.3, "买入评级": 1.5,
    "上调": 1.4, "回购": 1.3, "分红": 1, "盈利": 1.1, "扭亏": 1.5,
    "获批": 1.3, "合作": 1, "订单": 1.2, "扩张": 1, "复苏": 1.2,
    "提振": 1.2, "看好": 1.3, "看涨": 1.3, "抄底": 1.1, "净流入": 1.2,
    "涨": 0.8, "盈利超预期": 1.8, "降本增效": 1.1, "减产提价": 1.2,
}
NEGATIVE = {
    "下跌": 1, "走低": 1, "下挫": 1.1, "走弱": 1.2, "回落": 0.9, "跳水": 1.4,
    "大跌": 1.6, "暴跌": 2, "重挫": 1.8, "崩盘": 2, "跌停": 1.8, "领跌": 1.5,
    "创新低": 1.8, "新低": 1.2, "跌破": 1.4, "破位": 1.3, "熊市": 1.5,
    "看空": 1.4, "利空": 1.5, "不及预期": 1.7, "低于预期": 1.7, "疲软": 1.2,
    "下滑": 1.2, "下降": 1, "锐减": 1.6, "亏损": 1.5, "减持": 1.4,
    "卖出评级": 1.5, "下调": 1.4, "抛售": 1.5, "流出": 1.1, "净流出": 1.2,
    "召回": 1.4, "调查": 1.2, "诉讼": 1.2, "罚款": 1.2, "处罚": 1.2,
    "破产": 1.9, "违约": 1.8, "退市": 1.8, "裁员": 1.2, "暂停": 1.1,
    "风险": 0.8, "承压": 1.1, "担忧": 1, "警告": 1.1, "泡沫": 1.2,
    "高估": 1.2, "做空": 1.3, "跌": 0.8, "通胀压力": 1, "债务危机": 1.6,
}
NEGATORS = ["未", "没", "无", "并非", "并不", "难以", "避免", "防止", "不再"]
DEGREE = {"大幅": 1.6, "显著": 1.5, "明显": 1.3, "持续": 1.15, "进一步": 1.2,
          "略微": 0.7, "小幅": 0.7, "有所": 0.8}

_SPLIT = re.compile(r"[，。；！？、,\.;!?\s]")


def analyze_text(text: str) -> dict:
    """单条文本打分，返回 score∈[-1,1] 与命中明细。采用最长匹配，长短词不重复计数。"""
    if not text:
        return {"score": 0.0, "pos_hits": Counter(), "neg_hits": Counter()}
    pos_hits, neg_hits = Counter(), Counter()
    # 收集全部命中区间，再按最长优先贪心去重
    spans = []
    for lexicon, sign in ((POSITIVE, 1), (NEGATIVE, -1)):
        for word, weight in lexicon.items():
            start = 0
            while True:
                idx = text.find(word, start)
                if idx < 0:
                    break
                spans.append((idx, idx + len(word), word, weight, sign))
                start = idx + len(word)
    spans.sort(key=lambda x: (x[0], -(x[1] - x[0])))
    occupied: list[tuple[int, int]] = []
    total = 0.0
    for s, e, word, weight, sign in spans:
        if any(not (e <= os_ or s >= oe_) for os_, oe_ in occupied):
            continue  # 与已选更长词重叠，跳过
        occupied.append((s, e))
        window = text[max(0, s - 8):s]
        w = weight
        if any(n in window for n in NEGATORS):
            w *= -1
        for d, mult in DEGREE.items():
            if d in window:
                w *= mult
                break
        total += sign * w
        (pos_hits if sign > 0 else neg_hits)[word] += 1
    score = max(-1.0, min(1.0, total / 3.0))
    return {"score": score, "pos_hits": pos_hits, "neg_hits": neg_hits}


# ---------------- 英文金融情绪（Loughran-McDonald 风格 + 行情强词）----------------
# 权重 1 普通，1.4~1.5 财报/评级/资金行为，1.6~2 狂热/恐慌级强信号。
EN_POSITIVE = {
    "surge": 1.6, "surges": 1.7, "surged": 1.7, "soar": 1.8, "soars": 1.8, "soaring": 1.8,
    "rally": 1.3, "rallies": 1.3, "rallied": 1.3, "jump": 1.4, "jumps": 1.4, "jumped": 1.4,
    "gain": 1.0, "gains": 1.1, "gained": 1.1, "rise": 1.0, "rises": 1.1, "rose": 1.0, "rising": 1.1,
    "climb": 1.0, "climbs": 1.1, "climbed": 1.1, "beat": 1.4, "beats": 1.5, "beating": 1.4,
    "upgrade": 1.4, "upgraded": 1.5, "outperform": 1.3, "outperforms": 1.4, "bullish": 1.5,
    "boom": 1.6, "booming": 1.6, "breakout": 1.4, "break out": 1.3, "strong": 1.1, "strength": 1.1,
    "boost": 1.2, "boosts": 1.2, "win": 1.0, "wins": 1.1, "approved": 1.2, "approval": 1.2,
    "buyback": 1.2, "dividend": 0.9, "growth": 1.0, "upbeat": 1.3, "optimism": 1.3, "optimistic": 1.3,
    "rebound": 1.2, "recovery": 1.1, "record high": 1.7, "all-time high": 1.7,
    "raised guidance": 1.5, "tops estimates": 1.5, "rate cut": 1.3, "rate cuts": 1.3, "inflation cools": 1.3,
    # 加密资产专属（BTC 等）
    "bull run": 1.6, "inflows": 1.2, "inflow": 1.2, "etf inflows": 1.5, "accumulation": 1.1,
    "adoption": 1.2, "halving": 1.0, "milestone": 1.1, "partnership": 1.0, "all-time high": 1.7,
    "on-chain surge": 1.4, "institutional buying": 1.4, "short squeeze": 1.6,
}
EN_NEGATIVE = {
    "plunge": 1.8, "plunges": 1.8, "plunged": 1.8, "plummet": 1.9, "plummets": 1.9, "plummeted": 1.9,
    "sink": 1.5, "sinks": 1.5, "sank": 1.5, "tumble": 1.6, "tumbles": 1.6, "tumbled": 1.6,
    "crash": 2.0, "crashes": 2.0, "crashed": 2.0, "slump": 1.5, "slumps": 1.5, "slumped": 1.5,
    "selloff": 1.6, "sell-off": 1.6, "sell off": 1.5, "rout": 1.8, "capitulation": 1.8, "panic": 1.8,
    "contagion": 1.7, "drop": 1.2, "drops": 1.2, "dropped": 1.2, "fall": 1.2, "falls": 1.2, "fell": 1.2,
    "falling": 1.2, "decline": 1.1, "declines": 1.1, "declined": 1.1, "slip": 1.0, "slips": 1.0,
    "miss": 1.4, "misses": 1.5, "missed": 1.4, "downgrade": 1.4, "downgraded": 1.5,
    "underperform": 1.3, "underperforms": 1.4, "bearish": 1.5, "bankruptcy": 1.9, "bankrupt": 1.8,
    "default": 1.8, "defaults": 1.8, "fraud": 1.8, "probe": 1.2, "lawsuit": 1.2, "subpoena": 1.3,
    "recall": 1.3, "warn": 1.2, "warning": 1.2, "warns": 1.2, "weak": 1.2, "weakness": 1.2, "weaker": 1.2,
    "fear": 1.4, "fears": 1.4, "feared": 1.4, "correction": 1.3, "recession": 1.6, "hawkish": 1.2,
    "tariff": 1.1, "tariffs": 1.2, "investigation": 1.2, "suspended": 1.2, "halt": 1.2, "halted": 1.2,
    "layoffs": 1.3, "layoff": 1.3, "job cuts": 1.4, "bubble": 1.3, "overvalued": 1.3, "debt crisis": 1.7,
    "missed estimates": 1.5, "rate hike": 1.3, "rate hikes": 1.3, "inflation hot": 1.3, "warning signs": 1.2,
    # 加密资产专属（BTC 等）
    "liquidation": 1.5, "liquidations": 1.6, "hack": 1.7, "exploit": 1.6, "breach": 1.5,
    "outflows": 1.3, "outflow": 1.3, "fud": 1.2, "delisting": 1.4, "delist": 1.3,
    "rug pull": 1.8, "rugpull": 1.8, "sec lawsuit": 1.4, "crackdown": 1.5, "ban": 1.3,
    "halt withdrawals": 1.7, "frozen": 1.3, "collapse": 1.8, "bear market": 1.5,
    "forced selling": 1.5, "security breach": 1.6,
}
EN_NEGATORS = ["not", "no", "without", "never", "isn't", "wasn't", "aren't", "doesn't", "didn't",
               "won't", "wouldn't", "can't", "cannot", "neither", "avoid"]
EN_DEGREE = {"sharply": 1.6, "sharp": 1.5, "suddenly": 1.4, "steep": 1.5, "steeply": 1.6,
             "major": 1.4, "biggest": 1.4, "drastic": 1.6, "massive": 1.5,
             "slightly": 0.7, "modestly": 0.8, "marginally": 0.8}

def analyze_en(text: str) -> dict:
    # 英文金融文本打分，口径同 analyze_text：词边界匹配、否定翻转、程度放大，score∈[-1,1]。
    if not text:
        return {"score": 0.0, "pos_hits": Counter(), "neg_hits": Counter()}
    low = text.lower()
    spans = []
    for lexicon, sign in ((EN_POSITIVE, 1), (EN_NEGATIVE, -1)):
        for word, weight in lexicon.items():
            for m in re.finditer(r"\b" + re.escape(word) + r"\b", low):
                spans.append((m.start(), m.end(), word, weight, sign))
    spans.sort(key=lambda x: (x[0], -(x[1] - x[0])))
    occupied: list[tuple[int, int]] = []
    total = 0.0
    pos_hits, neg_hits = Counter(), Counter()
    for st, en, word, weight, sign in spans:
        if any(not (en <= os_ or st >= oe_) for os_, oe_ in occupied):
            continue
        occupied.append((st, en))
        window = low[max(0, st - 24):st]
        w = weight
        if any(re.search(r"\b" + re.escape(n) + r"\b", window) for n in EN_NEGATORS):
            w *= -1
        for d, mult in EN_DEGREE.items():
            if re.search(r"\b" + re.escape(d) + r"\b", window):
                w *= mult
                break
        total += sign * w
        (pos_hits if sign > 0 else neg_hits)[word] += 1
    return {"score": max(-1.0, min(1.0, total / 3.0)), "pos_hits": pos_hits, "neg_hits": neg_hits}

def sentiment_label(score100: float) -> str:
    if score100 >= 40:
        return "积极"
    if score100 >= 12:
        return "偏积极"
    if score100 > -12:
        return "中性"
    if score100 > -40:
        return "偏消极"
    return "消极"


# 来源权威权重：tier1 国际主流财经媒体/通讯社，tier2 国内持牌主流财经媒体/快讯，tier3 聚合/未知。
TIER_WEIGHT = {1: 1.25, 2: 1.0, 3: 0.8}

def aggregate_news(articles: list[dict], half_life_hours: float = 36.0) -> dict:
    # 中英文新闻统一聚合：按语言分流情绪、时间指数衰减 + 来源权威分级加权；统计独立来源数、权威条数、中英文条数与最新新闻时间。
    pos_total, neg_total = Counter(), Counter()
    weighted_sum, weight_sum = 0.0, 0.0
    media_count: Counter = Counter()
    n_en = n_zh = n_authority = 0
    freshest = None
    per_article = []
    for a in articles:
        lang = a.get("lang", "zh")
        if lang == "en":
            r = analyze_en(a["title"] + ". " + a.get("summary", ""))
            n_en += 1
        else:
            r = analyze_text(a["title"] + "。" + a.get("summary", ""))
            n_zh += 1
        tier = int(a.get("tier", 2) or 2)
        if tier == 1:
            n_authority += 1
        decay = 0.5 ** (float(a.get("age_hours", 0)) / half_life_hours)
        w = decay * TIER_WEIGHT.get(tier, 1.0)
        weighted_sum += r["score"] * w
        weight_sum += w
        pos_total.update(r["pos_hits"])
        neg_total.update(r["neg_hits"])
        media_count[a.get("media", "未知")] += 1
        t = a.get("time")
        if isinstance(t, datetime) and (freshest is None or t > freshest):
            freshest = t
        per_article.append({**a, "sent_score": round(r["score"], 3)})

    score100 = weighted_sum / weight_sum * 100 if weight_sum > 0 else 0.0
    per_article.sort(key=lambda x: abs(x["sent_score"]), reverse=True)
    freshest_age = round((datetime.now() - freshest).total_seconds() / 3600, 1) if freshest else None

    # ===== 新闻对股价趋势的影响量化（news_impact，-100~100，带符号）=====
    # 以加权情绪极性为基础，再用「多源交叉印证 / 时效 / 热度 / 跨源一致性」对弱证据做收缩：
    # 单源、旧闻、量少、来源分歧的新闻不轻易给高影响分，避免被一条谣言/极端标题带偏。
    n_sources = len(media_count)
    src_vals: dict = {}
    for a in per_article:
        src_vals.setdefault(a.get("media", "未知"), []).append(a["sent_score"])
    src_mean = {m: (sum(v) / len(v)) for m, v in src_vals.items() if v}
    polarity = score100 / 100.0
    dir_srcs = [m for m, v in src_mean.items() if abs(v) >= 0.08]
    agreement = (sum(1 for m in dir_srcs if (src_mean[m] >= 0) == (polarity >= 0)) / len(dir_srcs)) if dir_srcs else 0.0
    corr_mult = 0.55 if n_sources <= 1 else (0.8 if n_sources == 2 else 1.0)  # 交叉印证：独立来源数
    if n_authority >= 1:
        corr_mult = min(1.1, corr_mult + 0.08)  # 含权威源小幅加成
    if freshest_age is None:
        rec_mult = 0.5
    elif freshest_age <= 6:
        rec_mult = 1.0
    elif freshest_age <= 24:
        rec_mult = 0.9
    elif freshest_age <= 48:
        rec_mult = 0.75
    else:
        rec_mult = 0.6
    n_art = len(articles)
    vol_mult = 0.0 if n_art == 0 else (0.7 if n_art < 5 else (0.9 if n_art < 15 else 1.0))  # 热度/信息量
    impact = score100 * corr_mult * rec_mult * (0.85 + 0.15 * vol_mult)
    if dir_srcs and agreement < 0.5:
        impact *= 0.7  # 跨来源方向分歧大，再收缩
    news_impact = round(max(-100.0, min(100.0, impact)), 1)
    # 证据门槛：达到才允许在融合之外额外修正评级（见 news_adjustment）
    news_evidence = bool(n_art >= 4 and n_sources >= 2 and abs(score100) >= 15
                         and freshest_age is not None and freshest_age <= 24)
    return {
        "score": round(score100, 1),
        "label": sentiment_label(score100),
        "n_articles": n_art,
        "top_positive": pos_total.most_common(6),
        "top_negative": neg_total.most_common(6),
        "articles": per_article,
        "n_sources": n_sources,
        "n_authority": n_authority,
        "n_en": n_en, "n_zh": n_zh,
        "media_counts": dict(media_count),
        "freshest_time": freshest.strftime("%Y-%m-%d %H:%M") if freshest else "",
        "freshest_age_hours": freshest_age,
        "news_impact": news_impact,
        "news_impact_label": impact_label(news_impact),
        "news_evidence": news_evidence,
        "news_agreement": round(agreement, 2),
        "impact_detail": {
            "corroboration": round(corr_mult, 2), "recency": round(rec_mult, 2),
            "volume": round(vol_mult, 2), "n_directional_sources": len(dir_srcs),
            "agreement": round(agreement, 2), "n_authority": n_authority,
        },
    }


def impact_label(x: float) -> str:
    a = abs(x)
    if a < 15:
        return "中性"
    return ("强" if a >= 45 else "弱") + ("利多" if x > 0 else "利空")


def news_adjustment(agg: dict, tech_score: float | None = None, cap: float = 8.0):
    """有护栏的新闻评级修正：仅在证据门槛达标且影响分较强时，给综合分一个有限(±cap)的同向调整。

    tech_score 为该标的技术侧 0~100 分；技术趋势与新闻强对立时修正减半，避免新闻单方面翻转趋势。
    返回 (调整点数, 说明)。单源/旧闻/量少/强度不足一律返回 0。
    """
    imp = float((agg or {}).get("news_impact", 0.0) or 0.0)
    ev = bool((agg or {}).get("news_evidence"))
    if ev and abs(imp) >= 35:
        adj = max(-cap, min(cap, imp * 0.10))
        halved = ""
        if tech_score is not None:
            tech_pol = tech_score - 50
            if tech_pol * imp < 0 and abs(tech_pol) >= 20:
                adj *= 0.5
                halved = "；技术趋势与新闻反向，修正已减半"
        adj = round(adj, 1)
        note = f"新闻影响 {imp:+.0f}（{(agg or {}).get('news_impact_label','')}），多源交叉、较新鲜，评级 {adj:+.1f} 分{halved}"
        return adj, note
    why = []
    if (agg or {}).get("n_articles", 0) < 4:
        why.append("新闻量少")
    if (agg or {}).get("n_sources", 0) < 2:
        why.append("来源单一")
    if abs(imp) < 35:
        why.append("影响强度不足")
    fa = (agg or {}).get("freshest_age_hours")
    if not (fa is not None and fa <= 24):
        why.append("新闻不新")
    return 0.0, ("证据不足（" + "、".join(why) + "），不因新闻额外调级" if why else "新闻中性，维持原评级")
