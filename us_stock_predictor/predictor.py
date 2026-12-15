"""预测引擎：技术面因子打分 + 情绪面融合 -> 评级、置信度、目标价/止损、文字观点。

模型为透明的规则打分（非黑箱），每个因子都保留分值与理由，便于复核。
重要：输出为基于公开数据的统计/规则观点，不构成投资建议。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .sentiment import news_adjustment

RATING_BANDS = [
    (72, "强烈看多"),
    (60, "看多"),
    (40, "中性"),
    (28, "看空"),
    (0, "强烈看空"),
]


def rating_of(score: float) -> str:
    for thr, label in RATING_BANDS:
        if score >= thr:
            return label
    return "强烈看空"


def _clip(x, lo=-1.0, hi=1.0) -> float:
    return float(max(lo, min(hi, x)))


def technical_factors(snap: dict, df: pd.DataFrame) -> list[dict]:
    """返回 [{factor, value∈[-1,1], weight, detail}]。"""
    f: list[dict] = []
    close = snap["close"]

    # 1) 均线趋势 0.22
    signs = []
    if snap["ma20"]:
        signs.append(np.sign(close - snap["ma20"]))
    if snap["ma60"]:
        signs.append(np.sign(close - snap["ma60"]))
    if snap["ma5"] and snap["ma20"]:
        signs.append(np.sign(snap["ma5"] - snap["ma20"]))
    if snap["ma20"] and snap["ma60"]:
        signs.append(np.sign(snap["ma20"] - snap["ma60"]))
    v = float(np.mean(signs)) if signs else 0
    arrange = "多头排列" if v >= 0.75 else "空头排列" if v <= -0.75 else "均线交织"
    f.append({"factor": "均线趋势", "value": _clip(v), "weight": 0.22,
              "detail": f"{arrange}；收盘 {close:.2f}，MA20 {snap['ma20']:.2f}，MA60 {snap.get('ma60') or 0:.2f}"})

    # 2) MACD 0.15
    v = 0.0
    if snap["dif"] is not None:
        v += 0.5 * np.sign(snap["dif"] - snap["dea"])
        v += 0.25 * np.sign(snap["macd_hist"])
        v += 0.25 * np.sign(snap["macd_hist"] - snap["prev_macd_hist"])
    cross = "金叉/红柱放大" if v > 0 else "死叉/绿柱放大"
    f.append({"factor": "MACD", "value": _clip(v), "weight": 0.15,
              "detail": f"{cross}；DIF {snap['dif']:.3f} / DEA {snap['dea']:.3f} / 柱 {snap['macd_hist']:.3f}"})

    # 3) RSI 0.13
    rsi = snap["rsi"]
    v = _clip((rsi - 50) / 25)
    state = "超买区" if rsi >= 75 else "超卖区" if rsi <= 25 else "常态区"
    f.append({"factor": "RSI(14)", "value": _clip(v), "weight": 0.13,
              "detail": f"RSI={rsi:.1f}（{state}）"})

    # 4) KDJ 0.10
    v = 0.6 * np.sign(snap["k"] - snap["d"])
    if snap["prev_k"] <= snap["prev_d"] and snap["k"] > snap["d"]:
        v += 0.4  # 当日金叉
    elif snap["prev_k"] >= snap["prev_d"] and snap["k"] < snap["d"]:
        v -= 0.4
    f.append({"factor": "KDJ", "value": _clip(v), "weight": 0.10,
              "detail": f"K {snap['k']:.1f} / D {snap['d']:.1f} / J {snap['j']:.1f}"})

    # 5) 布林位置 0.10
    bp = snap["boll_pos"]
    v = _clip((bp - 0.5) * 2) if bp is not None else 0
    f.append({"factor": "布林位置", "value": v, "weight": 0.10,
              "detail": f"位于布林带 {bp*100:.0f}% 分位" if bp is not None else "数据不足"})

    # 6) 中期动量 0.15
    r20 = (close / float(df["close"].iloc[-21]) - 1) if len(df) > 21 else 0
    r60 = (close / float(df["close"].iloc[-61]) - 1) if len(df) > 61 else r20
    v = _clip(0.5 * np.tanh(r20 / 0.08) + 0.5 * np.tanh(r60 / 0.15))
    f.append({"factor": "动量(20/60日)", "value": v, "weight": 0.15,
              "detail": f"20日 {r20*100:+.1f}%，60日 {r60*100:+.1f}%"})

    # 7) 量价配合 0.10
    vr = snap["vol_ratio"]
    last_chg = float(df["pct_chg"].iloc[-1]) if "pct_chg" in df else 0
    v = 0.0
    if vr is not None:
        if last_chg > 0 and vr > 1.2:
            v = 1.0
        elif last_chg < 0 and vr > 1.2:
            v = -1.0
        elif last_chg > 0:
            v = 0.3
        elif last_chg < 0:
            v = -0.3
    f.append({"factor": "量价配合", "value": v, "weight": 0.10,
              "detail": f"量比 {vr:.2f}，当日涨跌 {last_chg:+.2f}%" if vr is not None else "数据不足"})

    # 8) 52周位置 0.05
    if snap["hi_252"] and snap["lo_252"] and snap["hi_252"] > snap["lo_252"]:
        pos = (close - snap["lo_252"]) / (snap["hi_252"] - snap["lo_252"])
        v = _clip((pos - 0.5) * 2)
        detail = f"处52周区间 {pos*100:.0f}% 分位（高 {snap['hi_252']:.2f}/低 {snap['lo_252']:.2f}）"
    else:
        pos, v, detail = 0.5, 0, "数据不足"
    f.append({"factor": "52周位置", "value": v, "weight": 0.05, "detail": detail})
    return f


def build_prediction(symbol: str, name: str, df: pd.DataFrame, snap: dict,
                     sentiment: dict, ret_stats: dict, mcfg: dict,
                     weights: tuple[float, float], ml_info: dict | None = None,
                     cfg: dict | None = None) -> dict:
    factors = technical_factors(snap, df)
    tech_raw = sum(x["value"] * x["weight"] for x in factors)
    tech_score = round(_clip(0.5 + tech_raw / 2) * 100, 1)

    news_impact = float(sentiment.get("news_impact", sentiment.get("score", 0)) or 0)
    sent_score = round(50 + news_impact / 2, 1)

    w_t, w_s = weights
    base_total = round(tech_score * w_t + sent_score * w_s, 1)
    news_adj, news_adj_note = news_adjustment(sentiment, tech_score)
    total = round(max(0.0, min(100.0, base_total + news_adj)), 1)
    rating_before_news = rating_of(base_total)
    rating = rating_of(total)

    # 置信度：因子方向一致性 + 偏离中性程度 + 新闻充分度
    vals = np.array([x["value"] for x in factors])
    consistency = 1 - float(np.std(vals)) / 0.9
    conviction = abs(total - 50) / 50
    news_suff = min(sentiment.get("n_articles", 0) / 10, 1)
    conf = round(max(0, min(1, 0.5 * consistency + 0.3 * conviction + 0.2 * news_suff)), 2)

    # ML 印证：规则方向与 ML 概率方向一致则上调置信度，显著分歧则下调
    ml_prob20 = (ml_info or {}).get("prob20")
    rating_winrates = (ml_info or {}).get("rating_winrates") or {}
    ml_note = ""
    if ml_prob20 is not None:
        rule_bull = total >= 50
        ml_bull = ml_prob20 >= 0.5
        if rule_bull == ml_bull:
            conf = round(min(0.95, conf * 1.12), 2)
            ml_note = f"ML（历史滚动训练）20日上涨概率 {ml_prob20*100:.0f}%，与规则方向一致，相互印证。"
        else:
            conf = round(max(0.08, conf * 0.72), 2)
            ml_note = f"ML 20日上涨概率 {ml_prob20*100:.0f}%，与规则方向分歧，置信度已下调。"
    conf_label = "高" if conf >= 0.66 else "中" if conf >= 0.4 else "低"

    # 目标价 / 止损（ATR 通道）
    close, atr = snap["close"], snap["atr"] or df["close"].pct_change().std() * close
    direction = 1 if total >= 55 else -1 if total <= 45 else (1 if tech_raw >= 0 else -1)
    kt, ks = mcfg["target_atr_multiple"], mcfg["stop_atr_multiple"]
    if direction >= 0:
        target, stop = close + kt * atr, close - ks * atr
    else:
        target, stop = close - kt * atr, close + ks * atr
    rr = abs(target - close) / abs(close - stop) if close != stop else None
    # E1：扣一次往返成本后的净盈亏比（成本压缩盈利、放大亏损）
    from . import trading_cost as _tcn
    _cp = close * (float(_tcn.round_trip_bps(cfg or {}, symbol)) * _tcn.BP)
    _nw = abs(target - close) - _cp
    _nl = abs(close - stop) + _cp
    rr_net = (_nw / _nl) if _nl > 0 else None
    upside = (target - close) / close
    downside = (stop - close) / close
    recent = df.tail(20)
    support, resist = float(recent["low"].min()), float(recent["high"].max())

    risks = _risk_flags(snap, sentiment, ret_stats)
    view = _compose_view(name, symbol, rating, conf_label, factors, sentiment,
                         target, stop, rr, risks, direction, ml_note)
    if abs(news_impact) >= 15:
        _fa = sentiment.get('freshest_age_hours')
        _fas = f'{_fa:g}h' if isinstance(_fa, (int, float)) else '?'
        view = (f"【新闻影响：{sentiment.get('news_impact_label', '中性')} {news_impact:+.0f}"
                f"（{sentiment.get('n_sources', 0)}源交叉、最新{_fas}）】" + view)

    return {
        "symbol": symbol, "name": name, "tech_score": tech_score,
        "sentiment_score": sent_score, "total_score": total,
        "news_impact": round(news_impact, 1),
        "news_impact_label": sentiment.get("news_impact_label"),
        "news_adjustment": news_adj, "news_adj_note": news_adj_note,
        "total_before_news": base_total, "rating_before_news": rating_before_news,
        "sentiment_agg": sentiment,
        "rating": rating, "confidence": conf, "confidence_label": conf_label,
        "factors": factors, "direction": "看多" if direction > 0 else "看空",
        "ml_prob_20d": ml_prob20,
        "ml_prob_60d": (ml_info or {}).get("prob60"),
        "hist_rating_winrate": rating_winrates.get(rating),
        "model_credibility": (ml_info or {}).get("credibility_level"),
        "target_price": round(target, 2), "stop_price": round(stop, 2),
        "risk_reward": round(rr, 2) if rr else None,
        "risk_reward_net": (round(rr_net, 2) if rr_net is not None and rr_net > 0 else None),
        "upside_pct": round(upside, 4), "downside_pct": round(downside, 4),
        "support_20d": round(support, 2), "resist_20d": round(resist, 2),
        "risks": risks, "view": view,
    }


def _risk_flags(snap, sentiment, ret_stats) -> list[str]:
    risks = []
    if snap["rsi"] >= 75:
        risks.append(f"RSI={snap['rsi']:.0f} 处超买区，短期回调风险")
    if snap["hi_252"] and snap["close"] / snap["hi_252"] > 0.97:
        risks.append("股价逼近52周新高，追高风险")
    vol = ret_stats.get("annual_volatility")
    if vol and vol > 0.45:
        risks.append(f"年化波动率 {vol*100:.0f}%，波动显著高于大盘")
    mdd = ret_stats.get("max_drawdown")
    if mdd and mdd < -0.3:
        risks.append(f"近一年最大回撤 {mdd*100:.0f}%，历史回撤较深")
    neg_words = [w for w, _ in sentiment.get("top_negative", [])[:3]]
    if neg_words:
        risks.append("近期新闻利空词：" + "、".join(neg_words))
    if not risks:
        risks.append("未见显著结构性风险信号，但仍需警惕大盘系统性波动")
    return risks


def _compose_view(name, symbol, rating, conf_label, factors, sentiment,
                  target, stop, rr, risks, direction, ml_note="") -> str:
    top3 = sorted(factors, key=lambda x: abs(x["value"]), reverse=True)[:3]
    bull = [f"{x['factor']}({x['detail']})" for x in top3 if x["value"] > 0.2]
    bear = [f"{x['factor']}({x['detail']})" for x in top3 if x["value"] < -0.2]
    s = sentiment
    pos_terms = "、".join(w for w, _ in s.get("top_positive", [])[:4]) or "无明显高频利多词"
    neg_terms = "、".join(w for w, _ in s.get("top_negative", [])[:4]) or "无明显高频利空词"

    parts = [f"{name}({symbol}) 综合评级【{rating}】，置信度{conf_label}。"]
    parts.append("技术面：" + ("；".join(bull) if bull else "缺少明确多头信号")
                 + "。空头/偏弱信号：" + ("；".join(bear) if bear else "不明显") + "。")
    parts.append(
        f"情绪面：近窗口内 {s.get('n_articles', 0)} 条相关新闻，情绪【{s.get('label')}】"
        f"（{s.get('score', 0):+.0f} 分）；利多词[{pos_terms}]，利空词[{neg_terms}]。")
    parts.append(
        f"交易测算（ATR 通道，{ '向上' if direction > 0 else '向下'}）："
        f"参考目标价 {target:.2f} 美元、参考止损 {stop:.2f} 美元，"
        f"盈亏比约 {rr:.2f}:1。")
    parts.append("主要风险：" + "；".join(risks) + "。")
    if ml_note:
        parts.append(ml_note)
    parts.append("以上为规则模型基于公开行情与新闻的自动观点，不构成投资建议。")
    return "".join(parts)
