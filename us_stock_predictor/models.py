"""多模型库：不同方法论的预测模型，统一输出 20 日上涨概率，互为容错。

模型清单（方法论各异，参考主流机构量化因子思路）：
- rule     规则多因子打分（8 技术因子，透明可复核；券商金工多因子打分思路）
- logreg   纯 NumPy 逻辑回归（L2、walk-forward 滚动训练；经典统计学习分类器）
- nn       纯 NumPy 多层感知机 MLP（ReLU 隐层 + Adam + 早停；捕捉因子非线性交互，walk-forward 滚动训练）
- momentum 动量趋势模型（20/60/120 日动量 + 均线多头排列 + 52 周位置；
            参考 AQR/Two Sigma 一类的时间序列动量与趋势跟随）
- meanrev  均值回归模型（RSI/布林/价格对均线的 z-score 超买超卖反转；
            参考统计套利/做市商的短期反转思路）
- ensemble 集成投票（上述四模型等权概率平均；机构常用的 model ensemble 降方差）

所有信号函数均为向量化、只用截至当日的数据（无未来函数），既可取最后一行做当下预测，
也可整段计算用于历史回测，保证实盘与回测口径一致。
输出概率口径：未来 20 个交易日上涨概率（0~1）。
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .predictor import rating_of
from .sentiment import news_adjustment

log = logging.getLogger("models")

MODELS: dict[str, dict] = {
    "rule": {
        "name": "规则多因子打分",
        "short": "规则多因子",
        "desc": "8 个技术因子（均线/MACD/RSI/KDJ/布林/动量/量价/52周位置）加权打分，透明可复核。",
        "ref": "券商金工多因子打分体系",
        "style": "顺势 + 结构确认",
    },
    "logreg": {
        "name": "逻辑回归（机器学习）",
        "short": "逻辑回归",
        "desc": "按当前因子组合进行 L2 逻辑回归滚动训练，输出未经独立校准验证的上涨概率估计。",
        "ref": "经典统计学习 / 线性分类器",
        "style": "数据驱动线性概率",
    },
    "nn": {
        "name": "神经网络 MLP（深度学习）",
        "short": "神经网络",
        "desc": "8 因子经 8-12-6-1 全连接网络（ReLU+Adam+早停）捕捉非线性交互，walk-forward 滚动训练。",
        "ref": "深度学习 / 多层感知机 MLP（纯 NumPy）",
        "style": "数据驱动非线性概率",
    },
    "momentum": {
        "name": "动量趋势跟随",
        "short": "动量",
        "desc": "20/60/120 日价格动量、均线多头排列、52 周相对位置，强者恒强。",
        "ref": "AQR 时间序列动量 / 趋势跟随 CTA",
        "style": "追涨杀跌、中周期趋势",
    },
    "meanrev": {
        "name": "均值回归（超买超卖反转）",
        "short": "均值回归",
        "desc": "RSI、布林位置、价格对 60 日均线的 z-score、KDJ，超卖看多、超买看空。",
        "ref": "统计套利 / 短期反转因子",
        "style": "逆向、短期回归",
    },
    "ensemble": {
        "name": "集成投票（四模型等权）",
        "short": "集成投票",
        "desc": "规则、逻辑回归、动量、均值回归四模型概率等权平均，降低单一模型失效风险。",
        "ref": "机构 model ensemble / 模型平均",
        "style": "多模型共识、容错优先",
    },
}
ORDER = ["rule", "logreg", "nn", "momentum", "meanrev", "ensemble"]
ENSEMBLE_PARTS = ["rule", "logreg", "momentum", "meanrev"]


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -12, 12)))


def rule_probs(dfi: pd.DataFrame) -> np.ndarray:
    from .backtest import factor_matrix, rule_total_scores  # 延迟：避免界面进程拉起回测栈
    x = factor_matrix(dfi)
    return rule_total_scores(x) / 100.0


def momentum_probs(dfi: pd.DataFrame) -> np.ndarray:
    """时间序列动量 + 趋势排列，输出上涨概率序列。"""
    c = dfi["close"]
    with np.errstate(invalid="ignore", divide="ignore"):
        r20 = c / c.shift(20) - 1
        r60 = c / c.shift(60) - 1
        r120 = c / c.shift(120) - 1
        mom = (0.30 * np.tanh(r20 / 0.08)
               + 0.30 * np.tanh(r60 / 0.15)
               + 0.20 * np.tanh(r120 / 0.25))
        # 均线多头/空头排列
        s = np.vstack([np.sign(c - dfi["ma20"]), np.sign(c - dfi["ma60"]),
                       np.sign(dfi["ma5"] - dfi["ma20"]),
                       np.sign(dfi["ma20"] - dfi["ma60"])])
        align = np.nansum(s, axis=0) / np.sum(~np.isnan(s), axis=0)
        # 52 周位置顺势
        rng = (dfi["hi_252"] - dfi["lo_252"]).replace(0, np.nan)
        pos = ((c - dfi["lo_252"]) / rng - 0.5) * 2
        sig = 0.70 * np.clip(mom, -1, 1) + 0.20 * align + 0.10 * np.clip(pos, -1, 1)
    return _sigmoid(np.nan_to_num(sig, nan=0.0) * 3.0)


def meanrev_probs(dfi: pd.DataFrame) -> np.ndarray:
    """短期超买超卖反转，输出上涨概率序列。"""
    c = dfi["close"]
    with np.errstate(invalid="ignore", divide="ignore"):
        rsi_s = (50 - dfi["rsi"]) / 25.0                       # RSI 越低越看多
        boll_s = (0.5 - dfi["boll_pos"]) * 2.0
        std60 = c.rolling(60).std()
        z = -(c - dfi["ma60"]) / std60                        # 价格低于均线越多越看多
        kdj_s = (50 - dfi["k"]) / 30.0
        sig = (0.35 * np.clip(rsi_s, -1, 1)
               + 0.30 * np.clip(boll_s, -1, 1)
               + 0.25 * np.clip(z / 2.0, -1, 1)
               + 0.10 * np.clip(kdj_s, -1, 1))
    return _sigmoid(np.nan_to_num(sig, nan=0.0) * 2.2)


def ensemble_from_parts(rule_p, logreg_p, mom_p, mr_p) -> np.ndarray:
    """四模型概率等权平均（任一为 NaN 自动跳过）。"""
    P = np.vstack([np.asarray(rule_p, float), np.asarray(logreg_p, float),
                   np.asarray(mom_p, float), np.asarray(mr_p, float)])
    valid = ~np.isnan(P)
    avg = np.nansum(np.where(valid, P, 0.0), axis=0) / np.maximum(valid.sum(axis=0), 1)
    return avg


def vector_signals(dfi: pd.DataFrame, logreg_probs=None) -> pd.DataFrame:
    """一次性算出 rule/momentum/meanrev/ensemble 的概率序列（logreg 由回测注入）。

    逐模型容错：任一信号函数异常只让该模型整列为 NaN，不影响其它模型；
    ensemble 用 ensemble_from_parts 自动跳过 NaN 部件，保证单点失灵不拖垮全局。
    """
    n = len(dfi)

    def _safe(fn, label):
        try:
            return fn(dfi)
        except Exception as e:  # 单模型失灵隔离
            log.warning("模型 %s 概率序列计算失败，该模型本次按缺失处理：%r", label, e)
            return np.full(n, np.nan)

    rp = _safe(rule_probs, "rule")
    mp = _safe(momentum_probs, "momentum")
    zp = _safe(meanrev_probs, "meanrev")
    lp = logreg_probs if logreg_probs is not None else np.full(n, np.nan)
    ep = ensemble_from_parts(rp, lp, mp, zp)
    return pd.DataFrame({"rule": rp, "logreg": lp, "momentum": mp,
                         "meanrev": zp, "ensemble": ep}, index=dfi.index)


def _dir_of_score(score: float) -> int:
    return 1 if score >= 60 else (-1 if score <= 40 else 0)


def _reasons(model_id: str, dfi: pd.DataFrame, prob: float) -> list[str]:
    c = float(dfi["close"].iloc[-1])
    r20 = float(c / float(dfi["close"].iloc[-21]) - 1) if len(dfi) > 21 else 0.0
    r60 = float(c / float(dfi["close"].iloc[-61]) - 1) if len(dfi) > 61 else r20
    rsi = float(dfi["rsi"].iloc[-1])
    bp = float(dfi["boll_pos"].iloc[-1])
    ma20, ma60 = float(dfi["ma20"].iloc[-1]), float(dfi["ma60"].iloc[-1])
    if model_id == "momentum":
        trend = "多头排列" if c > ma20 > ma60 else "空头排列" if c < ma20 < ma60 else "均线交织"
        return [f"20日涨跌 {r20*100:+.1f}%、60日 {r60*100:+.1f}%，趋势{('向上' if r60>0 else '向下')}",
                f"价格 {c:.2f} 相对 MA20 {ma20:.2f}/MA60 {ma60:.2f} 呈{trend}",
                f"模型 20 日上涨概率 {prob*100:.0f}%"]
    if model_id == "meanrev":
        z = (c - ma60) / max(float(dfi['close'].rolling(60).std().iloc[-1]), 1e-9)
        zone = "超卖" if rsi <= 35 else "超买" if rsi >= 65 else "中性区"
        return [f"RSI {rsi:.0f}（{zone}）、布林位置 {bp*100:.0f}%",
                f"价格相对 MA60 的 z-score {z:+.2f}，偏离越极端回归概率越大",
                f"模型 20 日上涨概率 {prob*100:.0f}%"]
    if model_id == "logreg":
        return [f"逻辑回归基于 8 因子滚动训练给出 20 日上涨概率 {prob*100:.0f}%",
                f"当前技术状态：RSI {rsi:.0f}、20日涨跌 {r20*100:+.1f}%"]
    if model_id == "nn":
        return [f"两层隐藏层神经网络（ReLU+Adam+早停）基于 8 因子滚动训练，20 日上涨概率 {prob*100:.0f}%",
                f"捕捉因子间非线性交互；当前 RSI {rsi:.0f}、20日 {r20*100:+.1f}%，样本不足时自动缺失"]
    if model_id == "ensemble":
        return [f"四模型等权共识 20 日上涨概率 {prob*100:.0f}%",
                f"近期 20日 {r20*100:+.1f}%、RSI {rsi:.0f}，多模型投票降低单一模型失效风险"]
    return [f"规则综合分对应上涨概率 {prob*100:.0f}%",
            f"RSI {rsi:.0f}、20日 {r20*100:+.1f}%、布林位置 {bp*100:.0f}%"]


def last_base_probs(dfi: pd.DataFrame) -> dict:
    """与组合无关的内置单模型末点概率，供全组合共享。"""
    def _last_prob(fn, label):
        try:
            arr = fn(dfi)
            v = float(np.asarray(arr)[-1])
            return v if np.isfinite(v) else np.nan
        except Exception as e:
            log.warning("模型 %s 当下概率计算失败，按缺失处理：%r", label, e)
            return np.nan

    return {"rule": _last_prob(rule_probs, "rule"),
            "momentum": _last_prob(momentum_probs, "momentum"),
            "meanrev": _last_prob(meanrev_probs, "meanrev")}


def predict_models(dfi: pd.DataFrame, logreg_prob20: float | None = None,
                   nn_prob20: float | None = None, model_ids=None,
                   plugin_last=None, *, base_probs=None) -> dict:
    """当下时点各模型预测：{model_id: {prob,score,rating,direction,reasons}}。

    model_ids：本次参与的模型（scope=enabled 启用集 / all 模型池全集，含插件）；
               None 时退回内置 ORDER（向后兼容），只输出该集合内当下可用的模型。
    plugin_last：{plugin_id: {"prob":float,"name":str}}，由调用方经注册中心加载第三方
                 vector 插件 entry 后传入（本模块不反向依赖注册中心，避免循环导入）。
    逐模型独立计算并容错：任一模型（含理由文案）出错只跳过该模型，其余照常返回；
    ensemble 仅基于"本次集合内"的可用部件等权（自动跳过缺失部件；nn 不并入），
    集合为默认六模型时结果与历史版本完全一致。
    """
    if model_ids is None:
        ids = list(ORDER)
    else:
        ids = list(model_ids)
    probs = last_base_probs(dfi) if base_probs is None else dict(base_probs)
    probs["logreg"] = (float(logreg_prob20)
                       if logreg_prob20 is not None and np.isfinite(float(logreg_prob20))
                       else np.nan)
    probs["nn"] = (float(nn_prob20)
                   if nn_prob20 is not None and np.isfinite(float(nn_prob20))
                   else np.nan)
    # 第三方 vector 插件当下概率
    for mid, info in (plugin_last or {}).items():
        if mid not in ids:
            continue
        pv = info.get("prob") if isinstance(info, dict) else info
        try:
            pv = float(pv)
            if np.isfinite(pv):
                probs[mid] = pv
        except (TypeError, ValueError):
            pass
    # 集成：仅取本次集合内、当下有限的内置部件（nn 不并入）等权平均。
    # 当下为单时点，直接对有限部件取均值（与 ensemble_from_parts 单时点结果一致）；
    # 回测面板仍用 ensemble_from_parts 处理整段与缺失部件。
    part_ids = [k for k in ENSEMBLE_PARTS if k in ids]
    parts = [probs[k] for k in part_ids
             if isinstance(probs.get(k), float) and np.isfinite(probs[k])]
    probs["ensemble"] = float(np.mean(parts)) if parts else np.nan

    out = {}
    for mid in ids:
        if mid == "logreg" and logreg_prob20 is None:
            continue
        if mid == "nn" and nn_prob20 is None:
            continue
        prob = probs.get(mid, np.nan)
        if not np.isfinite(prob):
            continue
        score = round(prob * 100, 1)
        if mid in MODELS:
            try:
                reasons = _reasons(mid, dfi, prob)
            except Exception as e:
                log.warning("模型 %s 理由生成失败，使用通用文案：%r", mid, e)
                reasons = [f"{MODELS[mid]['name']} 20 日上涨概率 {prob*100:.0f}%"]
            name = MODELS[mid]["name"]
        else:
            meta = plugin_last.get(mid) if isinstance(plugin_last, dict) else None
            meta = meta if isinstance(meta, dict) else {}
            name = meta.get("name", mid)
            reasons = meta.get("reasons") or [f"{name} 20 日上涨概率 {prob*100:.0f}%"]
        out[mid] = {
            "model_id": mid,
            "prob20": round(prob, 4), "score": score,
            "rating": rating_of(score), "direction": _dir_of_score(score),
            "reasons": reasons,
            "model_name": name,
        }
    return out


def apply_model_to_prediction(pred: dict, model_preds: dict, active: str,
                              sent_score100: float, mcfg: dict,
                              snap: dict, cfg: dict | None = None) -> dict:
    """用选中模型覆盖主预测的关键字段（情绪仍按配置权重融合，目标价/止损随方向重算）。

    active == 'rule' 时主预测本就是规则+情绪融合版，仅补充模型标注，不改动数值。
    这样切换模型时报告模板不变、结论小幅改变。
    """
    pred["model_predictions"] = model_preds
    requested = active
    pred["active_model"] = active
    pred["active_model_name"] = MODELS.get(active, {}).get(
        "name", model_preds.get(active, {}).get("model_name", active))

    # rule 主评级本就是“规则+情绪融合”，数值不动，仅补标注
    if active == "rule" and "rule" in model_preds:
        return pred

    # 请求的模型本次不可用（数据不足/计算失败）：显式回退到可用模型并如实标注，
    # 绝不静默套用规则却仍标注成请求的模型（避免“标记与实际不符”的数据异常回馈）
    if active not in model_preds:
        for fb in ("ensemble", "rule"):
            if fb in model_preds:
                break
        else:
            fb = next(iter(model_preds), None)
        req_name = MODELS.get(requested, {}).get("name", requested)
        if fb is None:
            # 全部模型都不可用时：保留 predictor 的规则主评级，明确标注
            pred["active_model"] = "rule"
            pred["model_unavailable"] = requested
            pred["view"] = (f"【{req_name} 本次数据不足无法计算，已使用规则主评级】"
                            + pred.get("view", ""))
            return pred
        pred["model_fallback"] = {"requested": requested, "fallback": fb}
        fb_name = MODELS.get(fb, {}).get("name", fb)
        log.warning("请求模型 %s 本次不可用，%s 回退到 %s", requested, requested, fb)
        pred["view"] = (f"【{req_name} 本次数据不足，已回退使用{fb_name}】"
                        + pred.get("view", ""))
        active = fb

    mp = model_preds[active]
    pred["active_model"] = active
    pred["active_model_name"] = MODELS.get(active, {}).get("name", active)
    tw = mcfg.get("technical_weight", 0.7)
    sw = mcfg.get("sentiment_weight", 0.3)
    fused_base = round(mp["score"] * tw + float(sent_score100) * sw, 1)
    # 新闻修正按「该模型自身技术立场」重算护栏：before/after 同模型口径，技术与新闻强对立时减半
    sagg = pred.get("sentiment_agg") or {}
    news_adj, adj_note = news_adjustment(sagg, float(mp["score"]))
    fused = round(max(0.0, min(100.0, fused_base + news_adj)), 1)
    rating_before_news = rating_of(fused_base)
    prob = mp["prob20"]
    rating = rating_of(fused)
    d = 1 if fused >= 55 else (-1 if fused <= 45 else (mp["direction"] or 1))

    close = float(snap["close"])
    atr = snap.get("atr") or 0.02 * close
    kt, ks = mcfg["target_atr_multiple"], mcfg["stop_atr_multiple"]
    if d >= 0:
        target, stop = close + kt * atr, close - ks * atr
    else:
        target, stop = close - kt * atr, close + ks * atr
    rr = abs(target - close) / abs(close - stop) if close != stop else None
    # E1：扣一次往返成本后的净盈亏比
    from . import trading_cost as _tcn2
    _cp2 = close * (float(_tcn2.round_trip_bps(cfg or {}, pred["symbol"])) * _tcn2.BP)
    _nw2 = abs(target - close) - _cp2
    _nl2 = abs(close - stop) + _cp2
    rr_net2 = (_nw2 / _nl2) if _nl2 > 0 else None

    conv_model = abs(prob - 0.5) * 2
    conv_fused = abs(fused - 50) / 50
    conf = round(max(0.08, min(0.95, 0.6 * conv_model + 0.4 * conv_fused)), 2)

    pred.update({
        "total_score": fused, "rating": rating,
        "total_before_news": fused_base, "rating_before_news": rating_before_news,
        "news_adjustment": news_adj, "news_adj_note": adj_note,
        "direction": "看多" if d > 0 else "看空",
        "ml_prob_20d": prob, "confidence": conf,
        "confidence_label": "高" if conf >= 0.66 else "中" if conf >= 0.4 else "低",
        "target_price": round(target, 2), "stop_price": round(stop, 2),
        "risk_reward": round(rr, 2) if rr else None,
        "risk_reward_net": (round(rr_net2, 2) if rr_net2 is not None and rr_net2 > 0 else None),
        "upside_pct": round((target - close) / close, 4),
        "downside_pct": round((stop - close) / close, 4),
    })
    _mname = MODELS[active]["name"] if active in MODELS else mp.get("model_name", active)
    _mstyle = MODELS[active]["style"] if active in MODELS else mp.get("style", "第三方插件模型")
    head = (f"【当前模型：{_mname}｜{_mstyle}】"
            + "；".join(mp.get("reasons") or [f"{_mname} 20 日上涨概率 {mp.get('prob20', 0)*100:.0f}%"]) + "。")
    pred["view"] = head + pred.get("view", "")
    return pred

# ---------------------------------------------------------------- best 选用可信度联动
# best 模式下把 backtest.pick_confidence 的四级可信度接入“主评级融合视角”：
# 不翻转模型方向，只按可信度给置信度封顶；对“疑似运气冠军”且方向概率不坚定者，
# 评级向中性保守收档一档并透明标注。各模型独立视角（model_predictions）的原始值绝不修改。
PICK_TIER_META = {
    "robust":    {"name": "稳健实证",   "badge": "✅", "color": "#0f7b4f", "conf_cap": None},
    "caution":   {"name": "待确认",     "badge": "⚠️", "color": "#b8860b", "conf_cap": 0.65},
    "lucky":     {"name": "疑似运气冠军", "badge": "🚨", "color": "#c0392b", "conf_cap": 0.39},
    "consensus": {"name": "派生集成·待验证", "badge": "🔀", "color": "#1a5fb4", "conf_cap": 0.65},
}
# 弱信号时评级向中性收一档（强烈看多→看多、看多→中性、看空→中性、强烈看空→看空）
_RATING_TOWARD_NEUTRAL = {
    "强烈看多": "看多", "看多": "中性", "中性": "中性",
    "看空": "中性", "强烈看空": "看空"}


def apply_pick_confidence(pred: dict, conf: dict | None) -> dict:
    """把 best 选用可信度量化结果作用于主评级 pred；conf 为空则不调整。"""
    if not isinstance(conf, dict) or not conf.get("tier"):
        pred["pick_conf"] = None
        return pred
    tier = conf.get("tier")
    meta = PICK_TIER_META.get(tier, PICK_TIER_META["caution"])

    def g(k):
        return conf.get(f"chosen_{k}")

    pc = {
        "tier": tier, "tier_name": meta["name"], "badge": meta["badge"], "color": meta["color"],
        "label": conf.get("label", ""), "M": conf.get("M"),
        "chosen": conf.get("chosen"), "decay": g("decay"), "hit3y": g("hit"), "n3y": g("n"),
        "recent": g("recent"), "recent_n": g("recent_n"), "base": conf.get("base"),
        "edge": g("edge"), "p_adj": g("p_adj"), "wilson_lo": g("lo"), "inflate": g("inflate"),
        "shielded": bool(conf.get("shielded")),
        "raw_champ": conf.get("raw_champ"), "raw_decay": conf.get("raw_decay"),
    }
    rating_before, conf_before = pred.get("rating"), pred.get("confidence")
    prob = pred.get("ml_prob_20d")
    notes = []

    cap = meta["conf_cap"]
    if cap is not None and isinstance(pred.get("confidence"), (int, float)):
        pred["confidence"] = min(pred["confidence"], cap)

    if tier == "lucky":
        weak = (prob is None) or abs(float(prob) - 0.5) < 0.15
        infl = pc["inflate"] if isinstance(pc["inflate"], (int, float)) else 0.0
        if weak and rating_before in _RATING_TOWARD_NEUTRAL:
            new_rating = _RATING_TOWARD_NEUTRAL[rating_before]
            if new_rating != rating_before:
                pred["rating"] = new_rating
                pred["direction"] = "中性"
                ptxt = f"{float(prob):.0%}" if prob is not None else "—"
                notes.append(
                    f"该模型本轮领先未通过 Bonferroni 多重比较校正（p_adj={pc['p_adj']}），"
                    f"且 20 日方向概率 {ptxt} 不坚定，评级由「{rating_before}」保守收档为"
                    f"「{new_rating}」、方向暂置中性，待后续样本确认。")
            else:
                notes.append("领先不显著且方向不坚定，维持中性、不加仓。")
        else:
            notes.append(
                f"该模型虽领先，但未通过 Bonferroni 校正（p_adj={pc['p_adj']}，"
                f"多模型比较期望虚高约 {infl*100:.1f}pp）；方向信号维持，但置信度强制降为"
                f"「低·选模存疑」，建议降仓/等待确认。")
        pred["confidence_label"] = "低·选模存疑"
    elif tier == "caution":
        base_lab = "中" if (pred.get("confidence") or 0) >= 0.4 else "低"
        pred["confidence_label"] = base_lab + "·待确认"
        notes.append("历史表现仅供参考；样本可能不足且20日标签重叠，未取得时间依赖检验证据，置信度封顶「中」。")
    elif tier == "robust":
        edge = pc["edge"] if isinstance(pc["edge"], (int, float)) else 0.0
        notes.append(
            f"实证专长：超额 edge {edge*100:+.1f}pp、Bonferroni p_adj={pc['p_adj']} 显著、"
            f"近期不失效，选模可信度高。")
    else:  # consensus
        notes.append("采用派生集成；成员及共识信息存在重复，平均不等于独立证据，也未证明更高预测正确率。")

    if pc["shielded"] and pc["raw_champ"]:
        rc = pc["raw_champ"]
        rd = pc["raw_decay"]
        rdtxt = f"{rd*100:.0f}%" if isinstance(rd, (int, float)) else "—"
        try:
            from . import model_registry as _regm
            rname = (_regm.spec(rc) or {}).get("name", rc)
        except Exception:
            rname = (MODELS.get(rc, {}) or {}).get("name", rc)
        notes.append(f"裸衰减冠军「{rname}」（{rdtxt}）未过集成安全垫，已由集成投票替代。")

    if tier not in ("lucky", "caution"):
        c = pred.get("confidence")
        pred["confidence_label"] = "高" if (c or 0) >= 0.66 else ("中" if (c or 0) >= 0.4 else "低")

    pred["rating_before_conf"] = rating_before
    pred["conf_before"] = conf_before
    pred["conf_adj_note"] = " ".join(notes)
    pred["pick_conf"] = pc
    pred["view"] = f"【选用可信度 {meta['badge']}{meta['name']}】" + pred.get("view", "")
    return pred

