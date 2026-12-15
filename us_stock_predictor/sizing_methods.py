# -*- coding: utf-8 -*-
"""仓控模型（仓位规则）注册表 —— 与"预测模型"分开、可插拔扩展。

一个仓控模型回答的问题：在 best 预测模型给出方向/概率后，**这只股该投多少仓位**
（多正 / 空负 / 0）。未来新增方法只需写一个函数并 @register，回验与对比表自动纳入，
无需改 pipeline / 报告骨架。

方法函数签名：fn(ctx) -> float（目标仓位 f）
ctx = {
  "sym": str, "D": int(+1/0/-1), "P": float(0~1, 未来20日上涨概率),
  "r_long":  np.ndarray,  # 历史多头信号净收益（fwd20−0.002，dir=+1 时）
  "r_short": np.ndarray,  # 历史空头信号净收益（−fwd20−0.005，dir=−1 时）
  "step_hist": np.ndarray,  # 截至当周的周度实际收益 step_ret（算波动率用）
  "mean_p":  float,        # 当日全模型技术共识平均上涨概率（排除 best 自身；kelly_conf 同向门用）
  "cfg": dict,
}
# 方向坚定度 conv 不在 ctx 传入，由 D/P 现算：conv=|方向概率−0.5|×2（多空对称，恒等于|P−0.5|×2）。
仅依赖 numpy；零联网、零写入。
"""
from __future__ import annotations
import numpy as np
from .kelly_sizing import _shrink_pb

# 组合层统一约束（单股封顶在各方法内；板块/总仓折减在 sizing_daily 统一）
LONG_COST, SHORT_COST = 0.002, 0.005
CONF_MIN, EDGE_DIV = 0.55, 0.30
FRAC_KELLY = 0.25
KELLY_STOCK_CAP, KELLY_SHORT_CAP = 0.10, 0.05
TV_STOCK_CAP, TV_SHORT_CAP = 0.15, 0.08
TV_TARGET = 0.10          # 目标年化波动 10%
TV_MIN_W = 12             # 至少12个周收益才估波动
# 置信度综合凯利模型（第三个方法；在分数凯利上 copy 改造，用纯技术“方向坚定度 conv”把关、不含新闻）
KELLY_HIGH_FRAC = 0.50    # 半凯利（比分数凯利 FRAC_KELLY=0.25 分数更大、更足）
CONF_MID_GATE = 0.40      # 方向坚定度门槛：conv=|方向概率−0.5|×2 ≥0.40（方向概率≥70%）。
                          # 注意：conv 是纯技术概率坚定度，≠主报告含新闻的综合“置信度”，两者仅门限数值巧合相同。
# 置信度综合凯利模型 2/3（v8.9.23 新增）：逻辑完全同 kelly_conf，仅放宽“多头单股上限”
KELLY2_STOCK_CAP, KELLY3_STOCK_CAP = 0.15, 0.20   # 模型2=15%、模型3=20%（空头仍用 KELLY_SHORT_CAP=5%）
# 置信度综合凯利模型 4/5（v8.9.24 新增）：逻辑完全同 kelly_conf，仅放宽“多头单股上限”
KELLY4_STOCK_CAP, KELLY5_STOCK_CAP = 0.25, 0.30   # 模型4=25%、模型5=30%（空头仍用 KELLY_SHORT_CAP=5%）

SIZING_METHODS: dict[str, dict] = {}


def register(sid: str, name: str, desc: str, *, base_method=None, portfolio_method=False):
    def deco(fn):
        SIZING_METHODS[sid] = {"id": sid, "name": name, "desc": desc, "fn": fn}
        if base_method is not None:
            SIZING_METHODS[sid]["base_method"] = base_method
        if portfolio_method:
            SIZING_METHODS[sid]["portfolio_method"] = True
        return fn
    return deco


def _long_edge(P: float) -> float:
    return max(0.0, min((P-0.5)/EDGE_DIV, 1.0))


def _short_edge(P: float) -> float:
    return max(0.0, min(((1-P)-0.5)/EDGE_DIV, 1.0))


@register("kelly_frac", "分数凯利模型",
          "由历史胜率 p 与盈亏比 b 算凯利公式 f*=(b·p−q)/b、只取正、×1/4，"
          "再过当前方向/置信度门；以胜率/赔率驱动。")
def kelly_frac(c: dict) -> float:
    D, P = c["D"], c["P"]
    if D > 0 and P >= CONF_MIN:
        p, b, n = _shrink_pb(c["r_long"])
        if n >= c.get("min_sig_n", 15) and b > 0:
            base = max((b*p-(1-p))/b, 0.0)*FRAC_KELLY
            return min(base*_long_edge(P), KELLY_STOCK_CAP)
    if D < 0 and (1-P) >= CONF_MIN:
        p, b, n = _shrink_pb(c["r_short"])
        if n >= c.get("min_sig_n", 15) and b > 0:
            base = max((b*p-(1-p))/b, 0.0)*FRAC_KELLY
            return -min(base*_short_edge(P), KELLY_SHORT_CAP)
    return 0.0


@register("target_vol", "目标波动率模型",
          "f=目标年化波动10%/该资产实际年化波动（波动越大仓位越小）、封顶，"
          "方向跟随 best；不看胜率赔率，纯风险驱动。")
def target_vol(c: dict) -> float:
    D, P = c["D"], c["P"]
    sh = c["step_hist"]
    sh = sh[~np.isnan(sh)]
    ppy = c.get("ppy", 52)              # 每年周期数：周度52 / 日度252
    if len(sh) < c.get("min_vol_n", TV_MIN_W):
        return 0.0
    vol_ann = np.std(sh, ddof=1)*np.sqrt(ppy)
    if vol_ann <= 0:
        return 0.0
    f = min(TV_TARGET/vol_ann, TV_STOCK_CAP)
    if D > 0 and P >= CONF_MIN:
        return f*_long_edge(P)
    if D < 0 and (1-P) >= CONF_MIN:
        return -min(f, TV_SHORT_CAP)*_short_edge(P)
    return 0.0


@register("kelly_conf", "置信度综合凯利模型",
          "在分数凯利上改造，用纯技术【方向坚定度】把关、不含新闻（与主报告含新闻的综合"
          "“置信度”不是同一个量）：①方向坚定度 conv=|方向概率−0.5|×2≥0.40（即方向概率≥70%）；"
          "②全模型技术共识 mean_p 必须与 best 同向（多须>0.5 / 空须<0.5），把“单模型冒尖、"
          "共识不支持”的疑似运气冠军挡在门外；③凯利分数由1/4提高到1/2（半凯利），仓位随 conv "
          "连续放大，单股封顶（多10%/空5%）。")
def kelly_conf(c: dict) -> float:
    D, P = c["D"], c["P"]
    if D == 0:
        return 0.0
    mp = float(c.get("mean_p", 0.5))
    # 技术共识须与 best 方向严格同向（排除单模型随机冒尖的 lucky）
    if D > 0 and not (mp > 0.5):
        return 0.0
    if D < 0 and not (mp < 0.5):
        return 0.0
    q = P if D > 0 else (1.0 - P)
    conv = abs(q - 0.5) * 2.0
    if conv < CONF_MID_GATE:
        return 0.0
    r = c["r_long"] if D > 0 else c["r_short"]
    p, b, n = _shrink_pb(r)
    if n >= c.get("min_sig_n", 15) and b > 0:
        base = max((b*p-(1-p))/b, 0.0)*KELLY_HIGH_FRAC
        mult = min(conv, 1.0)
        if D > 0:
            return min(base*mult, KELLY_STOCK_CAP)
        return -min(base*mult, KELLY_SHORT_CAP)
    return 0.0


@register("kelly_conf2", "置信度综合凯利模型2",
          "与置信度综合凯利模型完全相同（纯技术方向坚定度 conv≥0.40、全模型技术共识 mean_p 同向、"
          "半凯利、不含新闻），唯一区别：多头单股上限由 10% 放宽到 15%；空头仍封顶 5%。")
def kelly_conf2(c: dict) -> float:
    D, P = c["D"], c["P"]
    if D == 0:
        return 0.0
    mp = float(c.get("mean_p", 0.5))
    if D > 0 and not (mp > 0.5):
        return 0.0
    if D < 0 and not (mp < 0.5):
        return 0.0
    q = P if D > 0 else (1.0 - P)
    conv = abs(q - 0.5) * 2.0
    if conv < CONF_MID_GATE:
        return 0.0
    r = c["r_long"] if D > 0 else c["r_short"]
    p, b, n = _shrink_pb(r)
    if n >= c.get("min_sig_n", 15) and b > 0:
        base = max((b*p-(1-p))/b, 0.0)*KELLY_HIGH_FRAC
        mult = min(conv, 1.0)
        if D > 0:
            return min(base*mult, KELLY2_STOCK_CAP)
        return -min(base*mult, KELLY_SHORT_CAP)
    return 0.0


@register("kelly_conf3", "置信度综合凯利模型3",
          "与置信度综合凯利模型完全相同（纯技术方向坚定度 conv≥0.40、全模型技术共识 mean_p 同向、"
          "半凯利、不含新闻），唯一区别：多头单股上限由 10% 放宽到 20%；空头仍封顶 5%。")
def kelly_conf3(c: dict) -> float:
    D, P = c["D"], c["P"]
    if D == 0:
        return 0.0
    mp = float(c.get("mean_p", 0.5))
    if D > 0 and not (mp > 0.5):
        return 0.0
    if D < 0 and not (mp < 0.5):
        return 0.0
    q = P if D > 0 else (1.0 - P)
    conv = abs(q - 0.5) * 2.0
    if conv < CONF_MID_GATE:
        return 0.0
    r = c["r_long"] if D > 0 else c["r_short"]
    p, b, n = _shrink_pb(r)
    if n >= c.get("min_sig_n", 15) and b > 0:
        base = max((b*p-(1-p))/b, 0.0)*KELLY_HIGH_FRAC
        mult = min(conv, 1.0)
        if D > 0:
            return min(base*mult, KELLY3_STOCK_CAP)
        return -min(base*mult, KELLY_SHORT_CAP)
    return 0.0

@register("kelly_conf4", "置信度综合凯利模型4",
          "与置信度综合凯利模型完全相同（纯技术方向坚定度 conv≥0.40、全模型技术共识 mean_p 同向、"
          "半凯利、不含新闻），唯一区别：多头单股上限由 10% 放宽到 25%；空头仍封顶 5%。")
def kelly_conf4(c: dict) -> float:
    D, P = c["D"], c["P"]
    if D == 0:
        return 0.0
    mp = float(c.get("mean_p", 0.5))
    if D > 0 and not (mp > 0.5):
        return 0.0
    if D < 0 and not (mp < 0.5):
        return 0.0
    q = P if D > 0 else (1.0 - P)
    conv = abs(q - 0.5) * 2.0
    if conv < CONF_MID_GATE:
        return 0.0
    r = c["r_long"] if D > 0 else c["r_short"]
    p, b, n = _shrink_pb(r)
    if n >= c.get("min_sig_n", 15) and b > 0:
        base = max((b*p-(1-p))/b, 0.0)*KELLY_HIGH_FRAC
        mult = min(conv, 1.0)
        if D > 0:
            return min(base*mult, KELLY4_STOCK_CAP)
        return -min(base*mult, KELLY_SHORT_CAP)
    return 0.0
@register("kelly_conf5", "置信度综合凯利模型5",
          "与置信度综合凯利模型完全相同（纯技术方向坚定度 conv≥0.40、全模型技术共识 mean_p 同向、"
          "半凯利、不含新闻），唯一区别：多头单股上限由 10% 放宽到 30%；空头仍封顶 5%。")
def kelly_conf5(c: dict) -> float:
    D, P = c["D"], c["P"]
    if D == 0:
        return 0.0
    mp = float(c.get("mean_p", 0.5))
    if D > 0 and not (mp > 0.5):
        return 0.0
    if D < 0 and not (mp < 0.5):
        return 0.0
    q = P if D > 0 else (1.0 - P)
    conv = abs(q - 0.5) * 2.0
    if conv < CONF_MID_GATE:
        return 0.0
    r = c["r_long"] if D > 0 else c["r_short"]
    p, b, n = _shrink_pb(r)
    if n >= c.get("min_sig_n", 15) and b > 0:
        base = max((b*p-(1-p))/b, 0.0)*KELLY_HIGH_FRAC
        mult = min(conv, 1.0)
        if D > 0:
            return min(base*mult, KELLY5_STOCK_CAP)
        return -min(base*mult, KELLY_SHORT_CAP)
    return 0.0

register("kelly_conf6", "置信度综合凯利模型6",
         "研究模型。按信号日的实际持仓判断是否调仓，同向变化达到 3.5 个百分点才更新。"
         "开仓、退出、翻向和超限修正优先，新开空单需连续 3 日确认。",
         base_method="kelly_conf5")(kelly_conf5)
register("kelly_conf7", "置信度综合凯利模型7",
         "研究模型。模型5目标短暂归零且 best 方向仍与旧仓同向时，最多缓冲 1 日。"
         "同向微调小于 1 个百分点时沿用旧目标，新开空单需连续 3 日确认。",
         base_method="kelly_conf5")(kelly_conf5)


@register("risk_budget8", "分组预算共同风险模型8",
          "研究候选，仅做多。用已兑现的次日成交20日净收益作简易估计，先形成各资产组预算；"
          "组内所有有数据的标的均可参与，按过去63日波动与共同涨跌重新分配。"
          "不采用best方向/70%置信门，也不继承模型5目标；因此可能买入best看空的标的。"
          "单票30%、原资产组40%、总多头70%目标上限，余额现金；不是新增11板块约束。"
          "小样本及共同下跌可能使历史降风险效果失效。", portfolio_method=True)
def risk_budget8(context):
    raise ValueError("模型8需通过组合级日度入口计算，不能按单票调用")


def method_ids() -> list[str]:
    return list(SIZING_METHODS.keys())


def default_method() -> str:
    """默认主仓控模型：置信度综合凯利模型5（kelly_conf5，多头单股上限 30%）。

    2026-11-16 使用方指定：后续默认主模型由 kelly_frac 改为 kelly_conf5。
    同系 kelly_conf~conf5 代码完全同构，只差多头单股封顶（10/15/20/25/30）；
    kelly_conf5 额外要求方向坚定度 conv≥0.40 与全模型技术共识同向。
    """
    return "kelly_conf5"
