"""交易成本（E1 / v8.1.8）：按资产分档 + 事件驱动换手扣费。

口径（经《最终交接审批单》Part B 拍板）：
- currency=bp（1bp=0.01%），tiers 内数值为单程（side=one_way），往返 = 2×单程；
- 事件驱动：逐检验点比较“本步目标方向 d_t”与“上一步实际持仓 d_{t-1}”（初始 d_0=0）：
    0 → ±1（开仓）/ ±1 → 0（平仓）：扣半个往返（=单程）；
    +1 ↔ −1（反手）：扣 1 个完整往返（=平+开，不是 2 次往返）；
    d_t = d_{t-1}（继续同向）：不扣；空仓中间步不扣；
- 无脑做多 bh：只在起点买入一次（扣半个往返），期末仍持有、不强制平仓；
- 期末不强制平仓：浮盈的平仓成本不计，回测约偏乐观半个往返（页面注明）。

本模块只依赖 numpy，离线可测；资金曲线口径与 backtest 明细逐点对齐：
检验点 t 调仓扣成本后，持有到下一检验点 t+1，获得 dir_t * step_ret_t。
"""
from __future__ import annotations

import numpy as np

BP = 1e-4   # 1 bp = 0.01%（成交额比例）

DEFAULT_TIER = "stock"


def tier_of(cfg: dict, symbol: str) -> str:
    """返回 symbol 所属成本档；未在 symbol_tier 登记的默认按 stock。"""
    tc = cfg.get("trading_cost") or {}
    t = (tc.get("symbol_tier") or {}).get(str(symbol).upper())
    return t if t in (tc.get("tiers") or {}) else DEFAULT_TIER


def one_way_bps(cfg: dict, symbol: str) -> float:
    """单程成本（bp）= commission + spread + slippage + impact。"""
    tc = cfg.get("trading_cost") or {}
    spec = (tc.get("tiers") or {}).get(tier_of(cfg, symbol)) or {}
    return float(sum(spec.get(k, 0) for k in ("commission", "spread", "slippage", "impact")))


def round_trip_bps(cfg: dict, symbol: str) -> float:
    """完整往返成本（bp）= 2×单程。"""
    return 2.0 * one_way_bps(cfg, symbol)


def cost_fingerprint(cfg: dict, symbol: str) -> dict:
    """成本口径指纹（档 + 单程 bp）；纳入回测缓存键，改成本后自动失效（B5-a）。"""
    return {"tier": tier_of(cfg, symbol),
            "one_way_bps": round(one_way_bps(cfg, symbol), 4)}


def _change_bps(prev: int, new: int, half_bp: float, full_bp: float) -> tuple[float, int]:
    """本次持仓变化的成本 bp 与“半程数”（开/平=1，反手=2，不变=0）。"""
    if new == prev:
        return 0.0, 0
    if prev == 0 or new == 0:
        return half_bp, 1       # 开仓 / 平仓：半个往返
    return full_bp, 2           # 反手：1 个完整往返


def simulate(directions, step_rets, cfg: dict, symbol: str) -> dict:
    """事件驱动扣费 + 毛收益 → 净/毛资金曲线。

    参数
    - directions：长度 m 的目标方向序列（检验点 t=0..m-1，值 1/-1/0）；
    - step_rets：长度 m，step_rets[t] = 检验点 t → t+1 的收益率（毛；最后一点为 NaN）。

    返回
    - net / gross：逐检验点净/毛资金（在该点调仓并持有到下一检验点后的口径；起点为 1.0）；
    - turnover_events：调仓动作数（开/平/反手各计 1）；
    - turnover_half：半程数（开/平=1，反手=2）；
    - total_cost_bps：累计成本 bp；net_return / gross_return：期末净/毛总收益。
    """
    d = np.asarray(directions, int)
    sr = np.asarray(step_rets, float)
    m = len(d)
    half = one_way_bps(cfg, symbol)
    full = 2.0 * half

    net = np.ones(m, float)
    gross = np.ones(m, float)
    cn = cg = 1.0
    prev = 0
    turnover_events = 0
    turnover_half = 0
    total_cost_bps = 0.0

    for t in range(m):
        new = int(d[t])
        cb, he = _change_bps(prev, new, half, full)
        if cb > 0:
            cn *= 1.0 - cb * BP
            total_cost_bps += cb
            turnover_events += 1
            turnover_half += he
        prev = new
        # 持有检验点 t → t+1（毛收益；最后一点无下一检验点，期末不强制平仓）
        if t < m and not np.isnan(sr[t]):
            gain = 1.0 + new * float(sr[t])
            cn *= gain
            cg *= gain
        net[t] = cn
        gross[t] = cg

    return {
        "net": net, "gross": gross,
        "turnover_events": turnover_events,
        "turnover_half": turnover_half,
        "total_cost_bps": round(total_cost_bps, 2),
        "net_return": round(cn - 1.0, 4),
        "gross_return": round(cg - 1.0, 4),
        "one_way_bps": round(half, 2),
        "round_trip_bps": round(full, 2),
    }
