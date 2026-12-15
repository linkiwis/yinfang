"""模型信用分（credit score）：v7.0 起为双成分合成。

成分一 · 能力分 capability（先验，来自严格 walk-forward 样本外回测，回测/重训后立即可得）：
  - 全池方向命中率做贝叶斯收缩（先验 50%、强度 PRIOR_K，小样本不吹高）；
  - 相对"无脑做多"基准 base_up_rate 给超额分（跑不赢基准就低于 50，如实反映）；
  - ML 模型再按 logloss/Brier 校准做小幅加减（过度自信扣分）；
  - 有效样本 < CAP_MIN_N 不给能力分（"样本不足"），落 data/credit/capability.json。

成分二 · 实盘分 live（后验，来自 live_tracker 已兑现的真实预测）：
  - 贝叶斯收缩命中率；少于 MIN_SAMPLES 个已验证样本不评等级（"积累中"）。

合成 total（实盘逐步证伪/证实回测）：
  w_live = n_live/(n_live+K)；total = w_live·live + (1−w_live)·capability。
  冷启动（无实盘）total=能力分并标"待实盘验证"；实盘越多权重越高，旧模型不适应新行情会被拉低。

每 score_interval_days 天（默认 1＝每自然日，跟随报告刷新；同日多次运行不重复记）自动评一次，快照落 data/credit/credit_history.csv（v7.0 扩展列，
旧表缺列自动补齐，score 列存合成总分），累积成信用分随日期变化曲线。无任何样本时不评分、不写快照。
"""
from __future__ import annotations

import json
import logging
import math
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATA_DIR
from .safeio import atomic_write_csv

log = logging.getLogger("credit_score")

CREDIT_DIR = DATA_DIR / "credit"
HISTORY_CSV = CREDIT_DIR / "credit_history.csv"
CAPABILITY_JSON = CREDIT_DIR / "capability.json"
CURRENT_CREDIT_JSON = CREDIT_DIR / "current_credit.json"  # 每次运行必刷新的当前合成信用分
# v7.0 列（向后兼容：读取旧表时缺列补空）
HIST_COLS = ["scored_at", "trade_date", "model_id", "capability", "live", "live_weight",
             "score", "level", "accuracy", "n_correct", "n_verified", "base_rate"]

PRIOR_P = 0.5      # 先验命中率：抛硬币
PRIOR_K = 4.0      # 先验强度（折合 4 个先验样本，样本少时向 50 收缩）
MIN_SAMPLES = 5    # 实盘少于此样本数，等级标注"待实盘验证"
CAP_MIN_N = 20     # 能力分最少有效方向样本（防 2/2=100% 小样本假象）
LIVE_BLEND_K = 20  # 实盘/能力分合成的迁移样本数（n_live=K 时各占 50%）

# 5日早警“短期战绩调整（STA）”——主周期/能力分仍主导，STA 仅小幅、及时拉动
# v8.0.8 起从第1次5日验证就连续计分（旧版硬门 n≥10 已取消，反馈不再拖约一个月）
STA_PRIOR_K = 8.0  # 短周期专用强收缩先验（比主收缩 PRIOR_K 强，短窗噪声大）
STA_GAIN_K  = 8.0  # 样本信任增益半速常数：gain=n/(n+K)，n 小影响弱、n 大才满幅
STA_CAP   = 3.0    # 短期调整满幅上下限（gain→1 时最多 ±3 分，不被短期噪声带偏）
STA_SCALE = 25.0   # 收缩命中率相对 0.5 的超额 → 分数的放大系数

# 能力分统一口径：所有模型都按"概率≥0.5 判多、<0.5 判空、NaN 不计"统计方向命中率，
# 保证模型池里不同模型的能力分可横向公平比较（不混用 0.5 与 0.6/0.4 两套阈值）。
BUILTIN_IDS = ["rule", "logreg", "nn", "momentum", "meanrev", "ensemble"]
_PROB_COL = {"logreg": "ml_prob", "nn": "nn_prob", "momentum": "mom_prob",
             "meanrev": "mr_prob", "ensemble": "ens_prob"}
CAP_RECENT_DATES = 60   # 能力分"近期命中率"取最近 60 个检验日（跨股票）

# ---- 单科尖子生（specialist）：识别"在某只/某类股票上显著扛柱子"的专家模型 ----
SPEC_MIN_N       = 40    # 单股最少有效样本（不足不评尖子，防小样本偶然）
SPEC_EDGE_FLOOR = 0.05   # 经济意义硬下限：收缩后超额不足 5 个百分点，样本再多也不评
SPEC_TIE         = 0.02  # 允许与该股冠军命中率相差 2 个点内并列尖子
SPEC_RECENT_MIN  = 20    # 单股近期命中率最少样本
SPEC_RECENT_GAP  = 0.05  # 近期命中率允许比基准低 5 个点（再低视为已失效，不评）
SPEC_CAP         = 8.0   # 单科加分上限（能力分最多 +8，避免偏科把整体很弱的模型捧太高）
# v7.2 连续层级 G=sqrt(E效应 * P证据)：E=sigmoid（e 次方平滑放大、消硬阈值悬崖），
# P=-log10(单侧p)（log 压缩，抑制大样本 z 膨胀封神）；统计显著 != 经济显著。
SPEC_KE          = 40.0  # sigmoid 斜率
SPEC_EDGE_MID    = 0.06  # sigmoid 中点：edge=6% 时效应层级 E=0.5
SPEC_P_CAP       = 2.0   # -log10(p)=2（单侧 p≈0.01）证据层级满分
SPEC_G_GOLD      = 0.62
SPEC_G_SILVER    = 0.50
SPEC_G_BRONZE    = 0.42
SPEC_B_SINGLE    = 0.75  # 仅 1 只尖子股的广度系数
SPEC_B_TWO       = 0.90  # 2 只跨领域尖子股的广度系数（同板块>=2 只评领域专家，广度=1.0）

TECH_SYMBOLS = {"AAPL","MSFT","NVDA","AMZN","GOOGL","META","TSLA","AMD","AVGO","NFLX"}
COUNTRY_ETF  = {"EWY","EWJ","EWG","EWU","FXI","KWEB","INDA","EWZ"}
SYM_NAME_CN  = {"AAPL":"苹果","MSFT":"微软","NVDA":"英伟达","AMZN":"亚马逊","GOOGL":"谷歌",
                "META":"Meta","TSLA":"特斯拉","AMD":"AMD","AVGO":"博通","NFLX":"奈飞",
                "SPY":"标普500","BTC":"BTC","BNO":"原油BNO","EWY":"韩国ETF","MUU":"MUU"}


def sym_name(sym: str) -> str:
    return SYM_NAME_CN.get(sym, sym)


def asset_class(sym: str) -> str:
    """粗粒度资产/板块分组，用于"领域专家"（同组 >=2 只都强才认定，抗单股偶然）。"""
    if sym == "BTC":
        return "加密货币"
    if sym == "BNO":
        return "商品能源"
    if sym in COUNTRY_ETF:
        return "海外市场ETF"
    if sym in TECH_SYMBOLS:
        return "美股科技"
    return "美股个股"


def _spec_g(edge: float, z: float) -> tuple[float, str | None]:
    """门内连续强度 G=sqrt(E效应层级 * P证据层级)，返回 (G, 金/银/铜/None)。

    E=sigmoid(KE*(edge-mid))：e 次方对超额平滑放大（中点 6%），消除"差 0.1 个点命运
    迥异"的硬阈值悬崖；P=-log10(单侧 p)/2：证据量的 log 压缩，z 随 sqrt(n) 增长时 P
    增长越来越慢，抑制大样本下微小优势被封成神。几何均值使任一维过低都拉低 G。"""
    e_lvl = 1.0 / (1.0 + math.exp(-SPEC_KE * (edge - SPEC_EDGE_MID)))
    p_one = 0.5 * (1.0 - math.erf(min(max(z, -6.0), 6.0) / math.sqrt(2.0)))
    p_lvl = min(1.0, max(0.0, -math.log10(max(p_one, 1e-6)) / SPEC_P_CAP))
    g = math.sqrt(e_lvl * p_lvl)
    if g >= SPEC_G_GOLD:
        tier = "金"
    elif g >= SPEC_G_SILVER:
        tier = "银"
    elif g >= SPEC_G_BRONZE:
        tier = "铜"
    else:
        tier = None
    return round(g, 3), tier


def _specialist_bonus(specs: list) -> tuple[float, list]:
    """把某模型的尖子单科列表（已按 G 降序）折算为加分与领域认定。
    强度取最强单科的连续强度 G；广度=单只 0.75、两只跨领域 0.90、
    同板块 >=2 只（领域专家）1.0；加分上限 SPEC_CAP。"""
    if not specs:
        return 0.0, []
    groups: dict[str, int] = {}
    for x in specs:
        groups[x["asset_class"]] = groups.get(x["asset_class"], 0) + 1
    domains = [c for c, k in groups.items() if k >= 2]
    g = float(specs[0].get("g", 0.0))
    k = len(specs)
    if domains:
        breadth = 1.0
    elif k == 1:
        breadth = SPEC_B_SINGLE
    elif k == 2:
        breadth = SPEC_B_TWO
    else:
        breadth = 1.0
    return round(SPEC_CAP * g * breadth, 1), domains


def _model_prob(det: pd.DataFrame, mid: str):
    """回测明细 det 中某模型的概率序列；rule 用 rule_score/100；插件约定列 {mid}_prob。"""
    if mid == "rule":
        if "rule_score" not in det.columns:
            return None
        return det["rule_score"].to_numpy(float) / 100.0
    col = _PROB_COL.get(mid, f"{mid}_prob")
    if col not in det.columns:
        return None
    return det[col].to_numpy(float)


def _level(score: float, n_verified: int, has_cap: bool) -> str:
    """按合成总分评级；实盘样本不足但有回测能力分时标注"待实盘验证"。"""
    if score is None:
        return "等待首批验证"
    suffix = ""
    if n_verified < MIN_SAMPLES:
        if not has_cap:
            return "积累中"
        suffix = "·待实盘验证"
    if score >= 62:
        return ("A 可信" + suffix)
    if score >= 55:
        return ("B 较好" + suffix)
    if score >= 50:
        return ("C 一般" + suffix)
    return ("D 偏弱" + suffix)


# ---------------------------------------------------------------- 能力分（回测先验）
def _aggregate_calibration(bt_all: dict) -> dict:
    """聚合各股 test_score（logloss/Brier），按样本数加权，仅 ML 模型有。"""
    acc: dict[str, list] = {}
    for r in (bt_all.get("symbols") or {}).values():
        for mid, ts in (r.get("test_score") or {}).items():
            if isinstance(ts, dict) and ts.get("n"):
                acc.setdefault(mid, []).append(ts)
    out = {}
    for mid, lst in acc.items():
        den = sum(t["n"] for t in lst)
        if den:
            out[mid] = {
                "n": int(den),
                "logloss": round(sum(t["logloss"] * t["n"] for t in lst) / den, 4),
                "brier": round(sum(t["brier"] * t["n"] for t in lst) / den, 4)}
    return out


def build_capability(bt_all: dict) -> dict:
    """从回测明细用统一 0.5 方向口径计算每个模型的能力分（纯计算，不落库）。

    能力分 = 核心分（收缩命中率相对无脑做多基准的超额 + ML 校准微调）
             + 单科尖子生加分（在某只/某类股票上经显著性检验的专长，封顶 SPEC_CAP）。
    所有模型统一"概率>=0.5 判多、<0.5 判空、NaN 不计"，同样本空间横向可比；
    有效样本 < CAP_MIN_N 不给核心分。返回每模型 score/core_score/加分/专长明细。
    """
    syms = (bt_all or {}).get("symbols") or {}
    h = int(((bt_all or {}).get("btcfg") or {}).get("main_horizon", 20))
    frames = [r["detail_df"] for r in syms.values()
              if isinstance(r, dict) and "detail_df" in r and "error" not in r]
    calib = _aggregate_calibration(bt_all)
    if not frames:
        return {}
    D = pd.concat(frames, ignore_index=True)
    fcol = f"fwd{h}"
    D = D.dropna(subset=[fcol])
    fwd = np.sign(D[fcol].to_numpy(float))
    base = float((D[fcol].to_numpy(float) > 0).mean())

    ids = list(BUILTIN_IDS)
    for c in D.columns:
        if str(c).endswith("_prob"):
            mid = str(c)[: -len("_prob")]
            if mid not in ids and mid not in ("ml", "nn", "mom", "mr", "ens"):
                ids.append(mid)

    dates = D["date"].astype(str)
    recent_dates = sorted(dates.unique())[-CAP_RECENT_DATES:]
    Dr = D[dates.isin(recent_dates)]
    fwd_r = np.sign(Dr[fcol].to_numpy(float))

    # ---- 单科尖子生：逐股统计每个模型的样本外命中率/超额/显著性/近期表现 ----
    spec_map: dict[str, list] = {mid: [] for mid in ids}
    for sym, r in syms.items():
        if not isinstance(r, dict) or "detail_df" not in r or "error" in r:
            continue
        det = r["detail_df"]
        if fcol not in det.columns:
            continue
        d0 = det.dropna(subset=[fcol])
        if d0.empty:
            continue
        f_s = np.sign(d0[fcol].to_numpy(float))
        base_s = float((d0[fcol].to_numpy(float) > 0).mean())
        dd = d0["date"].astype(str)
        rd = sorted(dd.unique())[-CAP_RECENT_DATES:]
        dR = d0[dd.isin(rd)]
        fR = np.sign(dR[fcol].to_numpy(float))
        fcol_raw = d0[fcol].to_numpy(float)
        fcol_r_raw = dR[fcol].to_numpy(float)
        rows = []
        for mid in ids:
            p = _model_prob(d0, mid)
            if p is None:
                continue
            m = ~np.isnan(p)
            n = int(m.sum())
            if n == 0:
                continue
            direc = np.where(p >= 0.5, 1, -1)
            hit = float((f_s[m] == direc[m]).mean())
            base_m = float((fcol_raw[m] > 0).mean())   # 同样本无脑做多基准（公平对照）
            shrunk = (hit * n + PRIOR_K * PRIOR_P) / (n + PRIOR_K)
            se = float(np.sqrt(max(base_m * (1 - base_m), 1e-9) / n))
            z = (hit - base_m) / se if se > 0 else 0.0
            pr = _model_prob(dR, mid)
            recent = recent_base = None
            if pr is not None:
                mr = ~np.isnan(pr)
                if int(mr.sum()) >= SPEC_RECENT_MIN:
                    recent = float((fR[mr] == np.where(pr[mr] >= 0.5, 1, -1)).mean())
                    recent_base = float((fcol_r_raw[mr] > 0).mean())
            rows.append({"mid": mid, "n": n, "hit": hit, "shrunk": shrunk, "base": base_m,
                         "edge": shrunk - base_m, "z": float(z), "recent": recent,
                         "recent_base": recent_base})
        if not rows:
            continue
        rows.sort(key=lambda x: -x["shrunk"])
        best_edge = rows[0]["edge"]
        rank = {e["mid"]: i + 1 for i, e in enumerate(rows)}
        for e in rows:
            if e["n"] < SPEC_MIN_N:
                continue
            if e["edge"] < SPEC_EDGE_FLOOR:      # 经济意义硬下限（防大样本封神）
                continue
            if rank[e["mid"]] != 1 and (best_edge - e["edge"]) > SPEC_TIE:
                continue
            rb = e["base"] if e.get("recent_base") is None else e["recent_base"]
            if e["recent"] is not None and e["recent"] < (rb - SPEC_RECENT_GAP):
                continue
            g, tier = _spec_g(e["edge"], e["z"])
            if tier is None:                    # 证据强度不足（z 由连续 G 软门体现）
                continue
            spec_map[e["mid"]].append({
                "symbol": sym, "name": sym_name(sym), "asset_class": asset_class(sym),
                "hit": round(e["hit"], 4), "base": round(e["base"], 4), "n": e["n"],
                "z": round(e["z"], 2), "edge": round(e["edge"], 4),
                "g": g, "tier": tier,
                "recent_hit": (round(e["recent"], 4) if e["recent"] is not None else None)})

    out: dict[str, dict] = {}
    for mid in ids:
        p = _model_prob(D, mid)
        common = {"base_up_rate": round(base, 4), "horizon": h}
        ll = (calib.get(mid) or {}).get("logloss")
        bb = (calib.get(mid) or {}).get("brier")
        specs = sorted(spec_map.get(mid, []), key=lambda x: -x.get("g", 0.0))
        bonus, domains = _specialist_bonus(specs)
        spec_fields = {"core_score": None, "specialist_bonus": bonus,
                       "n_specialties": len(specs), "specialties": specs[:6],
                       "specialist_domains": domains}
        if p is None:
            out[mid] = {**common, **spec_fields, "score": None, "raw_hit": None,
                        "shrunk_hit": None, "n": 0, "recent_hit": None,
                        "logloss": ll, "brier": bb, "calib_adj": 0.0, "note": "无回测数据"}
            continue
        m = ~np.isnan(p)
        n = int(m.sum())
        d = np.where(p >= 0.5, 1, -1)
        hit = float((fwd[m] == d[m]).mean()) if n else 0.0
        pr = _model_prob(Dr, mid)
        recent = None
        if pr is not None:
            mr_ = ~np.isnan(pr)
            if int(mr_.sum()) >= 20:
                recent = float((fwd_r[mr_] == np.where(pr[mr_] >= 0.5, 1, -1)).mean())
        common.update({"raw_hit": round(hit, 4), "n": n,
                       "recent_hit": round(recent, 4) if recent is not None else None})
        if n < CAP_MIN_N:
            out[mid] = {**common, **spec_fields, "score": None, "shrunk_hit": None,
                        "logloss": ll, "brier": bb, "calib_adj": 0.0, "note": "样本不足"}
            continue
        shrunk = (hit * n + PRIOR_K * PRIOR_P) / (n + PRIOR_K)
        sc = 50.0 + (shrunk - base) * 100.0
        adj = 0.0
        if ll is not None and bb is not None:
            a_ll = max(-5.0, min(5.0, (0.693 - ll) * 16.7))
            a_br = max(-5.0, min(5.0, (0.25 - bb) * 20.0))
            adj = (a_ll + a_br) / 2.0
        core = round(max(5.0, min(95.0, sc + adj)), 1)
        final = round(min(95.0, core + bonus), 1) if bonus > 0 else core
        spec_fields["core_score"] = core
        out[mid] = {**common, **spec_fields, "score": final, "shrunk_hit": round(shrunk, 4),
                    "logloss": ll, "brier": bb, "calib_adj": round(adj, 2), "note": ""}
    return out


def save_capability(cap: dict, algo_fp: str | None = None) -> Path:
    CREDIT_DIR.mkdir(parents=True, exist_ok=True)
    from .backtest import algo_fingerprint
    payload = {"updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
               "algo_fp": algo_fp or _safe_fp(), "models": cap}
    CAPABILITY_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                               encoding="utf-8")
    return CAPABILITY_JSON


def save_current_credit(scores: dict) -> Path:
    """每次运行都覆盖写"当前合成信用分"（能力分+单科加分+实盘分），不受历史曲线
    3 天节流影响，供桌面模型池/切换页即时按最新信用分排序与展示。历史曲线仍走
    credit_history.csv 的节流追加。"""
    CREDIT_DIR.mkdir(parents=True, exist_ok=True)
    keep = ("score", "capability", "live", "live_weight", "level", "accuracy",
            "n_verified", "core_score", "specialist_bonus", "n_specialties",
            "specialties", "specialist_domains", "short_accuracy", "short_adj", "delta")
    # 只保留当前模型池中仍存在的模型；已卸载/已剔除模型（如历史“动态集成”）的评分
    # 仍归档在 credit_history.csv 与实盘记录中，但不进入“当前信用分”，保证可插拔干净、模型池不出现幽灵模型。
    try:
        from .model_registry import catalog_order
        _alive = set(catalog_order())
        scores = {mid: s for mid, s in scores.items() if mid in _alive}
    except Exception:
        pass
    models = {mid: {k: s.get(k) for k in keep if k in s} for mid, s in scores.items()}
    payload = {"updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
               "models": models}
    CURRENT_CREDIT_JSON.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return CURRENT_CREDIT_JSON


def _safe_fp():
    try:
        from .backtest import algo_fingerprint
        return algo_fingerprint()
    except Exception:
        return None


def load_capability() -> dict:
    """读能力分快照，返回 {mid: cap_dict}；文件缺失/损坏返回 {}。"""
    if not CAPABILITY_JSON.exists():
        return {}
    try:
        return json.loads(CAPABILITY_JSON.read_text(encoding="utf-8")).get("models", {}) or {}
    except Exception:
        log.warning("capability.json 读取失败，按无能力分处理")
        return {}


# ---------------------------------------------------------------- 实盘分 + 合成
def compute_scores(summ: dict, bt_pooled: dict | None = None,
                   capability: dict | None = None, live_blend_k: float = LIVE_BLEND_K) -> dict:
    """对每个有实盘记录的模型计算双成分合成信用分（纯计算，不落库）。"""
    capability = capability or {}
    out: dict[str, dict] = {}
    base_rate = (bt_pooled or {}).get("base_up_rate")
    for mid, mdata in (summ or {}).items():
        if mid == "legacy":
            continue
        ov = mdata.get("overall", {})
        n = int(ov.get("n_verified", 0) or 0)
        correct = int(ov.get("n_correct", 0) or 0)
        n_sh = int(ov.get("n_short", 0) or 0)
        n_sh_c = int(ov.get("n_short_correct", 0) or 0)

        # 实盘分（后验）
        if n > 0:
            live = round((correct + PRIOR_K * PRIOR_P) / (n + PRIOR_K) * 100, 1)
            acc = round(correct / n * 100, 1)
        else:
            live, acc = None, None

        # 能力分（先验，回测）
        cap = capability.get(mid)
        cap_score = cap.get("score") if isinstance(cap, dict) else cap
        spec_fields = {}
        if isinstance(cap, dict):
            for _k in ("core_score", "specialist_bonus", "n_specialties",
                       "specialties", "specialist_domains"):
                if _k in cap:
                    spec_fields[_k] = cap[_k]

        # 合成
        w_live = round(n / (n + live_blend_k), 3) if (n > 0 or cap_score is not None) else 0.0
        if live is not None and cap_score is not None:
            total = round(w_live * live + (1 - w_live) * cap_score, 1)
        elif live is not None:
            total = live
        elif cap_score is not None:
            total = cap_score
            w_live = 0.0
        else:
            total = None

        # 5日早警“即时战绩分”（v8.0.8）：从第1次兑现就连續计分，不再硬等 n≥10。
        # 三重防小样本假象：强收缩 STA_PRIOR_K、样本增益 gain=n/(n+STA_GAIN_K)、
        # 随 gain 等比放大的动态封顶；单次对错仅 ±0.2 左右，样本积累后平滑升至 ±3。
        short_adj = 0.0
        if total is not None and n_sh > 0:
            shr_sh = (n_sh_c + STA_PRIOR_K * 0.5) / (n_sh + STA_PRIOR_K)
            gain = n_sh / (n_sh + STA_GAIN_K)
            cap = STA_CAP * gain
            short_adj = round(max(-cap, min(cap, (shr_sh - 0.5) * STA_SCALE * gain)), 1)
        final_total = (round(max(5.0, min(95.0, total + short_adj)), 1)
                       if total is not None else None)

        out[mid] = {
            "model_id": mid,
            "model_name": mdata.get("model_name", mid),
            "capability": cap_score,          # 能力分（回测先验）
            "live": live,                     # 实盘分（后验）
            "live_weight": w_live if live is not None else 0.0,
            "score": final_total,             # 合成总分 + 短期调整
            "level": _level(final_total, n, cap_score is not None),
            "accuracy": acc,
            "n_correct": correct,
            "n_verified": n,
            "base_rate": base_rate,
            "short_accuracy": ov.get("short_accuracy"),
            "n_short": n_sh,
            "n_short_correct": n_sh_c,
            "short_adj": short_adj,
            **spec_fields,
        }
    return out


def load_history() -> pd.DataFrame:
    from .safeio import read_csv_or_recover
    df = read_csv_or_recover(
        HISTORY_CSV, empty=pd.DataFrame(columns=HIST_COLS),
        required_cols=["scored_at", "model_id"])
    # 旧表迁移：补齐 v7.0 新增列
    for c in HIST_COLS:
        if c not in df.columns:
            df[c] = pd.NA
    return df[HIST_COLS]


def maybe_score(cfg: dict, summ: dict, bt_pooled: dict | None = None,
                capability: dict | None = None, force: bool = False,
                live_blend_k: float | None = None,
                as_of: str | None = None) -> tuple[dict, list[dict], bool]:
    """按间隔自动评分；返回 (当前scores, 历史快照list, 本次是否新写入)。只有合成总分非空才写快照。"""
    CREDIT_DIR.mkdir(parents=True, exist_ok=True)
    interval_days = float((cfg.get("credit") or {}).get("score_interval_days", 1))
    k = float((cfg.get("credit") or {}).get("live_blend_k",
             live_blend_k or LIVE_BLEND_K))
    scores = compute_scores(summ, bt_pooled, capability, live_blend_k=k)

    hist = load_history()
    any_scored = any(s["score"] is not None for s in scores.values())
    if any_scored:   # 当前合成信用分每跑必刷新（与历史曲线节流解耦）
        try:
            save_current_credit(scores)
        except Exception as _ce:
            log.warning("当前信用分快照写入失败：%r", _ce)
    if not any_scored:
        return scores, hist.to_dict("records") if len(hist) else [], False

    need_write = force
    if not need_write:
        if as_of:  # 按交易日节流：只在收盘交易日推进时追加（周末/非交易日不追加）
            if len(hist):
                _ltd = hist["trade_date"].dropna().astype(str)
                last_td = _ltd.iloc[-1] if len(_ltd) else str(hist["scored_at"].iloc[-1])[:10]
                need_write = as_of > last_td
            else:
                need_write = True
        elif len(hist):
            last = pd.to_datetime(hist["scored_at"].iloc[-1])
            if last is None or (datetime.now() - last.to_pydatetime()) >= timedelta(days=interval_days):
                need_write = True
        else:
            need_write = True

    if need_write:
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        rows = []
        for mid, s in scores.items():
            if s["score"] is None:
                continue
            def _num(v):
                return round(v, 3) if isinstance(v, (int, float)) else ""
            rows.append({
                "scored_at": now, "trade_date": as_of or now[:10], "model_id": mid,
                "capability": _num(s["capability"]),
                "live": _num(s["live"]),
                "live_weight": _num(s["live_weight"]),
                "score": s["score"], "level": s["level"],
                "accuracy": _num(s["accuracy"]),
                "n_correct": s["n_correct"], "n_verified": s["n_verified"],
                "base_rate": round(s["base_rate"], 3) if isinstance(s["base_rate"], (int, float)) else "",
            })
        if rows:
            hist = pd.concat([hist, pd.DataFrame(rows, columns=HIST_COLS)],
                             ignore_index=True)
            atomic_write_csv(HISTORY_CSV, hist)  # .bak + 原子替换，保护信用分历史
            log.info("模型信用分已评分并落库：%d 个模型，%s", len(rows), now)

    if len(hist) >= 2:
        for mid, s in scores.items():
            if s["score"] is None:
                continue
            prev = hist[hist["model_id"] == mid]["score"]
            if len(prev) >= 2:
                try:
                    s["delta"] = round(float(prev.iloc[-1]) - float(prev.iloc[-2]), 1)
                except Exception:
                    s["delta"] = None
            else:
                s["delta"] = None
    return scores, hist.to_dict("records") if len(hist) else [], need_write and any_scored

def rebuild_history_from_log(cfg: dict, capability: dict | None = None,
                             bt_pooled: dict | None = None,
                             as_of: str | None = None,
                             live_blend_k: float | None = None) -> tuple:
    """从 predict_log 按交易日回放、重建 credit_history.csv（每个交易日一个节点）。

    口径：交易日 t 只用 predict_date<=t 的预测，且 5 日早警 / 20 日主验证仅在
    verify_date<=t 时计为已兑现（无未来函数）；能力先验用当前 capability 快照
    （冷启动 n_verified=0 时主体=能力分，短窗内近似）。legacy 旧归档不参与。
    返回 (hist DataFrame, trade_days)。
    """
    from . import live_tracker as lt
    raw = lt._read()
    raw = raw[raw["model_id"] != "legacy"]
    days = sorted(raw["predict_date"].dropna().astype(str).unique())
    if as_of:
        days = [t for t in days if t <= as_of]
    k = float((cfg.get("credit") or {}).get("live_blend_k",
             live_blend_k or LIVE_BLEND_K))
    now_full = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    rows = []
    for t in days:
        d = raw[raw["predict_date"] <= t].copy()
        vsd = d["verify_date_short"].astype(str)
        oks = d["verified_short"].isin([1, "1"]) & vsd.notna() & (vsd != "") & (vsd <= t)
        d["verified_short"] = 0
        d.loc[oks, "verified_short"] = 1
        vdd = d["verify_date"].astype(str)
        okv = d["verified"].isin([1, "1"]) & vdd.notna() & (vdd != "") & (vdd <= t)
        d["verified"] = 0
        d.loc[okv, "verified"] = 1
        summ_t = lt.build_summary_from_df(d)
        sc = compute_scores(summ_t, bt_pooled, capability, live_blend_k=k)
        for mid, s in sc.items():
            if s["score"] is None:
                continue
            def _num(v):
                return round(v, 3) if isinstance(v, (int, float)) else ""
            rows.append({
                "scored_at": now_full, "trade_date": t, "model_id": mid,
                "capability": _num(s["capability"]), "live": _num(s["live"]),
                "live_weight": _num(s["live_weight"]), "score": s["score"],
                "level": s["level"], "accuracy": _num(s["accuracy"]),
                "n_correct": s["n_correct"], "n_verified": s["n_verified"],
                "base_rate": round(s["base_rate"], 3) if isinstance(s["base_rate"], (int, float)) else "",
            })
    hist = pd.DataFrame(rows, columns=HIST_COLS)
    CREDIT_DIR.mkdir(parents=True, exist_ok=True)
    atomic_write_csv(HISTORY_CSV, hist)
    log.info("信用分历史已按交易日回放重建：%d 个交易日，%d 行", len(days), len(rows))
    return hist, days

