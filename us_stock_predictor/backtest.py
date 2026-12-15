"""Walk-forward 样本外回测：检验规则评分模型与 ML 模型的历史预测成功率，并给出可信度。

方法（严格无前视偏差）
----------------------
1. 取数年日K（默认 3 年），计算与实盘一致的 8 个技术因子；
2. 标签 y_t = 未来第 h 日收盘是否高于当日（h=20/60）；
3. 从第 min_train 个交易日起，每 step 个交易日设一个检验点：
   - 规则模型：只用截至当日的数据评分，得到评级与方向；
   - ML 模型：只用当日之前、且标签已兑现的样本训练逻辑回归，再预测当日上涨概率；
4. 用 t+h 的真实收益验证是否命中，统计：
   - 方向命中率（规则 / ML）与 Wilson 95% 置信下界、同期"无脑做多"基准胜率；
   - 五档评级各自的胜率与平均收益、ML 概率分桶校准；
   - 随日期推进的滚动成功率曲线、多空/买入持有累计收益对比；
5. 按样本量与命中率给出模型可信度等级（高/中/低/样本不足）。

注意：历史新闻无法回溯，回测只检验技术面（历史情绪按中性处理）；新浪备源为未复权
价格，对方向判断影响有限；累计收益曲线按相邻检验点间隔（每 step 日调仓）拼接，
无重叠复利。结果是统计检验，不是收益承诺，不构成投资建议。
"""
from __future__ import annotations

import hashlib
import time
import json
import logging
import math
import sys
import warnings
from statistics import NormalDist
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATA_DIR
from .data_feed import get_daily_kline
from .indicators import add_indicators
from .ml_model import LogisticModel
from .nn_model import NeuralNetModel
from .predictor import rating_of
from . import corporate_actions as _ca

log = logging.getLogger("backtest")

BT_DIR = DATA_DIR / "backtest"
BT_DIR.mkdir(parents=True, exist_ok=True)


def algo_fingerprint() -> str:
    """模型/回测算法指纹：对 models.py、ml_model.py、backtest.py 源码及因子权重
    取 md5 短码。任一模型算法、因子权重、回测口径被修改，指纹即变，回测缓存自动失效，
    避免“实盘已用新算法、回测命中率仍是旧算法结果”的数据异常回馈。"""
    h = hashlib.md5()
    from . import models, ml_model, nn_model
    for mod in (models, ml_model, nn_model, sys.modules.get(__name__)):
        try:
            with open(mod.__file__, "rb") as f:
                h.update(f.read())
        except Exception:
            pass
    try:  # 第三方插件源码纳入指纹：新增/修改/删除插件均使回测缓存失效，杜绝"新模型套旧战绩"
        from .config import PLUGINS_DIR
        for pf in sorted(PLUGINS_DIR.glob("*.py")):
            if pf.name.startswith("_"):
                continue
            h.update(pf.name.encode("utf-8"))
            h.update(pf.read_bytes())
    except Exception:
        pass
    h.update(np.asarray(FACTOR_WEIGHTS).tobytes())
    # 调用口径/因子执行器同样改变记录含义；不能只追踪模型类本身。
    for name in ('daily_best.py','model_output.py','factor_runtime.py','factor_learning.py',
                 'factor_operators.py','factor_zoo_runtime.py','factor_zoo_c13.py',
                 'r15_factor_pack.json'):
        path = Path(__file__).with_name(name)
        h.update(name.encode('utf-8'))
        h.update(path.read_bytes())
    return h.hexdigest()[:10]


FACTOR_NAMES = ["均线趋势", "MACD", "RSI(14)", "KDJ", "布林位置",
                "动量(20/60日)", "量价配合", "52周位置"]
FACTOR_WEIGHTS = np.array([0.22, 0.15, 0.13, 0.10, 0.10, 0.15, 0.10, 0.05])

DEFAULT_BTCFG = {"years": 3, "horizons": [20, 60], "main_horizon": 20,
                 "step": 5, "min_train": 252, "max_train": 756,
                 "rolling_window": 40, "enabled": True,
                 # 两个需训练模型（逻辑回归 / 神经网络）的超参与重训节奏
                 "lr_lr": 0.30, "lr_epochs": 400, "lr_l2": 1e-3,
                 "nn_hidden": [12, 6], "nn_lr": 0.02, "nn_epochs": 300,
                 "nn_l2": 1e-4, "nn_seed": 42, "nn_retrain_every": 10,
                 "nn_min_train": 120}

def train_cfg_signature(btcfg: dict) -> dict:
    """影响 ML 训练/测试切分与跑分的全部配置（改任一项，回测缓存自动失效重训）。"""
    keys = ("years", "step", "min_train", "max_train", "main_horizon", "horizons",
            "lr_lr", "lr_epochs", "lr_l2", "nn_hidden", "nn_lr", "nn_epochs",
            "nn_l2", "nn_seed", "nn_retrain_every", "nn_min_train")
    return {k: (list(btcfg[k]) if k == "nn_hidden" else btcfg[k])
            for k in (*keys, '_factor_key') if k in btcfg}

RECENT_N = 60       # “近期命中率”回看检验点数


# ---- best 选股口径：walk-forward 样本外实验选定（见 CHANGELOG v5.5.6）----
# 用指数衰减加权命中率代替全样本点估计，叠加最小样本门槛与集成安全垫，
# 防止直接拿小样本“近60命中率”argmax 去追噪声（实测那样样本外更差、换手更高）。
DECAY_HALFLIFE = 60  # 衰减半衰期（检验点；step=5 约合 300 个交易日≈1.2 年）
BEST_MIN_N = 20      # 候选模型在该股至少 20 个有效方向才参与 best 选择
BEST_MARGIN = 0.05   # 冠军衰减命中率须比等权集成高 5pp 以上才偏离集成，否则用集成（安全垫）
TIE_GAP = 0.03       # best tie-break：衰减命中率差<3pp 时按扣费后净超额裁决（B4，不门控）
_MID_ORDER = ["rule", "logreg", "nn", "momentum", "meanrev", "ensemble"]
_N_KEYS = {"rule": "rule_n", "logreg": "ml_n", "nn": "nn_n",
           "momentum": "mom_n", "meanrev": "mr_n", "ensemble": "ens_n"}


def _model_dirs(d):
    """五模型在给定（已 dropna 标签的）检验点表上的方向数组（1 多 / -1 空 / 0 中性或缺失）。

    口径与各自命中率统计完全一致：rule/ml 用已落盘 *_dir，概率模型用 0.6/0.4 阈值。
    """
    return {
        "rule": d["rule_dir"].to_numpy(),
        "logreg": d["ml_dir"].to_numpy(),
        "nn": d["nn_dir"].to_numpy(),
        "momentum": np.where(d["mom_prob"] >= 0.6, 1, np.where(d["mom_prob"] <= 0.4, -1, 0)),
        "meanrev": np.where(d["mr_prob"] >= 0.6, 1, np.where(d["mr_prob"] <= 0.4, -1, 0)),
        "ensemble": np.where(d["ens_prob"] >= 0.6, 1, np.where(d["ens_prob"] <= 0.4, -1, 0)),
    }


def _decay_hit(dirs, fwd, halflife=DECAY_HALFLIFE):
    """有效方向点上的指数衰减加权方向命中率：越近检验点权重越高（半衰期 halflife）。

    相比硬切“近 N 点”，平滑纳入全部历史、又让旧行情缓慢降权，小样本模型不会被最近
    寥寥数点主导，是 walk-forward 实验中样本外最稳、换手最低的评分。
    """
    m = dirs != 0
    if m.sum() == 0:
        return 0.0
    pos = np.where(m)[0]
    hit = (np.sign(fwd[m]) == dirs[m]).astype(float)
    gamma = 0.5 ** (1.0 / halflife)
    w = gamma ** (len(dirs) - 1 - pos)
    return round(float((w * hit).sum() / w.sum()), 4)


def best_pick(summary, margin=BEST_MARGIN, min_n=BEST_MIN_N, candidates=None):
    """best 模式共享决策（pipeline 选股与模型对比页高亮同一逻辑，避免两处口径漂移）。

    candidates：候选模型 id（scope=启用集/全池，含第三方插件）；None 时用内置六模型。
    仅在有效方向数≥min_n 的候选里取衰减命中率最高者；该冠军若不是等权集成、且未比
    集成高出 margin，则回退集成（安全垫，仅当集成也在候选集）；候选全样本不足时
    默认集成（次新股冷启动），集成不在候选集则回退候选集首个模型。
    """
    if not isinstance(summary, dict):
        return None
    ids = [m for m in (candidates or _MID_ORDER)]
    dec = summary.get("decay_hit") or {}
    _cstats = summary.get("cost_stats") or {}
    cands = []
    for mid in ids:
        v = dec.get(mid)
        n = summary.get(_N_KEYS.get(mid, f"{mid}_n"), 0) or 0
        if isinstance(v, (int, float)) and n >= min_n:
            _ne = (_cstats.get(mid) or {}).get("net_excess")
            cands.append((mid, float(v),
                          float(_ne) if isinstance(_ne, (int, float)) else None))
    ens_in = "ensemble" in ids
    ens_v = dec.get("ensemble")
    ens_n = summary.get(_N_KEYS["ensemble"], 0) or 0
    if not cands:
        if ens_in:
            return "ensemble", (float(ens_v) if isinstance(ens_v, (int, float)) else None)
        return (ids[0], None) if ids else None
    _vtop = max(c[1] for c in cands)
    _tie = [c for c in cands if _vtop - c[1] < TIE_GAP]
    if len(_tie) > 1 and any(c[2] is not None for c in _tie):
        _bc = max(_tie, key=lambda c: c[2] if c[2] is not None else -1e9)
    else:
        _bc = max(cands, key=lambda c: c[1])
    b = (_bc[0], _bc[1])
    # 安全垫仅在集成自身样本也达标、且集成在候选集时生效；否则不阻挡候选冠军
    ens_ready = ens_in and isinstance(ens_v, (int, float)) and ens_n >= min_n
    if b[0] != "ensemble" and ens_ready and (b[1] - ens_v) < margin:

        return "ensemble", float(ens_v)

    return b[0], b[1]

# ---- best 选用可信度：不拒绝任何模型，但对"可能是随机极值的假冠军"透明警示 ----

CONF_FLOOR = 0.05      # 经济意义下限（超额 pp），与单科尖子口径一致

CONF_ALPHA = 0.05      # 家族多重比较显著性水平（Bonferroni）

CONF_RECENT_GAP = 0.05

CONF_ROBUST_N = 40

_HIT_KEY = {"rule": "rule_hit_rate", "logreg": "ml_hit_rate", "nn": "nn_hit_rate",

            "momentum": "mom_hit_rate", "meanrev": "mr_hit_rate", "ensemble": "ens_hit_rate"}





def _hit_n_keys(mid: str) -> tuple[str, str]:

    return _HIT_KEY.get(mid, f"{mid}_hit_rate"), _N_KEYS.get(mid, f"{mid}_n")





def pick_confidence(summary, candidates=None) -> dict | None:

    """对 best 选用结果做可信度分级（**不改变选用、不拒绝模型**，只透明标记并量化风险）。



    背景：M 个模型同台按命中率取冠军时，"运气最好"的模型期望虚高

    edge ≈ se·Φ⁻¹(1−1/M)，M 越大越容易选到随机极值（假冠军）。本函数：

      - 同时给出"裸衰减冠军 raw_champ"（不套安全垫）与"最终采用 chosen"（best_pick，含安全垫）；

      - 对采用模型算：全样本命中率/样本数/Wilson 下界/超额 edge/单侧 z、p，

        以及 Bonferroni 校正 p_adj=min(M·p,1)、近期是否失效、期望虚高 pp；

      - tier：robust 实证专长 / caution 待确认 / lucky 疑似运气冠军 / consensus 共识集成；

      - shielded=True 表示冠军未过安全垫、已由集成替代，报告会点名该裸冠军及其命中率。

    """

    if not isinstance(summary, dict):

        return None

    ids = list(candidates or _MID_ORDER)

    dec = summary.get("decay_hit") or {}

    base = float(summary.get("base_up_rate") or 0.5)

    rec_hit = summary.get("recent_hit") or {}

    rec_n = summary.get("recent_n") or {}

    elig = []

    for mid in ids:

        _, nk = _hit_n_keys(mid)

        n = int(summary.get(nk, 0) or 0)

        v = dec.get(mid)

        if isinstance(v, (int, float)) and n >= BEST_MIN_N:

            elig.append((mid, float(v), n))

    bp = best_pick(summary, candidates=candidates)

    chosen = bp[0] if bp else (ids[0] if ids else None)

    raw_champ = max(elig, key=lambda x: x[1])[0] if elig else chosen

    M = len(elig)

    z_bonf = NormalDist().inv_cdf(1 - CONF_ALPHA / M) if M >= 2 else 0.0



    def stats_of(mid):

        if mid is None:

            return None

        hk, nk = _hit_n_keys(mid)

        hit = summary.get(hk); n = int(summary.get(nk, 0) or 0)

        if not isinstance(hit, (int, float)) or n <= 0:

            return None

        edge = float(hit) - base

        se = math.sqrt(max(base * (1 - base), 1e-9) / n)

        z = edge / se if se > 0 else 0.0

        p_raw = 0.5 * (1 - math.erf(max(min(z, 6), -6) / math.sqrt(2)))

        p_adj = min(1.0, M * p_raw) if M >= 2 else p_raw

        r = rec_hit.get(mid); rn = int(rec_n.get(mid, 0) or 0)

        infl = (se * NormalDist().inv_cdf(1 - 1.0 / M)) if M >= 2 else 0.0

        return {"hit": round(float(hit), 4), "n": n,

                "lo": round(wilson_lower(float(hit), n), 4),

                "edge": round(edge, 4), "z": round(z, 2),

                "p_raw": round(p_raw, 4), "p_adj": round(p_adj, 4),

                "decay": dec.get(mid), "recent": r, "recent_n": rn,

                "recent_ok": (r is not None and rn >= CONF_ROBUST_N and r >= base - CONF_RECENT_GAP),

                "inflate": round(infl, 4)}



    out = {"chosen": chosen, "raw_champ": raw_champ, "M": M,

           "z_bonf": round(z_bonf, 2), "base": round(base, 4),

           "shielded": bool(chosen == "ensemble" and raw_champ not in (None, "ensemble")),
           "significance_verified": False,
           "significance_note": "20日标签重叠；独立样本近似p值只作历史参考，尚未通过时间依赖检验"}

    cs = stats_of(chosen)

    if cs:

        out.update({f"chosen_{k}": v for k, v in cs.items()})

    if raw_champ and raw_champ != chosen:

        rs = stats_of(raw_champ)

        if rs:

            out.update({f"raw_{k}": v for k, v in rs.items()})

    if chosen == "ensemble":

        tier, label = "consensus", "派生集成：成员并不独立，预测优势尚待验证"

    elif cs is None:

        tier, label = "caution", "样本不足，结论待确认"

    elif cs["n"] >= CONF_ROBUST_N and cs["edge"] >= CONF_FLOOR and cs["p_adj"] < CONF_ALPHA and cs["recent_ok"]:

        tier, label = "caution", "历史命中领先；20日标签重叠，未取得可授予实证稳健的依赖检验证据"

    elif (cs["p_raw"] < CONF_ALPHA and cs["edge"] > 0.02) or (cs["edge"] >= CONF_FLOOR and cs["recent_ok"]):

        tier, label = "caution", "单模型口径领先，但未过多模型多重比较校正/样本偏少，待确认"

    else:

        tier, label = "lucky", "疑似运气冠军：领先不显著，可能是多模型比较中的随机极值"

    out["tier"] = tier

    out["label"] = label

    return out









# ---------------------------------------------------------------- 因子向量化
def factor_matrix(dfi: pd.DataFrame) -> np.ndarray:
    """与 predictor.technical_factors 同口径的向量化 8 因子，返回 (T,8)，值域[-1,1]。"""
    c = dfi["close"]
    with np.errstate(invalid="ignore", divide="ignore"):
        # 1 均线趋势：4 个多空信号的均值（自动跳过尚未生成的均线）
        s = np.vstack([np.sign(c - dfi["ma20"]), np.sign(c - dfi["ma60"]),
                       np.sign(dfi["ma5"] - dfi["ma20"]),
                       np.sign(dfi["ma20"] - dfi["ma60"])])
        f1 = np.nansum(s, axis=0) / np.sum(~np.isnan(s), axis=0)

        # 2 MACD
        hist, prev_hist = dfi["macd_hist"], dfi["macd_hist"].shift()
        f2 = (0.5 * np.sign(dfi["dif"] - dfi["dea"])
              + 0.25 * np.sign(hist) + 0.25 * np.sign(hist - prev_hist))

        # 3 RSI
        f3 = np.clip((dfi["rsi"] - 50) / 25, -1, 1)

        # 4 KDJ（含金叉/死叉加成）
        k, d = dfi["k"], dfi["d"]
        pk, pdv = k.shift(), d.shift()
        cross = np.where((pk <= pdv) & (k > d), 1.0,
                         np.where((pk >= pdv) & (k < d), -1.0, 0.0))
        f4 = np.clip(0.6 * np.sign(k - d) + 0.4 * cross, -1, 1)

        # 5 布林位置
        f5 = np.clip((dfi["boll_pos"] - 0.5) * 2, -1, 1)

        # 6 动量
        r20 = c / c.shift(20) - 1
        r60 = c / c.shift(60) - 1
        f6 = np.clip(0.5 * np.tanh(r20 / 0.08) + 0.5 * np.tanh(r60 / 0.15), -1, 1)

        # 7 量价配合
        chg = dfi["pct_chg"].fillna(0)
        vr = dfi["vol_ratio"]
        f7 = np.select([(chg > 0) & (vr > 1.2), (chg < 0) & (vr > 1.2),
                        chg > 0, chg < 0], [1.0, -1.0, 0.3, -0.3], default=0.0)

        # 8 52 周位置
        rng = (dfi["hi_252"] - dfi["lo_252"]).replace(0, np.nan)
        pos = ((c - dfi["lo_252"]) / rng).clip(0, 1)
        f8 = np.clip((pos - 0.5) * 2, -1, 1)

    x = np.column_stack([np.clip(f1, -1, 1), f2, f3, f4, f5, f6, f7, f8])
    return x


RAW_FACTOR_COLUMNS = {
    "ma5", "ma10", "ma20", "ma60", "dif", "dea", "macd_hist", "rsi",
    "k", "d", "j", "boll_up", "boll_mid", "boll_dn", "boll_pos", "atr",
    "vol_ratio", "hi_252", "lo_252", "vol_ma20",
}
MAX_FACTORS = 30


def factor_matrix_pack(dfi: pd.DataFrame, ids) -> np.ndarray:
    """按因子 ID 列表生成 (T,N) 矩阵，N<=30；正式默认路径不调用本函数。

    OLD1-8 与 r15 执行器里的价量因子复用 factor_runtime.features 的已测公式；
    RAW 的 21 个原始指标直接取 add_indicators 已算好的列。
    没有执行公式的 ID 会报错，不静默补零。
    """
    use = list(dict.fromkeys(str(i) for i in ids))
    if not use:
        raise ValueError("因子组合为空")
    if len(use) > MAX_FACTORS:
        raise ValueError("因子矩阵最多 %d 列，收到 %d 列" % (MAX_FACTORS, len(use)))
    zoo_ids = [i for i in use if i not in RAW_FACTOR_COLUMNS]
    raw_ids = [i for i in use if i in RAW_FACTOR_COLUMNS]
    cols: dict = {}
    if raw_ids:
        missing = [c for c in raw_ids if c not in dfi.columns]
        if missing:
            raise ValueError("行情帧缺少原始指标列：" + "、".join(missing))
        for c in raw_ids:
            cols[c] = dfi[c].to_numpy(float)
    if zoo_ids:
        from .factor_runtime import features
        panel = {k: dfi[k].to_numpy(float)[:, None]
                 for k in ("open", "high", "low", "close", "volume", "amount") if k in dfi.columns}
        old = factor_matrix(dfi)[:, None, :]
        x = features(panel, old, zoo_ids)[:, 0, :]
        for k, fid in enumerate(zoo_ids):
            cols[fid] = x[:, k]
    mat = np.column_stack([cols[i] for i in use])
    dead = [use[k] for k in range(mat.shape[1]) if not np.isfinite(mat[:, k]).any()]
    if dead:
        raise ValueError(
            "这些因子在本标的全为 NaN，通常是截面因子（需要≥2只票的当日截面）或历史样本不足："
            + "、".join(dead)
            + "；单标的路径请改用 factor_runtime.prepare 的 33 只参考池。")
    return mat


def rule_total_scores(x: np.ndarray, tech_w: float = 0.7) -> np.ndarray:
    """因子矩阵 -> 规则综合分（历史无新闻，情绪按中性 50）。"""
    xf = np.nan_to_num(x, nan=0.0)
    raw = xf @ FACTOR_WEIGHTS
    tech = (0.5 + np.clip(raw, -1, 1) / 2) * 100
    return tech * tech_w + 50 * (1 - tech_w)


def _direction(score: float):
    return 1 if score >= 60 else (-1 if score <= 40 else 0)


def wilson_lower(p: float, n: int, z: float = 1.96) -> float:
    if n <= 0:
        return 0.0
    return float((p + z * z / (2 * n)
                  - z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)))
                 / (1 + z * z / n))


# ---------------------------------------------------------------- 单股回测
def _credibility(n: int, rule_hit: float, rule_lo: float, ml_hit: float,
                 monotonic: bool) -> tuple[str, list[str]]:
    reasons = [f"样本外检验点 {n} 个", f"规则方向命中率 {rule_hit*100:.1f}%（95%置信下界 {rule_lo*100:.1f}%）",
               f"ML 命中率 {ml_hit*100:.1f}%", "评级-收益单调性" + ("成立" if monotonic else "不明显")]
    if n >= 100 and rule_hit >= 0.56 and rule_lo > 0.50 and ml_hit >= 0.55:
        return "高", reasons
    if n >= 60 and (rule_hit >= 0.53 or ml_hit >= 0.53) and rule_lo >= 0.47:
        return "中", reasons
    if n >= 40:
        return "低", reasons
    return "样本不足", reasons


def backtest_symbol(symbol: str, name: str, mcfg: dict, btcfg: dict,
                    polite: float = 0.0, force: bool = False,
                    cfg: dict | None = None, stale_ok: int = 0,
                    kline: pd.DataFrame | None = None) -> dict:
    """单只 walk-forward 回测（带本地缓存）。

    stale_ok>0（周度回测节流，方案A）：允许缓存 last_date 比最新交易日落后
    ≤ stale_ok 个交易日即复用；算法/成本/复权/参数等指纹门仍须全部一致——
    只放宽“日期新鲜度”，绝不复用旧算法/旧成本/旧复权结果。
    """
    symbol = symbol.upper()
    from .factor_runtime import selected, prepare, probabilities
    custom_factor = cfg is not None and selected(cfg)
    factor_prob = None
    if custom_factor:
        # The orchestration layer already bound one immutable reference panel.
        # Re-reading live store here can combine it with another bars snapshot.
        cfg = cfg if cfg.get('_factor_runtime') else prepare(cfg)
        btcfg = {**btcfg, '_factor_key': cfg['_factor_runtime']['key']}
    from . import trading_cost as _tc0
    cache_dir = BT_DIR / 'factor_packs' / cfg['_factor_runtime']['id'] / cfg['_factor_runtime']['key'] if custom_factor else BT_DIR
    cache_dir.mkdir(parents=True, exist_ok=True)
    csv_p = cache_dir / f"{symbol}_bt.csv"
    meta_p = cache_dir / f"{symbol}_bt.json"
    n_rows = int(btcfg["years"] * 252) + 80
    snapshot_fp = None
    if kline is not None:
        from .safeio import frame_fingerprint
        kline = kline.tail(n_rows).reset_index(drop=True)
        snapshot_fp = {"bars": frame_fingerprint(kline), "model": mcfg}

    # ---- 缓存命中判断：最新交易日一致（或节流窗口内）且参数一致即复用 ----
    if not force and csv_p.exists() and meta_p.exists():
        try:
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            tail_rows = 5 + max(stale_ok, 0)
            tail = get_daily_kline(symbol, tail_rows, polite) if kline is None else kline.tail(tail_rows)
            last_date = tail["date"].iloc[-1].strftime("%Y-%m-%d")
            tail_dates = tail["date"].dt.strftime("%Y-%m-%d").tolist()
            cached_asof = meta.get("last_date")
            if stale_ok > 0 and cached_asof in tail_dates:
                age = len(tail_dates) - 1 - tail_dates.index(cached_asof)
                date_ok = age <= stale_ok          # 节流：落后 ≤ stale_ok 个交易日
            else:
                date_ok = cached_asof == last_date
            if (date_ok
                    and meta.get("cfg", {}).get("years") == btcfg["years"]
                    and meta.get("cfg", {}).get("step") == btcfg["step"]
                    and meta.get("schema", 0) >= 5
                    and meta.get("train_cfg") == train_cfg_signature(btcfg)
                    and (snapshot_fp is None or meta.get("batch_inputs") == snapshot_fp)
                    and meta.get("algo_fp") == algo_fingerprint()
                    and meta.get("cost_fp") == _tc0.cost_fingerprint(cfg or {}, symbol)
                    and meta.get("ca_fp") == _ca.fingerprint(symbol)):
                det = pd.read_csv(csv_p, encoding="utf-8-sig")
                meta["detail_df"] = det
                if cached_asof == last_date:
                    log.info("%s 回测缓存命中（截至 %s）", symbol, cached_asof)
                else:
                    log.info("%s 回测节流复用（缓存截至 %s，最新 %s）",
                             symbol, cached_asof, last_date)
                return meta
        except Exception as e:
            log.warning("%s 回测缓存读取失败，重算: %r", symbol, e)

    # ---- 取长历史并计算指标/因子 ----
    df = get_daily_kline(symbol, n_rows, polite) if kline is None else kline
    df = _ca.apply_adjustments(df, symbol)
    dfi = add_indicators(df, mcfg)
    _pack_ids = ((cfg or {}).get('_factor_runtime') or {}).get('factors')
    if _pack_ids:
        try:
            x = factor_matrix_pack(dfi, _pack_ids)
        except ValueError as _ex:
            log.warning("%s 因子组合无法在单标的路径计算，回退原 8 因子：%s", symbol, _ex)
            x = factor_matrix(dfi)
            _pack_ids = None
    else:
        x = factor_matrix(dfi)
    scores = rule_total_scores(x)
    c = dfi["close"].to_numpy()
    dates = dfi["date"]
    if custom_factor:
        factor_prob = probabilities(cfg, symbol, dates)
    h_main = int(btcfg["main_horizon"])
    hs = sorted(set(btcfg["horizons"]))
    fwd = {h: np.concatenate([c[h:] / c[:-h] - 1, np.full(h, np.nan)]) for h in hs}
    y = {h: (fwd[h] > 0).astype(float) for h in hs}

    step, min_train, max_train = (int(btcfg["step"]), int(btcfg["min_train"]),
                                  int(btcfg["max_train"]))
    valid_start = 60  # 等 60 日均线等因子齐全
    last_test = len(dfi) - max(hs) - 1
    test_idx = list(range(max(min_train, valid_start), last_test, step))

    import time as _time
    records = []
    model: LogisticModel | None = None
    nn_model: NeuralNetModel | None = None
    last_train_at = -10 ** 9
    nn_every, nn_min = int(btcfg.get("nn_retrain_every", 10)), int(btcfg.get("nn_min_train", 120))
    rt = {"logreg": {"retrain": 0, "seconds": 0.0, "last_train_window": None},
          "nn": {"retrain": 0, "seconds": 0.0, "last_train_window": None,
                 "skipped_small": 0, "last_info": None}}
    for k, i in enumerate(test_idx):
        tr_end = i - 1 - max(hs)
        tr_start = max(valid_start, tr_end - max_train)
        xtr = x[tr_start:tr_end + 1]
        ytr = y[h_main][tr_start:tr_end + 1]
        msk = ~np.isnan(xtr).any(axis=1) & ~np.isnan(ytr)
        win = [dates.iloc[tr_start].strftime("%Y-%m-%d"),
               dates.iloc[tr_end].strftime("%Y-%m-%d"), int(msk.sum())]
        # 逻辑回归：每 step 重训；训练样本严格止于 i-1-h（标签已兑现，无前视）
        if i - last_train_at >= step:
            if msk.sum() >= 60 and len(np.unique(ytr[msk])) >= 2:
                _t = _time.perf_counter()
                model = LogisticModel(l2=float(btcfg.get("lr_l2", 1e-3)),
                                      lr=float(btcfg.get("lr_lr", 0.3)),
                                      epochs=int(btcfg.get("lr_epochs", 400))).fit(xtr[msk], ytr[msk])
                rt["logreg"]["seconds"] += _time.perf_counter() - _t
                rt["logreg"]["retrain"] += 1
                rt["logreg"]["last_train_window"] = win
            last_train_at = i
        # 神经网络：每 nn_every 个检验点重训一次（样本门槛更高，不足则沿用上一个/缺失）
        if nn_model is None or (k % nn_every == 0):
            if msk.sum() >= nn_min and len(np.unique(ytr[msk])) >= 2:
                _t = _time.perf_counter()
                nn_model = NeuralNetModel(hidden=tuple(btcfg.get("nn_hidden", [12, 6])),
                                          lr=float(btcfg.get("nn_lr", 0.02)),
                                          epochs=int(btcfg.get("nn_epochs", 300)),
                                          l2=float(btcfg.get("nn_l2", 1e-4)),
                                          seed=int(btcfg.get("nn_seed", 42))).fit(xtr[msk], ytr[msk])
                rt["nn"]["seconds"] += _time.perf_counter() - _t
                rt["nn"]["retrain"] += 1
                rt["nn"]["last_train_window"] = win
                rt["nn"]["last_info"] = nn_model.info
            else:
                rt["nn"]["skipped_small"] += 1
        prob = float(model.predict_proba(x[i])) if model else np.nan
        if factor_prob is not None and np.isfinite(factor_prob[i]):
            prob = float(factor_prob[i])
        nprob = float(nn_model.predict_proba(x[i])) if nn_model else np.nan
        sc = float(scores[i])
        next_i = test_idx[k + 1] if k + 1 < len(test_idx) else None
        step_ret = (c[next_i] / c[i] - 1) if next_i is not None else np.nan
        records.append({
            "date": dates.iloc[i].strftime("%Y-%m-%d"),
            "rule_score": round(sc, 1),
            "rating": rating_of(sc),
            "rule_dir": _direction(sc),
            "ml_prob": round(prob, 4) if not np.isnan(prob) else np.nan,
            "ml_dir": (1 if prob >= 0.5 else -1) if not np.isnan(prob) else 0,
            "nn_prob": round(nprob, 4) if not np.isnan(nprob) else np.nan,
            "nn_dir": (1 if nprob >= 0.5 else -1) if not np.isnan(nprob) else 0,
            "step_ret": round(float(step_ret), 6) if not np.isnan(step_ret) else np.nan,
            **{f"fwd{h}": round(float(fwd[h][i]), 6) for h in hs},
        })
    det = pd.DataFrame(records)

    # ---- 多模型：动量 / 均值回归（向量化）+ 集成（四模型概率平均） ----
    from .models import vector_signals, ensemble_from_parts
    sig0 = vector_signals(dfi, None)
    ti = np.array(test_idx)
    det["mom_prob"] = np.round(sig0["momentum"].to_numpy()[ti], 4)
    det["mr_prob"] = np.round(sig0["meanrev"].to_numpy()[ti], 4)
    rule_p = (det["rule_score"].to_numpy() / 100.0)
    det["ens_prob"] = np.round(ensemble_from_parts(
        rule_p, det["ml_prob"].to_numpy(),
        det["mom_prob"].to_numpy(), det["mr_prob"].to_numpy()), 4)
    for pc, dc in (("mom_prob", "mom_dir"), ("mr_prob", "mr_dir"),
                   ("ens_prob", "ens_dir")):
        det[dc] = np.where(det[pc] >= 0.6, 1,
                           np.where(det[pc] <= 0.4, -1, 0))

    # ---- 第三方 vector 插件：回测底座始终对模型池全集（含未启用）计算，供能力分/best/分股表评估 ----
    _pseries: dict = {}
    try:
        from . import model_registry as _R
        _pseries = _R.plugin_vector_series(dfi, x=x)
    except Exception as _pe:
        log.warning("插件模型回测加载失败，本次跳过插件：%r", _pe)
    for _mid, _arr in _pseries.items():
        try:
            _va = np.asarray(_arr, dtype=float)
            _vals = np.array([_va[i] if i < len(_va) else np.nan for i in test_idx], dtype=float)
            _p = np.round(_vals, 4)
            det[f"{_mid}_prob"] = _p
            det[f"{_mid}_dir"] = np.where(np.isnan(_p), 0,
                                          np.where(_p >= 0.5, 1, -1))
        except Exception:
            log.warning("插件 %s 回测列生成失败，已跳过", _mid)


    # ---- 当下 ML 概率：全部已兑现样本训练，预测最新一日 ----
    latest_probs = {}
    latest_nn_probs = {}
    contrib = []
    latest_train_window = None
    for h in hs:
        tr_end = len(dfi) - 1 - h
        tr_start = max(valid_start, tr_end - max_train)
        xtr, ytr = x[tr_start:tr_end + 1], y[h][tr_start:tr_end + 1]
        msk = ~np.isnan(xtr).any(axis=1) & ~np.isnan(ytr)
        fm = LogisticModel(l2=float(btcfg.get("lr_l2", 1e-3)),
                           lr=float(btcfg.get("lr_lr", 0.3)),
                           epochs=int(btcfg.get("lr_epochs", 400))).fit(xtr[msk], ytr[msk])
        latest_probs[h] = round(float(fm.predict_proba(x[-1])), 4)
        if h == h_main:
            contrib = fm.feature_contributions(FACTOR_NAMES)
            latest_train_window = [dates.iloc[tr_start].strftime("%Y-%m-%d"),
                                   dates.iloc[tr_end].strftime("%Y-%m-%d"), int(msk.sum())]
        if msk.sum() >= int(btcfg.get("nn_min_train", 120)) and len(np.unique(ytr[msk])) >= 2:
            nf = NeuralNetModel(hidden=tuple(btcfg.get("nn_hidden", [12, 6])),
                                lr=float(btcfg.get("nn_lr", 0.02)),
                                epochs=int(btcfg.get("nn_epochs", 300)),
                                l2=float(btcfg.get("nn_l2", 1e-4)),
                                seed=int(btcfg.get("nn_seed", 42))).fit(xtr[msk], ytr[msk])
            latest_nn_probs[h] = round(float(nf.predict_proba(x[-1])), 4)


    if factor_prob is not None and np.isfinite(factor_prob[-1]):
        latest_probs[h_main] = round(float(factor_prob[-1]), 4)
    if custom_factor:
        contrib = []  # 原8系数不能冒充28因子贡献。
    stats = _summarize(det, h_main, hs, cfg, symbol)
    # 评级单调性：看多档平均收益 > 中性 > 看空档
    avg_by_rating = {r["rating"]: r["avg_ret"] for r in stats["by_rating"]}
    bull = avg_by_rating.get("看多", 0) + avg_by_rating.get("强烈看多", 0)
    bear = avg_by_rating.get("看空", 0) + avg_by_rating.get("强烈看空", 0)
    monotonic = bull > bear
    level, reasons = _credibility(stats["n_points"], stats["rule_hit_rate"],
                                  stats["rule_lo"], stats["ml_hit_rate"], monotonic)
    stats.update({
        "symbol": symbol, "name": name,
        "span": [det["date"].iloc[0], det["date"].iloc[-1]],
        "last_date": dates.iloc[-1].strftime("%Y-%m-%d"),
        "data_source": df.attrs.get("source", "?"),
        "latest_ml_prob": latest_probs,
        "latest_nn_prob": latest_nn_probs,
        "ml_contrib": contrib,
        "ml_runtime": {
            "logreg": {**rt["logreg"], "latest_window": latest_train_window,
                       "hyper": {"lr": btcfg.get("lr_lr"), "epochs": btcfg.get("lr_epochs"), "l2": btcfg.get("lr_l2")},
                       "test": (stats.get("test_score") or {}).get("logreg")},
            "nn": {**rt["nn"], "latest_window": latest_train_window,
                   "hyper": {"hidden": list(btcfg.get("nn_hidden", [12, 6])), "lr": btcfg.get("nn_lr"),
                             "epochs": btcfg.get("nn_epochs"), "l2": btcfg.get("nn_l2"),
                             "seed": btcfg.get("nn_seed"), "retrain_every": btcfg.get("nn_retrain_every"),
                             "min_train": btcfg.get("nn_min_train")},
                   "test": (stats.get("test_score") or {}).get("nn"),
                   "latest_prob20": latest_nn_probs.get(h_main)}},
        "train_cfg": train_cfg_signature(btcfg),
        "cost_fp": _tc0.cost_fingerprint(cfg or {}, symbol),
        "ca_fp": _ca.fingerprint(symbol),
        "credibility": {"level": level, "reasons": reasons},
        "schema": 5,
        "algo_fp": algo_fingerprint(),
        "cfg": {k: btcfg[k] for k in ("years", "step", "min_train", "main_horizon")},
    })
    if snapshot_fp is not None:
        stats["batch_inputs"] = snapshot_fp
    if custom_factor:
        stats['factor_pack'] = {**cfg['_factor_runtime'], 'changed_branch': 'logreg20 + dependent ensemble', 'fallback': '原逻辑回归（无成熟新预测时）'}
        stats['ml_runtime']['logreg']['factor_pack'] = stats['factor_pack']
        stats['ml_runtime']['logreg']['hyper'] = {'retrain_days':60,'max_train':504,'min_train':120,'inner_validation_days':60,'l2_candidates':[.1,1.,10.],'epochs':400}

    det.to_csv(csv_p, index=False, encoding="utf-8-sig")
    meta_for_disk = {k: v for k, v in stats.items()}  # detail_df 不落 json
    meta_p.write_text(json.dumps(meta_for_disk, ensure_ascii=False, indent=2),
                      encoding="utf-8")
    stats["detail_df"] = det
    log.info("%s 回测完成：%d 点，规则命中 %.1f%%，ML 命中 %.1f%%，可信度 %s",
             symbol, stats["n_points"], stats["rule_hit_rate"] * 100,
             stats["ml_hit_rate"] * 100, level)
    return stats


def _summarize(det: pd.DataFrame, h_main: int, hs: list[int],
               cfg: dict | None = None, symbol: str = "") -> dict:
    fcol = f"fwd{h_main}"
    d = det.dropna(subset=[fcol]).copy()
    n = len(d)
    rule_mask = d["rule_dir"] != 0
    rule_hit = float((np.sign(d.loc[rule_mask, fcol]) ==
                      d.loc[rule_mask, "rule_dir"]).mean()) if rule_mask.any() else 0.0
    ml_mask = d["ml_dir"] != 0
    ml_hit = float((np.sign(d.loc[ml_mask, fcol]) ==
                    d.loc[ml_mask, "ml_dir"]).mean()) if ml_mask.any() else 0.0
    nn_mask = d["nn_dir"] != 0
    nn_hit = float((np.sign(d.loc[nn_mask, fcol]) ==
                    d.loc[nn_mask, "nn_dir"]).mean()) if nn_mask.any() else 0.0
    base_up = float((d[fcol] > 0).mean())

    # 交易成本（E1）：该股往返成本比例，用于把“持有 h 日收益”换算为净口径
    from . import trading_cost as _tc
    _round_frac = float(_tc.round_trip_bps(cfg or {}, symbol)) * _tc.BP

    def _net_of(gross: float) -> float:
        return (1.0 + float(gross)) * (1.0 - _round_frac) - 1.0

    by_rating = []
    for rt in ["强烈看多", "看多", "中性", "看空", "强烈看空"]:
        g = d[d["rating"] == rt][fcol]
        if len(g):
            _ag, _mg = float(g.mean()), float(g.median())
            by_rating.append({"rating": rt, "n": int(len(g)),
                              "win_rate": round(float((g > 0).mean()), 4),
                              "avg_ret": round(_net_of(_ag), 4),
                              "median_ret": round(_net_of(_mg), 4),
                              "avg_ret_gross": round(_ag, 4),
                              "median_ret_gross": round(_mg, 4)})

    bins = [(0, 0.3, "概率<30%"), (0.3, 0.5, "30-50%"),
            (0.5, 0.7, "50-70%"), (0.7, 1.01, "概率>70%")]
    calib = []
    dp = d.dropna(subset=["ml_prob"])
    for lo, hi, lab in bins:
        g = dp[(dp["ml_prob"] >= lo) & (dp["ml_prob"] < hi)][fcol]
        if len(g):
            calib.append({"bucket": lab, "n": int(len(g)),
                          "up_rate": round(float((g > 0).mean()), 4),
                          "avg_ret": round(float(g.mean()), 4)})
    nn_calib = []
    dpn = d.dropna(subset=["nn_prob"])
    for lo, hi, lab in bins:
        g = dpn[(dpn["nn_prob"] >= lo) & (dpn["nn_prob"] < hi)][fcol]
        if len(g):
            nn_calib.append({"bucket": lab, "n": int(len(g)),
                             "up_rate": round(float((g > 0).mean()), 4),
                             "avg_ret": round(float(g.mean()), 4)})

    def _test_score(pcol):
        dd2 = d.dropna(subset=[pcol])
        if len(dd2) == 0:
            return None
        p = np.clip(dd2[pcol].to_numpy(), 1e-9, 1 - 1e-9)
        yy = (dd2[fcol].to_numpy() > 0).astype(float)
        return {"n": int(len(dd2)),
                "logloss": round(float(-(yy * np.log(p) + (1 - yy) * np.log(1 - p)).mean()), 4),
                "brier": round(float(((p - yy) ** 2).mean()), 4)}
    test_score = {"logreg": _test_score("ml_prob"), "nn": _test_score("nn_prob")}

    # 滚动成功率（按检验点时间序，窗口内至少 15 个有效方向样本）
    win = 40
    roll = []
    rr, mm = d["rule_dir"].to_numpy(), d["ml_dir"].to_numpy()
    ff = d[fcol].to_numpy()
    pp = d["ml_prob"].to_numpy()
    for end in range(1, n + 1):
        seg = slice(max(0, end - win), end)
        rm = rr[seg] != 0
        r_val = float((np.sign(ff[seg][rm]) == rr[seg][rm]).mean()) if rm.sum() >= 15 else np.nan
        mmask = ~np.isnan(pp[seg])
        m_val = float(((ff[seg][mmask] > 0) == (pp[seg][mmask] >= 0.5)).mean()) if mmask.sum() >= 15 else np.nan
        if end % 2 == 0 or end == n:
            roll.append({"date": d["date"].iloc[end - 1],
                         "rule": round(r_val, 4) if not np.isnan(r_val) else None,
                         "ml": round(m_val, 4) if not np.isnan(m_val) else None})

    # 累计收益曲线（E1）：事件驱动换手扣费；rule/ml/bh 主三键为扣费后净收益，*_gross 为毛收益
    step_rets = d["step_ret"].to_numpy(float)
    all_dirs = _model_dirs(d)
    _BUILTIN_DIR_COLS = {"rule_dir", "ml_dir", "nn_dir", "mom_dir", "mr_dir", "ens_dir"}
    for _dcx in [c for c in d.columns if str(c).endswith("_dir") and c not in _BUILTIN_DIR_COLS]:
        _midx = str(_dcx)[: -len("_dir")]
        if f"{_midx}_prob" in d.columns and _midx not in all_dirs:
            all_dirs[_midx] = d[_dcx].to_numpy(int)

    sim_bh = _tc.simulate(np.ones(n, int), step_rets, cfg or {}, symbol)

    def _tail_sim(dirs_seq, win: int):
        """近 win 个检验点子窗口自洽扣费（起点 1.0），用于短周期净收益（U1）。"""
        sub = d.tail(win)
        return _tc.simulate(np.asarray(dirs_seq)[-len(sub):],
                            sub["step_ret"].to_numpy(float), cfg or {}, symbol)

    bh60, bh20 = _tail_sim(np.ones(n, int), 60), _tail_sim(np.ones(n, int), 20)
    cost_stats = {"bh": {
        "gross_return": sim_bh["gross_return"], "net_return": sim_bh["net_return"],
        "net_excess": 0.0, "turnover_events": sim_bh["turnover_events"],
        "turnover_half": sim_bh["turnover_half"],
        "total_cost_bps": sim_bh["total_cost_bps"],
        "near60_net": bh60["net_return"], "near60_excess": 0.0,
        "near20_net": bh20["net_return"], "near20_excess": 0.0}}
    net_curves, gross_curves = {}, {}
    for _midx, _ddir in all_dirs.items():
        _s = _tc.simulate(_ddir, step_rets, cfg or {}, symbol)
        s60, s20 = _tail_sim(_ddir, 60), _tail_sim(_ddir, 20)
        net_curves[_midx], gross_curves[_midx] = _s["net"], _s["gross"]
        cost_stats[_midx] = {
            "gross_return": _s["gross_return"], "net_return": _s["net_return"],
            "net_excess": round(_s["net_return"] - sim_bh["net_return"], 4),
            "turnover_events": _s["turnover_events"],
            "turnover_half": _s["turnover_half"],
            "total_cost_bps": _s["total_cost_bps"],
            "near60_net": s60["net_return"],
            "near60_excess": round(s60["net_return"] - bh60["net_return"], 4),
            "near20_net": s20["net_return"],
            "near20_excess": round(s20["net_return"] - bh20["net_return"], 4)}

    _dates = d["date"].tolist()
    eq = []
    for _i in range(n):
        eq.append({
            "date": _dates[_i],
            "rule": round(float(net_curves["rule"][_i]) - 1.0, 4),
            "ml": round(float(net_curves["logreg"][_i]) - 1.0, 4),
            "bh": round(float(sim_bh["net"][_i]) - 1.0, 4),
            "rule_gross": round(float(gross_curves["rule"][_i]) - 1.0, 4),
            "ml_gross": round(float(gross_curves["logreg"][_i]) - 1.0, 4),
            "bh_gross": round(float(sim_bh["gross"][_i]) - 1.0, 4)})

    def _prob_hit(pcol: str, lo: float = 0.4, hi: float = 0.6):
        """概率列 -> 方向（>=hi 多，<=lo 空，中间中性不计），返回命中率与有效样本数。"""
        ddir = np.where(d[pcol] >= hi, 1, np.where(d[pcol] <= lo, -1, 0))
        msk = ddir != 0
        if msk.sum() == 0:
            return 0.0, 0
        hit = float((np.sign(d.loc[msk, fcol]) == ddir[msk]).mean())
        return round(hit, 4), int(msk.sum())

    mom_hit, mom_n = _prob_hit("mom_prob")
    mr_hit, mr_n = _prob_hit("mr_prob")
    ens_hit, ens_n = _prob_hit("ens_prob")

    # 近期命中率：最近 RECENT_N 个已兑现检验点（至少 20 个有效方向才给值，否则 None）
    dd = d.tail(RECENT_N)

    def _recent_dir(dir_col: str):
        msk = dd[dir_col].to_numpy() != 0
        if msk.sum() < 20:
            return None
        return round(float((np.sign(dd.loc[msk, fcol]) == dd.loc[msk, dir_col]).mean()), 4)

    def _recent_prob(pcol: str, lo: float = 0.4, hi: float = 0.6):
        ddir = np.where(dd[pcol] >= hi, 1, np.where(dd[pcol] <= lo, -1, 0))
        msk = ddir != 0
        if msk.sum() < 20:
            return None
        return round(float((np.sign(dd.loc[msk, fcol]) == ddir[msk]).mean()), 4)

    # 指数衰减加权命中率（best 选股评分）与近期有效方向数（分股表样本护栏）
    _fwd_all = d[fcol].to_numpy()
    _dirs_all = _model_dirs(d)
    decay_hit = {mid: _decay_hit(ddir, _fwd_all) for mid, ddir in _dirs_all.items()}
    recent_n = {mid: int((ddir != 0).sum()) for mid, ddir in _model_dirs(dd).items()}

    mp_recent = dd["ml_prob"].to_numpy()
    msk_ml = ~np.isnan(mp_recent)
    recent_ml = (round(float(((dd.loc[msk_ml, fcol] > 0) == (mp_recent[msk_ml] >= 0.5)).mean()), 4)
                 if msk_ml.sum() >= 20 else None)
    np_recent = dd["nn_prob"].to_numpy()
    msk_nn = ~np.isnan(np_recent)
    recent_nn = (round(float(((dd.loc[msk_nn, fcol] > 0) == (np_recent[msk_nn] >= 0.5)).mean()), 4)
                 if msk_nn.sum() >= 20 else None)
    recent = {
        "rule": _recent_dir("rule_dir"),
        "logreg": recent_ml,
        "nn": recent_nn,
        "momentum": _recent_prob("mom_prob"),
        "meanrev": _recent_prob("mr_prob"),
        "ensemble": _recent_prob("ens_prob"),
    }

    # 第三方插件模型：det 中额外的 {mid}_prob 列，统一 0.5 方向口径补全统计
    # （供 best_pick / 分股表 / pooled 同口径使用；能力分另从明细统一重算）
    _builtin_prob = {"ml_prob", "nn_prob", "mom_prob", "mr_prob", "ens_prob"}
    _extra: dict = {}
    for _pc in [c for c in d.columns if str(c).endswith("_prob") and c not in _builtin_prob]:
        _mid = str(_pc)[: -len("_prob")]
        _pa = d[_pc].to_numpy(float)
        _da = np.where(np.isnan(_pa), 0, np.where(_pa >= 0.5, 1, -1))
        _m = _da != 0
        _n = int(_m.sum())
        _hit = float((np.sign(_fwd_all)[_m] == _da[_m]).mean()) if _n else 0.0
        decay_hit[_mid] = round(_decay_hit(_da, _fwd_all), 4) if _n else None
        _pr = dd[_pc].to_numpy(float)
        _dr = np.where(np.isnan(_pr), 0, np.where(_pr >= 0.5, 1, -1))
        recent_n[_mid] = int((_dr != 0).sum())
        recent[_mid] = (round(float((np.sign(dd.loc[_dr != 0, fcol]).to_numpy()
                                     == _dr[_dr != 0]).mean()), 4)
                        if (_dr != 0).sum() >= 20 else None)
        _extra[f"{_mid}_hit_rate"] = round(_hit, 4)
        _extra[f"{_mid}_n"] = _n

    return {
        **_extra,
        "n_points": n, "rule_hit_rate": round(rule_hit, 4),
        "rule_lo": round(wilson_lower(rule_hit, int(rule_mask.sum())), 4),
        "rule_n": int(rule_mask.sum()),
        "ml_hit_rate": round(ml_hit, 4),
        "ml_lo": round(wilson_lower(ml_hit, int(ml_mask.sum())), 4),
        "ml_n": int(ml_mask.sum()),
        "nn_hit_rate": round(nn_hit, 4),
        "nn_lo": round(wilson_lower(nn_hit, int(nn_mask.sum())), 4),
        "nn_n": int(nn_mask.sum()),
        "nn_calib": nn_calib,
        "test_score": test_score,
        "mom_hit_rate": mom_hit, "mom_n": mom_n,
        "mr_hit_rate": mr_hit, "mr_n": mr_n,
        "ens_hit_rate": ens_hit, "ens_n": ens_n,
        "decay_hit": decay_hit,
        "recent_n": recent_n,
        "recent_hit": recent,
        "base_up_rate": round(base_up, 4),
        "by_rating": by_rating, "ml_calib": calib,
        "rolling": roll, "equity": eq, "cost_stats": cost_stats,
    }


# ---------------------------------------------------------------- 全股票池
WEEKLY_REFRESH_EVERY = 5  # 周度回测（研究对照）节流：缓存落后 ≤5 个交易日即复用，约每周全量一次
_WEEKLY_THROTTLE = BT_DIR / "_weekly_throttle.json"


def _load_weekly_throttle() -> dict:
    try:
        return json.loads(_WEEKLY_THROTTLE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _bt_symbol_worker(item):
    """多进程 worker（顶层、可 pickle，Windows spawn）：算单股 walk-forward 回测。
    单股缓存按 symbol 独立文件、与其余标的无耦合，可安全并行；
    内部捕获异常并返回错误 dict，保证单股失败不中断整批 map。"""
    sym, name, mcfg, btcfg, polite, force, cfg, stale_ok, kline = item
    try:
        return sym, backtest_symbol(sym, name, mcfg, btcfg, polite,
                                    force, cfg, stale_ok=stale_ok, kline=kline)
    except Exception as e:
        return sym, {"error": repr(e), "symbol": sym, "name": name}


def backtest_all(cfg: dict, force: bool = False, progress=None,
                 weekly_throttle: bool = False, *, executor=None, klines=None) -> dict:
    from .factor_runtime import prepare
    cfg = prepare(cfg,raw=klines) if klines is not None else prepare(cfg)
    mcfg = cfg["model"]
    btcfg = dict(DEFAULT_BTCFG)
    btcfg.update(cfg.get("backtest", {}))
    polite = cfg["network"].get("polite_sleep_sec", 0.4)

    # 方案A：仅当算法/模型池/股票池指纹与上次全量一致时，才允许一周内复用缓存；
    # 任一指纹变化 → stale_ok=0、全部重算（杜绝“新算法套旧战绩”）。
    fp_now = {"algo_fp": algo_fingerprint(),
              "models": list(cfg["enabled_models"]),
              "symbols": [w["symbol"].upper() for w in cfg["watchlist"]]}
    stale_ok = 0
    if weekly_throttle and not force:
        old_t = _load_weekly_throttle()
        if all(old_t.get(k) == v for k, v in fp_now.items()):
            stale_ok = WEEKLY_REFRESH_EVERY
    if weekly_throttle:
        if stale_ok:
            log.info("周度回测（研究对照·每周全量）：指纹未变，复用 %d 个交易日内缓存，逐只读取约 1 分钟",
                     WEEKLY_REFRESH_EVERY)
        else:
            last_s = _load_weekly_throttle().get("seconds")
            log.info("周度回测（研究对照·每周全量）：数据/算法已更新，全量重算 %d 只%s；也可点“刷新周度对照”手动重算",
                     len(cfg["watchlist"]),
                     f"，上次全量约 {int(last_s)} 秒" if last_s else "，约数分钟")

    t0 = time.perf_counter()
    out, frames = {}, []
    n_tot = len(cfg["watchlist"])
    # 并行度：复用 performance.parallel_workers（默认8），<=1 或单只股票回退串行
    try:
        nw = int((cfg.get("performance") or {}).get("parallel_workers", 8))
    except (TypeError, ValueError):
        nw = 8
    import multiprocessing as _mp
    nw = max(1, min(nw, n_tot, _mp.cpu_count() or 1))
    tasks = []
    for w in cfg["watchlist"]:
        sym = w["symbol"].upper()
        if klines is not None and sym not in klines:
            out[sym] = {"error": "本批日K不可用", "symbol": sym, "name": w.get("name") or sym}
            continue
        tasks.append((sym, w.get("name") or sym, mcfg, btcfg, polite, force, cfg,
                      stale_ok, None if klines is None else klines[sym]))

    def _collect(sym, r, k):
        out[sym] = r
        if "detail_df" in r:
            frames.append(r["detail_df"].assign(symbol=sym))
        if progress:
            progress(sym, r, k, n_tot)

    if executor is not None:
        for k, (sym, r) in enumerate(executor.map(_bt_symbol_worker, tasks), 1):
            _collect(sym, r, k)
    elif nw <= 1 or n_tot <= 1:
        for k, item in enumerate(tasks, 1):
            sym, r = _bt_symbol_worker(item)
            _collect(sym, r, k)
            if "error" in r:
                log.error("%s 回测失败：%s", sym, r["error"])
    else:
        from concurrent.futures import ProcessPoolExecutor
        ctx = _mp.get_context("spawn")
        k = 0
        with ProcessPoolExecutor(max_workers=nw, mp_context=ctx) as ex:
            for sym, r in ex.map(_bt_symbol_worker, tasks):
                k += 1
                _collect(sym, r, k)
                if "error" in r:
                    log.error("%s 回测失败：%s", sym, r["error"])
    pooled = _pooled(pd.concat(frames), btcfg) if frames else {}

    # 节流元信息：记录本次指纹/最旧 asof/耗时，供下次判断与进度预估
    if weekly_throttle:
        asofs = [s.get("last_date") for s in out.values() if s.get("last_date")]
        throttle = {**fp_now,
                    "last_asof": min(asofs) if asofs else None,
                    "seconds": round(time.perf_counter() - t0, 1),
                    "built_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        try:
            _WEEKLY_THROTTLE.write_text(
                json.dumps(throttle, ensure_ascii=False, indent=2),
                encoding="utf-8")
        except OSError as e:
            log.warning("周度节流元信息写入失败（不影响结果）: %r", e)
    return {"symbols": out, "pooled": pooled, "btcfg": btcfg}


def _pooled(det: pd.DataFrame, btcfg: dict) -> dict:
    h = btcfg["main_horizon"]
    fcol = f"fwd{h}"
    d = det.dropna(subset=[fcol])
    rm = d["rule_dir"] != 0
    rule_hit = float((np.sign(d.loc[rm, fcol]) == d.loc[rm, "rule_dir"]).mean())
    mlm = d["ml_dir"] != 0
    ml_hit = float((np.sign(d.loc[mlm, fcol]) == d.loc[mlm, "ml_dir"]).mean())
    nnm = d["nn_dir"] != 0
    nn_hit = float((np.sign(d.loc[nnm, fcol]) == d.loc[nnm, "nn_dir"]).mean()) if nnm.any() else 0.0
    base = float((d[fcol] > 0).mean())
    d = d.sort_values("date")
    win, roll = btcfg["rolling_window"], []
    rr, mm, ff, pp = (d["rule_dir"].to_numpy(), d["ml_dir"].to_numpy(),
                      d[fcol].to_numpy(), d["ml_prob"].to_numpy())
    dates = d["date"].to_numpy()
    for end in range(win, len(d) + 1, 3):
        seg = slice(end - win, end)
        rmk = rr[seg] != 0
        r_v = float((np.sign(ff[seg][rmk]) == rr[seg][rmk]).mean()) if rmk.sum() >= 30 else np.nan
        mmk = ~np.isnan(pp[seg])
        m_v = float(((ff[seg][mmk] > 0) == (pp[seg][mmk] >= 0.5)).mean()) if mmk.sum() >= 30 else np.nan
        if not np.isnan(r_v) or not np.isnan(m_v):
            roll.append({"date": str(dates[end - 1]),
                         "rule": round(r_v, 4) if not np.isnan(r_v) else None,
                         "ml": round(m_v, 4) if not np.isnan(m_v) else None})
    n = int(rm.sum())
    level, reasons = _credibility(len(d), rule_hit, wilson_lower(rule_hit, n),
                                  ml_hit, True)

    def _pooled_prob(pcol: str):
        ddir = np.where(d[pcol] >= 0.6, 1, np.where(d[pcol] <= 0.4, -1, 0))
        msk = ddir != 0
        if msk.sum() == 0:
            return 0.0, 0
        return round(float((np.sign(d.loc[msk, fcol]) == ddir[msk]).mean()), 4), int(msk.sum())

    mom_hit, mom_n = _pooled_prob("mom_prob")
    mr_hit, mr_n = _pooled_prob("mr_prob")
    ens_hit, ens_n = _pooled_prob("ens_prob")

    # 全池近期命中率：按日期取最近 RECENT_N 个检验日的全部样本（跨股票）
    recent_dates = sorted(d["date"].unique())[-RECENT_N:]
    dr = d[d["date"].isin(recent_dates)]

    def _precent_dir(dir_col):
        msk = dr[dir_col] != 0
        if int(msk.sum()) < 20:
            return None
        return round(float((np.sign(dr.loc[msk, fcol]) == dr.loc[msk, dir_col]).mean()), 4)

    def _precent_prob(pcol, lo=0.4, hi=0.6):
        ddir = np.where(dr[pcol] >= hi, 1, np.where(dr[pcol] <= lo, -1, 0))
        msk = ddir != 0
        if int(msk.sum()) < 20:
            return None
        return round(float((np.sign(dr.loc[msk, fcol]) == ddir[msk]).mean()), 4)

    pm = dr["ml_prob"].to_numpy()
    mk = ~np.isnan(pm)
    recent_ml = (round(float(((dr.loc[mk, fcol] > 0) == (pm[mk] >= 0.5)).mean()), 4)
                 if int(mk.sum()) >= 20 else None)
    pn = dr["nn_prob"].to_numpy()
    nkn = ~np.isnan(pn)
    recent_nn = (round(float(((dr.loc[nkn, fcol] > 0) == (pn[nkn] >= 0.5)).mean()), 4)
                 if int(nkn.sum()) >= 20 else None)
    recent = {"rule": _precent_dir("rule_dir"), "logreg": recent_ml, "nn": recent_nn,
              "momentum": _precent_prob("mom_prob"),
              "meanrev": _precent_prob("mr_prob"),
              "ensemble": _precent_prob("ens_prob")}

    # 第三方插件模型（全池，统一 0.5 方向口径；近期窗口同样护栏 20）
    _builtin_prob = {"ml_prob", "nn_prob", "mom_prob", "mr_prob", "ens_prob"}
    _pextra: dict = {}
    for _pc in [c for c in d.columns if str(c).endswith("_prob") and c not in _builtin_prob]:
        _mid = str(_pc)[: -len("_prob")]
        _pa = d[_pc].to_numpy(float)
        _da = np.where(np.isnan(_pa), 0, np.where(_pa >= 0.5, 1, -1))
        _m = _da != 0
        _pextra[f"{_mid}_hit_rate"] = (round(float((np.sign(d.loc[_m, fcol]) == _da[_m]).mean()), 4)
                                        if _m.any() else 0.0)
        _pextra[f"{_mid}_n"] = int(_m.sum())
        if _pc in dr.columns:
            _pr = dr[_pc].to_numpy(float)
            _dx = np.where(np.isnan(_pr), 0, np.where(_pr >= 0.5, 1, -1))
            recent[_mid] = (round(float((np.sign(dr.loc[_dx != 0, fcol]).to_numpy()
                                         == _dx[_dx != 0]).mean()), 4)
                            if int((_dx != 0).sum()) >= 20 else None)
        else:
            recent[_mid] = None

    return {**_pextra,
            "n_points": int(len(d)), "rule_hit_rate": round(rule_hit, 4),
            "rule_lo": round(wilson_lower(rule_hit, n), 4), "rule_n": n,
            "ml_hit_rate": round(ml_hit, 4), "ml_n": int(mlm.sum()),
            "nn_hit_rate": round(nn_hit, 4), "nn_n": int(nnm.sum()),
            "mom_hit_rate": mom_hit, "mom_n": mom_n,
            "mr_hit_rate": mr_hit, "mr_n": mr_n,
            "ens_hit_rate": ens_hit, "ens_n": ens_n,
            "recent_hit": recent,
            "base_up_rate": round(base, 4), "rolling": roll,
            "credibility_level": level, "reasons": reasons}
