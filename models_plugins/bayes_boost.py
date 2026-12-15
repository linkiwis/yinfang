"""贝叶斯与提升模型插件（参考 GitHub/sklearn 开源股票方向预测，纯 numpy 轻量重写）。

包含两个 vector（规则向量化、整段无未来函数）模型：
- nb   高斯朴素贝叶斯：对每类的因子分布分别建高斯模型（生成式），按 Bayes 后验得上涨概率；
- ada  AdaBoost 决策桩：加权训练若干“单因子 + 阈值”弱分类器并逐轮提升（boosting），
        按加权投票比例得上涨概率。

口径与安全（与 classic_ml 一致）：
- 只用截至当日的因子；训练标签为“未来 20 日涨跌”，且只取在当日之前已兑现的样本（j ≤ t-1-20），
  绝不使用未兑现标签、严禁 shift(-n) 进入训练；数据不足 / 单类返回 np.nan，由主程序按缺失处理。
- 仅用 numpy；特征全部映射到 [-1,1]。
参考：sklearn GaussianNB / AdaBoostClassifier；GitHub 上价格方向预测的常见对比模型。
"""
import numpy as np

API_VERSION = 1

HORIZON = 20
MIN_TRAIN = 60
NB_WIN = 504          # 朴素贝叶斯训练窗口（约 2 年，实盘自动退到可用长度）
NB_RETRAIN = 5
ADA_WIN = 504         # AdaBoost 训练窗口
ADA_RETRAIN = 5
ADA_T = 30            # 提升轮数（弱分类器个数）
ADA_NQ = 16           # 每特征候选阈值的分位点个数


def _feature_matrix(dfi) -> np.ndarray:
    """自包含构造 8 个 [-1,1] 因子（与 classic_ml._feature_matrix 同口径，最长回溯 120 日）。"""
    c = dfi["close"]
    cv = c.to_numpy(float)
    ma5 = dfi["ma5"].to_numpy(float)
    ma20 = dfi["ma20"].to_numpy(float)
    ma60 = dfi["ma60"].to_numpy(float)

    s = np.vstack([np.sign(cv - ma20), np.sign(cv - ma60),
                   np.sign(ma5 - ma20), np.sign(ma20 - ma60)])
    with np.errstate(invalid="ignore", divide="ignore"):
        f1 = np.nansum(s, axis=0) / np.sum(~np.isnan(s), axis=0)

    f2 = np.clip(dfi["macd_hist"].to_numpy(float) / (cv * 0.01), -1, 1)
    f3 = np.clip((dfi["rsi"].to_numpy(float) - 50) / 50, -1, 1)
    f4 = np.clip((dfi["k"].to_numpy(float) - 50) / 50, -1, 1)
    f5 = np.clip(dfi["boll_pos"].to_numpy(float) * 2 - 1, -1, 1)
    r20 = (c / c.shift(20) - 1).to_numpy(float)
    f6 = np.clip(np.tanh(r20 / 0.08), -1, 1)

    chg = dfi["pct_chg"].fillna(0).to_numpy(float)
    vr = dfi["vol_ratio"].to_numpy(float)
    f7 = np.select([(chg > 0) & (vr > 1.2), (chg < 0) & (vr > 1.2),
                    chg > 0, chg < 0], [1.0, -1.0, 0.3, -0.3], default=0.0)

    hi = c.rolling(120).max()
    lo = c.rolling(120).min()
    rng = (hi - lo).replace(0, np.nan)
    pos = ((c - lo) / rng).clip(0, 1)
    f8 = np.clip((pos.to_numpy(float) - 0.5) * 2, -1, 1)

    return np.column_stack([np.clip(f1, -1, 1), f2, f3, f4, f5, f6, f7, f8])


def _future_up(close: np.ndarray, h: int) -> np.ndarray:
    """未来 h 日上涨标签（1/0），向量化；末尾 h 个为 NaN（尚未兑现）。"""
    t = len(close)
    out = np.full(t, np.nan)
    out[:t - h] = (close[h:] > close[:t - h]).astype(float)
    return out


def _train_cand(i, X, ys, valid, idx, win):
    """时点 i 的训练样本：因子成熟、标签已兑现（j≤i-1-HORIZON），取最近 win 个。"""
    cand = np.where(valid & (idx <= i - 1 - HORIZON) & ~np.isnan(ys))[0]
    return cand[-win:]


# ---------------- 高斯朴素贝叶斯 ----------------

def _fit_gaussnb(Xtr, ytr):
    """每类先验（log）与各维高斯参数 μ、σ²（加方差平滑）。返回 {class: (logprior,mu,var)}。"""
    eps = 1e-9 * float(Xtr.var(axis=0).max())
    out = {}
    for cls in (-1, 1):
        Xc = Xtr[ytr == cls]
        out[cls] = (np.log(len(Xc) / len(ytr)),
                    Xc.mean(axis=0), Xc.var(axis=0) + eps)
    return out


def _gaussnb_predict(x, par) -> float:
    lp = {}
    for cls in (-1, 1):
        logprior, mu, va = par[cls]
        lp[cls] = logprior + np.sum(
            -0.5 * np.log(2 * np.pi * va) - 0.5 * (x - mu) ** 2 / va)
    m = max(lp.values())
    up = np.exp(lp[1] - m)
    dn = np.exp(lp[-1] - m)
    return float(up / (up + dn))


def gaussnb_probs(dfi, ctx=None) -> np.ndarray:
    """高斯朴素贝叶斯：每 NB_RETRAIN 个交易日滚动重训，中间沿用，Bayes 后验转概率。"""
    _ctx_x = (ctx or {}).get("x") if isinstance(ctx, dict) else None
    X = _ctx_x if _ctx_x is not None else _feature_matrix(dfi)
    close = dfi["close"].to_numpy(float)
    t = len(close)
    up = _future_up(close, HORIZON)
    ys = np.where(np.isnan(up), np.nan, 2.0 * up - 1.0)
    valid = ~np.isnan(X).any(axis=1)
    idx = np.arange(t)
    probs = np.full(t, np.nan)
    par = None
    for i in range(t):
        if par is None or i % NB_RETRAIN == 0:
            cand = _train_cand(i, X, ys, valid, idx, NB_WIN)
            if len(cand) >= MIN_TRAIN:
                ytr = ys[cand]
                if len(np.unique(ytr)) >= 2:
                    par = _fit_gaussnb(X[cand], ytr)
        if par is not None and valid[i]:
            probs[i] = _gaussnb_predict(X[i], par)
    return probs


# ---------------- AdaBoost 决策桩 ----------------

def _fit_adaboost(Xtr, ytr):
    """离散 AdaBoost：加权找最佳“单因子阈值桩”，逐轮降权被正确分类的样本。返回桩列表。"""
    n, nf = Xtr.shape
    w = np.full(n, 1.0 / n)
    qs = np.linspace(0.1, 0.9, ADA_NQ)
    stumps = []
    for _ in range(ADA_T):
        best = None          # (err, feature, threshold, polarity)
        for j in range(nf):
            th = np.unique(np.quantile(Xtr[:, j], qs))
            cmp = np.where(Xtr[:, j, None] <= th[None, :], -1.0, 1.0)  # n×nth
            wrong = cmp != ytr[:, None]
            ep = w @ wrong
            en = w @ (~wrong)
            kp, kn = int(np.argmin(ep)), int(np.argmin(en))
            if best is None or ep[kp] < best[0]:
                best = (float(ep[kp]), j, float(th[kp]), 1)
            if en[kn] < best[0]:
                best = (float(en[kn]), j, float(th[kn]), -1)
        if best is None or best[0] >= 0.5:
            break
        err, j, th, pol = best
        err = min(max(err, 1e-10), 1 - 1e-10)
        alpha = 0.5 * np.log((1.0 - err) / err)
        pred = pol * np.where(Xtr[:, j] <= th, -1.0, 1.0)
        w = w * np.exp(-alpha * ytr * pred)
        w = w / w.sum()
        stumps.append((j, th, pol, alpha))
    return stumps


def _ada_predict(x, stumps) -> float:
    """上涨概率＝投 +1 的桩权重 / 总桩权重（sklearn 式加权投票比例）。"""
    sp = sm = 0.0
    for j, th, pol, alpha in stumps:
        h = pol * (-1.0 if x[j] <= th else 1.0)
        if h > 0:
            sp += alpha
        else:
            sm += alpha
    tot = sp + sm
    return float(sp / tot) if tot > 0 else 0.5


def adaboost_probs(dfi, ctx=None) -> np.ndarray:
    """AdaBoost 决策桩：每 ADA_RETRAIN 个交易日滚动重训，中间沿用，加权投票转概率。"""
    _ctx_x = (ctx or {}).get("x") if isinstance(ctx, dict) else None
    X = _ctx_x if _ctx_x is not None else _feature_matrix(dfi)
    close = dfi["close"].to_numpy(float)
    t = len(close)
    up = _future_up(close, HORIZON)
    ys = np.where(np.isnan(up), np.nan, 2.0 * up - 1.0)
    valid = ~np.isnan(X).any(axis=1)
    idx = np.arange(t)
    probs = np.full(t, np.nan)
    stumps = None
    for i in range(t):
        if stumps is None or i % ADA_RETRAIN == 0:
            cand = _train_cand(i, X, ys, valid, idx, ADA_WIN)
            if len(cand) >= MIN_TRAIN:
                ytr = ys[cand]
                if len(np.unique(ytr)) >= 2:
                    stumps = _fit_adaboost(X[cand], ytr)
        if stumps is not None and valid[i]:
            probs[i] = _ada_predict(X[i], stumps)
    return probs


PLUGIN_MODELS = [
    {
        "id": "nb",
        "name": "高斯朴素贝叶斯（GNB）",
        "short": "朴素贝叶斯",
        "kind": "vector",
        "entry": "gaussnb_probs",
        "desc": "参考 sklearn GaussianNB：假设各因子在涨/跌两类下分别服从高斯分布，"
                "用 Bayes 后验比较两类概率；生成式、对单维分布建模、对尺度不敏感。",
        "ref": "GitHub/sklearn GaussianNB（价格方向预测常见基准）",
        "style": "生成式、朴素贝叶斯",
        "default_enabled": True,
    },
    {
        "id": "ada",
        "name": "自适应提升（AdaBoost 决策桩）",
        "short": "提升决策桩",
        "kind": "vector",
        "entry": "adaboost_probs",
        "desc": "参考 sklearn AdaBoostClassifier：逐轮训练“单因子阈值”弱分类器，"
                "把上一轮判错的样本加权后再学（boosting），最后按权重投票；擅长组合弱信号。",
        "ref": "GitHub/sklearn AdaBoostClassifier（股票方向预测常见模型）",
        "style": "boosting、决策桩集成",
        "default_enabled": True,
    },
]
