"""线性经典模型插件（参考 GitHub/sklearn 开源股票方向预测，纯 numpy 轻量重写）。

包含五个 vector（规则向量化、整段无未来函数）模型：
- ridge      岭回归：滚动窗口闭式解的 L2 线性回归，直接拟合未来 20 日收益率；
- lda        线性判别分析：按两类均值与共享类内协方差求判别方向（生成式线性分类）；
- perceptron 感知机：最古老的在线线性分类，仅对误分类样本做更新；
- pcr        主成分回归：先 PCA/SVD 降维再最小二乘，去除因子共线后预测收益；
- rda        正则判别分析（Friedman RDA）：在 LDA（共享协方差）与 QDA（各类独立协方差）间正则插值并岭收缩，
             训练窗内时间验证自适应选参，λ→0 即 LDA，小样本/高相关下比 LDA/QDA 更稳。

口径与安全（与 classic_ml / bayes_boost 一致）：
- 只用截至当日的因子；标签为“未来 20 日涨跌/收益”，只取在当日之前已兑现的样本（j <= t-1-20），
  绝不使用未兑现标签、严禁 shift(-n)；数据不足/单类返回 np.nan，由主程序按缺失处理。
- 仅用 numpy；特征全部映射到 [-1,1]；回归类用固定温度把预测收益映射为上涨概率。
参考：sklearn Ridge / LinearDiscriminantAnalysis / Perceptron / PCR；GitHub 股票方向预测常见对比模型。
"""
import numpy as np

API_VERSION = 1

HORIZON = 20
MIN_TRAIN = 60
WIN = 504          # 训练窗口（约 2 年）
RETRAIN = 5        # 每隔多少交易日重训
RET_TEMP = 0.10    # 回归类：预测 20 日收益 -> 概率的固定温度

RIDGE_L2 = 1.0
LDA_REG = 1e-2
PERC_EPOCHS = 15
PERC_TEMP = 1.5
PCR_K = 4

RDA_LAMS = (0.0, 0.25, 0.5, 0.75, 1.0)
RDA_GAMS = (0.0, 0.05, 0.15)


def _feature_matrix(dfi) -> np.ndarray:
    """自包含构造 8 个 [-1,1] 因子（与 classic_ml / bayes_boost 同口径，最长回溯 120 日）。"""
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
    t = len(close)
    out = np.full(t, np.nan)
    out[:t - h] = (close[h:] > close[:t - h]).astype(float)
    return out


def _future_ret(close: np.ndarray, h: int) -> np.ndarray:
    """未来 h 日收益率（连续值），末尾 h 个为 NaN。"""
    t = len(close)
    out = np.full(t, np.nan)
    out[:t - h] = close[h:] / close[:t - h] - 1.0
    return out


def _train_cand(i, X, lab, valid, idx, win):
    cand = np.where(valid & (idx <= i - 1 - HORIZON) & ~np.isnan(lab))[0]
    return cand[-win:]


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -6, 6)))


def _ctx_x(ctx):
    """统一因子矩阵入口：ctx 里带 x 时优先使用，否则返回 None 由调用方重建 8 因子。"""
    return (ctx or {}).get("x") if isinstance(ctx, dict) else None


def _roll(dfi, kind, fit_fn, pred_fn, x=None):
    """通用滚动：每 RETRAIN 日重训、中间沿用；kind='ret' 回归收益，否则分类涨跌。"""
    X = x if x is not None else _feature_matrix(dfi)
    close = dfi["close"].to_numpy(float)
    t = len(close)
    if kind == "ret":
        lab = _future_ret(close, HORIZON)
    else:
        up = _future_up(close, HORIZON)
        lab = np.where(np.isnan(up), np.nan, 2.0 * up - 1.0)
    valid = ~np.isnan(X).any(axis=1)
    idx = np.arange(t)
    probs = np.full(t, np.nan)
    model = None
    for i in range(t):
        if model is None or i % RETRAIN == 0:
            cand = _train_cand(i, X, lab, valid, idx, WIN)
            if len(cand) >= MIN_TRAIN:
                m = fit_fn(X[cand], lab[cand])
                if m is not None:
                    model = m
        if model is not None and valid[i]:
            probs[i] = pred_fn(X[i], model)
    return probs


# ---------------- ridge ----------------

def _fit_ridge(Xtr, rtr):
    Xa = np.column_stack([Xtr, np.ones(len(Xtr))])
    p = Xa.shape[1]
    pen = RIDGE_L2 * np.eye(p)
    pen[-1, -1] = 0.0          # 不正则截距
    try:
        w = np.linalg.solve(Xa.T @ Xa + pen, Xa.T @ rtr)
    except np.linalg.LinAlgError:
        return None
    return ("ridge", w)


def _pred_ridge(x, m):
    w = m[1]
    r = x @ w[:-1] + w[-1]
    return _sigmoid(r / RET_TEMP)


# ---------------- lda ----------------

def _fit_lda(Xtr, ytr):
    if len(np.unique(ytr)) < 2:
        return None
    X1, X0 = Xtr[ytr == 1], Xtr[ytr == -1]
    if len(X1) < 2 or len(X0) < 2:
        return None
    mu1, mu0 = X1.mean(0), X0.mean(0)
    p1 = len(X1) / len(ytr)
    C1 = np.cov(X1, rowvar=False, bias=True)
    C0 = np.cov(X0, rowvar=False, bias=True)
    C = p1 * C1 + (1 - p1) * C0 + LDA_REG * np.eye(Xtr.shape[1])
    try:
        w = np.linalg.solve(C, mu1 - mu0)
    except np.linalg.LinAlgError:
        return None
    b = -0.5 * (mu1 + mu0) @ w + np.log(p1 / (1 - p1))
    return ("lda", w, b)


def _pred_lda(x, m):
    _, w, b = m
    return _sigmoid(x @ w + b)


# ---------------- perceptron ----------------

def _fit_perceptron(Xtr, ytr):
    if len(np.unique(ytr)) < 2:
        return None
    Xa = np.column_stack([Xtr, np.ones(len(Xtr))])
    w = np.zeros(Xa.shape[1])
    for _ in range(PERC_EPOCHS):
        mis = ytr * (Xa @ w) <= 0
        if not mis.any():
            break
        w += (ytr[mis, None] * Xa[mis]).sum(axis=0)
    # 感知机只学到判别方向、权重尺度随样本数无界；按法向量长度归一化，
    # 使输出为带符号距离，固定温度转概率才不致随样本增多而过度自信。
    nw = float(np.linalg.norm(w[:-1]))
    if nw > 1e-8:
        w = w / nw
    return ("perc", w)


def _pred_perceptron(x, m):
    w = m[1]
    s = np.append(x, 1.0) @ w
    return _sigmoid(s / PERC_TEMP)


# ---------------- pcr ----------------

def _fit_pcr(Xtr, rtr):
    mu = Xtr.mean(0)
    Xc = Xtr - mu
    k = min(PCR_K, Xtr.shape[1])
    try:
        V = np.linalg.svd(Xc, full_matrices=False)[2]   # V^T，行为主成分
    except np.linalg.LinAlgError:
        return None
    Vk = V[:k].T                                       # nf x k
    Z = Xc @ Vk
    ymean = rtr.mean()
    yc = rtr - ymean
    try:
        beta = np.linalg.solve(Z.T @ Z + 1e-6 * np.eye(k), Z.T @ yc)
    except np.linalg.LinAlgError:
        return None
    return ("pcr", mu, Vk, beta, ymean)


def _pred_pcr(x, m):
    _, mu, Vk, beta, ymean = m
    r = ymean + (x - mu) @ Vk @ beta
    return _sigmoid(r / RET_TEMP)


# ---------------- rda ----------------

def _class_stats(X, y01):
    covs, mus, pis = {}, {}, {}
    for c in (0, 1):
        Xc = X[y01 == c]
        mus[c] = Xc.mean(0); pis[c] = len(Xc) / len(y01)
        X0 = Xc - mus[c]
        covs[c] = (X0.T @ X0) / max(len(Xc), 1)
    return covs, mus, pis


def _rda_covs(covs, pis, p, lam, gam):
    Sigma = sum(pis[c] * covs[c] for c in (0, 1))   # LDA 共享协方差
    out = {}
    for c in (0, 1):
        S = lam * covs[c] + (1 - lam) * Sigma
        tr = np.trace(S) / p
        out[c] = (1 - gam) * S + gam * tr * np.eye(p) + 1e-8 * np.eye(p)
    return out


def _rda_logpost(mus, pis, Sc, X):
    """批量二次判别对数后验（未归一），返回 (m,2)。"""
    X = np.atleast_2d(X)
    G = np.zeros((len(X), 2))
    for c in (0, 1):
        S = Sc[c]; Sinv = np.linalg.inv(S); d = X - mus[c]
        q = np.einsum("ij,jk,ik->i", d, Sinv, d)
        G[:, c] = np.log(pis[c] + 1e-12) - 0.5 * np.linalg.slogdet(S)[1] - 0.5 * q
    return G


def _fit_rda(Xtr, ytr):
    y = (ytr > 0).astype(int)
    if len(np.unique(y)) < 2:
        return None
    p = Xtr.shape[1]
    cut = int(len(y) * 0.7)
    if len(y) - cut < 40:
        covs, mus, pis = _class_stats(Xtr, y)
        return ("rda", mus, pis, _rda_covs(covs, pis, p, 0.0, 0.05))
    covs, mus, pis = _class_stats(Xtr[:cut], y[:cut])
    Xv, yv = Xtr[cut:], y[cut:]
    best = None
    for lam in RDA_LAMS:
        for gam in RDA_GAMS:
            Sc = _rda_covs(covs, pis, p, lam, gam)
            Lv = _rda_logpost(mus, pis, Sc, Xv)
            pr = _sigmoid(Lv[:, 1] - Lv[:, 0])
            hit = ((pr > .5) == yv.astype(bool)).mean()
            key = (hit, -lam, -gam)          # tie 取 λ 小（更接近 LDA、稳）
            if best is None or key > best[0]:
                best = (key, lam, gam)
    _, lam, gam = best
    covs, mus, pis = _class_stats(Xtr, y)
    return ("rda", mus, pis, _rda_covs(covs, pis, p, lam, gam))


def _pred_rda(x, m):
    _, mus, pis, Sc = m
    G = _rda_logpost(mus, pis, Sc, x.reshape(1, -1))[0]
    return _sigmoid(G[1] - G[0])


def ridge_probs(dfi, ctx=None):
    return _roll(dfi, "ret", _fit_ridge, _pred_ridge, _ctx_x(ctx))


def lda_probs(dfi, ctx=None):
    return _roll(dfi, "cls", _fit_lda, _pred_lda, _ctx_x(ctx))


def perceptron_probs(dfi, ctx=None):
    return _roll(dfi, "cls", _fit_perceptron, _pred_perceptron, _ctx_x(ctx))


def pcr_probs(dfi, ctx=None):
    return _roll(dfi, "ret", _fit_pcr, _pred_pcr, _ctx_x(ctx))


def rda_probs(dfi, ctx=None):
    return _roll(dfi, "cls", _fit_rda, _pred_rda, _ctx_x(ctx))


PLUGIN_MODELS = [
    {
        "id": "ridge",
        "name": "岭回归（Ridge）",
        "short": "岭回归",
        "kind": "vector",
        "entry": "ridge_probs",
        "desc": "参考 sklearn Ridge：滚动约2年窗口，用 L2 正则闭式解直接拟合未来20日收益率，"
                "正则压缩系数、抑制多因子共线下的过拟合；预测收益再转上涨概率。",
        "ref": "GitHub/sklearn Ridge（股票方向预测常见基准）",
        "style": "线性回归、L2 正则",
        "default_enabled": True,
    },
    {
        "id": "lda",
        "name": "线性判别分析（LDA）",
        "short": "线性判别",
        "kind": "vector",
        "entry": "lda_probs",
        "desc": "参考 sklearn LinearDiscriminantAnalysis：按涨/跌两类均值与共享类内协方差求判别方向，"
                "协方差收缩保证稳定；生成式线性分类，与朴素贝叶斯（假设因子独立）互补。",
        "ref": "GitHub/sklearn LDA（股票方向预测常见模型）",
        "style": "生成式、线性判别",
        "default_enabled": True,
    },
    {
        "id": "perceptron",
        "name": "感知机（Perceptron）",
        "short": "感知机",
        "kind": "vector",
        "entry": "perceptron_probs",
        "desc": "参考 sklearn Perceptron：最古老的在线线性分类，只在判错时按样本方向更新权重，"
                "多轮收敛；无间隔概率项，固定温度转概率，作为线性基线。",
        "ref": "GitHub/sklearn Perceptron（经典线性基线）",
        "style": "在线、线性分类",
        "default_enabled": True,
    },
    {
        "id": "pcr",
        "name": "主成分回归（PCR）",
        "short": "主成分回归",
        "kind": "vector",
        "entry": "pcr_probs",
        "desc": "主成分回归：先对因子中心化并 SVD 取前4主成分（去共线、降噪），再在低维得分上"
                "最小二乘拟合未来收益；低秩表示，与岭回归全特征正则形成对照。",
        "ref": "GitHub Principal Component Regression（统计学习常见模型）",
        "style": "降维、低秩回归",
        "default_enabled": True,
    },
    {
        "id": "rda",
        "name": "正则判别分析（RDA）",
        "short": "正则判别",
        "kind": "vector",
        "entry": "rda_probs",
        "desc": "参考 Friedman Regularized Discriminant Analysis（LDA/QDA 的正则泛化）："
                "协方差在'类内独立(QDA)'与'全类共享(LDA)'间按 λ 插值、再按 γ 岭收缩；"
                "在训练窗最近段做时间验证自适应选 λ/γ，λ→0 即稳健的 LDA，"
                "对高相关因子与小样本比 LDA/QDA 更稳，非线性二次边界。",
        "ref": "Friedman RDA（1989）；GitHub 判别分析对比模型",
        "style": "生成式、正则二次判别",
        "default_enabled": True,
    },
]
