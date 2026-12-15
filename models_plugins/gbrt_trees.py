"""梯度提升回归树插件（参考 GitHub 上 GBDT/GBRT from scratch，纯 numpy 轻量重写）。

- gbrt 梯度提升回归树：滚动窗口，从均值出发，逐轮用浅回归树拟合“残差”（平方损失的负梯度），
  累加更新对未来 20 日收益率的预测；非线性、可捕捉因子交互，固定温度转上涨概率。

口径与安全（与其它插件一致）：
- 只用截至当日的因子；标签只取在当日之前已兑现的样本（j <= t-1-20），严禁未来函数；
  数据不足返回 np.nan，由主程序按缺失处理。
- 仅用 numpy、不联网；为控制滚动重训成本，树深=2、候选阈值取分位数。
参考：sklearn GradientBoostingRegressor；Ethen8181/machine-learning GBM；Freemanzxp GBDT_Simple_Tutorial（GitHub）。
"""
import numpy as np

API_VERSION = 1

HORIZON = 20
MIN_TRAIN = 90
WIN = 300          # 训练窗口
RETRAIN = 10       # 每隔多少交易日重训
TREES = 20         # 提升轮数（树的个数）
DEPTH = 2          # 单棵树深度（浅树，控制成本）
LEARN = 0.1        # 学习率（shrinkage）
NQ = 8             # 每特征候选阈值的分位点个数
MIN_LEAF = 12      # 叶子最小样本数
TEMP = 0.10        # 预测 20 日收益 -> 概率的固定温度


def _feature_matrix(dfi) -> np.ndarray:
    """自包含构造 8 个 [-1,1] 因子（同口径，最长回溯 120 日）。"""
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


def _future_ret(close: np.ndarray, h: int) -> np.ndarray:
    t = len(close)
    out = np.full(t, np.nan)
    out[:t - h] = close[h:] / close[:t - h] - 1.0
    return out


def _train_cand(i, X, lab, valid, idx, win):
    cand = np.where(valid & (idx <= i - 1 - HORIZON) & ~np.isnan(lab))[0]
    return cand[-win:]


def _best_split(X, g):
    """遍历特征×分位阈值，返回最小加权 SSE 的 (sse, feature, threshold)。"""
    n = len(g)
    sg, qg = g.sum(), (g * g).sum()
    qs = np.linspace(0.1, 0.9, NQ)
    best = (np.inf, -1, 0.0)
    for j in range(X.shape[1]):
        th = np.unique(np.quantile(X[:, j], qs))
        if th.size == 0:
            continue
        msk = X[:, j, None] <= th[None, :]            # n x nth
        nL = msk.sum(axis=0)
        sL = (g[:, None] * msk).sum(axis=0)
        qL = ((g * g)[:, None] * msk).sum(axis=0)
        nR, sR, qR = n - nL, sg - sL, qg - qL
        with np.errstate(invalid="ignore", divide="ignore"):
            sse = qL - np.where(nL > 0, sL * sL / nL, 0.0) \
                + qR - np.where(nR > 0, sR * sR / nR, 0.0)
        sse = np.where((nL >= MIN_LEAF) & (nR >= MIN_LEAF), sse, np.inf)
        k = int(np.argmin(sse))
        if sse[k] < best[0]:
            best = (float(sse[k]), j, float(th[k]))
    return best


def _build_tree(X, g, depth):
    """深度优先构建回归树；节点=('N',feat,th,left,right)，叶=('L',value)。"""
    if depth <= 0 or len(g) < 2 * MIN_LEAF:
        return ("L", float(g.mean()))
    sse, j, th = _best_split(X, g)
    if j < 0 or not np.isfinite(sse):
        return ("L", float(g.mean()))
    lm = X[:, j] <= th
    if lm.sum() < MIN_LEAF or (~lm).sum() < MIN_LEAF:
        return ("L", float(g.mean()))
    return ("N", j, th,
            _build_tree(X[lm], g[lm], depth - 1),
            _build_tree(X[~lm], g[~lm], depth - 1))


def _tree_pred(x, node) -> float:
    if node[0] == "L":
        return node[1]
    _, j, th, lf, rt = node
    return _tree_pred(x, lf) if x[j] <= th else _tree_pred(x, rt)


def _fit_gbrt(Xtr, rtr):
    init = float(rtr.mean())
    pred = np.full(len(rtr), init)
    trees = []
    for _ in range(TREES):
        node = _build_tree(Xtr, rtr - pred, DEPTH)
        upd = np.array([_tree_pred(x, node) for x in Xtr])
        pred = pred + LEARN * upd
        trees.append(node)
    return ("gbrt", init, trees)


def _pred_gbrt(x, m):
    _, init, trees = m
    r = init + LEARN * sum(_tree_pred(x, nd) for nd in trees)
    z = np.clip(r / TEMP, -6, 6)
    return 1.0 / (1.0 + np.exp(-z))


def gbrt_probs(dfi, ctx=None):
    """梯度提升回归树：每 RETRAIN 日滚动重训，中间沿用，残差提升预测收益转概率。"""
    _ctx_x = (ctx or {}).get("x") if isinstance(ctx, dict) else None
    X = _ctx_x if _ctx_x is not None else _feature_matrix(dfi)
    close = dfi["close"].to_numpy(float)
    t = len(close)
    lab = _future_ret(close, HORIZON)
    valid = ~np.isnan(X).any(axis=1)
    idx = np.arange(t)
    probs = np.full(t, np.nan)
    model = None
    for i in range(t):
        if model is None or i % RETRAIN == 0:
            cand = _train_cand(i, X, lab, valid, idx, WIN)
            if len(cand) >= MIN_TRAIN:
                model = _fit_gbrt(X[cand], lab[cand])
        if model is not None and valid[i]:
            probs[i] = _pred_gbrt(X[i], model)
    return probs


PLUGIN_MODELS = [
    {
        "id": "gbrt",
        "name": "梯度提升回归树（GBRT）",
        "short": "梯度提升树",
        "kind": "vector",
        "entry": "gbrt_probs",
        "desc": "参考 sklearn GradientBoostingRegressor：从均值出发，逐轮用深度2回归树拟合残差，"
                "学习率收缩累加，非线性、能捕捉因子交互；与 AdaBoost（样本加权决策桩）机制不同。",
        "ref": "GitHub GBDT from scratch（Ethen8181、Freemanzxp GBDT_Simple_Tutorial）",
        "style": "非线性、树集成提升",
        "default_enabled": True,
    },
]
