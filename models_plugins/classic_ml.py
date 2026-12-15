"""经典机器学习模型插件（参考 GitHub/sklearn 开源股票方向预测，纯 numpy 轻量重写）。

包含两个 vector（规则向量化、整段无未来函数）模型：
- knn  K 近邻：找历史上因子形态最相似的 K 个交易日，按距离加权其已兑现的 20 日涨跌；
- svm  线性大间隔：滚动窗口拟合线性 SVM（hinge 损失 + L2），固定温度转上涨概率。

口径与安全：
- 只用截至当日的因子；训练标签为"未来 20 日涨跌"，且只取在当日之前已兑现的样本（j ≤ t-1-20），
  绝不使用未兑现标签、严禁 shift(-n) 进入训练；数据不足返回 np.nan，由主程序按缺失处理。
- 不依赖 sklearn（本机未安装），仅用 numpy；特征全部映射到 [-1,1]，KNN/SVM 尺度自洽。
参考：sklearn KNeighborsClassifier / LinearSVC；GitHub 上价格方向预测的常见对比模型。
"""
import numpy as np

API_VERSION = 1

HORIZON = 20          # 与回测 main_horizon 对齐
KNN_K = 25            # 近邻数
KNN_PRIOR = 2.0       # 概率收缩的等效先验样本数（避免小样本输出绝对 0/1、过度自信）
SVM_RETRAIN = 5       # 每隔多少交易日重训
SVM_WIN = 504         # 训练窗口（约 2 年）
SVM_EPOCHS = 60
SVM_L2 = 1e-3
SVM_TEMP = 1.2        # margin -> 概率的固定温度（非严格 Platt 校准）


def _feature_matrix(dfi) -> np.ndarray:
    """自包含构造 8 个 [-1,1] 因子（与 backtest.factor_matrix 近似同源，但不依赖它）。

    所有因子最长回溯 120 日：回测窗口约 3 年、实盘单次 lookback_days=260，两者都能满足，
    避免长窗口特征在实盘短数据上无法成熟、最新概率缺失。
    """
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

    # 120 日区间位置（自算，最长回溯 120；不用 252 日高低）：实盘单次只加载
    # lookback_days=260 根，若用 252 日特征会导致没有“特征成熟且未来20日已兑现”的
    # 历史样本，KNN/SVM 最新概率变 NaN；120 日窗口在回测/实盘下都有充足样本。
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


def knn_probs(dfi, ctx=None) -> np.ndarray:
    """K 近邻：历史因子形态最相似的 K 个已兑现样本，距离加权平均其上涨标签。"""
    _ctx_x = (ctx or {}).get("x") if isinstance(ctx, dict) else None
    X = _ctx_x if _ctx_x is not None else _feature_matrix(dfi)
    close = dfi["close"].to_numpy(float)
    t = len(close)
    fut = _future_up(close, HORIZON)
    valid = ~np.isnan(X).any(axis=1)
    idx_all = np.arange(t)
    probs = np.full(t, np.nan)
    for i in range(t):
        if not valid[i]:
            continue
        cand = np.where(valid & (idx_all <= i - 1 - HORIZON)
                        & ~np.isnan(fut))[0]
        if len(cand) < KNN_K:
            continue
        d = ((X[cand] - X[i]) ** 2).sum(axis=1)
        kk = min(KNN_K, len(cand))
        sel = np.argpartition(d, kk - 1)[:kk]
        w = 1.0 / (np.sqrt(d[sel]) + 1e-6)
        raw = float((w * fut[cand[sel]]).sum() / w.sum())
        # 轻度贝叶斯收缩：等效 KNN_PRIOR 个 0.5 先验，避免近邻全同向时输出绝对 0/1
        ws = float(w.sum())
        probs[i] = (ws * raw + KNN_PRIOR * 0.5) / (ws + KNN_PRIOR)
    return probs


def _fit_linsvm(Xa: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """全批量 hinge 次梯度拟合线性 SVM（含截距列），返回权重。"""
    w = np.zeros(Xa.shape[1])
    n = len(ys)
    for e in range(SVM_EPOCHS):
        lr = 0.3 / (1.0 + 0.02 * e)
        margin = 1.0 - ys * (Xa @ w)
        m = margin > 0
        if m.any():
            grad = -(Xa[m].T @ ys[m]) / max(int(m.sum()), 1) + SVM_L2 * w
        else:
            grad = SVM_L2 * w
        w -= lr * grad
    return w


def linsvm_probs(dfi, ctx=None) -> np.ndarray:
    """线性 SVM：每 SVM_RETRAIN 个交易日滚动重训，中间沿用，固定温度转概率。"""
    _ctx_x = (ctx or {}).get("x") if isinstance(ctx, dict) else None
    X = _ctx_x if _ctx_x is not None else _feature_matrix(dfi)
    close = dfi["close"].to_numpy(float)
    t = len(close)
    up = _future_up(close, HORIZON)
    ys_all = np.where(np.isnan(up), np.nan, 2.0 * up - 1.0)  # {-1,+1}
    valid = ~np.isnan(X).any(axis=1)
    idx_all = np.arange(t)
    probs = np.full(t, np.nan)
    w = None
    for i in range(t):
        if (w is None) or (i % SVM_RETRAIN == 0):
            cand = np.where(valid & (idx_all <= i - 1 - HORIZON)
                            & ~np.isnan(ys_all))[0]
            cand = cand[-SVM_WIN:]
            if len(cand) >= 60 and len(np.unique(ys_all[cand])) >= 2:
                Xa = np.column_stack([X[cand], np.ones(len(cand))])
                w = _fit_linsvm(Xa, ys_all[cand])
        if w is not None and valid[i]:
            margin = float(X[i] @ w[:-1] + w[-1])
            z = np.clip(margin / SVM_TEMP, -6, 6)
            probs[i] = 1.0 / (1.0 + np.exp(-z))
    return probs


PLUGIN_MODELS = [
    {
        "id": "knn",
        "name": "K近邻（KNN）",
        "short": "K近邻",
        "kind": "vector",
        "entry": "knn_probs",
        "desc": "参考 sklearn KNeighborsClassifier：在历史因子形态中找最相似的 25 个已兑现交易日，"
                "距离加权其未来20日涨跌；非参数、无显式训练，对形态重复敏感。",
        "ref": "GitHub/sklearn KNeighborsClassifier（股票方向预测常见模型）",
        "style": "形态匹配、非参数",
        "default_enabled": True,
    },
    {
        "id": "svm",
        "name": "线性大间隔（线性SVM）",
        "short": "线性SVM",
        "kind": "vector",
        "entry": "linsvm_probs",
        "desc": "参考 sklearn LinearSVC：滚动约2年窗口拟合线性大间隔（hinge+L2），每5天重训，"
                "固定温度转上涨概率；强调分类间隔、正则抑制过拟合。",
        "ref": "GitHub/sklearn LinearSVC（股票方向预测常见模型）",
        "style": "大间隔、线性判别",
        "default_enabled": True,
    },
]
