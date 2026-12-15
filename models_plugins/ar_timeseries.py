"""自回归时间序列模型插件（参考 statsmodels ARIMA / pmdarima，纯 numpy 轻量重写）。

模型：
- ar  AR(p) 自回归：只用过去的对数收益率（不使用任何技术因子），滚动窗口最小二乘拟合 AR(5)，
  递推得到未来 20 日累计对数收益，结合残差标准差转"未来20日上涨概率"。

口径与安全：
- 与因子型模型正交（纯价格序列路线，代表 GitHub 上 ARIMA/LSTM 一类）；
- 预测时点 i 只用截至 i 收盘已实现的日收益 r[0..i-1]，窗口/拟合均无未来函数；
  数据不足返回 np.nan；不依赖 statsmodels，仅用 numpy。
"""
import math

import numpy as np

API_VERSION = 1

AR_HORIZON = 20     # 预测/兑现周期，与回测 main_horizon 对齐
AR_P = 5            # 自回归阶数
AR_WIN = 120        # 滚动训练窗口（约半年日收益）


def ar_probs(dfi, ctx=None) -> np.ndarray:
    """滚动 AR(p)：拟合历史日收益，递推未来 H 步累计对数收益 -> 上涨概率。"""
    close = dfi["close"].to_numpy(float)
    close = np.clip(close, 1e-9, None)
    logc = np.log(close)
    r = np.diff(logc)                 # r[k] = 第 k+1 日对数收益，长度 T-1
    t = len(close)
    p, h, w = AR_P, AR_HORIZON, AR_WIN
    probs = np.full(t, np.nan)

    for i in range(w, t):
        rs = r[i - w:i]              # 截至 r[i-1] 的 w 个已实现收益
        if np.isnan(rs).any():
            # 含缺失则用最后一段完整样本
            ok = np.where(~np.isnan(rs))[0]
            if len(ok) < w // 2:
                continue
            rs = rs[ok[0]:]
        n = len(rs) - p
        if n < 30:
            continue
        cols = [rs[p - k: len(rs) - k] for k in range(1, p + 1)]
        design = np.column_stack(cols + [np.ones(n)])
        target = rs[p:]
        beta, *_ = np.linalg.lstsq(design, target, rcond=None)
        resid = target - design @ beta
        sigma = float(np.std(resid))
        if sigma < 1e-4:
            sigma = 1e-4

        hist = list(rs[-p:])         # 最新 p 个已实现收益
        cum = 0.0
        for _ in range(h):
            x = np.array([hist[-k] for k in range(1, p + 1)] + [1.0])
            f = float(x @ beta)
            cum += f
            hist.append(f)
        # 累计收益的标准差按 sigma*sqrt(H) 近似（忽略 AR 结构对方差的修正，偏保守/简化）
        z = cum / (sigma * math.sqrt(h))
        probs[i] = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
    return probs


PLUGIN_MODELS = [
    {
        "id": "ar",
        "name": "自回归（AR5 时间序列）",
        "short": "AR自回归",
        "kind": "vector",
        "entry": "ar_probs",
        "desc": "参考 statsmodels ARIMA 的 AR 项：只用过去对数收益、滚动半年窗口拟合 AR(5)，"
                "递推未来20日累计收益并按残差波动转上涨概率；与技术因子模型正交。",
        "ref": "GitHub/statsmodels ARIMA、pmdarima（时间序列基准模型）",
        "style": "时间序列、纯价格",
        "default_enabled": True,
    },
]
