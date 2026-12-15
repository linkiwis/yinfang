# -*- coding: utf-8 -*-
"""高斯隐马尔可夫（HMM）市场状态切换方向预测插件（参考 hmmlearn / GitHub，纯 numpy）。

hmm：把市场看作若干隐含“状态”（regime，如牛市/熊市/震荡），状态按马尔可夫链转移，
     每个状态下日收益服从不同高斯分布。用 EM（Baum-Welch，log 域前向-后向）滚动
     估计转移矩阵与各状态高斯参数，再由当前状态后验经转移矩阵外推 HORIZON 步，
     结合每个状态内“未来上涨”的后验频率，得到未来 20 日上涨概率。
     对“市场状态突变/牛熊切换”敏感，是量化金融经典的 regime 模型，与线性/树模型机制正交。

口径与安全（与其余插件一致）：
- 只用截至当日数据；状态内上涨后验只取已兑现标签（未来 HORIZON 日已知），严禁 shift(-n)；
  数据不足返回 np.nan。窗口随数据由 MIN_START 增长到 WIN，短历史标的也能尽早出值。
- 仅用 numpy；单变量日对数收益，参数极少、内存占用小。
参考：hmmlearn.GaussianHMM；GitHub 市场 regime 检测（bull/bear/range，3 状态）。
"""
import numpy as np
from math import exp, log

API_VERSION = 1

HORIZON = 20
N_STATES = 3
WIN = 504
MIN_START = 150
RETRAIN = 10
EM_ITERS = 30

K = N_STATES


def _future_up(close: np.ndarray, h: int) -> np.ndarray:
    t = len(close)
    out = np.full(t, np.nan)
    out[:t - h] = (close[h:] > close[:t - h]).astype(float)
    return out


def _lse(x: np.ndarray, axis: int) -> np.ndarray:
    m = np.max(x, axis=axis)
    return m + np.log(np.sum(np.exp(x - np.expand_dims(m, axis)), axis=axis))


def _gauss_logprob(r: np.ndarray, mu: np.ndarray, sig: np.ndarray) -> np.ndarray:
    return -0.5 * (np.log(2 * np.pi) + np.log(sig)[None, :]
                   + (r[:, None] - mu[None, :]) ** 2 / sig[None, :])


def _posterior(r, lp, A, pi):
    """log 域前向-后向，返回 gamma(T,K)。"""
    T = len(r)
    # K=3 标量 logsumexp：与原 numpy 版逐元素同运算顺序（误差 ~1e-15），避免对 K=3
    # 小数组反复调用 numpy 带来的固定开销（134 万次 -> 标量），接口/返回完全不变。
    logA = np.log(A + 1e-300)
    la = np.full((T, K), -np.inf)
    prev = np.log(pi + 1e-300) + lp[0]
    la[0] = prev
    for t in range(1, T):
        lpt = lp[t]
        cur = np.empty(K)
        for j in range(K):
            x0 = prev[0] + logA[0, j]
            x1 = prev[1] + logA[1, j]
            x2 = prev[2] + logA[2, j]
            mm = max(x0, x1, x2)
            cur[j] = lpt[j] + mm + log(exp(x0 - mm) + exp(x1 - mm) + exp(x2 - mm))
        la[t] = cur
        prev = cur
    lb = np.full((T, K), -np.inf)
    nxt = np.zeros(K)
    lb[T - 1] = nxt
    for t in range(T - 2, -1, -1):
        lpt = lp[t + 1]
        cur = np.empty(K)
        for i in range(K):
            x0 = logA[i, 0] + lpt[0] + nxt[0]
            x1 = logA[i, 1] + lpt[1] + nxt[1]
            x2 = logA[i, 2] + lpt[2] + nxt[2]
            mm = max(x0, x1, x2)
            cur[i] = mm + log(exp(x0 - mm) + exp(x1 - mm) + exp(x2 - mm))
        lb[t] = cur
        nxt = cur
    last = la[-1]
    m0 = max(last[0], last[1], last[2])
    norm = m0 + log(exp(last[0] - m0) + exp(last[1] - m0) + exp(last[2] - m0))
    return np.exp(la + lb - norm), la, lb


def _fit_hmm(r: np.ndarray, rng):
    T = len(r)
    o = np.argsort(r)
    mu = np.array([r[o[T // 6]], r[o[T // 2]], r[o[5 * T // 6]]], float)
    sig = np.full(K, max(r.std() * 0.5, 1e-4), float)
    A = np.full((K, K), 1.0 / K) + np.eye(K) * 0.4
    A /= A.sum(1, keepdims=True)
    pi = np.full(K, 1.0 / K)

    for _ in range(EM_ITERS):
        lp = _gauss_logprob(r, mu, sig)
        gamma, la, lb = _posterior(r, lp, A, pi)
        Nk = gamma.sum(0)
        # xi：从状态 i 到 j
        xilog = (np.log(A + 1e-300)[None, :, :] + la[:-1][:, :, None]
                 + lp[1:][:, None, :] + lb[1:][:, None, :]
                 - _lse(la[-1], 0))
        xi = np.exp(xilog)
        pi = gamma[0]
        denom_a = gamma[:-1].sum(0)
        A_new = xi.sum(0) / (denom_a[:, None] + 1e-12)
        dead_a = denom_a < 1e-10
        A_new[dead_a] = A[dead_a]          # 来源状态未出现：保留旧转移，不造 NaN
        A = A_new / A_new.sum(1, keepdims=True)
        Nk_eff = Nk + 1e-12
        mu_new = (gamma * r[:, None]).sum(0) / Nk_eff
        sig_new = (gamma * (r[:, None] - mu_new) ** 2).sum(0) / Nk_eff + 1e-8
        dead = Nk < 1e-10
        mu = np.where(dead, mu, mu_new)    # 状态未被占用：保留旧 mu/sig
        sig = np.where(dead, sig, sig_new)
    return pi, A, mu, sig


def _upstate(r, fup, pi, A, mu, sig) -> float:
    lp = _gauss_logprob(r, mu, sig)
    gamma, _, _ = _posterior(r, lp, A, pi)
    m = ~np.isnan(fup)
    den = gamma[m].sum(0) + 1e-12
    p_up_s = (gamma[m] * fup[m][:, None]).sum(0) / den     # P(未来上涨|状态)
    cur = gamma[-1]                                        # 当前状态后验
    fut = cur @ np.linalg.matrix_power(A, HORIZON)         # 外推 20 步状态分布
    return float(fut @ p_up_s)


def hmm_probs(dfi, ctx=None) -> np.ndarray:
    close = dfi["close"].to_numpy(float)
    fup = _future_up(close, HORIZON)
    t = len(close)
    out = np.full(t, np.nan)
    rng = np.random.default_rng(7)
    for i in range(MIN_START, t):
        if i == MIN_START or (i % RETRAIN == 0):
            lo = max(MIN_START, i - WIN)
            seg = close[lo:i]
            rr = np.log(seg[1:] / seg[:-1])
            if len(rr) >= K * 15:
                par = _fit_hmm(rr, rng)
                labels = fup[lo + 1:i].copy()
                # 与拟合价格 close[lo:i] 的时点一致：终点达到 i 的标签也不可读。
                labels[np.arange(lo + 1, i) + HORIZON >= i] = np.nan
                out[i] = _upstate(rr, labels, *par)
        elif not np.isnan(out[i - 1]):
            out[i] = out[i - 1]
    return out


PLUGIN_MODELS = [
    {
        "id": "hmm",
        "name": "隐马尔可夫状态",
        "short": "HMM·牛熊状态切换",
        "kind": "vector",
        "entry": "hmm_probs",
        "desc": "3状态高斯HMM，EM滚动估计，按当前状态外推上涨概率；对牛熊/突变敏感，量化经典regime模型",
        "ref": "hmmlearn.GaussianHMM；GitHub 市场 regime 检测",
        "style": "ml",
        "default_enabled": True,
    },
]
