"""轻量机器学习层：纯 numpy 实现的标准化逻辑回归（无 sklearn/torch 依赖）。

设计目标
--------
1. 特征与规则模型同源：8 个技术因子（见 predictor.technical_factors 的向量化版本
   backtest.factor_matrix），保证规则评分与 ML 概率可直接对照；
2. 标签：未来 horizon 个交易日是否上涨（1=涨，0=跌）；
3. walk-forward：每次只用预测时点之前、且标签已兑现的样本训练，严格无前视偏差；
4. 输出上涨概率估计 P(未来 horizon 日上涨)；概率可靠性必须另行验证，不能由逻辑回归名称保证。

说明：逻辑回归是线性概率模型，优点是轻、稳、可解释（权重即因子方向贡献），
不代表对股价有预测保证；模型可信度必须由 backtest 的样本外命中率检验。
"""
from __future__ import annotations

import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


class LogisticModel:
    """标准化 + L2 正则的逻辑回归（批量梯度下降）。"""

    def __init__(self, l2: float = 1e-3, lr: float = 0.3, epochs: int = 400):
        self.l2, self.lr, self.epochs = l2, lr, epochs
        self.mu: np.ndarray | None = None
        self.sd: np.ndarray | None = None
        self.w: np.ndarray | None = None  # 含偏置，长度 n_features+1

    def _standardize_fit(self, x: np.ndarray):
        self.mu = x.mean(axis=0)
        self.sd = x.std(axis=0) + 1e-8

    def _z(self, x: np.ndarray) -> np.ndarray:
        xs = (x - self.mu) / self.sd
        return np.column_stack([np.ones(len(xs)), xs])

    def fit(self, x: np.ndarray, y: np.ndarray) -> "LogisticModel":
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        # 两类都存在才训练，否则退化为常数概率
        self._standardize_fit(x)
        z = self._z(x)
        self.w = np.zeros(z.shape[1])
        if len(np.unique(y)) < 2:
            self.w[0] = np.log((y.mean() + 1e-6) / (1 - y.mean() + 1e-6))
            return self
        n = len(y)
        for _ in range(self.epochs):
            p = _sigmoid(z @ self.w)
            grad = z.T @ (p - y) / n
            grad[1:] += self.l2 * self.w[1:]
            self.w -= self.lr * grad
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        if self.w is None:
            raise RuntimeError("模型尚未训练")
        single = np.ndim(x) == 1
        x = np.atleast_2d(np.asarray(x, dtype=float))
        p = _sigmoid(self._z(x) @ self.w)
        return p[0] if single else p

    def to_dict(self) -> dict:
        return {"mu": self.mu.tolist(), "sd": self.sd.tolist(),
                "w": self.w.tolist(), "l2": self.l2}

    @classmethod
    def from_dict(cls, d: dict) -> "LogisticModel":
        m = cls(l2=d.get("l2", 1e-3))
        m.mu = np.asarray(d["mu"])
        m.sd = np.asarray(d["sd"])
        m.w = np.asarray(d["w"])
        return m

    def feature_contributions(self, feature_names: list[str]) -> list[dict]:
        """标准化空间下的权重（绝对值越大=该因子对上涨概率影响越大）。"""
        if self.w is None:
            return []
        coef = self.w[1:]
        order = np.argsort(-np.abs(coef))
        return [{"factor": feature_names[i], "weight": round(float(coef[i]), 4),
                 "direction": "利多" if coef[i] > 0 else "利空"}
                for i in order]
