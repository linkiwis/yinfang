"""轻量深度学习层：纯 NumPy 实现的多层感知机（MLP）神经网络（无 torch/sklearn/tensorflow）。

定位（务必如实看待）
--------------------
这是一个**轻量全连接神经网络（MLP）**，不是大型深度模型：受限于本机无 torch/tensorflow
且美股日线样本少、信噪比低，刻意做小（默认 8→12→6→1），用 ReLU 隐层捕捉因子间的
非线性交互，sigmoid 输出未来 horizon 日上涨概率。它与 ``ml_model.LogisticModel``
共用同一份 8 因子特征与同一套 walk-forward 无前视口径，便于线性模型 vs 非线性模型
直接对照。金融小样本上神经网络容易过拟合，其可信度必须由 backtest 样本外命中率检验，
样本不足时本模型自动缺失（逐模型容错），不硬给预测。

实现要点
--------
- 输入标准化（训练集 mu/sd）；He/Xavier 初始化；ReLU + sigmoid；
- 二分类对数损失 + L2 权重衰减；Adam 优化器（全批量）；
- 时序尾部切 15% 作验证集做早停（验证样本同样只取“标签已兑现”的历史，无前视）；
- 固定随机种子可复现；重置训练时可换种子做稳健性检验。
"""
from __future__ import annotations

import time

import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def _logloss(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


class NeuralNetModel:
    """标准化 + 两隐层 MLP（Adam、L2、早停），接口与 LogisticModel 对齐。"""

    def __init__(self, hidden=(12, 6), lr: float = 0.02, epochs: int = 300,
                 l2: float = 1e-4, seed: int = 42, val_frac: float = 0.15,
                 patience: int = 40):
        self.hidden = tuple(hidden)
        self.lr, self.epochs, self.l2 = lr, epochs, l2
        self.seed, self.val_frac, self.patience = seed, val_frac, patience
        self.mu: np.ndarray | None = None
        self.sd: np.ndarray | None = None
        self.W: list[np.ndarray] = []
        self.b: list[np.ndarray] = []
        self.info: dict = {}

    # ---------------------------------------------------------- 训练基础设施
    def _standardize_fit(self, x: np.ndarray):
        self.mu = x.mean(axis=0)
        self.sd = x.std(axis=0) + 1e-8

    def _xs(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mu) / self.sd

    def _init_weights(self, rng, n_in: int):
        sizes = [n_in] + list(self.hidden) + [1]
        W, b = [], []
        for l in range(len(sizes) - 1):
            fan_in, fan_out = sizes[l], sizes[l + 1]
            # 隐层 He，输出层 Xavier，抑制小样本下的梯度爆炸/消失
            scale = np.sqrt(2.0 / fan_in) if l < len(sizes) - 2 else np.sqrt(1.0 / fan_in)
            W.append(rng.normal(0, scale, (fan_in, fan_out)))
            b.append(np.zeros(fan_out))
        return W, b

    def _forward(self, xs: np.ndarray):
        acts, pres = [xs], []
        a = xs
        n_layers = len(self.W)
        for l in range(n_layers):
            z = a @ self.W[l] + self.b[l]
            pres.append(z)
            a = _sigmoid(z) if l == n_layers - 1 else np.maximum(z, 0.0)
            acts.append(a)
        return acts, pres

    def _predict_raw(self, x: np.ndarray) -> np.ndarray:
        xs = self._xs(np.atleast_2d(np.asarray(x, dtype=float)))
        acts, _ = self._forward(xs)
        return acts[-1].ravel()

    # ------------------------------------------------------------------ 训练
    def fit(self, x: np.ndarray, y: np.ndarray) -> "NeuralNetModel":
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        self._standardize_fit(x)
        t0 = time.perf_counter()
        # 两类都存在才训练，否则退化为常数概率
        if len(np.unique(y)) < 2:
            rng = np.random.default_rng(self.seed)
            self.W, self.b = self._init_weights(rng, x.shape[1])
            self.W[-1][:] = 0.0
            self.b[-1][:] = np.log((y.mean() + 1e-6) / (1 - y.mean() + 1e-6))
            self.info = {"epochs_used": 0, "single_class": True,
                         "train_seconds": 0.0, "n_train": int(len(y))}
            return self

        # 时序尾部切验证集（不 shuffle，保证验证晚于训练、无前视）
        n = len(y)
        n_val = max(20, int(round(n * self.val_frac)))
        n_tr = n - n_val
        rng = np.random.default_rng(self.seed)
        self.W, self.b = self._init_weights(rng, x.shape[1])
        Xall = self._xs(x)
        Xtr, ytr = Xall[:n_tr], y[:n_tr]
        Xva, yva = Xall[n_tr:], y[n_tr:]
        ytr_c = ytr.reshape(-1, 1)

        # Adam 状态
        mW = [np.zeros_like(w) for w in self.W]
        vW = [np.zeros_like(w) for w in self.W]
        mb = [np.zeros_like(bb) for bb in self.b]
        vb = [np.zeros_like(bb) for bb in self.b]
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        def snapshot():
            return ([w.copy() for w in self.W], [bb.copy() for bb in self.b])

        def restore(snap):
            self.W, self.b = ([w.copy() for w in snap[0]],
                              [bb.copy() for bb in snap[1]])

        best_val, best_snap, wait = np.inf, snapshot(), 0
        epochs_used = 0
        for epoch in range(1, self.epochs + 1):
            epochs_used = epoch
            acts, pres = self._forward(Xtr)
            p = acts[-1]
            # 反向传播（输出层 delta 已含 1/m 平均）
            delta = (p - ytr_c) / n_tr
            grads_W, grads_b = [None] * len(self.W), [None] * len(self.b)
            for l in range(len(self.W) - 1, -1, -1):
                grads_W[l] = acts[l].T @ delta + self.l2 * self.W[l]
                grads_b[l] = delta.sum(axis=0)
                if l > 0:
                    da_prev = delta @ self.W[l].T
                    delta = da_prev * (pres[l - 1] > 0)  # 上一层 ReLU 梯度
            t = epoch
            for l in range(len(self.W)):
                mW[l] = beta1 * mW[l] + (1 - beta1) * grads_W[l]
                vW[l] = beta2 * vW[l] + (1 - beta2) * grads_W[l] ** 2
                mb[l] = beta1 * mb[l] + (1 - beta1) * grads_b[l]
                vb[l] = beta2 * vb[l] + (1 - beta2) * grads_b[l] ** 2
                mhatW = mW[l] / (1 - beta1 ** t)
                vhatW = vW[l] / (1 - beta2 ** t)
                mhatb = mb[l] / (1 - beta1 ** t)
                vhatb = vb[l] / (1 - beta2 ** t)
                self.W[l] -= self.lr * mhatW / (np.sqrt(vhatW) + eps)
                self.b[l] -= self.lr * mhatb / (np.sqrt(vhatb) + eps)

            # Xva 已经标准化；_predict_raw 会再标准化一次，损失将与实际推理不一致。
            pva = self._forward(Xva)[0][-1].ravel()
            val = _logloss(pva, yva)
            if val < best_val - 1e-5:
                best_val, best_snap, wait = val, snapshot(), 0
            else:
                wait += 1
                if wait >= self.patience:
                    break
        restore(best_snap)
        ptr = self._forward(Xtr)[0][-1].ravel()
        self.info = {
            "epochs_used": epochs_used,
            "best_val_logloss": round(float(best_val), 5),
            "train_logloss": round(float(_logloss(ptr, ytr)), 5),
            "train_seconds": round(time.perf_counter() - t0, 3),
            "n_train": int(n_tr), "n_val": int(n_val),
            "architecture": "8-" + "-".join(str(h) for h in self.hidden) + "-1",
            "single_class": False,
        }
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        if not self.W:
            raise RuntimeError("模型尚未训练")
        single = np.ndim(x) == 1
        p = self._predict_raw(x)
        return float(p[0]) if single else p

    def to_dict(self) -> dict:
        return {"hidden": list(self.hidden), "mu": self.mu.tolist(),
                "sd": self.sd.tolist(),
                "W": [w.tolist() for w in self.W],
                "b": [bb.tolist() for bb in self.b], "info": self.info}
