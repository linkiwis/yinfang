"""卡尔曼趋势滤波插件（状态空间模型，与统计学习类机制不同）。

参考 GitHub 上 kalman-filter / state-space time-series 思路，纯 numpy 轻量实现：
- 用一维常斜率状态模型 [价格水平, 趋势斜率] 自适应跟踪行情；
- 没有"训练"环节，滤波本身在线递推，对趋势市自适应快、对噪声不敏感；
- 把滤波出的趋势斜率 z-score 转成未来20日上涨概率。

口径与安全：
- 只用截至当日的收盘价递推，无未来函数；
- 前120日滤波未稳定，返回 np.nan；
- 仅 numpy、不联网。
参考：GitHub simple-kalman-filter；状态空间趋势跟踪（QuantStart Kalman Filter series）。
"""
import numpy as np

API_VERSION = 1


def kalman_probs(dfi, ctx=None):
    close = dfi["close"].to_numpy(float).copy()
    n = len(close)
    probs = np.full(n, np.nan)
    # 状态 = [水平, 斜率]
    x = np.array([close[0], 0.0])
    P = np.eye(2) * 1.0
    Q = np.diag([1e-4, 1e-5])     # 过程噪声
    R = 0.5                        # 观测噪声
    F = np.array([[1.0, 1.0], [0.0, 1.0]])
    H = np.array([[1.0, 0.0]])
    # 暖身期也必须逐日更新状态，只隐藏输出。跳过更新会把120天误当一步。
    for i in range(n):
        xp = F @ x
        Pp = F @ P @ F.T + Q
        y = close[i] - (H @ xp)[0]
        S = (H @ Pp @ H.T)[0, 0] + R
        K = Pp @ H.T / S
        x = xp + (K.flatten() * y)
        P = (np.eye(2) - K @ H) @ Pp
        if i < 120:
            continue
        slope = x[1]
        sig = np.std(close[max(0, i - 60):i]) + 1e-9
        z = np.clip(slope / sig * 15.0, -4, 4)
        probs[i] = 1.0 / (1.0 + np.exp(-z))
    return probs


PLUGIN_MODELS = [
    {
        "id": "kalman",
        "name": "卡尔曼趋势滤波",
        "short": "卡尔曼趋势",
        "kind": "vector",
        "entry": "kalman_probs",
        "desc": "一维常斜率状态空间模型自适应跟踪价格水平与趋势斜率，"
                "无训练、在线递推，趋势市响应快；斜率z-score转上涨概率。",
        "ref": "GitHub simple-kalman-filter / QuantStart 状态空间趋势",
        "style": "状态空间、趋势自适应",
        "default_enabled": False,
    },
]
