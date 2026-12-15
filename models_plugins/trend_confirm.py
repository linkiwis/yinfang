"""趋势确认插件（偏科-趋势股）。

参考双均线+MACD趋势确认（GitHub trend following 常见），纯向量化无训练：
- ma20在ma60上方且MACD柱同向 → 趋势确认看多；反之看空；
- 偏科：趋势标的在单边行情中表现较好，震荡市中性。

口径：只用截至当日均线与MACD，无未来函数；不训练、毫秒级。
"""
import numpy as np

API_VERSION = 1


def trendconf_probs(dfi, ctx=None):
    c = dfi["close"].to_numpy(float)
    ma20 = dfi["ma20"].to_numpy(float)
    ma60 = dfi["ma60"].to_numpy(float)
    macd = dfi["macd_hist"].to_numpy(float)
    slope = np.clip((ma20 - ma60) / (ma60 + 1e-9) * 50, -2, 2)
    z = slope + np.clip(macd / (c * 0.005), -2, 2)
    return 1.0 / (1.0 + np.exp(-np.clip(z, -6, 6)))


PLUGIN_MODELS = [
    {
        "id": "trendconf",
        "name": "趋势确认(偏科-趋势股)",
        "short": "趋势确认",
        "kind": "vector",
        "entry": "trendconf_probs",
        "desc": "ma20/ma60斜率+MACD柱同向确认趋势。偏科生——趋势标的在单边行情中表现较好，震荡市中性。",
        "ref": "双均线+MACD trend following",
        "style": "趋势确认、偏科",
        "default_enabled": False,
    },
]
