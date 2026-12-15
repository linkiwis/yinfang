"""唐奇安通道突破插件（偏科-趋势股）。

参考海龟交易法则/Donchian Channel breakout（GitHub quant 常见），纯向量化无训练：
- 价格在252日区间的位置越高越看多，越低越看空；
- 偏科：专打强趋势标的（单边行情），在震荡股上表现一般。

口径：只用截至当日的 close/hi_252/lo_252，无未来函数；不训练、毫秒级。
"""
import numpy as np

API_VERSION = 1


def donchian_probs(dfi, ctx=None):
    c = dfi["close"].to_numpy(float)
    hi = dfi["hi_252"].to_numpy(float)
    lo = dfi["lo_252"].to_numpy(float)
    pos = (c - lo) / (hi - lo + 1e-9)
    z = (pos - 0.5) * 4.0
    return 1.0 / (1.0 + np.exp(-np.clip(z, -6, 6)))


PLUGIN_MODELS = [
    {
        "id": "donchian",
        "name": "唐奇安突破(偏科-趋势股)",
        "short": "唐奇安突破",
        "kind": "vector",
        "entry": "donchian_probs",
        "desc": "海龟式252日通道突破：价格越接近区间高点越看多。偏科生——专打强趋势标的（单边行情），震荡股一般。",
        "ref": "海龟交易法则 / Donchian Channel breakout",
        "style": "趋势突破、偏科",
        "default_enabled": False,
    },
]
