"""模型插件模板（文件名以 _ 开头，不会被加载）。

使用：复制本文件为 my_model.py（去掉开头下划线），按需修改后重启，在模型池勾选启用。
本模板演示一个最简单的 vector（规则向量化）模型：RSI 极端反转概率。
"""
import numpy as np

API_VERSION = 1


def rsi_reversal_probs(dfi, ctx=None):
    """输入含技术因子列的日线 DataFrame，输出等长的"未来20日上涨概率"序列。

    约束：
    - 只能用截至当日的列（如 rsi/close/ma20/ma60/boll_pos/k 等），严禁 shift(-n) 之类未来函数；
    - 数据不足处返回 np.nan，主程序会按缺失处理，不影响其它模型。
    """
    rsi = dfi["rsi"]
    # RSI 越低越看多：把 0~100 的 RSI 映射到概率，中点 50 -> 0.5
    z = (50.0 - rsi) / 25.0
    p = 1.0 / (1.0 + np.exp(-np.clip(z, -6, 6) * 2.0))
    return p.to_numpy(dtype=float)


PLUGIN_MODELS = [
    {
        "id": "rsi_rev_example",          # 必须小写字母开头，勿与内置重名
        "name": "RSI反转示例（插件）",
        "short": "RSI反转插件",
        "kind": "vector",                 # 规则向量化
        "entry": "rsi_reversal_probs",    # 本模块内概率函数名
        "desc": "插件示例：RSI 越低越看多的简单反转概率，演示可插拔接口。",
        "ref": "插件模板 / 短期反转",
        "style": "逆向、超卖反弹",
        "default_enabled": False,         # 第三方插件建议默认关闭，手动启用
    },
]
