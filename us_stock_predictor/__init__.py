"""us_stock_predictor 包：美股新闻追踪、技术面/情绪面分析、预测观点与收益分析。

模块一览
--------
- config        : 路径与配置加载
- http_client   : 带重试的 HTTP 客户端（仅标准库）
- data_feed     : 历史 K 线、实时报价、代码解析（东方财富/腾讯/新浪）
- news_feed     : 美股新闻抓取（东方财富资讯搜索）
- sentiment     : 中文金融情绪词典打分
- indicators    : 技术指标（MA/EMA/MACD/RSI/KDJ/BOLL/ATR）
- returns_analysis : 收益与风险指标（年化/波动/夏普/回撤/Beta）
- predictor     : 综合打分、评级、目标价/止损与文字观点
- charting      : 价格均线图与回撤图
- manifest      : 产出文件清单（manifest.csv + MANIFEST.md）
- report        : HTML / Markdown 报告
- pipeline      : 一次完整分析流程编排
- scheduler     : 定时运行（内置循环 / Windows 计划任务）
"""

__version__ = "1.0.0"
