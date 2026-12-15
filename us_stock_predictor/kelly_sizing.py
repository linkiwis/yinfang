"""凯利仓位基础工具（分数凯利 + 贝叶斯收缩）。

定位：只提供仓控模型（sizing_methods 中的 kelly_frac）共用的<b>纯函数</b>：
- _col：模型 id -> 每日 best / 帧列前缀缩写；
- _shrink_pb：对单笔净收益序列做贝叶斯收缩，返回 (p 命中率, b 盈亏比, n 样本数)。

仓控的日度 walk-forward 与表①②③渲染在 sizing_daily.py / sizing_report.py。
本模块<b>不读周度 bt、不含周度 build_kelly</b>——v8.9.10 起仓控统一日度，周度仓控
（sizing_backtest、build_kelly）已整体删除，避免周度/日度两套口径。
纯建议：不自动下单、不干预 best 选模、凯利与信用分不回写预测。
"""
import numpy as np

# ---- 收缩参数 ----
K_PRIOR = 3.0       # p 贝叶斯收缩先验（等效先看多/看空各 3 次，向 0.5 收敛）
B_CAP = 2.0         # 盈亏比 b 上限

# 内置模型在每日 best / 帧列的前缀缩写
_PREFIX = {"rule": "rule", "logreg": "ml", "nn": "nn",
           "momentum": "mom", "meanrev": "mr", "ensemble": "ens"}


def _col(mid: str) -> str:
    return _PREFIX.get(mid, mid)


def _shrink_pb(r: np.ndarray):
    """收缩后的 (p, b, n)。"""
    n = len(r)
    wins, losses = r[r > 0], r[r < 0]
    n_w, n_l = len(wins), len(losses)
    p = (n_w + K_PRIOR) / (n + 2 * K_PRIOR)              # 向 0.5 收缩
    aw = wins.mean() if n_w else 0.0
    al = abs(losses.mean()) if n_l else 1e-9
    b = min(aw / al, B_CAP) if n_l else B_CAP           # 盈亏比封顶
    return p, b, n


KELLY_NOTE = (
    "<div class='note'><b>【表① 当前仓位建议·当日快照】采用的数据与判断标准</b>"
    "（纯建议，不自动下单、不干预 best 选模、不回写预测；<b>正数＝做多、负数＝做空</b>）<br>"
    "<b>三表同源（先看这句）</b>：表①当日快照、<b>表②分窗口累计、表③净值曲线</b>是同一次"
    "<b>分数凯利对“每日 best 模型”</b>推演的三种呈现——模型、方向、概率、仓位公式完全一致，"
    "区别只在时间聚合（当天 / 近63·126·252日累计 / 全程曲线）。<br>"
    "<b>数据来源</b>：每日 best 历史帧 <code>data/best/frames/{股票}.csv</code>"
    "（best/best_dir/best_prob，由 daily_best 每个交易日无前瞻选出、只追加积累）；历史表现取该 best "
    "截至“当天−20日”已兑现的<b>日度 fwd20 信号</b>（持有20交易日、扣成本），零联网、不用周度 bt。<br>"
    "<b>基础指标</b>：① <b>p 命中率</b>＝该 best 该方向信号历史盈利比例（已扣单笔成本），再做"
    "<b>贝叶斯收缩</b>向50%（先验3，样本少不夸大）；② <b>b 盈亏比</b>＝平均盈利/平均亏损，收缩并"
    "<b>封顶2.0</b>；③ <b>凯利公式</b> f*=(b·p−q)/b（q=1−p），只取正、×<b>1/4</b>。<br>"
    "<b>方向/置信门</b>：做多须 dir=+1 且 P≥0.55，按 edge=(P−0.5)/0.30 缩放、单笔成本0.2%；"
    "做空须 dir=−1 且 (1−P)≥0.55，用历史空头收益（−fwd20）算 p_s/b_s、单笔成本0.5%（含借券费），"
    "以负仓显示，高波动/易逼空标的收缩后多为0。<br>"
    "<b>上限折减</b>：多头 单股≤10%、板块≤40%、总多≤70%；空头 单股≤5%、总空≤30%（等比折减；"
    "鼠标悬停“建议仓位”单元格可看组合折减前比例）。<br>"
    "<b>状态</b>：<b style='color:#1e8449'>建议</b>/<b style='color:#7a4fa0'>建议做空</b>＝方向、置信、"
    "正期望都满足且折减后有仓位；<b style='color:#7f8c8d'>观望</b>＝中性或置信不足；"
    "<b style='color:#b9770e'>无正期望</b>＝方向对但凯利值≤0（不划算）；"
    "<b style='color:#3d6fb4'>样本不足</b>＝该方向历史信号&lt;15。<br>"
    "<b>为何保守</b>：20日区间重叠使独立样本偏少，QQQ/SOXL/科技高相关靠板块上限控重复暴露；"
    "完整凯利参数误估会巨幅回撤，1/4 分数＋强收缩＋方向门＋逼空防护＋多重上限更鲁棒。"
    "仅供学习研究，<b>不构成投资建议</b>。</div>")
