"""内置伪装（演示）报告：未解锁 / 输入错误密码或密保答案时展示。

设计（C 方案）
--------------
- 单文件、自包含 HTML（内嵌 CSS/JS，离线可开），顶部三页签可朴素切换、可点模型，
  “一定程度可交互”，但数据全部是**固定、中性、模板化的历史样例**：
  - 日期固定为旧月份（DEMO_DATE），不冒充最新、不反映用户真实模型优劣；
  - 评级全中性、命中率/收益率整齐平滑，翻查者得不到任何真实 edge 或策略；
  - 不打显眼“示例/demo”水印（否则等于暴露这是伪装）。
- 暗记 CANARY：仅使用者本人知道的识别记号，集中为常量、可随时替换；
  伪装界面靠它与真报告区分（胁迫者只会把它当普通装饰）。
- 本模块**只生成一个静态文件，绝不联网、绝不读写真实 data/reports**。
"""
from __future__ import annotations

from pathlib import Path

# 固定历史日期（旧月份；本人一眼知道不是今天）
DEMO_DATE = "2026-08-28"
# 隐蔽暗记（可替换为只有你知道的符号/标点；放在标题日期后）
CANARY = "※"

_SYMS = [("AAPL", "苹果"), ("MSFT", "微软"), ("AMZN", "亚马逊"),
         ("GOOGL", "谷歌"), ("META", "Meta平台"), ("TSLA", "特斯拉"),
         ("QQQ", "纳指100ETF"), ("SPY", "标普500ETF")]
_MODELS = [("rule", "规则多因子"), ("logreg", "逻辑回归"), ("nn", "神经网络"),
           ("momentum", "动量"), ("meanrev", "均值回归"), ("ensemble", "集成投票")]


def _overview_rows():
    # 全中性、目标价/综合分模板化（整齐、自洽）
    base_px = {"AAPL": 232, "MSFT": 465, "AMZN": 198, "GOOGL": 178,
               "META": 612, "TSLA": 268, "QQQ": 512, "SPY": 548}
    out = []
    for sym, name in _SYMS:
        px = base_px[sym]
        comp = 50 + ((hash(sym) % 7) - 3)
        tgt = round(px * 1.08, 2)
        stop = round(px * 0.93, 2)
        out.append(f"<tr><td>{sym}</td><td>{name}</td><td>中性</td>"
                   f"<td>{comp}</td><td>{tgt}</td><td>{stop}</td></tr>")
    return "".join(out)


def _hit_rows():
    # 分股×分模型命中率：全部落在 48~54 的中性区间，模板化、无高下之分
    out = []
    for i, (sym, _) in enumerate(_SYMS):
        cells = []
        for j, (mid, _) in enumerate(_MODELS):
            v = 49 + ((i + j * 2) % 6)
            cells.append(f"<td>{v}%</td>")
        out.append(f"<tr><td class='rc'>{sym}</td>{''.join(cells)}</tr>")
    return "".join(out)


def _credit_rows():
    out = []
    for i, (mid, lab) in enumerate(_MODELS):
        sc = 46 + (i % 6)
        out.append(f"<tr><td>{lab}</td><td>{mid}</td><td>{sc}</td>"
                   f"<td>D 偏弱·待实盘验证</td></tr>")
    return "".join(out)


def render_demo_html(out_path: str | Path) -> Path:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    html = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>美股市场预测分析软件</title>
<style>
*{{box-sizing:border-box}}
body{{margin:0;background:#eef1f6;color:#1A1B1C;font-family:'Microsoft YaHei','Segoe UI',Arial,sans-serif}}
.wrap{{max-width:1080px;margin:0 auto;background:#fff;min-height:100vh;box-shadow:0 0 14px rgba(0,0,0,.06)}}
.hd{{padding:18px 22px 6px}}
h1{{font-size:20px;margin:0 0 2px}}
.sub{{font-size:12px;color:#888}}
.tabs{{display:flex;gap:10px;padding:12px 22px;flex-wrap:wrap}}
.tab{{border:1px solid #d5dce8;background:#f3f6fb;border-radius:10px;padding:9px 16px;font-size:14px;cursor:pointer}}
.tab.on{{background:#1f4e9c;color:#fff;border-color:#1f4e9c}}
.pane{{display:none;padding:6px 22px 30px}}
.pane.on{{display:block}}
table{{border-collapse:collapse;width:100%;font-size:12.5px;margin:10px 0}}
th,td{{border:1px solid #e3e7ee;padding:6px 8px;text-align:center}}
th{{background:#f5f7fb;color:#33415c}}
.rc{{font-weight:700;color:#1f4e9c;width:78px}}
.note{{font-size:12px;color:#666;line-height:1.7;margin-top:10px;background:#f8fafc;border:1px solid #eef1f6;border-radius:8px;padding:9px 12px}}
.cardline{{display:flex;gap:10px;flex-wrap:wrap;margin:10px 0}}
.card{{flex:1 1 150px;border:1px solid #e3e7ee;border-radius:10px;padding:10px;text-align:center;background:#fbfcfe}}
.card b{{display:block;color:#1f4e9c;font-size:14px}}
</style></head><body><div class="wrap">
<div class="hd">
<h1>美股市场预测分析软件</h1>
<div class="sub">数据截止 {DEMO_DATE} {CANARY}　·　模型表现中心</div>
</div>
<div class="tabs">
<div class="tab on" data-p="models" onclick="showTab('models')">模型对比 / 预测正确率</div>
<div class="tab" data-p="live" onclick="showTab('live')">实盘跟踪记录</div>
<div class="tab" data-p="credit" onclick="showTab('credit')">模型信用分</div>
</div>

<div class="pane on" id="pane-models">
<h3>全池评级总览</h3>
<table><thead><tr><th>代码</th><th>名称</th><th>评级</th><th>综合</th><th>目标价</th><th>止损</th></tr></thead>
<tbody>{_overview_rows()}</tbody></table>
<h3>分商品 × 分模型 命中率（样例）</h3>
<table><thead><tr><th>商品</th>{''.join(f'<th>{lab}</th>' for _, lab in _MODELS)}</tr></thead>
<tbody>{_hit_rows()}</tbody></table>
<div class="note">说明：命中率为 walk-forward 样本外方向命中，样本少向 50 收敛；评级仅作研究参考，不构成投资建议。</div>
</div>

<div class="pane" id="pane-live">
<h3>实盘跟踪（待实盘验证）</h3>
<div class="cardline">
<div class="card"><b>总记录</b>—</div>
<div class="card"><b>主验证(20日)</b>0</div>
<div class="card"><b>早警(5日)</b>0</div>
<div class="card"><b>整体正确率</b>待积累</div>
</div>
<div class="note">实盘预测满对应周期后自动回验；样本不足时以回测能力分为先验，结果向 50 收敛，不夸大小样本运气。</div>
</div>

<div class="pane" id="pane-credit">
<h3>模型信用分汇总</h3>
<table><thead><tr><th>模型</th><th>ID</th><th>信用分</th><th>等级</th></tr></thead>
<tbody>{_credit_rows()}</tbody></table>
<div class="note">信用分 = 能力分（回测先验）与实盘分按样本量加权合成；当前实盘样本不足，以能力分为主。</div>
</div>

</div>
<script>
function showTab(p){{
  document.querySelectorAll('.tab').forEach(function(t){{
    t.classList.toggle('on', t.getAttribute('data-p')===p);
  }});
  document.querySelectorAll('.pane').forEach(function(x){{
    x.classList.toggle('on', x.id==='pane-'+p);
  }});
}}
</script></body></html>"""
    out.write_text(html, encoding="utf-8")
    return out
