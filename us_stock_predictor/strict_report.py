"""搜索严选报告：只读 summary/candidates，生成一个独立 HTML。

不依赖原 combo_search 的 _html（那个报告围绕单次 top12 榜单设计），
严选需要展示“0 条也出报告”、每批来源、达标条数和超时部分结果。
"""
from __future__ import annotations

import html
import math
from pathlib import Path


def _fmt(value, digits=2, pct=False, signed=False):
    if value is None:
        return "—"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return html.escape(str(value))
    if not math.isfinite(v):
        return "—"
    if pct:
        return f"{v:+.2%}" if signed else f"{v:.2%}"
    return f"{v:+.{digits}f}" if signed else f"{v:.{digits}f}"


def _criteria_text(summary):
    crit = summary.get("criteria") or {}
    items = crit.get("items") or []
    mode = {"any": "任一满足", "all": "全部满足", "at_least": f"至少 {crit.get('at_least', 1)} 条"}.get(
        crit.get("mode"), crit.get("mode") or "—")
    labels = []
    for it in items:
        key = it.get("key")
        value = it.get("value")
        unit = ""
        if key in ("annual", "maxdd"):
            # summary 里保存的是内部小数（0.30 = 30%），报告按用户输入的百分数展示，
            # 不能直接把 0.30 拼成“0.30%”。
            try:
                value = f"{float(value) * 100:g}"
            except (TypeError, ValueError):
                value = "—"
            unit = "%"
        op = "≤" if key == "maxdd" else "≥"
        labels.append(f"{html.escape(str(it.get('label') or key))} {op} {value}{unit}")
    return mode, labels


def _table(rows, only_qualified=False):
    if only_qualified:
        rows = [r for r in rows if r.get("qualified")]
    if not rows:
        return '<p class="empty">没有符合条件的组合。完成批次和全部候选见 CSV。</p>'
    head = ("#", "因子", "个数", "集中度", "换仓", "稳健分", "目标分", "最近夏普",
            "后40%夏普", "全区间夏普", "年化", "最大回撤", "达标项", "来源批次", "seed")
    body = []
    for i, r in enumerate(rows, 1):
        ids = html.escape(str(r.get("ids") or ""))
        body.append(
            "<tr>"
            f"<td>{i}</td><td class='ids'>{ids}</td><td>{r.get('n_factors', '—')}</td>"
            f"<td>{_fmt(r.get('top_frac'), 0, pct=True)}</td><td>{r.get('step', '—')}</td>"
            f"<td>{_fmt(r.get('robust'))}</td><td>{_fmt(r.get('score'))}</td>"
            f"<td>{_fmt(r.get('recent_sharpe'))}</td><td>{_fmt(r.get('tail_sharpe'))}</td>"
            f"<td>{_fmt(r.get('sharpe'))}</td><td>{_fmt(r.get('annual'), pct=True, signed=True)}</td>"
            f"<td>{_fmt(r.get('maxdd'), pct=True)}</td>"
            f"<td>{r.get('pass_count', 0)}/{r.get('enabled_count', 0)}</td>"
            f"<td>{html.escape(str(r.get('last_batch') or r.get('first_batch') or '—'))}</td>"
            f"<td>{r.get('last_seed', '—')}</td>"
            "</tr>"
        )
    return (
        "<div class='table-wrap'><table><thead><tr>" + "".join(f"<th>{h}</th>" for h in head) +
        "</tr></thead><tbody>" + "".join(body) + "</tbody></table></div>"
    )


def write_strict_report(out_dir, summary, rows):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    mode, labels = _criteria_text(summary)
    qualified = [r for r in rows if r.get("qualified")]
    stop = {
        "target_reached": "达到目标数量，正常结束",
        "timeout": "到达时间上限，已保留部分结果",
        "stopped": "用户停止，已保留已完成结果",
        "error": "运行异常，已保留已完成结果",
        "no_data": "没有可用候选",
    }.get(summary.get("stop_reason"), summary.get("stop_reason") or "—")
    note = ""
    if summary.get("partial_batch"):
        note = '<p class="warn">最后一个批次未跑完；表中包含该批已完成的检查点结果。</p>'
    if not qualified:
        note += '<p class="warn">本轮没有达标组合；下方“全部候选”仍保留，可调整条件后重跑。</p>'

    page = f'''<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>搜索严选结果 · {html.escape(str(summary.get("stamp") or ""))}</title>
<style>
body{{margin:0;background:#f5f8fb;color:#102a43;font-family:"Microsoft YaHei","PingFang SC",Arial,sans-serif}}
.wrap{{max-width:1440px;margin:0 auto;padding:22px}}
h1{{font-size:24px;margin:0 0 6px}}h2{{font-size:15px;margin:20px 0 8px;color:#0b7285}}
.sub{{color:#627d98;font-size:13px;line-height:1.7}}.grid{{display:flex;flex-wrap:wrap;gap:10px;margin:14px 0}}
.card{{background:#fff;border:1px solid #d9e2ec;border-radius:10px;padding:12px 14px;min-width:150px;flex:1 1 170px}}
.card b{{display:block;font-size:22px;margin-top:3px}}.label{{font-size:12px;color:#627d98}}
.note{{background:#fff;border-left:4px solid #2f9e44;padding:10px 12px;margin:12px 0;font-size:13px;line-height:1.8}}
.warn{{background:#fff7e6;border-left:4px solid #e8590c;padding:9px 12px;margin:8px 0;font-size:13px}}
table{{width:100%;border-collapse:collapse;background:#fff;font-size:12px}}
.table-wrap{{overflow-x:auto;-webkit-overflow-scrolling:touch}}
th,td{{border-bottom:1px solid #e6edf3;padding:6px 7px;text-align:center;white-space:nowrap}}
th{{background:#eaf4f7;color:#0b4f6c;position:sticky;top:0}}td.ids{{text-align:left;max-width:360px;overflow:hidden;text-overflow:ellipsis}}
.empty{{background:#fff;padding:16px;color:#627d98}}.foot{{margin-top:18px;color:#829ab1;font-size:12px;line-height:1.7}}
@media(max-width:700px){{.wrap{{padding:12px}}h1{{font-size:20px}}th,td{{font-size:11px;padding:5px}}}}
</style></head><body><div class="wrap">
<h1>搜索严选结果</h1>
<div class="sub">多批搜索 → 全量唯一因子集 → 7 项条件过滤；样本内择优，不是未来收益承诺。</div>
<div class="grid">
<div class="card"><div class="label">达标 / 目标</div><b>{summary.get("qualified_n", 0)} / {summary.get("target_n", 0)}</b></div>
<div class="card"><div class="label">唯一因子集</div><b>{summary.get("n_unique", 0)}</b></div>
<div class="card"><div class="label">完成批次</div><b>{summary.get("batches", 0)}</b></div>
<div class="card"><div class="label">用时</div><b>{_fmt(summary.get("elapsed_sec"), 1)} 秒</b></div>
<div class="card"><div class="label">结束原因</div><b style="font-size:15px">{html.escape(stop)}</b></div>
</div>
<div class="note"><b>严选条件：</b>{html.escape(mode)}；{html.escape("；".join(labels)) or "未设置"}<br>
<b>搜索口径：</b>目标 {html.escape(str((summary.get("search") or {}).get("objective", "recent")))}
· 窗口 {(summary.get("search") or {}).get("recent_days", "—")} 日
· 费用 {(summary.get("search") or {}).get("fee_bp", "—")} bp
· 每批 {(summary.get("search") or {}).get("seeds", "—")} 组 × {(summary.get("search") or {}).get("rounds", "—")} 轮 × {(summary.get("search") or {}).get("max_evals", "—")} 次
· seed {(summary.get("search") or {}).get("seed_base", "—")} 起，步长 {(summary.get("search") or {}).get("seed_step", "—")}</div>
{note}
<h2>达标组合（{len(qualified)}）</h2>
{_table(rows, only_qualified=True)}
<h2>全部唯一候选（{len(rows)}）</h2>
{_table(rows, only_qualified=False)}
<div class="foot">截止日：{html.escape(str(summary.get("window_end") or "—"))}；报告生成于本轮严选；目标/费用/窗口在全批次锁定。严选只代表同一段历史内的筛选结果，需另行做样本外与分段验证。</div>
</div></body></html>'''
    (out / "strict_report.html").write_text(page, encoding="utf-8")
    return out / "strict_report.html"
