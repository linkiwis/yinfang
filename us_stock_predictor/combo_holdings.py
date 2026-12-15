"""组合持仓展示：当前持仓、最近若干期、全部历史、个股档案。

数据直接读 combo_perf 生成的 blocks.csv / summary.json，不重新跑回测。
"""
from __future__ import annotations

from .env import app_root

import argparse
import ast
import html
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from . import workbench
from .combo_progress import last_block_progress, format_progress

ROOT = app_root()
REPORTS = ROOT / "reports"


def _as_list(value) -> list[str]:
    if isinstance(value, list):
        return [str(x) for x in value]
    if not isinstance(value, str) or not value.strip():
        return []
    try:
        got = ast.literal_eval(value)
        return [str(x) for x in got] if isinstance(got, (list, tuple)) else []
    except (ValueError, SyntaxError):
        body = value.strip().strip("[]")
        return [x.strip().strip("'\"") for x in body.split(",") if x.strip()]


def find_report(pack_id: str | None = None, wid: str = workbench.DEFAULT_ID) -> tuple[Path, dict]:
    """找某工作台、某组合最新一份 combo_perf 报告；pack_id 为空时取最新任意组合。"""
    picks = []
    for d in workbench.report_dirs(wid, "combo_perf_*"):
        meta_path = d / "summary.json"
        if not meta_path.exists() or not (d / "blocks.csv").exists():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if str(meta.get("workbench") or workbench.DEFAULT_ID) != wid:
            continue
        if pack_id and meta.get("id") != pack_id:
            continue
        picks.append((d.stat().st_mtime, d, meta))
    if not picks:
        raise FileNotFoundError(f"没有找到组合报告：{pack_id or '任意组合'}")
    picks.sort(key=lambda x: x[0])
    _, path, meta = picks[-1]
    return path, meta


def load(pack_id: str | None = None, report: str | Path | None = None,
         wid: str = workbench.DEFAULT_ID) -> dict:
    path, meta = (Path(report), json.loads((Path(report) / "summary.json").read_text(encoding="utf-8"))) \
        if report else find_report(pack_id, wid)
    df = pd.read_csv(path / "blocks.csv")
    blocks = []
    prev: set[str] = set()
    for i, row in df.iterrows():
        held = _as_list(row.get("holdings"))
        held_set = set(held)
        added = [s for s in held if s not in prev]
        removed = [s for s in prev if s not in held_set]
        blocks.append({
            "n": i + 1,
            "start": str(row.get("start")),
            "holdings": held,
            "k": len(held),
            "turnover": float(row.get("turnover") or 0.0),
            "ret": float(row.get("ret") or 0.0),
            "score_mean": float(row.get("score_mean") or 0.0),
            "added": added,
            "removed": removed,
        })
        prev = held_set

    if not blocks:
        raise ValueError(f"报告里没有持仓区块：{path}")

    cur = blocks[-1]
    progress = meta.get("last_progress") or {}
    if not progress:
        try:
            daily = pd.read_csv(path / "daily.csv")
            dates = pd.to_datetime(daily["date"]).dropna()
            progress = last_block_progress(
                dates, cur["start"], int(meta.get("step") or 20), meta.get("window_end")
            )
        except (OSError, KeyError, ValueError):
            progress = {}
    cur["progress"] = progress
    n_sym = int(meta.get("universe") or 0) or None
    weight = 1.0 / cur["k"] if cur["k"] else 0.0

    # 个股档案：在多少期出现过、首次/最近、当前是否持有
    book: dict[str, dict] = {}
    for b in blocks:
        for s in b["holdings"]:
            rec = book.setdefault(s, {"symbol": s, "count": 0, "first": b["start"], "last": b["start"],
                                      "now": False})
            rec["count"] += 1
            rec["last"] = b["start"]
            rec["now"] = s in cur["holdings"]

    stats = {
        "blocks": len(blocks),
        "first": blocks[0]["start"],
        "last": cur["start"],
        "avg_turnover": sum(b["turnover"] for b in blocks) / len(blocks),
        "avg_k": sum(b["k"] for b in blocks) / len(blocks),
        "symbols": len(book),
    }

    return {
        "pack_id": meta.get("id") or "",
        "name": meta.get("name") or meta.get("id") or "组合",
        "report": str(path),
        "workbench": str(meta.get("workbench") or workbench.DEFAULT_ID),
        "universe": n_sym,
        "top_k": cur["k"],
        "weight": weight,
        "step": int(meta.get("step") or 20),
        "current": cur,
        "progress": progress,
        "blocks": blocks,
        "book": sorted(book.values(), key=lambda r: (-r["count"], r["symbol"])),
        "stats": stats,
    }


def render_html(data: dict, recent: int = 8, out: Path | None = None) -> Path:
    cur = data["current"]
    st = data["stats"]
    progress_text = format_progress(data.get("progress"), short=True)
    progress_full = format_progress(data.get("progress"))
    recent_blocks = list(reversed(data["blocks"][-recent:]))
    cur_set = set(cur["holdings"])

    def ret_cls(v: float) -> str:
        return "pos" if v >= 0 else "neg"

    pending = (data.get("progress") or {}).get("status") == "pending"
    cards = [
        ("当前建仓日", cur["start"], progress_text or f"历史 {st['blocks']} 期 · {st['first']} 起"),
        ("持仓规模", f"{cur['k']} 只", f"股票池 {data['universe'] or '—'} 只 · 等权"),
        ("单票权重", f"{data['weight']:.1%}", "合计 100% · 不加杠杆"),
        ("计划换手" if pending else "本期换手", f"{cur['turnover']:.2f} 倍", "待生效" if pending else f"均值 {st['avg_turnover']:.2f}"),
        ("本期收益", "待生效" if pending else f"{cur['ret']:+.2%}", "不计收益" if pending else f"组合分 {cur['score_mean']:.3f}"),
    ]
    card_html = "".join(
        f"<div class='card'><div class='k'>{html.escape(k)}</div>"
        f"<div class='v'>{html.escape(v)}</div><div class='s'>{html.escape(s)}</div></div>"
        for k, v, s in cards)

    rows = []
    for s in cur["holdings"]:
        if s in cur["added"]:
            tag = "<span class='tag new'>新进</span>"
        else:
            tag = "<span class='tag keep'>续持</span>"
        rows.append(f"<tr><td>{html.escape(s)}</td><td>{data['weight']:.2%}</td><td>{tag}</td></tr>")
    chips_new = "".join(f"<span class='chip new'>{html.escape(s)}</span>" for s in cur["added"]) or "—"
    chips_out = "".join(f"<span class='chip out'>{html.escape(s)}</span>" for s in cur["removed"]) or "—"

    cards_recent = []
    for b in recent_blocks:
        chips = []
        for s in b["holdings"]:
            cls = "new" if s in b["added"] else ("keep" if s not in b["removed"] else "")
            chips.append(f"<span class='chip {cls}'>{html.escape(s)}</span>")
        cards_recent.append(
            f"<div class='hist'><div class='hh'>第 {b['n']} 期 · {b['start']}"
            f"<span class='hr {ret_cls(b['ret'])}'>{b['ret']:+.2%}</span>"
            f"<span class='hm'>{b['k']} 只 · 换手 {b['turnover']:.2f}</span></div>"
            f"<div class='chips'>{''.join(chips)}</div>"
            f"<div class='chg'>新增 {html.escape('、'.join(b['added']) or '—')} · "
            f"剔除 {html.escape('、'.join(b['removed']) or '—')}</div></div>")

    history_rows = []
    for b in reversed(data["blocks"]):
        hist_cls = ret_cls(b["ret"])
        history_rows.append(
            f"<tr><td>{b['n']}</td><td>{b['start']}</td><td>{b['k']}</td><td>{b['turnover']:.2f}</td>"
            f"<td class='{hist_cls}'>{b['ret']:+.2%}</td>"
            f"<td class='chg'>{html.escape('、'.join(b['added']) or '—')}</td>"
            f"<td class='chg'>{html.escape('、'.join(b['removed']) or '—')}</td>"
            f"<td class='hold'>{html.escape('、'.join(b['holdings']))}</td></tr>")

    book_rows = []
    for r in data["book"]:
        book_rows.append(
            f"<tr><td>{html.escape(r['symbol'])}</td><td>{r['count']}</td><td>{r['first']}</td>"
            f"<td>{r['last']}</td><td>{'是' if r['now'] else '—'}</td></tr>")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = out or (workbench.reports_root(data.get("workbench")) / f"holdings_{stamp}" / "holdings.html")
    out.parent.mkdir(parents=True, exist_ok=True)
    page = f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<title>组合持仓 · {html.escape(data['name'])}</title>
<style>
body{{margin:0;background:#f6f5f1;color:#1d2126;font-family:"Microsoft YaHei",system-ui}}
.wrap{{max-width:1180px;margin:0 auto;padding:22px 18px 46px}}
h1{{font-size:21px;margin:0 0 3px}} .lead{{color:#6f747b;font-size:12.5px}}
.cards{{display:grid;grid-template-columns:repeat(5,1fr);gap:10px;margin:15px 0 6px}}
.card{{background:#fff;border:1px solid #e6e3dc;padding:11px 13px}}
.k{{font-size:11.5px;color:#7c8188}} .v{{font-size:19px;font-weight:600;margin:3px 0 2px;font-variant-numeric:tabular-nums}}
.s{{font-size:11px;color:#8b9098}}
section{{margin-top:26px}} h2{{font-size:15px;margin:0 0 3px;padding-left:9px;border-left:3px solid #1f4e79}}
.note{{font-size:12.5px;color:#747980;margin:2px 0 9px}}
table{{width:100%;border-collapse:collapse;background:#fff;font-size:12.5px}}
th,td{{padding:7px 9px;border-bottom:1px solid #ecebe6;text-align:right}}
th:first-child,td:first-child,th:nth-child(2),td:nth-child(2){{text-align:left}}
th{{background:#fbfaf7;color:#6f747b;font-weight:500}} .hold{{text-align:left;color:#3f454c}}
.chg{{text-align:left;color:#7b8188;font-size:12px}} .pos{{color:#276749}} .neg{{color:#a33}}
.tag{{font-size:11px;padding:1px 7px;border:1px solid #d9d5cc;color:#6f747b}}
.tag.new{{border-color:#9fc3ab;color:#276749}} .tag.keep{{color:#8b9097}}
.chip{{display:inline-block;border:1px solid #e0ddd6;background:#fff;padding:3px 9px;margin:3px 5px 3px 0;
font-family:Consolas,monospace;font-size:12.5px}}
.chip.new{{border-color:#8fc3a1;color:#276749;font-weight:600}} .chip.out{{border-color:#d6a99d;color:#9c3a2a}}
.hist{{background:#fff;border:1px solid #e6e3dc;padding:10px 12px;margin-bottom:8px}}
.hh{{font-size:13px;font-weight:600}} .hr{{margin-left:10px;font-weight:600}} .hm{{float:right;color:#8b9098;font-weight:400;font-size:12px}}
.chips{{margin-top:3px}} .two{{display:grid;grid-template-columns:1.15fr .85fr;gap:20px}} .chgline{{color:#8b9098;font-size:11.5px;margin-top:3px}}
.tools{{display:flex;gap:10px;align-items:center;margin:4px 0 8px;font-size:12.5px;color:#5b6068}}
input{{padding:5px 8px;border:1px solid #ddd9d1;width:220px}}
.tw{{overflow-x:auto}} table{{min-width:980px}}
.foot{{margin-top:30px;padding-top:12px;border-top:1px solid #e6e3dc;color:#7b8087;font-size:12px;line-height:1.7}}
@media(max-width:820px){{.cards{{grid-template-columns:repeat(2,1fr)}}}}
</style></head><body><div class="wrap">
<h1>{html.escape(data['name'])} · 持仓</h1>
<div class="lead">最新建仓 {cur['start']} · {html.escape(progress_full) if progress_full else '持有进度待算'} · 数据源 {html.escape(Path(data['report']).name)} · 共 {st['blocks']} 期持仓</div>
<div class="cards">{card_html}</div>

<section><h2>当前持仓</h2>
<div class="note">等权 {data['weight']:.1%}/只；组合不做空、不加杠杆，现金比例 0。</div>
<div class="two"><table><thead><tr><th>代码</th><th>权重</th><th>状态</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table>
<div><div class="note">本期新进</div><div class="chips">{chips_new}</div>
<div class="note" style="margin-top:10px">本期剔除</div><div class="chips">{chips_out}</div></div></div>
</section>

<section><h2>最近 {len(recent_blocks)} 期持仓</h2>
<div class="note">从新到旧；绿色=该期新进，红色=该期剔除，灰色=续持。区块收益已扣交易费用。</div>
{''.join(cards_recent)}
</section>

<section><h2>持仓总历史（{st['blocks']} 期）</h2>
<div class="note">全部调仓区块，新到旧；持仓明细按打分顺序排列。</div>
<div class="tools"><span>过滤</span><input id="q" placeholder="输入股票代码 / 日期"><span id="cnt"></span></div>
<div class="tw"><table id="t"><thead><tr><th>期</th><th>建仓日</th><th>只数</th><th>换手</th><th>区块收益</th>
<th>新进</th><th>剔除</th><th>持仓明细</th></tr></thead><tbody>{''.join(history_rows)}</tbody></table></div>
</section>

<section><h2>个股档案（{len(data['book'])} 只曾持有）</h2>
<div class="note">出现期数越多、跨度越长，说明这套因子组合越依赖它；当前是否持有单列。</div>
<table><thead><tr><th>代码</th><th>持有期数</th><th>首次</th><th>最近</th><th>当前</th></tr></thead>
<tbody>{''.join(book_rows)}</tbody></table>
</section>

<div class="foot">口径：持仓来自最新一次组合实测的调仓区块，等权 1/K，未做波动缩放；区块收益为该期组合收益（已扣单边费用），
不是个股收益。个股档案按区块出现次数统计，{data['step']} 日一调仓。历史表现不代表未来。</div>
</div>
<script>
var q=document.getElementById('q'),tb=document.querySelector('#t tbody'),cnt=document.getElementById('cnt');
function f(){{var kw=q.value.trim().toLowerCase(),n=0;
Array.from(tb.rows).forEach(function(r){{var ok=!kw||r.innerText.toLowerCase().indexOf(kw)>=0;
r.style.display=ok?'':'none';if(ok)n++;}});cnt.textContent='显示 '+n+' 期';}}
q.addEventListener('input',f);f();
</script></body></html>"""
    out.write_text(page, encoding="utf-8")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="combo-holdings", description="组合持仓展示")
    ap.add_argument("--pack", default="cs_sign10", help="组合 ID；空则取最新报告")
    ap.add_argument("--report", default="", help="直接指定 combo_perf 报告目录")
    ap.add_argument("--recent", type=int, default=8, help="最近展示几期")
    ap.add_argument("--out", default="", help="输出 HTML 路径")
    ap.add_argument("--workbench", default=workbench.DEFAULT_ID, help="工作台 ID（wb1 为原工作台）")
    args = ap.parse_args(argv)
    data = load(args.pack or None, args.report or None, args.workbench)
    out = Path(args.out) if args.out else None
    path = render_html(data, recent=args.recent, out=out)
    print(f"持仓：{data['current']['start']} · {data['current']['k']} 只 · 单票 {data['weight']:.1%} · "
          f"{format_progress(data.get('progress'))} · 共 {data['stats']['blocks']} 期")
    print("REPORT_PATH=" + str(path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
