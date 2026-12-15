"""研究台：参数网格 × 单因子剔除，一次跑出多组变体，输出可排序/筛选的对比页。

用途：
- 挑选：同一批因子，扫仓位集中度、换仓周期、配权方式、费率，看哪套在「回撤 ≥ −25%」下最优；
- 研究：drop-one 逐项剔除单因子，看谁是真贡献、谁在拖后腿；
- 结果可读：表格可点表头排序、可输入过滤、达标行标绿、超标标红，附净值对比图与结论句。
"""
from __future__ import annotations

from .env import app_root

import argparse
import html
import itertools
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as cfgmod
from . import factor_silence
from . import workbench
from .combo_perf import evaluate, _universe
from .combo_specs import load_specs
from .cs_combo import bench_daily
from .cs_screen import build_full_panel
from .factor_pipeline import winsor_z
from .cross_section import MIN_XS

ROOT = app_root()
RECORDS = ROOT / "data" / "experiments" / "index.json"
MODE_CN = {"sign_equal": "仅方向等权", "ic": "滚动IC", "custom": "自定义"}
RANK_CN = {"sharpe": "夏普", "annual": "年化", "maxdd": "最大回撤", "calmar": "卡玛",
           "oos_annual": "后40%年化", "oos_sharpe": "后40%夏普", "oos_maxdd": "后40%回撤"}
RANK_KEYS = list(RANK_CN)
LIMIT = 60


def _summarize(r: dict) -> dict:
    m, oos = r["m"], r["oos"]
    tot = sum(r["contrib"].values()) if r.get("contrib") else 0.0
    return {
        "annual": m.get("annual"), "sharpe": m.get("sharpe"), "maxdd": m.get("maxdd"),
        "vol": m.get("vol"), "win": m.get("win"), "calmar": m.get("calmar"),
        "oos_annual": oos.get("annual") if oos else None,
        "oos_sharpe": oos.get("sharpe") if oos else None,
        "oos_maxdd": oos.get("maxdd") if oos else None,
        "turnover": r["turnover"], "n_factors": len(r["ids"]),
        "contrib": r.get("contrib"), "total_contrib": tot,
    }


def build_variants(base: dict, top_fracs, steps, modes, fee_bps, drop_one=False):
    out = []
    base_mode = base.get("weight_mode") or "sign_equal"
    fee0 = float(base.get("fee_oneway") or 0.001) * 1e4
    for tf, st, md, fb in itertools.product(top_fracs, steps, modes, fee_bps):
        spec = dict(base)
        spec["top_frac"] = tf
        spec["rebalance_days"] = int(st)
        spec["fee_oneway"] = float(fb) / 1e4
        spec["weight_mode"] = md
        if md == "custom" and not spec.get("weights"):
            spec["weights"] = {f: 1.0 for f in spec["factors"]}
        spec["id"] = f"{base['id']}|tf{int(tf*100)}|s{int(st)}|{md}|f{int(fb)}"
        spec["name"] = f"{tf:.0%}集中/{st}日/{MODE_CN.get(md, md)}/{fb:.0f}bp"
        out.append(spec)
        if drop_one and len(base["factors"]) > 3:
            for drop in base["factors"]:
                d = dict(spec)
                d["factors"] = [f for f in base["factors"] if f != drop]
                d["id"] = spec["id"] + f"|drop:{drop}"
                d["name"] = spec["name"] + f"/剔{drop}"
                d["weights"] = {k: v for k, v in (spec.get("weights") or {}).items() if k != drop}
                out.append(d)
    return out


def _rank(rows, key):
    """回撤类越接近 0 越好；其余指标越大越好。"""
    if key in ("maxdd", "oos_maxdd"):
        return sorted(rows, key=lambda r: r.get(key) if r.get(key) is not None else -9.0, reverse=True)
    return sorted(rows, key=lambda r: r.get(key) if r.get(key) is not None else -9e9, reverse=True)


def _html(rows, ranked, base_name, out: Path, rank_key):
    import base64
    import io
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Microsoft YaHei"
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(8.4, 3.3), dpi=180)
    for row in ranked[:6]:
        r = row["_result"]
        daily, v = r["daily"], np.isfinite(r["daily"])
        ax.plot(r["dates"][v], np.cumprod(1 + daily[v]), lw=1.3,
                label=f"{row['label'].split('集中')[0]}{'/'.join(row['label'].split('/')[1:])}（{row['sharpe']:.2f}）"[:28])
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=7, frameon=False, ncol=3)
    ax.set_ylabel("净值（起点=1）", fontsize=8)
    ax.grid(axis="y", color="#e2e5e9", lw=0.7)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    img = base64.b64encode(buf.getvalue()).decode()

    best = ranked[0] if ranked else None
    pass_n = sum(1 for r in rows if r["pass"])
    rk = RANK_CN.get(rank_key, rank_key)
    concl = (f"共 {len(rows)} 套变体，{pass_n} 套满足「回撤不差于 −25%」；按 {rk} 最优为 "
             f"{best['label']}：年化 {best['annual']:+.2%}、夏普 {best['sharpe']:.2f}、回撤 {best['maxdd']:.1%}、"
             f"后40%年化 {best['oos_annual']:+.2%}" if best and best.get("oos_annual") is not None
             else (f"共 {len(rows)} 套变体，{pass_n} 套满足「回撤不差于 −25%」；按 {rk} 最优为 "
                   f"{best['label']}：年化 {best['annual']:+.2%}、夏普 {best['sharpe']:.2f}、回撤 {best['maxdd']:.1%}"
                   if best else "没有可比较的结果"))

    trs = []
    for i, row in enumerate(ranked, 1):
        cls = "ok" if row["pass"] else "bad"
        cells = [str(i), html.escape(row["label"]), f"{row['top_frac']:.0%}", str(row["step"]),
                 html.escape(MODE_CN.get(row["mode"], row["mode"])), f"{row['fee_bp']:.0f}",
                 str(row["n_factors"]), f"{row['annual']:+.2%}", f"{row['sharpe']:.2f}",
                 f"{row['maxdd']:.1%}", f"{row['oos_annual']:+.2%}" if row["oos_annual"] is not None else "—",
                 f"{row['oos_sharpe']:.2f}" if row.get("oos_sharpe") is not None else "—",
                 f"{row['oos_maxdd']:.1%}" if row.get("oos_maxdd") is not None else "—",
                 f"{row['turnover']:.2f}", "✓" if row["pass"] else "✗"]
        trs.append(f'<tr class="{cls}">' + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")

    heads = ["#", "变体", "集中度", "换仓", "配权", "费率bp", "因子数", "年化", "夏普", "回撤",
             "后40%年化", "后40%夏普", "后40%回撤", "换手", "达标"]
    page = f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><title>研究台 · 参数网格</title>
<style>
body{{margin:0;background:#f6f5f1;font-family:"Microsoft YaHei",system-ui;color:#1d2126}}
.wrap{{max-width:1120px;margin:0 auto;padding:22px 16px 48px}}
h1{{font-size:20px;margin:0 0 3px}} .lead{{color:#6f747b;font-size:12.5px}}
.concl{{background:#fff;border-left:3px solid #1f4e79;padding:9px 12px;margin:12px 0;font-size:13px}}
img{{width:100%;background:#fff;border:1px solid #e4e1d9;margin:8px 0 14px}}
.tools{{display:flex;gap:10px;align-items:center;margin-bottom:8px;font-size:12.5px;color:#5b6068}}
input[type=text]{{padding:5px 8px;border:1px solid #ddd9d1;width:240px}}
table{{width:100%;border-collapse:collapse;background:#fff;font-size:12.5px}}
th,td{{padding:7px 9px;border-bottom:1px solid #ecebe6;text-align:right;white-space:nowrap}}
th:nth-child(2),td:nth-child(2){{text-align:left}}
th{{background:#fbfaf7;color:#6f747b;font-weight:500;cursor:pointer;user-select:none}}
tr.ok td:nth-child(15){{color:#276749;font-weight:600}}
tr.bad td:nth-child(15){{color:#a33;font-weight:600}}
.tw{{overflow-x:auto}} table{{min-width:1040px}}
tr.hl{{background:#fffbe8}}
.hint{{color:#8a9098;font-size:11.5px;margin-top:8px}}
</style></head><body><div class="wrap">
<h1>研究台 · {html.escape(base_name)}</h1>
<div class="lead">参数网格 + 单因子剔除；点表头排序，输入关键字过滤变体，达标=回撤不差于 −25%。</div>
<div class="concl">{html.escape(concl)}</div>
<img src="data:image/png;base64,{img}">
<div class="tools"><span>过滤</span><input type="text" id="q" placeholder="输入因子名 / 配权 / 集中度"><label><input type="checkbox" id="onlypass"> 只看达标</label><span id="cnt"></span></div>
<div class="tw"><table id="t"><thead><tr>{''.join(f'<th data-i="{i}">{h}</th>' for i, h in enumerate(heads))}</tr></thead><tbody>{''.join(trs)}</tbody></table></div>
<div class="hint">贡献分解口径：区块内持仓打分按因子份额 × 区块收益累加，未扣成本，用于比较相对贡献，不等同会计收益。</div>
</div>
<script>
var tb=document.querySelector('#t tbody'), q=document.getElementById('q'), op=document.getElementById('onlypass'), cnt=document.getElementById('cnt');
var dir={{}};
function filter(){{
  var kw=q.value.trim().toLowerCase(), only=op.checked, n=0;
  Array.from(tb.rows).forEach(function(r){{
    var okk=(!kw || r.innerText.toLowerCase().indexOf(kw)>=0) && (!only || r.className.indexOf('ok')>=0);
    r.style.display=okk?'':'none'; if(okk)n++;
  }});
  cnt.textContent='显示 '+n+' 行';
}}
q.addEventListener('input',filter); op.addEventListener('change',filter); filter();
Array.from(document.querySelectorAll('#t th')).forEach(function(th){{
  th.addEventListener('click',function(){{
    var i=+th.dataset.i, rows=Array.from(tb.rows), d=dir[i]=!(dir[i]||false);
    rows.sort(function(a,b){{
      var x=a.cells[i].innerText.replace('%','').replace('+',''), y=b.cells[i].innerText.replace('%','').replace('+','');
      var nx=parseFloat(x), ny=parseFloat(y);
      if(!isNaN(nx)&&!isNaN(ny)) return d?ny-nx:nx-ny;
      return d?y.localeCompare(x,'zh'):x.localeCompare(y,'zh');
    }});
    rows.forEach(function(r){{tb.appendChild(r)}});
  }});
}});
</script></body></html>"""
    path = out / "research.html"
    path.write_text(page, encoding="utf-8")
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(prog="combo-research", description="参数网格与单因子剔除研究")
    ap.add_argument("--base", default="cs_sign10")
    ap.add_argument("--top-frac", default="", help="逗号分隔，如 0.15,0.25,0.35")
    ap.add_argument("--step", default="", help="逗号分隔换仓天数")
    ap.add_argument("--mode", default="", help="sign_equal,ic,custom")
    ap.add_argument("--fee-bp", default="", help="逗号分隔单边费率 bp")
    ap.add_argument("--drop-one", action="store_true", help="同时做逐因子剔除")
    ap.add_argument("--rank-by", default="sharpe", choices=RANK_KEYS,
                    help=("排序指标：" + "、".join(f"{k}={v}" for k, v in RANK_CN.items())).replace("%", "%%"))
    ap.add_argument("--tag", default="")
    ap.add_argument("--workbench", default=workbench.DEFAULT_ID, help="工作台 ID（wb1 为原工作台）")
    args = ap.parse_args(argv)

    cfg = workbench.cfg_for(args.workbench, cfgmod.load_config())
    syms = _universe(cfg)
    if len(syms) < MIN_XS:
        print(f"工作台 {args.workbench} 只有 {len(syms)} 只标的；横截面因子至少需要 {MIN_XS} 只。")
        return 2
    specs = load_specs(cfg)
    if args.base not in specs:
        print("找不到基准组合", args.base)
        return 2
    base = specs[args.base]
    hit = factor_silence.blocked(args.workbench, base.get("factors", []))
    if hit:
        print(f"基准组合「{args.base}」含静默因子：{', '.join(hit)}；"
              "研究台会使用这些因子，请先恢复使用或换组合。")
        return 2
    tf = [float(x) for x in args.top_frac.split(",") if x.strip()] or [float(base.get("top_frac") or 0.25)]
    st = [int(x) for x in args.step.split(",") if x.strip()] or [int(base.get("rebalance_days") or 20)]
    md = [x.strip() for x in args.mode.split(",") if x.strip()] or [base.get("weight_mode") or "sign_equal"]
    fb = [float(x) for x in args.fee_bp.split(",") if x.strip()] or [float(base.get("fee_oneway") or 0.001) * 1e4]

    variants = build_variants(base, tf, st, md, fb, drop_one=args.drop_one)
    if len(variants) > LIMIT:
        print(f"变体 {len(variants)} 超过上限 {LIMIT}，请缩小网格")
        return 2

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = workbench.reports_root(args.workbench) / f"research_{stamp}{('_' + args.tag) if args.tag else ''}"
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    syms = _universe(cfg)
    cache = {}
    for i, spec in enumerate(variants, 1):
        key = tuple(sorted(spec["factors"]))
        try:
            if key not in cache:
                panel = build_full_panel(syms, ids=list(spec["factors"]))
                cache[key] = (panel, winsor_z(panel["x"]), bench_daily(panel))
            panel, xz, bench = cache[key]
            r = evaluate(spec, cfg, panel=panel, xz=xz, bench=bench)
        except Exception as exc:
            print(f"  [{i}/{len(variants)}] {spec['name']} 失败：{exc}")
            continue
        s = _summarize(r)
        row = {"label": spec["name"], "id": spec["id"], "top_frac": spec["top_frac"],
               "step": spec["rebalance_days"], "mode": spec["weight_mode"], "fee_bp": spec["fee_oneway"] * 1e4,
               "pass": bool(s["maxdd"] is not None and s["maxdd"] > -0.25), **s, "_result": r}
        rows.append(row)
        print(f"  [{i}/{len(variants)}] {spec['name']}: 年化 {s['annual']:+.2%} 夏普 {s['sharpe']:.2f} 回撤 {s['maxdd']:.1%}")

    if not rows:
        print("没有成功的变体")
        return 1

    ranked = _rank(rows, args.rank_by)
    ranked[0]["hl"] = True
    csv_rows = [{k: v for k, v in r.items() if k not in ("_result", "contrib")} for r in rows]
    pd.DataFrame(csv_rows).to_csv(out / "results.csv", index=False, encoding="utf-8-sig")
    ser = [{"label": r["label"], "id": r["id"], "annual": r["annual"], "sharpe": r["sharpe"],
            "maxdd": r["maxdd"], "pass": r["pass"], "contrib": (r["contrib"] or {})} for r in rows]
    (out / "results.json").write_text(json.dumps(ser, ensure_ascii=False, indent=2), encoding="utf-8")
    visual = _html(rows, ranked, base.get("name", args.base), out, args.rank_by)

    record = {"time": stamp, "workbench": args.workbench, "base": args.base, "variants": len(rows),
              "grid": {"top_frac": tf, "step": st, "mode": md, "fee_bp": fb, "drop_one": args.drop_one},
              "rank_by": args.rank_by, "best": {k: ranked[0][k] for k in ("label", "annual", "sharpe", "maxdd")},
              "report": str(out)}
    RECORDS.parent.mkdir(parents=True, exist_ok=True)
    try:
        doc = json.loads(RECORDS.read_text(encoding="utf-8")) if RECORDS.exists() else {"experiments": []}
    except ValueError:
        doc = {"experiments": []}
    doc.setdefault("experiments", []).append(record)
    RECORDS.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")

    print("最优：", ranked[0]["label"], f"年化 {ranked[0]['annual']:+.2%} 夏普 {ranked[0]['sharpe']:.2f} 回撤 {ranked[0]['maxdd']:.1%}")
    print(f"HTML：{visual}")
    print("REPORT_PATH=" + str(visual))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
