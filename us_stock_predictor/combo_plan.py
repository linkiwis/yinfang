"""批量生成组合草案：从候选库可执行项按等级/风格/规模生成多套组合，供批量实测。

生成规则（确定性，seed 固定可复现）：
1. 首选套：按等级优先、|IC中性| 降序取前 N；
2. 风格均衡套：按风格轮流取，尽量覆盖多种风格；
3. 其余套：在允许池内无放回抽样，保证与已有套不完全相同；
全部只取已建档因子，不掺未检验项。
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from . import factor_registry
from . import factor_tags
from .config import load_config
from .combo_specs import save_plan

GRADE_ORDER = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4}


def _pool(grades, styles, table=None, paused=None):
    paused = set(paused or ())
    rows = []
    for fid, f in (table or factor_tags._table()).items():  # 传工作台评级表时只用本工作台
        if fid in paused:
            continue
        g = str(f.get("原评级") or "未评")
        if grades and g not in grades:
            continue
        if styles and str(f.get("风格") or "其他") not in styles:
            continue
        if f.get("可执行") is False:
            continue
        rows.append((fid, f))
    rows.sort(key=lambda kv: (GRADE_ORDER.get(str(kv[1].get("原评级") or "未评"), 9),
                              -abs(kv[1].get("IC中性") or 0)))
    return rows


def generate(grades=("B", "C"), styles=(), size=10, count=5, prefix="trial", seed=7,
             weight_mode="sign_equal", top_frac=0.25, step=20, fee=0.001, table=None, paused=None):
    pool = _pool(set(grades), set(styles), table=table, paused=paused)
    if len(pool) < size:
        raise ValueError(f"允许池只有 {len(pool)} 项，不够组成 {size} 项的组合"
                         + (f"（已排除静默 {len(set(paused or ()))} 项）" if paused else ""))
    chosen = []
    # 1) 等级/IC 优先套
    chosen.append([kv[0] for kv in pool[:size]])
    # 2) 风格均衡套
    if count >= 2:
        by_style = {}
        for fid, f in pool:
            by_style.setdefault(str(f.get("风格") or "其他"), []).append(fid)
        balanced, used = [], set()
        while len(balanced) < size and len(used) < len(pool):
            for st in sorted(by_style):
                for fid in by_style[st]:
                    if fid not in used:
                        balanced.append(fid)
                        used.add(fid)
                        break
                if len(balanced) >= size:
                    break
        if len(balanced) == size:
            chosen.append(balanced)
    # 3) 其余抽样套
    rng = random.Random(seed)
    ids_all = [kv[0] for kv in pool]
    guard = 0
    while len(chosen) < count and guard < 500:
        guard += 1
        cand = rng.sample(ids_all, size)
        if cand not in chosen:
            chosen.append(cand)
    specs = []
    for i, fids in enumerate(chosen[:count], 1):
        pid = f"{prefix}_{i:02d}"
        specs.append({"id": pid, "name": f"{prefix} #{i}", "factors": fids,
                      "weight_mode": weight_mode,
                      "weights": {f: 1.0 for f in fids} if weight_mode == "custom" else {},
                      "top_frac": top_frac, "rebalance_days": step, "fee_oneway": fee,
                      "priority": 50 + i, "note": "批量生成草案"})
    return specs


def main(argv=None):
    ap = argparse.ArgumentParser(prog="combo-plan", description="批量生成组合草案")
    ap.add_argument("--grades", default="B,C")
    ap.add_argument("--styles", default="", help="逗号分隔；空=全部风格")
    ap.add_argument("--size", type=int, default=10)
    ap.add_argument("--count", type=int, default=5)
    ap.add_argument("--prefix", default="trial")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--mode", default="sign_equal", choices=["sign_equal", "ic", "custom"])
    ap.add_argument("--workbench", default="wb1", help="按哪个工作台的评级表生成；默认 wb1 基线")
    args = ap.parse_args(argv)
    from . import factor_retest
    from . import factor_silence
    table = {f["id"]: f for f in factor_retest.effective(args.workbench).get("factors", []) if f.get("id")}
    paused = factor_silence.paused_ids(args.workbench)
    specs = generate(grades=[g for g in args.grades.split(",") if g],
                     styles=[s for s in args.styles.split(",") if s],
                     size=args.size, count=args.count, prefix=args.prefix,
                     seed=args.seed, weight_mode=args.mode, table=table, paused=paused)
    path = save_plan(args.prefix, specs)
    print(f"已生成 {len(specs)} 套草案 → {path}")
    if paused:
        print(f"  已排除本工作台静默因子 {len(paused)} 项：{', '.join(sorted(paused))}")
    for s in specs:
        print(f"  {s['id']}（{len(s['factors'])} 项）: {', '.join(s['factors'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
