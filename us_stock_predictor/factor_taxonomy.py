"""因子分类档案：给每个可算因子打上风格、等级、窗口、方向、期限、冗余、生产状态等标签。

数据来源：
  - 公式定义：factor_runtime.py / factor_zoo_runtime.py / factor_zoo_c13.py（人工核对后写死标签）
  - 量化指标：factor_pipeline_<stamp>/pipeline.csv（IC、t、分层、衰减、覆盖）
  - 冗余判定：同目录 corr.csv（|ρ| ≥ 0.70）
产物：data/factor_taxonomy.json、reports/factor_taxonomy_<stamp>/taxonomy.csv 与 report.md
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as cfgmod

CORR_CUT = 0.70

# id -> (风格, 风格细分, 中文名, 家族, 窗口天数, 计算类型, 数据依赖)
META = {
    "OLD1": ("趋势", "均线趋势", "均线趋势", "OLD8（原8）", 60, "时序", "OHLC"),
    "OLD2": ("趋势", "MACD", "MACD", "OLD8（原8）", 26, "时序", "OHLC"),
    "OLD3": ("摆动", "RSI", "RSI(14)", "OLD8（原8）", 14, "时序", "OHLC"),
    "OLD4": ("摆动", "KDJ", "KDJ", "OLD8（原8）", 9, "时序", "OHLC"),
    "OLD5": ("区间", "布林位置", "布林位置", "OLD8（原8）", 20, "时序", "OHLC"),
    "OLD6": ("趋势", "动量", "动量20/60", "OLD8（原8）", 60, "时序", "OHLC"),
    "OLD7": ("量价", "量价配合", "量价配合", "OLD8（原8）", 20, "时序", "OHLCV"),
    "OLD8": ("区间", "52周位置", "52周位置", "OLD8（原8）", 252, "时序", "OHLC"),
    "vol_rvup_20": ("波动", "上行波动", "上行波动占比", "vol", 20, "时序", "OHLC"),
    "qlib158_vstd20": ("波动", "成交量波动", "量标准差/量", "qlib158", 20, "时序", "VOL"),
    "qlib158_klen": ("形态", "振幅", "振幅(高-低)/开", "qlib158", 1, "时序", "OHLC"),
    "qlib158_klow2": ("形态", "下影", "下影/开", "qlib158", 1, "时序", "OHLC"),
    "qlib158_kup2": ("形态", "上影", "上影/开", "qlib158", 1, "时序", "OHLC"),
    "qlib158_ksft": ("形态", "影线偏移", "(2收-高-低)/开", "qlib158", 1, "时序", "OHLC"),
    "qlib158_imin10": ("区间", "低点位置", "10日最低位置", "qlib158", 10, "时序", "LOW"),
    "qlib158_rsv20": ("摆动", "随机指标", "RSV(20)", "qlib158", 20, "时序", "OHLC"),
    "qlib158_rsqr20": ("趋势", "趋势拟合度", "20日R²", "qlib158", 20, "时序", "CLOSE"),
    "qlib158_rsqr5": ("趋势", "趋势拟合度", "5日R²", "qlib158", 5, "时序", "CLOSE"),
    "qlib158_vma20": ("量能", "量比", "20日均量/当日量", "qlib158", 20, "时序", "VOL"),
    "qlib158_vma30": ("量能", "量比", "30日均量/当日量", "qlib158", 30, "时序", "VOL"),
    "qlib158_vsump20": ("量能", "放量占比", "20日放量天数占比", "qlib158", 20, "时序", "VOL"),
    "qlib158_sumd20": ("量价", "买卖压力", "20日买卖压力差", "qlib158", 20, "时序", "CLOSE"),
    "ma_dist_13": ("趋势", "均线偏离", "13日均线偏离", "legacy", 13, "时序", "CLOSE"),
    "a360_close_46": ("反转", "中期收益", "46日收益率", "a360", 46, "时序", "CLOSE"),
    "path_dddur_120": ("区间", "回撤持续", "120日低于最高天数占比", "path", 120, "时序", "CLOSE"),
    "path_lo_120": ("区间", "低点距离", "距120日低点", "path", 120, "时序", "LOW"),
    "path_under_90": ("趋势", "均线天数", "90日低于均线天数占比", "path", 90, "时序", "CLOSE"),
    "dist_upfr_60": ("反转", "上涨频率", "60日上涨天数占比", "dist", 60, "时序", "CLOSE"),
    "dist_amax_90": ("区间", "高点时间", "90日最高点距今", "dist", 90, "时序", "CLOSE"),
    "lib_cr_10": ("量价", "CR能量", "10日CR", "lib", 10, "时序", "OHLC"),
    "lib_cr_60": ("量价", "CR能量", "60日CR", "lib", 60, "时序", "OHLC"),
    "ch_brk_78": ("趋势", "通道突破", "78日通道突破占比", "ch", 78, "时序", "OHLC"),
    "vp_pvcorr_20": ("量价", "量价相关", "20日量价相关", "vp", 20, "时序", "OHLCV"),
    "vp_pvdiv_60": ("量价", "量价背离", "60日涨缩量占比", "vp", 60, "时序", "OHLCV"),
    "academic_bab": ("风险", "低beta", "低beta(负z)", "academic", 252, "截面", "CLOSE"),
    "academic_hml": ("反转", "长期反转", "252日收益负z", "academic", 252, "截面", "CLOSE"),
    "finta_cmo9": ("摆动", "CMO", "CMO(9)", "finta", 9, "时序", "CLOSE"),
    "finta_ppo": ("趋势", "PPO", "PPO(12,26)", "finta", 26, "时序", "CLOSE"),
    "finta_macd_hist": ("趋势", "MACD柱", "MACD柱", "finta", 26, "时序", "CLOSE"),
    "alpha101_004": ("反转", "低点排名", "-ts_rank(rank(低),9)", "alpha101", 9, "截面", "LOW"),
    "alpha101_023": ("反转", "高价突破", "高位突破反转", "alpha101", 20, "时序", "HIGH"),
    "alpha101_030": ("量价", "量价排名", "符号+量能排名", "alpha101", 20, "截面", "OHLCV"),
    "alpha101_034": ("波动", "波动比+短期反转", "2/5日波动比排名", "alpha101", 5, "截面", "CLOSE"),
    "alpha101_049": ("反转", "价格分段", "10日分段反转(0.1)", "alpha101", 20, "时序", "CLOSE"),
    "alpha101_051": ("反转", "价格分段", "10日分段反转(0.05)", "alpha101", 20, "时序", "CLOSE"),
    "alpha101_053": ("形态", "日内重心变化", "-Δ((收-低)-(高-收))", "alpha101", 9, "时序", "OHLC"),
    "alpha101_054": ("形态", "日内形态", "开收高低幂次比", "alpha101", 1, "时序", "OHLC"),
    "alpha101_092": ("量价", "量价相关排名", "min(两路排名)", "alpha101", 49, "截面", "OHLCV"),
    "gtja191_048": ("量价", "量能反转", "符号+量能(负)", "gtja191", 20, "截面", "OHLCV"),
    "gtja191_091": ("反转", "高位+量价", "接近5日高点的负排名", "gtja191", 40, "截面", "OHLCV"),
    "gtja191_126": ("价格水平", "价格水平", "(收+高+低)/3", "gtja191", 1, "时序", "OHLC"),
    "gtja191_191": ("量价", "量价+形态", "量价相关+重心偏移", "gtja191", 20, "时序", "OHLCV"),
    "cdl_tristar": ("形态", "K线形态", "三连十字星", "cdl", 3, "时序", "OHLC"),
}

SOURCE_MAP = {
    "qlib158": "Microsoft qlib (MIT)",
    "alpha101": "WorldQuant《101 Formulaic Alphas》(公开论文)",
    "gtja191": "国泰君安 Alpha191 (公开研报)",
    "finta": "finta (MIT)",
    "academic": "学术文献 (Fama-French / BAB 等)",
    "cdl": "TA-Lib 形态定义 (公开)",
}
DEFAULT_SOURCE = "本项目自行实现"

GRADE_MAP = {"A": "高", "B": "高", "C": "中", "D": "低", "E": "低"}


def window_bucket(w):
    if w <= 20:
        return "短(≤20日)"
    if w <= 90:
        return "中(21-90日)"
    return "长(>90日)"


def horizon_tag(ic1, ic20):
    if not (np.isfinite(ic1) and np.isfinite(ic20)):
        return "未知"
    if abs(ic20) >= 2 * abs(ic1) and abs(ic20) > 0:
        return "中长(20日仍在增强)"
    if abs(ic1) >= 2 * abs(ic20) and abs(ic1) > 0:
        return "短(集中在1-5日)"
    return "均衡"


def redundancy(corr, ids):
    out = {}
    for i, fid in enumerate(ids):
        row = np.abs(corr[i].copy())
        row[i] = 0
        j = int(np.nanargmax(row))
        out[fid] = (ids[j], float(corr[i, j])) if row[j] >= CORR_CUT else (None, float(row[j]))
    return out


def latest_pipeline(root: Path) -> Path:
    dirs = sorted((root / "reports").glob("factor_pipeline_*"))
    if not dirs:
        raise SystemExit("找不到 factor_pipeline 产物，先跑 pipeline")
    return dirs[-1]


def main():
    root = Path(cfgmod.ROOT_DIR)
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else latest_pipeline(root)
    df = pd.read_csv(src / "pipeline.csv")
    corr = pd.read_csv(src / "corr.csv", index_col=0).to_numpy()
    ids = list(df["id"])
    missing = [i for i in ids if i not in META]
    extra = [i for i in META if i not in ids]
    if missing or extra:
        raise SystemExit(f"标签未覆盖：缺 {missing} / 多 {extra}")

    red = redundancy(corr, ids)
    rows = []
    for _, r in df.iterrows():
        fid = r["id"]
        style, sub, cn, fam, win, kind, dep = META[fid]
        partner, rho = red[fid]
        rows.append({
            "id": fid,
            "中文名": cn,
            "风格": style,
            "风格细分": sub,
            "家族": fam,
            "来源": SOURCE_MAP.get(fam, DEFAULT_SOURCE),
            "窗口": int(win),
            "窗口档": window_bucket(win),
            "计算类型": kind,
            "数据依赖": dep,
            "等级": GRADE_MAP.get(r["grade"], "低"),
            "原评级": r["grade"],
            "方向": "正向" if (np.isfinite(r["ic_neu"]) and r["ic_neu"] > 0) else "反向",
            "IC原": round(float(r["ic_raw"]), 4) if np.isfinite(r["ic_raw"]) else None,
            "IC中性": round(float(r["ic_neu"]), 4) if np.isfinite(r["ic_neu"]) else None,
            "t中性": round(float(r["t_neu"]), 2) if np.isfinite(r["t_neu"]) else None,
            "分层单调": round(float(r["mono_neu"]), 2) if np.isfinite(r["mono_neu"]) else None,
            "Q5-Q1": round(float(r["spread"]) * 100, 2) if np.isfinite(r["spread"]) else None,
            "分段一致": int(r["stable_neu"]),
            "IC_1日": round(float(r["ic_h1"]), 4) if np.isfinite(r["ic_h1"]) else None,
            "IC_5日": round(float(r["ic_h5"]), 4) if np.isfinite(r["ic_h5"]) else None,
            "IC_10日": round(float(r["ic_h10"]), 4) if np.isfinite(r["ic_h10"]) else None,
            "IC_20日": round(float(r["ic_h20"]), 4) if np.isfinite(r["ic_h20"]) else None,
            "作用期限": horizon_tag(r["ic_h1"], r["ic_h20"]),
            "覆盖": round(float(r["cov"]), 3),
            "覆盖档": "全覆盖" if r["cov"] >= 0.9 else ("部分覆盖" if r["cov"] >= 0.6 else "低覆盖"),
            "正交后IC": round(float(r["ic_orth"]), 4) if np.isfinite(r["ic_orth"]) else None,
            "冗余": f"重复于 {partner}" if partner else "唯一",
            "生产状态": "已入生产" if fid.startswith("OLD") else ("候选" if r["grade"] in ("A", "B", "C") else "淘汰"),
            "评分": round(abs(float(r["ic_neu"])) * 100, 1) if np.isfinite(r["ic_neu"]) else 0.0,
        })
    tax = pd.DataFrame(rows)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = root / "reports" / f"factor_taxonomy_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    tax.to_csv(out_dir / "taxonomy.csv", index=False, encoding="utf-8-sig")

    canon = root / "data" / "factor_taxonomy.json"
    canon.parent.mkdir(parents=True, exist_ok=True)
    payload = {"updated": stamp, "source_pipeline": str(src),
               "dimensions": ["风格", "风格细分", "家族", "窗口档", "计算类型", "数据依赖",
                              "等级", "方向", "作用期限", "覆盖档", "冗余", "生产状态"],
               "factors": rows}
    canon.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["# 因子分类档案", "",
             f"共 {len(tax)} 项，量化指标取自 `{src.name}`（27 只美股正股、968 天、20 日预测期）。",
             "等级口径：A/B = 高，C = 中，D/E = 低（依据九步流程的 IC 中性化后强度、t 值、分层单调、分段一致）。", ""]

    lines += ["## 风格 × 等级", "", "| 风格 | 高 | 中 | 低 | 小计 |", "|---|---:|---:|---:|---:|"]
    ct = pd.crosstab(tax["风格"], tax["等级"])
    for s in ct.index:
        lines.append(f"| {s} | {ct.loc[s].get('高',0)} | {ct.loc[s].get('中',0)} | {ct.loc[s].get('低',0)} | {ct.loc[s].sum()} |")
    lines += ["", f"合计：高 {int((tax['等级']=='高').sum())} / 中 {int((tax['等级']=='中').sum())} / 低 {int((tax['等级']=='低').sum())}", ""]

    for st in ["趋势", "反转", "摆动", "波动", "区间", "量价", "量能", "形态", "风险", "价格水平"]:
        sub = tax[tax["风格"] == st].sort_values("评分", ascending=False)
        if sub.empty:
            continue
        lines += [f"### {st}（{len(sub)} 项）", "",
                  "| 因子 | 中文名 | 等级 | 方向 | IC中性 | 期限 | 冗余 | 状态 |",
                  "|---|---|---|---:|---:|---|---|---|"]
        for _, x in sub.iterrows():
            ic = f"{x['IC中性']:+.3f}" if x["IC中性"] is not None else "—"
            lines.append(f"| `{x['id']}` | {x['中文名']} | {x['等级']} | {x['方向']} | {ic} | "
                         f"{x['作用期限']} | {x['冗余']} | {x['生产状态']} |")
        lines.append("")

    lines += ["## 冗余清单（|ρ| ≥ 0.70）", ""]
    dup = tax[tax["冗余"].str.startswith("重复于")]
    if dup.empty:
        lines.append("无")
    for _, x in dup.iterrows():
        lines.append(f"- `{x['id']}`（{x['等级']}）↔ {x['冗余']}")
    lines += ["", "## 淘汰清单（低等级）", ""]
    low = tax[tax["等级"] == "低"].sort_values("评分")
    for _, x in low.iterrows():
        lines.append(f"- `{x['id']}` {x['中文名']}（{x['风格']}）：|IC| 偏弱或分段不稳")
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")

    print("档案:", out_dir / "taxonomy.csv")
    print("规范:", canon)
    print("等级:", tax["等级"].value_counts().to_dict())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
