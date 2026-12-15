"""二次基金预测 · 高层编排（更新净值 → 回测 → 渲染报告）。

供 pipeline 自动挂钩与 launcher"立即更新"按钮调用。所有产物落在 data/fund 与
reports/fund，与股票 data/best、reports 批次目录完全分开。
"""
from __future__ import annotations

import logging
from datetime import datetime

from .config import REPORTS_DIR
from . import fund_store as FS
from . import fund_backtest as FB
from . import fund_report as FR

log = logging.getLogger("fund_service")

FUND_REPORT_ROOT = REPORTS_DIR / "fund"


def save_nav_from_wf(profile: str, wf: dict) -> None:
    """从股票 walk-forward 结果提取 kelly_conf5 净值并落盘。"""
    dates = wf.get("dates")
    curve = wf.get("curves", {}).get(FS.FUND_SIZING_METHOD)
    if not dates or curve is None:
        raise ValueError(f"wf 缺少 {FS.FUND_SIZING_METHOD} 净值曲线")
    FS.save_nav(profile, dates, curve, version=wf.get("ledger_version"))


def update_fund(profile: str, cfg: dict, wf: dict | None = None) -> dict:
    """单只基金：有 wf 则更新净值，再跑 walk-forward 回测。"""
    if wf is not None:
        save_nav_from_wf(profile, wf)
    return FB.fund_walkforward(profile, cfg=cfg)


def render_fund_reports(cfg: dict, profiles: list[str],
                        run_id: str | None = None,
                        wf_map: dict | None = None) -> str:
    """对给定组合更新/回测并渲染总览+详情，返回总览文件路径。"""
    for p in profiles:
        wf = wf_map.get(p) if wf_map else None
        if wf is None:
            FB.fund_walkforward(p, cfg=cfg)
        else:
            update_fund(p, cfg, wf)
    return render_existing(cfg, profiles, run_id=run_id)


def profiles_with_nav() -> list[str]:
    """所有已落盘 nav 的基金（组合），按目录名排序。"""
    if not FS.FUND_PROFILES.exists():
        return []
    out = []
    for d in FS.FUND_PROFILES.iterdir():
        if d.is_dir() and (d / "nav.csv").exists():
            out.append(d.name)
    return sorted(out)


def render_existing(cfg: dict, profiles: list[str] | None = None,
                    run_id: str | None = None) -> str:
    """只渲染（读已有 nav + 回测 json），不重算回测。供自动挂钩末尾复用。"""
    profiles = profiles if profiles is not None else profiles_with_nav()
    run_id = run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = FUND_REPORT_ROOT / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    items = []
    for p in profiles:
        nav = FS.load_nav(p)
        stats = _load_stats(p)
        expected = stats.get("ledger_version", "legacy")
        if nav is not None and FS.nav_version(nav) != expected:
            legacy = FS.nav_path(p).with_name("nav.legacy.csv")
            if expected != "legacy" or not legacy.exists():
                raise ValueError(f"基金「{p}」净值与回测版本不同，请先重算该基金")
            import pandas as pd
            nav = pd.read_csv(legacy, encoding="utf-8")
            log.warning("基金 %s 使用与现有回测同版本的旧净值，等待新口径回测完成", p)
        items.append((p, stats, nav))
        (out_dir / f"fund_{p}.html").write_text(
            FR.render_detail(p, stats, nav, profiles), encoding="utf-8")

    (out_dir / "index.html").write_text(
        FR.render_overview(items, profiles), encoding="utf-8")

    # latest_fund 重定向（独立于股票 latest.html）
    FUND_REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    redirect = ("<!DOCTYPE html><meta charset='utf-8'>"
                f"<meta http-equiv='refresh' content=\"0;url=./{run_id}/index.html\">")
    (FUND_REPORT_ROOT / "latest_fund.html").write_text(redirect, encoding="utf-8")
    log.info("基金报告已渲染：%s（%d 只）", out_dir, len(items))
    return str(out_dir / "index.html")


def _load_stats(profile: str) -> dict:
    import json
    bdir = FS.backtest_dir(profile)
    jp = bdir / f"{FB.fund_id(profile)}_bt.json"
    with open(jp, "r", encoding="utf-8") as f:
        return json.load(f)
