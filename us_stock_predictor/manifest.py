"""文件清单（manifest）：自动登记流程中产生/下载的每个文件。

输出两份：
- manifest.csv : 全量机器可读台账（追加写）
- MANIFEST.md  : 人类可读清单，按运行批次分组（每次运行后整体重生成）
字段：run_id, recorded_at, category, path, size_bytes, sha256_12, summary
"""
from __future__ import annotations

import hashlib
import os
import pandas as pd
from datetime import datetime
from pathlib import Path

from .config import MANIFEST_CSV, MANIFEST_MD, ROOT_DIR, STORE_DIR

#: 是否登记文件清单（CSV/MD）。分发版默认关闭：清单会逐行写入本机绝对路径，
#: 对使用者无价值且有隐私顾虑；需要时设环境变量 GUSHI_MANIFEST=1 打开。
MANIFEST_ENABLED = os.environ.get("GUSHI_MANIFEST", "").strip() == "1"
from . import changelog
from .safeio import atomic_write_csv, atomic_write_text

_COLS = ["run_id", "recorded_at", "category", "rel_path", "abs_path",
         "size_bytes", "sha256_12", "summary"]

# 软件源码/脚本的内容摘要（未列出的 .py 按通用说明登记）
_CODE_SUMMARY = {
    "main.py": "命令行入口：once 全流程 / backtest 回测 / schedule 常驻定时 / list / clean",
    "launcher.py": "桌面启动器（tkinter 三按钮面板：看报告、立即运行、自动定时开关）",
    "config.json": "运行配置：股票池与别名、定时时刻、模型权重、新闻窗口、回测参数",
    "requirements.txt": "Python 依赖清单（pandas/numpy/matplotlib/lxml）",
    "register_windows_task.ps1": "注册两个工作日 Windows 计划任务（06:10/22:10 自动运行）",
    "unregister_windows_task.ps1": "注销上述 Windows 计划任务",
    "README.md": "软件使用文档（功能/目录/模型方法/数据源/FAQ/免责声明）",
    "__init__.py": "Python 包标识",
    "config.py": "全局路径、默认配置与 config.json 深度合并加载",
    "http_client.py": "HTTP 客户端：重试退避、gzip、编码自适应",
    "breaker.py": "熔断器：主源连续失败后短时自动切换备源",
    "data_feed.py": "行情数据层：EM 主源+新浪/腾讯备源的代码解析/日K/实时快照",
    "news_feed.py": "新闻层：EM 资讯搜索主源 + 新浪7x24 全球直播降级池",
    "sentiment.py": "中文金融情绪词典（最长匹配去重、时间衰减、利多利空打分）",
    "indicators.py": "技术指标：MA/MACD/RSI/KDJ/布林/ATR/量比/52周高低（纯 pandas/numpy）",
    "ml_model.py": "机器学习层：纯 numpy 标准化逻辑回归（L2、梯度下降、概率输出）",
    "backtest.py": "Walk-forward 样本外回测：规则/ML 双轨命中率、滚动成功率、可信度评级、缓存",
    "predictor.py": "预测引擎：8 因子规则评分 + 情绪融合 + ML 印证 → 评级/置信度/目标止损/观点",
    "returns_analysis.py": "收益分析：区间收益、年化、夏普/Calmar、最大回撤、Beta/Alpha、情景概率",
    "charting.py": "matplotlib 出图：个股三联图、回测成功率日期曲线、全池汇总图",
    "report.py": "主分析报告渲染（HTML + Markdown）",
    "backtest_report.py": "模型可信度回测报告渲染（HTML + Markdown）",
    "manifest.py": "本文件清单模块：自动登记下载/生成/源码文件并输出 csv 与 MANIFEST.md；SHA256 自动检测源码改动",
    "changelog.py": "版本与变更记录：源码改动自动检测、变更台账、CHANGELOG 自动渲染",
    "watchlist.py": "股票池管理：搜索校验、添加/删除标的、原子写 config.json 并记录变更",
    "CHANGELOG.md": "版本变更记录（v1/v2/v3 功能史 + 自动变更明细区）",
    "MODULES.md": "功能模块化目录：每个模块的职责、关键函数、输入输出与入口",
    "VERSION": "当前软件版本号",
    "pipeline.py": "全流程编排：回测→基准→新闻→快照→逐股/单股分析→图表→双报告→清单",
    "scheduler.py": "定时调度器：计算下一运行时刻（可跳过周末）并常驻循环",
}


def _codebase_records() -> list[dict]:
    """扫描项目源码/脚本/配置，生成 CODEBASE 批次清单记录。"""
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    include_ext = {".py", ".ps1", ".json", ".txt", ".md", ""}
    skip_dirs = {"reports", "data", "logs", "__pycache__", ".preview", ".git"}
    recs = []
    candidates = []
    for parent, directories, filenames in os.walk(ROOT_DIR):
        directories[:] = [name for name in directories if name not in skip_dirs]
        candidates.extend(Path(parent) / name for name in filenames)
    for p in sorted(candidates):
        if not p.is_file() or p.suffix.lower() not in include_ext:
            continue
        if p.suffix == "" and p.name != "VERSION":
            continue
        if p.name in skip_dirs:
            continue
        if p.name in ("MANIFEST.md", "manifest.csv"):
            continue
        rel = str(p.relative_to(ROOT_DIR)).replace("\\", "/")
        h = hashlib.sha256(p.read_bytes()).hexdigest()[:12]
        recs.append({
            "run_id": "CODEBASE", "recorded_at": now, "category": "source",
            "rel_path": rel, "abs_path": str(p.resolve()),
            "size_bytes": p.stat().st_size, "sha256_12": h,
            "summary": _CODE_SUMMARY.get(
                p.name, "软件源文件" if p.suffix == ".py" else "项目文件"),
        })
    return recs


def _store_records() -> list[dict]:
    """扫描本地数据仓 data/store，生成 STORE 批次清单记录。"""
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    recs = []
    if not STORE_DIR.exists():
        return recs
    for p in sorted(STORE_DIR.rglob("*")):
        if not p.is_file():
            continue
        rel = str(p.relative_to(ROOT_DIR)).replace("\\", "/")
        h = hashlib.sha256(p.read_bytes()).hexdigest()[:12]
        if p.name.endswith("_daily.csv"):
            sym = p.name[:-len("_daily.csv")]
            summary = f"{sym} 本地日K数据仓（未复权，累积增量更新；离线兜底）"
            try:
                import pandas as pd
                d = pd.read_csv(p, usecols=["date"])
                if len(d):
                    summary += f"，{d['date'].min()}~{d['date'].max()} 共 {len(d)} 根"
            except Exception:
                pass
        elif p.name.startswith("news_") and p.suffix == ".jsonl":
            scope = p.name[len("news_"):-len(".jsonl")]
            label = "三源合并快讯（新浪7x24/华尔街见闻/金十）" if scope == "market" else f"{scope} 个股相关新闻"
            n = sum(1 for _ in p.open(encoding="utf-8"))
            summary = f"{label}本地累积库，共 {n} 条（保留近 60 天，离线兜底）"
        elif p.name == "_refresh_meta.json":
            summary = "各股票最近一次增量刷新状态（成功到最新/失败冷却时间戳）"
        else:
            summary = "本地数据仓文件"
        recs.append({
            "run_id": "STORE", "recorded_at": now, "category": "store",
            "rel_path": rel, "abs_path": str(p.resolve()),
            "size_bytes": p.stat().st_size, "sha256_12": h, "summary": summary,
        })
    return recs


class ManifestRecorder:
    def __init__(self, run_id: str):
        self.run_id = run_id
        self.records: list[dict] = []

    def register(self, path: str | Path, category: str, summary: str, *, run_id: str | None = None) -> dict:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(p)
        if not MANIFEST_ENABLED:
            return {"run_id": self.run_id if run_id is None else run_id,
                    "recorded_at": "", "category": category,
                    "rel_path": p.name, "abs_path": "", "size_bytes": 0,
                    "sha256_12": "", "summary": summary[:220]}
        h = hashlib.sha256(p.read_bytes()).hexdigest()[:12]
        rec = {
            "run_id": self.run_id if run_id is None else run_id,
            "recorded_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "category": category,
            "rel_path": str(p.relative_to(ROOT_DIR)).replace("\\", "/"),
            "abs_path": str(p.resolve()),
            "size_bytes": p.stat().st_size,
            "sha256_12": h,
            "summary": summary.replace("\n", " ").replace("|", "/")[:220],
        }
        self.records.append(rec)
        return rec

    def flush(self) -> pd.DataFrame:
        if not MANIFEST_ENABLED:
            self.records.clear()
            return pd.DataFrame(columns=_COLS)
        new_df = pd.DataFrame(self.records, columns=_COLS)
        old = self._read_all()
        # 对比上一版 CODEBASE 的 SHA256，自动检测源码新增/修改/删除并登记变更
        old_code = old[old["run_id"] == "CODEBASE"] if len(old) else old
        old_sha = dict(zip(old_code["rel_path"], old_code["sha256_12"])) if len(old_code) else {}
        code_recs = _codebase_records()
        diff = changelog.detect_code_changes(old_sha, code_recs)
        # CHANGELOG.md 由变更记录自动渲染，其变化是派生结果，不反复触发自检
        for k in ("changed", "added", "removed"):
            diff[k] = [f for f in diff[k] if f != "CHANGELOG.md"]
        change_logged = False
        if diff["added"] or diff["changed"] or diff["removed"]:
            changelog.auto_record_if_changed(diff)
            change_logged = True
        # CODEBASE / STORE 批次每次整体刷新（源码清单与本地数据仓保持最新）
        old = old[~old["run_id"].isin(["CODEBASE", "STORE"])] if len(old) else old
        code_df = pd.DataFrame(code_recs, columns=_COLS)
        store_df = pd.DataFrame(_store_records(), columns=_COLS)
        # 变更台账文件本身登记进清单（内容变化或本次有新变更时）
        extra = []
        cp = changelog.CHANGES_CSV
        if cp.exists() and (change_logged or
                            (datetime.now().timestamp() - cp.stat().st_mtime) < 300):
            h = hashlib.sha256(cp.read_bytes()).hexdigest()[:12]
            extra.append({
                "run_id": self.run_id,
                "recorded_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "category": "change",
                "rel_path": str(cp.relative_to(ROOT_DIR)).replace("\\", "/"),
                "abs_path": str(cp.resolve()), "size_bytes": cp.stat().st_size,
                "sha256_12": h,
                "summary": "版本变更台账 CSV（自动检测源码改动 + 股票池增删 + 人工 note）",
            })
        extra_df = pd.DataFrame(extra, columns=_COLS)
        frames = [df for df in (code_df, store_df, extra_df, old, new_df) if len(df)]
        all_df = pd.concat(frames, ignore_index=True)
        atomic_write_csv(MANIFEST_CSV, all_df)
        self._render_markdown(all_df)
        return all_df

    @staticmethod
    def _read_all() -> pd.DataFrame:
        if MANIFEST_CSV.exists():
            try:
                return pd.read_csv(MANIFEST_CSV, encoding="utf-8-sig")
            except Exception:
                pass
        return pd.DataFrame(columns=_COLS)

    @staticmethod
    def _render_markdown(df: pd.DataFrame) -> None:
        lines = [
            "# 项目文件清单（MANIFEST）",
            "",
            "> 本文件由软件自动维护：记录每次运行下载/生成的全部文件、绝对地址、大小、校验值与内容摘要。",
            f"> 最近更新：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}；累计登记 {len(df)} 个文件。",
            "",
            "## 字段说明",
            "",
            "| 字段 | 含义 |",
            "|---|---|",
            "| run_id | 运行批次（时间戳） |",
            "| category | 文件类别（source 源码 / change 变更台账 / store 本地数据仓 / raw_data 原始下载 / chart 图表 / report 报告 / log 日志 / config 配置） |",
            "| rel_path / abs_path | 项目相对路径 / 本机绝对地址 |",
            "| sha256_12 | 文件 SHA256 前 12 位（完整性校验） |",
            "| summary | 内容摘要 |",
            "",
        ]
        for rid, grp in df.groupby("run_id", sort=False):
            n = len(grp)
            when = grp["recorded_at"].iloc[0]
            lines += [f"## 批次 {rid}（{when}，{n} 个文件）", "",
                      "| 类别 | 文件地址（相对/绝对） | 大小 | SHA256 | 内容摘要 |",
                      "|---|---|---:|---|---|"]
            for r in grp.itertuples(index=False):
                lines.append(
                    f"| {r.category} | `{r.rel_path}`<br>{r.abs_path} | "
                    f"{int(r.size_bytes):,} B | `{r.sha256_12}` | {r.summary} |")
            lines.append("")
        atomic_write_text(MANIFEST_MD, "\n".join(lines))
