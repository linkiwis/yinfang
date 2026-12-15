"""版本与变更记录：自动检测源码改动、登记变更台账、渲染 CHANGELOG.md。

设计目标（用户要求“每次改动都提示加摘要或记录”）：
- 每次运行/操作刷新清单时，自动对比 CODEBASE 批次里各源码文件的 SHA256，
  检测出新增/修改的文件，自动写入变更台账 data/changes/changes.csv，
  摘要默认标“待补充”，并提示用 `python main.py note "摘要"` 补写。
- 股票池增删、人工 note 也会追加变更记录。
- CHANGELOG.md 中 <!-- AUTO-CHANGES:START/END --> 之间由本模块自动渲染，
  标记之外的版本功能说明为手工维护。
"""
from __future__ import annotations

import csv
import hashlib
from datetime import datetime
from pathlib import Path

from .config import DATA_DIR, ROOT_DIR

VERSION = "3.1.1"
CHANGELOG_MD = ROOT_DIR / "CHANGELOG.md"
VERSION_FILE = ROOT_DIR / "VERSION"
CHANGES_DIR = DATA_DIR / "changes"
CHANGES_CSV = CHANGES_DIR / "changes.csv"

_COLS = ["recorded_at", "version", "kind", "files", "summary", "operator"]
_MARK_START = "<!-- AUTO-CHANGES:START -->"
_MARK_END = "<!-- AUTO-CHANGES:END -->"


def current_version() -> str:
    if VERSION_FILE.exists():
        return VERSION_FILE.read_text(encoding="utf-8").strip() or VERSION
    return VERSION


def _read_rows() -> list[dict]:
    if not CHANGES_CSV.exists():
        return []
    try:
        with CHANGES_CSV.open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))
    except Exception:
        return []


def append_change(summary: str, kind: str = "manual", files: str = "",
                  operator: str = "user", version: str | None = None) -> dict:
    """追加一条变更记录。kind: auto(自动检测)/manual(人工note)/watchlist(股票池)/release。"""
    CHANGES_DIR.mkdir(parents=True, exist_ok=True)
    row = {
        "recorded_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "version": version or current_version(),
        "kind": kind,
        "files": files or "",
        "summary": summary.replace("\n", " ").replace("|", "/")[:300],
        "operator": operator,
    }
    rows = _read_rows()
    new_file = not CHANGES_CSV.exists()
    with CHANGES_CSV.open("a", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=_COLS)
        if new_file:
            w.writeheader()
        w.writerow(row)
    render_changelog_md()
    return row


def pending_summaries() -> list[dict]:
    """返回待补充摘要的自动检测记录。"""
    return [r for r in _read_rows()
            if r.get("kind") == "auto" and ("待补充" in r.get("summary", ""))]


def detect_code_changes(old_code: dict[str, str], current: list[dict]) -> dict:
    """对比旧 CODEBASE 校验表与当前源码扫描结果。

    old_code: {rel_path: sha256_12}；current: _codebase_records() 输出。
    返回 {changed: [...], added: [...], removed: [...]}。
    """
    new_map = {r["rel_path"]: r["sha256_12"] for r in current}
    changed, added = [], []
    for rel, sha in new_map.items():
        if rel not in old_code:
            added.append(rel)
        elif old_code[rel] != sha:
            changed.append(rel)
    removed = [rel for rel in old_code if rel not in new_map]
    return {"changed": sorted(changed), "added": sorted(added),
            "removed": sorted(removed)}


def auto_record_if_changed(diff: dict) -> int:
    """检测到源码改动时自动登记；返回登记条数（通常 0 或 1）。"""
    parts = []
    if diff["added"]:
        parts.append("新增 " + ", ".join(diff["added"]))
    if diff["changed"]:
        parts.append("修改 " + ", ".join(diff["changed"]))
    if diff["removed"]:
        parts.append("删除 " + ", ".join(diff["removed"]))
    if not parts:
        return 0
    summary = ("自动检测到源码改动（" + "；".join(parts) +
               "），摘要待补充：请运行 python main.py note \"本次改动说明\"")
    append_change(summary, kind="auto",
                  files=";".join(diff["added"] + diff["changed"] + diff["removed"]),
                  operator="auto")
    return 1


def render_changelog_md() -> None:
    """把变更台账渲染进 CHANGELOG.md 的标记区；标记区不存在则自动追加。"""
    rows = _read_rows()
    lines = [_MARK_START, "",
             f"> 本区由软件自动维护（最近刷新：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}，"
             f"共 {len(rows)} 条记录）。源码文件每次改动会被 SHA256 自动检测并登记；",
             "> 待补充摘要可用 `python main.py note \"改动说明\"` 补写。",
             "",
             "| 时间 | 版本 | 类型 | 涉及文件 | 摘要 | 记录方 |",
             "|---|---|---|---|---|---|"]
    kind_name = {"auto": "自动检测", "manual": "人工记录",
                 "watchlist": "股票池", "model": "模型切换", "release": "版本发布"}
    for r in sorted(rows, key=lambda x: x["recorded_at"], reverse=True):
        files = r.get("files", "")
        files_short = files if len(files) <= 60 else files[:57] + "..."
        lines.append(
            f"| {r['recorded_at']} | {r.get('version','')} | "
            f"{kind_name.get(r.get('kind'), r.get('kind',''))} | "
            f"{files_short} | {r.get('summary','')} | {r.get('operator','')} |")
    lines += ["", _MARK_END]
    block = "\n".join(lines)
    if CHANGELOG_MD.exists():
        text = CHANGELOG_MD.read_text(encoding="utf-8")
        if _MARK_START in text and _MARK_END in text:
            i0 = text.index(_MARK_START)
            i1 = text.index(_MARK_END) + len(_MARK_END)
            text = text[:i0] + block + text[i1:]
        else:
            text = text.rstrip() + "\n\n## 变更明细（自动记录）\n\n" + block + "\n"
    else:
        text = f"# 版本变更记录（CHANGELOG）\n\n当前版本：**{current_version()}**\n\n" + block + "\n"
    CHANGELOG_MD.write_text(text, encoding="utf-8")


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]
