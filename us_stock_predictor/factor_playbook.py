"""候选库因子说明书：自动生成制作逻辑/计算排列，个人备注单独保存。

数据分层：
- <wb>_candidate_playbook.json：从 factor_taxonomy + factor_catalog + 当前候选表生成，只读缓存，可随时重建；
- <wb>_candidate_notes.json：研究员手写备注，独立文件，重建说明书不会覆盖；
- reports/candidate_playbook_<stamp>.md：给人阅读/打印的导出件。
"""
from __future__ import annotations

from .env import app_root

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

from . import factor_catalog
from . import factor_registry
from . import factor_tags

ROOT = app_root()
STORE = ROOT / "data" / "factor_playbook"
LEGACY_ROOT = Path(os.environ.get("GUSHI_LEGACY_ROOT") or (ROOT / "_legacy"))
REPORTS = ROOT / "reports"
SCHEMA = 1

_OLD_FORMULAS = {
    "OLD1": "mean(sign(C-MA20), sign(C-MA60), sign(MA5-MA20), sign(MA20-MA60))",
    "OLD2": "0.5*sign(DIF-DEA)+0.25*sign(MACD_HIST)+0.25*sign(MACD_HIST-DELAY(MACD_HIST,1))",
    "OLD3": "clip((RSI14-50)/25, -1, 1)",
    "OLD4": "clip(0.6*sign(K-D)+0.4*K/D金叉死叉, -1, 1)",
    "OLD5": "clip((BOLL_POS-0.5)*2, -1, 1)",
    "OLD6": "clip(0.5*tanh(R20/0.08)+0.5*tanh(R60/0.15), -1, 1)",
    "OLD7": "sign(涨跌 + 量比>1.2) 组合：涨/跌×放量/普通 = +1/-1/+0.3/-0.3",
    "OLD8": "clip(((C-LO_252)/(HI_252-LO_252)-0.5)*2, -1, 1)",
}

_STYLE_SENTENCE = {
    "趋势": "趋势/方向强度类：把窗口内的价格或指标关系压成一个方向强度，关注趋势是否延续。",
    "量价": "量价类：把成交量与价格、收益或换手放在同一窗口里，观察资金参与是否配合价格。",
    "反转": "反转类：对近期涨跌、极值或分布做反向表达，关注过热后的回摆。",
    "形态": "形态类：用 K 线实体/影线、区间形状或路径几何描述价格结构。",
    "区间": "区间/位置类：把当前价格放在窗口高低点、均线或分位中，描述相对位置。",
    "摆动": "摆动类：用超买超卖、强弱摆动指标描述短期偏离。",
    "波动": "波动类：估计窗口内收益/价格/成交量的离散程度或波动占比。",
    "量能": "量能类：用均量、放量天数或量能变化描述成交活跃度。",
    "风险": "风险类：用 beta、相关或系统性暴露描述对市场/风险的敏感度。",
    "动量": "动量类：用相对强弱或时间序列动量描述持续性。",
    "价格水平": "价格水平类：直接比较当前价格与历史价格/均价，描述价格所处水平。",
    "其他": "按目录定义计算；具体含义以公式和定义文档为准。",
}


def _stamp() -> str:
    from datetime import datetime
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def generated_path(wid: str) -> Path:
    return STORE / f"{wid}_candidate_playbook.json"


def notes_path(wid: str) -> Path:
    return STORE / f"{wid}_candidate_notes.json"


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".playbook_", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.unlink(tmp)
            except OSError:
                pass


def _source_path(raw: str) -> Path | None:
    raw = str(raw or "").strip()
    if not raw:
        return None
    p = Path(raw)
    if p.is_absolute():
        return p if p.exists() else None
    for base in (ROOT, LEGACY_ROOT):
        q = base / p
        if q.exists():
            return q
    return None


def _number_from_id(fid: str) -> int | None:
    """只从常见窗口型 ID 取数字；alpha101/gtja191 的编号不是窗口。"""
    if str(fid).startswith(("alpha101_", "gtja191_", "OLD", "academic_")):
        return None
    m = re.search(r"(?:^|_)(\d{1,3})(?:$|_)", str(fid))
    if m:
        return int(m.group(1))
    m = re.search(r"\((\d{1,3})\)", str(fid))
    return int(m.group(1)) if m else None


def _window(row: dict, fid: str, formula: str) -> tuple[int | None, str]:
    raw = row.get("窗口")
    if isinstance(raw, (int, float)) and raw:
        return int(raw), f"N={int(raw)}（taxonomy 窗口）"
    m = re.search(r"\bN\s*=\s*(\d{1,4})", str(formula))
    if m:
        return int(m.group(1)), f"N={int(m.group(1))}（公式标注）"
    m = re.search(r"\((\d{1,3})\)", str(formula))
    if m and str(row.get("家族") or "").lower() in {"finta", "lib"}:
        return int(m.group(1)), f"N={int(m.group(1))}（公式参数）"
    n = _number_from_id(fid)
    if n:
        return n, f"N={n}（ID 后缀）"
    return None, "未单列窗口（以公式/定义文档为准）"


def _input_text(formula: str, family: str, fid: str) -> str:
    f = str(formula or "").upper()
    fam = str(family or "").lower()
    if fid in _OLD_FORMULAS:
        return "OHLC + 技术指标（MA/MACD/RSI/KDJ/BOLL/量比/52周高低）"
    if any(x in f for x in ("R_I", "R_M", "BETA", "COV", "CORR(R_I")):
        return "个股收益率 + 市场基准收益率"
    if any(x in f for x in ("RET", "RETURN", "PCT_CHG")):
        return "日收益率（由收盘价推导）"
    if any(x in f for x in ("VOLUME", "VOL", "ADV")):
        return "OHLCV 日线（收盘/成交量）"
    if re.search(r"(?<![A-Z])(C|O|H|L)(?![A-Z])", f):
        return "OHLC 日线（开盘/最高/最低/收盘）"
    if fam in {"academic"}:
        return "个股/市场收益序列（按 academic 定义）"
    return "原始行情或研究值（以定义文档为准）"


def _value_layout(catalog_row: dict, fid: str) -> dict:
    """惰性读取值文件，返回真实矩阵形状；不补零、不伪造。"""
    raw = str(catalog_row.get("values") or "").strip()
    path = _source_path(raw) if raw else None
    if not path:
        return {"研究值文件": raw or "—", "矩阵形状": "未提供独立值文件", "列顺序": "—"}
    try:
        import numpy as np
        z = np.load(path, allow_pickle=True)
        watch = [str(x) for x in z["watch"]] if "watch" in z.files else []
        if "X" in z.files:
            x = z["X"]
            shape = tuple(int(v) for v in x.shape)
            selected = shape
            note = f"X {shape[0]}×{shape[1]}" if len(shape) >= 2 else f"X {shape}"
        elif "old" in z.files and str(fid).upper() in _OLD_FORMULAS:
            arr = z["old"]
            shape = tuple(int(v) for v in arr.shape)
            idx = int(str(fid)[3:]) - 1
            if shape and 2 < len(shape):
                selected = (shape[0], shape[1])
            else:
                selected = shape
            note = f"panel.npz / old {shape}，取第 {idx + 1} 列"
        else:
            note = "文件存在，但未识别 X/old 布局"
            selected = ()
        columns = "、".join(watch[:6]) + ("…" if len(watch) > 6 else "") if watch else "—"
        return {"研究值文件": str(path), "矩阵形状": note,
                "单因子形状": f"{selected[0]}×{selected[1]}" if len(selected) >= 2 else "—",
                "列顺序": columns, "列数": len(watch) if watch else "—"}
    except Exception as exc:
        return {"研究值文件": str(path), "矩阵形状": f"读取失败：{exc}", "列顺序": "—"}


def _logic(row: dict, catalog_row: dict, fid: str, formula: str, window_label: str) -> dict:
    style = str(row.get("风格") or "其他")
    family = str(row.get("家族") or catalog_row.get("category") or "—")
    input_text = _input_text(formula, family, fid)
    steps = [
        f"取输入：{input_text}",
        f"按窗口/参数：{window_label}",
        f"逐日按公式计算：{formula}",
        "暖机/缺失：窗口不足或数据缺失返回空值，不补零、不前向填充",
        "输出：每只股票一条 T×1 时序，按日期拼成 T×S 矩阵",
        "评级：同一交易日对工作台股票做横截面排名，以 20 日 forward return 为标签计算 IC/t/分层/覆盖",
    ]
    return {
        "定位": _STYLE_SENTENCE.get(style, _STYLE_SENTENCE["其他"]),
        "公式": formula,
        "输入": input_text,
        "参数": window_label,
        "计算步骤": steps,
    }


def _factor_entry(wid: str, fid: str, row: dict, cat: dict, runnable: set[str]) -> dict:
    catalog_row = cat.get(fid) or {}
    name = row.get("中文名") or catalog_row.get("name") or fid
    formula = str(catalog_row.get("formula") or "").strip() or "未提供公式"
    if fid in _OLD_FORMULAS:
        formula = _OLD_FORMULAS[fid]
    window, window_label = _window(row, fid, formula)
    style = str(row.get("风格") or "其他")
    family = str(row.get("家族") or catalog_row.get("category") or "—")
    executable = bool(row.get("可执行")) or fid in runnable
    layout = _value_layout(catalog_row, fid)
    definition_path = _source_path(catalog_row.get("source") or "")
    metrics_path = _source_path(catalog_row.get("metrics") or "")
    source_doc = str(definition_path or catalog_row.get("source") or "—")
    source_code = str(definition_path) if definition_path and definition_path.suffix.lower() == ".py" else "—"
    if source_code != "—":
        source_doc = str(definition_path)
    return {
        "id": fid,
        "中文名": name,
        "风格": style,
        "分类标签": {
            "风格": style,
            "原风格": row.get("原风格") or family,
            "家族": family,
            "等级": row.get("原评级") or factor_tags.info(fid).get("原评级") or "未评",
            "评级来源": row.get("来源") or "—",
            "晋级状态": row.get("晋级状态") or "—",
            "数据依赖": (("OHLCV+同日截面" if fid in factor_registry.CROSS_SCOPE
                          else "OHLCV+成交额" if fid == "a360_vwap_29" else "OHLCV")
                         if executable and (row.get("数据依赖") or "—") in ("研究值", "—")
                         else (row.get("数据依赖") or "—")),
            "窗口档": row.get("窗口档") or "—",
            "方向": row.get("方向") or "—",
            "作用期限": row.get("作用期限") or "—",
            "可执行": executable,
            "执行状态": "已接执行器" if executable else (row.get("执行状态") or "待执行适配"),
            "生产状态": row.get("生产状态") or "—",
            "覆盖档": row.get("覆盖档") or "—",
            "评级依据": row.get("评级依据") or "—",
        },
        "制作逻辑": _logic(row, catalog_row, fid, formula, window_label),
        "实际计算与排列": {
            **layout,
            "当前工作台": f"{wid} / 27只（观察值冻结至 2026-11-12）",
            "取列方式": "按 watch 的股票代码匹配列；wb1 只取其中 27 只，不按位置硬切",
            "复算链路": [
                "旧研究值 X（T×33）",
                "按 watch 取 wb1 27 列",
                "同日横截面 rank",
                "20 日 forward return 标签",
                "IC / t / 分层 / 分段 / 覆盖 → 评级",
                "去重后进入候选库",
            ],
            "执行口径": (
                "该因子有执行公式，组合实际计算走 factor_runtime/backtest 口径；"
                "本说明书列出的研究值文件只用于评级对照。"
                if executable else
                "该因子当前没有执行公式，不能加入组合或参与批量生成；"
                "这里的研究值只用于候选库展示与评级复核。"
            ),
        },
        "研究结论": {
            "用途": catalog_row.get("P") or "—",
            "证据": catalog_row.get("S") or "—",
            "风险": catalog_row.get("R") or "—",
            "交易提示": catalog_row.get("T") or "—",
            "目录说明": catalog_row.get("reason") or "—",
            "定义状态": catalog_row.get("definition_status") or "—",
            "暖机提示": catalog_row.get("warmup_note") or "—",
        },
        "来源": {
            "定义文档": source_doc,
            "源码": source_code,
            "指标文件": str(metrics_path) if metrics_path else "—",
            "值文件": layout.get("研究值文件") or "—",
        },
        "修改入口": {
            "目录条目": "data/factor_catalog/factors.json",
            "定义文档": source_doc,
            "执行公式": "factor_registry / factor_runtime（仅可执行因子）",
            "备注": f"data/factor_playbook/{wid}_candidate_notes.json",
        },
    }


def _normalize_table(table: dict) -> dict:
    """允许 UI 直接传 {id: row} 的 tax 字典，也允许传带 factors 列表的 payload。"""
    if not isinstance(table, dict):
        return {"updated": "", "factors": []}
    factors = table.get("factors")
    if isinstance(factors, dict):
        table = dict(table)
        table["factors"] = list(factors.values())
    elif factors is None and table and all(isinstance(v, dict) for v in table.values()):
        # UI 的 self.tax 是 {id: row} 的字典，没有 updated 键；由 UI 的 meta 负责时间。
        table = {"updated": "", "factors": list(table.values())}
    return table


def _signature(wid: str, table: dict) -> str:
    table = _normalize_table(table)
    cat = ROOT / "data" / "factor_catalog" / "factors.json"
    tax = factor_tags.TAXONOMY
    runnable = "|".join(sorted(factor_registry.runnable_ids()))
    parts = [
        wid,
        str(table.get("updated") or ""),
        str(len(table.get("factors") or [])),
        str(cat.stat().st_mtime_ns if cat.exists() else 0),
        str(tax.stat().st_mtime_ns if tax.exists() else 0),
        hashlib.sha1(runnable.encode("utf-8")).hexdigest()[:16],
    ]
    return "|".join(parts)


def _build(wid: str, table: dict) -> dict:
    table = _normalize_table(table)
    cat = factor_catalog.factors()
    runnable = set(factor_registry.runnable_ids())
    rows = [r for r in table.get("factors", []) if r.get("id")]
    factors = {}
    for row in rows:
        fid = str(row["id"])
        factors[fid] = _factor_entry(wid, fid, row, cat, runnable)
    styles = {}
    for item in factors.values():
        styles[item["风格"]] = styles.get(item["风格"], 0) + 1
    doc = {
        "schema": SCHEMA,
        "workbench": wid,
        "updated": _stamp(),
        "signature": _signature(wid, table),
        "source": {
            "factor_table": f"data/factor_taxonomy/{wid}.json",
            "catalog": "data/factor_catalog/factors.json",
            "taxonomy": "data/factor_taxonomy.json",
            "notes": f"data/factor_playbook/{wid}_candidate_notes.json",
            "说明": "自动生成部分只使用本地目录/评级/研究值元数据；备注独立保存。",
        },
        "summary": {
            "candidate_count": len(factors),
            "styles": styles,
            "executable": sum(1 for x in factors.values() if x["分类标签"]["可执行"]),
            "research_only": sum(1 for x in factors.values() if not x["分类标签"]["可执行"]),
        },
        "factors": factors,
    }
    STORE.mkdir(parents=True, exist_ok=True)
    _atomic_write(generated_path(wid), json.dumps(doc, ensure_ascii=False, indent=1, allow_nan=False))
    ensure_notes(wid)
    return doc


def load(wid: str) -> dict:
    try:
        raw = json.loads(generated_path(wid).read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) and raw.get("schema") == SCHEMA else {}
    except Exception:
        return {}


def sync(wid: str, table: dict | None = None, force: bool = False) -> dict:
    """候选表/目录未变时复用；变了就重建。备注文件不会被重建覆盖。"""
    if table is None:
        from . import factor_retest
        table = factor_retest.effective(wid)
    table = _normalize_table(table)
    current = load(wid)
    sig = _signature(wid, table)
    if not force and current.get("signature") == sig:
        ensure_notes(wid)
        return current
    return _build(wid, table)


def ensure_notes(wid: str) -> dict:
    p = notes_path(wid)
    if p.exists():
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("notes"), dict):
                return raw
        except Exception:
            pass
    doc = {"schema": SCHEMA, "workbench": wid, "updated": _stamp(),
           "notes": {}, "说明": "notes 里按因子 ID 存 text；可直接手工编辑，不会被自动重建覆盖。"}
    _atomic_write(p, json.dumps(doc, ensure_ascii=False, indent=1, allow_nan=False))
    return doc


def read_note(wid: str, fid: str) -> str:
    doc = ensure_notes(wid)
    raw = (doc.get("notes") or {}).get(fid)
    if isinstance(raw, str):
        return raw
    if isinstance(raw, dict):
        return str(raw.get("text") or "")
    return ""


def save_note(wid: str, fid: str, text: str) -> dict:
    doc = ensure_notes(wid)
    notes = doc.setdefault("notes", {})
    text = str(text or "").strip()
    if text:
        notes[fid] = {"text": text, "updated": _stamp()}
    else:
        notes.pop(fid, None)
    doc["updated"] = _stamp()
    _atomic_write(notes_path(wid), json.dumps(doc, ensure_ascii=False, indent=1, allow_nan=False))
    return doc


def _fmt_note(wid: str, fid: str) -> str:
    return read_note(wid, fid) or "—"


def _display_formula(formula) -> str:
    """只清理显示层转义，不改目录里的原始公式。"""
    return str(formula or "—").replace("\\\\", "\\")


def overview_text(item: dict) -> str:
    tags = item.get("分类标签") or {}
    res = item.get("研究结论") or {}
    src = item.get("来源") or {}
    lines = [
        f"ID：{item.get('id')}",
        f"中文名：{item.get('中文名')}",
        f"风格：{tags.get('风格') or '—'}",
        f"家族 / 原风格：{tags.get('家族') or '—'} / {tags.get('原风格') or '—'}",
        f"等级：{tags.get('等级') or '—'}级（来源：{tags.get('评级来源') or '—'}）",
        f"晋级状态：{tags.get('晋级状态') or '—'}",
        f"可执行：{'是' if tags.get('可执行') else '否'}（{tags.get('执行状态') or '—'}）",
        f"数据依赖：{tags.get('数据依赖') or '—'}",
        f"窗口档：{tags.get('窗口档') or '—'}",
        f"方向：{tags.get('方向') or '—'}；作用期限：{tags.get('作用期限') or '—'}",
        f"覆盖档：{tags.get('覆盖档') or '—'}；评级依据：{tags.get('评级依据') or '—'}",
        "",
        "——— 研究结论（目录原文，仅辅助理解）———",
        f"用途：{res.get('用途') or '—'}",
        f"证据：{res.get('证据') or '—'}",
        f"风险：{res.get('风险') or '—'}",
        f"交易提示：{res.get('交易提示') or '—'}",
        f"目录说明：{res.get('目录说明') or '—'}",
        f"定义状态：{res.get('定义状态') or '—'}",
        f"暖机提示：{res.get('暖机提示') or '—'}",
        "",
        "——— 来源与修改入口 ———",
        f"定义文档：{src.get('定义文档') or '—'}",
        f"源码：{src.get('源码') or '—'}",
        f"指标文件：{src.get('指标文件') or '—'}",
        f"值文件：{src.get('值文件') or '—'}",
        f"目录条目：{item.get('修改入口', {}).get('目录条目') or '—'}",
        f"备注文件：{item.get('修改入口', {}).get('备注') or '—'}",
        "",
        "提示：自动说明按目录公式与元数据生成；未完成独立全公式验收的因子，以定义文档和实际值文件为准。",
    ]
    return "\n".join(lines)


def logic_text(item: dict) -> str:
    logic = item.get("制作逻辑") or {}
    steps = logic.get("计算步骤") or []
    lines = [
        f"定位：{logic.get('定位') or '—'}",
        f"公式：{_display_formula(logic.get('公式'))}",
        f"输入：{logic.get('输入') or '—'}",
        f"窗口/参数：{logic.get('参数') or '—'}",
        "",
        "计算顺序：",
    ]
    for i, step in enumerate(steps, 1):
        lines.append(f"{i}. {_display_formula(step)}")
    lines += [
        "",
        "注意：公式是数值口径的第一来源；“窗口/参数”若标为 ID 后缀或公式标注，说明 taxonomy 没有单独登记窗口，仍应以定义文档复核。",
        "暖机前的空值不会补零、不会前向填充；评级时也不会把缺失日算成中性。",
    ]
    return "\n".join(lines)


def calc_text(item: dict) -> str:
    calc = item.get("实际计算与排列") or {}
    lines = [
        f"研究值文件：{calc.get('研究值文件') or '—'}",
        f"矩阵形状：{calc.get('矩阵形状') or '—'}",
        f"单因子形状：{calc.get('单因子形状') or '—'}",
        f"列顺序：{calc.get('列顺序') or '—'}（共 {calc.get('列数') or '—'} 列）",
        f"当前工作台：{calc.get('当前工作台') or '—'}",
        f"取列方式：{calc.get('取列方式') or '—'}",
        "",
        "复算链路：",
    ]
    for i, step in enumerate(calc.get("复算链路") or [], 1):
        lines.append(f"{i}. {step}")
    lines += [
        "",
        f"执行口径：{calc.get('执行口径') or '—'}",
        "",
        "阅读方式：T 是交易日，S 是股票列；同一日期同一因子值必须按 watch 的代码对齐，不能按列号硬切。",
        "wb1 的 27 只是从原始 33 列中按代码取子集；去重和评级只对这一子集负责。",
    ]
    return "\n".join(lines)



def markdown(doc: dict, notes: dict | None = None) -> str:
    """导出给研究员阅读的 Markdown；不包含任何可执行代码。"""
    summary = doc.get("summary") or {}
    lines = [
        f"# 候选库因子说明书 · {doc.get('workbench')}",
        "",
        f"- 生成时间：{doc.get('updated')}",
        f"- 候选因子：{summary.get('candidate_count', 0)} 项；"
        f"可执行 {summary.get('executable', 0)} 项；仅研究值 {summary.get('research_only', 0)} 项",
        "- 自动内容来自本地因子目录/评级/研究值元数据；个人备注在 `*_candidate_notes.json`，重建不会覆盖。",
        "- 自动说明只描述“怎么算”，不替代因子有效性验证；未完成独立全公式验收的按目录标注保留。",
        "",
        "## 风格分布",
        "",
    ]
    for style, count in sorted((summary.get("styles") or {}).items()):
        lines.append(f"- {style}：{count}")
    lines += ["", "## 因子明细", ""]
    for fid, item in (doc.get("factors") or {}).items():
        tags = item.get("分类标签") or {}
        logic = item.get("制作逻辑") or {}
        calc = item.get("实际计算与排列") or {}
        src = item.get("来源") or {}
        res = item.get("研究结论") or {}
        lines += [
            f"### `{fid}` · {item.get('中文名') or fid}",
            "",
            f"- 分类：{tags.get('风格') or '—'} / {tags.get('家族') or '—'} / "
            f"{tags.get('等级') or '—'}级 / {tags.get('晋级状态') or '—'}",
            f"- 数据依赖：{tags.get('数据依赖') or '—'}；窗口：{logic.get('参数') or '—'}；方向：{tags.get('方向') or '—'}",
            f"- 可执行：{'是' if tags.get('可执行') else '否'}（{tags.get('执行状态') or '—'}）",
            f"- 定位：{logic.get('定位') or '—'}",
            f"- 公式：`{_display_formula(logic.get('公式'))}`",
            f"- 输入：{logic.get('输入') or '—'}",
            f"- 计算步骤：{' → '.join(_display_formula(x) for x in (logic.get('计算步骤') or []))}",
            f"- 研究值排列：{calc.get('矩阵形状') or '—'}；列顺序：{calc.get('列顺序') or '—'}",
            f"- 取列/复算：{calc.get('取列方式') or '—'}；{' → '.join(calc.get('复算链路') or [])}",
            f"- 执行口径：{calc.get('执行口径') or '—'}",
            f"- 来源：{src.get('定义文档') or '—'}；源码：{src.get('源码') or '—'}",
            f"- 定义状态：{res.get('定义状态') or '—'}；暖机：{res.get('暖机提示') or '—'}",
            f"- 备注：{_fmt_note(doc.get('workbench'), fid)}",
            "",
        ]
    return "\n".join(lines)


def write_markdown(doc: dict, path: Path | None = None) -> Path:
    path = Path(path) if path else REPORTS / f"candidate_playbook_{doc.get('updated')}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write(path, markdown(doc))
    return path


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="factor-playbook", description="生成候选库因子说明书")
    ap.add_argument("--workbench", default="wb1")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--markdown", action="store_true")
    args = ap.parse_args(argv)
    doc = sync(args.workbench, force=args.force)
    print(f"候选库说明书：{doc.get('summary', {}).get('candidate_count', 0)} 项 · "
          f"风格 {len(doc.get('summary', {}).get('styles', {}))} 类")
    print("PLAYBOOK_PATH=" + str(generated_path(args.workbench)))
    print("NOTES_PATH=" + str(notes_path(args.workbench)))
    if args.markdown:
        path = write_markdown(doc)
        print("MARKDOWN_PATH=" + str(path))
    return 0
