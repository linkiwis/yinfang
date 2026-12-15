"""模型表现中心（performance.html）：分「预测模型」与「仓控模型」两类，各含三个独立页面。

**两类模型分开（v8.9.0）**
- 预测模型：负责预测方向（现有模型池，rule/logreg/.../hmm）；
- 仓控模型：负责决定仓位大小/多空（第一个＝分数凯利，未来可扩展）。
二者职责不同，分开记录、对比、评分。

**不使用 iframe**（file:// 下跨文件 iframe / 父页 JS 读高度易被同源策略拦白屏）：
在 6 个**独立完整页面**顶部注入同一组两级导航条，全部是普通 `<a>` 链接、
浏览器原生滚动、切换不卡顿。`performance.html` 仅 meta refresh 到默认页 models.html。
"""
from __future__ import annotations
from html import escape
import re
from urllib.parse import quote

# 预测模型三页
PRED_TABS = [("models", "📊 模型对比 / 预测正确率", "models.html"),
             ("live", "🎯 实盘跟踪记录", "live.html"),
             ("credit", "⭐ 模型信用分", "credit.html")]
# 仓控模型三页
RISK_TABS = [("risk", "🛡️ 模型对比 / 仓控风险率", "risk.html"),
             ("risk_live", "📈 仓控跟踪记录", "risk_live.html"),
             ("risk_credit", "⭐ 仓控信用分", "risk_credit.html")]

PRED_KEYS = {k for k, _, _ in PRED_TABS}
RISK_KEYS = {k for k, _, _ in RISK_TABS}
PROFILE_PAGES = tuple(page for page, _, _ in PRED_TABS + RISK_TABS)
_BATCH_DIR = re.compile(r"\d{8}_\d{6}(?:_\d+)?")
_FALLBACK_MARK = b"<!-- profile-report-fallback -->"


def profile_suffix(profile: str) -> str:
    """默认组合无后缀（兼容老文件名），其它组合加 _组合名。"""
    return "" if profile in ("默认", "", None) else f"_{profile}"


def profile_file(page: str, profile: str) -> str:
    """某页面在某组合下的文件名，如 risk_稳健.html；默认组合仍为 risk.html。"""
    suf = profile_suffix(profile)
    return f"{page}{suf}.html"


def _has_report(path) -> bool:
    try:
        with path.open("rb") as source:
            prefix = source.read(len(_FALLBACK_MARK))
        return bool(prefix) and prefix != _FALLBACK_MARK
    except OSError:
        return False


def latest_profile_batches(reports_dir, profiles, *, pages=PROFILE_PAGES, skip=None, accept=None):
    """按日期找各组合已存在的报告，可要求六页齐全。"""
    remaining = set(profiles)
    found = {}
    if not remaining or not reports_dir.is_dir():
        return found
    batches = sorted((p for p in reports_dir.iterdir() if _BATCH_DIR.fullmatch(p.name)), reverse=True)
    for batch in batches:
        if batch == skip or not batch.is_dir():
            continue
        for profile in tuple(remaining):
            if (all(_has_report(batch / profile_file(page, profile)) for page in pages)
                    and (accept is None or accept(batch, profile))):
                found[profile] = batch
                remaining.remove(profile)
        if not remaining:
            break
    return found


def ensure_batch_performance_routes(reports_dir, dir_map):
    """全组合结束后补齐缺页入口，避免其它组合跳到尚未生成的文件。"""
    from .safeio import atomic_write_text

    if not any((reports_dir / directory).is_dir() for directory in dir_map.values()):
        return []
    missing = {}
    for profile, directory in dir_map.items():
        batch = reports_dir / directory
        paths = {page: batch / profile_file(page, profile) for page in PROFILE_PAGES}
        absent = [(page, path) for page, path in paths.items() if not _has_report(path)]
        if absent and not _has_report(batch / "performance.html"):
            absent.append(("models", batch / "performance.html"))
        if absent:
            missing[profile] = absent
    history = latest_profile_batches(reports_dir, missing)
    created = []
    for profile, pages in missing.items():
        previous = history.get(profile)
        for page, path in pages:
            title = f"策略组合「{escape(profile)}」本次报告未生成完整"
            text = f"{_FALLBACK_MARK.decode('ascii')}<!DOCTYPE html><meta charset='utf-8'><title>{title}</title>"
            if previous is not None:
                href = quote(f"../{previous.name}/{profile_file(page, profile)}")
                text += (f'<meta http-equiv="refresh" content="0;url={href}">'
                         f'<p>{title}。<a href="{href}">查看上次完整报告</a>。</p>')
            else:
                text += f"<p>{title}，暂无完整报告。</p>"
            atomic_write_text(path, text)
            created.append((profile, path, previous))
    return created


# 全组合模式专用：{组合名: 批次目录名}，用于跨批次目录的组合标签链接（默认 None=同目录）
_PROFILE_DIR_MAP = None


def set_profile_dir_map(dir_map) -> None:
    """设置组合→批次目录映射（全组合并行、各组合独立目录时使用）。"""
    global _PROFILE_DIR_MAP
    _PROFILE_DIR_MAP = dict(dir_map) if dir_map else None


def profile_tab_href(page: str, prof: str) -> str:
    """组合标签链接：全组合模式下跨批次目录用 ../{目录}/，普通模式同目录。"""
    fname = profile_file(page, prof)
    if _PROFILE_DIR_MAP and prof in _PROFILE_DIR_MAP:
        return f"../{_PROFILE_DIR_MAP[prof]}/{fname}"
    return fname


def profile_tabs(page: str, current_profile: str, all_profiles: list[str], *, historical=False) -> str:
    """显眼的组合切换标签条：每个组合一个大按钮，当前组合高亮，整页跳转。"""
    pills = []
    for prof in all_profiles:
        href = profile_tab_href(page, prof)
        active = prof == current_profile
        if active:
            st = ("display:inline-block;padding:8px 18px;margin:0 8px;border-radius:9px;"
                  "background:#c0392b;color:#fff;font-weight:700;font-size:13.5px;"
                  "text-decoration:none;box-shadow:0 2px 6px rgba(192,57,43,.3);")
        else:
            st = ("display:inline-block;padding:8px 18px;margin:0 8px;border-radius:9px;"
                  "background:#fff3cd;color:#7a5c00;font-weight:600;font-size:13.5px;"
                  "text-decoration:none;border:1.5px solid #e0c368;")
        label = escape(prof) + ("（上次报告）" if historical and not active else "")
        pills.append(f"<a href='{escape(href, quote=True)}' style='{st}'>🧩 {label}</a>")
    title = "本次策略组合与历史报告" if historical else "策略组合切换（整页跳转）"
    return (
        "<div style='background:linear-gradient(90deg,#fdf3d8,#fef9ec);"
        "border:1px solid #e6d39a;border-radius:10px;padding:10px 14px;margin:10px 0;"
        "display:flex;align-items:center;flex-wrap:wrap;'>"
        "<span style='font-size:13px;font-weight:700;color:#8a6d1a;margin-right:6px;'>"
        f"{title}：</span>"
        + "".join(pills) + "</div>")


def _pill(label, href, active, kind):
    if active:
        style = ("display:inline-block;padding:9px 16px;margin:0 6px;border-radius:9px;"
                 "background:%s;color:#fff;font-weight:700;font-size:13px;"
                 "text-decoration:none;" % ("#2c3e50" if kind == "tab" else "#1f6f4a"))
    else:
        style = ("display:inline-block;padding:9px 16px;margin:0 6px;border-radius:9px;"
                 "background:#eef1f6;color:#333;font-weight:600;font-size:13px;"
                 "text-decoration:none;border:1px solid #d4dae5;")
    return f"<a href='{href}' style='{style}'>{label}</a>"


# 模块级报告上下文：pipeline 渲染前设置，所有 tab_bar 调用自动读到
_PROFILE_CTX = ("默认", ["默认"], False)


def set_profile_context(current_profile: str, all_profiles: list[str], *, historical=False) -> None:
    global _PROFILE_CTX
    _PROFILE_CTX = (current_profile or "默认", list(all_profiles) or ["默认"], historical)


def current_profile() -> str:
    """当前报告组合（供其它渲染模块生成按组合命名的链接，避免硬编码默认文件名）。"""
    return _PROFILE_CTX[0]


def tab_bar(active: str) -> str:
    """顶部 sticky 导航（大类切换 + 当前类三页 + 组合切换），全内联样式。"""
    in_risk = active in RISK_KEYS
    current_profile, all_profiles, historical = _PROFILE_CTX
    # 第三行：组合切换（整页跳转，在当前页类型内切换组合）
    page = active
    _prof_row = profile_tabs(page, current_profile, all_profiles, historical=historical)
    # 第一行：大类
    group = (
        _pill("🧠 预测模型总表现", profile_file("models", current_profile),
              not in_risk, "group")
        + _pill("🛡️ 仓控模型总表现", profile_file("risk", current_profile),
              in_risk, "group"))
    # 第二行：当前类 tabs
    tabs_def = RISK_TABS if in_risk else PRED_TABS
    # 二级 tab 链接按当前组合命名，避免在非默认组合页点 tab 跳回默认组合
    tabs = "".join(_pill(lab, profile_file(key, current_profile),
                         key == active, "tab")
                   for key, lab, _href in tabs_def)
    return (
        "<div style='position:sticky;top:0;z-index:60;background:#fff;"
        "border-bottom:1px solid #e3e7ee;padding:10px 14px;"
        "box-shadow:0 1px 3px rgba(0,0,0,.05);'>"
        "<div style='font-size:15px;font-weight:700;margin-bottom:8px;'>📈 模型表现中心"
        "<span style='font-size:11.5px;font-weight:400;color:#888;margin-left:10px;'>"
        "预测模型管方向 · 仓控模型管仓位，两类分开</span></div>"
        "<div style='display:flex;flex-wrap:wrap;margin-bottom:7px;'>" + group + "</div>"
        "<div style='display:flex;flex-wrap:wrap;'>" + tabs + "</div>"
        + _prof_row + "</div>")


_BODY_RE = re.compile(r"(<body[^>]*>)", re.IGNORECASE)


def inject_tab_bar(html_text: str, active: str) -> str:
    """在页面第一个 <body> 后插入导航条；无 body 则原样返回。"""
    bar = tab_bar(active)
    if _BODY_RE.search(html_text):
        return _BODY_RE.sub(lambda m: m.group(1) + bar, html_text, count=1)
    return html_text


def performance_redirect() -> str:
    """performance.html：打开同批次当前组合的模型对比页。"""
    target = escape(profile_file("models", current_profile()), quote=True)
    return ("<!DOCTYPE html><meta charset='utf-8'>"
            "<meta http-equiv='Cache-Control' content='no-cache,no-store,must-revalidate'>"
            "<meta http-equiv='Pragma' content='no-cache'>"
            f"<meta http-equiv='refresh' content=\"0;url={target}\">")
