"""版本更新检查（可选联网，默认关闭）。

软件本体是离线工具：取数、回测、报告全程不联网。这个模块只做一件事——
在用户**主动点击**或明确开启「启动时检查」时，去 GitHub 问一句最新版本是多少，
然后给一个跳转链接。

三条硬约束：
1. 默认关闭。不主动查，不后台轮询，不埋点。
2. 超时 3 秒，任何异常都静默降级，绝不影响启动与使用。
3. 只读公开的 Release 元信息，不上传任何本地内容。

仅访问 api.github.com，不经过任何第三方中转。
"""
from __future__ import annotations

import json
import re
import urllib.error
import urllib.request

REPO = "linkiwis/yinfang"
API_LATEST = f"https://api.github.com/repos/{REPO}/releases/latest"
RELEASE_PAGE = f"https://github.com/{REPO}/releases"

#: 超时（秒）。宁可查不到，也不能让界面卡住。
TIMEOUT = 3.0

#: GitHub API 强制要求 User-Agent，缺失直接 403
_UA = "yinfang-update-check"


def current_version() -> str:
    """本地版本号，优先读 VERSION 文件，回退到代码内常量。"""
    try:
        from .changelog import current_version as _cv
        return _cv()
    except Exception:
        return "0.0.0"


def parse_version(text: str) -> tuple:
    """把 'v3.1.1' / '3.2' / '3.1.0-beta.2' 解析成可比较的元组。

    规则：取开头的数字段，遇到非数字停止。'3.10' 会正确大于 '3.9'。
    """
    if not text:
        return (0,)
    m = re.findall(r"\d+", str(text).lstrip("vV"))
    if not m:
        return (0,)
    return tuple(int(x) for x in m)


def is_newer(latest: str, current: str) -> bool:
    """latest 是否比 current 新（逐段比较，长度不足补 0）。"""
    a, b = parse_version(latest), parse_version(current)
    n = max(len(a), len(b))
    a = a + (0,) * (n - len(a))
    b = b + (0,) * (n - len(b))
    return a > b


def fetch_latest(timeout: float = TIMEOUT) -> dict:
    """查询 GitHub 最新 Release。

    返回 {"ok": bool, "tag", "name", "url", "published", "notes", "error"}。
    永不抛异常——调用方不需要 try/except。
    """
    req = urllib.request.Request(
        API_LATEST,
        headers={
            "User-Agent": _UA,
            "Accept": "application/vnd.github+json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", "replace")
        data = json.loads(raw)
    except urllib.error.HTTPError as e:
        # 404 常见于仓库还没有 Release；403 是 API 限流
        if e.code == 404:
            return {"ok": False, "error": "仓库暂未发布任何版本"}
        if e.code == 403:
            return {"ok": False, "error": "GitHub 接口访问过于频繁，请稍后再试"}
        return {"ok": False, "error": f"GitHub 返回 {e.code}"}
    except urllib.error.URLError as e:
        reason = getattr(e, "reason", None)
        if "timed out" in str(reason).lower():
            return {"ok": False, "error": "连接超时（网络不通或被拦截）"}
        return {"ok": False, "error": f"网络不可达：{reason}"}
    except Exception as e:
        return {"ok": False, "error": f"检查失败：{type(e).__name__}"}

    tag = (data.get("tag_name") or "").strip()
    body = (data.get("body") or "").strip()
    return {
        "ok": True,
        "tag": tag,
        "name": (data.get("name") or tag).strip(),
        "url": data.get("html_url") or RELEASE_PAGE,
        "published": (data.get("published_at") or "")[:10],
        "notes": body[:1200],
        "assets": [
            {"name": a.get("name", ""), "size": a.get("size", 0),
             "url": a.get("browser_download_url", "")}
            for a in (data.get("assets") or [])
        ],
        "error": "",
    }


def check(timeout: float = TIMEOUT) -> dict:
    """完整检查：拿远端版本并与本地比较。

    返回 {"status": "update"|"latest"|"error", "current", "latest", ...}
    """
    cur = current_version()
    info = fetch_latest(timeout=timeout)
    if not info.get("ok"):
        return {"status": "error", "current": cur, "latest": "",
                "error": info.get("error", "未知错误"), "url": RELEASE_PAGE}
    tag = info["tag"]
    if is_newer(tag, cur):
        return {"status": "update", "current": cur, "latest": tag,
                "error": "", "url": info["url"], "published": info["published"],
                "notes": info["notes"], "assets": info["assets"]}
    return {"status": "latest", "current": cur, "latest": tag,
            "error": "", "url": info["url"], "published": info["published"],
            "notes": info["notes"], "assets": info["assets"]}


def should_check_on_start(cfg: dict) -> bool:
    """启动时是否该查：用户开了开关，且距上次检查超过间隔天数。"""
    from datetime import date, datetime
    up = (cfg or {}).get("update") or {}
    if not up.get("check_on_start"):
        return False
    last = str(up.get("last_check") or "").strip()
    if not last:
        return True
    try:
        days = max(1, int(up.get("check_interval_days") or 7))
        last_d = datetime.strptime(last[:10], "%Y-%m-%d").date()
        return (date.today() - last_d).days >= days
    except Exception:
        return True


def mark_checked(cfg_path) -> None:
    """把本次检查时间写回 config.json（只动 update.last_check，其余原样）。"""
    from datetime import date
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        return
    up = data.setdefault("update", {})
    up["last_check"] = date.today().isoformat()
    try:
        cfg_path.write_text(
            json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8"
        )
    except Exception:
        pass