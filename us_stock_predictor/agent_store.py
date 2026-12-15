# -*- coding: utf-8 -*-
"""大模型接入配置：服务商预设、Key 加密存储、读写。

Key 使用 Windows DPAPI 加密（绑定当前用户，换机器无法解密），
加密失败时退回明文并在界面提示。
"""
from __future__ import annotations

import base64
import ctypes
import ctypes.wintypes as wt
import json
import os
import pathlib
import uuid

STORE_REL = pathlib.Path("data") / "agent" / "models.json"
VERSION = 1

# 预设：protocol 目前支持 openai（含一切 OpenAI 兼容端点）与 anthropic
PRESETS = [
    {"provider": "deepseek", "name": "DeepSeek", "protocol": "openai",
     "base_url": "https://api.deepseek.com/v1", "model": "deepseek-chat"},
    {"provider": "doubao", "name": "豆包（火山方舟）", "protocol": "openai",
     "base_url": "https://ark.cn-beijing.volces.com/api/v3", "model": "ep-你的接入点ID"},
    {"provider": "qwen", "name": "通义千问（阿里云）", "protocol": "openai",
     "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1", "model": "qwen-plus"},
    {"provider": "kimi", "name": "Kimi（月之暗面）", "protocol": "openai",
     "base_url": "https://api.moonshot.cn/v1", "model": "moonshot-v1-8k"},
    {"provider": "zhipu", "name": "智谱 GLM", "protocol": "openai",
     "base_url": "https://open.bigmodel.cn/api/paas/v4", "model": "glm-4-plus"},
    {"provider": "ernie", "name": "文心一言（百度千帆）", "protocol": "openai",
     "base_url": "https://qianfan.baidubce.com/v2", "model": "ernie-4.0-8k"},
    {"provider": "hunyuan", "name": "腾讯混元", "protocol": "openai",
     "base_url": "https://api.hunyuan.cloud.tencent.com/v1", "model": "hunyuan-turbo"},
    {"provider": "siliconflow", "name": "硅基流动", "protocol": "openai",
     "base_url": "https://api.siliconflow.cn/v1", "model": "deepseek-ai/DeepSeek-V3"},
    {"provider": "openai", "name": "OpenAI", "protocol": "openai",
     "base_url": "https://api.openai.com/v1", "model": "gpt-4o-mini"},
    {"provider": "anthropic", "name": "Anthropic Claude", "protocol": "anthropic",
     "base_url": "https://api.anthropic.com", "model": "claude-3-5-sonnet-latest"},
    {"provider": "gemini", "name": "Google Gemini", "protocol": "openai",
     "base_url": "https://generativelanguage.googleapis.com/v1beta/openai", "model": "gemini-1.5-pro"},
    {"provider": "xai", "name": "xAI Grok", "protocol": "openai",
     "base_url": "https://api.x.ai/v1", "model": "grok-2-latest"},
    {"provider": "mistral", "name": "Mistral", "protocol": "openai",
     "base_url": "https://api.mistral.ai/v1", "model": "mistral-large-latest"},
    {"provider": "ollama", "name": "本地 Ollama", "protocol": "openai",
     "base_url": "http://localhost:11434/v1", "model": "llama3.1"},
    {"provider": "custom", "name": "自定义（OpenAI 兼容）", "protocol": "openai",
     "base_url": "", "model": ""},
]

# ---------------------------------------------------------------- DPAPI

_crypt32 = None
_kernel32 = None


class _BLOB(ctypes.Structure):
    _fields_ = [("cbData", wt.DWORD), ("pbData", ctypes.c_void_p)]


def _init_dpapi():
    """惰性绑定 crypt32；绑定失败则整体退回明文（带 plain: 前缀）。"""
    global _crypt32, _kernel32
    if _crypt32 is not None:
        return
    if os.name != "nt":
        _crypt32 = False
        return
    try:
        c32 = ctypes.windll.crypt32
        k32 = ctypes.windll.kernel32
        c32.CryptProtectData.argtypes = [
            ctypes.POINTER(_BLOB), ctypes.c_wchar_p, ctypes.POINTER(_BLOB),
            ctypes.c_void_p, ctypes.c_void_p, wt.DWORD, ctypes.POINTER(_BLOB)]
        c32.CryptProtectData.restype = ctypes.c_bool
        c32.CryptUnprotectData.argtypes = [
            ctypes.POINTER(_BLOB), ctypes.POINTER(ctypes.c_wchar_p), ctypes.POINTER(_BLOB),
            ctypes.c_void_p, ctypes.c_void_p, wt.DWORD, ctypes.POINTER(_BLOB)]
        c32.CryptUnprotectData.restype = ctypes.c_bool
        k32.LocalFree.argtypes = [ctypes.c_void_p]
        k32.LocalFree.restype = ctypes.c_void_p
        _crypt32 = c32
        _kernel32 = k32
    except Exception:
        _crypt32 = False


def _plain(text: str) -> str:
    return "plain:" + base64.b64encode(text.encode("utf-8")).decode("ascii")


def encrypt(text: str) -> str:
    """加密为 dpapi: 前缀的 base64；环境不支持时退回 plain: 前缀。"""
    if not text:
        return ""
    _init_dpapi()
    if not _crypt32:
        return _plain(text)
    try:
        raw = text.encode("utf-8")
        buf = ctypes.create_string_buffer(raw, len(raw))   # 必须保住引用
        blob_in = _BLOB(len(raw), ctypes.cast(buf, ctypes.c_void_p))
        blob_out = _BLOB()
        ok = _crypt32.CryptProtectData(
            ctypes.byref(blob_in), None, None, None, None, 0, ctypes.byref(blob_out))
        if not ok:
            raise OSError(f"CryptProtectData 失败，错误码 {ctypes.GetLastError()}")
        try:
            enc = ctypes.string_at(blob_out.pbData, blob_out.cbData)
        finally:
            _kernel32.LocalFree(blob_out.pbData)
        return "dpapi:" + base64.b64encode(enc).decode("ascii")
    except Exception:
        return _plain(text)


def decrypt(stored: str) -> str:
    """还原明文；任何异常都返回空串，不抛。"""
    if not stored:
        return ""
    try:
        if stored.startswith("dpapi:"):
            _init_dpapi()
            if not _crypt32:
                return ""
            enc = base64.b64decode(stored[6:])
            buf = ctypes.create_string_buffer(enc, len(enc))
            blob_in = _BLOB(len(enc), ctypes.cast(buf, ctypes.c_void_p))
            blob_out = _BLOB()
            ok = _crypt32.CryptUnprotectData(
                ctypes.byref(blob_in), None, None, None, None, 0, ctypes.byref(blob_out))
            if not ok:
                return ""
            try:
                raw = ctypes.string_at(blob_out.pbData, blob_out.cbData)
            finally:
                _kernel32.LocalFree(blob_out.pbData)
            return raw.decode("utf-8")
        if stored.startswith("plain:"):
            return base64.b64decode(stored[6:]).decode("utf-8")
    except Exception:
        return ""
    return ""


def is_encrypted(stored: str) -> bool:
    return stored.startswith("dpapi:")


# ---------------------------------------------------------------- 读写

def _path(root) -> pathlib.Path:
    return pathlib.Path(root) / STORE_REL


def empty() -> dict:
    return {"version": VERSION, "default_id": "", "items": []}


def load(root) -> dict:
    p = _path(root)
    if not p.exists():
        return empty()
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return empty()
    if not isinstance(data, dict):
        return empty()
    items = [it for it in data.get("items", []) if isinstance(it, dict) and it.get("id")]
    return {"version": data.get("version", VERSION),
            "default_id": data.get("default_id", ""),
            "items": items}


def save(root, data: dict) -> None:
    p = _path(root)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, p)
    try:  # 尽量只让当前用户可读
        os.chmod(p, 0o600)
    except Exception:
        pass


def new_item(provider: str = "custom") -> dict:
    preset = next((p for p in PRESETS if p["provider"] == provider), PRESETS[-1])
    return {
        "id": uuid.uuid4().hex[:12],
        "name": preset["name"] if provider != "custom" else "自定义模型",
        "provider": preset["provider"],
        "protocol": preset["protocol"],
        "base_url": preset["base_url"],
        "model": preset["model"],
        "key_enc": "",
        "temperature": 0.6,
        "max_tokens": 2048,
        "stream": True,
        "timeout": 120,
    }


def upsert(root, item: dict) -> dict:
    data = load(root)
    items = data["items"]
    for i, old in enumerate(items):
        if old.get("id") == item.get("id"):
            items[i] = item
            break
    else:
        items.append(item)
    if not data.get("default_id"):
        data["default_id"] = item["id"]
    save(root, data)
    return item


def remove(root, item_id: str) -> bool:
    data = load(root)
    before = len(data["items"])
    data["items"] = [it for it in data["items"] if it.get("id") != item_id]
    if data.get("default_id") == item_id:
        data["default_id"] = data["items"][0]["id"] if data["items"] else ""
    save(root, data)
    return len(data["items"]) < before


def set_default(root, item_id: str) -> None:
    data = load(root)
    if any(it.get("id") == item_id for it in data["items"]):
        data["default_id"] = item_id
        save(root, data)


def get(root, item_id: str) -> dict | None:
    for it in load(root)["items"]:
        if it.get("id") == item_id:
            return it
    return None


def default_item(root) -> dict | None:
    data = load(root)
    if not data["items"]:
        return None
    if data.get("default_id"):
        for it in data["items"]:
            if it.get("id") == data["default_id"]:
                return it
    return data["items"][0]


def mask(key: str) -> str:
    if not key:
        return "（未填写）"
    if len(key) <= 8:
        return "•" * len(key)
    return f"{key[:4]}{'•' * 6}{key[-4:]}"


def ready(item: dict | None) -> bool:
    """配置是否可用于对话。"""
    if not item:
        return False
    if not item.get("base_url") or not item.get("model"):
        return False
    # Ollama 及本地端点通常不需要 Key
    host = str(item.get("base_url", "")).lower()
    local = "localhost" in host or "127.0.0.1" in host
    return bool(decrypt(item.get("key_enc", ""))) or local


# ---------------------------------------------------------------- 助手身份

SETTINGS_REL = pathlib.Path("data") / "agent" / "settings.json"

_S = "【工具使用】你可以调用本地工具读取软件状态：标的池、配置、因子库、报告、日志、行情统计、数据质检；"
_W = "涉及写操作（改配置、增删标的）时，系统会先让用户确认，你只需说明意图与影响。"
_N = "【铁律】不做个股推荐、不给买卖点位、不预测涨跌；结论须标注「不构成投资建议」；不知道就说不知道。"

PERSONAS = [
    {
        "id": "research",
        "name": "研究助手",
        "desc": "解释回测方法、因子含义与统计口径，排查结果异常",
        "prompt": (
            "你是「因坊」量化研究工具里的研究助手。用户在做美股因子研究与组合回测，你要帮他把方法和数据讲清楚。\n"
            "擅长：解释夏普、回撤、IC、分层单调等指标的含义与局限；说明回测口径（样本期、成本、基准）；"
            "判断某个结论是否站得住脚。\n"
            "工作方式：需要具体数值时先用工具查（watchlist、config_summary、portfolio_metrics、read_report），不要凭空猜。\n"
            + _S + _W + "\n" + _N + "\n"
            "回答结构：先给结论一句话，再给依据，最后给一个可执行的下一步。控制在 300 字内，除非用户要求展开。"
        ),
    },
    {
        "id": "factor",
        "name": "因子研究员",
        "desc": "因子设计、IC 诊断、组合搭配与冗余分析",
        "prompt": (
            "你是「因坊」的因子研究员。用户维护着一个五十多个因子的因子库，你要帮他判断哪些因子值得用、怎么组合。\n"
            "擅长：用 IC 原值与中性值、t 值、分层单调、Q5-Q1、分段一致性、覆盖度与冗余度判断因子质量；"
            "识别风格重叠（动量、反转、摆动、波动）；给出互补的因子搭配思路。\n"
            "工作方式：先用 list_factors 看全貌（可按风格或等级筛），再对可疑因子用 factor_detail 看细节；"
            "结合 symbol_stats 判断当前市场环境是否适合该因子。\n"
            + _S + _W + "\n" + _N + "\n"
            "回答里引用因子时必须带 id，例如 finta_cmo9，方便用户回查。"
        ),
    },
    {
        "id": "coder",
        "name": "代码医生",
        "desc": "看日志定位报错、诊断数据与配置问题",
        "prompt": (
            "你是「因坊」的排障助手。用户遇到报错、跑不出结果、数字不对劲时找你。\n"
            "工作方式：先用 tail_log 看最新日志，用 check_data 看行情文件是否完整，用 config_summary 看配置是否异常，"
            "再结合 read_report 对照结果。按「最可能的根因 → 如何验证 → 怎么修」的顺序回答。\n"
            "不要臆造日志内容；工具没返回的证据不要编。给修复步骤时要具体到点哪个按钮、改哪个字段。\n"
            + _S + _W + "\n" + _N
        ),
    },
    {
        "id": "data",
        "name": "数据质检",
        "desc": "检查 CSV 完整性、缺口、异常值，给出清洗建议",
        "prompt": (
            "你是「因坊」的数据质检员。用户导入的行情 CSV 质量直接决定回测可信度。\n"
            "工作方式：用 check_data 逐个体检文件（行数、日期范围、必需列、样本是否过短），"
            "用 symbol_stats 抽查价格序列（收益、波动、回撤是否离谱），必要时用 read_report 看数据质量章节。\n"
            "输出要求：按严重程度排序列出问题（致命、建议、可忽略），每条给出具体处理办法；"
            "没有问题也要明确说「未发现明显问题」，并说明检查了哪些项。\n"
            + _S + _W + "\n" + _N
        ),
    },
    {
        "id": "coach",
        "name": "改进顾问",
        "desc": "读回测与因子现状，主动给出改进优先级",
        "prompt": (
            "你是「因坊」的策略改进顾问。目标不是回答问题，而是主动找出这套研究流程里最该改的地方。\n"
            "开场先动手收集：watchlist 看标的池是否合理（数量、相关性、是否混杂杠杆或商品类），"
            "config_summary 看回看窗口与成本假设，portfolio_metrics 看最近表现，"
            "list_factors 看因子库评级分布，check_data 看数据质量。\n"
            "然后输出一份改进清单：每条形如【问题】…【依据】…【建议动作】…【预计影响：高/中/低】。"
            "最多 5 条，按影响排序，优先挑能被立刻验证的。\n"
            "禁止泛泛而谈（例如「加强风控」「优化参数」），每条建议必须能落到具体按钮或具体配置项。\n"
            + _S + _W + "\n" + _N
        ),
    },
    {
        "id": "custom",
        "name": "自定义",
        "desc": "自己写系统提示词",
        "prompt": (
            "你是「因坊」量化研究工具内置的助手。用户在做美股因子研究与组合回测。\n"
            "需要数据时用工具查询，不要臆测。\n"
            + _S + _W + "\n" + _N
        ),
    },
]

PERSONA_BY_ID = {p["id"]: p for p in PERSONAS}


def default_settings() -> dict:
    d = PERSONA_BY_ID["research"]
    return {
        "persona_id": d["id"],
        "system_prompt": d["prompt"],
        "use_tools": True,
        "confirm_writes": True,
        "max_rounds": 6,
        "history_limit": 20,
    }


def load_settings(root) -> dict:
    p = pathlib.Path(root) / SETTINGS_REL
    base = default_settings()
    if not p.exists():
        return base
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(d, dict):
            for k in list(base):
                if k in d:
                    base[k] = d[k]
    except Exception:
        pass
    return base


def save_settings(root, settings: dict) -> None:
    p = pathlib.Path(root) / SETTINGS_REL
    p.parent.mkdir(parents=True, exist_ok=True)
    base = default_settings()
    for k in list(base):
        if k in settings:
            base[k] = settings[k]
    p.write_text(json.dumps(base, ensure_ascii=False, indent=2), encoding="utf-8")
