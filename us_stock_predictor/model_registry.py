"""模型注册中心（v7.0 可插拔模型池的唯一权威清单）。

两层概念：
- 模型池 Catalog：系统全部可用模型 = 内置 6 模型 + models_plugins/*.py 第三方插件；
- 启用集 Enabled：config.enabled_models 中勾选的有序子集，日常计算/报告/当期评分只遍历它。

口径：
- 所有模块需要"本次该跑哪些模型"时，一律经本模块取 ids_for_scope()，不再各自硬编码 ORDER；
- 未知/已卸载 model_id 在读取侧统一过滤，绝不参与计算，杜绝调用冲突/错调；
- 新增模型用新 id（插件 id 不得与内置重名，重名拒绝加载）；停用只改 enabled_models，不删任何战绩。

模型类型 kind：
- "vector"  规则向量化：实现 probs(dfi, ctx)->np.ndarray，整段无未来函数（rule/momentum/meanrev）；
- "ml"      需 walk-forward 训练：fit/predict_proba（logreg/nn），声明 retrain_every/min_train；
- "derived" 派生合成：依赖 parts 子模型（ensemble）。

本模块在 A 批只负责"元数据 + 启用集 + 插件发现"，不接管计算（计算在 B 批由 backtest 按 spec 调度）。
"""
from __future__ import annotations

import importlib.util
import logging
import re
from pathlib import Path

log = logging.getLogger("model_registry")

API_VERSION = 1
ID_RE = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
VALID_KINDS = ("vector", "ml", "derived")

# ---- 内置模型顺序（与 v6.5 models.ORDER / backtest._MID_ORDER 对齐）----
BUILTIN_ORDER = ["rule", "logreg", "nn", "momentum", "meanrev", "ensemble"]

# 内置模型扩展规格（名称/说明等展示元数据仍取自 models.MODELS）
BUILTIN_SPEC: dict[str, dict] = {
    "rule":     {"kind": "vector", "needs_training": False, "default_enabled": True},
    "logreg":   {"kind": "ml", "needs_training": True, "default_enabled": True,
                 "retrain_every": 1, "min_train": 252},
    "nn":       {"kind": "ml", "needs_training": True, "default_enabled": True,
                 "retrain_every": 10, "min_train": 120},
    "momentum": {"kind": "vector", "needs_training": False, "default_enabled": True},
    "meanrev":  {"kind": "vector", "needs_training": False, "default_enabled": True},
    "ensemble": {"kind": "derived", "needs_training": False, "default_enabled": True,
                 # nn 默认不进集成（小样本冷启动会污染稳健共识）；部件随启用集动态可用性裁剪
                 "parts": ["rule", "logreg", "momentum", "meanrev"]},
}

_PLUGIN_REQUIRED = ("id", "name", "short", "kind")
_cache: dict | None = None


def _builtin_catalog() -> dict[str, dict]:
    """内置模型完整元数据（合并 models.MODELS 展示字段与 BUILTIN_SPEC）。"""
    from .models import MODELS
    out: dict[str, dict] = {}
    for mid in BUILTIN_ORDER:
        meta = MODELS[mid]
        spec = dict(BUILTIN_SPEC[mid])
        out[mid] = {
            "id": mid, "name": meta["name"], "short": meta["short"],
            "desc": meta.get("desc", ""), "ref": meta.get("ref", ""),
            "style": meta.get("style", ""),
            "kind": spec["kind"], "needs_training": spec.get("needs_training", False),
            "default_enabled": spec.get("default_enabled", True),
            "retrain_every": spec.get("retrain_every"),
            "min_train": spec.get("min_train"),
            "parts": spec.get("parts"),
            "source": "builtin",
        }
    return out


def discover_plugins(plugin_dir: Path | None = None) -> tuple[dict[str, dict], list[str]]:
    """扫描 models_plugins/*.py，每个模块可定义 PLUGIN_MODELS 列表。

    返回 (插件模型 dict, 错误信息列表)。加载失败/重名/字段缺失/接口不符 → 跳过并记错误，
    绝不影响内置模型与主程序。`_` 开头的文件视为模板/停用，不加载。
    """
    from .config import PLUGINS_DIR
    pdir = plugin_dir or PLUGINS_DIR
    plugins: dict[str, dict] = {}
    errors: list[str] = []
    if not pdir.exists():
        return plugins, errors
    for p in sorted(pdir.glob("*.py")):
        if p.name.startswith("_"):
            continue
        try:
            mod_name = f"us_stock_plugin_{p.stem}"
            spec = importlib.util.spec_from_file_location(mod_name, p)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            entries = getattr(mod, "PLUGIN_MODELS", None)
            api = getattr(mod, "API_VERSION", API_VERSION)
            if not entries:
                continue
            if api != API_VERSION:
                errors.append(f"{p.name}: 插件接口版本 api={api} 与本版 {API_VERSION} 不符，已跳过")
                continue
            for e in entries:
                mid = str(e.get("id", "")).strip().lower()
                miss = [k for k in _PLUGIN_REQUIRED if not e.get(k)]
                if miss:
                    errors.append(f"{p.name}: 模型缺字段 {miss}，已跳过")
                    continue
                if not ID_RE.match(mid):
                    errors.append(f"{p.name}: 模型 id 非法（{mid}），需小写字母开头，已跳过")
                    continue
                if mid in BUILTIN_ORDER:
                    errors.append(f"{p.name}: 模型 id {mid} 与内置模型重名，已跳过")
                    continue
                if mid in plugins:
                    errors.append(f"{p.name}: 模型 id {mid} 与其它插件重名，已跳过")
                    continue
                if e.get("kind") not in VALID_KINDS:
                    errors.append(f"{p.name}: 模型 {mid} kind 非法（{e.get('kind')}），已跳过")
                    continue
                plugins[mid] = {
                    "id": mid, "name": e["name"], "short": e["short"],
                    "desc": e.get("desc", ""), "ref": e.get("ref", "第三方插件"),
                    "style": e.get("style", ""),
                    "kind": e["kind"],
                    "needs_training": bool(e.get("needs_training", e["kind"] == "ml")),
                    "default_enabled": bool(e.get("default_enabled", False)),  # 第三方默认不启用
                    "retrain_every": e.get("retrain_every"),
                    "min_train": e.get("min_train"),
                    "parts": e.get("parts"),
                    # 计算入口（B 批回测按 kind 调用）：vector 给模块内概率函数名，
                    # ml 给可 fit/predict_proba 的类名；params 为超参字典
                    "entry": e.get("entry"),
                    "trainer": e.get("trainer"),
                    "params": e.get("params", {}) or {},
                    "source": f"plugin:{p.name}",
                }
        except Exception as ex:  # 插件代码异常隔离
            errors.append(f"{p.name}: 加载异常 {ex!r}，已跳过")
            log.warning("插件 %s 加载失败：%r", p.name, ex)
    return plugins, errors


_OBJ_CACHE: dict = {}


def load_plugin_objects(force_reload: bool = False) -> dict:
    """导入插件模块并解析 entry/trainer 可调用对象。

    返回 {mid: {"spec","module","entry"(callable|None),"trainer"(callable|None)}}；
    逐文件/逐插件异常隔离，不影响其它插件与内置模型。
    """
    global _OBJ_CACHE
    if _OBJ_CACHE and not force_reload:
        return _OBJ_CACHE
    from .config import PLUGINS_DIR
    cat = catalog(force_reload=force_reload)
    file_mods: dict = {}
    out: dict = {}
    for mid, sp in cat.items():
        src = sp.get("source", "")
        if not src.startswith("plugin:"):
            continue
        fname = src.split(":", 1)[1]
        path = PLUGINS_DIR / fname
        try:
            if fname not in file_mods:
                mn = f"us_stock_plugin_{path.stem}"
                spec = importlib.util.spec_from_file_location(mn, path)
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                file_mods[fname] = mod
            mod = file_mods[fname]
            entry = getattr(mod, sp["entry"], None) if sp.get("entry") else None
            trainer = getattr(mod, sp["trainer"], None) if sp.get("trainer") else None
            out[mid] = {"spec": sp, "module": mod, "entry": entry, "trainer": trainer}
        except Exception as ex:
            log.warning("插件对象加载失败 %s(%s)：%r", fname, mid, ex)
    _OBJ_CACHE = out
    return out


def plugin_vector_series(dfi, only_ids=None, x=None) -> dict:
    """对 dfi 计算已安装 vector 插件的整段上涨概率序列，返回 {mid: np.ndarray}。

    only_ids 限定模型集合（scope）；逐插件容错，单个失败只跳过该插件。
    """
    import numpy as np
    out: dict = {}
    for mid, o in load_plugin_objects().items():
        sp = o["spec"]
        if sp.get("kind") != "vector":
            continue
        if only_ids is not None and mid not in only_ids:
            continue
        fn = o["entry"]
        if not callable(fn):
            continue
        try:
            _ctx = {"x": x} if x is not None else None
            out[mid] = np.asarray(fn(dfi, _ctx), dtype=float)
        except Exception as ex:
            log.warning("插件 %s 概率序列计算失败：%r", mid, ex)
    return out


def catalog(force_reload: bool = False) -> dict[str, dict]:
    """全部可用模型（内置在前、插件在后，按 id 排序稳定）。"""
    global _cache
    if _cache is not None and not force_reload:
        return _cache
    cat = _builtin_catalog()
    plugins, errors = discover_plugins()
    for mid, spec in plugins.items():
        cat[mid] = spec
    if errors:
        for e in errors:
            log.warning("模型插件：%s", e)
    _cache = cat
    return cat


def catalog_order(force_reload: bool = False) -> list[str]:
    return list(catalog(force_reload).keys())


def spec(mid: str) -> dict | None:
    return catalog().get(mid)


def default_enabled_ids() -> list[str]:
    return [mid for mid, m in catalog().items() if m.get("default_enabled")]


def _profile_models(cfg: dict) -> list[str] | None:
    """读当前 active_profile 对应的模型列表；无 profiles 配置返回 None。"""
    profiles = (cfg or {}).get("profiles")
    active = (cfg or {}).get("active_profile")
    if not profiles or not active:
        return None
    lst = profiles.get(active)
    if lst is None:
        return None
    return [str(m).strip().lower() for m in lst]


def enabled_ids(cfg: dict) -> list[str]:
    """启用集有序列表：优先读 profiles[active_profile]，回退 config.enabled_models。

    - 缺失或为空（旧 v6.x 配置）→ 回落到各模型 default_enabled（=v6.5 六模型，行为不变）；
    - 未知/已卸载 id 自动剔除；
    - 派生模型部件可用性不在此裁剪（交由计算侧 is_available 判断），保证启用集可被读取。
    """
    cat = catalog()
    raw = _profile_models(cfg) or (cfg or {}).get("enabled_models")
    if not raw:
        return default_enabled_ids()
    seen, out = set(), []
    for mid in raw:
        mid = str(mid).strip().lower()
        if mid in cat and mid not in seen:
            seen.add(mid)
            out.append(mid)
    if not out:  # 配了但全是非法 id
        return default_enabled_ids()
    # 按模型池固定顺序重排，保证报告/表格列顺序稳定（不随用户勾选顺序乱）
    return [mid for mid in cat if mid in out]


def ids_for_scope(cfg: dict, scope: str = "enabled") -> list[str]:
    """scope='enabled' 仅启用集；scope='all' 模型池全集（全池积累用）。"""
    if scope == "all":
        return catalog_order()
    return enabled_ids(cfg)


def is_ml(mid: str) -> bool:
    return (spec(mid) or {}).get("kind") == "ml"


def is_derived(mid: str) -> bool:
    return (spec(mid) or {}).get("kind") == "derived"


def parts_of(mid: str) -> list[str]:
    return list((spec(mid) or {}).get("parts") or [])


def available_parts(mid: str, enabled: list[str], usable: set[str] | None = None) -> list[str]:
    """派生模型在"启用集 ∩ 当次可用"中的部件（部件随启用集动态裁剪）。"""
    en = set(enabled)
    return [p for p in parts_of(mid) if p in en and (usable is None or p in usable)]


def validate_enabled(ids: list[str], cfg: dict | None = None) -> tuple[bool, list[str], list[str]]:
    """校验拟保存的启用集，返回 (是否合法, 问题/提示列表, 规范化后的 id 列表)。"""
    cat = catalog()
    issues: list[str] = []
    norm: list[str] = []
    for raw in ids or []:
        mid = str(raw).strip().lower()
        if mid not in cat:
            issues.append(f"未知模型 {mid} 已忽略")
            continue
        if mid not in norm:
            norm.append(mid)
    if not norm:
        issues.append("至少需要启用 1 个模型")
        return False, issues, norm
    # 派生模型部件全部停用 → 警告（该模型本次将不可用、自动回退）
    for mid in norm:
        if is_derived(mid):
            parts = [p for p in parts_of(mid) if p in norm]
            if not parts:
                issues.append(f"{cat[mid]['name']}（{mid}）的子模型均未启用，该模型将无法计算并自动回退")
    # 当前 active 被停用 → 提示将回退
    cur = (cfg or {}).get("active_model", "ensemble")
    if cur not in norm:
        fb = _fallback_active(norm)
        issues.append(f"当前模型 {cur} 未启用，主模型将回退为 {cat.get(fb,{}).get('name',fb)}")
    return True, issues, norm


def _fallback_active(enabled: list[str]) -> str:
    for cand in ("ensemble", "rule"):
        if cand in enabled:
            return cand
    return enabled[0]


def is_available(mid: str, enabled: list[str], usable: set[str] | None = None) -> bool:
    """某模型在本次运行中是否可计算：须在启用集；派生模型还须至少一个部件可用。"""
    if mid not in enabled:
        return False
    if usable is not None and mid not in usable and not is_derived(mid):
        return False
    if is_derived(mid):
        return len(available_parts(mid, enabled, usable)) > 0
    return True
