"""模型池启用集管理：勾选/停用模型、写 config.enabled_models，原子落库并记录变更。

与 watchlist.set_active_model（选"当前主模型"）区分：
- active_model  = 单选，当前主报告署名模型；
- enabled_models = 多选有序子集，决定哪些模型参与计算/报告/当期评分（模型池勾选）。
停用当前 active 时自动回退，避免出现"主模型不在启用集"的调用错误。
"""
from __future__ import annotations

import logging
import ntpath
from pathlib import PureWindowsPath

from . import changelog
from .config import load_config
from .model_registry import (catalog, enabled_ids, ids_for_scope, validate_enabled, spec)

log = logging.getLogger("model_pool")


def _save(cfg: dict) -> None:
    from .watchlist import _atomic_save_config
    _atomic_save_config(cfg)


def set_enabled(ids: list[str]) -> tuple[bool, str]:
    """替换当前组合常用启动集的预测栏。主模型回退由运行配置解析处理。"""
    from .launch_sets import PREDICTION, default_set, save_selection, selections

    cfg = load_config()
    ok, issues, norm = validate_enabled(ids, cfg)
    if not ok:
        return False, "；".join(issues) or "启用集不合法"
    profile = cfg.get("active_profile") or "默认"
    name = default_set(cfg, profile)
    previous = selections(cfg, profile, name)[PREDICTION]
    return save_selection(profile, name, PREDICTION, norm, previous=previous)


def enable(mid: str) -> tuple[bool, str]:
    mid = (mid or "").strip().lower()
    if not spec(mid):
        return False, f"未知模型：{mid}"
    cfg = load_config()
    cur = current_enabled()
    if mid in cur:
        return True, f"{spec(mid)['name']} 已在启用集"
    # 按模型池顺序插入
    order = ids_for_scope(cfg, "all")
    nxt = [m for m in order if m in cur or m == mid]
    return set_enabled(nxt)


def disable(mid: str) -> tuple[bool, str]:
    mid = (mid or "").strip().lower()
    if not spec(mid):
        return False, f"未知模型：{mid}"
    cur = current_enabled()
    if mid not in cur:
        return True, f"{spec(mid)['name']} 本就未启用"
    return set_enabled([m for m in cur if m != mid])


def reset_default() -> tuple[bool, str]:
    """恢复默认启用集（内置 default_enabled，第三方插件默认不启用），主模型一并复位。"""
    from .model_registry import default_enabled_ids
    ok, msg = set_enabled(default_enabled_ids())
    if ok:
        cfg = load_config()
        default_active = "ensemble" if "ensemble" in default_enabled_ids() else default_enabled_ids()[0]
        if cfg.get("active_model") != default_active:
            cfg["active_model"] = default_active
            _save(cfg)
            msg += f"；主模型恢复为 {catalog().get(default_active,{}).get('name',default_active)}"
    return ok, msg


def current_enabled() -> list[str]:
    from .launch_sets import resolve
    return enabled_ids(resolve(load_config()))


# ============ 多组合（profile）管理 ============

def list_profiles() -> tuple[str, list[str]]:
    """返回 (当前组合名, [所有组合名])。无 profiles 配置时自动建"默认"组合。"""
    cfg = load_config()
    profiles = cfg.get("profiles")
    if not isinstance(profiles, dict) or not profiles:
        # 自动迁移：把现有 enabled_models 存为"默认"组合
        cur = list(cfg.get("enabled_models", []))
        cfg["profiles"] = {"默认": cur}
        cfg["active_profile"] = "默认"
        _save(cfg)
        return "默认", ["默认"]
    active = cfg.get("active_profile", "默认")
    if active not in profiles:
        active = next(iter(profiles))
        cfg["active_profile"] = active
        _save(cfg)
    return active, list(profiles.keys())


def get_profile_models(name: str) -> list[str]:
    from .launch_sets import DAILY, PREDICTION, selections
    cfg = load_config()
    if name not in (cfg.get("profiles") or {}):
        return []
    return selections(cfg, name, DAILY)[PREDICTION]


def set_active_profile(name: str) -> tuple[bool, str]:
    cfg = load_config()
    profiles = cfg.get("profiles")
    if not isinstance(profiles, dict) or name not in profiles:
        return False, f"策略组合不存在：{name}"
    from .launch_sets import DAILY, PREDICTION, selections, watchlist_for
    try:
        from .factor_pool import binding, validate
        validate(cfg, binding(cfg, name), running=True)
        count = len(watchlist_for(cfg, name))
        n_models = len(selections(cfg, name, DAILY)[PREDICTION])
    except ValueError as exc:
        return False, str(exc)
    cfg["active_profile"] = name
    # 同步 enabled_models 向后兼容
    cfg["enabled_models"] = list(profiles[name])
    _save(cfg)
    changelog.append_change(f"切换运行策略组合为：{name}（{count} 个标的、{n_models} 个预测模型）",
                            kind="model", files="config.json", operator="user")
    return True, f"已切换到策略组合「{name}」（{count} 个标的、{n_models} 个预测模型）"


def _validate_new_name(cfg, name):
    is_reserved = getattr(ntpath, "isreserved", lambda value: PureWindowsPath(value).is_reserved())
    if (not name or len(name) > 40 or not name.isprintable() or name.endswith(".")
            or PureWindowsPath(name).name != name or any(c in name for c in '<>:"/\\|?*')
            or is_reserved(name)):
        raise ValueError("组合名须为 1–40 个可显示字符，并可用作 Windows 文件名")
    used = [*(cfg.get("profiles") or {}), *(cfg.get("launch_sets") or {}).get("retired_profiles", [])]
    if name.casefold() in {item.casefold() for item in used}:
        raise ValueError(f"策略组合「{name}」已使用或保留历史，请换一个名称")


def copy_profile(source, name):
    from . import launch_sets as ls
    name = name.strip()

    def edit(cfg, state):
        if source not in ls.profile_names(cfg):
            raise ValueError("原策略组合已变更，请刷新")
        _validate_new_name(cfg, name)
        # A research binding can be copied without attempting to execute it.
        from copy import deepcopy
        from .factor_pool import DEFAULT, binding
        inspect_cfg = deepcopy(cfg)
        inspect_cfg.setdefault("launch_sets", {}).setdefault(ls.FACTOR, {})[source] = DEFAULT
        plan = ls.resolve({**inspect_cfg, "active_profile": source})["_launch_plan"]
        current = ls.setup(cfg, source)
        cfg.setdefault("profiles", {})[name] = list(current[ls.PREDICTION])
        state.setdefault(ls.SYMBOLS, {})[name] = current[ls.SYMBOLS]
        state.setdefault(ls.FACTOR, {})[name] = binding(cfg, source)
        state.setdefault("daily", {})[name] = {
            ls.PREDICTION: current[ls.PREDICTION], ls.SIZING: current[ls.SIZING],
            "independent": not plan["publish"]}

    return ls._change(edit, f"已复制策略组合「{source}」为「{name}」")


def create_profile(name: str, models: list[str] | None = None) -> tuple[bool, str]:
    name = (name or "").strip()
    if not name:
        return False, "策略组合名称不能为空"
    cfg = load_config()
    profiles = cfg.get("profiles")
    if not isinstance(profiles, dict):
        profiles = {}
    try:
        _validate_new_name(cfg, name)
    except ValueError as exc:
        return False, str(exc)
    from .launch_sets import DAILY, PREDICTION, archived, selections
    archived_ids = archived(cfg, PREDICTION)
    source = selections(cfg, cfg.get("active_profile") or "默认", DAILY)[PREDICTION]
    models = [mid for mid in (models or source) if mid not in archived_ids]
    if not models:
        return False, "新策略组合至少需要一个可用预测模型"
    profiles[name] = models
    cfg["profiles"] = profiles
    _save(cfg)
    changelog.append_change(f"新建策略组合：{name}（{len(models)}个模型）",
                            kind="model", files="config.json", operator="user")
    return True, f"已新建策略组合「{name}」（{len(models)}个模型）"


def rename_profile(old: str, new: str) -> tuple[bool, str]:
    from .run_lock import AlreadyRunning, exclusive
    try:
        with exclusive():
            return _rename_profile(old, new)
    except AlreadyRunning:
        return False, "正在运行或刷新，任务结束后可以改名"
    except OSError as exc:
        return False, f"组合改名失败：{exc}"


def _rename_profile(old: str, new: str) -> tuple[bool, str]:
    new = (new or "").strip()
    if not new:
        return False, "新名字不能为空"
    cfg = load_config()
    profiles = cfg.get("profiles")
    if not isinstance(profiles, dict) or old not in profiles:
        return False, f"策略组合不存在：{old}"
    try:
        _validate_new_name(cfg, new)
    except ValueError as exc:
        return False, str(exc)
    profiles[new] = profiles.pop(old)
    for key in ("daily", "defaults", "symbols", "factor_combination"):
        rows = cfg.get("launch_sets", {}).get(key, {})
        if old in rows:
            rows[new] = rows.pop(old)
    if cfg.get("active_profile") == old:
        cfg["active_profile"] = new
    cfg.setdefault("launch_sets", {}).setdefault("retired_profiles", []).append(old)
    cfg["profiles"] = profiles
    from .daily_best import BEST_ROOT
    root = (BEST_ROOT / "profiles").resolve()
    source, target = root / old, root / new
    if (source.resolve().parent != root or target.resolve().parent != root
            or source.is_symlink() or target.exists()):
        return False, "组合目录位置或目标名称冲突"
    moved = source.is_dir()
    if moved:
        source.rename(target)
    try:
        _save(cfg)
    except BaseException:
        if moved:
            target.rename(source)
        raise
    return True, f"已重命名为「{new}」"


def delete_profile(name: str) -> tuple[bool, str]:
    cfg = load_config()
    profiles = cfg.get("profiles")
    if not isinstance(profiles, dict) or name not in profiles:
        return False, f"策略组合不存在：{name}"
    if len(profiles) <= 1:
        return False, "至少保留一个策略组合"
    del profiles[name]
    for key in ("daily", "defaults", "symbols", "factor_combination"):
        cfg.get("launch_sets", {}).get(key, {}).pop(name, None)
    if cfg.get("active_profile") == name:
        nxt = next(iter(profiles))
        cfg["active_profile"] = nxt
        cfg["enabled_models"] = list(profiles[nxt])
    cfg["profiles"] = profiles
    cfg.setdefault("launch_sets", {}).setdefault("retired_profiles", []).append(name)
    _save(cfg)
    changelog.append_change(f"移除策略组合：{name}（保留日度帧和历史报告）",
                            kind="model", files="config.json", operator="user")
    return True, f"已移除策略组合「{name}」，历史数据与报告仍保留"


def save_profile(name: str, ids: list[str]) -> tuple[bool, str]:
    """保存指定组合的模型列表（不改运行组合）。校验通过才写。"""
    from .launch_sets import DAILY, PREDICTION, save_selection
    return save_selection(name, DAILY, PREDICTION, ids)
