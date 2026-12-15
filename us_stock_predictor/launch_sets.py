"""两个模型池及一次运行所用的启动集。旧组合模型名单是各组日常配置的迁移来源。"""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
from pathlib import PureWindowsPath
import json

from . import model_registry as registry
from .sizing_methods import SIZING_METHODS, default_method

DAILY = "日常"
PREDICTION = "prediction"
SIZING = "sizing"
SYMBOLS = "symbols"
FACTOR = "factor_combination"
MODEL_SCOPE = "model-scope-v1"
# v8.13.3 原样迁入的名单。以后注册的模型先留在池内，勾选后再进入日常。
_LEGACY_SIZING = ("kelly_frac", "target_vol", "kelly_conf", "kelly_conf2", "kelly_conf3",
                  "kelly_conf4", "kelly_conf5", "kelly_conf6", "kelly_conf7")
ROLES = {"跟踪记录和信用分": default_method(), "基金和板块": "kelly_conf5",
         "旧影子记录": "kelly_conf5"}


def catalog(kind):
    if kind == FACTOR:
        from .factor_pool import packs
        from .config import load_config
        return packs(load_config())
    return registry.catalog() if kind == PREDICTION else SIZING_METHODS


def _state(cfg):
    return cfg.get("launch_sets") or {}


def profile_names(cfg):
    return list(cfg.get("profiles") or {}) or [cfg.get("active_profile") or "默认"]


def set_names(cfg):
    return [DAILY, *_state(cfg).get("named", {})]


def default_set(cfg, profile):
    """组合常用名单统一由「日常」承载，读取旧绑定时保留其原来生效的内容。"""
    return DAILY


def _legacy_default(cfg, profile):
    state = _state(cfg)
    name = state.get("defaults", {}).get(profile)
    return name if name in state.get("named", {}) else DAILY


def _legacy_prediction(cfg, profile):
    raw = (cfg.get("profiles") or {}).get(profile) or cfg.get("enabled_models") or []
    known = set(registry.catalog())
    normalized = list(dict.fromkeys(str(mid).strip().lower() for mid in raw))
    return [mid for mid in normalized if mid in known] or registry.default_enabled_ids()


def selections(cfg, profile, name):
    state = _state(cfg)
    if name == DAILY and (old := _legacy_default(cfg, profile)) != DAILY:
        return selections(cfg, profile, old)
    if name == DAILY:
        source = state.get("daily", {}).get(profile, {})
        available = set(SIZING_METHODS) - archived(cfg, SIZING)
        initial_sizing = [mid for mid in _LEGACY_SIZING if mid in available]
        return {PREDICTION: list(source.get(PREDICTION, _legacy_prediction(cfg, profile))),
                SIZING: list(source.get(SIZING, initial_sizing))}
    if name not in state.get("named", {}):
        raise ValueError(f"启动集「{name}」不存在")
    source = state["named"][name]
    return {kind: list(source[kind]) for kind in (PREDICTION, SIZING)}


def symbol_ids(cfg, profile):
    return list(_state(cfg).get(SYMBOLS, {}).get(profile, _pool_symbols(cfg)))


def _pool_symbols(cfg):
    return list(dict.fromkeys(w["symbol"].upper() for w in cfg.get("watchlist", [])))


def watchlist_for(cfg, profile):
    """按组合名单返回标的池的原始条目，遇到失效代码给出明确原因。"""
    pool = {item["symbol"].upper(): item for item in cfg.get("watchlist", [])}
    symbols = symbol_ids(cfg, profile)
    missing = [mid for mid in symbols if mid not in pool]
    if missing:
        raise ValueError(f"策略组合「{profile}」的标的已离开标的池：{'、'.join(missing)}")
    if not symbols:
        raise ValueError(f"策略组合「{profile}」至少需要一个标的")
    return [pool[sym] for sym in dict.fromkeys(symbols)]


def retain_pool_reference(cfg):
    """在首次编辑名单或标的池前记录原有标的，保护旧日常台账的口径。"""
    cfg.setdefault("launch_sets", {}).setdefault("reference_symbols", _pool_symbols(cfg))


def setup(cfg, profile, *, include_factors=False):
    result = {SYMBOLS: symbol_ids(cfg, profile), **selections(cfg, profile, DAILY)}
    if include_factors:
        from .factor_pool import binding
        result[FACTOR] = [binding(cfg, profile)]
    return result


def _daily_independent(cfg, profile):
    return (_legacy_default(cfg, profile) != DAILY
            or _state(cfg).get("daily", {}).get(profile, {}).get("independent", False))


def unavailable_predictions(ids):
    return {mid: "缺少已选的集成部件" for mid in ids if not registry.is_available(mid, ids)}


def archived(cfg, kind):
    return set(_state(cfg).get("archived", {}).get(kind, []))


def _dependencies(selected):
    # 现有仓控执行器先算基础目标，再应用一层执行约束。
    needs = {sid: SIZING_METHODS[sid]["base_method"] for sid in selected
             if SIZING_METHODS[sid].get("base_method")}
    for sid, base in needs.items():
        if base not in SIZING_METHODS or SIZING_METHODS[base].get("base_method"):
            raise ValueError(f"仓控模型 {sid} 的基础模型 {base} 缺失或包含多层依赖")
    return needs


def _validate(cfg, picks, *, legacy=False):
    prediction = picks[PREDICTION]
    for kind, label in ((PREDICTION, "预测"), (SIZING, "仓控")):
        unavailable = set(picks[kind]) - (set(catalog(kind)) - archived(cfg, kind))
        if unavailable:
            raise ValueError(f"{label}模型不可用或已归档：{'、'.join(sorted(unavailable))}")
    if not prediction:
        raise ValueError("启动集至少需要一个预测模型")
    if not legacy and not any(not registry.is_derived(mid) for mid in prediction):
        raise ValueError("至少选一个能独立计算的预测模型，集成模型需要所选成员提供信号")
    needs = _dependencies(picks[SIZING])
    if set(needs.values()) & archived(cfg, SIZING):
        raise ValueError("本启动集依赖已归档的仓控模型，请先恢复该模型")
    return needs


def resolve(cfg, name=None):
    """生成运行配置副本。只在任务开始解析，供报表和子进程共用。"""
    if cfg.get("_launch_plan") is not None and name is None:
        from .factor_pool import DEFAULT, validate
        validate(cfg, cfg["_launch_plan"].get(FACTOR, DEFAULT), running=True)
        return cfg
    profile = cfg.get("active_profile") or "默认"
    from .factor_pool import binding, validate
    factor = binding(cfg, profile)
    validate(cfg, factor, running=True)
    if PureWindowsPath(profile).name != profile or profile in (".", "..") or ":" in profile:
        raise ValueError("策略组合名称不适合作为本地目录")
    name = default_set(cfg, profile) if name is None else name
    picks = selections(cfg, profile, name)
    watch = watchlist_for(cfg, profile)
    symbols = [w["symbol"].upper() for w in watch]
    original_symbols = _state(cfg).get("reference_symbols", _pool_symbols(cfg))
    same_symbols = symbols == original_symbols
    legacy = _legacy_prediction(cfg, profile)
    # 保持迁移前日度选模的原有顺序。新增启动集按勾选表的固定顺序保存。
    unchanged = picks[PREDICTION] == legacy
    needs = _validate(cfg, picks, legacy=name == DAILY and unchanged)
    ordered = [mid for mid in registry.catalog() if registry.is_available(mid, picks[PREDICTION])]
    resolved = {**cfg, "watchlist": watch, "enabled_models": picks[PREDICTION],
                "profiles": {**(cfg.get("profiles") or {}), profile: picks[PREDICTION]}}
    if ordered and resolved.get("active_model") not in ordered:
        resolved["active_model"] = registry._fallback_active(ordered)
    # 保持旧版同标的试验目录。参与标的改变时，仓控净值和日度日志须单独计算。
    key_input = picks[PREDICTION] if same_symbols else {PREDICTION: picks[PREDICTION], SYMBOLS: symbols}
    from .factor_pool import DEFAULT
    if factor != DEFAULT:
        from .factor_runtime import signature
        from .factor_pool import packs
        spec=packs(cfg)[factor]
        key_input = {"members": key_input, FACTOR: factor, "factor_version": signature(),
                     "factor_members":spec['factors'],"factor_transform":spec['transform']}
    key = sha256(json.dumps(key_input, separators=(",", ":")).encode()).hexdigest()[:24]
    resolved["_launch_plan"] = {"name": name, "profile": profile, **picks,
                                 FACTOR: factor,
                                 SYMBOLS: symbols,
                                 "scope_version": MODEL_SCOPE,
                                 "unavailable_predictions": unavailable_predictions(picks[PREDICTION]),
                                 "dependencies": needs,
                                 "signal_key": None if unchanged and same_symbols and factor == DEFAULT else key,
                                 "publish": (name == DAILY and unchanged and same_symbols
                                             and factor == DEFAULT and not _daily_independent(cfg, profile))}
    if factor!=DEFAULT:
        resolved['_launch_plan']['factor_spec']={'id':factor,'factors':list(spec['factors']),'transform':spec['transform']}
    return resolved


def signal_config(cfg):
    """只给日度帧读写入口替换路径。策略组合名、报告路由与基金名称照常使用。"""
    plan = cfg.get("_launch_plan") or {}
    if not plan:
        return cfg
    key = plan.get("signal_key") or "daily"
    profile = plan["profile"]
    path = f"{profile}/{MODEL_SCOPE}/{key}"
    if cfg.get("active_profile") == path:
        return cfg
    return {**cfg, "active_profile": path,
            "profiles": {**cfg["profiles"], path: cfg["enabled_models"]}}


def apply_prediction_scope(cfg, ids):
    """全池积累也要把同一份实际名单交给日度选模与仓控。"""
    plan = cfg.get("_launch_plan")
    if not plan or set(ids) == set(plan[PREDICTION]):
        return cfg
    profile = plan["profile"]
    payload = {PREDICTION: ids, SYMBOLS: plan[SYMBOLS]}
    from .factor_pool import DEFAULT
    if plan.get(FACTOR, DEFAULT) != DEFAULT:
        from .factor_runtime import signature
        from .factor_pool import validate
        snapshot=plan.get('factor_spec') or {'id':plan[FACTOR],**validate(cfg,plan[FACTOR],running=True)}
        payload.update({FACTOR: plan[FACTOR], "factor_version": signature(),
                        'factor_members':snapshot['factors'],'factor_transform':snapshot['transform']})
    key = sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()[:24]
    return {**cfg, "enabled_models": ids, "profiles": {**cfg["profiles"], profile: ids},
            "_launch_plan": {**plan, PREDICTION: ids, "signal_key": key, "publish": False,
                             "unavailable_predictions": unavailable_predictions(ids)}}


def memberships(cfg, profile, kind, model):
    return [name for name in set_names(cfg) if model in selections(cfg, profile, name)[kind]]


def _change(edit, description):
    from . import model_pool
    from .config import load_config

    cfg = load_config()
    state = deepcopy(_state(cfg))
    cfg["launch_sets"] = state
    try:
        retain_pool_reference(cfg)
        # 先保存每个组合旧版实际用的名单，后续编辑命名试验集只影响该试验。
        for profile, name in state.pop("defaults", {}).items():
            if name in state.get("named", {}) and profile in profile_names(cfg):
                state.setdefault("daily", {})[profile] = {
                    **selections(cfg, profile, name), "independent": True}
        edit(cfg, state)
        model_pool._save(cfg)
    except (ValueError, OSError) as exc:
        return False, str(exc)
    from . import changelog
    changelog.append_change(description, kind="model", files="config.json", operator="user")
    return True, description


def save_selection(profile, name, kind, ids, *, previous=None):
    def edit(cfg, state):
        if profile not in profile_names(cfg):
            raise ValueError("策略组合已变更，请刷新")
        current = selections(cfg, profile, name)
        if previous is not None and current[kind] != list(previous):
            raise ValueError("该名单已在其他窗口修改，请刷新后重试")
        unavailable = set(ids) - set(catalog(kind))
        if unavailable:
            raise ValueError("模型已卸载，请刷新")
        if set(current[kind]) != set(ids):
            current[kind] = [mid for mid in catalog(kind) if mid in ids]
        _validate(cfg, current)
        if name == DAILY:
            # 仅写当前栏，让另一栏继续从旧配置继承。
            state.setdefault("daily", {}).setdefault(profile, {})[kind] = current[kind]
        else:
            state["named"][name] = current
    return _change(edit, f"已保存「{name}」的{'预测' if kind == PREDICTION else '仓控'}名单")


def save_setup(profile, requested, *, previous=None):
    def edit(cfg, state):
        if profile not in profile_names(cfg):
            raise ValueError("策略组合已变更，请刷新")
        current = setup(cfg, profile, include_factors=FACTOR in (previous or requested))
        if previous is not None and current != previous:
            raise ValueError("组合名单已在其他窗口修改，请重新载入后再保存")
        symbols = _pool_symbols(cfg)
        wanted = set(requested[SYMBOLS])
        if not wanted or not wanted.issubset(symbols):
            raise ValueError("至少勾选一个仍在标的池的标的")
        chosen = current[SYMBOLS] if wanted == set(current[SYMBOLS]) else [s for s in symbols if s in wanted]
        picks = {}
        for kind in (PREDICTION, SIZING):
            ids = set(requested[kind])
            if not ids.issubset(catalog(kind)):
                raise ValueError("有模型已卸载，请重新载入")
            picks[kind] = current[kind] if ids == set(current[kind]) else [m for m in catalog(kind) if m in ids]
        _validate(cfg, picks)
        if FACTOR in requested:
            from .factor_pool import validate
            ids = list(requested[FACTOR])
            if len(ids) != 1:
                raise ValueError("每个策略组合必须选择一套因子组合")
            validate(cfg, ids[0])
            state.setdefault(FACTOR, {})[profile] = ids[0]
        state.setdefault(SYMBOLS, {})[profile] = chosen
        state.setdefault("daily", {}).setdefault(profile, {}).update(picks)
    return _change(edit, f"已保存策略组合「{profile}」的名单与因子组合；原版8与r15_drop_002支持立即运行")


def create_set(profile, source, name):
    name = name.strip()
    def edit(cfg, state):
        if not name or len(name) > 40 or not name.isprintable() or name in set_names(cfg):
            raise ValueError("启动集名称须为 1–40 个可显示字符，并且不能重名")
        picks = selections(cfg, profile, source)
        _validate(cfg, picks)
        state.setdefault("named", {})[name] = picks
    return _change(edit, f"已新建启动集「{name}」")


def set_default(profile, name):
    def edit(cfg, state):
        if profile not in profile_names(cfg):
            raise ValueError("策略组合已变更，请刷新")
        picks = selections(cfg, profile, name)
        _validate(cfg, picks)
        if name != DAILY:
            current = selections(cfg, profile, DAILY)
            same = all(set(picks[kind]) == set(current[kind]) for kind in (PREDICTION, SIZING))
            if not same:
                state.setdefault("daily", {})[profile] = {**picks, "independent": True}
        else:
            if (picks[PREDICTION] == _legacy_prediction(cfg, profile)
                    and symbol_ids(cfg, profile) == state["reference_symbols"]):
                state.get("daily", {}).get(profile, {}).pop("independent", None)
    return _change(edit, f"已将「{name}」的模型名单保存为「{profile}」的日常设置")


def set_archived(kind, model, archive):
    def edit(cfg, state):
        if model not in catalog(kind):
            raise ValueError("模型未注册")
        if archive:
            used = []
            for name in set_names(cfg):
                for profile in profile_names(cfg) if name == DAILY else profile_names(cfg)[:1]:
                    picks = selections(cfg, profile, name)[kind]
                    required = _dependencies(picks).values() if kind == SIZING else ()
                    if model in picks or model in required:
                        used.append(f"{profile} · 日常" if name == DAILY else name)
            if kind == SIZING:
                used.extend(role for role, mid in ROLES.items() if mid == model)
            if used:
                raise ValueError("仍被使用，请先处理： " + "、".join(used))
        saved = archived(cfg, kind)
        saved.add(model) if archive else saved.discard(model)
        state.setdefault("archived", {})[kind] = sorted(saved)
    return _change(edit, f"已{'归档' if archive else '加入模型池'} {model}")
