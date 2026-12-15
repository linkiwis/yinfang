"""二次基金预测 · 全局模型启用集管理（与股票 model_pool 完全独立）。

基金侧全局一套模型勾选（所有基金共用），写入 fund_config.json 的
fund_enabled_models，不触碰股票 config.json。模型元数据仍复用 model_registry
（同一批模型，只是启用集合独立），保证调用口径一致、未知 id 同样被过滤。
"""
from __future__ import annotations

import logging

from . import changelog
from . import fund_store as FS
from .model_registry import catalog, validate_enabled

log = logging.getLogger("fund_pool")


def _names(ids: list[str]) -> str:
    cat = catalog()
    return "、".join(cat.get(m, {}).get("name", m) for m in ids)


def current_enabled() -> list[str]:
    """基金侧启用集：读 fund_config，过滤合法 id，按模型池固定顺序重排。"""
    obj = FS.load_fund_config()
    cat = catalog()
    raw = obj.get("fund_enabled_models") or []
    valid = {str(m).strip().lower() for m in raw if str(m).strip().lower() in cat}
    return [m for m in cat if m in valid]


def _change(make_ids, *, restored=False) -> tuple[bool, str]:
    """读、改、写均放进主流程同一把锁，禁止运行中更换基金模型名单。"""
    from .run_lock import AlreadyRunning, exclusive
    try:
        with exclusive():
            old = current_enabled()
            ok, issues, norm = validate_enabled(make_ids(old), cfg=None)
            if not ok:
                return False, "；".join(issues) or "启用集不合法"
            obj = FS.load_fund_config()
            obj["fund_enabled_models"] = list(norm)
            FS.save_fund_config(obj)
            if set(old) != set(norm):
                added = [m for m in norm if m not in old]
                removed = [m for m in old if m not in norm]
                try:
                    changelog.append_change(
                        f"调整基金模型启用集：新增[{_names(added)}] 停用[{_names(removed)}]",
                        kind="fund", files="fund_config.json", operator="user")
                except Exception:
                    log.exception("基金启用集变更记录失败（不影响保存）")
            msg = (f"已恢复基金默认启用集（{len(norm)} 个）" if restored
                   else f"已保存基金启用集（{len(norm)} 个：{_names(norm)}）")
            if issues:
                msg += "；提示：" + "；".join(issues)
            return True, msg
    except AlreadyRunning:
        return False, "已有运行或刷新任务，暂不能修改基金模型名单；请完成后重试"
    except (OSError, ValueError) as exc:
        return False, "基金配置未保存：" + str(exc)


def set_enabled(ids: list[str]) -> tuple[bool, str]:
    """整体设置基金侧启用集，校验通过才写（不涉及股票 active_model 回退）。"""
    return _change(lambda _old: ids)


def enable(mid: str) -> tuple[bool, str]:
    mid = (mid or "").strip().lower()
    if mid not in catalog():
        return False, f"未知模型：{mid}"
    order = list(catalog().keys())
    return _change(lambda cur: [m for m in order if m in cur or m == mid])


def disable(mid: str) -> tuple[bool, str]:
    mid = (mid or "").strip().lower()
    if mid not in catalog():
        return False, f"未知模型：{mid}"
    return _change(lambda cur: [m for m in cur if m != mid])


def reset_default() -> tuple[bool, str]:
    return _change(lambda _old: FS.default_fund_config()["fund_enabled_models"], restored=True)
