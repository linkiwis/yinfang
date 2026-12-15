"""股票池管理：查询/添加/删除 config.json 中的 watchlist，原子写入并记录变更。"""
from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path

from . import changelog
from .config import CONFIG_PATH, load_config
from .data_feed import get_daily_kline, resolve_symbol, search_stocks

log = logging.getLogger("watchlist")


def _atomic_save_config(cfg: dict) -> None:
    """保留 _comment，写前备份 config.json.bak，再临时文件原子替换。"""
    comment = ("美股交易预测分析软件 - 运行配置。可通过启动器或 "
               "python main.py add/remove 管理股票池。")
    out = dict(cfg)
    out["_comment"] = comment
    from .safeio import atomic_write_text
    atomic_write_text(CONFIG_PATH,
                      json.dumps(out, ensure_ascii=False, indent=2))


def list_watchlist() -> list[dict]:
    return load_config()["watchlist"]


def symbols() -> set[str]:
    return {w["symbol"].upper() for w in load_config()["watchlist"]}


def validate_symbol(symbol: str) -> str | None:
    """校验代码形态：1-6 位字母，可带 .A/.B 后缀。"""
    symbol = symbol.strip().upper().replace("-", ".")
    return symbol if re.fullmatch(r"[A-Z]{1,6}(\.[A-Z])?", symbol) else None


def verify_tradable(symbol: str) -> tuple[bool, str, str]:
    """拉 2 根日 K 验证标的确实存在、可取数；返回 (是否有效, 中文名, 数据源)。"""
    try:
        df = get_daily_kline(symbol, 2, 0.0)
        if len(df) >= 1:
            info = resolve_symbol(symbol)
            return True, info["name"], df.attrs.get("source", "?")
    except Exception as e:
        log.warning("验证 %s 可取数失败: %r", symbol, e)
    return False, symbol, ""


def add_symbol(symbol: str, aliases: list[str] | None = None,
               verify: bool = True) -> tuple[bool, str]:
    """加入股票池；自动解析中文名并验证可取数。返回 (成功, 消息)。"""
    sym = validate_symbol(symbol)
    if not sym:
        return False, f"代码格式不正确：{symbol}（应为 1-6 位字母，如 AAPL）"
    cfg = load_config()
    if sym in {w["symbol"].upper() for w in cfg["watchlist"]}:
        return False, f"{sym} 已在股票池中"
    name = sym
    if verify:
        ok, name, source = verify_tradable(sym)
        if not ok:
            return False, (f"未能从数据源获取 {sym} 的行情，可能代码有误或暂无数据；"
                           f"可先用搜索功能确认代码")
    else:
        try:
            name = resolve_symbol(sym)["name"]
        except Exception:
            pass
    al = list(dict.fromkeys([a.strip() for a in (aliases or []) if a.strip()]))
    if name and name != sym:
        al.insert(0, name)
    al = list(dict.fromkeys(al))  # 最终统一去重，防编码/重复传入
    from .launch_sets import retain_pool_reference
    retain_pool_reference(cfg)
    cfg["watchlist"].append({"symbol": sym, "aliases": al})
    _atomic_save_config(cfg)
    changelog.append_change(
        f"股票池新增 {sym}（{name}），新闻别名：{','.join(al) if al else '无'}",
        kind="watchlist", files="config.json", operator="user")
    log.info("股票池新增 %s（%s）", sym, name)
    return True, f"已添加 {sym}（{name}）到股票池，别名：{','.join(al) if al else '无'}"


def remove_symbol(symbol: str) -> tuple[bool, str]:
    sym = (symbol or "").strip().upper().replace("-", ".")
    cfg = load_config()
    before = len(cfg["watchlist"])
    hit = next((w for w in cfg["watchlist"] if w["symbol"].upper() == sym), None)
    from .launch_sets import SYMBOLS, retain_pool_reference
    used = [name for name, codes in (cfg.get("launch_sets") or {}).get(SYMBOLS, {}).items() if sym in codes]
    if used:
        return False, f"{sym} 仍在策略组合「{'、'.join(used)}」中，请先在组合管理取消勾选"
    retain_pool_reference(cfg)
    cfg["watchlist"] = [w for w in cfg["watchlist"] if w["symbol"].upper() != sym]
    if len(cfg["watchlist"]) == before:
        return False, f"{sym} 不在股票池中"
    _atomic_save_config(cfg)
    name = hit.get("aliases", [""])[0] if hit else ""
    changelog.append_change(f"股票池移除 {sym}（{name}）",
                            kind="watchlist", files="config.json", operator="user")
    return True, f"已从股票池移除 {sym}"


def find_stock(keyword: str, limit: int = 8) -> list[dict]:
    """搜索股票（供界面/CLI 调用）。"""
    return search_stocks(keyword, limit)


def set_active_model(model_id: str) -> tuple[bool, str]:
    """切换当前主预测模型（写 config.active_model）。

    v7：目标必须在模型池（内置或已安装第三方插件）且处于启用集；未启用模型不能
    直接设为主模型（请先在模型池勾选），避免配置与实际运行不一致。
    """
    from . import model_registry as registry
    from .launch_sets import resolve
    model_id = (model_id or "").strip().lower()
    cfg = load_config()
    cat = registry.catalog()
    if model_id not in cat:
        return False, (f"未知模型：{model_id}（不在模型池；第三方插件需放入 "
                       f"models_plugins 并重开启动器后才会出现）")
    name = cat[model_id].get("name", model_id)
    if model_id not in registry.enabled_ids(resolve(cfg)):
        return False, (f"【{name}】当前未启用：请先在『切换预测模型 / 模型池』勾选"
                       f"启用，再设为当前模型")
    old = cfg.get("active_model", "ensemble")
    old_name = cat.get(old, {}).get("name", old)
    if old == model_id:
        return True, f"当前已是【{name}】，无需切换"
    cfg["active_model"] = model_id
    _atomic_save_config(cfg)
    changelog.append_change(
        f"切换预测模型：{old_name} → {name}",
        kind="model", files="config.json", operator="user")
    return True, f"已切换当前预测模型为【{name}】，下次运行生效"
