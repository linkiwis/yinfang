"""因子定义层：ID → 元数据、作用域、可运行性。

只读索引，不改任何计算、不写业务数据。

判定口径：可执行名单来自固定r15公式与factor_zoo_runtime静态适配器，
本版53项＝原40项＋2026-11-17接入的13项C级候选。另2008项实测元数据来自
独立catalog；登记不等于已接执行器。RAW、AF和用户自定义说明没有公式时
明确拒绝运行，不执行文本、不补零。academic_bab、academic_hml、alpha101_004
以及含截面运算的alpha101_092/_030/_034、gtja191_091/_048需要当日多票截面，
单票路径必须拒绝，组合统一在33标的参考面板上计算。
"""
from __future__ import annotations

# 需要当日截面的因子：单票路径不可算
from .factor_candidate_runtime import CROSS_IDS
CROSS_SCOPE = {"academic_bab", "academic_hml", "alpha101_004",
               "alpha101_092", "alpha101_030", "alpha101_034",
               "gtja191_091", "gtja191_048"} | set(CROSS_IDS)

OLD_IDS = [f"OLD{i}" for i in range(1, 9)]

# out 里构造、但不在 r15 SPEC factors 列表内的可执行 ID
EXTRA_RUNNABLE = ("alpha101_004","finta_macd_hist")

RAW_IDS = (
    "ma5 ma10 ma20 ma60 dif dea macd_hist rsi k d j boll_up boll_mid boll_dn "
    "boll_pos atr vol_ratio hi_252 lo_252 vol_ma20"
).split()

ALPHA_IDS = [f"AF{i:03d}" for i in range(1, 21)]


def _spec() -> dict:
    from .factor_runtime import SPEC
    return SPEC


def runnable_ids() -> list[str]:
    """当前确有执行公式的因子 ID（统一由执行层 supported_ids 给出，去重保序）。"""
    from .factor_runtime import supported_ids
    return list(dict.fromkeys(supported_ids()))


def declared_ids() -> list[str]:
    """全部登记 ID（含不可运行的研究/占位项）。"""
    from .factor_catalog import factors
    return list(dict.fromkeys(runnable_ids() + RAW_IDS + ALPHA_IDS + list(factors())))


def is_runnable(fid: str) -> bool:
    return fid in set(runnable_ids())


def scope(fid: str) -> str:
    """stock = 单票时序可算；cross = 需当日多票截面。"""
    return "cross" if fid in CROSS_SCOPE else "stock"


def meta(fid: str) -> dict:
    """单个因子的元数据；未知 ID 抛 ValueError。"""
    spec = _spec()
    if fid in spec.get("factors", []):
        m = spec["meta"].get(fid, {})
        return {"id": fid,
                "name": m.get("name", fid),
                "family": m.get("theme", m.get("library", "价量")),
                "source": m.get("source", ""),
                "formula": m.get("formula", ""),
                "scope": scope(fid),
                "runnable": True,
                "status": "可运行研究"}
    if fid in OLD_IDS:
        i = OLD_IDS.index(fid)
        names = ["均线趋势", "MACD", "RSI(14)", "KDJ", "布林位置",
                 "动量(20/60日)", "量价配合", "52周位置"]
        return {"id": fid, "name": names[i],
                "family": "原8因子", "source": "backtest.factor_matrix",
                "formula": "见 backtest.factor_matrix",
                "scope": "stock", "runnable": True, "status": "正式"}
    if fid in EXTRA_RUNNABLE:
        from .factor_catalog import factors
        m=factors().get(fid,{})
        return {"id": fid, "name": fid, "family": "价量",
                "source": m.get('source',"factor_runtime.features"),
                "formula": ('最低价截面排名后取9日时序排名负值' if fid=='alpha101_004' else 'MACD柱/收盘价；沿用实测归一化定义'),
                "scope": scope(fid), "runnable": True, "status": "可运行研究"}
    if str(fid).startswith('USER_'):
        from .config import load_config
        from .user_factors import items, is_valid_row
        row = items(load_config()).get(fid)
        if not isinstance(row, dict):
            raise ValueError(f"未知因子 ID：{fid}")
        return {"id": fid, "name": row.get('name', fid), "family": "自定义",
                "source": "用户自定义", "formula": row.get('expr', ''),
                "scope": "stock", "runnable": is_valid_row(row),
                "status": "自定义可运行" if is_valid_row(row) else "自定义待补表达式"}
    if fid in RAW_IDS:
        return {"id": fid, "name": fid, "family": "原始指标",
                "source": "", "formula": "", "scope": "stock",
                "runnable": False, "status": "研究（无执行公式）"}
    if fid in ALPHA_IDS:
        return {"id": fid, "name": fid, "family": "候选价量/财务",
                "source": "", "formula": "", "scope": "stock",
                "runnable": False, "status": "研究（无执行公式）"}
    from .factor_catalog import factors
    m=factors().get(fid)
    if m:
        return {'id':fid,'name':m.get('name',fid),'family':m.get('category','未分类'),
                'source':m.get('source',''),'formula':m.get('formula',''),'scope':scope(fid),
                'runnable':is_runnable(fid),'status':'可运行研究' if is_runnable(fid) else '已检验·待执行适配'}
    raise ValueError(f"未知因子 ID：{fid}")


def check(fids, *, scope_ctx: str = "stock", limit: int = 30,cfg=None) -> dict:
    """组合编译校验。返回 {'ok', 'problems', 'count'}，不抛异常。

    problems 里每条形如 "未知:XXX" / "不可执行:XXX" / "单票不可算:XXX" / "超限:31>30"。
    """
    problems = []
    fids = list(dict.fromkeys(fids))
    if not fids:
        problems.append("空组合")
    runnable = set(runnable_ids())
    wid = str((cfg or {}).get("_workbench") or "")
    paused = set()
    if wid:
        from . import factor_silence
        paused = factor_silence.paused_ids(wid)
    from .factor_catalog import factors
    known=set(factors())|set(RAW_IDS)|set(ALPHA_IDS)|runnable|set(((cfg or {}).get('factor_pool') or {}).get('custom_factors',{}))
    for f in fids:
        if f not in known:
            problems.append(f"未知:{f}")
            continue
        if f in paused:
            problems.append(f"静默:{f}")
            continue
        if f not in runnable:
            if str(f).startswith('USER_'):
                from .user_factors import is_valid_row
                if is_valid_row(((cfg or {}).get('factor_pool') or {}).get('custom_factors',{}).get(f)):
                    continue
            problems.append(f"不可执行:{f}")
            continue
        if scope_ctx == "stock" and scope(f) == "cross":
            problems.append(f"单票不可算:{f}")
    if limit and len(fids) > limit:
        problems.append(f"超限:{len(fids)}>{limit}")
    return {"ok": not problems, "problems": problems, "count": len(fids)}
