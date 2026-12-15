"""全组合模式的数据快照和共享计算。主进程采集，进程池只做本地计算。"""
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timedelta
import logging
import multiprocessing as mp
import os
from time import perf_counter

from . import backtest, daily_best, datastore, model_registry, pipeline
from .safeio import frame_fingerprint

log = logging.getLogger(__name__)


@contextmanager
def local_pool(workers):
    # Windows spawn 会继承这些变量。每个工作进程使用一个数值库线程，避免 12×N 抢占。
    keys = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
    saved = {key: os.environ.get(key) for key in keys}
    try:
        os.environ.update(dict.fromkeys(keys, "1"))
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
            yield pool
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _probabilities(item):
    sym, cfg, btcfg, frame = item
    return sym, daily_best.compute_probabilities(sym, cfg, btcfg, local=frame)


def _choose_best(item):
    sym, frame, models, plugin_ids, start = item
    unused = [f"{mid}_{suffix}" for mid in plugin_ids if mid not in models for suffix in ("prob", "dir")]
    selected = frame.drop(columns=unused, errors="ignore")
    return sym, daily_best._assign_best(selected, models, start)


def _features(item):
    sym, frame, cfg, bm, ids = item
    try:
        return {"features": pipeline._symbol_features(sym, frame, cfg, bm, ids, compute_predictions=False)}
    except Exception as exc:
        return {"error": repr(exc)}


def weekly_for(weekly, watchlist):
    """从共享的逐股回测取本组结果，按本组标的重算汇总。"""
    symbols = weekly["symbols"]
    wanted = [w["symbol"].upper() for w in watchlist]
    if not symbols or wanted == list(symbols):
        return weekly
    import pandas as pd
    selected = {sym: symbols[sym] for sym in wanted if sym in symbols}
    details = [item["detail_df"].assign(symbol=sym) for sym, item in selected.items()
               if "detail_df" in item]
    return {**weekly, "symbols": selected,
            "pooled": backtest._pooled(pd.concat(details), weekly["btcfg"]) if details else {}}


def prepare(cfg, profiles, executor):
    """同一份配置的组合共享输入，返回公共数据和各自日度结果。"""
    start = perf_counter()
    from .factor_runtime import prepare as prepare_factors,selected as has_factors,SPEC
    used = {w["symbol"].upper() for p in profiles for w in p["watchlist"]}
    cfg = {**cfg, "watchlist": [w for w in cfg["watchlist"] if w["symbol"].upper() in used]}
    btcfg = {**backtest.DEFAULT_BTCFG, **cfg.get("backtest", {})}
    window = int(btcfg["years"] * 252) + 80
    lookback = cfg["lookback_days"]
    watch = list(dict.fromkeys(w["symbol"].upper() for w in cfg["watchlist"]))
    benchmark = cfg["benchmark"].upper()
    polite = cfg["network"].get("polite_sleep_sec", 0.8)
    klines, failed = {}, {}
    reference=list(SPEC['reference_symbols']) if any(has_factors(p) for p in profiles) else []
    for sym in dict.fromkeys([*watch, benchmark,*reference]):
        try:
            options={'cool_short_history':True} if sym not in watch and sym != benchmark else {}
            fetched = pipeline.get_daily_kline(sym, max(window, lookback, 800), polite, **options)
            klines[sym] = pipeline._full_kline_snapshot(sym, fetched)
        except Exception as exc:
            failed[sym] = repr(exc)
            log.warning("%s 本批日K不可用：%s", sym, exc)

    # All factor keys must describe the post-acquisition dataset, not yesterday's
    # store. Keep the exact per-profile runtime identity for downstream reports.
    prepared_profiles, daily = [], {}
    factor_runtime_by_profile={}
    for profile in profiles:
        name=profile['active_profile']
        try:
            prepared=prepare_factors(profile, raw=klines)
            prepared_profiles.append(prepared)
            source=(prepared.get('_launch_plan') or {}).get('profile',name)
            if prepared.get('_factor_runtime'):
                factor_runtime_by_profile[source]=dict(prepared['_factor_runtime'])
        except Exception as exc:
            daily[name]={'error':'本组因子准备失败：'+repr(exc)}
            log.exception('组合 %s 因子准备失败，已隔离本组',name)
    profiles=prepared_profiles
    if not profiles:
        return {'weekly':{'symbols':{},'pooled':{},'btcfg':{}},
                'weekly_by_factor':{},'weekly_enabled':bool(btcfg['enabled']),
                'factor_runtime_by_profile':{},'benchmark':None,'market_sent':{},
                'quotes':{},'symbols':{},'errors':[],'raw_records':[]},daily

    raw_records, errors = [], []

    def register(path, category, summary):
        raw_records.append((path, summary))

    frame = klines.get(benchmark)
    bm = pipeline._collect_benchmark(cfg, register, errors, snapshot=True,
                                     kline=None if frame is None else frame.tail(lookback).reset_index(drop=True))
    try:
        pool, stock_pool, market_sent, quotes = pipeline._collect_market_input(cfg, False, register)
    except Exception as exc:
        log.warning("大盘采集失败，使用本地快讯：%s", exc)
        errors.append(f"大盘采集失败: {exc!r}")
        pool = datastore.load_news("market", datetime.now() - timedelta(hours=cfg["news"]["lookback_hours"]), limit=200)
        stock_pool, market_sent, quotes = [], pipeline.aggregate_news(pool), {}
    ids = list(dict.fromkeys(mid for p in profiles for mid in model_registry.ids_for_scope(p, "enabled")))
    daily_ids = list(dict.fromkeys(mid for p in profiles for mid in p["enabled_models"]))
    symbols, work = {}, {}
    for w in cfg["watchlist"]:
        sym = w["symbol"].upper()
        if sym in symbols:
            continue
        if sym in failed:
            symbols[sym] = {"error": failed[sym]}
            continue
        rows = []
        try:
            info, frame, sent = pipeline._collect_symbol_input(
                w, cfg, pool, stock_pool, False, lambda p, c, s: rows.append((p, s)),
                df=klines[sym].tail(lookback).reset_index(drop=True))
            symbols[sym] = {"info": info, "sent": sent, "raw_records": rows}
            work[sym] = executor.submit(_features, (sym, frame, cfg, bm, ids))
        except Exception as exc:
            symbols[sym] = {"error": repr(exc)}
    log.info("全组合快照采集 %.1f 秒（日K %d，个股新闻 %d）", perf_counter() - start, len(klines), len(work))

    start = perf_counter()
    weekly = {"symbols": {}, "pooled": {}, "btcfg": {}}
    weekly_by_factor = {}
    weekly_errors = {}
    if btcfg["enabled"]:
        # 全组合只回测并集一次。仅同口径的常规批次沿用全局节流。
        comparable = all(p["enabled_models"] == profiles[0]["enabled_models"]
                         and p["watchlist"] == cfg["watchlist"]
                         and (p.get("_launch_plan") or {}).get("publish", True) for p in profiles)
        groups={}
        for profile in profiles:
            key = (profile.get('_factor_runtime') or {}).get('key', 'original8')
            groups.setdefault(key,[]).append(profile)
        for key,members in groups.items():
            # Share only the trading union that belongs to this factor snapshot.
            # Another original8 profile may contain assets outside a custom
            # factor's fixed reference universe.
            needed={w['symbol'].upper() for p in members for w in p['watchlist']}
            group_watch=[w for w in cfg['watchlist'] if w['symbol'].upper() in needed]
            try:
                result=backtest.backtest_all({**members[0],'watchlist':group_watch},
                    executor=executor,klines=klines,
                    weekly_throttle=comparable and btcfg.get('weekly_throttle',True),
                    progress=pipeline._bt_progress)
                weekly_by_factor[key]=result
                if not weekly['symbols'] and not weekly['btcfg']:weekly=result
            except Exception as exc:
                weekly_errors[key]=repr(exc)
                log.exception('因子快照 %s 周度回测失败，未借用其他快照',key)
    log.info("全组合共享周度研究回测 %.1f 秒", perf_counter() - start)

    start = perf_counter()
    fp = {"bars": {s: frame_fingerprint(klines[s].tail(window).reset_index(drop=True))
                   for s in watch if s in klines}, "model": cfg["model"], "backtest": btcfg}
    common = {}
    plugins = [mid for mid in daily_ids if mid not in daily_best.BUILTIN]

    def fresh(profile, settings):
        if has_factors(profile) and not profile.get('_factor_runtime'):
            profile=prepare_factors(profile,raw=klines)
        factor_key = (profile.get('_factor_runtime') or {}).get('key', 'original8')
        if btcfg['enabled'] and factor_key not in weekly_by_factor:
            raise ValueError('本组缺少相同因子快照的周度回测：'+factor_key
                             +'；'+weekly_errors.get(factor_key,'快照标识在本批期间改变'))
        name=(profile.get('_launch_plan') or {}).get('profile',profile['active_profile'])
        if profile.get('_factor_runtime'):
            factor_runtime_by_profile[name]=dict(profile['_factor_runtime'])
        members = [w["symbol"].upper() for w in profile["watchlist"]]
        missing = [sym for sym in members if sym not in klines]
        if missing:
            raise ValueError(f"缺少本批日K：{'、'.join(missing)}，保留本组合原有日度帧")
        pending = [sym for sym in members if (factor_key, sym) not in common]
        if pending:
            union_cfg = {**profile, "enabled_models": daily_ids}
            common.update({(factor_key,s): f for s,f in executor.map(_probabilities, [(s, union_cfg, settings, klines[s]) for s in pending])})
        selected = executor.map(_choose_best, [(w["symbol"], common[(factor_key, w["symbol"].upper())],
                                                profile["enabled_models"], plugins, int(settings["min_train"]))
                                               for w in profile["watchlist"]])
        return dict(selected)

    for profile in profiles:
        name = profile["active_profile"]
        try:
            factor_key=(profile.get('_factor_runtime') or {}).get('key','original8')
            if factor_key in weekly_errors:
                raise ValueError('本组周度回测失败：'+weekly_errors[factor_key])
            members = [w["symbol"].upper() for w in profile["watchlist"]]
            local_fp = {**fp, "bars": {s: fp["bars"][s] for s in members if s in fp["bars"]}}
            result = daily_best.sync_daily_best(profile, fresh_provider=fresh, klines=klines,
                                                input_fingerprint=local_fp, executor=executor)
            daily[name] = {key: result[key] for key in ("frames", "conf", "full", "seconds")}
        except Exception as exc:
            log.exception("组合 %s 日度 best 同步失败", name)
            daily[name] = {"error": repr(exc)}
    for sym, future in work.items():
        try:
            symbols[sym].update(future.result())
        except Exception as exc:
            symbols[sym]["error"] = repr(exc)
    log.info("全组合日度 best 与共享预测底稿 %.1f 秒（全量概率底稿 %d 只）",
             perf_counter() - start, len(common or {}))
    return {"weekly": weekly, "weekly_by_factor": weekly_by_factor,"weekly_errors":weekly_errors,"weekly_enabled":bool(btcfg['enabled']),
            "factor_runtime_by_profile":factor_runtime_by_profile,"benchmark": bm, "market_sent": market_sent, "quotes": quotes,
            "symbols": symbols, "errors": errors, "raw_records": raw_records}, daily
