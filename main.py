# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Yinfang Authors
#
# 本文件属于「因坊」，以 GNU AGPL v3.0 或更新版本发布，全文见项目根目录 LICENSE。
"""美股交易预测分析软件 - 命令行入口。

用法：
  python main.py once              立即执行一次完整扫描分析（含模型可信度回测）
  python main.py refresh           按缺口更新收盘日线和快讯（--force-data 重试尚未补齐的数据）
  python main.py analyze SYM       只分析单只股票（不必在股票池中），加 --add 同时加入股票池
  python main.py search KEYWORD    按代码/中文名/拼音搜索美股
  python main.py add SYM [别名..]  把股票加入股票池（自动校验行情可取、解析中文名）
  python main.py remove SYM        从股票池移除
  python main.py note "改动说明"    为本次源码/配置改动补写变更摘要（写入 CHANGELOG）
  python main.py backtest          只做 walk-forward 回测，生成成功率日期曲线报告
  python main.py schedule          常驻运行，按 config.json 的 schedule.times 定时执行
  python main.py list              查看股票池与历史报告
  python main.py clean             按 retention_days 清理过期报告与原始数据
  python main.py combo-live --pack ID [--start latest|YYYY-MM-DD] [--refresh]
                                   组合实盘前向模拟（不接券商；刷新用 --refresh）
  python main.py test              运行 tests/ 下全部自动化测试（标准库 unittest，离线）
"""
from __future__ import annotations

import argparse
import logging
import random
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

from us_stock_predictor.config import (LOGS_DIR, RAW_DIR, REPORTS_DIR, ROOT_DIR,
                                       load_config, MANIFEST_CSV)
from us_stock_predictor.charting import plot_backtest_panel, plot_pooled_backtest
from us_stock_predictor.backtest import backtest_all
from us_stock_predictor.backtest_report import (render_backtest_html,
                                                render_backtest_markdown)
from us_stock_predictor.manifest import ManifestRecorder
from us_stock_predictor.http_client import polite_access
from us_stock_predictor.pipeline import run_pipeline, run_single
from us_stock_predictor.scheduler import run_forever
from us_stock_predictor import watchlist as wl
from us_stock_predictor import changelog
from us_stock_predictor.data_feed import search_stocks


def setup_logging() -> Path:
    log_p = LOGS_DIR / f"us_predictor_{datetime.now().strftime('%Y%m%d')}.log"
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers.clear()
    fh = logging.FileHandler(log_p, encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    root.addHandler(fh)
    root.addHandler(sh)
    return log_p


def _parse_pick(s: str | None) -> dict:
    """解析 "AAPL=rule,MSFT=momentum" 为 {AAPL: rule, ...}。"""
    out: dict = {}
    if not s:
        return out
    for part in s.split(","):
        part = part.strip()
        if "=" in part:
            k, v = part.split("=", 1)
            out[k.strip().upper().replace("-", ".")] = v.strip().lower()
    return out


def job_once(cfg, mode: str = "all", override_model: str | None = None,
             custom_pick: dict | None = None, scope: str = "enabled",
             force_weekly: bool = False, launch_set: str | None = None) -> dict:
    from us_stock_predictor import launch_sets
    cfg = launch_sets.resolve(cfg, launch_set)
    if mode == "custom":
        extra = set(custom_pick or {}) - set(cfg["_launch_plan"]["symbols"])
        if extra:
            raise ValueError("自选标的不在本策略组合：" + "、".join(sorted(extra)))
    if scope == "enabled":
        requested = ([override_model] if mode == "single" and override_model else
                     list((custom_pick or {}).values()) if mode == "custom" else [])
        invalid = set(requested) - set(cfg["enabled_models"])
        if invalid:
            raise ValueError("指定模型未加入本次启动集：" + "、".join(sorted(invalid)))
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    recorder = ManifestRecorder(run_id)
    log_p = setup_logging()
    logging.info("=" * 60)
    logging.info("开始运行批次 %s，股票池 %d 只，模式 %s", run_id, len(cfg["watchlist"]), mode)
    try:
        current_only = ((mode == "all" and scope == "enabled")
                        or bool(cfg.get("launch_sets")) or not cfg["_launch_plan"]["publish"])
        out = run_pipeline(cfg, recorder, mode=mode, override_model=override_model,
                           custom_pick=custom_pick, scope=scope,
                           force_weekly=force_weekly, current_only=current_only, run_id=run_id)
    finally:
        # 日志文件也登记进清单
        if log_p.exists():
            recorder.register(log_p, "log", "本次运行日志")
        recorder.flush()
    logging.info("批次完成：%s", out["html_path"])
    return out


def job_all_profiles(cfg) -> dict:
    """各组合并行积累，实盘图按输入复用，文件清单由主进程合并提交。"""
    import multiprocessing as _mp_m
    from concurrent.futures import as_completed
    from contextlib import ExitStack
    from copy import deepcopy
    from tempfile import TemporaryDirectory
    from us_stock_predictor import model_pool as _mp
    from us_stock_predictor import batch_compute
    from us_stock_predictor import launch_sets
    from us_stock_predictor.pipeline import _all_profiles_worker
    log_p = setup_logging()
    orig_cur, profs = _mp.list_profiles()
    logging.info("=" * 60)
    logging.info("全策略组合积累模式（多核并行）：共 %d 个策略组合 %s", len(profs), profs)
    # 每个 worker 拿到独立配置。全组合运行不需要切换用户当前组合。
    base_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    # 主 worker：模型数最多的组合（其预测覆盖全部模型、record 最完整），由它写共享
    # 跟踪/信用/仓控文件，其余组合只读，避免并行写竞争与丢失更新
    base_cfg = load_config()
    resolved, outs = {}, {}
    dir_map = {prof: f"{base_ts}_{idx:02d}" for idx, prof in enumerate(profs, 1)}
    for prof in profs:
        try:
            resolved[prof] = launch_sets.resolve({**base_cfg, "active_profile": prof,
                                                  "enabled_models": base_cfg["profiles"][prof]})
        except ValueError as exc:
            outs[prof] = {"error": str(exc), "run_id": dir_map[prof]}
            logging.warning("组合「%s」配置无效：%s", prof, exc)
    if not resolved:
        return outs
    eligible = [prof for prof in resolved if resolved[prof]["_launch_plan"]["publish"]]
    main_worker = max(eligible, key=lambda p: len(resolved[p]["enabled_models"]), default=None)
    logging.info("共享跟踪主 worker：%s（%d 个模型，其余组合只读不写共享文件）",
                 main_worker or "无", len(resolved[main_worker]["enabled_models"]) if main_worker else 0)
    tasks = []
    for prof in resolved:
        pcfg = deepcopy(resolved[prof])
        tasks.append((pcfg, dir_map[prof], prof, dir_map, prof == main_worker))
    try:
        nw = int((base_cfg.get("performance") or {}).get("all_profiles_workers", 12))
    except (ValueError, TypeError):
        nw = 12
    nw = max(1, min(12, nw, _mp_m.cpu_count()))
    logging.info("全组合本地计算池上限：%d（按股计算及按组渲染，子进程单数值线程）", nw)
    records = {}
    with ExitStack() as stack:
        cache_dir = None
        try:
            cache_base = ROOT_DIR / ".preview"
            cache_base.mkdir(exist_ok=True)
            if cache_base.resolve().parent != ROOT_DIR.resolve():
                raise OSError("临时曲线目录不在项目根目录")
            cache_dir = Path(stack.enter_context(TemporaryDirectory(
                prefix="live-", dir=cache_base.resolve(), ignore_cleanup_errors=True)))
        except OSError as exc:
            logging.warning("曲线缓存不可用，按组合出图：%s", exc)
        try:
            with batch_compute.local_pool(nw) as ex:
                signal_configs = {prof: launch_sets.signal_config(pcfg) for prof, pcfg in resolved.items()}
                common, daily = batch_compute.prepare(base_cfg, list(signal_configs.values()), ex)
                futures = {}
                for task in tasks:
                    pcfg, _, prof, *_ = task
                    try:
                        prepared = {**common, "daily": daily[signal_configs[prof]["active_profile"]]}
                        daily_result=prepared['daily']
                        if isinstance(daily_result,dict) and daily_result.get('error'):
                            raise ValueError(daily_result['error'])
                        from us_stock_predictor.factor_runtime import selected as has_factors
                        factor_key='original8'
                        if has_factors(pcfg):
                            runtime=common.get('factor_runtime_by_profile',{}).get(prof)
                            if not runtime:
                                raise ValueError('本组缺少与共享行情对应的因子快照：'+prof)
                            pcfg['_factor_runtime']=dict(runtime)
                            factor_key=runtime['key']
                        if "weekly" in common:
                            if common.get('weekly_enabled',base_cfg.get('backtest',{}).get('enabled',True)):
                                by_factor=common.get('weekly_by_factor',{})
                                if factor_key not in by_factor:
                                    raise ValueError('本组缺少相同因子快照的周度回测：'+factor_key)
                                weekly=by_factor[factor_key]
                            else:
                                weekly=common['weekly']
                            prepared["weekly"] = batch_compute.weekly_for(weekly, pcfg["watchlist"])
                    except Exception as exc:
                        outs[prof]={'error':str(exc),'run_id':dir_map[prof]}
                        logging.exception('组合「%s」共享输入不匹配，已隔离本组',prof)
                        continue
                    futures[ex.submit(_all_profiles_worker, (*task, cache_dir, prepared))] = prof
                for future in as_completed(futures):
                    prof = futures[future]
                    try:
                        _, out, recs = future.result()
                    except Exception as exc:
                        logging.exception("无法收取组合「%s」的运行结果", prof)
                        out, recs = {"error": repr(exc), "run_id": dir_map[prof]}, []
                    outs[prof], records[prof] = out, recs
                    for warning in out.get("performance_warnings", ()):
                        logging.warning("组合「%s」%s", prof, warning)
                    chart = out.get("live_chart_stats") or {}
                    logging.info("全组合进度 %d/%d，组合「%s」%s，实盘图新绘 %d／复用 %d",
                                 len(outs), len(tasks), prof, "失败" if out.get("error") else "已生成",
                                 chart.get("drawn", 0), chart.get("reused", 0))
                    sizing = out.get("sizing_stats") or {}
                    if sizing:
                        logging.info("组合「%s」仓控结算%s，耗时 %.2f 秒", prof,
                                     "复用" if sizing["hit"] else "重算", sizing["seconds"])
        finally:
            if outs:
                combined = ManifestRecorder(base_ts)
                for prof in profs:
                    if prof not in records:
                        continue
                    combined.records.extend(records[prof])
                    if log_p.exists():
                        combined.register(log_p, "log", "全组合积累日志", run_id=dir_map[prof])
                from us_stock_predictor.performance_report import ensure_batch_performance_routes
                try:
                    routes = ensure_batch_performance_routes(ROOT_DIR / "reports", dir_map)
                    for prof, path, previous in routes:
                        combined.register(path, "report", "模型表现缺页入口", run_id=dir_map[prof])
                    for prof, previous in {prof: previous for prof, _, previous in routes}.items():
                        logging.warning("组合「%s」模型表现页未完整生成，%s", prof,
                                        f"回退到 {previous.name}" if previous else "暂无历史完整报告")
                except OSError:
                    logging.exception("模型表现缺页入口写入失败")
                tick = time.perf_counter()
                logging.info("合并写入 %d 个组合的文件清单", len(outs))
                combined.flush()
                logging.info("文件清单写入完成，耗时 %.1f 秒", time.perf_counter() - tick)
    logging.info("全组合积累结束，运行组合「%s」保持原选择", orig_cur)
    # 子进程已跳过共享 latest（避免并行写竞争），主进程统一写入口、指向原组合批次
    from us_stock_predictor.pipeline import write_latest_entry
    _entry_rid = dir_map.get(orig_cur)
    if _entry_rid and not outs.get(orig_cur, {"error": True}).get("error"):
        write_latest_entry(_entry_rid, "report.html")
    # 二次基金预测：子进程已各自更新基金 nav+回测，主进程统一渲染基金报告（避免并行写竞争）
    if any("kelly_conf5" in resolved[p]["_launch_plan"]["sizing"]
           and p in outs and not outs[p].get("error") for p in eligible):
        try:
            from us_stock_predictor import fund_service as _FSVC
            _FSVC.render_existing(cfg)
        except Exception:
            logging.exception("基金报告渲染失败（不影响主流程）")
    return {prof: outs[prof] for prof in profs if prof in outs}


def job_single(cfg, symbol: str, aliases=None) -> dict:
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    recorder = ManifestRecorder(run_id)
    log_p = setup_logging()
    logging.info("=" * 60)
    logging.info("开始单股分析 %s（批次 %s）", symbol, run_id)
    try:
        out = run_single(cfg, recorder, symbol, aliases, run_id=run_id)
    finally:
        if log_p.exists():
            recorder.register(log_p, "log", "本次单股分析日志")
        recorder.flush()
    logging.info("单股批次完成：%s", out["html_path"])
    return out


@polite_access()
def cmd_refresh(cfg, *, force: bool = False) -> None:
    """按缺口补齐收盘日线与新闻，手动请求统一直连限速。"""
    setup_logging()
    from us_stock_predictor import datastore, sector_rotation
    from us_stock_predictor.data_feed import _load_symbol_cache, FALLBACK_NAMES, refresh_daily_kline
    from us_stock_predictor.http_client import network_pause_active
    from us_stock_predictor.news_feed import fetch_market_pool, fetch_stock_english_pool, EN_NAMES
    from us_stock_predictor.pipeline import gather_symbol_news

    net, ncfg = cfg["network"], cfg["news"]
    polite = net.get("polite_sleep_sec", 0.8)
    lookback = max(int(cfg.get("lookback_days", 260)), 800)
    minimum_dates = (cfg.get("data_quality") or {}).get("min_valid_date") or {}
    watch = {}
    for w in cfg["watchlist"]:
        watch.setdefault(str(w["symbol"]).upper(), []).extend(w.get("aliases", []))
    syms = list(dict.fromkeys([*watch, str(cfg["benchmark"]).upper()]))
    logging.info("开始主动联网刷新数据仓，共 %d 只标的（%s）", len(syms), "强制补拉" if force else "按缺口补齐")
    batch_every = max(int(net.get("batch_pause_every", 4)), 1)
    bmin, bmax = float(net.get("batch_pause_min", 4.0)), float(net.get("batch_pause_max", 10.0))
    pmin, pmax = float(net.get("phase_pause_min", 5.0)), float(net.get("phase_pause_max", 12.0))
    attempted = 0

    def pace_kline():
        nonlocal attempted
        if network_pause_active():
            return
        # 只有下一只确实要联网才暂停。连续联网标的仍按原间隔分批。
        if attempted and attempted % batch_every == 0:
            wait = random.uniform(bmin, bmax)
            logging.info("批次分散：%.1f 秒后继续（已进入在线补拉 %d 只）", wait, attempted)
            time.sleep(wait)
        attempted += 1

    start = time.perf_counter()
    rows, fails = [], []
    expected = datastore.latest_closed_trading_day()
    for sym in syms:
        try:
            df = refresh_daily_kline(sym, lookback, force=force, before_fetch=pace_kline,
                                     min_valid_date=minimum_dates.get(sym))
            last = df.date.max().date()
            target = df.attrs.get("expected_date", expected)
            expected = max(expected, target)
            rows.append((sym, last, len(df), df.attrs.get("source", "?"), last >= target, df["close"].iloc[-1]))
            logging.info("%s 日K截至 %s（应为 %s），%s，返回 %d 根", sym, last, target,
                         "已到最新" if last >= target else "数据滞后", len(df))
        except Exception as exc:
            fails.append((sym, repr(exc)[:140]))
            logging.warning("刷新 %s 失败：%r", sym, exc)
    logging.info("日K阶段 %.1f 秒，进入在线补拉 %d/%d 只", time.perf_counter() - start, attempted, len(syms))

    try:
        sector_status = sector_rotation.refresh_sectors(cfg, expected, before_fetch=pace_kline)
    except Exception:
        logging.exception("板块行情刷新异常，继续现有刷新流程")
        sector_status = "板块行情未完成（详情见日志）"

    if attempted and not network_pause_active():
        wait = random.uniform(pmin, pmax)
        logging.info("行情批次完成，%.1f 秒后开始快讯", wait)
        time.sleep(wait)

    start = time.perf_counter()
    lb = ncfg.get("lookback_hours", 72)
    ttl = float(ncfg.get("cache_ttl_hours", 6))
    cooldown = float(ncfg.get("retry_cooldown_hours", 3))
    min_news = ncfg.get("news_min_count", 3)
    # 手动查看大盘时用较短的复用窗，个股仍按配置的有效期和冷却规则补拉。
    market_ttl = min(ttl, 0.25)
    if not network_pause_active() and (force or datastore.news_should_fetch("market", market_ttl, 20, lb, min(cooldown, 0.25))):
        try:
            pool = fetch_market_pool(sina_pages=2, lookback_hours=lb, polite_sleep=polite,
                                     force=force, ttl_hours=market_ttl)
        except Exception as exc:
            logging.warning("大盘快讯刷新失败，读取本地快讯：%r", exc)
            pool = datastore.load_news("market", datetime.now() - timedelta(hours=lb), limit=200)
        finally:
            datastore.mark_news_attempt("market")
    else:
        pool = datastore.load_news("market", datetime.now() - timedelta(hours=lb), limit=200)
        logging.info("大盘快讯沿用本地缓存，共 %d 条", len(pool))
    logging.info("大盘新闻阶段 %.1f 秒", time.perf_counter() - start)

    start = time.perf_counter()
    todo = [] if network_pause_active() else [sym for sym in watch
                                             if force or datastore.news_should_fetch(sym, ttl, min_news, lb, cooldown)]
    stock_pool = []
    if todo and (force or datastore.enpool_fetch_due(cooldown)):
        try:
            stock_pool = fetch_stock_english_pool(lookback_hours=lb)
        except Exception as exc:
            logging.warning("英文个股新闻池刷新失败：%r", exc)
        finally:
            datastore.mark_news_attempt("_enpool")
    n_news = 0
    names = _load_symbol_cache() if todo else {}
    for sym in todo:
        try:
            name = (names.get(sym) or {}).get("name") or FALLBACK_NAMES.get(sym, sym)
            keywords = list(dict.fromkeys([name, *watch[sym]]))
            n_news += len(gather_symbol_news(sym, keywords, [sym] + EN_NAMES.get(sym, []),
                                             ncfg, polite, pool, stock_pool, force))
        except Exception as exc:
            logging.warning("刷新个股新闻失败 %s: %r", sym, exc)
    logging.info("个股新闻阶段 %.1f 秒，检查补拉 %d 只，沿用缓存 %d 只，本次合计 %d 条",
                 time.perf_counter() - start, len(todo), len(watch) - len(todo), n_news)
    ManifestRecorder("refresh").flush()

    ready = sum(row[4] for row in rows)
    stale = len(rows) - ready
    print("\n" + "=" * 64)
    for sym, last, count, source, is_fresh, close in rows:
        status = "最新" if is_fresh else "数据滞后"
        print(f"  {sym:<7} {status} 截至 {last}  日K {count:>4} 根  [{source}]  收盘 {close:g}")
    for sym, message in fails:
        print(f"  {sym:<7} 失败：{message}")
    # 单行纯标记，供启动器弹窗解析。
    cache_hint = "，滞后标的保留原有日线" if stale else ""
    print(f"REFRESH_DONE=数据检查完成：最新{ready}只/滞后{stale}只/失败{len(fails)}只，"
          f"应有交易日{expected}，快讯池{len(pool)}条{cache_hint}。{sector_status}")
    print("=" * 64)


def _offline_capability():
    """无能力分快照时，直接从本地回测缓存(data/backtest)离线构建，不联网。"""
    import glob, json
    import pandas as pd
    from us_stock_predictor.config import DATA_DIR
    from us_stock_predictor import credit_score
    from us_stock_predictor.backtest import _pooled, DEFAULT_BTCFG
    frames, syms = [], {}
    for jp in glob.glob(str(DATA_DIR / "backtest" / "*_bt.json")):
        try:
            st = json.loads(open(jp, encoding="utf-8").read())
            det = pd.read_csv(jp[:-5] + ".csv", encoding="utf-8-sig")
            st["detail_df"] = det
            syms[st["symbol"]] = st
            frames.append(det.assign(symbol=st["symbol"]))
        except Exception:
            continue
    if not frames:
        return {}
    pooled = _pooled(pd.concat(frames), DEFAULT_BTCFG)
    return credit_score.build_capability({"symbols": syms, "pooled": pooled})


def cmd_credit(cfg) -> None:
    """查看/按间隔重算各模型信用分（v7.0 双成分：能力分+实盘分合成）。"""
    from us_stock_predictor import live_tracker, credit_score
    from us_stock_predictor.model_registry import catalog_order
    summ = live_tracker.build_summary()
    cap = credit_score.load_capability()
    if not cap:
        cap = _offline_capability()
        if cap:
            try:
                credit_score.save_capability(cap)
            except Exception:
                pass
    scores, hist, updated = credit_score.maybe_score(cfg, summ, None, capability=cap)
    print(f"模型信用分（双成分合成；已写入历史快照：{'是' if updated else '距上次不足间隔，未重评'}）")
    print("-" * 78)
    print(f"{'模型':<10}{'信用分':>7}{'能力分':>7}{'实盘分':>7}{'实盘权重':>8}{'等级':>16}{'已验证':>7}")
    for mid in catalog_order():
        s = scores.get(mid) or {}
        c = cap.get(mid) or {}
        capv = s.get("capability", c.get("score"))
        livev = s.get("live")
        total = s.get("score", c.get("score"))
        w = s.get("live_weight", 0.0) or 0.0
        def _f(v):
            return f"{v:.0f}" if isinstance(v, (int, float)) else "—"
        print(f"{mid:<10}{_f(total):>7}{_f(capv):>7}{_f(livev):>7}{w*100:>7.0f}%"
              f"{s.get('level', '积累中' if capv is None else '待实盘'):>16}"
              f"{s.get('n_verified', 0):>7}")
    print("-" * 78)
    print(f"历史快照 {len(hist)} 条：data/credit/credit_history.csv；能力分快照：data/credit/capability.json")
    print("说明：能力分=walk-forward样本外命中率(相对无脑做多基准)+校准微调；实盘分=已兑现预测；"
          "实盘样本越多权重越高，冷启动时信用分=能力分。")


def cmd_rebuild_credit(cfg) -> None:
    """从 predict_log 按交易日回放、重建信用分历史（判定规则变更或历史损坏后使用）。

    固化为正式入口、替代临时脚本：口径与 maybe_score 一致（无未来函数、能力先验用
    当前 capability 快照）。同时从回测缓存读 pooled，连 base_rate 展示列一并无损恢复；
    回测不可用时 base_rate 留空，但不影响任何 score（score 本就不依赖 base_rate）。
    """
    from us_stock_predictor import credit_score, datastore
    from us_stock_predictor.backtest import backtest_all
    try:
        capability = credit_score.load_capability()
    except Exception:
        capability = None
    pooled = None
    try:
        _bt = backtest_all(cfg, force=False)  # 走缓存、不强制重算
        pooled = _bt.get("pooled") if _bt else None
    except Exception as _be:
        print(f"回测 pooled 读取失败（base_rate 将留空，不影响 score）：{_be}")
    as_of = datastore.data_as_of() or None
    hist, days = credit_score.rebuild_history_from_log(
        cfg, capability=capability, bt_pooled=pooled, as_of=as_of)
    print(f"已按交易日回放重建信用分历史：{len(days)} 个交易日，{len(hist)} 行")
    print(f"截止 {as_of}；输出 {credit_score.HISTORY_CSV}")
    if pooled and pooled.get("base_up_rate") is not None:
        print(f"base_rate 展示列已补齐（{round(pooled['base_up_rate'], 3)}），重建完全无损。")
    else:
        print("提示：score 不依赖 base_rate；本次 base_rate 列留空（回测 pooled 不可用）。")


def cmd_search(keyword: str) -> None:
    rows = search_stocks(keyword, 10)
    if not rows:
        print(f"未搜索到与“{keyword}”相关的美股标的，可换代码/中文名/英文全称重试。")
        return
    print(f"搜索“{keyword}”结果（代码 / 名称 / 交易所 / 数据源）：")
    for r in rows:
        print(f"  {r['symbol']:<8}{r['name']:<16}{r['exchange']:<12}{r['source']}")


def _refresh_manifest() -> None:
    """股票池/备注类操作后刷新清单与变更检测。"""
    ManifestRecorder(datetime.now().strftime("%Y%m%d_%H%M%S")).flush()


def cmd_add(symbol: str, aliases: list[str]) -> bool:
    ok, msg = wl.add_symbol(symbol, aliases)
    print(msg)
    if ok:
        _refresh_manifest()
    return ok


def cmd_remove(symbol: str) -> bool:
    ok, msg = wl.remove_symbol(symbol)
    print(msg)
    if ok:
        _refresh_manifest()
    return ok


def cmd_note(text: str) -> None:
    if not text.strip():
        print("用法：python main.py note \"本次改动说明\"")
        return
    # 自动附带当前相对清单的源码改动文件列表
    from us_stock_predictor.manifest import _codebase_records
    import pandas as pd
    files = ""
    if MANIFEST_CSV.exists():
        old = pd.read_csv(MANIFEST_CSV, encoding="utf-8-sig")
        old = old[old["run_id"] == "CODEBASE"]
        sha = dict(zip(old["rel_path"], old["sha256_12"])) if len(old) else {}
        diff = changelog.detect_code_changes(sha, _codebase_records())
        files = ";".join(diff["added"] + diff["changed"] + diff["removed"])
    changelog.append_change(text, kind="manual", files=files, operator="user")
    _refresh_manifest()
    print("已记录变更说明：", text)


def cmd_test(pattern: str = "test_*.py") -> int:
    """发现并运行 tests/ 下全部 unittest（标准库；离线合成数据，不写真实 data）。"""
    import unittest
    root = Path(__file__).parent
    suite = unittest.TestLoader().discover(str(root / "tests"),
                                          pattern=pattern)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


def print_summary(out: dict) -> None:
    # 失败组合：worker 只返回 error dict，单独打印，不访问其它字段，避免 KeyError 中断后续组合
    if not isinstance(out, dict) or out.get("error"):
        print("\n" + "=" * 72)
        print(f"批次 {out.get('run_id', '?') if isinstance(out, dict) else '?'} 失败："
              f"{out.get('error', '未知错误') if isinstance(out, dict) else out}")
        print("该策略组合本次未产出完整报告（可用本地缓存，重跑全策略组合即可补齐）。")
        print("=" * 72)
        return
    print("\n" + "=" * 72)
    print(f"批次 {out['run_id']} 完成｜大盘情绪：{out['market_sent'].get('label')} "
          f"{out['market_sent'].get('score', 0):+.0f}")
    print("-" * 72)
    print(f"{'代码':<7}{'名称':<10}{'评级':<8}{'综合':>6}{'技术':>7}{'情绪':>7}"
          f"{'目标价':>10}{'止损':>9}{'盈亏比':>7}")
    for r in sorted(out["results"], key=lambda x: -(x["prediction"]["total_score"] or 0)):
        p = r["prediction"]
        if p.get("prediction_status") == "no_signal":
            print(f"{r['symbol']:<7}{r['name']:<10} 无有效信号")
            continue
        print(f"{r['symbol']:<7}{r['name']:<10}{p['rating']:<8}"
              f"{p['total_score']:>6.1f}{p['tech_score']:>7.1f}{p['sentiment_score']:>7.1f}"
              f"{p['target_price']:>10.2f}{p['stop_price']:>9.2f}"
              f"{(str(p['risk_reward']) if p['risk_reward'] else '—'):>7}")
    if out["errors"]:
        print("\n过程告警/失败：")
        for e in out["errors"]:
            print(" -", e)
    pool = (out.get("bt_all") or {}).get("pooled") or {}
    if pool:
        print("-" * 72)
        print(f"模型可信度：{pool.get('credibility_level')} ｜ "
              f"规则命中 {pool.get('rule_hit_rate',0)*100:.1f}% ｜ "
              f"ML 命中 {pool.get('ml_hit_rate',0)*100:.1f}% ｜ "
              f"无脑做多 {pool.get('base_up_rate',0)*100:.1f}% ｜ "
              f"{pool.get('n_points',0)} 个样本外检验点")
        if out.get("bt_html_path"):
            print("可信度/成功率曲线报告：", out["bt_html_path"])
    print("-" * 72)
    print("HTML 报告：", out["html_path"])
    print(f"REPORT_PATH={out['html_path']}")  # 纯 ASCII 标记，供启动器稳定解析
    print("MD   报告：", out["md_path"])
    print("文件清单：MANIFEST.md / manifest.csv（项目根目录）")
    print("=" * 72)


def cmd_backtest(cfg, force: bool) -> None:
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = REPORTS_DIR / f"bt_{run_id}"
    out_dir.mkdir(parents=True, exist_ok=True)
    recorder = ManifestRecorder(run_id)
    setup_logging()
    logging.info("开始独立回测批次 %s（force=%s）", run_id, force)
    bt_all = backtest_all(cfg, force=force,
                          progress=lambda s, r, k, n: logging.info(
                              "回测进度 %d/%d：%s 规则 %.1f%% / ML %.1f%% / %s", k, n, s,
                              r["rule_hit_rate"] * 100, r["ml_hit_rate"] * 100,
                              r["credibility"]["level"]))
    for sym, bt in bt_all["symbols"].items():
        if "error" in bt:
            print(f"{sym} 回测失败：{bt['error']}")
            continue
        p = out_dir / f"{sym}_bt.png"
        plot_backtest_panel(bt, p)
        recorder.register(p, "chart", f"{sym} 回测成功率日期曲线与分档收益图")
    pp = out_dir / "pooled_bt.png"
    plot_pooled_backtest(bt_all["pooled"], bt_all["symbols"], pp)
    recorder.register(pp, "chart", "全池滚动成功率曲线与各股命中率对比")
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    hp = out_dir / "backtest.html"
    hp.write_text(render_backtest_html(bt_all, generated_at), encoding="utf-8")
    recorder.register(hp, "report", "模型可信度检验报告 HTML")
    mp = out_dir / "backtest.md"
    mp.write_text(render_backtest_markdown(bt_all, generated_at), encoding="utf-8")
    recorder.register(mp, "report", "模型可信度检验报告 MD")
    recorder.flush()
    (REPORTS_DIR / "latest_backtest.html").write_text(
        f"<!DOCTYPE html><meta charset='utf-8'><meta http-equiv='refresh' "
        f"content=\"0;url=./bt_{run_id}/backtest.html\">", encoding="utf-8")
    pool = bt_all["pooled"]
    print("\n" + "=" * 72)
    print(f"回测完成 {run_id}｜整体可信度：{pool.get('credibility_level')}")
    print(f"规则命中率 {pool.get('rule_hit_rate',0)*100:.1f}%（下界 "
          f"{pool.get('rule_lo',0)*100:.1f}%）｜ ML 命中率 "
          f"{pool.get('ml_hit_rate',0)*100:.1f}% ｜ 无脑做多胜率 "
          f"{pool.get('base_up_rate',0)*100:.1f}% ｜ 样本点 {pool.get('n_points')}")
    for sym, bt in bt_all["symbols"].items():
        if "error" not in bt:
            print(f"  {sym:<6} 可信度 {bt['credibility']['level']:<4} "
                  f"规则 {bt['rule_hit_rate']*100:5.1f}%  ML "
                  f"{bt['ml_hit_rate']*100:5.1f}%  当下ML20日概率 "
                  f"{bt['latest_ml_prob'].get(20, bt['latest_ml_prob'].get('20'))*100:.0f}%")
    print("报告：", hp)
    print("=" * 72)


def cmd_retrain(cfg, which="all", sym_args=None, seed=None) -> None:
    """强制重置并重新训练两个需要学习的模型（逻辑回归/神经网络），刷新样本外测试跑分，
    结果落盘 data/ml/train_state.json（训练集区间/样本数、样本外测试点数、命中率、logloss/brier、重训次数/耗时/超参）。"""
    import json as _json
    from us_stock_predictor.config import DATA_DIR
    from us_stock_predictor.backtest import backtest_symbol, DEFAULT_BTCFG
    setup_logging()
    which = (which or "all").lower()
    if which not in ("all", "logreg", "nn"):
        print("--model 只能取 all / logreg / nn"); return
    mids = ["logreg", "nn"] if which == "all" else [which]
    btcfg = dict(DEFAULT_BTCFG)
    btcfg.update(cfg.get("backtest", {}))
    if seed is not None:
        btcfg["nn_seed"] = int(seed)
    mcfg = cfg["model"]
    polite = cfg["network"].get("polite_sleep_sec", 0.4)

    want = [str(a).upper().replace("-", ".") for a in (sym_args or [])]
    if want:
        wmap = {w["symbol"].upper(): w for w in cfg["watchlist"]}
        wlist = [wmap[x] for x in want if x in wmap]
        miss = [x for x in want if x not in wmap]
        if miss:
            print("提示：以下不在股票池，已跳过：", ", ".join(miss))
    else:
        wlist = cfg["watchlist"]

    ml_dir = DATA_DIR / "ml"
    ml_dir.mkdir(parents=True, exist_ok=True)
    state_path = ml_dir / "train_state.json"
    state = {}
    if state_path.exists():
        try:
            state = _json.loads(state_path.read_text(encoding="utf-8"))
        except Exception:
            state = {}
    state.setdefault("symbols", {})

    print("=" * 72)
    print(f"开始重训/重置跑分：模型={which}，股票 {len(wlist)} 只，NN种子={btcfg['nn_seed']}")
    print("walk-forward 滚动重训（强制忽略缓存）；检验点序列即样本外测试集，近60检验点为独立近期测试。")
    t0 = datetime.now()
    for w in wlist:
        sym = w["symbol"].upper()
        name = w.get("name") or sym
        try:
            r = backtest_symbol(sym, name, mcfg, btcfg, polite, force=True)
        except Exception as e:
            logging.exception("%s 重训失败", sym)
            print(f"{sym} 重训失败：{e}")
            continue
        rec = {"name": name,
               "retrained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
               "data_span": r.get("span"), "test_points": r.get("n_points"),
               "base_up_rate": r.get("base_up_rate")}
        rt_all = r.get("ml_runtime", {}) or {}
        for mid in mids:
            rt = rt_all.get(mid, {}) or {}
            ts = (r.get("test_score") or {}).get(mid) or {}
            win = rt.get("last_train_window") or [None, None, None]
            hit = r.get("ml_hit_rate") if mid == "logreg" else r.get("nn_hit_rate")
            lo = r.get("ml_lo") if mid == "logreg" else r.get("nn_lo")
            latest = (r.get("latest_ml_prob") if mid == "logreg"
                      else r.get("latest_nn_prob")) or {}
            rec[mid] = {
                "hit_rate": hit, "hit_lo": lo,
                "test_n": ts.get("n"), "test_logloss": ts.get("logloss"),
                "test_brier": ts.get("brier"),
                "train_window": [win[0], win[1]], "train_samples": win[2],
                "retrain_count": rt.get("retrain"),
                "train_seconds": round(float(rt.get("seconds", 0.0)), 3),
                "hyper": rt.get("hyper"),
                "latest_prob20": latest.get(20, latest.get("20")),
                "last_info": rt.get("last_info")}
        state["symbols"][sym] = rec
        parts = []
        for mid in mids:
            x = rec[mid]
            hr = f"{x['hit_rate']*100:5.1f}%" if isinstance(x["hit_rate"], (int, float)) else "  —  "
            parts.append(f"{mid:<6} 命中{hr} logloss {x['test_logloss']} brier {x['test_brier']} "
                         f"重训{x['retrain_count']}次 {x['train_seconds']}s")
        print(f"  {sym:<6} " + " | ".join(parts))
    state["updated_at"] = t0.strftime("%Y-%m-%d %H:%M:%S")
    state["version"] = changelog.current_version()
    state["models"] = {
        "logreg": {"name": "逻辑回归（线性统计学习）", "features": 8, "label": "未来20日涨跌",
                   "hyper": {k: btcfg.get(k) for k in ("lr_lr", "lr_epochs", "lr_l2")},
                   "method": "标准化 + L2 逻辑回归、批量梯度下降；walk-forward 每个检验点用截至当时已兑现样本重训，严格无前视"},
        "nn": {"name": "神经网络 MLP（深度学习）", "architecture": "8-12-6-1",
               "hyper": {k: btcfg.get(k) for k in ("nn_hidden", "nn_lr", "nn_epochs", "nn_l2",
                                                    "nn_seed", "nn_retrain_every", "nn_min_train")},
               "method": "两隐层 ReLU + Adam + 验证集早停(L2)；每 nn_retrain_every 检验点重训、训练样本≥nn_min_train 才启用，前期记缺失"}}
    state_path.write_text(_json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    print("-" * 72)
    print(f"重训完成，训练/测试跑分快照：{state_path}")
    print("判读：logloss/brier 越小概率越准；命中率须高于同期无脑做多胜率才算有方向优势；样本外表现不代表未来。")


def cmd_list(cfg) -> None:
    print(f"软件版本：{changelog.current_version()}")
    from us_stock_predictor.models import MODELS
    am = cfg.get("active_model", "ensemble")
    print(f"当前预测模型：{MODELS.get(am, {}).get('name', am)}（model 命令可切换）")
    print("当前股票池：")
    for w in cfg["watchlist"]:
        print(f"  {w['symbol']:<7} 别名：{','.join(w.get('aliases', []))}")
    print(f"\n基准：{cfg['benchmark']}；定时：{cfg['schedule']['times']}；"
          f"保留天数：{cfg['retention_days']}")
    runs = sorted([d for d in REPORTS_DIR.iterdir() if d.is_dir() and d.name != "sector_rotation"], reverse=True)
    print(f"\n历史报告（共 {len(runs)} 批）：")
    for d in runs[:15]:
        print(" ", d.name, "->", d / "report.html")


def cmd_clean(cfg) -> int:
    cutoff = datetime.now() - timedelta(days=cfg["retention_days"])
    removed = 0
    for d in REPORTS_DIR.iterdir():
        if d.is_dir():
            try:
                t = datetime.strptime(d.name, "%Y%m%d_%H%M%S")
            except ValueError:
                continue
            if t < cutoff:
                for f in d.glob("**/*"):
                    f.unlink()
                d.rmdir()
                removed += 1
    for f in RAW_DIR.glob("*"):
        if f.is_file() and datetime.fromtimestamp(f.stat().st_mtime) < cutoff:
            f.unlink()
            removed += 1
    # 同步清单：剔除已不存在的记录
    if MANIFEST_CSV.exists():
        import pandas as pd
        df = pd.read_csv(MANIFEST_CSV, encoding="utf-8-sig")
        before = len(df)
        df = df[df["abs_path"].apply(lambda p: Path(p).exists())]
        df.to_csv(MANIFEST_CSV, index=False, encoding="utf-8-sig")
        ManifestRecorder._render_markdown(df)
        removed_md = before - len(df)
    else:
        removed_md = 0
    print(f"清理完成：删除 {removed} 个过期文件/批次，清单移除 {removed_md} 条失效记录。")
    return removed


def main() -> None:
    # 组合三兄弟先走自己的解析器：它们的 --mode/--top-frac 等与全局 --mode 重名，
    # 交给全局 argparse 会把子命令参数当成全局参数报 invalid choice。
    if len(sys.argv) > 1 and sys.argv[1] in ("combo", "combo-research", "combo-plan", "combo-holdings",
                                    "combo-search", "combo-strict", "combo-live", "factor-retest", "factor-observation-retest",
                                    "factor-curate-observation", "fund-holdings",
                                    "factor-playbook", "factor-candidate-check", "import-csv"):
        from us_stock_predictor.combo_live import main as combo_live_main
        from us_stock_predictor.combo_holdings import main as holdings_main
        from us_stock_predictor.combo_perf import main as combo_main
        from us_stock_predictor.combo_plan import main as plan_main
        from us_stock_predictor.combo_research import main as research_main
        from us_stock_predictor.combo_search import main as search_main
        from us_stock_predictor.combo_strict import main as strict_main
        from us_stock_predictor.factor_retest import main as retest_main
        from us_stock_predictor.observation_retest import main as observation_main
        from us_stock_predictor.observation_curation import main as curation_main
        from us_stock_predictor.fund_holdings import main as fund_main
        from us_stock_predictor.factor_playbook import main as playbook_main
        from us_stock_predictor.factor_candidate_check import main as candidate_check_main
        from us_stock_predictor.csv_import import main as csv_import_main
        fn = {"combo": combo_main, "combo-research": research_main, "combo-plan": plan_main,
              "combo-holdings": holdings_main, "combo-search": search_main,
              "combo-strict": strict_main, "combo-live": combo_live_main,
              "factor-retest": retest_main, "factor-observation-retest": observation_main,
              "factor-curate-observation": curation_main, "fund-holdings": fund_main,
              "factor-playbook": playbook_main, "factor-candidate-check": candidate_check_main,
              "import-csv": csv_import_main}[sys.argv[1]]
        raise SystemExit(fn(sys.argv[2:]))

    ap = argparse.ArgumentParser(description="美股新闻追踪与预测分析软件")
    ap.add_argument("command", choices=["once", "refresh", "credit", "analyze", "search", "add",
                                        "remove", "model", "note", "backtest", "retrain",
                                        "schedule", "list", "clean", "backup", "test",
                                        "rebuild-credit", "fund-update", "sector-rotation", "combo",
                                        "combo-research", "combo-plan", "combo-holdings", "combo-search",
                                        "combo-strict", "combo-live",
                                        "factor-retest", "factor-observation-retest",
                                        "factor-curate-observation", "fund-holdings",
                                        "factor-playbook", "factor-candidate-check",
                                        "import-csv"])
    ap.add_argument("args", nargs="*", help="analyze/search/add/remove/note 的参数")
    ap.add_argument("--add", action="store_true",
                    help="analyze 单股时同时把它加入股票池")
    ap.add_argument("--force", action="store_true",
                    help="backtest 时忽略缓存强制重算")
    ap.add_argument("--force-data", action="store_true",
                    help="refresh 时重试日K缺口并刷新新闻，仍遵守增量入库、限速及站点冷却")
    ap.add_argument("--force-weekly", action="store_true",
                    help="once 时强制重算周度回测对照（默认每周自动全量一次，其余复用）")
    ap.add_argument("--mode", default="all",
                    choices=["all", "all_profiles", "best", "single", "custom"],
                    help="once 模式：all=启用集全模型积累/all_profiles=全策略组合积累/best=各股best模型/single=指定模型/custom=每股自选")
    ap.add_argument("--scope", default="enabled", choices=["enabled", "all"],
                    help="模型范围：enabled=仅启用集(日常,默认)；all=模型池全集(全池积累,含未启用/插件)")
    ap.add_argument("--launch-set", default=None, help="仅本次使用的启动集，省略时使用策略组合的常用启动集")
    ap.add_argument("--profile", default=None, help="仅本次运行的策略组合，省略时使用当前组合")
    ap.add_argument("--model", default=None,
                    help="mode=single 指定模型 rule/logreg/nn/momentum/meanrev/ensemble；retrain 时为 all/logreg/nn")
    ap.add_argument("--seed", type=int, default=None,
                    help="retrain 神经网络时覆盖随机种子（默认取配置 nn_seed）")
    ap.add_argument("--pick", default=None,
                    help="mode=custom 时每只股票自选模型，如 \"AAPL=rule,MSFT=momentum\"")
    args = ap.parse_args()

    # 会联网爬取/写数据的运行命令：加跨进程单实例锁，避免与计划任务或另一窗口并发
    if args.command in ("once", "refresh", "analyze", "backtest", "retrain",
                        "credit", "rebuild-credit", "fund-update", "backup", "sector-rotation"):
        from us_stock_predictor.run_lock import acquire, AlreadyRunning
        try:
            acquire()
        except AlreadyRunning:
            print("检测到已有一个运行/刷新任务正在进行（计划任务或其它窗口持有）。")
            print("为避免重复爬取被限流、以及数据文件竞争写入，本次自动退出，请稍候再试。")
            return
        except OSError as exc:
            ap.exit(2, f"无法获取运行锁：{exc}\n")

    cfg = load_config()
    if args.profile is not None:
        from us_stock_predictor.launch_sets import profile_names
        if args.command != "once" or args.mode == "all_profiles" or args.profile not in profile_names(cfg):
            ap.error("--profile 需指向现有策略组合，仅用于单组合运行")
        cfg = {**cfg, "active_profile": args.profile}
    from us_stock_predictor import http_client
    http_client.configure(**cfg.get("network", {}))

    if args.command == "once":
        # pipeline_mode=combo_only：预测模型层与仓控模型层整体停用，直接跑组合表现
        if (cfg.get("pipeline_mode") or "").strip() == "combo_only":
            from us_stock_predictor.combo_perf import main as combo_main
            raise SystemExit(combo_main())
        if args.mode == "all_profiles":
            if args.launch_set is not None:
                ap.error("全策略组合模式使用各自的常用启动集")
            outs = job_all_profiles(cfg)
            for prof, o in outs.items():
                print(f"\n########## 策略组合「{prof}」##########")
                print_summary(o)
        else:
            try:
                out = job_once(cfg, mode=args.mode, override_model=args.model,
                               custom_pick=_parse_pick(args.pick), scope=args.scope,
                               force_weekly=args.force_weekly, launch_set=args.launch_set)
            except ValueError as exc:
                ap.exit(2, f"运行未完成：{exc}\n")
            print_summary(out)
    elif args.command == "refresh":
        cmd_refresh(cfg, force=args.force_data)
    elif args.command == "sector-rotation":
        setup_logging()
        from us_stock_predictor.sector_rotation import build_report
        print(f"REPORT_PATH={build_report(cfg)}")
    elif args.command == "credit":
        cmd_credit(cfg)
    elif args.command == "rebuild-credit":
        cmd_rebuild_credit(cfg)
    elif args.command == "analyze":
        if not args.args:
            print("用法：python main.py analyze 股票代码 [--add]")
            return
        sym = args.args[0]
        if args.add:
            ok, msg = wl.add_symbol(sym, args.args[1:])
            print(msg)
            if not ok:
                return
            cfg = load_config()
        aliases = next((w.get("aliases", []) for w in cfg["watchlist"]
                        if w["symbol"].upper() == sym.upper().replace("-", ".")),
                       args.args[1:])
        out = job_single(cfg, sym, aliases)
        print_summary(out)
    elif args.command == "search":
        cmd_search(" ".join(args.args).strip())
    elif args.command == "add":
        if not args.args:
            print("用法：python main.py add 股票代码 [中文别名 ...]")
            return
        cmd_add(args.args[0], args.args[1:])
    elif args.command == "remove":
        if not args.args:
            print("用法：python main.py remove 股票代码")
            return
        cmd_remove(args.args[0])
    elif args.command == "model":
        from us_stock_predictor import model_registry as _reg
        from us_stock_predictor import launch_sets as _ls
        _cat = _reg.catalog()
        _order = _reg.catalog_order()
        run_cfg = _ls.resolve(cfg)
        _enabled = _reg.enabled_ids(run_cfg)
        if not args.args:
            cur = run_cfg.get("active_model", "ensemble")
            print(f"模型池（启用 {len(_enabled)}/{len(_order)}；当前主模型："
                  f"{_cat.get(cur, {}).get('name', cur)}）：")
            for mid in _order:
                sp = _cat.get(mid, {})
                tag = "已归档" if mid in _ls.archived(cfg, _ls.PREDICTION) else "启用" if mid in _enabled else "备用"
                src = "插件" if str(sp.get("source", "")).startswith("plugin") else "内置"
                curmark = "  ← 当前" if mid == cur else ""
                print(f"  [{tag}/{src}] {mid:16s} {sp.get('name', mid)}{curmark}")
            print("设当前：python main.py model <代码>（须先启用；启用/停用用桌面模型池）")
        else:
            ok, msg = wl.set_active_model(args.args[0])
            print(msg)
    elif args.command == "note":
        cmd_note(" ".join(args.args).strip())
    elif args.command == "test":
        sys.exit(cmd_test(args.args[0] if args.args else "test_*.py"))
    elif args.command == "combo":
        from us_stock_predictor.combo_perf import main as combo_main
        raise SystemExit(combo_main())
    elif args.command == "combo-live":
        from us_stock_predictor.combo_live import main as combo_live_main
        raise SystemExit(combo_live_main(sys.argv[2:]))
    elif args.command == "combo-research":
        from us_stock_predictor.combo_research import main as research_main
        raise SystemExit(research_main(sys.argv[2:]))
    elif args.command == "factor-retest":
        from us_stock_predictor.factor_retest import main as retest_main
        raise SystemExit(retest_main())
    elif args.command == "combo-plan":
        from us_stock_predictor.combo_plan import main as plan_main
        raise SystemExit(plan_main(sys.argv[2:]))
    elif args.command == "backtest":
        cmd_backtest(cfg, args.force)
    elif args.command == "retrain":
        cmd_retrain(cfg, args.model or "all", args.args, args.seed)
    elif args.command == "schedule":
        setup_logging()

        def _job():
            from us_stock_predictor.run_lock import AlreadyRunning, exclusive
            try:
                with exclusive():
                    out = job_once(load_config())
                    print_summary(out)
            except AlreadyRunning:
                logging.warning("已有任务在运行，跳过本次定时启动")

        run_forever(cfg, _job)
    elif args.command == "list":
        cmd_list(cfg)
    elif args.command == "clean":
        cmd_clean(cfg)

    elif args.command == "backup":
        from us_stock_predictor.backup import backup_data
        zp = backup_data()
        print(f"数据已备份到：{zp}")
        print("包含：配置、实盘、信用、行情新闻、回测、各组选模、基金、仓控和影子记录。")
    elif args.command == "fund-update":
        from us_stock_predictor.fund_service import render_fund_reports
        from us_stock_predictor.model_pool import list_profiles
        _, profiles = list_profiles()
        print(f"FUND_REPORT_PATH={render_fund_reports(load_config(), profiles)}")


if __name__ == "__main__":
    main()
