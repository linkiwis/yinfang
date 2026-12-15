"""一次完整分析流程的编排：数据下载 -> 指标/情绪/收益/预测 -> 图表与报告 -> 清单登记。"""
from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from time import perf_counter

from .charting import plot_stock_panel, plot_backtest_panel, plot_pooled_backtest, plot_model_compare
from .config import RAW_DIR, REPORTS_DIR
from .data_feed import get_daily_kline, get_realtime_quotes, resolve_symbol
from .indicators import add_indicators, latest_snapshot
from .news_feed import (fetch_news, fetch_market_pool, fetch_crypto_pool, 
                          _filter_pool, EN_NAMES, CRYPTO_SYMBOLS, CRYPTO_TERMS,
                          fetch_stock_english_pool)
from .predictor import build_prediction
from .report import render_html, render_markdown
from .backtest import backtest_all, backtest_symbol, _pooled, best_pick, pick_confidence
from .backtest_report import render_backtest_html, render_backtest_markdown
from .returns_analysis import analyze_returns, scenario_odds
from .sentiment import aggregate_news
from . import live_tracker, live_report
from . import datastore
from .models_report import render_models_html
from .performance_report import performance_redirect
from .sizing_report import (plot_sizing_curves, render_risk_html,
                           render_risk_live_html, render_risk_credit_html,
                           _sizing_credit)
from . import sizing_tracker
from . import credit_report
from .charting import render_live_curve, plot_credit_history
from .models import last_base_probs, predict_models, apply_model_to_prediction, apply_pick_confidence, MODELS, ORDER
from . import model_registry as registry
from . import corporate_actions as ca

log = logging.getLogger("pipeline")


def _factor_pack_context(cfg):
    """Describe the actually computed recipe, never substitute the r15 template."""
    from .factor_pool import packs,factors
    runtime=cfg.get('_factor_runtime')
    if not runtime:return None
    ident=runtime['id'];members=list(runtime['factors'])
    recipe=packs(cfg).get(ident,{})
    catalog=factors(cfg)
    sources=[{'id':fid,'source':catalog.get(fid,{}).get('source','us_stock_predictor/backtest.py' if fid.startswith('OLD') else ''),
              'formula':catalog.get(fid,{}).get('desc','')} for fid in members]
    return {**runtime,'id':ident,'name':recipe.get('name',ident),'factors':members,
            'description':recipe.get('desc','运行快照中的实际因子组合'),'sources':sources}


def _factor_pack_artifacts(cfg,context=None):
    """Return explanatory page/badge/manifest label using actual member order."""
    import html
    from .factor_pool import factors
    context=context if context is not None else _factor_pack_context(cfg)
    if context is None:return None
    catalog=factors(cfg);members=context['factors'];name=str(context['name']);ident=str(context['id'])
    count=len(members)
    rows=[]
    for fid in members:
        row=catalog.get(fid,{})
        rows.append('<tr><td>'+html.escape(fid)+'</td><td>'+html.escape(str(row.get('name',fid)))+'</td><td>'
                    +html.escape(str(row.get('family','未分类')))+'</td><td>'+html.escape(str(row.get('desc','见运行快照定义')))+'</td></tr>')
    title=html.escape(name)+' · '+str(count)+'因子'
    page='<!doctype html><html lang="zh"><meta charset="utf-8"><h1>'+title+'</h1><p>组合ID：'+html.escape(ident)+'</p>'
    page+='<p>'+html.escape(str(context.get('description','')))+'</p>'
    page+='<p>只替换20日逻辑回归并重算相关集成、best与仓控；其他分支保持原算法。训练最多504日，最少120成熟样本，每60日重训，内层选择L2。缺少成熟新预测时保留原分支，日度CSV的factor_applied列标明是否应用。</p>'
    page+='<table border="1"><tr><th>ID</th><th>原名称</th><th>分类</th><th>实际计算说明</th></tr>'+''.join(rows)+'</table>'
    page+='<p>表下说明：表内成员及顺序来自本次运行快照，名称保留研究定义；数值来自本地行情重新计算。参考池固定原33标的，交易名单可为其子集。历史排名不是未来保证，当前运行窗口也不等同于历史排名窗口。</p></html>'
    badge='<div id="factor-pack-context" style="padding:10px;background:#e7f0fa;color:#18334c">因子组合：<b>'+html.escape(name)+'</b>（'+html.escape(ident)+'） · 可运行研究 · <a href="factor_pack.html">'+str(count)+'因子与计算说明</a>。仅替换逻辑回归及相关集成/best/仓控，其他分支保持原算法；数据独立存放。</div>'
    return page,badge,name+'全部'+str(count)+'因子及实际计算口径'


def _jsonable(o):
    if isinstance(o, datetime):
        return o.strftime("%Y-%m-%d %H:%M:%S")
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    return o


def _save_json(path: Path, obj) -> None:
    path.write_text(json.dumps(_jsonable(obj), ensure_ascii=False, indent=2,
                              default=str), encoding="utf-8")


_CONF_TAG = {"robust": "·稳健实证", "caution": "·待确认",
             "lucky": "·疑似运气冠军", "consensus": "·共识集成"}
_STREAK_TAG = {"severe": "·🛑连续失灵", "warn": "·⚠️可能失灵"}


def pick_best_models(symbols: dict, candidates=None) -> dict:
    """best 模式（各股 best 模型）：按 walk-forward 样本外验证过的稳健口径给每只股票选模型。

    评分用指数衰减加权方向命中率（半衰期 60 检验点≈1.2 年），叠加有效方向≥20 的样本
    门槛与集成安全垫（冠军未比等权集成高 5pp 时回退集成），避免直接拿小样本“近60命中率”
    argmax 去追噪声。决策逻辑与模型对比页分股表高亮共用 backtest.best_pick，两处口径一致。
    返回 {sym: (model_id, 衰减命中率百分比, None)}。
    """
    pick = {}
    for sym, s in (symbols or {}).items():
        if not isinstance(s, dict) or "error" in s:
            continue
        bp = best_pick(s, candidates=candidates)
        if not bp:
            continue
        mid, score = bp
        if not isinstance(score, (int, float)):
            score = s.get(f"{mid}_hit_rate", s.get("ens_hit_rate", 0.5))
        try:
            conf = pick_confidence(s, candidates=candidates)
        except Exception:
            conf = None
        # 实盘连续失灵/股性突变警报（只标记、不拒绝），并入 conf 供报告区别显示
        try:
            from . import live_tracker as _lt
            _sa = _lt.streak_failure_alert(sym, mid)
            if _sa:
                conf = dict(conf or {})
                conf["streak_alert"] = _sa
        except Exception:
            pass
        pick[sym] = (mid, round(float(score) * 100, 1), conf)
    return pick


def _plugin_last_probs(dfi, run_ids):
    """计算本次 scope 内第三方 vector 插件的最新概率，供 predict_models（逐插件容错）。"""
    out = {}
    try:
        import numpy as _np
        for mid, o in registry.load_plugin_objects().items():
            if mid not in run_ids:
                continue
            sp = o["spec"]
            if sp.get("kind") != "vector" or not callable(o.get("entry")):
                continue
            try:
                arr = _np.asarray(o["entry"](dfi, None), dtype=float)
                pv = float(arr[-1])
                if pv == pv:
                    out[mid] = {"prob": pv, "name": sp.get("name", mid),
                                "short": sp.get("short", mid)}
            except Exception as e:
                log.warning("插件 %s 当下概率计算失败：%r", mid, e)
    except Exception as e:
        log.warning("插件模型加载失败：%r", e)
    return out


def _effective_active(cfg: dict, sym: str, mode: str, override_model,
                      best_map: dict, custom_pick: dict | None = None,
                      daily_cur: dict | None = None) -> str:
    """按运行模式决定本只股票主评级用哪个模型。

    v8.9.13 起：custom/single（用户显式指定）优先；其余模式（all/best/默认）一律用
    日度 best（daily_cur），全软件一把尺子；日度缺失才回退周度 best_map/配置默认。
    """
    if mode == "custom" and custom_pick and sym in custom_pick:
        return custom_pick[sym]
    if mode == "single" and override_model:
        return override_model
    _dc = (daily_cur or {}).get(sym)
    if isinstance(_dc, dict) and _dc.get("model"):
        return _dc["model"]
    if mode == "best" and sym in best_map:
        return best_map[sym][0]
    return cfg.get("active_model", "ensemble")


def gather_symbol_news(sym, keywords, en_terms, ncfg, polite, pool, stock_pool, force_news):
    """取单只股票相关新闻：本地缓存 TTL 优先，过期/强制才联网（EM主源 + 加密/英文权威合并），结果落库并打刷新时间戳。"""
    ttl_h = ncfg.get("cache_ttl_hours", 6)
    news_min = ncfg.get("news_min_count", 3)
    cooldown = ncfg.get("retry_cooldown_hours", 3)
    lookback = ncfg["lookback_hours"]
    if not force_news:
        try:
            if not datastore.news_should_fetch(sym, ttl_h, news_min, lookback, cooldown):
                from datetime import timedelta as _td
                local = datastore.load_news(sym, datetime.now() - _td(hours=lookback), limit=60)
                if datastore.news_is_fresh(sym, ttl_h, news_min, lookback):
                    log.info("%s 新闻取本地缓存 %d 条（TTL %.1fh 内，不联网）", sym, len(local), ttl_h)
                else:
                    log.info("%s 新闻近窗仅 %d 条、近期已补爬（冷却 %.1fh 内），本次用本地、不重复联网",
                             sym, len(local), cooldown)
                return local
        except Exception as _ne:
            log.debug("本地新闻缓存判断失败(%s): %r", sym, _ne)
    try:
        arts = fetch_news(keywords, ncfg["per_symbol"], lookback, polite,
                          fallback_pool=pool, en_terms=en_terms)
    except Exception as _fe:
        # 在线主源整体异常（熔断/超时）：兜底读本地并记尝试戳，绝不因新闻源故障中断整股分析
        log.warning("%s 在线新闻抓取失败，改用本地缓存：%r", sym, _fe)
        datastore.mark_news_attempt(sym)
        from datetime import timedelta as _td2
        return datastore.load_news(sym, datetime.now() - _td2(hours=lookback), limit=60)
    if sym in CRYPTO_SYMBOLS:
        try:
            cp = fetch_crypto_pool(lookback_hours=lookback)
            rel = _filter_pool(keywords, cp, en_terms + CRYPTO_TERMS.get(sym, []))
            seenu = {a.get('url') for a in arts}
            add = [a for a in rel if a.get('url') not in seenu]
            if add:
                arts = sorted(arts + add, key=lambda x: x['time'], reverse=True)
                log.info('%s 并入加密权威源新闻 %d 条', sym, len(add))
        except Exception as _ce:
            log.warning('加密新闻源拉取失败(%s): %r', sym, _ce)
    if sym not in CRYPTO_SYMBOLS and stock_pool:
        try:
            rel = _filter_pool(keywords, stock_pool, en_terms)
            seenu = {a.get('url') for a in arts}
            add = [a for a in rel if a.get('url') not in seenu]
            if add:
                arts = sorted(arts + add, key=lambda x: x['time'], reverse=True)
                log.info('%s 并入个股权威英文新闻 %d 条', sym, len(add))
        except Exception as _se2:
            log.warning('个股英文源匹配失败(%s): %r', sym, _se2)
    try:
        n_total = datastore.append_news(sym, arts)
        datastore.mark_news_checked(sym, n_total)
    except Exception:
        pass
    datastore.mark_news_attempt(sym)  # 无论新增条数多少都记“已尝试”，供冷门股补爬冷却
    return arts


def _symbol_features(sym, df, cfg, bm, run_ids, *, compute_predictions=True):
    """可在六组共享的技术指标、收益和独立插件概率。"""
    dfi = add_indicators(ca.apply_adjustments(df, sym), cfg["model"])
    return (dfi, latest_snapshot(dfi),
            analyze_returns(dfi, bm, cfg["risk_free_rate_annual"], cfg["trading_days_per_year"]),
            scenario_odds(dfi, 20, cfg, sym), scenario_odds(dfi, 60, cfg, sym),
            _plugin_last_probs(dfi, run_ids) if compute_predictions else {},
            last_base_probs(dfi) if compute_predictions else {})


def _collect_symbol_input(w, cfg, pool, stock_pool, force_news, register, *, df=None):
    sym = w["symbol"].upper()
    info = resolve_symbol(sym)
    ncfg = cfg["news"]
    polite = cfg["network"].get("polite_sleep_sec", 0.8)
    if df is None:
        df = get_daily_kline(sym, cfg["lookback_days"], polite)
    raw_p = RAW_DIR / f"{sym}_kline.csv"
    df.to_csv(raw_p, index=False, encoding="utf-8-sig")
    register(raw_p, "raw_data", f"{info['name']}({sym}) 日K线 CSV（数据源 {df.attrs.get('source','?')}），"
             f"共 {len(df)} 根，{df['date'].iloc[0].date()}~{df['date'].iloc[-1].date()}，"
             "列含开高低收/量/额/涨跌幅")
    keywords = list(dict.fromkeys([info["name"]] + w.get("aliases", [])))
    arts = gather_symbol_news(sym, keywords, [sym] + EN_NAMES.get(sym, []), ncfg,
                              polite, pool, stock_pool, force_news)
    sent = aggregate_news(arts)
    news_p = RAW_DIR / f"{sym}_news.json"
    _save_json(news_p, sent)
    register(news_p, "raw_data", f"{info['name']}({sym}) 相关新闻 {sent['n_articles']} 条"
             f"（关键词 {','.join(keywords)}），含逐条情绪分")
    return info, df, sent


def _analyze_one(w: dict, cfg: dict, run_dir: Path, recorder,
                 bm, pool: list, bt_all: dict, errors: list[str],
                 mode: str = "all", override_model=None, best_map: dict | None = None,
                 custom_pick: dict | None = None, stock_pool: list | None = None,
                 run_ids=None, run_scope: str = "enabled",
                 daily_cur: dict | None = None, daily_conf: dict | None = None,
                 force_news: bool = False, prepared=None, kline=None,
                 daily_rows: dict | None = None) -> dict | None:
    """分析单只股票的完整子流程，返回结果 dict；失败返回 None 并记入 errors。"""
    mcfg = cfg["model"]
    sym = w["symbol"].upper()
    if not run_ids:
        run_ids = list(ORDER)
    try:
        log.info("==== 分析 %s ====", sym)
        if prepared is not None:
            if prepared.get("error"):
                raise ValueError(prepared["error"])
            info, sent = prepared["info"], prepared["sent"]
            for path, summary in prepared["raw_records"]:
                recorder.register(path, "raw_data", summary)
            dfi, snap, rets, sc20, sc60, plugin_last, base_probs = prepared["features"]
        else:
            info, df, sent = _collect_symbol_input(w, cfg, pool, stock_pool, force_news, recorder.register, df=kline)
            dfi, snap, rets, sc20, sc60, plugin_last, base_probs = _symbol_features(
                sym, df, cfg, bm, run_ids, compute_predictions=daily_rows is None)
        bt = bt_all["symbols"].get(sym, {})
        if isinstance(bt, dict) and "error" not in bt:
            lp = bt.get("latest_ml_prob", {})
            nnp = bt.get("latest_nn_prob", {})
            ml_info = {
                "prob20": lp.get(20, lp.get("20")),
                "prob60": lp.get(60, lp.get("60")),
                "nn20": nnp.get(20, nnp.get("20")),
                "nn60": nnp.get(60, nnp.get("60")),
                "rating_winrates": {b["rating"]: b["win_rate"]
                                    for b in bt.get("by_rating", [])},
                "credibility_level": bt.get("credibility", {}).get("level"),
            }
        else:
            ml_info = None
        pred = build_prediction(sym, info["name"], dfi, snap, sent, rets,
                                mcfg, (mcfg["technical_weight"],
                                       mcfg["sentiment_weight"]), ml_info, cfg)

        # 多模型：计算全部模型当下概率，并用选中模型覆盖主预测（情绪仍融合）
        if daily_rows is not None:
            from .model_output import predictions_from_daily
            model_preds = predictions_from_daily(daily_rows.get(sym), run_ids,
                                                 expected_date=snap.get("date"), cfg=cfg)
        else:
            # 兼容直接调用的旧入口；常规/单模型/自定义/全组合都走上方唯一日度底稿。
            model_preds = predict_models(dfi, (ml_info or {}).get("prob20"),
                                         (ml_info or {}).get("nn20"),
                                         model_ids=run_ids, plugin_last=plugin_last, base_probs=base_probs)
        sent_score100 = 50 + float(sent.get("news_impact", sent.get("score", 0)) or 0) / 2
        active = _effective_active(cfg, sym, mode, override_model,
                                   best_map or {}, custom_pick, daily_cur)
        # 选中模型不在本次 scope 或当下不可计算 → 回退到启用集内可用模型（防御；
        # best/single/custom 正常都已限定在启用集内，此处兜底 CLI 直传未启用模型等情况）
        if not registry.is_available(active, run_ids):
            active = ("ensemble" if registry.is_available("ensemble", run_ids)
                      else (run_ids[0] if run_ids else "rule"))
        # 日度 best 同源（非 single/custom）：把日度帧末点方向/概率/评级注入该模型条目，
        # 保证主报告与仓控用同一个 best、同一组 dir/prob（避免两套概率口径分叉）
        _dinfo = (daily_cur or {}).get(sym)
        no_signal = (cfg.get("_launch_plan") is not None and daily_cur is not None
                     and mode not in ("single", "custom") and not _dinfo)
        if daily_rows is None and mode not in ("single", "custom") and isinstance(_dinfo, dict) \
                and _dinfo.get("model") == active and _dinfo.get("prob") is not None:
            _P = float(_dinfo["prob"])
            _ex = model_preds.get(active, {})
            model_preds[active] = {
                **_ex, "model_id": active, "prob20": round(_P, 4),
                "score": round(_P * 100, 1),
                "rating": _dinfo.get("rating") or _ex.get("rating"),
                "direction": int(_dinfo["dir"] if _dinfo.get("dir") is not None else (_ex.get("direction") or 0)),
                "model_name": _ex.get("model_name", active),
                "reasons": _ex.get("reasons") or
                           [f"{_ex.get('model_name', active)} 20 日上涨概率 {_P*100:.0f}%"]}
        if no_signal:
            active, model_preds = None, {}
            pred.update(active_model=None, active_model_name="无有效信号", model_predictions={},
                        prediction_status="no_signal", rating="无有效信号", total_score=None,
                        direction=None, confidence=None, confidence_label="—",
                        target_price=None, stop_price=None, risk_reward=None,
                        upside_pct=None, downside_pct=None, risk_reward_net=None,
                        view="本次有效预测名单没有可用的日度信号。")
        else:
            pred = apply_model_to_prediction(pred, model_preds, active,
                                             sent_score100, mcfg, snap, cfg)

        # 模型不可用回退时，标注如实反映实际使用的模型（避免报告标错模型）
        _fb = pred.get("model_fallback")
        _unavail = pred.get("model_unavailable")
        if _fb:
            _cat_fb = registry.catalog()
            model_note_suffix = (f"（{(_cat_fb.get(_fb['requested']) or {}).get('name',_fb['requested'])}"
                                 f"本次不可用→已回退{(_cat_fb.get(_fb['fallback']) or {}).get('name',_fb['fallback'])}）")
        elif _unavail:
            model_note_suffix = f"（{(registry.catalog().get(_unavail) or {}).get('name',_unavail)}本次不可用→规则主评级）"
        else:
            model_note_suffix = ""

        # 选用可信度（日度口径）作用于主评级；仅当实际采用模型与日度 best 一致才应用，模型回退后不错配
        pick_conf = None
        _cand = (daily_conf or {}).get(sym)
        if mode not in ("single", "custom") and isinstance(_cand, dict) \
                and not pred.get("model_fallback") and not pred.get("model_unavailable") \
                and _cand.get("chosen") == pred.get("active_model"):
            pick_conf = _cand
            pred = apply_pick_confidence(pred, pick_conf)

        chart_p = run_dir / f"{sym}_chart.png"
        plot_stock_panel(dfi, pred, chart_p)
        recorder.register(chart_p, "chart",
                          f"{info['name']}({sym}) 三联图：价格均线(含目标/止损线)、"
                          f"成交量、近130日回撤")
        if isinstance(bt, dict) and "error" not in bt:
            bt_p = run_dir / f"{sym}_bt.png"
            plot_backtest_panel(bt, bt_p)
            recorder.register(bt_p, "chart",
                              f"{info['name']}({sym}) 样本外回测图：预测成功率日期曲线、"
                              f"累计收益对比、五档评级历史收益")

        # 用模说明（日度 best 口径；single/custom 显示用户指定）
        if no_signal:
            _used_note = "无有效信号"
        elif mode == "custom" and custom_pick and sym in custom_pick:
            _used_note = f"自定义：{(registry.catalog().get(custom_pick[sym]) or {}).get('name', custom_pick[sym])}"
        elif mode == "single" and override_model:
            _used_note = f"指定模型 {(registry.catalog().get(override_model) or {}).get('name', override_model)}"
        else:
            _dn = (daily_cur or {}).get(sym)
            if isinstance(_dn, dict) and _dn.get("model"):
                _cc = (daily_conf or {}).get(sym) or {}
                _dec = _cc.get("chosen_decay")
                _tt = _CONF_TAG.get(_cc.get("tier"), "")
                _sk = _STREAK_TAG.get(
                    (((best_map or {}).get(sym) or [None, None, {}])[2] or {})
                    .get("streak_alert", {}).get("level"), "")
                _best_mname = (registry.catalog().get(_dn['model']) or {}).get('name', _dn['model'])
                _used_note = (f"每股最优：{_best_mname}（衰减命中率 {_dec*100:.0f}%{_tt}{_sk}）"
                              if isinstance(_dec, (int, float))
                              else f"每股最优：{_best_mname}")
            else:
                _used_note = "默认模型"

        log.info("%s 评级 %s（综合 %s，模型 %s）",
                 sym, pred["rating"], pred["total_score"], pred.get("active_model", active))
        return {"symbol": sym, "name": info["name"], "snapshot": snap,
                "returns": rets, "sentiment": sent, "prediction": pred,
                "model_predictions": model_preds, "active_model": pred.get("active_model", active),
                "used_model_note": _used_note + model_note_suffix,
                "pick_confidence": pick_conf,
                "scenario_20": sc20, "scenario_60": sc60}
    except Exception as e:
        errors.append(f"{sym}: {e!r}")
        log.exception("分析 %s 失败", sym)
        return None


def _bt_progress(s, r, k, n):
    """周度回测进度回调：单股偶发失败返回 error dict 时安全打印，不抛 KeyError。"""
    if not isinstance(r, dict) or "error" in r:
        log.warning("周度回测进度 %d/%d：%s 回测失败：%s", k, n, s,
                    r.get("error") if isinstance(r, dict) else "未知错误")
        return
    log.info("周度回测进度 %d/%d：%s（规则 %.1f%% / ML %.1f%% / 可信度 %s）",
             k, n, s, r.get("rule_hit_rate", 0) * 100,
             r.get("ml_hit_rate", 0) * 100,
             (r.get("credibility") or {}).get("level", "—"))


def _collect_market_input(cfg, force_news, register):
    ncfg = cfg["news"]
    polite = cfg["network"].get("polite_sleep_sec", 0.8)
    # ---------- 2. 新闻：本地优先（TTL 内直接读库、不联网），过期或手动强刷才联网 ----------
    ttl_h = ncfg.get("cache_ttl_hours", 6)
    news_min = ncfg.get("news_min_count", 3)
    market_cached = (not force_news) and datastore.news_is_fresh(
        "market", ttl_h, 20, ncfg["lookback_hours"])
    pool = fetch_market_pool(sina_pages=4, page_size=50,
                             lookback_hours=ncfg["lookback_hours"],
                             polite_sleep=polite, force=force_news,
                             ttl_hours=ttl_h, min_count=20)
    # 本地优先 + 补爬冷却：仅当某只股“确实需在线补爬（新鲜度不足且过了补爬冷却）”，
    # 且英文共用 RSS 池本身也过冷却时才拉整池；冷门股长期条数不足不再导致每次运行都拉 IBD/Kiplinger 超时。
    cooldown_h = ncfg.get("retry_cooldown_hours", 3)
    any_need = any(datastore.news_should_fetch(
        w["symbol"].upper(), ttl_h, news_min, ncfg["lookback_hours"], cooldown_h)
        for w in cfg["watchlist"])
    if force_news or (any_need and datastore.enpool_fetch_due(cooldown_h)):
        try:
            stock_pool = fetch_stock_english_pool(lookback_hours=ncfg['lookback_hours'])
        except Exception as _spe:
            log.warning('美股个股英文权威源拉取失败: %r', _spe)
            stock_pool = []
        finally:
            datastore.mark_news_attempt("_enpool")
    else:
        stock_pool = []
        log.info("个股新闻命中本地缓存或处于补爬冷却，跳过英文权威源联网（TTL %.1fh / 冷却 %.1fh）",
                 ttl_h, cooldown_h)
    p = RAW_DIR / "market_pool.json"
    _save_json(p, pool)
    media_count = {}
    for a in pool:
        media_count[a["media"]] = media_count.get(a["media"], 0) + 1
    register(p, "raw_data",
                      "多源快讯池（中文：新浪7x24/华尔街见闻/金十；国际权威：CNBC/MarketWatch）共 "
                      f"{len(pool)} 条，分布 {media_count}，"
                      f"近 {ncfg['lookback_hours']} 小时"
                      + ("（本次取自本地缓存、未联网）" if market_cached else "（本次联网刷新）"))

    if market_cached:
        # 大盘快讯已取自本地缓存，直接用该池做大盘情绪，不再对“美股”关键词做 EM 在线检索
        market_articles = pool
        log.info("大盘新闻使用本地快讯缓存 %d 条（TTL 内，跳过 EM 大盘检索）", len(pool))
    else:
        market_articles = fetch_news(ncfg["global_keywords"], ncfg["global_articles"],
                                     ncfg["lookback_hours"], polite,
                                     fallback_pool=pool, pool_is_market=True)
    market_sent = aggregate_news(market_articles)
    p = RAW_DIR / "market_news.json"
    _save_json(p, market_sent)
    register(p, "raw_data",
                      f"美股大盘新闻 {market_sent['n_articles']} 条（关键词 "
                      f"{','.join(ncfg['global_keywords'])}；EM主源/新浪7x24降级），"
                      f"含情绪打分结果")

    # ---------- 3. 实时快照 ----------
    symbols = [w["symbol"].upper() for w in cfg["watchlist"]]
    quotes = get_realtime_quotes(symbols + [cfg["benchmark"].upper()])

    return pool, stock_pool, market_sent, quotes


def _collect_benchmark(cfg, register, errors, *, kline=None, snapshot=False):
    polite = cfg["network"].get("polite_sleep_sec", 0.8)
    bm = None
    try:
        if snapshot and kline is None:
            raise ValueError("本批基准日K不可用")
        bm = kline if kline is not None else get_daily_kline(cfg["benchmark"], cfg["lookback_days"], polite)
        bm = ca.apply_adjustments(bm, cfg["benchmark"])
        symbol = cfg["benchmark"]
        overlap = snapshot and any(w["symbol"].upper() == symbol.upper() for w in cfg["watchlist"])
        p = RAW_DIR / (f"{symbol}_benchmark_kline.csv" if overlap else f"{symbol}_kline.csv")
        bm.to_csv(p, index=False, encoding="utf-8-sig")
        register(p, "raw_data",
                          f"基准 {cfg['benchmark']} 日K线 CSV（数据源 {bm.attrs.get('source','?')}），"
                          f"共 {len(bm)} 根，"
                          f"{bm['date'].iloc[0].date()}~{bm['date'].iloc[-1].date()}")
        log.info("基准 %s 下载完成（%d 根）", cfg["benchmark"], len(bm))
    except Exception as e:
        errors.append(f"基准下载失败: {e!r}")
        log.warning("基准下载失败（Beta/Alpha 将缺失）: %r", e)
    return bm


def _full_kline_snapshot(symbol, fetched):
    """Use the canonical complete store for fitting; display windows stay separate."""
    local = datastore.load_kline(symbol)
    frame = fetched if local is None or local.empty else local
    frame = frame.copy(deep=True)
    frame.attrs.update(fetched.attrs)
    return frame


def run_pipeline(cfg: dict, recorder, mode: str = "all",
                 override_model: str | None = None,
                 custom_pick: dict | None = None,
                 scope: str = "enabled", force_news: bool = False,
                 force_weekly: bool = False, run_id: str | None = None,
                 disable_extra: bool = False, write_latest: bool = True,
                 shared_write: bool = True,
                 live_cache: tuple[Path, int, int] | None = None, batch=None,
                 current_only: bool = False) -> dict:
    # run_id 可外部传入（全组合并行时保证唯一，避免同秒批次目录撞名）
    run_id = run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = REPORTS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []
    from .factor_runtime import prepare,selected,SPEC
    # Acquire every required reference asset before preparing a factor snapshot.
    # The trading subset does not redefine a cross-sectional factor's universe.
    klines, raw_klines, failed = {}, {}, {}
    if batch is None:
        custom_factor=selected(cfg)
        symbols=[w['symbol'].upper() for w in cfg['watchlist']]
        sources=list(dict.fromkeys(symbols+(list(SPEC['reference_symbols']) if custom_factor else [])))
        requested=max(cfg['lookback_days'],int(cfg.get('backtest',{}).get('years',3)*252)+80)
        polite=cfg['network'].get('polite_sleep_sec',.8)
        for symbol in sources:
            try:
                # Extra reference members use the existing short-history cooldown,
                # so a source's history ceiling does not trigger repeated pulls.
                options={'cool_short_history':True} if symbol not in symbols else {}
                frame=get_daily_kline(symbol,requested,polite,**options)
                raw_klines[symbol]=_full_kline_snapshot(symbol,frame)
                if symbol in symbols:klines[symbol]=raw_klines[symbol].tail(cfg['lookback_days']).reset_index(drop=True)
            except Exception as exc:
                if symbol in symbols:failed[symbol]={'error':repr(exc)}
                else:log.warning('因子参考行情 %s 未更新：%s',symbol,exc)
        cfg=prepare(cfg,raw=raw_klines)
    else:
        profile=(cfg.get('_launch_plan') or {}).get('profile',cfg.get('active_profile'))
        snapshots=batch.get('factor_runtime_by_profile')
        if selected(cfg) and snapshots is not None:
            runtime=snapshots.get(profile)
            if not runtime:raise ValueError('本组缺少与共享数据对应的因子快照：'+str(profile))
            cfg={**cfg,'_factor_runtime':dict(runtime)}
        else:cfg=prepare(cfg)
    from .launch_sets import PREDICTION, apply_prediction_scope, archived, signal_config
    run_ids = [mid for mid in registry.ids_for_scope(cfg, scope)
               if mid not in archived(cfg, PREDICTION)]
    if scope == "all":
        cfg = apply_prediction_scope(cfg, run_ids)

    # ---------- 0. 模型可信度回测（周度 walk-forward；研究对照，方案A每周全量、其余节流复用） ----------
    bt_all = {"symbols": {}, "pooled": {}, "btcfg": {}}
    _weekly_on = (cfg.get("backtest", {}).get("weekly_throttle", True)
                  and (cfg.get("_launch_plan") or {}).get("publish", True))
    if batch is not None:
        bt_all = batch["weekly"]
    elif cfg.get("backtest", {}).get("enabled", True):
        bt_all = backtest_all(cfg, force=force_weekly, weekly_throttle=_weekly_on,
                              progress=_bt_progress, klines=raw_klines)

    log.info("本次 scope=%s，参与预测/记录模型 %d 个：%s",
             scope, len(run_ids), ",".join(run_ids))
    # 运行模式：all=全模型积累；best=每股衰减加权命中率最高(含样本门槛+集成安全垫)；single=指定模型；custom=每股自选
    best_map = (pick_best_models(bt_all.get("symbols", {}), candidates=run_ids)
                if mode == "best" else {})

    # ===== 日度 best（v8.9.13 起＝全软件唯一选模口径；周度 bt 仅研究对照、不再选模）=====
    from .daily_best import sync_daily_best, load_profile_frames, profile_name, current_best as _current_best
    log.info("日度 best：检查本地数据并同步（有新交易日/指纹变才全量重算约数分钟，无新日约 0.1 秒）")
    scfg = signal_config(cfg)
    _dbest = sync_daily_best(scfg, klines=raw_klines) if batch is None else batch["daily"]
    daily_frames = _dbest["frames"]
    if _dbest.get("full"):
        stored = load_profile_frames(profile_name(scfg))
        daily_frames = {sym: stored[sym] for sym in daily_frames}
    daily_cur, best_date = _current_best(daily_frames)
    daily_rows = {sym: frame.iloc[-1] for sym, frame in daily_frames.items() if len(frame)}
    daily_conf = _dbest.get("conf") or {}
    log.info("日度 best 同步：full=%s，%.1fs，best_date=%s，覆盖 %d 只",
             _dbest.get("full"), float(_dbest.get("seconds", 0) or 0),
             best_date, len(daily_cur))

    log.info("运行模式：%s%s%s%s", mode,
             f"（指定 {override_model}）" if override_model else "",
             f"，每股最优命中 {len(best_map)} 只" if best_map else "",
             f"，自定义 {len(custom_pick or {})} 只" if custom_pick else "")

    if batch is None:
        bm = _collect_benchmark(cfg, recorder.register, errors)
        pool, stock_pool, market_sent, quotes = _collect_market_input(cfg, force_news, recorder.register)
    else:
        bm = batch["benchmark"]
        errors.extend(batch["errors"])
        for path, summary in batch["raw_records"]:
            recorder.register(path, "raw_data", summary)
        pool, stock_pool = None, None
        market_sent, quotes = batch["market_sent"], batch["quotes"]
        scope_symbols = {w["symbol"].upper() for w in cfg["watchlist"]}
        scope_symbols.add(cfg["benchmark"].upper())
        quotes = {sym: quote for sym, quote in quotes.items() if sym in scope_symbols}

    # ---------- 4. 逐股分析 ----------
    results = []
    for w in cfg["watchlist"]:
        sym = w["symbol"].upper()
        r = _analyze_one(w, cfg, run_dir, recorder, bm, pool, bt_all, errors,
                         mode=mode, override_model=override_model, best_map=best_map,
                         custom_pick=custom_pick, stock_pool=stock_pool,
                         run_ids=run_ids, run_scope=scope,
                         daily_cur=daily_cur, daily_conf=daily_conf, daily_rows=daily_rows,
                         force_news=force_news,
                         kline=klines.get(sym),
                         prepared=failed.get(sym) if batch is None else batch["symbols"][sym])
        if r:
            results.append(r)

    scope_txt = "模型池全集" if scope == "all" else "启用集"
    all_desc = f"全模型积累模式（{scope_txt}，{len(run_ids)} 个模型）"
    if current_only:
        all_desc = f"启用集积累模式（仅当前策略组合，{len(run_ids)} 个模型）"
    mode_desc = {"all": all_desc,
                 "best": "各股best模型模式（衰减加权命中率+样本门槛+集成安全垫，候选=启用集）",
                 "single": f"指定模型模式（{override_model}）",
                 "custom": f"自定义每股模型模式（{len(custom_pick or {})} 只自选）"}.get(mode, mode)
    return _finalize(cfg, recorder, run_id, run_dir, results, market_sent,
                     quotes, bt_all, errors, latest_name="latest.html",
                     write_latest_bt=True, run_mode=mode_desc,
                     run_scope=scope, scope_ids=run_ids,
                     daily_frames=daily_frames, daily_conf=daily_conf,
                     best_date=best_date, disable_extra=disable_extra,
                     write_latest=write_latest,
                     shared_write=shared_write, live_cache=live_cache,
                     batch_daily_full=None if batch is None else _dbest["full"],
                     current_only=current_only)


def run_single(cfg: dict, recorder, symbol: str,
               aliases: list[str] | None = None, force_news: bool = False, *, run_id=None) -> dict:
    """只分析单只股票（不必在股票池中），产出独立批次报告。"""
    sym = symbol.upper().replace("-", ".")
    run_id = run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = REPORTS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    ncfg, mcfg = cfg["news"], cfg["model"]
    polite = cfg["network"].get("polite_sleep_sec", 0.8)
    errors: list[str] = []

    bt_all = {"symbols": {}, "pooled": {}, "btcfg": {}}
    if cfg.get("backtest", {}).get("enabled", True):
        from .backtest import DEFAULT_BTCFG
        import pandas as pd
        btcfg = dict(DEFAULT_BTCFG)
        btcfg.update(cfg.get("backtest", {}))
        info0 = resolve_symbol(sym)
        try:
            bt = backtest_symbol(sym, info0["name"], mcfg, btcfg, polite, False)
            frame = bt["detail_df"].assign(symbol=sym)
            bt_all = {"symbols": {sym: bt}, "pooled": _pooled(frame, btcfg),
                      "btcfg": btcfg}
            log.info("单股回测 %s 完成（可信度 %s）", sym,
                     bt["credibility"]["level"])
        except Exception as e:
            errors.append(f"{sym} 回测失败: {e!r}")
            log.exception("单股回测失败")

    bm = None
    try:
        bm = get_daily_kline(cfg["benchmark"], cfg["lookback_days"], polite)
        bm = ca.apply_adjustments(bm, cfg["benchmark"])
        bm.to_csv(RAW_DIR / f"{cfg['benchmark']}_kline.csv",
                  index=False, encoding="utf-8-sig")
    except Exception as e:
        errors.append(f"基准下载失败: {e!r}")

    ttl_h = ncfg.get("cache_ttl_hours", 6)
    news_min = ncfg.get("news_min_count", 3)
    market_cached = (not force_news) and datastore.news_is_fresh(
        "market", ttl_h, 20, ncfg["lookback_hours"])
    pool = fetch_market_pool(sina_pages=2, page_size=50,
                             lookback_hours=ncfg["lookback_hours"],
                             polite_sleep=polite, force=force_news,
                             ttl_hours=ttl_h, min_count=20)
    if market_cached:
        market_articles = pool
        log.info("大盘新闻使用本地快讯缓存 %d 条（TTL 内，跳过 EM 大盘检索）", len(pool))
    else:
        market_articles = fetch_news(ncfg["global_keywords"], ncfg["global_articles"],
                                     ncfg["lookback_hours"], polite,
                                     fallback_pool=pool, pool_is_market=True)
    market_sent = aggregate_news(market_articles)
    quotes = get_realtime_quotes([sym, cfg["benchmark"].upper()])

    stock_pool = []
    cooldown_h = ncfg.get("retry_cooldown_hours", 3)
    if force_news or (datastore.news_should_fetch(
            sym, ttl_h, news_min, ncfg["lookback_hours"], cooldown_h)
            and datastore.enpool_fetch_due(cooldown_h)):
        try:
            stock_pool = fetch_stock_english_pool(lookback_hours=ncfg['lookback_hours'])
        except Exception as _spe:
            log.warning('美股个股英文权威源拉取失败: %r', _spe)
            stock_pool = []
        finally:
            datastore.mark_news_attempt("_enpool")
    w = {"symbol": sym, "aliases": aliases or []}
    r = _analyze_one(w, cfg, run_dir, recorder, bm, pool, bt_all, errors,
                      stock_pool=stock_pool,
                      run_ids=registry.enabled_ids(cfg), run_scope="enabled",
                      force_news=force_news)
    results = [r] if r else []
    return _finalize(cfg, recorder, run_id, run_dir, results, market_sent,
                     quotes, bt_all, errors, latest_name="latest_single.html",
                     write_latest_bt=False, single_symbol=sym,
                     write_latest_track=False)


def _render_live_charts(summ, catalog, run_dir, recorder, live_cache=None):
    """同一批次从不同位置开始出图，让多个组合分担真正需要画的图。"""
    jobs = []
    for mid, model in summ.items():
        if mid not in catalog:
            continue  # 离册股票历史可查，已归档模型不再生成曲线。
        for sym, info in model["per_symbol"].items():
            args = (sym, info["name"], info["dates"], info["cum"], info["roll"],
                    info["accuracy"], info["n_records"], info["n_verified"])
            path = run_dir / f"{mid}_{sym}_live.png"
            summary = f"[{model['model_name']}] {info['name']}({sym}) 实盘预测正确率日期曲线（累计/滚动）"
            jobs.append((path, args, summary))

    start = perf_counter()
    cache_dir, slot, groups = live_cache or (None, 0, 1)
    offset = len(jobs) * slot // groups
    rendered = {}
    try:
        for path, args, _ in jobs[offset:] + jobs[:offset]:
            rendered[path] = render_live_curve(args, path, cache_dir)
    finally:
        # 台账沿用原来的模型/股票顺序。出图中断时也登记已完成的文件。
        for path, _, summary in jobs:
            if path in rendered:
                recorder.register(path, "chart", summary)
    reused = sum(rendered.values())
    return {"drawn": len(jobs) - reused, "reused": reused, "seconds": perf_counter() - start}


def _sync_sizing_tracking(cfg, wf, run_date, frame_loader):
    """Record the signal's closed trading day; verification uses the run date."""
    from .daily_best import profile_name
    profile=profile_name(cfg)
    snap = (wf or {}).get('snap') or {}
    dates = (wf or {}).get('dates', [])
    if len(dates):
        rows = [{"sym": v["sym"], "mid": v["model"], "f": v["f"],
                 "side": v["dir"], "status": v["status"]} for v in snap.values()]
        total_long = sum(v['f'] for v in snap.values() if v['f'] > 0)
        total_short = sum(-v['f'] for v in snap.values() if v['f'] < 0)
        net = total_long - total_short
        sectors = {}
        for value in snap.values():
            if value['f'] > 0:
                sectors.setdefault(value['sector'], []).append(value['sym'])
        sizing_tracker.record_snapshot(rows, sectors, total_long, total_short,
                                       net, 1.0 - net, str(dates[-1])[:10],profile=profile)
    sizing_tracker.verify_snapshots(cfg, run_date, frame_loader,profile=profile)


def _finalize(cfg, recorder, run_id, run_dir, results, market_sent, quotes,
              bt_all, errors, latest_name, write_latest_bt,
              single_symbol: str | None = None, run_mode: str = "全模型积累模式",
              write_latest_track: bool = True, run_scope: str = "enabled",
              scope_ids=None, daily_frames=None, daily_conf=None,
              best_date: str | None = None,
              disable_extra: bool = False,
              write_latest: bool = True,
              shared_write: bool = True,
              live_cache: tuple[Path, int, int] | None = None,
              batch_daily_full: bool | None = None,
              current_only: bool = False) -> dict:
    """汇总、出图、渲染双报告、写 latest、登记清单。

    shared_write：是否写全局共享的实盘跟踪/信用/仓控文件。全组合并行时仅主 worker
    为 True，其余 worker 只读渲染，避免并行写竞争与丢失更新。"""
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    data_as_of = datastore.data_as_of() or "—"
    live_chart_stats = None
    sizing_stats = {}
    scope_ids = scope_ids or registry.enabled_ids(cfg)
    # 设置报告组合上下文：组合以传入 cfg 为准（全组合并行时每个子进程 cfg 不同），
    # 不重读全局 config，避免主进程切换 active 时子进程读到错误组合
    _cur_prof = cfg.get("active_profile") or "默认"
    _all_profs = list((cfg.get("profiles") or {}).keys()) or [_cur_prof]
    from .performance_report import latest_profile_batches, set_profile_context, set_profile_dir_map
    launch_plan = cfg.get("_launch_plan")
    if current_only or (launch_plan is not None and not disable_extra):
        history = latest_profile_batches(REPORTS_DIR, (p for p in _all_profs if p != _cur_prof), skip=run_dir)
        set_profile_dir_map({p: path.name for p, path in history.items()})
        shown = [p for p in _all_profs if p == _cur_prof or p in history]
        set_profile_context(_cur_prof, shown, historical=True)
    else:
        if not disable_extra:
            set_profile_dir_map(None)
        set_profile_context(_cur_prof, _all_profs)
    # 当前 active 组合的规范文件名（默认组合无后缀，其它组合带 _组合名）
    from .performance_report import profile_file as _pf
    fn_live = _pf("live", _cur_prof)
    fn_models = _pf("models", _cur_prof)
    fn_credit = _pf("credit", _cur_prof)
    fn_risk = _pf("risk", _cur_prof)
    fn_risk_live = _pf("risk_live", _cur_prof)
    fn_risk_credit = _pf("risk_credit", _cur_prof)
    run_meta = {"run_id": run_id, "benchmark": cfg["benchmark"],
                "errors": errors, "single": single_symbol, "run_mode": run_mode,
                "best_date": best_date,
                "prediction_output_source": "daily-output-v1",
                "prediction_history_kind": "rolling-reconstructed-v1"}
    if cfg.get('_factor_runtime'):
        run_meta['factor_pack'] = _factor_pack_context(cfg)
    publishes = launch_plan is None or launch_plan["publish"]
    shared_write = shared_write and publishes
    write_latest_track = write_latest_track and publishes
    if launch_plan is not None:
        returned = {mid for result in results for mid in result.get("model_predictions", {})}
        run_meta["launch_set"] = {**launch_plan, "prediction_report": list(scope_ids),
                                  "prediction_returned": [mid for mid in scope_ids if mid in returned],
                                  "symbols": [w["symbol"] for w in cfg["watchlist"]]}

    bt_paths = {}
    if bt_all["symbols"]:
        try:
            pooled_p = run_dir / "pooled_bt.png"
            plot_pooled_backtest(bt_all["pooled"], bt_all["symbols"], pooled_p)
            recorder.register(pooled_p, "chart",
                              ("单股" if single_symbol else "全股票池") +
                              "样本外预测成功率日期曲线与命中率对比")
            bt_html_p = run_dir / "backtest.html"
            bt_html_p.write_text(render_backtest_html(bt_all, generated_at),
                                 encoding="utf-8")
            recorder.register(bt_html_p, "report",
                              "模型可信度检验报告（walk-forward 回测、成功率日期曲线）")
            bt_md_p = run_dir / "backtest.md"
            bt_md_p.write_text(render_backtest_markdown(bt_all, generated_at),
                               encoding="utf-8")
            recorder.register(bt_md_p, "report", "模型可信度检验报告 Markdown 版")
            bt_paths = {"html": bt_html_p, "md": bt_md_p}
        except Exception:
            log.exception("回测报告生成失败（不影响主报告）")
    if launch_plan is not None:
        run_meta["weekly_comparison"] = bool(bt_paths)

    cred_summary = {
        "level": bt_all.get("pooled", {}).get("credibility_level"),
        "rule_hit": bt_all.get("pooled", {}).get("rule_hit_rate"),
        "ml_hit": bt_all.get("pooled", {}).get("ml_hit_rate"),
        "base_up": bt_all.get("pooled", {}).get("base_up_rate"),
        "n": bt_all.get("pooled", {}).get("n_points"),
    }

    summary = {"run_meta": run_meta, "generated_at": generated_at,
               "market_sentiment": {k: v for k, v in market_sent.items()
                                    if k != "articles"},
               "quotes": quotes, "results": results,
               "model_credibility": cred_summary}
    json_p = run_dir / "results.json"
    _save_json(json_p, summary)
    recorder.register(json_p, "report", "本次运行的全量结构化结果 JSON（评级/因子/收益/新闻/ML概率）")

    html_p = run_dir / "report.html"
    html_p.write_text(render_html(results, market_sent, run_meta, quotes,
                                  generated_at, cred_summary), encoding="utf-8")
    recorder.register(html_p, "report",
                      f"HTML {'单股' if single_symbol else '可视化分析'}报告（浏览器直接打开）")
    md_p = run_dir / "report.md"
    md_p.write_text(render_markdown(results, market_sent, run_meta, quotes,
                                    generated_at, cred_summary), encoding="utf-8")
    recorder.register(md_p, "report", "Markdown 版分析报告")

    def _redirect(target: str) -> str:
        return (f"<!DOCTYPE html><meta charset='utf-8'>"
                f"<meta http-equiv='Cache-Control' content='no-cache, no-store, must-revalidate'>"
                f"<meta http-equiv='Pragma' content='no-cache'>"
                f"<meta http-equiv='Expires' content='0'>"
                f"<meta http-equiv='refresh' content=\"0;url=./{run_id}/{target}\">")

    if write_latest:
        (REPORTS_DIR / latest_name).write_text(
            _redirect("report.html"), encoding="utf-8")
    if write_latest and write_latest_bt and publishes and bt_paths.get("html"):
        (REPORTS_DIR / "latest_backtest.html").write_text(
            _redirect("backtest.html"), encoding="utf-8")

    # ---------- 实盘预测跟踪：记录本次各模型判断 + 回验历史 + 模型×股票正确率页 ----------
    # 全组合并行：仅主 worker 写共享跟踪文件，其余 worker 只读，避免并行写竞争/丢失更新
    performance_warnings = []
    try:
        bt_horizon = int((cfg.get("backtest") or {}).get("main_horizon", 20))
        if shared_write:
            try:
                live_tracker.record_predictions(results, horizon=bt_horizon,
                                                run_scope=run_scope)
                _active_syms = {w["symbol"].upper() for w in cfg["watchlist"]}
                _active_syms.add(cfg.get("benchmark", "SPY").upper())
                live_tracker.verify_predictions(get_daily_kline,
                                                cfg["network"].get("polite_sleep_sec", 0.8),
                                                active_symbols=_active_syms,
                                                refresh_missing=batch_daily_full is None)
            except OSError as exc:
                # 原子替换失败时保留旧台账，继续用可读的记录生成表现页。
                msg = f"实盘记录写入未完成，按已有记录出页：{exc!r}"
                performance_warnings.append(msg)
                log.warning("%s", msg)
        summ = live_tracker.build_summary() if publishes else {}
        # ---- 模型信用分（v7.0 双成分：能力分=样本外回测，实盘分=跟踪兑现，按样本量加权合成）----
        from . import credit_score
        capability = {}
        if bt_all:
            if shared_write:
                try:
                    capability = credit_score.build_capability(bt_all)
                    credit_score.save_capability(capability)
                except Exception as _ce:
                    log.warning("能力分计算失败（不影响实盘分）：%r", _ce)
            else:
                # New factor signals require their own capability scores; never borrow the formal pack's scores.
                capability = (credit_score.build_capability(bt_all) if cfg.get('_factor_runtime')
                              else credit_score.load_capability())
        if shared_write:
            credit, credit_hist, credit_updated = credit_score.maybe_score(
                cfg, summ, bt_all.get("pooled") if bt_all else None,
                capability=capability,
                as_of=(data_as_of if data_as_of != "—" else None))
        else:
            # 非主 worker：只读计算当前信用分，不写 current_credit/history
            credit = credit_score.compute_scores(
                summ, bt_all.get("pooled") if bt_all else None,
                capability=capability)
            credit_hist = credit_score.load_history().to_dict("records") if publishes else []
            credit_updated = False
        cp = run_dir / "credit_history.png"
        from .launch_sets import PREDICTION, archived
        _archived = archived(cfg, PREDICTION)
        _cat = {mid: spec for mid, spec in registry.catalog().items()
                if mid not in _archived and (publishes or mid in scope_ids)}
        model_names = {m: (_cat.get(m, {}).get("name") or mi.get("name", m))
                       for m, mi in MODELS.items()}
        for _m, _sp in _cat.items():  # 插件模型信用分曲线也用中文全称
            model_names.setdefault(_m, _sp.get("name", _m))
        plot_credit_history(credit_hist, model_names, cp)
        recorder.register(cp, "chart",
                          "各模型信用分随时间变化曲线（实盘跟踪页用；实盘已验证结果，每自然日重评并追加节点）")
        if credit_score.HISTORY_CSV.exists():
            recorder.register(credit_score.HISTORY_CSV, "raw_data",
                              "模型信用分历史快照 CSV（日期/模型/分数/等级/样本数）")
        live_chart_stats = _render_live_charts(summ, _cat, run_dir, recorder, live_cache)
        log.info("实盘曲线：新绘 %d，复用 %d，耗时 %.1f 秒",
                 live_chart_stats["drawn"], live_chart_stats["reused"], live_chart_stats["seconds"])
        live_html = run_dir / fn_live
        live_html.write_text(live_report.render_live_html(summ, generated_at,
                                                         fn_models,
                                                         credit=credit,
                                                         data_as_of=data_as_of,
                                                         scope_ids=scope_ids,
                                                         model_catalog=registry.catalog()),
                             encoding="utf-8")
        recorder.register(live_html, "report",
                          "实盘预测跟踪报告（先选模型再选股票，各模型正确率曲线与判断记录分开）")
        if live_tracker.LOG_CSV.is_file():
            recorder.register(live_tracker.LOG_CSV, "raw_data",
                              "实盘预测日志 CSV：每日每股每模型首次判断（方向/模型分/概率）+ 后续20交易日回验对错")
        if write_latest and write_latest_track:
            (REPORTS_DIR / "latest_live.html").write_text(
                _redirect(fn_live), encoding="utf-8")
        _live_ids = [m for m in scope_ids if m in summ]
        log.info("实盘跟踪（scope=%s）：%d 个模型，总记录 %d，已验证 %d",
                 run_scope, len(_live_ids),
                 sum(summ[m]["overall"]["n_records"] for m in _live_ids),
                 sum(summ[m]["overall"]["n_verified"] for m in _live_ids))

        # 模型对比页（历史回测命中率 + 实盘正确率）
        if bt_all.get("symbols") or launch_plan is not None:
            if bt_all.get("symbols"):
                cmp_p = run_dir / "model_compare.png"
                plot_model_compare(bt_all["pooled"], cmp_p)
                recorder.register(cmp_p, "chart",
                                  "各预测模型历史 walk-forward 样本外命中率对比图")
            models_html = run_dir / fn_models
            models_html.write_text(
                render_models_html(bt_all, summ,
                                   cfg.get("active_model", "ensemble"),
                                   generated_at, credit=credit,
                                   data_as_of=data_as_of,
                                   scope_ids=scope_ids,
                                   model_catalog=registry.catalog(),
                                   run_scope=run_scope,
                                   results=results,
                                   daily_frames=daily_frames,
                                   daily_conf=daily_conf,
                                   best_date=best_date),
                encoding="utf-8")
            recorder.register(models_html, "report",
                              "模型对比页：五模型方法论/历史命中率/实盘正确率/分股分模型表格")
            if write_latest and write_latest_track:
                (REPORTS_DIR / "latest_models.html").write_text(
                    _redirect(fn_models), encoding="utf-8")

            # 模型信用分汇总页（网页版，v8.0.7）
            credit_html = run_dir / fn_credit
            credit_html.write_text(
                credit_report.render_credit_html(
                    credit, capability, generated_at,
                    data_as_of=data_as_of,
                    model_catalog=_cat),
                encoding='utf-8')
            recorder.register(credit_html, 'report',
                '模型信用分汇总：各模型加减分缘由/强弱项/对报告影响（网页版）')
            if write_latest and write_latest_track:
                (REPORTS_DIR / "latest_credit.html").write_text(
                    _redirect(fn_credit), encoding="utf-8")

            # 模型表现中心（v8.1.x）：三独立页顶部共享 tab 条（普通链接导航，不用 iframe）
            perf_html = run_dir / "performance.html"
            perf_html.write_text(performance_redirect(), encoding="utf-8")
            recorder.register(perf_html, "report",
                "模型表现中心入口：默认跳模型对比，三页顶部共享 tab 条切换（无 iframe）")
            if write_latest and write_latest_track:
                (REPORTS_DIR / "latest_performance.html").write_text(
                    _redirect(fn_models), encoding="utf-8")

            # ===== 仓控模型总表现（v8.9.0）：risk / risk_live / risk_credit =====
            import pandas as _pd
            from .daily_best import frames_dir, sync_daily_best
            from .launch_sets import resolve, signal_config
            from .sizing_methods import method_ids
            from .sizing_report import render_risk_unavailable
            from .sizing_shadow import IDS as shadow_ids
            selected = method_ids() if launch_plan is None else launch_plan["sizing"]
            scfg = signal_config(cfg if launch_plan is not None else resolve(cfg))
            sizing_frames = daily_frames if daily_frames is not None else sync_daily_best(scfg)["frames"]
            wf = _run_sizing_selection(cfg, sizing_frames, selected, sizing_stats) if selected else None
            if (wf is not None and launch_plan is not None and publishes
                    and all(mid in wf["targets"] for mid in shadow_ids)):
                try:
                    from .sizing_shadow import record_scoped as _record_shadow
                    wf["shadow_status"] = _record_shadow(cfg, wf, sizing_frames)
                except Exception as exc:
                    wf["shadow_error"] = str(exc)
                    log.warning("组合 %s 的影子记录本次未更新：%s", _cur_prof, exc)
            # 二次基金预测：用本组合最新 kelly_conf5 净值更新对应基金并回测
            # （按组合隔离目录，全组合子进程各自不同组合，无写竞争）
            if wf is not None and publishes and "kelly_conf5" in selected:
                try:
                    from . import fund_service as _FSVC
                    _FSVC.update_fund(_cur_prof, cfg, wf=wf)
                except Exception:
                    log.exception("基金净值更新/回测失败（不影响主流程）")
            curve_png = run_dir/"sizing_curve.png"
            _single_curves = []
            if wf is not None:
                wf["launch_plan"] = launch_plan
                _single_curves = plot_sizing_curves(wf, curve_png)
                recorder.register(curve_png, "chart", "本启动集的仓控净值总览及对照基准")
            for _sp in _single_curves:
                recorder.register(_sp, "chart",
                    f"仓控模型 {_sp.stem} 单模型 walk-forward 净值曲线")
            _run_date = f"{run_id[:4]}-{run_id[4:6]}-{run_id[6:8]}"
            # 表①当日快照与 sizing_tracker 记录统一用日度 wf['snap']（与表②③同源，不用周度 build_kelly）
            tracking_enabled = publishes and sizing_tracker.SIZING_MODEL in selected
            if shared_write and tracking_enabled:
                def _frame_loader(sym):
                    p = frames_dir(scfg)/f"{sym}.csv"
                    return _pd.read_csv(p) if p.exists() else None
                _sync_sizing_tracking(cfg, wf, _run_date, _frame_loader)
            _size_live = sizing_tracker.build_sizing_summary(profile=_cur_prof) if tracking_enabled else {}

            risk_p = run_dir/fn_risk
            risk_p.write_text(
                render_risk_html(cfg.get("active_model", "ensemble"), generated_at,
                                 data_as_of, scope_ids, results=results, wf=wf, frames=sizing_frames)
                if wf is not None else render_risk_unavailable("risk", launch_plan, "本启动集只运行预测模型。"),
                encoding="utf-8")
            recorder.register(risk_p, "report",
                "仓控模型对比/仓控风险率：当前仓位建议＋walk-forward回验")
            rlive_p = run_dir/fn_risk_live
            rlive_p.write_text(
                render_risk_live_html(generated_at, data_as_of, _size_live)
                if tracking_enabled else render_risk_unavailable(
                    "risk_live", launch_plan, "分数凯利的跟踪记录使用原有日常预测名单和日常启动集。"),
                encoding="utf-8")
            recorder.register(rlive_p, "report",
                "仓控真实跟踪：建议组合快照＋4周实际回验")
            rcredit_p = run_dir/fn_risk_credit
            rcredit_p.write_text(
                render_risk_credit_html(generated_at, data_as_of, _sizing_credit(wf, _size_live))
                if sizing_tracker.SIZING_MODEL in selected else render_risk_unavailable(
                    "risk_credit", launch_plan, "仓控信用分使用分数凯利。本启动集没有选该模型。"),
                encoding="utf-8")
            recorder.register(rcredit_p, "report",
                "仓控信用分：夏普/回撤/年化＋真实样本贝叶斯收缩")
            if write_latest and write_latest_track:
                for _name, _tgt in (("latest_risk.html", fn_risk),
                                    ("latest_risk_live.html", fn_risk_live),
                                    ("latest_risk_credit.html",
                                     fn_risk_credit)):
                    (REPORTS_DIR/_name).write_text(
                        _redirect(_tgt), encoding="utf-8")
    except Exception as exc:
        performance_warnings.append(f"模型表现页生成未完成：{exc!r}")
        log.exception("实盘跟踪报告生成失败（不影响主报告）")

    # 多组合：为其它有数据的组合生成独立完整报告。
    # 全组合并行模式下 disable_extra=True：每个组合各自独立跑，无需互相渲染，避免重复与嵌套。
    if not (disable_extra or current_only or launch_plan is not None or not publishes):
        try:
            _generate_extra_profile_reports(
                cfg, run_dir, bt_all, summ, generated_at,
                data_as_of, credit, results, recorder, capability)
        except Exception:
            log.exception("多组合报告生成失败（不影响主报告）")

    # 通用表格缩放：自动给本批次每个报告页的所有表格加 －/＋/重置（模型/股票增多也无需逐表改）
    if cfg.get('_factor_runtime'):
        _page,_badge,_label=_factor_pack_artifacts(cfg,run_meta['factor_pack'])
        _factor_page = run_dir/'factor_pack.html'
        _factor_page.write_text(_page,encoding='utf-8')
        recorder.register(_factor_page,'report',_label)
        for _file in run_dir.glob('*.html'):
            _content = _file.read_text(encoding='utf-8')
            if 'factor-pack-context' not in _content:
                import re as _re
                _content = _re.sub(r'(<body\b[^>]*>)',lambda match:match[0]+_badge,_content,count=1,flags=_re.I) if _re.search(r'<body\b',_content,_re.I) else _badge+_content
                _file.write_text(_content,encoding='utf-8')
    try:
        from .table_zoom import inject as _tz_inject
        for _hp in run_dir.glob("*.html"):
            _s = _hp.read_text(encoding="utf-8")
            _ns = _tz_inject(_s)
            if _ns != _s:
                _hp.write_text(_ns, encoding="utf-8")
    except Exception:
        log.exception("表格缩放注入失败（不影响报告）")

    # 二次基金预测：主进程统一渲染基金报告（子进程 write_latest=False 跳过，避免并行写竞争）
    if (write_latest and publishes
            and (launch_plan is None or "kelly_conf5" in launch_plan["sizing"])):
        try:
            from . import fund_service as _FSVC
            _FSVC.render_existing(cfg, profiles=[_cur_prof] if current_only else None)
        except Exception:
            log.exception("基金报告渲染失败（不影响主流程）")

    return {"run_id": run_id, "run_dir": run_dir, "results": results,
            "market_sent": market_sent, "quotes": quotes, "errors": errors,
            "html_path": html_p, "md_path": md_p,
            "bt_html_path": bt_paths.get("html"), "bt_all": bt_all,
            "live_chart_stats": live_chart_stats, "sizing_stats": sizing_stats,
            "performance_warnings": performance_warnings}

def _redirect_html(run_id: str, target: str) -> str:
    """生成 reports 级重定向页：跳到 ./run_id/target。"""
    return (f"<!DOCTYPE html><meta charset='utf-8'>"
            f"<meta http-equiv='Cache-Control' content='no-cache, no-store, must-revalidate'>"
            f"<meta http-equiv='Pragma' content='no-cache'>"
            f"<meta http-equiv='Expires' content='0'>"
            f"<meta http-equiv='refresh' content=\"0;url=./{run_id}/{target}\">")


def write_latest_entry(run_id: str, target: str = "report.html",
                       name: str = "latest.html") -> None:
    """主进程统一写 reports/latest.html 入口（全组合并行时子进程跳过，避免写竞争）。"""
    (REPORTS_DIR / name).write_text(
        _redirect_html(run_id, target), encoding="utf-8")


PROFILE_WORKERS = 8  # 多组合仓控并行度（同时最多跑的组合数，避免占满整机）


def _run_sizing_selection(cfg, frames, selected, status,*,market=True):
    from time import perf_counter
    from .launch_sets import signal_config
    from .sizing_cache import cached_walkforward
    from .sizing_daily import run_daily_walkforward
    from .sizing_methods import method_ids

    if selected == method_ids() and market:
        return cached_walkforward(signal_config(cfg), frames, status=status)
    start = perf_counter()
    wf = run_daily_walkforward(cfg, frames, methods=selected,history_policy='execution20',market=market)
    status.update(hit=False, seconds=perf_counter() - start)
    return wf


def _profile_wf_worker(cfg, frames):
    """进程池顶层 worker：只算单个组合的仓控 walk-forward（纯 CPU、无全局状态依赖）。"""
    from .sizing_cache import cached_walkforward
    # 子进程内强制方法串行：本进程已在跨组合进程池中，避免嵌套并行过度订阅
    return cached_walkforward(cfg, frames=frames, method_workers=1)


def _all_profiles_worker(task):
    """全组合并行顶层 worker：在子进程内跑单个组合的完整"启用集积累"。
    子进程接收已准备的行情/预测底稿与本组日度帧。仓控方法串行，避免嵌套进程池；
    不 flush 共享 manifest，只把 records 带回主进程。
    dir_map 用于让组合标签条生成跨批次目录链接（各组合独立目录，同目录相对链接会 404）。
    is_main_worker 为 True 的组合负责写全局共享跟踪/信用/仓控文件，其余只读。
    返回 (prof, out, records)；单组合异常被隔离，不影响其它组合。"""
    cfg, run_id, prof, dir_map, is_main_worker, cache_dir, batch = task
    cfg.setdefault("performance", {})["parallel_workers"] = 1
    from .manifest import ManifestRecorder
    from .performance_report import set_profile_dir_map
    set_profile_dir_map(dir_map)
    recorder = ManifestRecorder(run_id)
    try:
        if "error" in batch["daily"]:
            raise ValueError(batch["daily"]["error"])
        out = run_pipeline(cfg, recorder, mode="all", scope="enabled",
                           run_id=run_id, disable_extra=True,
                           write_latest=False,
                           shared_write=is_main_worker,
                           live_cache=(cache_dir, list(dir_map).index(prof), len(dir_map)) if cache_dir else None,
                           batch=batch)
    except Exception as e:
        log.exception("全组合模式中组合「%s」失败", prof)
        out = {"error": repr(e), "run_id": run_id}
    return prof, out, list(recorder.records)


def _generate_extra_profile_reports(cfg, run_dir, bt_all, summ, generated_at,
                                    data_as_of, credit, results, recorder,
                                    capability=None):
    """为除 active 外已有 frames 的组合生成独立完整报告（6 个页面）：
    models/live/credit/risk/risk_live/risk_credit 各自带 _组合名 后缀。
    预测不重跑；仓控 walk-forward 用进程池并行（PROFILE_WORKERS 路），渲染在主进程串行。"""
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from .model_pool import list_profiles, get_profile_models
    from .daily_best import load_profile_frames, ensure_profile_conf
    from .performance_report import set_profile_context, profile_file
    cur, profs = list_profiles()
    cat_order = registry.catalog_order()

    # 阶段1：收集除当前 active 外所有组合的输入（active 已由主流程生成，避免重复）
    jobs = []
    for prof in profs:
        if prof == cur:
            continue
        frames = load_profile_frames(prof)
        if not frames:
            continue  # 该组合还没跑过、无数据，跳过
        pids = [m for m in cat_order if m in get_profile_models(prof)]
        if not pids:
            continue
        pconf = ensure_profile_conf(
            prof, frames, pids,
            symbols=[w["symbol"] for w in cfg["watchlist"]])
        dates = [str(fr["date"].max()) for fr in frames.values()
                 if "date" in fr.columns and len(fr)]
        best_date = max(dates) if dates else None
        jobs.append({"prof": prof, "frames": frames, "pids": pids,
                     "pconf": pconf, "best_date": best_date})

    # 阶段2：进程池并行算各组合仓控（单组合失败不影响其它）
    wf_map = {}
    if jobs:
        try:
            with ProcessPoolExecutor(max_workers=PROFILE_WORKERS) as ex:
                futs = {ex.submit(_profile_wf_worker, cfg, j["frames"]):
                        j["prof"] for j in jobs}
                for fut in as_completed(futs):
                    prof = futs[fut]
                    try:
                        wf_map[prof] = fut.result()
                    except Exception:
                        log.exception("组合「%s」仓控计算失败（跳过该组合）", prof)
        except Exception:
            log.exception("进程池启动失败，多组合仓控回退跳过（不影响主报告）")

    # 阶段3：主进程串行渲染各组合（依赖全局组合上下文，不能放子进程）
    try:
        for j in jobs:
            prof = j["prof"]
            frames, pids, pconf = j["frames"], j["pids"], j["pconf"]
            set_profile_context(prof, profs)
            # 模型对比页
            mhtml = render_models_html(
                bt_all, summ, cfg.get("active_model", "ensemble"), generated_at,
                credit=credit, data_as_of=data_as_of, scope_ids=pids,
                model_catalog=registry.catalog(), run_scope="enabled",
                results=results, daily_frames=frames, daily_conf=pconf,
                best_date=j["best_date"])
            mp = run_dir / profile_file("models", prof)
            mp.write_text(mhtml, encoding="utf-8")
            recorder.register(mp, "report", f"模型对比页·组合「{prof}」")
            # 实盘跟踪页
            lhtml = live_report.render_live_html(
                summ, generated_at, profile_file("models", prof),
                credit=credit, data_as_of=data_as_of, scope_ids=pids,
                model_catalog=registry.catalog())
            lp = run_dir / profile_file("live", prof)
            lp.write_text(lhtml, encoding="utf-8")
            recorder.register(lp, "report", f"实盘跟踪页·组合「{prof}」")
            # 模型信用分页
            chtml = credit_report.render_credit_html(
                credit, capability or {}, generated_at,
                data_as_of=data_as_of, model_catalog=registry.catalog())
            cp = run_dir / profile_file("credit", prof)
            cp.write_text(chtml, encoding="utf-8")
            recorder.register(cp, "report", f"模型信用分页·组合「{prof}」")
            wf = wf_map.get(prof)
            if wf is not None:
                rp = run_dir / profile_file("risk", prof)
                rp.write_text(render_risk_html(
                    cfg.get("active_model", "ensemble"), generated_at,
                    data_as_of, pids, results=results, wf=wf,
                    frames=frames), encoding="utf-8")
                recorder.register(rp, "report", f"仓控对比页·组合「{prof}」")
                size_live = sizing_tracker.build_sizing_summary(profile=prof)
                rlp = run_dir / profile_file("risk_live", prof)
                rlp.write_text(render_risk_live_html(
                    generated_at, data_as_of, size_live), encoding="utf-8")
                recorder.register(rlp, "report", f"仓控跟踪页·组合「{prof}」")
                rc = _sizing_credit(wf, size_live)
                rcp = run_dir / profile_file("risk_credit", prof)
                rcp.write_text(render_risk_credit_html(
                    generated_at, data_as_of, rc), encoding="utf-8")
                recorder.register(rcp, "report", f"仓控信用分页·组合「{prof}」")
    finally:
        # 恢复上下文为本次运行组合
        set_profile_context(cur, profs)
