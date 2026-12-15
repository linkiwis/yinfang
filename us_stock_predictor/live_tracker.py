"""实盘预测跟踪（live tracker）：记录每次运行各模型对每股的判断，日后真实行情回验对错。

多模型版：同一交易日、每股、每个模型各记第一次（key=日期|股票|模型），
不同模型的记录完全分开，互不混淆。回验口径与历史回测一致（纯模型方向，
对照未来 horizon 个交易日真实涨跌）。

数据：data/live_tracker/predict_log.csv
"""
from __future__ import annotations

import logging
from datetime import datetime

import pandas as pd

from .config import DATA_DIR
from .models import MODELS

log = logging.getLogger("live_tracker")

MODEL_VERSION = "live-tracker/2.1"
LIVE_DIR = DATA_DIR / "live_tracker"
LOG_CSV = LIVE_DIR / "predict_log.csv"
COLS = ["key", "recorded_at", "predict_date", "symbol", "name", "model_id",
        "run_scope", "model_name", "model_version", "rating", "direction", "total_score",
        "ml_prob_20d", "confidence", "horizon", "close_at_predict", "verified",
        "result_up", "verify_date", "future_close", "future_ret", "correct",
        "horizon_short", "verified_short", "result_up_short", "verify_date_short",
        "future_close_short", "future_ret_short", "correct_short"]

SHORT_HORIZON_DEFAULT = 5


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    if "model_id" not in df.columns:  # v1 旧表迁移
        df["model_id"] = "legacy"
    for c in COLS:
        if c not in df.columns:
            df[c] = ""
    df = df[COLS]
    # 回写列在“尚无任何验证记录”时会被 pandas 读成 float64（全 NaN），
    # 届时写入日期字符串会触发 TypeError，故统一为 object 以兼容 空/数字/字符串。
    for c in ("result_up", "verify_date", "future_close", "future_ret", "correct",
              "result_up_short", "verify_date_short", "future_close_short",
              "future_ret_short", "correct_short"):
        df[c] = df[c].astype(object)
    # 历史记录（短周期功能上线前落库）horizon_short 为空，回填默认 5，
    # 使每行短周期口径整齐（verify 另有兜底，这里保证数据与展示一致）；legacy 不参与展示。
    if "horizon_short" in df.columns:
        is_blank = df["horizon_short"].apply(
            lambda x: x == "" or x is None or (isinstance(x, float) and pd.isna(x)))
        df.loc[is_blank & (df["model_id"] != "legacy"), "horizon_short"] = SHORT_HORIZON_DEFAULT
    return df


def _as_int(v, default: int) -> int:
    """安全取整数周期，空值/NaN/非法值回退 default。"""
    try:
        if v is None or v == "" or (isinstance(v, float) and pd.isna(v)):
            return default
        return int(float(v))
    except (TypeError, ValueError):
        return default


def _read() -> pd.DataFrame:
    from .safeio import read_csv_or_recover
    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    # 损坏时隔离坏文件并从 .bak 恢复，绝不静默回空后覆盖原件
    return read_csv_or_recover(
        LOG_CSV, empty=pd.DataFrame(columns=COLS),
        required_cols=["key", "symbol"], normalizer=_normalize)


def _write(df: pd.DataFrame) -> None:
    """写前备份上一好版本(.bak)，再临时文件 + os.replace 原子替换。"""
    from .safeio import atomic_write_csv
    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    atomic_write_csv(LOG_CSV, df)


def record_predictions(results: list[dict], horizon: int = 20,
                       short_horizon: int = SHORT_HORIZON_DEFAULT,
                       run_scope: str = "enabled") -> tuple[int, int]:
    """落库当次各模型对每股的判断；同一 日期+股票+模型 只记第一次。

    run_scope 标记本次来源：enabled=日常启用集运行，all=全池积累（含未启用/插件）；
    记录始终按 model_id 隔离，不同模型绝不混算，scope 仅作来源追溯。
    """
    df = _read()
    have = set(df["key"]) if len(df) else set()
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    try:  # 记录算法指纹，便于区分“某模型算法被替换前后”的记录
        from .backtest import algo_fingerprint
        model_ver = f"{MODEL_VERSION}#{algo_fingerprint()}"
    except Exception:
        model_ver = MODEL_VERSION
    new_rows, skipped = [], 0
    for r in results:
        sym, snap = r["symbol"], r["snapshot"]
        pdate = snap.get("date")
        if not pdate:
            continue
        close0 = snap.get("close")
        for mid, mp in (r.get("model_predictions") or {}).items():
            key = f"{pdate}|{sym}|{mid}"
            if key in have:
                skipped += 1
                continue
            prob = mp.get("prob20")
            new_rows.append({
                "key": key, "recorded_at": now, "predict_date": pdate,
                "symbol": sym, "name": r.get("name", sym),
                "model_id": mid,
                "run_scope": run_scope,
                "model_name": (mp.get("model_name")
                               or MODELS.get(mid, {}).get("name", mid)),
                "model_version": model_ver,
                "rating": mp.get("rating", ""),
                "direction": mp.get("direction", 0),
                "total_score": mp.get("score"),
                "ml_prob_20d": prob,
                "confidence": round(abs(float(prob) - 0.5) * 2, 2) if prob is not None else "",
                "horizon": horizon, "close_at_predict": close0,
                "verified": 0, "result_up": "", "verify_date": "",
                "future_close": "", "future_ret": "", "correct": "",
                "horizon_short": short_horizon, "verified_short": 0,
                "result_up_short": "", "verify_date_short": "",
                "future_close_short": "", "future_ret_short": "", "correct_short": "",
            })
            have.add(key)
    if new_rows:
        out = pd.concat([df, pd.DataFrame(new_rows, columns=COLS)], ignore_index=True)
        _write(out)
        log.info("实盘预测记录：新增 %d 条（跨模型），跳过重复 %d 条",
                 len(new_rows), skipped)
    return len(new_rows), skipped


def verify_predictions(get_kline, polite: float = 0.0,
                       active_symbols: set | None = None, *, refresh_missing: bool = True) -> tuple[int, int]:
    """拉最新日K，回写主验证(20交易日)与短周期早警(5交易日)。返回(主验证数, 短验证数)。

    active_symbols：在册股票集合（watchlist + benchmark）。离册股（不在集合内）的
    未验证记录一律冻结——不联网补齐、不回验（历史记录保留、 live 页仍可查），避免
    已归档的离册股 daily 被回验逻辑重新联网拉回（D1，配合 C2/C3）。
    全组合已在主进程采集时传 refresh_missing=False，直接使用落盘后的全量日K。
    """
    df = _read()
    if df.empty:
        return 0, 0
    need = df[(df["verified"] != 1) | (df["verified_short"] != 1)]
    if need.empty:
        return 0, 0
    if active_symbols is None:
        try:
            from .watchlist import symbols as _wl_symbols
            from .config import load_config as _load_cfg
            active_symbols = set(_wl_symbols())
            active_symbols.add(_load_cfg().get("benchmark", "SPY"))
        except Exception:
            active_symbols = None
    updated_main = updated_short = 0
    max_short_seen = SHORT_HORIZON_DEFAULT
    for sym, grp in need.groupby("symbol"):
        if active_symbols is not None and sym not in active_symbols:
            continue
        # 周期逐行取（不同批次可能配置不同），按本组最大周期拉够 K 线
        h_main = grp["horizon"].apply(lambda x: _as_int(x, 20)).max()
        h_short = grp["horizon_short"].apply(lambda x: _as_int(x, SHORT_HORIZON_DEFAULT)).max()
        max_short_seen = max(max_short_seen, int(h_short))
        # 用【全量本地K线】回验：旧法固定取最近约100根(tail)，较早的未验证记录会被
        # 挤出窗口、长期漏验饿死。本地落后于最近收盘日时先触发一次增量补齐(已upsert本地)，
        # 联网失败也用本地全量、能验多少验多少，绝不因单源故障丢整组。
        from . import datastore as _ds
        kdf = _ds.load_kline(sym)
        _exp = _ds.latest_closed_trading_day()
        _last = kdf["date"].max().date() if kdf is not None and not kdf.empty else None
        if refresh_missing and (_last is None or _last < _exp):
            try:
                get_kline(sym, int(max(h_main, h_short) + 80), polite)
            except Exception as e:
                log.warning("验证阶段增量拉取 %s 失败（改用本地全量）：%r", sym, e)
            kdf = _ds.load_kline(sym)
        if kdf is None or kdf.empty:
            log.warning("验证阶段 %s 无可用K线，跳过本组", sym)
            continue
        kdf = kdf.copy()
        # Q3-(c)：verify 一律在前复权序列上判方向，拆分日按复权涨跌、不误记方向错误
        from . import corporate_actions as _ca
        kdf = _ca.apply_adjustments(kdf, sym)
        kdf["date"] = pd.to_datetime(kdf["date"]).dt.strftime("%Y-%m-%d")
        date_index = {d: i for i, d in enumerate(kdf["date"])}
        dates = list(kdf["date"])
        closes = list(kdf["close"])
        for idx, row in grp.iterrows():
            i = date_index.get(row["predict_date"])
            if i is None:
                continue
            # 基准统一用同一份（前复权）K线在记录日的收盘，避免存储价与未来价复权口径漂移
            close0 = float(closes[i])
            stored = row.get("close_at_predict")
            try:
                if stored not in ("", None) and not pd.isna(stored) and abs(float(stored) / close0 - 1) > 0.02:
                    log.info("%s %s 记录收盘 %.2f 与现序列 %.2f 差异>2%%，以现序列为准回验",
                             sym, row["predict_date"], float(stored), close0)
            except (TypeError, ValueError):
                pass
            direction = _as_int(row.get("direction"), 0)
            horizon = _as_int(row.get("horizon"), 20)
            sh = _as_int(row.get("horizon_short"), SHORT_HORIZON_DEFAULT)
            # 主验证（horizon 个交易日）
            if row["verified"] != 1 and i + horizon < len(dates):
                future_close = float(closes[i + horizon])
                result_up = 1 if future_close > close0 else 0
                correct = "" if direction == 0 else int((result_up == 1) == (direction == 1))
                df.loc[idx, ["verified", "result_up", "verify_date",
                             "future_close", "future_ret", "correct"]] = [
                    1, result_up, dates[i + horizon], round(future_close, 4),
                    round((future_close / close0 - 1) * 100, 2), correct]
                updated_main += 1
            # 短周期早警（先到先判，问题早暴露）
            if row["verified_short"] != 1 and i + sh < len(dates):
                future_close = float(closes[i + sh])
                result_up_short = 1 if future_close > close0 else 0
                correct_short = "" if direction == 0 else int((result_up_short == 1) == (direction == 1))
                df.loc[idx, ["verified_short", "result_up_short", "verify_date_short",
                             "future_close_short", "future_ret_short", "correct_short"]] = [
                    1, result_up_short, dates[i + sh], round(future_close, 4),
                    round((future_close / close0 - 1) * 100, 2), correct_short]
                updated_short += 1
    if updated_main or updated_short:
        _write(df)
    log.info("实盘预测回验：主验证(20日) %d 条，短周期早警(%d日) %d 条",
             updated_main, max_short_seen, updated_short)
    return updated_main, updated_short


def _correct_series(grp: pd.DataFrame, col: str) -> list[int]:
    ok = grp[grp["verified_short" if col == "correct_short" else "verified"] == 1]
    ok = ok[ok[col].isin([0, 1, "0", "1"])]
    return [int(x) for x in ok[col]]


def _symbol_block(grp: pd.DataFrame) -> dict:
    grp = grp.sort_values("predict_date")
    # 日期与正确率必须同源：只取已验证且有明确对错（correct∈{0,1}）的记录，
    # 中性预测（correct 为空）不计入正确率，也不进日期轴，避免曲线点与日期错位。
    v_ok = grp[(grp["verified"] == 1) & grp["correct"].isin([0, 1, "0", "1"])]
    v_seq = [int(x) for x in v_ok["correct"]]
    v_dates = list(v_ok["predict_date"])
    cum, s = [], 0
    for j, v in enumerate(v_seq):
        s += v
        cum.append(round(s / (j + 1) * 100, 1))
    roll_w, roll = 10, []
    for j in range(len(v_seq)):
        seg = v_seq[max(0, j - roll_w + 1):j + 1]
        roll.append(round(sum(seg) / len(seg) * 100, 1))
    sv = _correct_series(grp, "correct_short")
    return {
        "name": grp["name"].iloc[0],
        "n_records": len(grp), "n_verified": len(v_seq),
        "n_correct": sum(v_seq),
        "accuracy": round(sum(v_seq) / len(v_seq) * 100, 1) if v_seq else None,
        "n_short": len(sv), "n_short_correct": sum(sv),
        "short_accuracy": round(sum(sv) / len(sv) * 100, 1) if sv else None,
        "dates": v_dates, "cum": cum, "roll": roll,
        "rows": grp.to_dict("records"),
    }


def build_summary() -> dict:
    """两层结构：{model_id: {overall:{}, per_symbol:{sym: block}}}。"""
    return build_summary_from_df(_read())


def build_summary_from_df(df: pd.DataFrame) -> dict:
    """同 build_summary，但对给定（可已按交易日回放/过滤）的 predict_log DataFrame 构造。"""
    from . import model_registry as _registry
    _catalog = _registry.catalog()
    out: dict[str, dict] = {}
    if df is None or df.empty:
        return out
    for mid, gm in df.groupby("model_id"):
        per_symbol = {sym: _symbol_block(gs) for sym, gs in gm.groupby("symbol")}
        scored = gm[(gm["verified"] == 1) & gm["correct"].isin([0, 1, "0", "1"])]
        v = [int(x) for x in scored["correct"]]
        scored_s = gm[(gm["verified_short"] == 1) & gm["correct_short"].isin([0, 1, "0", "1"])]
        vs = [int(x) for x in scored_s["correct_short"]]
        out[mid] = {
            "model_id": mid,
            "model_name": ((_catalog.get(mid) or {}).get("name")
                           or MODELS.get(mid, {}).get("name", str(mid))),
            "overall": {
                "n_records": int(len(gm)),
                "n_verified": len(v), "n_correct": sum(v),
                "accuracy": round(sum(v) / len(v) * 100, 1) if v else None,
                "n_short": len(vs), "n_short_correct": sum(vs),
                "short_accuracy": round(sum(vs) / len(vs) * 100, 1) if vs else None,
                "start_date": str(gm["predict_date"].min()),
            },
            "per_symbol": per_symbol,
        }
    return out


# ---- best 选用模型“近期连续失灵 / 股性突变”警报（只标记、不拒绝、不自动换模型）----
STREAK_MIN_N      = 10   # 该股×该模型近期已5日验证且有方向样本 ≥10 才评（样本门，防小样本误报）
STREAK_WARN       = 3    # 连续失误 ≥3 且近期收缩命中率低 → 警告
STREAK_SEVERE     = 5    # 连续失误 ≥5（或 ≥4 且命中率极低）→ 严重
STREAK_WARN_HIT   = 45.0 # 警告线：近期收缩命中率 <45%
STREAK_SEVERE_HIT = 35.0 # 严重辅助线
STREAK_LOOKBACK   = 30   # “近期”只看最近 30 条已验证记录


def streak_failure_alert(symbol: str, model_id: str, lookback: int = STREAK_LOOKBACK):
    """当天 best 选中模型在【该股】近期实盘是否连续判断失灵（技术性失灵 / 股性突变）。

    直接读 predict_log 已兑现的 5 日短验（每股每模型每日首次），按日期排序，
    数“连续错误 streak”+ 收缩近期命中率（先验 0.5、强度 4，小样本不夸大）。
    返回 {level,streak,n,recent_hit,text} 或 None（样本不足 / 未达警报）。
    """
    try:
        df = _read()
    except Exception:
        return None
    if df is None or df.empty:
        return None
    m = ((df["symbol"] == symbol) & (df["model_id"] == model_id)
         & (df["verified_short"] == 1))
    sub = df[m].copy()
    sub = sub[sub["correct_short"].isin([0, 1, "0", "1"])]
    if sub.empty:
        return None
    sub["_c"] = sub["correct_short"].astype(int)
    sub = sub.sort_values("predict_date").tail(lookback)
    n = len(sub)
    if n < STREAK_MIN_N:
        return None
    vals = sub["_c"].tolist()
    streak = 0
    for v in reversed(vals):
        if v == 0:
            streak += 1
        else:
            break
    recent = (sum(vals) + 2.0) / (n + 4.0) * 100.0   # 收缩命中率（%）
    level = None
    if streak >= STREAK_SEVERE or (streak >= STREAK_SEVERE - 1 and recent < STREAK_SEVERE_HIT):
        level = "severe"
    elif streak >= STREAK_WARN and recent < STREAK_WARN_HIT:
        level = "warn"
    if level is None:
        return None
    if level == "severe":
        text = (f"该模型近 {n} 次在该股的已验证判断中连续 {streak} 次失误、近期命中率约 "
                f"{recent:.0f}%，近期判断力可能技术性失灵，或该股股性已大幅变化，需谨慎使用")
    else:
        text = (f"该模型近期连续 {streak} 次判断失误、命中率约 {recent:.0f}%，判断力可能走弱或股性变化，请留意")
    return {"level": level, "streak": streak, "n": n,
            "recent_hit": round(recent), "text": text}
