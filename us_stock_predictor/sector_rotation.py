"""板块轮动旁路。只在手动刷新中取数，页面和仓位快照均从本地读取。"""
from __future__ import annotations

import csv
import json
import logging
import time
from collections import defaultdict
from datetime import date, timedelta
from html import escape
from math import ceil, isfinite
from urllib.parse import quote

import numpy as np
import pandas as pd
from lxml import etree, html

from . import data_feed, datastore, http_client
from .config import RAW_DIR, REPORTS_DIR
from .performance_report import latest_profile_batches, profile_file
from .safeio import atomic_write_csv, atomic_write_text

log = logging.getLogger(__name__)
SECTOR_DIR = RAW_DIR / "sector_etf"
REPORT_PATH = REPORTS_DIR / "sector_rotation" / "latest" / "sector_rotation.html"
SECTORS = {
    "XLK": "科技", "XLY": "可选消费", "XLP": "必选消费", "XLE": "能源",
    "XLF": "金融", "XLV": "医疗", "XLI": "工业", "XLB": "材料",
    "XLU": "公用事业", "XLRE": "房地产", "XLC": "通信服务",
}
_COLORS = ("#2961b5", "#bd4f25", "#24816a", "#a06a0f", "#7242af", "#b9457d",
           "#416476", "#8a573b", "#4c762d", "#16778a", "#6a5777")
_DAILY_COLS = ["date", "open", "high", "low", "close", "volume"]
_HISTORY_COLS = ["date", "sector", "rs_ratio", "rs_momentum", "close"]
_LOOKBACK = 250
_COOLDOWN = 15 * 60
_MODEL = "kelly_conf5"
_MAPPING = "data/raw/sector_etf/symbol_to_sector.csv"
# State Street 公告：2025-12-05 以 2:1 拆分后价格交易。缓存仍保存原始 OHLCV。
_SPLIT_DATE = pd.Timestamp("2025-12-05")
_SPLIT_SECTORS = {"XLK", "XLY", "XLE", "XLU", "XLB"}


def _sessions(end: date) -> list[date]:
    return sorted(datastore.trading_sessions(end - timedelta(days=430), end))[-_LOOKBACK:]


def _split_adjusted(close: pd.Series, code: str) -> pd.Series:
    if code in _SPLIT_SECTORS:
        return close.where(close.index >= _SPLIT_DATE, close / 2)
    return close


def _validate_daily(raw, sessions, code):
    frame = data_feed._normalize_refresh_tail(raw, set(sessions), None, bootstrap=False)
    close = _split_adjusted(frame.set_index("date")["close"], code)
    # 五只已知拆股按同一基准校验。挡住明显错价、重复复权及源间倍率错位。
    if not close.pct_change().dropna().between(-0.30, 0.30).all():
        raise ValueError("价格衔接异常或拆股口径不一致")
    return frame[_DAILY_COLS]


def _read_sector(code, sessions):
    path = SECTOR_DIR / f"{code}_daily.csv"
    try:
        raw = pd.read_csv(path, encoding="utf-8-sig")
        days = pd.to_datetime(raw["date"], format="%Y-%m-%d", errors="coerce")
        if raw.empty or days.isna().any() or not days.dt.date.isin(sessions).all():
            raise ValueError("日期超出收盘交易日缓存范围")
        required = _sessions(days.max().date())
        return _validate_daily(raw, required, code)
    except FileNotFoundError:
        return pd.DataFrame(columns=_DAILY_COLS)
    except (OSError, ValueError, KeyError) as exc:
        log.warning("板块 %s 缓存不可用：%s", code, exc)
        return pd.DataFrame(columns=_DAILY_COLS)


def _load_sectors(expected):
    # 读取范围比保留窗口宽，避免把已滞后数天的缓存误判为损坏。
    allowed = datastore.trading_sessions(expected - timedelta(days=800), expected)
    return {code: _read_sector(code, allowed) for code in SECTORS}


def _attempts(path):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        log.warning("无法读取板块刷新冷却记录：%s", exc)
        return {}


def _cooling_since(stamp):
    return isinstance(stamp, (int, float)) and 0 <= time.time() - stamp < _COOLDOWN


def _refresh_one(code, local, sessions, expected, before_fetch):
    last = local["date"].iloc[-1].date() if not local.empty else None
    # 多带缓存末日做同日比对，外加几根缓冲未收盘的供应商数据。
    # 整个缓存都在目标窗口之前时，直接取 250 根新窗口。
    overlap = last in sessions
    required = [day for day in sessions if not overlap or day >= last]

    def normalize(raw):
        frame = _validate_daily(raw, required, code)
        if overlap:
            old_close = local["close"].iloc[-1]
            if abs(frame["close"].iloc[0] / old_close - 1) > 0.005:
                raise ValueError("缓存末日与数据源同日收盘价不一致")
            frame = frame.iloc[1:]
        return frame

    if before_fetch is not None:
        before_fetch()
    tail, source = data_feed._fetch_kline_online(
        code, len(required) + 5, {"secid": f"106.{code}"},
        expected_date=expected, validate_raw_tail=normalize)
    if tail is None or tail.empty or tail["date"].iloc[-1].date() != expected:
        raise ValueError("未取到完整的已收盘日线")
    fresh = (pd.concat([local, tail], ignore_index=True) if overlap else tail).tail(_LOOKBACK)
    fresh = _validate_daily(fresh, sessions, code)
    atomic_write_csv(SECTOR_DIR / f"{code}_daily.csv", fresh)
    log.info("板块 %s 日线补齐至 %s（%s）", code, expected, source)
    return fresh


def refresh_sectors(cfg, expected, *, before_fetch=None):
    """跟随手动刷新，保持既有 HTTP 访问限制和运行锁，失败只影响本旁路。"""
    sessions = _sessions(expected)
    frames = _load_sectors(expected)
    path = SECTOR_DIR / "refresh_state.json"
    previous = _attempts(path)
    state = previous if previous.get("expected") == str(expected) else {}
    failures = state.get("failed_at")
    failures = failures.copy() if isinstance(failures, dict) else {}
    offline_at = state.get("offline_at")
    fresh = cooling = 0
    for code, local in frames.items():
        if not local.empty and local["date"].iloc[-1].date() == expected:
            fresh += 1
            continue
        if _cooling_since(offline_at) or _cooling_since(failures.get(code)):
            cooling += 1
            continue
        if http_client.network_pause_active():
            offline_at = time.time()
            cooling += 1
            continue
        try:
            frames[code] = _refresh_one(code, local, sessions, expected, before_fetch)
            failures.pop(code, None)
            fresh += 1
        except (OSError, ValueError) as exc:
            failures[code] = time.time()
            if http_client.network_pause_active():
                offline_at = failures[code]
            log.warning("板块 %s 未更新，保留原缓存：%s", code, exc)
    current = {"expected": str(expected), "failed_at": failures, "offline_at": offline_at}
    if (failures or offline_at is not None) and current != previous:
        try:
            atomic_write_text(path, json.dumps(current))
        except OSError as exc:
            log.warning("无法保存板块刷新冷却记录：%s", exc)

    missing = sum(frame.empty for frame in frames.values())
    stale = len(SECTORS) - fresh - missing
    status = f"板块日线最新{fresh}只/滞后{stale}只/缺失{missing}只"
    if cooling:
        status += f"（{cooling}只冷却中）"
    log.info("%s，目标收盘日 %s", status, expected)
    _categories(cfg)
    as_of, series, _ = _market_view(frames, sessions)
    _record_history(as_of, series)
    return status


def _spy_close(sessions):
    # 旁路只读主仓 SPY，不触发主仓修复、复权写入或联网。
    index = pd.DatetimeIndex(sessions)
    try:
        frame = pd.read_csv(datastore.kline_path("SPY"), usecols=["date", "close"], encoding="utf-8-sig")
        frame["date"] = pd.to_datetime(frame["date"], format="%Y-%m-%d", errors="coerce")
        frame["close"] = pd.to_numeric(frame["close"], errors="coerce")
        valid = frame["date"].isin(index) & ~frame["date"].duplicated(keep=False)
        valid &= np.isfinite(frame["close"]) & (frame["close"] > 0)
        return frame.loc[valid].set_index("date")["close"].reindex(index)
    except (OSError, ValueError) as exc:
        log.warning("板块轮动无法读取本地 SPY：%s", exc)
        return pd.Series(index=index, dtype=float)


def _market_view(frames, sessions):
    spy = _spy_close(sessions)
    series = {}
    for code, frame in frames.items():
        if frame.empty:
            continue
        raw_close = frame.set_index("date")["close"].reindex(spy.index)
        close = _split_adjusted(raw_close, code)
        rs = close / spy
        table = pd.DataFrame({
            "close": raw_close,
            "rs_ratio": 100 * rs / rs.rolling(30).mean(),
            "rs_momentum": 100 * rs / rs.shift(5),
            "ret_1m": close / close.shift(21) - 1,
            "ret_3m": close / close.shift(63) - 1,
        }).replace([np.inf, -np.inf], np.nan)
        series[code] = table
    observed = [table.dropna(subset=["rs_ratio", "rs_momentum"]).last_valid_index() for table in series.values()]
    as_of = max((day for day in observed if day is not None), default=None)
    spy_date = spy.last_valid_index()
    return as_of, series, spy_date


def _points(as_of, series):
    if as_of is None:
        return {}
    return {code: table.loc[as_of] for code, table in series.items()
            if table.loc[as_of, ["rs_ratio", "rs_momentum"]].notna().all()}


def _record_history(as_of, series):
    points = _points(as_of, series)
    if not points:
        return
    path = SECTOR_DIR / "rrg_history.csv"
    day = str(as_of.date())
    try:
        if path.exists():
            history = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
            if list(history.columns) != _HISTORY_COLS or history.duplicated(["date", "sector"]).any():
                raise ValueError("历史快照列或键无效")
        else:
            history = pd.DataFrame(columns=_HISTORY_COLS)
        seen = set(history.loc[history["date"] == day, "sector"])
        rows = [{"date": day, "sector": code, **point[["rs_ratio", "rs_momentum", "close"]].to_dict()}
                for code, point in points.items() if code not in seen]
        if rows:
            merged = pd.concat([history, pd.DataFrame(rows, columns=_HISTORY_COLS)], ignore_index=True)
            atomic_write_csv(path, merged)
    except (OSError, ValueError) as exc:
        log.warning("板块轮动历史未更新，保留原文件：%s", exc)


def _categories(cfg):
    symbols = dict.fromkeys(str(item["symbol"]).strip().upper() for item in cfg["watchlist"])
    symbols.pop("SPY", None)
    mapping = {}
    conflicts = set()
    try:
        with (SECTOR_DIR / "symbol_to_sector.csv").open(encoding="utf-8-sig", newline="") as source:
            rows = csv.DictReader(source)
            if rows.fieldnames != ["symbol", "sector"]:
                raise ValueError("表头应为 symbol,sector")
            for row in rows:
                symbol = (row["symbol"] or "").strip().upper()
                code = (row["sector"] or "").strip().upper()
                if (code not in SECTORS and code != "OTHER") or (symbol in mapping and mapping[symbol] != code):
                    conflicts.add(symbol)
                elif symbol:
                    mapping[symbol] = code
    except (OSError, ValueError, csv.Error) as exc:
        log.warning("板块映射读取失败：%s", exc)
        mapping.clear()
    categories = {symbol: mapping.get(symbol) if symbol not in conflicts else None for symbol in symbols}
    unmapped = [symbol for symbol, code in categories.items() if code is None]
    if unmapped:
        log.warning("商品 %s 还没归类，请编辑 %s", "、".join(unmapped), _MAPPING)
    return categories


def _weights(profile, expected_symbols=None):
    """从本策略组合已落盘的模型 5 表①读取 data-f，不解析舍入后的显示百分数。"""
    result = ({}, None, None)

    def accept(batch, name):
        nonlocal result
        path = batch / profile_file("risk", name)
        try:
            doc = html.parse(str(path), html.HTMLParser(encoding="utf-8", no_network=True))
            if doc.xpath("//body[@data-sizing-source='experiment']"):
                return False
            rows = doc.xpath(f"//div[@id='poswrap_{_MODEL}']//tr[td/@data-f]")
            weights = {}
            for row in rows:
                symbol = row.xpath("normalize-space(td[1])").upper()
                weight = float(row.xpath("string(td[@data-f]/@data-f)"))
                if not symbol or symbol in weights or not isfinite(weight):
                    raise ValueError("建议仓位重复或无效")
                weights[symbol] = weight
            if not weights:
                return False
            if expected_symbols is not None and set(weights) != expected_symbols:
                return False
            snapshot_date = doc.xpath("normalize-space((//div[@class='refreshbar']/b)[1])") or None
            result = (weights, path, snapshot_date)
            return True
        except (OSError, ValueError, etree.LxmlError) as exc:
            log.warning("板块轮动无法读取策略组合 %s 仓控快照：%s", name, exc)
            return False

    latest_profile_batches(REPORTS_DIR, [profile], pages=("risk",), accept=accept)
    return result


def _quadrant(x, y):
    if abs(x - 100) < 1e-9 or abs(y - 100) < 1e-9:
        return "临界", "至少一项指标在 100 附近"
    if x > 100 and y > 100:
        return "领先", "高于相对强弱均值，近 5 日相对走强"
    if x < 100 and y > 100:
        return "改善", "低于相对强弱均值，近 5 日相对走强"
    if x > 100:
        return "走弱", "高于相对强弱均值，近 5 日相对走弱"
    return "滞后", "低于相对强弱均值，近 5 日相对走弱"


_TRAIL_PICKER_SCRIPT = """<script>
(() => {
    const chart = document.getElementById('sector-rrg');
    const buttons = chart.querySelectorAll('[data-trail-choice]');
    const trails = chart.querySelectorAll('[data-trail]');
    const heads = chart.querySelectorAll('[data-head]');
    for (const button of buttons) {
        button.addEventListener('click', () => {
            const code = button.dataset.trailChoice;
            for (const choice of buttons) {
                choice.setAttribute('aria-pressed', String(choice === button));
            }
            for (const trail of trails) {
                trail.toggleAttribute('hidden', trail.dataset.trail !== code);
            }
            for (const head of heads) {
                head.classList.toggle('dimmed', code !== '' && head.dataset.head !== code);
            }
        });
    }
})();
</script>"""


def _chart(as_of, series, points):
    if not points:
        return "<p class='notice'>暂无足够的本地板块日线与 SPY 收盘数据。可通过「手动刷新行情」补齐。</p>"
    trails = {code: series[code].loc[:as_of].tail(40) for code in points}
    axes = ["rs_ratio", "rs_momentum"]
    extreme = max((table[axes] - 100).abs().max().max() for table in trails.values())
    radius = max(20, ceil(extreme / 10) * 10)

    def xy(x, y):
        return 420 + 345 * (x - 100) / radius, 200 - 158 * (y - 100) / radius

    svg = ["<svg id='sector-rrg-plot' viewBox='0 0 840 415' role='img' aria-label='板块轮动四象限图'>"]
    for x, y, color, label in ((75, 42, "#e3f0fb", "改善"), (420, 42, "#def2e9", "领先"),
                               (75, 200, "#f7e7e9", "滞后"), (420, 200, "#faedda", "走弱")):
        svg.append(f"<rect x='{x}' y='{y}' width='345' height='158' fill='{color}'/>"
                   f"<text x='{x+12}' y='{y+22}' class='zone'>{label}</text>")
    svg.append("<path d='M75 200H765 M420 42V358' stroke='#738092' stroke-dasharray='4 4'/>"
               "<rect x='75' y='42' width='690' height='316' fill='none' stroke='#9aa7b6'/>")
    for val in (100 - radius, 100, 100 + radius):
        x, y = xy(val, val)
        svg.append(f"<text x='{x:g}' y='380' text-anchor='middle'>{val}</text>"
                   f"<text x='65' y='{y+4:g}' text-anchor='end'>{val}</text>")
    svg.append("<text x='420' y='407' text-anchor='middle'>RS-Ratio · 相对强弱</text>"
               "<text x='23' y='200' text-anchor='middle' transform='rotate(-90 23 200)'>"
               "RS-Momentum · 相对动能</text>")
    choices = ["<button type='button' data-trail-choice='' aria-pressed='true' "
               "aria-controls='sector-rrg-plot'>仅看最新位置</button>"]
    heads = []
    for (code, name), color in zip(SECTORS.items(), _COLORS):
        if code not in points:
            continue
        point = points[code]
        x, y = xy(point.rs_ratio, point.rs_momentum)
        trail = []
        pen_down = False
        start = None
        for day, rs_ratio, rs_momentum in trails[code][axes].itertuples(name=None):
            if pd.isna(rs_ratio) or pd.isna(rs_momentum):
                pen_down = False
                continue
            tail_x, tail_y = xy(rs_ratio, rs_momentum)
            if start is None:
                start = (day.date(), tail_x, tail_y)
            trail.append(f"{'L' if pen_down else 'M'}{tail_x:.2f} {tail_y:.2f}")
            pen_down = True
        svg.append(f"<g data-trail='{code}' hidden='hidden'><path d='{' '.join(trail)}' "
                   f"fill='none' stroke='{color}' stroke-width='2' stroke-linejoin='round'/>")
        if start is not None and len(trail) > 1:
            start_day, start_x, start_y = start
            svg.append(f"<circle cx='{start_x:.2f}' cy='{start_y:.2f}' r='3.5' fill='white' stroke='{color}'>"
                       f"<title>{name}轨迹起点 · {start_day}</title></circle>")
        svg.append("</g>")
        title = f"{name} ({code}) · {as_of.date()} · RS-Ratio {point.rs_ratio:.2f} · RS-Momentum {point.rs_momentum:.2f}"
        heads.append(f"<circle class='head' data-head='{code}' cx='{x:.2f}' cy='{y:.2f}' r='5' fill='{color}' stroke='white'>"
                     f"<title>{title}</title></circle>")
        choices.append(f"<button type='button' data-trail-choice='{code}' aria-pressed='false' "
                       f"aria-controls='sector-rrg-plot' title='{title}'>"
                       f"<i style='background:{color}' aria-hidden='true'></i>{code} {name}</button>")
    return "".join(["<div id='sector-rrg'><div class='legend' role='group' aria-label='选择板块轨迹'>",
                    *choices, "</div><p class='muted'>点选板块查看单条轨迹。空心圆是起点，实心圆是最新位置。</p>",
                    *svg, *heads, "</svg></div>", _TRAIL_PICKER_SCRIPT])


def _table(headers, rows):
    head = "".join(f"<th>{value}</th>" for value in headers)
    body = "".join("<tr>" + "".join(f"<td>{value}</td>" for value in row) + "</tr>" for row in rows)
    return f"<div class='scroll'><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"


def _pct(value):
    return f"{value:.2%}" if value is not None and isfinite(value) else "—"


def _ranking(points):
    rows = []
    for code, point in sorted(points.items(), key=lambda item: item[1].rs_ratio, reverse=True):
        quadrant, label = _quadrant(point.rs_ratio, point.rs_momentum)
        rows.append((code, SECTORS[code], quadrant, f"{point.rs_ratio:.2f}", f"{point.rs_momentum:.2f}",
                     _pct(point.ret_1m), _pct(point.ret_3m), label))
    if not rows:
        return "<p>板块日线与 SPY 对齐后才能生成排名。</p>"
    return _table(("代码", "板块", "象限", "RS-Ratio", "RS-Momentum", "近 1 月", "近 3 月", "解读"), rows)


def _exposure(cfg, points):
    from .launch_sets import watchlist_for
    profile = str(cfg.get("active_profile") or "默认")
    members = watchlist_for(cfg, profile)
    categories = _categories({**cfg, "watchlist": members})
    current = {w["symbol"].upper() for w in members}
    reference = (cfg.get("launch_sets") or {}).get("reference_symbols",
                                                  [w["symbol"].upper() for w in cfg["watchlist"]])
    changed = current != set(reference)
    weights, source, snapshot_date = _weights(profile, current if changed else None)
    grouped = defaultdict(list)
    for symbol, code in categories.items():
        grouped[code].append(symbol)
    names = {**SECTORS, "OTHER": "非单一美股板块敞口", None: "⚠️ 未归类"}
    rows = []
    gross_by_sector = {}
    for code, name in names.items():
        symbols = grouped.get(code, [])
        values = [weights[symbol] for symbol in symbols if symbol in weights]
        long = sum(value for value in values if value > 0) if values else None
        short = sum(-value for value in values if value < 0) if values else None
        net = long - short if values else None
        if values and code in SECTORS:
            gross_by_sector[code] = long + short
        point = points.get(code)
        quadrant = _quadrant(point.rs_ratio, point.rs_momentum)[0] if point is not None else "—"
        detail = "、".join(f"{escape(symbol)} {_pct(weights.get(symbol))}" for symbol in symbols) or "—"
        coverage = f"{len(values)}/{len(symbols)}" if symbols else "—"
        rows.append((f"{name} ({code})" if code else name, quadrant, _pct(long), _pct(short), _pct(net), coverage, detail))

    known = sum(symbol in weights for symbol in categories)
    hint = (f"当前策略组合 <b>{escape(profile)}</b> · 已保存的模型 5 仓控快照 · "
            f"快照信号日 {escape(snapshot_date or '—')} · 覆盖 {known}/{len(categories)} 只 · SPY 基准不计入。")
    if source is not None:
        href = "../../" + "/".join(quote(part, safe="") for part in (source.parent.name, source.name))
        hint += f" <a href='{href}'>查看源仓控报告</a>"
    if not known and changed:
        hint += " 当前标的名单暂无对应的日常模型 5 快照。"
    elif not known:
        hint += " 当前策略组合暂无可用快照。"
    elif known < len(categories):
        hint += " 表内权重只合计已有记录，未覆盖的商品标为 —。"

    context = []
    if gross_by_sector:
        top = max(gross_by_sector, key=gross_by_sector.get)
        if gross_by_sector[top] > 0:
            point = points.get(top)
            phase = _quadrant(point.rs_ratio, point.rs_momentum)[0] if point is not None else "暂无同日象限"
            context.append(f"快照中，{SECTORS[top]} ({top}) 总敞口在已归类美股板块中最高，"
                           f"为组合资金的 {_pct(gross_by_sector[top])}。行情对照日象限为「{phase}」。")
    improving = [code for code, point in points.items()
                 if not grouped.get(code) and _quadrant(point.rs_ratio, point.rs_momentum)[0] == "改善"]
    if improving:
        context.append(f"当前策略组合未覆盖且位于「改善」象限的板块有 {'、'.join(improving)}。")
    unmapped = grouped.get(None)
    if unmapped:
        context.append(f"⚠️ 未归类：{escape('、'.join(unmapped))}。可编辑 <code>{_MAPPING}</code>。")
    table = _table(("板块", "象限", "多头敞口", "空头敞口", "净敞口", "已知/池内", "商品及快照权重"), rows)
    note = ("<p class='muted'>总敞口为多头与空头敞口相加，净敞口为多头减空头。"
            "仓位使用快照信号日的数据，象限使用页面顶部的行情对照日。</p>")
    return f"<p>{hint}</p>{table}{note}" + "".join(f"<p>{message}</p>" for message in context)


_STYLE = """
*{box-sizing:border-box}body{margin:0;background:#eef2f6;color:#1e2c3c;font:15px/1.55 system-ui,'Microsoft YaHei',sans-serif}
main{max-width:1180px;margin:auto;padding:26px 20px}header{padding:20px 24px;border-radius:14px;background:#1f344d;color:#f7fafc}
header p{color:#d5e2ee;margin:.4em 0 0}h1,h2{margin:0}h2{font-size:19px}
section{padding:18px 22px;margin-top:14px;border-radius:13px;background:#fff;border:1px solid #dce4ed}
p{margin:.65em 0}.muted{color:#4c5e70}.notice{padding:12px;background:#fcf0d7;border-radius:8px}
svg{display:block;width:100%;max-width:900px;margin:auto}svg text{fill:#263b4f;font-size:13px}.zone{font-size:15px;font-weight:650}
.legend{display:flex;flex-wrap:wrap;gap:6px;margin-top:12px}
.legend button{font:inherit;font-size:13px;color:#263b4f;background:#fff;border:1px solid #cbd7e2;
border-radius:6px;padding:4px 8px;white-space:nowrap;cursor:pointer}
.legend button:hover,.legend button[aria-pressed=true]{background:#e3f0fb;border-color:#496c90}
.legend button[aria-pressed=true]{box-shadow:inset 0 0 0 1px #496c90}
.legend button:focus-visible{outline:2px solid #254c75;outline-offset:2px}
.legend i{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:5px}
#sector-rrg [data-trail][hidden]{display:none}#sector-rrg .head.dimmed{opacity:.25;pointer-events:none}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{padding:8px 9px;border-bottom:1px solid #e5ebf2;text-align:left}th{background:#edf3f8;white-space:nowrap}
td:not(:last-child){white-space:nowrap}a{color:#235a9a}
"""


def build_report(cfg):
    """仅使用本地缓存生成报告，返回可供启动器打开的绝对路径。"""
    expected = datastore.latest_closed_trading_day()
    frames = _load_sectors(expected)
    as_of, series, spy_date = _market_view(frames, _sessions(expected))
    points = _points(as_of, series)
    _record_history(as_of, series)
    benchmark = str(spy_date.date()) if spy_date is not None else "—"
    plotted = str(as_of.date()) if as_of is not None else "—"
    absent = [code for code in SECTORS if code not in points]
    omitted = f"<p>当日无可用点位 · {'、'.join(absent)}</p>" if absent else ""
    stale = ("<p class='notice'>图表使用上一次可对齐的收盘数据。</p>"
             if as_of is not None and as_of.date() < expected else "")
    page = f"""<!DOCTYPE html>
<html lang='zh-CN'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>
<title>板块轮动</title><style>{_STYLE}</style></head><body><main>
<header><h1>板块轮动</h1><p>仅供观察 · 历史相对强弱与已保存的板块敞口</p>
<p>对照日 {plotted} · SPY 本地截至 {benchmark} · 最近应有收盘日 {expected} · 可比较 {len(points)}/{len(SECTORS)} 个板块</p>{omitted}</header>
<section><h2>四象限与近 40 个交易日轨迹</h2>{stale}{_chart(as_of, series, points)}
<p class='muted'>横轴比较 ETF 与 SPY 的收盘价之比和自身 30 日均值。纵轴比较这个比值与 5 个交易日前的水平。两轴 100 为分界。最新点和板块按钮均可悬停查看数值。</p></section>
<section><h2>板块排名</h2>{_ranking(points)}<p class='muted'>按 RS-Ratio 降序。近 1 月、3 月分别用 21、63 个交易日的 ETF 收盘价变化。价格已处理已知拆股，未计入现金分红。</p></section>
<section><h2>当前策略组合的板块敞口</h2>{_exposure(cfg, points)}</section></main></body></html>"""
    atomic_write_text(REPORT_PATH, page)
    return REPORT_PATH
