# -*- coding: utf-8 -*-
"""大模型对话客户端（仅标准库）：OpenAI 兼容协议 + Anthropic 原生协议。

所有网络调用都在调用方线程里执行，界面侧需自行放到后台线程。
"""
from __future__ import annotations

import json
import pathlib
import ssl
import urllib.error
import urllib.request

from . import agent_store

UA = "YinFang-Research/1.0"
SYSTEM_RULES = (
    "你是「因坊」量化研究工具内置的研究助手。用户在做美股因子研究与组合回测。\n"
    "你的职责：解释回测方法、因子含义、统计口径，帮助排查数据与代码问题，讨论研究思路。\n"
    "硬性约束：\n"
    "1. 不做任何个股推荐、不给买卖点位、不预测涨跌方向。\n"
    "2. 涉及具体标的时只讨论方法与数据，不给结论性建议。\n"
    "3. 提醒用户回测结果不代表未来表现，一切内容不构成投资建议。\n"
    "4. 不确定就直说，不要编造数字；用户没有提供的数据不要臆测。\n"
    "回答用中文，简洁、专业，先给结论再给理由。"
)


def _read_config(root) -> dict:
    try:
        return json.loads((pathlib.Path(root) / "config.json").read_text(encoding="utf-8-sig"))
    except Exception:
        return {}


def build_system_prompt(root, persona_prompt: str | None = None) -> str:
    """拼系统提示：身份提示词（可选） + 本地研究状态摘要。"""
    cfg = _read_config(root)
    lines = [persona_prompt.strip() if persona_prompt else SYSTEM_RULES, "", "【当前研究状态】"]
    wl = cfg.get("watchlist") or []
    if wl:
        syms = []
        for row in wl[:20]:
            if isinstance(row, dict):
                s = str(row.get("symbol") or row.get("code") or "").strip()
                if s:
                    syms.append(s)
            else:
                syms.append(str(row))
        if syms:
            lines.append(f"- 标的池（{len(syms)} 只）：{', '.join(syms)}")
    if cfg.get("benchmark"):
        lines.append(f"- 基准：{cfg['benchmark']}")
    if cfg.get("active_model"):
        lines.append(f"- 当前预测模型：{cfg['active_model']}")
    if cfg.get("lookback_days"):
        lines.append(f"- 回看窗口：{cfg['lookback_days']} 个交易日")
    try:
        tax = json.loads((pathlib.Path(root) / "data" / "factor_taxonomy.json")
                         .read_text(encoding="utf-8-sig"))
        items = tax if isinstance(tax, list) else tax.get("factors", tax.get("items", []))
        if isinstance(items, list) and items:
            lines.append(f"- 因子库规模：{len(items)} 个因子")
    except Exception:
        pass
    lines.append("")
    lines.append("用户没提到的数据不要假装知道；需要具体数值时请他运行对应功能后再问。")
    return "\n".join(lines)


def _endpoint(item: dict) -> str:
    base = str(item.get("base_url", "")).rstrip("/")
    if item.get("protocol") == "anthropic":
        if base.endswith("/v1"):
            return base + "/messages"
        return base + "/v1/messages"
    if base.endswith("/chat/completions"):
        return base
    return base + "/chat/completions"


def _headers(item: dict) -> dict:
    key = agent_store.decrypt(item.get("key_enc", ""))
    h = {"Content-Type": "application/json", "User-Agent": UA, "Accept": "text/event-stream"}
    if item.get("protocol") == "anthropic":
        h["anthropic-version"] = "2023-06-01"
        if key:
            h["x-api-key"] = key
    else:
        if key:
            h["Authorization"] = f"Bearer {key}"
    return h


def _payload(item: dict, messages: list, stream: bool) -> dict:
    model = item.get("model", "")
    temp = float(item.get("temperature", 0.6) or 0.6)
    mt = int(item.get("max_tokens", 2048) or 2048)
    if item.get("protocol") == "anthropic":
        sys_msg = "\n".join(m["content"] for m in messages if m.get("role") == "system")
        conv = [m for m in messages if m.get("role") != "system"]
        body = {"model": model, "max_tokens": mt, "temperature": temp,
                "messages": conv, "stream": stream}
        if sys_msg:
            body["system"] = sys_msg
        return body
    return {"model": model, "messages": messages, "temperature": temp,
            "max_tokens": mt, "stream": stream}


def _extract_error(raw: str) -> str:
    try:
        obj = json.loads(raw)
        err = obj.get("error")
        if isinstance(err, dict):
            return str(err.get("message") or err.get("type") or err)[:300]
        if isinstance(err, str):
            return err[:300]
        if obj.get("message"):
            return str(obj["message"])[:300]
    except Exception:
        pass
    return (raw or "")[:300].replace("\n", " ")


def _delta_of(obj: dict, protocol: str) -> str:
    try:
        if protocol == "anthropic":
            if obj.get("type") == "content_block_delta":
                return obj.get("delta", {}).get("text", "") or ""
            return ""
        choices = obj.get("choices") or []
        if not choices:
            return ""
        ch = choices[0]
        delta = ch.get("delta") or {}
        if "content" in delta and delta["content"]:
            return delta["content"]
        msg = ch.get("message") or {}
        if isinstance(msg.get("content"), str):
            return msg["content"]
        return ""
    except Exception:
        return ""


def chat(item: dict, messages: list, on_delta=None, stop=None) -> str:
    """发起对话。on_delta(str) 逐段回调；返回完整文本。

    出错抛 RuntimeError，消息已整理成中文可读。
    """
    proto = item.get("protocol", "openai")
    stream = bool(item.get("stream", True))
    payload = _payload(item, messages, stream)
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(_endpoint(item), data=data, headers=_headers(item), method="POST")

    ctx = ssl.create_default_context()
    timeout = int(item.get("timeout", 120) or 120)
    parts: list[str] = []
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
            ctype = (resp.headers.get("Content-Type") or "").lower()
            if not stream or "event-stream" not in ctype:
                raw = resp.read().decode("utf-8", "replace")
                try:
                    obj = json.loads(raw)
                except Exception:
                    raise RuntimeError(f"返回内容无法解析：{raw[:200]}")
                text = _delta_of(obj, proto)
                if not text:
                    raise RuntimeError(f"返回中没有文本内容：{raw[:200]}")
                if on_delta:
                    on_delta(text)
                return text

            for raw_line in resp:
                if stop is not None and stop():
                    break
                line = raw_line.decode("utf-8", "replace").strip()
                if not line or line.startswith(":") or line.startswith("event:"):
                    continue
                if not line.startswith("data:"):
                    continue
                chunk = line[5:].strip()
                if chunk in ("[DONE]", ""):
                    continue
                try:
                    obj = json.loads(chunk)
                except Exception:
                    continue
                if obj.get("type") == "error":
                    raise RuntimeError(_extract_error(chunk))
                piece = _delta_of(obj, proto)
                if piece:
                    parts.append(piece)
                    if on_delta:
                        on_delta(piece)
    except urllib.error.HTTPError as e:
        try:
            body = e.read().decode("utf-8", "replace")
        except Exception:
            body = ""
        hint = {401: "API Key 无效或未通过认证", 403: "无权限（可能是 Key 权限或区域限制）",
                404: "接口地址或模型名不存在", 429: "触发限流或额度不足",
                500: "服务端错误", 502: "网关错误", 503: "服务不可用"}.get(e.code, "")
        raise RuntimeError(f"HTTP {e.code} {hint}：{_extract_error(body)}")
    except urllib.error.URLError as e:
        raise RuntimeError(f"网络不可达：{getattr(e, 'reason', e)}")
    except TimeoutError:
        raise RuntimeError("请求超时，可调大超时秒数或换更快的服务")
    except RuntimeError:
        raise
    except Exception as e:
        raise RuntimeError(f"调用失败：{type(e).__name__}: {e}")
    return "".join(parts)


def test(item: dict) -> tuple[bool, str]:
    """连通性测试：发一条极短的问候，返回 (ok, 说明)。"""
    try:
        text = chat({**item, "stream": False, "max_tokens": 32},
                    [{"role": "user", "content": "回复两个字：可用"}])
        snippet = (text or "").strip().replace("\n", " ")[:60]
        if not snippet:
            return False, "连接成功但未返回文本"
        return True, f"连接成功，模型回复：{snippet}"
    except RuntimeError as e:
        return False, str(e)


# ------------------------------------------------------------------ 工具调用

def _supports_tools_error(msg: str) -> bool:
    low = (msg or "").lower()
    return any(k in low for k in ("tool", "function", "unsupported", "not support",
                                  "invalid_request", "400"))


def _post_json(item: dict, payload: dict) -> dict:
    """发一次非流式请求，返回解析后的 JSON。"""
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = dict(_headers(item))
    headers.pop("Accept", None)
    req = urllib.request.Request(_endpoint(item), data=data, headers=headers, method="POST")
    ctx = ssl.create_default_context()
    timeout = int(item.get("timeout", 120) or 120)
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
            raw = resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        try:
            body = e.read().decode("utf-8", "replace")
        except Exception:
            body = ""
        hint = {401: "API Key 无效或未通过认证", 403: "无权限",
                404: "接口地址或模型名不存在", 429: "触发限流或额度不足"}.get(e.code, "")
        raise RuntimeError(f"HTTP {e.code} {hint}：{_extract_error(body)}")
    except urllib.error.URLError as e:
        raise RuntimeError(f"网络不可达：{getattr(e, 'reason', e)}")
    try:
        return json.loads(raw)
    except Exception:
        raise RuntimeError(f"返回无法解析：{raw[:200]}")


def _parse_reply(obj: dict, protocol: str) -> tuple[str, list[dict]]:
    """从响应里取出文本与工具调用。"""
    if protocol == "anthropic":
        blocks = obj.get("content") or []
        text = "".join(b.get("text", "") for b in blocks
                       if isinstance(b, dict) and b.get("type") == "text")
        calls = []
        for b in blocks:
            if isinstance(b, dict) and b.get("type") == "tool_use":
                calls.append({"id": b.get("id") or "", "name": b.get("name") or "",
                              "args": b.get("input") or {}})
        return text, calls
    choices = obj.get("choices") or []
    if not choices:
        return "", []
    msg = choices[0].get("message") or {}
    text = msg.get("content") or ""
    if isinstance(text, list):
        text = "".join(c.get("text", "") for c in text if isinstance(c, dict))
    calls = []
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        raw_args = fn.get("arguments") or "{}"
        try:
            args = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
        except Exception:
            args = {}
        calls.append({"id": tc.get("id") or "", "name": fn.get("name") or "", "args": args})
    return str(text), calls


def chat_with_tools(item: dict, messages: list, on_event=None, confirm=None,
                    stop=None, max_rounds: int = 6,
                    allow_tools: bool = True) -> str:
    """带工具循环的对话。

    on_event(kind, payload)：
      assistant_text  最终回答（一次性给出，调用方可自行分片渲染）
      tool_call       {"name","args","risk"}
      tool_result     {"name","ok","text"}
      notice          过程提示
    confirm(name, preview) -> bool：写操作前的用户确认回调；为 None 时拒绝写操作。
    """
    from . import agent_tools

    proto = item.get("protocol", "openai")
    tool_specs = agent_tools.specs(proto)
    emit = on_event or (lambda kind, payload: None)
    msgs = list(messages)
    tools_ok = bool(allow_tools and tool_specs)
    last_text = ""

    for rnd in range(max(1, max_rounds)):
        if stop is not None and stop():
            return last_text
        payload = _payload(item, msgs, False)
        if tools_ok:
            payload["tools"] = tool_specs
            if proto == "anthropic":
                payload["tool_choice"] = {"type": "auto"}
            else:
                payload["tool_choice"] = "auto"
        try:
            obj = _post_json(item, payload)
        except RuntimeError as e:
            if tools_ok and _supports_tools_error(str(e)):
                tools_ok = False
                emit("notice", "该服务不支持工具调用，已降级为纯对话")
                continue
            raise

        text, calls = _parse_reply(obj, proto)
        last_text = text or last_text
        if not calls:
            if text:
                emit("assistant_text", text)
            return text

        # 有工具调用：先记录助手这一轮
        if proto == "anthropic":
            blocks = []
            if text:
                blocks.append({"type": "text", "text": text})
            for c in calls:
                blocks.append({"type": "tool_use", "id": c["id"], "name": c["name"],
                               "input": c["args"]})
            msgs.append({"role": "assistant", "content": blocks})
        else:
            msgs.append({
                "role": "assistant",
                "content": text or None,
                "tool_calls": [{"id": c["id"], "type": "function",
                                "function": {"name": c["name"],
                                             "arguments": json.dumps(c["args"], ensure_ascii=False)}}
                               for c in calls],
            })

        results = []
        for c in calls:
            if stop is not None and stop():
                return last_text
            name = c["name"]
            args = c["args"] if isinstance(c["args"], dict) else {}
            write = agent_tools.is_write(name)
            emit("tool_call", {"name": name, "args": args,
                               "risk": "rw" if write else "ro"})
            if write:
                prev = agent_tools.preview(name, args)
                allowed = bool(confirm and confirm(name, prev))
                if not allowed:
                    ok, out = False, "用户拒绝了这次写操作，请询问是否需要换个方式。"
                    emit("tool_result", {"name": name, "ok": ok, "text": out})
                    results.append((c, ok, out))
                    continue
            ok, out = agent_tools.run(item.get("_root", "."), name, args)
            emit("tool_result", {"name": name, "ok": ok, "text": out})
            results.append((c, ok, out))

        if proto == "anthropic":
            blocks = [{"type": "tool_result", "tool_use_id": c["id"],
                       "content": ("" if ok else "错误：") + out}
                      for c, ok, out in results]
            msgs.append({"role": "user", "content": blocks})
        else:
            for c, ok, out in results:
                msgs.append({"role": "tool", "tool_call_id": c["id"],
                             "content": ("" if ok else "错误：") + out})

    emit("notice", f"已达到最大工具轮次 {max_rounds}，先给出阶段性回答")
    if last_text:
        emit("assistant_text", last_text)
    return last_text


def chat_with_tools_stream(item: dict, messages: list, on_delta, on_event=None,
                           confirm=None, stop=None, max_rounds: int = 6,
                           allow_tools: bool = True) -> str:
    """先跑工具循环拿到最终文本，再分片回调模拟流式效果。"""
    text = chat_with_tools(item, messages, on_event=on_event, confirm=confirm,
                           stop=stop, max_rounds=max_rounds, allow_tools=allow_tools)
    if on_delta and text:
        step = 14
        for i in range(0, len(text), step):
            if stop is not None and stop():
                break
            on_delta(text[i:i + step])
    return text
