"""软件验证码（两层访问验证）+ 密保问题找回 + 本机绑定。

两层验证码（同一个验证码，默认 "911"）
--------------------------------
- **页面验证码（外层，90 分钟）**：进门 / 看真实页面前校验。真验证码→真实界面，
  任意错误输入→静默进入内置伪装 demo（不报错）；90 分钟到期重输。
- **运行验证码（内层，当天）**：进入真实界面后，当天首次点“立即运行”再校验一次；
  通过后当天免验证，不通过无法运行；次日重新验证。

设计要点
--------
- 验证码以**本机指纹派生密钥做可逆加密**后存于 data/security/security.json
  （找回时需还原明文，故必须可逆）。
- 两层会话/授权都带 **HMAC 签名 + 时钟回拨检测**：直接改 json 提权或回拨时钟一律失效。
- 遗忘找回：回答密保问题（默认问题“称谓？”、答案“01”），答案以 sha256+随机盐
  哈希存储（不存明文）；答对后显示原验证码，可保留或改新码。

安全边界（如实说明）
--------------------
- 本机绑定加密用于防止普通人直接打开配置文件读到验证码，属于“本机混淆级”保护，
  并非高强度密码学防护（标准库无 AES，采用机器指纹派生密钥的 XOR 流加密 + Base64）。
- 密保答案同样只存哈希；但密保问答的强度取决于答案本身的保密性。
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
import secrets
from datetime import date, datetime, timedelta

from .config import DATA_DIR

log = logging.getLogger("security")

# 软件版：不启用验证码门禁（发行包面向公众，无需口令）
FREE_MODE = True

SEC_DIR = DATA_DIR / "security"
SEC_FILE = SEC_DIR / "security.json"
DEFAULT_CODE = "911"
DEFAULT_QUESTION = "称谓？"
DEFAULT_ANSWER = "01"
_APP_SALT = "us-stock-predictor/security/v1"

# 一次真/伪装解锁后的会话时长（分钟）：到期后再次操作需重新输入
SESSION_MINUTES = 90
# 会话级别在状态文件里的中性编码（不出现 duress 等直白字样）
_LVL_CODE = {"real": "1", "duress": "2"}
_LVL_NAME = {"1": "real", "2": "duress"}


# ---------------------------------------------------------------- 机器指纹
def machine_fingerprint() -> str:
    """稳定的本机标识：Windows MachineGuid 为主，用户名次之（不用 MAC，避免网卡变化）。"""
    parts = []
    try:
        import winreg
        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"SOFTWARE\Microsoft\Cryptography",
        ) as k:
            guid, _ = winreg.QueryValueEx(k, "MachineGuid")
            parts.append(str(guid))
    except Exception:
        parts.append("no-machineguid")
    parts.append(os.environ.get("USERNAME") or os.environ.get("USER") or "user")
    raw = "|".join(parts)
    return hashlib.sha256((raw + _APP_SALT).encode("utf-8")).hexdigest()[:32]


# ---------------------------------------------------------------- 本机绑定可逆加密
def _keystream(key: bytes, n: int) -> bytes:
    out, counter = b"", 0
    while len(out) < n:
        out += hashlib.sha256(key + counter.to_bytes(4, "big")).digest()
        counter += 1
    return out[:n]


def _xor(data: bytes, key: bytes) -> bytes:
    ks = _keystream(key, len(data))
    return bytes(a ^ b for a, b in zip(data, ks))


def encrypt(plaintext: str) -> str:
    key = hashlib.sha256((machine_fingerprint() + _APP_SALT).encode()).digest()
    enc = _xor(plaintext.encode("utf-8"), key)
    return base64.urlsafe_b64encode(enc).decode("ascii")


def decrypt(ciphertext: str) -> str:
    key = hashlib.sha256((machine_fingerprint() + _APP_SALT).encode()).digest()
    enc = base64.urlsafe_b64decode(ciphertext.encode("ascii"))
    # 严格 UTF-8：换机/密文损坏时密钥不同，解出的字节几乎必为非法 UTF-8，
    # 此处抛 UnicodeDecodeError 而不是用替换符静默返回乱码（交由调用方回退默认）。
    return _xor(enc, key).decode("utf-8", errors="strict")


# ---------------------------------------------------------------- 哈希工具（密保答案）
def _hash_answer(answer: str, salt: str) -> str:
    return hashlib.sha256((answer.strip() + salt + _APP_SALT).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- 状态读写
def _default_state() -> dict:
    salt = secrets.token_hex(8)
    return {
        "code_cipher": encrypt(DEFAULT_CODE),
        "last_verify_date": "",
        "access_lvl": "",
        "access_until": "",
        "last_seen": "",
        "access_sig": "",
        "run_verify_date": "",
        "run_seen": "",
        "run_sig": "",
        "machine": machine_fingerprint(),
        "question": DEFAULT_QUESTION,
        "answer_salt": salt,
        "answer_hash": _hash_answer(DEFAULT_ANSWER, salt),
    }


def _read_json(path) -> dict | None:
    """安全解析 JSON；文件缺失或内容损坏均返回 None（不抛异常）。"""
    try:
        if path.exists() and path.stat().st_size > 0:
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return None


# v5.3.0 邮箱找回方式的废弃字段，加载时主动丢弃，保持状态干净
_DEPRECATED_KEYS = ("recovery_hash", "recovery_salt", "recovery_expire")


def _load_state() -> dict:
    from .safeio import bak_path, quarantine
    import shutil
    SEC_DIR.mkdir(parents=True, exist_ok=True)
    data = _read_json(SEC_FILE)
    # 主文件损坏：先尝试上一好版本 .bak 恢复，再决定是否隔离重建
    if data is None and SEC_FILE.exists():
        bak = bak_path(SEC_FILE)
        bak_data = _read_json(bak)
        if bak_data is not None:
            try:
                shutil.copy2(bak, SEC_FILE)
                log.warning("安全状态主文件损坏，已从 .bak 恢复 security.json")
                data = bak_data
            except Exception:
                data = None
        if data is None:
            quarantine(SEC_FILE)  # 保留损坏现场，再重建默认
    if data is None:
        st = _default_state()
        _save_state(st)
        return st
    base = _default_state()
    base.update(data)
    for k in _DEPRECATED_KEYS:
        base.pop(k, None)
    return base


def _save_state(st: dict) -> None:
    from .safeio import atomic_write_text
    SEC_DIR.mkdir(parents=True, exist_ok=True)
    atomic_write_text(SEC_FILE, json.dumps(st, ensure_ascii=False, indent=2))


# ---------------------------------------------------------------- 验证码与每日校验
def current_code() -> str:
    """返回当前验证码明文（解密失败=换机/损坏，回退默认并重置）。"""
    st = _load_state()
    try:
        code = decrypt(st["code_cipher"])
        if code and code.isprintable():
            return code
        raise ValueError("解密结果为空或含不可见字符")
    except Exception:
        log.warning("验证码解密失败（可能更换了设备或状态损坏），重置为默认验证码")
    st = _default_state()
    _save_state(st)
    return DEFAULT_CODE


def verify_code(code: str) -> bool:
    """校验验证码；正确则记录今日已验证。"""
    if code is None:
        return False
    if str(code).strip() == current_code():
        st = _load_state()
        st["last_verify_date"] = date.today().isoformat()
        st["machine"] = machine_fingerprint()
        _save_state(st)
        return True
    return False


# ---------------------------------------------------------------- 访问会话（90分钟，真/伪装）
def _parse_ts(s: str):
    try:
        return datetime.strptime(s, "%Y-%m-%d %H:%M:%S")
    except Exception:
        return None


def _access_sig(lvl: str, until: str, last_seen: str) -> str:
    """对会话关键字段做 HMAC 签名（机器指纹派生密钥），防止直接改 json 提权。"""
    key = hashlib.sha256((machine_fingerprint() + _APP_SALT).encode()).digest()
    msg = f"{lvl}|{until}|{last_seen}".encode("utf-8")
    return hmac.new(key, msg, hashlib.sha256).hexdigest()


def access_status() -> str:
    """当前访问会话。软件版 FREE_MODE 下恒为 'real'。"""
    if FREE_MODE:
        return "real"
    st = _load_state()
    if st.get("machine") != machine_fingerprint():
        return "locked"
    lvl = st.get("access_lvl") or ""
    until_s = st.get("access_until") or ""
    last_seen_s = st.get("last_seen") or ""
    sig = st.get("access_sig") or ""
    # 1) 签名缺失/不符 → 视为被篡改，locked
    if not sig or not secrets.compare_digest(
            sig, _access_sig(lvl, until_s, last_seen_s)):
        return "locked"
    until = _parse_ts(until_s)
    last_seen = _parse_ts(last_seen_s)
    now = datetime.now()
    # 2) 时钟回拨：当前时间早于会话建立时刻超过 60 秒 → locked
    if last_seen is not None and now < last_seen - timedelta(seconds=60):
        return "locked"
    # 3) 到期判定
    name = _LVL_NAME.get(lvl)
    if until is not None and name and until > now:
        return name
    return "locked"


def _start_session(kind: str) -> None:
    st = _load_state()
    now_s = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lvl = _LVL_CODE[kind]
    until_s = (datetime.now() + timedelta(minutes=SESSION_MINUTES)
               ).strftime("%Y-%m-%d %H:%M:%S")
    st["access_lvl"] = lvl
    st["access_until"] = until_s
    st["last_seen"] = now_s
    st["access_sig"] = _access_sig(lvl, until_s, now_s)
    st["machine"] = machine_fingerprint()
    if kind == "real":
        st["last_verify_date"] = date.today().isoformat()
    _save_state(st)


def authenticate(code: str) -> str:
    """门禁主入口。软件版 FREE_MODE 下恒返回 'real'。"""
    if FREE_MODE:
        return "real"
    if code is None or not str(code).strip():
        return "empty"
    if str(code).strip() == current_code():
        _start_session("real")
        return "real"
    _start_session("duress")
    return "duress"


def authenticate_recovery(answer: str) -> str:
    """找回问答：答对→'recover_ok'；任意非空错答→'duress'（静默伪装）；空→'empty'。"""
    if answer is None or not str(answer).strip():
        return "empty"
    if verify_answer(answer):
        _start_session("real")
        return "recover_ok"
    _start_session("duress")
    return "duress"


def clear_session() -> None:
    """主动结束访问会话并作废当天运行授权（内外同时重新上锁）。"""
    st = _load_state()
    st["access_lvl"] = ""
    st["access_until"] = ""
    st["last_seen"] = ""
    st["access_sig"] = ""
    st["run_verify_date"] = ""
    st["run_seen"] = ""
    st["run_sig"] = ""
    _save_state(st)


# ---------------------------------------------------------------- 运行验证码（内层，当天）
def _run_sig(d: str, seen: str) -> str:
    """对当天运行授权字段做 HMAC（机器指纹派生密钥），防改 json 日期绕过。"""
    key = hashlib.sha256((machine_fingerprint() + _APP_SALT).encode()).digest()
    return hmac.new(key, f"RUN|{d}|{seen}".encode(), hashlib.sha256).hexdigest()


def run_verified_today() -> bool:
    """当天是否已通过运行验证。软件版 FREE_MODE 下恒为 True。"""
    if FREE_MODE:
        return True
    st = _load_state()
    if st.get("machine") != machine_fingerprint():
        return False
    d = st.get("run_verify_date") or ""
    seen_s = st.get("run_seen") or ""
    sig = st.get("run_sig") or ""
    if not sig or not secrets.compare_digest(sig, _run_sig(d, seen_s)):
        return False
    if d != date.today().isoformat():
        return False
    seen = _parse_ts(seen_s)
    now = datetime.now()
    if seen is not None and now < seen - timedelta(seconds=60):
        return False  # 时钟回拨
    return True


def authorize_run(code: str) -> bool:
    """校验运行验证码。软件版 FREE_MODE 下恒为 True。"""
    if FREE_MODE:
        return True
    if code is None or str(code).strip() != current_code():
        return False
    st = _load_state()
    now_s = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    d = date.today().isoformat()
    st["run_verify_date"] = d
    st["run_seen"] = now_s
    st["run_sig"] = _run_sig(d, now_s)
    st["machine"] = machine_fingerprint()
    _save_state(st)
    return True


def set_new_code(new_code: str) -> None:
    """修改为新验证码（找回流程使用），并保持今日已验证状态。"""
    new_code = (new_code or "").strip()
    if not new_code:
        raise ValueError("验证码不能为空")
    st = _load_state()
    st["code_cipher"] = encrypt(new_code)
    st["last_verify_date"] = date.today().isoformat()
    st["machine"] = machine_fingerprint()
    _save_state(st)


# ---------------------------------------------------------------- 密保问题找回
def security_question() -> str:
    """返回当前密保问题。"""
    return _load_state().get("question") or DEFAULT_QUESTION


def verify_answer(answer: str) -> bool:
    """校验密保答案（与存储哈希常量时间比较）。"""
    if answer is None:
        return False
    st = _load_state()
    salt = st.get("answer_salt") or ""
    stored = st.get("answer_hash") or ""
    if not stored:
        return False
    return secrets.compare_digest(_hash_answer(str(answer), salt), stored)


def set_question_answer(question: str, answer: str) -> None:
    """修改密保问题与答案（预留接口，当前界面未暴露）。"""
    question = (question or "").strip()
    answer = (answer or "").strip()
    if not question or not answer:
        raise ValueError("问题与答案不能为空")
    st = _load_state()
    salt = secrets.token_hex(8)
    st["question"] = question
    st["answer_salt"] = salt
    st["answer_hash"] = _hash_answer(answer, salt)
    _save_state(st)
