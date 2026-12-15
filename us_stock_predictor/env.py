"""运行环境适配：区分「源码运行」与「打包运行（PyInstaller）」。

打包后 `__file__` 指向临时解压目录，不能用来定位数据；必须改用 exe 所在目录。
子进程也不能再用 `python main.py ...`，改为调用自身 exe 并走 `--cli` / `--modul` 分发。
"""
from __future__ import annotations

import sys
from pathlib import Path

#: 是否运行在 PyInstaller 打包出的可执行文件中
FROZEN = bool(getattr(sys, "frozen", False))

#: 子进程分发标记
CLI_FLAG = "--cli"
MODULE_FLAG = "--modul"


def app_root() -> Path:
    """应用根目录。

    - 打包后：exe 所在目录（数据、配置、插件都放在这里，用户可读写）
    - 源码时：包目录的上一级（即项目根）
    """
    if FROZEN:
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def is_dispatch() -> bool:
    """当前进程是否被当作子进程命令行调用。"""
    return len(sys.argv) > 1 and sys.argv[1] in (CLI_FLAG, MODULE_FLAG)


def cli_prefix(*extra: str) -> list[str]:
    """调用主程序 `main.py` 的命令前缀。

    frozen: [app.exe, --cli] ；源码: [python, -B, -X, utf8, <root>/main.py]
    """
    if FROZEN:
        return [sys.executable, CLI_FLAG, *extra]
    return [sys.executable, "-B", "-X", "utf8",
            str(app_root() / "main.py"), *extra]


def module_prefix(module: str) -> list[str]:
    """以 `-m 模块` 方式调用子命令的命令前缀。"""
    if FROZEN:
        return [sys.executable, MODULE_FLAG, module]
    return [sys.executable, "-B", "-X", "utf8", "-m", module]


def run_dispatch() -> None:
    """子进程入口分发：由 launcher 在创建 Tk 之前调用。"""
    if not is_dispatch():
        return
    force_utf8()
    mode = sys.argv[1]
    rest = sys.argv[2:]
    if mode == CLI_FLAG:
        prog = sys.argv[0]
        sys.argv = [prog, *rest]
        root = str(app_root())
        if root not in sys.path:
            sys.path.insert(0, root)
        from main import main as cli_main
        cli_main()
        raise SystemExit(0)

    if not rest:
        raise SystemExit("--modul 需要模块名")
    module, args = rest[0], rest[1:]
    import importlib
    mod = importlib.import_module(module)
    argv = list(args)
    try:
        code = mod.main(argv)
    except TypeError:
        sys.argv = [sys.argv[0], *argv]
        code = mod.main()
    raise SystemExit(int(code or 0))


def force_utf8() -> None:
    """把标准输出/错误流固定为 UTF-8。

    Windows 下打包后的进程默认按本地代码页（GBK）输出，父进程按 UTF-8 解码会乱码，
    因此入口处主动 reconfigure，保证父子进程编解码一致。
    """
    for name in ("stdout", "stderr"):
        stream = getattr(sys, name, None)
        if stream is None:
            continue
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def hide_console() -> None:
    """打包为控制台程序时，图形界面启动后隐藏黑窗（子进程模式不隐藏，保住 stdout）。"""
    if not FROZEN or is_dispatch():
        return
    try:
        import ctypes
        hwnd = ctypes.windll.kernel32.GetConsoleWindow()
        if hwnd:
            ctypes.windll.user32.ShowWindow(hwnd, 0)
    except Exception:
        pass