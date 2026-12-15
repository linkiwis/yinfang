from .env import app_root
"""B43一次性、逐文件审核的旧影子指纹兼容。

只在当前全套源码、归档原文及数值验收凭据全部匹配时，使用新增8之前的源码计算旧模型指纹。
不改变净值、信号或freeze文件；任意后续源码变化仍恢复普通指纹，触发原有拒绝保护。
"""
from hashlib import sha256
import json
from pathlib import Path

ROOT = app_root()
FOLDER = ROOT / 'data/best/compatibility/model8'
ADDED = {'us_stock_predictor/sizing_model8.py', 'us_stock_predictor/sizing_model8_compat.py'}
LEGACY = {'us_stock_predictor/sizing_daily.py', 'us_stock_predictor/sizing_methods.py',
          'us_stock_predictor/sizing_cache.py', 'us_stock_predictor/sizing_shadow.py',
          'us_stock_predictor/sizing_report.py',
          'research/model5_naive_shadow.py'}


def legacy_sources(paths):
    """返回(path,经审核的原源码字节)。校验失败时完整使用当前源码，不放宽旧记录保护。"""
    paths = list(paths)
    original = [(p, p.read_bytes()) for p in paths]
    try:
        manifest = json.loads((FOLDER / 'equivalence.json').read_text(encoding='utf-8'))
        if set(manifest['originals']) != LEGACY:
            return original
        guarded = [*(ROOT/'us_stock_predictor').glob('*.py'), *(ROOT/'models_plugins').glob('*.py'),
                   ROOT/'research/model5_naive_shadow.py']
        actual = {p.relative_to(ROOT).as_posix(): sha256(p.read_bytes()).hexdigest() for p in guarded}
        if actual != manifest['current_sources'] or manifest['old_arrays_exact'] != 144:
            return original
        saved = {}
        for relative in LEGACY:
            # 归档只能使用受限目录内的固定文件名，不接收清单中的任意路径。
            data = (FOLDER / (Path(relative).name + '.txt')).read_bytes()
            if sha256(data).hexdigest() != manifest['originals'][relative]:
                return original
            saved[relative] = data
        return [(p, saved.get(p.relative_to(ROOT).as_posix(), data)) for p, data in original
                if p.relative_to(ROOT).as_posix() not in ADDED]
    except (OSError, ValueError, KeyError, TypeError):
        return original
