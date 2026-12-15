from .env import app_root
"""Calculation identity for comparable model5 trial results.

UI/catalog/IO-only releases may keep the same calculation identity. Resuming a
batch still requires the full software identity; this module never weakens it.
Historical mappings are recorded only after reproducing the archived complete
software signature and calculation digest. The verified migration record lives
in code so cleaning old research backups cannot silently split existing ranks.
"""
from pathlib import Path,PureWindowsPath
from hashlib import sha256
from importlib.metadata import version,PackageNotFoundError
from zipfile import ZipFile
import ast,json

ROOT=app_root()
LIBRARIES=('numpy','pandas','scipy','scikit-learn')
FULL_MODULES=('backtest','daily_best','factor_runtime','factor_learning','factor_zoo_runtime',
    'factor_operators','model_registry','models','predictor','model_output','ml_model','nn_model',
    'indicators','corporate_actions','kelly_sizing','sizing_daily','sizing_methods','sizing_execution',
    'sizing_ledger','sizing_history','sizing_model8','sizing_validation','trading_cost','credit_score','safeio')
PARTS={'factor_trial_engine':('_clean','_base_config','trial_config','_base_worker','build_shared',
        'frozen_actions','_load_bars','run_trial','METHOD','HISTORY'),
       'pipeline':('_run_sizing_selection',),'batch_compute':('local_pool',)}
LEGACY_ARCHIVES=(('research/results/20261117_batch_interrupt_qa_v1/after_source_8_18_2.zip',
    '4d2d1d812940595fec99bb62e7b2d2858a77643ad149bea16edce90295ef9a0c',
    '2de7af3a6ccc469008d9ddb3c86727a43ad40b90e23f28b4e001017f2d2cc809'),)
# Verified on migration by archive_identities against the SHA256-pinned source
# ZIP above. Includes the original numeric-library versions in its digest.
# This maps read-only comparison cohorts, never authorizes an old batch resume.
VERIFIED_IDENTITIES={
    '2de7af3a6ccc469008d9ddb3c86727a43ad40b90e23f28b4e001017f2d2cc809':
        'a9dd3b8548c6b844053f45c8516a9da8baeb0a46e31e0c41132b66589e338a26'}

def _libs():
    result={}
    for name in LIBRARIES:
        try:result[name]=version(name)
        except PackageNotFoundError:result[name]='missing'
    return result

def _ast_parts(raw,names):
    tree=ast.parse(raw.decode('utf-8-sig'));selected=[];found=set()
    for node in tree.body:
        node_names={node.name} if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)) else set()
        if isinstance(node,ast.Assign):node_names={t.id for t in node.targets if isinstance(t,ast.Name)}
        if node_names & set(names):selected.append(ast.dump(node,include_attributes=False));found.update(node_names)
    if set(names)-found:raise ValueError('计算依赖缺失：'+','.join(sorted(set(names)-found)))
    return '\n'.join(selected).encode()

def _calculate(read,names):
    h=sha256(b'model5-calculation-v1')
    for name in FULL_MODULES:
        rel='us_stock_predictor/'+name+'.py';h.update(rel.encode());h.update(read(rel))
    for name,parts in PARTS.items():
        rel='us_stock_predictor/'+name+'.py';h.update(rel.encode());h.update(_ast_parts(read(rel),parts))
    rel='us_stock_predictor/r15_factor_pack.json';h.update(rel.encode());h.update(read(rel))
    for rel in sorted(n for n in names if n.startswith('models_plugins/') and n.endswith('.py')):
        h.update(rel.encode());h.update(read(rel))
    h.update(json.dumps(_libs(),sort_keys=True).encode())
    return h.hexdigest()

def signature():
    names=[p.relative_to(ROOT).as_posix() for p in (ROOT/'models_plugins').glob('*.py')]
    return _calculate(lambda name:(ROOT/name).read_bytes(),names)

def archive_identities(path,expected_hash=None):
    """Verify old full signature from the archived bytes and current libraries."""
    path=Path(path)
    if expected_hash and sha256(path.read_bytes()).hexdigest()!=expected_hash:raise ValueError('历史源码备份哈希不符')
    with ZipFile(path) as archive:
        names=archive.namelist()
        files=['VERSION',*sorted(n for n in names if n.startswith('us_stock_predictor/') and n.endswith('.py')),
            *sorted(n for n in names if n.startswith('us_stock_predictor/') and n.endswith('.json')),
            *sorted(n for n in names if n.startswith('models_plugins/') and n.endswith('.py'))]
        h=sha256()
        for name in files:h.update(str(PureWindowsPath(name)).encode());h.update(archive.read(name))
        for name,value in _libs().items():h.update((name+'='+value).encode())
        return h.hexdigest(),_calculate(archive.read,names)

def legacy_mappings():
    return dict(VERIFIED_IDENTITIES)

def for_batch(manifest):
    value=manifest.get('calculation_signature')
    if isinstance(value,str) and len(value)==64 and all(c in '0123456789abcdef' for c in value):return value
    software=manifest.get('software_signature','')
    return legacy_mappings().get(software,'unmapped-software:'+software)
