"""Declarative factor inventory and strategy bindings; no dynamic code loading."""
from __future__ import annotations
from copy import deepcopy
from uuid import uuid4

DEFAULT='original8'
KEY='factor_combination'
# 内置/榜单/基准组合只读；cs_sign10 是虚拟实盘与回归测试的基线，删除会破坏可复现对照。
PROTECTED_PACKS={DEFAULT,'research48','research44','pca8','r15_drop_002','cs_sign10'}
OLD_NAMES=['均线趋势','MACD','RSI(14)','KDJ','布林位置','动量(20/60日)','量价配合','52周位置']
RAW='ma5 ma10 ma20 ma60 dif dea macd_hist rsi k d j boll_up boll_mid boll_dn boll_pos atr vol_ratio hi_252 lo_252 vol_ma20'.split()
ALPHA=['市场剥离动量','负MAX','异常成交额','日内实体/振幅','开盘价量反相关','Amihud非流动性','毛利润资产比','低应计利润','低资产扩张','低股本扩张代理','收益波动率RV','下/上行波动比','收益偏度','收盘日内位置CLV','收盘价量相关','成交量离散VSTD','路径效率ER','趋势拟合R²','涨跌天数差','截面20日相对强弱']

_PACK_CACHE={'mtime':None,'rows':None}

def _registry_packs():
    """读组合注册表（factor_pack_store），按文件 mtime 缓存。

    只缓存"读盘 + 解析"这一步；返回时内层 spec 做浅拷贝，避免调用方改 desc 污染缓存。
    注册表不存在时返回空字典，不创建文件。
    """
    from . import factor_pack_store as st
    try:
        mtime = (st.PATH.stat().st_mtime_ns,st.PATH.stat().st_size) if st.PATH.exists() else (0,0)
    except OSError:
        mtime = 0
    if _PACK_CACHE['mtime'] == mtime and _PACK_CACHE['rows'] is not None:
        return deepcopy(_PACK_CACHE['rows'])
    doc = st.load()
    rows = {}
    for pid, spec in (doc.get('packs') or {}).items():
        rows[pid] = {'name': spec.get('name', pid),
                     'factors': list(spec.get('factors') or []),
                     'transform': spec.get('transform', '原样'),
                     'status': spec.get('status', '研究'),
                     'desc': spec.get('note', ''),
                     'parent': spec.get('parent', '')}
    _PACK_CACHE['mtime'] = mtime
    _PACK_CACHE['rows'] = rows
    return deepcopy(rows)

def state(cfg):return cfg.get('factor_pool') or {}
def factors(cfg):
 rows={f'OLD{i+1}':{'name':n,'desc':'正式原8输入；公式见backtest.factor_matrix','status':'正式','family':'原8因子'} for i,n in enumerate(OLD_NAMES)}
 rows.update({n:{'name':n,'desc':'原始指标研究输入，不代表额外独立信息','status':'研究','family':'原始指标'} for n in RAW})
 rows.update({f'AF{i+1:03d}':{'name':n,'desc':'已做逐项研究；未通过正式替换验收','status':'研究','family':'财务' if 6<=i<=9 else '候选价量'} for i,n in enumerate(ALPHA)})
 rows.update(deepcopy(state(cfg).get('custom_factors',{})))
 from . import factor_catalog
 catalog_rows=factor_catalog.factors()
 for fid,m in catalog_rows.items():
  if fid in rows:continue
  rows[fid]={'name':m.get('name',fid),'desc':m.get('formula','')+'；证据：'+m.get('reason','')+'；来源：'+m.get('source',''),
             'status':'已检验研究登记','family':m.get('category','未分类'),'source':m.get('source',''),
             'formula':m.get('formula',''),'tier':m.get('tier',''),'definition_status':m.get('definition_status',''),
             'evidence':m.get('metrics',''),'values':m.get('values','')}
 from .factor_runtime import SPEC
 for fid in SPEC['factors']:
  if fid in {f'OLD{i}' for i in range(1,9)}:continue
  meta=SPEC['meta'][fid]
  corrections={'qlib158_sumd20':'20日收盘价正变动之和减负变动绝对值之和，再除绝对变动总和；不是成交量差', 'qlib158_kup2':'(最高价−max(开盘价,收盘价))/开盘价；名称保留，实际分母不是高低价差', 'qlib158_klen':'(最高价−最低价)/开盘价；名称保留，实际是振幅而非实体', 'academic_hml':'252日负价格收益的每日截面标准分；价格反转代理，不是账面市值比', 'academic_bab':'252日对固定33标的等权日收益的负beta，每日截面标准分'}
  rows[fid]={**rows.get(fid,{}),'name':meta.get('name',fid),'desc':corrections.get(fid,meta.get('formula',''))+'；来源：'+meta.get('source','')+'；r15固定执行器，按已测公式运行。','status':'可运行研究','family':meta.get('theme',meta.get('library','价量'))}
 from .factor_registry import runnable_ids
 runnable=set(runnable_ids())
 try:
  from .user_factors import is_valid_row as _uv
 except Exception:
  _uv=lambda r:False
 for fid,row in rows.items():
  if str(fid).startswith('USER_'):
   row['runnable']=_uv(row);row.setdefault('family','自定义');row.setdefault('status','自定义')
   continue
  row['runnable']=fid in runnable
  if fid in catalog_rows and fid not in {f'OLD{i}' for i in range(1,9)}:
   row['status']='可运行研究' if fid in runnable else '已检验·待执行适配'
 corrections_extra={'qlib158_klow2':'(min(开盘价,收盘价)−最低价)/开盘价；沿用实测定义，分母不是高低价差',
                    'cdl_tristar':'连续三根十字线的本地简化标记100/0；不是完整TA-Lib三颗星形态',
                    'alpha101_004':'最低价当日截面排名，再取9日时序排名的负值；需要同日多标的数据'}
 for fid,desc in corrections_extra.items():
  if fid in rows:rows[fid]['desc']='实际执行口径：'+desc+'；原研究来源：'+rows[fid].get('source','')
 return rows

def packs(cfg):
 old=[f'OLD{i}' for i in range(1,9)];all_ids=old+RAW+[f'AF{i:03d}' for i in range(1,21)]
 rows={DEFAULT:{'name':'原版8因子','factors':old,'transform':'原样','status':'正式','desc':'当前正式算法；默认继承，计算与历史路径不变'},
 'research48':{'name':'扩展48项研究组合','factors':all_ids,'transform':'原样','status':'研究','desc':'研究对照，未接正式执行器'},
 'research44':{'name':'扩展44项（去新增财务4项）','factors':[v for v in all_ids if v not in {'AF007','AF008','AF009','AF010'}],'transform':'原样','status':'研究','desc':'历史高夏普候选，MUU利润集中；未通过预测升级验收'},
 'pca8':{'name':'原8 PCA研究预设','factors':old,'transform':'PCA','status':'研究','desc':'保留训练内拟合规则的研究预设，不是固定4个原始因子'}}
 rows.update(deepcopy(state(cfg).get('packs',{})))
 rows.update(_registry_packs())
 from .factor_catalog import managed_packs
 managed=managed_packs()
 conflicts=set(managed)&(set(state(cfg).get('packs',{}))|set(_registry_packs()))
 if conflicts:raise ValueError('榜单ID与用户组合冲突，拒绝静默覆盖：'+'、'.join(sorted(conflicts)))
 rows.update(managed)
 from .factor_runtime import SPEC,PACK
 rows[PACK]={'name':SPEC['name'],'factors':list(SPEC['factors']),'transform':'原样','status':'可运行研究','desc':SPEC['description']+' 学习器在训练窗内标准化；复制编辑后成为不可执行草案。'}
 if PACK in managed:
  for field in ('rank','metrics','source','managed_pack','retired'):rows[PACK][field]=managed[PACK].get(field)
 for spec in rows.values():spec['desc']=f"{spec['status']} · {len(spec['factors'])}项 · {spec['transform']}。"+spec.get('desc','')
 return rows

def archived(cfg,kind):return set(state(cfg).get('archived_'+kind,[]))
def binding(cfg,profile):return (cfg.get('launch_sets') or {}).get(KEY,{}).get(profile,DEFAULT)
def validate(cfg,pack,*,running=False):
 rows=packs(cfg)
 if pack not in rows or pack in archived(cfg,'packs'):raise ValueError('因子组合不存在或已归档，请重新选择')
 spec=rows[pack]
 if not spec['factors'] or set(spec['factors'])-set(factors(cfg)):raise ValueError('因子组合为空或含未知因子')
 if set(spec['factors'])&archived(cfg,'factors'):raise ValueError('组合含已归档因子，请先恢复因子或修改组合')
 wid=str(cfg.get('_workbench') or '')
 if wid:
  from . import factor_silence
  silent=factor_silence.blocked(wid,spec['factors'])
  if silent:raise ValueError('组合含静默因子：'+'、'.join(silent)+'；请先恢复使用或移除')
 from .backtest import MAX_FACTORS
 if running:
  count=len(spec['factors'])
  if not 1<=count<=MAX_FACTORS:
   raise ValueError(f"因子组合「{spec['name']}」有 {count} 项，超出 1–{MAX_FACTORS} 的可运行范围；请先调整组合再运行")
  if spec['transform']!='原样':raise ValueError('该处理方式尚未接入执行：'+spec['transform'])
  if pack!=DEFAULT:
   from .factor_registry import check
   result=check(spec['factors'],scope_ctx='cross',limit=MAX_FACTORS,cfg=cfg)
   if not result['ok']:raise ValueError('因子组合尚未接入完整执行：'+'；'.join(result['problems'][:8]))
 return spec

def _edit(edit,description,previous):
 from . import launch_sets
 def apply(cfg,_):
  if previous is not None and state(cfg)!=previous:raise ValueError('因子池已在其他窗口修改，请重新载入')
  edit(cfg,cfg.setdefault('factor_pool',{}))
 from . import factor_pack_store as store
 from .factor_catalog import _atomic
 from .run_lock import exclusive,AlreadyRunning
 try:
  with exclusive():
   before=store.PATH.read_bytes() if store.PATH.exists() else None
   result=launch_sets._change(apply,description)
   if not result[0]:
    after=store.PATH.read_bytes() if store.PATH.exists() else None
    if after!=before:
     if before is None:store.PATH.unlink(missing_ok=True)
     else:_atomic(store.PATH,before)
    _PACK_CACHE.update(mtime=None,rows=None)
   return result
 except (AlreadyRunning,OSError,ValueError) as exc:return False,str(exc)

def save_pack(name,ids,transform='原样',pack_id=None,*,previous=None,workbench_id=None):
 def edit(cfg,s):
  label=name.strip()
  if not label or len(label)>60 or not label.isprintable():raise ValueError('组合名须为1–60个可显示字符')
  if pack_id in (DEFAULT,'research48','research44','pca8','r15_drop_002'):raise ValueError('内置组合只读，请复制后编辑')
  from .factor_catalog import managed_packs
  if pack_id in managed_packs():raise ValueError('榜单组合只读，请复制后编辑，保持排名ID和成员可追溯')
  if any(k!=pack_id and r['name'].casefold()==label.casefold() for k,r in packs(cfg).items()):raise ValueError('因子组合名称重复')
  if transform not in ('原样','代表去重','PCA'):raise ValueError('未知处理方式')
  if not ids:raise ValueError('至少选一个可用因子')
  unknown=sorted(set(ids)-set(factors(cfg)))
  if unknown:raise ValueError('未知因子：'+'、'.join(unknown[:5]))
  if set(ids)&archived(cfg,'factors'):raise ValueError('至少选一个可用因子')
  key=pack_id or 'pack_'+uuid4().hex[:12]
  fids=list(dict.fromkeys(ids))
  if workbench_id:
   from . import factor_silence as _silence
   blocked=_silence.blocked(workbench_id,fids)
   if blocked:raise ValueError('组合含静默因子：'+'、'.join(blocked)+'；请先恢复使用或移除')
  # 保存即编译校验：未知/超限 硬拒绝；不可执行/单票不可算 记入备注，不阻断保存
  from .factor_registry import check as _check
  from .backtest import MAX_FACTORS as _MAX
  res=_check(fids,scope_ctx='cross',limit=_MAX,cfg=cfg)
  hard=[p for p in res['problems'] if p.startswith(('未知:','超限:','空组合','静默:'))]
  if hard:raise ValueError('因子组合校验未通过：'+'；'.join(hard))
  soft=[p for p in res['problems'] if not p.startswith(('未知:','超限:','空组合'))]
  note='用户研究草案；需另行实现和验证执行适配器'
  if soft:note+='；未就绪项：'+'、'.join(p.split(':',1)[1] for p in soft)
  s.setdefault('packs',{})[key]={'name':label,'factors':fids,'transform':transform,'status':'研究','desc':note}
  # 同步写入组合注册表（registry 为主记录，带 parent 血缘与内容哈希）
  from . import factor_pack_store as st
  st.upsert(key, {'name':label, 'factors':fids, 'transform':transform,
                 'status':'研究', 'note':note},
            parent=pack_id or '', cfg=cfg, allow_overwrite=True)
 return _edit(edit,f'已保存研究因子组合「{name}」',previous)

def is_protected(pack_id):
 """组合是否属于内置/基准/榜单只读集合。"""
 from .factor_catalog import managed_packs
 return bool(pack_id) and (pack_id in PROTECTED_PACKS or pack_id in managed_packs())


def delete_pack(pack_id,*,previous=None):
 """删除用户组合：同时清 config.factor_pool.packs 与注册表。

 内置/榜单/基准组合、以及仍被 profiles 绑定的组合拒绝删除；规格文件由
 combo_specs.delete_spec_files 另行移入 _deleted 备份。返回 (ok, message)。
 """
 def edit(cfg,s):
  if not pack_id:raise ValueError('组合ID为空')
  if is_protected(pack_id):
   raise ValueError('内置/榜单/基准组合只读，不能删除：'+str(pack_id))
  used=[p for p in cfg.get('profiles',{}) if binding(cfg,p)==pack_id]
  if used:raise ValueError('仍被使用，不能删除：'+'、'.join(used))
  s.setdefault('packs',{}).pop(pack_id,None)
  from . import factor_pack_store as st
  st.remove(pack_id)
 result=_edit(edit,f'已删除因子组合 {pack_id}',previous)
 _PACK_CACHE.update(mtime=None,rows=None)
 return result

def add_factor(name,formula,*,previous=None):
 def edit(cfg,s):
  if not name.strip() or len(name)>60 or not name.isprintable() or not formula.strip() or len(formula)>2000:raise ValueError('名称1–60个可显示字符，说明/公式1–2000字')
  if any(r['name'].casefold()==name.strip().casefold() for r in factors(cfg).values()):raise ValueError('因子名称重复')
  s.setdefault('custom_factors',{})['USER_'+uuid4().hex[:12]]={'name':name.strip(),'desc':formula.strip(),'family':'自定义登记','status':'待实现'}
 return _edit(edit,f'已登记因子「{name}」（仅说明，不执行代码）',previous)

def set_archived(kind,key,value,*,previous=None):
 def edit(cfg,s):
  rows=packs(cfg) if kind=='packs' else factors(cfg)
  if kind not in ('packs','factors') or key not in rows:raise ValueError('条目已不存在')
  if value:
   used=[]
   if kind=='packs':used=[p for p in cfg.get('profiles',{}) if binding(cfg,p)==key]
   else:used=[r['name'] for k,r in packs(cfg).items() if k not in archived(cfg,'packs') and key in r['factors']]
   if key==DEFAULT or used:raise ValueError('仍被使用，不能归档：'+'、'.join(used or ['正式默认组合']))
  saved=archived(cfg,kind);saved.add(key) if value else saved.discard(key);s['archived_'+kind]=sorted(saved)
 return _edit(edit,('已归档' if value else '已恢复')+'因子池条目 '+key,previous)
