"""Frozen training-only preprocessing and logistic learner, migrated from the tested study."""
import numpy as np
import pandas as pd

def preprocessing(x):
 finite=np.isfinite(x);frac=finite.mean(axis=0);selected=[];med=[];scale=[];missing=[]
 for j in range(x.shape[1]):
  if frac[j]<.8:continue
  a=x[finite[:,j],j]
  if not len(a) or a.std()==0:continue
  selected.append(j);med.append(float(np.median(a)));scale.append(float(a.std()));missing.append(bool((~finite[:,j]).any()))
 return {'selected':selected,'median':np.array(med),'scale':np.array(scale),'missing':np.array(missing,dtype=bool)}

def transform(x,fit):
 a=x[:,fit['selected']];missing=~np.isfinite(a)
 z=np.clip((np.where(missing,fit['median'],a)-fit['median'])/fit['scale'],-5,5)
 if fit['missing'].any():z=np.c_[z,missing[:,fit['missing']].astype(float)]
 return z

def compress(x,kind,param):
 if kind=='pca':
  center=x.mean(axis=0);u,s,v=np.linalg.svd(x-center,full_matrices=False)
  total=(s*s).sum();k=int(np.searchsorted(np.cumsum(s*s)/total,param)+1) if total>0 else 1
  k=min(k,len(s));return {'kind':kind,'center':center,'components':v[:k],'k':k}
 if kind=='representative':
  # Rank each training column first; never inspect validation values or labels.
  rank=pd.DataFrame(x).rank().to_numpy();sd=rank.std(axis=0);z=np.divide(rank-rank.mean(axis=0),sd,out=np.zeros_like(rank),where=sd>0)
  corr=z.T@z/len(z);keep=[]
  for j in range(x.shape[1]):
   if not keep or np.all(np.abs(corr[j,keep])<param):keep.append(j)
  return {'kind':kind,'keep':keep,'k':len(keep)}
 return {'kind':'all','k':x.shape[1]}

def project(x,fit):
 if fit['kind']=='pca':return (x-fit['center'])@fit['components'].T
 if fit['kind']=='representative':return x[:,fit['keep']]
 return x

def fit_predict(train,y,test,kind,param,settings):
 pre=preprocessing(train);x=transform(train,pre);xx=transform(test,pre)
 if x.shape[1]==0:return np.full(len(test),(y.sum()+1)/(len(y)+2)),{'dimensions':0,'active_names':[]}
 reduction=compress(x,kind,param);x=project(x,reduction);xx=project(xx,reduction)
 # Same logistic L2 objective for every recipe; a training-only spectral bound
 # prevents an unwhitened leading PC from making the original .3 step diverge.
 from us_stock_predictor.ml_model import _sigmoid
 z=np.c_[np.ones(len(x)),x];w=np.zeros(z.shape[1]);yy=np.asarray(y)
 bound=.25*np.linalg.eigvalsh(z.T@z/len(z))[-1]+settings['lr_l2']
 rate=min(settings['lr_lr'],1/max(bound,1e-12))
 if len(np.unique(y))<2:w[0]=np.log((yy.mean()+1e-6)/(1-yy.mean()+1e-6))
 else:
  for _ in range(settings['lr_epochs']):
   grad=z.T@(_sigmoid(z@w)-yy)/len(z);grad[1:]+=settings['lr_l2']*w[1:];w-=rate*grad
 prob=_sigmoid(np.c_[np.ones(len(xx)),xx]@w)
 return prob,{'dimensions':reduction['k'],'active_columns':pre['selected'],'raw_dimensions':train.shape[1],
              'missing_indicators':int(pre['missing'].sum()),'kept_transformed_columns':reduction.get('keep'),
              'pca_components':reduction.get('components'),'pca_center':reduction.get('center'),'learning_rate':rate}
