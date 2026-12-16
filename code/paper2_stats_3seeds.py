"""Paired statistics for the few-shot adaptation paper: child-mean accuracy (mean +- SD over three seeds),
paired differences with 95% bootstrap intervals over children, Wilcoxon tests, Holm correction within three families.
Reads  results/seed0, seed1, seed2 (results_long.csv, condition both>both); writes results/tables/*.csv.
Run:  python code/paper2_stats_3seeds.py      (needs numpy, pandas, scipy)
"""
import pandas as pd, numpy as np, json
from scipy.stats import wilcoxon
import os
HERE=os.path.dirname(os.path.abspath(__file__)); RES=os.path.join(HERE,'..','results'); OUTD=os.path.join(RES,'tables'); os.makedirs(OUTD,exist_ok=True)
P={0:os.path.join(RES,'seed0'),1:os.path.join(RES,'seed1'),2:os.path.join(RES,'seed2')}
D=[]
for s,p in P.items():
    d=pd.read_csv(p+'/results_long.csv'); d=d[d.cond=='both>both']; d['seed']=s; D.append(d)
D=pd.concat(D)
# per seed child score = mean over draws
cs=D.groupby(['seed','k','method','child']).agg(acc=('acc','mean'),nsup=('n_sup','mean'),ntest=('n_test','mean')).reset_index()
cm=cs.groupby(['seed','k','method']).acc.mean().unstack('seed')*100
out={}
rows=[]
for (k,m),r in cm.iterrows(): rows.append(dict(k=k,method=m,s0=r[0],s1=r[1],s2=r[2],mean=r.mean(),sd=r.std(ddof=1)))
T=pd.DataFrame(rows); print(T.round(2).to_string())
T.to_csv(os.path.join(OUTD,'table_mean_sd.csv'),index=False)
# child-level (mean over seeds)
C=cs.groupby(['k','method','child']).acc.mean().unstack('method')*100
rng=np.random.default_rng(0)
def ci(x):
    b=[rng.choice(x,len(x)).mean() for _ in range(10000)]; return np.percentile(b,[2.5,97.5])
res=[]
def comp(a,b,k):
    d=(C.loc[k][a]-C.loc[k][b]).values
    try: p=wilcoxon(d).pvalue
    except: p=1
    lo,hi=ci(d); return dict(k=k,a=a,b=b,diff=d.mean(),lo=lo,hi=hi,p=p,n_pos=int((d>0).sum()),n_neg=int((d<0).sum()),n=len(d))
for ref in ['base','support_norm','unsup_norm']:
    for k in (1,2,3):
        for a in (['support_norm','unsup_norm','proto','head','lora','bn'] if ref=='base' else ['proto','head','lora','bn'] + (['unsup_norm'] if ref=='support_norm' else [])):
            if a!=ref: res.append(dict(ref=ref,**comp(a,ref,k)))
R=pd.DataFrame(res)
def holm(p):
    p=np.array(p);o=np.argsort(p);m=len(p);adj=np.empty(m);run=0
    for i,j in enumerate(o): run=max(run,(m-i)*p[j]); adj[j]=min(1,run)
    return adj
R['p_holm']=np.nan
for ref in R.ref.unique():
    idx=R.ref==ref; R.loc[idx,'p_holm']=holm(R.loc[idx,'p'])
print(R.round(4).to_string()); R.to_csv(os.path.join(OUTD,'table_paired.csv'),index=False)
# child mean CI per method/k
rows=[]
for k in (0,1,2,3):
    for m in C.loc[k].columns:
        x=C.loc[k][m].dropna().values
        if len(x)==31: lo,hi=ci(x); rows.append(dict(k=k,method=m,mean=x.mean(),lo=lo,hi=hi))
pd.DataFrame(rows).to_csv(os.path.join(OUTD,'table_child_ci.csv'),index=False); print(pd.DataFrame(rows).round(2).to_string())
print(cs.groupby(['k','method'])[['nsup','ntest']].mean().round(1).loc[[1,2,3]].groupby('k').first())
