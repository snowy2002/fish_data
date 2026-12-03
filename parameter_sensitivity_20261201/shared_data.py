"""Inputs and fixed protocol for the parameter-sensitivity experiment."""
from pathlib import Path
from functools import lru_cache
import hashlib
import json
import math
import secrets
import sys

import numpy as np
import pandas as pd
from flint import arb,ctx
from scipy.stats import beta

ROOT=Path(__file__).resolve().parent
DATA=ROOT.parent
OLD=DATA/'expanded_validation_20261201'
sys.path.insert(0,str(DATA/'permutation_tuning_20261201'))
from tune import c,g,design,coeff,events,evaluate
from confirm_orders import seed,quantile_plan,certified_output

COARSE=80
REFINE=448
VALID=3000
STRUCT=1024
PROTOCOL=dict(version='lifted only, C0>=70',target='strict gain on one full uniform permutation of the fixed count table',
              cohorts='all 161 tested groups of the 613-frame comparison',coarse=COARSE,refine=REFINE,validation=VALID,
              structural_permutations=STRUCT,validation_comparison='old trained configuration vs expanded search, paired on untouched orders',
              family_alpha=dict(parameter_rate_intervals=.003,paired_tests=.003,all_parameter_upper_bounds=.004))

def sha(path):
    with path.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()

def dump(path,data):
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')

def lock(path,data):
    if path.exists():
        if json.loads(path.read_text())!=data:raise RuntimeError(f'Input or protocol changed: {path}')
    else:dump(path,data)

def entropy(path,lock_path):
    if not path.exists():dump(path,dict(entropy=secrets.token_hex(32),file_sha256=sha(lock_path),numpy=np.__version__))
    d=json.loads(path.read_text())
    assert d['file_sha256']==sha(lock_path) and d['numpy']==np.__version__
    return d['entropy']

def n_limit(m,constant=70):
    # Strict because epsilon < 1. For all inputs here N < m.
    a,b=1,m
    with ctx.workprec(192):
        while a+1<b:
            j=(a+b)//2
            v=arb(constant)*j/(1+arb(j).log())
            if v<m:a=j
            else:
                assert v>=m
                b=j
    return a

def make_roster():
    groups=pd.read_csv(OLD/'all_groups.csv')
    old=[]
    for p in [OLD,OLD/'sabor_validation']:
        for row in json.loads((p/'locked_designs.json').read_text())['designs']:
            if row['status']=='tested':
                old.append((row['key'],row['trained'],str(p/'counts'/f"{row['key']}.csv")))
    prev={key:(s,src) for key,s,src in old}
    schedules=pd.concat([pd.read_csv(p/'parameter_search.csv') for p in [OLD,OLD/'sabor_validation']])
    limits=schedules.groupby('key').agg(old_settings=('C0','size'),old_constants=('C0','nunique'),
        old_min_C=('C0','min'),old_max_C=('C0','max')).to_dict('index')
    r=[]
    for row in groups.itertuples():
        if row.status=='insufficient budget':
            with ctx.workprec(192):
                assert 70*arb(row.D+1)/(1+arb(row.D+1).log())>=row.m
        if row.key not in prev:continue
        s,src=prev[row.key]
        r.append(dict(key=row.key,m=int(row.m),D=int(row.D),family=row.family,site=row.site,period=str(row.period),
                      csv=src,sha256=row.count_sha256,old=s,Nmax=n_limit(int(row.m)),**limits[row.key]))
    assert len(r)==161 and {i['key'] for i in r}==set(prev)
    lock(ROOT/'protocol.json',dict(**PROTOCOL,old_inputs_sha256=sha(OLD/'all_groups.csv'),old_statuses=groups.status.value_counts().to_dict(),
                                  cohort=r))
    return r

@lru_cache(256)
def sample(path,digest):
    p=Path(path)
    assert sha(p)==digest
    f=pd.read_csv(p)
    assert f.species.is_unique and (f['count']>0).all()
    counts=f['count'].to_numpy(dtype=np.int64)
    return counts,np.repeat(np.arange(len(f),dtype=np.int32),counts)

def cp(x,total,alpha):
    return (float(beta.ppf(alpha,x,total-x+1)) if x else 0.,
            float(beta.isf(alpha,x+1,total-x)) if x<total else 1.)

if __name__=='__main__':
    r=make_roster()
    print(len(r),sum(i['old_settings'] for i in r))
