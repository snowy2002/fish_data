"""Coarse and local searches on two training streams, with fixed-budget candidates from both branches."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from multiprocessing import get_context
import json
import math

import numpy as np
import pandas as pd
from scipy.special import gammaincinv,pdtr
from scipy.stats import poisson
from shared_data import ROOT,COARSE,REFINE,c,g,design,coeff,events,make_roster,sample,seed,dump,lock,sha

TRAIN_ID='expanded-fish-parameters-20261201-v1'
TRACES=ROOT/'training'
TRACES.mkdir(exist_ok=True)

def identity(s):
    return (s['n'],s['N'],s['C0'],s['eta'])

def effective(s,m):
    return c*m/s['mu']

def integer_grid(d,last):
    if last-d<=72:return list(range(d+1,last+1))
    first=d+1
    near={d+i for i in range(1,18)}
    linear=set(np.rint(np.linspace(first,last,10)).astype(int))
    logspace=set(np.rint(np.geomspace(first,last,29)).astype(int))
    offsets={d+int(i) for i in np.rint(np.geomspace(1,last-d,23))}
    return sorted(near|linear|logspace|offsets|{last})

def compact(s):
    return {k:v for k,v in s.items() if k!='within_certified_cap'}

def add(settings,n,C,eta,m,N):
    if C<70 or eta<=0 or eta>=1:return
    s=design(int(n),float(C),float(eta),'lifted',m,n)
    if s is None or s['N']!=N:return
    s=compact(s)
    settings[identity(s)]=s

def from_effective(settings,u,N,m,d):
    maxu=min(m/g(N),90*g(N+1)/g(N))
    if not 70<u<maxu:return
    n=(d+1) if u>=90 and N>d+1 else N
    eps=u*g(N)/m
    slack=m-70*g(n)/eps
    if slack<=0:return
    eta=min(.5,slack/2)
    const=max(70.,round(eps*(m-eta)/g(n),11))
    add(settings,n,const,eta,m,N)

def propose(settings,N,row,tail_u,centers=()):
    m,d=row['m'],row['D']
    upper=min(m/g(N),90*g(N+1)/g(N))
    if upper<=70:return
    # Exact legal C0=70 and multiple points in the final budget rounding interval.
    margin=m-70*g(N)
    for eta in (.01,.5,.99):
        add(settings,N,70,min(eta,margin/2),m,N)
    points=set(np.linspace(70,upper,35)[1:-1])
    points.update((70.00005,70.01,70.03,70.056454247,70.1,70.15,70.2,70.35,70.5,70.75,71.,71.5,
                   72.,73.,74.,75.,76.,78.,80.,82.,85.,87.,89.,89.9))
    points.update(tail_u)
    points.update(70+(upper-70)*f for f in (.001,.01,.99,.999,.99999))
    if upper>90:
        points.update(90+(upper-90)*f for f in (.001,.03,.15,.35,.55,.75,.92,.999))
    for center in centers:
        points.update(center+t for t in np.linspace(-.55,.55,45))
        points.update(center+t for t in (-2.5,-1.5,-.9,.9,1.5,2.5))
    for u in sorted(points):from_effective(settings,float(u),N,m,d)

@lru_cache(maxsize=512)
def values(N):
    weights,delta,_,degrees=coeff(N)
    last=max(degrees)+1
    w=np.array([[float(col[min(k,len(col)-1)]) for col in weights] for k in range(last+1)])
    return w,np.diff(w,axis=0),np.array(delta,dtype=float)

def plan_training(specs,counts):
    m=sum(map(int,counts));d=len(counts)
    banks=defaultdict(list)
    for i,s in enumerate(specs):
        if poisson.sf(m,s['mu'])<.02+1e-12:banks[s['N']].append(i)
    bank=[]
    for N,ix in banks.items():
        w,steps,delta=values(N);last=len(w)-1
        thresh=d+(d+N)*delta
        cond=(np.maximum.accumulate(w,axis=0)[np.minimum(counts,last)].sum(axis=0)>thresh-1e-8)
        if cond.any():
            bank.append((last,w[:,cond],steps[:,cond],thresh[cond],
                         np.asarray(ix),np.array([specs[i]['mu'] for i in ix])))
    return bank

def score_candidates(specs,counts,base,k,phase,repeats):
    scores=np.zeros(len(specs),dtype=np.int64)
    bank=plan_training(specs,counts)
    if not bank:return scores
    m=len(base);d=len(counts)
    # For training only, the prefix mass below a is less than 1e-14 for
    # every compared mean. Final validation uses directed enclosures of the full formula.
    first_mu=min(means.min() for *_,means in bank)
    a=max(0,int(poisson.ppf(1e-15,first_mu)))
    assert a<m and (a==0 or poisson.cdf(a-1,first_mu)<1e-14)
    largest=max(v[0] for v in bank)
    for i in range(repeats):
        seq=np.random.default_rng(seed(TRAIN_ID,k,phase,i)).permutation(base)
        before=np.bincount(seq[:a],minlength=d)
        window=seq[a:]
        ranks=before[window]+events(window)
        poss=np.flatnonzero(ranks<=largest);sparse_ranks=ranks[poss]
        for last,w,steps,thresh,ix,means in bank:
            chosen=sparse_ranks<=last;pos=poss[chosen]
            start=w[np.minimum(before,last)].sum(axis=0)
            z=np.vstack([start,start+np.cumsum(steps[sparse_ranks[chosen]-1],axis=0)])
            good=(z>thresh+1e-10).any(axis=1)
            if not good.any():continue
            jumps=np.flatnonzero(np.diff(np.r_[False,good,False]))
            times=np.r_[a,a+pos+1,m+1]
            begin=times[jumps[::2]]-1;end=times[jumps[1::2]]-1
            mass=(pdtr(end[:,None],means)-pdtr(begin[:,None],means)).sum(axis=0)
            scores[ix]+=mass>.98
    return scores

def trace(k,phase,specs,scores,repeats):
    pd.DataFrame([dict(**s,train_hits=int(x),train_draws=repeats) for s,x in zip(specs,scores)]).to_csv(
        TRACES/f'{k}_{phase}.csv.gz',index=False,float_format='%.17g')

def fit(row):
    k,m,d=row['key'],row['m'],row['D'];limit=row['Nmax']
    path=TRACES/f'{k}_selection.json'
    if path.exists():return json.loads(path.read_text())
    counts,base=sample(row['csv'],row['sha256'])
    old=compact(row['old']);oldid=identity(old)
    tail_u=[c*m/gammaincinv(m+1,t) for t in (.019999,.0198,.019,.018,.016,.013,.01,.007,.005,.003,.001,.0001,1e-7)]
    coarse={oldid:old}
    for N in integer_grid(d,limit):
        propose(coarse,N,row,tail_u)
    specs=list(coarse.values())
    scores=score_candidates(specs,counts,base,k,'coarse',COARSE)
    trace(k,'coarse',specs,scores,COARSE)
    def ordering(s,h):
        return -int(h),identity(s)!=oldid,s['N'],abs(effective(s,m)-max(70,tail_u[6])),s['n'],s['C0']
    ranks=sorted(range(len(specs)),key=lambda j:ordering(specs[j],scores[j]))
    centers={}
    for j in ranks:
        s=specs[j];N=s['N']
        if N not in centers:centers[N]=effective(s,m)
        if len(centers)>=4:break
    fine={oldid:old};by_N=defaultdict(set)
    for N,u in centers.items():
        for near in [N-2,N-1,N,N+1,N+2]:
            if d<near<=limit:by_N[near].add(u)
    for N,us in by_N.items():propose(fine,N,row,tail_u,sorted(us))
    for j in ranks[:12]:fine[identity(specs[j])]=specs[j]
    fs=list(fine.values());hs=score_candidates(fs,counts,base,k,'refine',REFINE)
    trace(k,'fine',fs,hs,REFINE)
    best=min(range(len(fs)),key=lambda j:ordering(fs[j],hs[j]))
    best_old=int(hs[next(j for j,v in enumerate(fs) if identity(v)==oldid)])
    unique=coarse|fine
    s=list(unique.values())
    result=dict(key=k,old=old,new=fs[best],m=m,D=d,family=row['family'],legacy_trials=row['old_settings'],
        coarse=len(coarse),fine=len(fine),unique_settings=len(s),n_sizes=len({x['n'] for x in s}),
        inner_sizes=len({x['N'] for x in s}),possible_inner_sizes=limit-d,max_inner=max(x['N'] for x in s),
        lifted_settings=sum(x['N']>x['n'] for x in s),Cmin=min(x['C0'] for x in s),Cmax=max(x['C0'] for x in s),
        eps_min=min(x['epsilon'] for x in s),eps_max=max(x['epsilon'] for x in s),
        refine_hits=int(hs[best]),old_on_refine=best_old,refine_draws=REFINE)
    dump(path,result)
    return result

if __name__=='__main__':
    roster=make_roster()
    with ProcessPoolExecutor(8,mp_context=get_context('fork')) as pool:
        all_results=[]
        for i,row in enumerate(pool.map(fit,sorted(roster,key=lambda z:z['m'],reverse=True))):
            all_results.append(row)
            if (i+1)%20==0:print('finished tuning',i+1,flush=True)
    all_results.sort(key=lambda r:r['key'])
    lock(ROOT/'locked.json',dict(protocol_sha256=sha(ROOT/'protocol.json'),tuning_code_sha256=sha(__file__ and ROOT/'broaden.py'),designs=all_results))
    pd.DataFrame([{k:v for k,v in row.items() if k not in ('old','new')}|{'new_n':row['new']['n'],
        'new_N':row['new']['N'],'new_C0':row['new']['C0'],'new_epsilon':row['new']['epsilon']} for row in all_results]).to_csv(ROOT/'search_summary.csv',index=False)
    print('finished',len(all_results),flush=True)
