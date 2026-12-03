"""Uniform upper bounds for every legal n, C0 and epsilon in the lifted estimator.

For n>D, a successful order puts >.98 Poisson mass on prefixes A_t>D.
The coefficient intervals overestimate, for every N, every prefix where this
could happen. Each mean cell has several prefix windows with mass >.02
uniformly in that cell. Every one of those windows must contain a possible
prefix. Binomial upper limits for this necessary event cover all parameters.
"""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import math
import numpy as np
import pandas as pd
from scipy.stats import poisson
from flint import arb,ctx
from shared_data import ROOT,STRUCT,PROTOCOL,c,cp,dump,entropy,events,make_roster,sample,seed
from upper import upper_columns,UNIT

def blocks(d,limit):
    lo=d+1
    while lo<=limit:
        hi=min(limit,lo+int(lo*.032))
        while True:
            try:
                yield lo,hi,upper_columns(d,lo,hi)
                break
            except AssertionError:
                if lo==hi:raise
                hi=(lo+hi)//2
        lo=hi+1

def coefficient_bank(counts,limit):
    d=len(counts);allcols=[];nblocks=0;covered=0;initial=0
    intervals=[]
    with ctx.workprec(256):
        for a,b,cols in blocks(d,limit):
            intervals.append((a,b))
            covered+=b-a+1;nblocks+=1;initial+=len(cols)
            for col in cols:
                assert d*int(np.abs(col).max())<2**59
                # Each species' prefix count is between zero and its final count.
                bound=np.maximum.accumulate(col)[np.minimum(counts,len(col)-1)].sum()
                if bound>UNIT:allcols.append(col)
    assert covered==limit-d and intervals[0][0]==d+1 and intervals[-1][-1]==limit
    assert all(x[1]+1==y[0] for x,y in zip(intervals,intervals[1:]))
    if not allcols:return None,nblocks,initial,0
    length=max(map(len,allcols))
    full=np.array([np.pad(x,(0,length-len(x)),mode='edge') for x in allcols])
    keep=[]
    for i,col in enumerate(full):
        if keep and (full[keep]>=col).all(axis=1).any():continue
        keep=[j for j in keep if not (col>=full[j]).all()]
        keep.append(i)
    table=np.ascontiguousarray(full[keep].T)
    return table,nblocks,initial,len(keep)

def cdf(mu,k):
    return arb(0) if k<0 else arb(mu).gamma_upper(int(k)+1,regularized=1)

def windows(m,d):
    with ctx.workprec(192):
        const=arb('69.006275')
        # From m*eps < 90*g(N+1), g(N+1)/g(N)<1+1/(D+1).
        lo1=const*(d+1)/(1+arb(d+1).log())
        lo2=const*m*(d+1)/(90*(d+2))
        lo=max(int(v.lower().floor().unique_fmpz()) for v in [lo1,lo2])
        hi=int((const*m/70).upper().ceil().unique_fmpz())
        assert lo>0 and hi>lo
        if 1-cdf(lo,m)>=arb(1)/50:
            return None
        step=max(1,math.ceil(max(.45*math.sqrt(lo),(hi-lo)/160)))
        edges=sorted(set(range(lo,hi,step))|{hi})
        levels=np.array([.008,.04,.09,.17,.28,.4,.51,.63,.75,.84,.91,.955])
        starts=poisson.ppf(levels,np.array(edges[:-1])[:,None]).astype(int)
        ends=poisson.ppf(levels+.035,np.array(edges[1:])[:,None]).astype(int)
        # CDF decreases in mu; this endpoint calculation proves every window
        # has >.02 mass even at a mean strictly between two mesh points.
        for j,(left,right) in enumerate(zip(edges,edges[1:])):
            for a,b in zip(starts[j],ends[j]):
                assert cdf(right,int(b))-cdf(left,int(a)-1)>arb(1)/50
    return edges,starts,ends

def order_cells(seq,d,table,steps,starts,ends):
    m=len(seq);a=min(m,int(starts.min()))
    before=np.bincount(seq[:a],minlength=d)
    last=len(table)-1
    base=table[np.minimum(before,last)].sum(axis=0)
    if a==m:
        return ((starts<=m)&(ends>=m)&bool(np.any(base>UNIT))).all(axis=1)
    window=seq[a:]
    ranks=before[window]+events(window)
    pos=np.flatnonzero(ranks<=last)
    z=np.vstack([base,base+np.cumsum(steps[ranks[pos]-1],axis=0)])
    mask=np.any(z>UNIT,axis=1)
    if not mask.any():return np.zeros(len(starts),dtype=bool)
    times=np.r_[a,a+pos+1,m+1]
    changes=np.flatnonzero(np.diff(np.r_[False,mask,False]))
    left,right=times[changes[::2]],times[changes[1::2]]-1
    i=np.searchsorted(right,starts,side='left')
    ok=(i<len(left)) & (np.r_[left,m+1][i]<=ends)
    return ok.all(axis=1)  # One failed window rules the cell out for this order.

def group(row):
    k=row['key'];m=row['m'];d=row['D'];limit=row['Nmax']
    counts,base=sample(row['csv'],row['sha256'])
    use=windows(m,d)
    table=None;nblocks=initial=keep=0
    if use is not None:
        table,nblocks,initial,keep=coefficient_bank(counts,limit)
    if use is None or table is None:
        reason='Poisson overflow at every admissible mean' if use is None else 'coefficient bound for every ordering'
        return dict(key=k,reason=reason,Nmax=limit,blocks=nblocks,initial_columns=initial,kept=keep,cells=0,
                    repeats=0,max_possible=0,all_parameter_upper=0.),[]
    edges,starts,ends=use
    assert d*int(np.abs(table).max())*4<2**62
    steps=np.diff(table,axis=0);totals=np.zeros(len(starts),dtype=int)
    for i in range(STRUCT):
        seq=np.random.default_rng(seed(MASTER,k,'necessary',i)).permutation(base)
        totals+=order_cells(seq,d,table,steps,starts,ends)
    alpha=PROTOCOL['family_alpha']['all_parameter_upper_bounds']/(161*len(starts))
    details=[]
    for a,b,x in zip(edges,edges[1:],totals):
        details.append(dict(key=k,mu_lower=a,mu_upper=b,possible=int(x),orders=STRUCT,
            upper=cp(int(x),STRUCT,alpha)[1],per_cell_alpha=alpha))
    return dict(key=k,reason='simultaneous necessary-event upper bound',Nmax=limit,blocks=nblocks,initial_columns=initial,
                kept=keep,cells=len(starts),repeats=STRUCT,max_possible=int(totals.max()),
                all_parameter_upper=max(v['upper'] for v in details)),details

if __name__=='__main__':
    roster=make_roster()
    MASTER=entropy(ROOT/'structural_seeds.json',ROOT/'protocol.json')
    with ProcessPoolExecutor(7,mp_context=get_context('fork')) as pool:
        ordered=sorted(roster,key=lambda z:z['m'],reverse=True)
        summaries=[];cells=[]
        for i,(summary,results) in enumerate(pool.map(group,ordered)):
            summaries.append(summary);cells.extend(results)
            if (i+1)%20==0:print('completed structural groups',i+1,flush=True)
    pd.DataFrame(summaries).to_csv(ROOT/'structural_bounds.csv',index=False)
    pd.DataFrame(cells).to_csv(ROOT/'mean_cells.csv',index=False)
    print('completed',len(summaries),flush=True)
