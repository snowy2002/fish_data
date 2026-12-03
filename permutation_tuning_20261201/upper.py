"""Simultaneous upper bounds for all admissible (C0,n,epsilon), conditional on the table."""
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import math
import os

from flint import arb, ctx
import numpy as np
from scipy.stats import beta

from tune import DATA, ROOT, PRIMARY, data, events, save_csv, save_json
from confirm_orders import protocol, seed

UNIT=2**40


def ceiling(x):
    return int(x.upper().ceil().unique_fmpz())


def floor(x):
    return int(x.lower().floor().unique_fmpz())


def upper_columns(d, low, high):
    # Interval recurrence from the paper and the archived Excel interval audit.
    # The denominator uses low: sum h(N)>target(N) implies sum upper>target(low).
    c=arb("69.006275")
    left,right=1+arb(low).log(),1+arb(high).log()
    length=left.union(right)
    def jmax(L):return int(((256*L**2/c).log()/arb(2).log()).floor().unique_fmpz())
    assert jmax(left)==jmax(right)
    cols=[]
    for j in range(jmax(left)+1):
        alpha=(512/(c*2**j)).sqrt()*(j+3)*arb(2).log()
        ka=int((alpha*left).ceil().unique_fmpz()); kb=int((alpha*right).ceil().unique_fmpz())
        assert kb-ka<=1
        a,b=c*2**j/(8*length),64*length
        den=2**(j+2)
        normalization=arb(UNIT)*den/((den+1)*d+low)
        best=None
        for k in range(ka,kb+1):
            ratio=[arb(0)]*(k+1)
            for ell in range(k-1,-1,-1):
                ratio[ell]=(k*k-ell*ell)/((a+b)*(arb(ell)+arb(".5"))+a*b*ratio[ell+1])
            upper=np.full(kb+2,ceiling(normalization),dtype=np.int64)
            upper[0]=0
            mag=arb(1)
            for ell in range(1,k+1):
                mag *= ratio[ell-1]
                upper[ell]=ceiling((1+(-1)**(ell+1)*mag)*normalization)
            best=upper if best is None else np.maximum(best,upper)
        cols.append(best)
    return cols


def bank(scope,m,d):
    with ctx.workprec(256):
        lo,hi=1,m
        cm=arb("69.00628")
        while hi-lo>1:
            mid=(lo+hi)//2
            if cm*mid/(1+arb(mid).log())<m:lo=mid
            else:hi=mid
        assert cm*arb(hi)/(1+arb(hi).log())>=m
        if scope==PRIMARY[0]:
            path=DATA/"optimization_20261130/intervals.csv"
            with path.open() as fp:
                ranges=[(int(r["low"]),int(r["high"])) for r in csv.DictReader(fp)]
        else:
            ranges=[(i,i) for i in range(d+1,lo+1)]
        assert ranges[0][0]==d+1 and ranges[-1][1]==lo
        assert all(a[1]+1==b[0] for a,b in zip(ranges,ranges[1:]))
        columns=[v for a,b in ranges for v in upper_columns(d,a,b)]
    nmax=max(map(len,columns))
    padded=np.array([np.pad(v,(0,nmax-len(v)),mode="edge") for v in columns])
    # Componentwise dominated upper columns cannot add an allowed prefix.
    keep=[]
    for idx,v in enumerate(padded):
        if keep and np.any(np.all(padded[keep]>=v,axis=1)):continue
        keep=[i for i in keep if not np.all(v>=padded[i])]
        keep.append(idx)
    table=np.ascontiguousarray(padded[keep].T)
    assert d*int(np.abs(table).max())<2**60
    return np.diff(table,axis=0),dict(first_N=d+1,last_N=lo,integer_sizes=lo-d,
                                      intervals=len(ranges),columns=len(columns),retained=len(keep))


def poisson_cells(m):
    # For fixed integer t the Poisson mass is unimodal as a function of mu:
    # the infimum on a closed cell occurs at an endpoint. Tau increases in mu.
    edges=sorted(set(range(0,m+1,4))|{m})
    masses,tails=[],[]
    with ctx.workprec(192):
        for u in edges:
            mu=arb(u); p=(-mu).exp(); row=[]
            for t in range(m+1):
                row.append(max(0,floor(p*UNIT)))
                p*=mu/(t+1)
            masses.append(row)
            tails.append(max(0,floor((1-mu.gamma_upper(m+1,regularized=1))*UNIT)) if u else 0)
    lower=np.minimum(masses[:-1],masses[1:])
    prefix=np.column_stack([np.zeros(len(edges)-1,dtype=np.int64),np.cumsum(lower,axis=1)])
    return edges,prefix,np.array(tails[:-1],dtype=np.int64)


def initializer(base, matrices, cells, master):
    global BASE, MATRICES, CELLS, MASTER
    BASE,MATRICES,CELLS,MASTER=base,matrices,cells,master


def sample_block(job):
    scope,start,end=job
    base,steps=BASE[scope],MATRICES[scope]
    counts=np.zeros(1 if scope==PRIMARY[0] else len(CELLS[0])-1,dtype=int)
    for i in range(start,end):
        seq=np.random.default_rng(seed(MASTER,scope,"structural-upper",i)).permutation(base)
        ranks=events(seq)
        pos=np.flatnonzero(ranks<=len(steps))
        incr=steps[ranks[pos]-1]
        possible=np.any(np.cumsum(incr,axis=0)>UNIT,axis=1)
        if scope==PRIMARY[0]:
            counts[0] += possible.any()
            continue
        # Only definitely unsuccessful prefixes contribute. Use all integer
        # t=0..m, including the interval after the last coefficient-changing event.
        safe=np.r_[True,~possible]
        times=np.r_[0,pos+1,len(seq)+1]
        changes=np.flatnonzero(np.diff(np.r_[False,safe,False]))
        first,last=times[changes[::2]],times[changes[1::2]]
        _,prefix,tail=CELLS
        loss=tail+(prefix[:,last]-prefix[:,first]).sum(axis=1)
        counts += 50*loss<UNIT
    return scope,counts


def main():
    path=ROOT/"frozen_designs.json"
    design=json.loads(path.read_text())
    master=protocol("structural_protocol.json",path)
    h,_=data(); matrices,base,meta={},{},{}
    for scope in PRIMARY:
        counts=[h[scope][s] for s in sorted(h[scope])]
        matrices[scope],meta[scope]=bank(scope,sum(counts),len(counts))
        base[scope]=np.repeat(np.arange(len(counts),dtype=np.int32),counts)
    cells=poisson_cells(len(base[PRIMARY[1]]))
    print("all-parameter structural check",meta,"mu cells",len(cells[0])-1,flush=True)
    sums={scope:np.zeros(1 if scope==PRIMARY[0] else len(cells[0])-1,dtype=int) for scope in PRIMARY}
    jobs=[(s,i,min(i+16,design["upper_trials"][s])) for s in PRIMARY for i in range(0,design["upper_trials"][s],16)]
    with ProcessPoolExecutor(max_workers=min(5,os.cpu_count() or 1),initializer=initializer,
                             initargs=(base,matrices,cells,master)) as pool:
        for scope,ct in pool.map(sample_block,jobs): sums[scope]+=ct
    rows=[]
    for scope in PRIMARY:
        n=design["upper_trials"][scope]; ct=sums[scope]
        alpha=design["per_endpoint_alpha"]/len(ct)
        series=[]; admissible=[]
        d=len(h[scope])
        # epsilon<1 and N>=n>=D+1 imply mu>c*g(D+1), in both versions.
        # Keep the original Bonferroni divisor, including unreachable cells.
        min_mu=arb("69.006275")*(d+1)/(1+arb(d+1).log())
        for i,x in enumerate(ct):
            ub=float(beta.isf(alpha,int(x)+1,n-int(x))) if x<n else 1.
            series.append(ub)
            hi=len(base[scope]) if len(ct)==1 else cells[0][i+1]
            feasible=not (arb(hi)<=min_mu)
            if feasible: admissible.append(i)
            rows.append(dict(scope=scope,mu_lower=0 if len(ct)==1 else cells[0][i],
                mu_upper=hi,overlaps_feasible_means=feasible,potential=int(x),
                draws=n,upper=ub,one_sided_cell_alpha=alpha))
        worst=max(admissible,key=series.__getitem__)
        meta[scope].update(draws=n,mean_cells=len(ct),feasible_mean_cells=len(admissible),
                           alpha=design["per_endpoint_alpha"],worst_potential=int(ct[worst]),upper=series[worst])
    save_csv(ROOT/"all_parameter_cells.csv",rows)
    save_json(ROOT/"all_parameter_upper.json",meta)
    print(meta,flush=True)


if __name__=="__main__":
    main()
