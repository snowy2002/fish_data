"""Audit budget identities, envelope coefficients and structural necessary events on the actual inputs."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import json
import math

from flint import arb,ctx
import numpy as np
import pandas as pd

from shared_data import ROOT,g,seed,sample,make_roster,quantile_plan,certified_output,cp,PROTOCOL,dump
from structural import UNIT,blocks,windows,coefficient_bank,order_cells
from paper_reference import reference_weights

def budget_check(table,m,d):
    n=table.n.to_numpy();N=table.N.to_numpy();C=table.C0.to_numpy();eta=table.eta.to_numpy()
    e=table.epsilon.to_numpy();b=m*e
    g0=lambda i:i/(1+np.log(i))
    assert np.all((C>=70)&(n>d)&(N>=n)&(0<e)&(e<1)&(eta>0)&(eta<1))
    raw=C*g0(n)/e
    assert np.allclose(raw,m-eta,rtol=3e-15,atol=1e-12)
    assert (np.ceil(raw)==m).all()
    low=90*g0(N);hi=90*g0(N+1)
    # Recheck any potentially ambiguous size/epsilon comparison using outward enclosures.
    tol=2.e-12*max(b.max(),1)
    near=(np.abs(b-hi)<=tol)|((N>n)&(np.abs(b-low)<=tol))|(1.-e<1e-11)
    assert np.all(b[~near]<hi[~near]) and np.all((N[~near]==n[~near])|(b[~near]>=low[~near]))
    with ctx.workprec(256):
        for r in table[near].itertuples():
            ee=arb(str(r.C0))*int(r.n)/((m-arb(str(r.eta)))*(1+arb(int(r.n)).log()))
            assert 0<ee and ee<1 and m*ee<90*arb(int(r.N+1))/(1+arb(int(r.N+1)).log())
            if r.N>r.n:assert m*ee>=90*arb(int(r.N))/(1+arb(int(r.N)).log())
    return int(near.sum())

def check_weights(d,limit):
    # Direct Chebyshev coefficient recurrence is independent of the ratio
    # recurrence used to build the envelope. Check both ends and an interior size.
    targets={d+1,limit,int(math.sqrt((d+1)*limit))}
    num=0
    with ctx.workprec(384):
        c=arb('69.006275')
        for a,b,cols in blocks(d,limit):
            for N in sorted(z for z in targets if a<=z<=b):
                L=1+arb(N).log()
                for j,column in enumerate(cols):
                    scale=2**(j+2)
                    k=int(((512/(c*2**j)).sqrt()*(j+3)*arb(2).log()*L).ceil().unique_fmpz())
                    h=list(reference_weights(c*2**j/(8*L),64*L,k))+[arb(1)]
                    assert len(h)<=len(column)
                    for rank in range(len(column)):
                        z=h[min(rank,len(h)-1)]*UNIT*scale/((scale+1)*d+a)
                        # Remove only the reference calculation's sub-unit width at
                        # exact fixed-point integers. The envelope itself is tested
                        # against the rigorous lower endpoint in those coincidences.
                        upper=arb(int(column[rank]))
                        if not z<=upper:
                            assert z.contains(upper) and float(z.rad())<1.e-20
                        num+=1
    return num

def group(row):
    k=row['key'];m=row['m'];d=row['D'];limit=row['Nmax']
    tdir=ROOT/'training'
    a=pd.read_csv(tdir/f'{k}_coarse.csv.gz',float_precision='round_trip')
    b=pd.read_csv(tdir/f'{k}_fine.csv.gz',float_precision='round_trip')
    t=pd.concat([a,b],ignore_index=True).drop_duplicates(['n','N','C0','eta'])
    locked=json.loads((tdir/f'{k}_selection.json').read_text())
    assert locked['unique_settings']==len(t)
    ambiguous=budget_check(t,m,d)
    audited_weights=check_weights(d,limit)
    counts,base=sample(row['csv'],row['sha256'])
    cases=[locked['old'],locked['new']]
    lifted=a[a.N>a.n].sort_values(['train_hits','N'],ascending=[False,True])
    if len(lifted):
        v=lifted.iloc[0]
        cases.append(dict(n=int(v.n),N=int(v.N),C0=float(v.C0),eta=float(v.eta),epsilon=float(v.epsilon),version='lifted'))
    cases={(s['n'],s['N'],s['C0'],s['eta']):s for s in cases}.values()
    plans=[(s,quantile_plan(s,m,d)) for s in cases]
    values=windows(m,d)
    if values is not None:
        edges,starts,ends=values;tab,_,_,_=coefficient_bank(counts,limit)
    else:tab=None
    tests=positive=0
    # Fresh seeds from the independent structural stream. For a true gain
    # its own mean cell must pass the necessary event on precisely that order.
    for i in (1,22,93,191,552,700):
        seq=np.random.default_rng(seed(MASTER,k,'necessary',i)).permutation(base)
        if tab is not None:possible=order_cells(seq,d,tab,np.diff(tab,axis=0),starts,ends)
        for s,plan in plans:
            output=certified_output(seq,plan);tests+=1
            if output>d:
                assert tab is not None
                mu=69.006275*g(s['N'])/s['epsilon']
                ix=min(len(edges)-2,np.searchsorted(edges,mu,side='right')-1)
                assert 0<=ix and edges[ix]<=mu<=edges[ix+1] and possible[ix],(k,i,s,output)
                positive+=1
    return dict(key=k,validated_configs=len(t),arb_boundary_rechecks=ambiguous,reference_coefficients=audited_weights,
                necessary_order_checks=tests,checked_positive=positive)

if __name__=='__main__':
    roster=make_roster();MASTER=json.loads((ROOT/'structural_seeds.json').read_text())['entropy']
    with ProcessPoolExecutor(4,mp_context=get_context('fork')) as pool:
        audits=list(pool.map(group,sorted(roster,key=lambda r:r['m'],reverse=True)))
    df=pd.DataFrame(audits)
    df.to_csv(ROOT/'numerical_audit.csv',index=False)
    print(df.sum(numeric_only=True).to_dict(),flush=True)
