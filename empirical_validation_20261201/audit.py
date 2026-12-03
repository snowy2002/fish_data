"""Independent checks of Eq. (16), the gain counts and the simultaneous intervals."""

import csv
import math

import numpy as np
from flint import arb, arb_poly, ctx
from scipy.special import gammaln
from scipy.stats import beta, poisson

from validate import DESIGNS, OUT, Estimators, generator, inventory, json_write


def direct_h(n):
    # Expand T_k(a+b*x) directly instead of using the positive ratio recurrence.
    with ctx.workprec(256):
        length = 1+arb(n).log()
        c = arb('69.006275')
        jmax = int(((256*length**2/c).log()/arb(2).log()).floor().unique_fmpz())
        result = []
        for j in range(jmax+1):
            a,b = c*2**j/(8*length),64*length
            z = arb_poly([(b+a)/(b-a),-2/(b-a)])
            k = int(((512/(c*2**j)).sqrt()*(j+3)*arb(2).log()*length).ceil().unique_fmpz())
            prev,cur = arb_poly([1]),z
            for _ in range(1,k):
                prev,cur = cur,2*z*cur-prev
            result.append(np.array([float(1-math.factorial(i)*cur[i]/cur[0]) for i in range(k+1)]))
        return result


def direct_scores(hist,calc):
    # Hypergeometric probability from falling factorials; Poisson probabilities
    # from SciPy's PMF. Neither recurrence in validate.py is used here.
    hs=direct_h(calc.n)
    k=max(map(len,hs))-1
    hdiff=np.zeros((k+1,len(hs)))
    for j,h in enumerate(hs):
        hdiff[:len(h),j]=h-1
    t=np.arange(calc.lo,calc.hi+1)
    wt=poisson.pmf(t,calc.mu)
    wt/=wt.sum()
    limit=110
    def log_falling(x,max_order):
        x=np.atleast_1d(x)
        out=np.zeros((max_order+1,len(x)))
        with np.errstate(divide='ignore'):
            for power in range(1,max_order+1):
                out[power]=out[power-1]+np.log(np.maximum(x-power+1,0))
        return out
    selected=log_falling(t,k)
    omitted=log_falling(calc.m-t,limit)
    total=log_falling(calc.m,limit)[:,0]
    observed=np.count_nonzero(hist)
    z=np.full(len(hs),float(observed))
    rlist,nr=np.unique(hist[(hist>0)&(hist<limit)],return_counts=True)
    for r,multiplicity in [*zip(rlist,nr),(limit,0)]:
        ell=np.arange(min(k,r)+1)
        log_choose=gammaln(r+1)-gammaln(ell+1)-gammaln(r-ell+1)
        prob=np.exp(log_choose[:,None]+selected[ell]+omitted[r-ell]-total[r]) @ wt
        if r==limit:
            assert np.sum(prob)*np.max(np.abs(hdiff))*len(hist)<1e-8
        else:
            z+=multiplicity*(prob @ hdiff[ell])
    raw=(z-calc.delta*calc.n)/(1+calc.delta)
    return int(min(calc.n,max(observed,math.ceil(max(raw))))),z


def main():
    with (OUT/'rates.csv').open() as stream:
        rates=list(csv.DictReader(stream))
    family=3*sum(int(r['trials'])>1 for r in rates)
    for row in rates:
        k=int(row['trials'])
        assert int(row['correct'])+int(row['too_high'])+int(row['too_low'])==k
        assert int(row['joint'])<=min(int(row['correct']),int(row['gain']))
        if k>1:
            x=int(row['joint'])
            expected=0 if not x else beta.ppf(.01/(2*family),x,k-x+1)
            assert abs(float(row['joint_lo99'])-expected)<1e-13
    with (OUT/'first_draws.csv').open() as stream:
        examples={r['design']:r for r in csv.DictReader(stream) if r['scheme']=='holdout'}
    results={}
    for tag,source,m,n,c0,ep in DESIGNS:
        if tag not in ('fish_8k','fish_16k','fish_32k','fish_5pct','raja_full'):
            continue
        _,counts=inventory(source)
        hist=(counts if counts.sum()==m else
              generator(tag,'holdout','observations').multivariate_hypergeometric(counts,m,size=128)[0])
        calc=Estimators(m,n,c0,ep)
        table,_=calc.mean_table(len(hist))
        out,z=direct_scores(hist,calc)
        ref_z=table[np.minimum(hist,len(table)-1)].sum(axis=0)
        diff=float(np.max(np.abs(z-ref_z)))
        assert diff<2e-7 and out==int(examples[tag]['rb_mean'])
        results[tag]=dict(observed=int(np.count_nonzero(hist)),independent_estimate=out,
                          maximum_difference_in_scale_score=diff)
    with (OUT/'field_pairs.csv').open() as stream:
        pairs=list(csv.DictReader(stream))
    for row in pairs:
        d,est,eff,size,n=(int(row[x]) for x in ('train_D','rb_mean','reference_effective','reference_species','n'))
        assert int(row['joint'])==int(est>d and min(n,eff)<=est<=min(size,n))
    json_write('numeric_audit.json',dict(rates_rechecked=len(rates),field_rows_rechecked=len(pairs),
                                         family=family,independent_formula_outputs=results))
    print(results)


if __name__=='__main__':
    main()
