"""Repeated fixed-histogram shuffles. Certify every quantile with integer bounds."""
import math
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from flint import arb, ctx
from scipy.stats import beta

from design import DATA, FISH, ROOT, SCOPES, SETTINGS, generator, read, save, write_rows
sys.path.insert(0, '/home/snowy/OSST')
from paper_reference import reference_weights
sys.path.insert(0, str(DATA/'multi_dataset_20261130'))
from algorithm import evaluate, events

COEFF_UNIT = 2**40
PROB_UNIT = 2**54


def fixed_bounds(value, unit):
    low = (value.lower()*unit).floor().unique_fmpz()
    high = (value.upper()*unit).ceil().unique_fmpz()
    assert low is not None and high is not None
    return int(low), int(high)


class OrderQuantile:
    def __init__(self, n, m, d, constant):
        self.n, self.m, self.d = n, m, d
        with ctx.workprec(384):
            L = 1+arb(n).log()
            epsilon = constant*arb(n)/((arb(m)-arb('0.5'))*L)
            c = arb('69.006275')
            assert (constant*arb(n)/(epsilon*L)).ceil().unique_fmpz() == m
            assert 90*arb(n+1)/(1+arb(n+1).log()) > m*epsilon  # lifted N=n
            mu = c*(arb(m)-arb('0.5'))/constant
            jmax = int(((256*L**2/c).log()/arb(2).log()).floor().unique_fmpz())
            self.tables = []
            for j in range(jmax+1):
                k = int(((512/(c*2**j)).sqrt()*(j+3)*arb(2).log()*L).ceil().unique_fmpz())
                h = reference_weights(c*2**j/(8*L),64*L,k)
                assert h[0].is_zero()
                table = np.array([fixed_bounds(value, COEFF_UNIT) for value in (*h,arb(1))],dtype=np.int64)
                den = 2**(j+2)
                assert d*den*int(abs(table).max())+n*COEFF_UNIT < 2**62
                self.tables.append((den,table))
            self.max_rank = max(len(table)-1 for _,table in self.tables)
            term = (-mu).exp()
            weights = [fixed_bounds(term,PROB_UNIT)]
            weight_sum = term
            for t in range(1,m+1):
                term *= mu/t
                weight_sum += term
                weights.append(fixed_bounds(term,PROB_UNIT))
            tail = 1-mu.gamma_upper(m+1,regularized=1)
            assert (tail+weight_sum).contains(arb(1))
            self.tail = fixed_bounds(tail,PROB_UNIT)
            self.prefix = np.vstack([np.zeros((1,2),dtype=np.int64),np.cumsum(weights,axis=0,dtype=np.int64)])
            assert self.prefix[-1,0]+self.tail[0] <= PROB_UNIT <= self.prefix[-1,1]+self.tail[1]
            assert 50*(self.prefix[-1,1]+self.tail[1]) < 2**62

    def score(self, ranks):
        pos = np.flatnonzero(ranks <= self.max_rank)
        r = ranks[pos]
        seen = np.cumsum(r==1)
        assert seen[-1]==self.d
        lower, upper = seen.copy(), seen.copy()
        for den, table in self.tables:
            idx = np.minimum(r,len(table)-1)
            old = np.minimum(r-1,len(table)-1)
            # The increments of each consistently rounded table telescope, so
            # these are exact bounds for the sum over currently present species.
            z = np.cumsum(table[idx]-table[old],axis=0)
            integers = -((self.n*COEFF_UNIT-den*z)//((den+1)*COEFF_UNIT))
            np.maximum(lower,integers[:,0],out=lower)
            np.maximum(upper,integers[:,1],out=upper)
        low_values = np.r_[1,np.clip(lower,1,self.n+1)]
        high_values = np.r_[1,np.clip(upper,1,self.n+1)]
        starts,ends = np.r_[0,pos+1],np.r_[pos,self.m]
        mass = self.prefix[ends+1]-self.prefix[starts]
        lower_cdf = np.zeros(self.n+2,dtype=np.int64)
        upper_cdf = lower_cdf.copy()
        lower_cdf[1],upper_cdf[1] = self.tail
        np.add.at(lower_cdf,high_values,mass[:,0]);np.add.at(upper_cdf,low_values,mass[:,1])
        low,high = lower_cdf.cumsum(),upper_cdf.cumsum()
        q = int(np.flatnonzero(50*low>=PROB_UNIT)[0])
        assert q==int(np.flatnonzero(50*high>=PROB_UNIT)[0]), 'unresolved quantile'
        return q,min(self.n,max(self.d,q))


def run_scope(scope):
    protocol = read(SETTINGS)
    record = read(FISH/SCOPES[scope]); plan=record['result']
    d,m,n=plan['D'],plan['m'],plan['n']
    original=np.repeat(np.arange(d,dtype=np.int32),record['population']['counts'])
    calc=OrderQuantile(n,m,d,plan['C0'])
    assert len(original)==m and plan['C0']==72 and n==d+5
    rows=[]
    for rep in range(protocol['focal_shuffles_per_scope']):
        seq=generator(protocol['entropy_hex'],scope,rep).permutation(original)
        ranks=events(seq)
        q,result=calc.score(ranks)
        if rep%500==0:  # compare to the earlier implementation on the same sequence
            ref=evaluate(ranks,n,plan['C0'],'eq9')
            assert (q,result)==(ref['Q'],ref['output'])
        rows.append(dict(replicate=rep,Q=q,output=result,gain=result-d))
    write_rows(ROOT/f'{scope}_shuffles.csv',rows)
    gains=np.array([row['gain'] for row in rows]);x=int((gains==5).sum());trials=len(rows)
    # Two primary proportions, central intervals at 1-.05/2 each.
    tail=.05/(2*2)
    lo=0 if x==0 else float(beta.ppf(tail,x,trials-x+1))
    hi=1 if x==trials else float(beta.isf(tail,x+1,trials-x))
    output=dict(D=d,m=m,n=n,C0=plan['C0'],epsilon=plan['epsilon'],shuffles=trials,
                plus_five=x,proportion=x/trials,simultaneous95=[lo,hi],
                gain_counts=np.bincount(gains,minlength=6).tolist(),mean_gain=float(gains.mean()),
                empirical_lower_5th_output=int(np.sort(gains+d)[math.ceil(.05*trials)-1]),
                median_output=float(np.median(gains+d)), prefix_outputs_certified=trials,
                original_selector_output=d)
    print(scope,output,flush=True)
    return scope,output


if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as workers:
        summaries=dict(workers.map(run_scope,SCOPES))
    save(ROOT/'focal_results.json',summaries)
