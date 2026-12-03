"""Validate support estimates against empirical inventories using fresh samples.

Run with OPENBLAS_NUM_THREADS=1 /home/snowy/OSST/.venv/bin/python validate.py.
The named fish_data inputs and the existing polynomial implementation are used.
"""

import csv
import hashlib
import json
import math
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from openpyxl import load_workbook
from scipy.stats import beta, binom, hypergeom, poisson

OUT = Path(__file__).resolve().parent
DATA = OUT.parent
sys.path.append(str(DATA / 'multi_dataset_20261130'))
from algorithm import c, coeff, evaluate, events, maxsize, q0

TRIALS = 10000
THETA = 1 / 50
ROUND_MARGIN = 1e-7
FRESH_SEED = '20261201-joint-holdout-confirmation-v1'
# Fixed before drawing the confirmation samples. The first two sample sizes were
# motivated by a separate pilot. n and epsilon stay fixed across each run.
DESIGNS = [
    ('excel_8k', 'excel', 8192, 640, 70, None),
    ('excel_16k', 'excel', 16384, 640, 70, None),
    ('excel_32k', 'excel', 32768, 448, 70, None),
    ('excel_5pct', 'excel', math.ceil(70 * 640 / (.05 * (1 + math.log(640)))), 640, 70, .05),
    ('excel_full', 'excel', 524181, 604, 72, None),
    ('raja_full', 'raja', 2428, 103, 72, None),
]
# Replicate the workbook designs after independently checking taxonomic classes.
# Only the complete-inventory design changes m, to the number of fish records.
DESIGNS += [(tag.replace('excel','fish'), 'fish', (524122 if tag=='excel_full' else m), n, c0, ep)
            for tag,source,m,n,c0,ep in DESIGNS if source=='excel']


def csv_write(name, rows):
    with (OUT / name).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def json_write(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def generator(*tags):
    key = '|'.join((FRESH_SEED, *map(str, tags))).encode()
    return np.random.Generator(np.random.PCG64DXSM(int.from_bytes(hashlib.sha256(key).digest(), 'big')))


@lru_cache(None)
def fish_names():
    with (OUT / 'taxonomy.csv').open() as stream:
        return {r['species_name'] for r in csv.DictReader(stream)
                if set(r['source_class'].split('|')) <=
                {'Actinopterygii','Actinopteri','Teleostei','Elasmobranchii'}}


@lru_cache(None)
def inventory(source):
    if source == 'fish':
        all_names, all_counts = inventory('excel')
        keep = [i for i,name in enumerate(all_names) if name in fish_names()]
        names, counts = [all_names[i] for i in keep], all_counts[keep]
        assert len(names)==599 and sum(counts)==524122
    elif source == 'excel':
        book = load_workbook(DATA / 'NRMN_2013_礁鱼物种分布.xlsx', read_only=True, data_only=True)
        species = list(book['物种明细'].values)[7:]
        names = [r[1] for r in species]
        counts = [int(r[2]) for r in species]
        frequencies = {int(r[0]): int(r[1]) for r in list(book['目击次数频数表'].values)[7:]}
        book.close()
        assert len(names) == len(set(names)) == 603 and sum(counts) == 524181
        assert Counter(counts) == frequencies
    else:
        file = DATA / 'gain5_20261130' / 'fish_only_counts.csv'
        with file.open() as stream:
            rows = list(csv.DictReader(stream))
        names, counts = [r['species_name'] for r in rows], [int(r['count']) for r in rows]
        with (file.parent / 'source_survey_rows.csv').open() as stream:
            check = Counter()
            for row in csv.DictReader(stream):
                if row['class'] == 'Actinopterygii':
                    check[row['species_name']] += int(row['total'])
        assert check == dict(zip(names, counts))
        assert len(names) == len(set(names)) == 98 and sum(counts) == 2428
    return names, np.array(counts, dtype=np.int64)


class Estimators:
    def __init__(self, m, n, constant, fixed_epsilon):
        self.m, self.n, self.constant = m, n, constant
        self.epsilon = (constant*n/((m-.5)*(1+math.log(n)))
                        if fixed_epsilon is None else fixed_epsilon)
        assert 0 < self.epsilon < 1 and math.ceil(constant*n/(self.epsilon*(1+math.log(n)))) == m
        self.N = max(n, maxsize(m*self.epsilon))
        assert self.N == n  # true for these designs only
        tables, delta, bc, degrees = coeff(self.N)
        self.h = [np.array(row, dtype=float) for row in tables]
        self.delta = np.array(delta, dtype=float)
        self.mu = c*n/(self.epsilon*(1+math.log(n)))
        self.tau = float(poisson.sf(m, self.mu))
        self.lo = int(poisson.ppf(2e-15, self.mu))
        self.hi = min(m, int(poisson.isf(2e-15, self.mu)))
        t = np.arange(self.lo, self.hi+1)
        # Generate stable Poisson masses around the mode, normalized to the
        # probability of this window. Both omitted tails are bounded explicitly.
        mode = int(self.mu) - self.lo
        mass = np.ones(len(t))
        mass[:mode] = np.cumprod(t[1:mode+1][::-1] / self.mu)[::-1]
        mass[mode+1:] = np.cumprod(self.mu / t[mode+1:])
        self.missing = float(poisson.cdf(self.lo-1, self.mu) + max(0., poisson.sf(self.hi, self.mu)-self.tau))
        self.mass = mass * ((1-self.tau-self.missing) / mass.sum())
        assert self.missing < 6e-15
        eq = bc + 100/n + 50*math.exp(-31*(1+math.log(n))-1) + 50*math.exp(-c*n/(1+math.log(n))) + 50*self.tau
        assert binom.logcdf(n-1, m, self.epsilon) < math.log(min(q0, eq))
        rb_upper = min(38/125,64*bc/225) if n>=75 else 64*bc/225
        rb_lower = 2/n + math.exp(-31*(1+math.log(n))-1) + math.exp(-c*n/(1+math.log(n))) + 2*bc/169
        rb_error = rb_upper/(1-self.tau) + min(binom.cdf(n-1,m,self.epsilon),rb_lower/(1-self.tau))
        self.mean_certificate = 1-min(1.,float(rb_error))
        self.degrees = degrees

    def mean_table(self, species):
        # At a fixed prefix size t, the retained count out of r copies is
        # Hypergeom(m, t, r). Add the r labeled positions one at a time. Keep
        # states 0..k since the original score is identically 1 above k.
        k = max(self.degrees)
        t = np.arange(self.lo, self.hi+1)
        ell = np.arange(k+1)[:,None]
        state = np.zeros((k+1, len(t)))
        state[0] = 1
        weights = self.mass/(1-self.tau)
        corrections = np.zeros((len(self.h), k+1))
        for j, h in enumerate(self.h):
            corrections[j, :len(h)-1] = h[:-1]-1
        result = [np.zeros(len(self.h))]
        checks = {}
        for r in range(1, min(self.m, 301)+1):
            take = np.clip((t-ell)/(self.m-r+1), 0, 1)
            advance = state*take
            state *= 1-take
            state[1:] += advance[:-1]
            small = state @ weights
            result.append(1+corrections@small)
            if r in (1, 4, 17, k+5):
                # Independent direct PMF check at five window points, including its endpoints.
                ix = np.linspace(0,len(t)-1,5,dtype=int)
                direct = hypergeom.pmf(ell, self.m, t[ix], r)
                checks[r] = float(np.max(np.abs(direct-state[:,ix])))
                assert checks[r] < 2e-9
                if r == 1:
                    keep = self.mu/self.m*(1-poisson.pmf(self.m,self.mu)/(1-self.tau))
                    assert np.max(np.abs(result[-1]-np.array([h[1] for h in self.h])*keep)) < 2e-8
            # Hypergeometric retained counts increase stochastically with r.
            # The last row stands for all higher counts, whose h is within
            # the following truncation error of 1 (including missing t mass).
            error = (small.sum()+self.missing/(1-self.tau))*np.max(np.abs(corrections))*species
            if r > k+5 and error < 5e-10:
                result.append(np.ones(len(self.h)))
                return np.array(result), dict(last_exact_r=r, tail_score_error_bound=float(error),
                                              paper_uniform_lower_bound=self.mean_certificate,
                                              max_reference_pmf_difference=max(checks.values()))
        raise ArithmeticError('Unresolved high-count tail')

    def mean_output(self, hist, table):
        cap = len(table)-1
        rows = np.array([np.bincount(np.minimum(row,cap),minlength=cap+1) for row in hist])
        z = rows @ table
        d = np.count_nonzero(hist,axis=1)
        scores = np.max((z-self.delta*self.N)/(1+self.delta), axis=1)
        low = np.minimum(self.n,np.maximum(d,np.ceil(scores-ROUND_MARGIN))).astype(int)
        high = np.minimum(self.n,np.maximum(d,np.ceil(scores+ROUND_MARGIN))).astype(int)
        assert np.array_equal(low,high), 'Unresolved numerical ceiling'
        return low

    def prefix_output(self, hist, rng, compare=False):
        d = np.count_nonzero(hist)
        if self.tau >= THETA:
            return min(self.n,d)
        # Conditional on the histogram, first assign the central window its
        # labels, then randomly order those labels. There is no need to order
        # the two tails for the quantile bracket.
        middle = rng.multivariate_hypergeometric(hist, self.hi-self.lo)
        remainder = hist-middle
        after = rng.multivariate_hypergeometric(remainder, self.m-self.hi)
        before = remainder-after
        labels = np.arange(len(hist))
        seq = rng.permutation(np.repeat(labels, middle))
        ranks = events(seq)+before[seq]
        distinct = np.count_nonzero(before)+np.r_[0,np.cumsum(ranks==1)]
        score = np.full(len(distinct),-np.inf)
        for delta,h in zip(self.delta,self.h):
            cap = len(h)-1
            initial = np.sum(h[np.minimum(before,cap)])
            updates = h[np.minimum(ranks,cap)]-h[np.minimum(ranks-1,cap)]
            z = initial+np.r_[0,np.cumsum(updates)]
            score = np.maximum(score,(z-delta*self.N)/(1+delta))
        def cdf_quantile(side):
            values = np.clip(np.maximum(distinct,np.ceil(score+side*ROUND_MARGIN)),1,self.N+1).astype(int)
            cdf = self.tau+np.cumsum(np.bincount(values,weights=self.mass,minlength=self.N+2))
            cdf[0]=0
            target = THETA-self.missing-1e-10 if side<0 else THETA+1e-10
            return min(self.n,max(d,int(np.searchsorted(cdf,target))))
        out = cdf_quantile(-1)
        assert out == cdf_quantile(1), 'Unresolved prefix quantile'
        if compare:
            full = np.concatenate((rng.permutation(np.repeat(labels,before)),seq,
                                   rng.permutation(np.repeat(labels,after))))
            ref = evaluate(events(full),self.n,self.constant,'lifted',epsilon_override=self.epsilon)
            assert ref['output']==out
        return out


def run_design(spec):
    tag, source, m, n, constant, fixed_epsilon = spec
    names, counts = inventory(source)
    calc = Estimators(m,n,constant,fixed_epsilon)
    table, kernel_audit = calc.mean_table(len(counts))
    p = counts/counts.sum()
    effective = int(np.searchsorted(np.cumsum(np.sort(counts)[::-1]),
                                    (1-calc.epsilon)*counts.sum())+1)
    rows, examples = [], []
    for scheme in ('iid','holdout'):
        fixed_histogram = scheme=='holdout' and m==counts.sum()
        # When all records are observed, beating D and staying <= S is
        # structurally impossible. Use a single order as a recorded example.
        trials = 1 if fixed_histogram else TRIALS
        rng = generator(tag,scheme,'observations')
        order_rng = generator(tag,scheme,'order')
        acc = {key:[] for key in ('count_selector','ordered_quantile','rb_mean')}
        if calc.tau >= THETA:
            acc['rb_cdf']=[]
        ds = []
        for start in range(0,trials,128):
            size = min(128,trials-start)
            if fixed_histogram:
                hist = counts[None,:]
            elif scheme=='iid':
                hist = rng.multinomial(m,p,size=size)
            else:
                hist = rng.multivariate_hypergeometric(counts,m,size=size)
            d = np.count_nonzero(hist,axis=1)
            count_est = np.minimum(d,n)
            mean_est = calc.mean_output(hist,table)
            if calc.tau >= THETA:
                prefix_est = count_est
                acc['rb_cdf'].append(count_est)
            else:
                prefix_est = np.array([calc.prefix_output(row,order_rng,compare=start==0 and ix==0)
                                       for ix,row in enumerate(hist)])
            ds.append(d)
            acc['count_selector'].append(count_est)
            acc['ordered_quantile'].append(prefix_est)
            acc['rb_mean'].append(mean_est)
            if start == 0:
                examples.append(dict(design=tag,scheme=scheme,sample_size=m,observed=int(d[0]),
                                     ordered=int(prefix_est[0]),rb_mean=int(mean_est[0]),count=int(count_est[0]),
                                     in_inventory_but_not_in_sample=int(len(names)-d[0]),
                                     predicted_gain_mean=int(mean_est[0]-d[0])))
        d = np.concatenate(ds)
        for method,pieces in acc.items():
            s = np.concatenate(pieces)
            correct = (s>=min(effective,n)) & (s<=min(len(names),n))
            gain = s>d
            dif = s-d
            rows.append(dict(design=tag,source=source,scheme=scheme,method=method,m=m,n=n,C0=constant,
                             epsilon=calc.epsilon,S_star=len(names),S_effective=effective,tau=calc.tau,
                             trials=trials,mean_D=float(d.mean()),mean_S=float(s.mean()),mean_gain=float(dif.mean()),
                             gain_p05=float(np.quantile(dif,.05)),gain_p50=float(np.median(dif)),
                             gain_p95=float(np.quantile(dif,.95)),min_S=int(s.min()),max_S=int(s.max()),
                             too_low=int(np.sum(s<min(effective,n))),too_high=int(np.sum(s>min(len(names),n))),
                             correct=int(correct.sum()),gain=int(gain.sum()),joint=int(np.sum(correct & gain))))
    print(tag,'completed',flush=True)
    return rows,examples,kernel_audit


def field_check():
    names,counts = inventory('raja')
    groups = json.loads((DATA/'gain5_20261130/candidates.json').read_text())
    target = next(g for g in groups if g['kind']=='survey' and g['key']=='912344510')
    visits = [g for g in groups if g['kind']=='survey' and g['key']!=target['key'] and all(
        g['metadata'][field]==target['metadata'][field] for field in ('site_code','survey_date','program','ecoregion','country'))]
    genera = {name.split()[0] for name in names}
    known = set(names)
    evidence=[]
    for visit in visits:
        for species,count in zip(visit['species'],visit['counts']):
            if species not in known and species.split()[0] in genera:
                evidence.append(dict(training_survey=target['key'],verification_survey=visit['key'],
                                     site=visit['metadata']['site_code'],date=visit['metadata']['survey_date'],
                                     additional_fish=species,verification_sightings=count))
    assert len(visits)==1 and len({row['additional_fish'] for row in evidence})==len(evidence)
    csv_write('same_day_fish.csv',evidence)
    return dict(training_fish=len(counts),comparison_ids=[v['key'] for v in visits],
                additional_documented_same_genus_fish=len(evidence),
                documented_union_at_least=len(counts)+len(evidence))


def main():
    json_write('design.json',dict(seed=FRESH_SEED,trials=TRIALS,designs=DESIGNS,
        events=['paper interval','strictly greater than sample D','both'],
        intervals='two-sided Clopper-Pearson, simultaneous 99% Bonferroni over all simulated rows and all three events',
        scope='rates conditional on fixed archive; holdout without replacement; iid with replacement'))
    with ProcessPoolExecutor(max_workers=4,mp_context=get_context('fork')) as workers:
        results=list(workers.map(run_design,DESIGNS))
    rows=[r for group,_,_ in results for r in group]
    tests=3*sum(r['trials']>1 for r in rows)
    tail=.01/(2*tests)
    for row in rows:
        k=row['trials']
        for metric in ('correct','gain','joint'):
            x=row[metric]
            row[metric+'_rate']=x/k
            row[metric+'_lo99']=('' if k==1 else 0 if x==0 else float(beta.ppf(tail,x,k-x+1)))
            row[metric+'_hi99']=('' if k==1 else 1 if x==k else float(beta.isf(tail,x+1,k-x)))
    csv_write('rates.csv',rows)
    csv_write('first_draws.csv',[r for _,examples,_ in results for r in examples])
    json_write('checks.json',dict(interval_family_size=tests,each_tail=tail,field=field_check(),
                                 rb_mean_checks={spec[0]:item[2] for spec,item in zip(DESIGNS,results)}))


if __name__=='__main__':
    main()
