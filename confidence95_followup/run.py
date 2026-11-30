"""95% checks for the two supplied fixed-sample confidence theorems.

Run with the OSST virtual environment. Saved random orders are reused on replay.
Group sizes and sampling frames are treated as fixed in the statistical analysis.
"""
import csv
import hashlib
import json
import math
import os
import sys
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import numpy as np
from flint import arb, ctx
from scipy.stats import binom

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent
OSST = Path('/home/snowy/OSST')
sys.path.insert(0, str(DATA / 'multi_dataset_20261130'))
from algorithm import evaluate, events

GROUP_CAP = 262_144
SAMPLE_CAP = 2_000_000
CS = (70, 72, 90)
BASE_FAILURE = Fraction(16299, 49000)
C_MIN = '69.00628'
COUNT_SPEND = Fraction(1, 1000)
MEDIAN_SPEND = Fraction(49, 1000)
ctx.prec = 256


def write_json(name, value):
    (ROOT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def write_csv(name, rows):
    if not rows:
        raise ValueError(f'No rows for {name}')
    with (ROOT / name).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def load(path):
    return json.loads(path.read_text())


def feasible(n, budget, constant):
    val = arb(str(constant)) * n / (1 + arb(n).log())
    if val < budget:
        return True
    if val >= budget:
        return False
    raise ArithmeticError('Unresolved budget inequality')


@lru_cache(None)
def largest_cap(budget, constant):
    # Budgets in this experiment include exact half integers. epsilon must be < 1.
    low, high = 0, int(budget) + 1
    while low + 1 < high:
        mid = (low + high) // 2
        if feasible(mid, budget, constant):
            low = mid
        else:
            high = mid
    assert not feasible(high, budget, constant)
    return low


def median_failure(k):
    # Binomial tail, as a single exact rational number.
    a, b = BASE_FAILURE.numerator, BASE_FAILURE.denominator
    numerator = sum(math.comb(k, j) * a**j * (b-a)**(k-j)
                    for j in range(k//2 + 1, k+1))
    return Fraction(numerator, b**k)


def family_design():
    # For a fixed candidate use the exact tail. The product is decreasing for odd k:
    # both the median error and the number of feasible caps per block decrease.
    k = 1
    while True:
        n_cap = largest_cap(SAMPLE_CAP//k, 70)
        hypotheses = GROUP_CAP * len(CS) * n_cap
        approx = hypotheses * binom.sf(k//2, k, float(BASE_FAILURE))
        if approx < 0.055:
            risk = hypotheses * median_failure(k)
            if risk <= MEDIAN_SPEND:
                previous = GROUP_CAP * len(CS) * largest_cap(SAMPLE_CAP//(k-2),70) * median_failure(k-2)
                assert previous > MEDIAN_SPEND
                return k, n_cap, hypotheses, risk
        k += 2


def parameter_certificate():
    max_n = largest_cap(SAMPLE_CAP, C_MIN)
    # beta at the minimum possible epsilon controls counting simultaneously over
    # all epsilon at a fixed n. Smaller epsilon can only increase effective support.
    # Bound its binomial tail by exp[-n I(69/L)], using 69 < C_min.
    total = arb(0)
    rows = []
    for power in range(max_n.bit_length()):
        lo, hi = 2**power, min(2**(power+1)-1, max_n)
        low_l, high_l = 1+arb(lo).log(), 1+arb(hi).log()
        j = int(((256*low_l**2/arb('69.006275')).log()/arb(2).log()).floor().unique_fmpz())
        b_lower = Fraction(16*(4**(j+1)-1), 3*hi)
        assert b_lower > BASE_FAILURE and Fraction(64,225)*b_lower >= Fraction(13,40)
        risk = arb(0)
        if hi >= 2:
            x = arb(69)/high_l
            assert x > 1
            risk = (-max(lo,2)*(x-1-x.log())).exp() * (hi-max(lo,2)+1)
            assert risk < arb('0.05')
            total += risk
        rows.append(dict(first=lo, last=hi, J_min=j, B_lower=str(b_lower), sum_beta_upper=risk.str(16)))
    assert GROUP_CAP * total < arb('0.001')
    write_csv('parameter_bounds.csv',rows)
    return dict(max_n=max_n, count_union_bound=(GROUP_CAP*total).str(18),
                count_bound_per_group=total.str(18),
                lifted_single_confidence_ceiling='131/196',
                old_selector='count for all admissible caps at these budgets',
                count_uniformity='For each n use epsilon0=69*n/(m*(1+ln n)). Monotonicity of effective support covers larger epsilons. Sum over n and group slots.')


def population_list():
    groups = load(DATA/'gain5_20261130/candidates.json')
    other = load(DATA/'multi_dataset_20261130/populations.json')
    region = {tuple(p['key']):p for p in groups if p['kind']=='region_year'}
    old_names = {}
    for p in other:
        if p['dataset']=='nrmn':
            key = tuple(p['group'][s] for s in ('program','ecoregion','year'))
            target = region[key]
            assert dict(zip(p['species'],p['counts'])) == dict(zip(target['species'],target['counts']))
            old_names[target['id']] = p['id']
        else:
            groups.append(dict(id=p['id'],kind=p['dataset'],m=p['N'],D=p['S'],counts=p['counts']))
    pure = load(DATA/'gain5_20261130/fish_only.json')['population']
    groups.append(dict(id=pure['id'],kind='RAJA3_fish_only',m=sum(pure['counts']),D=len(pure['counts']),counts=pure['counts']))
    assert len({p['id'] for p in groups}) == len(groups)
    for p in groups:
        p['alias']=old_names.get(p['id'],'')
        assert p['m']==sum(p['counts']) <= SAMPLE_CAP and len(p['counts'])==p['D']
    return groups


def registry_check():
    audit=load(DATA/'gain5_20261130/data_audit.json')
    prepared=OSST/'results_real_l01_20261104/prepared'
    # Reserve both taxonomic scopes, also for groups screened out by their richness.
    registry=audit['all_surveys']
    for file in prepared.glob('*_all_group_summary.csv'):
        with file.open() as stream:
            registry+=sum(1 for _ in csv.DictReader(stream))
    registry+=10  # other historical populations
    assert 2*registry<=GROUP_CAP
    return 2*registry


def permutation(p):
    # iid uniform keys, reject the entire draw if keys tie. With ideal random bits
    # each ordering of the m observation slots is equally likely. Choose one order
    # and store it before considering block outputs. Never keep the best of shuffles.
    directory = ROOT/'orders'
    directory.mkdir(exist_ok=True)
    path = directory/(p['id']+'.npz')
    counts = np.array(p['counts'],dtype=np.int64)
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            order = saved['order']
    else:
        while True:
            keys = np.frombuffer(os.urandom(8*p['m']),dtype='<u8')
            ix = np.argsort(keys)
            if np.all(keys[ix[1:]] != keys[ix[:-1]]):
                break
        order=np.repeat(np.arange(len(counts),dtype=np.uint16),counts)[ix]
        temp = path.with_suffix('.pending.npz')
        np.savez_compressed(temp,order=order)
        temp.replace(path)
    assert np.array_equal(np.bincount(order,minlength=len(counts)),counts)
    return order


def focal():
    rows=[]
    for source in ('winner.json','fish_only.json'):
        w=load(DATA/'gain5_20261130'/source)['result']
        n,m,c=int(w['n']),int(w['m']),int(w['C0'])
        ep=c*arb(n)/((arb(m)-arb('0.5'))*(1+arb(n).log()))
        # Positive binomial mass recurrence avoids underflow and 1 minus rounding.
        term=(1-ep)**m
        beta=term
        for v in range(1,n):
            term=term*(m-v+1)*ep/(v*(1-ep));beta+=term
        assert beta>0 and beta<arb('0.05')
        block_size = m//23
        assert largest_cap(block_size,70) == 3
        assert 90*arb(n+1)/(1+arb(n+1).log())>m*ep
        assert arb(65)/196+beta < arb(16299)/49000 and beta < arb(100)/n
        independent_beta = (1-ep).beta_lower(m-n+1,n,regularized=1)
        assert independent_beta.overlaps(beta)
        min_block = int((70*arb(n)/(1+arb(n).log())).floor().unique_fmpz())+1
        rows.append(dict(source=source,m=m,D=w['D'],n=n,C0=c,epsilon=ep.str(18),
                         frozen_order_quantile=w['output'],old_selector=min(n,w['D']),
                         selector_failure_upper=beta.str(18),
                         lifted_failure_upper=('65/196 + '+beta.str(12)),
                         fixed_design_k=23,block_size_from_existing=block_size,
                         largest_block_cap=largest_cap(block_size,70),
                         min_full_budget_for_n_at_C70_epsilon_below_1=23*min_block,
                         total_needed_same_parameters=23*m))
    write_csv('focal.csv',rows)
    return rows


def run():
    groups=population_list()
    frames=registry_check()
    k,cap,hyp,risk=family_design()
    assert median_failure(21)>Fraction(1,20)>median_failure(23)
    design=dict(group_slots=GROUP_CAP, roster_including_both_scopes=frames,
                maximum_full_observations=SAMPLE_CAP, C_values=CS,
                formula='lifted estimator (11), one independent uniform ordering per group; k disjoint blocks',
                epsilon='C*n/[(b-1/2)*(1+ln(n))], b=floor(m/k)',
                block_sizes=k,max_candidate_n_per_block=cap, candidate_family_upper=hyp,
                family_median_failure_upper=float(risk),family_median_failure_exact=str(risk),
                reference_fixed_k=23,reference_fixed_failure=float(median_failure(23)),
                allocated_count=float(COUNT_SPEND),allocated_median=float(MEDIAN_SPEND),
                acceptance='min(n,max(D_full,median)); compare with full observed D. Integer cap test and full prefix upper bound may prune candidates.',
                display_grid='D+1, D+5, D+10, ceil(1.5D), 2D, maximum cap for each C; protect every feasible integer n.',
                assumptions='Fixed sampling frames and realized design sizes; iid observations from the relevant distribution within each group. Physical observations are aggregated fish sightings. Cross-group independence is not needed. Orders are freshly drawn from OS random bits once and archived.')
    design_path=ROOT/'protocol.json'
    if design_path.exists():
        assert load(design_path)==json.loads(json.dumps(design))
    else:
        write_json('protocol.json',design)
    theorem=parameter_certificate();focal_rows=focal()
    summary=[];evaluations=[];example_blocks=[]
    for p in groups:
        m,d=p['m'],p['D'];b=m//k
        # Exact upper on all feasible n (epsilon<1), even outside the display grid.
        limit=largest_cap(b,70)
        record=dict(id=p['id'],alias=p['alias'],kind=p['kind'],m=m,D=d,
                    max_full_cap=largest_cap(m,C_MIN),max_block_cap=limit,
                    can_target_plus5=limit>=d+5, block_size=b)
        if limit<=d:
            record.update(evaluations=0,best_median=None,best_gain_over_full=None)
            summary.append(record);continue
        order=permutation(p)
        blocks=[events(block) for block in order[:b*k].reshape(k,b)]
        this_group=[]
        for c in CS:
            last=largest_cap(b-.5,c)
            ns=sorted({d+1,d+5,d+10,(3*d+1)//2,2*d,last})
            for n in ns:
                if not d<n<=last:continue
                answers=[]
                for ranks in blocks:
                    result=evaluate(ranks,n,c,'lifted')
                    if result is None:raise ArithmeticError('Budget mismatch')
                    answers.append(result['output'])
                med=sorted(answers)[k//2];full=min(n,max(d,med))
                row=dict(id=p['id'],alias=p['alias'],m=m,D=d,n=n,C0=c,epsilon=result['epsilon'],
                         k=k,block_m=b,unused_for_blocks=m-b*k,median=med,with_full_count=full,gain=full-d)
                if n==d+5 and c==72:
                    example_blocks.extend(dict(id=p['id'],block=i,output=a) for i,a in enumerate(answers))
                this_group.append(row)
        if not this_group:raise ArithmeticError('No feasible grid point')
        evaluations.extend(this_group)
        record.update(evaluations=len(this_group),best_median=max(x['median'] for x in this_group),
                      best_gain_over_full=max(x['gain'] for x in this_group))
        summary.append(record)
        print(p['id'],'D',d,'best median',record['best_median'],'configs',len(this_group),flush=True)
    write_csv('group_budgets.csv',summary);write_csv('median_grid.csv',evaluations)
    write_csv('block_examples.csv',example_blocks)
    report=dict(groups=len(groups),sample_cap=max(p['m'] for p in groups),
                group_sizes_allow_gain=sum(x['max_block_cap']>x['D'] for x in summary),
                group_sizes_allow_plus5=sum(x['can_target_plus5'] for x in summary),
                single_run=theorem,focal=focal_rows,k=k,
                median_configurations=len(evaluations),block_evaluations=k*len(evaluations),
                family_median_failure_bound=float(risk),
                max_gain_grid=max(row['gain'] for row in evaluations),
                order_scope='one stored random ordering per eligible population',
                group_count_designs=len(groups))
    write_json('summary.json',report)
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':
    run()
