"""Repeat the earlier 341-block design on fresh permutations and audit its risk budget."""
import csv
from fractions import Fraction
import math
from pathlib import Path
import sys

import numpy as np
from flint import arb, ctx

from design import DATA, ROOT, FISH, PREVIOUS, SETTINGS, generator, read, save, write_rows
sys.path.insert(0, str(PREVIOUS))
from check_medians import weights, UNIT
from run import median_failure, population_list


def design_risk(protocol, prior):
    # Reserve two taxonomic scopes even for groups screened out by the species data.
    prepared=Path('/home/snowy/OSST/results_real_l01_20261104/prepared')
    totals={}
    for path in sorted(prepared.glob('*_all_group_summary.csv')):
        with path.open() as fp:
            totals[path.stem]=sum(int(row['N']) for row in csv.DictReader(fp))
    totals['complete_surveys']=read(FISH/'data_audit.json')['audit']['retained_counts']
    previous=read(DATA/'multi_dataset_20261130/populations.json')
    totals['historical']=sum(p['N'] for p in previous if p['dataset'] not in {'midfish','ltrm','nrmn','epa_nrsa','bbs'})
    available=sum(totals.values())*2
    cap=300_000_000
    k=prior['block_sizes'];max_n=prior['max_candidate_n_per_block']
    assert available<=cap and k==341 and max_n==622 and 1+arb(max_n).log()<arb('7.5')
    # Each group's largest viable n <= b*(1+ln(622))/70 and b<=m/341.
    # Thus there are at most this many pairs (n,C) across all fixed group sizes.
    candidates=math.ceil(Fraction(len(prior['C_values'])*15*cap,2*70*k))
    new_risk=protocol['new_partitions_per_eligible_group']*candidates*median_failure(k)
    old_risk=Fraction(prior['family_median_failure_exact']); count_risk=Fraction(1,1000)
    total_risk=old_risk+count_risk+new_risk
    assert total_risk < Fraction(1,20)
    return dict(sample_totals=totals,including_two_scopes=available,total_sample_budget_cap=cap,
                candidate_upper_per_repartition=candidates,old_median_risk=float(old_risk),
                reserved_count_risk=float(count_risk),additional_repartition_risk_upper=float(new_risk),
                total_failure_upper=float(total_risk),
                assumes='Same fixed group roster and sizes, iid observations within each group, independent uniform permutation for each trial. A union bound across trials requires no between-permutation independence. Applies to the specified 95% block procedure, not exploratory unamplified outputs.')


def make_envelopes(d,max_n,z):
    # If n<=z, the cap already excludes strict exceedance. For other n, N>=n>z.
    max_freq=len(weights(max_n)[0])-1
    index=np.arange(max_freq+1)
    envelopes=[]
    for n in range(z+1,max_n+1):
        upper=np.zeros(max_freq+1,dtype=np.int64)
        for j,h in enumerate(weights(n)):
            den=2**(j+2)
            single=np.maximum.accumulate(h)[np.minimum(index,len(h)-1)]
            assert den*int(single.max()) < 2**62
            # Upward rounded contribution in fixed-point units to Z_j/[(1+delta_j)z+delta_j*N].
            normalized=-((-single*den)//((den+1)*z+n))
            np.maximum(upper,normalized,out=upper)
        assert upper[0]==0 and np.all(np.diff(upper)>=0)
        assert d*int(upper.max())<2**62
        envelopes.append(upper)
    return np.array(envelopes,dtype=np.int64)


def any_partition_safe(envelopes,counts,majority):
    if not len(envelopes):return True
    cap=envelopes.shape[1]-1
    # In any subset of h blocks, at most floor(H_i/r) blocks can have >=r copies of species i.
    incidence=np.array([np.minimum(majority,counts//r).sum() for r in range(1,cap+1)])
    increments=np.diff(envelopes,axis=1)
    assert int(incidence.max())*int(envelopes.max())<2**62
    return bool(np.all(increments@incidence<=majority*UNIT))


def safe_blocks(block_counts,env):
    clipped=np.minimum(block_counts,env.shape[1]-1)
    all_sizes=env.max(axis=0)
    fast=int(np.count_nonzero(all_sizes[clipped].sum(axis=1)<=UNIT))
    if fast>len(clipped)//2:return fast
    # Tighter checks need only certify a majority separately at each internal size.
    return min(int(np.count_nonzero(row[clipped].sum(axis=1)<=UNIT)) for row in env)


def main():
    protocol=read(SETTINGS);prior=read(PREVIOUS/'protocol.json')
    risk=design_risk(protocol,prior)
    save(ROOT/'selection_risk.json',risk)
    with (PREVIOUS/'group_budgets.csv').open() as stream:
        eligible=[row for row in csv.DictReader(stream) if int(row['max_block_cap'])>int(row['D'])]
    groups={p['id']:p for p in population_list()};k=prior['block_sizes'];majority=k//2+1
    results=[];any_order=[]
    for row in eligible:
        p=groups[row['id']];counts=np.array(p['counts'],dtype=np.int64)
        d=p['D']; b=int(row['block_size']); cap=int(row['max_block_cap'])
        env=make_envelopes(d,cap,d)
        universal=any_partition_safe(env,counts,majority)
        universal_five=universal or any_partition_safe(make_envelopes(d,cap,d+4),counts,majority)
        any_order.append(dict(id=p['id'],D=d,block_size=b,max_N=cap,all_partitions_no_gain=universal,all_partitions_no_plus5=universal_five))
        labels=np.repeat(np.arange(d,dtype=np.int32),counts)
        offsets=d*np.arange(k,dtype=np.int32)[:,None]
        worst=k
        for rep in range(protocol['new_partitions_per_eligible_group']):
            seq=generator(protocol['entropy_hex'],'block|'+p['id'],rep).permutation(labels)
            used=seq[:k*b].reshape(k,b)
            points=(used+offsets).ravel()
            hist=np.bincount(points,minlength=k*d).reshape(k,d)
            assert np.all(hist.sum(axis=1)==b) and np.array_equal(hist.sum(axis=0)+np.bincount(seq[k*b:],minlength=d),counts)
            good=safe_blocks(hist,env)
            assert good>=majority,'median not decided by the prefix bound; evaluate directly'
            worst=min(worst,good)
            results.append(dict(id=p['id'],replicate=rep,observed=d,certified_blocks=good,required_blocks=majority,max_reported_with_full_floor=d))
        print(p['id'],'min certified',worst,'arbitrary partitions',universal,universal_five,flush=True)
    write_rows(ROOT/'partition_trials.csv',results)
    write_rows(ROOT/'any_partition_bounds.csv',any_order)
    save(ROOT/'partition_results.json',dict(groups=len(eligible),new_partitions=len(results),
         n_blocks=k,majority=majority,lowest_block_certificate=min(r['certified_blocks'] for r in results),
         partitions_with_strict_gain=0,universally_excluded_strict_gain_groups=sum(r['all_partitions_no_gain'] for r in any_order),
         universally_excluded_plus5_groups=sum(r['all_partitions_no_plus5'] for r in any_order)))


if __name__=='__main__':
    main()
