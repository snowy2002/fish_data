"""Check strict gains on the saved block partitions, bounding every feasible N.

For any block, a prefix species count r cannot exceed its final block count H.
An upper bound on Z_j,t follows by replacing each h_j(r) by max_{0<=s<=H} h_j(s).
If this inequality certifies half the blocks plus one at every feasible internal
integer N, even changing prefix weights or order *within* blocks cannot add a gain.
"""
import csv
import sys
from functools import lru_cache

import numpy as np
from flint import arb, ctx

from run import OSST, ROOT, load, population_list, write_csv, write_json
sys.path.insert(0, str(OSST))
from paper_reference import reference_weights

PRECISION = 384
UNIT = 2**32


@lru_cache(None)
def weights(n):
    # Independent construction by polynomial expansion, not the search recurrence.
    with ctx.workprec(PRECISION):
        constant = arb('69.006275')
        length = 1 + arb(n).log()
        j_max = int(((256*length**2/constant).log()/arb(2).log()).floor().unique_fmpz())
        result = []
        for j in range(j_max+1):
            degree = int(((512/(constant*2**j)).sqrt()*(j+3)*arb(2).log()*length).ceil().unique_fmpz())
            h = reference_weights(constant*2**j/(8*length),64*length,degree)
            upper = [int((v.upper()*UNIT).ceil().unique_fmpz()) for v in h]
            upper.append(UNIT)  # all frequencies greater than degree
            result.append(np.array(upper, dtype=np.int64))
        return result


def check():
    step = load(ROOT/'protocol.json')['block_sizes']
    groups = {p['id']: p for p in population_list()}
    with (ROOT/'group_budgets.csv').open() as stream:
        eligible = [row for row in csv.DictReader(stream) if int(row['max_block_cap'])>int(row['D'])]
    rows=[]
    for row in eligible:
        name=row['id'];p=groups[name];d=p['D'];b=int(row['block_size']);max_n=int(row['max_block_cap'])
        with np.load(ROOT/'orders'/(name+'.npz'),allow_pickle=False) as saved:
            order=saved['order']
        assert np.array_equal(np.bincount(order,minlength=d),p['counts'])
        blocks=order[:step*b].reshape(step,b)
        counts=np.vstack([np.bincount(block,minlength=d) for block in blocks])
        assert np.all(counts.sum(axis=1)==b)
        # Degree at scale zero is largest and increases with N. Extra column
        # combines all larger observed frequencies, whose weight is constant.
        cap=len(weights(max_n)[0])-1
        frequencies=np.vstack([np.bincount(np.minimum(count,cap),minlength=cap+1) for count in counts])
        assert np.all(frequencies.sum(axis=1)==d)
        group_min=step
        for n in range(d+1,max_n+1):
            good=np.ones(step,dtype=bool)
            for j,h in enumerate(weights(n)):
                den=2**(j+2)
                hmax=np.maximum.accumulate(h)
                weight_by_count=hmax[np.minimum(np.arange(cap+1),len(h)-1)]
                assert int(np.max(weight_by_count))*d*den<2**62
                assert (d*(den+1)+n)*UNIT<2**62
                z_bound=frequencies@weight_by_count
                good &= den*z_bound<=(d*(den+1)+n)*UNIT
            count_good=int(good.sum());group_min=min(group_min,count_good)
            rows.append(dict(id=name,D=d,internal_N=n,sufficient_blocks=count_good,required=step//2+1,certified=count_good>step//2))
        print(name,'N',d+1,max_n,'minimum certified blocks',group_min,'required',step//2+1,flush=True)
    write_csv('median_enclosures.csv',rows)
    write_json('median_audit.json',dict(input_groups=len(eligible),block_size_count=step,
               majority=step//2+1,checked_group_internal_sizes=len(rows),
               all_certified=all(x['certified'] for x in rows),
               worst_block_count=min(x['sufficient_blocks'] for x in rows),
               unresolved_rows=sum(not x['certified'] for x in rows),
               # For actual n>D, necessarily D<N+1, N>=n and N<=max_block_cap.
               scope='All feasible internal integer N>D for the 14 eligible groups in these saved splits. A successful bound applies to all prefix weights and within-block orders. It does not compare different block partitions or different confidence methods.'))

if __name__=='__main__':
    check()
