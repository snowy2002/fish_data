"""Paired, independent confirmation of both the legacy and the newly selected configuration."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from multiprocessing import get_context
import json

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from shared_data import (ROOT,VALID,PROTOCOL,make_roster,sha,dump,entropy,sample,seed,
                         quantile_plan,certified_output,events,evaluate,cp)

@lru_cache(maxsize=8)
def prepared(k):
    row=BY_KEY[k];counts,base=sample(row['csv'],row['sha256'])
    old,new=SPECS[k]['old'],SPECS[k]['new']
    old_plan=quantile_plan(old,row['m'],row['D'])
    new_plan=old_plan if new==old else quantile_plan(new,row['m'],row['D'])
    return counts,base,old,new,old_plan,new_plan

def job(args):
    k,start,stop=args
    counts,base,old,new,op,np_=prepared(k)
    outputs=np.empty((stop-start,2),dtype=np.int32)
    for jj in range(start,stop):
        seq=np.random.default_rng(seed(MASTER,k,'paired-validation',jj)).permutation(base)
        x=certified_output(seq,op)
        y=x if np_ is op else certified_output(seq,np_)
        if jj<6:
            assert np.array_equal(np.bincount(seq,minlength=len(counts)),counts)
            ranks=events(seq)
            for s,out in ((old,x),(new,y)):
                full=evaluate(ranks,s['n'],s['C0'],'lifted',epsilon_override=s['epsilon'])
                assert full['N']==s['N'] and full['output']==out,(k,jj,out,full)
        outputs[jj-start]=[x,y]
    return k,start,outputs

def adjust_holm(pvals,level):
    order=np.argsort(pvals,kind='stable')
    adj=np.empty(len(pvals))
    adj[order]=np.minimum(1,np.maximum.accumulate((len(order)-np.arange(len(order)))*pvals[order]))
    return adj,adj<=level

def output_counts(array):
    v,f=np.unique(array,return_counts=True)
    return json.dumps(dict(zip(map(int,v),map(int,f))))

if __name__=='__main__':
    roster=make_roster();BY_KEY={r['key']:r for r in roster}
    locked=ROOT/'locked.json'
    read=json.loads(locked.read_text());assert read['protocol_sha256']==sha(ROOT/'protocol.json')
    SPECS={r['key']:r for r in read['designs']}
    assert set(SPECS)==set(BY_KEY)
    MASTER=entropy(ROOT/'paired_seeds.json',locked)
    keys=sorted(BY_KEY)
    indices={k:i for i,k in enumerate(keys)}
    draws=np.full((len(keys),VALID,2),-1,dtype=np.int32)
    jobs=[(row['key'],i,min(i+150,VALID)) for row in sorted(roster,key=lambda z:z['m'],reverse=True)
          for i in range(0,VALID,150)]
    with ProcessPoolExecutor(10,mp_context=get_context('fork')) as pool:
        for i,(k,start,result) in enumerate(pool.map(job,jobs)):
            draws[indices[k],start:start+len(result)]=result
            if (i+1)%400==0:print('paired blocks',i+1,'of',len(jobs),flush=True)
    np.savez_compressed(ROOT/'paired_draws.npz',keys=np.array(keys),out=draws)
    summaries=[];tail=PROTOCOL['family_alpha']['parameter_rate_intervals']/(2*2*len(keys))
    for i,k in enumerate(keys):
        row=BY_KEY[k];s=SPECS[k];d=row['D']
        a,b=draws[i].T
        assert (a>=d).all() and (b>=d).all() and (a<=s['old']['n']).all() and (b<=s['new']['n']).all()
        h=a>d;j=b>d
        gain=int((~h&j).sum());loss=int((h&~j).sum())
        p=binomtest(gain,gain+loss,.5,alternative='two-sided').pvalue if gain+loss else 1.
        lhs,rhs=int(h.sum()),int(j.sum())
        lo0,hi0=cp(lhs,VALID,tail);lo1,hi1=cp(rhs,VALID,tail)
        summaries.append(dict(key=k,family=row['family'],site=row['site'],period=row['period'],m=row['m'],D=d,trials=VALID,
            old_hits=lhs,new_hits=rhs,old_rate=lhs/VALID,new_rate=rhs/VALID,delta_pp=(rhs-lhs)/VALID*100,
            old_only=loss,new_only=gain,old_lower=lo0,old_upper=hi0,new_lower=lo1,new_upper=hi1,paired_p=p,
            old_n=s['old']['n'],old_C=s['old']['C0'],old_eps=s['old']['epsilon'],
            new_n=s['new']['n'],new_N=s['new']['N'],new_C=s['new']['C0'],new_eps=s['new']['epsilon'],
            old_output_counts=output_counts(a),new_output_counts=output_counts(b)))
    f=pd.DataFrame(summaries)
    f['holm_p'],f['significant_change']=adjust_holm(f.paired_p.to_numpy(),PROTOCOL['family_alpha']['paired_tests'])
    f.to_csv(ROOT/'paired_results.csv',index=False)
    print('finished paired comparison',len(f),flush=True)
