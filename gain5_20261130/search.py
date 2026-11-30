from pathlib import Path
import json,sys,math,hashlib
import numpy as np,pandas as pd
sys.path.insert(0,'/home/snowy/fish_data/multi_dataset_20261130')
from algorithm import coeff,events,evaluate
R=Path(__file__).resolve().parent
pops=json.loads((R/'candidates.json').read_text());rank=[]
for p in pops:
 D=p['D'];M=p['m'];n=D+5
 if 70*n/((M-.5)*(1+math.log(n)))>=1:continue
 w,d,_,ks=coeff(n);counts=np.array(p['counts']);T=float(D)
 for j,weights in enumerate(w):
  z=weights[np.minimum(counts,len(weights)-1)].sum();T=max(T,float((z-d[j]*n)/(1+d[j])))
 rank.append(dict(id=p['id'],kind=p['kind'],D=D,m=M,F1=p['F1'],F2=p['F2'],full_file_score=T,score_gain=T-D))
rank=sorted(rank,key=lambda p:(-p['score_gain'],p['id']));pd.DataFrame(rank).to_csv(R/'screen.csv',index=False)
print('screened',len(rank),'top',rank[:10],flush=True)
lookup={p['id']:p for p in pops};records=[]
protocol=dict(target='final output >= observed D + 5',selection='Scan all natural groups with D>=20 and admissible n=D+5; rank by full-file corrected statistic at n=D+5; screen is a heuristic, not a certificate for quantile',maximum_ranked_groups=300,permutations_per_group=5,C0_grid=[70,71,72,74,76,80,85,90,100,120,200],scope='Exploratory targeted selection. No post-selection confidence guarantee. Complete group counts retained.')
(R/'protocol.json').write_text(json.dumps(protocol,indent=2))
for index,row in enumerate(rank[:300]):
 p=lookup[row['id']];counts=np.array(p['counts']);D=len(counts)
 for rep in range(5):
  sd=int.from_bytes(hashlib.sha256(f'gain5|{p["id"]}|{rep}'.encode()).digest()[:8],'little');seq=np.repeat(np.arange(D,dtype=np.int32),counts);np.random.default_rng(sd).shuffle(seq);rr=events(seq)
  for n in sorted(set([D+5,D+8,D+10,math.ceil(1.25*D),math.ceil(1.5*D),2*D])):
   if n<D+5:continue
   for C in protocol['C0_grid']:
    r=evaluate(rr,n,C,'eq9')
    if r is None:continue
    r.update(id=p['id'],rep=rep,seed=sd);records.append(r)
    if r['gain']>=5:
     out=dict(population=p,result=r,rank_index=index+1,screened_groups=len(rank),tested_configurations=len(records),order_sha256=hashlib.sha256(seq.tobytes()).hexdigest())
     (R/'winner.json').write_text(json.dumps(out,indent=2));np.save(R/'winner_order.npy',seq);pd.DataFrame({'species':p['species'],'count':counts}).to_csv(R/'winner_counts.csv',index=False);pd.DataFrame(records).to_csv(R/'search.csv',index=False);print('FOUND',json.dumps(out),flush=True);sys.exit(0)
 print('searched',index+1,p['id'],'best',max(x['gain'] for x in records),flush=True)
pd.DataFrame(records).to_csv(R/'search.csv',index=False);print('NO GAIN5',flush=True)
