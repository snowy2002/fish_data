import sys,json,hashlib,math,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np,pandas as pd
from algorithm import evaluate,events,coeff,maxsize
sys.path.insert(0,'/home/snowy/OSST')
from real_stream_95.run import populations
OUT=Path(__file__).resolve().parent
CONSTANTS=[69.00628,70,70.5,71,72,74,76,80,90,120,200,500]

def seed(pid,rep):return int.from_bytes(hashlib.sha256(f'fixed-quantile-multidata-20261130|{pid}|{rep}'.encode()).digest()[:8],'little')
def ngrid(D,M):
 return sorted(set([D+1,D+2,D+3,D+5,D+10]+[int(math.ceil(D*r)) for r in [1.1,1.25,1.5,2,3,4,8,16]]+[maxsize(M,70)]))
def work(pop):
 counts=np.array(pop['counts'],dtype=np.int64);D=len(counts);M=int(counts.sum());rows=[];errors=[];orders=[]
 for rep in range(3):
  seq=np.repeat(np.arange(D,dtype=np.int32),counts);sd=seed(pop['id'],rep);np.random.default_rng(sd).shuffle(seq);ranks=events(seq)
  orders.append(dict(rep=rep,seed=sd,sha256=hashlib.sha256(seq.tobytes()).hexdigest()))
  for n in ngrid(D,M):
   if n<=D:continue
   for C in CONSTANTS:
    for version in ['eq9','lifted']:
     if version=='lifted' and C<70:continue
     try:r=evaluate(ranks,n,C,version)
     except (ArithmeticError,AssertionError) as e:
      errors.append(dict(id=pop['id'],rep=rep,n=n,C0=C,version=version,error=repr(e)));continue
     if r is not None:r.update(id=pop['id'],dataset=pop['dataset'],rep=rep,seed=sd);rows.append(r)
 coeff.cache_clear()
 return dict(id=pop['id'],rows=rows,errors=errors,orders=orders)
if __name__=='__main__':
 pops=populations();(OUT/'populations.json').write_text(json.dumps(pops,ensure_ascii=False,indent=2));
 protocol=dict(populations=50,total_records=sum(p['N'] for p in pops),C0_grid=CONSTANTS,n_grid={p['id']:ngrid(p['S'],p['N']) for p in pops},replicates=3,epsilon_rule='C0*n/((m-0.5)*(1+ln(n)))',scope='Full histogram expanded and shuffled; three permutations are not independent field samples. Exploratory finite-grid search, no post-selection confidence claim. Both prefix versions only.')
 (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
 rows=[];errors=[];orders={};t=time.time()
 with ProcessPoolExecutor(max_workers=3) as ex:
  futures=[ex.submit(work,p) for p in pops]
  for i,fut in enumerate(as_completed(futures),1):
   r=fut.result();rows+=r['rows'];errors+=r['errors'];orders[r['id']]=r['orders']
   pd.DataFrame(r['rows']).to_csv(OUT/f"cell_{r['id']}.csv",index=False)
   print(i,r['id'],'evaluations',len(r['rows']),'gains',sum(x['gain']>0 for x in r['rows']),'sec',round(time.time()-t,1),flush=True)
 pd.DataFrame(rows).to_csv(OUT/'search.csv',index=False);(OUT/'errors.json').write_text(json.dumps(errors,indent=2));(OUT/'orders.json').write_text(json.dumps(orders,indent=2))
 print('DONE',len(rows),'errors',len(errors),'seconds',time.time()-t,flush=True)
