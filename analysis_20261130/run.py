"""Formula (9) and lifted prefix quantile; finite search, not a global optimizer.
Input workbook contains a histogram: fixed seeded permutations reconstruct order.
Confidence formula evaluation assumes the supplied theorem, not a new proof audit.
"""
from pathlib import Path
import json,hashlib,math
from functools import lru_cache
import numpy as np,pandas as pd
from scipy.stats import poisson,binom
from flint import arb,ctx
R=Path(__file__).resolve().parent;SRC=R.parent
c=69.006275;q0=16299/49000;theta=.02
f=pd.read_excel(next(SRC.glob('*.xlsx')),sheet_name='物种明细',header=None).iloc[7:]
counts=pd.to_numeric(f[2],errors='raise').to_numpy(dtype=np.int64)
assert len(counts)==603 and counts.sum()==524181
ff=pd.read_excel(next(SRC.glob('*.xlsx')),sheet_name='目击次数频数表',header=None).iloc[7:]
assert dict(zip(ff[0].astype(int),ff[1].astype(int)))=={int(k):int(v) for k,v in zip(*np.unique(counts,return_counts=True))}
m=int(counts.sum());D=len(counts)
pd.DataFrame({'species':f[1].values,'count':counts}).to_csv(R/'counts.csv',index=False)

def maxsize(budget,constant=90):
 lo,hi=1,max(2,int(budget))
 while constant*hi/(1+math.log(hi))<=budget:hi*=2
 while lo<hi:
  mid=(lo+hi+1)//2
  if constant*mid/(1+math.log(mid))<=budget:lo=mid
  else:hi=mid-1
 return lo

@lru_cache(None)
def coeff(N):
 with ctx.workprec(256):
  L=1+arb(N).log();cc=arb('69.006275');J=int(((256*L*L/cc).log()/arb(2).log()).floor().unique_fmpz())
  arrays=[];bc=arb(0);degrees=[]
  for j in range(J+1):
   k=int(((512/(cc*2**j)).sqrt()*(j+3)*arb(2).log()*L).ceil().unique_fmpz());A=cc*2**j/(8*L);B=64*L
   ratio=[arb(0)]*(k+1)
   for ell in range(k-1,-1,-1):ratio[ell]=(k*k-ell*ell)/((A+B)*(arb(ell)+arb('0.5'))+A*B*ratio[ell+1])
   u=arb(1);w=[arb(0)]
   for ell in range(1,k+1):u=u*ratio[ell-1];w.append(1+(-1)**(ell+1)*u)
   w.append(arb(1));arrays.append(np.array([str(float(x)) for x in w],dtype=np.longdouble));degrees.append(k)
   F=max([abs(x) for x in w],key=float);bc+=F*F*2**(2*j+4)/N
  return arrays,np.array([2.**(-j-2) for j in range(J+1)],dtype=np.longdouble),float(bc),degrees

def events(seq):
 idx=np.argsort(seq,kind='stable');ss=seq[idx];starts=np.r_[0,np.flatnonzero(np.diff(ss))+1];rank_sorted=np.arange(len(seq))-np.repeat(starts,np.diff(np.r_[starts,len(seq)]))+1
 ranks=np.empty(len(seq),dtype=int);ranks[idx]=rank_sorted
 return ranks

def evaluate(ranks,n,C,version,epsilon_override=None):
 M=len(ranks);ep=C*n/((M-.5)*(1+math.log(n))) if epsilon_override is None else epsilon_override
 if not 0<ep<1:return None
 N=n if version=='eq9' else max(n,maxsize(M*ep))
 weights,delta,bc,ks=coeff(N);mu=c*N/(ep*(1+math.log(N)));tau=float(poisson.sf(M,mu))
 dd=int((ranks==1).sum());beta=float(binom.cdf(n-1,M,ep))
 eq=bc+100/N+50*math.exp(-31*(1+math.log(N))-1)+50*math.exp(-c*N/(1+math.log(N)))+50*tau
 U=min(.325,64*bc/225);RN=2/N+math.exp(-31*(1+math.log(N))-1)+math.exp(-c*N/(1+math.log(N)))+2*bc/169
 cert=1-min(q0,eq) if version=='eq9' else 1-min(q0,50*U/49+min(beta,50*(RN+tau)))
 if tau>=theta:Q=1;dist=tau-theta;near=0
 else:
  pos=np.flatnonzero(ranks<=max(ks)+1);rr=ranks[pos];seen=np.cumsum(rr==1);T=seen.astype(np.longdouble)
  for j,w in enumerate(weights):
   r0=np.minimum(rr,len(w)-1);r1=np.minimum(rr-1,len(w)-1)
   Z=np.cumsum(w[r0]-w[r1],dtype=np.longdouble);T=np.maximum(T,(Z-delta[j]*N)/(1+delta[j]))
  active=T>seen
  near=int(np.sum(active&(np.abs(T-np.rint(T))<1e-8)))
  assert near==0,'unresolved ceiling'
  vals=np.minimum(N+1,np.maximum(1,np.ceil(T))).astype(int)
  # At t=0 value 1; thereafter constant between events.
  lo=np.r_[0,pos+1];hi=np.r_[pos,len(ranks)];vals=np.r_[1,vals]
  mass=np.where(hi<mu,poisson.cdf(hi,mu)-poisson.cdf(lo-1,mu),poisson.sf(lo-1,mu)-poisson.sf(hi,mu))
  buckets=np.bincount(vals,weights=mass,minlength=N+2);buckets[1]+=tau;cum=np.cumsum(buckets)
  assert abs(cum[-1]-1)<1e-9
  Q=int(np.searchsorted(cum,theta));dist=float(min(theta-cum[Q-1],cum[Q]-theta));assert dist>1e-10
 out=min(n,max(dd,Q))
 if n==1:cert=1.;beta=0.
 return dict(version=version,m=M,D=dd,n=n,C0=C,epsilon=ep,N=N,mu=mu,tau=tau,B=bc,Q=Q,output=out,gain=out-dd,p_cert_Q=cert,p_cert_selector=1-min(q0,beta,eq) if version=='eq9' else None,selector_output=min(n,dd) if beta<min(q0,eq) else out,quantile_margin=dist)

if __name__=='__main__':
 ns=sorted(set([1,603,604,605,610,620,640,660,680,700,750,800,900,1000,1200,1600,2000,3000,5000,10000,20000,40000,60000,90000]+np.geomspace(604,93170,55).astype(int).tolist()))
 constants=[70,90,120,200,500,1000]
 protocol=dict(n_grid=ns,C0_grid=constants,versions=['eq9','lifted'],seeds=[20261130,20261131,20261132],epsilon_rule='C0*n/((m-0.5)*(1+ln(n))); guarantees ceil budget=m',note='Exploratory parameter search, no post-selection coverage claim. Three permutations of same histogram are NOT iid replicates.')
 (R/'protocol.json').write_text(json.dumps(protocol,indent=2))
 records=[]
 for seed in protocol['seeds']:
  seq=np.repeat(np.arange(D),counts);np.random.default_rng(seed).shuffle(seq);np.save(R/f'order_{seed}.npy',seq);ranks=events(seq)
  for version in protocol['versions']:
   for n in ns:
    for C in constants:
     r=evaluate(ranks,n,C,version)
     if r:r['seed']=seed;records.append(r)
   print('DONE',seed,version,len(records),flush=True)
 pd.DataFrame(records).to_csv(R/'search.csv',index=False)
 # Simultaneous confidence via independent disjoint blocks under iid assumption.
 # Fixed six candidates; selection allowed after Bonferroni across six outputs.
 candidates=[(604,70),(604,90),(800,70),(800,90),(1000,70),(1000,90)]
 amp=[];seq=np.load(R/'order_20261130.npy')
 for alpha in [.05,.01]:
  k=next(k for k in range(1,401,2) if binom.sf(k//2,k,q0)<=alpha/len(candidates))
  Bm=m//k
  for n,C in candidates:
   eps=C*n/((Bm-.5)*(1+math.log(n)))
   if eps>=1:continue
   outs=[]
   for j in range(k):
    r=evaluate(events(seq[j*Bm:(j+1)*Bm]),n,C,'lifted');outs.append(r['output'])
   med=int(np.median(outs));amp.append(dict(target=1-alpha,k=k,block_m=Bm,n=n,C0=C,epsilon=eps,median=med,full_D_floor_output=max(D,med),family_failure_bound=len(candidates)*float(binom.sf(k//2,k,q0)),block_outputs=outs))
 (R/'amplification.json').write_text(json.dumps(amp,indent=2))
 print('FINISHED',len(records),'amplification',len(amp),flush=True)
