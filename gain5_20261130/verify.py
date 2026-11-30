from pathlib import Path
import sys,json,hashlib
import numpy as np
from flint import arb,ctx
sys.path.insert(0,'/home/snowy/fish_data/multi_dataset_20261130')
from algorithm import coeff,events,evaluate
sys.path.insert(0,'/home/snowy/OSST')
from paper_reference import reference_weights
R=Path(__file__).resolve().parent
def verify(w,pop):
 ctx.prec=256;counts=np.array(pop['counts']);D=len(counts);M=int(counts.sum());n=int(w['n']);N=int(w['N']);C=arb(str(w['C0']));rep=int(w['rep'])
 orders=json.loads((R/'orders.json').read_text());sd=orders[pop['id']][rep]['seed'];seq=np.repeat(np.arange(D,dtype=np.int32),counts);np.random.default_rng(sd).shuffle(seq)
 assert hashlib.sha256(seq.tobytes()).hexdigest()==orders[pop['id']][rep]['sha256']
 eps=C*n/((arb(M)-arb('.5'))*(1+arb(n).log()));L=1+arb(N).log();mu=arb('69.006275')*N/(eps*L)
 assert (C*n/(eps*(1+arb(n).log()))).ceil().unique_fmpz()==M
 if w['version']=='lifted':
  assert 90*arb(N+1)/(1+arb(N+1).log())>M*eps
  if N>n:assert 90*arb(N)/(1+arb(N).log())<=M*eps
 ks=coeff(N)[3];K=max(ks);ranks=events(seq);pos=np.flatnonzero(ranks<=K+1);rr=ranks[pos];seen=np.cumsum(rr==1).astype(np.int64)
 F=np.zeros((len(pos),K+1),dtype=np.int64)
 for k in range(1,K+1):F[:,k]=np.cumsum((rr==k).astype(int)-(rr==k+1).astype(int))
 low=seen.copy();high=seen.copy();S=2**32
 for j,k in enumerate(ks):
  weights=reference_weights(arb('69.006275')*2**j/(8*L),64*L,k)
  lo=np.zeros(K+1,dtype=np.int64);hi=lo.copy()
  for ell in range(1,k+1):
   co=weights[ell]-1
   lo[ell]=int((co.lower()*S).floor().unique_fmpz());hi[ell]=int((co.upper()*S).ceil().unique_fmpz())
  den=2**(j+2);assert den*D*(S+max(int(np.max(np.abs(lo))),int(np.max(np.abs(hi)))))+N*S<2**62
  zl=seen*S+F@lo;zu=seen*S+F@hi
  al=-(-(den*zl-N*S)//(S*(den+1)));au=-(-(den*zu-N*S)//(S*(den+1)))
  low=np.maximum(low,al);high=np.maximum(high,au)
 low=np.clip(low,1,N+1);high=np.clip(high,1,N+1);assert np.array_equal(low,high),'prefix integer uncertainty'
 starts=np.r_[0,pos+1];ends=np.r_[pos,M];vals=np.r_[1,low]
 cache={-1:arb(0)}
 def cdf(t):
  t=int(t)
  if t not in cache:cache[t]=mu.gamma_upper(t+1,regularized=1)
  return cache[t]
 tau=1-cdf(M)
 def mass(z):
  mask=vals<=z;idx=np.flatnonzero(mask);total=tau if z>=1 else arb(0)
  if len(idx):
   split=np.r_[0,np.flatnonzero(np.diff(idx)>1)+1,len(idx)]
   for a,b in zip(split[:-1],split[1:]):total+=cdf(ends[idx[b-1]])-cdf(starts[idx[a]]-1)
  return total
 Q=int(w['Q']);below=mass(Q-1);at=mass(Q)
 assert below<arb('0.02') and at>=arb('0.02')
 assert min(n,max(D,Q))==int(w['output'])>D
 return dict(id=pop['id'],version=w['version'],Q=Q,output=int(w['output']),D=D,seed=sd,prefix_events=len(pos),F_below=below.str(35),F_at=at.str(35),gamma_evaluations=len(cache),passed=True)
