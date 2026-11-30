"""Adaptive interval search over every feasible internal integer size.
All C0/epsilon affect prefix weights only after size is fixed. If every prefix
A_t<=603, no choice of their nonnegative mixing weights can extrapolate.
"""
import sys,json,math,time
from pathlib import Path
import numpy as np,pandas as pd
from flint import arb,ctx
sys.path.insert(0,'/home/snowy/fish_data/analysis_20261130')
from run import events,coeff,c,D,m,R
OUT=Path(__file__).resolve().parent
ctx.prec=256
SCALE=2**32
# Original eq9 permits C0>=69.00628, slightly beyond previous C0>=70 scan.
cc=arb('69.006275');cmin=arb('69.00628')
lo,hi=1,m
while lo<hi:
 mid=(lo+hi+1)//2
 if cmin*mid/(1+arb(mid).log())<m:lo=mid
 else:hi=mid-1
MAX=lo
assert cmin*(MAX+1)/(1+arb(MAX+1).log())>m
K=max(coeff(MAX)[3])+1
matrices=[]
for seed in [20261130,20261131,20261132]:
 ranks=events(np.load(R/f'order_{seed}.npy'));pos=np.flatnonzero(ranks<=K+1);rr=ranks[pos]
 F=np.zeros((len(pos),K+1),dtype=np.int64)
 for k in range(1,K+1):F[:,k]=np.cumsum((rr==k).astype(int)-(rr==k+1).astype(int))
 seen=np.cumsum(rr==1).astype(np.int64)
 matrices.append((seed,pos,F,seen))
# Stack all three orders: one interval check covers all.
F=np.vstack([x[2] for x in matrices]);seen=np.concatenate([x[3] for x in matrices])
records=[];leaves=[];t0=time.time();counter=0

def upper_coeff(low,high):
 La=1+arb(low).log();Lb=1+arb(high).log();L=La.union(Lb)
 Ja=int(((256*La*La/cc).log()/arb(2).log()).floor().unique_fmpz());Jb=int(((256*Lb*Lb/cc).log()/arb(2).log()).floor().unique_fmpz())
 if Ja!=Jb:return None
 columns=[]
 for j in range(Ja+1):
  alpha=(512/(cc*2**j)).sqrt()*(j+3)*arb(2).log()
  ka=int((alpha*La).ceil().unique_fmpz());kb=int((alpha*Lb).ceil().unique_fmpz())
  if kb-ka>1:return None
  A=cc*2**j/(8*L);B=64*L
  upper=np.full(K+1,np.iinfo(np.int64).min,dtype=np.int64);upper[0]=0
  for k in range(ka,kb+1):
   ratios=[arb(0)]*(k+1)
   for ell in range(k-1,-1,-1):ratios[ell]=(k*k-ell*ell)/((A+B)*(arb(ell)+arb('.5'))+A*B*ratios[ell+1])
   u=arb(1);co=np.zeros(K+1,dtype=np.int64)
   for ell in range(1,k+1):
    u*=ratios[ell-1];v=(-1)**(ell+1)*u
    integer=(v.upper()*SCALE).ceil().unique_fmpz()
    assert integer is not None
    co[ell]=int(integer)
   upper=np.maximum(upper,co)
  columns.append(upper)
 return np.array(columns).T

stack=[(604,MAX)]
while stack:
 low,high=stack.pop();counter+=1;U=upper_coeff(low,high)
 good=False;uppermax=None
 if U is not None:
  # Each fixed-point coefficient bounds the exact coefficient from above.
  # Dot products are exact int64, with a checked bound on every partial sum.
  assert D*int(np.max(np.abs(U)))<2**62
  assert np.all(F.sum(axis=1)<=D)
  dot=F@U
  denominators=2**(np.arange(U.shape[1])+2)
  assert np.all(SCALE%denominators==0)
  rhs=(D-seen[:,None])*SCALE+(D+low)*(SCALE//denominators)
  good=bool(np.all(dot<=rhs))
  # Floating conversion below is display only; acceptance uses integers above.
  bound=(seen[:,None]+dot.astype(float)/SCALE-low/denominators)/(1+1/denominators)
  uppermax=float(bound.max())
 if good:
  leaves.append(dict(low=low,high=high,all_prefix_scale_upper=uppermax))
 elif low==high:
  records.append(dict(N=low,upper=uppermax));print('UNRESOLVED',records[-1],flush=True)
 else:
  mid=(low+high)//2;stack.extend([(mid+1,high),(low,mid)])
 if counter%50==0:
  print('nodes',counter,'leaves',len(leaves),'pending',len(stack),'last',low,high,'sec',round(time.time()-t0,1),flush=True)
  (OUT/'progress.json').write_text(json.dumps(dict(nodes=counter,leaves=len(leaves),pending=len(stack),unresolved=records)))
leaves.sort(key=lambda x:x['low'])
covered=sum(x['high']-x['low']+1 for x in leaves)
result=dict(N_min=604,N_max=MAX,covered_sizes=covered,total_sizes=MAX-603,seeds=[x[0] for x in matrices],prefix_events_per_seed=[len(x[1]) for x in matrices],nodes=counter,leaves=len(leaves),unresolved=records,max_certified_scale_bound=max(x['all_prefix_scale_upper'] for x in leaves),elapsed=time.time()-t0,fixed_point_scale=SCALE,arithmetic="256-bit Arb coefficient enclosures; exact int64 weighted sums and inequalities with overflow checks",conclusion='If all sizes covered, every prefix A_t<=603 for all feasible sizes and these three orders. Thus all parameter choices in either prefix version output<=603. Does not cover other orders or RB conditional algorithms.')
pd.DataFrame(leaves).to_csv(OUT/'intervals.csv',index=False);(OUT/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)
