from pathlib import Path
import sys,json,math
import numpy as np
from flint import arb,ctx
from run import coeff,evaluate,events,c,m
sys.path.insert(0,'/home/snowy/OSST')
from paper_reference import reference_weights
R=Path(__file__).resolve().parent
cert=[]
with ctx.workprec(256):
 assert 70*arb(93171)/(1+arb(93171).log())>m
 # Cover EVERY feasible integer N by dyadic ranges; no assumption of monotonic B.
 for low in [2**i for i in range(17)]:
  if low>93170:break
  high=min(2*low-1,93170);L=1+arb(low).log();J=int(((256*L*L/arb('69.006275')).log()/arb(2).log()).floor().unique_fmpz())
  bound=arb(16)*(4**(J+1)-1)/(3*high)
  assert bound>1.2
  cert.append(dict(low=low,high=high,J_lower=J,B_lower=str(bound)))
 # Independent direct Chebyshev polynomial construction at representative sizes.
 checks=0
 for N in [1,100,603,604,1000,10000,93170]:
  ws,ds,bc,ks=coeff(N);L=1+arb(N).log()
  for j,k in enumerate(ks):
   independent=reference_weights(arb('69.006275')*2**j/(8*L),64*L,k)
   assert np.allclose(ws[j][:-1].astype(float),[float(x) for x in independent],rtol=2e-14,atol=2e-14)
   checks+=len(independent)
seq=np.zeros(16057,dtype=int)
for j in range(1,81):seq[200*j-1]=j
example=evaluate(events(seq),100,90,'lifted',epsilon_override=.1)
assert example['N']==100 and example['Q']==95 and example['output']==95 and example['D']==81
out=dict(feasible_N_max=93170,global_B_lower_certificate=cert,independent_coefficient_checks=checks,paper_example=example,scope='Certified Arb parameter-range obstruction and coefficient comparison; prefix evaluation uses floating arithmetic with boundary diagnostics. Supplied theorems and imported finite certificates not fully re-proved here.')
(R/'audit.json').write_text(json.dumps(out,indent=2));print('PASS',checks,'coefficient comparisons; paper example Q=95; all feasible N covered')
