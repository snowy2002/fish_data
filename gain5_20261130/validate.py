from pathlib import Path
import sys,json,hashlib
import numpy as np,pandas as pd
from verify import verify,evaluate,events
R=Path(__file__).resolve().parent;winner=json.loads((R/'winner.json').read_text());p=winner['population'];w=winner['result']
(R/'orders.json').write_text(json.dumps({p['id']:[dict(seed=w['seed'],sha256=winner['order_sha256'])]},indent=2))
proof=verify(w,p);(R/'certificate.json').write_text(json.dumps(proof,indent=2));print('CERTIFIED',proof,flush=True)
src=Path(json.loads((R/'data_audit.json').read_text())['source']);parts=[]
for df in pd.read_csv(src,dtype=str,chunksize=250000):
 selected=df[df.survey_id==p['key']]
 if len(selected):parts.append(selected)
raw=pd.concat(parts,ignore_index=True);raw.to_csv(R/'source_survey_rows.csv',index=False)
sp=raw.species_name.fillna('').str.strip();num=pd.to_numeric(raw.total,errors='coerce');ok=(pd.to_numeric(raw.method,errors='coerce')==1)&sp.str.fullmatch('[A-Z][a-z]+ [a-z]+')&num.notna()&(num>0)&(num%1==0)
valid=raw[ok].copy();valid['total']=num[ok].astype(int);total=valid.groupby('species_name').total.sum().sort_index()
assert total.to_dict()==dict(zip(p['species'],p['counts']))
print('RAW COUNTS MATCH',len(valid),'rows',len(total),'species',total.sum(),'counts',flush=True)
print(valid.groupby('class').total.agg(['sum','size']),flush=True)
(R/'source_audit.json').write_text(json.dumps(dict(source=str(src),survey_id=p['key'],all_survey_rows=len(raw),retained_rows=len(valid),count_sum=int(total.sum()),species=len(total),taxonomy=valid.groupby('class').total.sum().to_dict(),exact_counts_match=True),indent=2))
# A separate, explicitly labelled taxonomic sensitivity: only ray-finned fishes.
fish=valid[valid['class']=='Actinopterygii'].groupby('species_name').total.sum().sort_index();fc=fish.to_numpy(dtype=np.int64);D=len(fc);seq=np.repeat(np.arange(D,dtype=np.int32),fc);np.random.default_rng(w['seed']).shuffle(seq)
fresult=evaluate(events(seq),D+5,72,'eq9');fp=dict(id='same_survey_Actinopterygii',counts=fc.tolist(),species=fish.index.tolist())
fresult.update(id=fp['id'],rep=0,seed=w['seed']);orders=json.loads((R/'orders.json').read_text());orders[fp['id']]=[dict(seed=w['seed'],sha256=hashlib.sha256(seq.tobytes()).hexdigest())];(R/'orders.json').write_text(json.dumps(orders,indent=2))
fish.to_csv(R/'fish_only_counts.csv',header=['count']);(R/'fish_only.json').write_text(json.dumps(dict(population=fp,result=fresult),indent=2))
if fresult['gain']>0:(R/'fish_only_certificate.json').write_text(json.dumps(verify(fresult,fp),indent=2))
print('FISH ONLY',fresult,flush=True)
protocol=dict(new_permutations=100,primary_params=dict(n=w['n'],C0=w['C0']),fish_only_params=dict(n=fresult['n'],C0=fresult['C0']),note='Fixed selected parameters; order sensitivity, not independent ecological samples or coverage probability.')
(R/'robustness_protocol.json').write_text(json.dumps(protocol,indent=2))
rows=[]
for label,pop,par in [('all_valid_species',p,w),('Actinopterygii',fp,fresult)]:
 for rep in range(100):
  seed=int.from_bytes(hashlib.sha256(f'gain5-independent-order|{label}|{rep}'.encode()).digest()[:8],'little');seq=np.repeat(np.arange(len(pop['counts']),dtype=np.int32),pop['counts']);np.random.default_rng(seed).shuffle(seq)
  r=evaluate(events(seq),par['n'],par['C0'],'eq9');r.update(scope=label,rep=rep,seed=seed);rows.append(r)
 pd.DataFrame(rows).to_csv(R/'robustness.csv',index=False)
print('ROBUSTNESS',pd.DataFrame(rows).groupby('scope').gain.agg(['min','max','mean']).to_string(),flush=True)
