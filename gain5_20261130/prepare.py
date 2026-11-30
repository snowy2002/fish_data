from pathlib import Path
from collections import defaultdict,Counter
import json,hashlib
import pandas as pd
R=Path(__file__).resolve().parent
src=Path('/home/snowy/OSST/data/public_ecology/02_community_abundance/reef_life_survey/raw/NRMN_global_reef_fish_20261104.csv')
vec=defaultdict(Counter);meta={};region=defaultdict(Counter);audit=Counter()
cols=['survey_id','program','ecoregion','survey_date','method','species_name','total','site_code','country']
for ix,df in enumerate(pd.read_csv(src,usecols=cols,dtype=str,chunksize=250000)):
 audit['input_rows']+=len(df);num=pd.to_numeric(df.total,errors='coerce');sp=df.species_name.fillna('').str.strip();ok=(pd.to_numeric(df.method,errors='coerce')==1)&sp.str.fullmatch('[A-Z][a-z]+ [a-z]+')&num.notna()&(num>0)&(num%1==0)&df.survey_id.notna()
 x=df.loc[ok].copy();x['species_name']=sp[ok];x['total']=num[ok].astype('int64');audit['retained_rows']+=len(x);audit['retained_counts']+=int(x.total.sum())
 for (sid,taxon),value in x.groupby(['survey_id','species_name']).total.sum().items():vec[str(sid)][taxon]+=int(value)
 for row in x.drop_duplicates('survey_id').itertuples():meta[str(row.survey_id)]={k:str(getattr(row,k)) for k in ['program','ecoregion','survey_date','site_code','country']}
 x['year']=x.survey_date.str[:4]
 for (program,eco,year,taxon),value in x.groupby(['program','ecoregion','year','species_name']).total.sum().items():region[(program,eco,year)][taxon]+=int(value)
 print('chunk',ix,'surveys',len(vec),flush=True)
records=[]
for kind,items in [('survey',vec),('region_year',region)]:
 for key,v in items.items():
  if len(v)<20:continue
  species=sorted(v);counts=[v[s] for s in species];M=sum(counts);D=len(counts)
  records.append(dict(id=kind+'_'+hashlib.sha256(str(key).encode()).hexdigest()[:12],kind=kind,key=key,metadata=meta[key] if kind=='survey' else dict(zip(['program','ecoregion','year'],key)),species=species,counts=counts,m=M,D=D,F1=counts.count(1),F2=counts.count(2)))
(R/'candidates.json').write_text(json.dumps(records,ensure_ascii=False))
(R/'data_audit.json').write_text(json.dumps(dict(audit= dict(audit),source=str(src),sha256=hashlib.file_digest(src.open('rb'),'sha256').hexdigest(),candidate_groups=len(records),all_surveys=len(vec),all_region_year_groups=len(region),scope='Complete natural survey or program/ecoregion/year groups; method 1, positive integer counts, binomial species only. Overlapping grouping schemes, NOT independent populations.'),indent=2))
print('DONE',len(records),flush=True)
