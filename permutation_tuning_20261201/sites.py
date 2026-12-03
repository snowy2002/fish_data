"""A separately labelled search for a complete natural site with stable extrapolation."""
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaincinv

from tune import (ROOT, DATA, PRIMARY, candidates, train, best_in, coeff, g, c, seed_for,
                  save_csv, save_json, data)
from inputs import RAW, digest
from occupancy import conditional_pvalue, support_lower_bound
from confirm_orders import confirm, protocol


def read_sites():
    levels = ["program","country","site_code","year","species_name"]
    site_years, parts, periods = set(), [], []
    for x in pd.read_csv(RAW,usecols=[*levels[:3],"ecoregion","survey_date","species_name","total","method"],
                         dtype=str,keep_default_na=False,chunksize=220_000):
        x["year"]=x.survey_date.str[:4]
        site_years.update(x[levels[:4]].drop_duplicates().itertuples(index=False,name=None))
        species=x.species_name.str.strip()
        num=pd.to_numeric(x.total,errors="coerce")
        valid=(pd.to_numeric(x.method,errors="coerce").eq(1) & num.gt(0) & num.mod(1).eq(0)
               & species.str.fullmatch("[A-Z][a-z]+ [a-z]+"))
        v=x.loc[valid].copy()
        v["species_name"]=species[valid]
        v["count"]=num[valid].astype(int)
        parts.append(v.groupby(levels,sort=False)["count"].sum())
        periods.append(v.groupby(["program","ecoregion","year","species_name"],sort=False)["count"].sum())
    yearly=pd.concat(parts).groupby(level=levels,sort=False).sum()
    sites=yearly.groupby(level=[*levels[:3],"species_name"],sort=False).sum()
    region=pd.concat(periods).groupby(level=["program","ecoregion","year","species_name"],sort=True).sum()
    old,desc=data()
    for item in json.loads((ROOT/"frozen_designs.json").read_text())["confirmed"]:
        scope=item["scope"]
        if scope.startswith("region_year_"):
            key=tuple(desc[scope]["key"])
            assert region.xs(key).to_dict()==old[scope]
    return (("site_year",yearly,len(site_years)),("whole_site",sites,len({k[:3] for k in site_years})))


def rank():
    datasets=read_sites()
    roster={k:size for k,_,size in datasets}
    source=json.loads((DATA/"confidence99_fullsample/source_audit.json").read_text())
    assert digest(RAW)==source["raw_sha256"]
    roster.update(source["roster_before_species_filter"])
    hists, metadata, screen = {},{},[]
    for frame,table,groups in datasets:
        alpha=Fraction(1,800*groups)
        for key, counts in table.groupby(level=list(range(table.index.nlevels-1)),sort=True):
            a=counts.to_numpy(dtype=np.int64); m=int(a.sum());d=len(a);n=d+1
            f1=int((a==1).sum());f2=int((a==2).sum())
            if not all(key) or 70*g(n)>=m or conditional_pvalue(f1,f2,0)>alpha:
                continue
            weights,delta,_,degrees=coeff(n)
            Dmax=max(degrees)+2
            W=np.array([[float(w[min(r,len(w)-1)]) for w in weights] for r in range(Dmax)])
            full=((W[np.minimum(a,Dmax-1)].sum(axis=0)-delta*n)/(1+delta)).max()
            if full<=d: continue
            const=max(70.,c*(m-.5)/gammaincinv(m+1,.01))
            ep=const*g(n)/(m-.5)
            if ep>=1: continue
            mu=c*(m-.5)/const
            t=int(mu-2.35*math.sqrt(mu))
            label=frame+"_"+hashlib.sha256(json.dumps(key).encode()).hexdigest()[:16]
            rng=np.random.default_rng(seed_for(label,"rank-site-prefix",0))
            R=384
            tails=rng.multivariate_hypergeometric(a,m-t,size=R,method="marginals")
            f=np.bincount((np.minimum(a-tails,Dmax-1)+Dmax*np.arange(R)[:,None]).ravel(),
                          minlength=R*Dmax).reshape(R,Dmax)
            score=((f@W-delta*n)/(1+delta)).max(axis=1)-d
            screen.append(dict(label=label,frame=frame,key=json.dumps(key),m=m,D=d,F1=f1,F2=f2,
                        positive_prefix=int((score>0).sum()),q01=float(np.quantile(score,.01)),
                        full_score_gain=float(full-d),screen_cases=R))
            hists[label]=dict(zip(counts.index.get_level_values(-1),map(int,a)))
            metadata[label]={"key":key,"frame":frame,"alpha":str(alpha)}
    screen.sort(key=lambda r:(-r["positive_prefix"],-r["q01"],r["label"]))
    save_csv(ROOT/"site_prefix_screen.csv",screen)
    ids=[r["label"] for r in screen[:6]]
    selected={k:hists[k] for k in ids}
    bounds={}
    for k,h in selected.items():
        f=list(h.values())
        bounds[k]=support_lower_bound(len(f),f.count(1),f.count(2),Fraction(metadata[k]["alpha"]))
    print("Site screen",{k:v for k,v in roster.items()},len(screen),
          [(r["key"],r["m"],r["positive_prefix"]) for r in screen[:6]],flush=True)
    # The full ordered statistic, not the prefix heuristic, decides the winner.
    grids={}
    for k,h in selected.items():
        options=candidates(h,bounds[k])
        grids[k]=[s for s in options if s["version"]=="lifted" and s["within_certified_cap"]
                  and s["n"]==len(h)+1 and s["N"]==s["n"]]
    rough=train(selected,grids,"complete-site-order-tuning",192)
    short=sorted(selected,key=lambda k:(-best_in(rough[k],"lifted")[0]["hits"],ids.index(k)))[:3]
    fine={k:candidates(selected[k],bounds[k],best_in(rough[k],"lifted",1)) for k in short}
    refined=train({k:selected[k] for k in short},fine,"refined-site-order-tuning",768)
    winner=max(short,key=lambda k:best_in(refined[k],"lifted")[0]["hits"])
    s=best_in(refined[winner],"lifted")[0]
    old_h,_=data()
    for item in json.loads((ROOT/"frozen_designs.json").read_text())["confirmed"]:
        k=item["scope"];a=list(old_h[k].values());group="surveys" if k==PRIMARY[1] or k.startswith("survey_") else "region_years"
        assert support_lower_bound(len(a),a.count(1),a.count(2),Fraction(1,800*roster[group]))>=item["design"]["n"]
    output=dict(confirmed=[dict(label="additional_site",scope=winner,design=s)],
                scope=metadata[winner],site_id=winner,histogram=selected[winner],
                observed=len(selected[winner]),m=sum(selected[winner].values()),bound=bounds[winner],
                roster=roster,source_sha256=source["raw_sha256"],eligible_screened=len(screen),
                taxon_scope="all valid positive-count binomials under method 1",
                selection="All species counts in a whole site or a site/year. Initial prefix screening; six sites in ordered training; one frozen winner.",
                field_risk="four frame types share 0.01 equally; reserve two taxonomic scopes per frame",
                repeats=6000,one_sided_alpha=.001)
    path=ROOT/"frozen_site.json"
    if path.exists():
        assert json.loads(path.read_text())==json.loads(json.dumps(output))
    else:
        save_json(path,output)
    return output


if __name__=="__main__":
    x=rank()
    print("frozen site",x["scope"],x["confirmed"],flush=True)
    master=protocol("site_validation_protocol.json",ROOT/"frozen_site.json")
    confirm({x["site_id"]:x["histogram"]},x["confirmed"],master,x["repeats"],0,x["one_sided_alpha"],"site_validation")
