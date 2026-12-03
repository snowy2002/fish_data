"""Rebuild the additional field input and replay all 6,000 orders in the original program."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import re
import sys

import numpy as np
import pandas as pd
from flint import arb, ctx

from tune import ROOT, DATA, PRIMARY, WORKERS, evaluate, events, data, save_json
from inputs import RAW, digest
from confirm_orders import seed
from upper import bank, UNIT
sys.path.insert(0,str(DATA.parent/"OSST"))
from paper_reference import reference_weights


def raw_site(site):
    program,country,code,*years=site["scope"]["key"]
    count,classes,dates,surveys=Counter(),{},set(),set()
    for frame in pd.read_csv(RAW,dtype=str,keep_default_na=False,chunksize=200000,
            usecols=["program","country","site_code","survey_date","survey_id","species_name","class","method","total"]):
        x=frame[frame.program.eq(program)&frame.country.eq(country)&frame.site_code.eq(code)].copy()
        if years:x=x[x.survey_date.str[:4].eq(years[0])]
        cols=["method","species_name","total","class","survey_date","survey_id"]
        for method,raw_name,number,cl,date,sid in x[cols].itertuples(index=False,name=None):
            name=raw_name.strip()
            if method not in ("1","1.0") or re.fullmatch("[A-Z][a-z]+ [a-z]+",name) is None:continue
            try:num=float(number)
            except ValueError:continue
            if num<=0 or not num.is_integer():continue
            count[name]+=int(num)
            classes.setdefault(cl,set()).add(name)
            dates.add(date);surveys.add(sid)
    assert count==site["histogram"] and digest(RAW)==site["source_sha256"]
    return dict(observations=sum(count.values()),D=len(count),F1=list(count.values()).count(1),
                F2=list(count.values()).count(2),dates=sorted(dates),survey_ids=sorted(surveys),
                species_by_source_class={k:len(v) for k,v in classes.items()})


def init_original(counts,design):
    global ORIGINAL_BASE, ORIGINAL_DESIGN
    ORIGINAL_BASE=np.repeat(np.arange(len(counts),dtype=np.int32),counts)
    ORIGINAL_DESIGN=design


def replay_batch(rows):
    minimum=1.
    for r in rows:
        order=np.random.default_rng(int(r["last_seed"],16)).permutation(ORIGINAL_BASE)
        assert len(order)==int(ORIGINAL_BASE.size)
        s=ORIGINAL_DESIGN
        out=evaluate(events(order),s["n"],s["C0"],s["version"],epsilon_override=s["epsilon"])
        assert out["output"]==int(r["output"]) and out["N"]==s["N"]
        minimum=min(minimum,out["quantile_margin"])
    return len(rows),minimum


def check_envelopes():
    h,_=data()
    proof=json.loads((ROOT/"all_parameter_upper.json").read_text())
    checked={}
    for scope in PRIMARY:
        m,d=sum(h[scope].values()),len(h[scope])
        step,info=bank(scope,m,d)
        bank_values=np.vstack([np.zeros(step.shape[1],dtype=np.int64),np.cumsum(step,axis=0)]).T
        if scope==PRIMARY[0]:
            with (DATA/"optimization_20261130/intervals.csv").open() as fp:
                intervals=[(int(r["low"]),int(r["high"])) for r in csv.DictReader(fp)]
        else:
            intervals=[(i,i) for i in range(d+1,info["last_N"]+1)]
        ncheck=0
        with ctx.workprec(384):
            c=arb("69.006275")
            for left,right in intervals:
                for N in sorted({left,right,(left+right)//2}):
                    L=1+arb(N).log()
                    J=int(((256*L**2/c).log()/arb(2).log()).floor().unique_fmpz())
                    for j in range(J+1):
                        k=int(((512/(c*2**j)).sqrt()*(j+3)*arb(2).log()*L).ceil().unique_fmpz())
                        weights=(*reference_weights(c*2**j/(8*L),64*L,k),arb(1))
                        den=2**(j+2)
                        scale=arb(UNIT)*den/((den+1)*d+left)
                        divisor=(den+1)*d+left
                        ones=-((-UNIT*den)//divisor)
                        thresholds=np.array([0,*[int((w*scale).ceil().unique_fmpz()) for w in weights[1:-1]],ones])
                        thresholds=np.pad(thresholds,(0,bank_values.shape[1]-len(thresholds)),mode="edge")
                        assert np.any(np.all(bank_values>=thresholds,axis=1))
                        ncheck+=1
        assert proof[scope]["integer_sizes"]==info["integer_sizes"]
        checked[scope]=ncheck
    return checked


def main():
    site=json.loads((ROOT/"frozen_site.json").read_text())
    inputs=raw_site(site)
    h=site["histogram"]
    counts=[h[k] for k in sorted(h)]
    larger=json.loads((ROOT/"frozen_larger_gain.json").read_text())
    replayed={}
    for block,protocol_file,designs in [("site_validation","site_validation_protocol.json",site),
                                         ("larger_gain","larger_gain_protocol.json",larger)]:
        item=designs["confirmed"][0]; s=item["design"]
        entropy=json.loads((ROOT/protocol_file).read_text())["entropy"]
        with (ROOT/(block+"_trials.csv")).open() as fp:rows=list(csv.DictReader(fp))
        assert len(rows)==designs["repeats"] and len({r["last_seed"] for r in rows})==len(rows)
        for i,r in enumerate(rows):
            assert int(r["last_seed"],16)==seed(entropy,item["label"],"single",i,1)
        with ProcessPoolExecutor(max_workers=WORKERS,initializer=init_original,initargs=(counts,s)) as pool:
            chunks=list(pool.map(replay_batch,[rows[i:i+25] for i in range(0,len(rows),25)]))
        replayed[item["label"]]=dict(orders=sum(n for n,_ in chunks),smallest_quantile_margin=min(x for _,x in chunks))
    result=dict(site_source=inputs,full_original_replays=sum(v["orders"] for v in replayed.values()),
                replays_by_design=replayed,
                reference_polynomial_checks=check_envelopes())
    save_json(ROOT/"audit.json",result)
    print(json.dumps(result,indent=2),flush=True)


if __name__=="__main__":
    main()
