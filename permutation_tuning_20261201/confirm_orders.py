"""Independent confirmation on fresh complete permutations of every sighting."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import secrets
import sys

from flint import arb, ctx
import numpy as np
from scipy.stats import beta, poisson

from tune import DATA, ROOT, WORKERS, data, evaluate, events, save_csv, save_json
sys.path.insert(0,str(DATA.parent/"OSST"))
from paper_reference import reference_weights

HUNIT = 2**36
PUNIT = 2**48


def protocol(name, design_path):
    digest = hashlib.sha256(design_path.read_bytes()).hexdigest()
    path = ROOT/name
    if not path.exists():
        save_json(path,dict(design_sha256=digest, entropy=secrets.token_hex(32),
                            generator="PCG64 with SHA-256 domain-separated 128-bit seeds", numpy=np.__version__))
    result = json.loads(path.read_text())
    assert result["design_sha256"] == digest
    return result["entropy"]


def seed(master, label, phase, i, attempt=0):
    key = f"{master}|{label}|{phase}|{i}|{attempt}"
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:16],"little")


def quantile_plan(s, m, d):
    # Directed enclosures of the coefficients and deterministic prefix weights.
    # We can skip far-tail prefixes only when the worst-case missing mass still
    # places the 2% quantile on the same side of the relevant integer.
    with ctx.workprec(256):
        n, N = s["n"], s["N"]
        const, eta = arb(str(s["C0"])), arb(str(s["eta"]))
        eps = const*n/((arb(m)-eta)*(1+arb(n).log()))
        assert (const*n/(eps*(1+arb(n).log()))).ceil().unique_fmpz() == m
        if s["version"]=="lifted":
            assert const>=70 and 90*arb(N+1)/(1+arb(N+1).log()) > m*eps
            if N>n:
                assert 90*arb(N)/(1+arb(N).log()) <= m*eps
        else:
            assert const>=arb("69.00628") and N==n
        length, c = 1+arb(N).log(), arb("69.006275")
        mu = c*N/(length*eps)
        jmax = int(((256*length**2/c).log()/arb(2).log()).floor().unique_fmpz())
        weights = []
        for j in range(jmax+1):
            k = int(((512/(c*2**j)).sqrt()*(j+3)*arb(2).log()*length).ceil().unique_fmpz())
            weights.append((*reference_weights(c*2**j/(8*length),64*length,k),arb(1)))
        last = max(len(w)-1 for w in weights)
        lo = np.array([[int((w[min(r,len(w)-1)]*HUNIT).lower().floor().unique_fmpz())
                        for w in weights] for r in range(last+1)],dtype=np.int64)
        hi = np.array([[int((w[min(r,len(w)-1)]*HUNIT).upper().ceil().unique_fmpz())
                        for w in weights] for r in range(last+1)],dtype=np.int64)
        den = 2**np.arange(2,jmax+3,dtype=np.int64)
        assert d*int(np.abs(np.r_[lo.ravel(),hi.ravel()]).max())*int(den.max())+N*HUNIT < 2**62
        a = max(0,int(poisson.ppf(1e-14,float(mu))))
        b = min(m,int(poisson.isf(1e-14,float(mu))))
        assert 0<=a<=b<=m
        def cdf(k):
            return arb(0) if k<0 else mu.gamma_upper(k+1,regularized=1)
        outside = cdf(a-1)
        if b<m:
            outside += cdf(m)-cdf(b)
        outside_units = int((outside.upper()*PUNIT).ceil().unique_fmpz())
        prob = (-mu+a*mu.log()-arb(a+1).lgamma()).exp()
        pl, pu = [0], [0]
        for t in range(a,b+1):
            pl.append(pl[-1]+int((prob.lower()*PUNIT).floor().unique_fmpz()))
            pu.append(pu[-1]+int((prob.upper()*PUNIT).ceil().unique_fmpz()))
            prob *= mu/(t+1)
        assert 0<=outside_units<PUNIT//10000 and pu[-1]>=pl[-1]
        return dict(n=n,N=N,d=d,a=a,b=b,lo=lo,hi=hi,dlo=np.diff(lo,axis=0),dhi=np.diff(hi,axis=0),
                    den=den,pl=np.array(pl),pu=np.array(pu),outside=outside_units)


def certified_output(sequence, plan):
    a,b,d,n,N = (plan[key] for key in ("a","b","d","n","N"))
    before = np.bincount(sequence[:a],minlength=d)
    window = sequence[a:b]
    ranks = before[window]+events(window)
    last = len(plan["lo"])-1
    pos = np.flatnonzero(ranks<=last)
    changes = ranks[pos]-1
    starts, ends = np.r_[0,pos+1], np.r_[pos+1,b-a+1]
    den = plan["den"]
    codes = []
    for key in ("lo","hi"):
        base = plan[key][np.minimum(before,last)].sum(axis=0)
        inc = plan["d"+key][changes]
        z = np.vstack([base,base+np.cumsum(inc,axis=0)])
        codes.append((-((N*HUNIT-z*den)//((den+1)*HUNIT))).max(axis=1))
    wl,wu = (plan[key][ends]-plan[key][starts] for key in ("pl","pu"))
    # For z >= D the distinct-count term can never exceed z.
    for z in range(d,n):
        low = int(wl[codes[0]>z].sum())
        high = int(wu[codes[1]>z].sum())+plan["outside"]
        if 50*high<=49*PUNIT:
            return z
        if 50*low<=49*PUNIT:
            raise ArithmeticError("Unresolved 2% quantile, replay the identical seed at higher precision")
    return n


def init(hists, designs, master):
    global MODEL, MASTER
    MODEL,MASTER = {},master
    for item in designs:
        label,h,s=item["label"],hists[item["scope"]],item["design"]
        counts=np.array([h[name] for name in sorted(h)],dtype=int)
        base=np.repeat(np.arange(len(h),dtype=np.int32),counts)
        MODEL[label]=(base,quantile_plan(s,len(base),len(h)),s,counts,item.get("gain_needed",1))


def validation_job(task):
    label,phase,start,end,k = task
    base,plan,s,counts,minimum_gain = MODEL[label]
    rows=[]
    for rep in range(start,end):
        for attempt in range(1,k+1):
            sd=seed(MASTER,label,phase,rep,attempt)
            seq=np.random.default_rng(sd).permutation(base)
            out=certified_output(seq,plan)
            if phase=="single" and rep<40:
                assert np.array_equal(np.bincount(seq,minlength=len(counts)),counts)
                original=evaluate(events(seq),s["n"],s["C0"],s["version"],epsilon_override=s["epsilon"])
                assert original["N"]==s["N"] and original["output"]==out
            if out>=plan["d"]+minimum_gain:
                break
        rows.append(dict(label=label,phase=phase,trial=rep+1,max_attempts=k,attempts_used=attempt,
                         last_seed=hex(sd),output=out,success=int(out>=plan["d"]+minimum_gain)))
    return rows


def lower(x,total,alpha):
    return float(beta.ppf(alpha,x,total-x+1)) if x else 0.


def confirm(hists, designs, master, single_count, batch_count, alpha, prefix):
    jobs=[]
    for item in designs:
        for phase,k,total in [("single",1,single_count),("batch",item.get("batch_k",0),batch_count)]:
            if k:
                jobs.extend((item["label"],phase,i,min(i+25,total),k) for i in range(0,total,25))
    rows=[]
    with ProcessPoolExecutor(max_workers=WORKERS,initializer=init,initargs=(hists,designs,master)) as pool:
        for batch in pool.map(validation_job,jobs):
            rows.extend(batch)
            if len(rows)%4000==0: print(prefix,len(rows),flush=True)
    save_csv(ROOT/(prefix+"_trials.csv"),rows)
    result=[]
    for item in designs:
        for phase in ("single","batch"):
            rr=[r for r in rows if r["label"]==item["label"] and r["phase"]==phase]
            if not rr:
                continue
            hits=sum(r["success"] for r in rr); lo=lower(hits,len(rr),alpha)
            needed = {str(q):math.ceil(math.log1p(-q)/math.log1p(-lo)) for q in (.95,.99)} if lo>0 else {}
            result.append(dict(label=item["label"],scope=item["scope"],phase=phase,design=item["design"],
                gain_needed=item.get("gain_needed",1),
                trials=len(rr),hits=hits,rate=hits/len(rr),lower=lo,one_sided_alpha=alpha,
                order_limit=rr[0]["max_attempts"],orders_computed=sum(r["attempts_used"] for r in rr),
                output_counts=dict(sorted(Counter(r["output"] for r in rr).items())),
                sufficient_independent_orders=needed if phase=="single" else {}))
    save_json(ROOT/(prefix+"_results.json"),result)
    print([(r["label"],r["phase"],r["hits"],r["trials"],r["lower"]) for r in result],flush=True)


def main():
    path=ROOT/"frozen_designs.json"
    frozen=json.loads(path.read_text())
    master=protocol("validation_protocol.json",path)
    h,_=data()
    confirm(h,frozen["confirmed"],master,frozen["single_repeats"],frozen["batch_repeats"],
            frozen["per_endpoint_alpha"],"validation")


if __name__=="__main__":
    main()
