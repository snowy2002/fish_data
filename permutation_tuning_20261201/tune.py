"""Train on full random permutations, then freeze configurations for confirmation."""
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
from scipy.special import gammaincinv, pdtr

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent
PRIOR = DATA / "confidence99_fullsample"
sys.path.insert(0, str(PRIOR))
from experiment import c, coeff, evaluate, events, ordered_sample, seed_for
from shuffle_rerun import read_histograms
from inputs import save_csv, save_json
from occupancy import support_lower_bound
from algorithm import maxsize

PRIMARY = ("workbook_2013", "raja3_fish")
EXTRAS = ("region_year_3adc5d9bbf54", "region_year_f21c9ad99f78", "survey_1dd2f2e0164e")
WORKERS = min(8, os.cpu_count() or 1)


def data():
    h = read_histograms()
    descriptions = {PRIMARY[0]: "RLS / Exmouth to Broome / 2013 (original workbook)",
                    PRIMARY[1]: "RLS / RAJA3 / 2014-08-25 / survey 912344510 / Actinopterygii"}
    for p in json.loads((DATA / "gain5_20261130/candidates.json").read_text()):
        if p["id"] in EXTRAS:
            h[p["id"]] = dict(zip(p["species"], p["counts"]))
            assert len(h[p["id"]]) == p["D"] and sum(h[p["id"]].values()) == p["m"]
            descriptions[p["id"]] = dict(key=p["key"], metadata=p["metadata"])
    return h, descriptions


def cap(scope, hist):
    f = list(hist.values())
    survey = scope == "raja3_fish" or scope.startswith("survey_")
    return support_lower_bound(len(f), f.count(1), f.count(2), Fraction(1,400*(36389 if survey else 563)))


def g(n):
    return n / (1 + math.log(n))


def design(n, constant, eta, version, m, bound):
    if constant < (70 if version == "lifted" else 69.00628):
        return None
    epsilon = constant*g(n)/(m-eta)
    if not 0 < epsilon < 1:
        return None
    assert math.ceil(constant*g(n)/epsilon) == m
    N = max(n, maxsize(m*epsilon)) if version == "lifted" else n
    return dict(n=int(n), C0=float(constant), eta=float(eta), epsilon=epsilon, N=N,
                mu=c*g(N)/epsilon, version=version, within_certified_cap=n<=bound)


def candidates(hist, bound, centers=None):
    m, d = sum(hist.values()), len(hist)
    settings = {}

    def add(n, constant, eta=.5, version="lifted"):
        const = round(float(constant), 9)
        s = design(n, const, eta, version, m, bound)
        if s:
            settings[n, const, eta, version] = s

    if centers is not None:
        for best in centers:
            n, const, version = best["n"], best["C0"], best["version"]
            # In the N=n regime this covers the peak and the Poisson tail cutoff.
            for offset in np.arange(-40,41)*.025:
                for eta in (.1,.5,.9):
                    add(n, const+offset, eta, version)
            add(n, const, best["eta"], version)
        return list(settings.values())

    ns = sorted(set(range(d+1,min(bound,d+8)+1)) |
                {d+1,d+3,d+6,d+12,d+32,math.ceil(1.25*d),2*d})
    tau_targets = [.0199,.019,.017,.015,.012,.01,.008,.006,.004,.002,.001,.0001]
    cs = sorted(set(np.arange(70,78.01,.5)) | {79,80,83,86,88,90} |
                {c*(m-.5)/gammaincinv(m+1,tau) for tau in tau_targets})
    for n in ns:
        for constant in cs:
            add(n, constant, version="lifted" if constant >= 70 else "eq9")
        for constant in [69.01,69.1,69.2,69.3,69.4,69.5,69.6,69.7,69.8,69.9]:
            add(n, constant, version="eq9")
        for constant in [92,96,105,125,180,300,600,1000]:
            add(n, constant, version="eq9")
    # For N>n the same inner size and epsilon have the same strict-gain event
    # at any outer cap n>D. Use the smallest such outer cap for this branch.
    outer = d+1
    for N in sorted({d+2,d+3,d+6,d+12,d+24,d+48,math.ceil(1.5*d),2*d,4*d,8*d}):
        for fraction in (.1,.5,.9):
            ep = 90*(g(N)+fraction*(g(N+1)-g(N)))/m
            add(outer, ep*(m-.5)/g(outer))
    for ep in (.025,.05,.1,.25,.5,.75,.9,.98):
        add(outer, ep*(m-.5)/g(outer))
    return list(settings.values())


@lru_cache(None)
def coefficients(N):
    weights, delta, _, degrees = coeff(N)
    length = max(degrees)+2
    table = np.array([[float(w[min(r,len(w)-1)]) for w in weights] for r in range(length)])
    return np.diff(table,axis=0), np.asarray(delta,dtype=float)


def hit_probabilities(ranks, d, N, means):
    # A shuffle gains iff P{A_K>D, K<=m}>0.98, where K is the Poisson weight
    # in the deterministic formula. The missing tail puts its mass at 1.
    steps, delta = coefficients(N)
    pos = np.flatnonzero(ranks<=len(steps))
    z = np.cumsum(steps[ranks[pos]-1],axis=0)
    hit = (z > (1+delta)*d + delta*N + 1e-9).any(axis=1)
    edges = np.flatnonzero(np.diff(np.r_[False,hit,False]))
    if not len(edges):
        return np.zeros(len(means))
    times = np.r_[pos+1,len(ranks)+1]
    start = times[edges[::2]]-1
    end = times[edges[1::2]]-1
    return (pdtr(end[:,None],means)-pdtr(start[:,None],means)).sum(axis=0)


def init_worker(hists, settings, phase):
    global HIST, TABLE, PHASE
    HIST, TABLE, PHASE = hists, {}, phase
    for scope, specs in settings.items():
        index = {}
        for i,s in enumerate(specs):
            index.setdefault(s["N"],[]).append(i)
        TABLE[scope] = [(N,np.array(ix),np.array([specs[i]["mu"] for i in ix])) for N,ix in index.items()]


def train_block(task):
    scope, start, end, size = task
    hist = HIST[scope]
    result = np.zeros(size,dtype=np.int32)
    for rep in range(start,end):
        ranks = events(ordered_sample(hist,seed_for(scope,PHASE,rep)))
        for N, ix, means in TABLE[scope]:
            result[ix] += hit_probabilities(ranks,len(hist),N,means) > .98
    return scope,result


def train(hists, settings, phase, repeats):
    totals = {k:np.zeros(len(v),dtype=int) for k,v in settings.items()}
    jobs = [(k,i,min(i+8,repeats),len(settings[k])) for i in range(0,repeats,8) for k in settings]
    with ProcessPoolExecutor(max_workers=WORKERS,initializer=init_worker,
                             initargs=(hists,settings,phase)) as pool:
        for k,counts in pool.map(train_block,jobs):
            totals[k] += counts
    result = {}
    for k,counts in totals.items():
        result[k] = [dict(s,hits=int(h),repeats=repeats,rate=h/repeats) for s,h in zip(settings[k],counts)]
    save_csv(ROOT/(phase+".csv"),[dict(scope=k,**r) for k,rs in result.items() for r in rs])
    return result


def best_in(rows, version, count=1):
    # Distinct outer caps compete in refinement, rather than counting several
    # nearly identical settings in the same cap as independent contenders.
    eligible = [r for r in rows if r["version"]==version and r["within_certified_cap"]]
    best = {}
    for r in eligible:
        if r["n"] not in best or r["hits"] > best[r["n"]]["hits"]:
            best[r["n"]] = r
    return sorted(best.values(),key=lambda r:(-r["hits"],r["n"]))[:count]


def run():
    hists, descriptions = data()
    bounds = {k:cap(k,v) for k,v in hists.items()}
    coarse = {k:candidates(v,bounds[k]) for k,v in hists.items()}
    print("coarse designs",{k:len(v) for k,v in coarse.items()},flush=True)
    initial = train(hists,coarse,"coarse-order-tuning-v2",96)
    centers = {k:best_in(v,"lifted",3)+best_in(v,"eq9",2) for k,v in initial.items()}
    fine = {k:candidates(v,bounds[k],centers[k]) for k,v in hists.items()}
    print("coarse winners",{k:[(s["n"],round(s["C0"],3),s["hits"]) for s in v] for k,v in centers.items()},flush=True)
    refined = train(hists,fine,"refined-order-tuning-v2",512)
    selection = {k:best_in(v,"lifted")[0] for k,v in refined.items()}
    additional = max(EXTRAS,key=lambda k:selection[k]["hits"])
    old = {k:best_in(refined[k],"eq9")[0] for k in EXTRAS}
    old_scope = max(EXTRAS,key=lambda k:old[k]["hits"])
    confirmed = [{"label":k,"scope":k,"design":selection[k]} for k in (*PRIMARY, additional)]
    confirmed.append({"label":"eq9_candidate","scope":old_scope,"design":old[old_scope]})
    # Batch maxima are a separate operational rule. The number of attempts is
    # fixed before the new validation, with a margin over the 99% target.
    for x in confirmed[:2]:
        pplan = max(.025,min(.95,.8*x["design"]["rate"]))
        x["batch_k"] = math.ceil(math.log(.00025)/math.log1p(-pplan))
    freeze = dict(target="strict gain on a single uniform full permutation of the fixed histogram",
        scopes=descriptions,bounds=bounds,coarse_designs={k:len(v) for k,v in coarse.items()},
        refined_designs={k:len(v) for k,v in fine.items()},confirmed=confirmed,
        additional_selection="Three previously screened natural survey/region-year groups; winners fixed on training permutations.",
        single_repeats=6000,batch_repeats=1200,upper_trials={"workbook_2013":96,"raja3_fish":4000},
        per_endpoint_alpha=.001,maximum_endpoints=10,training_seeds="separate deterministic phases",
        single_event="output>D",batch_event="at least one output>D in k independently shuffled full copies",
        validation_uses="fresh entropy after this configuration file is frozen")
    path = ROOT/"frozen_designs.json"
    if path.exists():
        assert json.loads(path.read_text()) == freeze, "Stored validation design differs from training replay"
    else:
        save_json(path,freeze)
    print(json.dumps(confirmed,indent=2),flush=True)


if __name__ == "__main__":
    run()
