"""Repeat the fixed-parameter experiment on 1,000 new full shuffles per dataset."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import os
from statistics import median

import numpy as np
import pandas as pd

from experiment import evaluate, events, ordered_sample, seed_for
from inputs import DATA, ROOT, WORKBOOK, save_csv, save_json
from verify import prefix_certificate


REPEATS = 1000
BATCH = 25
PHASE = "post99-full-shuffles-20261201"


def read_histograms():
    sheet = pd.read_excel(WORKBOOK, sheet_name="物种明细", header=None).iloc[7:]
    assert sheet[1].is_unique
    workbook = dict(zip(sheet[1].str.strip(), sheet[2].astype(int)))
    previous = pd.read_csv(DATA / "analysis_20261130/counts.csv")
    assert workbook == dict(zip(previous.species, previous["count"]))
    rows = pd.read_csv(DATA / "gain5_20261130/source_survey_rows.csv")
    assert set(rows.survey_id) == {912344510}
    fish = rows[rows["class"].eq("Actinopterygii") & rows.method.eq(1)]
    assert fish.species_name.str.fullmatch("[A-Z][a-z]+ [a-z]+").all()
    assert fish.total.gt(0).all() and fish.total.mod(1).eq(0).all()
    raja = fish.groupby("species_name").total.sum().astype(int).to_dict()
    previous = pd.read_csv(DATA / "gain5_20261130/fish_only_counts.csv")
    assert raja == dict(zip(previous.species_name, previous["count"]))
    return {"workbook_2013": workbook, "raja3_fish": raja}


def run_batch(task):
    scope, histogram, design, start = task
    counts = np.array([histogram[name] for name in sorted(histogram)])
    rows = []
    for i in range(start, min(start + BATCH, REPEATS)):
        seed = seed_for(scope, PHASE, i)
        sequence = ordered_sample(histogram, seed)
        assert np.array_equal(np.bincount(sequence, minlength=len(counts)), counts)
        result = evaluate(events(sequence), design["n"], design["C0"], "lifted")
        assert all(result[key] == design[key] for key in ("m", "D", "N", "epsilon"))
        assert result["output"] == min(result["n"], max(result["D"], result["Q"]))
        rows.append(dict(scope=scope, trial=i+1, seed=seed, m=result["m"], D=result["D"],
                         n=result["n"], C0=result["C0"], epsilon=result["epsilon"], N=result["N"],
                         Q=result["Q"], output=result["output"], gain=result["gain"],
                         quantile_margin=result["quantile_margin"],
                         order_sha256=hashlib.sha256(sequence).hexdigest()))
    return rows


def main():
    histograms = read_histograms()
    prior = json.loads((ROOT / "results.json").read_text())["groups"]
    old_seeds = set()
    for path in ("order_sensitivity.csv", "search.csv"):
        with (ROOT / path).open() as stream:
            old_seeds.update(int(row["seed"]) for row in csv.DictReader(stream))
    seeds = {seed_for(scope, PHASE, i) for scope in histograms for i in range(REPEATS)}
    assert len(seeds) == REPEATS*len(histograms) and seeds.isdisjoint(old_seeds)
    tasks = [(scope, histogram, prior[scope]["winner"], start)
             for start in range(0, REPEATS, BATCH) for scope, histogram in histograms.items()]
    rows = []
    with ProcessPoolExecutor(max_workers=min(6, os.cpu_count() or 1)) as pool:
        for batch in pool.map(run_batch, tasks):
            rows.extend(batch)
            if len(rows) % 500 == 0:
                print(f"{len(rows)} / {len(seeds)}", flush=True)
    rows.sort(key=lambda r: (r["scope"], r["trial"]))
    summary = {"repeats_per_scope": REPEATS, "seed_phase": PHASE, "numpy": np.__version__, "groups": {}}
    for scope, histogram in histograms.items():
        trials = [r for r in rows if r["scope"] == scope]
        assert len({r["order_sha256"] for r in trials}) == len(trials) == REPEATS
        outputs = Counter(r["output"] for r in trials)
        hits = sum(r["gain"] > 0 for r in trials)
        witness = next(r for r in trials if r["output"] == r["n"])
        check = prefix_certificate(dict(witness, prefix_batch=None), histogram)
        summary["groups"][scope] = dict(outputs=dict(sorted(outputs.items())), strict_gains=hits,
            median=median(r["output"] for r in trials), first_ten=[r["output"] for r in trials[:10]],
            checked_trial=witness["trial"], checked_seed=witness["seed"], interval_certificate=check)
    save_csv(ROOT / "shuffle_rerun.csv", rows)
    save_json(ROOT / "shuffle_rerun_summary.json", summary)
    print(json.dumps({s: v["outputs"] for s, v in summary["groups"].items()}))


if __name__ == "__main__":
    main()
