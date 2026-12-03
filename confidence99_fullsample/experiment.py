"""Run with /home/snowy/OSST/.venv/bin/python experiment.py from any directory."""
from collections import Counter
from fractions import Fraction
import hashlib
import sys

import numpy as np
from flint import arb, ctx

from inputs import DATA, ROOT, SCOPES, inventory, save_csv, save_json
from occupancy import conditional_pvalue, support_lower_bound

sys.path.insert(0, str(DATA / "multi_dataset_20261130"))
from algorithm import c, coeff, evaluate, events

HISTORICAL_SEEDS = {"workbook_2013": 6760232448792706510, "raja3_fish": 237392889746148594}
CONSTANTS = (70, 71, 72, 73, 74, 76, 80, 85, 90)
SEARCH_ORDERS = 192
REPEAT_ORDERS = 100
PREFIX_BATCH = 512
PREFIX_CONSTANTS = (72, 74, 76, 78, 80, 82, 84, 73, 75, 77)
PREFIX_ROUNDS = 120


def seed_for(scope, phase, index):
    value = hashlib.sha256(f"fixed-size-support-99/{scope}/{phase}/{index}".encode()).digest()
    return int.from_bytes(value[:8], "little")


def ordered_sample(histogram, seed):
    counts = np.array([histogram[s] for s in sorted(histogram)], dtype=np.int64)
    sequence = np.repeat(np.arange(len(counts), dtype=np.int32), counts)
    np.random.default_rng(seed).shuffle(sequence)
    return sequence


def prefix_batch(histogram, scope, batch, constant):
    counts = np.array([histogram[s] for s in sorted(histogram)], dtype=np.int64)
    m = int(counts.sum())
    t = round(c*(m-0.5)/constant)
    rng = np.random.default_rng(seed_for(scope, "prefix-counts", batch))
    tail = rng.multivariate_hypergeometric(counts, m-t, size=PREFIX_BATCH, method="marginals")
    return counts, counts-tail


def complete_prefix(counts, prefix, seed):
    rng = np.random.default_rng(seed)
    labels = np.arange(len(counts), dtype=np.int32)
    before = np.repeat(labels, prefix)
    after = np.repeat(labels, counts-prefix)
    rng.shuffle(before)
    rng.shuffle(after)
    return np.concatenate([before, after])


def replay_sequence(histogram, winner):
    batch = winner["prefix_batch"]
    if batch is None:
        return ordered_sample(histogram, winner["seed"])
    counts, prefixes = prefix_batch(histogram, winner["scope"], batch, winner["C0"])
    return complete_prefix(counts, prefixes[winner["prefix_row"]], winner["seed"])


def evaluate_row(ranks, scope, seed, iteration, cap, constant):
    result = evaluate(ranks, cap, constant, "lifted")
    if result is None:
        return None
    return dict(scope=scope, iteration=iteration, seed=seed, m=result["m"], D=result["D"],
                n=cap, C0=constant, epsilon=result["epsilon"], N=result["N"], Q=result["Q"],
                output=result["output"], saturated=result["output"] == cap,
                paper_single_guarantee=result["p_cert_Q"], prefix_batch=None, prefix_row=None)


def refine(scope, histogram, bound, cases):
    # Each multivariate hypergeometric prefix, completed uniformly on both
    # sides, is distributed as a full permutation of the original counts.
    # A central-prefix screen saves full evaluations; only evaluate() can win.
    weights, delta, _, degrees = coeff(bound)
    bins = max(degrees)+2
    table = np.array([[float(w[min(i, len(w)-1)]) for w in weights]
                      for i in range(bins)])
    scans = []
    winner = None
    for batch in range(PREFIX_ROUNDS * len(PREFIX_CONSTANTS)):
        constant = PREFIX_CONSTANTS[batch % len(PREFIX_CONSTANTS)]
        counts, prefixes = prefix_batch(histogram, scope, batch, constant)
        offsets = np.arange(PREFIX_BATCH)[:, None]*bins
        fp = np.bincount((np.minimum(prefixes, bins-1)+offsets).ravel(),
                         minlength=PREFIX_BATCH*bins).reshape(PREFIX_BATCH, bins)
        scores = np.max((fp @ table - bound*delta)/(1+delta), axis=1)
        selected = np.flatnonzero(scores > bound-1)
        evaluated = 0
        for index in selected:
            seed = seed_for(scope, "complete-prefix", batch*PREFIX_BATCH+int(index))
            seq = complete_prefix(counts, prefixes[index], seed)
            row = evaluate_row(events(seq), scope, seed, SEARCH_ORDERS+batch, bound, constant)
            row.update(prefix_batch=batch, prefix_row=int(index))
            assert row["N"] == bound
            cases.append(row)
            evaluated += 1
            if row["saturated"]:
                winner = dict(row)
                break
        scans.append(dict(scope=scope, batch=batch, C0=constant, n=bound, prefixes=PREFIX_BATCH,
                          max_screen_score=float(scores.max()), screened_in=len(selected), evaluated=evaluated))
        if winner:
            break
    return scans, winner


def search(scope, histogram, alpha):
    d = len(histogram)
    frequencies = Counter(histogram.values())
    f1, f2 = frequencies[1], frequencies[2]
    bound = support_lower_bound(d, f1, f2, alpha)
    cases = []
    winner = None
    for it in range(SEARCH_ORDERS):
        seed = HISTORICAL_SEEDS[scope] if it == 0 else seed_for(scope, "search", it)
        sequence = ordered_sample(histogram, seed)
        ranks = events(sequence)
        assert np.count_nonzero(ranks == 1) == d
        # In these two files D itself is feasible and always saturates when n=D.
        for cap in range(d, bound + 1):
            if winner and cap <= winner["output"]:
                continue
            for constant in CONSTANTS:
                row = evaluate_row(ranks, scope, seed, it, cap, constant)
                if row is None:
                    continue
                cases.append(row)
                if row["saturated"] and (winner is None or row["output"] > winner["output"]):
                    winner = dict(row)
        if winner and winner["output"] == bound:
            break
    if winner is None:
        seed = HISTORICAL_SEEDS.get(scope, seed_for(scope, "fallback", 0))
        ranks = events(ordered_sample(histogram, seed))
        winner = evaluate_row(ranks, scope, seed, -1, 1, 70)
        if winner is None:
            raise ValueError(f"Budget for {scope} is too small even for n=1")
        assert winner["saturated"]
        cases.append(winner)
    scans = []
    if winner["output"] < bound:
        scans, improved = refine(scope, histogram, bound, cases)
        if improved:
            winner = improved
    print(scope, "order trials", it + 1, "configurations", len(cases), "winner", winner, flush=True)
    # Diagnostic frequencies on additional orders, with parameters fixed.
    repetitions = []
    for i in range(REPEAT_ORDERS):
        seed = seed_for(scope, "sensitivity", i)
        ranks = events(ordered_sample(histogram, seed))
        repetitions.append(evaluate_row(ranks, scope, seed, i, winner["n"], winner["C0"]))
    order_hist = Counter(r["output"] for r in repetitions)
    info = dict(m=winner["m"], D=d, F1=f1, F2=f2, alpha=str(alpha),
                alpha_decimal=float(alpha), certified_cap=bound, winner=winner,
                p_at_D=float(conditional_pvalue(f1, f2, 0)),
                p_at_bound_minus_one=float(conditional_pvalue(f1, f2, bound - 1 - d)) if bound > d else None,
                p_at_bound=float(conditional_pvalue(f1, f2, bound - d)),
                order_trials=it + 1, search_evaluations=len(cases),
                additional_prefixes_screened=sum(s["prefixes"] for s in scans),
                screened_prefixes_fully_evaluated=sum(s["evaluated"] for s in scans),
                fixed_parameter_order_histogram=dict(sorted(order_hist.items())))
    return info, cases, repetitions, scans


def native_limits(histograms):
    # For either paper version, the internal size N satisfies
    # 69*N/(1+log N) < m whenever epsilon < 1. Enclose all sizes on these files.
    from scipy.stats import binom
    from math import comb
    with ctx.workprec(256):
        mmax = max(sum(h.values()) for h in histograms.values())
        lo, hi = 1, mmax
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if 69 * arb(mid) / (1 + arb(mid).log()) < mmax:
                lo = mid
            else:
                hi = mid
        assert 69 * arb(hi) / (1 + arb(hi).log()) >= mmax
        proof = []
        q0 = Fraction(16299, 49000)
        for i in range(lo.bit_length()):
            start, end = 2**i, min(2**(i + 1) - 1, lo)
            ln_low, ln_high = 1 + arb(start).log(), 1 + arb(end).log()
            j = int(((256 * ln_low**2 / arb("69.006275")).log() / arb(2).log()).floor().unique_fmpz())
            lower_B = Fraction(16 * (4**(j + 1) - 1), 3 * end)
            assert lower_B * Fraction(64, 225) >= Fraction(13, 40) and lower_B > q0
            x = 69 / ln_high
            assert x > 1
            beta = (-max(2, start) * (x - 1 - x.log())).exp()
            assert beta < arb("0.01")
            proof.append(dict(first=start, last=end, B_lower=str(lower_B), beta_upper=beta.str(10)))
        # Any fixed-parameter median using the focal single-run best possible
        # failure certificate (at least 65/196) needs at least 45 odd blocks.
        def tail(k):
            return Fraction(sum(comb(k, j) * 65**j * 131**(k-j)
                                for j in range(k//2 + 1, k+1)), 196**k)
        assert tail(43) > Fraction(1, 100) and tail(45) < Fraction(1, 100)
        fish = histograms["raja3_fish"]
        target = len(fish) + 1
        required = int((70 * arb(target) / (1 + arb(target).log())).floor().unique_fmpz()) + 1
        assert 2 * required > sum(fish.values())
    return dict(max_internal_size_enclosed=lo, dyadic_proof=proof, old_selector="count for every feasible n",
                lifted_nontrivial_certificate_ceiling="131/196", min_fish_block_for_any_gain=required,
                optimistic_fixed_median_k99=45, optimistic_45_failure=float(binom.sf(22, 45, 65/196)))


def main():
    histograms, source = inventory()
    roster = source["roster_before_species_filter"]
    group_counts = {"workbook_2013": roster["region_years"], "raja3_fish": roster["surveys"]}
    protocol = dict(family_error="1/100", families=["individual surveys", "program/ecoregion/year"],
                    allocation="1/200 per family; equal allocation to all metadata frames and both taxonomic scopes",
                    scopes=["all valid binomials", "Actinopterygii only"],
                    search="Use only caps at or below the exact support lower bound and report a saturated cap. "
                           "Every admissible parameter/order choice is protected by that single bound. "
                           "For a general input retain n=1 as fallback when feasible, otherwise abstain.",
                    constants=list(CONSTANTS), search_order_limit=SEARCH_ORDERS,
                    refinement="For an unrealized certified cap, screen exact hypergeometric prefixes "
                               "at the Poisson mean, complete eligible permutations and rerun the full formula.",
                    prefix_batch_size=PREFIX_BATCH, prefix_rounds=PREFIX_ROUNDS,
                    prefix_constants=list(PREFIX_CONSTANTS),
                    diagnostic_order_count=REPEAT_ORDERS, seed_method="archived example, then SHA-256 derived PCG64",
                    epsilon_rule="C0*n/((m-1/2)*(1+ln(n)))",
                    model="Fixed sampling frames and sizes; within each scope sightings iid from one distribution. "
                          "Dependence between overlapping frames is allowed. Design is retrospective.")
    save_json(ROOT / "protocol.json", protocol)
    results = {}
    all_rows, repeats, all_scans = [], [], []
    for scope in SCOPES:
        alpha = Fraction(1, 400 * group_counts[scope])
        result, rows, sensitivity, scans = search(scope, histograms[scope], alpha)
        results[scope] = result
        all_rows.extend(rows)
        repeats.extend(sensitivity)
        all_scans.extend(scans)
    save_csv(ROOT / "search.csv", all_rows)
    save_csv(ROOT / "order_sensitivity.csv", repeats)
    if all_scans:
        save_csv(ROOT / "prefix_screen.csv", all_scans)
    save_json(ROOT / "results.json", {"groups": results, "native_limits": native_limits(histograms)})


if __name__ == "__main__":
    main()
