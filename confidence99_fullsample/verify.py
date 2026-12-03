"""Independent finite arithmetic checks for the calibration and the two winners."""
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from itertools import product
import csv
import json
from math import comb, factorial
import sys

import numpy as np
from flint import arb, ctx

from experiment import evaluate, events, ordered_sample, replay_sequence, seed_for
from inputs import OSST, ROOT, inventory, save_json
from occupancy import conditional_pvalue, support_lower_bound

sys.path.insert(0, str(OSST))
from paper_reference import reference_weights


def compositions(total, bins):
    if bins == 1:
        yield (total,)
        return
    for first in range(total + 1):
        for rest in compositions(total - first, bins - 1):
            yield (first, *rest)


def exact_null_checks():
    # Enumerate labelled multinomials, including the actual probabilities of
    # conditioning on every heavy-species identity and its count.
    conditional_tails = 0
    calibration_cases = 0
    levels = (Fraction(1, 100), Fraction(1, 5), Fraction(1, 2))
    worst = {str(level): Fraction(0) for level in levels}
    for weights in ((1, 1, 1), (1, 2, 6), (1, 1, 1, 1), (1, 2, 3, 7),
                    (1, 1, 1, 1, 1), (1, 1, 3, 5, 9),
                    (1,)*8, (1, 1, 1, 2, 2, 3, 5, 7)):
        s = len(weights)
        for m in range(1, 11):
            strata = defaultdict(Counter)
            for h in compositions(m, s):
                denom = 1
                power = 1
                for count, w in zip(h, weights):
                    denom *= factorial(count)
                    power *= w**count
                key = tuple((i, c) for i, c in enumerate(h) if c >= 3)
                strata[key][h.count(2)] += (factorial(m) // denom) * power
            total = sum(weights)**m
            assert sum(sum(v.values()) for v in strata.values()) == total
            rejected = Counter()
            for high, masses in strata.items():
                rare_total = m - sum(v for _, v in high)
                norm = sum(masses.values())
                cdf = 0
                for b in sorted(masses):
                    cdf += masses[b]
                    f1 = rare_total - 2 * b
                    d = f1 + b + len(high)
                    p = conditional_pvalue(f1, b, s - d)
                    if len(set(weights)) == 1:
                        assert Fraction(cdf, norm) == p
                    assert Fraction(cdf, norm) <= p
                    for level in levels:
                        rejected[level] += masses[b] * int(support_lower_bound(d, f1, b, level) > s)
                    conditional_tails += 1
            for level in levels:
                error = Fraction(rejected[level], total)
                assert error <= level
                worst[str(level)] = max(worst[str(level)], error)
                calibration_cases += 1
    # Independently compute the p-value via the adjacent-mass recurrence and
    # check monotonicity in the hypothesized support, including all edge cases.
    cells = 0
    for f1, f2 in product(range(50), range(40)):
        previous = Fraction(0)
        for extra in range(10):
            t, v = f1 + 2*f2, f1 + f2 + extra
            low = max(0, t-v)
            mass = below = norm = Fraction(1)
            for b in range(low, t//2):
                mass *= Fraction((t-2*b)*(t-2*b-1), 2*(v-t+b+1)*(b+1))
                norm += mass
                if b+1 <= f2:
                    below += mass
            p = conditional_pvalue(f1, f2, extra)
            assert previous <= p == below / norm
            previous = p
            cells += 1
    assert 0 < worst["1/100"] <= Fraction(1,100)
    return dict(conditional_tail_exact_comparisons=conditional_tails,
                exact_unconditional_calibrations=calibration_cases, recurrence_cells=cells,
                maximum_unconditional_error_by_level={k: float(v) for k, v in worst.items()})


def fixed_median_control(histogram):
    # A separate paper-only, pointwise diagnostic for this one configuration.
    # All blocks use the same epsilon. The final floor sees the full sample.
    n, c0, blocks = 604, 72, 47
    seed = seed_for("workbook_2013", "paper-median", 0)
    seq = ordered_sample(histogram, seed)
    b = len(seq)//blocks
    estimates = [evaluate(events(x), n, c0, "lifted") for x in seq[:blocks*b].reshape(blocks,b)]
    assert all(row is not None for row in estimates)
    q, z = 16299, 49000
    failure = Fraction(sum(comb(blocks,j)*q**j*(z-q)**(blocks-j)
                           for j in range(blocks//2+1,blocks+1)), z**blocks)
    assert failure < Fraction(1,100)
    median = int(np.median([row["output"] for row in estimates]))
    return dict(seed=seed, n=n, C0=c0, blocks=blocks, per_block=b, epsilon=estimates[0]["epsilon"],
                remainder_seen_by_full_count=len(seq)-blocks*b,
                minimum_block_output=min(row["output"] for row in estimates),
                maximum_block_output=max(row["output"] for row in estimates),
                median=median, reported=min(n,max(len(histogram),median)), pointwise_failure_upper=float(failure))


def prefix_certificate(winner, histogram):
    """Bracket both sides of the quantile using explicit Chebyshev polynomials."""
    sequence = replay_sequence(histogram, winner)
    n, c0, m = winner["n"], winner["C0"], len(sequence)
    with ctx.workprec(384):
        length = 1 + arb(n).log()
        epsilon = arb(c0) * n / ((arb(m) - arb("0.5")) * length)
        assert epsilon > 0 and epsilon < 1
        assert (c0 * arb(n) / (epsilon * length)).ceil().unique_fmpz() == m
        assert 90 * arb(n + 1) / (1 + arb(n + 1).log()) > m * epsilon
        assert n == winner["N"]
        c = arb("69.006275")
        mu = c * n / (epsilon * length)
        jmax = int(((256 * length**2 / c).log() / arb(2).log()).floor().unique_fmpz())
        degrees = [int(((512/(c*2**j)).sqrt() * (j+3)*arb(2).log()*length).ceil().unique_fmpz())
                   for j in range(jmax+1)]
        kmax = max(degrees)
        # Independent occurrence-rank construction in chronological order.
        counts = np.zeros(len(histogram), dtype=np.int64)
        times, ranks = [], []
        for time, label in enumerate(sequence, 1):
            counts[label] += 1
            r = int(counts[label])
            if r <= kmax + 1:
                times.append(time)
                ranks.append(r)
        assert list(counts) == [histogram[s] for s in sorted(histogram)]
        ranks = np.array(ranks)
        seen = np.cumsum(ranks == 1)
        frequencies = np.column_stack([np.cumsum((ranks == r).astype(int) - (ranks == r+1).astype(int))
                                       for r in range(1, kmax+1)])
        assert np.all(frequencies >= 0) and np.all(frequencies.sum(axis=1) <= seen)
        low, high = seen.copy(), seen.copy()
        unit = 2**32
        for j, k in enumerate(degrees):
            h = reference_weights(c * 2**j / (8*length), 64*length, k)
            lo = np.array([int(((v-1).lower()*unit).floor().unique_fmpz()) for v in h[1:]], dtype=np.int64)
            hi = np.array([int(((v-1).upper()*unit).ceil().unique_fmpz()) for v in h[1:]], dtype=np.int64)
            den = 2**(j+2)
            magnitude = max(int(np.abs(lo).max()), int(np.abs(hi).max()))
            assert den*len(histogram)*(unit+magnitude)+n*unit < 2**62
            for co, limit in [(lo, low), (hi, high)]:
                z = unit * seen + frequencies[:, :k] @ co
                ceilings = -((n*unit - den*z) // ((den+1)*unit))
                np.maximum(limit, ceilings, out=limit)
        low = np.r_[1, np.clip(low, 1, n+1)]
        high = np.r_[1, np.clip(high, 1, n+1)]
        starts, ends = np.r_[0, times], np.r_[np.array(times)-1, m]

        @lru_cache(None)
        def cdf(t):
            return arb(0) if t < 0 else mu.gamma_upper(t+1, regularized=1)

        def cumulative(codes, z):
            if z < 1:
                return arb(0)
            total = 1 - cdf(m)
            selected = np.flatnonzero(codes <= z)
            if len(selected):
                cuts = np.r_[0, np.flatnonzero(np.diff(selected) > 1) + 1, len(selected)]
                for a, b in zip(cuts[:-1], cuts[1:]):
                    total += cdf(int(ends[selected[b-1]])) - cdf(int(starts[selected[a]]) - 1)
            return total

        q = winner["Q"]
        below, at = cumulative(low, q-1), cumulative(high, q)
        assert below < arb(1)/50 and at >= arb(1)/50
        assert min(n, max(len(histogram), q)) == winner["output"] == n
        return dict(Q=q, cap=n, output=n, C0=c0, N=n, epsilon=epsilon.str(20),
                    prefix_segments=len(low), cdf_Q_minus_1_upper=below.upper().str(24),
                    cdf_Q_lower=at.lower().str(24), precision_bits=384,
                    two_quantile_candidates_coincide=True)


def main():
    results = json.loads((ROOT / "results.json").read_text())["groups"]
    data, _ = inventory()
    audit = {"exact_null": exact_null_checks()}
    audit["winners"] = {name: prefix_certificate(row["winner"], data[name]) for name,row in results.items()}
    audit["paper_median_workbook"] = fixed_median_control(data["workbook_2013"])
    with (ROOT / "order_sensitivity.csv").open() as stream:
        trials = list(csv.DictReader(stream))
    audit["fresh_order_witnesses"] = {}
    for name, row in results.items():
        freq = Counter(data[name].values())
        alpha = Fraction(row["alpha"])
        d, l = len(data[name]), row["certified_cap"]
        assert conditional_pvalue(freq[1], freq[2], l-1-d) <= alpha < conditional_pvalue(freq[1], freq[2], l-d)
        assert d < row["winner"]["output"] <= l
        match = next(t for t in trials if t["scope"] == name and int(t["output"]) == row["winner"]["output"])
        alt = dict(row["winner"], seed=int(match["seed"]), Q=int(match["Q"]), prefix_batch=None, prefix_row=None)
        audit["fresh_order_witnesses"][name] = dict(seed=alt["seed"], **prefix_certificate(alt, data[name]))
    save_json(ROOT / "verification.json", audit)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
