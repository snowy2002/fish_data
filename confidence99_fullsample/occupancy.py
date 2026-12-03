"""An exact lower confidence bound for support under fixed-size iid sampling.

Condition on the identities and counts of all labels appearing at least three
times. Under a hypothesized total support, the remaining labels have counts
0, 1 or 2 and a fixed sum. See report.html for the conditional ordering proof.
"""
from fractions import Fraction
from functools import lru_cache
from math import comb


@lru_cache(maxsize=8192)
def conditional_pvalue(singletons, doubletons, extra):
    """Left tail for observed doubletons at support D + extra, as a rational."""
    if min(singletons, doubletons, extra) < 0:
        raise ValueError("Counts and extra support must be nonnegative")
    total = singletons + 2 * doubletons
    labels = singletons + doubletons + extra
    low = max(0, total - labels)
    high = total // 2
    numerator = denominator = 0
    for pairs in range(low, high + 1):
        ones = total - 2 * pairs
        # The common factor 2^high makes every conditional weight an integer.
        weight = (comb(labels, pairs) * comb(labels - pairs, ones)) << (high - pairs)
        denominator += weight
        if pairs <= doubletons:
            numerator += weight
    return Fraction(numerator, denominator)


def support_lower_bound(observed, singletons, doubletons, alpha):
    if not 0 < alpha < 1 or observed < singletons + doubletons:
        raise ValueError("Invalid level or observed richness")
    # Return the first non-rejected support. All smaller supports are excluded.
    low, high = -1, 0
    while conditional_pvalue(singletons, doubletons, high) <= alpha:
        low, high = high, 2 * high + 1
    while high - low > 1:
        mid = (low + high) // 2
        if conditional_pvalue(singletons, doubletons, mid) <= alpha:
            low = mid
        else:
            high = mid
    return observed + high
