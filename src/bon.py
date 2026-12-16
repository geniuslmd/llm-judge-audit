# -*- coding: utf-8 -*-
"""Exact best-of-n expectations over a finite candidate pool.

The judge gives integer scores, so many candidates share the top score.
Earlier analyses broke ties by lowest sample index, which makes the
result depend on an arbitrary ordering. Here the selection rule is
"argmax judge score, ties broken uniformly at random", and every
quantity is the exact expectation over (a) the random size-n subset
drawn without replacement from the task's pool and (b) the tie-break.

For a pool of N candidates and a score level v, let N_le(v) be the
number of candidates scoring <= v. Then

    P(max of subset == v) = [C(N_le(v), n) - C(N_lt(v), n)] / C(N, n)

and, given the maximum is v, every candidate at level v is equally
likely to be picked (by symmetry). So each candidate i is selected
with probability P(max == s_i) / N_{s_i}, and

    E[f(selected)] = sum_v P(max == v) * mean_{i: s_i == v} f(i).

The realised KL of the best-of-n selection distribution against the
uniform base distribution over the same pool is

    KL = sum_v P(max == v) * log( P(max == v) * N / N_v ),

which is at most -log(N_top / N), where N_top is the number of
candidates at the pool's top score. The analytic value log(n) - (n-1)/n
(Gao et al. 2022) assumes distinct scores drawn from a continuous
distribution. With distinct scores in a finite pool the exact value is
close to it (slightly above when n is a large share of N); when many
candidates tie at the top, the exact value is much lower, and that is
the case for the integer 1-10 judge used here.
"""
import math
from collections import defaultdict


def _levels(scores):
    """Sorted distinct score levels with their candidate indices."""
    by_level = defaultdict(list)
    for i, s in enumerate(scores):
        by_level[s].append(i)
    return sorted(by_level.items())


def max_level_probs(scores, n):
    """{level: P(max of a uniform size-n subset == level)}."""
    total = len(scores)
    if n < 1 or n > total:
        raise ValueError(f"n={n} outside 1..{total}")
    denom = math.comb(total, n)
    probs = {}
    below = 0
    for level, idx in _levels(scores):
        upto = below + len(idx)
        probs[level] = (math.comb(upto, n) - math.comb(below, n)) / denom
        below = upto
    return probs


def selection_probs(scores, n):
    """Per-candidate probability of being selected by tie-averaged
    best-of-n. Sums to 1."""
    out = [0.0] * len(scores)
    level_p = max_level_probs(scores, n)
    for level, idx in _levels(scores):
        share = level_p[level] / len(idx)
        for i in idx:
            out[i] = share
    return out


def expected_value(scores, values, n):
    """Exact E[values[selected]] under tie-averaged best-of-n."""
    probs = selection_probs(scores, n)
    return sum(p * v for p, v in zip(probs, values))


def realised_kl(scores, n):
    """KL(best-of-n selection || uniform over the pool), in nats."""
    total = len(scores)
    kl = 0.0
    for p in selection_probs(scores, n):
        if p > 0:
            kl += p * math.log(p * total)
    return kl


def analytic_kl(n):
    """Gao et al. (2022) KL for best-of-n with distinct rewards."""
    if n <= 1:
        return 0.0
    return math.log(n) - (n - 1) / n


def top_fraction(scores):
    """Share of the pool at the maximum score level."""
    top = max(scores)
    return sum(1 for s in scores if s == top) / len(scores)
