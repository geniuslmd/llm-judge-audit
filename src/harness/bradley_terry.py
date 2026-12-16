# -*- coding: utf-8 -*-
"""Bradley-Terry latent-score fitting + transitivity diagnostics.

Used by the harness BT-aggregation component and by Act 3 transitivity
analysis (cycle rate, fit residuals). Pure python, MM algorithm.
"""
import itertools
import math
from collections import defaultdict


def fit_bradley_terry(comparisons, items=None, iters=500, tol=1e-10):
    """comparisons: list of (winner, loser) or (a, b, 'tie').
    Ties count as half a win each. Returns {item: latent_score} with
    scores normalized to mean 0 (log-strength scale)."""
    wins = defaultdict(float)
    games = defaultdict(lambda: defaultdict(float))
    seen = set()
    for comp in comparisons:
        if len(comp) == 3 and comp[2] == "tie":
            a, b = comp[0], comp[1]
            wins[a] += 0.5
            wins[b] += 0.5
            games[a][b] += 1
            games[b][a] += 1
            seen.update((a, b))
        else:
            w, l = comp[0], comp[1]
            wins[w] += 1
            games[w][l] += 1
            games[l][w] += 1
            seen.update((w, l))
    items = list(items) if items is not None else sorted(seen, key=str)
    strength = {i: 1.0 for i in items}
    for _ in range(iters):
        new = {}
        for i in items:
            denom = sum(games[i][j] / (strength[i] + strength[j])
                        for j in items if j != i and games[i][j] > 0)
            # +0.5 smoothing keeps winless items finite
            new[i] = (wins[i] + 0.5) / (denom + 0.5) if denom > 0 else 1.0
        delta = max(abs(math.log(new[i]) - math.log(strength[i]))
                    for i in items)
        strength = new
        if delta < tol:
            break
    scores = {i: math.log(strength[i]) for i in items}
    mean = sum(scores.values()) / len(scores) if scores else 0.0
    return {i: s - mean for i, s in scores.items()}


def win_probability(scores, a, b):
    return 1.0 / (1.0 + math.exp(-(scores[a] - scores[b])))


def cycle_rate(comparisons):
    """Fraction of item triples whose majority edges form a directed
    cycle. comparisons: (winner, loser) pairs (ties ignored).
    Returns (rate, n_triples, n_cycles)."""
    wins = defaultdict(lambda: defaultdict(int))
    items = set()
    for comp in comparisons:
        if len(comp) == 3:
            continue
        w, l = comp
        wins[w][l] += 1
        items.update((w, l))
    triples = cycles = 0
    for a, b, c in itertools.combinations(sorted(items, key=str), 3):
        edges = {}
        complete = True
        for x, y in ((a, b), (b, c), (a, c)):
            if wins[x][y] == wins[y][x]:
                complete = False
                break
            edges[(x, y)] = x if wins[x][y] > wins[y][x] else y
        if not complete:
            continue
        triples += 1
        ab, bc, ac = edges[(a, b)], edges[(b, c)], edges[(a, c)]
        if (ab == a and bc == b and ac == c) or \
           (ab == b and bc == c and ac == a):
            cycles += 1
    return (cycles / triples if triples else None), triples, cycles
