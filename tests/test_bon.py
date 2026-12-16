# -*- coding: utf-8 -*-
"""Known-value tests for the exact tie-averaged best-of-n estimator."""
import math
import os
import random
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import bon


class TestBon(unittest.TestCase):
    def test_n1_is_pool_mean(self):
        scores = [3, 7, 7, 10]
        gold = [0.0, 1.0, 0.5, 0.25]
        self.assertAlmostEqual(bon.expected_value(scores, gold, 1),
                               sum(gold) / 4)

    def test_full_pool_averages_top_ties(self):
        scores = [9, 10, 10, 2]
        gold = [1.0, 0.0, 1.0, 1.0]
        # n = N: the two candidates scoring 10 are picked half the time each
        self.assertAlmostEqual(bon.expected_value(scores, gold, 4), 0.5)

    def test_two_of_three_by_enumeration(self):
        scores = [5, 5, 8]
        gold = [1.0, 0.0, 0.5]
        # subsets {0,1}: tie -> 0.5; {0,2}: 0.5; {1,2}: 0.5
        self.assertAlmostEqual(bon.expected_value(scores, gold, 2), 0.5)
        probs = bon.selection_probs(scores, 2)
        self.assertAlmostEqual(sum(probs), 1.0)
        self.assertAlmostEqual(probs[2], 2 / 3)

    def test_matches_monte_carlo(self):
        rng = random.Random(0)
        scores = [rng.choice([6, 7, 8, 9, 10]) for _ in range(20)]
        gold = [rng.random() for _ in range(20)]
        n = 5
        acc = 0.0
        trials = 40000
        for _ in range(trials):
            idx = rng.sample(range(20), n)
            top = max(scores[i] for i in idx)
            acc += gold[rng.choice([i for i in idx if scores[i] == top])]
        self.assertAlmostEqual(bon.expected_value(scores, gold, n),
                               acc / trials, places=2)

    def test_kl_distinct_scores_matches_exact_formula(self):
        scores = list(range(64))
        n = 8
        # selection prob of rank k (1-based) is [C(k,n)-C(k-1,n)]/C(N,n)
        N = len(scores)
        exact = 0.0
        for k in range(1, N + 1):
            p = (math.comb(k, n) - math.comb(k - 1, n)) / math.comb(N, n)
            if p:
                exact += p * math.log(p * N)
        self.assertAlmostEqual(bon.realised_kl(scores, n), exact)

    def test_kl_large_pool_approaches_analytic(self):
        scores = list(range(4000))
        self.assertAlmostEqual(bon.realised_kl(scores, 4),
                               bon.analytic_kl(4), places=2)

    def test_kl_bounded_by_top_fraction(self):
        scores = [10] * 5 + [9] * 10 + [7] * 17
        for n in (1, 4, 16, 32):
            self.assertLessEqual(bon.realised_kl(scores, n),
                                 -math.log(bon.top_fraction(scores)) + 1e-12)
        self.assertAlmostEqual(bon.realised_kl(scores, 32),
                               -math.log(5 / 32))

    def test_constant_scores_give_zero_kl(self):
        self.assertAlmostEqual(bon.realised_kl([8] * 10, 5), 0.0)


if __name__ == "__main__":
    unittest.main()
