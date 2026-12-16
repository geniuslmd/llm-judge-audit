# -*- coding: utf-8 -*-
"""Small statistics helpers: bootstrap CI, McNemar, AUC, logistic regression.

Pure python + numpy (numpy only for logistic regression).
"""
import math
import random


def bootstrap_ci(values, n_boot=2000, seed=20261211, alpha=0.05):
    """Percentile bootstrap CI for the mean of 0/1 (or numeric) values."""
    vals = [float(v) for v in values]
    n = len(vals)
    if n == 0:
        return (None, None, None)
    mean = sum(vals) / n
    if n == 1:
        return (mean, mean, mean)
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        boots.append(sum(vals[rng.randrange(n)] for _ in range(n)) / n)
    boots.sort()
    lo = boots[int(alpha / 2 * n_boot)]
    hi = boots[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return (mean, lo, hi)


def mcnemar(b, c):
    """Exact two-sided McNemar test. b/c = discordant pair counts."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # binomial tail with p=0.5
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2 * tail)


def auc(scores, labels):
    """Rank-based AUC. labels 0/1, higher score should mean label 1."""
    pairs = sorted(zip(scores, labels))
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    # rank with tie averaging
    ranks = {}
    i = 0
    sorted_scores = [s for s, _ in pairs]
    rank_of = [0.0] * len(pairs)
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        avg_rank = (i + j) / 2 + 1
        for k in range(i, j + 1):
            rank_of[k] = avg_rank
        i = j + 1
    rank_sum_pos = sum(r for r, (_, lab) in zip(rank_of, pairs) if lab == 1)
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def logistic_regression(X, y, lr=0.1, epochs=2000, l2=1e-4):
    """Plain gradient-descent logistic regression (numpy). Returns (w, b)."""
    import numpy as np
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-9
    Xs = (X - mu) / sd
    w = np.zeros(X.shape[1])
    b = 0.0
    n = len(y)
    for _ in range(epochs):
        z = Xs @ w + b
        p = 1 / (1 + np.exp(-z))
        grad_w = Xs.T @ (p - y) / n + l2 * w
        grad_b = (p - y).mean()
        w -= lr * grad_w
        b -= lr * grad_b
    return w, b, mu, sd


def predict_proba(model, X):
    import numpy as np
    w, b, mu, sd = model
    Xs = (np.asarray(X, dtype=float) - mu) / sd
    return 1 / (1 + np.exp(-(Xs @ w + b)))
