"""Toy simulation: can 1 rerun per token, with a known propensity, find fork tokens?

Each row is 1 token position. x stands in for the hidden state at that position.
A position is a fork when swapping its chosen token for an alternative drops the
chance of a right answer from 70% to 20% (effect tau = -0.5). 5% of positions are forks.

Methods compared at the same rerun budget (B reruns):
  entropy      rank positions by token entropy, 0 reruns
  exhaustive   Forking Paths style, 30 forced reruns with the chosen token plus 30 with
               the alternative at each scanned position, so only B / 60 positions get scanned
               (scan the highest entropy positions first)
  pooled_nat   1 natural rerun per position, the alternative is picked with the model's own
               probability (known propensity), effect learned across positions with an R-learner
  pooled_50    same, but the rerun forces the alternative half the time (propensity 0.5 by design)
"""

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

N, D, FORK_SHARE, BASE, TAU = 20_000, 8, 0.05, 0.7, -0.5


def make_world(rho, rng):
    x = rng.normal(size=(N, D))
    w = np.zeros(D)
    w[:3] = [1.0, -0.8, 0.6]
    signal = x @ w
    fork = signal > np.quantile(signal, 1 - FORK_SHARE)
    tau = TAU * fork
    z = (signal - signal.mean()) / signal.std()
    # chance that the model itself picks the alternative token; rho links doubt to forks
    p_alt = 1 / (1 + np.exp(-(-1.5 + rho * z + 1.0 * rng.normal(size=N))))
    entropy = -(p_alt * np.log(p_alt) + (1 - p_alt) * np.log(1 - p_alt))
    return x, fork, tau, p_alt, entropy


def rerun(tau, d, rng):
    return rng.binomial(1, BASE + tau * d)


def r_learner(x, d, y, e, rng):
    m = np.zeros(N)
    for tr, te in KFold(5, shuffle=True, random_state=int(rng.integers(1e9))).split(x):
        g = GradientBoostingRegressor(n_estimators=150, max_depth=3)
        m[te] = g.fit(x[tr], y[tr]).predict(x[te])
    res_d = d - e
    target = (y - m) / res_d
    g = GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8)
    g.fit(x, target, sample_weight=res_d ** 2)
    return g.predict(x)


def evaluate(score, fork):
    top = np.argsort(-score)[: int(FORK_SHARE * N)]
    return roc_auc_score(fork, score), fork[top].mean()


def run(rho, seed, budget=N):
    rng = np.random.default_rng(seed)
    x, fork, tau, p_alt, entropy = make_world(rho, rng)
    out = {"entropy": evaluate(entropy, fork)}

    n_scan = budget // 60
    scan = np.argsort(-entropy)[:n_scan]
    score = rng.uniform(0, 1e-6, size=N)
    for i in scan:
        keep = rng.binomial(30, BASE) / 30
        swap = rng.binomial(30, BASE + tau[i]) / 30
        score[i] = 1 + (keep - swap)
    out["exhaustive"] = evaluate(score, fork)

    d = rng.binomial(1, p_alt)
    out["pooled_nat"] = evaluate(-r_learner(x, d, rerun(tau, d, rng), p_alt, rng), fork)
    d = rng.binomial(1, 0.5, size=N)
    out["pooled_50"] = evaluate(-r_learner(x, d, rerun(tau, d, rng), np.full(N, 0.5), rng), fork)
    return out


if __name__ == "__main__":
    for rho in [0.0, 1.0]:
        rows = [run(rho, s) for s in range(5)]
        print(f"\nrho={rho} (link between token doubt and forks), budget={N} reruns, 5 seeds")
        for k in rows[0]:
            auc = np.mean([r[k][0] for r in rows])
            hit = np.mean([r[k][1] for r in rows])
            print(f"  {k:11s} AUC {auc:.3f}   share of top 5% that are real forks {hit:.1%}")
