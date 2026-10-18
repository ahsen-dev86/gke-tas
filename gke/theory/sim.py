"""Member C, T1: the motivating model as a simulation (CPU only).

Concept counts n_c ~ Zipf. Each generation, a concept with n mentions survives a recaption with
probability n / (n + k) (soft tail cut). A concept is learned to accuracy a(n) = 0 below m, else
min(1, gamma * log(n/m) + a0). Retention rules spend a budget B = rho * N of original captions:
  random    every caption kept with probability rho
  targeted  up to cap originals per lost, learnable concept, rarest first
Conditions that break the simple proposition, each switchable:
  multi     images carry several concepts (retention is per image, not per concept)
  shared    concepts share visual features: learning one gives partial credit to its neighbours
  m_var     the floor m differs between concepts (lognormal around m)
  noisy     the builder's m_hat and "lost" labels are wrong 20% of the time
Output: analysis/sim.csv (one row per setting x rule) and a summary in the ledger.

TODO (member C): the "multi" condition is only a placeholder. Halving the image count while doubling the
mentions per kept image cancels out, so it currently gives the same numbers as "base". A real version must
model which other concepts ride along on each kept image (often common ones, which wastes targeted budget).
"""
import itertools

import numpy as np
import pandas as pd

from gke import ledger
from gke.log import log


def _acc(n, m, gamma=0.15, a0=0.3):
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.where(n >= m, np.minimum(1.0, a0 + gamma * np.log(np.maximum(n, 1) / m)), 0.0)
    return a


def simulate(n_concepts, zipf, m, rho, soft_k, gens, cap_mult, cond, rng):
    n = np.maximum(1, (rng.zipf(1 + zipf, n_concepts)).astype(float))
    n = np.minimum(n, 1e5)
    m_c = np.maximum(1, rng.lognormal(np.log(m), 0.5, n_concepts)) if cond == "m_var" else np.full(n_concepts, m)
    # soft tail cut over generations: AI captions keep a concept mention with prob n/(n+k), compounding
    surv = n.copy()
    for _ in range(gens):
        surv = rng.binomial(surv.astype(int), surv / (surv + soft_k)).astype(float)
    N = n.sum() / (2.0 if cond == "multi" else 1.0)  # images; multi = 2 concepts per image on average
    B = rho * N
    lost = surv < m_c
    learnable = n >= m_c
    m_hat = m * (rng.choice([0.5, 2.0], n_concepts) if cond == "noisy" else np.ones(n_concepts))
    lost_seen = lost ^ (rng.random(n_concepts) < (0.2 if cond == "noisy" else 0.0))

    base = _acc(surv, m_c)
    # random retention: each original mention kept w.p. rho (images carry ~2 concepts under multi)
    kept_r = rng.binomial(n.astype(int), rho).astype(float)
    acc_r = np.maximum(base, _acc(surv + kept_r, m_c))
    # targeted: rarest lost learnable concepts first, up to cap per concept
    cap = np.maximum(1, cap_mult * m_hat)
    elig = np.where(lost_seen & (n >= m_hat))[0]
    elig = elig[np.argsort(n[elig])]
    kept_t = np.zeros(n_concepts)
    budget = B * (2.0 if cond == "multi" else 1.0)  # one kept image covers ~2 concept mentions
    for c in elig:
        take = min(cap[c], n[c], budget)
        if take <= 0:
            break
        kept_t[c] = take
        budget -= take
    if budget > 0:  # leftover filled at random
        kept_t += rng.binomial(n.astype(int), min(1.0, budget / n.sum())).astype(float)
    acc_t = np.maximum(base, _acc(surv + kept_t, m_c))
    if cond == "shared":  # neighbours (adjacent ranks) share 30% of what each other learned
        acc_r = np.maximum(acc_r, 0.3 * np.roll(acc_r, 1))
        acc_t = np.maximum(acc_t, 0.3 * np.roll(acc_t, 1))
        base = np.maximum(base, 0.3 * np.roll(base, 1))
    full = _acc(n, m_c)
    tail = lost & learnable
    rec = lambda a: float((a[tail] - base[tail]).sum() / max(1e-9, (full[tail] - base[tail]).sum()))
    return {"lost_learnable": int(tail.sum()), "recovered_random": int((acc_r[tail] > 0).sum() - (base[tail] > 0).sum()),
            "recovered_targeted": int((acc_t[tail] > 0).sum() - (base[tail] > 0).sum()),
            "recovery_random": rec(acc_r), "recovery_targeted": rec(acc_t),
            "common_acc_random": float(acc_r[~lost].mean()), "common_acc_targeted": float(acc_t[~lost].mean())}


def run(cfg, store):
    s = cfg.sim
    rows = []
    conds = ["base", "multi", "shared", "m_var", "noisy"]
    for z, m, rho, cond, rep in itertools.product(s.zipf, s.m_values, s.rhos, conds, range(int(s.reps))):
        rng = np.random.default_rng(1000 * rep + 7)
        r = simulate(int(s.n_concepts), float(z), float(m), float(rho), float(s.soft_k), int(s.generations),
                     float(cfg.tas.kappa), cond, rng)
        rows.append({"zipf": z, "m": m, "rho": rho, "condition": cond, "rep": rep, **r})
    df = pd.DataFrame(rows)
    df["advantage"] = df["recovery_targeted"] - df["recovery_random"]
    df.to_csv(store.path("analysis/sim.csv"), index=False)
    store.push("analysis/sim.csv")
    summ = df.groupby(["condition", "rho"])["advantage"].mean().round(3).to_dict()
    ledger.record(store, cfg, "sim", "sim", {"mean_advantage": {f"{k[0]}|rho={k[1]}": v for k, v in summ.items()}})
    log("[c-sim] mean recovery advantage of targeted over random:\n" +
        df.groupby(["condition", "rho"])["advantage"].mean().unstack().round(3).to_string())
    return df
