"""H uses search only. Compare sampled menus with independent maximum integrals."""
from functools import lru_cache
import numpy as np
from scipy.special import ndtr, roots_legendre
from scipy.stats import binom, hypergeom

from .core import streams, track, verify

NODE, WEIGHT = roots_legendre(240)
X = 10*NODE


@lru_cache(None)
def expected_best(k, j):
    # Integral of the upper tail minus the reflected lower tail.
    cdf = ndtr(X-1)**j * ndtr(X)**(k-j)
    return float(10 * (WEIGHT @ ((X > 0)-cdf)))


@lru_cache(None)
def theory(m, k, rho, rule, history=0):
    q = m//8
    full = expected_best(m, q)
    if k == m or rule == "full":
        return 1.
    def mixed(pool, n):
        return sum(hypergeom.pmf(j, pool, q, n)*expected_best(k, j)
                   for j in range(max(0, n+q-pool), min(q, n)+1))
    if rule == "even" or (rule == "habit" and not history):
        return mixed(m, k)/full
    channel = (rho*expected_best(k, min(q, k)) + (1-rho)*mixed(m-q, max(0, k-q)))/full
    if rule == "channel":
        return channel
    avoid = (rho*expected_best(k, 0) + (1-rho)*mixed(m-q, k))/full
    good = np.arange(history+1)
    diff = (good-(history-good)/7)/history
    sd = np.sqrt((1/q+1/(7*q))/history)
    follow = binom.pmf(good, history, rho) @ ndtr(diff/sd)
    return follow*channel + (1-follow)*avoid


def menus(rng, m, rho, n):
    good = np.where(rng.random(n) < rho, 0, rng.integers(1, 8, n))
    values = rng.normal(size=(n, 8, m//8))
    values[np.arange(n), good] += 1.
    return values.reshape(n, m)


def run():
    verify("one_ordinary", expected_best(1, 0), 0.)
    verify("one_good", expected_best(1, 1), 1.)
    verify("two_ordinary", expected_best(2, 0), 1/np.sqrt(np.pi))
    rows, below = [], []
    checks = {"H1": [], "H2": [], "H3": []}
    for m in (64, 256):
        q = m//8
        for rho in (.9, .5, .125, 0.):
            samples = {k: [] for k in (6, 12, 24, m)}
            for rng in streams("H", f"{m}-{rho}"):
                prior = menus(rng, m, rho, 5*200).reshape(5, 200, m)
                follow = []
                for t in (20, 200):
                    x = prior[:, :t, :]
                    follow.append(np.repeat(x[:, :, :q].mean((1, 2)) > x[:, :, q:].mean((1, 2)), 200))
                v = menus(rng, m, rho, 1000)
                order = rng.permuted(np.tile(np.arange(m), (1000, 1)), axis=1)
                random = np.take_along_axis(v, order, axis=1)
                own = random[order < q].reshape(1000, q)
                rest = random[order >= q].reshape(1000, m-q)
                full = v.max(axis=1)
                track(follow[0], follow[1], full)
                for k in samples:
                    even = random[:, :k].max(axis=1)
                    channel = np.concatenate((own, rest), axis=1)[:, :k].max(axis=1)
                    avoid = full if k == m else rest[:, :k].max(axis=1)
                    outcomes = np.stack([even, channel, even, *[np.where(y, channel, avoid) for y in follow], full])
                    verify("untrained_habit", outcomes[2], outcomes[0], 0)
                    if k == m:
                        verify("full_search", outcomes, full, 0)
                    assert (outcomes <= full).all()
                    track(outcomes)
                    samples[k].append(outcomes.mean(axis=1))
            for k, measurements in samples.items():
                a = np.stack(measurements)
                means = a.mean(axis=0)
                ratios = means/means[-1]
                spread = (a / a[:, -1:]).std(axis=0, ddof=1)
                row = dict(M=m, K=k, rho=rho)
                for i, (rule, history) in enumerate([("even", 0), ("channel", 0), ("habit", 0),
                                                      ("habit", 20), ("habit", 200), ("full", 0)]):
                    exact = theory(m, k, rho, rule, history)
                    verify("maximum_integral" if rule != "habit" else "history_mixture",
                           ratios[i], exact, .025 if rule != "habit" else .06)
                    row[rule + (str(history) if rule == "habit" else "")] = dict(
                        mean=ratios[i], sd=spread[i], exact=exact)
                rows.append(row)
                if ratios[1] < ratios[0]:
                    below.append([m, k, rho])
                if rho == .9 and k == 6:
                    checks["H1"].append(ratios[1] > ratios[0])
                if rho == 0 and k < m:
                    checks["H2"].append(ratios[1] < ratios[0])
                if k == m:
                    checks["H2"].append(bool((ratios == 1).all()))
                if rho == .9:
                    checks["H3"].append(abs(ratios[4]-ratios[1]) <= .02)
                if rho == 0:
                    checks["H3"].append(ratios[4] >= ratios[0]-.02)
    return dict(rows=rows, below=below, registrations={k: all(v) for k, v in checks.items()})
