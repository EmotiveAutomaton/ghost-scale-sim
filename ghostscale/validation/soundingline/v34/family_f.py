"""F. Match every candidate to the observed prefix, including the two learners."""
from functools import lru_cache
from itertools import combinations
from math import comb

import numpy as np
from scipy.special import gammaln
from .core import AGENTS, BONUS, IX, N, choose, empty_checks, random, stat, track, verify
from .learn import childhood_inputs, control_tables, histories, learner, policies, update

AT = (1, 5, 20, 80)
PAIRS = tuple(combinations(range(6), 2))


@lru_cache(None)
def counts(n):
    a, b = np.tril_indices(n+1)
    z = np.column_stack([n-a, a-b, b])
    return z, gammaln(n+1) - gammaln(z+1).sum(axis=1)


def exact_pair(p, q, n):
    """Sum max joint mass by R count. Sort S likelihood ratios to avoid a Cartesian product."""
    result = 0.
    for r in range(n+1):
        sides = []
        for k, length in enumerate((r, n-r)):
            c, log_ways = counts(length)
            a, b = c @ np.log(p[k]), c @ np.log(q[k])
            sides.append((a-b, np.exp(a+log_ways), np.exp(b+log_ways)))
        (lr, a, b), (ls, u, v) = sides
        order = np.argsort(ls)
        split = np.searchsorted(ls[order], -lr)
        lower = np.r_[0., v[order].cumsum()]
        upper = np.r_[u[order][::-1].cumsum()[::-1], 0.]
        result += comb(n, r)*.5**(n+1)*(a@upper[split] + b@lower[split])
    return result


def winner(ll):
    ties = abs(ll - ll.max(axis=1, keepdims=True)) <= 1e-12
    return ties/ties.sum(axis=1, keepdims=True)


def identify(bonus, start, obs, hit, u):
    fixed = [policies(agent, bonus) for agent in AGENTS]
    known = np.array([z[0] for z in fixed[:4]])
    marginal = known.mean(axis=2)
    exact_fixed = np.array([z[1].mean(axis=1) for z in fixed[:4]])
    base = fixed[-1][2]
    tables = {n: np.zeros((20, 6, 6)) for n in AT}
    binary = {n: np.zeros((20, 6, 6)) for n in AT}
    first = np.zeros((6, 6))
    # Enumerate both possible kinds and all three choices before learning.
    for k in (0, 1):
        pm = [np.broadcast_to(m[k], (N, 3)) for m in exact_fixed]
        effort = np.exp([-.8, -.8, 0.])
        for agent in AGENTS[-2:]:
            state = start[agent][:, k]
            mass = effort*(state if agent == "f1" else np.exp(state*bonus/.6))
            pm.append(mass / mass.sum(axis=1, keepdims=True))
        for col in np.stack(pm, axis=2).transpose(1, 0, 2):
            first += col.T @ winner(np.log(col)) / (2*N)
    verify("first_matrix_rows", first.sum(axis=1), 1.)
    for truth in range(6):
        count, val = (start[a].copy() for a in AGENTS[-2:])
        ll = np.zeros((N, 6))
        for j in range(80):
            k = obs[:, j]
            # Full conditional likelihood. Both learners see the ACTUAL observed action.
            candidates = np.empty((N, 6, 3))
            candidates[:, :4] = marginal[:, k].transpose(1, 0, 2)
            candidates[:, 4] = learner("f1", bonus, count, k, base)
            candidates[:, 5] = learner("f2", bonus, val, k, base)
            true_p = known[truth, k, hit[:, j]] if truth < 4 else candidates[:, truth]
            a = choose(true_p, u[:, j])
            track(a)
            ll += np.log(candidates[IX, :, a])
            update("f1", count, k, a)
            update("f2", val, k, a)
            if j+1 in AT:
                tables[j+1][:, truth] = winner(ll).reshape(20, 200, 6).mean(axis=1)
                diff = ll[:, truth, None]-ll
                score = (diff > 1e-12) + .5*(abs(diff) <= 1e-12)
                binary[j+1][:, truth] = score.reshape(20, 200, 6).mean(axis=1)
    out, crossings = [], {}
    for n in AT:
        conf = tables[n]
        verify("confusion_mass", conf.sum(axis=2), 1.)
        if n == 1:
            verify("first_confusion_sampling", conf.mean(axis=0), first, .054)
        acc = np.trace(conf, axis1=1, axis2=2)/6
        rates = {}
        for i, j in PAIRS:
            pair = AGENTS[i] + "/" + AGENTS[j]
            values = .5*(binary[n][:, i, j]+binary[n][:, j, i])
            ref = exact_pair(exact_fixed[i], exact_fixed[j], n) if j < 4 else None
            if ref is not None:
                verify("fixed_binary_sampling", values.mean(), ref, .054)
            rates[pair] = stat(values, ref)
            if values.mean() >= .8 and pair not in crossings:
                crossings[pair] = n
            if n == AT[-1]:
                crossings.setdefault(pair, None)
        m = conf.mean(axis=0)
        highest = max(PAIRS, key=lambda ij: m[ij]+m[ij[::-1]])
        out.append(dict(bonus=bonus, n=n, accuracy=stat(acc, np.trace(first)/6 if n == 1 else None),
                        confusion=stat(conf, first if n == 1 else None), binary=rates,
                        confused=[AGENTS[i] for i in highest]))
    return out, crossings


def run():
    empty_checks()
    control_tables()
    verify("ties", winner(np.zeros((2, 6))), 1/6)
    p = np.array([[.2, .4, .4], [.3, .1, .6]])
    verify("binary_null", exact_pair(p, p, 5), .5)
    verify("one_choice", exact_pair(p, p[:, ::-1], 1), np.maximum(p, p[:, ::-1]).sum()/4)
    up = childhood_inputs("F", 20)
    obs, hit = [(random("F", label, 200, 80) >= .5).astype(int) for label in ("kind", "need")]
    u = random("F", "choice", 200, 80)
    track(obs, hit)
    all_rows, cut = [], {}
    for bonus in BONUS:
        start = {a: histories(a, bonus, up, [20])[20] for a in AGENTS}
        rows, cut[str(bonus)] = identify(bonus, start, obs, hit, u)
        all_rows.extend(rows)
    mid = cut["1.5"]
    return dict(rows=all_rows, crossings=cut, agents=AGENTS,
                registrations={"F1": (mid["o/a"] or 81) > (mid["o/c"] or 81)})
