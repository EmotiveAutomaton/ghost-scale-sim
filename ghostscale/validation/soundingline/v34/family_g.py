"""G. A hidden contestability state and a common observer of repair outcomes."""
from collections import defaultdict
from functools import lru_cache
from itertools import product

import numpy as np

from .core import BONUS, N, analytic, choose, empty_checks, fixed, random, stat, track, verify

CLOSE = (.5, .25, .1)
R = (1., .9, .75, .6, .5)
CHANCES = (.5, .3, .7)
AGENTS = ("o", "a", "c", "e")
METRICS = ("levels", "cost", "push_share", "last_push", "push_first", "omitted", "net")


def belief(prior, failures, chance):
    if failures == -1:
        return 1.
    mass = prior*(1-chance)**failures
    return mass/(mass + (1-prior))


@lru_cache(None)
def probabilities(agent, bonus, threshold, r, cue, chance):
    prior = r if cue else 1-r
    # Failures index 13 denotes conclusive success.
    # A twelfth failure ends the run. No thirteenth decision exists.
    table = np.full((3, 14, 2, 2, 3), np.nan)
    for level, misses, rage, h in product((1, 2, 3), (*range(12), 13), range(2), range(2)):
        p = belief(prior, -1 if misses == 13 else misses, chance)
        rates = (chance*p, .25) if level < 3 else (0., 0.)
        args = (1-rage, h, level, *rates, level < 3)
        z = fixed(agent, bonus, *args)
        verify("policy", z, analytic(agent, bonus, *args))
        if agent in ("c", "e"):
            verify("zero_bonus_G", fixed(agent, 0, *args), analytic("o" if agent == "c" else "a", 0, *args))
        table[level-1, misses, rage, h] = z
    return table


def simulate(agent, bonus, threshold, r, cue, truth, chance, draws):
    h, u, repair = draws
    book = probabilities(agent, bonus, threshold, r, cue, chance)
    level = np.ones(N, dtype=int)
    failures = np.zeros(N, dtype=int)
    rage = np.full(N, int(cue))
    prior = r if cue else 1-r
    belief_now = np.full(N, prior)
    acts = np.empty((N, 12), np.int8)
    for j in range(12):
        assert not (failures == 12).any()
        a = choose(book[level-1, failures, rage, h], u[:, j])
        acts[:, j] = a
        pushed = (a == 0) & (level < 3)
        restored = (level < 3) & (repair[:, j] < np.select([a == 0, a == 1], [truth*chance, .25]))
        good = pushed & restored
        bad = pushed & ~restored
        failures[good] = 13
        failures[bad] = np.minimum(failures[bad]+1, 13)
        belief_now[good] = 1.
        b = belief_now[bad]
        belief_now[bad] = b*(1-chance)/(1-b*chance)
        rage[belief_now < threshold] = 0
        level += restored
        assert level.max() <= 3
    track(acts, level)
    pushes, calls = acts == 0, acts == 1
    both = pushes.any(1) & calls.any(1)
    first = pushes.argmax(1) < calls.argmax(1)
    last = 12 - pushes[:, ::-1].argmax(1)
    cost = .2*(acts != 2).sum(1)
    values = [level-1, cost, pushes.mean(1), np.where(pushes.any(1), last, np.nan),
              np.where(both, first, np.nan), ~both, level-1-cost]
    return [np.nanmean(x.reshape(20, 200), axis=1) for x in values], int((~both).sum()), int((~pushes.any(1)).sum())


@lru_cache(None)
def exact(agent, bonus, threshold, r, cue, truth, chance):
    """Propagate probability and last-push moment through all reachable histories."""
    prior = r if cue else 1-r
    sums = np.zeros(8)
    for hit in (0, 1):
        # history tag 0 empty, 1 push, 2 call, 3 push then call, 4 call then push
        states = {(1, 0, cue, 0): (.5, 0.)}
        bank = {}
        for step in range(1, 13):
            after = defaultdict(lambda: [0., 0.])
            for (level, missed, open_r, tag), (mass, last) in states.items():
                key = level, missed, open_r
                if key not in bank:
                    p = belief(prior, missed, chance)
                    x, y = (p*chance, .25) if level < 3 else (0., 0.)
                    prob = analytic(agent, bonus, int(not open_r), hit, level, x, y, level < 3)
                    bank[key] = prob
                for a, policy in enumerate(bank[key]):
                    sums[1] += mass*policy*.2*(a != 2)
                    sums[2] += mass*policy*(a == 0)/12
                    next_tag = ((1, 1, 4, 3, 4), (2, 3, 2, 3, 4), (0, 1, 2, 3, 4))[a][tag]
                    rate = (chance*truth, .25, 0.)[a] if level < 3 else 0.
                    for win, likelihood in ((0, 1-rate), (1, rate)):
                        if not likelihood:
                            continue
                        lost = missed
                        if a == 0 and level < 3:
                            lost = -1 if win or missed < 0 else missed+1
                        active = open_r and belief(prior, lost, chance) >= threshold
                        dest = after[level+win, lost, active, next_tag]
                        dest[0] += mass*policy*likelihood
                        dest[1] += (step*mass if a == 0 else last)*policy*likelihood
            states = after
        verify("path_mass", sum(m for m, _ in states.values()), .5)
        for (level, _, _, tag), (mass, last) in states.items():
            sums[0] += mass*(level-1)
            sums[3] += last
            sums[4] += mass*(tag == 3)
            sums[5] += mass*(tag <= 2)
            sums[6] += mass*(tag in (1, 3, 4))
            sums[7] += mass*(tag >= 3)
    a, b, c, d, e, f, g, h = sums
    return [a, b, c, d/g, e/h, f, a-b]


def run():
    empty_checks()
    verify("failed_push", belief(.75, 2, .5), 3/7)
    verify("success", belief(.25, -1, .5), 1.)
    verify("certain", belief(1., 12, .7), 1.)
    rows, contrasts = [], []
    checks = {"G1": [], "G2": []}
    draws = {}
    for cue, truth in product((0, 1), repeat=2):
        name = f"{cue}-{truth}-"
        draws[cue, truth] = ((random("G", name+"need", 200) >= .5).astype(int),
                             random("G", name+"choices", 200, 12), random("G", name+"outcomes", 200, 12))
    cache = {}
    for chance, bonus, close, r in product(CHANCES, BONUS, CLOSE, R):
        net = {a: np.zeros(20) for a in AGENTS}
        exact_net = dict.fromkeys(AGENTS, 0.)
        for cue, truth in product((0, 1), repeat=2):
            weight = .5*(r if cue == truth else 1-r)
            if not weight:
                continue
            sample = {}
            for agent in AGENTS:
                b, t = (0., .5) if agent in ("o", "a") else (bonus, close)
                key = agent, b, t, r, cue, truth, chance
                if key not in cache:
                    values, omit, no_push = simulate(*key, draws[cue, truth])
                    refs = exact(*key)
                    for col, ref, limit, label in zip(values, refs, (.108, .13, .054, .68, .12, .054, .24), METRICS):
                        verify("sample_"+label, col.mean(), ref, limit)
                    cache[key] = values, omit, no_push, refs
                values, omit, no_push, refs = cache[key]
                sample[agent] = values
                net[agent] += weight*values[-1]
                exact_net[agent] += weight*refs[-1]
                rows.append(dict(agent=agent, bonus=bonus, close=close, r=r, chance=chance,
                                 cue=cue, truth=truth, omitted_count=omit, no_push=no_push,
                                 **{k: stat(x, y) for k, x, y in zip(METRICS, values, refs)}))
            if chance == .5 and cue and not truth:
                if r in (.9, .75):
                    checks["G1"].append(sample["o"][4].mean() > .75)
                if r == .75 and close == .1 and bonus == 1.5:
                    checks["G2"].append(sample["c"][2].mean() > sample["o"][2].mean())
        for a, base in (("c", "o"), ("e", "a")):
            contrasts.append(dict(agent=a, base=base, chance=chance, bonus=bonus, close=close, r=r,
                                  net=stat(net[a]-net[base], exact_net[a]-exact_net[base])))
    assert all(checks.values())
    return dict(rows=rows, contrasts=contrasts, registrations={k: all(v) for k, v in checks.items()})
