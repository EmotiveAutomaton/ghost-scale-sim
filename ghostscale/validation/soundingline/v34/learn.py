"""Fresh upbringing and obstacle episodes, with one potential table per learner."""
import numpy as np
from scipy.special import softmax
from .core import (AGENTS, IX, N, analytic, choose, fixed, random, score, track, verify)


def empty(agent):
    return np.full((N, 3, 3), float(agent == "f1")) if agent.startswith("f") else None


def update(agent, table, kind, act, restored=0):
    if table is None:
        return
    key = (IX, kind, act)
    if agent == "f1":
        table[key] += 1
    else:
        reward = restored - .2 * (act != 2)
        table[key] += .1 * (reward - table[key])


def policies(agent, bonus, paid=False):
    rates = [(.8, .2), (.2, .8)] if paid else [(0., 0.)] * 2
    base = np.array([score(1, *r)*4 for r in rates])
    bank = np.array([[fixed(agent, bonus, k, h, 1, *r) for h in (0, 1)] for k, r in enumerate(rates)])
    exact = np.array([[analytic(agent, bonus, k, h, 1, *r) for h in (0, 1)] for k, r in enumerate(rates)])
    verify("fixed_shares", bank, exact)
    return bank, exact, base


def learner(agent, bonus, table, kind, base):
    x = table[IX, kind]
    if agent == "f1":
        prior = np.log(x/x.sum(axis=1, keepdims=True))
        factor = x
    else:
        prior = (bonus/.6)*x
        factor = np.exp((2.5*bonus/1.5)*x)
    p = softmax(base[kind] + prior, axis=-1)
    alt = np.exp(base[kind]) * factor
    verify("table_prior", p, alt / alt.sum(axis=1, keepdims=True))
    return p


def childhood_inputs(family, u):
    return [random(family, "up-" + label, 200, u) for label in ("kind", "need", "act", "repair")]


def histories(agent, bonus, inputs, checkpoints):
    kind, need, act, repair = inputs
    bank, _, base = policies(agent, bonus, True)
    table = empty(agent)
    saved = {0: None if table is None else table.copy()}
    for j in range(max(checkpoints)):
        k = (kind[:, j] >= .5).astype(int)
        h = (need[:, j] >= .5).astype(int)
        p = bank[k, h] if table is None else learner(agent, bonus, table, k, base)
        if j == 0 and table is not None:
            verify("empty_paid_" + agent, p, bank[k, h])
        a = choose(p, act[:, j])
        y = (a != 2) & (repair[:, j] < np.where(a == k, .8, .2))
        update(agent, table, k, a, y)
        track(a, y)
        if j+1 in checkpoints:
            saved[j+1] = None if table is None else table.copy()
    return saved


def control_tables():
    k = IX % 2
    a = IX % 3
    for agent in AGENTS[-2:]:
        tab = empty(agent)
        _, _, base = policies(agent, 1.5)
        p = learner(agent, 1.5, tab, k, base)
        verify("empty_obstacle_" + agent, p, analytic("o", 0, 0, 0))
        update(agent, tab, k, a, (a != 2).astype(int))
        verify("no_leak_" + agent, tab[IX, 1-k], float(agent == "f1"))
        expected = 2. if agent == "f1" else np.where(a == 2, 0., .08)
        verify("one_update_" + agent, tab[IX, k, a], expected)
        update(agent, tab, k, a)
        expected = 3. if agent == "f1" else np.where(a == 2, 0., .052)
        verify("unpaid_update_" + agent, tab[IX, k, a], expected)
