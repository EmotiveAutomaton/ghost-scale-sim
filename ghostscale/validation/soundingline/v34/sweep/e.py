"""E1 and E2. Stop at the requested obstacle, before any later action."""
from functools import lru_cache

import numpy as np
from scipy.special import softmax

from ..core import AGENTS, choose, random, stat, track, verify
from . import policy
from .plan import values


@lru_cache(2)
def draws(n, steps):
    return (random("E", "up-kind", n, steps), random("E", "up-act", n, steps),
            random("E", "up-repair", n, steps), random("E", "need", n, 40),
            random("E", "acts", n, 40))


def update(x, agent, table, act, restored):
    index = np.arange(len(table)), act
    if agent == "f1":
        table[index] += x["increment"]
    else:
        reward = restored - np.array([x["push"], x["call"], 0.])[act]
        table[index] += x["step"]*(reward-table[index])


def prior(x, agent, bonus, table):
    return np.log(table) if agent == "f1" else table*(x["multiplier"]*bonus/1.5)


def exact_start(x, agent, bonus, k, u, level):
    """Integrate the entire zero or one previous choice, including the other key."""
    _, base = policy.base(x, level)
    flat = np.exp(base)
    flat /= flat.sum()
    if u == 0 and x["at"] == 1:
        return flat
    assert u + x["at"]-1 == 1
    chances = [x["own"], x["other"]][::1-2*k] if u else [0., 0.]
    _, logits = policy.base(x, level, *chances)
    act_mass = np.exp(logits)/np.exp(logits).sum()
    same = (x["kind"] if k == 0 else 1-x["kind"]) if u else 1.
    total = flat*(1-same)
    for a, r in enumerate(chances+[0.]):
        for win, mass in ((1, r), (0, 1-r)):
            factor = np.ones(3)
            if agent == "f1":
                factor[a] += x["increment"]/x["initial"]
            else:
                price = (x["push"], x["call"], 0.)[a]
                value = x["step"]*(win*x["repair"]-price)
                factor[a] = np.exp(value*x["multiplier"]*bonus/1.5)
            total += same*act_mass[a]*mass*flat*factor/(flat @ factor)
    verify("one_step_mass", total.sum(), 1.)
    return total


def train(x, agent, bonus, u, level, inputs):
    kind, act, outcome = inputs[:3]
    idx = np.arange(len(kind))
    start = x["initial"] if agent == "f1" else 0.
    table = np.full((len(kind), 2, 3), float(start))
    logits = np.stack([policy.base(x, level, *rates)[0] for rates in
                       ((x["own"], x["other"]), (x["other"], x["own"]))])
    for j in range(u):
        k = (kind[:, j] >= x["kind"]).astype(int)
        current = table[idx, k]
        dist = softmax(logits[k] + prior(x, agent, bonus, current), axis=1)
        if j == 0:
            verify("empty_paid_"+agent, dist, softmax(logits[k], axis=1))
        a = choose(dist, act[:, j])
        success = (a != 2) & (outcome[:, j] < np.where(a == k, x["own"], x["other"]))
        update(x, agent, current, a, success*min(x["repair"], x["loss"]))
        table[idx, k] = current
        track(a, success)
    return table


def controls():
    x = values("E")
    policy.controls(x)
    for agent, expected in (("f1", [2., 1., 1.]), ("f2", [.08, 0., 0.])):
        t = np.full((1, 3), float(agent == "f1"))
        update(x, agent, t, np.array([0]), 1)
        verify("one_reward_"+agent, t[0], expected)
        update(x, agent, t, np.array([0]), 0)
        verify("unpaid_"+agent, t[0, 0], 3 if agent == "f1" else .052)
        verify("empty_"+agent, exact_start(x, agent, 1.5, 0, 0, 1),
               policy.fixed(x, 1, "o", 0, 0)[0])


def cell(x, lines):
    level = x["start"]-x["loss"]
    data = draws(x["n"], max(80, x["history"]))
    need, uniform = data[-2:]
    base = policy.base(x, level)[0]
    out = {}
    for line in lines:
        u = x["empty" if line == "E1" else "history"]
        records = []
        trained = {}
        for bonus in (x["bonus"], x["weak"], x["strong"]):
            for agent in (AGENTS if line == "E1" else AGENTS[-2:]):
                learning = agent.startswith("f")
                if learning:
                    key = agent, bonus if agent == "f2" else 0
                    if key not in trained:
                        trained[key] = train(x, agent, bonus, u, level, data)
                for k in (0, 1):
                    if learning:
                        tab = trained[key][:, k].copy()
                        exact = exact_start(x, agent, bonus, k, u, level) if line == "E1" else None
                    else:
                        bank, ref = zip(*(policy.fixed(x, level, agent, k,
                            bonus*(x["sad"] if agent == "e" and k == 1 and h == 0 else 1.))
                            for h in (0, 1)))
                        exact = x["status"]*ref[0] + (1-x["status"])*ref[1]
                    for j in range(x["at"]):
                        if learning:
                            prob = softmax(base + prior(x, agent, bonus, tab), axis=1)
                            if not (u or j):
                                verify("empty_obstacle_"+agent, prob, softmax(base))
                        else:
                            prob = np.array(bank)[(need[:, j] >= x["status"]).astype(int)]
                        a = choose(prob, uniform[:, j])
                        track(a)
                        if learning:
                            update(x, agent, tab, a, 0)
                    shares = (a.reshape(20, -1, 1) == np.arange(3)).mean(axis=1)
                    diff = shares[:, k]-shares[:, 1-k]
                    ref_lean = None
                    if exact is not None:
                        verify("exact_sampling", shares.mean(axis=0), exact, .054)
                        ref_lean = exact[k]-exact[1-k]
                    measure = stat(diff, ref_lean)
                    score = measure.get("exact", measure["mean"])
                    above = line == "E2" or agent in ("c", "e")
                    ok = score > 0 if above else abs(score) < 1e-11
                    records.append(dict(agent=agent, bonus=bonus, arm="RS"[k], lean=measure, met=ok))
        out[line] = dict(met=all(r["met"] for r in records), estimates=records)
    return out


def match(anchor, old):
    for line, u in (("E1", 0), ("E2", 80)):
        for z in anchor[line]["estimates"]:
            row = next(r for r in old["rows"] if r["U"] == u
                       and all(r[k] == z[k] for k in ("arm", "agent", "bonus")))
            original = row["at"]["1"]["lean"]
            assert original.keys() == z["lean"].keys()
            for key, value in original.items():
                verify("published_"+line, z["lean"][key], value)
