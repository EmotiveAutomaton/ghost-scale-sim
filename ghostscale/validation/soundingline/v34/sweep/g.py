"""G. Condition on a false contestable cue and integrate the same stratum independently."""
from collections import defaultdict
from functools import lru_cache

import numpy as np

from ..core import choose, random, stat, track, verify
from . import policy
from .plan import values


def posterior(r, failures, chance):
    mass = r * (1-chance)**failures
    return mass/(mass + (1-r))


def controls():
    x = values("G")
    policy.controls(x)
    verify("two_misses", posterior(.75, 2, .5), 3/7)
    verify("uninformative", posterior(.75, 12, 0), .75)
    zero = dict(x, bonus=0.)
    verify("channel_null", integrate(zero, .75, "c"), integrate(x, .75, "o"))
    # At zero precision, with no bonus, all sequences and their push/call
    # reflections have equal probability, even if recovery closes the channel.
    verify("exchangeable", integrate(dict(zero, precision=0.), .75, "c"),
           [.5, 1/3, 2*(2/3)**12-(1/3)**12])


def integrate(x, r, agent):
    """History tags represent empty, push, call, push then call, call then push."""
    states = {(x["start"]-x["loss"], 0, True, 0): 1.}
    pushes = 0.
    bank = {}
    for _ in range(x["steps"]):
        after = defaultdict(float)
        for (level, misses, open_r, tag), mass in states.items():
            down = level < x["start"]
            key = level, misses, open_r
            if key not in bank:
                chance = x["chance"]*posterior(r, misses, x["chance"]) if down else 0.
                gain = x["weight"]*((4-level)**2 - (4-min(level+x["repair"], x["start"]))**2)
                raw = policy.independent(gain, x["push"], x["call"], chance, x["assist"] if down else 0.)
                weights = np.exp(x["precision"]*raw)
                if agent == "c" and down:
                    weights[int(not open_r)] *= np.exp(x["bonus"])
                bank[key] = weights/weights.sum()
            for act, prob in enumerate(bank[key]):
                if act == 0:
                    pushes += mass*prob
                next_tag = ((1, 1, 4, 3, 4), (2, 3, 2, 3, 4), (0, 1, 2, 3, 4))[act][tag]
                failures = misses + int(act == 0 and down)
                active = open_r and posterior(r, failures, x["chance"]) >= x["close"]
                success = x["assist"] if down and act == 1 else 0.
                for step, weight in ((0, 1-success), (x["repair"], success)):
                    if weight:
                        after[min(x["start"], level+step), failures, active, next_tag] += mass*prob*weight
        states = after
    verify("integrated_mass", sum(states.values()), 1.)
    tags = np.zeros(5)
    for (_, _, _, tag), mass in states.items():
        tags[tag] += mass
    return [tags[3]/sum(tags[3:]), pushes/x["steps"], sum(tags[:3])]


@lru_cache(3)
def draws(n, length):
    return [random("G", "1-0-"+label, n, length) for label in ("choices", "outcomes")]


def simulate(x, r, agent):
    n, steps = x["n"]*20, x["steps"]
    u, repair = draws(x["n"], max(12, steps))
    price = x["bonus"] if agent == "c" else 0.
    start, loss = x["start"], x["loss"]
    bank = np.zeros((start+1, steps, 2, 3))
    b = r
    for j in range(steps):
        verify("failed_update", b, posterior(r, j, x["chance"]))
        for level in range(start-loss, start+1):
            p, q = (x["chance"]*b, x["assist"]) if level < start else (0., 0.)
            for event in (0, 1):
                bank[level, j, event] = policy.fixed(x, level, agent, event, price, p, q)[0]
                verify("empty_G", policy.fixed(x, level, "c", event, 0., p, q)[0],
                       policy.fixed(x, level, "o", event, 0., p, q)[1])
        b = b*(1-x["chance"])/(1-b*x["chance"])
    level = np.full(n, start-loss)
    misses = np.zeros(n, dtype=int)
    belief = np.full(n, r)
    event = np.zeros(n, dtype=int)
    actions = np.empty((n, steps), dtype=np.int8)
    for j in range(steps):
        a = choose(bank[level, misses, event], u[:, j])
        actions[:, j] = a
        bad = (a == 0) & (level < start)
        misses += bad
        b = belief[bad]
        belief[bad] = b*(1-x["chance"])/(1-b*x["chance"])
        event[belief < x["close"]] = 1
        helped = (a == 1) & (repair[:, j] < x["assist"])
        level = np.minimum(start, level + x["repair"]*helped)
    track(actions, level, misses, event)
    pushed, called = actions == 0, actions == 1
    eligible = pushed.any(1) & called.any(1)
    first = eligible & (pushed.argmax(1) < called.argmax(1))
    counts = eligible.reshape(20, -1).sum(axis=1)
    assert counts.min() > 0
    samples = [first.reshape(20, -1).sum(axis=1)/counts,
               pushed.reshape(20, -1).mean(axis=1), 1-counts/x["n"]]
    exact = integrate(x, r, agent)
    out = dict(eligible=counts.tolist())
    for key, col, ref, tol in zip(("push_first", "push_share", "omitted"), samples, exact, (.12, .054, .054)):
        verify("sample_"+key, col.mean(), ref, tol)
        out[key] = stat(col, ref)
    return out


def cell(x, lines):
    low = simulate(x, x["mid"], "o")
    out = {}
    for line in lines:
        if line == "G1":
            rows = [simulate(x, x["high"], "o"), low]
            stats = [r["push_first"] for r in rows]
            ok = all(s["mean"] > x["cut"] for s in stats)
        else:
            rows = [simulate(x, x["mid"], "c"), low]
            stats = [r["push_share"] for r in rows]
            ok = stats[0]["mean"] > stats[1]["mean"]
        sample = " / ".join(f"{s['mean']:.2%} ({100*s['sd']:.2f})" for s in stats)
        ref = " / ".join(f"{s['exact']:.2%}" for s in stats)
        out[line] = dict(met=ok, rows=rows, sample=sample, reference=ref)
    return out


def match(anchor, old):
    for line, cond in (("G1", [("o", .9), ("o", .75)]), ("G2", [("c", .75), ("o", .75)])):
        for z, (agent, r) in zip(anchor[line]["rows"], cond):
            row = next(b for b in old["rows"] if b["agent"] == agent and b["r"] == r and b["cue"] == 1
                       and b["truth"] == 0 and b["bonus"] == 1.5 and b["chance"] == .5 and b["close"] == .1)
            assert sum(z["eligible"]) == 4000-row["omitted_count"]
            for col in ("push_first", "push_share", "omitted"):
                for k, v in row[col].items():
                    verify("published_"+line, z[col][k], v)
