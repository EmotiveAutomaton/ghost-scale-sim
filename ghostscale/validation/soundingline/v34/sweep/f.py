"""F1. Restrict the posterior to the two named binary experiments."""
from functools import lru_cache

import numpy as np

from ..core import choose, random, stat, track, verify
from ..family_f import exact_pair
from . import policy
from .plan import values


@lru_cache(None)
def exact(p, q, horizon):
    return exact_pair(np.array(p).reshape(2, 3), np.array(q).reshape(2, 3), horizon)


def controls():
    policy.controls(values("F"))
    p = np.array([[.1, .2, .7], [.6, .3, .1]])
    verify("binary_null", exact_pair(p, p, 5), .5)
    verify("binary_one", exact_pair(p, p[:, ::-1], 1), np.maximum(p, p[:, ::-1]).sum()/4)
    verify("ties", credit(np.array([-1., 0., 1.])), [.0, .5, 1.])


def credit(delta):
    return (delta > 1e-12) + .5*(abs(delta) <= 1e-12)


def cell(x, lines):
    assert list(lines) == ["F1"]
    grid = sorted({x["n"+str(j)] for j in (1, 5, 20, 80)})
    width = max(80, max(grid))
    event = (random("F", "kind", x["n"], width) >= x["kind"]).astype(int)
    u = random("F", "choice", x["n"], width)
    level = x["start"]-x["loss"]
    bank, ref = {}, {}
    for agent in "oac":
        b, r = zip(*(policy.fixed(x, level, agent, k, x["bonus"]) for k in (0, 1)))
        bank[agent], ref[agent] = np.stack(b), np.stack(r)
        if x["kind"] != .5:
            # With equal prices, relabel push and call after S. The conditional
            # binary experiment is identical for every possible event sequence.
            verify("kind_symmetry", ref[agent][0], ref[agent][1, [1, 0, 2]])
    track(event)
    choices = {a: choose(bank[a][event], u) for a in bank}
    track(*choices.values())
    accuracy, sampled, theoretical = {}, {}, {}
    for rival in "ac":
        both = []
        for truth, other in (("o", rival), (rival, "o")):
            act = choices[truth]
            left = np.log(bank[truth][event, act]).cumsum(axis=1)
            right = np.log(bank[other][event, act]).cumsum(axis=1)
            both.append(credit(left[:, np.array(grid)-1]-right[:, np.array(grid)-1]))
        worlds = (.5*(both[0]+both[1])).reshape(20, -1, len(grid)).mean(axis=1)
        pair = "o/"+rival
        accuracy[pair] = {}
        for j, n in enumerate(grid):
            prob = exact(tuple(ref["o"].flat), tuple(ref[rival].flat), n)
            verify("binary_sampling", worlds[:, j].mean(), prob, .054)
            accuracy[pair][str(n)] = stat(worlds[:, j], prob)
        for key, target in (("mean", sampled), ("exact", theoretical)):
            target[pair] = next((n for n in grid if accuracy[pair][str(n)][key] >= x["cut"]), None)
    def label(read):
        return " · ".join(k+" "+str(v or "none") for k, v in read.items())
    infinity = max(grid)+1
    return {"F1": dict(met=(sampled["o/a"] or infinity) > (sampled["o/c"] or infinity),
                       accuracy=accuracy, crossings=sampled, expected=theoretical,
                       sample=label(sampled), reference=label(theoretical))}


def match(anchor, old):
    z = anchor["F1"]
    for pair in ("o/a", "o/c"):
        assert z["crossings"][pair] == old["crossings"]["1.5"][pair]
        for r in old["rows"]:
            if r["bonus"] == 1.5:
                for key, value in r["binary"][pair].items():
                    verify("published_F1", z["accuracy"][pair][str(r["n"])][key], value)
