"""Independent conditional one-choice checks, including the two learning rules."""
from itertools import combinations
import json
import math
from pathlib import Path

import numpy as np

OUT = Path("results/v34")


def calculate():
    data = json.loads((OUT / "F_CELLS.json").read_bytes())
    seeds = json.loads((OUT / "F_VALIDITY.json").read_bytes())["seeds"]
    def draws(name):
        return np.vstack([np.random.default_rng(seed).random((200, 20)) for seed in seeds["up-"+name]])
    kind = (draws("kind") >= .5).astype(int)
    uniform, repair = draws("act"), draws("repair")
    ix = np.arange(len(kind))
    entropy = -.8*math.log(.8)-.2*math.log(.2)
    good, bad = [math.exp(4*(5*p-.2+entropy)) for p in (.8, .2)]
    paid = np.array([[good, bad, 1.], [bad, good, 1.]])
    def normalized(z):
        return z / z.sum(axis=-1, keepdims=True)
    results = {}
    for r in data["rows"]:
        if r["n"] != 1:
            continue
        bonus = r["bonus"]
        counts = np.ones((len(ix), 2, 3))
        values = np.zeros_like(counts)
        for j, k in enumerate(kind.T):
            for habit in (True, False):
                prior = counts[ix, k] if habit else np.exp(values[ix, k]*bonus/.6)
                cdf = normalized(prior*paid[k]).cumsum(axis=1)
                act = (uniform[:, j, None] >= cdf[:, :2]).sum(axis=1)
                key = ix, k, act
                if habit:
                    counts[key] += 1
                else:
                    gain = np.where(act == 2, 0., (repair[:, j] < np.where(act == k, .8, .2))-.2)
                    values[key] = .9*values[key]+.1*gain
        binary = dict.fromkeys(r["binary"], 0.)
        confusion = np.zeros((6, 6))
        for k in (0, 1):
            def static(gamma, strength):
                mass = np.tile([math.exp(-.2*gamma)]*2+[1.], (len(ix), 1))
                mass[:, k] *= math.exp(strength)
                return normalized(mass)
            g = 4*math.exp(-.65)
            plain = static(4, 0.)
            combined = (static(g, bonus)+static(g, bonus/(1+k)))/2
            q = np.stack([plain, static(g, 0.), static(4, bonus), combined,
                          normalized(plain*counts[:, k]), normalized(plain*np.exp(values[:, k]*bonus/.6))])
            for i, j in combinations(range(6), 2):
                label = data["agents"][i]+"/"+data["agents"][j]
                binary[label] += .25*np.maximum(q[i], q[j]).sum(axis=1).mean()
            ties = abs(q-q.max(axis=0)) < 1e-13
            confusion += .5*np.einsum("ipr,jpr->ij", q, ties/ties.sum(axis=0))/len(ix)
        assert np.max(abs(confusion - r["confusion"]["exact"])) < 1e-11
        assert max(abs(binary[k]-v["mean"]) for k, v in r["binary"].items()) < .054
        results[str(bonus)] = binary
    return results


if __name__ == "__main__":
    data = (json.dumps(calculate(), indent=2)+"\n").encode()
    dest = OUT / "F_FIRST.json"
    if dest.exists():
        assert dest.read_bytes() == data
    else:
        dest.write_bytes(data)
