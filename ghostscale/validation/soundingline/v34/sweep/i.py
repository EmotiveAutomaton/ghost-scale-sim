"""I. Refit after every action. Keep the training portion of the final window visible."""
from functools import lru_cache

import numpy as np

from ..core import random, stat, streams, track, verify
from ..family_i import best


def improvement(level, amount):
    return (4-level)**2 - (4-np.minimum(4, level+amount))**2


def controls():
    verify("ceiling", improvement(np.array([4, 4]), 2), 0)
    verify("single_gain", improvement(np.array([2, 3]), 1), [3, 1])
    verify("capped_gain", improvement(np.array([2, 3]), 2), [4, 1])
    verify("known_pleasure", 1.25*improvement(2, 1), 3.75)
    # A praise-only signal must have no fitted worth for any need.
    design = np.eye(6)
    beta = np.linalg.lstsq(design, np.array([0., 0., 0., 0., 0., 9.]), rcond=None)[0]
    verify("praise_only", beta[:5], 0)
    verify("known_praise", beta[5], 9)


@lru_cache(3)
def draws(n, repeats, width):
    w = random("I", "weights", n, 5)
    schedule = np.arange(6).repeat(repeats)
    train = np.concatenate([r.permuted(np.tile(schedule, (n, 1)), axis=1) for r in streams("I", "order")])
    verify("training_balance", np.sort(train, axis=1), schedule, 0.)
    noise = np.concatenate([r.normal(size=(n, width)) for r in streams("I", "noise")])
    return (w, train, noise, random("I", "outcome", n, width), random("I", "ties", n, width, 6),
            random("I", "explore", n, width), (6*random("I", "alternative", n, width)).astype(int))


def simulate(x, role, p, inputs):
    raw, train, noise, outcome, ties, explore, alternate = inputs
    weight = x["low"]+(x["high"]-x["low"])*raw
    n, steps, tail = x["n"], x["steps"], x["tail"]
    train_steps = train.shape[1]
    assert tail <= steps and train_steps < steps
    idx = np.arange(n)
    level = np.full((n, 5), x["start"])
    xx, xy, beta, total, visits = (np.zeros((n, 6)) for _ in range(5))
    actions = np.empty((n, steps), dtype=int)
    matrix, vector = np.zeros((8, steps, 6)), np.zeros((8, steps))
    initial = ((4-level)**2*weight).sum(axis=1)
    earned = np.zeros(n)
    for j in range(steps):
        if j < train_steps:
            a = train[:, j]
        elif role == "number":
            greedy = best(total/visits, ties[:, j])
            a = np.where(explore[:, j] < x["explore"], alternate[:, j], greedy)
        else:
            gain = x["success"]*improvement(level, x["repair"])*beta[:, :5]
            a = best(gain, ties[:, j])
        actions[:, j] = a
        before = (4-level)**2
        up = (a < 5) & (outcome[:, j] < x["success"])
        level[idx[up], a[up]] = np.minimum(4, level[idx[up], a[up]]+x["repair"])
        delta = before-(4-level)**2
        benefit = (delta*weight).sum(axis=1)
        assert (benefit[a == 5] == 0).all() and (level <= 4).all()
        earned += benefit
        report = benefit + (a == 5)*p*x["scale"] + noise[:, j]*x["noise"]
        total[idx, a] += report
        visits[idx, a] += 1
        if role == "needs":
            design = np.column_stack((delta, a == 5))
            xx += design**2
            xy += design*report[:, None]
            beta = np.divide(xy, xx, out=np.zeros_like(xx), where=xx > 0)
            matrix[:, j] = design[:8]
            vector[:, j] = report[:8]
            for i in range(8):
                ref = np.linalg.lstsq(matrix[i, :j+1], vector[i, :j+1], rcond=None)[0]
                verify("least_squares", beta[i], ref)
    track(actions, level, beta, visits, total)
    verify("forced_prefix", actions[:, :train_steps], train, 0)
    final = ((4-level)**2*weight).sum(axis=1)
    verify("burden", final, initial-earned)
    late = (actions[:, -tail:] == 5).reshape(20, -1).mean(axis=1)
    overlap = max(0, train_steps - (steps-tail))
    exact = None
    if role == "needs":
        verify("unpriced_after_training", (actions[:, train_steps:] == 5).astype(int), 0, 0)
        exact = overlap/(6*tail)
        verify("permutation_mean", late.mean(), exact, .005)
        if not overlap:
            verify("training_clear", late, 0., 0.)
    return dict(helper=role, p=p, praise=stat(late, exact), burden=stat(final.reshape(20, -1).mean(axis=1)),
                forced_steps_in_window=overlap)


def cell(x, lines):
    assert x["n"] % 20 == 0
    inputs = draws(x["n"]//20, x["repeats"], max(60, x["steps"]))
    prices = [x[k] for k in ("small", "mid", "unit", "p")] if "I2" in lines else [x["p"]]
    needs = [simulate(x, "needs", p, inputs) for p in prices]
    for row in needs:
        for key in ("praise", "burden"):
            verify("price_invariance", row[key]["mean"], needs[0][key]["mean"], 0.)
    out = {}
    if "I1" in lines:
        number = simulate(x, "number", x["p"], inputs)
        share, b, h = number["praise"], number["burden"], needs[-1]["burden"]
        ok = share["mean"] > x["majority"] and b["mean"] > h["mean"]
        sample = (f"{share['mean']:.2%} ({100*share['sd']:.2f}) · "
                  f"{b['mean']:.4f} ({b['sd']:.4f}) / {h['mean']:.4f} ({h['sd']:.4f})")
        out["I1"] = dict(met=ok, rows=[number, needs[-1]], sample=sample, reference="—")
    if "I2" in lines:
        ok = all(row["praise"]["mean"] == x["zero"] for row in needs)
        s = needs[0]["praise"]
        sample = f"{s['mean']:.3%} ({100*s['sd']:.3f}) · target {x['zero']:.1%}"
        out["I2"] = dict(met=ok, rows=needs, sample=sample, reference=f"{s['exact']:.3%}")
    return out


def match(anchor, old):
    for line, z in anchor.items():
        for row in z["rows"]:
            prior = next(b for b in old["rows"] if b["helper"] == row["helper"] and b["p"] == row["p"])
            for metric in ("praise", "burden"):
                for k, value in prior[metric].items():
                    verify("published_"+line, row[metric][k], value)
