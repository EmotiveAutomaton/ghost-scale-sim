"""This is a demonstration in a made world, not evidence about people."""
import numpy as np

from . import a, d, h, follow as p, follow_scores as scores
from .base import require, stream

PRIOR = (.25, .5, 1., 2., 4., 8., 16., 32.)


def intervals(totals, labels, rng):
    """Truthful-null test. Keep each user's complete record and the two groups complementary."""
    points = np.asarray(totals, dtype=np.int64)
    mask = np.asarray(labels, bool)
    n = len(points)
    require(n == len(mask) and mask.sum()*2 == n and n > 0, "balanced labels")
    left, right = (rng.choice(points[group], (2000, n//2)).mean(1)/200 for group in (mask, ~mask))
    old = np.quantile(left-right, [.025, .975])
    order = rng.permuted(np.tile(points, (2000, 1)), axis=1)
    null = order[:, :n//2].sum(1)-order[:, n//2:].sum(1)
    observed = points[mask].sum()-points[~mask].sum()
    return old, np.quantile((observed-null)/(200*(n//2)), [.025, .975])


def label_panel(cell, split, r):
    result = h.panel(cell, split, r)
    old, new = intervals(result["totals"], result["mediators"], stream("H", split, cell, "whole-users", r))
    require(np.array_equal(old, result["null_ci"]), "original label sensitivity")
    return dict(result, original_ci=old, null_ci=new)


def loss(action, weight, prior):
    """The current choice never enters its own denominator or numerator."""
    n, length = action.shape
    require(prior in PRIOR and action.shape == weight.shape and np.min(weight) >= 1, "reader inputs")
    counts = np.full((n, length, 5), float(prior))
    counts[:, 1:] += np.cumsum(np.eye(5)[action[:, :-1]]*weight[:, :-1, None], axis=1)
    return np.log(counts.sum(2))-np.log(np.take_along_axis(counts, action[..., None], axis=2)[..., 0])


def stable(t):
    v = d.generate(t, "none", np.inf)
    actions = v["action"]
    losses = [loss(actions, np.ones_like(actions), k) for k in PRIOR]
    return dict(action=actions, surprise=float(np.quantile(v["surprise"], .95)),
                risk=[x[:, 30:].mean() for x in losses], cutoff=[np.quantile(x, .95) for x in losses])


def lock_stable(rows):
    require(len(rows) == 40, "stable panels")
    price = np.mean([r["risk"] for r in rows], axis=0)
    k = int(np.argmin(price))
    return dict(prior=PRIOR[k], risk=price, free=np.mean([r["cutoff"][k] for r in rows]),
                surprise=np.mean([r["surprise"] for r in rows]))


def measures(t, world, cut, chosen=None):
    observation = d.generate(t, world, cut["surprise"])
    actions = observation["action"]
    baseline = loss(actions, np.ones_like(actions), cut["prior"])
    flags = dict(callout=t["calls"], horizon=d.public_horizon(t, actions),
                 free=baseline > cut["free"], oracle=observation["attended"])

    def score(key, weight, callout=1.):
        w = np.where(flags[key], weight, 1.)
        if callout != 1.:
            w *= np.where(flags["callout"], callout, 1.)
        return loss(actions, w, cut["prior"])[:, 30:].mean(1)

    if chosen is None:
        result = {k: [score(k, v).mean() for v in d.WEIGHTS] for k in flags}
        result["combined"] = [[score("horizon", v, c).mean() for v in d.WEIGHTS] for c in d.WEIGHTS]
        return result
    values = {k: score(k, chosen[k]) for k in flags}
    values["combined"] = score("horizon", chosen["combined"], chosen["callout"])
    values["plain"] = baseline[:, 30:].mean(1)
    return dict(scores=values, action=actions, calls=t["calls"], horizon=flags["horizon"],
                attended=observation["attended"], charges=observation["charge"])


def probe(c, split, r, locks):
    n = c["users"]
    transfer = c["transfer"]
    cut = locks["cut"][transfer]
    t = d.scene(stream("D", split, c, "lives", r), transfer, n, 160, c["count"])
    v = d.generate(t, "attended", cut["surprise"])
    actions = v["action"]
    weight = locks["pilot"][transfer]["attended"]["callout"]
    baseline = loss(actions, np.ones_like(actions), cut["prior"])
    callout = loss(actions, np.where(t["calls"], weight, 1.), cut["prior"])
    diff = (baseline[:, 80:]-callout[:, 80:]).mean(1)
    rng = stream("D", split, c, "whole-agents", r)
    limits = np.quantile(rng.choice(diff, (2000, n)).mean(1), [.025, .975])
    return dict(by_agent=diff, limits=limits, positive=bool(limits[0] > 0),
                charges=v["charge"], observed=t["calls"].sum(1))


def run(unit, stage, c, r, locks):
    split = p.split(unit, stage)
    if unit.startswith("H"):
        return label_panel(c, split, r) if c["world"] == "labels" else h.panel(c, split, r)
    if unit == "D3":
        return probe(c, split, r, locks)
    require(unit == "D", "unit")
    transfer = c["transfer"]
    if stage == "cut":
        return stable(d.scene(stream("D", split, c, "development", r), transfer, 40))
    cut = locks["cut"][transfer]
    _, blocks, n, *_ = a.SCHEDULE[stage]
    if stage == "pilot":
        t = d.scene(stream("D", split, c, "development", r), transfer, n)
        return {w: measures(t, w, cut) for w in d.WORLDS}
    actors = d.scene(stream("D", split, c, "agents", r), transfer, n)
    result = []
    for j in range(blocks):
        t = d.scene(stream("D", split, c, "trajectories", j), transfer, n)
        for key in ("sign", "onset", "coins"):
            t[key] = actors[key]
        result.append({w: measures(t, w, cut, locks["pilot"][transfer][w]) for w in d.WORLDS})
    return result


def direct(actions, weights, prior):
    """Independent cost from cumulative counts for the realized action and the total weight."""
    previous = np.zeros_like(weights, float)
    for move in range(5):
        match = actions == move
        total = np.cumsum(match*weights, axis=1)
        previous[match] = total[match]-weights[match]
    # Preserve the registered subtraction of logs at exact cutoff ties.
    return np.log(5*prior + np.cumsum(weights, axis=1)-weights)-np.log(prior+previous)


def reduce_d(stage, c, blocks, locks):
    _, b, n, *_ = a.SCHEDULE[stage]
    transfer = c["transfer"]
    cut = locks["cut"][transfer]
    require(len(blocks) == b, "D blocks")
    out = {w: [] for w in d.WORLDS}
    for block in blocks:
        require(set(block) == set(d.WORLDS), "D worlds")
        for world, v in block.items():
            weights = locks["pilot"][transfer][world]
            acts = np.asarray(v["action"])
            require(acts.shape == (n, 60) and acts.min() >= 0 and acts.max() < 5 and
                    np.allclose(np.sum(v["attended"], 1)*.15, v["charges"]), "actions or charges")
            plain = direct(acts, np.ones_like(acts), cut["prior"])
            flags = dict(callout=v["calls"], horizon=v["horizon"], oracle=v["attended"],
                         free=plain > cut["free"])
            ratios = {k: np.where(mask, weights[k], 1.) for k, mask in flags.items()}
            ratios["combined"] = ratios["callout"]*np.where(flags["horizon"], weights["combined"], 1.)
            rebuilt = {k: direct(acts, w, cut["prior"]) for k, w in ratios.items()}
            rebuilt["plain"] = plain
            require(all(np.allclose(rebuilt[k][:, 30:].mean(1), v["scores"][k], atol=1e-10, rtol=0)
                        for k in d.NAMES), "six forecasts")
            out[world].append([np.mean(v["scores"][k]) for k in d.NAMES]+[np.mean(v["charges"])])
    return {w: np.array(x) for w, x in out.items()}


def summarize(unit, stage, cell, rows, locks):
    split = p.split(unit, stage)
    checked = []
    for i, v in enumerate(rows):
        if unit == "D" and stage == "cut":
            acts = np.asarray(v["action"])
            prices = [direct(acts, np.ones_like(acts), k) for k in PRIOR]
            require(acts.shape == (40, 60) and v["surprise"] > 0 and
                    np.allclose([m[:, 30:].mean() for m in prices], v["risk"]) and
                    np.allclose([np.quantile(m, .95) for m in prices], v["cutoff"]), "stable prices")
            checked.append(v)
        elif unit == "D" and stage in ("screen", "primary"):
            checked.append(reduce_d(stage, cell, v, locks))
        else:
            if unit == "H" and cell["world"] == "labels":
                orig, new = intervals(v["totals"], v["mediators"], stream("H", split, cell, "whole-users", i))
                require(np.array_equal(new, v["null_ci"]) and np.array_equal(orig, v["original_ci"])
                        and not v["refused"] and not v["misstated"], "label interval")
            if unit == "D3":
                n = cell["users"]
                g = stream("D", split, cell, "whole-agents", i)
                bound = np.quantile(g.choice(v["by_agent"], (2000, n)).mean(1), [.025, .975])
                require(np.array_equal(v["limits"], bound), "D3 interval")
            checked.append(scores.verify(unit, stage, cell, i, v, locks))
    if unit == "D" and stage == "cut":
        return lock_stable(checked)
    t = scores.summarize(unit, stage, cell, checked, rows)
    if unit == "H" and cell["world"] == "labels":
        def calls(k):
            return sum(r[k][0] > 0 or r[k][1] < 0 for r in rows)
        t.update(original_calls=calls("original_ci"), repaired_calls=calls("null_ci"))
        if stage == "primary":
            require(t["false_calls"] == t["repaired_calls"], "label count")
    return t
