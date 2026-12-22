"""This is a demonstration in a made world, not evidence about people."""
import itertools
import zlib

import numpy as np

from ..v36.codec import dims, receive, send
from ..v36.world import observe, physical
from .base import TRANSFERS, encode, require, stream

COMMANDS = (2, 3, 4, 6, 8, 0)
RATES = (1, 2, 3, 4, 0)
# Fits, held blocks, worlds, population, generations, lives, development worlds.
SCHEDULE = {"pilot": (40, 1, 40, 8, 3, 40, 40),
            "screen": (4, 4, 25, 16, 8, 64, 256),
            "primary": (16, 16, 50, 32, 24, 128, 256)}


def cases(stage):
    for commands, bits in itertools.product(COMMANDS, RATES):
        yield commands, bits, 0
    if stage != "pilot":
        for replicate in range(1, 41):
            yield 4, 3, replicate


def arms(commands, bits, selection=None):
    require(commands in COMMANDS and bits in RATES, "unknown command count or channel")
    found = {f"joint{k}": (bits, "joint", k) for k in (4, 8, 16)}
    found.update(dense=(bits, "dense", 12), heads=(bits, "heads", 20))
    if commands:
        found["lookup"] = bits, "hard", commands
    found = {k: v for k, v in found.items() if dims(v) <= 256}
    if selection is None:
        return found
    j, r = selection[f"{commands}-{bits}"]
    require(j.startswith("joint") and r in ("dense", "heads"), "pilot labels")
    return {key: found[key] for key in (j, r, *(["lookup"] if commands else []))}


def requests(x, commands):
    """Target in the designated plane, invisible to the controller."""
    require(commands in COMMANDS, "alphabet")
    y = -x[..., :2]
    size = np.sum(y*y, axis=-1, keepdims=True)
    if commands == 0:
        return .85*y / np.sqrt(size + 1e-8)
    theta = np.pi * (1 + 2*np.arange(commands)) / commands
    rays = np.stack([np.cos(theta), np.sin(theta)], 1)
    # Roundoff at a sector boundary must not override first-index ties.
    index = np.round(y @ rays.T, 14).argmax(-1)
    return np.where(size == 0, 0., .85*rays[index])


def calibration(transfer):
    require(transfer in (*TRANSFERS, "source"), "transfer")
    key = zlib.crc32(encode(["V36", "A", "primary:core", "physical", "public-calibration", 0]))
    m = np.random.default_rng(key).normal(size=(5, 8))
    m /= np.linalg.norm(m, axis=0)
    if transfer == "roles":
        m = np.roll(m, 1, axis=1)
    return m, np.linalg.solve(m @ m.T + .08*np.eye(5), m)


def tape(rng, transfer, n):
    m, inv = calibration(transfer)
    return dict(M=m, inverse=inv, x=rng.normal(size=(n, 5)),
                eps=rng.normal(0., .1, (8, n, 5)), eta=rng.normal(0., .5, (9, n, 5)),
                responsive=rng.random(n)<.5, mode=rng.integers(0, 3, n), graph=transfer=="graph")


def cost(t, weights, arm, commands, trace=False):
    w = np.atleast_2d(weights)
    require(w.shape[1] == dims(arm) and np.isfinite(w).all(), "decoder coefficients")
    x = np.broadcast_to(t["x"], (len(w), *t["x"].shape))
    sensor = 0.
    total = np.zeros(x.shape[:-1])
    details = []
    for j, eps in enumerate(t["eps"]):
        y = observe(t, x, sensor, j, 1)
        message = send(y, w, arm[0])
        force, sensor, _ = receive(message, w, arm, 5)
        target = requests(x, commands)
        residual = ((force[..., :2] - target)**2).sum(-1)
        x, base = physical(x, force @ t["inverse"], t["M"], eps,
                           t["responsive"], 1, t["graph"])
        sensing = .05*(sensor*sensor).mean(-1)
        total += base + sensing + residual
        if trace:
            details.append(dict(observed=y, force=force, target=target, base=base,
                                sensing=sensing, residual=residual))
    require(np.isfinite(total).all() and np.min(total) >= 0, "loss")
    return (total, details) if trace else total


def addresses(stage, namespace, copy, rep):
    layout = dict(namespace=namespace, fit_series=copy)
    for name in ("initialization", "perturbation", "development", "training"):
        yield ("A", "a1-"+stage, layout, name, rep)


def held_keys(stage, namespace):
    for transfer in TRANSFERS:
        for block in range(SCHEDULE[stage][1]):
            yield ("A", "a1-"+stage, dict(namespace=namespace, transfer=transfer), "held", block)


def all_addresses(namespace):
    for stage, counts in SCHEDULE.items():
        for copy in range(1 if stage == "pilot" else 41):
            for rep in range(counts[0]):
                yield from addresses(stage, namespace, copy, rep)
        yield from held_keys(stage, namespace)
        if stage != "pilot":
            yield ("A", "a1-"+stage, dict(namespace=namespace), "crossed", 0)


def inputs(stage, namespace, copy, rep):
    fits, blocks, worlds, pop, gens, lives, dev_n = SCHEDULE[stage]
    require(0 <= rep < fits and 0 <= copy <= (0 if stage=="pilot" else 40), "fit")
    init, change, develop, train = [stream(*key) for key in addresses(stage, namespace, copy, rep)]
    return (init.normal(0, .38, 1024), change.normal(size=(gens, pop, 1024)),
            tape(develop, "source", dev_n), [tape(train, "source", lives) for _ in range(gens)])


def train(data, arm, commands):
    init, changes, dev, train_set = data
    size = dims(arm)
    require(size <= 256, "coefficient budget")
    mean = init[:size]
    history, best, score = [], None, np.inf
    for g, (noise, t) in enumerate(zip(changes, train_set, strict=True)):
        candidates = mean + (.28 - .18*g/len(train_set))*noise[:, :size]
        losses = cost(t, candidates, arm, commands).mean(1)
        mean = candidates[np.argsort(losses, kind="stable")[:len(noise)//4]].mean(0)
        value = float(cost(dev, mean, arm, commands).mean())
        history.append(value)
        if value < score:
            score, best = value, mean.copy()
    return dict(w=best, arm=list(arm), dev=score, history=history)


def fit(stage, namespace, cell, rep, selection):
    commands, bits, copy = cell
    require(tuple(cell) in cases(stage) and (selection is None)==(stage=="pilot"), "stage")
    data = inputs(stage, namespace, copy, rep)
    models = {key: train(data, arm, commands)
              for key, arm in arms(commands, bits, selection).items()}
    held = evaluate(stage, namespace, commands, models)
    return dict(cell=cell, rep=rep, models=models, held=held)


def evaluate(stage, namespace, commands, models):
    rows = []
    for key in held_keys(stage, namespace):
        t = tape(stream(*key), key[2]["transfer"], SCHEDULE[stage][2])
        rows.append({k: cost(t, m["w"], m["arm"], commands)[0] for k, m in models.items()})
    return rows


def verify(stage, namespace, cell, rep, selection, row):
    require(tuple(row["cell"]) == tuple(cell) and row["rep"] == rep, "fit binding")
    commands, bits, _ = cell
    roster = arms(commands, bits, selection)
    models = row["models"]
    require(set(models) == set(roster) and len(row["held"]) == 2*SCHEDULE[stage][1], "arms or blocks")
    dev = tape(stream(*list(addresses(stage, namespace, cell[2], rep))[2]),
               "source", SCHEDULE[stage][-1])
    for name, arm in roster.items():
        m = models[name]
        require(tuple(m["arm"]) == arm and len(m["history"]) == SCHEDULE[stage][4] and
                len(m["w"]) == dims(arm) and np.isfinite(m["history"]).all() and
                min(m["history"]) == m["dev"] and
                abs(float(cost(dev, m["w"], arm, commands).mean())-m["dev"]) < 1e-10, "selection")
    rebuilt = evaluate(stage, namespace, commands, models)
    for observed, expected in zip(row["held"], rebuilt, strict=True):
        require(set(observed) == set(roster), "held coverage")
        for name, values in expected.items():
            require(len(observed[name]) == SCHEDULE[stage][2] and
                    np.allclose(observed[name], values, rtol=0, atol=1e-10), "held cost")
    return {k: dict(dev=m["dev"], blocks=[float(np.mean(z[k])) for z in rebuilt])
            for k, m in models.items()}


def qualify(costs):
    choice, means = {}, {}
    for commands, bits, _ in cases("pilot"):
        key = f"{commands}-{bits}"
        rows = costs[key]
        require(len(rows) == 40, "excluded count")
        dev = {k: float(np.mean([r[k]["dev"] for r in rows])) for k in arms(commands, bits)}
        require(np.isfinite(list(dev.values())).all(), "pilot score")
        pick = lambda names: min(names, key=lambda k: (dev[k], k))
        choice[key] = [pick([k for k in dev if k.startswith("joint")]), pick(["dense", "heads"])]
        means[key] = dev
    return dict(choice=choice, development=means)


def crossed(stage, namespace):
    fits, blocks = SCHEDULE[stage][:2]
    g = stream("A", "a1-"+stage, dict(namespace=namespace), "crossed", 0)
    return [g.multinomial(n, np.full(n, 1/n), 2000)/n for n in (fits, blocks)]


def compare(values, draws):
    u, v = draws
    require(values.shape == (u.shape[1], 2, v.shape[1]) and np.isfinite(values).all(), "crossing")
    means = values.mean((0, 2))
    boot = np.stack([np.sum((u @ a)*v, axis=1) for a in values.transpose(1, 0, 2)], 1)
    lo, hi = np.quantile(boot, [.025, .975], axis=0)
    tails = (1+np.sum(boot <= 0., axis=0))/2001
    return dict(estimate=means, lower=lo, upper=hi, tails=tails, share=float(max(tails)),
                both_positive=bool(min(lo)>0.))


def sweep(stage, namespace, selection, costs):
    draws = crossed(stage, namespace)
    m, b = SCHEDULE[stage][:2]
    savings, maps = {}, {}
    for commands, bits, copy in cases(stage):
        tag = f"{commands}-{bits}"
        rows = costs[f"{tag}-{copy}"]
        j, r = selection[tag]
        require(len(rows)==m, "missing fits")
        def values(name):
            return np.asarray([rec[name]["blocks"] for rec in rows]).reshape(m, 2, b)
        joint = values(j)
        diff = values(r) - joint
        savings[commands, bits, copy] = diff
        if copy == 0:
            maps[tag] = dict(saving=compare(diff, draws),
                             lookup=compare(values("lookup")-joint, draws) if commands else None)
    for commands, bits in itertools.product(COMMANDS[:-1], RATES):
        diff = savings[commands, bits, 0]-savings[0, bits, 0]
        maps[f"{commands}-{bits}"]["above_smooth"] = compare(diff, draws)
    lead = compare(savings[8, 3, 0]-savings[2, 3, 0], draws)
    null = [compare(savings[4, 3, i]-savings[4, 3, i+1], draws) for i in range(1, 41, 2)]
    count = sum(x["both_positive"] for x in null)
    return dict(table=maps, lead=lead, null=null, null_calls=count,
                gate=(count <= 3 if stage=="primary" else None), holm="pending D1 and B1")
