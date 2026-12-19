"""Direct policy search at a fixed empirical information rate in both physical worlds."""
from functools import lru_cache
import numpy as np

from . import rates, stats, world

SIZE = 31


@lru_cache(None)
def kernel(n):
    return rates.channel((np.arange(n) + .5) * (4 / n) - 2, 1.)


def transmit(score, u):
    order = np.argsort(score, axis=1)
    if not np.isfinite(score).all() or np.any(np.diff(np.take_along_axis(score, order, 1), axis=1) <= 0):
        raise ValueError("projection rank is undefined")
    rank = np.argsort(order, axis=1)
    p, _ = kernel(score.shape[1])
    cdf = p.cumsum(axis=1)[rank]
    j = np.minimum((cdf < u[None, :, :1]).sum(2), rates.K - 1)
    return (j + u[None, :, 1]) * (2 / rates.K) - 1


def gate(z, theta, memory, hard, persist):
    centers = theta[:, None, 5:9]
    precision = np.exp(np.clip(theta[:, None, 9:10], -2., 4.))
    carry = np.clip(theta[:, None, 10:11], -3., 6.) * float(persist)
    logits = -precision * (z[:, :, None] - centers)**2 + carry * memory
    soft = np.exp(logits - logits.max(2, keepdims=True))
    soft /= soft.sum(2, keepdims=True)
    choice = np.eye(4)[logits.argmax(2)]
    return float(hard) * choice + float(not hard) * soft


def roll(tape, theta, bio, hard, persist, audit=False):
    n, d = tape.initial.shape
    a = world.transition_matrix(d, bio, tape.graph)
    inv = np.linalg.pinv(tape.motor)
    x = np.broadcast_to(tape.initial, (len(theta), n, d))
    commands = theta[:, 11:].reshape(len(theta), 4, d)
    state = np.zeros((len(theta), n, 4))
    cumulative = np.zeros((len(theta), n))
    previous = None
    switches = np.zeros_like(cumulative)
    occupancy = np.zeros((len(theta), 4))
    trips = np.zeros_like(cumulative)
    for sensor, innovation, draw in zip(tape.sensor, tape.innovation, tape.choice):
        score = ((x + sensor) * theta[:, None, :5]).sum(2)
        z = transmit(score, draw)
        state = gate(z, theta, state, hard, persist)
        u = (state @ commands) @ inv.T
        x, loss, barrier = world.step(x, u, a, tape.motor, innovation, tape.reversible, bio)
        cumulative += loss
        if audit:
            choice = state.argmax(2)
            if previous is not None:
                switches += choice != previous
            previous = choice
            occupancy += state.mean(1)
            trips += barrier > 0
    if not audit:
        return cumulative
    return cumulative, dict(occupancy=occupancy[0] / len(tape.sensor),
                            changes=switches.mean(), barrier_steps=trips.mean(),
                            residual=world.distance(x).mean(), underserved=(world.distance(x) > 0).mean())


def population(phase, rep, k):
    g = stats.rng("persist", phase, "training", "start", rep)
    axis = g.normal(size=(k, 5))
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    centers = np.tile(np.linspace(-.75, .75, 4), (k, 1))
    actions = -.5 * centers[:, :, None] * axis[:, None, :]
    base = np.column_stack((axis, centers, np.full(k, 2.), np.full(k, .5), actions.reshape(k, 20)))
    return base + g.normal(size=base.shape) * .05


def train(phase, rep, bio, hard, persist):
    k, generations, batch, dev = (8, 3, 40, 40) if phase == "pilot" else (24, 12, 80, 200)
    theta = population(phase, rep, k)
    gen = stats.rng("persist", phase, "training", "search", rep)
    scale = np.array([.18] * 5 + [.09] * 4 + [.35, .45] + [.065] * 20)
    for generation in range(generations):
        t = world.make("persist", "fit-" + phase, "train", batch, rep=rep * 100 + generation)
        loss = roll(t, theta, bio, hard, persist).mean(1)
        elite = theta[loss.argsort()[:k // 4]]
        if generation + 1 < generations:
            theta = np.tile(elite, (4, 1))
            theta[k // 4:] += gen.normal(size=(3 * k // 4, SIZE)) * scale * (1 - .7 * generation / generations)
    dev_tape = world.make("persist", "development-" + phase, "development", dev, rep=rep)
    scores = roll(dev_tape, theta, bio, hard, persist).mean(1)
    selected = scores.argmin()
    return theta[selected:selected + 1], scores[selected]


def controls():
    checks = world.controls()
    stats.controls("persist")
    for n in (40, 80, 200):
        p, bits = kernel(n)
        entropy = lambda q: -(q * np.log2(np.maximum(q, 1e-300))).sum(-1)
        assert abs(entropy(p.mean(0)) - entropy(p).mean() - bits) < 1e-10 and abs(bits - 1.) < 1e-4
    tape = world.make("persist", "check", "train", 40)
    try:
        transmit(np.zeros((1, 40)), tape.choice[0])
    except ValueError:
        pass
    else:
        raise AssertionError("rank ties passed")
    theta = population("check", 0, 1)
    theta[:, 5:9] = [-.75, -.25, .25, .75]
    theta[:, 9:11] = [0., 2.]
    theta[:, 11:] = 0.
    initial = np.eye(4)[[0]][None, :, :]
    z = np.array([[.25]])
    assert gate(z, theta, initial, True, True).argmax() == 0
    assert gate(z, theta, initial, True, False).argmax() == 2
    for bio in (False, True):
        zero = world.roll(tape, bio, lambda y, j, u: np.zeros((len(y), 8)))["cost"]
        for hard in (False, True):
            result = roll(tape, theta, bio, hard, True)[0]
            assert np.max(abs(zero - result)) < 1e-10
    return dict(**checks, neutral=True, persistent=True, rank_tie_rejected=True, entropy=True)


def measure(phase):
    ns, blocks, w = stats.dimensions(phase)
    n = blocks * w
    rows, interactions = [], []
    for family in ("D", "E"):
        persist = family == "E"
        gains = {}
        for bio in (False, True):
            fits = {label: [train(phase, j, bio, label == "hard", persist) for j in range(ns)]
                    for label in ("hard", "smooth")}
            for graph in ("topology", "roles"):
                tape = world.make("persist", phase, graph, n)
                key = family + "-" + graph + "-" + str(bio)
                costs, summary, reset = {}, {}, {}
                for label, models in fits.items():
                    audited, counter, metrics = [], [], []
                    for model, dev in models:
                        loss, m = roll(tape, model, bio, label == "hard", persist, True)
                        audited.append(loss[0])
                        metrics.append(dict(**m, cost=loss.mean(), development=dev,
                                            carry=float(np.clip(model[0, 10], -3., 6.)) if persist else 0.))
                        if persist:
                            counter.append(roll(tape, model, bio, label == "hard", False)[0] - loss[0])
                    costs[label] = np.stack(audited)
                    summary[label] = metrics
                    if persist:
                        reset[label] = stats.crossed(counter, "persist", phase, key + label)
                delta = costs["smooth"] - costs["hard"]
                gains[bio, graph] = delta
                null = world.roll(tape, bio, lambda y, j, u: np.zeros((n, 8)))
                rows.append(dict(family=family, world=world.NAMES[int(bio)], graph=graph,
                                 zero=null["cost"].mean(), hard=costs["hard"].mean(),
                                 smooth=costs["smooth"].mean(), by_seed=summary, reset=reset,
                                 gain=stats.crossed(delta, "persist", phase, key)))
        for graph in ("topology", "roles"):
            extra = gains[True, graph] - gains[False, graph]
            interactions.append(dict(family=family, graph=graph,
                                     gain=stats.crossed(extra, "persist", phase, family + graph)))
    return dict(rows=rows, interactions=interactions, bits=kernel(n)[1], parameter_count=SIZE,
                batch=n, free_steps=8, opportunities=dict(
                    enriched=float(np.mean(np.linspace(-2., -.5, 40) < -1.25)),
                    unfiltered=float(np.mean(tape.initial[:, 0] < -1.25))))


def verify(z):
    assert abs(z["bits"] - 1) < 1e-4 and len(z["rows"]) == 8 and len(z["interactions"]) == 4
    panels = {}
    for r in z["rows"]:
        stats.check_crossed(r["gain"])
        assert abs(r["smooth"] - r["hard"] - r["gain"]["mean"]) < 1e-10
        assert bool(r["reset"]) == (r["family"] == "E")
        for item in r["reset"].values():
            stats.check_crossed(item)
        for label, metrics in r["by_seed"].items():
            assert abs(np.mean([m["cost"] for m in metrics]) - r[label]) < 1e-10
            assert all(abs(sum(m["occupancy"]) - 1) < 1e-10 and 0 <= m["changes"] <= 7 for m in metrics)
        panels[r["family"], r["graph"], r["world"]] = np.array(r["gain"]["components"])
    for x in z["interactions"]:
        stats.check_crossed(x["gain"])
        iso, bio = (panels[x["family"], x["graph"], label] for label in world.NAMES)
        assert np.max(abs(bio - iso - x["gain"]["components"])) < 1e-10
    return dict(crossed=True, occupancy=True, unlabelled_rank=True, paired_contrasts=True)
