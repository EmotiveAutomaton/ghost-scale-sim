"""This is a demonstration in a made world, not evidence about people."""

from functools import lru_cache
from itertools import product
import math
import numpy as np
from . import matched_windfalls as f


def score(q, p):
    winner = np.flatnonzero(p >= p.max() - 1.0e-12)[0]
    return [-q @ np.log(p), 1 + p @ (p - 2 * q), abs(q[winner] - p[winner])]


@lru_cache(maxsize=5000)
def exact_observer(block, g):
    return [f.decode(np.array(block), g, n) for n in (1, 5, 20)]


def ci(a):
    return np.quantile(a, [0.025, 0.975]).tolist()


def matched(groups):
    result = []
    for key, data in groups.items():
        g = key[0]
        tv = [np.abs(data[h, e, 1] - data[h, e, 2]).sum() / 2 for h, e in f.pairs(g)]
        odds = [x[g - 1] / x[g] for x in (data[2, 1, 1], data[1, 1, 1])]
        interaction = sum(
            (1 if h == 2 else -1) * (1 if e else -1) * (1 if w == 1 else -1) * data[h, e, w][g - 1]
            for h, e, w in product((1, 2), (0, 1), (1, 2))
        )
        result.append(dict(id=key, tv=tv, help_odds=odds, triple=interaction))
    return result


def controls(run):
    n = run.n
    truth = {}
    zero = []
    scale = []
    for h, e, w, o in product((1, 2), range(2), (1, 2), range(4)):
        k = (2, 0, h, e, w, o, 200)
        a = f.policy((*k, 1, -1))[0]
        b = f.policy((*k, 8, -1), 0.0)[0]
        f.require(np.array_equal(a, b), "zero bonus")
        for model, p, bank in ((1, a, scale), (8, b, zero)):
            draw = run.rng(("zero", *k, model)).multinomial(200, p, n)
            run.raw(draw)
            bank.append(f.feature(draw, 2, o)[:, 1])
        q = f.policy((*k, 4, -1))[0]
        y = run.rng(("fungible", *k, 4)).multinomial(200, q, n)
        run.raw(y)
        truth[h, e, w, o] = f.feature(y, 2, o)[:, 1]
    x = np.sum(zero, axis=0) / (200 * len(zero))
    y = np.sum(scale, axis=0) / (200 * len(scale))
    z = x - y
    se = np.sqrt((x * (1 - x) + y * (1 - y)) / (200 * len(zero)))
    t = np.zeros(n)
    v = np.zeros(n)
    for h, e, w in product((1, 2), range(2), (1, 2)):
        a = sum(truth[h, e, w, o] for o in range(4)) / 800
        t += (1 if h == 2 else -1) * (1 if e else -1) * (1 if w == 1 else -1) * a
        v += a * (1 - a) / 800
    # Identical predictive distributions imply zero log ratio on every outcome.
    flags = [(abs(z) >= 0.02) & (abs(z) > 1.96 * se), (abs(t) >= 0.02) & (abs(t) > 1.96 * np.sqrt(v))]
    calls = [int(x.sum()) for x in flags]
    dose = []
    for value in (0.5, 1.0, 1.5, 3.0):
        estimates = []
        loss = []
        acc = []
        for o in range(4):
            laws = []
            s = np.zeros(n)
            for h, e in f.pairs(2):
                for w in (1, 2):
                    key = (2, 0, h, e, w, o, 200, 8, -1)
                    p = f.policy(key, value)[0]
                    a = f.policy((*key[:7], 1, -1))[0]
                    y = run.rng(("dose", value, *key)).multinomial(200, p, n)
                    run.raw(y)
                    s += (
                        (1 if h == 2 else -1)
                        * (1 if e else -1)
                        * (1 if w == 1 else -1)
                        * f.feature(y, 2, o)[:, 1]
                        / 200
                    )
                    if w == 1:
                        laws.append(f.feature(p, 2, o))
                        loss.append(y @ np.log(p / a) / 200)
            estimates.append(s)
            acc.append(f.decode(np.array(laws), 2, 5)[0])
        dose.append(
            [value, np.mean(loss), np.mean(acc), np.mean(estimates), np.mean(np.mean(loss, 0) > 0.005)]
        )
    return dict(
        n=n,
        calls=calls,
        pooled=sum(calls),
        passed=max(calls) <= 20 and sum(calls) <= 35,
        zero=z.tolist(),
        scalar=t.tolist(),
        dose=dose,
        monotone=(np.diff(np.array(dose)[:, 1:4], axis=0) >= 0).all(0),
    )


def first(run):
    gates = controls(run)
    groups = {}
    observers = {}
    rows = []
    triple = np.zeros(2000)
    point = 0.0
    for i, key in enumerate(f.cells("J1")):
        run.tick(i)
        g, r, h, e, w, o, u, m, held = key
        p = f.policy(key)[0]
        ref = f.policy((*key[:7], 8, -1))[0]
        noisy = 0.85 * ref + 0.15 / len(p)
        samples = []
        for side, law in enumerate((p, ref, noisy)):
            draws = run.rng((*key, side)).multinomial(200, law, run.n)
            run.raw(draws)
            samples.append(draws.sum(0))
        if run.pilot:
            continue
        actual, truth, other = np.array(samples) / (200 * run.n)
        scores = [score(q, p) for q in (truth, other, ref, noisy)]
        scalar = f.policy((*key[:7], 1, -1))[0]
        contrast = [scores[2][0] - score(ref, ref)[0], score(truth, scalar)[0] - scores[0][0]]
        s = f.geometry(r, h, w)
        v = f.feature(p, g, o)
        groups.setdefault((g, r, o, u, m), {})[h, e, w] = v
        observers.setdefault((g, r, w, o, u, m), []).append(tuple(v))
        # Each one-shot participant contributes one categorical response.
        bootstrap = run.rng((*key, "inference")).multinomial(200 * run.n, truth, 2000) / (200 * run.n)
        interval = ci(bootstrap @ np.log(p / scalar))
        if g == 2 and r == 0 and w and m == 8 and u == 200:
            sign = (1 if h == 2 else -1) * (1 if e else -1) * (1 if w == 1 else -1) / 4
            point += sign * f.feature(actual, g, o)[1]
            own = run.rng((*key, "interaction")).multinomial(200 * run.n, actual, 2000) / (200 * run.n)
            triple += sign * f.feature(own, g, o)[:, 1]
        # Separate common-uniform sensitivity for the help response.
        paired = None
        if w == 1:
            restore = f.feature(f.policy((g, r, h, e, 2, o, u, m, held))[0], g, o)
            random = run.rng((*key, "crn")).random((run.n, 200))

            def help_rate(x):
                low = x[: g - 1].sum()
                return ((random >= low) & (random < low + x[g - 1])).mean(1)

            diff = help_rate(v) - help_rate(restore)
            paired = [diff.mean(), diff.std(ddof=1) / math.sqrt(run.n)]
        rows.append(
            dict(
                id=key,
                p=[p],
                burden=[s["D"], s["L"], s["root"]],
                counts=samples,
                scores=scores,
                contrasts=contrast,
                bootstrap=interval,
                common_help=paired,
            )
        )
    if run.pilot:
        return dict(layouts=i + 1, controls=gates["calls"])
    obs = []
    for key, block in observers.items():
        obs.append(dict(id=key, accuracy=exact_observer(tuple(block), key[0])))
    return dict(
        rows=rows,
        observer=obs,
        matched=matched(groups),
        controls=gates,
        participant_interaction=[point, *ci(triple)],
    )


def transfer(run):
    rows = []
    clusters = []
    for i, key in enumerate(f.cells("J2")):
        run.tick(i)
        g, r, h, e, w, o, u, m, held = key
        p = f.policy(key, steps=20)
        ref = f.policy((*key[:7], 8, held))[0]
        rgen = run.rng(key)
        focus = h == 1 and e == 0 and held == 2 and w == 0 and o == 1 and u == 200
        if focus:
            ids = np.searchsorted(ref.cumsum(), rgen.random((run.n, 200, 20))).astype(np.uint8)
            run.raw(ids)
            counts = np.stack([(ids == a).sum((0, 1)) for a in range(5)], 1)
            loss = -np.log(p)[np.arange(20), ids].mean(-1).ravel()
            if not run.pilot:
                # A whole participant including all twenty turns travels together.
                rng = run.rng((*key, "cluster"))
                boot = []
                for _ in range(100):
                    boot.extend(loss[rng.integers(len(loss), size=(20, len(loss)))].mean(1))
                clusters.append([m, loss.mean(), *ci(boot)])
        else:
            draw = rgen.multinomial(200, ref, (run.n, 20))
            run.raw(draw)
            counts = draw.sum(0)
        if run.pilot:
            continue
        expected = -np.log(p) @ ref
        observed = -(counts * np.log(p)).sum(1) / (200 * run.n)
        rows.append(
            dict(
                id=key,
                p=p,
                counts=counts,
                expected=expected,
                observed=observed,
                regret=expected + ref @ np.log(ref),
            )
        )
    if run.pilot:
        return dict(layouts=i + 1)
    return dict(rows=rows, clusters=clusters)


def inverted(run):
    rows = []
    for i, key in enumerate(f.cells("J4")):
        run.tick(i)
        h, o, u, m = key
        p = f.policy((3, 0, h, 0, 0, o, u, m, -1), inv=True)[0]
        _, perm, cost = f.obstacle(3, o)
        reward = (f.target(3, h, 0, True) - cost)[perm]
        y = run.rng(key).multinomial(200, p, run.n)
        run.raw(y)
        if run.pilot:
            continue
        sample = y.sum(0)
        draws = run.rng((*key, "boot")).multinomial(40000, sample / 40000, 2000)
        rows.append(
            dict(
                id=key,
                p=p,
                counts=sample,
                net=p @ reward,
                observed=sample @ reward / 40000,
                interval=ci(draws @ reward / 40000),
            )
        )
    return dict(rows=rows, layouts=i + 1)
