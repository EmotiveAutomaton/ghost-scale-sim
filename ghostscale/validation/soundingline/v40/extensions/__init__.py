"""This is a demonstration in a made world, not evidence about people."""

"""Registered noise, partial delivery and measurement diagnostics."""
from itertools import product
import numpy as np
from scipy.special import expit
from .. import matched_windfalls as f, dynamics


def emit(run, key, samples):
    panels = np.asarray(samples).reshape(run.n, 200, -1).mean(1)
    run.raw(panels)
    return dict(
        id=key,
        mean=panels.mean(0),
        panel_sd=panels.std(0, ddof=1),
        panel_range=np.quantile(panels, [0.025, 0.975], axis=0),
    )


def grid(run, key):
    bonus, offset, k = key
    # Independent agents encounter a sensory mixture of obstruction and absence.
    laws = []
    loss = []
    success = []
    truth = []
    for h, e in f.pairs(3):
        rng = run.rng((*key, h, e))
        o = (2 * h + e) % 4
        _, _, cost = f.obstacle(3, o)
        cost = cost.copy()
        cost[0] += offset
        cost[2] -= offset
        base = f.soft(-f.geometry(0, h, 1)["gamma"] * cost)
        right, wrong = [
            f.soft(f.geometry(0, h, 1)["gamma"] * (bonus / 4 * f.target(3, h, j) - cost))
            for j in (e, 1 - e)
        ]
        p = expit(k) * right + expit(-k) * wrong
        hist = rng.multinomial(200, p, size=run.n)
        run.raw(hist)
        laws.append(p)
        loss.append(hist @ np.log(p / base) / 200)
        success.append(hist[:, np.argmax(f.target(3, h, e))] / 200)
        truth.append(abs(p - base).sum() / 2)
    gain = np.mean(loss, 0)
    return dict(
        id=key,
        log_gain=gain.mean(),
        recovery=np.mean(gain > 0.005),
        tv=np.mean(truth),
        targeted=np.mean(success),
        decoder=f.decode(np.array(laws), 3, 5),
        sd=gain.std(ddof=1),
    )


def partial(run, key):
    fraction, arm, dynamic = key
    amount = 9 * fraction
    # After exhausting the fourth gap, draw from the fifth, untouched gap.
    residuals = (
        [np.sqrt(max(0, 25 - amount)), 3.0, 3.0, 3.0, 3.0]
        if arm == 2
        else [5.0, 3.0, 3.0, np.sqrt(max(0, 9 - amount)), np.sqrt(9 - max(0, amount - 9))]
    )
    d = np.square(residuals).sum()
    f.require(abs(d - 61 + amount) < 1.0e-12, "partial relief")
    opened = residuals[0] > 4
    measures = []
    for m in (6, 8):
        rng = run.rng((*key, m))
        if dynamic:
            hist, curve, panels = dynamics.simulate(rng, run.n * 200, 1, 0, arm, 1, m, (amount, opened))
            run.raw(hist)
            run.raw(panels)
            measures.append(curve)
        else:
            _, _, cost = f.obstacle(3, 1)
            gamma = 4 * np.exp(amount / 20)
            # Here the first comparator is a scalar event-feature reader.
            bias = (
                f.target(3, 1, 0) * opened
                if m == 8
                else f.fit(3, 0, 200, -1)[0][0] * np.clip(1 - fraction, 0, 1)
            )
            p = f.soft(gamma * (0.375 * bias - cost))
            hist = rng.multinomial(200, p, run.n)
            run.raw(hist)
            measures.append([p, hist.mean(0) / 200])
    return dict(id=key, gaps=residuals, D=d, open=bool(opened), measurements=measures)


def noisy(run, key):
    sd, flip, linear = key
    rows = []
    for arm in (1, 2):
        r = 1 if linear else 0
        s = f.geometry(r, 2, arm)
        _, _, cost = f.obstacle(3, 0)
        for model in (4, 8):
            rng = run.rng((*key, arm, model))
            total = run.n * 200
            observed = (s["L"] if linear else s["D"]) + rng.normal(size=total) * sd
            start, end = (12, 10) if linear else (61, 52)
            gamma = 4 * np.exp(np.clip((start - observed) / 20, -3, 3))
            if model == 4:
                b = np.clip((observed - end) / (start - end), 0.0, 1.0)
                feature = f.fit(3, r, 200, -1)[0][1]
            else:
                b = np.logical_xor(arm == 1, rng.random(total) < flip)
                feature = f.target(3, 2, 1)
            p = f.soft(gamma[:, None] * (0.375 * b[:, None] * feature - cost))
            chosen = rng.random(total) < p[:, 2]
            rows.append(emit(run, (*key, arm, model), np.stack([p[:, 2], chosen], 1)))
    return dict(
        id=key,
        arms=rows,
        elsewhere_minus_restore=[rows[j]["mean"] - rows[j + 2]["mean"] for j in (0, 1)],
    )


def execute(run):
    rows = []
    for i, key in enumerate(f.cells(run.unit)):
        run.tick(i)
        row = {"R1": grid, "R2": partial, "R3": noisy}[run.unit](run, key)
        if not run.pilot:
            rows.append(row)
    return dict(rows=rows, layouts=i + 1)
