"""Independent reconstruction of the hidden-payoff horizon and learned B remapping.

Uses the seed contract and serialized results, with no imports from A or B.
"""
from fractions import Fraction as F
from functools import lru_cache

from ghostscale.validation.soundingline.v35.protocol import seed


@lru_cache(None)
def stopping_value(n):
    # The archive is uninformative. Front-load at most k repeat attempts.
    # A disagreement in the fresh regime identifies it for every future trial.
    archive, fresh = F("0.7806"), F("0.796")
    values = []
    for k in range(n + 1):
        total = F(0)
        for j in range(k):
            fresh_mass = F(".68")**j / 2
            active = fresh_mass + F(1, 2)
            total += max(F(".73") * active, fresh * active - F(".096") / 2)
            total += (1 - active) * fresh
        remaining = (1 + F(".68")**k) / 2
        total += (n - k) * (remaining * archive + (1 - remaining) * fresh)
        values.append(total / n)
    return float(max(values)), values.index(max(values))


def audit(a, b):
    import numpy as np
    from threadpoolctl import threadpool_info

    first = next(k for k in range(1, 33) if stopping_value(k)[1])
    assert first == 15
    horizon_error = max(abs(stopping_value(r["steps"])[0] - r["per_step"]) for r in a["finite_horizon"])
    assert horizon_error < 1e-10
    assert abs(a["cross"] - float(F(77, 480))) < 1e-10
    assert abs(a["gain"] - float(F(77, 10000))) < 1e-10

    def draw(stage, name, stream, rep):
        return np.random.default_rng(seed("B", stage, name, stream, rep))

    def inputs(stage, regime, rep, counts):
        n = len(regime)
        left, right = (draw(stage, "practice", stream, rep).random((n, 64)) < .8
                       for stream in ("first", "fresh"))
        mismatches = (left != right) & (np.arange(64)[None, :] < counts[:, None])
        possible = (regime == 1) | ~mismatches.any(axis=1)
        q = possible / (1 + np.power(.68, counts))
        x = np.array([np.ones(n), 1-q, np.log(counts+1)/np.log(65), (.066-.096*q).clip(min=0)]).T
        return x, q

    def returns(stage, name, rep, regime, q):
        correct, new, record = (draw(stage, name, stream, rep).random(len(regime)) < p
                                for stream, p in (("first", .8), ("fresh", .8), ("archive", .78)))
        come_back = correct.astype(float) * .90
        trust = ((.64 + .16*q) / (.68 + .32*q)) > (5/6)
        x = np.where(((regime == 1) | (correct == new)) & trust, come_back, .75)
        y = np.where(correct == record, come_back, .75)
        return np.stack((x - .02, y - .03), axis=1)

    fitted = []
    for j in range(8):
        g = draw("fit-primary", "training", "regime", j)
        r = g.integers(2, size=8192)
        x, belief = inputs("fit-primary", r, j, g.choice([0, 1, 4, 16, 64], size=len(r)))
        y = returns("fit-primary", "return", j, r, belief)
        ortho, triangular = np.linalg.qr(x, mode="reduced")
        fitted.append(np.linalg.solve(triangular, ortho.T @ y))
    truth = draw("primary", "evaluation", "regime", 0).integers(2, size=200)
    errors = []
    for row in b["curve"]:
        data, q = inputs("primary", truth, 0, np.full(200, row["dose"]))
        payoff = returns("primary", "free", 0, truth, q)
        differences = []
        for w in fitted:
            repeat = data @ (w[:, 0] - w[:, 1]) >= 0
            differences.append((payoff[:, 0] - payoff[:, 1]) * np.where(repeat, 1, -1))
        panel = np.array(differences).reshape(8, 8, 25).mean(2)
        errors.append(float(np.max(abs(panel - row["role_minus_habit"]["components"]))))
    assert len(errors) == 5 and max(errors) < 1e-10
    assert all(v["num_threads"] == 1 for v in threadpool_info())
    return dict(horizon_error=horizon_error, first_attempt=first, remapping_max_error=max(errors),
                remapping_panels=len(errors), remapping_blocks=len(errors)*8*8,
                method="rational stopping times and independent payoff simulation with QR regression")
