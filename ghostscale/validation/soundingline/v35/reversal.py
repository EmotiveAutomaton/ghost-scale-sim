"""Transfer of the B gate under a changed copying law."""
import numpy as np
from . import b, stats

SHARES = (0., .1, .16, .2, .5, 1.)
STAYS = (.2, .6, .95)


def posterior(p, same, q):
    if not 0 <= q <= 1:
        raise ValueError("bad copy fraction")
    likelihood = np.where(same, .68 + .32*q, .32*(1-q))
    base = np.where(same, .68, .32)
    den = p*likelihood + (1-p)*base
    # At a zero-likelihood surprise, a disagreement rules out perfect copying.
    return np.divide(p*likelihood, den, out=np.zeros_like(den), where=den > 0)


def optimal(q):
    return (np.maximum(.73, .796-.096*q) <= .7806).astype(int)


def controls():
    stats.controls("reversal")
    p = np.array([.5, .25])
    assert np.allclose(posterior(p, True, 0.), p)
    assert np.all(posterior(p, False, 1.) == 0)
    assert list(optimal(np.array(SHARES))) == [0,0,0,1,1,1]
    try:
        posterior(p, True, 1.1)
    except ValueError:
        return dict(invalid=True, identical_sources=True, observed_disagreement=True)
    raise AssertionError("invalid fraction accepted")


def measure(phase):
    ns, nb, w = stats.dimensions(phase)
    n = nb*w
    key = "transfer-" + phase
    weights = np.stack([b.fit(key, i) for i in range(ns)])
    g = stats.rng("reversal", phase, "held", "hidden")
    initial = g.integers(2, size=n)
    changes = g.random((31, n))
    correct, fresh, archive, copy = [stats.rng("reversal", phase, "held", s).random((56, n))
                                    for s in ("first","fresh","archive","copy")]
    first = correct < .8
    record = first == (archive < .78)
    rows = []
    for stay in STAYS:
        path = np.empty((56, n), dtype=int)
        path[:17] = initial
        path[17:48] = (initial + (changes > stay).cumsum(0)) % 2
        path[48:] = 1 - path[47]
        for q in SHARES:
            same = (copy < path*q) | (first == (fresh < .8))
            p = np.full((2, ns, n), .5)
            mistakes, pay = [], []
            for j in range(56):
                if j > 16:
                    p[1] = (1-stay) + (2*stay-1)*p[1]
                if j < 16:
                    p = posterior(p, same[j], q)
                    continue
                belief = p*q
                features = b.design(belief[0].ravel(), 16).reshape(ns, n, 4)
                learned = (features @ weights).argmax(2)
                pick = np.stack((learned, optimal(belief[1])))
                trust = .9*(.64+.16*belief) > .75*(.68+.32*belief)
                r = np.where(same[j] & trust, .9*first[j], .75) - .02
                a = np.where(record[j], .9*first[j], .75) - .03
                pay.append(np.where(pick == 0, r, a))
                mistakes.append((pick != optimal(path[j]*q)).astype(float))
                p = np.where(pick == 0, posterior(p, same[j], q), p)
            late = np.stack(mistakes[-8:])
            delta = (late[:,0]-late[:,1]).mean(0)
            rows.append(dict(stay=stay, q=q, changed=int(np.sum(optimal(q*path[47]) != optimal(q*path[48]))),
                             free=np.mean(pay, axis=(0,2,3)), after=np.mean(pay[-8:], axis=(0,2,3)),
                             first_eight=late.mean((2,3)).T, excess=stats.crossed(delta,"reversal",phase,[stay,q])))
    return dict(rows=rows, n=n, forced=16, forced_cost=.32, free=40, opportunities=dict(
        enriched=float(np.mean(optimal(np.array(SHARES)))), unfiltered=float(np.mean(path[47]))))


def verify(z):
    assert len(z["rows"]) == 18 and z["forced"] == 16 and z["free"] == 40
    for r in z["rows"]:
        stats.check_crossed(r["excess"])
        x = np.asarray(r["first_eight"])
        assert x.shape == (2,8) and np.all((x>=0) & (x<=1))
        assert abs(x[0].mean()-x[1].mean()-r["excess"]["mean"]) < 1e-10
        assert r["changed"] == (z["n"] if r["q"] > 77/480 else 0)
    return dict(crossover=True, clocks=True, reconstruction=True)
