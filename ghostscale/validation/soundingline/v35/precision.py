"""Independent precision replication on the single frozen B-swap contrast."""
import numpy as np
from . import b, stats
from .reversal import SHARES, posterior, optimal, controls


def crossed(delta,phase):
    n = 2 if phase=="pilot" else 16
    v = delta.reshape(n,n,-1).mean(2)
    g = stats.rng("double",phase,".95","uncertainty")
    fit, block = g.integers(n,size=(2,2000,n))
    boot = v[fit[:,:,None],block[:,None,:]].mean((1,2))
    return dict(mean=delta.mean(), interval=np.quantile(boot,[.025,.975]),
                train_seeds=n,blocks=n,components=v,resamples=2000,
                seed_sd=v.mean(1).std(ddof=1),block_sd=v.mean(0).std(ddof=1))


def measure(phase):
    ns, nb, w = (2, 2, 20) if phase=="pilot" else (16, 16, 25)
    n = nb*w
    key = "double-" + phase
    weights = np.stack([b.fit(key, i) for i in range(ns)])
    g = stats.rng("double", phase, "held", "hidden")
    initial = g.integers(2, size=n)
    changes = g.random((31, n))
    correct, fresh, archive, copy = [stats.rng("double", phase, "held", s).random((56, n))
                                    for s in ("first","fresh","archive","copy")]
    first = correct < .8
    record = first == (archive < .78)
    rows = []
    for stay in (.95,):
        path = np.empty((56, n), dtype=int)
        path[:17] = initial
        path[17:48] = (initial + (changes > stay).cumsum(0)) % 2
        path[48:] = 1 - path[47]
        for q in (1.,):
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
                             first_eight=late.mean((2,3)).T, excess=crossed(delta,phase)))
    return dict(rows=rows, n=n, forced=16, forced_cost=.32, free=40, opportunities=dict(
        enriched=float(np.mean(optimal(np.array(SHARES)))), unfiltered=float(np.mean(path[47]))))


def verify(z):
    row, = z["rows"]
    stats.check_crossed(row["excess"])
    assert z["n"] in (40,400) and row["changed"]==z["n"]
    x = np.asarray(row["first_eight"])
    assert abs((x[0]-x[1]).mean()-row["excess"]["mean"]) < 1e-10
    return dict(same_clock=True,rebuilt=True)
