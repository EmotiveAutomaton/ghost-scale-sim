"""H. Search paired menus and integrate maxima and history decisions independently."""
from functools import lru_cache

import numpy as np
from scipy.special import ndtr, roots_legendre
from scipy.stats import binom, hypergeom

from ..core import streams, track, verify

NODES, WEIGHTS = roots_legendre(320)
RULES = ("even", "channel", "habit0", "short", "long", "full")


@lru_cache(None)
def best(k, good, shift, sd):
    # E(max) = upper integration bound minus the integral of its CDF.
    bound = 11*sd+shift
    x = NODES*bound
    cdf = ndtr((x-shift)/sd)**good * ndtr(x/sd)**(k-good)
    return bound*(1-WEIGHTS @ cdf)


@lru_cache(None)
def theory(m, k, kinds, rho, shift, sd, short, long):
    if k == m:
        return np.ones(6)
    q = m//kinds
    rest = m-q
    def mixed(pool, n):
        return sum(hypergeom.pmf(j, pool, q, n)*best(k, j, shift, sd)
                   for j in range(max(0, q+n-pool), min(q, n)+1))
    full = best(m, q, shift, sd)
    even = mixed(m, k)
    channel = rho*best(k, min(k, q), shift, sd)+(1-rho)*mixed(rest, max(0, k-q))
    avoid = rho*best(k, 0, shift, sd)+(1-rho)*mixed(rest, k)

    def habit(t):
        hits = np.arange(t+1)
        gap = shift*(hits-(t-hits)/(kinds-1))/t
        error = sd*np.sqrt((1/q+1/rest)/t)
        follow = binom.pmf(hits, t, rho) @ ndtr(gap/error)
        return follow*channel + (1-follow)*avoid
    return np.array([even, channel, even, habit(short), habit(long), full])/full


def controls():
    verify("no_shift", best(1, 0, 1., 1.), 0.)
    verify("one_good", best(1, 1, 2., .5), 2.)
    verify("two_normal", best(2, 0, 1., 1.), 1/np.sqrt(np.pi))
    for rho, shift in ((.125, 1.), (.9, 0.)):
        t = theory(64, 1, 8, rho, shift, 1., 20, 200)
        verify("one_draw_null", t[0], t[1])
    assert theory(64, 1, 8, 1., 1., 1., 20, 200)[1] > theory(64, 1, 8, 0., 1., 1., 20, 200)[1]


def menus(rng, n, m, kinds, rho, shift, sd):
    good = np.where(rng.random(n) < rho, 0, rng.integers(1, kinds, n))
    values = rng.normal(size=(n, kinds, m//kinds))*sd
    values[np.arange(n), good] += shift
    return values.reshape(n, m)


@lru_cache(None)
def condition(stream, m, kinds, rho, shift, sd, short, long, histories, batch, budgets):
    assert m % kinds == 0
    q = m//kinds
    sizes = [histories//20 + int(i < histories % 20) for i in range(20)]
    assert sum(sizes) == histories and min(sizes) > 0
    samples = {k: [] for k in budgets}
    for rng, group in zip(streams("H", stream), sizes):
        length = max(200, long)
        train = menus(rng, group*length, m, kinds, rho, shift, sd).reshape(group, length, m)
        follow = []
        for t in (short, long):
            v = train[:, :t]
            follow.append(np.repeat(v[:, :, :q].mean((1, 2)) > v[:, :, q:].mean((1, 2)), batch))
        n = group*batch
        v = menus(rng, n, m, kinds, rho, shift, sd)
        order = rng.permuted(np.tile(np.arange(m), (n, 1)), axis=1)
        random = np.take_along_axis(v, order, axis=1)
        own = random[order < q].reshape(n, q)
        rest = random[order >= q].reshape(n, m-q)
        preferred = np.concatenate((own, rest), axis=1)
        full = v.max(axis=1)
        track(*follow, full)
        for k in samples:
            assert k == m or k <= m-q
            even = random[:, :k].max(axis=1)
            channel = preferred[:, :k].max(axis=1)
            avoid = full if k == m else rest[:, :k].max(axis=1)
            y = np.stack([even, channel, even, *[np.where(f, channel, avoid) for f in follow], full])
            verify("empty_habit", y[2], y[0], 0)
            if k == m:
                verify("full_tie", y, full, 0)
            assert (y <= full).all()
            track(y)
            samples[k].append(y.mean(axis=1))
    rows = []
    for k, records in samples.items():
        a = np.stack(records)
        mean = np.average(a, weights=sizes, axis=0)
        ratio = mean/mean[-1]
        by_world = a/a[:, -1:]
        spread = by_world.std(axis=0, ddof=1)
        exact = theory(m, k, kinds, rho, shift, sd, short, long)
        verify("normal_maximum", ratio[:2], exact[:2], .025)
        verify("training_mixture", ratio[2:5], exact[2:5], .06)
        scores = {key: dict(mean=ratio[i], sd=spread[i], exact=exact[i]) for i, key in enumerate(RULES)}
        rows.append(dict(M=m, K=k, rho=rho, scores=scores,
                         spread=[(by_world[:, i]-by_world[:, j]).std(ddof=1)
                                 for i, j in ((1, 0), (4, 1), (4, 0))]))
    # A changed grid entry can coincide with a neighboring one. Draw that
    # budget once, then keep the original positions in each conjunction.
    return [next(r for r in rows if r["K"] == k) for k in budgets]


def cell(x, lines):
    records = {line: [] for line in lines}
    for m0 in (64, 256):
        m = x[f"m{m0}"]
        for name, rho0 in (("reliable", .9), ("moderate", .5), ("chance", .125), ("false", 0.)):
            rho = x[name]
            if name in ("moderate", "chance") and "H2" not in lines:
                continue
            ks = (x["k6"], x["k12"], x["k24"], m) if name in ("reliable", "false") else (m,)
            rows = condition(f"{m0}-{rho0}", m, x["kinds"], rho, x["advantage"], x["noise"],
                             x["short"], x["long"], x["histories"], x["batch"], ks)
            for ordinal, row in enumerate(rows):
                k, scores = row["K"], row["scores"]
                def add(line, pair, margin):
                    left, right = (("channel", "even"), ("long", "channel"), ("long", "even"))[pair]
                    delta = {key: scores[left][key]-scores[right][key] for key in ("mean", "exact")}
                    records[line].append(dict(**row, cue=name, delta=delta, sd=row["spread"][pair], margin=margin))
                c, e, h = (scores[rule]["mean"] for rule in ("channel", "even", "long"))
                if "H1" in lines and name == "reliable" and ordinal == 0:
                    add("H1", 0, c-e)
                if "H2" in lines:
                    if k == m:
                        assert all(s["mean"] == 1 for s in scores.values())
                        add("H2", 0, 0.)
                    elif name == "false":
                        add("H2", 0, e-c)
                if "H3" in lines:
                    if name == "reliable":
                        add("H3", 1, x["gap"]-abs(h-c))
                    if name == "false":
                        add("H3", 2, x["gap"]+h-e)
    out = {}
    for line, rows in records.items():
        assert len(rows) == {"H1": 2, "H2": 14, "H3": 16}[line]
        tight = min((r for r in rows if r["M"] != r["K"]), key=lambda r: r["margin"])
        ok = tight["margin"] >= 0 if line == "H3" else tight["margin"] > 0
        sample = (f"M {tight['M']}, K {tight['K']}, ρ {tight['rho']:g} · "
                  f"{tight['delta']['mean']:+.5f} ({tight['sd']:.5f})")
        out[line] = dict(met=ok, rows=rows, sample=sample, reference=f"{tight['delta']['exact']:+.5f}")
    return out


def match(anchor, old):
    for line, z in anchor.items():
        for r in z["rows"]:
            row = next(a for a in old["rows"] if all(a[j] == r[j] for j in ("M", "K", "rho")))
            for key, stat in r["scores"].items():
                rule = {"short": "habit20", "long": "habit200"}.get(key, key)
                for k, value in stat.items():
                    verify("published_"+line, value, row[rule][k])
