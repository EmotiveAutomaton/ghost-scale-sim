"""A. Exact upper envelopes, independent Bayes risks and matched V33 library."""
import math
from importlib.metadata import version

import numpy as np
from scipy.optimize import brentq

from .exact import source_checks, enumerate_source, plan, belief_tree


def risk_gain(grid, n, r, price):
    def risk(left, right):
        mass = left+right
        prob = np.divide(right, mass, out=np.zeros_like(mass), where=mass > 0)
        act = prob if not n else np.rint(prob*(n-1))/(n-1)
        return left*act**2+right*(1-act)**2
    p = grid
    return risk(1-p, p) - risk((1-p)*r, p*(1-r)) - risk((1-p)*(1-r), p*r) - price


def hull(n, r, c):
    settings = np.linspace(0., 1., n)
    lines = []
    for a in settings:
        lines.append((a*a-(1-a)**2, -a*a, False))
        for b in settings:
            l = -(r*a*a+(1-r)*b*b)-c
            h = -((1-r)*(1-a)**2+r*(1-b)**2)-c
            lines.append((h-l, l, True))
    stack = []
    for m, b, inspect in sorted(lines, key=lambda x: (x[0], -x[1], x[2])):
        if stack and m == stack[-1][0]:
            continue
        while stack:
            slope, intercept, _, start = stack[-1]
            point = (intercept-b)/(m-slope)
            if point > start:
                break
            stack.pop()
        stack.append((m, b, inspect, point if stack else -math.inf))
    intervals = []
    for j, (_, _, inspect, lo) in enumerate(stack):
        hi = stack[j+1][3] if j+1 < len(stack) else 1.
        lo, hi = max(0, lo), min(1, hi)
        if inspect and hi-lo > 1e-12:
            if intervals and abs(lo-intervals[-1][1]) < 1e-12:
                intervals[-1][1] = hi
            else:
                intervals.append([lo, hi])
    return intervals


def envelope(n, r, price):
    if n:
        intervals = hull(n, r, price)
    elif risk_gain(np.array([.5]), n, r, price)[0] > 0:
        root = brentq(lambda p: float(risk_gain(np.asarray(p), n, r, price)), 0, .5)
        intervals = [[root, 1-root]]
    else:
        intervals = []
    grid = np.linspace(0., 1., 2001)
    margin = risk_gain(grid, n, r, price)
    pick = np.zeros_like(grid, dtype=bool)
    for lo, hi in intervals:
        pick |= (lo < grid) & (grid < hi)
    mismatch = int(np.sum((pick != (margin > 0)) & (abs(margin) > 1e-10)))
    return dict(settings=n or "continuous", accuracy=r, price=price, count=len(intervals),
                length=sum(b-a for a,b in intervals), support=intervals, mismatches=mismatch,
                positive=int((margin > 1e-10).sum()), tied=int((abs(margin) <= 1e-10).sum()),
                negative=int((margin < -1e-10).sum()))


def library():
    from ..v33.agents import after_event, choose
    errors = []
    for event in "RS":
        for hit in range(2):
            for agent in ("o", "a", "c"):
                for bonus in (0., 1.5):
                    p, _ = choose(after_event("equal", event, hit), "obstacle", agent, bonus)
                    g = 4*math.exp(-13/20) if agent == "a" else 4
                    weights = np.exp([-g*.2, -g*.2, 0.])
                    if agent == "c":
                        weights["RS".index(event)] *= math.exp(bonus)
                    errors.append(float(max(abs(p-weights/weights.sum()))))
    assert max(errors) < 1e-10
    return dict(version=version("inferactively-pymdp"), cases=len(errors), maximum_error=max(errors))


def controls():
    checks = source_checks()
    assert envelope(17, .50, .00001)["count"] == 0
    assert [envelope(17, r, .00001)["count"] for r in (.5,.51,.55,.60,.75)] == [0,16,7,3,1]
    rows = [envelope(17, .55, c) for c in (.0005, .001)]
    assert [z["count"] for z in rows] == [5,7] and rows[0]["length"] > rows[1]["length"]
    assert all(abs(z["length"]-v)<.0001 for z,v in zip(rows,(.7221,.6029)))
    return dict(source=checks, library=library(), envelope="known counts and falling coverage")


def measure(phase):
    data = [envelope(n,r,c) for n in (2,3,5,9,17,33,0)
            for r in (.5,.51,.55,.6,.75) for c in (.00001,.0005,.001)]
    cross = (.796-.7806)/.096
    rows = [dict(q=q, values=enumerate_source(q), no_fallback=enumerate_source(q, fallback=False))
            for q in (0,.1,.16,cross,.2,.5,1)]
    fixed = max((rows[0]["values"][k]+rows[-1]["values"][k])/2 for k in ("act","repeat","archive"))
    informed = sum(max(rows[i]["values"].values()) for i in (0,-1))/2
    horizon = []
    for n in (1,8,14,15,16,32):
        v, a = plan(n)
        paid, act = belief_tree(n, paid=True)
        horizon.append(dict(steps=n, first=a, per_step=v/n, payoff_first=act, payoff_per_step=paid/n))
    return dict(units={"A-source":"exact", "A-envelope":"exact"}, sources=rows,
                cross=cross, fixed=fixed, informed=informed, gain=informed-fixed,
                envelopes=data, finite_horizon=horizon)


def verify(z):
    assert abs(z["gain"]-.0077)<1e-10 and abs(z["fixed"]-.7806)<1e-10
    assert len(z["envelopes"]) == 105
    assert all(r["mismatches"]==0 and r["positive"]+r["negative"]+r["tied"]==2001 for r in z["envelopes"])
    for row in z["finite_horizon"]:
        assert abs(belief_tree(row["steps"])[0]/row["steps"]-row["per_step"]) < 1e-10
    return dict(bayes_grid=210105, independent_history=True, errors=0)
