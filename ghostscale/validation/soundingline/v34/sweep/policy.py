"""One-step joint observations with separate prices and an analytic check."""
from functools import lru_cache
import math

import numpy as np
from pymdp.legacy import control, utils
from scipy.special import softmax

from ...v33.agents import POLICIES
from ..core import verify


def independent(gain, push, call, p, q):
    # Integrate log utility and information directly over the two outcomes.
    # The pinned library truncates states below exp(-16) for information only.
    eps, small = 1e-16, math.exp(-16)
    z = 1 + (math.exp(-push) + math.exp(-call))*(1+math.exp(gain))

    def utility(v):
        return math.log((math.exp(v) + z*eps)/(1 + z*eps))

    def action(cost, r):
        information = sum(t*(math.log1p(small)-math.log(t+eps)) for t in (r, 1-r) if t > small)
        return ((1-r)*utility(-cost) + r*utility(gain-cost) + information - math.log1p(small))

    return np.array([action(push, p), action(call, q), 0.])


@lru_cache(None)
def scores(gain, push, call, p, q):
    # Price is part of the observed outcome, even when an attempted repair fails.
    a, b, state, pref = (utils.obj_array(1) for _ in range(4))
    a[0] = np.eye(5)
    b[0] = np.repeat(np.eye(5)[:, :, None], 3, axis=2)
    state[0] = np.array([1., 0., 0., 0., 0.])
    b[0][:, 0, 0] = [0, 1-p, p, 0, 0]
    b[0][:, 0, 1] = [0, 0, 0, 1-q, q]
    pref[0] = np.array([0., -push, gain-push, -call, gain-call])
    _, g = control.update_posterior_policies(state, a, b, pref, POLICIES, gamma=1.,
                                              use_utility=True, use_states_info_gain=True)
    ref = independent(gain, push, call, p, q)
    verify("utility_and_information", g-g[2], ref)
    return g-g[2], ref


def base(x, level, p=0., q=0., valence=False):
    gain = x["weight"]*((4-level)**2 - (4-min(level+x.get("repair", 1), x["start"]))**2)
    g, ref = scores(gain, x["push"], x["call"], p, q)
    temp = x["precision"]
    if valence:
        burden = x["weight"]*((4-level)**2 + 4*(4-x["start"])**2)
        temp *= math.exp(-burden/x["decay"])
    return temp*g, temp*ref


def fixed(x, level, agent, event, bonus, p=0., q=0.):
    logits, ref = base(x, level, p, q, agent in ("a", "e"))
    if agent in ("c", "e") and level < x["start"]:
        logits[event] += bonus
        ref[event] += bonus
    a = softmax(logits)
    mass = np.exp(ref)
    b = mass / math.fsum(mass)
    verify("fixed_policy", a, b)
    return a, b


def controls(x):
    level = x["start"]-x["loss"]
    verify("free_policy", scores(0., 0., 0., 0., 0.)[0], 0.)
    verify("known_gain", scores(5., .2, .2, 1., 0.)[0], [4.8, -.2, 0.])
    for agent, original in (("c", "o"), ("e", "a")):
        for kind in (0, 1):
            z = dict(x, decay=20)
            verify("empty_"+agent, fixed(z, level, agent, kind, 0)[0],
                   fixed(z, level, original, kind, 0)[1])
