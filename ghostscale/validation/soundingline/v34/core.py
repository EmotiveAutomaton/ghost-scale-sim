"""Common V34 world model, independent one-step check, streams and trace."""
from functools import lru_cache
from hashlib import sha256
import json
import math
import zlib

import numpy as np
from scipy.special import softmax
from scipy.stats import t

AGENTS = ("o", "a", "c", "e", "f1", "f2")
BONUS = (1.5, .75, 3.)
WORLDS = 20
N = WORLDS * 200
IX = np.arange(N)
TOL = 1e-11
TRACE = sha256()
SEEDS = {}
ERR = {}


def track(*arrays):
    for x in arrays:
        a = np.ascontiguousarray(x)
        TRACE.update(str((a.shape, a.dtype.str)).encode())
        TRACE.update(a)


def streams(family, key):
    ids = [zlib.crc32(json.dumps(["V34", family, key, i], separators=(",", ":")).encode())
           for i in range(WORLDS)]
    SEEDS[key] = ids
    return [np.random.default_rng(v) for v in ids]


def random(family, key, *shape):
    return np.concatenate([r.random(shape) for r in streams(family, key)])


def verify(label, a, b, tolerance=TOL):
    err = float(np.max(np.abs(np.asarray(a) - b)))
    if not np.isfinite(err) or err > tolerance:
        raise ValueError((label, err, tolerance))
    ERR[label] = max(ERR.get(label, 0.), err)


def stat(worlds, exact=None):
    x = np.asarray(worlds)
    assert x.shape[0] == WORLDS
    out = {"mean": x.mean(axis=0).tolist(), "sd": x.std(axis=0, ddof=1).tolist()}
    if exact is not None:
        out["exact"] = np.asarray(exact).tolist()
    return out


def ci(x):
    z = stat(x)
    half = float(t.ppf(.975, 19)) * z["sd"] / math.sqrt(WORLDS)
    return [z["mean"] - half, z["mean"] + half]


def choose(p, u):
    return (u >= p[..., 0]).astype(np.int8) + (u >= p[..., 0] + p[..., 1]).astype(np.int8)


def reference(level, p, q):
    def value(chance):
        h = sum(-x * math.log(x) for x in (chance, 1-chance) if x)
        return chance * (7 - 2*level) - .2 + h
    return np.array([value(p), value(q), 0.])


@lru_cache(None)
def score(level, p, q):
    """One observed joint state for each of wait, paid failure and paid repair."""
    from pymdp.legacy import control, utils
    from ..v33.agents import POLICIES
    likelihood, kernel, belief, prefs = (utils.obj_array(1) for _ in range(4))
    likelihood[0] = np.eye(3)
    belief[0] = np.array([1., 0., 0.])
    kernel[0] = np.repeat(np.eye(3)[:, :, None], 3, axis=2)
    for action, prob in enumerate((p, q)):
        kernel[0][:, 0, action] = [0., 1-prob, prob]
    gain = (4 - level)**2 - (3 - level)**2
    prefs[0] = np.array([0., -.2, gain-.2])
    _, g = control.update_posterior_policies(belief, likelihood, kernel, prefs, POLICIES,
                                              gamma=1., use_utility=True, use_states_info_gain=True)
    verify("library_scores", g-g[2], reference(level, p, q))
    return g-g[2]


def gamma(agent, level=1):
    return 4*math.exp(-((4-level)**2 + 4)/20) if agent in ("a", "e") else 4.


def fixed(agent, bonus, event, hit, level=1, p=0., q=0., channel=True):
    prior = np.zeros(3)
    if channel and agent in ("c", "e"):
        prior[event] = bonus * (.5 if agent == "e" and event == 1 and hit == 0 else 1.)
    return softmax(gamma(agent, level) * score(level, p, q) + prior)


def analytic(agent, bonus, event, hit, level=1, p=0., q=0., channel=True):
    temperature = 4 * (math.exp(-((4-level)**2+4)*.05) if agent in ("a", "e") else 1)
    mass = [math.exp(temperature * v) for v in reference(level, p, q)]
    if agent in ("c", "e") and channel:
        mass[event] *= math.exp(bonus / (2 if (agent, event, hit) == ("e", 1, 0) else 1))
    return np.array(mass) / math.fsum(mass)


def empty_checks():
    from ..v33.agents import choose as old, after_event
    for event in range(2):
        for hit in range(2):
            for a, base in (("c", "o"), ("e", "a"), ("f1", "o"), ("f2", "o")):
                for p, q in ((0., 0.), ((.8, .2) if event == 0 else (.2, .8))):
                    verify("empty_" + a, fixed(a, 0, event, hit, 1, p, q),
                           analytic(base, 0, event, hit, 1, p, q))
            for a in ("o", "a", "c"):
                for bonus in BONUS:
                    old_p, _ = old(after_event("equal", "RS"[event], hit), "obstacle", a, bonus)
                    verify("v33_anchor", fixed(a, bonus, event, hit), old_p)
