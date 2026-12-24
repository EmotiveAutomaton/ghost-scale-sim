"""This is a demonstration in a made world, not evidence about people."""

from functools import lru_cache
from itertools import product
import math
import numpy as np

MODELS = (
    "o",
    "a",
    "b",
    "z_scalar_event_act",
    "z_scalar_event_feat",
    "z_state_act",
    "z_state_feat",
    "z_state_feat_additive",
    "option-channel-pomdp",
)
ACTIONS = ("confront_rule", "probe_solo", "call_ally", "withdraw_alone", "bypass_free")
NEEDS = ("Competence", "Status", "Belonging")
REG = ("W-D", "W-L1", "W-BOTH")
ARMS = ("none", "elsewhere", "restore")
PRACTICE = (0, 20, 80, 200)
ALL = range(9)


def require(test, label):
    if not test:
        raise ValueError(label)


def pairs(g):
    return tuple(product(range(3 - g, 3), range(2)))


def cells(unit):
    if unit == "J1":
        for g in (2, 3):
            for r, (h, e), w, o, u, m in product(range(3), pairs(g), range(3), range(4), PRACTICE, ALL):
                yield (g, r, h, e, w, o, u, m, -1)
    elif unit == "J2":
        for i, (h, e) in enumerate(pairs(3)):
            for test, o, u, m in product(range(4), range(4), PRACTICE[1:], ALL):
                a, b = pairs(3)[(i + 1) % 6] if test == 3 else (h, e)
                yield (3, 0, a, b, test % 3, o, u, m, i)
    elif unit == "J3":
        yield from product(range(3), range(2), range(3), range(4), (6, 8))
    elif unit == "J4":
        yield from product(range(3), range(4), PRACTICE, ALL)
    elif unit == "R1":
        yield from product(
            (0.25, 0.5, 0.75, 1.0, 1.5, 2.25, 3.0), (-0.1, -0.05, 0.0, 0.05, 0.1), (0.75, 1.5, 3.0)
        )
    elif unit == "R2":
        yield from product((0.0, 0.25, 0.5, 0.75, 1.0, 1.5), (1, 2), (0, 1))
    elif unit == "R3":
        yield from product((0.0, 1.0, 3.0, 6.0), (0.0, 0.1, 0.25, 0.5), (0, 1))


@lru_cache(None)
def geometry(r, h, w):
    t = (6.0, 5.0, 4.0)[r]
    ref = (4.0, 2.0, 2.0)[r]
    x = np.full(5, 3.0 if r == 0 else 2.0)
    x[h] = (5.0, 4.0, 3.0)[r]
    weights = np.ones(5)
    if r == 2:
        x[max(i for i in range(3) if i != h)] = 1.0
        x[4] = 1.0
        weights[3] = 2.0
    start = weights @ x**2
    if w == 1:
        x[3] = 0.0
    if w == 2:
        x[h] = (4.0, 2.0, 1.0)[r]
    D = weights @ x**2
    end = (52.0, 20.0, 15.0)[r]
    return dict(
        gaps=x.tolist(),
        levels=(t - x).tolist(),
        D=D,
        L=x.sum(),
        root=np.sqrt(D),
        base=start,
        open=bool(x[h] > ref),
        urgency=np.clip((D - end) / (start - end), 0, 1),
        gamma=4 * math.exp((start - D) / 20),
    )


@lru_cache(None)
def obstacle(g, o):
    actions = (0, 2, 3, 4) if g == 2 else (0, 1, 2, 3, 4)
    if o == -1:
        return actions, np.arange(g + 2), np.array([0.2] * (g + 1) + [0.0])
    raw = [0.15, 0.20, 0.25] + ([0.20] if g == 3 else [])
    cost = np.roll(raw, o) if g == 3 or o < 3 else np.full(3, 0.2)
    return actions, np.roll(np.arange(g + 2), o + 1), np.r_[cost, 0.0]


@lru_cache(None)
def target(g, h, e, inv=False):
    result = np.zeros(5)
    if inv and not e:
        result[3] = 1
        result[0] = -2
    else:
        result[(1, 3 if e else 0, 2)[h]] = 1
        if not e and h != 1:
            result[0] = 0.35
    return result[list(obstacle(g, -1)[0])]


def covariate(state, r, e):
    return np.r_[1.0, np.array(state["gaps"]) / (6, 5, 4)[r], 2 * e - 1]


@lru_cache(None)
def fit(g, r, u, held, inv=False):
    # Balanced full-information feedback on Obs-Train, once for the entire fold.
    schedule = [
        (h, e, w) for w in (range(3) if held < 0 else [0]) for h, e in pairs(g) if 2 * h + e != held
    ]
    dim = g + 2
    tab = {}
    counts = {}
    rhs = np.zeros((2, dim))
    normal = np.ones(2)
    gram = np.eye(7) * 0.25
    xy = np.zeros((7, dim))
    for i in range(u):
        h, e, w = schedule[i % len(schedule)]
        s = geometry(r, h, w)
        y = target(g, h, e, inv) * s["open"]
        k = (tuple(s["gaps"]), e)
        tab[k] = tab.get(k, 0) + y
        counts[k] = counts.get(k, 0) + 1
        a = s["urgency"]
        normal[e] += a * a
        rhs[e] += a * y
        x = covariate(s, r, e)
        gram += np.outer(x, x)
        xy += np.outer(x, y)
    return (
        rhs / normal[:, None],
        {k: v / (1 + counts[k]) for k, v in tab.items()},
        np.linalg.solve(gram, xy),
    )


def soft(z):
    a = np.exp(z - np.max(z, axis=-1, keepdims=True))
    return a / a.sum(axis=-1, keepdims=True)


@lru_cache(None)
def policy_components(g, r, h, e, w, o, u, m, held, inv=False):
    s = geometry(r, h, w)
    actions, perm, cost = obstacle(g, o)
    gamma = s["gamma"] if m not in (0, 2) else 4.0
    b = np.zeros(g + 2)
    if m == 8:
        b = target(g, h, e) * s["open"]
    if 3 <= m <= 7:
        event, table, coef = fit(g, r, u, held, inv)
        if m in (3, 4):
            b = event[e] * s["urgency"]
        if m in (5, 6):
            b = table.get((tuple(s["gaps"]), e), b)
        if m == 7:
            b = covariate(s, r, e) @ coef
    if m not in (3, 5):
        b = b[perm]
    return -gamma * cost[perm], b * gamma / 4.0


def policy(addr, bonus=1.5, steps=1, inv=False):
    base, weight = policy_components(*addr, inv)
    scale = 0.9 ** np.arange(steps) if 3 <= addr[7] <= 7 else np.ones(steps)
    return soft(base + bonus * scale[:, None] * weight)


def feature(p, g, o):
    return np.asarray(p)[..., np.argsort(obstacle(g, o)[1])]


def legacy(values, slots, gamma, habit=None):
    from pymdp.legacy.agent import Agent

    def obj(x):
        a = np.empty(1, dtype=object)
        a[0] = x
        return a

    n = len(values)
    A = np.eye(n)
    B = np.repeat(A[:, slots][:, None, :], n, axis=1)
    agent = Agent(
        A=obj(A),
        B=obj(B),
        C=obj(np.asarray(values)),
        D=obj(A[0]),
        gamma=gamma,
        E=habit,
        use_states_info_gain=False,
        policy_len=1,
    )
    agent.infer_states((0,))
    post, _ = agent.infer_policies()
    agent.action = np.array([post.argmax()])
    agent.step_time()
    require(agent.curr_timestep == 1, "legacy time")
    return post


def direct(r, h, m):
    s = geometry(r, h, 0)
    D = s["D"]
    new = D - s["gaps"][h] ** 2
    benefit = np.sqrt(D) - np.sqrt(new) if m == 2 else D - new
    return np.array([benefit, 0, 0, 0, 0])


@lru_cache(None)
def multinomial(k, n):
    def compose(d, left):
        if d == 1:
            yield (left,)
            return
        for i in range(left + 1):
            for rest in compose(d - 1, left - i):
                yield (i,) + rest

    counts = np.array(list(compose(k, n)), dtype=np.int64)
    fact = np.array([float(math.factorial(j)) for j in range(n + 1)])
    return counts, math.factorial(n) / fact[counts].prod(axis=1)


def decode(prob, g, n):
    counts, weights = multinomial(g + 2, n)
    like = np.exp(counts @ np.log(prob).T).reshape(-1, g, 2)
    return [weights @ like.sum(2).max(1) / (g * 2), weights @ like.sum(1).max(1) / (g * 2)]


def j0():
    from . import reproduce_v40 as other

    err = 0.0
    mend = 1.0
    red = 0.0
    swap = 0.0
    slot = []
    endpoints = []
    for r, h in product(range(3), range(3)):
        a, z = [geometry(r, h, w) for w in (1, 2)]
        if r != 1:
            require(
                a["D"] == z["D"] == (52 if r == 0 else 15) and a["root"] == z["root"], "matched burden"
            )
        if r:
            require(a["L"] == z["L"] == (10 if r == 1 else 7), "matched gap")
        endpoints.append([r, h, a["D"], z["D"], a["L"], z["L"]])
        for m in ALL:
            y = direct(r, h, m)
            post = legacy(y, np.arange(5), 4.0)
            err = max(err, np.max(abs(post - other.mend(r, h, m))))
            mend = min(mend, post[0])
    for g in (2, 3):
        for r, (h, e), w in product(range(3), pairs(g), range(3)):
            ids = (g, r, h, e, w, 1, 200)
            zero = policy((*ids, 8, -1), 0.0)[0]
            red = max(red, max(abs(zero - policy((*ids, 1, -1))[0])))
            if w == 0:
                require(np.array_equal(zero, policy((*ids, 0, -1))[0]), "baseline")
            a, slots, c = obstacle(g, 1)
            gamma = geometry(r, h, w)["gamma"]
            for m in ALL:
                key = (*ids, m, -1)
                base, b = policy_components(*key)
                v = -c.copy()
                habit = None
                if m in (3, 5):
                    habit = soft(1.5 * b)
                else:
                    v[slots] += 1.5 * b / gamma
                p = legacy(v, slots, 4.0 if m in (0, 2) else gamma, habit)
                err = max(err, max(abs(p - other.policy(key)[0])), max(abs(p - policy(key)[0])))
                if m in (4, 8):
                    invariant = soft(-gamma * c + 1.5 * b[np.argsort(slots)])
                    swap = max(swap, max(abs(feature(p, g, 1) - invariant)))
    # Equal effort isolates the swapped preference from effort rotation.
    for m in (3, 5):
        k = (3, 0, 1, 0, 0, -1, 200, m, -1)
        _, b = policy_components(*k)
        p = soft(1.5 * b)
        s = np.array([3, 1, 2, 0, 4])
        require(p[0] > p[3] and p[s][0] < p[s][3], "slot reversal")
        slot.append([m, p[0] - p[3], p[s][0] - p[s][3]])
    require(err < 1e-12 and mend >= 0.875 and red == 0 and swap < 1e-12, "J0")
    return dict(
        endpoints=endpoints,
        minimum_mend=mend,
        legacy_max=err,
        zero_bonus=red,
        feature_swap=swap,
        slot_swap=slot,
    )
