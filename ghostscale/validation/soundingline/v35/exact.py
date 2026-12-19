"""Two-reading enumeration and a finite-horizon belief planner."""
from functools import lru_cache
from itertools import product
from math import isclose


def enumerate_source(q, reliable=.8, flip=False, fallback=True):
    if not 0 <= q <= 1:
        raise ValueError("copy probability")
    values = {}
    for name, cost, rate in (("act", 0., None), ("repeat", .02, reliable), ("archive", .03, .78)):
        joint = {}
        for side, first, second in product(range(2), repeat=3):
            p1 = reliable if side == first else 1-reliable
            if name == "act":
                p2 = float(second == 0)
            else:
                p2 = rate if side == second else 1-rate
                if name == "repeat":
                    p2 = q*(first == second)+(1-q)*p2
            seen = first ^ int(flip), second ^ int(flip)
            mass = joint.setdefault(seen, [0., 0.])
            mass[side] += .5*p1*p2
        values[name] = sum(max(.90*max(row), .75*sum(row) if fallback else 0)
                           for row in joint.values())-cost
    return values


def formula(q):
    return dict(act=.75, repeat=max(.73, .796-.096*q), archive=.7806)


@lru_cache(None)
def plan(n, k=0):
    if n == 0:
        return 0., "end"
    q = 1/(1+.68**k)
    same = .68+.32*q
    repeat = formula(q)["repeat"]+same*plan(n-1, k+1)[0]+(1-same)*.796*(n-1)
    return max((repeat, "repeat"), (.7806+plan(n-1, k)[0], "archive"))


@lru_cache(None)
def belief_tree(n, right=0, wrong=0, paid=False):
    """Accumulate unnormalized likelihoods. A correct or wrong paid guess
    distinguishes the two kinds of agreement only after a directional choice.
    A fallback or a hidden outcome gives just one agreement observation.
    """
    if not n:
        return 0., "end"
    # right counts revealed correct guesses, wrong counts revealed errors.
    return _tree(n, right, wrong, 0, paid)


@lru_cache(None)
def _tree(n, right, wrong, hidden, paid):
    if not n:
        return 0., "end"
    odds = .8**right * .2**wrong * .68**hidden
    independent = odds/(1+odds)
    # Joint probabilities of agreement and a correct / incorrect first reading.
    good = independent*.64 + (1-independent)*.8
    bad = independent*.04 + (1-independent)*.2
    disagree = independent*.32
    side = .9*good > .75*(good+bad)
    future = lambda a, b, c: _tree(n-1, a, b, c, paid)[0]
    archive = .7806 + future(right, wrong, hidden)
    repeat = max(.9*good, .75*(good+bad)) + .75*disagree - .02
    repeat += disagree*(n-1)*.796
    if paid and side:
        repeat += good*future(right+1, wrong, hidden)+bad*future(right, wrong+1, hidden)
    else:
        repeat += (good+bad)*future(right, wrong, hidden+1)
    return max((archive, "archive"), (repeat, "repeat"))


def history(events, cutoff):
    past = {}
    for event in events:
        if event["time"] >= cutoff:
            continue
        if event["id"] in past or event["revision"] != 1:
            raise ValueError("duplicate event or stale revision")
        past[event["id"]] = event["agree"]
    return 0. if False in past.values() else 1/(1+.68**sum(v is True for v in past.values()))


def source_checks():
    cross = (.796-.7806)/.096
    assert isclose(cross, .1604166666666667, abs_tol=1e-12, rel_tol=0)
    gap = 0.
    for q in [0., .1, .16, cross, .2, .5, 1.]:
        for flip in (True, False):
            for k, v in enumerate_source(q, flip=flip).items():
                gap = max(gap, abs(v-formula(q)[k]))
    assert gap < 1e-10
    no = enumerate_source(0., fallback=False)
    assert abs(no["repeat"]+.02-no["act"]) < 1e-10
    assert max(formula(.5), key=formula(.5).get) == "archive"
    events = [dict(id=0, revision=1, time=0, agree=True), dict(id=1, revision=1, time=1, agree=None)]
    result = history(events, 1)
    assert history(events[::-1], 2) == result == history([events[0], dict(events[1], agree=False)], 1)
    for broken in (events+[events[0]], [dict(events[0], revision=0)]):
        try:
            history(broken, 2)
        except ValueError:
            continue
        raise AssertionError("invalid history accepted")
    for n in range(1, 33):
        assert abs(plan(n)[0]-belief_tree(n)[0]) < 1e-10 and plan(n)[1] == belief_tree(n)[1]
    assert next(n for n in range(1, 33) if plan(n)[1] == "repeat") == 15
    assert abs(plan(32)[0]/32-.7824433) < 5.1e-8
    return dict(live="source crossover", placebo="no fallback", broken="stale and duplicate rejected",
                maximum_error=gap, cutoff_invariant=True, horizon=15)
