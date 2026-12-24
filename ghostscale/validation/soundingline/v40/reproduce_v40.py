"""This is a demonstration in a made world, not evidence about people."""

"""Run with Python 3 and the two published result paths. No project imports."""
import hashlib
import itertools
import json
import math
import sys
from functools import lru_cache
from pathlib import Path


def ensure(ok, label):
    if not ok:
        raise ValueError(label)


def state(r, h, w):
    x = [(3, 2, 2)[r]] * 5
    x[h] = (5, 4, 3)[r]
    if r == 2:
        x[2 if h != 2 else 1] = 1
        x[4] = 1
    if w == 1:
        x[3] = 0
    elif w == 2:
        x[h] = (4, 2, 1)[r]
    cost = sum(a * a for a in x) + (x[3] ** 2 if r == 2 else 0)
    return tuple(x), cost


def normalized(raw):
    mass = [math.exp(v - max(raw)) for v in raw]
    return [v / math.fsum(mass) for v in mass]


def mend(r, h, m):
    x, d = state(r, h, 0)
    amount = math.sqrt(d) - math.sqrt(d - x[h] ** 2) if m == 2 else x[h] ** 2
    return normalized([4 * amount, 0.0, 0.0, 0.0, 0.0])


def pairs(g):
    return [(h, e) for h in range(3 - g, 3) for e in (0, 1)]


def traits(x, r, e):
    return [1.0] + [v / (6 - r) for v in x] + [(-1.0, 1.0)[e]]


def feedback(g, h, e, w):
    y = [0.0] * (g + 2)
    if w == 2:
        return y
    if h == 0:
        y[1] = 1.0
    if h == 1:
        y[-2 if e else 0] = 1.0
    if h == 2:
        y[-3] = 1.0
    if e == 0 and h != 1:
        y[0] = 0.35
    return y


def gate(r, d):
    return max(0.0, min(1.0, (d - (52, 20, 15)[r]) / (9, 12, 8)[r]))


@lru_cache(None)
def train(g, r, u, held):
    choices = [
        (h, e, w) for w in ([0] if held >= 0 else [0, 1, 2]) for h, e in pairs(g) if 2 * h + e != held
    ]
    k = g + 2
    ev = [[0.0] * k for _ in (0, 1)]
    weight = [1.0, 1.0]
    total = {}
    count = {}
    aug = [[float(i == j) * 0.25 for j in range(7 + k)] for i in range(7)]
    for h, e, w in itertools.islice(itertools.cycle(choices), u):
        x, d = state(r, h, w)
        a = gate(r, d)
        reward = feedback(g, h, e, w)
        weight[e] += a * a
        tab = total.setdefault((x, e), [0.0] * k)
        count[x, e] = count.get((x, e), 1) + 1
        for i, v in enumerate(reward):
            ev[e][i] += a * v
            tab[i] += v
        z = traits(x, r, e)
        for i, left in enumerate(z):
            for j, right in enumerate(z + reward):
                aug[i][j] += left * right
    # Independent elimination on the augmented normal equations.
    for j in range(7):
        pivot = max(range(j, 7), key=lambda t: abs(aug[t][j]))
        aug[j], aug[pivot] = aug[pivot], aug[j]
        aug[j] = [v / aug[j][j] for v in aug[j]]
        for i in range(7):
            if i != j:
                aug[i] = [v - aug[i][j] * b for v, b in zip(aug[i], aug[j])]
    return (
        [[v / weight[i] for v in z] for i, z in enumerate(ev)],
        {z: [a / count[z] for a in t] for z, t in total.items()},
        [t[7:] for t in aug],
    )


def inverse(prob, g, o):
    return [prob[(j + o + 1) % (g + 2)] for j in range(g + 2)]


def policy(addr, steps=1, bonus=1.5):
    g, r, h, e, w, o, u, m, held = addr
    x, d = state(r, h, w)
    k = g + 2
    gamma = 4 if m in (0, 2) else 4 * math.exp(((61, 32, 23)[r] - d) / 20)
    bias = [0.0] * k
    if m == 8:
        bias = feedback(g, h, e, w)
    if 3 <= m <= 7:
        ev, tab, coef = train(g, r, u, held)
        if m in (3, 4):
            bias = [gate(r, d) * v for v in ev[e]]
        elif m in (5, 6):
            bias = tab.get((x, e), bias)
        else:
            bias = [math.fsum(a * b for a, b in zip(col, traits(x, r, e))) for col in zip(*coef)]
    cost = [0.15, 0.2, 0.25, 0.2][: k - 1]
    cost = [cost[(j - o) % (k - 1)] for j in range(k - 1)] + [0.0]
    if o == -1 or (g == 2 and o == 3):
        cost = [0.20] * (k - 1) + [0.0]
    pred = []
    for t in range(steps):
        strength = bonus * (0.9**t if 3 <= m <= 7 else 1.0) / 4
        scores = []
        for i in range(k):
            j = (i - o - 1) % k
            scores.append(gamma * (strength * bias[i if m in (3, 5) else j] - cost[j]))
        pred.append(normalized(scores))
    return pred


@lru_cache(None)
def types(k, n):
    if k == 1:
        return (((n,), 1),)
    return tuple(((a,) + v, math.comb(n, a) * m) for a in range(n + 1) for v, m in types(k - 1, n - a))


@lru_cache(None)
def observer(p, g, n):
    if all(p[i] == p[i % 2] for i in range(len(p))) and p[0] == p[1]:
        return (1 / g, 0.5)
    coeff = [[[x**j for j in range(n + 1)] for x in law] for law in p]
    hn = []
    en = []
    for cnt, mult in types(g + 2, n):
        if g == 2:
            a, b, c, d = cnt
            q = [v[0][a] * v[1][b] * v[2][c] * v[3][d] for v in coeff]
            hn.append(mult * max(q[0] + q[1], q[2] + q[3]))
            en.append(mult * max(q[0] + q[2], q[1] + q[3]))
        else:
            a, b, c, d, f = cnt
            q = [v[0][a] * v[1][b] * v[2][c] * v[3][d] * v[4][f] for v in coeff]
            hn.append(mult * max(q[0] + q[1], q[2] + q[3], q[4] + q[5]))
            en.append(mult * max(q[0] + q[2] + q[4], q[1] + q[3] + q[5]))
    return (math.fsum(hn) / (2 * g), math.fsum(en) / (2 * g))


def canonical(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode()


def check(a, b):
    if isinstance(a, dict):
        ensure(set(a) == set(b), "field roster")
        return max((check(a[k], b[k]) for k in a), default=0.0)
    if isinstance(a, (list, tuple)):
        ensure(len(a) == len(b), "wrong width")
        return max((check(x, y) for x, y in zip(a, b)), default=0.0)
    if isinstance(a, str) or a is None:
        ensure(a == b, "wrong label")
        return 0.0
    ensure(math.isfinite(b), "nonfinite")
    return abs(a - b)


def score(x, p):
    top = next(j for j, v in enumerate(p) if v >= max(p) - 1.0e-12)
    return [
        -math.fsum(a * math.log(b) for a, b in zip(x, p)),
        1 + math.fsum(b * (b - 2 * a) for a, b in zip(x, p)),
        abs(x[top] - p[top]),
    ]


def frequency(counts, k, n=40000):
    ensure(
        len(counts) == k and all(type(x) == int and 0 <= x <= n for x in counts) and sum(counts) == n,
        "invalid counts",
    )
    return [x / n for x in counts]


def interaction(groups, g):
    return math.fsum(
        (1 if h == 2 else -1) * (1 if e == 1 else -1) * (1 if w == 1 else -1) * groups[h, e, w][g - 1]
        for h, e, w in itertools.product((1, 2), (0, 1), (1, 2))
    )


def keys(unit):
    if unit == "J1":
        for g in (2, 3):
            for h, e in pairs(g):
                for r, w, o, u, m in itertools.product(
                    range(3), range(3), range(4), (0, 20, 80, 200), range(9)
                ):
                    yield (g, r, h, e, w, o, u, m, -1)
    else:
        for i, (h, e) in enumerate(pairs(3)):
            for j, o, u, m in itertools.product(range(4), range(4), (20, 80, 200), range(9)):
                a, b = pairs(3)[(i + 1) % 6] if j == 3 else (h, e)
                yield (3, 0, a, b, j % 3, o, u, m, i)


def inspect(table, unit):
    ensure(
        table["unit"] == unit and table["panels"] == 200 and table["participants"] == 200,
        "sampling plan",
    )
    wanted = set(keys(unit))
    err = 0.0
    groups = {}
    three = {}
    for row in table["rows"]:
        addr = tuple(row["id"])
        ensure(addr in wanted, "unexpected or repeated cell")
        wanted.remove(addr)
        g, r, h, e, w, o, u, m, held = addr
        k = g + 2
        p = policy(addr, 1 if unit == "J1" else 20)
        ref = policy((*addr[:7], 8, held))[0]
        err = max(err, check(p, row["p"]))
        if unit == "J1":
            s = state(r, h, w)
            v = inverse(p[0], g, o)
            own, actual, noisy = [frequency(x, k) for x in row["counts"]]
            measurements = [
                score(actual, p[0]),
                score(noisy, p[0]),
                score(ref, p[0]),
                score([0.85 * x + 0.15 / k for x in ref], p[0]),
            ]
            scalar = policy((*addr[:7], 1, held))[0]
            metrics = [
                measurements[2][0] - score(ref, ref)[0],
                score(actual, scalar)[0] - measurements[0][0],
            ]
            err = max(
                err,
                check([s[1], sum(s[0]), math.sqrt(s[1])], row["burden"]),
                check(measurements, row["scores"]),
                check(metrics, row["contrasts"]),
            )
            groups.setdefault((g, r, w, o, u, m), {})[h, e] = v
            three.setdefault((g, r, o, u, m), {})[h, e, w] = v
        else:
            ensure(len(row["counts"]) == 20, "turn count")
            trial = [score(frequency(x, k), q)[0] for x, q in zip(row["counts"], p)]
            exact = [score(ref, q)[0] for q in p]
            err = max(
                err,
                check(exact, row["expected"]),
                check(trial, row["observed"]),
                check([a - score(ref, ref)[0] for a in exact], row["regret"]),
            )
    ensure(not wanted, "missing cells")
    if unit == "J1":
        controls = table["controls"]
        ensure(
            controls["n"] == 200 and len(controls["zero"]) == len(controls["scalar"]) == 200,
            "wrong control size",
        )
        ensure(
            controls["pooled"] == sum(controls["calls"])
            and controls["passed"] == (max(controls["calls"]) <= 20 and controls["pooled"] <= 35),
            "wrong gate",
        )
        ensure(len(table["participant_interaction"]) == 3, "cluster interval")
        for row in table["observer"]:
            key = tuple(row["id"])
            g = key[0]
            block = groups.pop(key)
            P = tuple(tuple(block[h, e]) for h, e in pairs(g))
            err = max(err, check([observer(P, g, n) for n in (1, 5, 20)], row["accuracy"]))
        ensure(not groups, "missing observer")
        for row in table["matched"]:
            key = tuple(row["id"])
            g = key[0]
            block = three.pop(key)
            tv = [
                sum(abs(x - y) for x, y in zip(block[h, e, 1], block[h, e, 2])) / 2 for h, e in pairs(g)
            ]
            odds = [v[g - 1] / v[g] for v in (block[2, 1, 1], block[1, 1, 1])]
            err = max(
                err,
                check(tv, row["tv"]),
                check(odds, row["help_odds"]),
                check(interaction(block, g), row["triple"]),
            )
        ensure(not three, "missing matched rows")
    expected = table["digest"]
    ensure(
        hashlib.sha256(canonical({k: v for k, v in table.items() if k != "digest"})).hexdigest()
        == expected,
        "table digest",
    )
    ensure(err < 1e-11, f"{unit} analytic mismatch {err}")
    return dict(rows=len(table["rows"]), maximum=err)


def main(argv):
    ensure(len(argv) == 2, "supply J1_CELLS.json and J2_TRANSFER.json")
    result = {}
    for u, name in zip(("J1", "J2"), argv):
        result[u] = inspect(json.loads(Path(name).read_bytes()), u)
    result["maximum"] = max(result[u]["maximum"] for u in ("J1", "J2"))
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main(sys.argv[1:])
