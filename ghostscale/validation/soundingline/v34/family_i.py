"""I. Illustration with three helpers, private weights and a praise column."""
import numpy as np

from .core import random, stat, streams, track, verify

N = 2000
IX = np.arange(N)


def best(score, tie):
    return np.argmax(np.where(score == score.max(axis=1, keepdims=True), tie[:, :score.shape[1]], -1), axis=1)


def predict(level, beta, helper):
    gain = .5*np.maximum(2*(4-level)-1, 0)*beta[:, :5]
    return gain if helper == "needs" else np.column_stack((gain, beta[:, 5]))


def run():
    weights = .5+1.5*random("I", "weights", 100, 5)
    train = np.concatenate([r.permuted(np.tile(np.arange(6).repeat(2), (100, 1)), axis=1)
                            for r in streams("I", "order")])
    verify("balanced_training", np.sort(train, axis=1), np.arange(6).repeat(2), 0)
    noise = np.concatenate([r.normal(0, .5, (100, 60)) for r in streams("I", "noise")])
    success = random("I", "outcome", 100, 60) < .5
    tie = random("I", "ties", 100, 60, 6)
    explore = random("I", "explore", 100, 60) < .1
    alternative = (6*random("I", "alternative", 100, 60)).astype(int)
    track(weights, train, noise, success)
    # No praise coefficient and equal weights make both fitted menus favor help at level 2.
    x = np.full((4, 5), 2)
    b = np.tile([1.25]*5+[0.], (4, 1))
    verify("no_praise", predict(x, b, "priced")[:, :5], predict(x, b, "needs"), 0)
    verify("one_gain", predict(x, b, "needs"), 1.875, 0)
    verify("ceiling", predict(x+2, b, "priced"), 0, 0)
    out = []
    for p in (.1, .5, 1., 2.):
        for helper in ("number", "needs", "priced"):
            level = np.full((N, 5), 2)
            xx, xy, beta = (np.zeros((N, 6)) for _ in range(3))
            table = np.zeros((N, 6))
            counts = np.zeros_like(table)
            acts = np.zeros((N, 60), dtype=int)
            check_x = np.zeros((8, 60, 6))
            check_y = np.zeros((8, 60))
            for step in range(60):
                if step < 12:
                    a = train[:, step]
                elif helper == "number":
                    greedy = best(table/counts, tie[:, step])
                    a = np.where(explore[:, step], alternative[:, step], greedy)
                else:
                    a = best(predict(level, beta, helper), tie[:, step])
                acts[:, step] = a
                before = (4-level)**2
                up = (a < 5) & success[:, step]
                level[IX[up], a[up]] = np.minimum(4, level[IX[up], a[up]]+1)
                delta = before - (4-level)**2
                changed = (delta*weights).sum(axis=1)
                assert (changed[a == 5] == 0).all()
                pleasure = changed + (a == 5)*p*3.75 + noise[:, step]
                table[IX, a] += pleasure
                counts[IX, a] += 1
                design = np.column_stack([delta, a == 5])
                xx += design**2
                xy += design * pleasure[:, None]
                beta = np.divide(xy, xx, out=np.zeros_like(xx), where=xx > 0)
                check_x[:, step] = design[:8]
                check_y[:, step] = pleasure[:8]
                if helper != "number":
                    for i in range(8):
                        ref = np.linalg.lstsq(check_x[i, :step+1], check_y[i, :step+1], rcond=None)[0]
                        verify("least_squares", beta[i], ref)
            track(acts, level, beta, counts)
            verify("first_twelve", acts[:, :12], train, 0)
            final = (((4-level)**2)*weights).sum(axis=1)
            verify("score", final, (weights @ np.full(5, 4.)) - ((4-(4-level)**2)*weights).sum(axis=1))
            late = (acts[:, 40:] == 5).reshape(20, -1).mean(axis=1)
            out.append(dict(p=p, helper=helper, praise=stat(late, 0 if helper == "needs" else None),
                            burden=stat(final.reshape(20, 100).mean(axis=1))))
    n, h, _ = out[-3:]
    return dict(rows=out, registrations={
        "I1": n["praise"]["mean"] > .5 and n["burden"]["mean"] > h["burden"]["mean"],
        "I2": all(r["praise"]["mean"] == 0 for r in out if r["helper"] == "needs")})
