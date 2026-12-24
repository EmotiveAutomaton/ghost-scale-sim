"""This is a demonstration in a made world, not evidence about people."""

import numpy as np
from scipy.special import expit
from . import matched_windfalls as f


def transition():
    # Each action supplies two predicted probabilities per factor.
    t = np.tile([0.035, 0.965], (2, 5, 1))
    t[0, 0] = [0.018, 0.84]
    t[1, 2] = [0.10, 0.96]
    return t


def build(prior):
    from pymdp.legacy.agent import Agent

    def obj(arr):
        out = np.empty(2, dtype=object)
        out[:] = arr
        return out

    t = transition()
    return Agent(
        A=obj([np.eye(2)] * 2),
        D=obj([np.array([1 - v, v]) for v in prior]),
        B=obj([np.stack((1 - a.T, a.T)) for a in t]),
        C=obj([np.zeros(2)] * 2),
        B_factor_list=[[0], [1]],
        A_factor_list=[[0], [1]],
        policy_len=1,
        policies=[np.array([[k, k]]) for k in range(5)],
    )


def filtering(prior, k, y):
    likelihood = np.where(y, k, 1 - k)
    z = prior * likelihood + (1 - prior) * (1 - likelihood)
    q = prior * likelihood / z
    kl = q * np.log(q / prior) + (1 - q) * np.log((1 - q) / (1 - prior))
    read = -q * np.log(likelihood) - (1 - q) * np.log(1 - likelihood)
    return q, (kl + read).sum(-1)


def predict(q, a):
    v = transition()[np.arange(2), np.asarray(a)[..., None]]
    return v[..., 0] + q * (v[..., 1] - v[..., 0])


def check_clock():
    p = np.array([0.82, 0.5])
    agent = build(p)
    err = 0.0
    path = []
    for step, (a, y) in enumerate(
        zip((0, 0, 1, 2, 4, 3), ((0, 1), (0, 0), (1, 0), (1, 1), (0, 1), (0, 0)))
    ):
        k = expit(np.array([1.4, 1.0]) if p[0] > 0.28 else np.array([1.0, 1.4]))
        for j, h in enumerate(k):
            agent.A[j] = np.array([[h, 1 - h], [1 - h, h]])
        q, F = filtering(p, k, np.array(y))
        direct = np.array([v[1] for v in agent.infer_states(y)])
        fval = -sum(np.log(agent.A[j][y[j]] @ np.array([1 - v, v])) for j, v in enumerate(p))
        err = max(err, max(abs(q - direct)), abs(fval - F))
        path.append([*direct, F])
        agent.action = np.array([a, a])
        agent.step_time()
        p = predict(q, a)
    f.require(err < 1.0e-12 and agent.curr_timestep == 6, "non-frozen legacy filter")
    return dict(path=path, error=err, steps=agent.curr_timestep)


def simulate(rng, n, h, e, w, o, model, partial=None):
    a, perm, cost = f.obstacle(3, o)
    s = f.geometry(0, h, w)
    open_ = s["open"]
    gamma = s["gamma"]
    if partial is not None:
        relief, open_ = partial
        gamma = 4 * np.exp(relief / 20)
    # Match the state-feature prior at step one. Neither model sees hidden truth.
    initial = f.target(3, h, e) * open_
    p = np.broadcast_to([0.18 if e else 0.82, 0.5], (n, 2)).copy()
    agent = build(p[0])
    agent.qs = p
    latent = rng.random((n, 2)) < np.array([0.05 if e else 0.25, 0.55])
    hand = np.zeros(n, bool)
    hist = []
    report = []
    curves = []
    for t in range(6):
        if t:
            p = predict(agent.qs, agent.action[:, 0])
            sensory = np.ones((n, 2))
            if model == 8 and open_:
                focus = ~hand & (e == 0)
                sensory[focus, 0] = 1.9
                sensory[~focus, 1] = 1.9
            y = np.where(rng.random((n, 2)) < expit(1.0), latent, ~latent)
            q, F = filtering(p, expit(sensory), y)
            if open_ and not e:
                hand |= q[:, 0] < 0.28
        else:
            q = p.copy()
            F = np.zeros(n)
        b = np.broadcast_to(initial, (n, 5)).copy()
        if t and open_:
            b[:, 0] *= q[:, 0] / 0.82
            b[:, 2] *= q[:, 1] / 0.5
            if model == 8:
                b[hand] = 0.0
                b[hand, 2] = 0.5 + q[hand, 1]
                b[hand, 3] = 0.35
        prob = f.soft(gamma * (0.375 * b - cost))
        slots = (rng.random((n, 1)) > prob[:, perm].cumsum(1)[:, :-1]).sum(1)
        action = perm[slots]
        agent.qs = q
        agent.action = np.column_stack([action, action])
        agent.step_time()
        hist.append(action.astype(np.uint8))
        pulse = np.column_stack([q, F, hand, prob[:, 0], prob[:, 2], prob[:, 3]])
        report.append(pulse.mean(0))
        curves.append(pulse.reshape(-1, 200, 7).mean(1))
    f.require(agent.curr_timestep == 6, "action clock")
    return np.stack(hist, 1), np.array(report), np.array(curves)


def decode(batch):
    # Class conditional transition counts, two disjoint participant folds.
    n = batch.shape[1]
    result = np.zeros((6, 2))
    for fold in (0, 1):
        train = batch[:, fold::2]
        test = batch[:, 1 - fold :: 2].reshape(-1, 6)
        score = np.zeros((len(test), 6))
        truth = np.repeat(np.arange(6), n // 2)
        for t in range(6):
            code = train[:, :, t] if not t else train[:, :, t - 1] * 5 + train[:, :, t]
            new = test[:, t] if not t else test[:, t - 1] * 5 + test[:, t]
            width = 25 if t else 5
            counts = np.stack([np.bincount(row, minlength=width) for row in code]) + 0.5
            counts = counts.reshape(6, -1, 5)
            logp = np.log(counts / counts.sum(2, keepdims=True)).reshape(6, width)
            score += logp[:, new].T
            post = f.soft(score).reshape(-1, 3, 2)
            result[t] += [
                (post.sum(2).argmax(1) == truth // 2).mean(),
                (post.sum(1).argmax(1) == truth % 2).mean(),
            ]
    return result / 2


def run_panels(run):
    rows = []
    blocks = {}
    decoded = []
    clock = check_clock()
    for i, key in enumerate(f.cells("J3")):
        run.tick(i)
        h, e, w, o, m = key
        hist, curve, panels = simulate(run.rng(key), run.n * 200, *key)
        run.raw(hist)
        run.raw(panels)
        if run.pilot:
            continue
        rows.append(
            dict(
                id=key,
                means=curve,
                panel_sd=panels.std(1, ddof=1),
                counts=[np.bincount(col, minlength=5) for col in hist.T],
            )
        )
        k = (w, o, m)
        blocks.setdefault(k, []).append(hist)
        if len(blocks[k]) == 6:
            decoded.append(dict(id=k, accuracy=decode(np.stack(blocks.pop(k)))))
    return dict(rows=rows, decoding=decoded, clock=clock, layouts=i + 1)
