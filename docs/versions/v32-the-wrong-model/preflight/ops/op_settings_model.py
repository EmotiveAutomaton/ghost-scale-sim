"""The person as settings: the forward model.

Catalog lines E2 to E5, E7 and E11 with two rates; it is the right-hand side of the proposed line E19,
p(settings | events, feelings) proportional to p(feelings | events, settings) p(settings).

A person has five kinds of setting:
  dial      d > 0             how hard a miss or a gain on any need lands (one dial on every need's error)
  shares    W[K] >= 0, sum 1  her weights on the K needs (E5)
  rho_bad   in [0, 1)         the share of a bad surprise that is still felt one step later
  rho_good  in [0, 1)         the same for a good surprise
  base      b                 where her rating sits when nothing has happened

Events: x[T, K], signed. x[t, n] > 0 is a good surprise on need n at step t, x[t, n] < 0 a bad one, 0 none.
Carry (E11 with two rates: one leaky total for bad surprises and one for good ones, for each need):
  B[t, n] = rho_bad  * B[t-1, n] + min(x[t, n], 0)
  G[t, n] = rho_good * G[t-1, n] + max(x[t, n], 0)
Drive (E4, E5):   D[t] = sum over n of W[n] * (B[t, n] + G[t, n])
Feeling (E3, E2): y_star[t] = b + d * D[t] + noise
Rating:           y_star rounded to the scale's step and held inside the scale's ends; with a small chance it is
                  replaced by an arbitrary answer (an outlier).
`reset[t]` is True where the carry starts again from zero (a new play of a game, a new text).

Only numpy. No file access. Every random draw comes from the rng passed in.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np

SETTINGS = ("dial", "base", "rho_bad", "rho_good")  # plus "share_0" ... "share_{K-1}"


def carry(x, rho_bad, rho_good, reset=None):
    """x [T, K] signed events -> S [T, K], the bad and good leaky totals added together."""
    x = np.asarray(x, dtype=float)
    T, K = x.shape
    S = np.zeros((T, K))
    b = np.zeros(K)
    g = np.zeros(K)
    for t in range(T):
        if reset is not None and reset[t]:
            b[:] = 0.0
            g[:] = 0.0
        b = rho_bad * b + np.minimum(x[t], 0.0)
        g = rho_good * g + np.maximum(x[t], 0.0)
        S[t] = b + g
    return S


def drive(x, W, rho_bad, rho_good, reset=None):
    """The weighted carry D [T]."""
    return carry(x, rho_bad, rho_good, reset) @ np.asarray(W, dtype=float)


def rate(y_star, lo, hi, step, p_out, rng):
    """Turn a latent feeling into a rating on a scale with ends [lo, hi] and a step; p_out is the chance of an arbitrary answer."""
    y = np.clip(np.round((np.asarray(y_star, dtype=float) - lo) / step) * step + lo, lo, hi)
    if p_out > 0:
        out = rng.random(y.shape) < p_out
        n_steps = int(round((hi - lo) / step))
        y = np.where(out, lo + step * rng.integers(0, n_steps + 1, size=y.shape), y)
    return y


def draw_people(N, K, spread, rng):
    """N people's settings. `spread` holds the population: medians and how much people differ.

    Keys (all floats): dial_med, dial_sd_log, share_conc (Dirichlet concentration for each need; large = people alike),
    rho_bad_med, rho_good_med, rho_sd_logit, base_mean, base_sd.
    A spread of 0 for a setting means everyone has the median (no differences between people in that setting).
    """
    logit = lambda p: np.log(p / (1.0 - p))
    expit = lambda z: 1.0 / (1.0 + np.exp(-z))
    dial = spread["dial_med"] * np.exp(spread["dial_sd_log"] * rng.standard_normal(N))
    if np.isinf(spread["share_conc"]):
        W = np.full((N, K), 1.0 / K)
    else:
        W = rng.dirichlet(np.full(K, spread["share_conc"]), size=N)
    rb = expit(logit(spread["rho_bad_med"]) + spread["rho_sd_logit"] * rng.standard_normal(N))
    rg = expit(logit(spread["rho_good_med"]) + spread["rho_sd_logit"] * rng.standard_normal(N))
    base = spread["base_mean"] + spread["base_sd"] * rng.standard_normal(N)
    return {"dial": dial, "shares": W, "rho_bad": rb, "rho_good": rg, "base": base}


def simulate(people, x, noise_sd, scale, rng, reset=None, p_out=0.0, offset=None):
    """Ratings y [N, T] for N people.

    x: [N, T, K] events (each person has her own events). reset: [N, T] bool or None.
    scale: (lo, hi, step). offset: [N, T] or None, added to the latent feeling (for example a drift in mood from play to play).
    Returns (y, y_star).
    """
    x = np.asarray(x, dtype=float)
    N, T, K = x.shape
    y_star = np.empty((N, T))
    for i in range(N):
        D = drive(x[i], people["shares"][i], people["rho_bad"][i], people["rho_good"][i], None if reset is None else reset[i])
        y_star[i] = people["base"][i] + people["dial"][i] * D
    if offset is not None:
        y_star = y_star + offset
    y_star = y_star + noise_sd * rng.standard_normal((N, T))
    lo, hi, step = scale
    return rate(y_star, lo, hi, step, p_out, rng), y_star


def selftest():
    rng = np.random.default_rng([39, 0, 0, 0])
    x = np.zeros((6, 2)); x[0, 0] = -1.0; x[3, 1] = 2.0
    S = carry(x, 0.5, 0.25)
    assert np.allclose(S[:, 0], [-1, -0.5, -0.25, -0.125, -0.0625, -0.03125])
    assert np.allclose(S[3:, 1], [2, 0.5, 0.125])
    S2 = carry(x, 0.5, 0.25, reset=np.array([0, 0, 1, 0, 0, 0], bool))
    assert S2[2, 0] == 0.0
    ppl = draw_people(50, 3, dict(dial_med=1.0, dial_sd_log=0.4, share_conc=5.0, rho_bad_med=0.6, rho_good_med=0.4,
                                  rho_sd_logit=0.5, base_mean=4.0, base_sd=0.7), rng)
    assert np.allclose(ppl["shares"].sum(1), 1.0) and (ppl["dial"] > 0).all()
    ev = rng.standard_normal((50, 14, 3))
    y, ys = simulate(ppl, ev, 0.5, (1.0, 7.0, 1.0), rng, p_out=0.02)
    assert y.shape == (50, 14) and y.min() >= 1.0 and y.max() <= 7.0 and np.allclose(y, np.round(y))


if __name__ == "__main__":
    selftest()
    print("selftest ok")
