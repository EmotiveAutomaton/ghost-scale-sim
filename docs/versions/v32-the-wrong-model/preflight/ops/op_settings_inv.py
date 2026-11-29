"""The person as settings, inverted: p(settings | events, feelings) (catalog line E19, proposed).

What it answers. Given each person's events and her feeling ratings, which settings (dial, base, the two fading
rates, the shares over needs) make her ratings least surprising, how sure that reading is (a posterior width and
its narrowing against the population), which settings trade off against each other inside a person, and
whether the reading repeats across two halves of her ratings. The forward model is op_settings_model
(read its docstring): carry with rho_bad and rho_good, drive D[t] = sum_n W[n] (B[t, n] + G[t, n]),
feeling y[t] = base + dial * D[t] + noise.

Two passes.
1. fit_population: what people in general are like (empirical Bayes).
   a. Group fading rates: a grid search over (rho_bad, rho_good) on an n_grid by n_grid grid of values from
      0.05 to 0.95, then a 7 by 7 grid around the best pair; for each pair the drive with equal shares is built,
      each person's own level and slope on it are fitted by least squares and taken out, and the pair with the
      least pooled residual sum of squares wins. If the pooled fit does not move across the grid (carry that
      resets at every rating), the rates are flagged not identified and set to 0.5.
   b. Start values at those rates: pooled least squares of y on [1, carried events] gives base_mean and the mean
      slopes (dial_mean = their sum, share_mean = slopes clipped at 0 over their sum). Per-person least squares
      (level and K slopes when most people have K + 3 ratings, else level and one slope) gives dial and base for
      each person; the spread between people is the variance of those estimates minus the mean of their squared
      standard errors, floored at 2% of |dial_mean| and 2% of the noise SD.
   c. Share concentration (per need, from CONC_GRID = 1, 2, 4, 8, 16, 64) by type-II maximum likelihood: for each
      value, M_fit = 400 candidates are drawn from the prior (common random numbers), and an EM on the closed-form
      part (base mean and SD, dial mean and SD, noise SD; 15 steps) is run on up to n_fit = 150 people drawn by
      the seed; the value with the largest summed log marginal likelihood wins, with its EM values.
      (Changes from the brief, mine: the concentration is chosen by marginal likelihood, not by moments, and the
      spread of the fading rates between people, rho_sd_logit, is set (default 0.75 on the logit scale), not
      estimated. In made worlds, estimating it, and a free EM over all settings, drove it to zero and left
      rho coverage near 0.1 and base coverage near 0.55; the cap of 64 on the concentration is there for the same
      reason. With a set rho_sd_logit wider than the truth, narrowing of the rates is not evidence that people
      differ; read it only together with the repeat.)
   d. robust=True: a robust posterior pass (below) on those people gives weights and censored means, and step c
      is run again on them; noise_sd_robust is the noise SD of that second pass.
2. posterior: one person's reading. M candidates (shares, rho_bad, rho_good) are drawn from the prior once, from
   `seed`, and the same candidates are used for every person in the call (same K, same prior). For each
   candidate the drive D is fixed by her events, and base and dial enter linearly: with normal priors
   base ~ N(base_mean, base_sd^2) and dial ~ N(dial_mean, dial_sd^2) (a normal prior on the dial itself, with
   the mean and SD of the population's log-normal), the posterior of (base, dial) is normal in closed form and
   the candidate's marginal likelihood is closed form. Candidates are weighted by it (importance sampling from
   the prior). Settings reported: dial, base, rho_bad, rho_good, share_0 ... share_{K-1} (no shares when K = 1).
   For each: posterior mean, SD, 10th and 90th percentiles (dial and base: 400 draws from the normal mixture;
   the others: weighted quantiles over candidates), narrowing = posterior SD / prior SD (prior SD of the
   candidate settings is the SD over the candidates). Also the posterior correlation matrix among the settings
   and ess = 1 / sum of squared weights.
   robust=True (my design): the rating is read as a mixture of the model (probability 0.95) and an arbitrary
   answer spread evenly over the scale (0.05), and ratings at the scale's ends are read as censored. In two
   rounds, each rating gets the posterior probability that it came from the model (its weight in a weighted
   closed-form likelihood), and each end rating is replaced by the mean of the latent feeling beyond the end
   (truncated normal at the prediction of the previous round, a one-step Tobit EM); noise_sd_robust is used.
   The halves are done separately, so nothing of one half enters the other.

Inputs to run (long format, one row a rated or unrated occasion, in time order inside each person):
  y       float [n_obs]   the rating; NaN = not rated (its events still enter the carry)
  x       float [n_obs, K] signed events (or [n_obs] when K = 1); NaN treated as 0 (no event)
  person  int   [n_obs]   person id (the resampling cluster)
  reset   bool  [n_obs]   True where the carry starts again from zero (new play, new text); None = never
  half    int   [n_obs]   0 or 1, the split for the repeat; None = no repeat
  scale   (lo, hi, step) of the rating scale, or None when the reading has no ends (used only by robust=True)
  robust  False (version 1, Gaussian rating) or True (see above); population: a fit_population result to reuse
  M       candidates (default 3000); n_grid rate grid size (default 10); B resampling draws (default 2000);
  seed    integer; every random draw (candidates, percentile draws, resampling) comes from it
Signatures: fit_population(y, x, reset, scale=None, n_grid=10, seed=0, M_fit=400, n_fit=150, robust=False,
  rho_sd_logit=0.75) on padded arrays y [N, T], x [N, T, K], reset [N, T]; posterior(y_i, x_i, reset_i, prior,
  noise_sd, scale=None, M=3000, seed=0, robust=False) for one person; posterior_many(...) the same for N people;
  run(y, x, person, reset=None, half=None, scale=None, robust=False, M=3000, n_grid=10, B=2000, seed=0,
  population=None); verdict(result, setting, bar=0.7, narrow=0.8, kind="can_say"); cannot_tell(post, setting,
  narrow=0.8). The repeat uses the population fitted on all ratings (the halves share it).
Output keys of run (all json-safe): settings, K, n_people, prior, noise_sd, noise_sd_robust, rates_identified,
  person_ids, per_person {setting: {mean, sd, p10, p90, narrowing}} (lists over people in person_ids order),
  ess (list), mean_narrowing {setting}, mean_abs_corr {"a|b"}, tradeoffs (pairs sorted by mean absolute
  correlation), mean_ess, share_ess_under_30, repeat {setting: {r, r_lo, r_hi, sb, sb_lo, sb_hi, n}}.
Reading rule (verdict, kind "can_say"): met if the lower end of the Spearman-Brown repeat interval of that
  setting's posterior mean is at or above bar (0.7) and its mean narrowing is under narrow (0.8); missed if the
  upper end is under bar; otherwise undecided; void if no repeat. A person-level rule, cannot_tell(post,
  setting): True when her own narrowing is above narrow; the engine then says it cannot tell yet.
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np
from scipy import stats as _st
from scipy.special import expit as _expit, logit as _logit, logsumexp as _lse

P_ARB = 0.05          # robust: prior chance of an arbitrary answer
N_DRAW = 400          # draws per person for the dial and base percentiles
CONC_GRID = (1.0, 2.0, 4.0, 8.0, 16.0, 64.0)   # share concentration (per need) tried by the population pass
RHO_SD_DEFAULT = 0.75  # spread of the fading rates between people (logit scale), set, not estimated


# ---------------------------------------------------------------- core recursions
def _drive_steps(x, reset, rb, rg, Wt):
    """Yield (t, D[N, M]): the drive of every candidate for every person. Uses that the weighted carry obeys the
    same recursion: sum_n W[n] B[t, n] = rho_bad * (previous) + sum_n W[n] min(x[t, n], 0)."""
    N, T, K = x.shape
    xn = np.minimum(x, 0.0)
    xp = np.maximum(x, 0.0)
    M = Wt.shape[1]
    Bs = np.zeros((N, M))
    Gs = np.zeros((N, M))
    for t in range(T):
        if reset is not None:
            r = reset[:, t]
            if r.any():
                Bs[r] = 0.0
                Gs[r] = 0.0
        Bs *= rb
        Bs += xn[:, t, :] @ Wt
        Gs *= rg
        Gs += xp[:, t, :] @ Wt
        yield t, Bs + Gs


def _suff(x, reset, rb, rg, Wt, ys, ms):
    """Weighted sufficient statistics for S subsets. ys, ms: [S, N, T] (ms = weight, 0 for not used)."""
    S, N, T = ys.shape
    M = Wt.shape[1]
    S1 = np.zeros((S, N, M))
    S2 = np.zeros((S, N, M))
    SY = np.zeros((S, N, M))
    for t, D in _drive_steps(x, reset, rb, rg, Wt):
        D2 = None
        for s in range(S):
            a = ms[s, :, t]
            if not a.any():
                continue
            if D2 is None:
                D2 = D * D
            S1[s] += a[:, None] * D
            S2[s] += a[:, None] * D2
            SY[s] += (a * ys[s, :, t])[:, None] * D
    n = ms.sum(2)
    sy = (ms * ys).sum(2)
    syy = (ms * ys * ys).sum(2)
    return n, sy, syy, S1, S2, SY


def _logml(n, sy, syy, S1, S2, SY, s2, mb, vb, md, vd):
    """Closed-form log marginal likelihood and normal posterior of (base, dial) for every candidate.
    n, sy, syy: [N]; S1, S2, SY: [N, M]."""
    n = n[:, None]; sy = sy[:, None]; syy = syy[:, None]
    A11 = 1.0 / vb + n / s2
    A12 = S1 / s2
    A22 = 1.0 / vd + S2 / s2
    h1 = mb / vb + sy / s2
    h2 = md / vd + SY / s2
    det = A11 * A22 - A12 * A12
    det = np.maximum(det, 1e-300)
    quad = (A22 * h1 * h1 - 2.0 * A12 * h1 * h2 + A11 * h2 * h2) / det
    logp = (-0.5 * n * np.log(2 * np.pi * s2) - 0.5 * np.log(vb * vd) - 0.5 * np.log(det)
            - 0.5 * (syy / s2 + mb * mb / vb + md * md / vd - quad))
    post_b = (A22 * h1 - A12 * h2) / det
    post_d = (A11 * h2 - A12 * h1) / det
    var_b = A22 / det
    var_d = A11 / det
    cov = -A12 / det
    return logp, post_b, post_d, var_b * np.ones_like(post_b), var_d, cov


def _prior_normals(prior):
    mb = float(prior["base_mean"]); vb = float(prior["base_sd"]) ** 2
    md = float(prior["dial_mean"]); vd = float(prior["dial_sd"]) ** 2
    return mb, max(vb, 1e-12), md, max(vd, 1e-12)


def _draw_candidates(prior, K, M, rng=None, u=None):
    """Candidates (W [M, K], rho_bad [M], rho_good [M]). u = (z_b, z_g, U [M, K]) for common random numbers."""
    if u is None:
        z_b = rng.standard_normal(M); z_g = rng.standard_normal(M); U = rng.random((M, K))
    else:
        z_b, z_g, U = u
    sdb = float(prior.get("rho_bad_sd_logit", prior["rho_sd_logit"]))
    sdg = float(prior.get("rho_good_sd_logit", prior["rho_sd_logit"]))
    rb = _expit(_logit(prior["rho_bad_med"]) + sdb * z_b)
    rg = _expit(_logit(prior["rho_good_med"]) + sdg * z_g)
    if K == 1:
        W = np.ones((M, 1))
    else:
        alpha = float(prior["share_conc"]) * K * np.asarray(prior["share_mean"], float)
        alpha = np.maximum(alpha, 1e-3)
        Uc = np.clip(U, 1e-12, 1 - 1e-12)
        g = _st.gamma.ppf(Uc, alpha[None, :])
        g = np.maximum(g, 1e-300)
        W = g / g.sum(1, keepdims=True)
    return W, rb, rg


def _names(K):
    return ["dial", "base", "rho_bad", "rho_good"] + (["share_%d" % k for k in range(K)] if K > 1 else [])


# ---------------------------------------------------------------- population pass
def _carry_fixed(x, reset, rho_b, rho_g):
    N, T, K = x.shape
    C = np.zeros((N, T, K))
    b = np.zeros((N, K)); g = np.zeros((N, K))
    for t in range(T):
        if reset is not None:
            r = reset[:, t]
            b[r] = 0.0; g[r] = 0.0
        b = rho_b * b + np.minimum(x[:, t, :], 0.0)
        g = rho_g * g + np.maximum(x[:, t, :], 0.0)
        C[:, t, :] = b + g
    return C


def _ols_person(y0, mask, Z):
    """Per-person least squares of y on Z [N, T, P] (masked). Returns coef [N, P], XtX_inv, rss [N], n [N], ok."""
    m = mask.astype(float)
    XtX = np.einsum("ntp,ntq,nt->npq", Z, Z, m)
    Xty = np.einsum("ntp,nt->np", Z, y0 * m)
    P = Z.shape[2]
    n = m.sum(1)
    ok = n >= P + 1
    XtX_r = XtX + 1e-9 * np.eye(P)[None]
    ok &= np.linalg.cond(XtX_r) < 1e8
    inv = np.zeros_like(XtX)
    coef = np.zeros((Z.shape[0], P))
    if ok.any():
        inv[ok] = np.linalg.inv(XtX_r[ok])
        coef[ok] = np.einsum("npq,nq->np", inv[ok], Xty[ok])
    res = (y0 - np.einsum("ntp,np->nt", Z, coef)) * m
    rss = (res ** 2).sum(1)
    return coef, inv, rss, n, ok, res


def _to_arrays(y, x, reset):
    y = np.asarray(y, float)
    x = np.asarray(x, float)
    if x.ndim == 2:
        x = x[:, :, None]
    x = np.where(np.isfinite(x), x, 0.0)
    mask = np.isfinite(y)
    y0 = np.where(mask, y, 0.0)
    rs = None if reset is None else np.asarray(reset, bool)
    return y0, x, rs, mask


def _cand_stats(y0, ws, x, rs, prior, K, u):
    W, rb, rg = _draw_candidates(prior, K, u[0].shape[0], u=u)
    return tuple(a[0] for a in _suff(x, rs, rb, rg, W.T.copy(), y0[None], ws[None]))


def _eb_update(st, h, n_iter=15):
    """EM on the closed-form part only (base mean and SD, dial mean and SD, noise SD) for a fixed set of candidates
    drawn from the prior of the other settings (weights = marginal likelihood). Returns (h, summed log marginal)."""
    n, sy, syy, S1, S2, SY = st
    M = S1.shape[1]
    ntot = max(float(n.sum()), 1.0)
    h = dict(h)
    for _ in range(n_iter):
        lp, pb, pd, vb_, vd_, cv = _logml(n, sy, syy, S1, S2, SY, h["s2"], h["mb"], h["vb"], h["md"], h["vd"])
        w = _weights(lp)
        Eb = (w * pb).sum(1); Ebb = (w * (vb_ + pb * pb)).sum(1)
        Ed = (w * pd).sum(1); Edd = (w * (vd_ + pd * pd)).sum(1)
        h["mb"] = float(Eb.mean()); h["vb"] = float(max(Ebb.mean() - h["mb"] ** 2, (0.02 * np.sqrt(h["s2"])) ** 2))
        h["md"] = float(Ed.mean())
        h["vd"] = float(max(Edd.mean() - h["md"] ** 2, (0.02 * max(abs(h["md"]), 1e-6)) ** 2))
        ERSS = (syy[:, None] - 2 * pb * sy[:, None] - 2 * pd * SY + (vb_ + pb * pb) * n[:, None]
                + 2 * (cv + pb * pd) * S1 + (vd_ + pd * pd) * S2)
        h["s2"] = float(max((w * ERSS).sum() / ntot, 1e-12))
    lp = _logml(n, sy, syy, S1, S2, SY, h["s2"], h["mb"], h["vb"], h["md"], h["vd"])[0]
    return h, float((_lse(lp, axis=1) - np.log(M)).sum())


def _prior_from(h, K, rho_b, rho_g, rho_sd, conc, share_mean):
    dm, dsd = float(h["md"]), float(np.sqrt(h["vd"]))
    if dm > 0:
        sdl = float(np.sqrt(np.log1p((dsd / dm) ** 2))); dmed = float(dm / np.exp(sdl ** 2 / 2))
    else:
        sdl, dmed = float("nan"), float("nan")
    return dict(dial_med=dmed, dial_sd_log=sdl, share_conc=float(conc), rho_bad_med=float(rho_b),
                rho_good_med=float(rho_g), rho_sd_logit=float(rho_sd), base_mean=float(h["mb"]),
                base_sd=float(np.sqrt(h["vb"])), dial_mean=dm, dial_sd=dsd,
                share_mean=[float(v) for v in share_mean], K=int(K))


def fit_population(y, x, reset, scale=None, n_grid=10, seed=0, M_fit=400, n_fit=150, robust=False,
                   rho_sd_logit=RHO_SD_DEFAULT):
    """First pass over all people. y [N, T] (NaN = no rating or padding), x [N, T, K] (or [N, T]), reset [N, T]
    bool or None, scale (lo, hi, step) or None (used by robust=True). Returns {prior, noise_sd, noise_sd_robust,
    rates_identified, grid_rss_range, share_conc_loglik}; prior has the keys of op_settings_model.draw_people
    plus dial_mean, dial_sd, share_mean (list; draw_people's symmetric share_conc ignores it) and K.
    rho_sd_logit is set, not estimated (see the module docstring)."""
    y0, x, rs, mask = _to_arrays(y, x, reset)
    N, T, K = x.shape
    ones = np.ones((N, T))
    xn = np.minimum(x, 0.0); xp = np.maximum(x, 0.0)
    eq = np.full(K, 1.0 / K)

    def grid_rss(gb, gg):
        Cn = [_carry_fixed(xn, rs, g, 0.0) @ eq for g in gb]
        Cp = [_carry_fixed(xp, rs, 0.0, g) @ eq for g in gg]
        out = np.full((len(gb), len(gg)), np.inf)
        for i in range(len(gb)):
            for j in range(len(gg)):
                Z = np.stack([ones, Cn[i] + Cp[j]], 2)
                _, _, r, nn, ok, _ = _ols_person(y0, mask, Z)
                use = ok & (nn >= 3)
                out[i, j] = r[use].sum() if use.any() else np.inf
        return out

    grid = np.linspace(0.05, 0.95, n_grid)
    rss = grid_rss(grid, grid)
    fin = np.isfinite(rss)
    rng_rss = float(rss[fin].max() - rss[fin].min()) if fin.any() else 0.0
    tot = float(((y0 - (y0 * mask).sum() / max(mask.sum(), 1)) ** 2 * mask).sum())
    identified = bool(fin.any() and rng_rss > 1e-6 * max(tot, 1e-12))
    if identified:
        i, j = np.unravel_index(np.argmin(np.where(fin, rss, np.inf)), rss.shape)
        st = grid[1] - grid[0]
        fb = np.clip(grid[i] + st * np.linspace(-0.75, 0.75, 7), 0.01, 0.98)
        fg = np.clip(grid[j] + st * np.linspace(-0.75, 0.75, 7), 0.01, 0.98)
        rss2 = grid_rss(fb, fg)
        i, j = np.unravel_index(np.argmin(rss2), rss2.shape)
        rho_b, rho_g = float(fb[i]), float(fg[j])
    else:
        rho_b = rho_g = 0.5
    C = _carry_fixed(x, rs, rho_b, rho_g)
    Zp = np.concatenate([np.ones((N, T, 1)), C], 2).reshape(-1, K + 1)[mask.ravel()]
    yp = y0.ravel()[mask.ravel()]
    cf = np.linalg.lstsq(Zp, yp, rcond=None)[0]
    slopes = cf[1:]
    sp = np.clip(slopes, 0.0, None)
    share_mean = sp / sp.sum() if sp.sum() > 0 else np.full(K, 1.0 / K)
    nper = mask.sum(1)
    if K > 1 and (nper >= K + 3).sum() >= max(20, N // 2):
        Z = np.concatenate([np.ones((N, T, 1)), C], 2); cvec = np.r_[0.0, np.ones(K)]; minn = K + 3
    else:
        Z = np.stack([ones, C @ share_mean], 2); cvec = np.array([0.0, 1.0]); minn = 4
    coef, inv, r, nn, ok, res = _ols_person(y0, mask, Z)
    use = ok & (nn >= minn)
    Pz = Z.shape[2]
    s2 = float(r[use].sum() / max((nn[use] - Pz).sum(), 1.0)) if use.any() else float(np.var(yp))
    if use.sum() >= 5:
        d_i = coef[use] @ cvec; b_i = coef[use, 0]
        se2_d = s2 * np.einsum("p,npq,q->n", cvec, inv[use], cvec); se2_b = s2 * inv[use, 0, 0]
        keep = se2_d <= np.quantile(se2_d, 0.98)
        var_d = float(np.var(d_i[keep], ddof=1) - se2_d[keep].mean())
        var_b = float(np.var(b_i[keep], ddof=1) - se2_b[keep].mean())
    else:
        var_d = var_b = 0.0
    md0 = float(slopes.sum())
    h0 = dict(mb=float(cf[0]), vb=max(var_b, (0.02 * np.sqrt(s2)) ** 2), md=md0,
              vd=max(var_d, (0.02 * max(abs(md0), 1e-6)) ** 2), s2=s2)
    rng = np.random.default_rng([int(seed), 7701])
    u = (rng.standard_normal(M_fit), rng.standard_normal(M_fit), rng.random((M_fit, K)))
    sub = min(N, int(n_fit))
    idx = np.sort(rng.choice(N, sub, replace=False)) if sub < N else np.arange(N)
    xx = x[idx]; rr_ = None if rs is None else rs[idx]

    def choose(yy, ww, h_start):
        best = None
        lls = {}
        for c in (CONC_GRID if K > 1 else (8.0,)):
            pr = _prior_from(h_start, K, rho_b, rho_g, rho_sd_logit, c, share_mean)
            st_ = _cand_stats(yy, ww, xx, rr_, pr, K, u)
            hc, ll = _eb_update(st_, h_start)
            lls[str(c)] = ll
            if best is None or ll > best[0] + 1e-9:
                best = (ll, c, hc)
        return best, lls

    best, lls = choose(y0[idx], mask[idx].astype(float), h0)
    conc, h = best[1], best[2]
    s_rob = float(np.sqrt(h["s2"]))
    if robust:
        pr = _prior_from(h, K, rho_b, rho_g, rho_sd_logit, conc, share_mean)
        adj = posterior_many(np.where(mask[idx], y0[idx], np.nan), xx, rr_, pr, np.sqrt(h["s2"]), scale, M=M_fit,
                             seed=seed, robust=True, return_adjusted=True)
        best_r, lls = choose(adj["y_adj"], adj["w_adj"], h)
        conc, h_r = best_r[1], best_r[2]
        s_rob = float(np.sqrt(h_r["s2"]))
        h_r["s2"] = h["s2"]
        h = h_r
    return {"prior": _prior_from(h, K, rho_b, rho_g, rho_sd_logit, conc, share_mean),
            "noise_sd": float(np.sqrt(h["s2"])), "noise_sd_robust": s_rob, "rates_identified": identified,
            "grid_rss_range": rng_rss, "share_conc_loglik": lls, "robust": bool(robust)}



def _weights(logp):
    w = np.exp(logp - logp.max(1, keepdims=True))
    return w / w.sum(1, keepdims=True)


def _summ(w, pb, pd, vb, vd, cv, Theta, prior_sd, rng, full=True):
    """Per-person summaries. Theta [M, Pc] candidate settings. Returns dict of arrays."""
    N = w.shape[0]
    Pc = Theta.shape[1]
    mean_d = (w * pd).sum(1); mean_b = (w * pb).sum(1)
    mt = w @ Theta
    mu = np.concatenate([mean_d[:, None], mean_b[:, None], mt], 1)
    if not full:
        return dict(mean=mu)
    Edd = (w * (vd + pd * pd)).sum(1); Ebb = (w * (vb + pb * pb)).sum(1); Edb = (w * (cv + pd * pb)).sum(1)
    Ett = np.stack([(w * Theta[:, a]) @ Theta for a in range(Pc)], 1)  # [N, Pc, Pc]
    Edt = (w * pd) @ Theta
    Ebt = (w * pb) @ Theta
    P = 2 + Pc
    E2 = np.zeros((N, P, P))
    E2[:, 0, 0] = Edd; E2[:, 1, 1] = Ebb; E2[:, 0, 1] = E2[:, 1, 0] = Edb
    E2[:, 0, 2:] = Edt; E2[:, 2:, 0] = Edt
    E2[:, 1, 2:] = Ebt; E2[:, 2:, 1] = Ebt
    E2[:, 2:, 2:] = Ett
    Cov = E2 - mu[:, :, None] * mu[:, None, :]
    var = np.maximum(np.einsum("npp->np", Cov), 0.0)
    sd = np.sqrt(var)
    den = sd[:, :, None] * sd[:, None, :]
    corr = np.where(den > 1e-15, Cov / np.where(den > 1e-15, den, 1.0), 0.0)
    for p in range(P):
        corr[:, p, p] = 1.0
    # percentiles: dial and base from draws of the normal mixture
    cw = np.cumsum(w, 1)
    cw[:, -1] = 1.0
    M = w.shape[1]
    off = np.arange(N)[:, None] * 2.0
    u = rng.random((N, N_DRAW))
    idx = np.searchsorted((cw + off).ravel(), (u + off).ravel(), side="right").reshape(N, N_DRAW)
    idx = np.minimum(idx - np.arange(N)[:, None] * M, M - 1)
    z = rng.standard_normal((2, N, N_DRAW))
    rows = np.arange(N)[:, None]
    dd = pd[rows, idx] + np.sqrt(np.maximum(vd[rows, idx], 0)) * z[0]
    bb = pb[rows, idx] + np.sqrt(np.maximum(vb[rows, idx], 0)) * z[1]
    p10 = np.zeros((N, P)); p90 = np.zeros((N, P))
    p10[:, 0], p90[:, 0] = np.percentile(dd, [10, 90], axis=1)
    p10[:, 1], p90[:, 1] = np.percentile(bb, [10, 90], axis=1)
    for a in range(Pc):
        o = np.argsort(Theta[:, a], kind="stable")
        c = np.cumsum(w[:, o], 1)
        th = Theta[o, a]
        p10[:, 2 + a] = th[np.minimum((c < 0.1).sum(1), M - 1)]
        p90[:, 2 + a] = th[np.minimum((c < 0.9).sum(1), M - 1)]
    nar = sd / np.where(prior_sd > 0, prior_sd, np.nan)[None, :]
    ess = 1.0 / (w * w).sum(1)
    return dict(mean=mu, sd=sd, p10=p10, p90=p90, narrowing=nar, corr=corr, ess=ess)


def _predict(x, reset, rb, rg, Wt, sets, s2):
    """Posterior predictive mean and variance [S, N, T] for S posterior sets (w, pb, pd, vb, vd, cv)."""
    S = len(sets)
    N, T, _ = x.shape
    coef = []
    for (w, pb, pd, vb, vd, cv) in sets:
        coef.append(((w * pb).sum(1), w * pd, (w * (vb + pb * pb)).sum(1), w * (cv + pb * pd), w * (vd + pd * pd)))
    yh = np.zeros((S, N, T)); pv = np.zeros((S, N, T))
    for t, D in _drive_steps(x, reset, rb, rg, Wt):
        D2 = D * D
        for s, (c0, c1, e0, e1, e2) in enumerate(coef):
            m1 = c0 + (c1 * D).sum(1)
            m2 = e0 + 2.0 * (e1 * D).sum(1) + (e2 * D2).sum(1)
            yh[s, :, t] = m1
            pv[s, :, t] = np.maximum(m2 - m1 * m1, 0.0) + s2
    return yh, pv


def _robust_adjust(y0, mask, yh, pv, scale, yrange):
    """Weights (model responsibility) and adjusted ratings (end ratings replaced by the censored mean)."""
    s = np.sqrt(pv)
    ya = y0.copy()
    if scale is not None:
        lo, hi, step = (float(v) for v in scale)
        nlev = int(round((hi - lo) / step)) + 1
        upper = np.where(y0 >= hi - 1e-9, np.inf, y0 + step / 2)
        lower = np.where(y0 <= lo + 1e-9, -np.inf, y0 - step / 2)
        mass = _st.norm.cdf((upper - yh) / s) - _st.norm.cdf((lower - yh) / s)
        r = (1 - P_ARB) * mass / ((1 - P_ARB) * mass + P_ARB / nlev + 1e-300)
        atlo = mask & (y0 <= lo + 1e-9)
        athi = mask & (y0 >= hi - 1e-9)
        a = (lo + step / 2 - yh) / s
        lam = np.exp(_st.norm.logpdf(a) - _st.norm.logcdf(a))
        ya = np.where(atlo, yh - s * lam, ya)
        b = (hi - step / 2 - yh) / s
        lam2 = np.exp(_st.norm.logpdf(b) - _st.norm.logsf(b))
        ya = np.where(athi, yh + s * lam2, ya)
    else:
        dens = _st.norm.pdf((y0 - yh) / s) / s
        r = (1 - P_ARB) * dens / ((1 - P_ARB) * dens + P_ARB / yrange + 1e-300)
    return np.where(mask, r, 0.0), ya


def posterior_many(y, x, reset, prior, noise_sd, scale=None, M=3000, seed=0, robust=False, half=None,
                   n_iter=2, chunk=None, return_adjusted=False):
    """Batched posterior for N people at once (padded arrays as fit_population). Returns
    {"settings", "all": summaries[, "h0", "h1": summaries]} with numpy arrays."""
    y0, x, rs, mask = _to_arrays(y, x, reset)
    N, T, K = x.shape
    rng = np.random.default_rng([int(seed), 7702])
    W, rb, rg = _draw_candidates(prior, K, M, rng)
    Wt = W.T.copy()
    Theta = np.column_stack([rb, rg] + ([W] if K > 1 else []))
    mb, vb, md, vd = _prior_normals(prior)
    prior_sd = np.r_[np.sqrt(vd), np.sqrt(vb), Theta.std(0)]
    s2 = float(noise_sd) ** 2
    yrange = float(np.ptp(y0[mask])) if mask.any() else 1.0
    yrange = max(yrange, 1e-6)
    if chunk is None:
        chunk = max(1, int(1_000_000 // M))
    rng_d = np.random.default_rng([int(seed), 7703])
    out = {}
    if half is None:
        subs = [mask]
        names = ["all"]
    else:
        h = np.asarray(half)
        subs = [mask, mask & (h == 0), mask & (h == 1)]
        names = ["all", "h0", "h1"]
    parts = {k: [] for k in names}
    adj_y, adj_w = [], []
    for c0 in range(0, N, chunk):
        sl = slice(c0, min(N, c0 + chunk))
        xs, rsc = x[sl], (None if rs is None else rs[sl])
        ms = np.stack([s_[sl] for s_ in subs]).astype(float)
        ys = np.repeat(y0[sl][None], len(subs), 0)
        if not robust and half is not None:
            st = _suff(xs, rsc, rb, rg, Wt, ys[1:], ms[1:])
            st = tuple(np.concatenate([a[:1] + a[1:2], a], 0) for a in st)
        else:
            st = _suff(xs, rsc, rb, rg, Wt, ys, ms)
        post = [_logml(*(a[s] for a in st), s2, mb, vb, md, vd) for s in range(len(subs))]
        if robust:
            for it_ in range(n_iter):
                sets = [(_weights(p[0]),) + tuple(p[1:]) for p in post]
                yh, pv = _predict(xs, rsc, rb, rg, Wt, sets, s2)
                ws, yas = [], []
                for s in range(len(subs)):
                    r, ya = _robust_adjust(ys[s], ms[s] > 0, yh[s], pv[s], scale, yrange)
                    ws.append(r * ms[s]); yas.append(ya)
                last_adj = (yas[0], ws[0])
                st = _suff(xs, rsc, rb, rg, Wt, np.stack(yas), np.stack(ws))
                post = [_logml(*(a[s] for a in st), s2, mb, vb, md, vd) for s in range(len(subs))]
        if return_adjusted:
            adj_y.append(last_adj[0]); adj_w.append(last_adj[1])
            continue
        for s, nm in enumerate(names):
            lp, pb, pd, vbp, vdp, cv = post[s]
            parts[nm].append(_summ(_weights(lp), pb, pd, vbp, vdp, cv, Theta, prior_sd, rng_d, full=(nm == "all")))
    if return_adjusted:
        return {"y_adj": np.concatenate(adj_y, 0), "w_adj": np.concatenate(adj_w, 0)}
    for nm in names:
        out[nm] = {k: np.concatenate([p[k] for p in parts[nm]], 0) for k in parts[nm][0]}
    out["settings"] = _names(K)
    out["prior_sd"] = prior_sd
    return out


def posterior(y_i, x_i, reset_i, prior, noise_sd, scale=None, M=3000, seed=0, robust=False):
    """One person's posterior. y_i [T] (NaN allowed), x_i [T, K] or [T], reset_i [T] bool or None.
    Returns {settings, mean, sd, p10, p90, narrowing: {setting: float}, corr: P by P list, ess}."""
    y = np.asarray(y_i, float)[None]
    x = np.asarray(x_i, float)
    x = x[None] if x.ndim == 2 else x[None, :, None]
    rs = None if reset_i is None else np.asarray(reset_i, bool)[None]
    r = posterior_many(y, x, rs, prior, noise_sd, scale, M, seed, robust)
    a = r["all"]
    nm = r["settings"]
    res = {"settings": nm, "ess": float(a["ess"][0]), "corr": a["corr"][0].tolist()}
    for k in ("mean", "sd", "p10", "p90", "narrowing"):
        res[k] = {s: float(a[k][0, j]) for j, s in enumerate(nm)}
    return res


def cannot_tell(post, setting, narrow=0.8):
    """True when this person's own narrowing for `setting` is above `narrow` (or not defined)."""
    v = post["narrowing"].get(setting, float("nan"))
    return not (np.isfinite(v) and v <= narrow)


# ---------------------------------------------------------------- wrapper
def _long_to_pad(y, x, person, reset, half):
    y = np.asarray(y, float)
    x = np.asarray(x, float)
    if x.ndim == 1:
        x = x[:, None]
    person = np.asarray(person)
    ids, inv = np.unique(person, return_inverse=True)
    N = ids.size
    order = np.argsort(inv, kind="stable")
    counts = np.bincount(inv, minlength=N)
    T = int(counts.max())
    pos = np.empty(y.size, int)
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    pos[order] = np.arange(y.size) - np.repeat(starts, counts)
    Y = np.full((N, T), np.nan); X = np.zeros((N, T, x.shape[1]))
    Y[inv, pos] = y; X[inv, pos] = x
    R = None
    if reset is not None:
        R = np.zeros((N, T), bool); R[inv, pos] = np.asarray(reset, bool)
    H = None
    if half is not None:
        H = np.full((N, T), -1); H[inv, pos] = np.asarray(half)
    return Y, X, R, H, ids


def _spearman(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3 or np.ptp(a[ok]) == 0 or np.ptp(b[ok]) == 0:
        return float("nan")
    return float(_st.spearmanr(a[ok], b[ok])[0])


def _sb(r):
    return float(2 * r / (1 + r)) if np.isfinite(r) and r > -1 else float("nan")


def run(y, x, person, reset=None, half=None, scale=None, robust=False, M=3000, n_grid=10, B=2000, seed=0,
        population=None):
    """Whole source. Long-format inputs (see the module docstring). population: a fit_population result to reuse
    (else it is fitted here on all ratings). Returns a json-safe dict."""
    Y, X, R, H, ids = _long_to_pad(y, x, person, reset, half)
    N, T, K = X.shape
    pop = population if population is not None else fit_population(Y, X, R, scale, n_grid=n_grid, seed=seed,
                                                                   robust=robust)
    sd = pop["noise_sd_robust"] if robust else pop["noise_sd"]
    pm = posterior_many(Y, X, R, pop["prior"], sd, scale, M, seed, robust, half=H)
    nm = pm["settings"]
    a = pm["all"]
    out = {"settings": nm, "K": int(K), "n_people": int(N), "prior": pop["prior"], "noise_sd": pop["noise_sd"],
           "noise_sd_robust": pop["noise_sd_robust"], "rates_identified": pop["rates_identified"],
           "robust": bool(robust), "M": int(M), "person_ids": [int(v) if np.issubdtype(type(v), np.integer)
                                                                else str(v) for v in ids.tolist()]}
    out["per_person"] = {s: {k: [float(v) for v in a[k][:, j]] for k in ("mean", "sd", "p10", "p90", "narrowing")}
                         for j, s in enumerate(nm)}
    out["ess"] = [float(v) for v in a["ess"]]
    out["mean_narrowing"] = {s: float(np.nanmean(a["narrowing"][:, j])) for j, s in enumerate(nm)}
    mac = {}
    P = len(nm)
    for i in range(P):
        for j in range(i + 1, P):
            mac["%s|%s" % (nm[i], nm[j])] = float(np.mean(np.abs(a["corr"][:, i, j])))
    out["mean_abs_corr"] = mac
    out["tradeoffs"] = [[k, v] for k, v in sorted(mac.items(), key=lambda kv: -kv[1])]
    out["mean_ess"] = float(a["ess"].mean())
    out["share_ess_under_30"] = float((a["ess"] < 30).mean())
    rep = {}
    if H is not None:
        both = (np.isfinite(Y) & (H == 0)).sum(1) > 0
        both &= (np.isfinite(Y) & (H == 1)).sum(1) > 0
        idx = np.where(both)[0]
        rng = np.random.default_rng([int(seed), 7704])
        draws = rng.integers(0, idx.size, size=(B, idx.size)) if idx.size else None
        for j, s in enumerate(nm):
            u = pm["h0"]["mean"][idx, j]; v = pm["h1"]["mean"][idx, j]
            r = _spearman(u, v)
            bs = np.array([_spearman(u[d], v[d]) for d in draws]) if (draws is not None and np.isfinite(r)) else np.array([np.nan])
            bs = bs[np.isfinite(bs)]
            lo, hi = (np.percentile(bs, [2.5, 97.5]) if bs.size else (np.nan, np.nan))
            rep[s] = {"r": r, "r_lo": float(lo), "r_hi": float(hi), "sb": _sb(r), "sb_lo": _sb(lo),
                      "sb_hi": _sb(hi), "n": int(idx.size)}
    out["repeat"] = rep
    return out


def verdict(result, setting, bar=0.7, narrow=0.8, kind="can_say"):
    if kind != "can_say":
        return {"verdict": "void", "reason": "unknown kind %s" % kind}
    rp = result.get("repeat", {}).get(setting)
    nar = result.get("mean_narrowing", {}).get(setting)
    if rp is None or nar is None or not np.isfinite(rp.get("sb_lo", np.nan)) or not np.isfinite(nar):
        return {"verdict": "void", "reason": "no repeat or narrowing for %s" % setting}
    if rp["sb_lo"] >= bar and nar < narrow:
        return {"verdict": "met", "reason": "repeat interval at or above bar and mean narrowing under narrow"}
    if rp["sb_hi"] < bar:
        return {"verdict": "missed", "reason": "repeat interval wholly under bar"}
    return {"verdict": "undecided", "reason": "repeat interval crosses bar or posterior not narrower than narrow"}


# ---------------------------------------------------------------- selftest
def selftest():
    rng = np.random.default_rng([39, 7, 999, 0])
    # closed form against a direct normal density
    T = 6
    D = rng.standard_normal(T); yv = 1.0 + 0.5 * D + 0.3 * rng.standard_normal(T)
    s2, mb, vb, md, vd = 0.09, 0.8, 0.25, 0.4, 0.16
    lp = _logml(np.array([T * 1.0]), np.array([yv.sum()]), np.array([(yv * yv).sum()]), D.sum()[None, None],
                (D * D).sum()[None, None], (D * yv).sum()[None, None], s2, mb, vb, md, vd)[0][0, 0]
    Xd = np.column_stack([np.ones(T), D])
    cov = s2 * np.eye(T) + Xd @ np.diag([vb, vd]) @ Xd.T
    ref = _st.multivariate_normal(Xd @ np.array([mb, md]), cov).logpdf(yv)
    assert abs(lp - ref) < 1e-8, (lp, ref)
    # planted recovery: dial differs between people
    N, T, K = 120, 40, 2
    dial = np.exp(0.5 * rng.standard_normal(N))
    W = rng.dirichlet([6.0, 6.0], N)
    xs = rng.standard_normal((N, T, K))
    yy = np.empty((N, T))
    for i in range(N):
        Dd = _carry_fixed(xs[i:i + 1], None, 0.5, 0.3)[0] @ W[i]
        yy[i] = 3.0 + dial[i] * Dd + 0.4 * rng.standard_normal(T)
    pid = np.repeat(np.arange(N), T)
    hf = np.tile(np.arange(T) % 2, N)
    res = run(yy.ravel(), xs.reshape(-1, K), pid, half=hf, M=400, n_grid=5, B=50, seed=1)
    est = np.array(res["per_person"]["dial"]["mean"])
    assert _spearman(est, dial) > 0.8, _spearman(est, dial)
    assert res["mean_narrowing"]["dial"] < 0.6
    assert verdict(res, "dial")["verdict"] == "met"
    one = posterior(yy[0], xs[0], None, res["prior"], res["noise_sd"], M=300, seed=2)
    assert one["p10"]["dial"] < one["p90"]["dial"] and not cannot_tell(one, "dial")
    json_ok = __import__("json").dumps(res)
    assert len(json_ok) > 0


if __name__ == "__main__":
    selftest()
    print("selftest ok")
