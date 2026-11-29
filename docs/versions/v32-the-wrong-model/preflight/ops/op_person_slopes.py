import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
"""op_person_slopes: can one person's own slopes be told from her own reactions?

Question. For each person, the least squares fit of a feeling rating on [1, X] gives a level and K slopes
(one for each kind of event or need). Do those numbers repeat between two halves of her data, and do they
predict her held-out ratings better than a stranger's numbers or the group's numbers?

Inputs to run(y, X, person, half, group_fit=None, B=2000, seed=0, sigma="pooled", skill="person_mean",
              sst="test_mean", dial_pooling="direct")
  y         float [n_obs]. The feeling rating, any units. NaN = missing (the row is dropped).
  X         float [n_obs, K]. One column for each kind of event or need shortfall at that observation, in the
            form the caller wants fitted (raw events, or carried events the caller computed). A row with any
            NaN is dropped.
  person    int [n_obs]. Who gave the rating. The bootstrap resamples whole persons.
  half      int [n_obs], 0 or 1. The split for the repeat (odd and even days, first and second play, ...).
  group_fit ignored; kept in the signature for compatibility (the group mean is always taken from the fits).
  B         bootstrap draws for every interval (default 2000). seed: integer seed for the bootstrap and for
            drawing strangers.
  sigma     "pooled" (default, the registered form): each person's standard errors use the residual variance
            pooled over all fitted persons of that fit (all data, half 0 or half 1), times her own
            diag(inv(Z'Z)). "own": her own residual variance (the brief's literal form; with few
            observations a person's own residual variance is very noisy, and a person whose few residuals
            happen to be near zero gets reliability near 1 and is not pulled at all).
  skill     "person_mean" (default, the brief's form): held-out skill is computed for each person and
            averaged over persons. "ratio": 1 minus (sum of squared errors over all persons) over (sum of
            squares over all persons); one person with near-constant test ratings cannot dominate it.
  sst       the held-out skill's denominator. "test_mean" (default, the registered form): her test ratings'
            sum of squares around her TEST-half mean, which no training fit touches. "train_mean" (the
            brief's literal form): around her TRAINING-half mean. That denominator grows exactly when her own
            training level is off, which damps her own (and pooled) errors but not a stranger's; in a made
            world with nothing planted it made "own_beats_stranger" met in every replicate.
  dial_pooling "direct" (default, the registered form): the dial gets its own empirical Bayes pull, with
            its squared standard error taken from the slopes' full covariance (1' Cov 1). "sum": the sum of
            the slopes pooled one by one (the brief's reading); that ignores the slopes' error covariance and,
            with correlated events, pulls some people's dial far too hard, so it ranks people worse than the
            raw dial at small counts.

Fits. A fit (all data, half 0, or half 1) is made for a person who has at least K + 2 observations in it and
whose design [1, X] is not singular (smallest eigenvalue of the scaled Z'Z above 1e-8). Others get no raw
estimate. Coefficients are ordered: level, slope_0 ... slope_{K-1}.
Pooling (empirical Bayes, separately for each coefficient and each fit): group mean mu = plain mean of the
raw estimates over fitted persons; between_var = max(0, variance of the estimates (ddof 1) minus the mean of
their squared standard errors); mean_se2 = that mean; rel = between_var / (between_var + mean_se2). Each
person's pooled estimate is mu + rel_i (raw minus mu) with rel_i = between_var / (between_var + her se2).
A person without a fit gets pooled = mu.
Derived settings. dial = sum of the K slopes. share_k = slope_k / dial, defined only where dial > 0; then
clipped to 0..1 and renormalized to sum 1. Pooled shares come from the pooled slopes. Pooled dial: see the
dial_pooling argument.

Output dict (plain types; NaN written as None).
  "counts": n_obs, n_people, n_fit (all-data fits), n_repeat (persons with fits in both halves),
            n_left_out_repeat, median_obs (median observations a person), n_heldout, n_undefined_share
            (fitted persons whose all-data dial is not positive), K, B, sigma, skill, sst, dial_pooling.
  "pool":   for each coefficient name (level, slope_k) and for "dial" (direct pooling): mu, between_var,
            mean_se2, rel (all-data fit).
  "repeat": for each name in level, slope_k, dial, share_k: n, r (Spearman across persons between the
            half-0 and half-1 raw estimates), r_lo, r_hi (95% percentile interval over B resamples of the
            repeat persons, one set of resamples shared by every name; a person with an undefined share
            is dropped from that share's sample and resamples), repeat_sb = 2r / (1 + r) (Spearman-Brown
            to the whole data), sb_lo, sb_hi (the same transform of r_lo, r_hi). Shares use persons with
            defined shares in both halves.
  "heldout": fit on half h, predict the ratings of half 1 minus h, for h = 0 and 1, averaged. Persons in the
            repeat with a nonzero test sum of squares in both directions. Skill = 1 minus SSE / sst (see the
            sst argument). Ways: own (her raw coefficients), pooled (her pooled coefficients), stranger
            (another person's raw coefficients; mean over 20 strangers drawn by the seed), group (the group
            mean coefficients), and two added by the operator's author: pooled_ownlevel and group_ownlevel
            (her pooled slopes, or the group's slopes, with the level refitted to her own training half:
            level = her training mean of y minus slopes times her training mean of X). Keys skill_<way>, and
            for d in own_minus_stranger, pooled_minus_group, own_minus_group and pooled_minus_group_slopes
            (= pooled_ownlevel minus group_ownlevel): d, d_lo, d_hi (interval over B person resamples; the
            fits, pooling and strangers are held fixed inside the resamples).
            Why the slopes-only pair: own, pooled and the brief's pairs all carry her level. Her level differs
            from the group's whenever her base differs or a mood shared by both halves exists (one play
            split in two), so "pooled_beats_group" can be met without any slope being hers; and her own fit
            is centred on her own X, which beats a stranger's fit even when everyone has the same settings.
  "people": ids (person ids with an all-data fit, sorted), and for each id: level_raw, level_pooled,
            slope_raw [K lists], slope_pooled, dial_raw, dial_pooled, share_raw [K lists, None where
            undefined], share_pooled.

Reading rule, verdict(result, what, kind, bar=0.7, m=None)
  kind "repeats": what is a repeat name (level, slope_k, dial, share_k). "met" if sb_lo >= bar; "missed" if
            sb_hi < bar; else "undecided". "void" if the name is absent or its interval is missing.
  kind "own_beats_stranger" / "pooled_beats_group" / "own_beats_group" / "pooled_slopes_beat_group" (the
            last added by the operator's author, on pooled_minus_group_slopes): "met" if that difference's
            interval excludes zero and is positive (d_lo > 0); "missed" if it lies wholly below zero
            (d_hi < 0); else "undecided". "void" if missing.
  m is accepted and unused.
"""
import json
import numpy as np
from scipy.stats import rankdata

_EIG_TOL = 1e-8


def _f(v):
    v = float(v)
    return v if np.isfinite(v) else None


def _lst(a):
    a = np.asarray(a, dtype=float).ravel()
    o = a.astype(object)
    o[~np.isfinite(a)] = None
    return o.tolist()


def _stats(Z, y, pid, P, sel):
    """Sufficient statistics for each person on rows sel: n, ZtZ [P,p,p], Zty [P,p], yty, ysum."""
    p = Z.shape[1]
    Zs, ys, ids = Z[sel], y[sel], pid[sel]
    n = np.bincount(ids, minlength=P).astype(float)
    ZtZ = np.empty((P, p, p))
    for j in range(p):
        for l in range(j, p):
            v = np.bincount(ids, weights=Zs[:, j] * Zs[:, l], minlength=P)
            ZtZ[:, j, l] = v
            ZtZ[:, l, j] = v
    Zty = np.stack([np.bincount(ids, weights=Zs[:, j] * ys, minlength=P) for j in range(p)], axis=1)
    yty = np.bincount(ids, weights=ys * ys, minlength=P)
    ysum = np.bincount(ids, weights=ys, minlength=P)
    return dict(n=n, ZtZ=ZtZ, Zty=Zty, yty=yty, ysum=ysum)


def _fit(st, p, sigma):
    """Least squares per person from the statistics. Returns coef [P,p], se2 [P,p], ok [P], and se2_dial [P]
    (squared standard error of the sum of the slopes, from the slopes' full covariance)."""
    n, A, c, yty = st["n"], st["ZtZ"], st["Zty"], st["yty"]
    P = len(n)
    coef = np.full((P, p), np.nan)
    se2 = np.full((P, p), np.nan)
    se2_dial = np.full(P, np.nan)
    ok = n >= p + 1
    d = np.sqrt(np.clip(np.diagonal(A, axis1=1, axis2=2), 0, None))
    ok &= (d > 0).all(axis=1)
    idx = np.flatnonzero(ok)
    if idx.size:
        dd = d[idx]
        As = A[idx] / (dd[:, :, None] * dd[:, None, :])
        ev = np.linalg.eigvalsh(As)
        good = ev[:, 0] > _EIG_TOL
        idx = idx[good]
        ok[:] = False
        ok[idx] = True
    if idx.size:
        Ainv = np.linalg.inv(A[idx])
        b = np.einsum("ijk,ik->ij", Ainv, c[idx])
        rss = np.clip(yty[idx] - np.einsum("ij,ij->i", b, c[idx]), 0, None)
        df = n[idx] - p
        if sigma == "own":
            s2 = rss / df
        else:
            s2 = np.full(idx.size, rss.sum() / df.sum())
        coef[idx] = b
        se2[idx] = s2[:, None] * np.diagonal(Ainv, axis1=1, axis2=2)
        se2_dial[idx] = s2 * Ainv[:, 1:, 1:].sum(axis=(1, 2))
    return coef, se2, ok, se2_dial


def _pool(coef, se2, ok):
    """Empirical Bayes per coefficient. Returns pooled [P,p], mu, between, mean_se2, rel."""
    P, p = coef.shape
    mu = np.full(p, np.nan)
    bv = np.full(p, np.nan)
    ms = np.full(p, np.nan)
    pooled = np.full((P, p), np.nan)
    if ok.sum() >= 2:
        b, s = coef[ok], se2[ok]
        mu = b.mean(0)
        ms = s.mean(0)
        bv = np.maximum(b.var(0, ddof=1) - ms, 0.0)
        pooled[:] = mu
        with np.errstate(invalid="ignore", divide="ignore"):
            ri = np.where(bv + s > 0, bv / (bv + s), 0.0)
        pooled[ok] = mu + ri * (b - mu)
    elif ok.sum() == 1:
        mu = coef[ok][0]
        pooled[:] = mu
    with np.errstate(invalid="ignore", divide="ignore"):
        rel = bv / (bv + ms)
    return pooled, mu, bv, ms, rel


def _derive(slopes):
    """dial [P], shares [P,K] (NaN where dial <= 0 or slopes missing)."""
    dial = slopes.sum(1)
    sh = np.full(slopes.shape, np.nan)
    good = np.isfinite(dial) & (dial > 0)
    if good.any():
        s = np.clip(slopes[good] / dial[good, None], 0.0, 1.0)
        sh[good] = s / s.sum(1, keepdims=True)
    return dial, sh


def _spearman_rows(a, b):
    """Row-wise Spearman of [B, n] arrays."""
    ra = rankdata(a, axis=1)
    rb = rankdata(b, axis=1)
    ra = ra - ra.mean(1, keepdims=True)
    rb = rb - rb.mean(1, keepdims=True)
    den = np.sqrt((ra * ra).sum(1) * (rb * rb).sum(1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return (ra * rb).sum(1) / den


def _sb(r):
    with np.errstate(invalid="ignore", divide="ignore"):
        return 2.0 * r / (1.0 + r)


def _resample_ranks(x, C):
    """Average ranks of each unit inside every resample, without sorting: C [B, n] counts of each unit."""
    order = np.argsort(x, kind="stable")
    xs = x[order]
    new = np.r_[True, xs[1:] != xs[:-1]]
    starts = np.flatnonzero(new)
    grp = np.empty(x.size, dtype=int)
    grp[order] = np.cumsum(new) - 1
    G = np.add.reduceat(C[:, order], starts, axis=1)
    R = np.cumsum(G, axis=1) - (G - 1) / 2.0
    return R[:, grp]


def _counts(idx, n):
    """Resample counts C [B, n] of each unit from resampled indices idx [B, n]."""
    Bn = idx.shape[0]
    return np.bincount((idx + n * np.arange(Bn)[:, None]).ravel(), minlength=Bn * n).reshape(Bn, n).astype(float)


def _boot_spearman(a, b, C):
    """Spearman inside each resample (ties averaged, as rankdata would), from resample counts C [B, n]."""
    ra = _resample_ranks(a, C)
    rb = _resample_ranks(b, C)
    tot = C.sum(1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        ma = (C * ra).sum(1, keepdims=True) / tot
        mb = (C * rb).sum(1, keepdims=True) / tot
        da, db = ra - ma, rb - mb
        den = np.sqrt((C * da * da).sum(1) * (C * db * db).sum(1))
        return (C * da * db).sum(1) / den


def _repeat_one(a, b, C, B):
    """a, b: estimates of the repeat persons in the two halves; C: resample counts over those persons. Persons
    with a missing estimate (an undefined share) are dropped from the sample and from every resample."""
    m = np.isfinite(a) & np.isfinite(b)
    a, b, C = a[m], b[m], C[:, m]
    n = int(a.size)
    out = dict(n=n, r=None, r_lo=None, r_hi=None, repeat_sb=None, sb_lo=None, sb_hi=None)
    if n < 4:
        return out
    r = float(_spearman_rows(a[None], b[None])[0])
    rb = _boot_spearman(a, b, C)
    rb = rb[np.isfinite(rb)]
    out["r"] = _f(r)
    out["repeat_sb"] = _f(_sb(r))
    if rb.size >= max(10, B // 2):
        lo, hi = np.percentile(rb, [2.5, 97.5])
        out.update(r_lo=_f(lo), r_hi=_f(hi), sb_lo=_f(_sb(lo)), sb_hi=_f(_sb(hi)))
    return out


def _sse(b, st, i):
    """SSE of coefficients b [m,p] on persons i's test statistics."""
    return st["yty"][i] - 2 * np.einsum("ij,ij->i", b, st["Zty"][i]) + np.einsum("ij,ijk,ik->i", b, st["ZtZ"][i], b)


def run(y, X, person, half, group_fit=None, B=2000, seed=0, sigma="pooled", skill="person_mean", sst="test_mean",
        dial_pooling="direct"):
    rng = np.random.default_rng(seed)
    y = np.asarray(y, dtype=float).ravel()
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    person = np.asarray(person).ravel()
    half = np.asarray(half).ravel().astype(int)
    keep = np.isfinite(y) & np.isfinite(X).all(1)
    y, X, person, half = y[keep], X[keep], person[keep], half[keep]
    K = X.shape[1]
    p = K + 1
    uid, pid = np.unique(person, return_inverse=True)
    P = len(uid)
    Z = np.column_stack([np.ones(len(y)), X])
    names = ["level"] + ["slope_%d" % k for k in range(K)]

    st_all = _stats(Z, y, pid, P, np.ones(len(y), bool))
    st_h = [_stats(Z, y, pid, P, half == h) for h in (0, 1)]
    c_all, s_all, ok_all, sd_all = _fit(st_all, p, sigma)
    fits_h = [_fit(st_h[h], p, sigma) for h in (0, 1)]
    pool_all = _pool(c_all, s_all, ok_all)
    pool_h = [_pool(*fits_h[h][:3]) for h in (0, 1)]

    dial_raw, sh_raw = _derive(c_all[:, 1:])
    _, sh_pool = _derive(pool_all[0][:, 1:])
    if dial_pooling == "direct":
        dp = _pool(dial_raw[:, None], sd_all[:, None], ok_all)
        dial_pool = dp[0][:, 0]
    else:
        dial_pool = pool_all[0][:, 1:].sum(1)

    # repeat
    rep = np.flatnonzero(fits_h[0][2] & fits_h[1][2])
    repeat = {}
    if rep.size:
        e = []
        for h in (0, 1):
            c = fits_h[h][0][rep]
            d, s = _derive(c[:, 1:])
            e.append(dict([(names[j], c[:, j]) for j in range(p)] + [("dial", d)] +
                          [("share_%d" % k, s[:, k]) for k in range(K)]))
        C = _counts(rng.integers(0, rep.size, size=(B, rep.size)), rep.size)
        for nm in names + ["dial"] + ["share_%d" % k for k in range(K)]:
            if K == 1 and nm.startswith("share"):
                continue
            repeat[nm] = _repeat_one(e[0][nm], e[1][nm], C, B)

    # held out
    ways = ("own", "pooled", "stranger", "group", "pooled_ownlevel", "group_ownlevel")
    diffs = (("own_minus_stranger", ("own", "stranger")), ("pooled_minus_group", ("pooled", "group")),
             ("own_minus_group", ("own", "group")), ("pooled_minus_group_slopes", ("pooled_ownlevel", "group_ownlevel")))
    held = dict(("skill_" + w, None) for w in ways)
    for dn, _ in diffs:
        held[dn] = dict(d=None, d_lo=None, d_hi=None)
    n_held = 0
    if rep.size >= 3:
        nr = rep.size
        strangers = rng.integers(0, nr - 1, size=(nr, 20))
        strangers += strangers >= np.arange(nr)[:, None]
        sse = {w: np.zeros((2, nr)) for w in ways}
        sst_ = np.zeros((2, nr))
        for h in (0, 1):
            tr, te = st_h[h], st_h[1 - h]
            braw = fits_h[h][0][rep]
            bpool = pool_h[h][0][rep]
            mu = pool_h[h][1]
            ybar = tr["ysum"][rep] / tr["n"][rep]
            if sst == "train_mean":
                sst_[h] = te["yty"][rep] - 2 * ybar * te["ysum"][rep] + te["n"][rep] * ybar ** 2
            else:
                sst_[h] = te["yty"][rep] - te["ysum"][rep] ** 2 / te["n"][rep]
            bgroup = np.broadcast_to(mu, braw.shape)
            sse["own"][h] = _sse(braw, te, rep)
            sse["pooled"][h] = _sse(bpool, te, rep)
            sse["group"][h] = _sse(bgroup, te, rep)
            xbar = tr["ZtZ"][rep, 0, 1:] / tr["n"][rep][:, None]
            for w, bb in (("pooled_ownlevel", bpool), ("group_ownlevel", bgroup)):
                b2 = np.array(bb, dtype=float)
                b2[:, 0] = ybar - np.einsum("ij,ij->i", b2[:, 1:], xbar)
                sse[w][h] = _sse(b2, te, rep)
            acc = np.zeros(nr)
            for s in range(strangers.shape[1]):
                acc += _sse(braw[strangers[:, s]], te, rep)
            sse["stranger"][h] = acc / strangers.shape[1]
        good = (sst_ > 1e-12 * np.maximum(1.0, np.abs(sst_).max())).all(0)
        n_held = int(good.sum())
        if n_held >= 3:
            sst_ = sst_[:, good]
            for w in sse:
                sse[w] = sse[w][:, good]
            idx = rng.integers(0, n_held, size=(B, n_held))
            if skill == "ratio":
                def sk(w, ix=None):
                    if ix is None:
                        return 0.5 * sum(1 - sse[w][h].sum() / sst_[h].sum() for h in (0, 1))
                    return 0.5 * sum(1 - sse[w][h][ix].sum(1) / sst_[h][ix].sum(1) for h in (0, 1))
            else:
                per = {w: (1 - sse[w] / sst_).mean(0) for w in sse}

                def sk(w, ix=None):
                    return per[w].mean() if ix is None else per[w][ix].mean(1)
            for w in sse:
                held["skill_" + w] = _f(sk(w))
            for dn, (a, b) in diffs:
                bd = sk(a, idx) - sk(b, idx)
                lo, hi = np.percentile(bd, [2.5, 97.5])
                held[dn] = dict(d=_f(sk(a) - sk(b)), d_lo=_f(lo), d_hi=_f(hi))

    fit_idx = np.flatnonzero(ok_all)
    pool_d = {}
    for j, nm in enumerate(names):
        pool_d[nm] = dict(mu=_f(pool_all[1][j]), between_var=_f(pool_all[2][j]), mean_se2=_f(pool_all[3][j]),
                          rel=_f(pool_all[4][j]))
    dpo = _pool(dial_raw[:, None], sd_all[:, None], ok_all)
    pool_d["dial"] = dict(mu=_f(dpo[1][0]), between_var=_f(dpo[2][0]), mean_se2=_f(dpo[3][0]), rel=_f(dpo[4][0]))
    people = dict(
        ids=[int(v) if np.issubdtype(type(v), np.integer) else v.item() for v in uid[fit_idx]],
        level_raw=_lst(c_all[fit_idx, 0]), level_pooled=_lst(pool_all[0][fit_idx, 0]),
        slope_raw=[_lst(c_all[fit_idx, 1 + k]) for k in range(K)],
        slope_pooled=[_lst(pool_all[0][fit_idx, 1 + k]) for k in range(K)],
        dial_raw=_lst(dial_raw[fit_idx]), dial_pooled=_lst(dial_pool[fit_idx]),
        share_raw=[_lst(sh_raw[fit_idx, k]) for k in range(K)],
        share_pooled=[_lst(sh_pool[fit_idx, k]) for k in range(K)])
    counts = dict(n_obs=int(len(y)), n_people=int(P), n_fit=int(ok_all.sum()), n_repeat=int(rep.size),
                  n_left_out_repeat=int(P - rep.size), median_obs=_f(np.median(st_all["n"])) if P else None,
                  n_heldout=n_held, n_undefined_share=int((ok_all & ~(dial_raw > 0)).sum()),
                  K=int(K), B=int(B), sigma=str(sigma), skill=str(skill), sst=str(sst),
                  dial_pooling=str(dial_pooling))
    return dict(counts=counts, pool=pool_d, repeat=repeat, heldout=held, people=people)


def verdict(result, what, kind, bar=0.7, m=None):
    if kind == "repeats":
        r = result.get("repeat", {}).get(what)
        if r is None or r.get("sb_lo") is None or r.get("sb_hi") is None:
            return dict(verdict="void", reason="no repeat interval for %r" % (what,))
        if r["sb_lo"] >= bar:
            return dict(verdict="met", reason="sb_lo %.4f >= bar %.4f" % (r["sb_lo"], bar))
        if r["sb_hi"] < bar:
            return dict(verdict="missed", reason="sb_hi %.4f < bar %.4f" % (r["sb_hi"], bar))
        return dict(verdict="undecided", reason="interval [%.4f, %.4f] spans bar %.4f" % (r["sb_lo"], r["sb_hi"], bar))
    key = {"own_beats_stranger": "own_minus_stranger", "pooled_beats_group": "pooled_minus_group",
           "own_beats_group": "own_minus_group", "pooled_slopes_beat_group": "pooled_minus_group_slopes"}.get(kind)
    if key is None:
        return dict(verdict="void", reason="unknown kind %r" % (kind,))
    d = result.get("heldout", {}).get(key)
    if d is None or d.get("d_lo") is None or d.get("d_hi") is None:
        return dict(verdict="void", reason="no held-out interval for %s" % key)
    if d["d_lo"] > 0:
        return dict(verdict="met", reason="%s interval [%.4f, %.4f] above zero" % (key, d["d_lo"], d["d_hi"]))
    if d["d_hi"] < 0:
        return dict(verdict="missed", reason="%s interval [%.4f, %.4f] below zero" % (key, d["d_lo"], d["d_hi"]))
    return dict(verdict="undecided", reason="%s interval [%.4f, %.4f] spans zero" % (key, d["d_lo"], d["d_hi"]))


def selftest():
    rng = np.random.default_rng([39, 6, 9999, 0])
    P, T, K = 200, 40, 2
    lvl = rng.normal(0, 1, P)
    sl = np.column_stack([rng.normal(1.0, 0.5, P), rng.normal(0.5, 0.5, P)])
    person = np.repeat(np.arange(P), T)
    X = rng.standard_normal((P * T, K))
    y = lvl[person] + (X * sl[person]).sum(1) + 0.5 * rng.standard_normal(P * T)
    half = np.tile(np.arange(T) % 2, P)
    y[3] = np.nan
    res = run(y, X, person, half, B=200, seed=1)
    json.dumps(res)
    c = res["counts"]
    assert c["n_people"] == P and c["n_fit"] == P and c["n_repeat"] == P
    b0 = np.array(res["people"]["slope_raw"][0])
    assert np.corrcoef(b0, sl[:, 0])[0, 1] > 0.9
    assert res["repeat"]["slope_0"]["repeat_sb"] > 0.8
    assert verdict(res, "slope_0", "repeats") ["verdict"] == "met"
    assert verdict(res, "pooled_beats_group", "pooled_beats_group")["verdict"] == "met"
    assert verdict(res, "x", "own_beats_stranger")["verdict"] == "met"
    assert verdict(res, None, "pooled_slopes_beat_group")["verdict"] == "met"
    assert abs(res["pool"]["slope_0"]["mu"] - sl[:, 0].mean()) < 0.1
    assert abs(res["pool"]["slope_0"]["between_var"] - sl[:, 0].var()) < 0.1
    # nothing planted: slopes identical, repeat must not be met
    y2 = 1.0 + X @ np.array([1.0, 0.5]) + 0.5 * rng.standard_normal(P * T)
    r2 = run(y2, X, person, half, B=200, seed=2)
    assert verdict(r2, "slope_0", "repeats")["verdict"] != "met"
    assert verdict(r2, "x", "pooled_beats_group")["verdict"] != "met"
    assert verdict(r2, None, "pooled_slopes_beat_group")["verdict"] != "met"
    assert verdict(r2, None, "nonsense")["verdict"] == "void"
    # per-person fit matches numpy lstsq
    i = 7
    m = (person == i) & np.isfinite(y)
    bl = np.linalg.lstsq(np.column_stack([np.ones(m.sum()), X[m]]), y[m], rcond=None)[0]
    assert np.allclose([res["people"]["level_raw"][i], b0[i]], bl[:2])
    # resample Spearman from counts equals ranking each resample, ties included
    a = np.round(rng.standard_normal(30), 1); bb = a + rng.standard_normal(30)
    ix = rng.integers(0, 30, size=(5, 30))
    assert np.allclose(_boot_spearman(a, bb, _counts(ix, 30)), _spearman_rows(a[ix], bb[ix]))


if __name__ == "__main__":
    selftest()
    print("selftest ok")
