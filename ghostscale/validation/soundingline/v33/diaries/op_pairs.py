import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
"""op_pairs: inside a person, does an answer on an ordered scale rise with x, and does a trait of the person
steepen that? A fixed-effects ordered logit fitted on pairs of one person's own rows. Round 44.

Why this form (standing ask 19 of the handoff of 15 December: a floor is a confound). In the interaction diary
three quarters or more of the answers for a bad feeling sit at the lowest point. A straight-line fit on such an
item reads a person's LEVEL as a SLOPE: someone nearer the pile's edge shows a steeper line for the same latent
slope, so a trait that only moves the level looks like a trait that steepens an arrow. pf_moderate.py shows how
often. This operator reads the latent scale instead and takes each person's own level and her own cut points
out exactly, with no assumption about how levels are spread over people.

The model. Behind each answer is a latent amount  a_i + z_it . theta + e_it,  e logistic, a_i the person's own
level; the answer is the latent amount read through cut points that may differ from person to person. For any
one cut point the answer "above it or not" then follows a logit with the person's level as a free constant, and
for a pair of her rows (s, t) with s above the cut and t not, the chance that it is this way round and not the
other, given one of each, is  L((z_s - z_t) . theta),  L(u) = 1 / (1 + exp(-u)).  Nothing about a_i or her cut
points is left in it. Stacking every cut point (the "blow up and cluster" estimator of Baetschmann, Staub and
Winkelmann 2015, here in its pairwise form): every pair of rows of one stratum with y_s above y_t enters once,
with weight = the number of cut points between the two answers (their difference in rank over the distinct
answers in the data), divided by (rows of the stratum minus 1) so that a heavy reporter counts in proportion to
her rows and not to their square.
  theta maximises  sum over pairs of  w * log L((z_s - z_t) . theta)   (Newton steps with halving).
  Its covariance is the sandwich over clusters (whole persons): inv(H) (sum_c u_c u_c') inv(H) * G / (G - 1).
  Intervals are estimate plus or minus 1.959964 standard errors.
A trait enters as z = [x, m_i * x[:, mod_cols]]: the trait times the within-person columns it may steepen. The
trait's own effect on the level is in a_i and needs no column.

run(y, x, stratum, cluster=None, mod=None, mod_cols=None, x_names=None, contrasts=None, n_deal=0, n_shuffle=0,
    seed=0, linear=True, ratio_contrasts=None)
  y        float [n]. The ordered answer. Whole numbers or any ordered values; only their order is used. A slider
           is banded by the caller first. NaN rows are dropped.
  x        float [n, q] or [n]. Columns that vary inside the stratum. NaN rows are dropped.
  stratum  int [n]. Pairs are formed inside a stratum. Usually the person. To read several items at once the
           caller stacks them, gives person-by-item as the stratum and the person as the cluster, and crosses the
           columns of x with item indicators.
  cluster  int [n] or None (= stratum). The unit of the sandwich. Constant inside a stratum.
  mod      float [n] or None. A trait of the person, the same on all her rows (checked). Rows of a person with a
           NaN trait are dropped. Standardise it before the call: a moderation is then per SD of the trait.
  mod_cols list of column numbers of x the trait may steepen (default: all).
  x_names  names of the columns of x (default x0, x1, ...). A moderated column is named "<name>:mod".
  contrasts  dict name -> {coefficient name: weight}. Each is returned with its interval from the covariance.
  ratio_contrasts  dict name -> list of [weight, numerator name, denominator name]. The value is the weighted sum
           of numerator over denominator (delta method over the whole covariance). With a moderated column as
           numerator and the column's own slope as denominator a ratio is a proportional steepening: the share
           by which one SD of the trait steepens that arrow. A difference of two such ratios asks whether the
           trait steepens one arrow more than another. A trait or a role that only stretches or shrinks the
           latent spread, or only moves the level, changes every arrow of the item by the same share, so it
           cancels in the difference (pf_moderate.py, cells SPREAD and GENERAL). Where a denominator is less
           than three of its standard errors from 0 the entry carries "weak": True and its verdict is void.
  n_deal   deals of the trait over clusters (default 0). Each deal hands every cluster another cluster's trait
           and refits; the band is where a moderation falls when the trait is cut loose from the person.
  n_shuffle  shuffles of the rows of x inside each stratum (default 0), y staying; counted: fits whose
           coefficient is at least as far from 0 as the real one.
  seed     deals use default_rng([seed, 1, d]); shuffles default_rng([seed, 2, s]).
  linear   True: also return the straight-line form (y and z centred inside the stratum, least squares, the same
           sandwich). It is printed beside the ordered form for comparison and is never read for a verdict.
Output dict (plain types)
  "void", "reason"; "counts": rows, strata, strata_in_pairs, clusters_in_pairs, pairs, q, moderated, converged
  "names": coefficient names in order
  "coef": {name: {est, se, lo, hi}}            log odds of a higher answer for one step of the column
  "ratio": {name: {est, lo, hi}}               for a moderated column: moderation divided by the column's own
                                               slope (delta method). Unstable where that slope is near 0.
  "contrast": {name: {est, se, lo, hi}}
  "ratio_contrast": {name: {est, se, lo, hi, weak}}
  "deal": {name: {lo, hi, hi95, lo05, n}}      2.5th, 97.5th, 95th and 5th percentiles of the dealt moderations,
                                               and of each ratio contrast under the same deals
  "shuffle": {name: count}, "n_shuffle"
  "linear": {name: {est, se, lo, hi}} or None

verdict(result, name, kind, m=None, s_min=None, which="coef")
  which is "coef", "contrast" or "ratio_contrast".
  kind "above": "met" when the interval lies above 0, the estimate is at least m (if given), the estimate is
  above the 95th percentile of the deal band where one was made for that name, and, where shuffles were made
  for a coefficient, no more than a twentieth of them reach the real value. "missed" when s_min is given, the
  whole interval lies below s_min (that size is ruled out) and the reading shows nothing of its own: the
  interval reaches 0 or the estimate is inside the deal band. A reading clear of 0 and of the band that is only
  small returns "undecided". "void" when the fit is void or a ratio
  contrast is weak. "undecided" otherwise. kind "below" is the mirror image (m and s_min are given as positive
  sizes; the 5th percentile of the band is used).
Limits. Only strata with two different answers enter. A coefficient is in units of the item's own latent spread,
so a trait that widens everything else that moves the answer flattens every slope read here, and one that narrows
it steepens every slope (pf_moderate.py, cell SPREAD: read below 0 in every world). The link is logistic:
pf_moderate.py prints what a normal or a skewed latent spread does to a level-only trait. For these reasons a
single moderation is printed and never read for a verdict on an arrow: the verdict is read on a ratio contrast,
the trait's proportional steepening of its own arrow minus that of comparison arrows in the same fit, which
those artefacts leave alone to first order (pf_arrow.py). A steepening shared by every arrow is therefore not
told apart from a change of spread, and is reported as general. Rows of one stratum are treated as exchangeable
given x.
Prior art: Chamberlain (1980) for the conditional logit; Baetschmann, Staub and Winkelmann (2015, Journal of
the Royal Statistical Society A 178, 685 to 703) for stacking the cut points with clustering by person. The
problem it answers for interactions on bounded scales: Loftus (1978, Memory and Cognition 6, 312 to 319).
"""
import numpy as np

Z95 = 1.959963984540054


def _logL(eta):
    return -np.logaddexp(0.0, -eta)


def _fit(Z, w, start=None, max_iter=60, tol=1e-8):
    p = Z.shape[1]
    th = np.zeros(p) if start is None else np.array(start, dtype=float)
    ll = float(np.sum(w * _logL(Z @ th)))
    ok = False
    for _ in range(max_iter):
        eta = Z @ th
        lam = 1.0 / (1.0 + np.exp(-eta))
        g = Z.T @ (w * (1.0 - lam))
        H = (Z * (w * lam * (1.0 - lam))[:, None]).T @ Z + 1e-9 * np.eye(p)
        step = np.linalg.solve(H, g)
        t = 1.0
        while True:
            new = th + t * step
            ll_new = float(np.sum(w * _logL(Z @ new)))
            if ll_new >= ll - 1e-12 or t < 1e-6:
                break
            t *= 0.5
        done = np.max(np.abs(new - th)) < tol
        th, ll = new, ll_new
        if done:
            ok = True
            break
    return th, ok


def _sandwich(Z, w, th, cl, G):
    eta = Z @ th
    lam = 1.0 / (1.0 + np.exp(-eta))
    H = (Z * (w * lam * (1.0 - lam))[:, None]).T @ Z + 1e-9 * np.eye(Z.shape[1])
    S = Z * (w * (1.0 - lam))[:, None]
    U = np.zeros((G, Z.shape[1]))
    np.add.at(U, cl, S)
    Hi = np.linalg.inv(H)
    return Hi @ (U.T @ U) @ Hi * (G / max(G - 1, 1))


def _pairs(rank, strat):
    """Row numbers (s, t) of every pair inside a stratum with rank[s] > rank[t], and the pair's weight."""
    order = np.argsort(strat, kind="stable")
    st = strat[order]
    cuts = np.flatnonzero(np.diff(st)) + 1
    S, T, W = [], [], []
    for idx in np.split(order, cuts):
        n = idx.size
        if n < 2:
            continue
        r = rank[idx]
        if r.min() == r.max():
            continue
        D = r[:, None] - r[None, :]
        a, b = np.nonzero(D > 0)
        S.append(idx[a])
        T.append(idx[b])
        W.append(D[a, b] / (n - 1.0))
    if not S:
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0)
    return np.concatenate(S), np.concatenate(T), np.concatenate(W).astype(float)


def _ci(est, se):
    return {"est": float(est), "se": float(se), "lo": float(est - Z95 * se), "hi": float(est + Z95 * se)}


def _ratio_contrast(spec, th, V, pos):
    """value, gradient and weak flag of sum_k w_k * th[num_k] / th[den_k]"""
    val, grad, weak = 0.0, np.zeros(th.size), False
    for wt, num, den in spec:
        kn, kd = pos[num], pos[den]
        b, g = th[kd], th[kn]
        if V is not None:
            sd = np.sqrt(max(V[kd, kd], 0.0))
            if not (abs(b) >= 3.0 * sd and abs(b) > 1e-12):
                weak = True
        if abs(b) <= 1e-12:
            return float("nan"), grad, True
        val += wt * g / b
        grad[kn] += wt / b
        grad[kd] -= wt * g / b ** 2
    return float(val), grad, weak


def run(y, x, stratum, cluster=None, mod=None, mod_cols=None, x_names=None, contrasts=None, n_deal=0,
        n_shuffle=0, seed=0, linear=True, ratio_contrasts=None):
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    stratum = np.asarray(stratum)
    cluster = stratum if cluster is None else np.asarray(cluster)
    n, q = x.shape
    if not (y.shape[0] == n == stratum.shape[0] == cluster.shape[0]):
        raise ValueError("y, x, stratum and cluster must have one row each for the same rows")
    keep = np.isfinite(y) & np.all(np.isfinite(x), axis=1)
    if mod is not None:
        mod = np.asarray(mod, dtype=float)
        keep &= np.isfinite(mod)
    y, x, stratum, cluster = y[keep], x[keep], stratum[keep], cluster[keep]
    if mod is not None:
        mod = mod[keep]
    names = list(x_names) if x_names is not None else ["x%d" % j for j in range(q)]
    if len(names) != q:
        raise ValueError("x_names must name every column of x")
    mod_cols = list(range(q)) if (mod is not None and mod_cols is None) else list(mod_cols or [])
    all_names = names + [names[j] + ":mod" for j in mod_cols] if mod is not None else list(names)
    out = {"void": False, "reason": "", "names": all_names, "coef": {}, "ratio": {}, "contrast": {},
           "ratio_contrast": {}, "deal": {},
           "shuffle": {}, "n_shuffle": int(n_shuffle), "linear": None,
           "counts": {"rows": int(y.size), "strata": int(np.unique(stratum).size), "strata_in_pairs": 0,
                      "clusters_in_pairs": 0, "pairs": 0, "q": int(q), "moderated": len(mod_cols) if mod is not None else 0,
                      "converged": False}}
    if y.size == 0:
        out.update(void=True, reason="no complete rows")
        return out
    _, s_code = np.unique(stratum, return_inverse=True)
    _, c_code = np.unique(cluster, return_inverse=True)
    first = np.zeros(s_code.max() + 1, int)
    first[s_code] = c_code
    if np.any(first[s_code] != c_code):
        raise ValueError("cluster must be constant inside a stratum")
    if mod is not None:
        m_first = np.zeros(c_code.max() + 1)
        m_first[c_code] = mod
        if np.any(np.abs(m_first[c_code] - mod) > 1e-12):
            raise ValueError("mod must be the same on all rows of a cluster")
    _, rank = np.unique(y, return_inverse=True)
    S, T, w = _pairs(rank.astype(float), s_code)
    if S.size == 0:
        out.update(void=True, reason="no stratum holds two different answers")
        return out
    pc_all = c_code[S]
    used, pc = np.unique(pc_all, return_inverse=True)
    G = used.size
    DX = x[S] - x[T]

    def design(dx, m_pair):
        return dx if mod is None else np.column_stack([dx, m_pair[:, None] * dx[:, mod_cols]])

    m_used = None if mod is None else m_first[used]
    Z = design(DX, None if mod is None else m_used[pc])
    th, ok = _fit(Z, w)
    out["counts"].update(strata_in_pairs=int(np.unique(s_code[S]).size), clusters_in_pairs=int(G),
                         pairs=int(S.size), converged=bool(ok))
    if not ok or G < 3:
        out.update(void=True, reason="the fit did not converge" if not ok else "fewer than three clusters hold a pair")
        return out
    V = _sandwich(Z, w, th, pc, G)
    se = np.sqrt(np.clip(np.diag(V), 0, None))
    pos = {nm: k for k, nm in enumerate(all_names)}
    for k, nm in enumerate(all_names):
        out["coef"][nm] = _ci(th[k], se[k])
    if mod is not None:
        for j in mod_cols:
            kb, kg = j, pos[names[j] + ":mod"]
            b, g = th[kb], th[kg]
            if abs(b) > 1e-12:
                var = V[kg, kg] / b ** 2 + g ** 2 * V[kb, kb] / b ** 4 - 2 * g * V[kg, kb] / b ** 3
                r = _ci(g / b, np.sqrt(max(var, 0.0)))
                out["ratio"][names[j] + ":mod"] = {"est": r["est"], "lo": r["lo"], "hi": r["hi"]}
    for cname, weights in (contrasts or {}).items():
        c = np.zeros(len(all_names))
        for nm, wt in weights.items():
            c[pos[nm]] = wt
        out["contrast"][cname] = _ci(c @ th, np.sqrt(max(c @ V @ c, 0.0)))
    for rname, spec in (ratio_contrasts or {}).items():
        val, grad, weak = _ratio_contrast(spec, th, V, pos)
        if np.isfinite(val):
            r = _ci(val, np.sqrt(max(grad @ V @ grad, 0.0)))
        else:
            r = {"est": float("nan"), "se": float("nan"), "lo": float("nan"), "hi": float("nan")}
        r["weak"] = bool(weak)
        out["ratio_contrast"][rname] = r
    if mod is not None and n_deal > 0:
        start = th.copy()
        start[q:] = 0.0
        got = []
        got_r = {rname: [] for rname in (ratio_contrasts or {})}
        for d in range(int(n_deal)):
            rng = np.random.default_rng([seed, 1, d])
            md = rng.permutation(m_used)
            thd, okd = _fit(design(DX, md[pc]), w, start=start)
            if okd:
                got.append(thd[q:])
                for rname, spec in (ratio_contrasts or {}).items():
                    vd = _ratio_contrast(spec, thd, None, pos)[0]
                    if np.isfinite(vd):
                        got_r[rname].append(vd)
        for rname, vals in got_r.items():
            if vals:
                col = np.array(vals)
                out["deal"][rname] = {"lo": float(np.percentile(col, 2.5)), "hi": float(np.percentile(col, 97.5)),
                                      "hi95": float(np.percentile(col, 95)), "lo05": float(np.percentile(col, 5)),
                                      "n": int(col.size)}
        if got:
            got = np.array(got)
            for k, j in enumerate(mod_cols):
                col = got[:, k]
                out["deal"][names[j] + ":mod"] = {"lo": float(np.percentile(col, 2.5)), "hi": float(np.percentile(col, 97.5)),
                                                 "hi95": float(np.percentile(col, 95)), "lo05": float(np.percentile(col, 5)),
                                                 "n": int(col.size)}
    if n_shuffle > 0:
        order = np.argsort(s_code, kind="stable")
        bounds = np.flatnonzero(np.diff(s_code[order])) + 1
        groups = np.split(order, bounds)
        count = np.zeros(len(all_names), int)
        for s in range(int(n_shuffle)):
            rng = np.random.default_rng([seed, 2, s])
            xp = x.copy()
            for idx in groups:
                if idx.size > 1:
                    xp[idx] = x[rng.permutation(idx)]
            Zs = design(xp[S] - xp[T], None if mod is None else m_used[pc])
            ths, oks = _fit(Zs, w)
            if oks:
                count += (np.abs(ths) >= np.abs(th))
        for k, nm in enumerate(all_names):
            out["shuffle"][nm] = int(count[k])
    if linear:
        zc = x if mod is None else np.column_stack([x, mod[:, None] * x[:, mod_cols]])
        zc = zc.astype(float).copy()
        yc = y.copy()
        ns = np.bincount(s_code)
        for k in range(zc.shape[1]):
            zc[:, k] -= (np.bincount(s_code, zc[:, k]) / ns)[s_code]
        yc -= (np.bincount(s_code, yc) / ns)[s_code]
        A = zc.T @ zc + 1e-9 * np.eye(zc.shape[1])
        b = np.linalg.solve(A, zc.T @ yc)
        res = yc - zc @ b
        Gl = c_code.max() + 1
        U = np.zeros((Gl, zc.shape[1]))
        np.add.at(U, c_code, zc * res[:, None])
        Ai = np.linalg.inv(A)
        Vl = Ai @ (U.T @ U) @ Ai * (Gl / max(Gl - 1, 1))
        sl = np.sqrt(np.clip(np.diag(Vl), 0, None))
        out["linear"] = {nm: _ci(b[k], sl[k]) for k, nm in enumerate(all_names)}
    return out


def verdict(result, name, kind, m=None, s_min=None, which="coef"):
    if result.get("void"):
        return "void"
    r = result[which][name]
    if which == "ratio_contrast" and (r.get("weak") or not np.isfinite(r["est"])):
        return "void"
    ns = result.get("n_shuffle", 0)
    shuffled_out = bool(which == "coef" and ns and result["shuffle"].get(name, 0) > 0.05 * ns)
    est, lo, hi = r["est"], r["lo"], r["hi"]
    band = result.get("deal", {}).get(name) if which in ("coef", "ratio_contrast") else None
    if kind == "below":
        est, lo, hi = -est, -hi, -lo
        edge = None if band is None else -band["lo05"]
    elif kind == "above":
        edge = None if band is None else band["hi95"]
    else:
        raise ValueError("kind must be 'above' or 'below'")
    if lo > 0 and (m is None or est >= m) and (edge is None or est > edge) and not shuffled_out:
        return "met"
    if s_min is not None and hi < s_min and (lo <= 0 or (edge is not None and est <= edge)):
        return "missed"
    return "undecided"


def selftest():
    # 1. the pairs and their weights on a toy stratum: answers 1, 3, 2 over three rows
    S, T, w = _pairs(np.array([0.0, 2.0, 1.0]), np.array([0, 0, 0]))
    got = sorted(zip(S.tolist(), T.tolist(), np.round(w * 2).astype(int).tolist()))
    assert got == [(1, 0, 2), (1, 2, 1), (2, 0, 1)], got
    # 2. a planted slope and a planted moderation are recovered; the person's level drops out
    rng = np.random.default_rng(7)
    P, R = 600, 14
    person = np.repeat(np.arange(P), R)
    trait = rng.standard_normal(P)
    x = rng.standard_normal(P * R)
    level = 1.5 * rng.standard_normal(P) + 1.0 * trait          # the trait moves the level a lot
    lat = level[person] + (0.8 + 0.3 * trait[person]) * x + rng.logistic(size=P * R)
    y = np.digitize(lat, [1.5, 2.5, 3.2, 4.0, 5.0]).astype(float)   # six answers, piled at the lowest
    r = run(y, x, person, mod=trait[person], x_names=["x"], n_deal=20, seed=3)
    assert not r["void"] and r["counts"]["converged"]
    assert abs(r["coef"]["x"]["est"] - 0.8) < 0.08, r["coef"]["x"]
    assert abs(r["coef"]["x:mod"]["est"] - 0.3) < 0.08, r["coef"]["x:mod"]
    assert verdict(r, "x:mod", "above") == "met"
    # 3. a trait on the level only: no moderation is read on the ordered form
    lat0 = level[person] + 0.8 * x + rng.logistic(size=P * R)
    y0 = np.digitize(lat0, [1.5, 2.5, 3.2, 4.0, 5.0]).astype(float)
    r0 = run(y0, x, person, mod=trait[person], x_names=["x"])
    assert r0["coef"]["x:mod"]["lo"] < 0 < r0["coef"]["x:mod"]["hi"], r0["coef"]["x:mod"]
    assert verdict(r0, "x:mod", "above", s_min=0.3) == "missed"
    # 4. a contrast over stacked items, and the shuffle count
    item = np.tile(np.array([0, 1]), P * R // 2)
    xi = np.column_stack([x * (item == 0), x * (item == 1)])
    lat2 = level[person] + np.where(item == 0, 0.9, 0.4) * x + rng.logistic(size=P * R)
    y2 = np.digitize(lat2, [1.5, 2.5, 3.2, 4.0, 5.0]).astype(float)
    r2 = run(y2, xi, person * 2 + item, cluster=person, x_names=["a", "b"],
             contrasts={"a_minus_b": {"a": 1.0, "b": -1.0}}, n_shuffle=10, seed=5, linear=False)
    assert r2["contrast"]["a_minus_b"]["lo"] > 0 and r2["shuffle"]["a"] == 0
    # 5. a ratio contrast: a trait that widens the spread flattens both arrows alike and cancels; a steepening of
    #    one arrow alone is read
    def two(seed, g1, spread):
        rng = np.random.default_rng(seed)
        P, n = 900, 12
        person = np.repeat(np.arange(P), n)
        m = rng.standard_normal(P)
        x1 = rng.integers(0, 3, P * n).astype(float)
        x2 = rng.integers(0, 3, P * n).astype(float)
        ys = (rng.standard_normal(P)[person] + (0.8 + g1 * m[person]) * x1 + 0.6 * x2
              + np.exp(spread * m[person]) * rng.logistic(size=P * n))
        yy = np.searchsorted(np.quantile(ys, [0.4, 0.6, 0.75, 0.9]), ys).astype(float)
        return run(yy, np.column_stack([x1, x2]), person, mod=m[person], x_names=["a", "b"], linear=False,
                   ratio_contrasts={"own": [[1, "a:mod", "a"], [-1, "b:mod", "b"]]})
    r5 = two(5, 0.0, 0.3)
    assert r5["coef"]["a:mod"]["hi"] < 0 and r5["coef"]["b:mod"]["hi"] < 0
    assert r5["ratio_contrast"]["own"]["lo"] < 0 < r5["ratio_contrast"]["own"]["hi"]
    assert verdict(r5, "own", "above", which="ratio_contrast") == "undecided"
    r6 = two(6, 0.24, 0.3)
    assert r6["ratio_contrast"]["own"]["lo"] > 0 and abs(r6["ratio_contrast"]["own"]["est"] - 0.3) < 0.12
    assert verdict(r6, "own", "above", which="ratio_contrast") == "met"
    assert not r6["ratio_contrast"]["own"]["weak"]
    i40 = np.arange(40)
    r7 = run((i40 % 3).astype(float), np.column_stack([i40 % 2, i40 % 5]).astype(float), np.repeat(np.arange(8), 5),
             x_names=["a", "b"], linear=False, ratio_contrasts={"w": [[1, "a", "b"]]})
    assert r7["void"] or r7["ratio_contrast"]["w"]["weak"]
    # 6. missing values and a void case
    yv = y.copy()
    yv[:5] = np.nan
    assert run(yv, x, person)["counts"]["rows"] == P * R - 5
    assert run(np.ones(10), np.arange(10.0), np.zeros(10, int))["void"]
    print("selftest ok")


if __name__ == "__main__":
    selftest()
