import os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
"""pf_slopes.py (script 6, Brief P4A): each person's own slopes, pulled toward the group, at real event counts.

People and ratings come from ops/op_settings_model.py (draw_people, rate, carry; simulate is mirrored by
simulate_fast, the same draws with the carry vectorized over people, checked equal to it at start). The operator is
ops/op_person_slopes.py, called as an agent would, with B = 200 (the conventions' made-world default).

Sources (a "count" is the number of rated occasions a person):
  GAME   K = 1. A play has 12 ratings, an event at every rating (signed surprise, standard normal), carry reset
         at the start of every play, scale 0..100 step 1, a mood offset for each play (SD 5 points), 2% arbitrary
         answers. Plays a person 1, 2, 4. N = 2,000. Medians: dial 10 points per unit surprise, base 50,
         rho_bad 0.6, rho_good 0.4. X given to the operator: the event carried with the TRUE group median rates
         (rho_bad 0.6, rho_good 0.4), reset at each play. half = first 6 against last 6 ratings when one play,
         else play parity. On NONE only, a second variant carry_trainmean calls the operator with
         sst="train_mean" (the brief's literal held-out denominator, around her training-half mean).
  DIARY  K = 4 needs, one rating a day, scale 1..7 step 1, every need has an event every day (standard normal,
         correlated 0.3 across needs through one shared day factor), carry over the whole diary (no reset),
         2% arbitrary answers. Days 7, 14, 30, 56. N = 500. half = day parity. Medians: dial 1, base 4,
         rho_bad 0.6, rho_good 0.4. Variants: raw (X = the day's raw events), carry (X = events carried with the
         true group median rates), raw_ownsigma (raw X with the operator's sigma="own", the brief's literal
         standard errors; on NONE and MID only), raw_dialsum (raw X with dial_pooling="sum": the pooled dial
         as the sum of the slopes pooled one by one; MID only).
  TEXT   K = 4, each text one event on one need (need drawn with frequencies 0.4, 0.3, 0.2, 0.1; good or bad with
         equal chance, size 1), carry reset at every text, feeling = latent with no scale ends and noise set to
         a reliability of 0.3. The reader sees the need right with probability a (else uniform over the other
         three) and flips the direction with probability 0.1. Texts 5, 12, 30, 100. N = 1,000. half = text
         parity. Variants a = 0.6 and a = 0.8 (same draws, coupled). Medians: dial 1, base 0.
Noise. Within-person (within-play for GAME) signal variance at the median settings is taken from a
  calibration world (seed [39, 6, 0, 0], 20,000 people or plays); noise variance = signal variance times
  (1 minus R2) / R2 with R2 = 0.35 (GAME), 0.20 (DIARY), 0.30 (TEXT). "A scale SD" (for base_sd) = the
  within-person SD of the latent feeling at the median settings, sqrt(signal variance / R2).
Spreads: NONE every person at the medians (nothing planted). MID dial_sd_log 0.3, share_conc 8,
  rho_sd_logit 0.5, base_sd 0.7 scale SD. WIDE dial_sd_log 0.6, share_conc 2, rho_sd_logit 1.0, base_sd 1.0.
  ENDS (DIARY only) MID with the base mean at 2.7 so that a third of ratings sit at the floor of 1 (0.34 in a
    tuning world; with this noise a base of exactly 2, one point above the floor, would put 0.45 there).
  RIVAL (a rival explanation planted instead of differences in dial or shares; dial and shares at medians):
    GAME  only the fading rates differ (rho_sd_logit 1.0): the operator's carried X uses the group rates, so a
          person who fades slower looks like a person with a bigger dial.
    DIARY only the base differs (base_sd 1.0 scale SD) and its mean sits at 2.7, as ENDS: the floor
          flattens the slopes of low-base people, which can look like a smaller dial.
    TEXT  only the reader's accuracy differs from writer to writer (a uniform on 0.4..1.0 for each writer):
          attenuation that differs by writer can look like a dial that differs by writer.
Reported for each source, count, spread, variant and setting (base = the level, dial, share_k; GAME has no
  shares since K = 1):
  true_recovery_raw / _pooled: Spearman across fitted people between the true setting and the all-data raw or
    pooled estimate, mean over replicates (NaN where the true setting does not vary: NONE, RIVAL). The pooled
    recovery is NaN in a replicate where pooling put every person at the group mean (between_var 0); the mean
    is over the other replicates, and share_recovery_ge_07 counts such a replicate as below 0.7.
  share_recovery_ge_07: share of replicates whose POOLED recovery is at or above 0.7.
  repeat, repeat_sb: mean over replicates; share_repeats_met: share where verdict "repeats" (bar 0.7) is met.
  share_repeats_met_b05 (last column but one): the same verdict at bar 0.5, the repeat the made world ties to a
  recovery of about 0.7 in the game and in text. share_repeats_missed_b07 (last column): the share where the
  verdict at bar 0.7 says "missed" (the whole interval under 0.7).
  own_minus_stranger, pooled_minus_group, own_minus_group: mean held-out differences (the same on every
    setting row of a cell); share_own_beats_stranger, share_pooled_beats_group: share met.
  pooled_minus_group_slopes, share_pooled_slopes_beat_group (added; the repaired held-out test): pooled
    slopes against group slopes, each with her own training-half level refitted, so only slopes compete.
  share_undefined_shares: mean share of fitted people whose all-data dial is not positive.
  Added columns: share_fit (people with an all-data fit / N), share_in_repeat (people with fits in both halves
    / N), share_at_floor (ratings at the scale's floor; NaN for TEXT), skill_own, skill_group.
  NaN in a mean means no replicate had the quantity (for example TEXT at 5 texts: K + 2 = 6 observations are
  needed for any fit).
N_REP = 30 on every cell (no cuts were needed).
"""
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "ops"))
import numpy as np
from scipy.stats import spearmanr
import op_settings_model as sm
import op_person_slopes as ops

SEED, SCRIPT = 39, 6
N_REP = 30
BOOT = 200
N_GAME = 2000      # people in a game-play source
N_DIARY = 500      # people in a daily-diary source
N_TEXT = 1000      # writers in a text source
PLAYS = [1, 2, 4]  # plays a person (GAME)
DAYS = [7, 14, 30, 56]       # diary days a person
TEXTS = [5, 12, 30, 100]     # texts a writer
A_LEVELS = [0.6, 0.8]        # reader's chance of naming the right need
RB, RG = 0.6, 0.4            # median fading rates (bad, good)
R2 = dict(GAME=0.35, DIARY=0.20, TEXT=0.30)
MED = dict(GAME=dict(dial=10.0, base=50.0), DIARY=dict(dial=1.0, base=4.0), TEXT=dict(dial=1.0, base=0.0))
SPREADS = dict(NONE=(0.0, np.inf, 0.0, 0.0), MID=(0.3, 8.0, 0.5, 0.7), WIDE=(0.6, 2.0, 1.0, 1.0))
N_CAL = 20000
FLOOR_BASE = 2.7             # DIARY base mean for ENDS and RIVAL: about a third of ratings at the floor


def carry_all(x, rb, rg, reset=None):
    """Vectorized op_settings_model.carry over people: x [N,T,K], rb, rg scalars or [N]; reset [T] bool."""
    N, T, K = x.shape
    rb = np.broadcast_to(np.asarray(rb, float), (N,))[:, None]
    rg = np.broadcast_to(np.asarray(rg, float), (N,))[:, None]
    S = np.zeros_like(x)
    b = np.zeros((N, K)); g = np.zeros((N, K))
    for t in range(T):
        if reset is not None and reset[t]:
            b[:] = 0.0; g[:] = 0.0
        b = rb * b + np.minimum(x[:, t], 0.0)
        g = rg * g + np.maximum(x[:, t], 0.0)
        S[:, t] = b + g
    return S


def simulate_fast(people, x, noise_sd, scale, rng, reset_t=None, p_out=0.0, offset=None):
    """op_settings_model.simulate with the carry vectorized over people (same draws in the same order; checked
    against it in calibrate()). reset_t [T] bool applies to every person."""
    S = carry_all(x, people["rho_bad"], people["rho_good"], reset_t)
    D = (S * people["shares"][:, None, :]).sum(2)
    y_star = people["base"][:, None] + people["dial"][:, None] * D
    if offset is not None:
        y_star = y_star + offset
    y_star = y_star + noise_sd * rng.standard_normal(y_star.shape)
    lo, hi, step = scale
    return sm.rate(y_star, lo, hi, step, p_out, rng), y_star


def diary_events(rng, N, T):
    common = rng.standard_normal((N, T, 1))
    own = rng.standard_normal((N, T, 4))
    return np.sqrt(0.3) * common + np.sqrt(0.7) * own


def calibrate():
    rng = np.random.default_rng([SEED, SCRIPT, 0, 0])
    x = rng.standard_normal((N_CAL, 12, 1))
    S = carry_all(x, RB, RG, np.r_[True, np.zeros(11, bool)])
    chk = sm.carry(x[0], RB, RG, np.r_[True, np.zeros(11, bool)])
    assert np.allclose(chk, S[0])
    sig_g = (MED["GAME"]["dial"] * S[:, :, 0]).var(1).mean()
    x = diary_events(rng, N_CAL // 10, 56)
    S = carry_all(x, RB, RG)
    sig_d = (MED["DIARY"]["dial"] * S.mean(2)).var(1).mean()   # shares 1/4 each
    sig_t = MED["TEXT"]["dial"] ** 2 * 0.25 ** 2                 # D = W[need] * (+1 or minus 1), W = 1/4
    sp = dict(dial_med=1.0, dial_sd_log=0.4, share_conc=3.0, rho_bad_med=RB, rho_good_med=RG, rho_sd_logit=0.8,
              base_mean=4.0, base_sd=1.0)
    for _ in range(1):
        r1, r2 = (np.random.default_rng([SEED, SCRIPT, 0, 1]) for _ in range(2))
        pp = sm.draw_people(20, 3, sp, r1); sm.draw_people(20, 3, sp, r2)
        xx = r1.standard_normal((20, 9, 3)); r2.standard_normal((20, 9, 3))
        rs = np.r_[True, False, False, True, False, False, False, True, False]
        off = r1.standard_normal((20, 9)); r2.standard_normal((20, 9))
        a1 = sm.simulate(pp, xx, 0.5, (1.0, 7.0, 1.0), r1, reset=np.broadcast_to(rs, (20, 9)), p_out=0.1, offset=off)
        a2 = simulate_fast(pp, xx, 0.5, (1.0, 7.0, 1.0), r2, reset_t=rs, p_out=0.1, offset=off)
        assert np.array_equal(a1[0], a2[0]) and np.allclose(a1[1], a2[1])
    out = {}
    for src, s in (("GAME", sig_g), ("DIARY", sig_d), ("TEXT", sig_t)):
        out[src] = dict(noise_sd=np.sqrt(s * (1 - R2[src]) / R2[src]), scale_sd=np.sqrt(s / R2[src]))
    return out


CAL = calibrate()


def spread_dict(src, name):
    med = MED[src]
    base_mean = med["base"]
    if name in SPREADS:
        dsl, conc, rsl, bsd = SPREADS[name]
    elif name == "ENDS":
        dsl, conc, rsl, bsd = SPREADS["MID"]; base_mean = FLOOR_BASE
    elif name == "RIVAL":
        if src == "GAME":
            dsl, conc, rsl, bsd = 0.0, np.inf, 1.0, 0.0
        elif src == "DIARY":
            dsl, conc, rsl, bsd = 0.0, np.inf, 0.0, 1.0; base_mean = FLOOR_BASE
        else:
            dsl, conc, rsl, bsd = 0.0, np.inf, 0.0, 0.0
    return dict(dial_med=med["dial"], dial_sd_log=dsl, share_conc=conc, rho_bad_med=RB, rho_good_med=RG,
                rho_sd_logit=rsl, base_mean=base_mean, base_sd=bsd * CAL[src]["scale_sd"])


def spear(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 4 or np.ptp(a[m]) == 0 or np.ptp(b[m]) == 0:
        return np.nan
    return spearmanr(a[m], b[m])[0]


def measure(res, ppl, K, N):
    """Per-setting and per-cell numbers from one operator result."""
    P = res["people"]
    ids = np.array(P["ids"], dtype=int)
    arr = lambda v: np.array([np.nan if z is None else z for z in v], float)
    rows = {}
    settings = [("base", "level", ppl["base"], arr(P["level_raw"]), arr(P["level_pooled"])),
                ("dial", "dial", ppl["dial"], arr(P["dial_raw"]), arr(P["dial_pooled"]))]
    if K > 1:
        for k in range(K):
            settings.append(("share_%d" % k, "share_%d" % k, ppl["shares"][:, k], arr(P["share_raw"][k]),
                             arr(P["share_pooled"][k])))
    for name, rname, true, raw, pooled in settings:
        t = np.asarray(true)[ids] if ids.size else np.array([])
        r = res["repeat"].get(rname, {})
        rows[name] = dict(
            rec_raw=spear(t, raw) if ids.size else np.nan,
            rec_pool=spear(t, pooled) if ids.size else np.nan,
            repeat=np.nan if r.get("r") is None else r["r"],
            repeat_sb=np.nan if r.get("repeat_sb") is None else r["repeat_sb"],
            rep_met=float(ops.verdict(res, rname, "repeats", bar=0.7)["verdict"] == "met"),
            rep_met05=float(ops.verdict(res, rname, "repeats", bar=0.5)["verdict"] == "met"),
            rep_miss07=float(ops.verdict(res, rname, "repeats", bar=0.7)["verdict"] == "missed"))
    h = res["heldout"]
    g = lambda k: np.nan if h[k]["d"] is None else h[k]["d"]
    c = res["counts"]
    cell = dict(oms=g("own_minus_stranger"), pmg=g("pooled_minus_group"), omg=g("own_minus_group"),
                pmgs=g("pooled_minus_group_slopes"),
                pools_met=float(ops.verdict(res, None, "pooled_slopes_beat_group")["verdict"] == "met"),
                own_met=float(ops.verdict(res, None, "own_beats_stranger")["verdict"] == "met"),
                pool_met=float(ops.verdict(res, None, "pooled_beats_group")["verdict"] == "met"),
                undef=c["n_undefined_share"] / c["n_fit"] if c["n_fit"] else np.nan,
                fit=c["n_fit"] / N, inrep=c["n_repeat"] / N,
                sk_own=np.nan if h["skill_own"] is None else h["skill_own"],
                sk_group=np.nan if h["skill_group"] is None else h["skill_group"])
    for r in rows.values():
        r.update(cell)
    return rows


def world_game(rng, spread, plays):
    N, T = N_GAME, 12 * plays
    ppl = sm.draw_people(N, 1, spread_dict("GAME", spread), rng)
    x = rng.standard_normal((N, T, 1))
    reset_t = (np.arange(T) % 12) == 0
    mood = np.repeat(5.0 * rng.standard_normal((N, plays)), 12, axis=1)
    y, _ = simulate_fast(ppl, x, CAL["GAME"]["noise_sd"], (0.0, 100.0, 1.0), rng, reset_t=reset_t, p_out=0.02,
                         offset=mood)
    Xc = carry_all(x, RB, RG, reset_t)
    t = np.arange(T)
    half_t = ((t % 12) >= 6).astype(int) if plays == 1 else ((t // 12) % 2)
    person = np.repeat(np.arange(N), T)
    floor = float((y == 0.0).mean())
    out = {"carry": (y.ravel(), Xc.reshape(-1, 1), person, np.tile(half_t, N), {})}
    if spread == "NONE":
        out["carry_trainmean"] = out["carry"][:4] + ({"sst": "train_mean"},)
    return ppl, out, floor


def world_diary(rng, spread, days):
    N, T = N_DIARY, days
    ppl = sm.draw_people(N, 4, spread_dict("DIARY", spread), rng)
    x = diary_events(rng, N, T)
    y, _ = simulate_fast(ppl, x, CAL["DIARY"]["noise_sd"], (1.0, 7.0, 1.0), rng, p_out=0.02)
    Xc = carry_all(x, RB, RG)
    person = np.repeat(np.arange(N), T)
    half = np.tile(np.arange(T) % 2, N)
    floor = float((y == 1.0).mean())
    out = {"raw": (y.ravel(), x.reshape(-1, 4), person, half, {}),
           "carry": (y.ravel(), Xc.reshape(-1, 4), person, half, {}),
           }
    if spread in ("NONE", "MID"):
        out["raw_ownsigma"] = (y.ravel(), x.reshape(-1, 4), person, half, {"sigma": "own"})
    if spread == "MID":
        out["raw_dialsum"] = (y.ravel(), x.reshape(-1, 4), person, half, {"dial_pooling": "sum"})
    return ppl, out, floor


def world_text(rng, spread, texts):
    N, T, K = N_TEXT, texts, 4
    ppl = sm.draw_people(N, K, spread_dict("TEXT", spread), rng)
    need = rng.choice(K, size=(N, T), p=[0.4, 0.3, 0.2, 0.1])
    sign = np.where(rng.random((N, T)) < 0.5, -1.0, 1.0)
    x = np.zeros((N, T, K))
    x[np.arange(N)[:, None], np.arange(T)[None, :], need] = sign
    _, ystar = simulate_fast(ppl, x, CAL["TEXT"]["noise_sd"], (-1e9, 1e9, 1e-9), rng, reset_t=np.ones(T, bool))
    u_lab = rng.random((N, T))
    other = (need + 1 + rng.integers(0, K - 1, size=(N, T))) % K
    flip = rng.random((N, T)) < 0.1
    a_person = 0.4 + 0.6 * rng.random(N)
    person = np.repeat(np.arange(N), T)
    half = np.tile(np.arange(T) % 2, N)
    out = {}
    levels = [("a_person", a_person[:, None])] if spread == "RIVAL" else [("a=%.1f" % a, a) for a in A_LEVELS]
    for nm, a in levels:
        seen = np.where(u_lab < a, need, other)
        s = np.where(flip, -sign, sign)
        Xr = np.zeros((N, T, K))
        Xr[np.arange(N)[:, None], np.arange(T)[None, :], seen] = s
        out[nm] = (ystar.ravel(), Xr.reshape(-1, K), person, half, {})
    return ppl, out, np.nan


CELLS = ([("GAME", sp, c) for sp in ("NONE", "MID", "WIDE", "RIVAL") for c in PLAYS] +
         [("DIARY", sp, c) for sp in ("NONE", "MID", "WIDE", "ENDS", "RIVAL") for c in DAYS] +
         [("TEXT", sp, c) for sp in ("NONE", "MID", "WIDE", "RIVAL") for c in TEXTS])
MAKER = dict(GAME=world_game, DIARY=world_diary, TEXT=world_text)
NSRC = dict(GAME=N_GAME, DIARY=N_DIARY, TEXT=N_TEXT)
COLS = ["source", "count", "spread", "variant", "setting", "N_REP", "true_recovery_raw", "true_recovery_pooled",
        "share_recovery_ge_07", "repeat", "repeat_sb", "share_repeats_met", "own_minus_stranger",
        "pooled_minus_group", "own_minus_group", "share_own_beats_stranger", "share_pooled_beats_group",
        "share_undefined_shares", "pooled_minus_group_slopes", "share_pooled_slopes_beat_group", "share_fit",
        "share_in_repeat", "share_at_floor", "skill_own", "skill_group",
        "share_repeats_met_b05", "share_repeats_missed_b07"]


def fmt(v):
    if isinstance(v, str):
        return v
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    v = float(v)
    if not np.isfinite(v):
        return "nan"
    s = "%.4f" % v
    return "0.0000" if s == "-0.0000" else s


def nmean(v):
    v = np.asarray(v, float)
    return np.nan if not np.isfinite(v).any() else float(np.nanmean(v))


def main():
    only = sys.argv[1] if len(sys.argv) > 1 else None
    nrep = int(sys.argv[2]) if len(sys.argv) > 2 else N_REP
    lines = ["\t".join(COLS)]
    for w, (src, sp, cnt) in enumerate(CELLS, start=1):
        if only and only != "ALL" and src != only:
            continue
        acc = {}
        floors = []
        for r in range(nrep):
            rng = np.random.default_rng([SEED, SCRIPT, w, r])
            ppl, variants, floor = MAKER[src](rng, sp, cnt)
            floors.append(floor)
            for vn, (y, X, person, half, kw) in variants.items():
                res = ops.run(y, X, person, half, B=BOOT, seed=int(r), **kw)
                for st, d in measure(res, ppl, X.shape[1], NSRC[src]).items():
                    a = acc.setdefault((vn, st), {})
                    for k, v in d.items():
                        a.setdefault(k, []).append(v)
        for (vn, st), a in acc.items():
            rp = np.asarray(a["rec_pool"], float)
            row = [src, cnt, sp, vn, st, nrep, nmean(a["rec_raw"]), nmean(rp),
                   float(np.mean(np.nan_to_num(rp, nan=-9) >= 0.7)) if np.isfinite(rp).any() else np.nan,
                   nmean(a["repeat"]), nmean(a["repeat_sb"]), float(np.mean(a["rep_met"])),
                   nmean(a["oms"]), nmean(a["pmg"]), nmean(a["omg"]), float(np.mean(a["own_met"])),
                   float(np.mean(a["pool_met"])), nmean(a["undef"]), nmean(a["pmgs"]), float(np.mean(a["pools_met"])),
                   nmean(a["fit"]), nmean(a["inrep"]),
                   nmean(floors), nmean(a["sk_own"]), nmean(a["sk_group"]),
                   float(np.mean(a["rep_met05"])), float(np.mean(a["rep_miss07"]))]
            lines.append("\t".join(fmt(v) for v in row))
        sys.stderr.write("done %s %s %s\n" % (src, sp, cnt)); sys.stderr.flush()
    here = os.path.dirname(os.path.abspath(__file__))
    out = os.path.join(here, "pf_slopes.txt") if not only else os.path.join(os.path.dirname(here), "p4a_part_%s.tmp" % only)
    with open(out, "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
