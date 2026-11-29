"""pf_settings.py (script 7, brief P4B): the person as settings, inverted (op_settings_inv), in made worlds.

People and ratings come from op_settings_model (draw_people, drive, rate). Three kinds of source, as brief P4A:
  GAME   K = 1. A play has 12 ratings; a signed surprise (standard normal) at every rating; carry resets at each
         play; scale 0 to 100 step 1; mood offset per play (SD 5 points); 2% arbitrary answers. Medians:
         dial 10, rho_bad 0.6, rho_good 0.3, base 50; noise SD 13.63 so the model explains 35% of the rating
         variance inside a play at the median settings. Count = plays a person (1, 2, 4). half = first against
         second half of the play when one play, else play parity.
  DIARY  K = 4 needs; one rating a day, scale 1 to 7 step 1; every need has an event each day (standard normal,
         correlated 0.3 across needs through one shared day factor); carry runs across days from zero; 2%
         arbitrary answers. Medians: dial 0.677, rho_bad 0.6, rho_good 0.3, base 4; noise SD 1.029, so the
         model explains 20% and a person's rating SD is about 1.15 at the median settings. Count = days
         (7, 14, 30, 56). half = day parity.
  TEXT   K = 4; each text holds one event on one need (need drawn with chances 0.4, 0.3, 0.2, 0.1, direction
         good or bad with equal chance, size 1); carry resets at every text; the feeling is a reading with no
         ends and no rounding, reliability 0.3 (signal variance over reading variance inside a person at the
         median settings: dial 1, base 0, noise SD 0.382). The operator is given the reader's events: the need
         is mislabelled with chance 1 minus a (uniform over the other needs), a in {0.6, 0.8} (variant column
         gauss_a06, gauss_a08), and the direction is flipped with chance 0.1. Count = texts (5, 12, 30, 100).
         half = text parity. The fading rates cannot be learned here (carry resets at every text).
Cut: the operator default M = 3000 candidates is run at M = 1000 here (time limit); nothing else cut.
Spreads (every source): NONE (everyone has the median settings), MID (dial_sd_log 0.3, share_conc 8,
  rho_sd_logit 0.5, base_sd 0.7 of a scale SD) and WIDE (0.6, 2, 1.0, 1.0). "Scale SD" is a person's rating SD at
  the median settings (GAME 16.90, DIARY 1.15, TEXT 0.456): my reading of brief P4A, which does not define it.
Extra worlds:
  ENDS (DIARY, MID spread): base mean 2, one scale point above the floor of 1, as the brief says; with the noise above
         this puts 0.45 of ratings at the floor (measured), more than the third the brief expected.
  MID_OUT10 (DIARY, MID spread): 10% arbitrary answers instead of 2%.
  Rival worlds are run at the two largest counts only (GAME 2 and 4 plays, DIARY 30 and 56 days, TEXT 30 and 100).
  RIVAL_AR (GAME, DIARY; null world with a rival planted): everyone at the median settings, but the noise is
         AR(1) inside a person (inside a play for GAME) with her own coefficient drawn uniform on 0 to 0.8, same
         marginal SD: a persisting mood that looks like a fading rate.
  RIVAL_STRETCH (DIARY, TEXT at a = 0.8): everyone at the median settings, but she stretches her use of the scale:
         rating = base + s (dial D + noise), s log-normal with SD 0.4 on the log scale. This is a difference in the
         dial in rating units, so a claim about the dial here is the rival, not a fault of the posterior.
  share_can_say_met_b05 (last column) is the same verdict with the repeat's bar at 0.5 (narrow unchanged).
  NONE is the world with nothing planted. A "can_say met" in NONE or RIVAL is a false claim (share_can_say_met is
  then the false rate).
Operator variants: gauss (version 1, the default of run) and robust (robust=True; DIARY only, on ENDS and
  MID_OUT10 at every count and on NONE at 30 days, on the same data as gauss). The operator is called as an agent
  would: run(y, x, person, reset, half, scale, robust, M, B=200, seed=replicate), which fits the population
  itself (robustly when robust=True).
Truth columns: true_recovery = Spearman between the true setting and the posterior mean (mean over replicates;
  NaN where the truth does not vary), coverage80 = share of people whose true setting lies between her 10th
  and 90th percentiles. share_0 in TEXT is the need read most often (chance 0.4).
"""
import os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "ops"))
import numpy as np
import op_settings_model as fm
import op_settings_inv as inv

SCRIPT_NO = 7
N = 300                 # people a replicate (stands in for one source's sample)
N_REP = 12              # replicates a cell
N_REP_SMALL = 8         # replicates for DIARY 56 days and TEXT 100 texts (allowed by the brief)
B = 200                 # resampling draws
M = 1000                # candidates a person (the operator default is 3000; 1000 here to fit the time limit)
QUICK = os.environ.get("PF_QUICK") == "1"

GAME_PLAYS = (1, 2, 4)       # plays a person
DIARY_DAYS = (7, 14, 30, 56) # diary days a person
TEXT_N = (5, 12, 30, 100)    # texts a person
RATINGS_PER_PLAY = 12

MED = {"GAME": dict(dial_med=10.0, rho_bad_med=0.6, rho_good_med=0.3, base_mean=50.0),
       "DIARY": dict(dial_med=0.677, rho_bad_med=0.6, rho_good_med=0.3, base_mean=4.0),
       "TEXT": dict(dial_med=1.0, rho_bad_med=0.6, rho_good_med=0.3, base_mean=0.0)}
NOISE = {"GAME": 13.63, "DIARY": 1.029, "TEXT": 0.382}
SCALE_SD = {"GAME": 16.90, "DIARY": 1.15, "TEXT": 0.456}
SCALE = {"GAME": (0.0, 100.0, 1.0), "DIARY": (1.0, 7.0, 1.0), "TEXT": None}
SPREADS = {"NONE": dict(dial_sd_log=0.0, share_conc=np.inf, rho_sd_logit=0.0, base_sd=0.0),
           "MID": dict(dial_sd_log=0.3, share_conc=8.0, rho_sd_logit=0.5, base_sd=0.7),
           "WIDE": dict(dial_sd_log=0.6, share_conc=2.0, rho_sd_logit=1.0, base_sd=1.0)}
TEXT_P = np.array([0.4, 0.3, 0.2, 0.1])
K_OF = {"GAME": 1, "DIARY": 4, "TEXT": 4}


def spread_for(src, world):
    base = {"ENDS": "MID", "MID_OUT10": "MID", "RIVAL_AR": "NONE", "RIVAL_STRETCH": "NONE"}.get(world, world)
    sp = dict(SPREADS[base]); sp.update(MED[src])
    sp["base_sd"] = sp["base_sd"] * SCALE_SD[src]
    if world == "ENDS":
        sp["base_mean"] = 2.0
    return sp


def cells():
    out = []
    for c in GAME_PLAYS:
        for w in ("NONE", "MID", "WIDE") + (("RIVAL_AR",) if c >= 2 else ()):
            out.append(("GAME", c, w, None))
    for c in DIARY_DAYS:
        for w in ("NONE", "MID", "WIDE", "ENDS", "MID_OUT10") + (("RIVAL_AR", "RIVAL_STRETCH") if c >= 30 else ()):
            out.append(("DIARY", c, w, None))
    for c in TEXT_N:
        for a in (0.6, 0.8):
            for w in ("NONE", "MID", "WIDE"):
                out.append(("TEXT", c, w, a))
        if c >= 30:
            out.append(("TEXT", c, "RIVAL_STRETCH", 0.8))
    return out


def make(src, count, world, a, rng):
    K = K_OF[src]
    sp = spread_for(src, world)
    ppl = fm.draw_people(N, K, sp, rng)
    noise = NOISE[src]
    if src == "GAME":
        T = RATINGS_PER_PLAY * count
        x = rng.standard_normal((N, T, 1))
        play = np.arange(T) // RATINGS_PER_PLAY
        reset = np.tile((np.arange(T) % RATINGS_PER_PLAY) == 0, (N, 1))
        half = (np.arange(T) % RATINGS_PER_PLAY >= RATINGS_PER_PLAY // 2).astype(int) if count == 1 else play % 2
        x_op = x
    elif src == "DIARY":
        T = count
        f = rng.standard_normal((N, T, 1))
        x = np.sqrt(0.3) * f + np.sqrt(0.7) * rng.standard_normal((N, T, K))
        reset = None
        half = np.arange(T) % 2
        x_op = x
    else:
        T = count
        need = rng.choice(K, size=(N, T), p=TEXT_P)
        sign = np.where(rng.random((N, T)) < 0.5, -1.0, 1.0)
        x = np.zeros((N, T, K))
        np.put_along_axis(x, need[:, :, None], sign[:, :, None], 2)
        wrong = rng.random((N, T)) >= a
        shift = rng.integers(1, K, size=(N, T))
        rneed = np.where(wrong, (need + shift) % K, need)
        rsign = np.where(rng.random((N, T)) < 0.1, -sign, sign)
        x_op = np.zeros((N, T, K))
        np.put_along_axis(x_op, rneed[:, :, None], rsign[:, :, None], 2)
        reset = np.ones((N, T), bool)
        half = np.arange(T) % 2
    Dm = np.empty((N, T))
    for i in range(N):
        Dm[i] = fm.drive(x[i], ppl["shares"][i], ppl["rho_bad"][i], ppl["rho_good"][i],
                         None if reset is None else reset[i])
    sig = ppl["dial"][:, None] * Dm
    if world == "RIVAL_AR":
        phi = rng.uniform(0.0, 0.8, N)[:, None]
        e = rng.standard_normal((N, T))
        z = np.empty((N, T))
        for t in range(T):
            start = (t % RATINGS_PER_PLAY == 0) if src == "GAME" else (t == 0)
            z[:, t] = e[:, t] if start else phi[:, 0] * z[:, t - 1] + np.sqrt(1 - phi[:, 0] ** 2) * e[:, t]
        eps = noise * z
    else:
        eps = noise * rng.standard_normal((N, T))
    if world == "RIVAL_STRETCH":
        s = np.exp(0.4 * rng.standard_normal(N))[:, None]
        ystar = ppl["base"][:, None] + s * (sig + eps)
    else:
        ystar = ppl["base"][:, None] + sig + eps
    if src == "GAME":
        ystar = ystar + 5.0 * rng.standard_normal((N, count))[:, np.repeat(np.arange(count), RATINGS_PER_PLAY)]
    if SCALE[src] is not None:
        p_out = 0.10 if world == "MID_OUT10" else 0.02
        lo, hi, st = SCALE[src]
        y = fm.rate(ystar, lo, hi, st, p_out, rng)
    else:
        y = ystar
    truth = {"dial": ppl["dial"], "base": ppl["base"], "rho_bad": ppl["rho_bad"], "rho_good": ppl["rho_good"]}
    if K > 1:
        for k in range(K):
            truth["share_%d" % k] = ppl["shares"][:, k]
    person = np.repeat(np.arange(N), T)
    long = dict(y=y.ravel(), x=x_op.reshape(-1, K), person=person,
                reset=None if reset is None else reset.ravel(), half=np.tile(half, N))
    return long, truth, y


def spear(a, b):
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    return inv._spearman(np.asarray(a), np.asarray(b))


def score(res, truth):
    out = {}
    for s in res["settings"]:
        pp = res["per_person"][s]
        mu = np.array(pp["mean"]); p10 = np.array(pp["p10"]); p90 = np.array(pp["p90"])
        tv = truth[s]
        out[s] = dict(rec=spear(tv, mu), cov=float(np.mean((tv >= p10) & (tv <= p90))),
                      nar=res["mean_narrowing"][s], sb=res["repeat"][s]["sb"],
                      met=float(inv.verdict(res, s)["verdict"] == "met"),
                      met05=float(inv.verdict(res, s, bar=0.5)["verdict"] == "met"))
    return out


def fmt(v):
    if isinstance(v, str):
        return v
    if v is None or not np.isfinite(v):
        return "nan"
    return "%.4f" % v


def main():
    rows = []
    hdr = ["source", "count", "spread", "variant", "setting", "N_REP", "true_recovery", "share_recovery_ge_07",
           "narrowing", "coverage80", "repeat_sb", "share_can_say_met", "tradeoff_pair_1", "tradeoff_1",
           "tradeoff_pair_2", "tradeoff_2", "mean_ess", "share_ess_under_30", "tradeoff_pair_3", "tradeoff_3",
           "share_can_say_met_b05"]
    cl = cells()
    for wi, (src, count, world, a) in enumerate(cl):
        nrep = N_REP_SMALL if (src, count) in (("DIARY", 56), ("TEXT", 100)) else N_REP
        if QUICK:
            nrep = 1
        variants = ["gauss"]
        if src == "DIARY" and (world in ("ENDS", "MID_OUT10") or (world == "NONE" and count == 30)):
            variants.append("robust")
        acc = {v: [] for v in variants}
        for rep in range(nrep):
            rng = np.random.default_rng([39, SCRIPT_NO, wi, rep])
            long, truth, ymat = make(src, count, world, a, rng)
            if QUICK and world == "ENDS" and rep == 0:
                print("ENDS floor share", float(np.mean(ymat == 1.0)), file=sys.stderr)
            for v in variants:
                res = inv.run(long["y"], long["x"], long["person"], reset=long["reset"], half=long["half"],
                              scale=SCALE[src], robust=(v == "robust"), M=M, B=B, seed=rep)
                acc[v].append((score(res, truth), res["mean_abs_corr"], res["mean_ess"], res["share_ess_under_30"]))
        for v in variants:
            vname = v if a is None else "%s_a%02d" % (v, int(round(a * 10)))
            sc = acc[v]
            pairs = sc[0][1].keys()
            mac = {p: float(np.mean([r[1][p] for r in sc])) for p in pairs}
            top = sorted(mac.items(), key=lambda kv: (-kv[1], kv[0]))[:3]
            ess = float(np.mean([r[2] for r in sc])); e30 = float(np.mean([r[3] for r in sc]))
            for s in sc[0][0].keys():
                rec = np.array([r[0][s]["rec"] for r in sc])
                recm = float(np.mean(rec)) if np.isfinite(rec).all() else np.nan
                ge = float(np.mean(rec >= 0.7)) if np.isfinite(rec).all() else np.nan
                sbs = np.array([r[0][s]["sb"] for r in sc], float)
                rows.append([src, str(count), world, vname, s, str(len(sc)), fmt(recm), fmt(ge),
                             fmt(float(np.nanmean([r[0][s]["nar"] for r in sc]))),
                             fmt(float(np.mean([r[0][s]["cov"] for r in sc]))),
                             fmt(float(np.nanmean(sbs)) if np.isfinite(sbs).any() else np.nan),
                             fmt(float(np.mean([r[0][s]["met"] for r in sc]))),
                             top[0][0], fmt(top[0][1]), top[1][0], fmt(top[1][1]), fmt(ess), fmt(e30),
                             top[2][0], fmt(top[2][1]),
                             fmt(float(np.mean([r[0][s]["met05"] for r in sc])))])
        print("done", src, count, world, a, file=sys.stderr, flush=True)
    path = os.environ.get("PF_OUT") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "pf_settings.txt")
    with open(path, "w") as fh:
        fh.write("\t".join(hdr) + "\n")
        for r in rows:
            fh.write("\t".join(r) + "\n")


if __name__ == "__main__":
    main()
