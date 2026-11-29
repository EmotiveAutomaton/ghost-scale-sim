import os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
"""pf_slopes_ext.py (script 16, extension of Brief P4A): diaries with fewer needs, longer diaries, more plays.

Imports the worlds, calibration and measures of pf_slopes.py (script 6) unchanged and calls
ops/op_person_slopes.py with its registered defaults and B = 200.
Cells:
  DIARY K = 1 and K = 2 needs: one rating a day, scale 1..7 step 1, every need has an event every day (standard
    normal; with K = 2 correlated 0.3 across needs through one shared day factor), carry over the whole diary,
    2% arbitrary answers, N = 500, half = day parity, days 14, 30, 56, 120, spreads NONE, MID, WIDE, variant
    carry (X = events carried with the true group median rates 0.6 and 0.4). Medians as in script 6 (dial 1,
    base 4). Noise: from a calibration world for each K (seed [39, 16, 0, K], 2,000 people by 56 days at the
    median settings, shares 1/K) so that the model explains 20% of a person's latent variance; "a scale SD" for
    base_sd is the within-person latent SD at the medians for that K. Settings reported: base, dial (K = 1);
    base, dial, share_0 (K = 2).
  DIARY K = 4 at 120 days, spreads MID and WIDE, variant carry: script 6's diary world and calibration as they
    are, at a longer count.
  GAME at 8 plays, spreads NONE, MID, WIDE, variant carry: script 6's game world as it is.
Spreads as in script 6: NONE nothing planted; MID dial_sd_log 0.3, share_conc 8, rho_sd_logit 0.5, base_sd 0.7;
  WIDE 0.6, 2, 1.0, 1.0. The rival worlds of script 6 are not repeated here.
Columns: those of pf_slopes.txt with K added after source. Seeds [39, 16, world_index, replicate], world_index
  numbered from 1 in the order of CELLS below. N_REP = 30 on every cell, B = 200 (no cuts).
"""
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "ops"))
import numpy as np
import pf_slopes as base
from pf_slopes import sm, ops, carry_all, simulate_fast, measure, fmt, nmean, RB, RG, MED, SPREADS

SEED, SCRIPT = 39, 16
N_REP = 30
BOOT = 200
N_DIARY = 500       # people in a daily-diary source
N_CAL = 2000        # calibration people (by CAL_DAYS days) for each K
CAL_DAYS = 56
DAYS = [14, 30, 56, 120]
R2_DIARY = 0.20


def events(rng, N, T, K):
    if K == 1:
        return rng.standard_normal((N, T, 1))
    common = rng.standard_normal((N, T, 1))
    own = rng.standard_normal((N, T, K))
    return np.sqrt(0.3) * common + np.sqrt(0.7) * own


def calibrate_k(K):
    rng = np.random.default_rng([SEED, SCRIPT, 0, K])
    S = carry_all(events(rng, N_CAL, CAL_DAYS, K), RB, RG)
    sig = (MED["DIARY"]["dial"] * S.mean(2)).var(1).mean()
    return dict(noise_sd=np.sqrt(sig * (1 - R2_DIARY) / R2_DIARY), scale_sd=np.sqrt(sig / R2_DIARY))


CALK = {1: calibrate_k(1), 2: calibrate_k(2)}


def spread_k(K, name):
    dsl, conc, rsl, bsd = SPREADS[name]
    return dict(dial_med=MED["DIARY"]["dial"], dial_sd_log=dsl, share_conc=conc, rho_bad_med=RB, rho_good_med=RG,
                rho_sd_logit=rsl, base_mean=MED["DIARY"]["base"], base_sd=bsd * CALK[K]["scale_sd"])


def world_diary_k(rng, spread, days, K):
    N, T = N_DIARY, days
    ppl = sm.draw_people(N, K, spread_k(K, spread), rng)
    x = events(rng, N, T, K)
    y, _ = simulate_fast(ppl, x, CALK[K]["noise_sd"], (1.0, 7.0, 1.0), rng, p_out=0.02)
    Xc = carry_all(x, RB, RG)
    person = np.repeat(np.arange(N), T)
    half = np.tile(np.arange(T) % 2, N)
    return ppl, {"carry": (y.ravel(), Xc.reshape(-1, K), person, half, {})}, float((y == 1.0).mean())


def world_diary4(rng, spread, days, K):
    ppl, out, floor = base.world_diary(rng, spread, days)
    return ppl, {"carry": out["carry"]}, floor


def world_game(rng, spread, plays, K):
    ppl, out, floor = base.world_game(rng, spread, plays)
    return ppl, {"carry": out["carry"]}, floor


CELLS = ([("DIARY", K, sp, d) for K in (1, 2) for sp in ("NONE", "MID", "WIDE") for d in DAYS] +
         [("DIARY", 4, sp, 120) for sp in ("MID", "WIDE")] +
         [("GAME", 1, sp, 8) for sp in ("NONE", "MID", "WIDE")])
KEEP = {1: ("base", "dial"), 2: ("base", "dial", "share_0"), 4: None}
NSRC = dict(GAME=base.N_GAME, DIARY=N_DIARY)
COLS = base.COLS[:1] + ["K"] + base.COLS[1:]


def maker(src, K):
    if src == "GAME":
        return world_game
    return world_diary_k if K in (1, 2) else world_diary4


def main():
    lines = ["\t".join(COLS)]
    for w, (src, K, sp, cnt) in enumerate(CELLS, start=1):
        acc = {}
        floors = []
        for r in range(N_REP):
            rng = np.random.default_rng([SEED, SCRIPT, w, r])
            ppl, variants, floor = maker(src, K)(rng, sp, cnt, K)
            floors.append(floor)
            for vn, (y, X, person, half, kw) in variants.items():
                res = ops.run(y, X, person, half, B=BOOT, seed=int(r), **kw)
                for st, d in measure(res, ppl, X.shape[1], NSRC[src]).items():
                    if KEEP.get(K) is not None and src == "DIARY" and st not in KEEP[K]:
                        continue
                    a = acc.setdefault((vn, st), {})
                    for k, v in d.items():
                        a.setdefault(k, []).append(v)
        for (vn, st), a in acc.items():
            rp = np.asarray(a["rec_pool"], float)
            row = [src, K, cnt, sp, vn, st, N_REP, nmean(a["rec_raw"]), nmean(rp),
                   float(np.mean(np.nan_to_num(rp, nan=-9) >= 0.7)) if np.isfinite(rp).any() else np.nan,
                   nmean(a["repeat"]), nmean(a["repeat_sb"]), float(np.mean(a["rep_met"])),
                   nmean(a["oms"]), nmean(a["pmg"]), nmean(a["omg"]), float(np.mean(a["own_met"])),
                   float(np.mean(a["pool_met"])), nmean(a["undef"]), nmean(a["pmgs"]), float(np.mean(a["pools_met"])),
                   nmean(a["fit"]), nmean(a["inrep"]),
                   nmean(floors), nmean(a["sk_own"]), nmean(a["sk_group"]),
                   float(np.mean(a["rep_met05"])), float(np.mean(a["rep_miss07"]))]
            lines.append("\t".join(fmt(v) for v in row))
        sys.stderr.write("done %s K%d %s %s\n" % (src, K, sp, cnt)); sys.stderr.flush()
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "pf_slopes_ext.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
