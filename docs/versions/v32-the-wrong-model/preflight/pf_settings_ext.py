"""pf_settings_ext.py (script 17, extension of brief P4B): diaries with one need and with two, and a longer diary.

Same made DIARY world as pf_settings.py (read its docstring): one rating a day on a 1 to 7 scale step 1, every
need has an event each day (standard normal; correlated 0.3 across needs through one shared day factor when
K > 1), carry runs across days from zero, 2% arbitrary answers, base 4, rho_bad 0.6, rho_good 0.3 at the
median, noise SD 1.029 so that the model explains about 20% at the median settings (person rating SD about
1.15). The dial median is set for each K so that the signal SD at the median settings is 0.514:
K = 1: 0.465, K = 2: 0.579, K = 4: 0.677 (from the drive variance at equal shares, measured on 1,500 made
diaries of 56 days). Spreads NONE, MID, WIDE as pf_settings.py (base_sd in units of 1.15).
Cells: K = 1 and K = 2 at 14, 30, 56 and 120 days, spreads NONE, MID, WIDE; K = 4 at 120 days, spreads MID and
WIDE. Variant gauss only (run's default). M = 1000 candidates (operator default 3000), N = 300 people, B = 200,
N_REP = 12 (8 at 120 days). half = day parity. Seeds np.random.default_rng([39, 17, world_index, replicate]).
NONE is the world with nothing planted: share_can_say_met there is the false rate.
Columns as pf_settings.txt with K after source.
"""
import os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "ops"))
sys.path.insert(0, HERE)
import numpy as np
import op_settings_model as fm
import op_settings_inv as inv
from pf_settings import SPREADS, NOISE, SCALE, SCALE_SD, score, fmt

SCRIPT_NO = 17
N = 300                  # people a replicate
N_REP = 12
N_REP_LONG = 8           # at 120 days
B = 200
M = 1000                 # candidates a person (operator default 3000)
DAYS = (14, 30, 56, 120) # diary days a person
DIAL_MED = {1: 0.465, 2: 0.579, 4: 0.677}


def cells():
    out = []
    for K in (1, 2):
        for c in DAYS:
            for w in ("NONE", "MID", "WIDE"):
                out.append((K, c, w))
    for w in ("MID", "WIDE"):
        out.append((4, 120, w))
    return out


def make(K, T, world, rng):
    sp = dict(SPREADS[world])
    sp.update(dial_med=DIAL_MED[K], rho_bad_med=0.6, rho_good_med=0.3, base_mean=4.0)
    sp["base_sd"] = sp["base_sd"] * SCALE_SD["DIARY"]
    ppl = fm.draw_people(N, K, sp, rng)
    f = rng.standard_normal((N, T, 1))
    x = np.sqrt(0.3) * f + np.sqrt(0.7) * rng.standard_normal((N, T, K)) if K > 1 else rng.standard_normal((N, T, 1))
    Dm = np.empty((N, T))
    for i in range(N):
        Dm[i] = fm.drive(x[i], ppl["shares"][i], ppl["rho_bad"][i], ppl["rho_good"][i], None)
    ystar = ppl["base"][:, None] + ppl["dial"][:, None] * Dm + NOISE["DIARY"] * rng.standard_normal((N, T))
    lo, hi, st = SCALE["DIARY"]
    y = fm.rate(ystar, lo, hi, st, 0.02, rng)
    truth = {"dial": ppl["dial"], "base": ppl["base"], "rho_bad": ppl["rho_bad"], "rho_good": ppl["rho_good"]}
    if K > 1:
        for k in range(K):
            truth["share_%d" % k] = ppl["shares"][:, k]
    return dict(y=y.ravel(), x=x.reshape(-1, K), person=np.repeat(np.arange(N), T),
                half=np.tile(np.arange(T) % 2, N)), truth


def main():
    hdr = ["source", "K", "count", "spread", "variant", "setting", "N_REP", "true_recovery", "share_recovery_ge_07",
           "narrowing", "coverage80", "repeat_sb", "share_can_say_met", "tradeoff_pair_1", "tradeoff_1",
           "tradeoff_pair_2", "tradeoff_2", "mean_ess", "share_ess_under_30", "tradeoff_pair_3", "tradeoff_3",
           "share_can_say_met_b05"]
    rows = []
    for wi, (K, T, world) in enumerate(cells()):
        nrep = N_REP_LONG if T == 120 else N_REP
        sc = []
        for rep in range(nrep):
            rng = np.random.default_rng([39, SCRIPT_NO, wi, rep])
            long, truth = make(K, T, world, rng)
            res = inv.run(long["y"], long["x"], long["person"], half=long["half"], scale=SCALE["DIARY"],
                          M=M, B=B, seed=rep)
            sc.append((score(res, truth), res["mean_abs_corr"], res["mean_ess"], res["share_ess_under_30"]))
        mac = {p: float(np.mean([r[1][p] for r in sc])) for p in sc[0][1]}
        top = sorted(mac.items(), key=lambda kv: (-kv[1], kv[0]))[:3]
        while len(top) < 3:
            top.append(("none", np.nan))
        ess = float(np.mean([r[2] for r in sc])); e30 = float(np.mean([r[3] for r in sc]))
        for s in sc[0][0]:
            rec = np.array([r[0][s]["rec"] for r in sc])
            ok = np.isfinite(rec).all()
            sbs = np.array([r[0][s]["sb"] for r in sc], float)
            rows.append(["DIARY", str(K), str(T), world, "gauss", s, str(len(sc)),
                         fmt(float(rec.mean()) if ok else np.nan), fmt(float(np.mean(rec >= 0.7)) if ok else np.nan),
                         fmt(float(np.nanmean([r[0][s]["nar"] for r in sc]))),
                         fmt(float(np.mean([r[0][s]["cov"] for r in sc]))),
                         fmt(float(np.nanmean(sbs)) if np.isfinite(sbs).any() else np.nan),
                         fmt(float(np.mean([r[0][s]["met"] for r in sc]))),
                         top[0][0], fmt(top[0][1]), top[1][0], fmt(top[1][1]), fmt(ess), fmt(e30),
                         top[2][0], fmt(top[2][1]),
                         fmt(float(np.mean([r[0][s]["met05"] for r in sc])))])
        print("done", K, T, world, file=sys.stderr, flush=True)
    path = os.environ.get("PF_OUT") or os.path.join(HERE, "pf_settings_ext.txt")
    with open(path, "w") as fh:
        fh.write("\t".join(hdr) + "\n")
        for r in rows:
            fh.write("\t".join(r) + "\n")


if __name__ == "__main__":
    main()
