"""Public summaries for V36 anonymous intervention and calibration panels."""
from collections import Counter
import math

from ghostscale.validation.soundingline.v36.protocol import (
    PACKET, TRANSFERS, digest, encode, read, save, sha)
from ghostscale.validation.soundingline.v36.anonymous import (
    ARMS, CASES, PLANTED, STATS, stream)
from runners import run_v36 as native
from runners.anonymous_v36 import ROOT, require


def calibration(group, rows):
    require(group in CASES and [r["id"] for r in rows] == list(range(200)), "panel coverage")
    planted = group in PLANTED
    def count(field):
        return sum(r[field] is True for r in rows)
    hits = count("correct" if planted else "complete")
    return dict(identifiable=planted, n=200, events=hits,
                criterion_pass=hits >= 160 if planted else hits <= 20,
                complete=count("complete"), rank=count("rank"),
                partial=sum(0 < r["stable"] < r["k"] for r in rows),
                stable_all=sum(r["stable"] == r["k"] for r in rows),
                stable_histogram=dict(sorted(Counter(str(r["stable"]) for r in rows).items())),
                one_channel=count("coarse_correct" if planted else "coarse_complete"),
                panels=rows)


def weights():
    import numpy as np
    g = stream("analysis","paired-crossed",2000)
    f, w = g.multinomial(16, np.full(16, 1/16), size=(2,2000))/16
    return f, w


def contrasts(cube, draws):
    """Two transfers stay together. Resample the numerator and exposure jointly."""
    import numpy as np
    require(cube.shape in ((16,2,16,12),(16,2,16,16)) and np.isfinite(cube).all(),
            "expected paired 16 fits and 16 blocks")
    require(np.all((cube[...,5] >= 0) & (cube[...,5] <= 1)), "eligibility")
    f,w = draws
    def ratio(z):
        den = z[...,5]
        return np.divide(z[...,4]-z[...,3],den,out=np.full_like(den,np.nan),where=den>0)
    base = cube.mean((0,2))
    point = ratio(base)
    a = cube[...,3:6]
    def divide(v):
        return np.divide(v[...,1]-v[...,0], v[...,2], out=np.full_like(v[...,2],np.nan), where=v[...,2]>0)
    paired = divide(np.einsum("di,itjk,dj->dtk",f,a,w,optimize=True))
    fits = divide(np.einsum("di,itk->dtk",f,a.mean(2)))
    blocks = divide(np.einsum("dj,tjk->dtk",w,a.mean(0)))
    radius = (np.quantile(np.max(abs(paired-point),axis=1),.95)
              if np.isfinite(paired).all() else None)
    results = {}
    for i,tr in enumerate(TRANSFERS):
        z = base[i]
        def ci(x):
            return np.quantile(x[:,i],[.025,.975]) if np.isfinite(x[:,i]).all() else None
        def conditional(num):
            return num/z[5] if z[5] > 0 else None
        row = dict(intact=z[0], ablated=z[1], restored=z[2], support=round(z[5]*12800),
                   exposures=12800, ordinary_damage=z[1]-z[0], random_supported=conditional(z[3]),
                   ablated_supported=conditional(z[4]), mean_norm=z[10], mean_directions=z[11],
                   selective_damage=conditional(z[4]-z[3]), ci95=ci(paired), fit95=ci(fits),
                   block95=ci(blocks), simultaneous95=None if radius is None else
                   [point[i]-radius,point[i]+radius], empty_draws=int(np.isnan(paired[:,i]).sum()),
                   immediate_damage=z[7]-z[6], immediate_selective=conditional(z[9]-z[8]))
        if len(z) == 16:
            row.update(reverse_intact=z[12], reverse_ablated=z[13],
                       reverse_selective=conditional(z[15]-z[14]))
        results[tr] = row
    return results


def assemble(group, units, draws):
    import numpy as np
    require([r["rep"] for r in units] == list(range(16)) and
            all(len(r["rows"]) == 32 and r["n"] == 1600 for r in units), "coverage")
    fields = list(STATS[:12] if group[0] == "B" else (*STATS,"reverse_on_support"))
    values = np.asarray([[r["means"] + ([r["reverse_on_support"]] if len(fields)==16 else [])
                          for r in a["rows"]] for a in units],float).reshape(16,2,16,len(fields))
    results = contrasts(values, draws)
    decisions = [u["alignment"] for u in units]
    pair_count = sum(len(d["pairs"]) for d in decisions)
    selected_matches = sum(any(j == d["selected"] for _,j in d["pairs"]) for d in decisions)
    for i, tr in enumerate(TRANSFERS):
        held = [v for a in units for row in a["rows"][16*i:16*(i+1)] for v in row["held"]]
        require(len(held) == 16*pair_count, "held coverage")
        valid = [v for v in held if v is not None]
        results[tr].update(held_possible=len(held), held_observed=len(valid),
                           held_above=sum(v >= .70 for v in valid),
                           held_mean=math.fsum(valid)/len(valid) if valid else None)
    return dict(group=group, fits=16, blocks=16, worlds_per_block=50, fields=fields,
                transfers=TRANSFERS, summary=results, development_pairs=pair_count,
                selected_matched=selected_matches,
                all_thresholds={k:sum(d["matches"][k] for d in decisions) for k in decisions[0]["matches"]},
                worker_cpu_seconds=math.fsum(u["cpu"] for u in units),
                units=[dict(id=u["id"],rep=u["rep"],parents=u["parents"],
                            alignment=u["alignment"],blocks=u["rows"]) for u in units])


def report(home):
    p = home/"anonymous"
    require(sha(p/"checked.json") == read(p/"checked.sha.json")["sha"], "audit cache")
    data = read(p/"checked.json")
    stats = data["stats"]
    reg = read(p/"registered.json")
    records = data["records"]
    require(stats["registration"] == digest(encode(reg)) == read(ROOT/"ANONYMOUS_MANIFEST.json")["registration"]
            and stats["packet"] == PACKET and len(records) == 298, "binding")
    for j,r in zip(reg["jobs"],records,strict=True):
        require(r["identity"] == digest(encode(j)) and r["alignment"] == j["alignment"]
                and all(j[k] == r[k] for k in ("id","stage","group","rep"))
                and r["rows_sha"] == digest(encode(r["rows"])), "cache row")
    def selected(g):
        return [r for r in records if r["stage"] == "primary" and r["group"] == g]
    calib = {g:calibration(g, [row for r in selected(g) for row in r["rows"]]) for g in CASES}
    draws = weights()
    tables = {g:assemble(g,selected(g),draws) for g in ARMS}
    dest = ROOT/"anonymous"
    receipts = [{k:v for k,v in r.items() if k not in ("rows","alignment")} for r in records]
    save(dest/"RECEIPTS.json",dict(**stats, records=receipts))
    files = {}
    for g, tab in dict(calibration=calib, **tables).items():
        path = dest/(g+".json")
        save(path,tab)
        files[g] = dict(path=path.name,sha256=sha(path))
    gates = {g:row["criterion_pass"] for g,row in calib.items()}
    save(dest/"INDEX.json",dict(packet=PACKET,registration=stats["registration"],files=files,
         receipt_sha=sha(dest/"RECEIPTS.json"), primary_jobs=256, excluded_jobs=42, calibration=gates,
         naming="SEALED", draws=2000, interval_family="Both transfers within each model setting",
         margin=.02, scope="Descriptive. Counts remain unresolved."))
    snap = read(ROOT/"CURRENT_STATUS.json")
    snap["anonymous"] = dict(registered=256,verified=256,queue_state="drained",gear=2,excluded=42,
        verified_utc=stats["verified_utc"],ended_utc=stats["ended_utc"],index="anonymous/INDEX.json",
        captured_charges_through_anonymous=stats["used"])
    save(ROOT/"CURRENT_STATUS.json",snap)
    for g, r in calib.items():
        print(g,r["events"],r["partial"],r["one_channel"],r["criterion_pass"])
    for g, tab in tables.items():
        print(g,tab["development_pairs"],tab["selected_matched"],[
            (round(z["selective_damage"],4) if z["support"] else None, z["support"])
            for z in tab["summary"].values()])


if __name__ == "__main__":
    native.priority()
    home,_ = native.paths()
    with native.owner(home/"owner.lock"):
        require(native.workers(home,2)>0,"no slot")
        report(home)
