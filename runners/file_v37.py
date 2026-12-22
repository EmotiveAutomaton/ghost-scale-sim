"""This is a demonstration in a made world, not evidence about people."""
import argparse
import itertools
import os
from pathlib import Path

from runners import run_v37 as q
from ghostscale.validation.soundingline.v37.base import (
    CAVEAT, DOC, HOME, OUT, PACKET, ROOT, authorize, read, require, sha)
from ghostscale.validation.soundingline.v37 import calibrate as cal


def audited(wave):
    path = OUT/(wave+"_AUDIT.json")
    obj = read(path)
    plan = read(OUT/"plans"/(wave+".json"))
    key = plan.pop("identity")
    state = read(HOME/"waves"/wave/"STATUS.json")
    require(key == q.seal(plan) == obj["registration"] == state["id"] and
            obj["wave"] == wave and obj["packet"] == PACKET and
            obj["panels"] == state["total"] == state["complete"] == plan["panels"] and
            state["state"] in ("verified","diagnose"), "wrong audit identity")
    live = HOME/"waves"/wave/"audit.json"
    require(sha(live) == state["audit"], "final audit")
    final = read(live)
    require(obj["receipts"] == final["receipts"] and
            abs(obj["worker_cpu"]-state["cpu"])<1e-6 and
            obj["gates"] == final["gates"] == cal.gates(wave,obj["tables"]), "audit drift")
    for t, (cell,n), orig in zip(obj["tables"], plan["cells"], final["tables"], strict=True):
        require(t["cell"] == cell and t["n"] == n and
                {k:v for k,v in t.items() if k!="detail"} == orig, "table")
        for v in t["counts"].values():
            require(0 <= v["positive"] <= v["available"] <= n, "count")
    return obj


def c_counts(t):
    detected, flag = t["counts"]["modes"], t["counts"]["crowd"]
    require(detected["available"] == t["n"] and flag["available"] <= detected["positive"],
            "C denominators")
    world = t["cell"]["world"]
    m = detected["positive"]
    classified = flag["available"]
    correct = None
    if world in ("own","crowd") and classified:
        correct = flag["positive"] if world == "crowd" else classified-flag["positive"]
    detail = t["detail"]
    stats = [detail[k] for k in ("entry_entropy","fragile_stay","handover")]
    require(all(0 <= d["n"] <= m and (d["mean"] is None)==(d["n"]==0) for d in stats) and
            stats[2]["n"] == classified, "C3 support")
    return dict(detected=m, total=t["n"], correct=correct, eligible=classified,
                stats=stats, gain=detail["mean_gain"])


def c_table(tables):
    groups = {}
    for t in tables:
        cell = t["cell"]
        key = (cell["noise"],cell["stride"],cell["length"])
        part = groups.setdefault(key, {})
        require(cell["world"] not in part, "duplicate generator")
        part[cell["world"]] = c_counts(t)
    out = ["|Noise|Every k steps|Readings|Own|Crowd|Smooth|None|Own right|Crowd right|",
           "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    figures = ["|Noise|k|Readings|World|Entry entropy|Fragile stay difference|Handover|",
               "|---:|---:|---:|---|---:|---:|---:|"]
    for key, part in sorted(groups.items()):
        require(set(part)=={"own","crowd","smooth","none"}, "C worlds")
        base = "|"+"|".join(map(str,key))+"|"
        order = [part[k] for k in ("own","crowd","smooth","none")]
        modes = [f"{x['detected']}/{x['total']}" for x in order]
        right = [f"{x['correct']}/{x['eligible']}" if x["correct"] is not None else "—"
                 for x in order[:2]]
        out.append(base+"|".join(modes+right)+"|")
        for w in ("own","crowd"):
            values = [f"{d['mean']:.4f} ({d['n']})" if d["n"] else "—" for d in part[w]["stats"]]
            figures.append(base+w+"|"+"|".join(values)+"|")
    return out, figures


def file_c(full=False):
    ref = audited("C1")
    require(ref["panels"] == 800 and len(ref["tables"]) == 4, "reference coverage")
    controls = {t["cell"]["world"]:c_counts(t)["detected"] for t in ref["tables"]}
    passed = max(controls["smooth"],controls["none"]) <= 20
    require(passed == ref["gates"]["passed"], "C gate disagreement")
    brief, figures = c_table(ref["tables"])
    lines = [CAVEAT,"","# C · How much of a mode survives sampling?" if full else
             "# C1 · Can the switching test reject smooth controls?","",
             "**DESCRIPTIVE ONLY.** The reference gate passed." if passed else
             "**Gate missed.** Diagnose before using this instrument. No map is admitted.","",
             f"At noise 1 with 80 consecutive readings, the test detected modes in {controls['own']} "
             f"of 200 own panels and {controls['crowd']} of 200 crowd panels. "
             f"It also called {controls['smooth']} of 200 smooth panels and {controls['none']} of "
             "200 independent panels. Each of these last two counts must be at most 20. "
             "There is no minimum recovery count.","",
             "The switching autoregression has three states. Its static rival has six mixture components. "
             "Both choices came from [160 excluded panels](../../../results/v37/C_PILOTS.json). "
             "The switching model has to gain more than .005 nats per step against each rival, "
             "including the smooth autoregression. Each paired lower limit must also exceed zero. "
             "Every panel supplied 400 fit sequences and 100 held sequences. The intervals use "
             "2,000 paired draws of the complete held sequences.","",
             "## Reference","","The first four counts give detected panels over all panels. "
             "The last two give correct classifications among detected panels with an observed handover statistic. "
             "A dash marks no usable denominator. The classifier calls crowd above .29461748943207977.","",
             *brief,"","### What the reader saw on labelled panels","",
             "Each entry gives the mean and its panel count. Entropy measures balance between urgent entries. "
             "Fragile stay compares high with low demand from the other readings. Handover is the "
             "share of exits where the incoming reading had risen while the outgoing reading had held or risen.","",
             *figures,""]
    waves = ["C1"]
    if full:
        require(passed, "C1 gate")
        grid = audited("C2")
        require(grid["gates"]["passed"] and grid["panels"]==2880 and len(grid["tables"])==144,
                "C2 coverage")
        roster = {(x["cell"]["noise"],x["cell"]["stride"],x["cell"]["length"])
                  for x in grid["tables"]}
        require(roster == set(itertools.product((.5,1.,2.),(1,10,40),(20,40,80,200))), "grid")
        counts, features = c_table(grid["tables"])
        lines += ["## Sampling map","","Each setting uses 20 fresh panels per world. The map includes "
                  "the reference setting on new streams. Keep its denominator separate.","",*counts,"",
                  "## Conditional features by setting","",*features,""]
        waves.append("C2")
    lines += ["## What follows from the build","",
              "In own, a mode holds until its cue subsides. In crowd, a competing need can interrupt it. "
              "The handover measure tracks this distinction by construction at low noise and fine sampling. "
              "The number of detectable panels depends on observation and model fit. "
              "The count of fitted states cannot establish the world's true number of modes.","",
              "## Evidence",""]
    for wave in waves:
        obj = audited(wave)
        h = sha(OUT/(wave+"_AUDIT.json"))
        lines += [f"[{wave} reconstructed counts](../../../results/v37/{wave}_AUDIT.json) "
                  f"cover {obj['panels']:,} panels, {obj['worker_cpu']:.2f} worker CPU seconds including replay "
                  f"and {obj['verify_cpu']:.2f} audit CPU seconds. SHA-256 `{h}`.",""]
    if not full and passed:
        lines += ["This checkpoint covers the reference only. The 36-setting map and final C3 table are pending.",""]
    dest = DOC/("C.md" if full else "C1.md")
    data = "\n".join(lines).encode()
    if dest.exists():
        require(dest.read_bytes()==data, "existing return differs")
    else:
        tmp = dest.with_suffix(f".{os.getpid()}.part")
        tmp.write_bytes(data)
        os.replace(tmp,dest)
    print(dest.name,controls,"gate",passed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("wave", choices=("C1","C2"))
    args = parser.parse_args()
    authorize()
    with q.exclusive(HOME/"filing.lock"):
        file_c(args.wave=="C2")
