"""Interim local collector. Never read an unfinished scientific output as evidence."""
import json
from pathlib import Path
import sys
from ghostscale.validation.soundingline.v35.protocol import (
    CUTOFF, DOC, IDS, LIMIT, LOCAL, NOTICE, OPEN, OUT, PHASES, UNITS, digest, encode, now, read, write)
from runners.run_v35 import ledger, sources

BASE=Path("docs/exchange/NS1/G")


def load(f):
    v=read(OUT/f"{f}_VALIDITY.json")
    p=OUT/f"{f}_CELLS.json"
    if not (v["verified"] and v["full_replay"] and v["aggregate"]==digest(p)
            and v["source"]==sources(f) and [r["phase"] for r in v["phases"]]==list(PHASES)
            and v["phases"][3]["aggregate"]==v["phases"][2]["aggregate"]==digest(p)
            and all(all(n==1 for n in r["pools"]) and not r["gpu"] for r in v["phases"])):
        raise ValueError("invalid validity binding "+f)
    return read(p),v


def interval(s):
    lo,hi=s["interval"]
    return f"{s['mean']:.6f} [{lo:.6f}, {hi:.6f}]"


def body(f,z):
    if f=="A":
        out=["## When is a second reading redundant?", "",
             f"At a copying probability of {z['cross']:.9f}, the two sources tie. "
             f"Always using the archive pays {z['fixed']:.4f}. Disclosure of the regime pays "
             f"{z['informed']:.4f}, a difference of {z['gain']:.4f}. Removing the fallback "
             "makes a second equally accurate vote worth zero before fees.", "",
             "The table gives optimal expected payoff per free trial when outcomes are hidden or revealed. "
             "The first paid exploration in the hidden arm occurs at 15 trials.", "",
             "| Remaining trials | First choice | Hidden | Payoffs revealed |", "|---:|---|---:|---:|"]
        out.extend(f"| {r['steps']} | {r['first']} | {r['per_step']:.7f} | {r['payoff_per_step']:.7f} |"
                   for r in z["finite_horizon"])
        out.extend(["", "## How many separate intervals can one operation produce?", "",
                    "Seventeen decision settings give these inspection regions. Coverage is the length "
                    "of the prior interval on which inspection strictly pays.", "",
                    "| Accuracy | Price | Regions | Coverage |", "|---:|---:|---:|---:|"])
        out.extend(f"| {r['accuracy']} | {r['price']} | {r['count']} | {r['length']:.5f} |"
                   for r in z["envelopes"] if r["settings"]==17 and (r["price"]==.00001 or r["accuracy"]==.55))
        out+=["","All 105 envelopes agreed with independent Bayes risk at 2,001 priors each. "
              "The V33 library check matched 24 cases. These are arithmetic controls."]
        return out
    if f=="B":
        out=["## Can a learned preference move to the new source?", "",
             "Both rules receive the same paid introductions and 8,192 training examples per seed. "
             "The role rule is given the remapping. The location rule keeps its original indices. "
             "The comparison tests using a given mapping. It cannot establish discovery of the roles.", "",
             "Rows show free payoff after swapping positions. Brackets give 95% crossed bootstrap "
             "intervals over eight training seeds and eight blocks of 25 evaluation worlds. "
             "The last column compares using old history with choosing the archive after an independent redraw.", "",
             "| Forced pairs | Forced cost | Role | Location | Paired gain | Redraw gain |",
             "|---:|---:|---:|---:|---|---|"]
        for r in z["curve"]:
            k=r["dose"]
            y=next(a for a in z["layout"] if a["dose"]==k and a["layout"]=="position")
            p=y["policies"]
            out.append(f"| {k} | {y['forced_cost']:.2f} | {p['role']['payoff']:.5f} | "
                       f"{p['location']['payoff']:.5f} | {interval(r['role_minus_habit'])} | "
                       f"{interval(r['reset_obsolete_minus_archive'])} |")
        out+=["","## What follows a reversal?", "",
              "After 16 forced pairs and 32 voluntary trials, the following eight choices are free. "
              "Numbers are fractions using the previously optimal source. The final column gives "
              "the gate’s mean excess error over the change-point policy.", "",
              "| Announcement | Learned gate, first eight | Change-point rule, first eight | Excess |","|---|---|---|---|"]
        for name,s in z["switch"].items():
            show=lambda key:", ".join(f"{x:.3f}" for x in s[key]["first_eight"])
            out.append(f"| {name} | {show('role')} | {show('change_point')} | {interval(s['excess'])} |")
        out+=["","A fixed-regime posterior can stick at zero after one disagreement. Choosing the archive "
              "can prevent later evidence about copying. Excess lag here need not imply caching. "
              "No forced act contributes to the free payoff. The .0077 one-trial disclosure value "
              "does not bound comparisons with an actively misdirected habit."]
        return out
    if f=="C":
        out=["## How much does an orientation help?", "",
             "At capacity ten, the mean fraction of ideal gross improvement over eight fitted seeds was"]
        for name in ("pure","blurred","uniform"):
            x=[next(p["gross_fraction"] for p in r["curve"] if p["capacity"]==10)
               for r in z["anchor"] if r["case"]==name]
            out.append(f"- {name.capitalize()} directions · {sum(x)/len(x):.3%}")
        out+=["","The ten pure lines are supplied by the pair geometry. The continuous decision is separate. "
              "The paid test charges 0.07 for an observation and 0.00001 per routing multiply-add. "
              "The intervals resample training seeds and world blocks independently.", "",
              "| Held test | Geometric | Direct | Gain and 95% interval |", "|---|---:|---:|---|"]
        for r in z["paid"]:
            out.append(f"| {r['held'].replace('_',' ')} | {r['geometric']:.6f} | {r['direct']:.6f} | {interval(r['difference'])} |")
        out+=["","The first paid comparison prices dot products and the fitted predictor. "
              "Timing and full deployment overhead remain separate requirements for a savings claim. "
              "Both agents see calibration trials for the new columns and no reward labels for them."]
        return out
    return z["report"]


def route(f,z):
    if f=="A":
        return "A-source", "fixture", "gain from revealed copying regime", z["gain"], None, None, "best fixed source"
    if f=="B":
        x=z["curve"][3]["role_minus_habit"]
        return "B-swap","held-out","role minus location after remapping at 16 pairs",x["mean"],x["interval"],200,"location habit"
    if f=="C":
        x=z["paid"][0]["difference"]
        return "C-paid","held-out","paid gain on new columns",x["mean"],x["interval"],200,"ordinary predictor"
    return z.get("route")


def emit(families):
    BASE.mkdir(parents=True,exist_ok=True)
    pins={}
    for target,want in (("S","ABCEG"),("T","ABDEI")):
        rows=[]
        for f in want:
            if f not in families or not route(f,families[f]):
                continue
            z=families[f]
            name,scope,outcome,estimate,ci,n,rival=route(f,z)
            row=dict(schema="NS1.1",id=name,revision=1,supersedes=None,consumer="SOURCE" if target=="S" else "TP216–219, TP222",
                     scope=scope,status=z["units"][name],population="simulated "+name,
                     cutoff="before free choice",outcome=outcome,metric="payoff" if f in "ABC" else "cost difference",
                     unit="per decision" if f in "ABC" else "per episode",direction="higher",
                     estimate=estimate,interval=ci,n=n,reason="exact enumeration" if ci is None else "paired crossed interval",
                     rival=rival,limit="synthetic only, see linked design",action="verify only",
                     report=f"../../../versions/v35-search-and-control/{f}.md")
            row.update({"from":"G","to":target})
            rows.append(row)
        path=BASE/f"to-{target}.jsonl"
        data=b"".join(map(encode,rows))
        if path.exists() and not data.startswith(path.read_bytes()):
            raise ValueError("revision conflict")
        write(path,data)
    for f in families:
        pins.update(sources(f))
    index=(NOTICE+"\n\n# NS1 · Ghost Scale · prepared locally\n\n"
           "No release or receipt is implied. Recreate the source fixture by enumerating an equally likely "
           "binary side, an 80% first reading, a repeat that copies it with probability q and otherwise "
           "samples at 80%, and an independent 78% archive. The last two cost .02 and .03. "
           "Pay .90 for a correct side or .75 for the fallback. The [design](../../../versions/v35-search-and-control/README.md) "
           "and [first comparison](../../../versions/v35-search-and-control/A.md) give the checks. "
           "Only aggregate synthetic comparisons are prepared. No received or independently used status is inferred.\n")
    write(BASE/"INDEX.md",index.encode())
    payloads=[BASE/x for x in ("INDEX.md","to-S.jsonl","to-T.jsonl")]
    payloads.extend(DOC/f"{f}.md" for f in families)
    write(BASE/"manifest.json",dict(schema="NS1.1",sender="G",utc=now(),registration_commit=None,
          registration_base=OPEN,reason="local source hashes only, pending release",source_and_operator_pins=pins,
          release_class="prepared",seed_split="V35 CRC32 v1",files={p.as_posix():dict(bytes=p.stat().st_size,
          sha256=digest(p)) for p in payloads}))


def collect():
    units={k:"awaiting family implementation or admission" for k in IDS}
    units["I-names"]="sealed until discovery lock"
    families={}
    for f in UNITS:
        if not (OUT/f"{f}_VALIDITY.json").exists():
            continue
        z,v=load(f)
        families[f]=z
        units.update(z["units"])
        text=[NOTICE,"",f"# V35 · {f}","",*body(f,z),"","## Evidence","",
              "The original and replay matched byte for byte. Pilot outcomes are excluded. "
              "These comparisons carry no historical verdict or family-wide significance claim.", "",
              f"[Cells](../../../results/v35/{f}_CELLS.json) · [Checks](../../../results/v35/{f}_VALIDITY.json) · "
              "[Design](README.md)",""]
        write(DOC/f"{f}.md","\n".join(text).encode())
    charged=ledger()
    status=dict(version="V35",base=OPEN,as_of_utc=now(),gear=1,worker_limit=1,thread_limit=1,gpu=False,
                cutoff_utc_epoch=CUTOFF,ceiling_cpu_hours=LIMIT,charged_cpu_seconds=charged,
                setup_and_filing_allowance_in_protected_seconds=300,phase_overhead_seconds=2,
                units=units,verified_exports=list(families),publication="local only",
                transfer="prepared" if "A" in families else "pending",historical_claims_changed=False)
    write(OUT/"CURRENT_STATUS.json",(json.dumps(status,indent=2,ensure_ascii=False)+"\n").encode())
    if "A" in families:
        emit(families)
    print("Verified exports",list(families),"charged",sum(charged.values()),"seconds")


if __name__=="__main__":
    if sys.argv[1:]!=["all"]:
        raise SystemExit("use all for the verified subset")
    collect()
