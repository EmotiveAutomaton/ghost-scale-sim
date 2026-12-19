"""File self-contained V36 snapshots, using only completed, replayed seed groups."""
import argparse
from collections import defaultdict
import datetime
from pathlib import Path
import statistics
import time

from runners.run_v36 import BASE,DOC,ORDER,paths,loads,jobs,priority
from runners.check_v36 import reconstruct
from ghostscale.validation.soundingline.v36.protocol import (
    CAVEAT,PACKET,PARENT,T0,START,PARK,FREEZE,DUE,PANELS,TRANSFERS,read,save,sha,encode,digest)
from ghostscale.validation.soundingline.v36.bank import bank

TITLES = {
    "A":("Joint control","Moving a cup and looking ahead together could lower eight-step cost.",
         "A development-selected joint dictionary competes with the better dense or separate-head decoder.",
         "The two-bit decoder can emit at most four instantaneous outputs. Achieved rates, sizes and latency may differ. The opening does not identify vertices or match compute."),
    "B":("Dictionary size","How much more does losing one row cost when a partner shares the consequences?",
         "Subtract the seven-versus-eight row cost difference in Env-1 from that in Env-2. Both refits start afresh.",
         "This is a capacity contrast. A new seven-row fit can move every row. A selective, aligned component and its count remain unestablished."),
    "C":("Old route","When the check becomes unnecessary, does surprise bring back the particular movement once learned?",
         "Compare the change in trained minus obsolete route share against the closest rival on development choices before the disturbance.",
         "The shock reads a supplied reliability mechanism. Similar context responses do not identify an inhibitory process. The trace keeps every nondiscoverer."),
    "D":("One paid pin","Would paying to keep a promise in mind prevent a costly impulse?",
         "Eight-step cost includes .15 per occupied step. A free rule retaining explicit bounds is eligible alongside scalar, soft, recurrent and short planning rules.",
         "The supplied relation and analytic response do not demonstrate an inferred guarantee. Separate command errors, consequence costs and release from forecasts."),
    "E":("Present intention","A writer can intend one move now and change course later.",
         "The constraint-aware joint reader competes with the strongest development history, direct, inverse or population reader on next-move log loss in nats.",
         "This is fixed-history forecasting. A later switch confers no authority to override the current instruction. Closed-loop delegation and learning remain open."),
    "F":("First response","Can a response trained in private work immediately when an audience appears?",
         "Compare the first unpracticed source descendant against fixed, neural, random and local alternatives chosen on development reward. Costs are negative returns.",
         "The screen uses a small population. Winning here would not identify inheritance or a distinct shortcut. Audience reversal and contact removal are diagnostics."),
    "G":("Predicting a partner","Does learning where to avoid someone help when the next job is to meet them?",
         "Compare restricted mean target examples through 256 for evasion and neutral prediction. Both use 256 source cases, with a new motor readout and a frozen 80% development-gap target.",
         "The informative destination is observed during training. Count right-censoring. Reusing an estimate is weaker than evidence that adversarial origins help."),
    "H":("Slow failures","What can be missed when only a total is visible?",
         "Probability of three consecutive departures beyond 1.25 on either slow coordinate over 60 decisions. Compare the vector reader with the best scalar, filtered or probing rival.",
         "The action budget and nominal measurement charge match. The raw vector has greater bandwidth. Do not infer a failure of scalar objectives."),
    "I":("Inspection destinations","Where did the agent look before it was free to act?",
         "Compare first free correction log loss with and without inspection destinations over the same skill, effort, vigilance, ease and repair history.",
         "Independent makers only. The paired calibration permutes inspections inside identical synthetic prefixes. It does not randomize the main observational comparison or identify ownership."),
    "J":("Names remain sealed","Different causes can make the same response.","Wait for a complete anonymous discovery lock and intervention battery.","No named comparison was opened.")}


def write(path,lines):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    tmp.write_text("\n".join(lines)+"\n",encoding="utf-8",newline="\n")
    tmp.replace(path)


def snapshot(group="all"):
    from ghostscale.validation.soundingline.v36.stats import summarize
    home,bulk=paths()
    state=read(home/"STATUS.json")
    ledger=loads(home)
    folder=BASE/"results/v36"
    folder.mkdir(parents=True,exist_ok=True)
    current=datetime.datetime.now(datetime.timezone.utc).isoformat()
    valid=defaultdict(list)
    model_index={}
    manifests=[]
    metrics={}
    for name,row in ledger["finished"].items():
        spec=row["job"]
        family,variant,stage=spec["family"],spec["variant"],spec["stage"]
        record={k:row[k] for k in ("identity","receipt_sha","wall","cpu","bytes","pools")}
        record.update(job=name,source=spec["design"],times=row["measurements"])
        manifests.append(record)
        if stage=="pilot":
            continue
        if group=="screen" and stage!="screen":
            continue
        key=(family,variant,stage)
        valid[key].append(row)
    fitted=defaultdict(dict)
    for (family,variant,stage),entries in sorted(valid.items()):
        if len(entries)!=PANELS[stage][0]:
            continue
        payloads=[]
        for entry in entries:
            root=bulk/entry["relative"]
            if sha(root/"complete.json")!=entry["receipt_sha"]:
                raise ValueError("receipt drift")
            raw=root/"fit/payload.json"
            evidence=entry["measurements"][0]
            if sha(raw)!=evidence["sha256"] or sha(root/"replay/payload.json")!=evidence["sha256"]:
                raise ValueError("changed data")
            payload=read(raw)
            assert payload["identity"]==entry["identity"] and reconstruct(payload)==evidence["n"]
            m=payload["model"]
            model_index[entry["job"]["id"]]=dict(model=payload["model_sha"],pair=evidence["sha256"],
                selected=m.get("joint") if family=="A" else family,
                comparator=m.get("rival","neutral" if family=="G" else "Env-2 minus Env-1"),
                streams=digest(encode(payload["seeds"])),n=evidence["n"])
            payloads.append(payload)
        summary=summarize(payloads)
        blocks=[]
        for p in payloads:
            blocks.append(dict(seed=p["rep"],identity=p["identity"],rows=[
                {k:r[k] for k in ("n","transfer","block","means")} for r in p["rows"]]))
        aux={}
        for tr in TRANSFERS:
            rows=[r["means"] for p in payloads for r in p["rows"] if r["transfer"]==tr]
            aux[tr]={k:statistics.fmean(r[k] for r in rows) for k in rows[0]}
        fitted[family][variant+"-"+stage]=dict(summary=summary,secondary=aux,blocks=blocks,
            hours=sum(r["cpu"] for r in entries)/3600)
    save(folder/"FIXTURES.json",read(home/"checked.json"))
    save(folder/"BANK.json",bank())
    save(folder/"MODEL_MANIFEST.json",model_index)
    save(folder/"JOB_MANIFEST.json",dict(packet=PACKET,base=PARENT,roster=jobs(ledger["registrations"]),
         completed=manifests,failed=[dict(id=a["job"]["id"],state=a["state"]) for a in ledger["attempts"]
             if a["state"] in ("interrupted","failed")]))
    disposition={}
    for family,(title,scene,rival,limit) in TITLES.items():
        complete=fitted[family]
        stage="SEALED" if family=="J" else ("PRIMARY" if "core-primary" in complete else
            "SCREEN" if "core-screen" in complete else "PENDING")
        status="DESCRIPTIVE ONLY" if complete else "WITHHELD"
        disposition[family]=dict(id="V36-"+family,scene=scene,comparison=rival,limit=limit,stage=stage,
             warrant=status,groups=sorted(complete),input="new local simulations",exclusions="pilots only",
             release="verified complete group" if family!="J" else "complete discovery lock")
        cell=folder/f"{family}_CELLS.json"
        save(cell,complete)
        save(folder/f"{family}_VALIDITY.json",dict(stage=stage,warrant=status,
            complete=sorted(complete),cells=sha(cell),check="independent block sums and exact fresh fit replay",
            caveat=limit,failed=family in ledger["held"]))
        lines=[CAVEAT,"",f"# V36 {family} · {title}","",scene,"",rival,"",f"**{stage} · {status}**",""]
        if complete:
            lines+=["The gain is comparator loss less candidate loss. C uses negative selective return as loss. B uses the two removal effects. Intervals resample whole fits and world blocks together, with 2,000 paired draws. Repeated worlds across fits count once for the world denominator.","",
              "|Group|Transfer|Candidate|Comparator|Gain|95% interval|Paired evaluations|CPU seconds per group|",
              "|---|---|---:|---:|---:|---|---:|---:|"]
            for key,v in sorted(complete.items()):
                for tr,x in v["summary"].items():
                    lo,hi=x["ci95"]
                    lines.append(f'|{key}|{tr}|{x["candidate"]:.5g}|{x["rival"]:.5g}|{x["gain"]:+.5g}|[{lo:.5g}, {hi:.5g}]|{x["paired"]}|{3600*v["hours"]:.1f}|')
            lines+=["","Screens use four independent fits and 100 held realizations per transfer. Primaries use 16 fits and 800 realizations. The same group cost covers both transfers and replay. The linked table also reports separate resampling axes, simultaneous intervals for each lead pair, block means and secondary outcomes.",""]
        lines += [limit,"",f"[Paired cells](../../../results/v36/{family}_CELLS.json) · [Validity](../../../results/v36/{family}_VALIDITY.json) · [Reproduction](REPRODUCTION.md)"]
        write(BASE/DOC/(family+".md"),lines)
    save(folder/"DISPOSITIONS.json",disposition)
    public={k:state[k] for k in ("gear","registered","ready","ready_hours","target_hours","unmeasured","deficit","used","remaining","next","state")}
    public.update(parent=PARENT,packet=PACKET,as_of=current,finished=len(manifests),t0=T0,cutoff=START,park=PARK,freeze=FREEZE,due=DUE,
        active=[a["id"] for a in state["live"]],scope=group,holds=sorted(ledger["held"]),bank=len(bank()),
        published_groups={k:sorted(v) for k,v in fitted.items()})
    save(folder/"CURRENT_STATUS.json",public)
    print(current,public["finished"],public["published_groups"])
    for f,groups in fitted.items():
        for label,values in groups.items():
            if label.startswith("core"):
                print(f,label,[(round(x["gain"],5),[round(y,5) for y in x["ci95"]]) for x in values["summary"].values()])


if __name__=="__main__":
    priority()
    p=argparse.ArgumentParser()
    p.add_argument("scope",choices=["all","screen"])
    snapshot(p.parse_args().scope)
