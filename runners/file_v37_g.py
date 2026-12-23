"""This is a demonstration in a made world, not evidence about people."""
from itertools import product
from runners import run_v37 as q
from runners.bind_v36 import validate_inventory
from runners.bind_v37_c import LEAF
from runners.tables_v37 import count, minimum
from ghostscale.validation.soundingline.v37.base import (
    CAVEAT, DOC, HOME, OUT, PACKET, ROOT, encode, read, require, save, sha, utc)
from ghostscale.validation.soundingline.v37 import calibrate as cal

CLAIM="G-V37-G-1"
REPORT="When the trait changed only the starting level, the two-step method called a same-report slope change in 146 of 200 panels. The repaired censored model made 16 such calls."


def evidence():
    audit=read(OUT/"G_REPAIR_AUDIT.json")
    require(audit["packet"]==PACKET and audit["original"]==sha(OUT/"G1_AUDIT.json"),"original")
    plan=read(OUT/"plans/G_REPAIR.json")
    token=plan.pop("identity")
    q.check(plan,token,ROOT)
    data={}
    prior=audit["original"]
    for w,n in (("Gpilot",80),("G1",3200),("G2",5760)):
        path=OUT/(w+"_REPAIR.json")
        obj=read(path)
        entry=audit["stages"][w]
        require(entry["sha"]==sha(path) and obj["registration"]==token==audit["registration"]
                and n==obj["panels"]==entry["panels"] and obj["prior"]==prior and
                obj["state"]=="verified" and obj["gates"]["passed"],"repair")
        for t,(c,m) in zip(obj["tables"],plan["stages"][w],strict=True):
            require(t["n"]==m and t["cell"]==c,"G roster")
            for k,d in t["counts"].items():
                require(0<=d["positive"]<=d["available"]==
                        (20 if w=="G2" and k.startswith("ceiling") else m),"support")
        if w!="Gpilot":
            require(obj["gates"]==cal.gates(w,obj["tables"]),"G gates")
        data[w]=obj
        prior=sha(path)
    return data,audit


def map_rows(obj):
    grid={}
    for t in obj["tables"]:
        c=t["cell"]
        grid[c["days"],c["reliability"],c["world"],c["size"]]=t["counts"]
    require(len(grid)==144,"G2 layout")
    for days,r,method,endpoint in product((1,3,10),(.5,.7,.9),("ceiling","simple"),("current","lagged")):
        key=method+"_"+endpoint
        world="arrow" if endpoint=="current" else "lagged"
        pairs=[(s,grid[days,r,world,s][key]) for s in (.1,.25,.5,1.)]
        first=minimum(pairs,40 if method=="simple" else 20)
        controls=[grid[days,r,w,0][key] for w in ("none","node")]
        yield days,r,method,endpoint,first,controls,[v for s,v in pairs]


def page(data,audit):
    ref=data["G1"]["tables"]
    node=ref[1]["counts"]
    require(ref[1]["cell"]["world"]=="node" and node["simple_current"]["positive"]==146
            and node["ceiling_current"]["positive"]==16,"wording")
    out=[CAVEAT,"","# G · Can a higher baseline look like a stronger reaction?","",
         "**DESCRIPTIVE ONLY.** "+REPORT,"",
         "This method check compares a model that accounts for the measurement floor with a regression "
         "of each person's fitted slopes on a measured trait. The first reference missed the node lag "
         "control at 21/200. The [single repair](G1_DIAGNOSIS.md) estimated intercept spread in every "
         "world and kept the same thresholds. Both [fresh pilot checks](../../../results/v37/Gpilot_REPAIR.json) "
         "qualified, with coverage of 40/40 and 39/40. All 12 repaired reference controls passed. "
         "An independent recheck covered both the original and replay of every repaired panel.","",
         "At the diary's reference size, the first tested change seen in at least four panels out "
         "of five was 25% of the base current slope, for both timings and both methods. This held "
         "at one times the day count, mean 6.23 days per person. Ten percent fell short. "
         "The two-step reader also detected the 50% change in all 200 current and all 200 lagged "
         "reference panels. Its errors under a level change limit how a positive result can be read.","",
         "## Reference counts","",
         "Each row gives calls out of 200 panels at reliability .7 and 1,678 generated people. "
         "Now and lag refer to the current and preceding cue in a day. Specific means the first "
         "outcome's current moderation exceeded the second's with a positive lower bound. "
         "The ceiling permits at most 20 current and 20 lagged calls separately in each of the first "
         "four rows, and 20 specific calls in each general row. The two-step counts are descriptive. "
         "Actual floor shares refer to the first and second outcomes. Support is the average number "
         "of people with both estimable cue slopes out of 1,678.","",
         "|World|Change|Ceiling now|Lag|Specific|Two-step now|Lag|Specific|Floors|Support|",
         "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|"]
    for t in ref:
        c=t["cell"]
        v=[count(t["counts"][m+"_"+k]) for m in ("ceiling","simple")
           for k in ("current","lagged","specific")]
        detail=t["detail"]
        floors=" / ".join(f"{x:.3f}" for x in detail["mean_floor"])
        out.append(f"|{c['world']}|{100*c['size']:.0f}%|"+"|".join(v)+
                   f"|{floors}|{detail['slope_support'][0]:.1f}|")
    out+=["","## Detection by duration and measurement reliability","",
          "Each row gives the first change called in at least 80% of panels, followed by both "
          "control counts and the full curve. An empty threshold means none of the four levels "
          "reached 80%. The ceiling shares its 20 panels with the first half of the two-step set. "
          "This map has fresh panels and fewer observations per point than the reference. "
          "The day multiplier scales every sampled diary length. The final four columns are "
          "percentages of the base current slope per standard deviation of true trait.","",
          "|Days ×|Reliability|Method|Timing|First|None|Node|10%|25%|50%|100%|",
          "|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    grid=list(map_rows(data["G2"]))
    require([r[4] for r in grid if r[:2]==(1,.7)]==[.25]*4,"reference thresholds")
    for days,r,method,end,first,controls,curve in grid:
        threshold=f"{100*first:.0f}%" if first is not None else "—"
        out.append(f"|{days}|{r}|{method}|{end}|{threshold}|"+
                   "|".join(map(count,controls+curve))+"|")
    out+=["","## What follows from the build","",
          "A high floor can turn a level difference into a visible difference in slope. "
          "The latent slope is constant in the node control. Which method confuses these effects "
          "and how often depend on the generated diaries. The ceiling assumes the fitted family "
          "contains the truth. Exposure and carry produced 10 and 11 current two-step calls. "
          "A shared slope increase can also appear specific after unequal censoring. "
          "Sounding Line can use these error rates for ARROW. The engine can use the level-only "
          "control to check an interpretation of a cue response. No transfer to a real diary "
          "has been established.","","## Evidence and cost","",
          "[Archive check](../../../results/v37/G_REPAIR_AUDIT.json) · "
          "[Original reference](../../../results/v37/G1_AUDIT.json) · "
          "[Registration](../../../results/v37/plans/G_REPAIR.json). Original and repaired "
          "samples are separate. Each row reports the repaired worker charge including replay "
          "and the separate audit in CPU seconds.","",
          "|Stage|Panels|Worker|Audit|","|---|---:|---:|---:|"]
    for w in ("Gpilot","G1","G2"):
        z=audit["stages"][w]
        out.append(f"|[{w}](../../../results/v37/{w}_REPAIR.json)|{z['panels']}|"
                   f"{z['worker_cpu']:.2f}|{z['verify_cpu']:.2f}|")
    return ("\n".join(out)+"\n").encode()


def rows(to,data):
    for wave in ("G1","G2"):
        obj=data[wave]
        for i,t in enumerate(obj["tables"]):
            c=t["cell"]
            cutoff=f"{c['days']} times diary days, reliability {c['reliability']}"
            for key,v in sorted(t["counts"].items()):
                model,term=key.split("_")
                record=dict(schema="NS1.2",to=to,id=f"{CLAIM}-{wave}-{i:03d}-{model}-{term}",
                     revision=1,supersedes=None,consumer="ARROW" if to=="S" else "cue response controls",
                     scope="synthetic",status="DESCRIPTIVE ONLY",cutoff=cutoff,
                     population=f"{c['world']} at {100*c['size']:g}% of the current base slope",
                     outcome=term+" calls",metric=model+" count",unit="panels",direction="descriptive",
                     estimate=v["positive"],interval=None,n=v["available"],
                     reason="A fixed roster of made panels with likelihood or whole-person intervals.",
                     rival="level-only node, differential exposure and carry",
                     limit="A level change can move the observed slope under floor censoring.",
                     action="Read the recovery curve beside the none and node controls.",
                     report="INDEX.md",target=term+" slope moderation",horizon=cutoff,
                     availability="1,678 generated people per panel",gain_sign="counts only",
                     cost=dict(charged=True,includes_replay=True,shared_wave=wave+"-repair",
                               wave_cpu_seconds=obj["worker_cpu"]))
                record["from"]="G"
                yield record


def file():
    data,audit=evidence()
    raw=page(data,audit)
    path=DOC/"G.md"
    if path.exists():
        require(path.read_bytes()==raw,"different return")
    else:
        path.write_bytes(raw)
    old=validate_inventory(LEAF)
    manifest=read(LEAF/"manifest.json")
    if "G" in manifest:
        require(manifest["G"]["report"]==sha(path) and
                all(old["G",to,row["id"],1]==encode(row)
                    for to in ("S","T") for row in rows(to,data)),"G inventory")
        return
    require(manifest["packet"]==PACKET and "C" in manifest,"prior leaf")
    prep=LEAF.parent/".g-prepared"
    prep.mkdir()
    index=(LEAF/"INDEX.md").read_text(encoding="utf-8").replace(
        "E and G will add their rows once verified.","E awaits its own disposition.")
    index+=("\n[**"+CLAIM+" · level and slope**](../../../../../versions/"
            "v37-made-world-calibrations/G.md). "+REPORT+
            " Each recipient receives 960 counts. Apply the cost once per wave. "
            "The G1 controls and G2 map use separate samples.\n")
    (prep/"INDEX.md").write_text(index,encoding="utf-8",newline="\n")
    for to in ("S","T"):
        name="to-"+to+".jsonl"
        extra=list(rows(to,data))
        require(len(extra)==960,"G cells")
        (prep/name).write_bytes((LEAF/name).read_bytes()+b"".join(encode(v)+b"\n" for v in extra))
    manifest.update(updated_utc=utc(),G=dict(report=sha(path),registration=audit["registration"],
        operator=sha(ROOT/q.SCI/"g_repair.py"),audit=sha(OUT/"G_REPAIR_AUDIT.json"),
        sources={w:v["sha"] for w,v in audit["stages"].items()}))
    for name in manifest["files"]:
        item=prep/name
        manifest["files"][name]=dict(sha256=sha(item),bytes=item.stat().st_size,
            count=len(item.read_bytes().splitlines()) if name.endswith(".jsonl") else 1)
    save(prep/"manifest.json",manifest)
    full=validate_inventory(prep)
    require(len(full)==len(old)+1920 and all(full[k]==v for k,v in old.items()),"old rows")
    for name in (*manifest["files"],"manifest.json"):
        (prep/name).replace(LEAF/name)
    prep.rmdir()
    require(validate_inventory(LEAF)==full,"new inventory")
    print("G filed",len(full),sha(path))


if __name__=="__main__":
    with q.exclusive(HOME/"filing.lock"):
        file()
