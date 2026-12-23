"""This is a demonstration in a made world, not evidence about people."""
import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path
import os

from runners import run_v37 as q
from runners.file_v37 import audited
from ghostscale.validation.soundingline.v37.base import (
    CAVEAT, DOC, HOME, OUT, authorize, require, sha)


def count(v):
    return f"{v['positive']}/{v['available']}" if v["available"] else "—"


def minimum(pairs, required):
    require(len(pairs)==len(dict(pairs)) and all(s>0 for s,v in pairs),"size grid")
    for s,v in sorted(pairs):
        if v["available"]==required and v["positive"]*5>=4*required:
            return s
    return None


def checked(wave):
    obj=audited(wave)
    require(obj["gates"]["passed"],"failed gate requires a disposition before release")
    return obj


def proof(obj):
    wave=obj["wave"]
    return (f"[{wave} audit](../../../results/v37/{wave}_AUDIT.json) covers {obj['panels']:,} "
            f"panels, {obj['worker_cpu']:.2f} worker CPU seconds with replay, "
            f"and {obj['verify_cpu']:.2f} seconds to verify. "
            f"SHA-256 `{sha(OUT/(wave+'_AUDIT.json'))}`.")


def diary(full):
    ref=checked("G1")
    require(ref["panels"]==3200 and len(ref["tables"])==16,"G1 roster")
    body=[CAVEAT,"","# G · Detecting changes in cue response" if full else
          "# G1 · Diary reference","",
          "**DESCRIPTIVE ONLY.** Each panel contains 1,678 generated people with three reports "
          "per day. At the reference, mean days are 6.23 and trait reliability is .7. "
          "The ceiling fits a censored regression with the generating variances. "
          "It bounds sensitivity only under that model. The two-step estimate fits two slopes "
          "per person before comparing slopes by measured trait.","",
          "## Reference counts","",
          "Sizes are a percentage of the first outcome’s same-report slope per SD of true trait. "
          "Specificity requires a positive lower limit for the difference between the outcomes’ "
          "same-report terms. The ceiling must make at most 20/200 calls for each timing in "
          "the first four controls, and at most 20/200 specific calls under general steepening. "
          "The two-step counts have no pass mark.","",
          "|Generator|Size|Ceiling now|Lag|Specific|Two-step now|Lag|Specific|",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for t in ref["tables"]:
        c=t["cell"]
        values=[count(t["counts"][m+"_"+k]) for m in ("ceiling","simple")
                for k in ("current","lagged","specific")]
        body.append(f"|{c['world']}|{100*c['size']:.0f}%|"+"|".join(values)+"|")
    body+=["",proof(ref),""]
    if full:
        obj=checked("G2")
        require(obj["panels"]==5760 and len(obj["tables"])==144,"G2 roster")
        grid={}
        for t in obj["tables"]:
            c=t["cell"]
            grid[c["days"],c["reliability"],c["world"],c["size"]]=t["counts"]
        require(len(grid)==144,"G2 layout")
        body+=["## Detection map","",
               "The smallest dose is the first of 10%, 25%, 50%, 100% producing at least four "
               "calls in five. The ceiling and two-step method share their first 20 panels. "
               "The latter has 20 more. A dash means no dose reached that level. "
               "The next columns retain the control counts and the full power curve.","",
               "|Days ×|Reliability|Method|Timing|Smallest dose|None|Node|10%|25%|50%|100%|",
               "|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for days,r,method,endpoint in product((1,3,10),(.5,.7,.9),("simple","ceiling"),("current","lagged")):
            metric=method+"_"+endpoint
            world="arrow" if endpoint=="current" else "lagged"
            pairs=[(s,grid[days,r,world,s][metric]) for s in (.1,.25,.5,1.)]
            bound=minimum(pairs,40 if method=="simple" else 20)
            value="—" if bound is None else f"{100*bound:.0f}%"
            counts=[count(grid[days,r,w,0][metric]) for w in ("none","node")]
            counts.extend(count(v) for s,v in pairs)
            body.append(f"|{days}|{r}|{method}|{endpoint}|{value}|"+"|".join(counts)+"|")
        body+=["",proof(obj),""]
    body+=["## What follows from the build","",
           "A slope changes with the true trait only in the designated generators. A measured trait "
           "has noise, and floor censoring can turn a level difference into a change in an observed "
           "slope. These worlds do not establish which process generated any real diary.",""]
    return body


def incidents():
    obj=checked("E")
    require(obj["panels"]==190800 and len(obj["tables"])==954,"E roster")
    state,complete=incident_tables(obj["tables"])
    content=[CAVEAT,"","# E · When can a shorter reply look like a fading response?","",
             "**DESCRIPTIVE ONLY.** A shift is a negative within-writer coefficient whose interval "
             "excludes zero. Fading compares the earliest and latest bands. Each cell has 200 panels. "
             "The separate reply-length slope in each time band is the registered primary. "
             "Common slopes and omitted reply length are sensitivity analyses. "
             "An interval wholly within half the detected shift is the style criterion. "
             "These counts exclude the engine's extra multiplicity and split rules.","",
             "## Reading the state grid","",
             "The first detectable size here is the smallest shift called in at least 160/200 panels. "
             "This is a descriptive reading of the grid. Full counts retain every smaller size and "
             "local reversal. A dash means no tested size reached that frequency.","",
             "|Writers|Incidents|Median h|Mirror|Half-life h|Smallest shift|Fades .25|Fades .5|Fades 1|",
             "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",*state]
    return content+["","## What follows from the build","",
                    "The state effect decays by definition. The direct-only style is constant within "
                    "direct replies, yet the chance of a direct reply falls as the gap grows. "
                    "Read the direct restriction alongside the unconditioned counts. "
                    "Varying mirroring is the separate check on using one common slope.","",
                    proof(obj),"",*complete,""]


def incident_tables(tables):
    """Keep the original display and denominators for both attempts."""
    rows=defaultdict(list)
    state=[]
    complete=["## Full panel counts","",
              "|World|Writers|Incidents|Median h|Mirror|Half-life h|Size|Shift|Omit|Fade|Common|Direct|Direct common|Style|",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    fields=("writers","incidents","median","mirror","half")
    for t in tables:
        cell=t["cell"]
        key=tuple(cell[k] for k in fields)
        if cell["world"]=="state":
            rows[key].append((cell["size"],t["counts"]))
        text=[cell["world"],*key,cell["size"]]
        if cell["world"] not in ("state","mixed"):
            text[5]="—"
        if cell["world"]=="variable":
            text[4]="varies"
        text.extend(count(t["counts"][k]) for k in
                    ("shift","omitted","band","common","direct","direct_common","style"))
        complete.append("|"+"|".join(map(str,text))+"|")
    require(len(rows)==108,"state grid")
    for key,values in sorted(rows.items()):
        require(sorted(s for s,_ in values)==[.25,.5,1.],"E dose")
        minimum_size=minimum([(s,r["shift"]) for s,r in values],200)
        fields=[*key,minimum_size if minimum_size is not None else "—"]
        fields.extend(count(v["band"]) for s,v in sorted(values))
        state.append("|"+"|".join(map(str,fields))+"|")
    return state,complete


def main():
    p=argparse.ArgumentParser()
    p.add_argument("wave",choices=("G1","G2","E"))
    args=p.parse_args()
    authorize()
    with q.exclusive(HOME/"filing.lock"):
        lines=incidents() if args.wave=="E" else diary(args.wave=="G2")
        path=DOC/(("G" if args.wave=="G2" else args.wave)+".md")
        raw="\n".join(lines).encode()
        if path.exists():
            require(path.read_bytes()==raw,"existing record differs")
        else:
            tmp=path.with_suffix(f".{os.getpid()}.part")
            tmp.write_bytes(raw)
            os.replace(tmp,path)
        print(path.name,sha(path))


if __name__=="__main__":
    main()
