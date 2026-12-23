"""This is a demonstration in a made world, not evidence about people."""
import argparse
import time
import numpy as np
from runners import continue_v37 as m, run_v37 as q, repair_v37_a2 as repair
from runners.file_v37 import audited
from ghostscale.validation.soundingline.v37 import a2_repair as j, a_follow as af, follow as p
from ghostscale.validation.soundingline.v37.base import (
    DOC, ROOT, OUT, HOME, CAVEAT, PACKET, TRANSFERS, archive, read, require, sha, utc, KEYS)


def e_page():
    first=audited("E")
    previous=read(OUT/"E_RECOVERY.json")
    require(first["registration"]==previous["registration"] and first["panels"]==190800 and
            len(first["receipts"])==9540 and not first["gates"]["passed"],"initial E")
    m.admission("Erepair",m.binding()[0])
    missed=first["gates"]["failures"]
    require(len(missed)==28 and all(x["available"]<200 and x["positive"]<=20 for x in missed),
            "diagnosis does not match audit")
    cpu=first["worker_cpu"]
    lost=previous["lost_receipt_cpu"]
    lines=[CAVEAT,"","# E · First control check","","**First instrument held.** "
        "The original 190,800 panels were generated in full. Twenty-eight controls had incomplete "
        "intervals, all at 5,000 incidents. None exceeded 20 false calls. A missing call cannot count "
        "as a negative one. The [single repair](E_DIAGNOSIS.md) keeps the requirement of 200 available "
        "panels in every gated cell. These are the initial counts only.","",
        "The [original plan](../../../results/v37/plans/E.json) has 954 settings. The "
        "[archive check](../../../results/v37/E_AUDIT.json) compared 9,540 original and replay pairs, "
        "their recorded decisions and the saved cell totals. It includes the regenerated batches "
        "listed in the [outage record](RECOVERY.md). The original values lost during that event "
        "cannot be checked individually.","",
        f"Recorded worker time was {cpu:.5f} CPU seconds. The earlier lost receipts add "
        f"{lost:.5f} once, giving {cpu+lost:.5f} before {first['verify_cpu']:.5f} seconds for this "
        "separate audit. Cost for the interrupted partial attempt is unknown.","",
        "## All incomplete controls","",
        "Indices start at zero. Median gap is in hours. Shift size and mirroring are input values. "
        "Direct means fading inside direct replies. Band means fading with separate reply-length "
        "coefficients. The style law has a constant shift. Variable means that mirroring changes "
        "with gap but nothing fades.","",
        "|Index|World|Endpoint|Writers|Median gap|Mirroring input|Shift|Available|Missing|Calls|",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for x in missed:
        i=x["index"]
        row=first["tables"][i]
        c=row["cell"]
        v=row["counts"][x["endpoint"]]
        require(c["incidents"]==5000 and v["available"]==x["available"] and
                v["positive"]==x["positive"],"missing cells")
        lines.append(f"|{i}|{x['world']}|{x['endpoint']}|{c['writers']}|{c['median']}|"
                     f"{c['mirror']}|{c['size']}|{v['available']}|{200-v['available']}|{v['positive']}|")
    lines+=["","The full audit retains all denominators, estimates, other controls and recovery trends. "
            "No calibration threshold is released from this failed check."]
    return lines


def validate_probe(out):
    """Recompute first qualifying prefixes and contrast signs from the arm means."""
    require(set(out["common"])==set(out["original"]["table"])=={"0","2","3","4","6","8"},"alphabet")
    for key,original in out["original"]["table"].items():
        common=out["common"][key]
        for t in (0,1):
            for name in ("shared","private"):
                x=np.asarray(original[name]["error"][t])
                y=np.asarray(common[name][t]["error"])
                same=np.array([y[j.PREFIX.index(n)] for n in af.PREFIX])
                require(abs(x[-1]-y[-1])<1e-10 and len(x)==6 and len(y)==8,"shared endpoint")
                for means,grid,first in ((x,af.PREFIX,original[name]["first"][t]),
                       (y,j.PREFIX,common[name][t]["extended"]),(same,af.PREFIX,common[name][t]["matched"])):
                    require(first==min(n for n,v in zip(grid,means,strict=True) if v<=min(means)+.02),
                            "prefix summary")
            a0,b0=original["private"],original["shared"]
            for rows,x,y in ((original["gains"],a0["error"][t],b0["error"][t]),
                     (common["gains"],common["private"][t]["error"],common["shared"][t]["error"])):
                require(np.allclose([g["estimate"][t] for g in rows],np.subtract(x,y),rtol=0,atol=1e-10),
                        "gain sign")
    for gate,tab in ((out["gate"],out["original"]["table"]),(out["common_gate"],out["common"])):
        require(bool(gate)==(max(abs(x) for r in tab["0"]["gains"] for x in r["estimate"])<=.02),
                "tie gate")


def verify_repair():
    start=time.process_time()
    plan=read(repair.PLAN)
    token=plan.pop("identity")
    q.check(plan,token,ROOT)
    q.check(plan,token,HOME/"capsules"/token)
    prior=sha(repair.AUDIT)
    stages={}
    for stage in p.stages("A2"):
        path=OUT/("A2_REPAIR_"+stage.upper()+".json")
        obj=read(path)
        roster=plan["stages"][stage]
        header=dict(id=token,stage=stage,prior=prior,roster=q.seal(roster))
        local=repair.WORK/stage
        require(obj["admission"]==header==read(local/"admission.json") and
                sha(path)==read(local/"settled.json")["sha"],"settled stage")
        combined=[]
        receipts=[]
        cpu=wall=0.
        folder=archive()/"A2-repair"/token/stage
        for i,(c,n) in enumerate(roster):
            data=[]
            for r in range(n):
                where,=(folder/f"{i:02d}-{r:03d}").glob("*/complete.json")
                proof,pair=q.resolve(where.parent,token,i,r,r+1)
                require(read(where.parent/"identity.json")["admission"]==header,"lease")
                data.append(j.reduce(stage,c,pair[0]["result"]))
                cpu+=proof["cpu"]
                wall+=proof["elapsed"]
                receipts.append(dict(key=where.parent.relative_to(folder).as_posix(),sha=sha(where)))
            def values(mat):
                return {k:np.asarray([row[k] for row in mat]) for k in mat[0]}
            summary=(c,*(values(col) for col in zip(*data)))
            require(q.seal(summary)==q.seal(read(local/f"{i:02d}.json")),"actor results")
            combined.append(summary)
        KEYS.clear()
        result=j.outcome(stage,combined)
        require(q.seal(result)==q.seal(obj["outcome"]) and receipts==obj["receipts"] and
                obj["complete"]==len(receipts) and obj["cpu"]==cpu and obj["elapsed"]==wall,"stage")
        if stage!="pilot":
            validate_probe(result)
        prior=sha(path)
        stages[stage]=dict(sha=prior,pairs=len(receipts),cpu=cpu,overhead_cpu=obj["overhead_cpu"])
    ending=read(repair.WORK/"finish.json")
    require(ending["id"]==token and ending["sha"]==prior and
            obj["state"]==("verified" if result["gate"] else "INSTRUMENT FAILED"),"finish")
    return dict(caveat=CAVEAT,packet=PACKET,stages=stages,registration=token,verified=utc(),
                primary=prior,verify_cpu=time.process_time()-start,state=obj["state"])


def put(name,lines):
    path=DOC/(name+".md")
    raw=("\n".join(lines).rstrip()+"\n").encode()
    if not path.exists():
        with path.open("xb") as out:
            out.write(raw)
    require(path.read_bytes()==raw,"different report already present")
    print(name,sha(path))


def num(v):
    return f"{v:.4f}".replace("-","−")


def interval(item,j0):
    lo,hi=item["interval"]
    return f"{num(item['estimate'][j0])} [{num(lo[j0])}, {num(hi[j0])}]"


def a2_page():
    audit=read(OUT/"A2_REPAIR_AUDIT.json")
    result=read(OUT/"A2_REPAIR_PRIMARY.json")
    require(audit["primary"]==sha(OUT/"A2_REPAIR_PRIMARY.json") and
            audit["registration"]==result["admission"]["id"],"audit identity")
    obj=result["outcome"]
    validate_probe(obj)
    rows=obj["original"]["table"]
    held=obj["common"]
    count=sum(obj["common"][k][a0][t]["matched"]!=rows[k][a0]["first"][t]
              for k in rows for a0 in ("shared","private") for t in (0,1))
    tie=lambda grid:sum(abs(x)<=.02 for g in grid["0"]["gains"] for x in g["estimate"])
    zero=sum(held[k][s][t]["extended"]==0 for k in rows for s in ("shared","private") for t in (0,1))
    require(tie(rows)==12 and tie(held)==16 and obj["gate"] and obj["common_gate"] and
            all(rows[k][s]["first"]==[64,64] for k in rows for s in ("shared","private")) and
            count==1 and held["8"]["private"][0]["matched"]==1 and zero==20 and
            all(v["extended"]==64 for s in ("shared","private") for v in held["2"][s]),
            "A2 description does not match the verified record")
    lines=[CAVEAT,"","# A2 · Reading a stranger’s next decision","",
           "**DESCRIPTIVE ONLY.** Both rules first came within .02 of their best prediction error at 64 examples in all 12 transfer and command settings. The original grid tested six positive history lengths. All 12 smooth comparisons met the .02 control tolerance.","",
           "Holding the test decision fixed changed one of 24 first qualifying lengths. The private rule in the eight-command graph reached the criterion at one example. When the same test included a prediction before any examples, that prediction was already within .02 of the best in 20 of 24 cases. Only the four two-command cases still needed 64. All 16 smooth comparisons on the extended grid passed. The reader already knew the actor’s family of rules. The original 64-example result cannot establish that the reader needed 64 observations to learn a stranger’s actions.","",
        "The [original control](A2_DIAGNOSIS.md) missed three comparisons. This is its one repair. "
        "The [registration](../../../results/v37/plans/A2_REPAIR.json) and [protocol](A_FOLLOW_PLAN.md) "
        "keep direct price equal. Realized state cost can still differ. Each smooth control integrates "
        "64 independently drawn private angles per arm per actor. The command worlds retain one angle. "
        "The two transfers and all histories use 2,000 paired crossed draws.","",
        "## First prefix within .02 of each arm’s best mean","",
        "Original predicts the next action. Matched uses the same six lengths to predict action 65. "
        "Extended adds zero examples and 32 to the latter. Zero uses the unadjusted prior. "
        "A first value of 64 leaves the performance at longer lengths unknown. Cost includes physical "
        "and sensing charges. Each row is a transfer and rule, averaged over 16 fits and 16 blocks "
        "of 50 generated worlds. The smooth labels denote independent draws from the same law.","",
        "|Transfer|Commands|Rule|Original|Matched|Extended|Cost|","|---|---:|---|---:|---:|---:|---:|"]
    for t,name in enumerate(TRANSFERS):
        for k in sorted(rows,key=int):
            for side in ("shared","private"):
                x,y=rows[k][side],held[k][side][t]
                lines.append(f"|{name}|{int(k) or 'smooth'}|{side}|{x['first'][t]}|{y['matched']}|"
                             f"{y['extended']}|{num(x['physical'][t])}|")
    for title,grid,prefix in (("Next decision",rows,af.PREFIX),("Fixed decision 65",held,j.PREFIX)):
        lines+=["","## "+title,"","Entries give mean squared prediction errors. Gain is private "
                "minus shared with the central 95% crossed interval.","",
                "|Transfer|Commands|Seen|Shared|Private|Gain|","|---|---:|---:|---:|---:|---:|"]
        for t,name in enumerate(TRANSFERS):
            for k in sorted(grid,key=int):
                item=grid[k]
                for i,n in enumerate(prefix):
                    def error(arm):
                        return item[arm]["error"][t][i] if grid is rows else item[arm][t]["error"][i]
                    lines.append(f"|{name}|{int(k) or 'smooth'}|{n}|{num(error('shared'))}|"
                                 f"{num(error('private'))}|{interval(item['gains'][i],t)}|")
    lines+=["","## Reproduction","",
            "[Archive check](../../../results/v37/A2_REPAIR_AUDIT.json) · Separate from the first attempt. "
            "The first pair times include a replay. The projections scale each first pair to its own "
            "stage. CPU here includes paired runs and in-stage verification. The archive check used "
            f"{audit['verify_cpu']:.3f} additional CPU seconds.","",
            "|Stage|Pairs|First seconds|Projected seconds|Batch seconds|CPU seconds|",
            "|---|---:|---:|---:|---:|---:|"]
    for stage in p.stages("A2"):
        name="A2_REPAIR_"+stage.upper()+".json"
        data=read(OUT/name)
        require(audit["stages"][stage]["sha"]==sha(OUT/name),"stage changed")
        lines.append(f"|[{stage}](../../../results/v37/{name})|{data['complete']}|{data['first']:.2f}|"
                     f"{data['first']*data['complete']:.2f}|{data['elapsed']:.2f}|"
                     f"{data['cpu']+data['overhead_cpu']:.3f}|")
    return lines


def a3_page():
    audit=read(OUT/"A3_FOLLOW_AUDIT.json")
    require(audit["registration"]==read(m.PLAN)["identity"] and
            audit["stages"]["primary"]["sha"]==sha(m.file("A3")),"A3 audit")
    result=read(m.file("A3"))
    require(result["state"]=="verified","A3 outcome")
    rows=result["outcome"]["table"]
    require(len(rows)==40 and len({(v["commands"],v["rotation"],v["life"]) for v in rows})==40,
            "A3 grid")
    smooth=[v for v in rows if v["commands"]==0]
    favoured=sum(x>0 for v in smooth for x in v["gain"]["estimate"])
    bounds=sum(x>0 for v in smooth for x in v["gain"]["interval"][0])
    relevant=[v for v in rows if v["commands"]==4 and v["rotation"]<=30 and v["life"]<=32]
    longer=sum(extra is None or extra>v["life"] for v in relevant for extra in v["extra"])
    lines=[CAVEAT,"","# A3 · Starting directions and reversal","",
           f"**DESCRIPTIVE ONLY.** In the smooth world, seeds lowered estimated cost in {favoured} "
           f"of 40 transfer settings, with a positive lower interval bound in {bounds}. "
           "Any such gain counts against interpreting a head start as evidence of discrete commands.","",
           "In the four-command world, with a seed turned at most 30 degrees and lives up to 32 decisions, "
           f"the cold learner had not matched the seeded cost within .02 by twice the original life "
           f"in {longer} of 12 transfer settings. Only the five registered life lengths were compared. "
           "A missed match at 128 does not estimate the eventual crossing time.","",
           "## Costs while directions stay fixed","",
           "Each pair of costs lists physical cost, sensing and target error per decision. Saving is cold "
           "minus seeded total cost. Brackets give central 95% intervals from 2,000 paired crossed "
           "draws. Extra is the additional tested life required by a cold learner to come within .02. "
           "Open means a match was absent through life 128. Smooth retains the same four cue sectors. "
           "The loss and feedback there use a continuous target.","",
           "|Transfer|Commands|Turn|Life|Cold components|Seeded components|Saving|Extra|",
           "|---|---:|---:|---:|---|---|---:|---:|"]
    post=[]
    for t,label in enumerate(TRANSFERS):
        for v in rows:
            c,n,turn=v["commands"],v["life"],v["rotation"]
            x,y=v["cold"][t],v["seeded"][t]
            delta=v["gain"]["estimate"][t]
            require(abs(sum(x)-sum(y)-delta)<1e-9,"component sum")
            cold={r["life"]:sum(r["cold"][t]) for r in rows
                  if (r["commands"],r["rotation"])==(c,turn)}
            match=next((z-n for z in sorted(cold) if z>=n and cold[z]<=sum(y)+.02),None)
            require(v["extra"][t]==match,"cold match")
            costs=lambda a:", ".join(map(num,a))
            begin=f"|{label}|{c or 'smooth'}|{turn}°|{n}|"
            lines.append(begin+f"{costs(x)}|{costs(y)}|{interval(v['gain'],t)}|"
                         f"{match if match is not None else 'open'}|")
            series=v["post"][t]
            harm=v["harm"][t]
            require(harm==af.post_change(series) and len(series)==n//2,"reversal summary")
            through=harm["through"]
            post.append(begin+f"{num(np.mean(series))}|{through}|{'yes' if harm['censored'] else 'no'}|")
    lines+=["","## After reversal","",
            "The sign here changes. Positive excess means the seeded learner cost more. Through is "
            "the end of the last block with mean excess over .02, counted from reversal. Each block "
            "has eight decisions, or four in the shortest life. A zero means no such block. "
            "Censored means the final block still exceeded .02. These are block summaries. "
            "The [primary table](../../../results/v37/continuation/A3/primary.json) retains each signed "
            "decision in the two transfer arrays under the post field, in graph then roles order.","",
            "|Transfer|Commands|Turn|Life|Mean excess|Through|Censored|","|---|---:|---:|---:|---:|---:|---|",
            *post,"","## Accounting","",
            "[Protocol](A_FOLLOW_PLAN.md) · [All stages](../../../results/v37/A3_FOLLOW_AUDIT.json) · "
            "[Recovered prefix](../../../results/v37/A3_IO.json). The recovered 236 pilot pairs enter "
            "the cost once. Their separate recovery check used 2.0625 CPU seconds. A stage pair is a "
            "fit row with all held blocks, all learners and an exact replay. A primary row has 16 blocks "
            "of 50 generated worlds. Each projection scales the first fit row to the stage count. "
            "Longer lives and more held blocks take longer to score.","",
            "|Stage|Pairs|First seconds|Projected seconds|Batch seconds|CPU with overhead|Archive check CPU|",
            "|---|---:|---:|---:|---:|---:|---:|"]
    for stage in p.stages("A3"):
        r=audit["stages"][stage]
        data=read(m.file("A3",stage))
        require(r["sha"]==sha(m.file("A3",stage)),"stage receipt")
        lines.append(f"|[{stage}](../../../results/v37/continuation/A3/{stage}.json)|{r['count']}|"
                     f"{data['first']['elapsed']:.2f}|{data['first']['projected_seconds']:.2f}|"
                     f"{data['elapsed']:.2f}|{r['cpu']+r['overhead_cpu']:.3f}|{r['verify_cpu']:.3f}|")
    return lines


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("task",choices=("A2","A3","E_INITIAL"))
    task=parser.parse_args().task
    with q.exclusive(HOME/"filing.lock"):
        if task=="A2":
            audit=OUT/"A2_REPAIR_AUDIT.json"
            if not audit.exists():
                with q.exclusive(HOME/"inspection.lock"):
                    repair.gf.permit()
                    m.fixed(audit,verify_repair())
            put(task,a2_page())
        elif task=="A3":
            put(task,a3_page())
        else:
            put(task,e_page())


if __name__=="__main__":
    main()
