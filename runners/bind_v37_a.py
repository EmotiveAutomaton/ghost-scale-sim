"""This is a demonstration in a made world, not evidence about people."""
from runners import run_v37 as q
from runners.bind_v36 import validate_inventory
from runners.bind_v37_c import LEAF
from ghostscale.validation.soundingline.v37.base import (
    DOC, HOME, ROOT, OUT, PACKET, TRANSFERS, require, read, sha, save, encode, utc)

VERSION="../../../../../versions/v37-made-world-calibrations/"


def evidence():
    data={}
    files={}
    for unit,path,audit,keys in (
            ("A1","A1_PRIMARY","CHECKED_ARCHIVES",("A1","primary","sha")),
            ("A2","A2_REPAIR_PRIMARY","A2_REPAIR_AUDIT",("primary",)),
            ("A3","continuation/A3/primary","A3_FOLLOW_AUDIT",("stages","primary","sha")),
            ("G_FLOOR","G_FLOOR_PRIMARY","G_FLOOR_FOLLOW_AUDIT",("stages","primary","sha")),
            ("A3_ALIGNMENT","A3_ALIGNMENT_PRIMARY","A3_ALIGNMENT_AUDIT",("stages","primary","sha"))):
        source,check=OUT/(path+".json"),OUT/(audit+".json")
        item=read(check)
        for k in keys:
            item=item[k]
        require(item==sha(source),"source binding")
        obj=read(source)
        require(obj["packet"]==PACKET and obj.get("state","verified")=="verified" and
                obj["outcome"].get("gate",True),"unfinished unit")
        data[unit]=obj
        files[unit]=dict(result=item,audit=sha(check),report=sha(DOC/(unit+".md")))
    require(data["A2"]["outcome"]["common_gate"],"probe control")
    claims={v["id"]:v for v in read(ROOT/"docs/theory/CLAIMS.json")["claims"]}
    for key,unit in (("A-1","A1"),("A-2","A2"),("A-3","A3"),("G-2","G_FLOOR"),("ALIGN-1","A3_ALIGNMENT")):
        c=claims["G-V37-"+key]
        require(c["source_sha256"]==files[unit]["report"]==sha(ROOT/c["source_file"]),"claim source")
    return data,dict(report=sha(DOC/"A.md"),units=files)


def rows(to,d):
    def one(unit,name,setting,outcome,metric,value,interval,n,measure,horizon,limit,sign):
        obj=d[unit]
        price=obj.get("worker_cpu",obj.get("cpu"))
        diary=unit=="G_FLOOR"
        row=dict(schema="NS1.2",to=to,id="G-V37-"+name,revision=1,supersedes=None,
                 consumer="ARROW" if diary and to=="S" else "generated method comparisons",
                 scope="synthetic",status="DESCRIPTIVE ONLY",cutoff=horizon,population=setting,
                 outcome=outcome,metric=metric,unit=measure,direction="descriptive",
                 estimate=value,interval=interval,n=n,
                 reason="Fixed panel count" if diary else
                        ("Paired 95 percent crossed interval" if interval else "First tested prefix, descriptive"),
                 rival="starting level alone" if diary else "smooth target or private continuous policy",
                 limit=limit,action="Read alongside the control and component prices in the linked report.",
                 report="INDEX.md",target=outcome,horizon=horizon,
                 availability="1,678 generated writers" if diary else "16 fits by 16 held blocks of 50",
                 gain_sign=sign,cost=dict(charged=True,includes_replay=True,shared_wave=unit+"-primary",
                                        wave_cpu_seconds=price))
        row["from"]="G"
        return row
    for t,label in enumerate(TRANSFERS):
        x=d["A1"]["outcome"]["lead"]
        yield one("A1","A-1-"+label,label,"Saving at three bits","Eight minus two commands",
                  x["estimate"][t],[x[k][t] for k in ("lower","upper")],16,"cost","three bits",
                  "Directional comparison failed. Joint adjustment awaits D and B.","larger saving at eight")
        a2=d["A2"]["outcome"]
        for k,setting in sorted(a2["original"]["table"].items()):
            for rule in ("shared","private"):
                for test,first in (("next",setting[rule]["first"][t]),
                                   ("fixed",a2["common"][k][rule][t]["extended"])):
                    yield one("A2",f"A-2-{label}-{k}-{rule}-{test}",
                              f"{label}, {k} commands, {rule} rule","Near-best prediction",
                              "first within .02 of best tested mean",first,None,16,"seen actions",
                              "next action" if test=="next" else "action 65 including prior-only prediction",
                              "Equal direct charges allow different realized costs. Fixed target is exploratory.",
                              "earlier prefix uses fewer actions")
        for x in d["A3"]["outcome"]["table"]:
            k,r,n=x["commands"],x["rotation"],x["life"]
            y=x["gain"]
            yield one("A3",f"A-3-{label}-{k}-{r}-{n}",f"{label}, {k} commands, {r} degrees",
                      "Saving from seed","mean per decision",y["estimate"][t],
                      [v[t] for v in y["interval"]],16,"cost",f"{n} decisions",
                      "Both target laws use a four-sector learner.","cold minus seeded")
        y=d["A3_ALIGNMENT"]["outcome"]["alignment"]
        yield one("A3_ALIGNMENT","ALIGN-1-"+label,label,"Dictionary alignment","difference in seed savings",
                  y["estimate"][t],[v[t] for v in y["interval"]],16,"cost","32 decisions",
                  "Exploratory rotation of both the reader and the starting directions.",
                  "mean matched minus mean mismatched")
    for mode,v in d["G_FLOOR"]["outcome"]["table"].items():
        for rule in ("uncensored","clipped"):
            yield one("G_FLOOR",f"G-2-{mode}-{rule}",mode+" law, "+rule,"Current slope calls",
                      "two-step calls",v[rule],None,200,"panels","current cue only",
                      "Exploratory comparison on the same tapes. Six correlated counts.","counts only")


def bind():
    data,proof=evidence()
    old=validate_inventory(LEAF)
    manifest=read(LEAF/"manifest.json")
    new={to:list(rows(to,data)) for to in ("S","T")}
    require(manifest["packet"]==PACKET and "G" in manifest and
            all(len(v)==138 for v in new.values()),"leaf")
    if "A" in manifest:
        require(manifest["A"]==proof and all(old["G",to,v["id"],1]==encode(v)
                for to in new for v in new[to]),"previous filing")
        return
    prep=LEAF.parent/".a-prepared"
    prep.mkdir()
    extra=(f"\n[**A · commands and priors**]({VERSION}A.md). G-V37-A-1 compares savings at three bits. "
           "G-V37-A-2 gives first qualifying lengths on the original grid and the exploratory fixed "
           "target. G-V37-A-3 gives gains before reversal, including the smooth world. "
           f"[G-V37-ALIGN-1]({VERSION}A3_ALIGNMENT.md) is the exploratory alignment comparison. "
           "Zero commands means smooth. A count of zero seen actions means the prior alone.\n\n"
           f"[**G-V37-G-2 · paired floor check**]({VERSION}G_FLOOR.md). Each of the same 200 "
           "generated panels supplies six readings. Apply the shared CPU time only once per primary "
           "run across all rows and both copies. The unit pages give preparation and check costs.\n")
    (prep/"INDEX.md").write_bytes((LEAF/"INDEX.md").read_bytes()+extra.encode())
    for to in new:
        name=f"to-{to}.jsonl"
        (prep/name).write_bytes((LEAF/name).read_bytes()+b"".join(encode(v)+b"\n" for v in new[to]))
    manifest.update(updated_utc=utc(),A=proof)
    for name in manifest["files"]:
        path=prep/name
        manifest["files"][name]=dict(sha256=sha(path),bytes=path.stat().st_size,
            count=len(path.read_bytes().splitlines()) if name.endswith(".jsonl") else 1)
    save(prep/"manifest.json",manifest)
    after=validate_inventory(prep)
    require(len(after)==len(old)+276 and all(after[k]==v for k,v in old.items()),"retained rows")
    for name in (*manifest["files"],"manifest.json"):
        (prep/name).replace(LEAF/name)
    prep.rmdir()
    require(validate_inventory(LEAF)==after,"integrity")
    print("total records",len(after))


if __name__=="__main__":
    with q.exclusive(HOME/"filing.lock"):
        bind()
