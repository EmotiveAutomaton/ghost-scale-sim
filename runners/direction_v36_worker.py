"""V36 direction test. Frozen model inputs, independent replay and per-block restart."""
import math
import os
from pathlib import Path
import time

import psutil

from ghostscale.validation.soundingline.v36.protocol import (
    PACKET, PARK, START, TRANSFERS, SEEDS, digest, encode, ensure_live, read, save, sha)
from runners.run_v36 import BASE, alive, audit, owner


from runners.anonymous_v36_worker import require, models


def compute(job,folder,bulk,interruption=None):
    from ghostscale.validation.soundingline.v36 import anonymous, direction
    start=time.perf_counter()
    SEEDS.clear()
    fit=models(job,bulk)
    load=time.perf_counter()-start
    require(anonymous.develop(job["group"],fit,job["development"],job["dev_n"])==job["alignment"],
            "inherited alignment changed")
    preparation=time.perf_counter()-start
    ident=digest(encode(job))
    folder.mkdir(parents=True,exist_ok=True)
    rows=[]
    for tr,b in ((t,i) for t in TRANSFERS for i in range(job["blocks"])):
        ensure_live()
        path=folder/f"{tr}-{b:02d}.json"
        if not path.exists():
            SEEDS.clear()
            row=direction.block(job,fit[1],tr,b)
            record=dict(identity=ident,transfer=tr,block=b,row=row,
                        seeds={str(k):v.decode() for k,v in SEEDS.items()})
            save(path,dict(body=record,sha=digest(encode(record))))
        item=read(path)
        block=item["body"]
        require(block["identity"]==ident and block["transfer"]==tr and block["block"]==b
                and digest(encode(block))==item["sha"],"damaged checkpoint")
        rows.append(block)
        if interruption:
            interruption(len(rows))
    seeds={}
    for block in rows:
        for k,v in block["seeds"].items():
            require(seeds.setdefault(k,v)==v,"seed collision")
    result=dict(identity=ident,group=job["group"],stream=job["stream"],rows=[r["row"] for r in rows],
                alignment=digest(encode(job["alignment"])),seeds=seeds)
    save(folder/"payload.json",result)
    return dict(load=load,prepare=preparation,score_write=time.perf_counter()-start-preparation)


def verify(job,root):
    first=root/"fit/payload.json"
    value=sha(first)
    require(value==sha(root/"replay/payload.json"),"replay difference")
    q=read(first)
    require(q["identity"]==digest(encode(job)) and q["alignment"]==digest(encode(job["alignment"]))
            and q["group"]==job["group"] and q["stream"]==job["stream"],"stale evidence")
    expected=[(t,b) for t in TRANSFERS for b in range(job["blocks"])]
    require([(r["transfer"],r["block"]) for r in q["rows"]]==expected,"incomplete transfers")
    for row in q["rows"]:
        check_block(row,job["group"],job["n"])
    return dict(sha256=value,identity=q["identity"],n=len(expected)*job["n"],identical=True)


def check_block(row,group,n):
    from ghostscale.validation.soundingline.v36.direction import B_CASES, F_CASES
    expected=set(F_CASES if group.startswith("F") else B_CASES)
    require(set(row["means"])==set(row["trace"])==expected and row["n"]==n,"endpoints")
    counts=row["count"]
    possible=row["geometric"]
    top=1 if group.startswith("F") else 32
    require(len(counts)==len(possible)==n and all(type(c) is int and 0<=c<=top and
            type(g) is bool and (not c or g) for c,g in zip(counts,possible,strict=True)),"exposure")
    errors=[row["errors"]] if top==1 else row["errors"]
    require(len(errors)==(1 if top==1 else 2) and all(len(s)==2 and
            all(0<=v<=1e-10 for v in s) for s in errors),"cost mismatch")
    for key,trace in row["trace"].items():
        require(len(trace)==5 and trace[0]==trace[2],"restoration")
        for col,mean in zip(trace,row["means"][key],strict=True):
            require(len(col)==n and all(math.isfinite(v) for v in col)
                    and abs(math.fsum(col)/n-mean)<1e-10,"world trace")
        require(all((x==y if c else x==z==0.) for x,y,z,c in
                    zip(trace[4],trace[1],trace[3],counts,strict=True)),"masked loss")
    if top==1:
        check_interaction(row)
    else:
        for change in ("joint","motor","sensor"):
            for window in ("first","episode"):
                u=row["trace"][change+"_partner_"+window]
                v=row["trace"][change+"_private_"+window]
                require(all(y>=x-1e-10 for a,b in zip(v,u) for x,y in zip(a,b)), "partner price")


def check_interaction(row):
    """Rebuild F outcomes and eligibility from the saved commands without the scorer."""
    scene=row["audit"]["scene"]
    commands=row["audit"]["commands"]
    require(len(commands)==4 and commands[0]==commands[2],"command rescue")
    for i,(x,y,restored,z) in enumerate(zip(*commands,strict=True)):
        require(all(len(a)==2 and max(map(abs,a))<=1+1e-12 for a in (x,y,z)),"F range")
        if row["count"][i]:
            require(abs(math.dist(x,y)-math.dist(x,z))<=1e-10 and
                    abs(math.hypot(*y)-math.hypot(*z))<=1e-10 and math.dist(y,z)>1e-12,"price")
        for k,(effort,withdraw) in enumerate((x,y,restored,z)):
            if not row["count"][i] and k==3:
                continue
            if row["transfer"]=="roles":
                effort=-effort
            contact=effort*(1-withdraw)/2
            strength=scene["strength"][i]
            benefit=1-(contact-.55*strength)**2
            signal=(contact-strength,strength-contact,benefit-.5)[scene["rule"][i]]
            for case,cols in row["trace"].items():
                score=scene["noise"][i]
                if case!="independent" and not scene["independent"][i]:
                    score+=signal
                future=1/(1+math.exp((3 if case=="reversed" else -3)*score)) if scene["audience"][i] else .5
                loss=.03*(effort**2+withdraw**2)+.002*scene["size"]-future
                if case!="no_contact_payoff":
                    loss-=benefit
                require(abs(loss-cols[k][i])<1e-10,"F reconstruction")


def execute(job,root,bulk):
    import numpy
    import threadpoolctl
    p=psutil.Process()
    if os.name=="nt":
        require(p.nice()==psutil.BELOW_NORMAL_PRIORITY_CLASS,"priority")
    start=time.perf_counter()
    cpu=time.process_time()
    first=compute(job,root/"fit",bulk)
    replay=compute(job,root/"replay",bulk)
    tick=time.process_time()
    checked=verify(job,root)
    verified=time.process_time()-tick
    pools=[p["num_threads"] for p in threadpoolctl.threadpool_info()]
    require(pools and set(pools)=={1} and os.environ["CUDA_VISIBLE_DEVICES"]=="-1","thread or device")
    size=sum(f.stat().st_size for f in root.rglob("*") if f.is_file())
    mem=p.memory_info()
    timing=dict(**checked,fit=first,replay=replay,wall=time.perf_counter()-start,
                cpu=time.process_time()-cpu,verify_cpu=verified,retained=size,
                temporary_peak_bound=2*size,peak_commit=getattr(mem,"peak_pagefile",mem.vms),device_seconds=0)
    save(root/"complete.json",dict(identity=checked["identity"],timings=[timing],pid=p.pid,
                                   created=p.create_time(),pools=pools,cpu=timing["cpu"]))


def child(root,token):
    audit(BASE,token)
    job=read(root/"job.json")
    lease=read(root/"lease.json")
    require(lease["identity"]==digest(encode(job)) and job["design"]==token and job["packet"]==PACKET
            and time.time()<lease["expires"]==PARK and lease["started"]<START
            and alive(lease["controller"],lease["created"]),"invalid lease")
    with owner(root/"exclusive.lock"):
        require(not (root/"complete.json").exists(),"duplicate start")
        save(root/"identity.json",dict(pid=os.getpid(),created=psutil.Process().create_time()))
        # bulk / direction / token / id / attempt
        try:
            ensure_live()
            execute(job,root,root.parents[3])
        except InterruptedError:
            raise SystemExit(75)
