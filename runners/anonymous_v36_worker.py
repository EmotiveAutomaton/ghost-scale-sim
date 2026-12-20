"""V36 anonymous study. Frozen model inputs, independent replay and per-block restart."""
import math
import os
from pathlib import Path
import time

import psutil

from ghostscale.validation.soundingline.v36.protocol import (
    PACKET, PARK, START, TRANSFERS, SEEDS, digest, encode, ensure_live, read, save, sha)
from runners.run_v36 import BASE, alive, audit, owner


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def models(job,bulk):
    data=[]
    group=job["group"]
    if not job["parents"]:
        return data
    for parent in job["parents"]:
        root=bulk/parent["path"]
        require(sha(root/"complete.json")==parent["receipt"],"changed model receipt")
        if parent["measurement"] is not None:
            root=root/f'pilot{parent["measurement"]}'
        payload=root/"fit/payload.json"
        require(sha(payload)==sha(root/"replay/payload.json")==parent["sha"],"parent replay")
        q=read(payload)
        require(q["model_sha"]==parent["model"]==digest(encode(q["model"])) and
                q["family"]==group[0] and q["rep"]==job["rep"] and q["stage"]==parent["stage"]
                and q["variant"]==parent["variant"],"parent identity")
        stem,kind=group.split("-")
        if stem=="F":
            model=q["model"]["arms"][kind]
        else:
            label="k8" if kind=="joint" else "smooth"
            model=q["model"]["arms"]["e"+stem[1]+label]
            require(model["environment"]==int(stem[1]) and model["arm"][1]==kind,"wrong operator")
        data.append(model)
    return data


def compute(job,folder,bulk,interruption=None):
    from ghostscale.validation.soundingline.v36 import anonymous as op
    start=time.perf_counter()
    SEEDS.clear()
    family=job["group"]
    fit=models(job,bulk)
    load=time.perf_counter()-start
    if fit:
        require(op.develop(family,fit,job["development"],job["dev_n"])==job["alignment"],
                "changed alignment")
    preparation=time.perf_counter()-start
    ident=digest(encode(job))
    folder.mkdir(parents=True,exist_ok=True)
    targets=([("calibration",j) for j in range(10)] if not fit else
             [(t,j) for t in TRANSFERS for j in range(job["blocks"])])
    rows=[]
    for tr,b in targets:
        ensure_live()
        path=folder/f"{tr}-{b:02d}.json"
        if not path.exists():
            SEEDS.clear()
            if fit:
                row=op.intervention(family,fit,job["alignment"],job["stream"],tr,b,job["n"])
                if family[0]=="B":
                    row.update(means=row["means"][:-3],trace=row["trace"][:-3])
            else:
                row=op.challenge(family,job["stream"],job["rep"]*10+b,job["n"])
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
    result=dict(identity=ident,group=family,stream=job["stream"],rows=[r["row"] for r in rows],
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
    if job["parents"]:
        expected=[(t,b) for t in TRANSFERS for b in range(job["blocks"])]
        require([(r["transfer"],r["block"]) for r in q["rows"]]==expected,"incomplete transfers")
        width=12 if job["group"][0]=="B" else 15
        for r in q["rows"]:
            require(r["n"]==job["n"] and len(r["means"])==len(r["trace"])==width
                    and len(r["held"])==len(job["alignment"]["pairs"]),"denominator")
            require(all(v is None or (math.isfinite(v) and abs(v)<=1+1e-10) for v in r["held"]),"invalid cosine")
            for x,mean in zip(r["trace"],r["means"],strict=True):
                require(len(x)==job["n"] and math.isfinite(mean)
                        and abs(math.fsum(x)/job["n"]-mean)<1e-10,"raw sum")
            tr=r["trace"]
            require(tr[0]==tr[2] and all(v in (0.,1.) and v==(n>0) and 0<=n<=32
                    for v,n in zip(tr[5],tr[11],strict=True)),"support or restoration")
            require(all(m==z*ok and (ok or other==0) for m,z,ok,other in zip(tr[4],tr[1],tr[5],tr[3],strict=True)),
                    "unsupported contrast")
        n=len(expected)*job["n"]
    else:
        from ghostscale.validation.soundingline.v36.anonymous import PLANTED
        require([r["id"] for r in q["rows"]]==list(range(job["rep"]*10,(job["rep"]+1)*10)),
                "calibration panel ids")
        for r in q["rows"]:
            require(0<=r["stable"]<=len(r["pairs"])<=r["k"] and
                    r["complete"]==(r["rank"] and r["stable"]==r["k"]) and
                    (r["correct"] is None)==(job["group"] not in PLANTED)
                    and (not r["correct"] or r["complete"]),"calibration decision")
        n=10
    return dict(sha256=value,identity=q["identity"],n=n,identical=True)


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
        # bulk / anonymous / token / id / attempt
        try:
            ensure_live()
            execute(job,root,root.parents[3])
        except InterruptedError:
            raise SystemExit(75)
