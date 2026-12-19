"""Finite event handoff from the opening V36 owner to its reserve.

This process cannot write the campaign ledger or start a worker while the
opening lock is held. The optional wait is a native process-exit wait.
"""
import argparse
import itertools
import math
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import time
import zlib
import psutil
from runners.run_v36 import (BASE,DOC,SCI,paths,inputs,audit,priority,owner,workers,
                             alive,loads,check_clock)
from ghostscale.validation.soundingline.v36.protocol import (
    PACKET,START,PARK,FLOOR,LIMIT,BUDGET,SEEDS,TRANSFERS,admit,ensure_live,save,read,encode,digest,sha)
from ghostscale.validation.soundingline.v36.bank import grid_hash


def sources():
    pins={}
    for f in "ABCHI":
        pins.update(inputs(f))
    for file in (SCI/"reserve.py",Path("runners/reserve_v36.py"),DOC/"RESERVE.md"):
        pins[file.as_posix()]=sha(BASE/file)
    return pins


def freeze(home):
    pins=sources()
    token=digest(encode(pins))
    dest=home/"capsules"/token
    if not (dest/"pins.json").exists():
        for name in pins:
            (dest/name).parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(BASE/name,dest/name)
        save(dest/"pins.json",pins)
    audit(dest,token)
    return token


def roster(token,stage):
    from ghostscale.validation.soundingline.v36.reserve import design,key
    seen=set()
    for bank,f,levels in design():
        group=bank+"-"+f
        if stage=="pilot" and group in seen:
            continue
        seen.add(group)
        for rep in range(16 if stage=="primary" else 1):
            job=dict(family=f,levels=levels,bank=bank,stage=stage,rep=rep,design=token,
                     packet=PACKET,group=group,blocks=16 if stage=="primary" else 1,
                     n=50 if stage=="primary" else 40)
            job["id"]=key(job)+f"-{stage}-{rep:02d}"
            yield job


def bind(job,ledger,bulk):
    if job["bank"]=="R6":
        return dict(job,parent=None)
    key=f'{job["family"]}-core-{job["stage"]}-{job["rep"]:02d}'
    parent=ledger["finished"][key]
    path=bulk/parent["relative"]
    if sha(path/"complete.json")!=parent["receipt_sha"]:
        raise ValueError("opening receipt changed")
    return dict(job,parent=dict(relative=parent["relative"],sha=[m["sha256"] for m in parent["measurements"]]))


def model_for(job,bulk):
    if job["bank"]=="R6":
        from ghostscale.validation.soundingline.v36.reserve import refit
        return refit(job)
    p=job["parent"]
    path=bulk/p["relative"]
    idx=job["rep"] if job["stage"]=="pilot" else 0
    if job["stage"]=="pilot":
        path=path/f"pilot{idx}"
    path=path/"fit/payload.json"
    if sha(path)!=p["sha"][idx]:
        raise ValueError("frozen fit changed")
    payload=read(path)
    if payload["stage"]!=job["stage"] or payload["family"]!=job["family"] or payload["rep"]!=job["rep"]:
        raise ValueError("ineligible parent")
    return payload["model"]


def compress(path,data):
    buf=zlib.compress(encode(data),level=6)
    part=path.with_suffix(".part")
    with part.open("wb") as f:
        f.write(buf)
        f.flush()
        os.fsync(f.fileno())
    os.replace(part,path)


def decompress(path):
    import json
    return json.loads(zlib.decompress(path.read_bytes()))


def collect(job,bulk,dest,notify=None):
    import numpy as np
    from ghostscale.validation.soundingline.v36.reserve import OPERATORS
    SEEDS.clear()
    dest.mkdir(parents=True,exist_ok=True)
    identity=digest(encode(job))
    tick=time.perf_counter()
    checkpoint=dest/"frozen.json"
    if not checkpoint.exists():
        model=model_for(job,bulk)
        save(checkpoint,dict(identity=identity,model=model,seeds={str(k):v.decode() for k,v in SEEDS.items()}))
    frozen=read(checkpoint)
    if frozen["identity"]!=identity:
        raise ValueError("incorrect fit")
    model=frozen["model"]
    SEEDS.update({int(k):v.encode() for k,v in frozen["seeds"].items()})
    load=time.perf_counter()-tick
    rows=[]
    n=job["n"]
    for transfer,b in itertools.product(TRANSFERS,range(job["blocks"])):
        ensure_live()
        target=dest/f"{transfer}-{b:02d}.z"
        if not target.exists():
            initial=set(SEEDS)
            result=OPERATORS[job["bank"]](job,model,transfer,b,n)
            if not result or any(v.ndim!=2 or v.shape[0]<2 or v.shape[1]!=n or not np.isfinite(v).all()
                                 for v in result.values()):
                raise ValueError("invalid evidence")
            body=dict(identity=identity,transfer=transfer,block=b,n=n,
                      means={k:v.mean(1) for k,v in result.items()},
                      traces=result if b==0 else {},
                      seeds={str(k):v.decode() for k,v in SEEDS.items() if k not in initial})
            compress(target,dict(body=body,sha=digest(encode(body))))
        row=decompress(target)
        data=row["body"]
        if digest(encode(data))!=row["sha"] or data["identity"]!=identity:
            raise ValueError("checkpoint mismatch")
        for k,v in data["seeds"].items():
            if SEEDS.setdefault(int(k),v.encode())!=v.encode():
                raise ValueError("stream collision")
        rows.append(data)
        if notify:
            notify(len(rows))
    compress(dest/"panel.z",dict(identity=identity,model=digest(encode(model)),rows=rows,
                                seeds={str(k):v.decode() for k,v in SEEDS.items()}))
    return load


def reconstruct(job,root):
    fit,replay=(root/k/"panel.z" for k in ("fit","replay"))
    if sha(fit)!=sha(replay):
        raise ValueError("replay drift")
    panel=decompress(fit)
    if panel["identity"]!=digest(encode(job)):
        raise ValueError("stale identity")
    for k in ("fit","replay"):
        if digest(encode(read(root/k/"frozen.json")["model"]))!=panel["model"]:
            raise ValueError("stale model")
    target=list(itertools.product(TRANSFERS,range(job["blocks"])))
    if [(r["transfer"],r["block"]) for r in panel["rows"]]!=target:
        raise ValueError("incomplete panel")
    keys=set(panel["rows"][0]["means"])
    for r in panel["rows"]:
        if r["n"]!=job["n"] or set(r["means"])!=keys or not keys:
            raise ValueError("denominator drift")
        if r["block"]!=0:
            continue
        if set(r["traces"])!=keys:
            raise ValueError("missing trace")
        for k,raw in r["traces"].items():
            for values,mean in zip(raw,r["means"][k],strict=True):
                if len(values)!=r["n"] or not math.isclose(math.fsum(values)/len(values),mean,
                                                           rel_tol=1e-12,abs_tol=1e-10):
                    raise ValueError("independent sum")
    return dict(sha=sha(fit),model=panel["model"],slices=len(keys),worlds=len(target)*job["n"])


def one(job,bulk,root):
    import numpy as np
    import threadpoolctl
    pid=psutil.Process()
    if os.name=="nt" and pid.nice()!=psutil.BELOW_NORMAL_PRIORITY_CLASS:
        raise RuntimeError("priority")
    if any(p["num_threads"]!=1 for p in threadpoolctl.threadpool_info()):
        raise RuntimeError("threading")
    times=[]
    for rep in (range(3) if job["stage"]=="pilot" else [job["rep"]]):
        spec=dict(job,rep=rep)
        dest=root/f"measurement{rep}" if job["stage"]=="pilot" else root
        start=time.perf_counter()
        cpu=time.process_time()
        fit=collect(spec,bulk,dest/"fit")
        replay=collect(spec,bulk,dest/"replay")
        check=time.process_time()
        result=reconstruct(spec,dest)
        verify=time.process_time()-check
        mem=pid.memory_info()
        size=sum(f.stat().st_size for f in dest.rglob("*") if f.is_file())
        times.append(dict(**result,load_fit=fit,load_replay=replay,verify=verify,
                     peak=getattr(mem,"peak_pagefile",mem.vms),retained=size,temporary_bound=size,
                     wall=time.perf_counter()-start,cpu=time.process_time()-cpu,device_seconds=0))
    save(root/"complete.json",dict(identity=digest(encode(job)),pid=pid.pid,created=pid.create_time(),times=times))


def qualify(home,bulk):
    check_clock(home)
    if not workers(home,2) or time.time()>=START:
        raise ValueError("closed")
    if read(home/"STATUS.json")["state"]=="running" and workers(home,2)!=1:
        raise ValueError("reserve a measurement slot first")
    token=freeze(home)
    ledger=loads(home)
    folder=bulk/"reserve"/token
    folder.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(folder).free<FLOOR+LIMIT:
        raise ValueError("space")
    if (home/"reserve.json").exists():
        raise ValueError("already qualified")
    jobs=list(roster(token,"primary"))
    if len({j["id"] for j in jobs})!=len(jobs):
        raise ValueError("duplicate IDs")
    samples={}
    for j in roster(token,"pilot"):
        spec=bind(j,ledger,bulk)
        root=folder/j["id"]
        root.mkdir(exist_ok=True)
        if not (root/"complete.json").exists():
            save(root/"job.json",spec)
            one(spec,bulk,root)
        record=read(root/"complete.json")
        if record["identity"]!=digest(encode(spec)):
            raise ValueError("pilot altered")
        samples[j["group"]]=record["times"]
        print(j["group"],[round(z["wall"],3) for z in record["times"]],flush=True)
    save(home/"reserve.json",dict(token=token,grid=grid_hash(),packet=PACKET,
        pilots=samples,jobs=jobs,created=time.time(),stop=START,park=PARK))
    print(len(jobs),"paired reserve seeds registered",flush=True)


def database(home):
    db=sqlite3.connect(home/"reserve.sqlite")
    db.executescript("""
    CREATE TABLE IF NOT EXISTS attempts(
     id TEXT, attempt INTEGER, state TEXT, start REAL, end REAL, pid INTEGER, created REAL,
     charge REAL, protected REAL, bytes INTEGER, receipt TEXT, bound TEXT, error TEXT,
     PRIMARY KEY(id,attempt));
    CREATE TABLE IF NOT EXISTS streams(id INTEGER PRIMARY KEY, key TEXT);
    """)
    return db


def finish(db,bulk,root,job,num,code):
    name=job["id"]
    (state,opened)=db.execute("SELECT state,start FROM attempts WHERE id=? AND attempt=?",(name,num)).fetchone()
    if state!="live":
        raise ValueError("double charge")
    elapsed=time.time()-opened
    bytes_used=sum(f.stat().st_size for f in root.rglob("*") if f.is_file())
    charge=elapsed
    protected=0.
    error=None
    receipt=None
    try:
        if code:
            raise RuntimeError(f"exit {code}")
        answer=read(root/"complete.json")
        if answer["identity"]!=digest(encode(job)) or answer["created"]<opened-1:
            raise ValueError("stale results")
        timing=answer["times"][0]
        if any(sha(root/phase/"panel.z")!=timing["sha"] for phase in ("fit","replay")):
            raise ValueError("corrupt receipt")
        panel=decompress(root/"fit/panel.z")
        with db:
            for key,value in panel["seeds"].items():
                k=int(key)
                db.execute("INSERT OR IGNORE INTO streams VALUES(?,?)",(k,value))
                if db.execute("SELECT key FROM streams WHERE id=?",(k,)).fetchone()[0]!=value:
                    raise ValueError("CRC32 collision")
        protected=timing["verify"]
        charge=max(elapsed,timing["cpu"])-protected
        receipt=sha(root/"complete.json")
        state="verified"
    except Exception as exc:
        state="interrupted" if code in (-1,75) else "failed"
        error=str(exc)
    with db:
        db.execute("UPDATE attempts SET state=?,end=?,charge=?,protected=?,bytes=?,receipt=?,error=? WHERE id=? AND attempt=?",
                   (state,time.time(),charge,protected,bytes_used,receipt,error,name,num))


def controlled(home,bulk,registration):
    from ghostscale.validation.soundingline.v36.reserve import design
    token=registration["token"]
    audit(home/"capsules"/token,token)
    if digest(encode(sources()))!=token or registration["jobs"]!=list(roster(token,"primary")):
        raise ValueError("changed reserve")
    ledger=loads(home)
    if len(ledger["finished"])+len(ledger["held"])<len(read(home/"manifest.json")) and time.time()<START:
        raise ValueError("opening queue requires attention")
    db=database(home)
    folder=bulk/"reserve"/token
    for name,num,pid,created,bound in list(db.execute("SELECT id,attempt,pid,created,bound FROM attempts WHERE state='live'")):
        root=folder/name
        if pid and alive(pid,created):
            raise RuntimeError("live child")
        if (root/"identity.json").exists():
            peer=read(root/"identity.json")
            if alive(peer["pid"],peer["created"]):
                raise RuntimeError("active scientific child")
        finish(db,bulk,root,read(root/"job.json"),num,0 if (root/"complete.json").exists() else -1)
    with db:
        if not db.execute("SELECT 1 FROM streams LIMIT 1").fetchone():
            db.executemany("INSERT INTO streams VALUES(?,?)",[(int(k),v) for k,v in read(home/"seeds.json").items()])
    pilot_seconds=sum(r["wall"] for x in registration["pilots"].values() for r in x)
    opening_bytes=sum(r.get("bytes",0) for r in ledger["attempts"])
    running={}
    stamps=0.
    while True:
        for proc in list(running):
            exitcode=proc.poll()
            if exitcode is not None:
                j,num,upper=running.pop(proc)
                finish(db,bulk,folder/j["id"],j,num,exitcode)
                stamps=0.
        attempts=list(db.execute("SELECT id,state,charge,protected,bytes,attempt FROM attempts"))
        done={a[0] for a in attempts if a[1]=="verified"}
        held={a[0].split("-")[0]+"-"+a[0].split("-")[1] for a in attempts if a[1]=="failed"}
        pending={a[0] for a in attempts if a[1]=="live"}
        available=[j for j in registration["jobs"] if j["id"] not in done|pending and j["group"] not in held]
        used=dict(science=ledger["used"]["science"]+pilot_seconds+sum(a[2] or 0 for a in attempts),
                  protected=ledger["used"]["protected"]+sum(a[3] or 0 for a in attempts))
        size=opening_bytes+sum(a[4] or 0 for a in attempts)+sum(r["retained"] for x in registration["pilots"].values() for r in x)
        slots=workers(home,2)
        reason="drained" if not available else "paused"
        estimates={}
        for group,measured in registration["pilots"].items():
            observed=[a[2] for a in attempts if a[0].startswith(group+"-") and a[1]=="verified"]
            # Structural refits need 32x24x128 lifetimes versus 8x3x40. Allow full release overhead.
            factor=128 if group.startswith("R6") else 21
            upper=max(observed) if observed else max(r["wall"] for r in measured)*factor+15
            estimates[group]=(min(observed) if observed else 0.,upper*1.25+4.)
        while available and len(running)<slots:
            j=available.pop(0)
            upper=estimates[j["group"]][1]
            reserved=sum(r[2] for r in running.values())+upper
            try:
                if shutil.disk_usage(home).free<FLOOR:
                    raise ValueError("local storage")
                admit(time.time(),used,dict(science=reserved,protected=(len(running)+1)*30.),
                      shutil.disk_usage(folder).free,size,slots)
            except ValueError as exc:
                reason=str(exc)
                available.insert(0,j)
                break
            spec=bind(j,ledger,bulk)
            root=folder/j["id"]
            root.mkdir(exist_ok=True)
            num=sum(a[0]==j["id"] for a in attempts)
            if num>2:
                raise ValueError("repair allowance")
            save(root/"job.json",spec)
            save(root/"lease.json",dict(controller=os.getpid(),created=psutil.Process().create_time(),
                expires=PARK,identity=digest(encode(spec))))
            with db:
                db.execute("INSERT INTO attempts(id,attempt,state,start,bound) VALUES(?,?,?,?,?)",
                           (j["id"],num,"live",time.time(),digest(encode(spec))))
            with (home/"reserve-workers.log").open("ab") as log:
                proc=subprocess.Popen([sys.executable,"-B","-m","runners.reserve_v36","--child",str(root),
                    "--token",token],cwd=home/"capsules"/token,env=dict(os.environ,V36_STOP=str(home/"STOP")),
                    stdout=log,stderr=log,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
            with db:
                db.execute("UPDATE attempts SET pid=?,created=? WHERE id=? AND attempt=?",
                           (proc.pid,psutil.Process(proc.pid).create_time(),j["id"],num))
            running[proc]=(spec,num,upper)
            stamps=0.
        if not running or time.time()-stamps>=25:
            hours=sum(estimates[j["group"]][0] for j in available)/3600
            target=3*slots*min(24,max(0,(START-time.time())/3600))
            save(home/"RESERVE_STATUS.json",dict(state="running" if running else reason,
                heartbeat=time.time(),pid=os.getpid(),created=psutil.Process().create_time(),
                finished=len(done),held=sorted(held),remaining=len(available),used=used,bytes=size,
                active=[v[0]["id"] for v in running.values()],ready_hours=hours,target=target,
                deficit=max(0.,target-hours),next=[j["id"] for j in available[:4]],rates=estimates))
            stamps=time.time()
        if not running:
            break
        time.sleep(1)
    db.close()


def follow(home,bulk,after):
    record=read(home/"reserve.json")
    if record["packet"]!=PACKET or record["grid"]!=grid_hash() or record["stop"]!=START:
        raise ValueError("stale permission or bank")
    with owner(home/"handoff.lock"):
        if after:
            status=read(home/"STATUS.json")
            if status["controller"]!=after:
                raise ValueError("wrong opening owner")
            if alive(after,status["created"]):
                save(home/"RESERVE_STATUS.json",dict(state="waiting for opening exit",opening=after,
                     pid=os.getpid(),created=psutil.Process().create_time(),cutoff=START,token=record["token"]))
                process=psutil.Process(after)
                try:
                    process.wait(timeout=max(.1,START-time.time()))
                except psutil.TimeoutExpired:
                    return
        if time.time()>=START:
            return
        with owner(home/"owner.lock"):
            if read(home/"STATUS.json")["state"]!="drained":
                raise RuntimeError("opening needs attention")
            controlled(home,bulk,record)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--after-controller",type=int)
    p.add_argument("--child",type=Path)
    p.add_argument("--token")
    p.add_argument("--qualify",action="store_true")
    p.add_argument("--resume",action="store_true")
    args=p.parse_args()
    priority()
    if args.child:
        audit(BASE,args.token)
        root=args.child
        job=read(root/"job.json")
        lease=read(root/"lease.json")
        if (job["design"]!=args.token or digest(encode(job))!=lease["identity"]
            or time.time()>=lease["expires"] or not alive(lease["controller"],lease["created"])):
            raise ValueError("invalid reserve lease")
        with owner(root/"exclusive.lock"):
            if (root/"complete.json").exists():
                raise ValueError("duplicate")
            save(root/"identity.json",dict(pid=os.getpid(),created=psutil.Process().create_time()))
            try:
                one(job,root.parents[2],root)
            except InterruptedError:
                sys.exit(75)
        return
    home,bulk=paths()
    check_clock(home)
    if args.qualify:
        qualify(home,bulk)
    elif args.after_controller or args.resume:
        follow(home,bulk,args.after_controller)
    else:
        p.error("one action required")


if __name__=="__main__":
    main()
