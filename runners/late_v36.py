"""V36 R3/R4 continuation. One Gear 1 owner and one child at a time."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import itertools
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import time
import psutil

from ghostscale.validation.soundingline.v36.protocol import (
    PACKET, BUDGET, START, PARK, FLOOR, LIMIT, SEEDS, TRANSFERS, admit, encode, read, save,
    digest, sha, ensure_live)
from ghostscale.validation.soundingline.v36.bank import GRIDS, grid_hash
from runners.run_v36 import BASE,DOC,SCI,alive,check_clock,workers,inputs,audit,paths,priority,owner,loads
from runners.reserve_v36 import compress,decompress,reconstruct

PARENT="addaa31b86964a315ce94e8ab69e50b37aa1adba"
START_REVIEW=1797732540  # 2026-12-20 02:09 UTC, before this session's verification.
GROUPS=("R3-DE","R4-G","R4-F-small","R4-F-expanded")
ARMED=("R3","R4")


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def source_pins():
    pins={}
    for f in "DEFG":
        pins.update(inputs(f))
    for p in (SCI/"late_r3.py",SCI/"late_r4.py",Path("runners/late_v36.py"),
              Path("runners/reserve_v36.py"),DOC/"SECOND_RESERVE.md"):
        pins[p.as_posix()]=sha(BASE/p)
    return pins


def snapshot(home):
    pins=source_pins()
    token=digest(encode(pins))
    root=home/"capsules"/token
    if not (root/"pins.json").exists():
        for name in pins:
            dest=root/name
            dest.parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(BASE/name,dest)
        save(root/"pins.json",pins)
    audit(root,token)
    return token


def designs():
    # Interleave families without conditioning on observed effects.
    r3,r4=GRIDS["R3"],GRIDS["R4"]
    de=list(itertools.product((1,2,0),("return","durable","transient","stable"),(4,1,12)))
    require(set(de)==set(itertools.product(r3["pins"],r3["event"],r3["hold"])),"R3 grid")
    for i,levels in enumerate(de):
        yield "R3-DE",list(levels)
        if i<len(r4["source"]):
            src=r4["source"][i]
            yield "R4-G",[src]
            for size in r4["size"]:
                yield "R4-F-"+size,[src,size]


def jobs(token,stage):
    seen=set()
    for group,levels in designs():
        if stage=="pilot" and group in seen:
            continue
        seen.add(group)
        # Within a class, the held tapes are common across nuisance settings and training seeds.
        family=group[3]
        stem=group+"-"+"-".join(map(str,levels))
        for rep in range(3 if stage=="pilot" else 16):
            variant="second-reserve"+(f"-pilot{rep}" if stage=="pilot" else "")
            yield dict(id=f"{stem}-{stage}-{rep:02d}",group=group,family=family,levels=levels,
                       rep=rep,variant=variant,stage=stage,n=40 if stage=="pilot" else 50,
                       blocks=1 if stage=="pilot" else 16,packet=PACKET,design=token,
                       deadline=START,transfers=list(TRANSFERS))


def parent_job(j,ledger):
    parents={}
    families={"D":"DE","G":"G","F":""}[j["family"]]
    for family in families:
        ix=j["rep"] if j["stage"]=="primary" else 0
        pilot=j["rep"] if j["stage"]=="pilot" else None
        entry=ledger["finished"][f'{family}-core-{j["stage"]}-{ix:02d}']
        m=entry["measurements"][pilot or 0]
        parents[family]=dict(relative=entry["relative"],measurement=pilot,model=m["model_sha"],
                             payload=m["sha256"],receipt=entry["receipt_sha"])
    return dict(j,parents=parents)


def load_parents(job,bulk):
    parents={}
    for family,ref in job["parents"].items():
        folder=bulk/ref["relative"]
        require(sha(folder/"complete.json")==ref["receipt"],"changed parent receipt")
        if ref["measurement"] is not None:
            folder=folder/f'pilot{ref["measurement"]}'
        src=folder/"fit/payload.json"
        require(sha(src)==ref["payload"]==sha(folder/"replay/payload.json"),"changed parent")
        p=read(src)
        require(p["family"]==family and p["stage"]==job["stage"] and p["rep"]==job["rep"],
                "parent split or seed")
        require(digest(encode(p["model"]))==ref["model"],"weight mismatch")
        parents[family]=p["model"]
    return parents


def fit(job,parents):
    from ghostscale.validation.soundingline.v36 import late_r4
    if job["family"]=="D":
        return parents
    if job["family"]=="G":
        return late_r4.route_fit(job,parents["G"])
    if job["family"]=="F":
        return late_r4.fit_population(job)
    raise ValueError("unknown family")


def collect(job,parents,folder,interruption=None):
    import numpy as np
    from ghostscale.validation.soundingline.v36 import late_r3,late_r4
    operator,width,count={"D":(late_r3.evaluate,len(late_r3.FIELDS),9),
                          "G":(late_r4.route_panel,len(late_r4.G_FIELDS),36),
                          "F":(late_r4.population_panel,len(late_r4.F_FIELDS),36)}[job["family"]]
    SEEDS.clear()
    ident=digest(encode(job))
    folder.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter()
    frozen=folder/"frozen.json"
    if not frozen.exists():
        model=fit(job,parents)
        save(frozen,dict(identity=ident,model=model,model_sha=digest(encode(model)),
                         seeds={str(k):v.decode() for k,v in SEEDS.items()}))
    record=read(frozen)
    model=record["model"]
    require(record["identity"]==ident and record["model_sha"]==digest(encode(model)),"stale fit")
    SEEDS.update({int(k):v.encode() for k,v in record["seeds"].items()})
    fit_s=time.perf_counter()-start
    rows=[]
    for transfer,block in itertools.product(TRANSFERS,range(job["blocks"])):
        ensure_live()
        path=folder/f"{transfer}-{block:02d}.z"
        if not path.is_file():
            old=set(SEEDS)
            trace=operator(job,model,transfer,block,job["n"])
            require(len(trace)==count and all(x.shape==(width,job["n"]) and np.isfinite(x).all()
                    for x in trace.values()),"invalid scientific trace")
            row=dict(identity=ident,block=block,transfer=transfer,n=job["n"],
                     means={k:x.mean(1) for k,x in trace.items()},traces=trace if block==0 else {},
                     seeds={str(k):v.decode() for k,v in SEEDS.items() if k not in old})
            compress(path,dict(row=row,sha=digest(encode(row))))
        stored=decompress(path)
        row=stored["row"]
        require(stored["sha"]==digest(encode(row)) and row["identity"]==ident and row["block"]==block
                and row["transfer"]==transfer and row["n"]==job["n"],"stale block")
        for k,v in row["seeds"].items():
            require(SEEDS.setdefault(int(k),v.encode())==v.encode(),"seed collision")
        rows.append(row)
        if interruption:
            interruption(len(rows))
    compress(folder/"panel.z",dict(identity=ident,model=record["model_sha"],rows=rows,
                                  seeds={str(k):v.decode() for k,v in SEEDS.items()}))
    return fit_s


def work(job,root,bulk):
    import numpy as np
    import threadpoolctl
    p=psutil.Process()
    if os.name=="nt":
        require(p.nice()==psutil.BELOW_NORMAL_PRIORITY_CLASS,"priority")
    pools=[x["num_threads"] for x in threadpoolctl.threadpool_info()]
    require(all(x==1 for x in pools) and os.environ.get("CUDA_VISIBLE_DEVICES")=="-1","thread or device")
    start=time.perf_counter()
    cpu=time.process_time()
    parents=load_parents(job,bulk)
    loaded=time.perf_counter()-start
    a=collect(job,parents,root/"fit")
    b=collect(job,load_parents(job,bulk),root/"replay")
    check=time.process_time()
    answer=reconstruct(job,root)
    verify=time.process_time()-check
    mem=p.memory_info()
    size=sum(f.stat().st_size for f in root.rglob("*") if f.is_file())
    timing=dict(**answer,fit=a,replay_fit=b,parent_load=loaded,verify=verify,retained=size,
                temporary_bound=size,peak=getattr(mem,"peak_pagefile",mem.vms),cpu=time.process_time()-cpu,
                wall=time.perf_counter()-start,pools=pools,device_seconds=0)
    save(root/"complete.json",dict(identity=digest(encode(job)),pid=p.pid,created=p.create_time(),timing=timing))
    return timing


def check_gear(home):
    ctrl=read(home/"control.json")
    require(ctrl["requested_gear"]==1 and ctrl["workers"]==1 and ctrl["numerical_threads"]==1
            and ctrl["priority"]=="BelowNormal" and ctrl["owner"]=="G" and workers(home,2)==1,
            "Gear 1 unavailable")
    require(read(home/"STATUS.json")["state"]==read(home/"RESERVE_STATUS.json")["state"]=="drained",
            "prior owner not drained")
    require(shutil.disk_usage(home).free>FLOOR,"local storage")


def private(home):
    return home/"late"


def clock_bound(home):
    check_clock(home)
    check_gear(home)
    require(START_REVIEW<=time.time()<START,"start cutoff")


def used_opening(home,now):
    # One slot throughout setup. Include all verification since this review began,
    # plus the prior handoff's explicit half-hour upper bound, exactly once.
    state=read(home/"RESERVE_STATUS.json")
    return dict(science=state["used"]["science"]+1800+max(0,now-START_REVIEW),
                protected=state["used"]["protected"])


def write_seeds(db,panel):
    for k,v in panel["seeds"].items():
        db.execute("INSERT OR IGNORE INTO streams VALUES(?,?)",(int(k),v))
        require(db.execute("SELECT key FROM streams WHERE id=?",(int(k),)).fetchone()[0]==v,"CRC32 collision")


def open_db(home):
    db=sqlite3.connect(private(home)/"ledger.sqlite")
    db.row_factory=sqlite3.Row
    db.executescript("""
      CREATE TABLE IF NOT EXISTS attempts(id TEXT, attempt INTEGER, state TEXT, start REAL,
        end REAL, pid INTEGER, created REAL, bound TEXT, charged REAL, protected REAL,
        bytes INTEGER, receipt TEXT, error TEXT, PRIMARY KEY(id,attempt));
      CREATE TABLE IF NOT EXISTS streams(id INTEGER PRIMARY KEY,key TEXT);
    """)
    if db.execute("SELECT 1 FROM streams LIMIT 1").fetchone() is None:
        prev=sqlite3.connect((home/"reserve.sqlite").as_uri()+"?mode=ro",uri=True)
        try:
            with db:
                db.executemany("INSERT INTO streams VALUES(?,?)",prev.execute("SELECT id,key FROM streams"))
        finally:
            prev.close()
    return db


def prepare(home,bulk):
    clock_bound(home)
    prior=loads(home)
    require(len(prior["finished"])==357 and read(home/"RESERVE_STATUS.json")["finished"]==1536,
            "incomplete first allocation")
    local=private(home)
    local.mkdir(exist_ok=True)
    require(not (local/"registered.json").exists(),"already qualified")
    token=snapshot(home)
    base=bulk/"late"/token
    base.mkdir(exist_ok=True,parents=True)
    db=open_db(home)
    size=read(home/"RESERVE_STATUS.json")["bytes"]
    measures={k:[] for k in GROUPS}
    for spec in jobs(token,"pilot"):
        clock_bound(home)
        admit(time.time(),used_opening(home,time.time()),dict(science=300,protected=15),
              shutil.disk_usage(base).free,size,1)
        job=parent_job(spec,prior)
        root=base/job["id"]
        root.mkdir(exist_ok=True)
        if not (root/"complete.json").exists():
            save(root/"job.json",job)
            save(local/"preflight.json",dict(job=job,started=time.time(),state="excluded"))
            work(job,root,bulk)
        result=read(root/"complete.json")
        require(result["identity"]==digest(encode(job)) and read(root/"job.json")==job,"pilot identity")
        timing=result["timing"]
        if any(timing[k]!=v for k,v in reconstruct(job,root).items()):
            raise ValueError("pilot replay")
        with db:
            write_seeds(db,decompress(root/"fit/panel.z"))
        measures[job["group"]].append(timing)
        size+=timing["retained"]
        print(job["id"],round(timing["wall"],3),"s",timing["retained"],"bytes",flush=True)
    db.close()
    plan=[parent_job(j,prior) for j in jobs(token,"primary")]
    require(len({j["id"] for j in plan})==len(plan)==720,"roster error")
    require(all(len(rows)==3 for rows in measures.values()),"pilot coverage")
    # 16 blocks per layout, plus bounded process overhead and two failed attempts.
    predicted=sum(max(t["retained"] for t in measures[j["group"]])*17 for j in plan)
    require(size+predicted+256*2**20<LIMIT,"storage estimate")
    reg=dict(token=token,packet=PACKET,grid=grid_hash(),parent=PARENT,gear=1,start=START,park=PARK,
             used=used_opening(home,time.time()),pilots=measures,jobs=plan,opening_bytes=size,
             estimated_additional_bytes=predicted,created=time.time())
    save(local/"registered.json",reg)
    save(local/"preflight.json",dict(state="qualified",registration=digest(encode(reg))))
    print(len(plan),"qualified",token,predicted,"bytes",flush=True)


def registration(home):
    local=private(home)
    reg=read(local/"registered.json")
    require(read(local/"preflight.json")==dict(state="qualified",registration=digest(encode(reg))),
            "bad registration")
    require(reg["packet"]==PACKET and reg["grid"]==grid_hash() and reg["start"]==START and
            reg["gear"]==1 and reg["park"]==PARK and reg["parent"]==PARENT,"authority drift")
    require(digest(encode(source_pins()))==reg["token"],"source drift")
    audit(home/"capsules"/reg["token"],reg["token"])
    prev=loads(home)
    require([parent_job(j,prev) for j in jobs(reg["token"],"primary")]==reg["jobs"],"roster drift")
    return reg


def reconcile(db,job,root,attempt,code):
    name=job["id"]
    row=db.execute("SELECT * FROM attempts WHERE id=? AND attempt=?",(name,attempt)).fetchone()
    require(row["state"]=="live" and row["bound"]==digest(encode(job)),"duplicate settlement")
    elapsed=time.time()-row["start"]
    protected=0.
    charge=elapsed
    receipt=error=None
    try:
        if code:
            raise RuntimeError("worker exit "+str(code))
        r=read(root/"complete.json")
        require(row["bound"]==r["identity"] and r["created"]>=row["start"]-1,"stale receipt")
        m=r["timing"]
        require(m["worlds"]==1600 and sha(root/"fit/panel.z")==m["sha"]==sha(root/"replay/panel.z"),
                "incomplete replay")
        require(all(x==1 for x in m["pools"]) and m["device_seconds"]==0,"execution budget")
        with db:
            write_seeds(db,decompress(root/"fit/panel.z"))
        receipt=sha(root/"complete.json")
        protected=m["verify"]
        charge=max(elapsed,m["cpu"])-protected
        state="verified"
    except Exception as exc:
        error=str(exc)
        state="interrupted" if code in (-1,75) else "failed"
    size=sum(f.stat().st_size for f in root.rglob("*") if f.is_file())
    with db:
        db.execute("UPDATE attempts SET state=?,end=?,charged=?,protected=?,bytes=?,receipt=?,error=? WHERE id=? AND attempt=?",
            (state,time.time(),charge,protected,size,receipt,error,name,attempt))


def already_running(root,row):
    if row["pid"] and alive(row["pid"],row["created"]):
        return True
    if (root/"identity.json").is_file():
        c=read(root/"identity.json")
        return alive(c["pid"],c["created"])
    return False


def inventory(db,reg):
    rows=list(db.execute("SELECT * FROM attempts"))
    seen={r["id"] for r in rows if r["state"]=="verified"}
    groups={j["id"]:j["group"] for j in reg["jobs"]}
    held={groups[r["id"]] for r in rows if r["state"]=="failed"}
    ready=[j for j in reg["jobs"] if j["id"] not in seen and j["group"] not in held]
    used={k:reg["used"][k]+sum(r[col] or 0 for r in rows)
          for k,col in [("science","charged"),("protected","protected")]}
    estimates={}
    for group in GROUPS:
        observed=[r["end"]-r["start"] for r in rows if r["state"]=="verified" and groups[r["id"]]==group]
        pilot=reg["pilots"][group]
        cold=max(t["wall"] for t in pilot)*20+15
        estimates[group]=(min(observed) if observed else 0.,1.25*(max(observed) if observed else cold)+5.)
    return rows,seen,held,ready,used,estimates


def dispatch(home,bulk):
    reg=registration(home)
    local=private(home)
    db=open_db(home)
    base=bulk/"late"/reg["token"]
    for row in list(db.execute("SELECT * FROM attempts WHERE state='live'")):
        root=base/row["id"]
        require(not already_running(root,row),"live worker after controller loss")
        reconcile(db,read(root/"job.json"),root,row["attempt"],0 if (root/"complete.json").exists() else -1)
    while True:
        rows,seen,held,ready,used,est=inventory(db,reg)
        size=reg["opening_bytes"]+sum(r["bytes"] or 0 for r in rows)
        hours=sum(est[j["group"]][0] for j in ready)/3600
        target=min(3*min(24,max(0.,(START-time.time())/3600)),(BUDGET["science"]-used["science"])/3600)
        def status(state,live=None):
            save(local/"STATUS.json",dict(owner=os.getpid(),created=psutil.Process().create_time(),
                heartbeat=time.time(),state=state,gear=1,active=live,token=reg["token"],registered=len(reg["jobs"]),
                finished=len(seen),held=sorted(held),used=used,bytes=size,ready_hours=hours,
                deficit_hours=max(0,target-hours),target_hours=target,estimates=est,
                next=[j["id"] for j in ready if not live or j["id"]!=live["id"]][:3],cutoff=START,park=PARK))
        if not ready:
            status("drained" if not held else "holds")
            break
        j=ready[0]
        try:
            clock_bound(home)
            admit(time.time(),used,dict(science=est[j["group"]][1],protected=30.),
                  shutil.disk_usage(base).free,size,1)
            audit(home/"capsules"/reg["token"],reg["token"])
        except (ValueError,OSError) as exc:
            status(str(exc))
            break
        num=sum(r["id"]==j["id"] for r in rows)
        require(num<=2,"resume allowance exhausted")
        root=base/j["id"]
        root.mkdir(exist_ok=True)
        require(not (root/"complete.json").exists(),"unexpected completed output")
        save(root/"job.json",j)
        save(root/"lease.json",dict(owner=os.getpid(),created=psutil.Process().create_time(),
                                    deadline=PARK,bound=digest(encode(j))))
        with db:
            db.execute("INSERT INTO attempts(id,attempt,state,start,bound) VALUES(?,?,?,?,?)",
                    (j["id"],num,"live",time.time(),digest(encode(j))))
        env=dict(os.environ,V36_STOP=str(home/"STOP"))
        with (local/"workers.log").open("ab") as log:
            proc=subprocess.Popen([sys.executable,"-B","-m","runners.late_v36","--child",str(root),
                       "--token",reg["token"]],cwd=home/"capsules"/reg["token"],
                       stdout=log,stderr=log,env=env,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        created=psutil.Process(proc.pid).create_time()
        with db:
            db.execute("UPDATE attempts SET pid=?,created=? WHERE id=? AND attempt=?",
                       (proc.pid,created,j["id"],num))
        while True:
            status("running",dict(id=j["id"],pid=proc.pid,created=created))
            try:
                code=proc.wait(timeout=25)
                break
            except subprocess.TimeoutExpired:
                continue
        reconcile(db,j,root,num,code)
    db.close()


def child(root,token):
    audit(BASE,token)
    j=read(root/"job.json")
    lease=read(root/"lease.json")
    require(lease["bound"]==digest(encode(j)) and token==j["design"] and j["packet"]==PACKET
            and lease["deadline"]==PARK and time.time()<PARK and alive(lease["owner"],lease["created"]),
            "expired or missing lease")
    with owner(root/"exclusive.lock"):
        require(not (root/"complete.json").exists(),"duplicate job")
        save(root/"identity.json",dict(pid=os.getpid(),created=psutil.Process().create_time()))
        try:
            ensure_live()
            work(j,root,root.parents[2])
        except InterruptedError:
            sys.exit(75)


def main():
    p=argparse.ArgumentParser()
    act=p.add_mutually_exclusive_group(required=True)
    act.add_argument("--qualify",action="store_true")
    act.add_argument("--plan",action="store_true")
    act.add_argument("--run",action="store_true")
    act.add_argument("--child",type=Path)
    p.add_argument("--token")
    args=p.parse_args()
    priority()
    if args.child:
        return child(args.child,args.token)
    home,bulk=paths()
    os.environ["V36_STOP"]=str(home/"STOP")
    if args.plan:
        clock_bound(home)
        reg=registration(home)
        db=sqlite3.connect((private(home)/"ledger.sqlite").as_uri()+"?mode=ro",uri=True)
        db.row_factory=sqlite3.Row
        rows,done,held,ready,used,est=inventory(db,reg)
        print(dict(gear=1,eligible=len(ready),verified=len(done),held=sorted(held),used=used,
                   estimates=est,next=[j["id"] for j in ready[:3]],space=shutil.disk_usage(bulk).free,
                   now=time.time(),stop=START))
        db.close()
        return
    with owner(home/"owner.lock"):
        if args.qualify:
            prepare(home,bulk)
        else:
            dispatch(home,bulk)


if __name__=="__main__":
    main()
