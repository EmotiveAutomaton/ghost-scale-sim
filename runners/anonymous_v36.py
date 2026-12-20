"""Finite anonymous V36 continuation under the original Gear 2 owner."""
import argparse
from collections import Counter
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import time

import psutil

from ghostscale.validation.soundingline.v36.protocol import (
    PACKET, BUDGET, START, PARK, FLOOR, LIMIT, SEEDS, TRANSFERS, admit, digest,
    ensure_live, encode, read, save, sha)
from runners import run_v36 as native
from runners.anonymous_v36_worker import child, models, require, verify

PARENT="b6071ed0c92d236186128145c1175c1d7dc563ee"
REVIEW=1797768600  # Bound verification from 12:10 UTC.
SETUP=1797769140   # Subsequent single-slot preparation, 12:19 UTC.
BASE=native.BASE
ROOT=BASE/"results/v36"


def pins():
    files={**native.inputs("B"),**native.inputs("F")}
    for f in (native.SCI/"anonymous.py",native.DOC/"ANONYMOUS.md",
              Path("runners/anonymous_v36.py"),Path("runners/anonymous_v36_worker.py")):
        files[f.as_posix()]=sha(BASE/f)
    return files


def snapshot(p):
    files=pins()
    token=digest(encode(files))
    capsule=p/"capsules"/token
    if not (capsule/"pins.json").exists():
        for rel in files:
            dst=capsule/rel
            dst.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(BASE/rel,dst)
        save(capsule/"pins.json",files)
    native.audit(capsule,token)
    return token


def hooks(home):
    c=read(home/"control.json")
    require(c["owner"]=="G" and c["requested_gear"]==2 and c["priority"]=="BelowNormal"
            and c["numerical_threads"]==1 and not c["gpu"],"live control")
    require(native.check_clock(home)["open"] and time.time()>=SETUP,"clock")
    require(shutil.disk_usage(home).free>FLOOR,"local volume")
    return native.workers(home,2)


def previous(home):
    s=read(home/"precision/STATUS.json")
    m=read(ROOT/"precision/INDEX.json")
    require(s["state"]=="drained" and s["finished"]==m["primary_jobs"]==128 and not s["held"]
            and not s["live"] and s["registration"]==m["registration"]
            and m["receipt_sha"]==sha(ROOT/"precision/RECEIPTS.json"),"precision prerequisites")
    require(read(ROOT/"J_VALIDITY.json")["stage"]=="SEALED","naming status")
    return s


def references(home):
    p=home/"precision"
    reg=read(p/"registered.json")
    require(digest(encode(reg))==previous(home)["registration"],"parent registration")
    return [("core","",native.loads(home)["finished"]),
            ("precision1","precision/"+digest(encode(reg["binding"]))+"/",native.loads(p)["finished"])]


def parents(refs,family,stage,rep):
    pilot=stage=="excluded"
    split="pilot" if pilot else "primary"
    result=[]
    for variant,prefix,ledger in refs:
        name=f"{family}-{variant}-{split}-{0 if pilot else rep:02d}"
        a=ledger[name]
        measurement=a["measurements"][rep if pilot else 0]
        require(a["state"]=="verified" and a["job"]["id"]==name and
                a["relative"]==name+f'/try-{a["attempt"]:02d}',"invalid parent")
        result.append(dict(path=prefix+a["relative"],measurement=rep if pilot else None,
            receipt=a["receipt_sha"],model=measurement["model_sha"],sha=measurement["sha256"],
            stage=split,variant=variant+(f"-excluded{rep}" if pilot else "")))
    return result


def proposed(token,refs):
    from ghostscale.validation.soundingline.v36.anonymous import ARMS, CASES
    for stage in ("excluded","primary"):
        pilot=stage=="excluded"
        for rep in range(3 if pilot else 20):
            for group in CASES+ARMS:
                assay=group in ARMS
                if not pilot and assay and rep>=16:
                    continue
                name=f"{group}-{stage}-{rep:02d}"
                suffix="-"+str(rep) if pilot else ""
                yield dict(id=name,group=group,family=group,rep=rep,packet=PACKET,design=token,
                           stage=stage,stream=stage+suffix,development=stage+"-dev"+suffix,
                           n=40 if pilot else (50 if assay else 128),dev_n=40 if pilot else 256,
                           blocks=1 if pilot else 16,parents=parents(refs,group[0],stage,rep) if assay else [])


def reserve_streams(home):
    from ghostscale.validation.soundingline.v36.anonymous import tape
    SEEDS.clear()
    for stage in ("primary","excluded-0","excluded-1","excluded-2"):
        stage_dev="primary-dev" if stage=="primary" else "excluded-dev-"+stage[-1]
        tape(stage_dev,"source",0,1)
        for t in TRANSFERS:
            for i in range(16 if stage=="primary" else 1):
                tape(stage,t,i,1)
    previous_keys=set(read(home/"precision/seeds.json"))
    db=sqlite3.connect((home/"late/ledger.sqlite").as_uri()+"?mode=ro",uri=True)
    try:
        previous_keys.update(str(i) for i, in db.execute("SELECT id FROM streams"))
    finally:
        db.close()
    proposed_keys={str(k):v.decode() for k,v in SEEDS.items()}
    require(not previous_keys.intersection(proposed_keys),"overlapping stream")
    return proposed_keys


def prepare(home,p,bulk):
    from ghostscale.validation.soundingline.v36 import anonymous as op
    require(hooks(home)>0 and all(op.gates().values()),"no slot or failed gate")
    prior=previous(home)
    require(not (p/"registered.json").exists() and not (p/"ledger.json").exists(),"already registered")
    require(shutil.disk_usage(bulk).free>FLOOR+LIMIT and prior["bytes"]+2**30<LIMIT,"storage")
    require(prior["used"]["protected"]+SETUP-REVIEW<BUDGET["protected"],"audit allowance")
    token=snapshot(p)
    seeds=reserve_streams(home)
    jobs=[]
    for j in proposed(token,references(home)):
        ensure_live()
        if j["parents"]:
            require(hooks(home)>0,"slot changed")
            m=models(j,bulk)
            j["alignment"]=op.develop(j["group"],m,j["development"],j["dev_n"])
        else:
            j["alignment"]=None
        jobs.append(j)
    require(len({j["id"] for j in jobs})==len(jobs)==298,"registration")
    require(all(seeds.get(str(k))==v.decode() for k,v in SEEDS.items()),"unknown stream")
    now=time.time()
    initial={"science":prior["used"]["science"]+now-SETUP,
             "protected":prior["used"]["protected"]+SETUP-REVIEW}
    require(initial["science"]+3600<BUDGET["science"],"setup bound")
    path=bulk/"anonymous"/token
    require(not path.exists(),"existing evidence")
    path.mkdir(parents=True)
    reg=dict(packet=PACKET,token=token,parent=PARENT,created=now,cutoff=START,park=PARK,gear=2,
             prior_bytes=prior["bytes"],prior_used=prior["used"],initial_used=initial,
             seed_digest=digest(encode(seeds)),jobs=jobs,precision=sha(ROOT/"precision/INDEX.json"),
             gates=op.gates())
    ledger=native.loads(p)
    ledger.update(used=initial.copy(),setup=now-SETUP,registrations={"anonymous":token})
    save(p/"seeds.json",seeds)
    save(p/"ledger.json",ledger)
    save(p/"registered.json",reg)
    save(p/"seal.json",dict(registration=digest(encode(reg))))
    print("Development frozen",token,"for",len(jobs),"jobs including excluded pilots",flush=True)


def validate(reg,ledger):
    bound={j["id"]:j for j in reg["jobs"]}
    require(len(bound)==len(reg["jobs"])==298 and ledger["registrations"]=={"anonymous":reg["token"]},
            "roster or registration")
    complete=set()
    live=set()
    for a in ledger["attempts"]:
        key=a["job"]["id"]
        require(a["job"]==bound.get(key) and a["identity"]==digest(encode(a["job"])),"attempt binding")
        require(key not in complete|live,"duplicate attempt")
        require(a["relative"]==key+f'/try-{a["attempt"]:02d}',"attempt path")
        if a["state"]=="verified":
            require(ledger["finished"][key]["receipt_sha"]==a["receipt_sha"],"ledger receipt")
            complete.add(key)
        elif a["state"] in ("starting","live"):
            live.add(key)
        else:
            require(a["state"] in ("interrupted","failed"),"attempt state")
    require(complete==set(ledger["finished"]),"missing completion")
    for k in BUDGET:
        require(reg["initial_used"][k]<=ledger["used"][k]<=BUDGET[k],"invalid budget")


def registration(home,p,bulk,deep=True):
    prior=previous(home)
    reg=read(p/"registered.json")
    require(read(p/"seal.json")==dict(registration=digest(encode(reg))) and
            reg["packet"]==PACKET and reg["cutoff"]==START and reg["park"]==PARK and
            reg["prior_used"]==prior["used"] and reg["prior_bytes"]==prior["bytes"] and
            reg["parent"]==PARENT and reg["gear"]==2 and reg["precision"]==sha(ROOT/"precision/INDEX.json"),
            "changed authority")
    token=reg["token"]
    require(token==digest(encode(pins())),"changed source")
    native.audit(p/"capsules"/token,token)
    require(digest(encode(read(p/"seeds.json")))==reg["seed_digest"],"seed drift")
    for spec,j in zip(proposed(token,references(home)),reg["jobs"],strict=True):
        require(spec=={k:v for k,v in j.items() if k!="alignment"},"roster drift")
    ledger=native.loads(p)
    validate(reg,ledger)
    target=bulk/"anonymous"/token
    require(target.is_dir(),"evidence missing")
    if deep:
        for a in ledger["finished"].values():
            root=target/a["relative"]
            require(sha(root/"complete.json")==a["receipt_sha"] and read(root/"job.json")==a["job"],
                    "stale receipt")
            result=verify(a["job"],root)
            require(all(a["measurements"][0][k]==v for k,v in result.items()),"measurement mismatch")
    return reg,ledger,target


def inventory(reg,ledger,active,pilot):
    busy={a["job"]["id"] for a in active}
    stage="excluded" if pilot else "primary"
    return [j for j in reg["jobs"] if j["stage"]==stage and j["id"] not in busy
            and j["id"] not in ledger["finished"] and j["group"] not in ledger["held"]]


def qualification(reg,ledger):
    groups={}
    for j in reg["jobs"]:
        if j["stage"]!="excluded":
            continue
        a=ledger["finished"][j["id"]]
        m=a["measurements"][0]
        require(a["pools"] and set(a["pools"])=={1} and m["device_seconds"]==0 and m["identical"]
                and m["n"]==(80 if j["parents"] else 10),"pilot timing")
        groups.setdefault(j["group"],[]).append(dict(**m,receipt=a["receipt_sha"],elapsed=a["wall"]))
    require(len(groups)==14 and all(len(v)==3 for v in groups.values()),"pilot coverage")
    projected=sum(max(t["temporary_peak_bound"] for t in groups[j["group"]])*(22 if j["parents"] else 3)
                  for j in reg["jobs"] if j["stage"]=="primary")
    require(reg["prior_bytes"]+projected+sum(a.get("bytes",0) for a in ledger["attempts"]
            if a["job"]["stage"]=="excluded")+256*2**20<LIMIT,"preflight capacity")
    return dict(registration=digest(encode(reg)),timings=groups,projected_bytes=projected,primary=256)


def estimates(reg,ledger):
    groups={j["group"] for j in reg["jobs"]}
    answer={}
    for group in groups:
        history=[a for a in ledger["finished"].values() if a["job"]["group"]==group]
        measured=[a["wall"] for a in history if a["job"]["stage"]=="primary"]
        excluded=[a for a in history if a["job"]["stage"]=="excluded"]
        if measured:
            answer[group]=(min(measured),1.25*max(measured)+5.)
        elif len(excluded)==3:
            factor=20 if excluded[0]["job"]["parents"] else 3.2
            answer[group]=(min(a["wall"] for a in excluded),
                           max(a["wall"] for a in excluded)*factor*1.25+10.)
        else:
            answer[group]=(0.,120.)
    return answer

def launch(home,p,target,ledger,job,upper):
    token=job["design"]
    capsule=p/"capsules"/token
    native.audit(capsule,token)
    require(digest(encode(pins()))==token,"changed operator")
    key=job["id"]
    old=[a for a in ledger["attempts"] if a["job"]["id"]==key]
    require(len(old)<3 and all(a["state"]=="interrupted" for a in old),"attempt limit or duplicate")
    rel=key+f"/try-{len(old):02d}"
    root=target/rel
    require(not root.exists(),"occupied attempt")
    a=dict(job=job,identity=digest(encode(job)),relative=rel,attempt=len(old),reserved=upper,
           started=time.time(),state="starting")
    require(a["started"]<START and hooks(home)>0,"late or held")
    ledger["attempts"].append(a)
    save(p/"ledger.json",ledger)
    root.mkdir(parents=True)
    if old:
        for side in ("fit","replay"):
            source=target/old[-1]["relative"]/side
            if source.exists():
                shutil.copytree(source,root/side)
    save(root/"job.json",job)
    save(root/"lease.json",dict(controller=os.getpid(),created=psutil.Process().create_time(),
         identity=a["identity"],expires=PARK,started=a["started"],attempt=a["attempt"]))
    with (p/"workers.log").open("ab") as log:
        proc=subprocess.Popen([sys.executable,"-B","-m","runners.anonymous_v36","--child",str(root),
           "--token",token],cwd=capsule,env=dict(os.environ,V36_STOP=str(home/"STOP")),stdout=log,
           stderr=log,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    a.update(pid=proc.pid,created=psutil.Process(proc.pid).create_time(),state="live")
    save(p/"ledger.json",ledger)
    return proc,a


def supervise(home,p,reg,ledger,target,pilot):
    native.recover(p,target,ledger)
    validate(reg,ledger)
    if not pilot:
        require(read(p/"qualified.json")==qualification(reg,ledger),"invalid qualification")
        if "primary_start" not in ledger:
            ledger["primary_start"]=time.time()
            ledger["used"]["science"]+=ledger["primary_start"]-read(p/"pilots_complete.json")["at"]
            save(p/"ledger.json",ledger)
    active={}
    last=0.
    seal=digest(encode(reg))
    while True:
        for proc in list(active):
            code=proc.poll()
            if code is not None:
                native.settle(p,target,ledger,active.pop(proc),code)
                last=0.
        rates=estimates(reg,ledger)
        size=reg["prior_bytes"]+sum(a.get("bytes",0) for a in ledger["attempts"])
        reason="holds" if ledger["held"] else "drained"
        slots=0
        try:
            slots=hooks(home)
            require(slots>0 and not (p/"STOP").exists(),"stopped")
            if not last:
                require(digest(encode(read(p/"seeds.json")))==reg["seed_digest"],"new stream")
            while len(active)<slots:
                ready=inventory(reg,ledger,active.values(),pilot)
                if not ready:
                    break
                j=ready[0]
                upper=rates[j["group"]][1]
                charge=dict(science=upper+sum(a["reserved"] for a in active.values()),
                            protected=(len(active)+1)*30)
                admit(time.time(),ledger["used"],charge,shutil.disk_usage(target).free,size,slots)
                require(native.workers(home,2)>len(active),"slot changed")
                proc,a=launch(home,p,target,ledger,j,upper)
                active[proc]=a
                last=0.
        except (ValueError,OSError) as error:
            reason=str(error)
        if time.time()-last>=20 or not active:
            ready=inventory(reg,ledger,active.values(),pilot)
            hours=sum(rates[j["group"]][0] for j in ready)/3600
            goal=min(3*slots*max(0.,(START-time.time())/3600),(BUDGET["science"]-ledger["used"]["science"])/3600)
            settled=Counter(a["job"]["stage"] for a in ledger["finished"].values())
            state="running" if active else reason
            if pilot and not active and not ready and state=="drained":
                save(p/"qualified.json",qualification(reg,ledger))
                if not (p/"pilots_complete.json").exists():
                    save(p/"pilots_complete.json",dict(at=time.time()))
                state="qualified"
            save(p/"STATUS.json",dict(controller=os.getpid(),created=psutil.Process().create_time(),
                state=state,heartbeat=time.time(),gear=2,cutoff=START,park=PARK,used=ledger["used"],
                held=ledger["held"],bytes=size,registered=256,finished=settled["primary"],
                excluded=settled["excluded"],registration=seal,ready_hours=hours,target=goal,
                deficit=max(0,goal-hours),next=[j["id"] for j in ready[:4]],stage="excluded" if pilot else "primary",
                live=[dict(id=a["job"]["id"],pid=a["pid"],created=a["created"]) for a in active.values()]))
            last=time.time()
        if not active:
            print(state,dict(settled),ledger["held"],flush=True)
            require(not ready and state in ("drained","qualified"),"unsettled or held work")
            return
        time.sleep(.5)


def main():
    native.priority()
    parser=argparse.ArgumentParser()
    actions=parser.add_mutually_exclusive_group(required=True)
    for name in ("qualify","plan","run"):
        actions.add_argument("--"+name,action="store_true")
    actions.add_argument("--child",type=Path)
    parser.add_argument("--token")
    args=parser.parse_args()
    if args.child:
        return child(args.child,args.token)
    home,bulk=native.paths()
    p=home/"anonymous"
    os.environ["V36_STOP"]=str(home/"STOP")
    if args.plan:
        reg,ledger,target=registration(home,p,bulk)
        require(read(p/"qualified.json")==qualification(reg,ledger),"qualification drift")
        live=[a for a in ledger["attempts"] if a["state"] in ("starting","live")]
        ready=inventory(reg,ledger,live,False)
        rates=estimates(reg,ledger)
        print(dict(gear=2,workers=hooks(home),eligible=len(ready),active=len(live),held=ledger["held"],
                   used=ledger["used"],free=shutil.disk_usage(target).free,first=[j["id"] for j in ready[:4]],
                   lower_hours=sum(rates[j["group"]][0] for j in ready)/3600,
                   upper_hours=sum(rates[j["group"]][1] for j in ready)/3600,cutoff=START))
        return
    with native.owner(home/"owner.lock"):
        if args.qualify:
            require(not (p/"qualified.json").exists(),"already qualified")
            if not (p/"registered.json").exists():
                prepare(home,p,bulk)
        reg,ledger,target=registration(home,p,bulk)
        supervise(home,p,reg,ledger,target,args.qualify)


if __name__=="__main__":
    main()
