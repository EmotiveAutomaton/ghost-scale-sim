"""One independent V36 precision extension with the original frozen worker."""
import argparse
from collections import Counter
import json
import os
import shutil
import sqlite3
import time
import zlib

import psutil

from ghostscale.validation.soundingline.v36.protocol import (
    PACKET,START,PARK,FLOOR,LIMIT,BUDGET,TRANSFERS,admit,digest,encode,read,save,sha)
from runners import run_v36 as native

BASE=native.BASE
RESULT=BASE/"results/v36"
PARENT="6bf960ad4ac79b51b7d33db1cb9629ec0e47dc12"
ORDER="BFGI"
VARIANT="precision1"
REVIEW=1797742020   # 04:47 UTC, a conservative lower bound on review start
SHIFT=1797742683    # shared control changed to Gear 2
MARGINS={"B":.02,"C":.02,"E":.005,"F":.02,"G":1.,"H":.02,"I":.005}


def require(ok,message):
    if not ok:
        raise ValueError(message)


def eligibility():
    assessed={}
    for f in "ABCDEFGHI":
        src=RESULT/(f+"_CELLS.json")
        outcomes=read(src)["core-primary"]["summary"]
        tests={}
        for t in TRANSFERS:
            s=outcomes[t]
            m=MARGINS[f] if f in MARGINS else .02*s["rival"]
            lo,hi=s["simultaneous95"]
            require(m>0 and s["fits"]==16 and s["paired"]==12800,"missing primary")
            tests[t]=dict(margin=m,simultaneous95=[lo,hi],crosses=lo<=m<=hi)
        assessed[f]=dict(sha256=sha(src),tests=tests,eligible=any(z["crosses"] for z in tests.values()))
    require("".join(f for f,v in assessed.items() if v["eligible"])==ORDER,"different precision roster")
    return assessed


def roster(binding):
    """Run the three excluded measurements inside one pilot job per family."""
    for phase,count,blocks,n in (("pilot",1,1,40),("primary",32,16,50)):
        for seed in range(count):
            for f in ORDER:
                yield dict(id=f"{f}-{VARIANT}-{phase}-{seed:02d}",version="V36",packet=PACKET,
                           family=f,variant=VARIANT,stage=phase,rep=seed,blocks=blocks,n=n,
                           transfers=list(TRANSFERS),design=binding["sources"][f],
                           registration=digest(encode(binding)),grid=native.grid_hash_cached())


def seed_preview(home):
    db=sqlite3.connect((home/"late/ledger.sqlite").as_uri()+"?mode=ro",uri=True)
    try:
        prior=dict(db.execute("SELECT id,key FROM streams"))
    finally:
        db.close()
    planned={}
    for text in prior.values():
        if ":core" not in text:
            continue
        key=json.loads(text)
        if key[1] not in tuple(ORDER) or key[2] not in (
                "primary:core","pilot:core-excluded0","pilot:core-excluded1","pilot:core-excluded2"):
            continue
        # A superset also reserves the unused second half of the block indices.
        numbers=[key[5],key[5]+16] if key[2]=="primary:core" else [key[5]]
        key[2]=key[2].replace(":core",":"+VARIANT)
        for i in numbers:
            s=encode(key[:5]+[i])
            number=zlib.crc32(s)
            require(number not in prior and planned.setdefault(str(number),s.decode())==s.decode(),
                    "stream collision")
    require(len(planned)==11194,"incomplete stream inventory")
    return planned


def check_share(home):
    c=read(home/"control.json")
    require(c["owner"]=="G" and c["priority"]=="BelowNormal" and c["numerical_threads"]==1
            and c["requested_gear"]==2 and not c["gpu"],"changed control")
    require(native.check_clock(home)["open"],"clock")
    return native.workers(home,2)


def history(home):
    for f,n in (("STATUS.json",357),("RESERVE_STATUS.json",1536),("late/STATUS.json",720)):
        s=read(home/f)
        require(s["state"]=="drained" and s["finished"]==n and not s["held"],"prior queue")
    index=read(RESULT/"second-reserve/INDEX.json")
    require(index["token"]==s["token"] and index["registered"]==720 and
            index["receipt_sha"]==sha(RESULT/"second-reserve/RECEIPTS.json"),"unverified prior")
    require(read(home/"checked.json")["packet"]==PACKET,"opening controls")
    return s


def bind(home):
    opens=native.loads(home)
    sources=read(home/"armed.json")
    estimate={}
    for f in ORDER:
        require(digest(encode(native.inputs(f)))==sources[f],"opening source drift")
        native.audit(home/"capsules"/sources[f],sources[f])
        original=[a for a in opens["finished"].values() if a["job"]["family"]==f
                  and a["job"]["stage"]=="primary" and a["job"]["variant"]=="core"]
        require(len(original)==16,"missing timing references")
        estimate[f]=dict(minimum=min(a["wall"] for a in original),
                         maximum=max(a["wall"] for a in original),bytes=max(a["bytes"] for a in original))
    return dict(parent=PARENT,packet=PACKET,design=sha(BASE/native.DOC/"PRECISION.md"),
                dispatcher=sha(BASE/"runners/precision_v36.py"),previous=sha(RESULT/"second-reserve/INDEX.json"),
                sources={f:sources[f] for f in ORDER},variant=VARIANT,prior_times=estimate,
                criteria=eligibility(),cutoff=START,park=PARK,gear=2,cap=2)


def create(home,p,bulk):
    require(check_share(home)>0 and not (p/"STOP").exists(),"no slot")
    prior=history(home)
    require(not (p/"ledger.json").exists() and not (p/"registered.json").exists(),"already bound")
    binding=bind(home)
    seeds=seed_preview(home)
    plan=list(roster(binding))
    require(len({j["id"] for j in plan})==len(plan)==132,"roster")
    estimate=sum(35*2*v["bytes"] for v in binding["prior_times"].values())
    require(prior["bytes"]+estimate+256*2**20<LIMIT and shutil.disk_usage(bulk).free>FLOOR+LIMIT
            and shutil.disk_usage(home).free>FLOOR,"space")
    for f in ORDER:
        require(native.capsule(p,f)==binding["sources"][f],"capsule copy")
    target=bulk/"precision"/digest(encode(binding))
    require(not target.exists(),"occupied evidence path")
    target.mkdir(parents=True)
    ledger=native.loads(p)
    now=time.time()
    ledger.update(setup=now-SHIFT,used=dict(science=prior["used"]["science"]+now-SHIFT,
                  protected=prior["used"]["protected"]+SHIFT-REVIEW),registrations=binding["sources"])
    record=dict(binding=binding,jobs=plan,seed_digest=digest(encode(seeds)),created=now,
                prior_bytes=prior["bytes"],prior_used=prior["used"],initial_used=ledger["used"].copy(),
                estimated_bytes=estimate)
    save(p/"seeds.json",seeds)
    save(p/"ledger.json",ledger)
    save(p/"registered.json",record)
    save(p/"seal.json",dict(registration=digest(encode(record))))
    return record


def validate_roster(reg,ledger):
    alljobs={j["id"]:j for j in reg["jobs"]}
    require(reg["jobs"]==list(roster(reg["binding"])) and len(alljobs)==132,"job drift")
    require(ledger["registrations"]==reg["binding"]["sources"],"source set")
    seen=set()
    for a in ledger["attempts"]:
        name=a["job"]["id"]
        require(name in alljobs and a["job"]==alljobs[name] and a["identity"]==digest(encode(a["job"])),
                "unknown attempt")
        require(name not in seen,"duplicate after success")
        if a["state"]=="verified":
            require(ledger["finished"][name]["receipt_sha"]==a["receipt_sha"],"changed receipt")
            seen.add(name)
    require(seen==set(ledger["finished"]),"completion mismatch")
    active=[a["job"]["id"] for a in ledger["attempts"] if a["state"] in ("starting","live")]
    require(len(set(active))==len(active) and not seen.intersection(active),"overlapping attempts")


def registration(home,p,bulk,deep=False):
    prior=history(home)
    reg=read(p/"registered.json")
    require(read(p/"seal.json")==dict(registration=digest(encode(reg))) and reg["binding"]==bind(home)
            and reg["prior_used"]==prior["used"] and reg["prior_bytes"]==prior["bytes"],"registration drift")
    for token in reg["binding"]["sources"].values():
        native.audit(p/"capsules"/token,token)
    require(digest(encode(read(p/"seeds.json")))==reg["seed_digest"],"stream drift")
    ledger=native.loads(p)
    validate_roster(reg,ledger)
    target=bulk/"precision"/digest(encode(reg["binding"]))
    require(target.is_dir(),"missing evidence")
    if deep:
        checked=sum(1 for _ in native.records(ledger,target,deep=True))
        require(checked==sum(3 if a["job"]["stage"]=="pilot" else 1
                             for a in ledger["finished"].values()),"replay coverage")
    return reg,ledger,target


def tasks(plan,ledger,active,pilot):
    busy={a["job"]["id"] for a in active}
    return [j for j in plan if (j["stage"]=="pilot")==pilot and j["id"] not in busy
            and j["id"] not in ledger["finished"] and j["family"] not in ledger["held"]]


def bounds(reg,ledger,j):
    ref=reg["binding"]["prior_times"][j["family"]]
    if j["stage"]=="pilot":
        return 0.,max(120.,ref["maximum"]*3)
    done=[a["wall"] for a in ledger["finished"].values() if a["job"]["stage"]=="primary"
          and a["job"]["family"]==j["family"]]
    return min(done or [ref["minimum"]]),1.25*max(done+[ref["maximum"]])+5.


def account(reg,ledger):
    return reg["prior_bytes"]+sum(a.get("bytes",0) for a in ledger["attempts"])


def verify_pilots(p,reg,ledger):
    rows={}
    for j in reg["jobs"][:4]:
        a=ledger["finished"][j["id"]]
        require(len(a["measurements"])==3 and a["pools"] and set(a["pools"])=={1},"pilot pools")
        require(all(m["n"]==80 and m["identical"] and m["device_seconds"]==0 for m in a["measurements"]),
                "pilot coverage")
        rows[j["family"]]=dict(receipt=a["receipt_sha"],measurements=a["measurements"])
    require(digest(encode(read(p/"seeds.json")))==reg["seed_digest"],"unregistered stream")
    return dict(registration=digest(encode(reg)),pilots=rows,primary_jobs=128,excluded=12)


def preflight(home,p,reg,ledger):
    require(read(p/"qualified.json")==verify_pilots(p,reg,ledger),"qualification drift")
    require(check_share(home)>0 and not (p/"STOP").exists(),"no slot")
    require(all(ledger["used"][k]<BUDGET[k] for k in BUDGET),"budget")


def supervise(home,p,target,reg,ledger,pilot):
    native.recover(p,target,ledger)
    validate_roster(reg,ledger)
    require(digest(encode(read(p/"seeds.json")))==reg["seed_digest"],"changed seed inventory")
    if not pilot:
        preflight(home,p,reg,ledger)
        if "primary_start" not in ledger:
            ledger["primary_start"]=time.time()
            ledger["used"]["science"]+=max(0.,ledger["primary_start"]-read(p/"pilots_complete.json")["at"])
            save(p/"ledger.json",ledger)
    active={}
    last=0.
    while True:
        for proc in list(active):
            code=proc.poll()
            if code is None:
                continue
            a=active.pop(proc)
            native.settle(p,target,ledger,a,code)
            last=0.
        if (home/"STOP").exists() and not (p/"STOP").exists():
            save(p/"STOP",dict(reason="inherited stop"))
        reason="drained" if not ledger["held"] else "holds"
        try:
            slots=0 if (p/"STOP").exists() else check_share(home)
            if slots==0:
                reason="stopped"
            if last==0 and digest(encode(read(p/"seeds.json")))!=reg["seed_digest"]:
                raise ValueError("new stream outside registration")
            while len(active)<slots:
                options=tasks(reg["jobs"],ledger,active.values(),pilot)
                if not options:
                    break
                j=options[0]
                require(sum(a["job"]["id"]==j["id"] for a in ledger["attempts"])<3,"retry limit")
                _,upper=bounds(reg,ledger,j)
                charge=dict(science=upper+sum(a["reserved"] for a in active.values()),protected=30*(len(active)+1))
                require(shutil.disk_usage(home).free>FLOOR and native.workers(home,2)>len(active),"slot or space")
                admit(time.time(),ledger["used"],charge,shutil.disk_usage(target).free,account(reg,ledger),slots)
                proc,a=native.start(p,target,ledger,j,upper)
                active[proc]=a
                last=0.
        except (ValueError,OSError) as exc:
            reason=str(exc)
        now=time.time()
        if now-last>=20 or not active:
            ready=tasks(reg["jobs"],ledger,active.values(),pilot)
            hours=sum(bounds(reg,ledger,j)[0] for j in ready)/3600
            goal=min(max(0,(START-now)/3600)*3*native.workers(home,2),(BUDGET["science"]-ledger["used"]["science"])/3600)
            settled=Counter(v["job"]["stage"] for v in ledger["finished"].values())
            state="running" if active else reason
            if pilot and not active and not ready and not ledger["held"] and reason=="drained":
                require(settled["pilot"]==4,"incomplete qualification")
                save(p/"qualified.json",verify_pilots(p,reg,ledger))
                if not (p/"pilots_complete.json").exists():
                    save(p/"pilots_complete.json",dict(at=now))
                state="qualified"
            save(p/"STATUS.json",dict(controller=os.getpid(),created=psutil.Process().create_time(),
                state=state,heartbeat=now,gear=2,cutoff=START,park=PARK,used=ledger["used"],
                held=ledger["held"],ready_hours=hours,target=goal,deficit=max(0,goal-hours),
                bytes=account(reg,ledger),live=[dict(id=a["job"]["id"],pid=a["pid"],created=a["created"])
                    for a in active.values()],registered=128,finished=settled["primary"],pilots=settled["pilot"],
                next=[j["id"] for j in ready[:4]],registration=digest(encode(reg))))
            last=now
        if not active:
            print(state,dict(settled),ledger["held"],flush=True)
            if ready or ledger["held"] or state not in ("qualified","drained"):
                raise RuntimeError("queue ended with unsettled work")
            return
        time.sleep(.5)


def main():
    native.priority()
    parser=argparse.ArgumentParser()
    actions=parser.add_mutually_exclusive_group(required=True)
    for arg in ("qualify","plan","run"):
        actions.add_argument("--"+arg,action="store_true")
    args=parser.parse_args()
    home,bulk=native.paths()
    p=home/"precision"
    if args.plan:
        reg,ledger,target=registration(home,p,bulk,deep=True)
        preflight(home,p,reg,ledger)
        active=[a for a in ledger["attempts"] if a["state"] in ("starting","live")]
        ready=tasks(reg["jobs"],ledger,active,False)
        print(dict(ready=len(ready),live=len(active),held=ledger["held"],gear=2,workers=check_share(home),
                   free=shutil.disk_usage(target).free,bytes=account(reg,ledger),used=ledger["used"],
                   minimum_hours=sum(bounds(reg,ledger,j)[0] for j in ready)/3600,
                   first=[j["id"] for j in ready[:4]],cutoff=START))
        return
    with native.owner(home/"owner.lock"):
        if args.qualify:
            require(not (p/"qualified.json").exists(),"already qualified")
            if not (p/"registered.json").exists():
                create(home,p,bulk)
        reg,ledger,target=registration(home,p,bulk,deep=True)
        supervise(home,p,target,reg,ledger,args.qualify)


if __name__=="__main__":
    main()
