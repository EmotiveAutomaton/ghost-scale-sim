"""This is a demonstration in a made world, not evidence about people."""
import argparse
from pathlib import Path
import os
import shutil
import subprocess
import sys
import time
from runners import run_v37 as q, repair_v37_g as repair
import psutil
import threadpoolctl
import numpy as np
from ghostscale.validation.soundingline.v37 import follow as p, follow_scores as scores
from ghostscale.validation.soundingline.v37.base import (
    CAVEAT, DOC, FLOOR, HOME, KEYS, OUT, PACKET, ROOT, archive, authorize,
    digest, encode, read, require, save, sha, utc)

LOCAL = HOME/"follow"
RESULTS = OUT/"continuation"
PLAN = OUT/"plans/CONTINUATION.json"
FINAL = {"verified","diagnose","INSTRUMENT FAILED","fault"}
DEPEND = {"D3":"D","B2":"B","A4":"A3","Frenew":"F","H48":"H","Emix":"Erepair"}
LONG = ("Erepair","Emix","Gtwo","G100","C100","Cfast","Cslow")


def sources():
    paths = set(q.pins("A"))
    for file in (ROOT/q.SCI).glob("*.py"):
        paths.add(file.relative_to(ROOT).as_posix())
    for name in ("__init__", "codec","world","common","protocol","e"):
        paths.add((q.SCI.parent/"v36"/(name+".py")).as_posix())
    for file in [DOC/f"{s}.md" for s in ("A_FOLLOW_PLAN","F_PLAN","H_PLAN","D_PLAN","B_PLAN",
                                         "E_DIAGNOSIS","G1_DIAGNOSIS","CONTINUATION")]+[
        OUT/f"{s}.json" for s in ("EXACT","C1_AUDIT","C2_AUDIT","CHECKED_ARCHIVES","C_PILOTS",
                                   "A1_PRIMARY","G1_AUDIT","G1_REPAIR","G2_REPAIR","E_RECOVERY",
                                   "plans/E","plans/C1","plans/G_REPAIR","plans/A1_r1")]:
        paths.add(file.relative_to(ROOT).as_posix())
    paths.update(("runners/continue_v37.py","runners/audit_v37.py","runners/repair_v37_g.py",
                  "runners/register_v37_c2.py","tests/test_v37_continuation.py"))
    return {x:sha(ROOT/x) for x in sorted(paths)}


def fixed(path,record):
    if path.exists():
        require(q.seal(record)==q.seal(read(path)), "immutable record changed "+path.name)
    else:
        save(path,record)


def register():
    authorize()
    require(not PLAN.exists() and not (LOCAL/"seal.json").exists(),"already registered")
    old=q.status(HOME)
    require(not old["active"] and not q.alive(old["controller"],old["created"]), "old dispatcher")
    require(read(OUT/"CHECKED_ARCHIVES.json")["A1"]["primary"]["sha"]==sha(OUT/"A1_PRIMARY.json")
            and read(OUT/"A1_PRIMARY.json")["outcome"]["gate"],"A1 qualification")
    require(all(v["replay"] for v in read(OUT/"EXACT.json")["result"]["checks"].values()),"exact")
    repair.binding()
    used=repair.previous_keys()
    last=set(map(int,read(repair.LOCAL/"keys.json")))
    require(used.isdisjoint(last),"prior keys")
    used.update(last)
    require(len(used)==432848,"seed coverage")
    pins=sources()
    start=time.process_time()
    plans={}
    for unit in p.UNITS:
        stages,keys=p.allocate(unit,used)
        plans[unit]=dict(stages=stages,keys=q.seal(keys),count=len(keys))
        fixed(LOCAL/unit/"keys.json",keys)
        print(unit,"keys",len(keys),flush=True)
    e_status=q.status(HOME/"waves/E")
    require(e_status["state"]=="diagnose" and e_status["audit"]==sha(HOME/"waves/E/audit.json"),
            "original E miss")
    spec=dict(caveat=CAVEAT,packet=PACKET,pins=pins,registered=utc(),plans=plans,
              prior=432848,total=len(used),original_e=e_status["audit"],
              roster_cpu=time.process_time()-start)
    token=q.seal(spec)
    cap=HOME/"capsules"/token
    for name,checksum in pins.items():
        dest=cap/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/name,dest)
        require(sha(dest)==checksum,"capsule")
    save(LOCAL/"spec.json",spec)
    save(PLAN,dict(spec,identity=token))
    save(LOCAL/"seal.json",dict(id=token))
    print(token,len(used),flush=True)


def binding():
    spec=read(LOCAL/"spec.json")
    token=read(LOCAL/"seal.json")["id"]
    q.check(spec,token,ROOT)
    q.check(spec,token,HOME/"capsules"/token)
    require(read(PLAN)==dict(spec,identity=token),"plan")
    return spec,token


def file(unit,stage="primary"):
    return RESULTS/unit/(stage+".json")


def dependency(unit):
    if unit=="Erepair":
        return OUT/"E_AUDIT.json"
    if unit.startswith("G"):
        return OUT/"G_REPAIR_AUDIT.json"
    if unit.startswith("C"):
        return OUT/"C2_AUDIT.json"
    if unit in DEPEND:
        return file(DEPEND[unit])
    return OUT/"A1_PRIMARY.json"


def admission(unit,spec):
    path=dependency(unit)
    require(path.is_file(),"dependency absent")
    prior=read(path)
    if unit=="Erepair":
        original=read(HOME/"waves/E/audit.json")
        require(sha(HOME/"waves/E/audit.json")==spec["original_e"] and
                prior["gates"]==original["gates"] and prior["receipts"]==original["receipts"]
                and prior["panels"]==190800 and not prior["gates"]["passed"],"E diagnosis")
    elif unit.startswith("G"):
        require(prior["stages"]["G2"]["sha"]==sha(OUT/"G2_REPAIR.json"),"G audit")
    elif unit in DEPEND:
        require(prior["state"]=="verified" and prior["unit"]==DEPEND[unit] and
                q.status(LOCAL/DEPEND[unit])["audit"]==sha(path),"predecessor")
    return sha(path)


def batches(unit,stage,i,n):
    step=20 if unit.startswith(("E","H","B2")) else 5 if unit in LONG or unit=="D3" else 1
    j=0
    while j<n:
        stop=1 if i==0 and j==0 and stage!="primary" else min(n,j+step)
        yield j,stop
        j=stop


def capacity():
    authorize()
    require(not (LOCAL/"STOP").exists() and shutil.disk_usage(archive()).free>FLOOR+2**30
            and shutil.disk_usage(LOCAL).free>FLOOR+2**30, "stop or storage")


def chunk(folder,unit,stage,idx,c,lo,hi,locks,keys,token):
    cpu,wall=time.process_time(),time.perf_counter()
    proc=psutil.Process()
    folder.mkdir(parents=True)
    save(folder/"identity.json",dict(id=token,cell=idx,start=lo,stop=hi,unit=unit,stage=stage,
                                     pid=proc.pid,created=proc.create_time(),started=utc()))
    try:
        for side in ("original","replay"):
            rows=[]
            for r in range(lo,hi):
                require(not (HOME/"STOP").exists() and not (LOCAL/"STOP").exists(),"operator stop")
                KEYS.clear()
                v=p.run(unit,stage,c,r,locks)
                require(KEYS==p.index(p.addresses(unit,stage,c,r)) and
                        all(keys.get(str(k))==digest(raw) for k,raw in KEYS.items()), "stream coverage")
                rows.append(dict(id=token,cell=idx,rep=r,result=v))
            q.freeze(folder/(side+".z"),rows)
        checksum=sha(folder/"original.z")
        require(checksum==sha(folder/"replay.z"),"replay")
        require(all(t["num_threads"]==1 for t in threadpoolctl.threadpool_info()) and
                os.environ["CUDA_VISIBLE_DEVICES"]=="-1" and
                (os.name!="nt" or proc.nice()==psutil.BELOW_NORMAL_PRIORITY_CLASS),"processor")
        save(folder/"complete.json",dict(id=token,cell=idx,start=lo,stop=hi,
            original=checksum,cpu=time.process_time()-cpu,elapsed=time.perf_counter()-wall,
            threads=1,device=False,ended=utc()))
    except BaseException as exc:
        save(folder/"failed.json",dict(error=str(exc),cpu=time.process_time()-cpu,ended=utc()))
        raise


def stage_run(spec,root_id,unit,stage,locks,prior,keys):
    cpu0=time.process_time()
    folder=LOCAL/unit
    plan=spec["plans"][unit]
    roster=plan["stages"][stage]
    header=dict(parent=root_id,unit=unit,stage=stage,prior=prior,locks=q.seal(locks),cells=q.seal(roster))
    token=q.seal(header)
    fixed(folder/stage/"admission.json",dict(header,id=token))
    dest=file(unit,stage)
    settlement=folder/stage/"settled.json"
    if settlement.exists():
        require(read(settlement)==dict(id=token,sha=sha(dest)),"settlement")
        return read(dest)
    bulk=archive()/"continuation"/unit/stage/token
    proc=psutil.Process()
    state=dict(unit=unit,stage=stage,id=token,started=utc(),pid=proc.pid,created=proc.create_time(),
               state="running",complete=0,total=sum(n for c,n in roster),cpu=0.,elapsed=0.,heartbeat=utc())
    save(folder/"STATUS.json",state)
    tables,receipts=[],[]
    fresh_cpu=0.
    for i,(c,n) in enumerate(roster):
        confirmed,raw=[],[]
        for lo,hi in batches(unit,stage,i,n):
            capacity()
            directory=bulk/f"{i:05d}-{lo:03d}"
            done=list(directory.glob("*/complete.json"))
            require(len(done)<=1 and not list(directory.glob("*/failed.json")),"attempt history")
            if done:
                attempt=done[0].parent
            else:
                require(not dest.exists(),"missing archived chunk")
                attempt=directory/f"try-{len(list(directory.glob('try-*'))):03d}"
                chunk(attempt,unit,stage,i,c,lo,hi,locks,keys,token)
            proof,rows=q.resolve(attempt,token,i,lo,hi)
            lease=read(attempt/"identity.json")
            require(all(lease[k]==proof[k] for k in ("cell","id","start","stop")) and
                    lease["unit"]==unit and lease["stage"]==stage,"identity")
            if not done:
                fresh_cpu+=proof["cpu"]
            for row in rows:
                verified=scores.verify(unit,stage,c,row["rep"],row["result"],locks)
                confirmed.append(verified)
                raw.append(row["result"])
            rec=dict(key=attempt.relative_to(bulk).as_posix(),sha=sha(attempt/"complete.json"))
            receipts.append(rec)
            state.update(complete=state["complete"]+len(rows),cpu=state["cpu"]+proof["cpu"],
                         elapsed=state["elapsed"]+proof["elapsed"],heartbeat=utc(),last=rec)
            if i==0 and lo==0:
                state["first"]=dict(elapsed=proof["elapsed"],cpu=proof["cpu"],count=hi,
                     projected_seconds=proof["elapsed"]/hi*state["total"],
                     projected_primary_seconds=proof["elapsed"]/hi*sum(k for cc,k in plan["stages"]["primary"]))
                print(unit,stage,state["first"],flush=True)
            save(folder/"STATUS.json",state)
        require(len(confirmed)==n,"count")
        KEYS.clear()
        result=scores.summarize(unit,stage,c,confirmed,raw)
        if unit.startswith("H"):
            require(KEYS==p.index(p.extras(unit,stage,c)) and
                    all(keys[str(k)]==digest(v) for k,v in KEYS.items()),"panel draws")
        fixed(folder/stage/"cells"/f"{i:05d}.json",result)
        tables.append((c,result))
    KEYS.clear()
    value=scores.outcome(unit,stage,tables)
    if unit in p.CROSSED:
        require(KEYS==p.index(p.extras(unit,stage,roster[0][0])) and
                all(keys[str(k)]==digest(v) for k,v in KEYS.items()),"crossed draws")
    if unit=="Frenew" and stage=="primary":
        original=read(file("F"))["outcome"]["tables"]
        require(all(c==c0 and np.allclose(r["expected"],r0["expected"],rtol=0,atol=1e-10)
                    for (c,r),(c0,r0) in zip(value["tables"],original,strict=True)), "timing effect")
    if unit=="B" and stage=="primary" and file("D").is_file():
        d=read(file("D"))
        if d["state"]=="verified":
            value["holm"]=scores.comparisons.holm(read(OUT/"A1_PRIMARY.json")["outcome"],d["outcome"],value)
    passed=stage=="screen" or value.get("gate",True)
    disposition="verified" if passed else ("INSTRUMENT FAILED" if unit=="Erepair" else "diagnose")
    q.check(spec,root_id,ROOT)
    data=dict(caveat=CAVEAT,packet=PACKET,**header,id=token,first=state["first"],
              cells_count=len(roster),complete=state["complete"],worker_cpu=state["cpu"],
              overhead_cpu=max(0.,time.process_time()-cpu0-fresh_cpu),elapsed=state["elapsed"],
              finished=utc(),state=disposition,receipts=receipts,outcome=value)
    if dest.exists():
        saved=read(dest)
        require(all(q.seal(saved[k])==q.seal(v) for k,v in data.items()
                    if k not in ("finished","overhead_cpu")),"prior result")
    else:
        save(dest,data)
    fixed(settlement,dict(id=token,sha=sha(dest)))
    save(folder/"STATUS.json",dict(state,state=disposition if stage=="primary" or not passed
                                    else "qualified",heartbeat=utc(),audit=sha(dest)))
    print(unit,stage,disposition,state["complete"],flush=True)
    return read(dest)


def worker(unit):
    path=LOCAL/unit
    with q.exclusive(path/"worker.lock"):
        spec,token=binding()
        keys=read(path/"keys.json")
        require(q.seal(keys)==spec["plans"][unit]["keys"],"address binding")
        prior=admission(unit,spec)
        locks={}
        if unit in p.SPEED:
            locks["C"]=read(OUT/"C_PILOTS.json")
            if unit=="C100":
                locks["moments"]=read(OUT/"plans/C1.json")["cells"][0][0]["moments"]
        if unit=="D3":
            locks["D"]={k:read(file("D",k))["outcome"] for k in ("cut","pilot")}
            for k in ("cut","pilot"):
                require(read(LOCAL/"D"/k/"settled.json")["sha"]==sha(file("D",k)),"D thresholds")
        for stage in p.stages(unit):
            saved=stage_run(spec,token,unit,stage,locks,prior,keys)
            if saved["state"]!="verified":
                return
            prior=sha(file(unit,stage))
            if stage in ("cut","moments") or unit=="D" and stage=="pilot":
                locks[stage]=saved["outcome"]
        last=read(file(unit))
        require(last["parent"]==token and last["state"]=="verified","incomplete")
        if q.status(path).get("audit")!=sha(file(unit)):
            save(path/"STATUS.json",dict(q.status(path),state="verified",audit=sha(file(unit)),
                                         stage="primary",heartbeat=utc()))


def ready(active,states,exists):
    """Dependents wait for the correct settlement, never for a date."""
    def available(k):
        return (k not in active and states.get(k) not in FINAL and
                (k not in DEPEND or states.get(DEPEND[k])=="verified") and exists(k))
    queue=[]
    if available("Erepair"):
        queue.append("Erepair")
    for sequence in (p.CORE,p.RESERVE):
        for k in sequence:
            if available(k):
                queue.append(k)
                return queue
            if k in active:
                return queue
            if states.get(k) not in FINAL:
                parent=DEPEND.get(k)
                if parent and states.get(parent) in FINAL:
                    continue
                if k in p.RESERVE:
                    continue
                return queue
    return queue


def audits():
    live=[]
    for proc in psutil.process_iter(["pid","name","cmdline"]):
        args=proc.info.get("cmdline") or []
        if "-m" in args and any(v in args for v in ("runners.check_v37_g","runners.audit_v37")):
            live.append(tuple(args[args.index("-m")+1:]))
    return set(live)


def dispatch():
    me=psutil.Process()
    active={}
    with q.exclusive(HOME/"owner.lock"), q.exclusive(HOME/"build.lock"):
        spec,token=binding()
        require(not any(q.eligible(k) for k in q.ORDER),"earlier wave ready")
        before=q.status(HOME)
        require(not before or not q.alive(before["controller"],before["created"]),"live controller")
        if not (LOCAL/"opening.json").exists():
            save(LOCAL/"opening.json",before)
        for k in p.UNITS:
            v=q.status(LOCAL/k)
            require(not v or not v.get("pid") or not q.alive(v["pid"],v["created"]), "existing worker")
        save(HOME/"STATUS.json",dict(controller=me.pid,created=me.create_time(),heartbeat=utc(),active={},state="starting"))
        while True:
            for k,child in list(active.items()):
                if child.poll() is not None:
                    path=LOCAL/k
                    state=q.status(path)
                    if child.returncode or state.get("state") not in FINAL:
                        save(path/"STATUS.json",dict(state,unit=k,state="fault",code=child.returncode,heartbeat=utc()))
                    del active[k]
            states={k:q.status(LOCAL/k).get("state","pending") for k in p.UNITS}
            work=ready(active,states,lambda k:dependency(k).is_file())
            ctrl=read(HOME/"control.json")
            require(ctrl["threads"]==1 and not ctrl["gpu"] and 1<=ctrl["workers"]<=4,"resource policy")
            reads=audits()
            # The initial archive readers are part of the local allocation.
            slots=max(0,min(2,ctrl["workers"])-len(reads))
            if reads and slots<1 and ctrl["workers"]>=3:
                from runners.fit_v37_a import free_capacity
                if free_capacity()["free"]>=2:
                    slots=1
            stopped=(HOME/"STOP").exists() or (LOCAL/"STOP").exists()
            while work and not stopped and len(active)<slots:
                capacity()
                k=work.pop(0)
                with (LOCAL/k/"worker.log").open("ab") as log:
                    active[k]=subprocess.Popen([sys.executable,"-B","-m","runners.continue_v37","--unit",k],
                        cwd=ROOT,stdout=log,stderr=log,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
            running=bool(active or (not stopped and (work or reads)))
            state=dict(controller=me.pid,created=me.create_time(),registration=token,heartbeat=utc(),
                       workers=slots,active={k:v.pid for k,v in active.items()},ready=work,
                       states=states,readers=sorted(reads),state="running" if running else "settled or held")
            save(LOCAL/"STATUS.json",state)
            save(HOME/"STATUS.json",state)
            if not running:
                break
            time.sleep(6)


def main():
    cli=argparse.ArgumentParser()
    cmd=cli.add_mutually_exclusive_group(required=True)
    cmd.add_argument("--register",action="store_true")
    cmd.add_argument("--run",action="store_true")
    cmd.add_argument("--plan",action="store_true")
    cmd.add_argument("--unit",choices=p.UNITS)
    args=cli.parse_args()
    LOCAL.mkdir(parents=True,exist_ok=True)
    capacity()
    if args.register:
        with q.exclusive(HOME/"registration.lock"):
            register()
    elif args.plan:
        spec,token=binding()
        print(token,spec["total"],audits(),q.status(HOME),flush=True)
    elif args.unit:
        owner=q.status(HOME)
        require(q.alive(owner["controller"],owner["created"]) and
                owner["controller"] in [v.pid for v in psutil.Process().parents()], "owner required")
        worker(args.unit)
    else:
        dispatch()


if __name__=="__main__":
    main()
