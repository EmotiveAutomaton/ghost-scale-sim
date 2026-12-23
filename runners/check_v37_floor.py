"""This is a demonstration in a made world, not evidence about people."""
import os
import shutil
import time
from runners import continue_v37 as m, run_v37 as q, repair_v37_g as repair
from runners.fit_v37_a import free_capacity
from ghostscale.validation.soundingline.v37 import floor, follow
from ghostscale.validation.soundingline.v37.base import (
    HOME,OUT,ROOT,DOC,KEYS,CAVEAT,PACKET,read,save,require,digest,sha,archive,authorize,utc)
import threadpoolctl
import psutil

WORK=HOME/"floor-check"
PLAN=OUT/"plans/G_FLOOR.json"
STAGES={"pilot":40,"primary":200}


def address(stage,cell,i):
    return follow.index([("G","g-floor-"+stage,cell,kind,i) for kind in ("diary","resample")])


def register():
    spec,identity=m.binding()
    old=repair.previous_keys()
    for path in [repair.LOCAL]+[m.LOCAL/unit for unit in follow.UNITS]:
        keys=read(path/"keys.json")
        if path!=repair.LOCAL:
            require(q.seal(keys)==spec["plans"][path.name]["keys"],"continuation address book")
        else:
            require(q.seal(keys)==read(path/"spec.json")["keys"],"repair address book")
        more=set(map(int,keys))
        require(old.isdisjoint(more),"earlier keys")
        old.update(more)
    require(len(old)==spec["total"] and read(OUT/"G_REPAIR_AUDIT.json")["stages"]["G1"]["sha"]==
            sha(OUT/"G1_REPAIR.json"),"prior")
    ns=0
    while True:
        cell=dict(floor.CELL,namespace=ns,design="paired-floor")
        fresh={k:digest(v) for s,n in STAGES.items() for i in range(n)
               for k,v in address(s,cell,i).items()}
        if len(fresh)==480 and old.isdisjoint(fresh):
            break
        ns+=1
    pins=q.pins("G")
    for item in (DOC/"G_FLOOR_PLAN.md",ROOT/q.SCI/"floor.py",ROOT/"runners/check_v37_floor.py",
                 ROOT/"tests/test_v37_floor.py",OUT/"G_REPAIR_AUDIT.json",m.PLAN):
        pins[item.relative_to(ROOT).as_posix()]=sha(item)
    setup=dict(caveat=CAVEAT,packet=PACKET,cell=cell,stages=STAGES,parent=identity,
               prior=len(old),keys={str(k):v for k,v in fresh.items()},pins=pins,registered=utc())
    token=q.seal(setup)
    for name,value in pins.items():
        dest=HOME/"capsules"/token/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/name,dest)
        require(sha(dest)==value,"source")
    m.fixed(PLAN,dict(setup,identity=token))
    print("registered",token,flush=True)


def permit():
    while True:
        m.capacity()
        ctrl=read(HOME/"control.json")
        current=q.status(HOME)
        require(not ctrl["gpu"] and ctrl["threads"]==1,"processor")
        busy=len(current.get("active",{}))+len(m.audits())
        if busy<min(2,ctrl["workers"]):
            return
        if busy<min(4,ctrl["workers"]) and free_capacity()["free"]>=1.5:
            return
        time.sleep(10)


def check(plan,token,stage,prior):
    folder=archive()/"G-floor"/token/stage
    cell=plan["cell"]
    final=OUT/("G_FLOOR_"+stage.upper()+".json")
    head=dict(id=token,stage=stage,n=STAGES[stage],prior=prior)
    if final.exists():
        require(read(final)["admission"]==head and
                read(WORK/(stage+".json"))["sha"]==sha(final),"settlement")
        return sha(final)
    m.fixed(WORK/stage/"admission.json",head)
    ledger,rows=[],[]
    cpu=elapsed=0.
    proc=psutil.Process()
    t0=time.process_time()
    fresh=0.
    start=0
    while start<STAGES[stage]:
        permit()
        stop=min(STAGES[stage],start+(1 if start==0 else 10))
        where=folder/f"{start:04d}"
        completed=list(where.glob("*/complete.json"))
        require(len(completed)<=1,"duplicates")
        if not completed:
            dest=where/f"try-{len(list(where.glob('try-*'))):03d}"
            dest.mkdir(parents=True)
            save(dest/"identity.json",dict(admission=head,pid=proc.pid,created=proc.create_time(),
                                           start=start,stop=stop,started=utc()))
            tick,wall=time.process_time(),time.perf_counter()
            for side in ("original","replay"):
                samples=[]
                for i in range(start,stop):
                    KEYS.clear()
                    value=floor.panel(cell,"g-floor-"+stage,i)
                    require(KEYS==address(stage,cell,i) and
                            all(plan["keys"][str(k)]==digest(v) for k,v in KEYS.items()),"streams")
                    samples.append(dict(id=token,rep=i,cell=0,result=value))
                q.freeze(dest/(side+".z"),samples)
            h=sha(dest/"original.z")
            require(h==sha(dest/"replay.z") and os.environ["CUDA_VISIBLE_DEVICES"]=="-1" and
                    all(x["num_threads"]==1 for x in threadpoolctl.threadpool_info()) and
                    (os.name!="nt" or proc.nice()==psutil.BELOW_NORMAL_PRIORITY_CLASS),"pair")
            charge=time.process_time()-tick
            fresh+=charge
            save(dest/"complete.json",dict(id=token,cell=0,original=h,cpu=charge,start=start,stop=stop,
                 elapsed=time.perf_counter()-wall,threads=1,device=False,ended=utc()))
        else:
            dest=completed[0].parent
        proof,chunk=q.resolve(dest,token,0,start,stop)
        require(read(dest/"identity.json")["admission"]==head,"admission")
        cpu+=proof["cpu"]
        elapsed+=proof["elapsed"]
        rows.extend(v["result"] for v in chunk)
        ledger.append(dict(key=dest.relative_to(folder).as_posix(),sha=sha(dest/"complete.json")))
        if start==0:
            first=proof["elapsed"]
            print(stage,"one pair",first,"seconds, projection",first*STAGES[stage],flush=True)
        start=stop
        save(WORK/"STATUS.json",dict(id=token,pid=proc.pid,created=proc.create_time(),stage=stage,
             complete=start,total=STAGES[stage],cpu=cpu,elapsed=elapsed,heartbeat=utc()))
    require(len(rows)==STAGES[stage],"denominator")
    result=floor.summary(rows)
    q.check(plan,token,ROOT)
    save(final,dict(caveat=CAVEAT,packet=PACKET,admission=head,cpu=cpu,
        audit_cpu=time.process_time()-t0-fresh,elapsed=elapsed,first=first,receipts=ledger,
        outcome=result,verified=utc()))
    save(WORK/(stage+".json"),dict(sha=sha(final)))
    print(stage,len(rows),result["gate"],flush=True)
    return sha(final)


if __name__=="__main__":
    with q.exclusive(WORK/"worker.lock"):
        authorize()
        permit()
        if not PLAN.exists():
            with q.exclusive(HOME/"registration.lock"):
                register()
        plan=read(PLAN)
        token=plan.pop("identity")
        q.check(plan,token,ROOT)
        q.check(plan,token,HOME/"capsules"/token)
        prior=sha(OUT/"G_REPAIR_AUDIT.json")
        for stage in STAGES:
            prior=check(plan,token,stage,prior)
