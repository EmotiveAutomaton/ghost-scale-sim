"""This is a demonstration in a made world, not evidence about people."""
import os
import shutil
import time
import psutil
import threadpoolctl
import numpy as np
from runners import continue_v37 as m, run_v37 as q, check_v37_floor as gf, repair_v37_g as earlier
from runners.resume_v37 import stable
from ghostscale.validation.soundingline.v37 import a2_repair as a2, follow as p
from ghostscale.validation.soundingline.v37.base import (
    ROOT, DOC, OUT, HOME, KEYS, CAVEAT, PACKET, archive, authorize, read, sha, digest, utc, require)

PLAN=OUT/"plans/A2_REPAIR.json"
WORK=HOME/"A2-repair"
AUDIT=OUT/"A2_FOLLOW_AUDIT.json"


def register():
    spec,token=m.binding()
    prior=read(AUDIT)
    first=read(m.file("A2"))
    require(prior["registration"]==token and prior["stages"]["primary"]["sha"]==sha(m.file("A2"))
            and first["state"]=="diagnose" and not first["outcome"]["gate"],"first miss")
    used=earlier.previous_keys()
    for path in [earlier.LOCAL]+[m.LOCAL/unit for unit in p.UNITS]:
        keys=read(path/"keys.json")
        ref=read(path/"spec.json")["keys"] if path==earlier.LOCAL else spec["plans"][path.name]["keys"]
        require(q.seal(keys)==ref and used.isdisjoint(map(int,keys)),"earlier streams")
        used.update(map(int,keys))
    extra=read(gf.PLAN)
    gf_token=extra.pop("identity")
    q.check(extra,gf_token,ROOT)
    require(extra["prior"]==len(used)==spec["total"] and used.isdisjoint(map(int,extra["keys"])),"floor")
    used.update(map(int,extra["keys"]))
    initial=len(used)
    stages,keys=p.allocate("A2",used)
    require(len(used)==initial+len(keys),"overlap")
    pins=spec["pins"].copy()
    for path in (PLAN.parent/"CONTINUATION.json",gf.PLAN,AUDIT,m.file("A2"),DOC/"A2_DIAGNOSIS.md",
                 ROOT/q.SCI/"a2_repair.py",ROOT/"tests/test_v37_a2_repair.py",
                 ROOT/"runners/check_v37_floor.py",ROOT/"runners/repair_v37_a2.py",
                 ROOT/"runners/resume_v37.py",ROOT/"runners/fit_v37_a.py"):
        pins[path.relative_to(ROOT).as_posix()]=sha(path)
    setup=dict(caveat=CAVEAT,packet=PACKET,stages=stages,keys=keys,parent=token,prior=initial,
               pins=pins,registered=utc(),repeats=a2.REPEATS)
    identity=q.seal(setup)
    for name,checksum in pins.items():
        dest=HOME/"capsules"/identity/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/name,dest)
        require(sha(dest)==checksum,"capsule")
    m.fixed(PLAN,dict(setup,identity=identity))
    print("registered",identity,len(keys),flush=True)


def checkpoint(plan,token,stage,i,cell,r,header):
    folder=archive()/"A2-repair"/token/stage
    base=folder/f"{i:02d}-{r:03d}"
    done=list(base.glob("*/complete.json"))
    require(len(done)<=1 and not list(base.glob("*/failed.json")),"attempts")
    if done:
        target=done[0].parent
    else:
        target=base/f"try-{len(list(base.glob('try-*'))):03d}"
        target.mkdir(parents=True)
        proc=psutil.Process()
        stable(target/"identity.json",dict(admission=header,cell=i,fit=r,pid=proc.pid,
                                          created=proc.create_time(),started=utc()))
        cpu,tick=time.process_time(),time.perf_counter()
        try:
            for side in ("original","replay"):
                m.capacity()
                KEYS.clear()
                data=a2.fit(stage,cell,r)
                require(KEYS==p.index(p.addresses("A2",stage,cell,r)) and
                        all(plan["keys"][str(k)]==digest(v) for k,v in KEYS.items()),"addresses")
                q.freeze(target/(side+".z"),[dict(id=token,cell=i,rep=r,result=data)])
            checksum=sha(target/"original.z")
            require(checksum==sha(target/"replay.z") and os.environ["CUDA_VISIBLE_DEVICES"]=="-1"
                    and (os.name!="nt" or proc.nice()==psutil.BELOW_NORMAL_PRIORITY_CLASS)
                    and all(t["num_threads"]==1 for t in threadpoolctl.threadpool_info()),"pair")
            stable(target/"complete.json",dict(id=token,cell=i,start=r,stop=r+1,threads=1,device=False,
                   cpu=time.process_time()-cpu,elapsed=time.perf_counter()-tick,original=checksum,ended=utc()))
        except BaseException as exc:
            stable(target/"failed.json",dict(error=str(exc),cpu=time.process_time()-cpu,ended=utc()))
            raise
    proof,pair=q.resolve(target,token,i,r,r+1)
    lease=read(target/"identity.json")
    require(lease["admission"]==header and lease["cell"]==i and lease["fit"]==r,"lease")
    regular,fixed=a2.reduce(stage,cell,pair[0]["result"])
    item=dict(key=target.relative_to(folder).as_posix(),sha=sha(target/"complete.json"))
    return proof,regular,fixed,item,not done


def stage_run(plan,token,stage,prior):
    start=time.process_time()
    roster=plan["stages"][stage]
    dest=OUT/("A2_REPAIR_"+stage.upper()+".json")
    state=WORK/stage
    header=dict(id=token,stage=stage,prior=prior,roster=q.seal(roster))
    m.fixed(state/"admission.json",header)
    if dest.is_file():
        require(read(dest)["admission"]==header and read(state/"settled.json")["sha"]==sha(dest),
                "settled identity")
        return sha(dest)
    grid=[]
    receipts=[]
    total=sum(n for _,n in roster)
    me=psutil.Process()
    cpu=elapsed=fresh=0.
    for i,(c,n) in enumerate(roster):
        values=[]
        for r in range(n):
            gf.permit()
            proof,regular,fixed,rec,new=checkpoint(plan,token,stage,i,c,r,header)
            receipts.append(rec)
            values.append((regular,fixed))
            cpu+=proof["cpu"]
            elapsed+=proof["elapsed"]
            if new:
                fresh+=proof["cpu"]
            if len(receipts)==1:
                first=proof["elapsed"]
                print(stage,"first",first,"projected seconds",first*total,flush=True)
            stable(WORK/"STATUS.json",dict(id=token,pid=me.pid,created=me.create_time(),stage=stage,
                   complete=len(receipts),total=total,cpu=cpu,elapsed=elapsed,heartbeat=utc()))
        def collate(j):
            return {key:np.stack([row[j][key] for row in values]) for key in values[0][j]}
        grid.append((c,collate(0),collate(1)))
        m.fixed(state/f"{i:02d}.json",grid[-1])
    require(total==len(receipts),"count")
    KEYS.clear()
    result=a2.outcome(stage,grid)
    require(KEYS==p.index(p.extras("A2",stage,roster[0][0])) and
            all(plan["keys"][str(k)]==digest(v) for k,v in KEYS.items()),"bootstrap")
    status="INSTRUMENT FAILED" if stage=="primary" and not result["gate"] else "verified"
    q.check(plan,token,ROOT)
    stable(dest,dict(caveat=CAVEAT,packet=PACKET,admission=header,receipts=receipts,first=first,
        complete=total,cpu=cpu,elapsed=elapsed,overhead_cpu=time.process_time()-start-fresh,
        state=status,outcome=result,finished=utc()))
    m.fixed(state/"settled.json",dict(sha=sha(dest)))
    print(stage,total,status,flush=True)
    return sha(dest)


if __name__=="__main__":
    with q.exclusive(HOME/"inspection.lock"),q.exclusive(WORK/"worker.lock"):
        authorize()
        gf.permit()
        if not PLAN.exists():
            with q.exclusive(HOME/"registration.lock"):
                register()
        plan=read(PLAN)
        token=plan.pop("identity")
        q.check(plan,token,ROOT)
        q.check(plan,token,HOME/"capsules"/token)
        prior=sha(AUDIT)
        for stage in p.stages("A2"):
            prior=stage_run(plan,token,stage,prior)
        stable(WORK/"finish.json",dict(id=token,sha=prior,ended=utc()))
