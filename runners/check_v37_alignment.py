"""This is a demonstration in a made world, not evidence about people."""
import os
import shutil
import time
import numpy as np
import psutil
import threadpoolctl
from runners import continue_v37 as m, run_v37 as q, check_v37_floor as gf
from runners import repair_v37_a2 as repair, repair_v37_g as earlier
from runners.resume_v37 import stable
from ghostscale.validation.soundingline.v37 import alignment as study, follow as p, a
from ghostscale.validation.soundingline.v37.base import (
    DOC, ROOT, OUT, HOME, CAVEAT, PACKET, TRANSFERS, KEYS, archive, read, require, sha, utc, digest)

PLAN=OUT/"plans/A3_ALIGNMENT.json"
WORK=HOME/"A3-alignment"
AUDIT=OUT/"A3_FOLLOW_AUDIT.json"


def register():
    spec,parent=m.binding()
    receipt=read(AUDIT)
    require(parent==receipt["registration"] and receipt["stages"]["primary"]["sha"]==sha(m.file("A3"))
            and receipt["stages"]["primary"]["state"]=="verified","A3 admission")
    old=earlier.previous_keys()
    for path in [earlier.LOCAL]+[m.LOCAL/k for k in p.UNITS]:
        keys=read(path/"keys.json")
        expected=read(path/"spec.json")["keys"] if path==earlier.LOCAL else spec["plans"][path.name]["keys"]
        require(q.seal(keys)==expected and old.isdisjoint(map(int,keys)),"campaign keys")
        old.update(map(int,keys))
    require(len(old)==spec["total"],"coverage")
    for file in (gf.PLAN,repair.PLAN):
        other=read(file)
        identity=other.pop("identity")
        q.check(other,identity,ROOT)
        require(other["prior"]==len(old) and old.isdisjoint(map(int,other["keys"])),"additional keys")
        old.update(map(int,other["keys"]))
    prior=len(old)
    stages={}
    catalog={}
    for stage in p.stages("A3"):
        ns=0
        n=a.SCHEDULE[stage][0]
        while True:
            cells=[dict(life=study.LIFE,transfer=t,namespace=ns) for t in TRANSFERS]
            items=[x for cell in cells for i in range(n) for x in p.addresses("A3",stage,cell,i)]
            batch=p.index(items+list(p.extras("A3",stage,cells[0])))
            if batch and old.isdisjoint(batch):
                break
            ns+=1
        old.update(batch)
        catalog.update({str(k):digest(v) for k,v in batch.items()})
        stages[stage]=dict(cells=cells,n=n,namespace=ns)
    pins=spec["pins"].copy()
    for path in (DOC/"A3_ALIGNMENT_PLAN.md",OUT/"plans/CONTINUATION.json",gf.PLAN,repair.PLAN,
                 AUDIT,m.file("A3"),ROOT/q.SCI/"alignment.py",ROOT/"tests/test_v37_alignment.py",
                 ROOT/"runners/check_v37_alignment.py",ROOT/"runners/check_v37_floor.py",
                 ROOT/"runners/resume_v37.py",ROOT/"runners/repair_v37_a2.py",ROOT/"runners/fit_v37_a.py"):
        pins[path.relative_to(ROOT).as_posix()]=sha(path)
    spec=dict(caveat=CAVEAT,packet=PACKET,parent=parent,pins=pins,prior=prior,keys=catalog,
              stages=stages,registered=utc())
    token=q.seal(spec)
    for name,h in pins.items():
        target=HOME/"capsules"/token/name
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/name,target)
        require(sha(target)==h,"copy")
    m.fixed(PLAN,dict(spec,identity=token))
    print("registered",token,len(catalog),flush=True)


def run_one(dest,header,plan,c,i,r):
    cpu,wall=time.process_time(),time.perf_counter()
    proc=psutil.Process()
    dest.mkdir(parents=True)
    stable(dest/"identity.json",dict(admission=header,cell=i,rep=r,pid=proc.pid,
                                     created=proc.create_time(),started=utc()))
    for side in ("original","replay"):
        m.capacity()
        KEYS.clear()
        data=study.fit(header["stage"],c,r)
        require(KEYS==p.index(p.addresses("A3",header["stage"],c,r)) and
                all(plan["keys"][str(k)]==digest(v) for k,v in KEYS.items()),"streams")
        q.freeze(dest/(side+".z"),[dict(id=header["id"],cell=i,rep=r,result=data)])
    h=sha(dest/"original.z")
    require(h==sha(dest/"replay.z") and os.environ["CUDA_VISIBLE_DEVICES"]=="-1" and
            (os.name!="nt" or proc.nice()==psutil.BELOW_NORMAL_PRIORITY_CLASS) and
            all(pool["num_threads"]==1 for pool in threadpoolctl.threadpool_info()),"pair")
    stable(dest/"complete.json",dict(id=header["id"],cell=i,start=r,stop=r+1,original=h,
           cpu=time.process_time()-cpu,elapsed=time.perf_counter()-wall,device=False,threads=1,ended=utc()))


def check(plan,token,stage,prior):
    started=time.process_time()
    path=OUT/("A3_ALIGNMENT_"+stage.upper()+".json")
    local=WORK/stage
    root=archive()/"A3-alignment"/token/stage
    roster=plan["stages"][stage]
    header=dict(id=token,stage=stage,prior=prior,roster=q.seal(roster))
    m.fixed(local/"admission.json",header)
    grid={}
    receipts=[]
    cpu=elapsed=fresh=0.
    n=roster["n"]
    proc=psutil.Process()
    for i,c in enumerate(roster["cells"]):
        reduced=[]
        for r in range(n):
            gf.permit()
            batch=root/f"{i:02d}-{r:03d}"
            done=list(batch.glob("*/complete.json"))
            require(len(done)<=1,"duplicates")
            if done:
                dest=done[0].parent
            else:
                require(not path.exists(),"incomplete archive")
                dest=batch/f"try-{len(list(batch.glob('try-*'))):03d}"
                run_one(dest,header,plan,c,i,r)
            proof,pair=q.resolve(dest,token,i,r,r+1)
            lease=read(dest/"identity.json")
            require(lease["admission"]==header and lease["cell"]==i and lease["rep"]==r,"lease")
            item=study.reduce(stage,pair[0]["result"])
            values=np.asarray([[x["steps"] for x in block] for block in pair[0]["result"]])
            require(np.allclose(values.mean(2).reshape(item.shape[:-1]),item.sum(-1),
                                atol=1e-10,rtol=0),"path vs components")
            reduced.append(item)
            receipts.append(dict(key=dest.relative_to(root).as_posix(),sha=sha(dest/"complete.json")))
            cpu+=proof["cpu"]
            elapsed+=proof["elapsed"]
            if not done:
                fresh+=proof["cpu"]
            if len(receipts)==1:
                first=proof["elapsed"]
                print(stage,"one pair",first,"projected",first*n*2,flush=True)
            stable(WORK/"STATUS.json",dict(id=token,stage=stage,pid=proc.pid,created=proc.create_time(),
                complete=len(receipts),total=2*n,cpu=cpu,elapsed=elapsed,heartbeat=utc()))
        grid[c["transfer"]]=np.asarray(reduced)
        m.fixed(local/(c["transfer"]+".json"),grid[c["transfer"]])
    KEYS.clear()
    result=study.outcome(stage,grid,roster["namespace"])
    require(KEYS==p.index(p.extras("A3",stage,roster["cells"][0])) and
            all(plan["keys"][str(k)]==digest(v) for k,v in KEYS.items()),"paired draws")
    q.check(plan,token,ROOT)
    record=dict(caveat=CAVEAT,packet=PACKET,admission=header,cpu=cpu,elapsed=elapsed,
                first=first,complete=len(receipts),receipts=receipts,outcome=result)
    if path.exists():
        obj=read(path)
        require(all(q.seal(obj[k])==q.seal(v) for k,v in record.items()),"existing result")
    else:
        stable(path,dict(record,overhead_cpu=time.process_time()-started-fresh,finished=utc()))
    m.fixed(local/"settled.json",dict(sha=sha(path)))
    print(stage,len(receipts),"verified",flush=True)
    return sha(path)


if __name__=="__main__":
    with q.exclusive(HOME/"inspection.lock"),q.exclusive(WORK/"worker.lock"):
        gf.permit()
        if not PLAN.exists():
            with q.exclusive(HOME/"registration.lock"):
                register()
        plan=read(PLAN)
        token=plan.pop("identity")
        q.check(plan,token,ROOT)
        q.check(plan,token,HOME/"capsules"/token)
        prior=sha(AUDIT)
        for stage in p.stages("A3"):
            prior=check(plan,token,stage,prior)
        m.fixed(WORK/"finish.json",dict(id=token,sha=prior))
