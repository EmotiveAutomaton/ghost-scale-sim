"""This is a demonstration in a made world, not evidence about people."""
import argparse
import time
import numpy as np
from runners import continue_v37 as m, run_v37 as q, check_v37_floor as gf
from ghostscale.validation.soundingline.v37 import follow as p, follow_scores as scores, floor
from ghostscale.validation.soundingline.v37.base import (
    HOME, OUT, ROOT, PACKET, CAVEAT, archive, require, sha, read, utc, KEYS)


def verify_floor():
    plan=read(gf.PLAN)
    token=plan.pop("identity")
    q.check(plan,token,ROOT)
    q.check(plan,token,HOME/"capsules"/token)
    require(m.binding()[1]==plan["parent"],"parent")
    prior=sha(OUT/"G_REPAIR_AUDIT.json")
    confirmed={}
    for stage,n in gf.STAGES.items():
        start=time.process_time()
        dest=OUT/("G_FLOOR_"+stage.upper()+".json")
        obj=read(dest)
        header=dict(id=token,stage=stage,n=n,prior=prior)
        require(read(gf.WORK/stage/"admission.json")==obj["admission"]==header and
                read(gf.WORK/(stage+".json"))["sha"]==sha(dest),"floor settlement")
        bulk=archive()/"G-floor"/token/stage
        receipts=[]
        rows=[]
        cpu=elapsed=0.
        while len(rows)<n:
            lo=len(rows)
            hi=min(n,lo+(1 if lo==0 else 10))
            path,=(bulk/f"{lo:04d}").glob("*/complete.json")
            proof,pair=q.resolve(path.parent,token,0,lo,hi)
            require(read(path.parent/"identity.json")["admission"]==header,"floor lease")
            receipts.append(dict(key=path.parent.relative_to(bulk).as_posix(),sha=sha(path)))
            cpu+=proof["cpu"]
            elapsed+=proof["elapsed"]
            rows.extend(v["result"] for v in pair)
        require(receipts==obj["receipts"] and cpu==obj["cpu"] and elapsed==obj["elapsed"]
                and q.seal(floor.summary(rows))==q.seal(obj["outcome"]),"floor decisions")
        # Count both tails directly. The registered interval uses linear interpolation.
        calls=[]
        for row in rows:
            a=np.sort(np.asarray(row["terms"])[1:],axis=0)
            calls.append(((a[49]+39*a[50])>0)|((39*a[1949]+a[1950])<0))
        mask=np.asarray(calls)
        for i,name in enumerate(floor.NAMES):
            x,y=mask[:,i],mask[:,i+3]
            result=obj["outcome"]["table"][name]
            require([int(v.sum()) for v in (x,y,~x&y,x&~y)]==
                    [result[k] for k in ("uncensored","clipped","gained","lost")],"floor counts")
        prior=sha(dest)
        confirmed[stage]=dict(sha=prior,count=n,chunks=len(receipts),cpu=cpu,
                              verify_cpu=time.process_time()-start)
    return token,confirmed


def verify_joint(outcome,recorded):
    """B itself is auditable while the joint Holm decision is pending on D."""
    source=m.file("D")
    d=read(source) if source.is_file() else None
    if d is None or d["state"]!="verified":
        require("holm" in recorded and recorded["holm"] is None and outcome["holm"] is None,
                "Holm prerequisites")
        return
    require(read(m.LOCAL/"D/primary/settled.json")["sha"]==sha(source),"D settlement")
    outcome["holm"]=scores.comparisons.holm(read(OUT/"A1_PRIMARY.json")["outcome"],d["outcome"],outcome)
    require(q.seal(outcome["holm"])==q.seal(recorded["holm"]),"Holm reconstruction")


def verify_study(unit):
    spec,token=m.binding()
    source=m.LOCAL/unit
    require(q.seal(read(source/"keys.json"))==spec["plans"][unit]["keys"],"key ledger")
    prior=m.admission(unit,spec)
    locks={}
    if unit in p.SPEED:
        locks["C"]=read(OUT/"C_PILOTS.json")
        if unit=="C100":
            locks["moments"]=read(OUT/"plans/C1.json")["cells"][0][0]["moments"]
    if unit=="D3":
        locks["D"]={s:read(m.file("D",s))["outcome"] for s in ("cut","pilot")}
    stages={}
    for stage in p.stages(unit):
        start=time.process_time()
        roster=spec["plans"][unit]["stages"][stage]
        header=dict(parent=token,unit=unit,stage=stage,prior=prior,locks=q.seal(locks),
                    cells=q.seal(roster))
        identity=q.seal(header)
        dest=m.file(unit,stage)
        obj=read(dest)
        require(read(source/stage/"admission.json")==dict(header,id=identity) and
                read(source/stage/"settled.json")==dict(id=identity,sha=sha(dest)) and
                all(obj[k]==v for k,v in header.items()) and obj["id"]==identity and
                obj["packet"]==PACKET,"stage admission")
        path=archive()/"continuation"/unit/stage/identity
        tables=[]
        receipts=[]
        cpu=elapsed=0.
        total=0
        for i,(cell,n) in enumerate(roster):
            raw=[]
            checked=[]
            for lo,hi in m.batches(unit,stage,i,n):
                batch=path/f"{i:05d}-{lo:03d}"
                proof_file,=batch.glob("*/complete.json")
                proof,chunk=q.resolve(proof_file.parent,identity,i,lo,hi)
                info=read(proof_file.parent/"identity.json")
                require(all(info[k]==proof[k] for k in ("cell","id","start","stop")) and
                        info["unit"]==unit and info["stage"]==stage,"ownership")
                receipts.append(dict(key=proof_file.parent.relative_to(path).as_posix(),sha=sha(proof_file)))
                cpu+=proof["cpu"]
                elapsed+=proof["elapsed"]
                for row in chunk:
                    checked.append(scores.verify(unit,stage,cell,row["rep"],row["result"],locks))
                    raw.append(row["result"])
            KEYS.clear()
            reduced=scores.summarize(unit,stage,cell,checked,raw)
            require(len(raw)==n and q.seal(reduced)==q.seal(read(source/stage/"cells"/f"{i:05d}.json")),
                    "cell reconstruction")
            tables.append((cell,reduced))
            total+=n
        KEYS.clear()
        outcome=scores.outcome(unit,stage,tables)
        if unit=="B" and stage=="primary":
            verify_joint(outcome,obj["outcome"])
        passed=stage=="screen" or outcome.get("gate",True)
        state="verified" if passed else ("INSTRUMENT FAILED" if unit=="Erepair" else "diagnose")
        require(receipts==obj["receipts"] and cpu==obj["worker_cpu"] and elapsed==obj["elapsed"]
                and total==obj["complete"] and len(roster)==obj["cells_count"] and state==obj["state"]
                and q.seal(outcome)==q.seal(obj["outcome"]),"comparison reconstruction")
        prior=sha(dest)
        stages[stage]=dict(sha=prior,count=total,chunks=len(receipts),cpu=cpu,
                           overhead_cpu=obj["overhead_cpu"],verify_cpu=time.process_time()-start,state=state)
        print(unit,stage,total,state,flush=True)
        if not passed:
            break
        if stage in ("cut","moments") or unit=="D" and stage=="pilot":
            locks[stage]=outcome
    status=q.status(source)
    require(status["audit"]==prior and status["state"]==state and
            not q.alive(status["pid"],status["created"]),"settlement status")
    return token,stages


def audit(unit):
    gf.permit()
    path=OUT/(unit+"_FOLLOW_AUDIT.json")
    require(not path.exists(),"audit already filed")
    token,stages=verify_floor() if unit=="G_FLOOR" else verify_study(unit)
    m.fixed(path,dict(caveat=CAVEAT,packet=PACKET,registration=token,unit=unit,
                      stages=stages,checked=utc(),verifier=sha(ROOT/"runners/audit_v37_follow.py")))
    print(unit,sha(path),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("unit",choices=("G_FLOOR",*p.UNITS),nargs="+")
    args=parser.parse_args()
    with q.exclusive(HOME/"inspection.lock"):
        for name in args.unit:
            audit(name)
