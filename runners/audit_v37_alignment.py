"""This is a demonstration in a made world, not evidence about people."""
import time
import numpy as np
from runners import continue_v37 as m, run_v37 as q, check_v37_alignment as x
from ghostscale.validation.soundingline.v37.base import (
    HOME, ROOT, OUT, PACKET, CAVEAT, TRANSFERS, archive, read, require, sha, utc, stream)


def intervals(stage,roster,costs,out):
    if stage=="pilot":
        require(out["checked"]==80,"pilots")
        return
    data=np.stack([costs[t] for t in TRANSFERS])
    _,n,b,_,_,_=data.shape
    saved=data[...,0]-data[...,1]
    g=stream("A","a3-"+stage,dict(namespace=roster["namespace"]),"crossed",0)
    u,v=[g.multinomial(d,np.ones(d)/d,size=2000)/d for d in (n,b)]
    def check(raw,obj):
        average=raw.mean((1,2))
        samples=np.einsum("ij,kjl,il->ik",u,raw,v)
        limits=np.percentile(samples,[2.5,97.5],axis=0)
        require(np.allclose(obj["estimate"],average,atol=1e-10,rtol=0) and
                np.allclose(obj["interval"],limits,atol=1e-10,rtol=0),"paired calculation")
    require(len(out["rows"])==6,"settings")
    for k,item in enumerate(out["rows"]):
        i,j=divmod(k,2)
        require(item["target"]==("smooth","0","45")[i] and item["reader"]==45*j and
                np.allclose(np.sum(item["components"],axis=-1),data[...,i,j,:].mean((1,2)),
                            atol=1e-10,rtol=0),"averages")
        check(saved[...,i,j],item["gain"])
    gap=saved[...,1]-saved[...,0]
    check(gap[...,0],out["smooth_turn"])
    check((gap[...,2]-gap[...,1])/2,out["alignment"])


def audit():
    x.gf.permit()
    start=time.process_time()
    plan=read(x.PLAN)
    token=plan.pop("identity")
    q.check(plan,token,ROOT)
    q.check(plan,token,HOME/"capsules"/token)
    prior=sha(x.AUDIT)
    records={}
    for stage in ("pilot","screen","primary"):
        data=OUT/("A3_ALIGNMENT_"+stage.upper()+".json")
        report=read(data)
        roster=plan["stages"][stage]
        admission=dict(id=token,stage=stage,prior=prior,roster=q.seal(roster))
        require(read(x.WORK/stage/"admission.json")==admission==report["admission"] and
                read(x.WORK/stage/"settled.json")==dict(sha=sha(data)),"stage")
        bulk=archive()/"A3-alignment"/token/stage
        cpu=elapsed=0.
        items=[]
        paths={}
        for i,c in enumerate(roster["cells"]):
            full=[]
            for r in range(roster["n"]):
                f,=(bulk/f"{i:02d}-{r:03d}").glob("*/complete.json")
                proof,pair=q.resolve(f.parent,token,i,r,r+1)
                require(read(f.parent/"identity.json")["admission"]==admission,"lease")
                block=pair[0]["result"]
                curve=np.asarray([[arm["steps"] for arm in arms] for arms in block])
                total=curve.mean(-1).reshape(len(block),3,2,2)
                components=x.study.reduce(stage,block)
                require(np.allclose(total,components.sum(-1),atol=1e-10,rtol=0),"policy totals")
                full.append(total)
                cpu+=proof["cpu"]
                elapsed+=proof["elapsed"]
                items.append(dict(key=f.parent.relative_to(bulk).as_posix(),sha=sha(f)))
            paths[c["transfer"]]=np.asarray(full)
        require(cpu==report["cpu"] and elapsed==report["elapsed"] and report["receipts"]==items and
                len(items)==report["complete"]==2*roster["n"],"charge or receipt")
        intervals(stage,roster,paths,report["outcome"])
        prior=sha(data)
        records[stage]=dict(sha=prior,pairs=len(items),cpu=cpu,overhead_cpu=report["overhead_cpu"])
        print(stage,len(items),flush=True)
    require(read(x.WORK/"finish.json")==dict(id=token,sha=prior),"finish")
    m.fixed(OUT/"A3_ALIGNMENT_AUDIT.json",dict(caveat=CAVEAT,packet=PACKET,registration=token,
           stages=records,checked=utc(),verify_cpu=time.process_time()-start,verifier=sha(ROOT/"runners/audit_v37_alignment.py")))


if __name__=="__main__":
    with q.exclusive(HOME/"inspection.lock"):
        audit()
