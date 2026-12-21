"""This is a demonstration in a made world, not evidence about people."""
import argparse
import math
from collections import Counter
from pathlib import Path
import time
import numpy as np

from runners import run_v37 as q
from ghostscale.validation.soundingline.v37.base import (
    CAVEAT, DOC, HOME, OUT, PACKET, ROOT, archive, authorize, digest, encode, read,
    require, save, sha, utc)
from ghostscale.validation.soundingline.v37 import calibrate as cal


def independent(wave, row, cell, pilot):
    """Use the numerical scores and limits, never the stored call flags."""
    v=row["result"]
    if wave=="E":
        data=v["values"]
        calls={}
        for name in ("shift","omitted","band","common","direct","direct_common"):
            if data[name] is None:
                calls[name]=None
                continue
            point,lo,hi=data[name]
            require(lo<=hi and all(math.isfinite(z) for z in (point,lo,hi)),"E limits")
            calls[name]=max(point,hi)<0
        if calls["shift"] is None or data["band"] is None:
            calls["style"]=None
        else:
            calls["style"]=calls["shift"] and all(2*abs(v)<abs(data["shift"][0]) for v in data["band"][1:])
        require(sum(v["bands"])==cell["incidents"],"writer exposure")
        return calls
    if wave.startswith("G"):
        out={}
        require(len(v["simple"]["n"])==2 and min(v["simple"]["n"])>0,"slope support")
        for name in ["simple"]+([] if cell.get("simple_only") else ["ceiling"]):
            z=v[name]
            if name=="ceiling":
                b=np.asarray(z["estimate"])
                se=np.asarray(z["se"])
                require(np.allclose(z["limits"],[b-1.96*se,b+1.96*se],rtol=0,atol=1e-10),"likelihood")
                require(abs(se[4]**2-se[0]**2-se[2]**2)<1e-10,"specificity")
            lo,hi=z["limits"]
            out[name+"_current"]=not lo[0]<=0<=hi[0]
            out[name+"_lagged"]=not lo[1]<=0<=hi[1]
            out[name+"_specific"]=lo[4]>0
        return out
    static,switch=[v["scores"][method+str(k)] for method,k in pilot["choice"]]
    differences=[math.fsum(a-b for a,b in zip(switch,other,strict=True))/100
                 for other in (v["scores"]["smooth"],static)]
    require(len(switch)==100 and np.allclose(differences,v["gain"],atol=1e-10,rtol=0),"C predictive score")
    present=min(differences)>.005 and min(v["limits"][0])>0
    third=v["features"][2]
    return dict(modes=present,crowd=None if not present or third is None else
                (third-pilot["threshold"])*pilot["sign"]>0)


def summarize(wave, observations):
    out={}
    if wave.startswith("C"):
        positive=[r for r in observations if r["called"]]
        for j,k in enumerate(("entry_entropy","fragile_stay","handover")):
            v=[r["features"][j] for r in positive if r["features"][j] is not None]
            out[k]=dict(n=len(v),mean=math.fsum(v)/len(v) if v else None)
        out["mean_gain"]=np.mean([r["gain"] for r in observations],axis=0)
    if wave.startswith("G"):
        out.update(mean_floor=np.mean([r["floor"] for r in observations],axis=0),
                   mean_reports=np.mean([r["reports"] for r in observations]),
                   slope_support=np.mean([r["simple"]["n"] for r in observations],axis=0))
        for k in ("simple","ceiling"):
            a=[r[k]["estimate"] for r in observations if k in r]
            if a:
                out[k+"_mean"]=np.mean(a,axis=0)
    if wave=="E":
        for k in observations[0]["values"]:
            v=[r["values"][k][0] for r in observations if r["values"][k] is not None]
            out[k]=math.fsum(v)/len(v) if v else None
    return out


def audit(wave,partial=False):
    start=time.process_time()
    p=HOME/"waves"/wave
    spec=read(p/"spec.json")
    token=read(p/"seal.json")["id"]
    q.check(spec,token,HOME/"capsules"/token)
    status=read(p/"STATUS.json")
    require(read(OUT/"plans"/(wave+".json"))==dict(spec,identity=token),"public registration")
    require(status["id"]==token and (partial or status["state"] in ("verified","diagnose")),"not settled")
    if not partial:
        require(sha(p/"audit.json")==status["audit"],"completion binding")
    folder=archive()/wave/token
    tables=[]
    receipts=[]
    cost=0.
    for i,(cell,n) in enumerate(spec["cells"]):
        calls=[]
        obs=[]
        for a in range(0,n,spec["chunk"]):
            paths=list((folder/f"{i:04d}-{a:03d}").glob("*/complete.json"))
            require(len(paths)==1,"attempt coverage")
            path=paths[0].parent
            proof,rows=q.resolve(path,token,i,a,min(n,a+spec["chunk"]))
            ident=read(path/"identity.json")
            require(all(ident[k]==proof[k] for k in ("cell","start","stop","id")),"wrong lease")
            decisions=[]
            for row in rows:
                cfg=cal.configuration(wave,cell,row["rep"])
                decision=independent(wave,row,cfg,spec["qualification"])
                require(decision==cal.summarize(wave,cfg,row["result"],spec["qualification"],row["rep"]),
                        "decision disagreement")
                decisions.append(decision)
                obs.append(row["result"])
            require(q.seal(decisions)==proof["decisions"],"call receipt")
            if partial:
                print(wave,token,"first original, replay and",len(rows),"decisions reconstructed")
                return
            calls.extend(decisions)
            cost+=proof["cpu"]
            receipts.append(dict(key=path.relative_to(folder).as_posix(),sha=sha(paths[0])))
        tab=dict(cell=cell,n=n,counts=cal.tally(calls))
        require(len(calls)==n and tab==read(p/"cells"/f"{i:04d}.json"),"cell tally")
        tables.append(dict(tab,detail=summarize(wave,obs)))
    prior=read(p/"audit.json")
    gates=cal.gates(wave,tables)
    require(prior["id"]==token and prior["receipts"]==receipts and gates==prior["gates"]
            and abs(cost-status["cpu"])<1e-6 and status["complete"]==spec["panels"],"audit disagreement")
    save(OUT/(wave+"_AUDIT.json"),dict(caveat=CAVEAT,packet=PACKET,wave=wave,registration=token,
         checked=utc(),worker_cpu=cost,verify_cpu=time.process_time()-start,gates=gates,
         panels=spec["panels"],tables=tables,receipts=receipts))
    print(wave,len(tables),spec["panels"],"passed",gates["passed"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("wave",nargs="+",choices=q.ORDER)
    parser.add_argument("--first",action="store_true")
    args=parser.parse_args()
    authorize()
    for w in args.wave:
        audit(w,args.first)
