"""Rebuild the independent precision tables from the checked cache only."""
import argparse
from collections import Counter
import math

from ghostscale.validation.soundingline.v36.protocol import (
    PACKET, TRANSFERS, digest, encode, read, save, sha, rng)
from runners.precision_v36 import ORDER, RESULT, VARIANT, require, roster
from runners import run_v36 as native


def crossed(pairs,family):
    """Preserve two paired transfers under the same fit and block weights."""
    import numpy as np
    a=np.asarray(pairs,float)
    require(a.shape==(32,2,16,2) and np.isfinite(a).all(),"expected 32 fits by two transfers by 16 paired blocks")
    x=a[:,:,:,1]-a[:,:,:,0]
    g=rng(family,"primary:"+VARIANT,"both","bootstrap",0)
    fit=g.multinomial(32,np.full(32,1/32),2000)/32
    world=g.multinomial(16,np.full(16,1/16),2000)/16
    joint=np.einsum("di,itj,dj->dt",fit,x,world)
    fit_only=fit@x.mean(2)
    block_only=world@x.mean(0).T
    gain=x.mean((0,2))
    radius=np.quantile(np.max(abs(joint-gain),axis=1),.95)
    result={}
    for i,t in enumerate(TRANSFERS):
        c,r=a[:,i].mean((0,1))
        def quantiles(samples):
            return np.quantile(samples[:,i],[.025,.975]).tolist()
        result[t]=dict(candidate=c,rival=r,gain=gain[i],ci95=quantiles(joint),
                       fit95=quantiles(fit_only),world95=quantiles(block_only),
                       simultaneous95=[gain[i]-radius,gain[i]+radius],
                       fits=32,blocks=16,worlds=800,paired=25600)
    return result


def checked(cache,manifest):
    stats=cache["stats"]
    require(stats["packet"]==PACKET and stats["registration"]==manifest["registration"],"wrong roster")
    plan=list(roster(manifest["binding"]))
    require(digest(encode(plan))==manifest["job_roster_sha256"],"changed job list")
    expected={(j["id"],i) for j in plan for i in (range(3) if j["stage"]=="pilot" else [j["rep"]])}
    for r in cache["records"]:
        key=(r["id"],r["rep"])
        require(key in expected and digest(encode(r["rows"]))==r["means_sha"],"missing or altered row")
        expected.remove(key)
    require(not expected,"incomplete inventory")


def assemble(family,records):
    import numpy as np
    units=sorted((x for x in records if x["stage"]=="primary" and x["family"]==family),key=lambda r:r["rep"])
    require([x["rep"] for x in units]==list(range(32)) and all(r["n"]==1600 for r in units),"incomplete fits")
    fields=sorted(units[0]["rows"][0])
    require(all(sorted(row)==fields for r in units for row in r["rows"]),"field drift")
    values=np.array([[[row[k] for k in fields] for row in r["rows"]] for r in units],float)
    require(values.shape==(32,32,len(fields)) and np.isfinite(values).all(),"invalid observations")
    data=values.reshape(32,2,16,len(fields))
    pair=data[:,:,:,[fields.index("candidate"),fields.index("rival")]]
    summary=crossed(pair,family)
    diag={t:dict(zip(fields,data[:,i].mean((0,1)))) for i,t in enumerate(TRANSFERS)}
    if family=="F":
        selection=Counter(x["extras"]["rival"] for x in units)
    elif family=="I":
        selection=[x["extras"] for x in units]
    else:
        selection={}
    if family=="G":
        for i,t in enumerate(TRANSFERS):
            alt=data[:,:,:,[fields.index("evade"),fields.index("scratch")]]
            diag[t]["scratch_comparison"]=crossed(alt,family)[t]
    return dict(family=family,namespace=VARIANT,summary=summary,diagnostics=diag,selection=selection,
                fits=[dict(rep=x["rep"],id=x["id"],model=x["model"],payload=x["payload"],
                           pairs=pair[j].tolist()) for j,x in enumerate(units)],
                worker_cpu_seconds=math.fsum(r["cpu"] for r in units))


def report(home):
    p=home/"precision"
    require(sha(p/"checked.json")==read(p/"checked.sha.json")["sha"],"damaged audit cache")
    cache=read(p/"checked.json")
    manifest=read(RESULT/"PRECISION_MANIFEST.json")
    checked(cache,manifest)
    dest=RESULT/"precision"
    tables={f:assemble(f,cache["records"]) for f in ORDER}
    receipts=[{k:v for k,v in r.items() if k!="rows"} for r in cache["records"]]
    save(dest/"RECEIPTS.json",dict(**cache["stats"],records=receipts))
    files={}
    for f,tab in tables.items():
        file=dest/(f+".json")
        save(file,tab)
        files[f]=dict(path=file.name,sha256=sha(file),worker_cpu_seconds=tab["worker_cpu_seconds"],
                      opening=manifest["binding"]["criteria"][f]["sha256"])
        print(f,[(t,round(r["gain"],6),[round(v,6) for v in r["simultaneous95"]])
                 for t,r in tab["summary"].items()])
    stats=cache["stats"]
    save(dest/"INDEX.json",dict(packet=PACKET,registration=manifest["registration"],files=files,
         receipt_sha=sha(dest/"RECEIPTS.json"),draws=2000,transfers=TRANSFERS,excluded_measurements=12,
         primary_jobs=128,scope="Independent replication. No pooled estimates.",pair_order=["candidate","rival"]))
    path=RESULT/"CURRENT_STATUS.json"
    snap=read(path)
    snap["precision"]=dict(registered=128,verified=128,queue_state="drained",gear=2,excluded=12,
        verified_utc=stats["verified_utc"],ended_utc=stats["ended_utc"],index="precision/INDEX.json",
        captured_charges_through_precision=stats["used"])
    save(path,snap)


if __name__=="__main__":
    native.priority()
    argparse.ArgumentParser().parse_args()
    home,_=native.paths()
    with native.owner(home/"owner.lock"):
        report(home)
