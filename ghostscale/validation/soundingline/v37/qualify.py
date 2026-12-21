"""This is a demonstration in a made world, not evidence about people."""
import argparse
from pathlib import Path

import numpy as np
from runners.run_v36 import priority
from .base import CAVEAT, HOME, OUT, ROOT, archive, authorize, digest, encode, read, require, save, sha


def audit(family):
    root=HOME/("pilot-"+family)
    state=read(root/"STATUS.json")
    plan=read(root/"plan.json")
    token=digest(encode(plan))
    rr=read(root/"receipts.json")
    require(state["stage"]=="verified" and token==state["token"] and
            state["receipts"]==digest(encode(rr)) and len(rr)==40*len(plan["cells"]),"pilot binding")
    for i,h in enumerate(plan["pins"]):
        require(sha(root/(str(i)+".source"))==h,"capsule")
    require(sha(Path(__file__).with_name(family.lower()+".py"))==plan["pins"][0],"changed operator")
    values={c["world"]:[] for c in plan["cells"]}
    seeds={}
    for k,r in enumerate(rr):
        rep,index=divmod(k,len(plan["cells"]))
        cell=plan["cells"][index]
        key=digest(encode([token,cell,plan["split"],rep]))
        path=archive()/"pilot"/family/token/key
        require(r["identity"]==key and read(path/"receipt.json")==r
                and sha(path/"original.json")==sha(path/"replay.json")==r["sha"],"pilot replay")
        blob=read(path/"original.json")
        require(blob["id"]==key,"panel identity")
        for seed,label in blob["streams"].items():
            require(seeds.setdefault(seed,label)==label,"seed collision")
        values[cell["world"]].append(blob["result"])
    result=dict(caveat=CAVEAT,stage="excluded",family=family,panels=len(rr),receipt_sha=state["receipts"],
                token=token,pins=plan["pins"],cpu=state["cpu"],first=rr[0],seed_count=len(seeds))
    if family=="G":
        stats={}
        for i,w in enumerate(("arrow","lagged")):
            est=np.array([r["ceiling"]["estimate"][i] for r in values[w]])
            se=np.array([r["ceiling"]["se"][i] for r in values[w]])
            mean,sem=est.mean(),est.std(ddof=1)/np.sqrt(40)
            covered=int((abs(est-.25)<=1.96*se).sum())
            stats[w]=dict(mean=mean,sem=sem,covered=covered,passed=bool(abs(mean-.25)<=2*sem and covered>=34))
        result.update(terms=stats,passed=all(r["passed"] for r in stats.values()))
    if family=="E":
        result["passed"]=all(r["values"]["shift"] is not None and sum(r["bands"])==5000
                             and r["observed_writers"]<=1000 for rows in values.values() for r in rows)
    if family=="C":
        from .c import METHODS
        means={(m,k):float(np.mean([np.mean(r["scores"][m+str(k)])
                     for v in values.values() for r in v])) for m in METHODS for k in range(2,7)}
        choice=[max([k for k in means if (k[0]=="static")==static],key=means.get) for static in (True,False)]
        x=np.array([r["features"][2] for w in ("own","crowd") for r in values[w]])
        truth=np.arange(80)>=40
        cuts=(np.sort(x)[1:]+np.sort(x)[:-1])/2
        options=[(float(((s*(x-mid)>0)==truth).mean()),-mid,s) for mid in cuts for s in (1,-1)]
        acc,negative,sign=max(options)
        result.update(choice=choice,threshold=-negative,sign=sign,balanced_accuracy=acc,
                      pilot_means={m+str(k):v for (m,k),v in means.items()},passed=True)
    save(OUT/(family+"_PILOTS.json"),result)
    print(family,len(rr),result.get("terms",result.get("choice")),result["passed"],flush=True)
    return result


if __name__=="__main__":
    priority()
    authorize()
    parser=argparse.ArgumentParser()
    parser.add_argument("families",nargs="+",choices=("C","E","G"))
    for family in parser.parse_args().families:
        audit(family)
