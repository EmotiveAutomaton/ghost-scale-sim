"""Blind dictionary scaling and matched reduced-capacity refits."""
import numpy as np
from .world import make
from .fit import train,test,rollout
from .common import pick


def fit(job):
    variant = job["variant"].split("-excluded")[0]
    penalty = float(variant[3:]) if variant.startswith("ent") else 0.
    models = {}
    selected = {}
    for env in (1,2):
        for k in (1,2,4,8,16,32):
            models[f"e{env}k{k}"] = train(job,(0,"joint",k),env,penalty)
        for key,arm,method in [("smooth",(0,"dense",20),"es"),("random",(0,"joint",8),"random"),
                               ("heads",(0,"heads",24),"es")]:
            models[f"e{env}{key}"] = train(job,arm,env,method=method)
        dev = make(job,"source","development-intervention",job["rep"],40 if job["stage"]=="pilot" else 256)
        parent = models[f"e{env}k8"]
        info = rollout(dev,parent["w"],parent["arm"],env,trace=True)
        usage = info["usage"]
        drop = np.array([test(dev,parent,disable=i).mean() for i in range(8)])
        row = int(np.argmax(drop))
        other = int(np.argsort(abs(usage-usage[row]))[1])
        selected[str(env)] = dict(row=row,other=other,usage=usage,removal=drop)
        models[f"e{env}refit"] = train(job,(0,"joint",7),env,penalty)
    return dict(arms=models,operators=selected)


def evaluate(job,model,layout,block,n):
    t = make(job,layout,"held",block,n)
    out = {k:test(t,v) for k,v in model["arms"].items()}
    for env in (1,2):
        op = model["operators"][str(env)]
        parent = model["arms"][f"e{env}k8"]
        for key in ("row","other"):
            out[f"e{env}drop_{key}"] = test(t,parent,disable=op[key])
        out[f"e{env}rescue"] = test(t,parent)
        out[f"e{env}change"] = out[f"e{env}refit"]-out[f"e{env}k8"]
    return dict(candidate=out["e1change"],rival=out["e2change"],**out)
