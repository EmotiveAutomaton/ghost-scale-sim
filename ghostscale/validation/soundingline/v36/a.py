"""A1–A3. The encoder and the output restriction vary independently."""
import numpy as np
from .world import make
from .fit import train,test,rollout
from .common import pick
from .codec import receive


def fit(job):
    variant = job["variant"].split("-excluded")[0]
    bits = int(variant[-1]) if variant.startswith("rate") else 2
    arms = {f"joint{k}":(bits,"joint",k) for k in (4,8,16) if 6*bits+((bits or 5)+11)*k<=256}
    arms.update(dense=(bits,"dense",12),heads=(bits,"heads",20),
                hard=(bits,"hard",8),top2=(bits,"top2",8),cone=(bits,"cone",8))
    if bits:
        arms["lookup"] = (bits,"lookup",0)
    if variant=="core" or bits==0:
        arms.update(axis1=(0,"linear",1),axis2=(0,"linear",2),affine3=(0,"linear",3),
                    linear=(0,"linear",5),full=(0,"dense",12),unrestricted=(0,"joint",8))
    fits = {k:train(job,a,1) for k,a in arms.items()}
    joint = pick({k:v["dev"] for k,v in fits.items() if k.startswith("joint")})
    rival = pick({k:fits[k]["dev"] for k in ("dense","heads")})
    dev = make(job,"source","development-intervention",job["rep"],40 if job["stage"]=="pilot" else 256)
    chosen = fits[joint]
    usage = rollout(dev,chosen["w"],chosen["arm"],1,trace=True)["usage"]
    row = int(usage.argmax())
    other = int(np.argsort(abs(usage-usage[row]))[1])
    return dict(arms=fits,joint=joint,rival=rival,row=row,other=other,dev_usage=usage)


def evaluate(job,model,layout,block,n):
    t = make(job,layout,"held",block,n)
    models = model["arms"]
    joint,rival = models[model["joint"]],models[model["rival"]]
    out = {k:test(t,v) for k,v in models.items()}
    for name,record in (("candidate",joint),("rival",rival)):
        z = rollout(t,record["w"],record["arm"],1,trace=True)
        out[name] = z["cost"]
        for k in ("energy","sensing","first","residual","bits","conditional","occupied"):
            if k in z:
                out[name+"_"+k] = np.broadcast_to(z[k],(n,))
        out[name+"_iso"] = test(t,record,0)
        out[name+"_obscured"] = test(t,record,obstruction=True)
        out[name+"_cap"] = test(t,record,cap=True)
    out["environment_difference"] = out["rival"]-out["candidate"]-out["rival_iso"]+out["candidate_iso"]
    for key,kw in (("disable",dict(disable=model["row"])),("other",dict(disable=model["other"])),
                   ("restore",{}),("motor",dict(freeze="motor")),("sensor",dict(freeze="sensor")),
                   ("fixed",dict(sensing="fixed")),("once",dict(sensing="pre_once")),
                   ("matched",dict(sensing="pre_horizon"))):
        out[key] = test(t,joint,**kw)
    return out
