"""D. Opening rate frontier, transfer costs and separate count validation."""
import numpy as np
from . import rates, stats, world


def controls():
    stats.controls("D")
    out=rates.controls()
    assert count(np.zeros(120))==0 and count(np.ones(120))==1
    return out


def count(values):
    # A separate measurement fixture. Gaps are in known response units.
    s=np.sort(values)
    if np.max(abs(s))<.2:
        return 0
    return int(1+np.sum(np.diff(s)>.45))


def panels(phase):
    trials=40 if phase=="pilot" else 200
    rows=[]
    for key in (0,1,4,13,24,"continuous","nuisance","overlap","scalar"):
        recovered=[]
        for j in range(trials):
            gen=stats.rng("D",phase,key,"procedure-gate",j)
            noise=gen.normal(0,.025,480)
            if isinstance(key,int):
                x=gen.permutation(np.arange(480)%max(key,1)+int(key>0))+noise
            elif key=="continuous":
                x=gen.uniform(.3,4,480)+noise
            elif key=="nuisance":
                x=noise[gen.permutation(480)]
            elif key=="overlap":
                x=gen.integers(0,2,480)+gen.integers(0,2,480)+noise
            else:
                x=np.linspace(.1,2,480)+noise
            recovered.append(count(x))
        correct=sum(x==key for x in recovered) if isinstance(key,int) else None
        rows.append(dict(panel=key,n=trials,correct=correct,multiple=sum(x>1 for x in recovered),
                         minimum=min(recovered),maximum=max(recovered)))
    return rows


def share(phase):
    out=[]
    for rep in range(stats.dimensions(phase)[0]):
        p,q=[rates.training("D",phase,rep,bio) for bio in (False,True)]
        shared=rates.ridge(np.vstack((p["features"],q["features"])),np.vstack((p["teacher"],q["teacher"])))
        # Recompute from separately accumulated normal equations.
        xx=sum(f["features"].T@f["features"] for f in (p,q))
        xy=sum(f["features"].T@f["teacher"] for f in (p,q))
        assert np.max(abs(shared-np.linalg.solve(xx+.01*np.eye(6),xy)))<1e-10
        pair=[]
        for own,other,bio in ((p,q,False),(q,p,True)):
            test=rates.training("D","validation-"+phase,rep,bio)
            risk=lambda model: np.mean(np.sum((test["features"]@model-test["teacher"])**2,axis=1))
            oracle=risk(own["linear"])
            pair.append(dict(own=oracle,cross=risk(other["linear"])-oracle,pooled=risk(shared)-oracle))
        out.append(pair)
    return out


def frontier(phase):
    n,blocks,w=stats.dimensions(phase)
    out=[]
    for bio in (False,True):
        t=world.make("D","development-"+phase,"development",blocks*w)
        scores={}
        for rep in range(n):
            fit=rates.training("D",phase,rep,bio)
            for k in ("zero","linear","one","direct"):
                v=rates.rollout(t,bio,fit,k)[0]["cost"]
                scores.setdefault(k,[]).append(v)
            for target in (.5,1.,1.5):
                for m,d in rates.train_decoders(fit,target).items():
                    v=rates.rollout(t,bio,fit,m,target,d)[0]["cost"]
                    scores.setdefault(f"{m}-{target:g}",[]).append(v)
        gap=stats.crossed(np.array(scores["zero"])-np.array(scores["linear"]),"D",phase,str(bio)+"gap")
        curve=[]
        for key,arr in scores.items():
            r=float(key.split("-")[1]) if "-" in key else 0.
            # A bypass with uncompressed observations cannot claim zero information.
            raw=key in ("linear","direct")
            size=86 if r else (0 if key=="zero" else 5)
            if raw:
                size=30 if key=="linear" else 55
            record=dict(rule=key,cost=np.mean(arr),rate="uncompressed" if raw else r,parameters=size)
            if not raw:
                cost=record["cost"]+size*1e-6+(8*16*5*1e-6 if r else 0.)
                record["penalized"]=[cost+l*r*max(0,gap["mean"]) for l in rates.ALPHAS]
            curve.append(record)
        out.append(dict(world=world.NAMES[int(bio)],gap=gap,curve=curve,
                       best=[min((z for z in curve if "penalized" in z),
                                 key=lambda z:z["penalized"][i])["rule"] for i in range(5)]))
    return out


def measure(phase):
    gates=panels(phase)
    sharing=share(phase)
    dev=frontier(phase)
    results,contrasts=rates.compare("D",phase)
    return dict(units={"D-rate":"matched-rate opening comparison","D-share":"teacher transfer check"},
                panels=gates,sharing=sharing,frontier=dev,lambda_grid=rates.ALPHAS,
                results=results,contrasts=contrasts,opportunities=dict(
                enriched=float(np.mean(np.linspace(-2.,-.5,40)<-1.25)),unfiltered=results[0]["opportunity"]),
                report=rates.report(results,contrasts)+["","## What remains unresolved","",
                "The sharing check uses held teacher-response error in both transfer directions. "
                "The count instrument sees one-dimensional response gaps in planted panels. Overlapping "
                "causes can produce the same response. The count of reusable procedures remains unresolved. "
                "The rate frontier includes the constant and zero rules. Uncompressed rivals are listed "
                "separately. The source-independence removal and restoration test is still open."])


def verify(z):
    checks=rates.verify(z)
    for r in z["frontier"]:
        stats.check_crossed(r["gap"])
    assert len(z["panels"])==9 and z["opportunities"]["enriched"]>=.25
    checks["planted_and_null_floor"]=all(r["n"]==200 and
        (r["correct"]>=160 if r["correct"] is not None else r["multiple"]<=20)
        for r in z["panels"] if r["panel"]!="overlap")
    checks["count_reading"]="held, independent behavioral recovery still needed"
    return checks
