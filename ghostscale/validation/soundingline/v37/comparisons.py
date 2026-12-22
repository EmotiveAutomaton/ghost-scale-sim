"""This is a demonstration in a made world, not evidence about people."""
import numpy as np
from .base import require


def paired(gain, draws, boundary=.005):
    """Pair the same fit and world resamples over both transfer layouts."""
    a,b=draws
    x=np.asarray(gain,dtype=float)
    require(x.shape==(a.shape[1],2,b.shape[1]) and np.isfinite(x).all() and
            len(a)==len(b)==2000 and all((m>=0).all() and np.allclose(m.sum(1),1)
            for m in (a,b)), "crossed comparison")
    boot=np.stack([np.einsum("ij,ij->i",a@v,b) for v in x.transpose(1,0,2)],axis=1)
    limits=np.quantile(boot,[.025,.975],axis=0)
    share=(1+(boot<=boundary).sum(0))/2001.
    value=x.mean((0,2))
    return dict(estimate=value,interval=limits,tails=share,share=float(share.max()),
                margin=boundary,clears=bool(np.all((value>boundary)&(limits[0]>0.))))


def b1(losses,draws):
    """Loss arrays have axes fit, transfer, held block, candidate."""
    results={}
    require(set(losses)=={"one","two","flat"}, "B generators")
    for world,values in losses.items():
        v=np.asarray(values)
        require(v.ndim==4 and v.shape[-1]==2, "B dimensions")
        gain=v[...,1]-v[...,0]
        results[world]=paired(-gain if world=="two" else gain,draws)
    lead=[results[k] for k in ("one","two")]
    return dict(contrasts=results,share=max(k["share"] for k in lead),
                rule=all(k["clears"] for k in lead),holm=None)


def d1(losses,draws):
    require(set(losses)=={"attended","horizon","none"}, "D generators")
    results={}
    for world,table in losses.items():
        require(set(table)=={"plain","callout","free","oracle","horizon","combined"}, "reader roster")
        names=[k for k in table if k!="plain"]
        results[world]={k:paired(np.asarray(table["plain"])-table[k],draws) for k in names}
        results[world]["increment"]=paired(np.asarray(table["callout"])-table["combined"],draws)
    ref=results["attended"]
    denom=ref["oracle"]["estimate"]
    shares={k:[float(x/y) if y>0 else None for x,y in zip(ref[k]["estimate"],denom,strict=True)]
            for k in ("free","callout")}
    bad={k:[bool(v>.005) for v in results["none"][k]["estimate"]] for k in names}
    return dict(contrasts=results,share=ref["free"]["share"],rule=ref["free"]["clears"],
                incremental=ref["increment"]["clears"],oracle_share=shares,
                gate=not any(any(v) for v in bad.values()),none_excess=bad,holm=None)


def holm(a,d,b):
    """No interim claim. A missing or invalid family prevents a joint ruling."""
    require(a.get("gate") is True and d.get("gate") is True, "instrument not qualified")
    leads={"A1":(a["lead"]["share"],a["lead"]["both_positive"]),
           "D1":(d["share"],d["rule"]),"B1":(b["share"],b["rule"])}
    require(all(np.isfinite(p) and 1/2001<=p<=1 and isinstance(ok,(bool,np.bool_))
                for p,ok in leads.values()), "missing or invalid lead")
    verdict={}
    step=True
    for i,k in enumerate(sorted(leads,key=lambda key:(leads[key][0],key))):
        p,own=leads[k]
        bound=.05/(3-i)
        step=bool(step and p<=bound)
        verdict[k]=dict(share=p,alpha=bound,step=step,own=bool(own),met=bool(step and own))
    return verdict
