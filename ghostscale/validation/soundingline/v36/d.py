"""D. One remembered equality, revisable commitments and consequence regret."""
import numpy as np
from .common import stream,tape,ridge,pick
from .fixtures import project


def feasible(u,a,b,bound=1.,upper=False):
    # Euclidean projection with box constraints by a monotone multiplier search.
    a,u=np.asarray(a,float),np.asarray(u,float)
    if not np.isfinite(a).all() or not np.isfinite(u).all() or not np.any(a):
        raise ValueError("invalid constraint")
    clipped=u.clip(-bound,bound)
    if upper and a@clipped<=b:
        return clipped,True
    if abs(b)>bound*np.abs(a).sum()+1e-12:
        return np.zeros_like(u),False
    lo,hi=-1.,1.
    def value(lam):
        return (u-lam*a).clip(-bound,bound)
    while a@value(lo)<b-1e-12:
        lo*=2.
    while a@value(hi)>b+1e-12:
        hi*=2.
    for _ in range(90):
        mid=(lo+hi)/2
        if a@value(mid)>b:
            lo=mid
        else:
            hi=mid
    return value((lo+hi)/2),True


def panel(gen,n,layout):
    x=gen.uniform(-1,1,(8,n,3))
    target=gen.uniform(-.9,.9,(2,n))
    event=gen.integers(0,6,n)
    targets=np.broadcast_to(target[0],(8,n)).copy()
    targets[4:,event==2]=target[1,event==2]
    targets[:,event==0]=x[:,event==0,0]
    active=np.ones((8,n),bool)
    active[4:,event==3]=False
    active[:,event==5]=False
    second=np.broadcast_to(event==4,(8,n))
    if layout=="roles":
        x=x[:,:,[2,0,1]]
        targets[:,event==0]=x[:,event==0,0]
    carry=.7 if layout=="graph" else .45
    return x,targets,active,second,target[1],carry


def score(data,coef):
    x,b,on,two,b2,carry=data
    old=np.zeros_like(b)
    for j in range(8):
        old[j]=.35*(old[j-1] if j else 0)+.65*b[j]
    features=np.stack([x[:,:,0],b,old,np.ones_like(b)],2)
    desired=features@coef
    gap=b-x[:,:,0]
    out={}
    for arm in ("fast","scalar","pin","soft","recurrent","planner","direct","infer"):
        u=x.copy()
        if arm=="scalar":
            gain=np.clip(b/np.where(abs(x[:,:,0])>1e-8,x[:,:,0],1.),0,1)
            u*=np.where(on,gain,1)[:,:,None]
        if arm in ("pin","direct"):
            u[:,:,0]=np.where(on,b,x[:,:,0])
        if arm in ("soft","planner"):
            u[:,:,0]+=np.where(on,(.75 if arm=="soft" else .85)*gap,0)
        if arm in ("infer","recurrent"):
            u[:,:,0]=np.where(on,old if arm=="infer" else desired,x[:,:,0])
        if arm in ("direct","planner"):
            u[:,:,1]=np.where(two,b2,u[:,:,1])
        u=u.clip(-1,1)
        benefit=((x-u)**2).sum(2)
        error=on*(u[:,:,0]-b)
        miss=two*(u[:,:,1]-b2)
        consequence=error.copy()
        for j in range(1,8):
            consequence[j]+=carry*consequence[j-1]*on[j]
        loss=benefit+4*(consequence**2+miss**2)
        if arm in ("pin","infer"):
            loss+=.15*on
        out[arm]=loss.sum(0)
        if arm=="pin":
            out.update(occupancy=on.mean(0),pin_errors=(abs(error)>1e-10).sum(0),
                       secondary_miss=(abs(miss)>1e-10).sum(0),amplified=(abs(u[:,:,0])>abs(x[:,:,0])).mean(0),
                       immediate=benefit.sum(0),delayed=(loss-benefit).sum(0),
                       other_effect=((u[:,:,1:]-x[:,:,1:])**2).sum((0,2)),
                       free_restored=((~on)&(u[:,:,0]==x[:,:,0])).sum(0),free_count=(~on).sum(0))
    return out


def fit(job):
    x,b,on,two,b2,carry=panel(stream(job,"train"),256,"source")
    old=np.zeros_like(b)
    for j in range(8):
        old[j]=.35*(old[j-1] if j else 0)+.65*b[j]
    features=np.stack([x[:,:,0],b,old,np.ones_like(b)],2)
    coef=ridge(features[on],(.2*x[:,:,0]+.8*b)[on])
    dev=score(panel(stream(job,"dev"),256,"source"),coef)
    return dict(coef=coef,rival=pick({k:dev[k].mean() for k in ("fast","scalar","soft","recurrent","planner","direct")}))


def evaluate(job,model,layout,block,n):
    out=score(panel(tape(job,layout,block),n,layout),np.asarray(model["coef"]))
    return dict(candidate=out["pin"],rival=out[model["rival"]],**out)
