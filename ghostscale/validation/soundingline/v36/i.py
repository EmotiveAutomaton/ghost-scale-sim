"""I. Independent makers, compulsory histories and the first free repair."""
import numpy as np
from .common import stream,tape,ridge,pick,softmax,nll


def prefixes(gen,n,layout,release="free",noise=.2,pressure=.8,history=4):
    skill=gen.uniform(.2,1.,n)
    ease=gen.uniform(-1,1,n)
    preference=gen.choice([-1.,1.],n)
    prior=gen.binomial(4,.3+.4*skill,n)/4
    effort=np.clip(pressure+gen.normal(0,.18,n),0,1)
    vigilance=gen.binomial(history,.3+.6*effort)/history
    inspected=gen.random((n,history))<vigilance[:,None]
    diagnostic=gen.random((n,history))<(.5+(.5-noise)*skill[:,None])
    locations=preference[:,None]*np.where(diagnostic,1.,-1.)
    if layout=="graph":
        locations*=np.where(gen.random((n,history))<.18,-1,1)
    if layout=="roles":
        locations*=-1
    destination=(locations*inspected).sum(1)/history
    cue=np.full(n,-1. if layout=="roles" else 1.)
    visible=np.stack([np.ones(n),skill,ease,effort,vigilance,prior,cue],1)
    extra=np.column_stack([visible,destination*cue])
    logit=1.5*preference*skill+.5*ease-.2*effort+.5*prior
    voluntary=gen.random(n)<1/(1+np.exp(-logit))
    compulsory=gen.random(n)<.95
    free=np.ones(n,bool)
    if release=="none":
        free[:]=False
    elif release=="uncertain":
        free=gen.random(n)<.5
    outcome=np.where(free,voluntary,compulsory).astype(int)
    return visible,extra,outcome,free,preference


def fit(job):
    x,h,y,_,_=prefixes(stream(job,"makers-train"),1024,"source")
    dx,dh,dy,_,_=prefixes(stream(job,"makers-dev"),512,"source")
    def estimate(mat,dev):
        coeff=ridge(mat,np.eye(2)[y])
        values=[1.,1.5,2.,2.5,3.,4.]
        scale=min(values,key=lambda s:nll(softmax(dev@coeff*s),dy).mean())
        return coeff*scale
    # Matched artificial twins. Swap only the additional inspection inside
    # identical-prefix pairs and repeat training and scale selection each time.
    null=stream(job,"restricted-pairs")
    train=np.repeat(x[:128],2,0)
    dev=np.repeat(dx[:128],2,0)
    test=np.repeat(dx[128:256],2,0)
    balanced=np.tile([0,1],128)
    target=balanced*2-1
    def trial(swaps):
        matrices=[]
        for base,row in zip((train,dev,test),swaps):
            matrices.append(np.column_stack([base,target*np.repeat(row,2)]))
        u,v,t=matrices
        w=ridge(u,np.eye(2)[balanced])
        scale=min((1.,1.5,2.,2.5,3.,4.),key=lambda z:nll(softmax(v@w*z),balanced).mean())
        return float(np.log(2)-nll(softmax(t@w*scale),balanced).mean())
    planted=trial(np.ones((3,128)))
    gains=np.array([trial(null.choice([-1,1],(3,128))) for _ in range(200)])
    return dict(base=estimate(x,dx),joint=estimate(h,dh),population=float(y.mean()),
                planted=planted,exchangeable_pairs=128,shuffle_gain=gains,
                calibration_tail=(1+int((gains>=planted).sum()))/201,
                margin_crossings=int((gains>.005).sum()))


def evaluate(job,model,layout,block,n):
    x,h,y,free,latent=prefixes(tape(job,layout,block),n,layout)
    base=softmax(x@np.array(model["base"]))
    p=softmax(h@np.array(model["joint"]))
    prior=np.tile([1-model["population"],model["population"]],(n,1))
    twins=h.copy()
    twins[:,-1]=0.
    before=softmax(twins@np.array(model["joint"]))
    other=softmax(twins.copy()@np.array(model["joint"]))
    assert np.array_equal(before,other)
    paired_correct=((before.argmax(1)==0).astype(int)+(other.argmax(1)==1).astype(int))/2
    conf=p.max(1)
    out=dict(candidate=nll(p,y),rival=nll(base,y),population=nll(prior,y),free=free,
        correct=p.argmax(1)==y,confidence=conf,brier=(p[:,1]-y)**2,
        covered=conf>=.7,covered_right=(conf>=.7)&(p.argmax(1)==y),
        motive=(np.sign(h[:,-1])==latent).astype(float),twin=paired_correct)
    for release in ("none","uncertain"):
        _,f,answer,ok,_=prefixes(tape(job,layout,block),n,layout,release)
        forecast=softmax(f@np.array(model["joint"]))
        out[release+"_free"]=ok
        out[release+"_loss"]=nll(forecast,answer)
    return out
