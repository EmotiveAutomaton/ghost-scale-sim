"""This is a demonstration in a made world, not evidence about people."""
import numpy as np
from ..v36.world import observe,physical
from .design import require,HIGHLIGHTS
from .stats import summary,crossed

REGIMES=("co-compressible-similar","orthogonal-dissimilar","competing-similar")
SIZE=256
STEPS=8


def features(k,overlap):
    return np.column_stack((np.full(k,np.sqrt(overlap)),np.sqrt(1-overlap)*np.eye(k)))


def fidelity(k,shared,overlap,slots=4):
    active=min(k,slots)
    return 1. if shared else active/k*(1-overlap)**(active-1)


def exact():
    values=[fidelity(6,True,.75),fidelity(6,False,0.),fidelity(6,False,.75)]
    require(np.allclose(values,[1.,2/3,1/96]),"S0 analytic")
    for shared,overlap,value in zip((True,False,False),(.75,0.,.75),values):
        x=features(6,overlap)
        product=x@x.T
        p=0.
        for i in range(6):
            p+=1 if shared else (i<4)*np.prod([1-product[i,j] for j in range(4) if j!=i])
        require(abs(value-p/6)<1e-12,"S0 matrix")
    return dict(fidelity=values,loss=1-np.array(values),overwrite=1-.25**3)


def plant(g,blocks,worlds):
    m=g.normal(size=(5,8))
    m/=np.linalg.norm(m,axis=0)
    n=blocks*worlds
    graph=dict(x=g.normal(size=(n,5)),eps=g.normal(0.,.1,(STEPS,n,5)),
               eta=g.normal(0.,.5,(STEPS+1,n,5)),responsive=g.random(n)<.5,mode=g.integers(0,3,n))
    return m,graph


def train(g,fits,k):
    # Fit the parent orientation by nearest compiled template to the mean training vector.
    angle=g.integers(SIZE,size=fits)*2*np.pi/SIZE
    observations=angle[:,None]+g.normal(0.,.12,(fits,32))
    center=np.angle(np.exp(1j*observations).mean(1))
    table=np.arange(SIZE)*2*np.pi/SIZE
    fitted=table[np.cos(center[:,None]-table).argmax(1)]
    clauses=g.normal(0.,.18,(fits,k,16)).mean(2)
    return fitted-angle,clauses


def recover(k,fit,block,g,repair=False):
    n=block.shape[1]
    draws=g.random((fit,n,3))
    active=min(k,4)
    # Each of the other occupied slots can independently overwrite the probed binding.
    cos=features(k,.75)
    overlap=0. if k==1 else (cos@cos.T)[0,1]
    if repair:
        lost=draws[:,:,0] < 1.-np.prod(1.-(cos@cos.T)[0,1:active])
    else:
        lost=(draws[:,:,:active-1]<overlap).any(2)
    keep=block<active
    return keep,lost


def evaluate(t,m,graph,errors,n,w):
    """Matched exogenous V36 sensing, motor coupling, hazards and actuator charges."""
    arms,fits=errors.shape[1:3]
    inverse=np.linalg.solve(m@m.T+.08*np.eye(5),m)
    x=np.broadcast_to(t["x"],(arms,fits,n*w,5)).copy()
    cost=np.zeros(x.shape[:-1])
    nats=cost.copy()
    post=cost.copy()
    for j,err in enumerate(errors):
        # observe() handles the V36 mixed-sensor lanes, with a common public noise tape.
        observed=x+observe(t,np.zeros_like(t["x"]),0. if j==0 else .5,j,1)
        request=-observed[...,:2]
        request*=.85/np.maximum(np.linalg.norm(request,axis=-1,keepdims=True),1.e-8)
        u,v=np.cos(err),np.sin(err)
        a0,a1=request[...,0],request[...,1]
        request=np.stack([a0*u-a1*v,a0*v+a1*u],axis=-1)
        motor=request@inverse[:2]
        x,loss=physical(x,motor,m,t["eps"][j],t["responsive"],1,graph)
        # Public reader predicts the correct one of two opposing actions.
        logloss=np.logaddexp(0.,-4*u)
        cost+=loss+.0125
        nats+=logloss
        if j>=STEPS//2:
            post+=loss+.0125
    return np.stack([v.reshape(arms,fits,n,w).mean(3) for v in
                     (cost/STEPS,nats/STEPS,post/(STEPS//2))],axis=-1)


def bindings(g,k,f,n,unlimited=False,repair=False):
    parent,residual=train(g,f,k)
    errors=[]
    available=[]
    for step in range(STEPS):
        # Each clause is equally likely to be requested. Slot order is independently shuffled.
        probe=g.integers(k,size=n)
        rank=g.integers(k,size=(f,n))
        keep,lost=recover(k,f,rank,g,repair)
        correct=parent[:,None]+residual[:,probe]
        flat=np.where(keep,correct,np.pi/2)
        incompatible=np.where(keep&lost,correct+np.pi,flat)
        limited=np.stack([correct,flat,incompatible])
        oracle=np.broadcast_to(correct,limited.shape)
        errors.append(np.concatenate((oracle if unlimited else limited,oracle)))
        available.append(np.stack([np.ones_like(keep),keep,keep&~lost]))
    return np.array(errors),np.mean(available,axis=(0,2,3))


def highlight(g,change,f,n,cutoff):
    """Cosine retrieval of the nearest pointers followed by detailed candidate evaluation."""
    center,_=train(g,f,1)
    codes=g.integers(SIZE,size=n)
    offsets=np.array([0,1,-1,2,-2,3,-3,4])
    order=(codes[:,None]+offsets)%SIZE
    # A fixed permutation gives nearby addresses distinct motor programs.
    actions=(np.arange(SIZE)*97)%SIZE
    history=np.zeros((f,n))
    bias=g.normal(0.,.55,(f,1))
    error=[]
    count=[]
    signals=[]
    for step in range(STEPS):
        switch=float(change and step>=STEPS//2)
        shift=g.normal(0.,.75,size=(1,n))+bias+switch*3.25
        target=np.rint(shift).astype(int)
        # Full scan finds the active target. The narrow reader sees only its highlighted list.
        # For a missed target use the closest available pointer in the address metric.
        distance=np.abs(offsets[None,None,:]-target[:,:,None])
        signal=history>cutoff
        delta=[]
        counts=[]
        for width in (256,2,4,8,None):
            width=np.where(signal,8,3) if width is None else np.full(target.shape,width)
            if (width==256).all():
                all_codes=np.arange(SIZE,dtype=np.int16)
                center_id=(codes+target)%SIZE
                dist=np.abs(center_id.astype(np.int16)[...,None]-all_codes)
                chosen=np.minimum(dist,SIZE-dist).argmin(-1)
            else:
                pos=np.where(np.arange(8)<width[...,None],distance,999).argmin(2)
                chosen=order[np.arange(n)[None,:],pos]
            truth=(codes+target)%SIZE
            diff=(actions[chosen]-actions[truth])*2*np.pi/SIZE
            delta.append(diff+center[:,None])
            counts.append(width)
        history=abs(shift)
        signals.append(history)
        error.append(delta)
        count.append(counts)
    return np.asarray(error),np.array(count),np.array(signals)


def panel(c,rng,resample,repair=False,shape=(16,16,50),cutoff=None):
    f,b,w=shape
    size=b*w
    m,t=plant(rng,b,w)
    if "k" in c:
        errors,fidelity_=bindings(rng,c["k"],f,size,repair=repair)
        info=dict(fidelity=fidelity_)
    else:
        errors,count,signals=highlight(rng,c["reversal"],f,size,cutoff if cutoff is not None else np.inf)
        info=dict(cost=count.mean(axis=(0,2,3))/SIZE,
                  surprise=np.quantile(signals[:4],.95),width=count.mean(axis=(2,3)))
    scored=np.stack([evaluate(t,m,True,errors,b,w),
                     evaluate(t,np.roll(m,1,axis=1),False,errors,b,w)],axis=1)
    # fit x block x transfer x policy x score
    raw=scored.transpose(2,3,1,0,4)
    if "k" in c:
        gap=np.ptp(raw[...,3:,:],axis=3)
        oracle=float(gap.max())
        one=float(np.ptp(raw[...,:3,:],axis=3).max())
        baseline=raw[...,1,0].mean((0,1))
        diff=np.stack([raw[...,1,0]-raw[...,0,0],raw[...,2,0]-raw[...,1,0]],axis=3)
        lead=diff/baseline[None,None,:,None]
        info.update(oracle=oracle,single=one,baseline=baseline)
    else:
        post=raw[...,2]
        # Widening has to save 85 percent of the gap between top-2 and full.
        spread=post[...,1]-post[...,0]
        improvement=post[...,1]-post[...,4]
        lead=np.stack([improvement-.85*spread,spread,improvement],axis=3)
    sim=crossed(lead,resample)
    return dict(raw=raw,mean=raw.mean((0,1)),estimate=summary(lead.mean((0,1)),sim),
                paired=sim,**info)
