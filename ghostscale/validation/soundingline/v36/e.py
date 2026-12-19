"""E. Forecast the voluntary displacement before any offer or later cue."""
import numpy as np
from .common import stream,tape,softmax,nll,pick,ridge

MOVES=np.arange(-2,3)
ARMS=("pair","history","population","inverse","joint","sequence","no_action","no_bound","delayed")


def lives(gen,n,layout):
    t=60
    kind=gen.integers(0,5,n)
    onset=gen.integers(6,27,n)
    duration=gen.integers(4,17,n)
    sign=gen.choice([-1,1],n)
    latent=gen.normal(0,.65,(n,5))
    noise=gen.normal(0,.30,(n,t,5))
    measure=gen.normal(0,.36,(n,t,5))
    shift=gen.uniform(1.,2.,n)*sign
    coin=gen.random((n,t))
    licence=gen.integers(0,7,(n,1))
    question=gen.random((n,t))
    # Identical random prefix law before a private future diverges.
    age=np.arange(t)[None,:]-onset[:,None]
    current=(age>=0)&((age<duration[:,None])|(kind[:,None]==1))&(kind[:,None]<3)
    forced=(licence==0)&(age<0)
    stable=kind[:,None]==4
    permitted=np.ones((n,t,5),bool)
    permitted[:,:,3:] &= ~forced[:,:,None]
    permitted[:,:,0:2] &= ~(stable|((licence==1)&(age<0)))[:,:,None]
    permitted[:,:,3:] &= ~stable[:,:,None]
    effect=np.array([.55,-.4,.20,.12,-.08])
    if layout=="roles":
        effect=np.roll(effect,1)
    x=latent.copy()
    history=[]
    alpha=np.array([.45,.64,.96,.88,.81])
    for j in range(t):
        x=x*alpha+noise[:,j]
        if layout=="graph":
            x[:,2]+=.12*x[:,1]
        history.append(x.copy())
    state=np.stack(history,1)
    state+=current[:,:,None]*shift[:,None,None]*effect
    observed=state+measure
    estimated=state+.5*measure
    def features(x):
        return ((x[:,:,:,None]+effect[None,None,:,None]*MOVES)**2).sum(2)
    true_cost=features(estimated)
    scores=np.where(permitted,-2*true_cost,-1e6)
    p=softmax(scores)
    choice=np.minimum((coin[:,:,None]>p.cumsum(2)).sum(2),4)
    previous=np.full_like(choice,2)
    previous[:,1:]=choice[:,:-1]
    past=np.zeros_like(observed)
    for j in range(1,t):
        past[:,j]=.75*past[:,j-1]+.25*observed[:,j-1]
    cue=current*sign[:,None]+gen.normal(0,.5,(n,t))
    base=np.concatenate([observed,cue[:,:,None],np.ones((n,t,1))],2)
    hist=np.concatenate([base,past,np.eye(5)[previous]],2)
    full=np.concatenate([hist,permitted.astype(float)],2)
    return dict(base=base,hist=hist,full=full,allowed=permitted,choice=choice,features=features(observed),
                coin=question,kind=kind,shortfall=np.take_along_axis(true_cost,choice[:,:,None],2)[:,:,0],
                vote=gen.random((n,t)),refusal=gen.random((n,t)),answer=gen.random((n,t)))


def design(data,name):
    base={"pair":"base","history":"hist","sequence":"full","inverse":"hist",
          "joint":"full","no_bound":"hist","delayed":"full"}[name]
    x=data[base]
    if name in ("joint","inverse","no_bound"):
        x=np.concatenate([x,data["features"]],axis=-1)
    return x


def probabilities(data,name,arm):
    if name in ("population","no_action"):
        return np.broadcast_to(np.asarray(arm["prior"]),data["allowed"].shape)
    logits=design(data,name)@np.array(arm["w"])*arm["scale"]
    if name=="joint":
        logits=np.where(data["allowed"],logits,-1e6)
    return softmax(logits)


def fit(job):
    n=40 if job["stage"]=="pilot" else (96 if job["stage"]=="screen" else 256)
    tr=lives(stream(job,"training"),n,"source")
    dev=lives(stream(job,"development"),n,"source")
    models={}
    scores={}
    for arm in ARMS:
        if arm=="population":
            counts=np.bincount(tr["choice"].ravel(),minlength=5)+1.
            params={"prior":counts/counts.sum()}
        elif arm=="no_action":
            params={"prior":[.01,.01,.96,.01,.01]}
        else:
            x=design(tr,arm)
            y=tr["choice"]
            if arm=="delayed":
                x=x[:,:-4]
                y=y[:,4:]
            x=x.reshape(-1,x.shape[-1])
            y=np.eye(5)[y.ravel()]
            w=ridge(x,y)
            # Equal training passes for direct, sequence and constraint-aware readers.
            for _ in range(18):
                w+=.18*x.T@(y-softmax(x@w))/len(x)
            scales=[1.,2.,3.,4.,5.,6.]
            best=min(scales,key=lambda z:nll(probabilities(dev,arm,dict(w=w,scale=z)),dev["choice"]).mean())
            params={"w":w,"scale":best}
        models[arm]=params
        scores[arm]=nll(probabilities(dev,arm,params),dev["choice"]).mean()
    rival=pick({k:scores[k] for k in ("sequence","history","inverse","pair","population")})
    return dict(arms=models,rival=rival,development=scores)


def evaluate(job,model,layout,block,n):
    data=lives(tape(job,layout,block),n,layout)
    choice=data["choice"]
    probs={k:probabilities(data,k,v) for k,v in model["arms"].items()}
    scores={k:nll(p,choice).mean(1) for k,p in probs.items()}
    p=probs["joint"]
    best=p.argmax(2)
    zero=choice==2
    scores.update(correct=(best==choice).mean(1),sign=(np.sign(best-2)==np.sign(choice-2)).mean(1),
        magnitude=abs(abs(best-2)-abs(choice-2)).mean(1),zeros=zero.sum(1),
        false_nonzero=(zero&(best!=2)).sum(1),unauthorized=(~np.take_along_axis(data["allowed"],best[:,:,None],2)[:,:,0]).sum(1),
        shortfall=data["shortfall"].mean(1),zero_mass=p[:,:,2].mean(1),life_kind=data["kind"])
    for lag in (1,4,12):
        reverse=choice[:,lag:]!=choice[:,:-lag]
        scores[f"retract{lag}"]=reverse.mean(1)
        scores[f"censor{lag}"]=np.full(n,lag)
        scores[f"past_error_retract{lag}"]=(reverse&(best[:,:-lag]!=choice[:,:-lag])).mean(1)
        if lag==4:
            later=probs["delayed"][:,:-lag]
            scores["future_log_loss"]=nll(later,choice[:,lag:]).mean(1)
            retract_p=1-np.take_along_axis(later,choice[:,:-lag,None],2)[:,:,0]
            scores["retract_brier"]=((retract_p-reverse)**2).mean(1)
            scores["foresaw_retraction_missed_now"]=((retract_p>.5)&reverse&(best[:,:-lag]!=choice[:,:-lag])).mean(1)
    # A causal quota. Each five-decision interval offers at most one question.
    eligible=(np.arange(60)%5==0)[None,:]&(data["coin"]<.85)
    risk=np.minimum(p[:,:,:2].sum(2),p[:,:,3:].sum(2))
    for q in (.50,.65,.90):
        query=eligible&(risk>(1-q)+.05)
        refused=query&(data["refusal"]<.1)
        positive=choice>2
        answer=np.where(data["answer"]<q,positive,~positive)
        old=p[:,:,3:].sum(2)>.5
        result=np.where(query&~refused,answer,old)
        scores[f"questions{q}"]=query.sum(1)
        scores[f"refused{q}"]=refused.sum(1)
        scores[f"binary_cost{q}"]=((result!=positive)+.05*query).mean(1)
    return dict(candidate=scores["joint"],rival=scores[model["rival"]],**scores)
