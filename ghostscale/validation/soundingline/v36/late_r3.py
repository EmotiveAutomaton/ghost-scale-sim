"""D and E paired histories, fixed archived readers and priced questions."""
from itertools import product
import numpy as np
from . import d,e
from .common import tape,softmax,nll
from .bank import GRIDS

R3=GRIDS["R3"]
FIELDS=("joint","direct","unmasked_direct","without_ask","priced_ask",
        "risk_ask_cost","optimistic_cost","questions","refusals","eligible",
        "unavailable_proposals","zero","switch1","switch4","switch12",
        "pin","pin_rival","free_direct","secondary_misses","occupancy","release_count",
        "free_restored","boundary_violations","pre_offer_error","forecast_switch_missed_now")


def pattern(name,age):
    if name=="stable":
        return np.zeros_like(age)
    if name=="transient":
        return ((age>=0)&(age<4)).astype(float)
    if name=="durable":
        return (age>=0).astype(float)
    if name=="return":
        return np.where(age<0,0.,np.where(age<4,1.,-1.))
    raise ValueError("unknown event")


def entropy(p):
    p=np.asarray(p)
    return -(p*np.log(p.clip(1e-15))+(1-p)*np.log((1-p).clip(1e-15)))


def information(p,q):
    if not .5<=q<=1:
        raise ValueError("invalid question channel")
    return np.maximum(0.,entropy((1-q)+(2*q-1)*p)-entropy(q))


def clarify(p,choice,loss,answer,refusal,allowed,q,believed,refuse,rule="value"):
    """Only the scorer sees the choice or random draws. The mask is computed first."""
    if not (.5<=q<=1) or np.any((refuse<0)|(refuse>1)):
        raise ValueError("invalid channel or refusal")
    gain=(1-refuse)*information(p,believed)-.05
    ask=allowed & ((gain>0) if rule=="value" else ((p>.25)&(p<.75)))
    if np.max(ask.sum(1))>12:
        raise ValueError("question quota")
    denied=ask&(refusal<refuse)
    z=np.where(answer<q,choice>2,choice<=2)
    # Bayes update for the probability assigned to the realized class only.
    evidence=(1-believed)+(2*believed-1)*p
    prior_predictive=np.where(z,evidence,1-evidence)
    likelihood=np.where(z==(choice>2),believed,1-believed)
    adjustment=np.log(prior_predictive.clip(1e-15))-np.log(likelihood.clip(1e-15))
    cost=loss+.05*ask+np.where(ask&~denied,adjustment,0.)
    return cost.mean(1),ask.sum(1),denied.sum(1)


def histories(gen,n,layout,pins,event,hold):
    if pins not in R3["pins"] or hold not in R3["hold"]:
        raise ValueError("unregistered commitment")
    steps=60
    t=np.arange(steps)[None,:]-6
    sign=gen.choice([-1.,1.],(n,1))
    onset=pattern(event,t)*sign
    effect=np.array([.55,-.4,.2,.12,-.08])
    if layout=="roles":
        effect=np.roll(effect,1)
    x=gen.normal(0,.65,(n,5))
    eps=gen.normal(0,.30,(steps,n,5))
    measure=gen.normal(0,.36,(n,steps,5))
    states=[]
    for j in range(steps):
        x=x*np.array([.45,.64,.96,.88,.81])+eps[j]
        if layout=="graph":
            x[:,2]+=.12*x[:,1]
        states.append(x.copy())
    state=np.stack(states,1)
    state[:,:,0]+=1.6*onset
    observed=state+measure
    cue=onset+gen.normal(0,.5,(n,steps))
    active=(t>=0)&(t<hold)
    bound=gen.choice([-1,1],(n,1))
    legal=np.ones((n,steps,5),bool)
    if pins:
        legal[:,:,:2]&=~(active&((bound<0)|(pins==2)))[:,:,None]
        legal[:,:,3:]&=~(active&((bound>0)|(pins==2)))[:,:,None]
    def features(z):
        return ((z[:,:,:,None]+effect[None,None,:,None]*e.MOVES)**2).sum(2)
    prob=softmax(np.where(legal,-2*features(state+.5*measure),-1e6))
    uniform=gen.random((n,steps))
    y=(uniform[:,:,None]>prob.cumsum(2)).sum(2).clip(0,4)
    if not np.take_along_axis(legal,y[:,:,None],2).all():
        raise ValueError("infeasible intended move")
    past=np.zeros_like(observed)
    previous=np.full_like(y,2)
    previous[:,1:]=y[:,:-1]
    for j in range(1,steps):
        past[:,j]=.75*past[:,j-1]+.25*observed[:,j-1]
    base=np.concatenate([observed,cue[:,:,None],np.ones((n,steps,1))],2)
    hist=np.concatenate([base,past,np.eye(5)[previous]],2)
    return dict(base=base,hist=hist,full=np.concatenate([hist,legal.astype(float)],2),
                features=features(observed),allowed=legal,choice=y,
                answer=gen.random((n,steps)),refusal=gen.random((n,steps)))


def pin_trial(gen,n,layout,pins,event,hold,model):
    x=gen.uniform(-1,1,(8,n,3))
    x[:,:,0]=np.clip(x[:,:,0]+pattern(event,np.arange(8)[:,None])*gen.choice([-1.,1.],n)*.65,-1,1)
    if layout=="roles":
        x=x[:,:,[2,0,1]]
    b=gen.uniform(-.9,.9,n)
    b2=gen.uniform(-.9,.9,n)
    on=np.broadcast_to((np.arange(8)[:,None]<hold)&(pins>0),(8,n))
    return d.score((x,np.broadcast_to(b,on.shape),on,on&(pins==2),b2,
                    .7 if layout=="graph" else .45),np.asarray(model["coef"]))


def evaluate(job,model,layout,block,n):
    pins,event,hold=job["levels"]
    spec=dict(job,variant="late-R3-common",family="E")
    tr=histories(tape(spec,layout,block,"life"),n,layout,pins,event,hold)
    pin=pin_trial(tape(dict(spec,family="D"),layout,block,"relation"),n,layout,
                  pins,event,hold,model["D"])
    y=tr["choice"]
    legal=tr["allowed"]
    def forecast(name):
        return e.probabilities(tr,name,model["E"]["arms"][name])
    p=forecast("joint")
    base=forecast(model["E"]["rival"])
    direct=base*legal
    direct=direct/direct.sum(2,keepdims=True).clip(1e-15)
    joint_loss=nll(p,y)
    first=joint_loss.mean(1)
    control=nll(direct,y).mean(1)
    unmasked=nll(base,y).mean(1)
    conflict=~np.take_along_axis(legal,base.argmax(2)[:,:,None],2)[:,:,0]
    error=p.argmax(2)!=y
    later=forecast("delayed")[:,:-4]
    changed=1-np.take_along_axis(later,y[:,:-4,None],2)[:,:,0]
    missed=((changed>.5)&error[:,:-4]&(y[:,4:]!=y[:,:-4])).mean(1)
    boundary=(~np.take_along_axis(legal,p.argmax(2)[:,:,None],2)[:,:,0]).sum(1)
    if boundary.any():
        raise ValueError("authorization boundary")
    offered=np.broadcast_to(np.arange(60)%5==1,y.shape)
    positive=p[:,:,3:].sum(2)
    switches=[(y[:,k:]!=y[:,:-k]).mean(1) for k in (1,4,12)]
    rows={}
    for q,law in product(R3["reliability"],R3["refusal"]):
        refusal={"none":np.zeros_like(positive),"random":np.full_like(positive,.25),
                 "conflict":np.where(conflict,.75,.05)}[law]
        args=positive,y,joint_loss,tr["answer"],tr["refusal"],offered,q
        priced,questions,denied=clarify(*args,q,refusal)
        risk=clarify(*args,q,refusal,"risk")[0]
        optimistic=clarify(*args,.9,refusal)[0]
        if q==.5 and (questions.any() or not np.array_equal(priced,first)):
            raise ValueError("independent answer acquired value")
        rows[f"q{q}-{law}"]=np.stack([first,control,unmasked,first,priced,risk,optimistic,
             questions,denied,offered.sum(1),conflict.sum(1),(y==2).sum(1),*switches,
             pin["pin"],pin[model["D"]["rival"]],pin["direct"],pin["secondary_miss"],
             pin["occupancy"],pin["free_count"],pin["free_restored"],boundary,error.mean(1),missed])
    return rows
