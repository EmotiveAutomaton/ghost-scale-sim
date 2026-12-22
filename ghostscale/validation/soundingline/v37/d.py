"""This is a demonstration in a made world, not evidence about people."""
import numpy as np

from ..v36.common import softmax
from .base import require, stream

MOVES=np.arange(-2,3,dtype=float)
WEIGHTS=(1.,2.,4.,8.)
NAMES=("plain","callout","horizon","free","oracle","combined")
WORLDS=("attended","horizon","none")
GOAL=np.array([1.,-1.,0.,0.,0.])


def scene(g,transfer,n,length=60,count=None):
    require(transfer in ("roles","graph") and length in (60,160) and n>0, "scene")
    require((length==60 and count is None) or
            (length==160 and count in (1,2,4,8,16)), "callout design")
    matrix=np.diag([.45,.64,.96,.88,.81])
    effect=np.array([.55,-.4,.20,.12,-.08])
    if transfer=="graph":
        matrix[2,1]+=.12*matrix[1,1]
    else:
        effect=np.roll(effect,1)
    x=g.normal(0.,.65,(n,5))
    state=[]
    for _ in range(length):
        x=x@matrix.T+g.normal(0.,.30,(n,5))
        state.append(x)
    state=np.stack(state,1)
    eps=g.normal(0.,.36,state.shape)
    opportunity=g.random((n,length))
    if count is None:
        calls=opportunity<.1
    else:
        calls=np.argsort(np.argsort(opportunity,axis=1),axis=1)<count
        require((calls.sum(1)==count).all(),"callout roster")
    return dict(matrix=matrix,effect=effect,private=state+.5*eps,public=state+eps,
                calls=calls,sign=g.choice([-1.,1.],n),
                onset=g.integers(length//4,3*length//4+1,n),
                coins=g.random((3,n,length)))


def quadratic(t,key):
    """Cost by move up to a constant. Noise variance terms cancel in comparisons."""
    state,eff=t[key],t["effect"]
    result=[]
    area=0.
    linear=np.zeros(state.shape[:2])
    aim=0.
    for j in range(4):
        area+=eff@eff
        linear+=state@eff
        aim+=GOAL@eff
        if j in (0,3):
            result.append((area*MOVES**2+2*linear[...,None]*MOVES,2*aim*MOVES))
        state=state@t["matrix"].T
        eff=t["matrix"]@eff
    return result


def generate(t,world,cut):
    require(world in WORLDS,"law")
    n,length=t["calls"].shape
    (now,a),(future,b)=quadratic(t,"private")
    habit=t["sign"].copy()
    previous=np.full(n,-np.inf)
    outcome=np.empty((n,length),int)
    attention=np.empty_like(outcome,bool)
    surprise=np.empty_like(outcome,float)
    rows=np.arange(n)
    for j in range(length):
        new=(j+1>=t["onset"]) & (world!="none")
        goal=np.where(new,-t["sign"],t["sign"])
        default=now[:,j]-habit[:,None]*a
        if world=="horizon":
            cost=future[:,j]-goal[:,None]*b
            saving=cost[rows,default.argmin(1)]-cost.min(1)
            use=saving>.15
        else:
            use=((t["calls"][:,j]&(t["coins"][0,:,j]<.8))|
                 ((previous>cut)&(t["coins"][1,:,j]<.5)))
        active=np.where(use,goal,habit)
        prob=softmax(-2*(now[:,j]-active[:,None]*a))
        act=(t["coins"][2,:,j,None]>prob.cumsum(1)).sum(1).clip(0,4)
        previous=-np.log(softmax(-2*default)[rows,act].clip(1.e-300))
        habit=habit+.25*use*(goal-habit)
        outcome[:,j],attention[:,j],surprise[:,j]=act,use,previous
    return dict(action=outcome,attended=attention,charge=attention.sum(1)*.15,
                surprise=surprise,final_habit=habit)


def public_horizon(t,action):
    (now,a),(future,b)=quadratic(t,"public")
    marker=np.zeros_like(action,bool)
    for sign in (-1.,1.):
        near=(now-sign*a).argmin(2)
        far=(future-sign*b).argmin(2)
        marker|=(near!=far)&(far==action)
    return marker


def forecast(action,weight):
    """Use only earlier rows in every predictive probability."""
    n,length=action.shape
    require(weight.shape==action.shape and (weight>=1).all() and
            (action>=0).all() and (action<5).all(), "reader input")
    indicators=np.eye(5)[action]*weight[...,None]
    counts=np.ones((n,length,5))
    counts[:,1:]+=indicators[:,:-1].cumsum(1)
    return np.log(counts.sum(2))-np.log(np.take_along_axis(counts,action[...,None],2)[...,0])


def stable_thresholds(t):
    x=generate(t,"none",np.inf)
    plain=forecast(x["action"],np.ones_like(x["action"]))
    return dict(surprise=float(np.quantile(x["surprise"],.95)),
                free=float(np.quantile(plain,.95)))


def readers(action,calls,attended,horizon,residual_cut,weights):
    plain=forecast(action,np.ones_like(action))
    marker=dict(callout=calls,horizon=horizon,free=plain>residual_cut,oracle=attended)
    require(all(w in WEIGHTS for w in weights.values()) and
            set(weights)==set(NAMES[1:]),"weights")
    effect={k:np.where(m,weights[k],1.) for k,m in marker.items()}
    effect["combined"]=effect["callout"]*np.where(horizon,weights["combined"],1.)
    losses={k:forecast(action,w) for k,w in effect.items()}
    losses["plain"]=plain
    return {name:losses[name][:,action.shape[1]//2:].mean(1) for name in NAMES}


def development(t,world,cut):
    x=generate(t,world,cut["surprise"])
    action=x["action"]
    mark=public_horizon(t,action)
    plain=forecast(action,np.ones_like(action))
    scores={}
    for k,m in (("callout",t["calls"]),("horizon",mark),
                ("free",plain>cut["free"]),("oracle",x["attended"])):
        scores[k]=[forecast(action,np.where(m,w,1.))[:,action.shape[1]//2:].mean() for w in WEIGHTS]
    scores["combined"]=[[forecast(action,np.where(t["calls"],p,1.)*np.where(mark,w,1.))
                           [:,action.shape[1]//2:].mean() for w in WEIGHTS] for p in WEIGHTS]
    return scores


def lock(rows):
    require(len(rows)==40,"development panels")
    loss={k:np.mean([r[k] for r in rows],axis=0) for k in NAMES[1:]}
    require(all(np.isfinite(v).all() for v in loss.values()),"development prices")
    index=int(loss["callout"].argmin())
    loss["combined"]=loss["combined"][index]
    return {k:WEIGHTS[int(v.argmin())] for k,v in loss.items()}


def evaluate(t,world,cut,weights):
    obs=generate(t,world,cut["surprise"])
    action=obs["action"]
    scores=readers(action,t["calls"],obs["attended"],public_horizon(t,action),cut["free"],weights)
    return dict(scores=scores,action=action,attended=obs["attended"],charges=obs["charge"])


def d3(cell,split,rep,cut,weights):
    n=cell["users"]
    require(n in (80,200,800),"agent count")
    t=scene(stream("D",split,cell,"lives",rep),cell["transfer"],n,160,cell["count"])
    obs=generate(t,"attended",cut["surprise"])
    action=obs["action"]
    plain=forecast(action,np.ones_like(action))
    call=forecast(action,np.where(t["calls"],weights["callout"],1.))
    diff=(plain[:,80:]-call[:,80:]).mean(1)
    g=stream("D",split,cell,"whole-agents",rep)
    limits=np.quantile(g.choice(diff,(2000,n)).mean(1),[.025,.975])
    return dict(by_agent=diff,limits=limits,positive=bool(limits[0]>0),
                charges=obs["charge"],observed=t["calls"].sum(1))
