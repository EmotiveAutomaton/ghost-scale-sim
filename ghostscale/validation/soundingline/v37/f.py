"""This is a demonstration in a made world, not evidence about people."""
from itertools import product
import numpy as np
from .base import require, stream
from .mechanics import lifetime

ANSWERS=("do","decline","route","question")
PRICES=(.05,.1,.2)
LEVELS=(.5,.6,.7,.8,.9,1.)


def cells():
    for regret,loss,share,push,half,fee,accuracy in product(
            (0.,.2,.5,.8),(.5,1.,2.),(.5,.75,1.),(0.,.25,.5,1.),(1,4,12),PRICES,LEVELS):
        yield dict(regret=regret,loss=loss,share=share,push=push,half=half,fee=fee,accuracy=accuracy)


def optimal(cell,steps=60):
    """Independent backward choice for the follow-up, then forward occupancy."""
    r,k,p,share,push,fee=(cell[s] for s in ("regret","loss","accuracy","share","push","fee"))
    require(0<=r<=1 and 0<=p<=1 and 0<=push<=1 and 0<share<=1 and k>=0 and fee>=0, "dial")
    a=1-(1-p)/2
    def reward(x):
        return np.array([[1.,1.-r*k],[0.,0.],[x*share-(1-x)*.25, x-(1-x)*.25]])
    ordinary,asked=reward(p),reward(a)
    risks=.625*push*np.array([0.,1.,1-p])
    new_risks=.625*push*np.array([0.,1.,1-a])
    after=asked.argmax(0)
    immediate=np.vstack((ordinary,asked.max(0)-fee))
    continuation=np.zeros(steps+6)
    follow=np.zeros(steps,dtype=int)
    for j in reversed(range(steps)):
        choices=asked[:,1]+new_risks*(continuation[j+6]-continuation[j+1])
        follow[j]=int(choices.argmax())
        continuation[j]=continuation[j+1]+.1*(choices[follow[j]]-fee)
    # Move mass directly to the first eligible date after each opportunity.
    free=np.zeros((steps+6,4))
    free[0]=1.
    life=np.zeros(4)
    for j in range(steps):
        bill=np.r_[ordinary[:,1],asked[follow[j],1]-fee]
        chance=np.r_[risks,new_risks[follow[j]]]
        life+=.1*free[j]*bill
        unavailable=.1*free[j]*chance
        free[j+1]+=free[j]-unavailable
        free[j+6]+=unavailable
    result=np.column_stack([immediate,life])
    require(np.allclose(free[steps:].sum(axis=0),1,atol=1e-11,rtol=0),"lost eligibility")
    reference=lifetime(r,k,p,share,push,fee,steps)
    require(np.allclose(result,reference,atol=1.e-10,rtol=0),"backward price")
    return result, after, follow


def control(cell,scores):
    if cell["regret"]==0:
        require(np.all(scores[0]+1e-10>=scores.max(axis=0)), "F2 no regret")
    elif cell["push"]==0 and cell["accuracy"]==1:
        require(np.all(scores[2,1:]>scores[0,1:]+1e-10), "F2 perfect reading")


def tape(g,count,steps=60):
    u=g.random((5,count,steps))
    return dict(request=u[0]<.1, stress=.25+.75*u[1], regret=u[2],
                read=u[3], push=u[4])


def due_dates(data,half,renew):
    """Date of regret payment. Track each active obligation separately."""
    request=data["request"]
    n,steps=request.shape
    i,j=np.nonzero(request)
    stress=data["stress"][i,j].copy()
    due=j.copy()
    require(half>0,"half life")
    while True:
        pending=(stress>=.1)&(due<steps-1)
        if not pending.any():
            break
        due[pending]+=1
        stress[pending]*=2**(-1/half)
        if renew is not None:
            hits=np.flatnonzero(pending)
            changed=hits[renew.random(len(hits))<.1]
            stress[changed]=renew.uniform(.25,1.,len(changed))
    dates=np.full((n,steps),steps-1,dtype=int)
    dates[i,j]=due
    return dates


def simulate(cell,data,after,follow,renew=None):
    request,stress,regret,read,push=(data[k] for k in ("request","stress","regret","read","push"))
    n,steps=request.shape
    require(len(follow)==steps and all(x.shape==request.shape for x in data.values()), "tape")
    dates=due_dates(data,cell["half"],renew)
    loss=(regret<cell["regret"])*cell["loss"]
    paid=np.zeros((n,4,steps))
    bills=np.zeros((n,4))
    answered=np.zeros((n,4),dtype=int)
    votes=np.zeros((n,4,2))
    for kind in range(4):
        fee=cell["fee"] if kind==3 else 0.
        good=read<((1+cell["accuracy"])/2 if kind==3 else cell["accuracy"])
        for k in range(2):
            act=after[k] if kind==3 else kind
            if act==0:
                reward=1. if k==0 else 1.-loss
            elif act==1:
                reward=0.
            else:
                reward=np.where(good,cell["share"] if k==0 else 1.,-.25)
            votes[:,kind,k]=((reward-fee)*request).sum(axis=1)
        ready=np.zeros(n,dtype=int)
        for j in range(steps):
            act=int(follow[j]) if kind==3 else kind
            use=np.flatnonzero(request[:,j]&(ready<=j))
            if len(use)==0:
                continue
            answered[use,kind]+=1
            paid[use,kind,j]-=fee
            bills[use,kind]-=fee
            if act==0:
                paid[use,kind,j]+=1
                paid[use,kind,dates[use,j]]-=loss[use,j]
                bills[use,kind]+=1-loss[use,j]
                continue
            if act==2:
                win=use[good[use,j]]
                paid[win,kind,j]+=cell["share"]
                paid[win,kind,min(j+4,steps-1)]+=1-cell["share"]
                bills[win,kind]+=1.
                use=use[~good[use,j]]
                paid[use,kind,j]-=.25
                bills[use,kind]-=.25
            reject=use[push[use,j]<stress[use,j]*cell["push"]]
            ready[reject]=j+6
    life=paid.sum(axis=2)
    require(np.allclose(life,bills,rtol=0,atol=1e-10),"unsettled last decision")
    return dict(offers=request.sum(1),answered=answered,votes=votes,life=life,
                settlement_lag=np.sum((dates-np.arange(steps))*request,axis=1))


def aggregate(x,weights):
    n=len(x["offers"])
    denom=weights@x["offers"]
    require(np.all(denom>0) and weights.shape[1]==n,"no request denominator")
    two=(weights@x["votes"].reshape(n,-1)).reshape(-1,4,2)/denom[:,None,None]
    return np.concatenate((two,(weights@x["life"]/weights.sum(axis=1)[:,None])[:,:,None]),axis=2)


def panel(cell,split,rep):
    prices,after,follow=optimal(cell)
    control(cell,prices)
    count=40 if split.endswith("pilot") else 200
    data=tape(stream("F",split,cell,"lives",rep),count)
    renew=stream("F",split,cell,"renewal",rep) if split.startswith("renew") else None
    x=simulate(cell,data,after,follow,renew)
    g=stream("F",split,cell,"whole-lives",rep)
    weights=g.multinomial(count,np.full(count,1/count),size=2000)
    bootstrap=aggregate(x,weights)
    paired=bootstrap[:,1:]-bootstrap[:,:1]
    return dict(expected=prices,winners=prices.max(axis=0)-prices<=1e-10,
                question=prices[-1]-prices[:3].max(0),follow=follow,immediate=after,
                generated=aggregate(x,np.ones((1,count)))[0],
                versus_do=np.quantile(paired,[.025,.975],axis=0),lives=x)


def threshold(rows):
    require(len(rows)==6 and tuple(c["accuracy"] for c,r in rows)==LEVELS,"accuracy roster")
    require(len({tuple(sorted((k,v) for k,v in c.items() if k!="accuracy"))
                 for c,r in rows})==1,"pooled dials")
    result={}
    for j,name in ((1,"calm"),(2,"life")):
        result[name]=None
        for cell,row in rows:
            s=np.asarray(row["expected"])
            if s[2,j]>s[0,j]+1e-10:
                result[name]=dict(accuracy=cell["accuracy"],vote_loss=s[0,0]-s[2,0])
                break
    return result
