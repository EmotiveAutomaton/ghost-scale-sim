"""This is a demonstration in a made world, not evidence about people."""
import numpy as np
from . import a, a_follow as af, comparisons, follow
from .base import TRANSFERS, stream, require

LIFE=32
READERS=(0,45)
TARGETS=("smooth","0","45")


def rays(turn):
    theta=np.pi*(1+2*np.arange(4))/4+np.deg2rad(turn)
    return np.stack((np.cos(theta),np.sin(theta)),1)


def nearest(x,code):
    return np.round(-x[:,:2]@code.T,14).argmax(1)


def target(x,world):
    if world=="smooth":
        return a.requests(x,0)
    code=rays(int(world))
    return np.where((x[:,:2]**2).sum(1,keepdims=True)==0,0.,.85*code[nearest(x,code)])


def learn(tapes,turn,world,seeded,noise):
    code=rays(turn)
    n=noise.shape[1]
    prior=8. if seeded else 0.
    mass=np.full((n,4),prior)
    total=prior*.85*np.broadcast_to(code,(n,4,2)).copy()
    charges=[]
    rows=np.arange(n)
    for i,err in enumerate(noise):
        j=i%8
        if not j:
            t=tapes[i//8]
            x=t["x"]
        y=af.observe(t,x,.5 if j else 0.,j,1)
        idx=nearest(y,code)
        u=total[rows,idx]/np.maximum(mass[rows,idx,None],1.)
        u*=.85/np.maximum(.85,np.linalg.norm(u,axis=1,keepdims=True))
        wanted=target(x,world)
        residual=np.sum((wanted-u)**2,axis=1)
        x,physical=af.physical(x,u@t["inverse"][:2],t["M"],t["eps"][j],t["responsive"],1,t["graph"])
        charges.append(np.column_stack((physical,np.full(n,.0125),residual)))
        total[rows,idx]+=wanted+err
        mass[rows,idx]+=1.
    return np.asarray(charges)


def fit(stage,c,r):
    _,blocks,n=a.SCHEDULE[stage][:3]
    values=[]
    for b in range(blocks):
        tapes,pop,_=af.inputs("A3",stage,c["transfer"],r,b,c["namespace"],LIFE)
        noise=pop.normal(0.,.1,(LIFE,n,2))
        arms=[]
        for world in TARGETS:
            for turn in READERS:
                for seeded in (0,1):
                    price=learn(tapes,turn,world,seeded,noise)
                    component=price.mean(0)
                    steps=price.sum(2).mean(1)
                    if stage=="pilot" and not turn and world!="45":
                        old=af.learner(tapes,0 if world=="smooth" else 4,LIFE,0 if seeded else None,False,noise)
                        require(np.allclose(component,old["components"],atol=1e-10,rtol=0) and
                                np.allclose(steps,old["step"],atol=1e-10,rtol=0),"original learner")
                    arms.append(dict(components=component,steps=steps))
        values.append(arms)
    return values


def reduce(stage,values):
    _,blocks,n=a.SCHEDULE[stage][:3]
    costs=np.array([[r["components"] for r in block] for block in values])
    steps=np.array([[r["steps"] for r in block] for block in values])
    require(costs.shape==(blocks,12,n,3) and steps.shape==(blocks,12,LIFE)
            and np.isfinite(costs).all() and costs.min()>=0 and np.allclose(costs[...,1],.0125)
            and np.allclose(costs.sum(-1).mean(-1),steps.mean(-1),rtol=0,atol=1e-10),"costs")
    return costs.mean(2).reshape(blocks,3,2,2,3)


def interaction(savings):
    require(savings.shape[-2:]==(3,2),"target and orientation")
    aligned=(savings[...,1,0]+savings[...,2,1])/2
    rotated=(savings[...,1,1]+savings[...,2,0])/2
    return aligned-rotated


def outcome(stage,grid,ns):
    if stage=="pilot":
        return dict(checked=sum(len(x) for x in grid.values()))
    m,b=a.SCHEDULE[stage][:2]
    rng=stream("A",follow.split("A3",stage),dict(namespace=ns),"crossed",0)
    draws=[rng.multinomial(n,np.ones(n)/n,size=2000)/n for n in (m,b)]
    costs=np.stack([grid[t] for t in TRANSFERS],axis=1)
    require(costs.shape==(m,2,b,3,2,2,3),"grid")
    avg=costs.mean((0,2))
    gain=costs[...,0,:].sum(-1)-costs[...,1,:].sum(-1)
    def summarize(x):
        return comparisons.paired(x,draws,0.)
    alignment=interaction(gain)
    difference=gain[...,0]-gain[...,1]
    require(np.allclose(2*alignment,difference[...,1]-difference[...,2],rtol=0,atol=1e-10),
            "difference of effects")
    return dict(alignment=summarize(alignment),smooth_turn=summarize(-difference[...,0]),
                rows=[dict(target=t,reader=k,components=avg[:,i,j],gain=summarize(gain[...,i,j]))
                      for i,t in enumerate(TARGETS) for j,k in enumerate(READERS)])
