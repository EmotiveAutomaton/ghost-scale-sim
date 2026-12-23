"""This is a demonstration in a made world, not evidence about people."""
import numpy as np
from . import a, a_follow as af, follow_scores as scores, comparisons, follow
from .base import TRANSFERS, require, stream

PREFIX=(0,1,2,4,8,16,32,64)
REPEATS=64


def common(seen,actual,prior):
    """Use the last public observation with residuals fit on the prefix only."""
    x=np.concatenate((seen,np.ones((*seen.shape[:2],1))),axis=-1)
    result=[((actual[-1]-prior[-1])**2).sum(-1)]
    for n in PREFIX[1:]:
        design=x[:n].transpose(1,0,2)
        response=(actual[:n]-prior[:n]).transpose(1,0,2)
        t=design.transpose(0,2,1)
        weights=np.linalg.solve(t@design+.1*np.eye(3),t@response)
        pred=prior[-1]+np.einsum("ni,nio->no",x[-1],weights)
        result.append(((pred-actual[-1])**2).sum(-1))
    return np.stack(result)


def expand(tapes,r):
    def lift(t):
        out=t.copy()
        for name in ("x","mode","responsive"):
            out[name]=np.repeat(t[name],r,axis=0)
        for name in ("eta","eps"):
            out[name]=np.repeat(t[name],r,axis=1)
        return out
    return [lift(t) for t in tapes]


def series(tapes,k,angles,noise):
    n,r=angles.shape
    act,seen,prior,cost=[],[],[],[]
    for step in range(65):
        j=step%8
        if j==0:
            t=tapes[step//8]
            x=t["x"]
        y=af.observe(t,x,0. if j==0 else .5,j,1)
        observation=x[:,:2]+noise[step]
        u=af.direct(y,angles.ravel(),k,t["inverse"])
        require(np.allclose((u*u).sum(1),.85**2,rtol=0,atol=1e-12),"direct cost")
        act.append(u)
        seen.append(observation)
        prior.append(af.direct(observation,0.,k,t["inverse"]))
        x,c=af.physical(x,u,t["M"],t["eps"][j],t["responsive"],1,t["graph"])
        cost.append(c+.0125)
    arrays=[np.asarray(x) for x in (seen,act,prior)]
    err=af.predict(*arrays)
    last=common(*arrays)
    require(np.allclose(err[-1],last[-1],atol=1e-12,rtol=0),"last prefix")
    return dict(error=err.reshape(6,n,r),common=last.reshape(8,n,r),
                physical=np.mean(cost,axis=0).reshape(n,r),direct_price=.05*(.85**2+.25))


def fit(stage,cell,rep):
    _,blocks,n=a.SCHEDULE[stage][:3]
    data=[]
    for block in range(blocks):
        tapes,pop,public=af.inputs("A2",stage,cell["transfer"],rep,block,cell["namespace"],65)
        by_command={}
        for k in a.COMMANDS:
            r=1 if k else REPEATS
            low=-np.pi/(k or 4)
            left,right=pop.uniform(low,-low,(2,n,r))
            if k:
                right=left
            else:
                require(not np.array_equal(left,right),"coupled null")
            noise=public.normal(0.,.5,(65,n,2))
            expanded=tapes if k else expand(tapes,r)
            z=noise if k else np.repeat(noise,r,axis=1)
            arms={}
            for name,count,ang in (("shared",k,left),("private",0,right)):
                result=series(expanded,count,ang,z)
                if stage=="pilot":
                    reference=af.stranger(tapes,count,ang[:,0],noise)
                    for key in ("error","physical"):
                        require(np.allclose(result[key][...,0],reference[key],rtol=0,atol=1e-10),
                                "original single draw")
                arms[name]=result
            by_command[str(k)]=arms
        data.append(by_command)
    return data


def reduce(stage,cell,v):
    _,blocks,n=a.SCHEDULE[stage][:3]
    require(len(v)==blocks,"block coverage")
    raw=[]
    fixed=[]
    for block in v:
        orig={}
        last={}
        for k in a.COMMANDS:
            key=str(k)
            r=1 if k else REPEATS
            orig[key]={}
            for name in ("shared","private"):
                arm=block[key][name]
                x,y,z=map(lambda key:np.asarray(arm[key]),("error","common","physical"))
                require(x.shape==(6,n,r) and y.shape==(8,n,r) and z.shape==(n,r)
                        and min(x.min(),y.min(),z.min())>=0 and
                        np.allclose(x[-1],y[-1],atol=1e-12,rtol=0),"precision replicates")
                orig[key][name]=dict(error=x.mean(-1),physical=z.mean(-1),direct_price=arm["direct_price"])
                last[key+"-"+name]=y.mean((1,2))
        raw.append(orig)
        fixed.append(last)
    regular=scores.reduce_block("A2",stage,cell,raw)
    return regular,{key:np.stack([r[key] for r in fixed]) for key in fixed[0]}


def describe(means):
    def first(index):
        best=min(means[i] for i in index)
        return next(PREFIX[i] for i in index if means[i]<=best+.02)
    return dict(error=means,matched=first([PREFIX.index(n) for n in af.PREFIX]),
                extended=first(range(len(PREFIX))))


def tied(rows):
    require(len(rows)==len(PREFIX),"probe grid")
    return bool(all(np.max(np.abs(x["estimate"]))<=.02 for x in rows))


def outcome(stage,grid):
    if stage=="pilot":
        return dict(verified=len(grid),independent_angles=REPEATS)
    ns=grid[0][0]["namespace"]
    fit_count,blocks=a.SCHEDULE[stage][:2]
    original=scores.crossed("A2",stage,[(c,a0) for c,a0,b0 in grid])
    g=stream("A",follow.split("A2",stage),dict(namespace=ns),"crossed",0)
    draws=[g.multinomial(n,np.full(n,1/n),size=2000)/n for n in (fit_count,blocks)]
    by_transfer={c["transfer"]:f for c,o,f in grid}
    table={}
    for k in map(str,a.COMMANDS):
        def get(arm):
            return np.stack([by_transfer[t][k+"-"+arm] for t in TRANSFERS],axis=1)
        shared,private=get("shared"),get("private")
        gains=[comparisons.paired(d,draws,0.) for d in (private-shared).transpose(3,0,1,2)]
        require(np.allclose(gains[-1]["estimate"],original["table"][k]["gains"][-1]["estimate"],
                            atol=1e-10,rtol=0),"last contrast")
        table[k]=dict(gains=gains,shared=[describe(x) for x in shared.mean((0,2))],
                      private=[describe(x) for x in private.mean((0,2))])
    return dict(original=original,common=table,gate=original["gate"],
                common_gate=tied(table["0"]["gains"]))
