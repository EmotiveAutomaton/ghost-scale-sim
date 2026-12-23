"""This is a demonstration in a made world, not evidence about people."""
from copy import deepcopy
import numpy as np
from . import g
from .base import require, stream

NAMES = ("none", "node", "arrow")
DOSE = .25
CELL = dict(days=1,reliability=.7,size=0,world="none")


def design(rng):
    """Uncensored first outcome using the registered G tape, with three paired laws."""
    copies=[deepcopy(rng) for _ in NAMES]
    n=1678
    days=rng.geometric(1/6.23,n)
    who=np.repeat(np.arange(n),days)
    z=rng.normal(size=(n,1))
    measured=np.sqrt(.7)*z+np.sqrt(1-.7)*rng.normal(size=z.shape)
    cue=(rng.random((len(who),3))<.3).astype(float)
    lag=np.column_stack((np.zeros(len(who)),cue[:,:2]))
    level=g.intercept(g.TARGETS[0])+g.SD[0]*rng.normal(size=n)[who]
    slope=.5+g.SD[1]*rng.normal(size=n)[who]
    noise=rng.normal(size=cue.shape)
    shift=z[who,0]
    latent=[]
    checked=[]
    for name,tape in zip(NAMES,copies,strict=True):
        intercept=level+(.3*g.SD[0]*shift if name=="node" else 0)
        weight=slope+(.5*DOSE*shift if name=="arrow" else 0)
        y=(intercept[:,None]+weight[:,None]*cue+.125*lag+noise).ravel()
        starts,traits,pairs=g.diary(dict(CELL,world=name,size=DOSE if name=="arrow" else 0),tape)
        x,observed=pairs[0]
        require(np.array_equal(np.maximum(y,0.),observed) and np.array_equal(traits,measured)
                and np.array_equal(x[:,2],cue.ravel()) and np.array_equal(x[:,3],lag.ravel())
                and np.array_equal(starts[1:],3*days.cumsum()),"independent generator")
        latent.append(y)
        checked.append(observed)
    return starts,x,measured,z[:,0],np.stack(latent+checked,axis=1)


def slopes(x,y,starts):
    """Within-person residualization of the current cue against the lag."""
    def sums(m):
        return np.add.reduceat(m,starts[:-1],axis=0)
    a,b=x[:,2],x[:,3]
    n=np.diff(starts)
    cross=sums(a*b)-sums(a)*sums(b)/n
    aa=sums(a*a)-sums(a)**2/n
    bb=sums(b*b)-sums(b)**2/n
    ay=sums(a[:,None]*y)-(sums(a)/n)[:,None]*sums(y)
    by=sums(b[:,None]*y)-(sums(b)/n)[:,None]*sums(y)
    det=aa*bb-cross**2
    good=det*n>.0001
    result=(bb[:,None]*ay-cross[:,None]*by)[good]/det[good,None]
    for j in range(y.shape[1]):
        mask,truth=g.slopes(x,y[:,j],starts)
        require(np.array_equal(good,mask) and np.allclose(result[:,j],truth[:,0],rtol=0,atol=1e-10),
                "current slope")
    return good,result


def weighted(z,slopes,w):
    total=w.sum(1)
    require(np.all(total>1),"empty sample")
    mz=(w@z)/total
    divisor=w@(z*z)-total*mz*mz
    require((divisor>0).all(),"no trait dispersion")
    return ((w@(z[:,None]*slopes))-mz[:,None]*(w@slopes))/divisor[:,None]


def panel(cell,split,rep):
    t=stream("G",split,cell,"diary",rep)
    starts,x,traits,z,y=design(t)
    mask,sl=slopes(x,y,starts)
    require(np.allclose(sl[:,1],sl[:,0],atol=1e-10,rtol=0) and
            np.allclose(sl[:,2]-sl[:,0],.5*DOSE*z[mask],atol=1e-10,rtol=0),"planted difference")
    bootstrap=stream("G",split,cell,"resample",rep)
    n=len(z)
    weights=np.ones((2001,n))
    for a in range(1,2001,100):
        index=bootstrap.integers(n,size=(100,n))+np.arange(100)[:,None]*n
        weights[a:a+100]=np.bincount(index.ravel(),minlength=100*n).reshape(100,n)
    coef=weighted(traits[mask,0],sl,weights[:,mask])
    if split.endswith("pilot"):
        for j in range(6):
            alt,num=g.simple(x,y[:,j],starts,traits,weights)
            require(num==len(sl) and np.allclose(alt[:,0],coef[:,j],atol=1e-10,rtol=0),"pilot regression")
    return dict(terms=coef,support=len(sl),floor=np.mean(y[:,3:]==0,axis=0))


def describe(row):
    v=np.asarray(row["terms"])
    require(v.shape==(2001,6) and np.isfinite(v).all() and 1<row["support"]<=1678 and
            all(0<x<1 for x in row["floor"]) and np.allclose(v[:,0],v[:,1],rtol=0,atol=1e-10),
            "panel")
    lo,hi=np.quantile(v[1:],[.025,.975],axis=0)
    # Independent interpolation between order statistics 49/50 and 1949/1950.
    ordered=np.sort(v[1:],axis=0)
    require(np.allclose(lo,.025*ordered[49]+.975*ordered[50]) and
            np.allclose(hi,.975*ordered[1949]+.025*ordered[1950]),"order statistics")
    return v[0],(lo>0)|(hi<0)


def summary(rows):
    estimates,called=map(np.asarray,zip(*(describe(v) for v in rows)))
    require(np.array_equal(called[:,0],called[:,1]),"intercept changed latent call")
    result={}
    for k,name in enumerate(NAMES):
        u,v=called[:,k],called[:,k+3]
        raw,observed=estimates[:,k],estimates[:,k+3]
        result[name]=dict(uncensored=int(u.sum()),clipped=int(v.sum()),
                          gained=int((~u&v).sum()),lost=int((u&~v).sum()),latent=raw.mean(),
                          observed=observed.mean(),change=(observed-raw).mean(),
                          floor=np.mean([row["floor"][k] for row in rows]))
    return dict(table=result,mean_support=np.mean([v["support"] for v in rows]),
                gate=None if len(rows)!=200 else max(result["none"][x] for x in ("uncensored","clipped"))<=20)
