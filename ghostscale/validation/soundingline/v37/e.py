"""This is a demonstration in a made world, not evidence about people."""
from itertools import product
import numpy as np
from .base import require, stream

WORLDS=("none","terse","variable","state","style","direct","mixed")


def cells():
    for people,n,median,mirror in product((1000,3000),(5000,20000,60000),(1,6,24),(0,.3)):
        common=dict(writers=people,incidents=n,median=median,mirror=mirror)
        for world in WORLDS:
            if world=="variable" and mirror:
                continue
            for size in ((0,) if world in WORLDS[:3] else (.25,.5,1.)):
                for half in ((1,6,24) if world in ("state","mixed") else (6,)):
                    yield dict(**common,world=world,size=size,half=half)


def generate(cell,g):
    p,n=cell["writers"],cell["incidents"]
    world=cell["world"]
    require(world in WORLDS and p>1 and n>0,"writer design")
    mu=g.normal(18,4,p)
    w=g.integers(p,size=n)
    propensity=np.clip(.3-.1*(mu[w]-18)/4,.05,.95) if world=="terse" else .3
    u=(g.random(n)<propensity).astype(float)
    loggap=np.log(cell["median"])+1.5*g.normal(size=n)
    if cell.get("mixture"):
        loggap+=g.choice([-1,1],n)*np.log(4)
    band=np.where(loggap<0,0,np.where(loggap>np.log(24),2,1))
    direct=g.random(n)<(.8-.5*np.clip(loggap/np.log(24),0,1))
    i=mu[w]+6*g.normal(size=n)
    k=18+6*g.normal(size=n)-2*u
    mirror=np.where(direct&(band==0),.5,.1) if world=="variable" else cell["mirror"]
    state=np.exp2(-np.exp(loggap)/cell["half"])
    if world=="state":
        effect=state
    elif world=="mixed":
        effect=np.where(g.permutation(p)[w]<p//2,state,1.)
    elif world=="direct":
        effect=direct
    else:
        effect=1.
    j=mu[w]+6*g.normal(size=n)+mirror*(k-18)-cell["size"]*u*effect
    return w,u,i,k,j,loggap,band,direct


def gram(w, columns, p):
    """One centered cross-product per writer. No partial-incident resampling."""
    counts=np.bincount(w,minlength=p)
    x=np.column_stack(columns).astype(float)
    for col in x.T:
        avg=np.bincount(w,weights=col,minlength=p)/np.maximum(1,counts)
        col-=avg[w]
    i,j=np.triu_indices(x.shape[1])
    return np.column_stack([np.bincount(w,weights=x[:,a]*x[:,b],minlength=p)
                            for a,b in zip(i,j)]),i,j


def cross(moments,weights):
    data,i,j=moments
    sums=weights@data
    mat=np.empty((len(sums),i[-1]+1,i[-1]+1))
    mat[:,i,j]=mat[:,j,i]=sums
    return mat


def regress(mat,indices):
    sub=mat[:,indices][:,:,indices]
    y=mat[:,indices,-1:]
    try:
        return np.linalg.solve(sub,y)[:,:,0]
    except np.linalg.LinAlgError:
        out=np.full((len(mat),len(indices)),np.nan)
        good=np.linalg.matrix_rank(sub)==len(indices)
        out[good]=np.linalg.solve(sub[good],y[good])[:,:,0]
        return out


def estimate(data,p,weights):
    w,u,i,k,j,loggap,band,direct=data
    pooled=cross(gram(w,[u,i,k,loggap,j],p),weights)
    shift=regress(pooled,[0,1,2,3])[:,0]
    omitted=regress(pooled,[0,1,3])[:,0]
    def bands(keep):
        b=(band[:,None]==np.arange(3)).astype(float)
        x=np.column_stack([b*u[:,None],b[:,:2],i,loggap,k,k*b[:,0],k*b[:,2],j])
        s=cross(gram(w[keep],x[keep].T,p),weights)
        return regress(s,list(range(10))),regress(s,list(range(8)))
    full,shared=bands(np.ones(len(u),bool))
    restricted,restricted_shared=bands(direct)
    result=dict(shift=shift,omitted=omitted)
    for name,q in zip(("band","common","direct","direct_common"),(full,shared,restricted,restricted_shared)):
        result[name]=q[:,0]-q[:,2]
        for a,key in enumerate(("early","middle","late")):
            result[name+"_"+key]=q[:,a]
    return result


def run(cell,g,bootstrap):
    p=cell["writers"]
    data=generate(cell,g)
    weights=np.ones((2001,p))
    for k in range(1,2001,100):
        index=bootstrap.integers(p,size=(100,p))+np.arange(100)[:,None]*p
        weights[k:k+100]=np.bincount(index.ravel(),minlength=p*100).reshape(100,p)
    stats=estimate(data,p,weights)
    def interval(v):
        return [float(v[0]),*np.quantile(v[1:],[.025,.975]).tolist()] if np.isfinite(v).all() else None
    values={k:interval(v) for k,v in stats.items()}
    calls={k:None if v is None else bool(v[0]<0 and v[2]<0)
           for k,v in values.items() if k in ("shift","omitted","band","common","direct","direct_common")}
    calls["style"]=None if values["shift"] is None or values["band"] is None else bool(
        calls["shift"] and max(abs(x) for x in values["band"][1:]) < abs(values["shift"][0])*.5)
    return dict(values=values,calls=calls,observed_writers=int(len(np.unique(data[0]))),
                bands=np.bincount(data[-2],minlength=3),direct_bands=np.bincount(data[-2][data[-1]],minlength=3))


def exact():
    x=np.array(list(product(range(2),(-1.,1.),(-1.,1.),(-2.,-1.,1.,2.,4.,5.),(0,1))))
    w,u,i,t,k=x.T
    band=np.digitize(t,[0.,3.])
    y=20+4*w+.3*i+.2*k+.1*t-u*np.array([1.,.5,.25])[band]
    data=(w.astype(int),u,i,k,y,t,band,np.ones(len(t),bool))
    truth=estimate(data,2,np.ones((1,2)))
    expected=dict(shift=-7/12,band=-.75,direct=-.75,common=-.75)
    for key,v in expected.items():
        require(abs(truth[key][0]-v)<1e-10,"hand shift")
    empty=estimate((*data[:4],y+u*np.array([1.,.5,.25])[band],*data[5:]),2,np.ones((1,2)))
    require(abs(empty["shift"][0])<1e-10,"empty shift")
    return expected


def panel(cell,split,rep):
    return run(cell,stream("E",split,cell,"incidents",rep),stream("E",split,cell,"writers",rep))
