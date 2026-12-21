"""This is a demonstration in a made world, not evidence about people."""
from itertools import product
import numpy as np
from numba import njit
from scipy.special import gammaln, logsumexp
from .base import require, stream

WORLDS=("own","crowd","smooth","none")
METHODS=("static","hmm","switch")
REF=dict(noise=1.,stride=1,length=80,speed=.25)


def pilots():
    m=moments(.25)
    return [dict(REF,world=w,moments=m) for w in WORLDS]


def grid(speed=.25):
    for noise,stride,length,w in product((.5,1.,2.),(1,10,40),(20,40,80,200),WORLDS):
        yield dict(noise=noise,stride=stride,length=length,world=w,speed=speed)


@njit(cache=False)
def path(shocks,errors,step,crowd,stride,burn):
    n,length,_=errors.shape
    out=np.empty_like(errors)
    for i in range(n):
        q=np.zeros(4)
        active=-1
        for t in range(burn+(length-1)*stride+1):
            for k in range(4):
                q[k]+=shocks[i,t,k]
            veto=crowd and q[0]+q[1]+q[2]>2
            if active>=0 and (q[active]<.1 or (active==3 and veto)):
                active=-1
            if active<0 or crowd:
                for k in range(4):
                    if q[k]<1 or (k==3 and veto):
                        continue
                    if active<0:
                        active=k
                    elif (not crowd or active>=2 or k<2) and (
                        q[k]>q[active] or (crowd and k<2 and active>=2 and q[k]==q[active])):
                        active=k
            if t>=burn and (t-burn)%stride==0:
                j=(t-burn)//stride
                for k in range(4):
                    out[i,j,k]=errors[i,j,k]+.5*q[k]+(1. if k==active else (.2 if active>=0 else 0.))
            if active>=0:
                q[active]=max(0.,q[active]-step)
    return out


def modes(g,cell,n=500):
    length=cell["length"]
    stride=cell["stride"]
    burn=200
    shocks=g.integers(0,200,size=(n,burn+stride*(length-1)+1,4),dtype=np.uint8)
    shocks=np.where(shocks<4,shocks+1,0).astype(np.uint8)
    error=g.normal(0,cell["noise"],(n,length,4))
    return path(shocks,error,cell["speed"],cell["world"]=="crowd",stride,burn)


def moments(speed):
    # Independent excluded, noiseless own panels. Add the known sensor variance analytically.
    cell=dict(REF,noise=0.,world="own",speed=speed)
    count=0
    sx=np.zeros(4)
    ss=np.zeros((4,4))
    lag=np.zeros((4,4))
    for i in range(40):
        v=modes(stream("C","moment",cell,"own",i),cell)
        flat=v.reshape(-1,4)
        sx+=flat.sum(0)
        ss+=flat.T@flat
        lag+=v[:,:-1].reshape(-1,4).T@v[:,1:].reshape(-1,4)
        count+=len(flat)
    m=sx/count
    return dict(mean=m,cov=ss/count-np.outer(m,m),lag=lag/(count*79/80)-np.outer(m,m))


def continuous(g,cell,n):
    m=cell["moments"]
    mu=np.array(m["mean"])
    cov=np.array(m["cov"])+np.eye(4)*cell["noise"]**2
    length=cell["length"]
    z=g.normal(size=(n,length,4))
    if cell["world"]=="none":
        return mu+z*np.sqrt(np.diag(cov))
    root=np.linalg.cholesky(cov)
    raw=np.linalg.solve(cov,m["lag"])
    # Project to a stationary contraction in standardized coordinates, including slow drift controls.
    u,s,v=np.linalg.svd(root.T@raw@np.linalg.inv(root.T))
    mat=np.linalg.solve(root.T,(u*np.minimum(s,.999))@v@root.T)
    mat=np.linalg.matrix_power(mat,cell["stride"])
    innov=np.linalg.cholesky(cov-mat.T@cov@mat)
    x=z@innov.T
    x[:,0]=z[:,0]@root.T
    for t in range(1,length):
        x[:,t]+=x[:,t-1]@mat
    return x+mu


@njit(cache=False)
def fb(logs,pi,trans,learn):
    n,length,k=logs.shape
    result=np.empty((n,length,k))
    counts=np.zeros((k,k))
    scores=np.zeros(n)
    for i in range(n):
        prev=pi.copy()
        weight=np.empty((length,k))
        for t in range(length):
            hi=np.max(logs[i,t])
            total=0.
            for j in range(k):
                a=pi[j] if t==0 else 0.
                if t>0:
                    for h in range(k):
                        a+=prev[h]*trans[h,j]
                weight[t,j]=np.exp(logs[i,t,j]-hi)
                result[i,t,j]=a*weight[t,j]
                total+=result[i,t,j]
            scores[i]+=hi+np.log(total)
            for j in range(k):
                prev[j]=result[i,t,j]/total
                result[i,t,j]=prev[j]
                weight[t,j]/=total
        if learn:
            beta=np.ones(k)
            for t in range(length-1,0,-1):
                tmp=np.zeros(k)
                for j in range(k):
                    for h in range(k):
                        a=trans[j,h]*weight[t,h]*beta[h]
                        counts[j,h]+=result[i,t-1,j]*a
                        tmp[j]+=a
                    result[i,t-1,j]*=tmp[j]
                beta=tmp
    return result,counts,scores/(length)


def emission(x,y,w):
    if x.shape[1]==1:
        coef=((w@y)/w.sum())[None,:]
    else:
        xx=x.T*w
        coef=np.linalg.solve(xx@x+np.eye(x.shape[1])*1e-6,xx@y)
    r=y-x@coef
    cov=(r.T*w)@r/w.sum()+np.eye(4)*1e-5
    return coef,np.linalg.inv(cov),np.linalg.slogdet(cov)[1]


def density(x,y,par,df=None):
    b,inv,logdet=par
    r=y-x@b
    q=(r@inv*r).sum(1)
    if df is None:
        return -.5*(4*np.log(2*np.pi)+logdet+q)
    return (gammaln((df+4)/2)-gammaln(df/2)-2*np.log(df*np.pi)-.5*logdet
            -(df+4)/2*np.log1p(q/df))


def score(v,method,k):
    length=v.shape[1]-1
    y=v[:,1:].reshape(-1,4)
    x=np.ones((len(y),1))
    if method in ("switch","smooth"):
        x=np.column_stack((x,v[:,:-1].reshape(-1,4)))
    m=400*length
    fit=x[:m],y[:m]
    if method=="smooth":
        w=np.ones(m)
        for _ in range(10):
            par=emission(*fit,w)
            r=fit[1]-fit[0]@par[0]
            w=84/(80+(r@par[1]*r).sum(1))
        return density(x[m:],y[m:],par,80).reshape(100,length).mean(1)
    projection=fit[1]@np.array([.5,-.75,.8,-.2])
    group=np.searchsorted(np.quantile(projection,np.arange(1,k)/k),projection)
    w=np.eye(k)[group]+.001
    trans=.7*np.eye(k)+.3/k
    pi=np.full(k,1/k)
    for _ in range(10):
        pars=[emission(*fit,t) for t in w.T]
        logs=np.column_stack([density(*fit,a) for a in pars])
        if method=="static":
            pi=w.mean(0)
            pi/=pi.sum()
            logs+=np.log(pi)
            w=np.exp(logs-logsumexp(logs,axis=1,keepdims=True))+.00001
        else:
            gamma,cnt,_=fb(logs.reshape(400,length,k),pi,trans,True)
            w=gamma.reshape(-1,k)+1e-5
            pi=gamma[:,0].mean(0)+.00001
            pi/=pi.sum()
            trans=(cnt+.1)/(cnt.sum(1,keepdims=True)+.1*k)
    held=np.column_stack([density(x[m:],y[m:],a) for a in pars])
    if method=="static":
        return logsumexp(held+np.log(pi),axis=1).reshape(100,length).mean(1)
    return fb(held.reshape(100,length,k),pi,trans,False)[2]


def describe(x):
    top=x.argmax(2)
    start,end=top[:,:-1],top[:,1:]
    hits=np.array([((start>=2)&(end==k)).sum() for k in (0,1)])
    h=hits[hits>0]/max(1,hits.sum())
    others=x[:,:-1,:3].sum(-1)
    lo=others<=np.median(others)
    def stay(mask):
        z=(start==3)&mask
        return float((end[z]==3).mean()) if z.any() else None
    high,low=stay(~lo),stay(lo)
    def take(a,k):
        return np.take_along_axis(a,k[...,None],2)[...,0]
    delta=x[:,1:-1]-x[:,:-2]
    exits=(start!=end)[:,1:]
    event=(take(delta,end[:,1:])>0)&(take(delta,start[:,1:])>=0)
    return [float(-h@np.log2(h)) if hits.sum() else None,
            high-low if high is not None and low is not None else None,
            float(event[exits].mean()) if exits.any() else None]


def panel(cell,split,rep):
    require(cell["world"] in WORLDS,"generator")
    layout={k:v for k,v in cell.items() if k not in ("moments","choice")}
    g=stream("C",split,layout,"observations",rep)
    data=modes(g,cell) if cell["world"] in WORLDS[:2] else continuous(g,cell,500)
    v=(data-data[:400].mean((0,1)))/data[:400].std((0,1))
    methods=cell.get("choice",[(m,k) for m in METHODS for k in range(2,7)])
    values={"smooth":score(v,"smooth",1)}
    for method,k in methods:
        values[method+str(k)]=score(v,method,k)
    require(all(q.shape==(100,) and np.isfinite(q).all() for q in values.values()),"held scores")
    out=dict(scores=values,features=describe(data))
    if "choice" in cell:
        fixed,switch=[values[m+str(k)] for m,k in methods]
        diffs=np.stack([switch-values["smooth"],switch-fixed],1)
        b=stream("C",split,layout,"whole-sequence",rep).integers(100,size=(2000,100))
        limits=np.quantile(diffs[b].mean(1),[.025,.975],axis=0)
        out.update(gain=diffs.mean(0),limits=limits,called=bool((diffs.mean(0)>.005).all() and (limits[0]>0).all()))
    return out


def exact():
    shock=np.zeros((1,4,4),dtype=np.uint8)
    shock[0,0,2]=1
    shock[0,1,0]=2
    err=np.zeros_like(shock,dtype=float)
    own=path(shock,err,.25,False,1,0)[0]
    crowd=path(shock,err,.25,True,1,0)[0]
    require(np.allclose(own,[[.2,.2,1.5,.2],[1.2,.2,1.375,.2],[1.2,.2,1.25,.2],[1.2,.2,1.125,.2]])
            and np.allclose(crowd[1:],[ [2,.2,.575,.2],[1.875,.2,.575,.2],[1.75,.2,.575,.2] ]),"modes")
    class Fixed:
        def normal(self,size):
            return np.ones(size)
    control=dict(noise=0.,stride=1,length=2,moments=dict(mean=np.zeros(4),cov=np.eye(4),lag=.6*np.eye(4)))
    for w,expected in (("smooth",1.4),("none",1.)):
        require(np.allclose(continuous(Fixed(),dict(control,world=w),1)[0,1],expected),"continuous")
    require(not path(shock*0,err,.25,True,1,0).any(),"empty")
    return dict(own=own,crowd=crowd,smooth_second=1.4,none_second=1.)
