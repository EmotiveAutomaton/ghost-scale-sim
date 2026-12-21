"""This is a demonstration in a made world, not evidence about people."""
from functools import lru_cache
from itertools import product
from math import erfc, exp, log, sqrt, pi

import numpy as np
from numba import njit
from scipy.optimize import brentq
from scipy.special import ndtr

from .base import require, stream

TARGETS=(.775,.851)
WORLDS=("none","node","exposure","carry","general","arrow","lagged")
SIZES=(.1,.25,.5,1.)
SD=(.65,.125)


def cells(days=1,reliability=.7):
    for w in WORLDS:
        for s in (SIZES if w in WORLDS[4:] else (0,)):
            yield dict(world=w,size=s,days=days,reliability=reliability)


def pilots():
    return [dict(world=w,size=.5,days=1,reliability=1.) for w in ("arrow","lagged")]


@lru_cache
def intercept(target):
    def share(a):
        return sum((.3 if c else .7)*(.2 if lag else .8)*
                   ndtr(-(a+.5*c+.125*lag)/sqrt(1+SD[0]**2+c*SD[1]**2))
                   for c,lag in product(range(2),repeat=2))
    return brentq(lambda a: share(a)-target,-5,5)


def diary(cell,g):
    p=1678
    days=cell["days"]*g.geometric(1/6.23,p)
    idx=np.repeat(np.arange(p),days)
    traits=2 if cell.get("two") else 1
    latent=g.normal(size=(p,traits))
    if traits==2:
        latent[:,1]=.3*latent[:,0]+sqrt(.91)*latent[:,1]
    reliability=cell["reliability"]
    measured=latent*sqrt(reliability)+g.normal(size=latent.shape)*sqrt(1-reliability)
    z=latent[idx,0]
    world=cell["world"]
    require(world in WORLDS and 0 < reliability <= 1,"cell")
    exposure=np.clip(.3+(.1*z if world=="exposure" else 0.),.05,.95)
    cue=(g.random((len(idx),3))<np.broadcast_to(exposure,(len(idx),))[:,None]).astype(float)
    lag=np.column_stack((np.zeros(len(idx)),cue[:,:2]))
    first=np.zeros_like(lag)
    first[:,0]=1
    y=[]
    for a,target in enumerate(TARGETS):
        level=intercept(target)+SD[0]*g.normal(size=p)[idx]+(.3*SD[0]*z if a==0 and world=="node" else 0)
        effect=.5*cell["size"]*z
        slope=.5+SD[1]*g.normal(size=p)[idx]
        if world=="general" or (world=="arrow" and a==0):
            slope+=effect
        late=.125+effect*(world=="lagged" and a==0)
        values=level[:,None]+slope[:,None]*cue+late[:,None]*lag+g.normal(size=cue.shape)
        prev=np.zeros_like(values)
        for j in range(3):
            if j:
                prev[:,j]=values[:,j-1]
            values[:,j]=np.maximum(0,values[:,j]+(.3*prev[:,j] if world=="carry" else 0.))
        cols=[np.ones_like(cue),first,cue,lag,prev]
        for t in range(traits):
            v=measured[idx,t,None]
            cols.extend([v+first*0,v*cue,v*lag])
        x=np.ascontiguousarray(np.stack(cols,2).reshape(-1,len(cols)))
        y.append((x,values.ravel()))
    return np.r_[0,np.cumsum(3*days)],measured,y


@njit
def point(y,mu):
    if y>0:
        r=y-mu
        return -.5*r*r-.5*log(2*pi),r,1.
    if mu>30:
        # Mills expansion protects the tail beyond ordinary quadrature nodes.
        r=mu+1/mu-2/mu**3+10/mu**5
        return -.5*mu*mu-.5*log(2*pi)-log(r),-r,r*(r-mu)
    logp=log(.5*erfc(mu/sqrt(2.)))
    r=exp(-.5*mu*mu-.5*log(2*pi)-logp)
    return logp,-r,r*(r-mu)


@njit
def integrate(x,y,starts,eta,nodes,weights,intercept_sd,slope_sd):
    """Adaptive two-dimensional Gaussian quadrature and marginal observed information."""
    m=x.shape[1]
    total=0.
    grad=np.zeros(m)
    info=np.zeros((m,m))
    p0=intercept_sd**-2
    p1=slope_sd**-2
    for person in range(len(starts)-1):
        left=starts[person]
        right=starts[person+1]
        a=b=0.
        for iteration in range(24):
            h=p0
            j=0.
            k=p1
            da=-p0*a
            db=-p1*b
            for row in range(left,right):
                c=x[row,2]
                _,s,q=point(y[row],eta[row]+a+c*b)
                h+=q
                j+=c*q
                k+=c*c*q
                da+=s
                db+=s*c
            det=h*k-j*j
            step_a=(k*da-j*db)/det
            step_b=(h*db-j*da)/det
            a+=step_a
            b+=step_b
            if abs(step_a)+abs(step_b)<1e-9:
                break
        if iteration==23:
            raise ValueError("conditional mode")
        # Cholesky factor of the inverse negative Hessian.
        l0=sqrt(k/det)
        l1=-j/(det*l0)
        l2=1/sqrt(k)
        peak=-np.inf
        denom=0.
        sum_score=np.zeros(m)
        sum_info=np.zeros((m,m))
        for u in range(len(nodes)):
            for v in range(len(nodes)):
                aa=a+l0*nodes[u]
                bb=b+l1*nodes[u]+l2*nodes[v]
                val=weights[u]+weights[v]-.5*(p0*aa*aa+p1*bb*bb)
                score=np.zeros(m)
                fisher=np.zeros((m,m))
                for row in range(left,right):
                    ll,s,q=point(y[row],eta[row]+aa+x[row,2]*bb)
                    val+=ll
                    for r in range(m):
                        if x[row,r]!=0:
                            score[r]+=s*x[row,r]
                            for t in range(r+1):
                                fisher[r,t]+=q*x[row,r]*x[row,t]
                if val>peak:
                    scale=exp(peak-val)
                    denom*=scale
                    sum_score*=scale
                    sum_info*=scale
                    peak=val
                w=exp(val-peak)
                denom+=w
                for r in range(m):
                    sum_score[r]+=w*score[r]
                    for t in range(r+1):
                        sum_info[r,t]+=w*(fisher[r,t]-score[r]*score[t])
        total+=peak+log(denom)+.5*log(p0*p1/det)
        sum_score/=denom
        for r in range(m):
            grad[r]+=sum_score[r]
            for t in range(r+1):
                info[r,t]+=sum_info[r,t]/denom+sum_score[r]*sum_score[t]
    for r in range(m):
        for t in range(r):
            info[t,r]=info[r,t]
    return total,grad,info


def ceiling(x,y,starts,initial,order=7):
    nodes,w=np.polynomial.hermite_e.hermegauss(order)
    weights=np.log(w/np.sqrt(2*np.pi))+.5*nodes**2
    beta=np.array(initial,dtype=float)
    require(x.shape[0]==len(y)==starts[-1] and starts[0]==0 and
            np.all(np.diff(starts)>0) and np.all(y>=0) and np.isfinite(x).all(),"diary shape")
    for iteration in range(30):
        ll,grad,info=integrate(x,y,starts,x@beta,nodes,weights,*SD)
        step=np.linalg.solve(info,grad)
        require(np.isfinite(ll) and np.isfinite(step).all(),"finite likelihood")
        if max(abs(step))<1e-7:
            var=np.linalg.inv(info)
            require(np.linalg.eigvalsh(var).min()>0,"observed information")
            return dict(beta=beta,se=np.sqrt(var.diagonal()),steps=iteration+1,likelihood=ll)
        beta+=step/max(1.,np.max(abs(step))/.5)
    raise ValueError("unconverged marginal fit")


def slopes(x,y,starts):
    design=x[:,[0,2,3]]
    moment=np.add.reduceat(design[:,:,None]*design[:,None,:],starts[:-1],axis=0)
    target=np.add.reduceat(design*y[:,None],starts[:-1],axis=0)
    good=np.linalg.det(moment)>.0001
    return good,np.linalg.solve(moment[good],target[good,:,None])[:,1:,0]


def simple(x,y,starts,traits,counts):
    good,s=slopes(x,y,starts)
    a=np.column_stack((np.ones(good.sum()),traits[good]))
    z=counts[:,good]
    aa=(z@(a[:,:,None]*a[:,None,:]).reshape(len(a),-1)).reshape(len(z),a.shape[1],-1)
    ab=(z@(a[:,:,None]*s[:,None,:]).reshape(len(a),-1)).reshape(len(z),a.shape[1],2)
    value=np.linalg.solve(aa,ab)[:,1,:]
    return value,int(good.sum())


def panel(cell,split,rep):
    starts,traits,observations=diary(cell,stream("G",split,cell,"diary",rep))
    g=stream("G",split,cell,"resample",rep)
    n=len(traits)
    counts=g.multinomial(n,np.full(n,1/n),2000).astype(float)
    counts=np.vstack((np.ones(n),counts))
    result=dict(reports=int(starts[-1]),floor=[(y==0).mean() for x,y in observations])
    # Keep the same people even if a particular subject has no identifiable cue slope.
    values=[]
    ceiling_rows=[]
    valid=[]
    for a,(x,y) in enumerate(observations):
        v,num=simple(x,y,starts,traits,counts)
        valid.append(num)
        values.append(v)
        if not cell.get("simple_only",False):
            beta=np.zeros(x.shape[1])
            beta[[0,2,3]]=[intercept(TARGETS[a]),.5,.125]
            ceiling_rows.append(ceiling(x,y,starts,beta))
    data=np.column_stack([values[0],values[1],values[0][:,0]-values[1][:,0]])
    result.update(simple=dict(n=valid,estimate=data[0],limits=np.quantile(data[1:],[.025,.975],axis=0)))
    if ceiling_rows:
        b,s=[np.array([v[key][i] for v in ceiling_rows for i in (6,7)]) for key in ("beta","se")]
        b=np.r_[b,b[0]-b[2]]
        s=np.r_[s,np.hypot(s[0],s[2])]
        result["ceiling"]=dict(estimate=b,se=s,limits=[b-1.96*s,b+1.96*s],fits=ceiling_rows)
    return result


def exact():
    # All-positive balanced diary. Identical person schedules give exact GLS slopes.
    trait=np.array([-1.,0.,1.])
    w=np.repeat(trait,12)
    c=np.tile([0.,0.,1.,0.,1.,1.,1.,0.,0.,1.,1.,0.],3)
    f=np.tile([1.,0.,0.],12)
    l=np.roll(c,1)*(1-f)
    y=4+(.5+.25*w)*c+(.125-.125*w)*l
    prev=np.roll(y,1)*(1-f)
    x=np.column_stack((np.ones(36),f,c,l,prev,w,w*c,w*l))
    beta=np.array([4.,0.,.5,.125,0.,0.,.25,-.125])
    require(np.allclose(y,x@beta),"known slopes")
    start=np.arange(0,37,12)
    est=ceiling(x,y,start,beta+.01)
    v,n=simple(x,y,start,trait[:,None],np.ones((1,3)))
    require(n==3 and np.max(abs(v[0]-beta[6:]))<1e-10 and
            np.max(abs(est["beta"]-beta))<1e-10,"hand diary")
    require(abs(point(0.,0.)[0]-log(.5))<1e-12 and abs(point(0.,0.)[1]+sqrt(2/pi))<1e-12,
            "censored likelihood")
    return dict(ceiling=est["beta"][6:],simple=v[0],floor_log_probability=point(0.,0.)[0])
