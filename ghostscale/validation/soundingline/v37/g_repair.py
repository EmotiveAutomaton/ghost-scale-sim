"""This is a demonstration in a made world, not evidence about people."""
from math import exp, log, sqrt
import numpy as np
from numba import njit

from .base import require, stream
from .g import SD, TARGETS, diary, intercept, point, simple


# Keep the original fixed-SD integrator sealed. The final component of each
# complete-data score below differentiates the normalized intercept prior
# with respect to log(SD). Marginalize its covariance with every fixed effect.
@njit
def integrate(x,y,starts,eta,nodes,weights,intercept_sd,slope_sd):
    """Adaptive two-dimensional Gaussian quadrature and marginal observed information."""
    m=x.shape[1]+1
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
                score[-1]=p0*aa*aa-1.
                fisher[-1,-1]=2.*p0*aa*aa
                for row in range(left,right):
                    ll,s,q=point(y[row],eta[row]+aa+x[row,2]*bb)
                    val+=ll
                    for r in range(m-1):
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
    beta=np.r_[np.array(initial,dtype=float),np.log(SD[0])]
    require(x.shape[0]==len(y)==starts[-1] and starts[0]==0 and
            np.all(np.diff(starts)>0) and np.all(y>=0) and np.isfinite(x).all(),"diary shape")
    for iteration in range(30):
        ll,grad,info=integrate(x,y,starts,x@beta[:-1],nodes,weights,np.exp(beta[-1]),SD[1])
        step=np.linalg.solve(info,grad)
        require(np.isfinite(ll) and np.isfinite(step).all(),"finite likelihood")
        if max(abs(step))<1e-7:
            var=np.linalg.inv(info)
            require(np.linalg.eigvalsh(var).min()>0,"observed information")
            return dict(beta=beta[:-1],se=np.sqrt(var.diagonal()[:-1]),steps=iteration+1,
                        likelihood=ll,intercept_sd=float(np.exp(beta[-1])),sd_log_se=float(np.sqrt(var[-1,-1])))
        beta+=step/max(1.,np.max(abs(step))/.5)
    raise ValueError("unconverged marginal fit")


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
