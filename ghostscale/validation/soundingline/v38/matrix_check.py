"""This is a demonstration in a made world, not evidence about people."""
from functools import lru_cache
from itertools import permutations
import numpy as np
from scipy.optimize import minimize
from scipy.special import log_ndtr,softmax,log_softmax
from .design import require

# Different state-to-parameter design for the reference likelihood.
ROT=np.array([[1.,0.,0.,0.,0.],[0.,1.,-1.,0.,0.],[0.,1.,0.,0.,0.],
              [0.,0.,1.,1.,0.],[0.,0.,0.,0.,1.]])
ROT[:,1:3]/=np.sqrt(2)


def matrix(data):
    count,t,base,choice,room,y,scenarios,rho,model=data
    require(len(scenarios)==1 and not rho,"reference only")
    offset,feature,_=scenarios[0]
    m=ROT if model=="B" else np.eye(5)[[3,1,2,0,4]]
    x=(feature[:,None,:]*m[None]).reshape(-1,5)
    choice=choice.reshape(-1,5)
    response=np.eye(3)[room]
    observed=y.ravel()
    flags=observed==0
    def score(beta,per=False):
        u=base+(choice@beta).reshape(-1,3)
        mu=offset.ravel()+x@beta
        z=observed-mu
        ll=-.5*(z*z+np.log(2*np.pi))
        ll[flags]=log_ndtr(-mu[flags])
        person=(ll.reshape(-1,5).sum(1)+(response*log_softmax(u,axis=1)).sum(1)).reshape(count,t).sum(1)
        if per:
            return person
        z[flags]=-np.exp(-.5*mu[flags]**2-.5*np.log(2*np.pi)-ll[flags])
        gradient=(x.T@z+choice.T@(response-softmax(u,axis=1)).ravel())/(count*t)
        return -person.mean()/t,-gradient
    return score


def refit(training,test):
    f=matrix(training)
    result=minimize(f,np.zeros(5),jac=True,method="L-BFGS-B",bounds=[(-2.,2.)]*5,
                    options={"ftol":1e-14,"gtol":1e-9,"maxls":60})
    require(result.success or np.max(abs(result.jac))<1e-6,"reference optimum")
    held=matrix(test)
    return result.x,lambda b:held(b,True)


@lru_cache(None)
def assignments(n,pair):
    require(2<=n<=5,"small-room parity")
    groups=[]
    for order in permutations(range(n)):
        if not pair or all(order[order[i]]==i for i in range(n)):
            groups.append(order)
    return np.array(groups)


def allocation(values,pair=False):
    n=len(values)
    alternatives=assignments(n,pair)
    outcomes=values[np.arange(n),alternatives]
    ok=(outcomes>=0).all(1)
    products=np.prod(1+outcomes[ok],axis=1)
    return alternatives[ok][np.argmax(products)]


def discrepancy(original,second):
    if isinstance(original,dict):
        require(set(original)==set(second),"parity keys")
        return max(discrepancy(v,second[k]) for k,v in original.items())
    a,b=np.asarray(original),np.asarray(second)
    require(a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all(),"parity shape")
    return float(np.max(abs(a.astype(float)-b.astype(float))))
