"""This is a demonstration in a made world, not evidence about people."""
import numpy as np
from .design import BOOT,address,require


def draws(layout,stage,r):
    return tuple(np.random.default_rng([38,address(layout["unit"],stage,layout,k,r)])
                 for k in ("world","bootstrap"))


def means(x,rng):
    """A single whole-unit draw is shared by every arm, metric and level."""
    x=np.asarray(x,dtype=float)
    n=len(x)
    require(n>1 and np.isfinite(x).all(),"empty or nonfinite sample")
    y=x.reshape(n,-1)
    values=[]
    for start in range(0,BOOT,200):
        indexes=rng.integers(n,size=(200,n))+n*np.arange(200)[:,None]
        weights=np.bincount(indexes.ravel(),minlength=200*n).reshape(200,n)
        values.append(weights@y/n)
    return np.concatenate(values).reshape((BOOT,)+x.shape[1:])


def crossed(x,rng):
    """Independent fit and block resampling, identical across both transfers."""
    n,b=x.shape[:2]
    u,v=[rng.multinomial(d,np.ones(d)/d,size=BOOT)/d for d in (n,b)]
    y=x.reshape(n,b,-1)
    return np.einsum("li,lj,ijk->lk",u,v,y,optimize=True).reshape((BOOT,)+x.shape[2:])


def summary(x,sim):
    x=np.asarray(x)
    require(len(sim)==BOOT and sim.shape[1:]==x.shape and np.isfinite(sim).all()
            and np.isfinite(x).all(),"interval shape")
    lo,hi=np.quantile(sim,(.025,.975),axis=0)
    return dict(estimate=x,low=lo,high=hi)


def sign(v,margin=0.):
    return np.where((v["estimate"]>=margin)&(v["low"]>0),1,
            np.where((v["estimate"]<=-margin)&(v["high"]<0),-1,0))
