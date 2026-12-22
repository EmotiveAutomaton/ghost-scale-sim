"""This is a demonstration in a made world, not evidence about people."""
import numpy as np
from scipy.special import expit

from ..v36.e import lives
from .mechanics import conflict
from .base import require, stream

WORLDS=("one","two","flat")
NOISE=(.1,.25,.5)
COUNTS=(1,2,4,8,16,32,64,128,256)
LEVELS=np.arange(1,10)/10.


def scenes(g,transfer,n,episodes):
    require(transfer in ("roles","graph") and n>0 and episodes>0, "held scenes")
    source=lives(g,n*episodes,transfer)["base"][:,:,[2,4]]
    ranks=np.argsort(np.argsort(source,axis=1,kind="stable"),axis=1,kind="stable")
    strengths=LEVELS[(ranks*9)//60].reshape(n,60*episodes,2)
    return strengths[...,0],strengths[...,1]


def variable(method,given,learned):
    require(method in WORLDS[:2],"candidate")
    return given-learned if method=="one" else np.where(given<.5,-learned,given)


def fit(x,y):
    """The derivative is increasing. Includes boundary fits on separable trials."""
    x,y=np.ravel(x),np.ravel(y)
    require(x.shape==y.shape and x.size and np.any(x!=0) and np.isfinite(x).all()
            and np.all((y==1)|(y==0)),"training trials")
    def derivative(t):
        return float(x@(expit(t*x)-y))
    lo,hi=0.,40.
    if derivative(lo)>=0:
        return lo
    if derivative(hi)<=0:
        return hi
    for _ in range(56):
        mid=(lo+hi)/2
        if derivative(mid)>0:
            hi=mid
        else:
            lo=mid
    return (lo+hi)/2


def train(generator,noise,g):
    require(generator in WORLDS and noise in NOISE,"training law")
    given,learned=np.meshgrid(LEVELS,LEVELS)
    u=g.random((16,9,9))
    outcome=u<conflict(generator,given,learned,noise)
    fits={key:fit(np.broadcast_to(variable(key,given,learned),u.shape),outcome)
          for key in WORLDS[:2]}
    return dict(coefficients=fits,successes=outcome.sum(0))


def scores(given,learned,observed,coefficients):
    out=[]
    for method in WORLDS[:2]:
        eta=coefficients[method]*variable(method,given,learned)
        out.append(np.logaddexp(0.,eta)-observed*eta)
    return np.stack(out,-1)


def held(generator,noise,coefficients,scene,coin):
    given,learned=scene
    require(coin.shape==given.shape==learned.shape, "conflicts")
    truth=conflict(generator,given,learned,noise)
    y=coin<truth
    losses=scores(given,learned,y,coefficients)
    signed=losses[:,:,1]-losses[:,:,0]
    return dict(choices=y,loss=losses.mean(1),prefix=np.cumsum(signed,axis=1))


def b1(split,layout,fit_id,transfer,block,n):
    scene=scenes(stream("B",split,[layout,transfer],"held-scenes",block),transfer,n,1)
    coin=stream("B",split,[layout,transfer],"held-actions",block).random((n,60))
    panel={}
    for world in WORLDS:
        model=train(world,.25,stream("B",split,[layout,world],"fit",fit_id))
        data=held(world,.25,model["coefficients"],scene,coin)
        panel[world]=dict(model=model,loss=data["loss"],choices=data["choices"])
    return panel


def b2(split,layout,transfer,world,noise,rep):
    key=[layout,transfer,world,noise]
    priors=train(world,noise,stream("B",split,key,"fit",rep))
    pair=scenes(stream("B",split,key,"episodes",rep),transfer,1,5)
    coin=stream("B",split,key,"actions",rep).random((1,300))
    row=held(world,noise,priors["coefficients"],pair,coin)
    return dict(model=priors,prefix=row["prefix"][0,np.asarray(COUNTS)-1],
                choices=row["choices"][0,:256])


def counts(rows,world):
    require(len(rows)==200 and world in WORLDS,"panel count")
    values=np.asarray([r["prefix"] for r in rows])
    require(values.shape==(200,len(COUNTS)) and np.isfinite(values).all(),"prefix")
    one=(values>0).sum(0)
    two=(values<0).sum(0)
    correct=one if world=="one" else two
    first=next((k for k,n in zip(COUNTS,correct) if n>=160),None) if world!="flat" else None
    return dict(first=first,one=one,two=two,tied=200-one-two)
