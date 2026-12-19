"""F-value, anonymous decision transfer from observed consequences."""
import numpy as np
from . import stats


def design(x,full):
    if x.shape[1]!=8:
        raise ValueError("unsupported consequence vector")
    i,j = np.triu_indices(8)
    base = np.column_stack((np.ones(len(x)),x))
    return np.column_stack((base,x[:,i]*x[:,j])) if full else base


def sample(phase,n,key,rep):
    g = stats.rng("consequences",phase,key,"changes",rep)
    x = g.random((n,8))
    x[:,:2] -= .5
    x[:,6] *= .3
    x[:,7] *= .6
    if key=="shift":
        x[:,[2,4]] **= 2
    draws = g.random((n,2))
    return x,draws


def value(x,w,u=None):
    a,b,p,g,q,l,i,c = x.T
    if u is not None:
        p,q = (u[:,0]<p),(u[:,1]<q)
    return a+w*b+p*g-q*l+i-c


def controls():
    stats.controls("transfer")
    x = np.zeros((3,8))
    x[1,2:4] = 1
    x[2,4:6] = 1
    assert np.array_equal(value(x,0),[0,1,-1])
    try:
        design(x[:,:7],True)
    except ValueError:
        return dict(live=True,zero=True,shape_rejected=True)
    raise AssertionError("missing column")


def measure(phase):
    ns,b,w = stats.dimensions(phase)
    rows = []
    policies = []
    for weight in (0.,.5):
        models = {False:[],True:[]}
        for j in range(ns):
            x,u = sample("fit-"+phase,8192,"ordinary",j)
            y = value(x,weight,u)
            for full in models:
                models[full].append(np.linalg.lstsq(design(x,full),y,rcond=None)[0])
        policies.append(dict(weight=weight,linear=models[False],quadratic=models[True]))
        for key in ("ordinary","shift"):
            x,_ = sample(phase,b*w,key,0)
            truth = value(x,weight)
            regrets = []
            profiles = []
            for full in models:
                choices = (design(x,full)@np.stack(models[full]).T)>0
                regrets.append(((choices!=(truth>0)[:,None])*abs(truth[:,None])).T)
                profiles.append(np.stack([choices[col.argsort()].reshape(4,-1,ns).mean((1,2)) for col in x.T]))
            rows.append(dict(weight=weight,key=key,profiles=profiles,regret=np.mean(regrets,axis=(1,2)),
                 gain=stats.crossed(regrets[0]-regrets[1],"transfer",phase,[weight,key])))
    return dict(rows=rows,policies=policies,opportunities=dict(enriched=2/3,unfiltered=np.mean(truth>0)))


def verify(z):
    assert len(z["rows"]) == 4
    for r in z["rows"]:
        stats.check_crossed(r["gain"])
        assert abs(r["regret"][0]-r["regret"][1]-r["gain"]["mean"])<1e-10
        assert np.shape(r["profiles"]) == (2,8,4)
    return dict(regret=True,profiles=True)
