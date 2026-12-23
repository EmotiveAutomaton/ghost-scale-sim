"""This is a demonstration in a made world, not evidence about people."""
import numpy as np
from . import e
from .base import require, stream


def fit(matrices, cols):
    """Keep a deficient draw missing, even when floating-point solve succeeds."""
    x = matrices[:, cols][:, :, cols]
    y = matrices[:, cols, -1:]
    scale = np.sqrt(np.maximum(x.diagonal(axis1=1, axis2=2), 0.))
    scale[scale == 0] = 1.
    corr = x / scale[:, :, None] / scale[:, None, :]
    eig = np.linalg.eigvalsh(corr)
    valid = eig[:, 0] > eig[:, -1]*len(cols)*np.finfo(float).eps
    beta = np.full((len(x), len(cols)), np.nan)
    if valid.any():
        beta[valid] = np.linalg.solve(x[valid], y[valid])[:, :, 0]
    return beta


def designs(data, people):
    w,u,i,k,j,gap,band,direct = data
    pooled = e.gram(w, [u,i,k,gap,j], people)
    yield pooled, {"shift":4, "omitted":3}
    b = (band[:, None] == np.arange(3)).astype(float)
    x = np.column_stack([b*u[:,None], b[:,:2], i, gap, k, k*b[:,0], k*b[:,2], j])
    for keep, labels in ((np.ones(len(w),bool), ("band","common")),
                         (direct, ("direct","direct_common"))):
        yield e.gram(w[keep], x[keep].T, people), dict(zip(labels,(10,8)))


def weights(g, p, size):
    out = np.empty((size,p))
    for a in range(0,size,100):
        n = min(100,size-a)
        index = g.integers(p,size=(n,p)) + np.arange(n)[:,None]*p
        out[a:a+n] = np.bincount(index.ravel(),minlength=n*p).reshape(n,p)
    return out


def collect(data,p,g,n=2000,first=None):
    grams = list(designs(data,p))
    w = weights(g,p,n) if first is None else np.asarray(first)
    require(w.shape==(n,p) and (w>=0).all() and (w.sum(1)==p).all(), "writer weights")
    w = np.vstack((np.ones(p),w))
    retained, rejected = {}, {}
    while True:
        for design, models in grams:
            todo = [k for k in models if k not in retained or
                    (retained[k] is not None and len(retained[k])<n+1)]
            if not todo:
                continue
            mat = e.cross(design,w)
            for k in todo:
                cols = [0,1,3] if k=="omitted" else list(range(models[k]))
                beta = fit(mat,cols)
                if k not in retained:
                    if not np.isfinite(beta[0]).all():
                        retained[k],rejected[k] = None,None
                        continue
                    retained[k] = beta[:1]
                    rejected[k] = 0
                    beta = beta[1:]
                remaining = n+1-len(retained[k])
                take = np.flatnonzero(np.isfinite(beta).all(1))[:remaining]
                used = int(take[-1]+1) if len(take)==remaining else len(beta)
                rejected[k] += used-len(take)
                retained[k] = np.concatenate((retained[k],beta[take]))
        pending = [len(x) for x in retained.values() if x is not None and len(x)<n+1]
        if not pending:
            return retained,rejected
        w = weights(g,p,max(32,n+1-min(pending)))


def estimate(data,p,g,n=2000,first=None):
    retained, rejected = collect(data,p,g,n,first)
    values = {}
    def interval(k,x):
        if x is None:
            values[k] = None
        else:
            require(len(x)==n+1 and np.isfinite(x).all(),"interval")
            values[k] = [float(x[0]),*np.quantile(x[1:],[.025,.975]).tolist()]
    for name,beta in retained.items():
        if name in ("shift","omitted"):
            interval(name,None if beta is None else beta[:,0])
        else:
            interval(name,None if beta is None else beta[:,0]-beta[:,2])
            for j,part in enumerate(("early","middle","late")):
                interval(name+"_"+part,None if beta is None else beta[:,j])
    calls = {k:None if values[k] is None else max(values[k][0],values[k][2])<0
             for k in retained}
    calls["style"] = None if calls["shift"] is None or calls["band"] is None else bool(
        calls["shift"] and 2*max(map(abs,values["band"][1:])) < abs(values["shift"][0]))
    return dict(values=values,calls=calls,observed_writers=int(len(np.unique(data[0]))),
                bands=np.bincount(data[-2],minlength=3),
                direct_bands=np.bincount(data[-2][data[-1]],minlength=3),
                rejected=rejected,draws=n)


def panel(cell,split,rep):
    data = e.generate(cell,stream("E",split,cell,"incidents",rep))
    return estimate(data,cell["writers"],stream("E",split,cell,"writers",rep))
