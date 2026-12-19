"""G1. Destination prediction separated from the motor readout."""
import numpy as np
from .common import stream, tape, ridge

CHECKS = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256]
ARMS = ("evade","neutral","scratch","random","action","cooperate","frozen","refit","reverse",
        "pursuit","obstacle")


def sample(gen, n, change="source", ecology="neutral"):
    z = gen.normal(size=(n,5))
    # A departure, a turn and a landmark. Dynamics change independently of motor roles.
    score = z[:,0] + .75*z[:,1] - .35*z[:,2]
    if change == "graph":
        score = -.6*z[:,0]+z[:,1]+.55*z[:,2]
    if ecology == "obstacle":
        score = z[:,0]+.75*z[:,1]-.35*z[:,2]+.6*z[:,3]
    destination = np.where(score+gen.normal(0,.55,n)>0,1.,-1.)
    x = np.column_stack([z[:,0],z[:,0]+z[:,1],z[:,2],z[:,3:],np.ones(n)])
    if change == "scramble":
        x = x[:,[2,3,1,4,0,5]]
    return x,destination


def predict_paths(job, layout, models):
    x, y = sample(stream(job,"adapt",layout=layout),max(CHECKS),layout)
    paths = {}
    readout = -1 if layout == "roles" else 1
    for arm in ARMS:
        prior = np.asarray(models[arm])
        rows = []
        for k in CHECKS:
            if arm == "frozen":
                w = prior
            elif arm == "action":
                w = prior + ridge(x[:k],readout*y[:k]-x[:k]@prior,16.)
                w = readout*w
            else:
                penalty = 1. if arm in ("scratch","refit") else 16.
                w = prior + ridge(x[:k],y[:k]-x[:k]@prior,penalty)
            rows.append(w)
        paths[arm] = np.array(rows)
    return paths


def fit(job):
    x,y = sample(stream(job,"pretrain"),256)
    w = ridge(x,y)
    xo,yo = sample(stream(job,"pretrain"),256,ecology="obstacle")
    # Distinct source episodes, equal label quality. Invert the avoidance motor readout.
    xn,yn = sample(stream(job,"neutral-pretrain"),256)
    xp,yp = sample(stream(job,"pursuit-pretrain"),256)
    xc,yc = sample(stream(job,"cooperative-pretrain"),256)
    models = dict(evade=-ridge(x,-y),neutral=ridge(xn,yn),scratch=w*0,
                  random=ridge(x,stream(job,"labels").permutation(y)),action=ridge(x,-y),
                  cooperate=ridge(xc,yc),frozen=w,refit=w,reverse=ridge(xc,yc),
                  pursuit=ridge(xp,yp),obstacle=ridge(xo,yo))
    dev, label = sample(stream(job,"development"),1024)
    naive = .5
    privileged = np.mean(np.sign(dev@np.array([.25,.75,-.35,0,0,0])) == label)
    if privileged <= naive:
        raise ValueError("no development headroom")
    return dict(models=models,criterion=naive+.8*(privileged-naive),assistance=.8*(privileged-naive),
                paths={k:predict_paths(job,k,models) for k in ("graph","roles","scramble")})


def evaluate(job, model, layout, block, n):
    x,y = sample(tape(job,layout,block),n,layout)
    # Checkpoint checks use fresh independent batches for each held world.
    vx,vy = sample(tape(job,layout,block,"criterion"),n*128,layout)
    out = {}
    for arm, weights in model["paths"][layout].items():
        w = np.asarray(weights)
        correct = (np.sign(vx @ w.T) == vy[:,None]).reshape(n,128,-1).mean(1)
        hit = correct >= model["criterion"]
        idx = np.where(hit.any(1),hit.argmax(1),len(CHECKS)-1)
        out[arm] = np.asarray(CHECKS)[idx]
        out[arm+"_censored"] = ~hit.any(1)
        out[arm+"_regret"] = ((1-correct[:,:-1]) @ np.diff(CHECKS))/256
        out[arm+"_first"] = np.sign(x@w[0]) == y
        if arm in ("evade","neutral","scratch"):
            out[arm+"_all_examples"] = out[arm] + (0 if arm == "scratch" else 256)
            out[arm+"_assisted"] = ((correct-.5)>=model["assistance"]).any(1)
    return dict(candidate=out["evade"],rival=out["neutral"],**out)
