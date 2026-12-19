"""Partner response versus action-independent replay."""
from itertools import product
import numpy as np
from . import stats

FLAGS = np.array(list(product((0,1),repeat=5)))


def design(x):
    return np.prod(np.where(FLAGS[None],x[:,None,:],1),axis=2)


def payoff(x,welfare,prior,u,coin):
    power,need,contingent,visible,responsible = x.T
    effect = power*need
    extra = welfare*effect+.04*visible+.10*prior*responsible-.08
    def transfer(action):
        return (u < .2+.24*effect*np.where(contingent,action,coin)).astype(float)
    return extra + transfer(1)-transfer(0)


def controls():
    stats.controls("partners")
    x = np.array([[1,1,1,0,0],[1,1,0,0,0],[0,1,1,0,0]])
    assert np.allclose(payoff(x,0,0,.3,1),[.92,-.08,-.08])
    assert np.linalg.matrix_rank(design(FLAGS))==32
    try:
        design(FLAGS[:,:4])
    except ValueError:
        return dict(live=True,replay_empty=True,unsupported_rejected=True)
    raise AssertionError("missing flag")


def measure(phase):
    seeds,b,w = stats.dimensions(phase)
    out = []
    jitter = stats.rng("partners",phase,"cost","held").uniform(-.005,.005,b*w)
    for concern,prior in ((0.,0),(.12,0),(0.,1)):
        scores = []
        for j in range(seeds):
            g = stats.rng("partners","fit-"+phase,"action","returns",j)
            x = g.integers(2,size=(4096,5))
            y = payoff(x,concern,prior,g.random(len(x)),g.integers(2,size=len(x)))
            coef = np.linalg.lstsq(design(x),y,rcond=None)[0]
            scores.append(design(FLAGS)@coef)
        fitted = np.stack(scores)
        def rate(v):
            k = np.where((FLAGS==v).all(1))[0].item()
            return (fitted[:,k,None] > jitter).astype(float)
        acts = {k:rate(v) for k,v in dict(responsive=[1,1,1,0,0],replay=[1,1,0,0,0],
                 no_power=[0,1,1,0,0],no_need=[1,0,1,0,0],visible=[0,1,0,1,0],
                 responsible=[0,1,0,0,1]).items()}
        # No future removes all transfers. Its action contrast equals replay.
        out.append(dict(concern=concern,prior=prior,rates={k:v.mean() for k,v in acts.items()},
                   differences=fitted.mean(0),contrast=stats.crossed(acts["responsive"]-acts["replay"],
                   "partners",phase,[concern,prior])))
    return dict(rows=out,flags=FLAGS,opportunities=dict(enriched=1.,unfiltered=np.mean(FLAGS[:,0]*FLAGS[:,1])))


def verify(z):
    assert len(z["rows"])==3
    for r in z["rows"]:
        stats.check_crossed(r["contrast"])
        assert abs(r["rates"]["responsive"]-r["rates"]["replay"]-r["contrast"]["mean"])<1e-10
        assert all(0<=x<=1 for x in r["rates"].values())
    return dict(contrasts=True,one_shot_alias=True)
