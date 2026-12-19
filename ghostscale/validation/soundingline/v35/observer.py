"""Calibration, independent emission reconstruction and goal aliases."""
import numpy as np
from . import stats, i, world


def reconstruct(x):
    from itertools import product
    a,b,c,y = x.T
    den = np.zeros(len(x))
    num = np.zeros((len(x),4))
    sigmoid = lambda v: 1/(1+np.exp(-v))
    for g,k,p in product((-1,1),repeat=3):
        w = sigmoid((2*y-1)*(g*a+.5*k-.4*p))
        den += w
        num += w[:,None]*np.column_stack((sigmoid(g*b+.6*k-.7*p), sigmoid(k*(b-a)+.7*p),
                                          sigmoid(.25*a+c-.8*p), np.full(len(x),g>0)))
    return num/den[:,None]


def calibration(x,y):
    if np.any((x<0)|(x>1)) or not np.isfinite(x).all():
        raise ValueError("invalid probability")
    bucket = np.minimum((x*10).astype(int),9)
    return sum(abs(np.where(bucket==k,x-y,0).mean(0)) for k in range(10))


def controls():
    z = i.controls()
    a = np.array([[0.],[1.]])
    assert calibration(a,a)[0] == 0 and calibration(1-a,a)[0] == 1
    try:
        calibration(a+1,a)
    except ValueError:
        return dict(**z,miscalibration=True,invalid_rejected=True)
    raise AssertionError("unbounded probability")


def measure(phase):
    ns,b,w = stats.dimensions(phase)
    rows = []
    for bio in (False,True):
        for graph in ("topology","roles"):
            x,y = i.examples("alias-"+phase,graph,b*w,bio)
            independent = reconstruct(x)
            by = {}
            delta = []
            err = []
            for seed in range(ns):
                training = i.examples("alias-fit-"+phase,"training",1200,bio,seed)
                p = i.predict(*training,x)
                err.append(abs(p["inverse"]-independent).max())
                delta.append(((p["direct"]-y)**2-(p["inverse"]-y)**2)[:,0])
                for rule,s in p.items():
                    v = s[:,3]
                    twin = (v**2+(v-1)**2)/2
                    assert np.allclose(twin,.25+(v-.5)**2)
                    forced = np.column_stack((v>=.5,v<.5)).mean()
                    by.setdefault(rule,[]).append(np.r_[((s-y)**2).mean(0),calibration(s,y),
                        (abs(s-.5)>=.1).mean(0),twin.mean(),forced])
            rows.append(dict(world=world.NAMES[int(bio)],graph=graph,error=max(err),
                        methods={k:np.mean(a,axis=0) for k,a in by.items()},
                        gain=stats.crossed(delta,"alias",phase,[bio,graph])))
    return dict(rows=rows, columns="Brier, calibration, coverage each for request/change/stop/goal, twin Brier and accuracy",
                opportunities=dict(enriched=1.,unfiltered=float(y[:,0].mean())))


def verify(z):
    assert len(z["rows"]) == 4
    for r in z["rows"]:
        stats.check_crossed(r["gain"])
        m = r["methods"]
        assert abs(m["direct"][0]-m["inverse"][0]-r["gain"]["mean"]) < 1e-10
        assert r["error"] < 1e-10
        assert all(len(a)==14 and a[12]>=.25 and a[13]==.5 for a in m.values())
    return dict(alias=True,calibration=True,independent_inverse=True)
