"""Paired streams and crossed uncertainty, with training and environment kept separate."""
import numpy as np

from .protocol import seed


def rng(family, phase, world, stream, replicate=0):
    return np.random.default_rng(seed(family,phase,world,stream,replicate))


def dimensions(phase):
    return (2, 2, 20) if phase=="pilot" else (8, 8, 25)


def crossed(delta, family, phase, key):
    a = np.asarray(delta, dtype=float)
    n, b, k = dimensions(phase)
    assert a.shape==(n,b*k) and np.isfinite(a).all()
    block = a.reshape(n,b,k).mean(2)
    gen = rng(family,phase,key,"crossed-bootstrap")
    si = gen.integers(n,size=(2000,n))
    wi = gen.integers(b,size=(2000,b))
    boot = block[si[:,:,None],wi[:,None,:]].mean((1,2))
    return dict(mean=float(a.mean()), interval=np.quantile(boot,[.025,.975]).tolist(),
                seed_sd=float(a.mean(1).std(ddof=1)), block_sd=float(block.mean(0).std(ddof=1)),
                train_seeds=n, blocks=b, worlds_per_block=k, resamples=2000,
                components=block.tolist())


def check_crossed(z):
    a = np.array(z["components"])
    assert a.shape==(z["train_seeds"],z["blocks"])
    assert abs(a.mean()-z["mean"]) < 1e-10
    assert abs(a.mean(axis=1).std(ddof=1)-z["seed_sd"])<1e-10
    assert abs(a.mean(axis=0).std(ddof=1)-z["block_sd"])<1e-10
    assert z["resamples"]==2000 and z["interval"][0]<=z["interval"][1]


def controls(f):
    for x in (0.,1.):
        s=crossed(np.full((2,40),x),f,"pilot","known")
        check_crossed(s)
        assert s["mean"]==x and s["interval"]==[x,x]
    try:
        crossed(np.array([[1.,0.]]),f,"pilot","bad")
    except AssertionError:
        return True
    raise AssertionError("bad crossed panel accepted")
