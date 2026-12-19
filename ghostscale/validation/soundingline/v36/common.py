"""Numerical helpers for independent refits and indexed world blocks."""
import numpy as np
from .protocol import rng


def stream(job, key, rep=None, layout="source"):
    return rng(job["family"],job["stage"]+":"+job["variant"],layout,key,job["rep"] if rep is None else rep)


def tape(job, transfer, block, key="world"):
    return stream(job, "held:"+key, block, transfer)


def softmax(x):
    a = np.exp(x-x.max(axis=-1,keepdims=True))
    return a/a.sum(-1,keepdims=True)


def ridge(x,y,penalty=1.):
    return np.linalg.solve(x.T@x+np.eye(x.shape[1])*penalty,x.T@y)


def nll(p,y):
    return -np.log(np.take_along_axis(p,y[...,None],-1)[...,0].clip(1e-12,1))


def pick(scores):
    return min(scores, key=lambda k:(scores[k],k))
