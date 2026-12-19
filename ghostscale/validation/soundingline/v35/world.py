"""Paired anonymous control systems. Scoring state is never a policy observation."""
from dataclasses import dataclass
from itertools import product

import numpy as np
from .stats import rng

NAMES=("World-Iso","World-BioRegime")


@dataclass(frozen=True)
class Tape:
    initial: np.ndarray
    innovation: np.ndarray
    sensor: np.ndarray
    reversible: np.ndarray
    choice: np.ndarray
    motor: np.ndarray
    graph: str


def make(f, phase, graph, n, d=5, m=8, steps=8, rep=0):
    def gen(key):
        return rng(f,phase,graph,key,rep)
    motor=gen("columns").normal(size=(d,m))
    motor/=np.linalg.norm(motor,axis=0)
    motor=motor[:,gen("order").permutation(m)]
    if graph=="roles":
        motor=np.roll(motor,1,axis=1)
    return Tape(gen("initial").normal(size=(n,d)),gen("process").normal(0,.1,(steps,n,d)),
                gen("sensor").normal(0,.5,(steps,n,d)),gen("regime").random(n)<.5,
                gen("choice").random((steps,n,2)),motor,graph)


def transition_matrix(d,bio,graph):
    diagonal=np.where(np.arange(d)%2==0,.95,.55) if bio else np.full(d,.85)
    a=np.diag(diagonal)
    if graph=="topology" and d>1:
        a[np.arange(1,d),np.arange(d-1)]=.06
    return a


def distance(x):
    return np.sum(np.maximum(abs(x)-.25,0)**2,axis=-1)


def step(x,u,a,b,noise,reversible,bio):
    if not np.all(np.isfinite(u)) or not np.all(np.isfinite(x)):
        raise ValueError("nonfinite trajectory")
    raw=u@b.T
    if bio:
        if x.shape[-1]<2:
            raise ValueError("second-coordinate regime requires two coordinates")
        raw[...,1]*=reversible & (abs(raw[...,1])>.25)
    nxt=x@a.T+raw+noise
    energy=.05*np.sum(u*u,axis=-1)
    barrier=8.*(nxt[...,0]<-1.25) if bio else np.zeros_like(energy)
    return nxt,distance(nxt)+.02+energy+barrier,barrier


def roll(tape,bio,controller):
    n,d=tape.initial.shape
    a=transition_matrix(d,bio,tape.graph)
    x=tape.initial.copy()
    sums=np.zeros(n)
    changes=np.zeros(n)
    barriers=np.zeros(n)
    repair=np.full(n,len(tape.sensor)+1)
    last=np.zeros((n,tape.motor.shape[1]))
    for j,(obs,eps) in enumerate(zip(tape.sensor,tape.innovation)):
        y=x+obs
        u=controller(y.copy(),j,tape.choice[j])
        assert u.shape==last.shape
        nxt,cost,hazard=step(x,u,a,tape.motor,eps,tape.reversible,bio)
        repair=np.where((distance(nxt)<distance(x)) & (repair>j+1),j+1,repair)
        changes+=np.any(abs(last-u)>1e-8,axis=1) & (j>0)
        sums+=cost
        barriers+=hazard>0
        x,last=nxt,u
    return dict(cost=sums, residual=distance(x),underserved=(distance(x)>0).astype(float),
                first_improvement=repair,command_changes=changes,barriers=barriers)


def controls():
    a=np.eye(2)
    x=np.zeros((2,2))
    z=np.zeros_like(x)
    enabled=np.array([False,True])
    u=np.array([[0.,1.],[0.,1.]])
    after,cost,_=step(x,u,a,a,z,enabled,True)
    assert after[0,1]==0 and after[1,1]==1 and abs(cost[0]-.07)<1e-10
    assert np.all(step(x,.25*u,a,a,z,enabled,True)[0]==0.)
    assert np.array_equal(step(x,u,a,a,z,enabled,False)[0],u)
    cliff=np.array([[-1.25,0.],[-1.250001,0.]])
    assert list(step(cliff,z,a,a,z,enabled,True)[2])==[0.,8.]
    assert (step(cliff,z,a,a,z,enabled,False)[2]==0).all()
    assert np.array_equal(transition_matrix(2,True,"train").diagonal(),[.95,.55])
    for d,m in product((1,3,5,9),(4,8,16)):
        tape=make("fixture","check","topology",40,d,m)
        assert np.allclose(np.linalg.norm(tape.motor,axis=0),1.)
        assert abs(max(abs(np.linalg.eigvals(transition_matrix(d,False,"topology"))))-.85)<1e-12
        check=roll(tape,False,lambda y,j,r: np.zeros((len(y),m)))
        assert np.isfinite(check["cost"]).all()
    try:
        step(x,u*np.nan,a,a,z,enabled,True)
    except ValueError:
        return dict(cliff=True,dead_zone=True,blocked_cost=True,zero_force=True,
                    nonfinite_rejected=True,dimensions=12,decay=[.95,.55])
    raise AssertionError("bad state accepted")
