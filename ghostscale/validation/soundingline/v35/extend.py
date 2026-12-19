"""Matched held layouts. Identification is local to the actual legal histories."""
from dataclasses import replace
from functools import lru_cache
import numpy as np

from . import world,stats,rates
from .stats import dimensions,crossed


def controls():
    stats.controls("X")
    return rates.controls()


@lru_cache(None)
def fit(f,phase,rep,bio):
    model=rates.training(f,"expansion-"+phase,rep,bio,history=f=="E")
    return model,rates.train_decoders(model,1.)


def simulate(t,bio,model,decoder,kind,history):
    a=world.transition_matrix(5,bio,t.graph)
    inv=np.linalg.pinv(t.motor)
    x=t.initial.copy()
    previous=None
    costs=[]
    achieved=[]
    for step,(sensor,eps,uniform) in enumerate(zip(t.sensor,t.innovation,t.choice)):
        current=x+sensor
        if history and previous is not None:
            current=.75*current+.25*previous
        previous=current
        features=np.column_stack((current,np.ones(len(current))))
        p,rate=rates.channel(features@model["project"],1.)
        signal=rates.message(p,uniform)
        intervention=rates.basis(signal,kind)@decoder@inv.T
        x,c,_=world.step(x,intervention,a,t.motor,eps,t.reversible,bio)
        achieved.append(rate)
        costs.append(c)
    return np.stack(costs,1).cumsum(1)[:,[3,7,15]],np.array(achieved)


def measure(phase,layout,sd):
    ns,b,w=dimensions(phase)
    results=[]
    for graph in ("topology","roles"):
        tape=world.make("X",phase,graph,b*w,steps=16,rep=layout)
        tape=replace(tape,sensor=tape.sensor*(sd/.5))
        for f in ("D","E"):
            estimates=[]
            rate_error=0.
            for bio in (False,True):
                trials=[]
                for rep in range(ns):
                    model,decoders=fit(f,phase,rep,bio)
                    both=[]
                    for m in ("discrete","smooth"):
                        costs,achieved=simulate(tape,bio,model,decoders[m],m,f=="E")
                        rate_error=max(rate_error,float(np.max(abs(achieved-1))))
                        both.append(costs)
                    trials.append(np.stack(both))
                estimates.append(np.stack(trials))
            for j,h in enumerate((4,8,16)):
                iso,regime=[z[:,:,:,j] for z in estimates]
                gain=[z[:,1]-z[:,0] for z in (iso,regime)]
                key=f"{layout}-{sd}-{graph}-{h}"
                diff=crossed(gain[1]-gain[0],f+"-extra",phase,key)
                results.append(dict(family=f,graph=graph,horizon=h,interaction=diff,
                                    costs=[v.mean((0,2)) for v in (iso,regime)],
                                    gains=[v.mean() for v in gain],max_rate_error=rate_error))
    return dict(layout=layout,noise=sd,rows=results,opportunities=dict(
        enriched=float(np.mean(np.linspace(-2.,-.5,40)<-1.25)),unfiltered=float(np.mean(tape.initial[:,0]<-1.25))))


def verify(z):
    assert len(z["rows"])==12
    for r in z["rows"]:
        stats.check_crossed(r["interaction"])
        assert r["max_rate_error"]<1e-4
        assert abs(r["gains"][1]-r["gains"][0]-r["interaction"]["mean"])<1e-10
        assert np.max(abs(np.diff(r["costs"],axis=1).ravel()-r["gains"]))<1e-10
    return dict(rate=True,paired=True,nested_horizon=True)
