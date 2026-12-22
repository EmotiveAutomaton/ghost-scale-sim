"""This is a demonstration in a made world, not evidence about people."""
import itertools
import numpy as np
import pytest

from ghostscale.validation.soundingline.v37 import h
from ghostscale.validation.soundingline.v37.base import encode


def test_direct_integer_choices():
    table=h.payoffs()
    for i,j in itertools.product(range(6),repeat=2):
        a,b=h.ORDERS[i],h.ORDERS[j]
        alloc=list(itertools.product(range(4),repeat=3))
        x=np.array(max(alloc,key=lambda y:(a@y)*(36-b@y)))
        for k,true in enumerate(h.ORDERS):
            assert table[0,k,i,j]==x@true and table[1,k,j,i]==36-x@true
    assert table.min()==13


def test_memory_and_first_truth():
    table=h.payoffs()
    # Find a strict gain against a truthful counterpart in a fixed seat.
    a,b=next((a,b) for a,b in itertools.product(range(6),repeat=2)
             if table[0,a,:,b].max()>table[0,a,a,b])
    def run(n,m,show):
        return h.play(np.array([a,b]),np.array([False,True]),np.tile([[[0,1]]],(n,1,1)),
                      np.full((n,2),show,dtype=bool),table,m,False)
    assert run(1,1,True)[-1]==0
    assert run(2,1,True)[-1]==1
    assert run(4,1,True)[-2]==1
    assert run(4,5,True)[-2]==2
    assert run(4,5,False)[-2]==0


def test_controls():
    grid=list(h.cells())
    assert len(grid)==31 and len(list(h.cells(48)))==5
    for world in ("opposite","common","random","labels"):
        cell=next(c for c in grid if c["world"]==world and c["share"]==.5)
        r=h.panel(cell,"fixture",0)
        assert encode(r)==encode(h.panel(cell,"fixture",0))
        if world=="common":
            assert r["totals"].sum()==18*24*200
        if world=="opposite":
            t,_,pairs,_=h.draw(cell,np.random.default_rng(0))
            assert (h.ORDERS[t[pairs]].sum(2)==8).all()
        if world=="labels":
            assert r["misstated"]==0 and r["null_ci"].shape==(2,)
    first=h.panel(grid[0],"fixture",0)
    s=h.summarize(grid[0],"fixture",[first]*200)
    assert s["mediating"] is None and s["within"] is None and s["temptation"] is None
    with pytest.raises(ValueError):
        h.tipping([])
