"""This is a demonstration in a made world, not evidence about people."""
import numpy as np
import pytest
from ghostscale.validation.soundingline.v37 import a_follow as m
from ghostscale.validation.soundingline.v37.base import encode


def test_prefix_no_future_exposure():
    z=np.random.default_rng(0)
    seen=z.normal(size=(65,4,2))
    action=z.normal(size=(65,4,8))
    prior=action.copy()
    assert not m.predict(seen,action,prior).any()
    action[-1]+=1.
    loss=m.predict(seen,action,prior)
    assert np.all(loss[:-1]==0.) and np.allclose(loss[-1],8.)
    assert m.PREFIX==(1,2,4,8,16,64)
    assert m.first_prefix([1.,.6,.5,.4,.31,.3])==16
    assert m.extra_life(dict(zip(m.LENGTHS,[1.,.7,.6,.5,.3])),16,.59)==16
    assert m.post_change([1.]*8+[0.]*8)==dict(through=8,censored=False)
    assert m.recovery([1.]*64+[1.2]*16+[1.]*48)==24


def test_cold_start_and_reversal():
    z=np.random.default_rng(1)
    t=m.tape(z,"source",5)
    t["x"][:]=[-1.,-1.,0.,0.,0.]
    t["eta"].fill(0)
    t["eps"].fill(0)
    y=np.zeros((8,5,2))
    seed=m.learner([t],4,8,0,False,y)
    cold=m.learner([t],4,8,None,False,y)
    switch=m.learner([t],4,8,0,True,y)
    assert np.isclose(cold["step"][0],(.95-.25)**2+(.55-.25)**2+.02+.85**2+.0125)
    np.testing.assert_array_equal(seed["step"][:4],switch["step"][:4])
    assert not np.array_equal(seed["step"][4:],switch["step"][4:])
    with pytest.raises(ValueError):
        m.learner([t],3,8,None,False,y)


def test_block_coverage():
    args=("screen","roles",0,0,"fixture")
    rows=m.run_block("A2",*args,65)
    assert len(rows)==6 and encode(rows)==encode(m.run_block("A2",*args,65))
    for r in rows.values():
        assert r["private"]["direct_price"]==r["shared"]["direct_price"]
        assert r["shared"]["error"].shape==(6,25)
    assert len(m.run_block("A3",*args,8))==20
    results=m.run_block("A4",*args,128)
    assert len(results)==10 and not results["0.0-0"]["wide"].any()
