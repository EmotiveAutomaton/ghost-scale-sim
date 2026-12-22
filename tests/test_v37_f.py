"""This is a demonstration in a made world, not evidence about people."""
import numpy as np
import pytest

from ghostscale.validation.soundingline.v37 import f
from ghostscale.validation.soundingline.v37.base import encode


def fixture(**args):
    return dict(dict(regret=.5,loss=1.,share=.75,accuracy=.8,fee=.1,half=4,push=0.), **args)


def test_f0_and_gates():
    s,after,follow=f.optimal(fixture())
    np.testing.assert_allclose(s,[[1.,.5,3.],[0.,0.,0.],[.55,.75,4.5],[.9,.775,4.65]])
    np.testing.assert_array_equal(after,[0,2])
    assert (follow==2).all()
    for c in (fixture(regret=0.),fixture(accuracy=1.),fixture(push=1.,fee=.2,loss=2.)):
        s=f.optimal(c)[0]
        f.control(c,s)
    with pytest.raises(ValueError):
        f.control(fixture(accuracy=1.),np.zeros((4,3)))
    assert len(list(f.cells()))==7776


def test_terminal_and_cooldown():
    x=f.tape(np.random.default_rng(1),1,steps=7)
    for value in x.values():
        value.fill(0)
    x["request"].fill(True)
    x["stress"].fill(1.)
    x["read"].fill(.99)
    c=fixture(push=1.,loss=2.)
    _,after,follow=f.optimal(c,7)
    z=f.simulate(c,x,after,follow)
    assert list(z["answered"][0,:3])==[7,2,2]
    np.testing.assert_allclose(z["life"][0,:3],[-7.,0.,-.5])
    x["read"].fill(0.)
    z=f.simulate(c,x,after,follow)
    assert z["life"][0,2]==7 and z["votes"][0,2,0]==5.25
    x["request"].fill(False)
    assert not f.simulate(c,x,after,follow)["life"].any()


def test_boundaries_and_stress():
    rows=[(fixture(accuracy=p),dict(expected=f.optimal(fixture(accuracy=p))[0])) for p in f.LEVELS]
    out=f.threshold(rows)
    assert out["calm"]["accuracy"]==out["life"]["accuracy"]==.7
    assert np.isclose(out["life"]["vote_loss"],.55)
    with pytest.raises(ValueError):
        f.threshold(rows[:-1])
    x=f.tape(np.random.default_rng(6),40)
    c=fixture(push=.5)
    _,after,follow=f.optimal(c)
    base=f.simulate(c,x,after,follow)
    renewal=f.simulate(c,x,after,follow,np.random.default_rng(4))
    np.testing.assert_allclose(base["life"],renewal["life"],rtol=0,atol=1e-10)
    assert (base["settlement_lag"]!=renewal["settlement_lag"]).any()
    assert encode(f.panel(c,"fixture-pilot",0))==encode(f.panel(c,"fixture-pilot",0))
