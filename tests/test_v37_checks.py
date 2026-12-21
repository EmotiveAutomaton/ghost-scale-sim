"""This is a demonstration in a made world, not evidence about people."""
from itertools import product
import numpy as np
import pytest
from ghostscale.validation.soundingline.v37 import c,g,mechanics as m
from ghostscale.validation.soundingline.v37.base import OUT,read


def test_first_filing():
    x=read(OUT/"EXACT.json")["result"]
    assert set(x["checks"])=={k+"0" for k in "CEGAFHDB"}
    assert all(r["replay"] for r in x["checks"].values())
    assert len(list(c.grid()))==144 and len(list(g.cells()))==16
    assert x["projections"]["C2"]["panels"]==2880
    assert x["projections"]["G2"]["panels"]==5760


def test_forward_against_all_paths():
    p=np.array([.7,.3])
    t=np.array([[.75,.25],[.3,.7]])
    e=np.array([[.2,.5],[.8,.1],[.4,.3]])
    mass=0.
    true=np.zeros((3,2))
    for a,b,k in product(range(2),repeat=3):
        val=p[a]*t[a,b]*t[b,k]*e[0,a]*e[1,b]*e[2,k]
        mass+=val
        true[np.arange(3),[a,b,k]]+=val
    gamma,count,score=c.fb(np.log(e)[None],p,t,True)
    assert score[0]*3==pytest.approx(np.log(mass))
    np.testing.assert_allclose(gamma[0],true/mass)
    assert count.sum()==pytest.approx(2.)
    with pytest.raises(ValueError):
        c.panel({"world":"invalid"},"fixture",0)


def test_g_information_and_corruption():
    assert abs(g.point(0.,0.)[2]-2/np.pi)<1e-12
    assert abs(g.point(1.,1.)[1])<1e-12
    with pytest.raises(ValueError,match="diary shape"):
        g.ceiling(np.ones((5,4)),-np.ones(5),np.array([0,5]),np.ones(4))
    # A short balanced diary gives identical uncensored integrated means.
    np.testing.assert_allclose(g.exact()["simple"],[.25,-.125],atol=1e-10)


def test_exact_controls():
    assert m.h0()["minimum_true"]==13
    assert m.d0()["none"][-1]==[-1.,-1.,0.]
    assert m.f0()["utilities"][0,0]==1
    assert m.b0()[0]<.5
    with pytest.raises(ValueError):
        m.conflict("one",.1,.2,0)
    with pytest.raises(ValueError):
        m.attention("unknown",1,1,False,False,False,0,0)
