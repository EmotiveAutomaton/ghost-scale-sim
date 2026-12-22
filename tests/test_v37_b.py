"""This is a demonstration in a made world, not evidence about people."""
import numpy as np
import pytest
from ghostscale.validation.soundingline.v37 import b
from ghostscale.validation.soundingline.v37.base import encode
from ghostscale.validation.soundingline.v37.mechanics import b0


def test_b0_and_balanced_law():
    values=b0()
    got=b.scores(np.array([.6]),np.array([.8]),np.array([True]),{"one":10.,"two":10.})
    np.testing.assert_allclose(np.exp(-got[0]),values[:2],atol=1e-12)
    x=np.ones(4)
    assert np.isclose(b.fit(x,np.array([1,1,1,0])),np.log(3.))
    assert b.fit(x,np.zeros(4))==0 and b.fit(x,x)==40.
    with pytest.raises(ValueError):
        b.fit(x,np.zeros(3))


def test_fresh_transfer_episodes():
    for t in ("graph","roles"):
        u,v=b.scenes(np.random.default_rng(1),t,4,5)
        assert u.shape==v.shape==(4,300)
        assert np.array_equal(np.unique(u),b.LEVELS)
        assert np.array_equal(np.unique(v),b.LEVELS)
    args=("fixture","fixture",0,"roles",0,4)
    result=b.b1(*args)
    assert encode(result)==encode(b.b1(*args))
    assert all(r["loss"].shape==(4,2) for r in result.values())
    case=b.b2("fixture","fixture","roles","one",.1,0)
    assert case["prefix"].shape==(9,) and len(case["choices"])==256


def test_boundaries():
    sample=[{"prefix":[0]+[1]*8}]*160+[{"prefix":[-1]*9}]*40
    assert b.counts(sample,"one")["first"]==2
    assert b.counts(sample,"flat")["first"] is None
    assert b.counts(sample,"two")["first"] is None
    assert b.counts(sample,"one")["tied"][0]==160
    with pytest.raises(ValueError):
        b.counts(sample[:-1],"one")
