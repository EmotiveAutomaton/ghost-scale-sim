"""This is a demonstration in a made world, not evidence about people."""
import numpy as np
import pytest
from ghostscale.validation.soundingline.v37 import d
from ghostscale.validation.soundingline.v37.base import encode


def test_forecast_is_prequential():
    x=np.array([[0,0,1,0]])
    weights=np.array([[2.,1.,8.,4.]])
    probs=np.exp(-d.forecast(x,weights))
    np.testing.assert_allclose(probs,[[.2,3/7,1/8,4/16]],rtol=0,atol=1e-12)
    x[0,-1]=3
    np.testing.assert_array_equal(probs[:,:-1],np.exp(-d.forecast(x,weights))[:,:-1])


def test_switch_and_horizon():
    t=d.scene(np.random.default_rng(6),"roles",10)
    t["onset"][:]=60
    t["coins"][0].fill(.2)
    t["calls"][:]=True
    none=d.generate(t,"none",np.inf)
    attended=d.generate(t,"attended",np.inf)
    np.testing.assert_array_equal(none["action"][:,:59],attended["action"][:,:59])
    np.testing.assert_array_equal(none["final_habit"],t["sign"])
    np.testing.assert_array_equal(attended["final_habit"],t["sign"]*.5)
    assert np.all(attended["charge"]==9.)
    future=d.generate(t,"horizon",np.inf)
    t["calls"][:]=False
    assert encode(future)==encode(d.generate(t,"horizon",np.inf))


def test_pilot_and_exact_counts():
    t=d.scene(np.random.default_rng(2),"graph",12)
    cut=d.stable_thresholds(t)
    dev=d.development(t,"attended",cut)
    with pytest.raises(ValueError):
        d.lock([dev]*39)
    weights=d.lock([dev]*40)
    scores=d.evaluate(t,"attended",cut,weights)["scores"]
    assert set(scores)==set(d.NAMES) and all(v.shape==(12,) for v in scores.values())
    row=d.d3(dict(transfer="graph",users=80,count=8),"fixture",0,cut,weights)
    assert np.all(row["observed"]==8)
    assert row["positive"]==bool(row["limits"][0]>0)
