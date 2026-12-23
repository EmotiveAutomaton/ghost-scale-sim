"""This is a demonstration in a made world, not evidence about people."""
import numpy as np
import pytest
from ghostscale.validation.soundingline.v37 import a2_repair as j, a, a_follow as af
from ghostscale.validation.soundingline.v37.base import KEYS


def test_averaging_preserves_law_and_reverses_with_label():
    g=np.random.default_rng(927)
    tapes=[a.tape(g,"roles",4) for _ in range(9)]
    z=g.normal(0.,.5,(65,4,2))
    x,y=g.uniform(-.78,.78,(2,4,3))
    results=[]
    for angles in (x,y):
        obj=j.series(j.expand(tapes,3),0,angles,np.repeat(z,3,axis=1))
        for r in range(3):
            ref=af.stranger(tapes,0,angles[:,r],z)
            np.testing.assert_allclose(ref["error"],obj["error"][:,:,r],rtol=0,atol=1e-10)
            np.testing.assert_allclose(ref["physical"],obj["physical"][:,r],rtol=0,atol=1e-10)
        results.append(obj["error"].mean((1,2)))
    a0,b0=results
    assert not np.array_equal(a0,b0)
    assert np.array_equal(a0-b0,-(b0-a0))


def test_same_target_only_uses_prefix():
    g=np.random.default_rng(950)
    seen=g.normal(size=(65,3,2))
    actual,prior=g.normal(size=(2,65,3,8))
    initial=j.common(seen,actual,prior)
    np.testing.assert_allclose(initial[-1],af.predict(seen,actual,prior)[-1])
    np.testing.assert_allclose(initial[0],np.sum((actual[-1]-prior[-1])**2,axis=-1))
    actual[4:64]+=10
    changed=j.common(seen,actual,prior)
    np.testing.assert_array_equal(initial[:4],changed[:4])
    assert not np.allclose(initial[4:],changed[4:])
    assert j.describe(np.array([0.,.9,.8,.7,.6,.5,.4,.3]))["matched"]==64


def test_zero_and_broken_control():
    controls=[dict(estimate=[0.,0.]) for _ in j.PREFIX]
    assert j.tied(controls)
    controls[-1]["estimate"][1]=.0201
    assert not j.tied(controls)
    with pytest.raises(ValueError):
        j.tied(controls[:-1])


def test_production_shape_and_replay(monkeypatch):
    monkeypatch.setattr(j,"REPEATS",3)
    monkeypatch.setitem(a.SCHEDULE,"pilot",(2,1,4))
    c=dict(transfer="graph",life=65,namespace=930102)
    KEYS.clear()
    fit=j.fit("pilot",c,0)
    original,fixed=j.reduce("pilot",c,fit)
    replay=j.reduce("pilot",c,j.fit("pilot",c,0))
    for before,after in zip((original,fixed),replay,strict=True):
        assert len(before)==12
        for name in before:
            np.testing.assert_array_equal(before[name],after[name])
    fit[0]["0"]["shared"]["common"][-1,0,0]+=1.
    with pytest.raises(ValueError):
        j.reduce("pilot",c,fit)
    KEYS.clear()
