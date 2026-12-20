"""Independent price geometry, payoff reconstruction and hold fixtures for V36."""
import json
import numpy as np
import pytest
from ghostscale.validation.soundingline.v36 import anonymous as old, codec, direction as d, f
from ghostscale.validation.soundingline.v36.protocol import encode
from runners.direction_v36_worker import check_block


def test_reflection_empty_and_corrupt():
    assert all(d.gates().values())
    x = np.array([[.5,.5],[.7,.3],[.8,0.]])
    y = np.array([[.6,.1],[1.,1.],[-.4,.3]])
    z,good,possible,err = d.reflect(x,y)
    assert possible.all() and good.tolist() == [True,False,True]
    np.testing.assert_allclose(z,[[.1,.6],[.7,.3],[-.4,-.3]],atol=1e-12)
    with pytest.raises(ValueError):
        d.reflect(x,y*2)


def test_actual_actuation_and_sensor_check():
    g = np.random.default_rng(9)
    x = g.normal(0,.2,(18,10))
    y = x+g.normal(0,.07,(18,10))
    inv = g.normal(0,.3,(5,8))
    z,valid,possible,errors = d.physical_controls(x,y,inv,g,g)
    assert possible.all() and valid.all() and np.max(errors)<1e-10
    def priced(v):
        return .85*v[...,:5]@inv, (1+v[...,5:])/2
    for a,b,c in zip(priced(x),priced(y),priced(z),strict=True):
        for shift in (0,a):
            np.testing.assert_allclose(np.linalg.norm(c-shift,axis=-1),
                np.broadcast_to(np.linalg.norm(b-shift,axis=-1),valid.shape),atol=1e-10,rtol=0)
    z,v,_,_ = d.physical_controls(x,x,inv,g,g)
    assert not v.any() and (z==x).all()


def example(group, layout):
    g = old.stream("fixture","direction",group)
    stem,kind = group.split("-")
    if stem=="F":
        model = dict(w=f.population(g,1)[0],size=8 if kind=="neural" else 4)
    else:
        arm = [0,kind,8 if kind=="joint" else 20]
        model = dict(w=g.normal(0,.25,codec.dims(arm)),arm=arm)
    job = dict(group=group,stream="fixture",n=9,alignment=dict(selected=0))
    return json.loads(encode(d.block(job,model,layout,0)))


@pytest.mark.parametrize("group",old.ARMS)
@pytest.mark.parametrize("layout",["graph","roles"])
def test_held_blocks(group,layout):
    row = example(group,layout)
    check_block(row,group,9)
    assert row == example(group,layout)
    row["means"][next(iter(row["trace"]))][1] += .1
    with pytest.raises(ValueError,match="world trace"):
        check_block(row,group,9)


def test_changed_public_noise_rejected():
    row = example("F-evolve","roles")
    i = row["audit"]["scene"]["audience"].index(True)
    row["audit"]["scene"]["noise"][i] += .5
    with pytest.raises(ValueError,match="F reconstruction"):
        check_block(row,"F-evolve",9)
