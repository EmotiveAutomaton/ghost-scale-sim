"""This is a demonstration in a made world, not evidence about people."""
from itertools import product
import numpy as np
import pytest
from ghostscale.validation.soundingline.v37 import floor
from ghostscale.validation.soundingline.v37.base import encode


def test_clipping_only():
    pairs=np.tile(np.array(list(product((0,1),repeat=2))),(6,1))
    x=np.zeros((24,4))
    x[:,0]=1
    x[:,2:]=pairs
    z=np.repeat(np.arange(-3,3),4)
    y=z+.5*x[:,2]+.125*x[:,3]
    _,sl=floor.slopes(x,np.stack((y,y.clip(min=0)),axis=1),np.arange(0,25,4))
    assert np.allclose(sl[:,0],.5) and np.allclose(sl[:,1],[0,0,0,.5,.5,.5])
    beta=floor.weighted(z[::4],sl,np.ones((1,6)))
    assert np.isclose(beta[0,0],0) and beta[0,1]>0
    with pytest.raises(ValueError,match="dispersion"):
        floor.weighted(z[::4]*0,sl,np.ones((1,6)))


def test_checked_tape():
    def replay():
        return floor.panel(dict(floor.CELL,namespace="fixture"),"floor-test-pilot",0)
    r=replay()
    assert encode(r)==encode(replay())
    floor.describe(r)
    r["terms"][3,0]+=1
    with pytest.raises(ValueError,match="panel"):
        floor.describe(r)
