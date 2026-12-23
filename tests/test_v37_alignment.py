"""This is a demonstration in a made world, not evidence about people."""
import numpy as np
import pytest
from ghostscale.validation.soundingline.v37 import alignment as s, a, follow
from ghostscale.validation.soundingline.v37.base import KEYS


def test_analytic_rays_and_alignment():
    points=np.array([[1.,0.],[0.,1.],[-1.,0.],[0.,-1.]])
    np.testing.assert_allclose(s.target(points,"45"),-.85*points,rtol=0,atol=1e-12)
    xy=points+np.roll(points,1,axis=0)
    np.testing.assert_allclose(s.target(xy,"0"),a.requests(xy,4),rtol=0,atol=1e-12)
    values=np.array([[3.,4.],[6.,7.],[7.,8.]])
    assert s.interaction(values)==0.
    values[1,0]+=2.
    values[2,1]+=2.
    assert s.interaction(values)==2.


def test_replay_original_match_and_corrupted_ledger():
    KEYS.clear()
    c=dict(transfer="graph",life=32,namespace=1127103)
    data=s.fit("pilot",c,0)
    assert KEYS==follow.index(follow.addresses("A3","pilot",c,0))
    np.testing.assert_array_equal(s.reduce("pilot",data),s.reduce("pilot",s.fit("pilot",c,0)))
    data[0][0]["steps"][0]+=1
    with pytest.raises(ValueError):
        s.reduce("pilot",data)
    KEYS.clear()


def test_known_contrast_in_both_transfers():
    KEYS.clear()
    m,b=a.SCHEDULE["screen"][:2]
    sample=np.ones((m,b,3,2,2,3))
    sample[:,:,1,0,0,0]+=1.
    sample[:,:,2,1,0,0]+=1.
    values=s.outcome("screen",dict(graph=sample,roles=sample),1127200)
    np.testing.assert_allclose(values["alignment"]["estimate"],1.)
    np.testing.assert_allclose(values["smooth_turn"]["estimate"],0.)
    assert len(values["rows"])==6
    KEYS.clear()
