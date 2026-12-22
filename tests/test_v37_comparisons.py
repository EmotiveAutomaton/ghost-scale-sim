"""This is a demonstration in a made world, not evidence about people."""
import numpy as np
import pytest

from ghostscale.validation.soundingline.v37 import comparisons as c


def test_does_not_skip_holm_steps():
    a=dict(gate=True,lead=dict(share=.01,both_positive=True))
    d=dict(gate=True,share=.03,rule=True)
    b=dict(share=.04,rule=True)
    result=c.holm(a,d,b)
    assert [x["met"] for x in result.values()]==[True,False,False]
    d["share"]=.02
    assert all(v["met"] for v in c.holm(a,d,b).values())
    b["rule"]=False
    assert not c.holm(a,d,b)["B1"]["met"]
    d["gate"]=False
    with pytest.raises(ValueError):
        c.holm(a,d,b)


def test_multicomponent_contrasts_and_none():
    x=np.ones((4,2,4))
    draws=[np.tile(np.eye(4),(500,1))]*2
    a=np.stack([x,x+.04],-1)
    b=c.b1(dict(one=a,two=a[...,::-1],flat=a),draws)
    assert b["rule"] and b["share"]==1/2001
    a[:,1,:,1]=1.
    b=c.b1(dict(one=a,two=a[...,::-1],flat=a),draws)
    assert not b["rule"] and b["share"]==1.
    equal={k:x for k in ("plain","free","oracle","callout","horizon","combined")}
    data=dict(attended=dict(equal,free=x-.01,oracle=x-.02),none=equal,horizon=equal)
    d=c.d1(data,draws)
    assert d["gate"] and d["rule"] and not d["incremental"]
    np.testing.assert_allclose(d["oracle_share"]["free"],[.5,.5])
    data["none"]=dict(equal,oracle=x-.006)
    assert not c.d1(data,draws)["gate"]
