"""This is a demonstration in a made world, not evidence about people."""
import numpy as np
import pytest

from ghostscale.validation.soundingline.v37 import g, g_repair as repair
from runners.check_v37_recovery import compare_saved


def test_saved_totals(tmp_path):
    a,b=tmp_path/"old",tmp_path/"new"
    for folder in (a,b):
        folder.mkdir()
        (folder/"0000.json").write_bytes(b"{}")
    assert compare_saved(a,b,1)
    (b/"0000.json").write_bytes(b'{"n":0}')
    with pytest.raises(ValueError):
        compare_saved(a,b,1)


def law():
    z=np.repeat([-1.,1.,-1.,1.],8)
    c=np.tile([0.,1.],16)
    x=np.column_stack([np.ones(32),z,c,z*c])
    beta=np.array([4.,.25,.50,.1])
    starts=np.arange(0,33,8)
    y=x@beta+np.repeat([-.95,-.95,.95,.95],8)
    return x,y,starts,beta


def terms(x,y,starts,p,order=7,fn=repair.integrate):
    nodes,w=np.polynomial.hermite_e.hermegauss(order)
    weights=np.log(w/np.sqrt(2*np.pi))+.5*nodes**2
    return fn(x,y,starts,x@p[:-1],nodes,weights,np.exp(p[-1]),g.SD[1])


def test_joint_information_against_gaussian():
    x,y,starts,beta=law()
    point=np.r_[beta,np.log(.65)]
    a,grad,info=terms(x,y,starts,point)
    base,basegrad,baseinfo=terms(x,y,starts,point,fn=g.integrate)
    np.testing.assert_allclose(a,base,atol=1e-10)
    np.testing.assert_allclose(grad[:-1],basegrad,atol=1e-10)
    np.testing.assert_allclose(info[:-1,:-1],baseinfo,atol=1e-10)
    def exact(p):
        val=0.
        derivatives=np.zeros(5)
        for i,j in zip(starts[:-1],starts[1:]):
            z=x[i:j]
            c=z[:,2]
            r=y[i:j]-z@p[:-1]
            vx=np.exp(2*p[-1])*np.ones((j-i,j-i))
            cov=np.eye(j-i)+vx+g.SD[1]**2*np.outer(c,c)
            u=np.linalg.solve(cov,r)
            val-=.5*((j-i)*np.log(2*np.pi)+np.linalg.slogdet(cov)[1]+r@u)
            derivatives[:-1]+=z.T@u
            derivatives[-1]+=u@vx@u-np.trace(np.linalg.solve(cov,vx))
        return val,derivatives
    truth,scores=exact(point)
    assert abs(a-truth)<1e-9
    np.testing.assert_allclose(grad,scores,atol=1e-9)
    eps=1e-5
    hess=np.stack([(exact(point-eps*e)[1]-exact(point+eps*e)[1])/(2*eps)
                   for e in np.eye(5)])
    np.testing.assert_allclose(info,hess,atol=1e-7)
    fit=repair.ceiling(x,y,starts,beta)
    np.testing.assert_allclose(fit["beta"],beta,atol=1e-8)
    assert abs(exact(np.r_[beta,np.log(fit["intercept_sd"])])[1][-1])<1e-5


def test_censored_and_bad_support():
    x,y,starts,beta=law()
    y=np.maximum(y-4,0)
    beta[0]-=4
    p=np.r_[beta,np.log(.65)]
    ll,gradient,information=terms(x,y,starts,p,19)
    for i,e in enumerate(np.eye(len(p))):
        plus=terms(x,y,starts,p+1e-5*e,19)
        minus=terms(x,y,starts,p-1e-5*e,19)
        assert abs(gradient[i]-(plus[0]-minus[0])/2e-5)<2e-6
        np.testing.assert_allclose(information[i],(minus[1]-plus[1])/2e-5,atol=2e-6)
    with pytest.raises(ValueError):
        repair.ceiling(x,-y-1,starts,beta)


def test_fresh_plan_pairing_and_denominators():
    from runners import repair_v37_g as r
    stages = r.layouts(1)
    assert [sum(n for _,n in stages[s]) for s in r.STAGES]==[80,3200,5760]
    assert all([i for start,stop in r.batches(w,j,n) for i in range(start,stop)]==list(range(n))
               for w,rows in stages.items() for j,(_,n) in enumerate(rows))
    assert next(r.batches("Gpilot",0,40))==(0,1)
    both = dict(simple_current=True,ceiling_current=True)
    calls = [both]*20 + [dict(simple_current=False)]*20
    assert r.counts("G2",calls)==dict(simple_current=dict(available=40,positive=20),
                                      ceiling_current=dict(available=20,positive=20))
    with pytest.raises(ValueError):
        r.counts("G2",calls[::-1])


def test_repair_qualification_exercises_both_terms():
    from runners import repair_v37_g as r
    def sample(x,y):
        return {"ceiling":{"estimate":[x,y],"se":[.01,.01]}}
    data = {"arrow":[sample(.25,0)]*40, "lagged":[sample(0,.25)]*40}
    assert r.qualification(data)["passed"]
    data["lagged"] = [sample(.25,.3)]*40
    assert not r.qualification(data)["passed"]
