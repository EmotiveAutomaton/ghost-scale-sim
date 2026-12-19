"""V36 launch gates. All fit examples use excluded streams."""
from pathlib import Path
import copy
import os
import sys
import time
import numpy as np
import pytest

from ghostscale.validation.soundingline.v36 import protocol as p
from ghostscale.validation.soundingline.v36.codec import dims, send, receive
from ghostscale.validation.soundingline.v36.fixtures import controls, revise, project
from ghostscale.validation.soundingline.v36.shard import run_one
from ghostscale.validation.soundingline.v36.world import make, observe, physical, bridge
from ghostscale.validation.soundingline.v36.fit import rollout
from ghostscale.validation.soundingline.v36.bank import bank
from runners import run_v36 as controller
from runners.check_v36 import reconstruct,exact,verify_files


def job(family="G",variant="core"):
    return dict(rep=0,family=family,variant=variant,stage="pilot")


def test_exact():
    exact(controls())
    assert len(bridge())==4
    assert revise(0,"outside",1)==0
    with pytest.raises(ValueError):
        project([0],[0],1)


def test_clock_space_budget_and_share():
    ok=[p.T0+1,dict(science=2,protected=1),dict(science=10,protected=5),p.FLOOR+p.LIMIT,0,2]
    p.admit(*ok)
    for i,k in [(0,p.START),(0,p.T0-1),(1,p.BUDGET),(3,p.FLOOR),(4,p.LIMIT),(5,3)]:
        altered=ok.copy()
        altered[i]=k
        with pytest.raises(ValueError):
            p.admit(*altered)


def test_duplicate_lock_and_stale_lease(tmp_path):
    with controller.owner(tmp_path/"run.lock"):
        with pytest.raises(OSError):
            with controller.owner(tmp_path/"run.lock"):
                pytest.fail("duplicate")
    assert not controller.alive(os.getpid(),1)
    with pytest.raises(ValueError):
        controller.inputs("X")
    with pytest.raises(ValueError):
        p.validate({"sha":"old"},{"sha":"new"})


def test_pins(tmp_path):
    pin=controller.capsule(tmp_path,"G")
    root=tmp_path/"capsules"/pin
    (root/controller.SCI/"g.py").write_text("bad")
    with pytest.raises(ValueError):
        controller.audit(root,pin)


def test_survives_interrupted_fit_and_block(tmp_path,monkeypatch):
    from ghostscale.validation.soundingline.v36 import g
    root=tmp_path/"work"
    spec=job()
    native=g.fit
    def crash_run(spec):
        native(spec)
        raise InterruptedError
    with monkeypatch.context() as ctx:
        ctx.setattr(g,"fit",crash_run)
        with pytest.raises(InterruptedError):
            run_one(spec,root/"fit")
    (root/"fit"/"model.json.part").write_text("{")
    def break_off(n):
        if n==1:
            raise InterruptedError
    with pytest.raises(InterruptedError):
        run_one(spec,root/"fit",break_off)
    ck=root/"fit"/"graph-00.json"
    prev=ck.stat().st_mtime_ns
    run_one(spec,root/"fit")
    assert ck.stat().st_mtime_ns==prev
    run_one(spec,root/"replay")
    receipt=verify_files(root,p.digest(p.encode(spec)))
    assert receipt["n"]==80
    with pytest.raises(ValueError):
        verify_files(root,"stale")
    payload=p.read(root/"fit"/"payload.json")
    payload["rows"][0]["n"]=39
    with pytest.raises(ValueError):
        reconstruct(payload)
    with pytest.raises(ValueError):
        run_one(job("F"),root/"fit")


def test_discrete_only_and_no_future_input():
    gen=np.random.default_rng(9)
    for kind,k in (("joint",16),("heads",20),("dense",12),("lookup",0)):
        arm=(2,kind,k)
        w=gen.normal(size=(1,dims(arm)))
        assert w.size<=256
        y=gen.normal(size=(1,50,5))
        msg=send(y,w,2)
        a=receive(msg,w,arm)
        y[:]=gen.normal(size=y.shape)
        b=receive(msg,w,arm)
        assert np.array_equal(a[0],b[0])
        assert len(np.unique(np.concatenate(a[:2],axis=-1)[0],axis=0))<=4
    j=job("A")
    t=make(j,"roles","test",0,10)
    v=observe(t,t["x"],0.,0,1)
    t["eps"][-1] *= -1
    t["responsive"] = ~t["responsive"]
    np.testing.assert_array_equal(v,observe(t,t["x"],0.,0,1))


def test_physics_and_last_price():
    t=make(job("A"),"source","pilot",0,4,steps=1)
    assert np.allclose(np.linalg.norm(t["M"],axis=0),1)
    arm=(2,"joint",4)
    w=np.zeros((1,dims(arm)))
    free=rollout(t,w,arm,1,sensing="fixed")
    priced=rollout(t,w,arm,1)
    np.testing.assert_allclose(priced-free,.05*.25)
    bad=w.copy()
    bad[0,-10]=np.nan
    with pytest.raises(ValueError):
        rollout(t,bad,arm,1)


def test_registration_and_precedence():
    assert len(bank())>1000
    plan=controller.jobs({"A":"mock","B":"other"})
    assert len({q["id"] for q in plan})==len(plan)
    assert all(q["stage"]=="pilot" for q in controller.qualified(plan,{"held":{},"finished":{}},[]))
    assert len(controller.dependencies(next(q for q in plan if q["stage"]=="primary")))==4


@pytest.mark.parametrize("family,variant",[("A","rate4"),("B","ent0.001"),("F","core"),("G","core")])
def test_early_pilot(family,variant,tmp_path):
    run_one(job(family,variant),tmp_path)
    assert reconstruct(p.read(tmp_path/"payload.json"))==80


@pytest.mark.parametrize("family",list("CDEHI"))
def test_later_branches(family,tmp_path):
    from ghostscale.validation.soundingline.v36.d import feasible
    spec=job(family)
    run_one(spec,tmp_path/"fit")
    run_one(spec,tmp_path/"replay")
    assert verify_files(tmp_path,p.digest(p.encode(spec)))["n"]==80
    evidence=p.read(tmp_path/"fit"/"payload.json")
    for row in evidence["rows"]:
        t=row["trace"]
        if family=="C":
            assert all(d==0 for r,d in zip(t["omission"],t["discovered"]) if r==0)
            assert np.all(np.asarray(t["adoption_numerator"])<=t["adoption_denominator"])
        if family=="D":
            u,ok=feasible([2,-2],[1,1],.75)
            assert ok and abs(u.sum()-.75)<1e-10 and max(abs(u))<=1
            assert not feasible([1],[1],2)[1]
            assert max(t["pin_errors"])==0
        if family=="E":
            assert max(t["unauthorized"])==0 and max(t["questions0.9"])<=12
            assert max(t["questions0.5"])==0
        if family=="H":
            assert all(z in (0,1) for z in t["candidate"])
            assert max(t["vector_price"])<=60*(.01+.05*.6**2)+1e-9
        if family=="I":
            assert set(t["twin"])=={.5} and not any(t["none_free"])
            assert len(evidence["model"]["shuffle_gain"])==200
        t["rival"].pop()
        with pytest.raises(ValueError):
            reconstruct(evidence)
