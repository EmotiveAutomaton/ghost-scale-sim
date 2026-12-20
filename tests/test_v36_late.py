"""R3/R4 qualification, information boundaries and safe resume."""
import copy
from itertools import product
import numpy as np
import pytest

from ghostscale.validation.soundingline.v36 import d,e,g,late_r3 as r3,late_r4 as r4
from ghostscale.validation.soundingline.v36.protocol import read,save,encode,digest,admit,BUDGET,START,FLOOR,LIMIT
from ghostscale.validation.soundingline.v36.bank import bank
from runners.late_v36 import jobs,owner,collect,reconstruct,compress,decompress


def trial(group,rep=0):
    return next(j for j in jobs("excluded","pilot") if j["group"]==group and j["rep"]==rep)


def test_coverage():
    plan=list(jobs("x","primary"))
    assert len(set(j["id"] for j in plan))==720==len(plan)
    assert len(list(jobs("x","pilot")))==12
    designs={tuple(j["levels"]) for j in plan if j["group"]=="R3-DE"}
    actual={(n,q,r,event,h) for n,event,h in designs for q,r in product(r3.R3["reliability"],r3.R3["refusal"])}
    assert actual=={tuple(v.values()) for k,v in bank().items() if k.startswith("R3-")}
    pairs={tuple(j["levels"]) for j in plan if j["family"]=="F"}
    actual={(w,s,t,q,size) for s,size in pairs for w,t,q in product(r4.R4["weight"],r4.R4["target"],r4.R4["audience"])}
    assert actual=={tuple(v.values()) for k,v in bank().items() if k.startswith("R4-")}


def test_no_future_or_permission_leak():
    def hist(event):
        return r3.histories(np.random.default_rng(11),32,"roles",2,event,4)
    a,b=hist("transient"),hist("durable")
    for field in ("full","hist","base","allowed","features","choice"):
        assert np.array_equal(a[field][:,:10],b[field][:,:10])
    assert not np.array_equal(a["full"][:,10:],b["full"][:,10:])
    assert (a["choice"][:,6:10]==2).all() and a["allowed"][:,10:].all()
    with pytest.raises(ValueError):
        r3.pattern("false",np.arange(5))


def test_question_gain_refusal_and_fee():
    p=np.full((2,5),.5)
    targets=np.array([[4]*5,[0]*5])
    loss=-np.log(p)
    eligibility=np.zeros_like(p,bool)
    eligibility[:,0]=True
    def run(q,denied):
        return r3.clarify(p,targets,loss,np.zeros_like(p),np.zeros_like(p),eligibility,
                          q,q,np.full_like(p,denied))
    cost,asked,denied=run(.90,0)
    assert np.all(asked==1) and np.all(denied==0) and (cost<loss.mean(1)).all()
    assert not run(.90,1)[1].any() and not run(.5,0)[1].any()
    assert np.allclose(run(.5,0)[0],np.log(2))
    with pytest.raises(ValueError):
        run(.25,0)
    assert r3.information(.5,.5)==pytest.approx(0)
    assert r3.information(.5,1)==pytest.approx(np.log(2))


def test_delivery_and_motor_remapping():
    a=r4.route_data(np.random.default_rng(7),32,"graph","normal")
    b=r4.route_data(np.random.default_rng(7),32,"graph","mapping")
    assert all(np.array_equal(x,y) for x,y in zip(a[:3],b[:3])) and a[3]==-b[3]
    scores=np.array([[1.],[-1.]])
    y=np.array([1,-1])
    r,acted=r4.delivery(scores,y,np.zeros(2),0,.5)
    assert not acted.any() and not r.any()
    assert (r4.delivery(scores,y,np.zeros(2),1,.9)[0]>0).all()
    censored=r4.first_cross(np.zeros((4,10)),.8)
    assert (censored[0]==256).all() and censored[1].all()


def test_ownership_and_caps(tmp_path):
    with owner(tmp_path/"held"):
        with pytest.raises(OSError):
            with owner(tmp_path/"held"):
                pytest.fail("duplicate owner")
    zero=dict(science=0,protected=0)
    cost=dict(science=3,protected=1)
    for clock,used,free in [(START,zero,FLOOR+LIMIT),(START-5,BUDGET,FLOOR+LIMIT),(START-5,zero,FLOOR)]:
        with pytest.raises(ValueError):
            admit(clock,used,cost,free,0,1)


@pytest.mark.parametrize("group",["R3-DE","R4-G","R4-F-small","R4-F-expanded"])
def test_interrupted_group(group,tmp_path):
    j=trial(group)
    parents={}
    if j["family"]=="D":
        parents={"D":d.fit(j),"E":e.fit(dict(j,family="E"))}
    if j["family"]=="G":
        parents={"G":g.fit(j)}
    def stop(n):
        if n==1:
            raise InterruptedError
    with pytest.raises(InterruptedError):
        collect(j,parents,tmp_path/"fit",stop)
    completed=tmp_path/"fit/graph-00.z"
    stamp=completed.stat().st_mtime_ns
    collect(j,parents,tmp_path/"fit")
    assert completed.stat().st_mtime_ns==stamp
    collect(j,parents,tmp_path/"replay")
    report=reconstruct(j,tmp_path)
    assert report["worlds"]==80
    data=decompress(tmp_path/"fit/panel.z")
    for row in data["rows"]:
        for key,x in row["traces"].items():
            if j["family"]=="D":
                evidence=dict(zip(r3.FIELDS,x,strict=True))
                assert max(evidence["questions"])<=12 and max(evidence["boundary_violations"])==0
                assert evidence["release_count"]==evidence["free_restored"]
                assert set(evidence["occupancy"])=={.5} and set(evidence["release_count"])=={4}
                if key.startswith("q0.5"):
                    assert x[3]==x[4] and max(x[7])==0
            if j["family"]=="F":
                assert x[0]==x[11]
            if j["family"]=="G" and key.endswith("w0-q0.5"):
                assert not any(x[15]) and not any(x[18])
    with pytest.raises(ValueError):
        collect(dict(j,rep=99),parents,tmp_path/"fit")
    first=next(iter(data["rows"][0]["traces"].values()))
    first[0][0]+=1
    for stage in ("fit","replay"):
        compress(tmp_path/stage/"panel.z",data)
    with pytest.raises(ValueError):
        reconstruct(j,tmp_path)
