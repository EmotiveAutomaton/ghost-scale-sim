"""Known-answer, inert and damaged cases for the anonymous intervention operator."""
import numpy as np
import pytest
from ghostscale.validation.soundingline.v36 import anonymous as a, codec, f


def pair(arm):
    family,kind=arm.split("-")
    models=[]
    for i in range(2):
        g=a.stream("test",arm,i)
        if family.startswith("B"):
            spec=[0,kind,8 if kind=="joint" else 20]
            models.append(dict(w=g.normal(size=codec.dims(spec))*.25,arm=spec))
        else:
            models.append(dict(w=f.population(g,1)[0],size=8 if kind=="neural" else 4))
    return models


def test_match_and_known_rejections():
    assert all(a.gates().values())
    x=np.eye(3)[:,:,None]
    assert a.full_rank(x) and not a.full_rank(np.stack([x[0],x[1],x[0]+x[1]]))
    with pytest.raises(ValueError,match="invalid profile"):
        a.match(x,x*np.nan,np.ones(3),np.ones(3))
    assert a.match(x,x,[0,.5,.5],[.33,.33,.34])==[[1,1],[2,2]]
    assert a.locked_similarity(x,x*0,[[1,2]])==[None]


def test_excluded_panels():
    for case in a.CASES:
        z=a.challenge(case,"test",0)
        assert z==a.challenge(case,"test",0)
        if case in a.PLANTED:
            assert z["correct"]
        elif case in ("noise","duplicate","dependent"):
            assert not z["complete"]
    with pytest.raises(ValueError,match="invalid challenge"):
        a.challenge("unknown","test",1)


def test_equal_norm_and_empty_control():
    g=a.stream("null-check")
    x=g.normal(size=(40,5))*.12
    v=g.normal(size=x.shape)*.07
    draws,ok,n=a.random_controls(x,v,g)
    assert ok.all()
    np.testing.assert_allclose(np.linalg.norm(draws-x,axis=2),np.broadcast_to(n,ok.shape),atol=1e-12)
    assert not a.random_controls(x,0*v,g)[1].any()


@pytest.mark.parametrize("arm",a.ARMS)
def test_interventions(arm):
    models=pair(arm)
    lock=a.develop(arm,models,"fixture-dev",40)
    assert lock["selected"] is not None
    for layout in ("graph","roles"):
        r=a.intervention(arm,models,lock,"fixture",layout,1,24)
        assert r["n"]==24 and len(r["held"])==len(lock["pairs"])
        assert r["means"][5]>0
        assert np.array_equal(r["trace"][0],r["trace"][2])
        assert np.any(r["trace"][0]!=r["trace"][1])
        empty=a.intervention(arm,models,dict(lock,selected=None),"fixture",layout,1,24)
        assert empty["means"][5]==0 and empty["means"][1]==empty["means"][0]


def test_dictionary_deletion_equals_native_zeroing():
    g=a.stream("deletion-test")
    x=g.normal(size=(40,5))
    m=pair("B2-joint")[0]
    base,effect,_=a.b_profiles(m,x)
    force,s,_=codec.receive(x[None],m["w"][None],m["arm"],disable=3)
    np.testing.assert_allclose(base-effect[3],np.c_[force[0]/.85,2*s[0]-1],atol=1e-12)
    other=pair("F-evolve")[0]
    base,effect,_=a.f_profiles(other,"evolve",x)
    z=other["w"].copy()
    z[1]=z[3]
    out,_=f.respond(z[None],np.array([3]),x,"evolve")
    np.testing.assert_allclose(base-effect[1],out[0],atol=1e-12)


def test_resume_stale_and_broken_evidence(tmp_path):
    from runners.anonymous_v36_worker import compute,verify
    from ghostscale.validation.soundingline.v36.protocol import read,save
    job=dict(group="separate",rep=0,development="fixture-development",dev_n=40,parents=[],
             alignment=None,n=40,stream="exclusive-fixture")
    def interrupt(i):
        if i==2:
            raise InterruptedError
    with pytest.raises(InterruptedError):
        compute(job,tmp_path/"fit",tmp_path,interrupt)
    with pytest.raises(ValueError,match="checkpoint"):
        compute(dict(job,rep=1),tmp_path/"fit",tmp_path)
    compute(job,tmp_path/"fit",tmp_path)
    compute(job,tmp_path/"replay",tmp_path)
    assert verify(job,tmp_path)["n"]==10
    with pytest.raises(ValueError,match="stale"):
        verify(dict(job,rep=1),tmp_path)
    bad=read(tmp_path/"fit/payload.json")
    bad["rows"][0]["id"]=1000
    save(tmp_path/"fit/payload.json",bad)
    with pytest.raises(ValueError,match="replay"):
        verify(job,tmp_path)
    save(tmp_path/"replay/payload.json",bad)
    with pytest.raises(ValueError,match="panel ids"):
        verify(job,tmp_path)


def test_anonymous_roster_and_ineligible_ids():
    from runners.anonymous_v36 import inventory,proposed,validate
    from ghostscale.validation.soundingline.v36.protocol import digest,encode
    from collections import Counter
    plan=list(proposed("token",[]))
    assert len({j["id"] for j in plan})==298
    assert Counter(j["group"] for j in plan if j["stage"]=="primary")=={
        g:(16 if g in a.ARMS else 20) for g in a.ARMS+a.CASES}
    x=plan[42]
    valid=dict(job=x,identity=digest(encode(x)),state="verified",attempt=0,
               relative=x["id"]+"/try-00",receipt_sha="ok")
    reg=dict(token="token",jobs=plan,initial_used={"science":0,"protected":0})
    ledger=dict(registrations={"anonymous":"token"},used=reg["initial_used"],attempts=[valid],
                finished={x["id"]:valid},held={"noise":True})
    validate(reg,ledger)
    ready=inventory(reg,ledger,[dict(job=plan[43])],False)
    assert len(ready)==234 and all(j["group"]!="noise" and j!=x for j in ready)
    ledger["attempts"].append(valid.copy())
    with pytest.raises(ValueError,match="duplicate"):
        validate(reg,ledger)
    ledger["attempts"]=[dict(valid,identity="stale")]
    with pytest.raises(ValueError,match="binding"):
        validate(reg,ledger)
