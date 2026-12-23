"""This is a demonstration in a made world, not evidence about people."""
from itertools import product
import numpy as np
import pytest
from runners import run_v37 as q
from ghostscale.validation.soundingline.v37 import (
    follow as p, follow_scores as score, e_repair as repair, e, a, b, d)
from ghostscale.validation.soundingline.v37.base import KEYS, read, OUT, encode
import json


def test_writer_support():
    # The early and late groups belong to different sets of writers.
    rows=np.array([(w,u,i,k,gap) for w,u,i,k in product(range(6),(0,1),(-1,1),(-1,1))
                   for gap in ((-2,-1,1,2) if w<3 else (1,2,4,5))])
    w,u,i,k,gap=rows.T
    band=np.digitize(gap,[0,3])
    y=20+4*w+.3*i+.2*k+.1*gap-u*np.array([1.,.5,.25])[band]
    data=(w,u,i,k,y,gap,band,np.ones(len(y),bool))
    first=np.ones((15,6),int)
    first[0]=[2,2,2,0,0,0]
    found=repair.estimate(data,6,np.random.default_rng(9),15,first)
    assert found["rejected"]["band"]>=1
    assert found["calls"]["band"] and np.allclose(found["values"]["direct"],-.75)
    direct=w<3
    bad=repair.estimate((*data[:-1],direct),6,np.random.default_rng(9),15,first)
    assert bad["calls"]["direct"] is None and bad["calls"]["band"]
    null=repair.estimate((*data[:4],y+u*np.array([1.,.5,.25])[band],*data[5:]),6,
                         np.random.default_rng(3),15,first)
    assert abs(null["values"]["shift"][0])<1e-10
    assert abs(null["values"]["band"][0])<1e-10
    ok=repair.estimate(data,6,np.random.default_rng(3),15,np.ones((15,6)))
    old=e.estimate(data,6,np.ones((1,6)))
    assert all(abs(v[0]-old[k][0])<1e-9 for k,v in ok["values"].items())


def test_atomic_schedule():
    assert len(set(p.UNITS))==len(p.UNITS)
    for k,n in (("Erepair",190800),("A2",32),("A3",160),("F",7776),("H",6200),
                ("D",32),("D3",6000),("B",32),("B2",3600),("A4",32),("Cfast",2880),
                ("Cslow",2880),("Frenew",7776),("H48",1000),("Gtwo",5760),
                ("C100",14400),("G100",14400)):
        assert sum(n0 for _,n0 in p.roster(k,"primary"))==n
    assert len(p.roster("Emix","primary"))==486
    with pytest.raises(ValueError):
        p.roster("Z","primary")
    c={"transfer":"graph","life":65,"namespace":1}
    assert p.index(p.addresses("A2","primary",c,0))!=p.index(p.addresses("A2","screen",c,0))


def settings():
    t={k:1 for k in d.NAMES if k!="plain"}
    cuts={k:dict(surprise=2.,free=2.) for k in a.TRANSFERS}
    weights={k:{w:t for w in d.WORLDS} for k in a.TRANSFERS}
    return dict(cut=cuts,pilot=weights,D=dict(cut=cuts,pilot=weights),
                C=read(OUT/"C_PILOTS.json"),moments=read(OUT/"plans/C1.json")["cells"][0][0]["moments"])


@pytest.mark.parametrize("unit,stage", [("A2","pilot"),("A3","pilot"),("A4","pilot"),
    ("F","pilot"),("Frenew","primary"),("H","pilot"),("D","cut"),("D","pilot"),
    ("D","screen"),("D3","pilot"),("B","screen"),("B2","pilot"),("C100","pilot"),
    ("Erepair","pilot")])
def test_pair(unit,stage):
    c=dict(p.roster(unit,stage)[0][0],namespace="fixture-only")
    locks=settings()
    def pair():
        KEYS.clear()
        x=p.run(unit,stage,c,0,locks)
        assert KEYS==p.index(p.addresses(unit,stage,c,0))
        return encode(x)
    raw=pair()
    assert raw==pair()
    score.verify(unit,stage,c,0,json.loads(raw),locks)


@pytest.mark.parametrize("unit",["A2","A3","A4","D","B"])
def test_comparison_shapes(unit):
    grid=[]
    for cell,n in p.roster(unit,"screen"):
        c=dict(cell,namespace="fixture-only")
        x=p.run(unit,"screen",c,0,settings())
        v=score.verify(unit,"screen",c,0,json.loads(encode(x)),settings())
        summary=score.summarize(unit,"screen",c,[v]*n,None)
        grid.append((c,summary))
    result=score.outcome(unit,"screen",grid)
    assert len(encode(result))>50
    if unit=="D":
        assert result["gate"] and result["share"]==1
    if unit=="A2":
        assert len(result["table"])==6


def test_queue_dependencies():
    from runners import continue_v37 as cont
    e=lambda name:True
    assert cont.ready({}, {},e)==["Erepair","A2"]
    assert cont.ready({"Erepair":1,"A2":2},{},e)==[]
    assert cont.ready({}, {"A2":"verified"},lambda k:k!="Erepair")==["A3"]
    states={k:"verified" for k in p.CORE}
    states.update(D="diagnose",D3="pending",Erepair="INSTRUMENT FAILED")
    assert cont.ready({},states,e)==["A4"]
    states.update({k:"verified" for k in p.RESERVE[:5]})
    assert cont.ready({},states,e)==["Gtwo"]


def test_receipt_round_trip_and_failure(tmp_path,monkeypatch):
    from runners import continue_v37 as m
    from ghostscale.validation.soundingline.v37.base import PACKET, digest
    local=tmp_path/"stages"
    monkeypatch.setattr(m,"LOCAL",local)
    monkeypatch.setattr(m,"RESULTS",tmp_path/"results")
    monkeypatch.setattr(m,"archive",lambda:tmp_path/"bulk")
    monkeypatch.setattr(m,"capacity",lambda:None)
    c=dict(p.roster("A2","pilot")[0][0],namespace="fixture-only")
    keys={str(k):digest(v) for k,v in p.index(p.addresses("A2","pilot",c,0)).items()}
    spec={"packet":PACKET,"pins":{},"plans":{"A2":{"stages":{"pilot":[[c,1]],"primary":[[c,1]]}}}}
    args=(spec,q.seal(spec),"A2","pilot",{},"known",keys)
    result=m.stage_run(*args)
    assert result["complete"]==1 and result["state"]=="verified"
    assert m.stage_run(*args)==result
    dest=m.file("A2","pilot")
    dest.write_bytes(dest.read_bytes()+b" ")
    with pytest.raises(ValueError,match="settlement"):
        m.stage_run(*args)
    with pytest.raises(ValueError,match="stream coverage"):
        m.chunk(tmp_path/"bad","A2","pilot",0,c,0,1,{},{},"known")
    assert (tmp_path/"bad"/"failed.json").exists()
