"""This is a demonstration in a made world, not evidence about people."""
import json
import numpy as np
import pytest

from runners import run_v37 as queue
from runners import audit_v37 as audit
from ghostscale.validation.soundingline.v37 import calibrate as cal
from ghostscale.validation.soundingline.v37.base import OUT, ROOT, read, sha


def test_rosters():
    for name,counts in [("E",(954,190800)),("G1",(16,3200)),("G2",(144,5760))]:
        p=read(OUT/"plans"/(name+".json"))
        token=p.pop("identity")
        assert queue.seal(p)==token
        assert (len(p["cells"]),sum(n for c,n in p["cells"]))==counts
        assert len({queue.seal(cell) for cell,n in p["cells"]})==counts[0]
        assert p["pins"]["ghostscale/validation/soundingline/v37/"+name[0].lower()+".py"]==p["qualification"]["pins"][0]
        assert p["qualification"]["passed"]
        for rel,h in p["pins"].items():
            assert sha(ROOT/rel)==h
    assert cal.configuration("G2",{},19)=={}
    assert cal.configuration("G2",{},20)==dict(simple_only=True)


def test_nonmonotone_and_bar():
    def result(positive,n=200):
        return dict(cell={"world":"none"},counts=dict(shift=dict(available=n,positive=positive)))
    assert not any(x.get("index")==0 for x in cal.gates("E",[result(0)])["failures"])
    assert any(x.get("endpoint")=="shift" for x in cal.gates("E",[result(21)])["failures"])
    # Check C1 independently of a planted-size trend.
    def c1(n):
        return cal.gates("C1",[dict(cell=dict(world="none"),counts=dict(modes=dict(
            available=200,positive=n)))])["passed"]
    assert c1(20) and not c1(21)


def test_verified_chunk(tmp_path):
    row=dict(id="a",cell=0,rep=1)
    q=[row]
    for label in ("original","replay"):
        queue.freeze(tmp_path/(label+".z"),q)
    spec=dict(id="a",cell=0,start=1,stop=2,original=sha(tmp_path/"original.z"),threads=1,device=False)
    (tmp_path/"complete.json").write_text(json.dumps(spec),encoding="utf-8")
    assert queue.resolve(tmp_path,"a",0,1,2)[1]==q
    queue.freeze(tmp_path/"replay.z",[dict(row,rep=0)])
    with pytest.raises(ValueError):
        queue.resolve(tmp_path,"a",0,1,2)


def test_forecast_gate_and_null():
    q=read(OUT/"G_PILOTS.json")
    assert q["panels"]==80
    for r in q["terms"].values():
        assert r["covered"]>=34 and abs(r["mean"]-.25)<=2*r["sem"]
    assert read(OUT/"E_PILOTS.json")["panels"]==280
    assert not cal.gates("G1",[])["passed"]


def test_independent_rulings():
    values={k:[-.2,-.3,-.1] for k in ("shift","omitted","band","common","direct","direct_common")}
    values["band"]=[0.,-.01,.01]
    row=dict(result=dict(values=values,bands=[1,2,3]))
    calls=audit.independent("E",row,{"incidents":6},{})
    assert calls["style"] and not calls["band"] and calls["shift"]
    with pytest.raises(ValueError):
        audit.independent("E",row,{"incidents":7},{})
    limits=[[-.2,.1,-.4,-.3,-.5],[.4,.3,.4,.3,-.1]]
    r={"result":{"simple":{"n":[2,2],"limits":limits}}}
    assert audit.independent("G2",r,{"simple_only":True},{})=={
        "simple_current":False,"simple_lagged":True,"simple_specific":False}
    s={"result":dict(scores=dict(hmm2=[1.]*100,static2=[1.]*100,smooth=[1.]*100),
                     gain=[0,0],limits=[[0,0],[0,0]],features=[None,None,None])}
    control=dict(choice=[("static",2),("hmm",2)],threshold=.5,sign=1)
    assert audit.independent("C1",s,{},control)==dict(modes=False,crowd=None)
    s["result"]["gain"][0]=10
    with pytest.raises(ValueError):
        audit.independent("C1",s,{},control)
