"""This is a demonstration in a made world, not evidence about people."""
import json
from pathlib import Path
import numpy as np
import pytest

from ghostscale.validation.soundingline.v38 import (
    design as d, runtime as rt, engine as e, stats, matrix_check as alt,
    person_models as p, collective_room as m, rage_and_titlepage as r,
    schemas as s, scoring as sc, returns as rec)
from runners import run_v38 as runner
from runners.bind_v36 import validate_inventory


def streams():
    return np.random.default_rng(1049),np.random.default_rng(50195)


def test_roster_and_crc(monkeypatch):
    assert tuple(len(list(d.cells(u))) for u in d.ORDER)==(
        22,32,632,7,176,22,40,48,101,60,2,176,256,2199,2)
    monkeypatch.setattr(d,"ORDER",("S2",))
    grid=d.build()
    keys=[]
    for layout in grid["grids"]["S2"]["layouts"]:
        for split,n in (("pilot",40),("primary",200)):
            for kind in ("world","bootstrap","aggregate"):
                keys.extend(d.address("S2",split,layout,kind,i) for i in range(1 if kind=="aggregate" else n))
    assert grid["streams"]==len(set(keys))==len(keys)
    assert grid["keys"]==d.seal(sorted(keys))


def test_release_fails_closed():
    before=dict(controller=1,registration=rt.PREVIOUS,state="settled or held",active={},
                readers=[],ready=[],states={"D":"diagnose","D3":"pending","H":"verified"})
    expected=before["states"]
    assert rt.blocked(before,expected,False) is None
    assert rt.blocked(before,expected,True)
    for key,value in (("ready",["D"]),("active",{"H":3}),("readers",[4]),("state","running"),
                      ("registration","other"),("states",{}),("states",dict(expected,H="fault")),
                      ("states",dict(expected,D="verified"))):
        assert rt.blocked(dict(before,**{key:value}),expected,False)


def test_evidence_required(tmp_path,monkeypatch):
    for name,path in (("ROOT",tmp_path),("OLD",tmp_path/"old"),("CHAIN",tmp_path/"plan.json")):
        monkeypatch.setattr(rt,name,path)
    plan=dict(plans={"one":0})
    token=d.seal(plan)
    monkeypatch.setattr(rt,"PREVIOUS",token)
    rt.save(rt.CHAIN,dict(plan,identity=token))
    old=rt.OLD/"STATUS.json"
    rt.save(old,dict(controller=1,created=3,registration=token,state="settled or held",
                     active={},ready=[],states={"one":"verified"}))
    monkeypatch.setattr(rt,"alive",lambda *args:False)
    monkeypatch.setattr(rt.psutil,"process_iter",lambda *args:[])
    path=rt.OLD/"follow/one"
    evidence=tmp_path/"results/v37/continuation/one/primary.json"
    rt.save(evidence,[1])
    rt.save(path/"primary/settled.json",dict(id="x",sha=d.sha(evidence)))
    rt.save(path/"STATUS.json",dict(id="x",audit=d.sha(evidence),stage="primary",
                                    pid=3,created=7,state="verified"))
    assert not rt.predecessor()[0]
    (rt.OLD/"STOP").touch()
    assert rt.predecessor()[0]
    (rt.OLD/"STOP").rename(rt.OLD/"inactive")
    rt.save(evidence,[2])
    assert rt.predecessor()[0]


def test_algebra_only():
    assert p.exact()["zero"]==60
    assert m.exact()["rooms"][0]["legal"]==[(1,2,0)]
    assert r.exact()["posterior"][1]=="23/25"
    np.testing.assert_allclose(s.exact()["fidelity"],[1.,2/3,1/96])


@pytest.mark.parametrize("unit,logged", [("P1",True),("P2",False),("P3",True)])
def test_likelihood_gradients(unit,logged):
    c=dict(list(d.cells(unit))[-1],logged=logged,steps=5)
    data=p.generate(c,streams()[0],n=30)
    b=np.array([.05,.1,-.1,.07,-.09])
    for model in ("A","B"):
        arr=p.arrays(data,np.arange(30),c,model)
        value,gradient=p.objective(arr,b)
        delta=np.eye(5)*1e-6
        approx=[(p.objective(arr,b+h)[0]-p.objective(arr,b-h)[0])/2e-6 for h in delta]
        np.testing.assert_allclose(approx,gradient,atol=2e-7,rtol=0)
        if unit=="P1":
            score,g=alt.matrix(arr)(b)
            assert abs(score-value)<1e-10
            np.testing.assert_allclose(g,gradient,atol=1e-11)
    if not logged:
        assert not p.naive(data,False)[[0,4],:].any()
        assert len(arr[6])==3


def test_reference_assignments():
    rng=streams()[0]
    for n in (2,3,4,5):
        for _ in range(50):
            v=rng.integers(-3,4,(n,n))
            np.fill_diagonal(v,0)
            for pair in (False,True):
                assert np.array_equal(m.solve(v,pair),alt.allocation(v,pair))


@pytest.mark.parametrize("unit",["P1","M1","M2","M3","R1","R2","R3","S1","S2"])
def test_small_fixture_roundtrip(unit):
    c=list(d.cells(unit))[-1]
    fn=e.MODELS[unit[0]].panel
    kw={"shape":(3,3,5)} if unit[0]=="S" else {"n":30 if unit[0]=="P" else 7}
    row=json.loads(d.encode(fn(c,*streams(),**kw)))
    sc.verify(unit,c,row,streams()[1],False)
    if unit in ("P1","M1"):
        other=fn(c,*streams(),**kw,solver=alt.refit if unit=="P1" else alt.allocation)
        assert alt.discrepancy(row,other)<1e-6
    if unit=="M3":
        assert row["counts"][6]==0
        assert np.all(np.array(row["raw"])[:,2]==np.array(row["raw"])[:,3])
    if unit=="S1":
        assert row["oracle"]==0
    sample=sc.reduce_cell(unit,c,[sc.compact(row)]*3,streams()[1],"fixture")
    rec.choose(unit,sample)
    row["estimate"]["low"]=np.asarray(row["estimate"]["low"])+.0001
    with pytest.raises(ValueError):
        sc.verify(unit,c,row,streams()[1],False)


def test_calibration_not_criterion():
    rows=[]
    for c in d.cells("P1"):
        hit=0 if not c["dose"] else {0.15:1,.3:2,.5:2}[c["dose"]]
        rows.append(dict(cell=c,n=200,a=hit if c["world"]=="weights" else 0,
                         b=hit if c["world"]=="arrows" else 0))
    assert sc.qualify("P1",rows)["passed"]
    rows[0]["b"]=20
    rows[1]["b"]=16
    assert not sc.qualify("P1",rows)["passed"]
    rows[1]["b"]=15
    assert sc.qualify("P1",rows)["passed"]
    rows[3]["b"]=11
    assert not sc.qualify("P1",rows)["passed"]
    assert not sc.monotone([1,2,1])


def test_prices_and_controls():
    slip,vent=list(d.cells("R1"))[:2]
    for c in (slip,vent):
        sample=r.panel(c,*streams(),n=15)
        cell=sc.reduce_cell("R1",c,[sample,sample],streams()[1],"fixture")
        assert sc.qualify("R1",[cell])["passed"]
    for half in [1,4,12]:
        for renewal in [True,False]:
            assert np.isclose(r.bellman(half,renewal),r.timing(half,renewal)@np.arange(1,61))


def test_capacity_and_surprise():
    for repair in (False,True):
        x=s.panel(dict(k=1),*streams(),shape=(3,3,5),repair=repair)
        assert x["single"]==x["oracle"]==0
    y=s.panel(dict(reversal=True),*streams(),shape=(3,3,5),cutoff=.01)
    assert y["width"][0,4]==3 and y["width"][-1,4]>3
    assert y["cost"][4]<.25


@pytest.fixture
def isolated(tmp_path,monkeypatch):
    for module in (rt,e,rec,runner):
        for name in ("HOME","OUT","DOC","LEAF","OLD"):
            if hasattr(module,name):
                monkeypatch.setattr(module,name,tmp_path/name)
    monkeypatch.setattr(rt,"archive",lambda:tmp_path/"raw")
    monkeypatch.setattr(rt,"resources",lambda:None)
    monkeypatch.setattr(runner,"STATUS",tmp_path/"HOME"/"STATUS.json")
    return tmp_path


def noop(*args):
    pass


def test_receipt_recovery(isolated):
    layout=dict(unit="Rfixture",index=0,cell=dict(next(d.cells("R2")),q=.417),attempt=0,salt=0)
    base=rt.archive()/"fixture"
    direct=e.where(base,layout,"pilot",0)
    partial=direct/"try-000"/"original.z"
    rt.atomic(partial,b"interrupted")
    e.collect("fixture",layout,"pilot",3,None,noop)
    e.collect("fixture",layout,"pilot",3,None,noop)
    assert partial.read_bytes()==b"interrupted" and len(e.batches(direct))==1
    row=e.audit("fixture",layout,"pilot",3,None)
    assert row["summary"]["n"]==3
    rt.atomic(e.batches(direct)[0].parent/"replay.z",b"truncated")
    with pytest.raises(ValueError,match="unverified replay"):
        e.audit("fixture",layout,"pilot",3,None)


def test_partial_inventory_and_independent_audit(isolated,monkeypatch):
    unit="Rfixture"
    layouts=[dict(unit=unit,attempt=0,index=j,cell=dict(next(d.cells("R2")),q=.173+j*.03),salt=0)
             for j in (0,1)]
    grid=dict(cells=2,layouts=[v for l in layouts for v in (l,dict(l,attempt=1))],pilot=2,primary=3)
    monkeypatch.setattr(e,"grid_for",lambda _:grid)
    monkeypatch.setattr(rt,"binding",lambda:"demo")
    def local(job):
        for slot in (0,1):
            e.run_shard(job,slot,noop)
        return []
    monkeypatch.setattr(runner,"launch",local)
    rt.save(rec.OUT/"T0.json",dict(plan="demo",utc=rt.utc()))
    rec.open_leaf("demo",{},dict(Rfixture=runner.timing("demo",unit,0)))
    assert not validate_inventory(rec.LEAF/"01-bind")
    item=runner.ordinary("demo",unit,{})
    assert item["warrant"]=="DESCRIPTIVE ONLY"
    assert runner.certified(rec.OUT/unit/"FINAL.json","demo")==item
    rec.file_family("demo",{unit:item},unit)
    assert len(validate_inventory(rec.LEAF/"01-bind"))==4
    for file in isolated.rglob("*.md"):
        assert file.read_text(encoding="utf-8").splitlines()[0]==d.CAVEAT
    monkeypatch.setattr(rec,"EXACT",())
    monkeypatch.setattr(rec,"ORDER",(unit,))
    rec.close("demo",{unit:item})
    rec.close("demo",{unit:item})
    assert len(validate_inventory(rec.LEAF/"02-close"))==4
    assert d.sha(rec.LEAF/"02-close/manifest.json")==d.read(rec.OUT/"VERIFY.json")["leaf"]
    with pytest.raises(ValueError):
        rec.inventory(rec.LEAF/"01-bind","demo",d.CAVEAT,dict(S=[],T=[]),{},rt.utc())


def test_holm_on_two_complete_transfers():
    def fixture(k,a):
        return dict(cell=dict(k=k),tails=np.ones((2,2))*.02,
                    paired=dict(estimate=np.array(a),low=np.array(a)-.001))
    first=[fixture(k,[[.05,.03],[.05,.03]]) for k in (3,4,8)]
    second=[dict(cell=dict(reversal=True),fee=[1,.01,.02,.03,.015],
                 tails=np.ones((2,3))*.04,paired=dict(estimate=np.ones((2,3)),low=np.ones((2,3))*.1))]
    assert all(v["met"] for v in sc.holm(first,second).values())
    first[0]["paired"]["low"][1,1]=-.001
    check=sc.holm(first,second)
    assert not check["S1"]["met"] and check["S2"]["met"]
    first[-1]["tails"][1,0]=.03
    assert not any(v["step"] for v in sc.holm(first,second).values())


def test_waiter_acquires_no_production_lease(isolated,monkeypatch):
    monkeypatch.setattr(rt,"predecessor",lambda:("V37 active",dict(controller=1)))
    monkeypatch.setattr(runner.time,"sleep",lambda _: (rt.HOME/"STOP").touch())
    monkeypatch.setattr(runner,"active",lambda *args:pytest.fail("early admission"))
    runner.wait("demo")
    assert rt.shared(runner.STATUS)["state"]=="operator hold"
    assert not (rt.OLD/"owner.lock").exists()
    assert not (rt.OUT/"T0.json").exists()


def test_not_twice_or_after_lost_release(isolated,monkeypatch):
    old=rt.OLD/"owner.lock"
    rt.atomic(old,b"predecessor")
    events=iter([(None,{"stage":"clean"}),("owner back",{}),("V37 active",{})])
    monkeypatch.setattr(rt,"predecessor",lambda:next(events))
    monkeypatch.setattr(runner.time,"sleep",lambda _: (rt.HOME/"STOP").touch())
    monkeypatch.setattr(runner,"active",lambda *args:pytest.fail("race lost"))
    runner.wait("demo")
    assert old.read_bytes()==b"predecessor"
    with rt.exclusive(rt.HOME/"waiter.lock"):
        with pytest.raises(OSError):
            runner.wait("demo")


def test_repair_once_and_hold_only_dependents(isolated,monkeypatch):
    actions=[]
    def fixture(token,unit,a,stage,cutoff,prior):
        actions.append((a,stage))
        path=e.file_for(unit,a,stage)
        value=dict(gate=dict(passed=False,checks=[1],failures=[{"reason":"fixture"}]))
        rt.save(path,value)
        return value
    monkeypatch.setattr(runner,"phase",fixture)
    monkeypatch.setattr(runner,"timing",lambda *args:{})
    first=runner.ordinary("demo","M1",{})
    assert first["warrant"]=="INSTRUMENT FAILED"
    second=runner.ordinary("demo","M2",{"M1":first})
    assert not second["executed"] and second["held_by"]=="M1"
    assert actions==[(0,"pilot"),(0,"primary"),(1,"pilot"),(1,"primary")]
    assert (rt.OUT/"M1_DIAGNOSIS.md").read_text(encoding="utf8").startswith(d.CAVEAT)


def test_binding_detects_source_changes(isolated,monkeypatch):
    src=isolated/"instrument.py"
    grid=isolated/"grid.json"
    rt.atomic(src,b"first")
    rt.save(grid,[1,2])
    monkeypatch.setattr(rt,"ROOT",isolated)
    monkeypatch.setattr(rt,"LAYOUT",grid)
    body=dict(packet=d.PACKET,predecessor=rt.PREVIOUS,sources={src.name:d.sha(src)},layout=d.sha(grid))
    plan=dict(body,identity=d.seal(body))
    assert rt.validate(plan,isolated)==plan["identity"]
    rt.atomic(src,b"second")
    with pytest.raises(ValueError,match="changed source"):
        rt.validate(plan,isolated)


def test_nonpositive_gap_and_missing_groups():
    assert sc.ratio(0,0) is None
    assert rec.boundaries("M2",[dict(cell=dict(world="mixed"),honest=None,partisan=1)])==[]
    rows=[dict(cell=dict(world="arrows",steps=i,r=.70,logged=True,dose=.15),
               n=200,arrows=[160]*5,ki_arrows=[50]*5) for i in (7,21)]
    bound=rec.boundaries("P2",rows)
    assert len(bound)==5 and bound[0]["first_80"]==7 and bound[0]["first_ki"] is None


def test_crossover_plot_and_starting_roster():
    from xml.etree import ElementTree
    curve=[dict(q=i/100,rage=.2,structural_rage=-.2,exit=-.3,structural_exit=0.) for i in range(101)]
    svg=ElementTree.fromstring(rec.crossover_figure(curve))
    assert len(svg.findall(".//{*}polyline"))==4
    assert d.EXACT==("P0","M0","R0","S0")
    assert d.CORE==("P1","M1","R1","S1","P2","P3","M2","M3","R2","R3","S2")
    assert sum(40*len(list(d.cells(u))) for u in d.ORDER[:-1])==150920
