"""This is a demonstration in a made world, not evidence about people."""
import numpy as np
import pytest

from ghostscale.validation.soundingline.v36 import world
from ghostscale.validation.soundingline.v37 import a
from ghostscale.validation.soundingline.v37.base import encode, read, OUT
from runners import run_v37 as q
from runners.register_v37_c2 import allocate


def test_c2_namespace_and_pins():
    p = read(OUT/"plans/C2.json")
    assert p["identity"] == q.seal({k:v for k, v in p.items() if k!="identity"})
    record = read(OUT/"C2_STREAMS.json")
    prior = {int(k): v for item in record["changes"] for k,v in item["overlaps"].items()}
    cells = [(dict((k,v) for k,v in c.items() if k!="seed_namespace"), n) for c,n in p["cells"]]
    rebuilt, clashes = allocate(cells, prior)
    assert record["changes"] == clashes and q.seal(rebuilt) == record["roster"] == q.seal(p["cells"])
    assert len(prior)==5764 and sum(n for c,n in cells)==2880
    assert len({q.seal(row[0]) for row in cells})==144


def test_plant_and_commands():
    for transfer in ("source", "graph", "roles"):
        old = world.make(dict(family="A",stage="primary",variant="core",rep=0),
                         transfer, "held", 0, 1)
        m, inv = a.calibration(transfer)
        np.testing.assert_array_equal(m, old["M"])
        np.testing.assert_array_equal(inv, old["inverse"])
    y = np.array([[0., -1.], [0., 1.], [0., 0.]])
    np.testing.assert_allclose(a.requests(y, 2), [[0.,.85],[0.,-.85],[0.,0.]], atol=1e-14)
    for k in a.COMMANDS[:-1]:
        angle = np.pi*(1+2*np.arange(k))/k
        rays = np.stack((np.cos(angle), np.sin(angle)), 1)
        np.testing.assert_allclose(a.requests(-rays, k), .85*rays, atol=1e-14)
        for b in a.RATES:
            assert a.arms(k,b)["lookup"] == (b,"hard",k)
    assert "lookup" not in a.arms(0,0)
    with pytest.raises(ValueError):
        a.requests(y, 1)


def test_cost_analytical_and_corruption():
    t = a.tape(np.random.default_rng(0), "source", 1)
    t["x"].fill(0.)
    t["eps"].fill(0.)
    t["eta"].fill(0.)
    arm = a.arms(3, 1)["lookup"]
    w = np.zeros(a.dims(arm))
    assert abs(a.cost(t,w,arm,3).item()-8*(.02+.05*.25))<1e-12
    t["x"][0,0] = 1.
    t["eps"] = t["eps"][:1]
    assert abs(a.cost(t,w,arm,3).item()-(.7**2+.02+.05*.25+.85**2))<1e-12
    with pytest.raises(ValueError):
        a.cost(t, w[:-1], arm, 3)


def test_crossing():
    u = np.tile(np.eye(4), (500,1))
    diff = np.ones((4,2,4))
    diff[:,1] *= -1
    out = a.compare(diff, (u,u))
    assert out["share"] == 1. and not out["both_positive"]
    assert a.compare(np.abs(diff), (u,u))["share"] == 1/2001
    with pytest.raises(ValueError):
        a.compare(diff[:2], (u,u))
    assert [len(list(a.cases(s))) for s in a.SCHEDULE]==[30,70,70]
    assert len({encode(k) for k in a.all_addresses(0)}) == len(list(a.all_addresses(0)))


def test_pilot_round_trip_and_bad_weight():
    from ghostscale.validation.soundingline.v37.base import KEYS
    import json
    assert a.SCHEDULE == {"pilot":(40,1,40,8,3,40,40),"screen":(4,4,25,16,8,64,256),
                          "primary":(16,16,50,32,24,128,256)}
    args = ("pilot", "fixture", (2,1,0), 0, None)
    KEYS.clear()
    row = a.fit(*args)
    assert encode(row)==encode(a.fit(*args))
    raw = json.loads(encode(row))
    check = a.verify(*args,raw)
    assert len(check)==6 and len(check["lookup"]["blocks"])==2
    raw["models"]["dense"]["w"][0]+=100.
    with pytest.raises(ValueError):
        a.verify(*args,raw)
    KEYS.clear()
