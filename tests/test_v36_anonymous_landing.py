"""Independent public checks. No access to the workstation evidence store required."""
import math
from pathlib import Path

import numpy as np
import pytest

from ghostscale.validation.soundingline.v36.protocol import digest, encode, read, sha, TRANSFERS
from ghostscale.validation.soundingline.v36.anonymous import ARMS, CASES, PLANTED, stream
from runners.audit_v36_anonymous import raw
from runners.report_v36_anonymous import contrasts, weights

ROOT = Path(__file__).resolve().parents[1]/"results/v36"
OUT = ROOT/"anonymous"


def test_pins():
    index = read(OUT/"INDEX.json")
    manifest = read(ROOT/"ANONYMOUS_MANIFEST.json")
    audit = read(OUT/"RECEIPTS.json")
    require = index["registration"]
    assert require == manifest["registration"] == audit["registration"]
    assert sha(OUT/"RECEIPTS.json") == index["receipt_sha"]
    assert index["naming"] == read(ROOT/"J_VALIDITY.json")["stage"] == "SEALED"
    assert set(index["files"]) == {*ARMS,"calibration"}
    for name,entry in index["files"].items():
        assert name+".json" == entry["path"]
        assert sha(OUT/entry["path"]) == entry["sha256"]
    receipts = audit["records"]
    assert len(receipts) == 298 and sum(r["stage"] == "excluded" for r in receipts) == 42
    assert len({r["id"] for r in receipts}) == len({r["payload"] for r in receipts}) == 298
    for arm in ARMS:
        for u in read(OUT/(arm+".json"))["units"]:
            r, = [x for x in receipts if x["id"] == u["id"]]
            assert digest(encode(u["blocks"])) == r["rows_sha"]
            assert r["decision"] == digest(encode(u["alignment"]))
            assert r["parents"] == u["parents"] and r["stage"] == "primary"


def test_recoveries_and_ambiguous_panel():
    table = read(OUT/"calibration.json")
    receipts = read(OUT/"RECEIPTS.json")["records"]
    for g in CASES:
        obs = table[g]
        panel = obs["panels"]
        assert [r["id"] for r in panel] == list(range(200))
        for r in receipts:
            if r["stage"] == "primary" and r["group"] == g:
                start = 10*r["rep"]
                assert digest(encode(panel[start:start+10])) == r["rows_sha"]
        assert all(r["complete"] == (r["stable"] == r["k"] and r["rank"]) for r in panel)
        hits = sum(r["correct" if g in PLANTED else "complete"] for r in panel)
        assert obs["events"] == hits
        assert obs["criterion_pass"] == (hits >= 160 if g in PLANTED else hits <= 20)
    assert table["dependent"]["stable_all"] == 200
    assert table["dependent"]["complete"] == 0


@pytest.mark.parametrize("arm",ARMS)
def test_public_contrasts(arm):
    tab = read(OUT/(arm+".json"))
    gen = stream("analysis","paired-crossed",2000)
    fit,world = gen.multinomial(16,[1/16]*16,size=(2,2000))/16
    point, boot = [], []
    assert [x["rep"] for x in tab["units"]] == list(range(16))
    for t, tr in enumerate(TRANSFERS):
        rows = [[r["means"] for r in x["blocks"][16*t:16*t+16]] for x in tab["units"]]
        values = np.asarray(rows)
        num = values[:,:,4]-values[:,:,3]
        den = values[:,:,5]
        q = tab["summary"][tr]
        assert q["support"] == round(50*den.sum())
        assert q["intact"] == q["restored"]
        point.append(num.sum()/den.sum())
        assert q["selective_damage"] == pytest.approx(point[-1],abs=1e-12)
        for side,left,right in [("ci95",fit,world),("fit95",fit,world*0+1/16),
                                ("block95",fit*0+1/16,world)]:
            def sample(a):
                return ((left @ a)*right).sum(1)
            y = sample(num)/sample(den)
            np.testing.assert_allclose(q[side],np.percentile(y,[2.5,97.5]),atol=1e-12)
            if side == "ci95":
                boot.append(y)
        held = [v for x in tab["units"] for row in x["blocks"][16*t:16*t+16] for v in row["held"]]
        assert len(held) == q["held_possible"] == tab["development_pairs"]*16
        assert q["held_above"] == sum(x is not None and x >= .70 for x in held)
    radius = np.percentile(np.abs(np.array(boot).T-point).max(1),95)
    for z,tr in zip(point,TRANSFERS,strict=True):
        np.testing.assert_allclose(tab["summary"][tr]["simultaneous95"],[z-radius,z+radius],atol=1e-12)


def test_no_support_and_known_damage():
    x = np.zeros((16,2,16,12))
    for row in contrasts(x,weights()).values():
        assert row["support"] == 0 and row["ci95"] is row["selective_damage"] is None
    x[:,:,:,3:6] = [.25,.75,.5]
    for row in contrasts(x,weights()).values():
        assert math.isclose(row["selective_damage"],1) and row["empty_draws"] == 0
    x[0,0,0,5] = 1.1
    with pytest.raises(ValueError,match="eligibility"):
        contrasts(x,weights())


def test_corruption():
    a = [1.,2.,1.,.5,2.,1.,1.,2.,.5,2.,.3,32.]
    row = dict(n=1,held=[],trace=[[x] for x in a],means=a)
    assert raw(row,1)["means"] == a
    row["trace"][4][0] = a[4] = .5
    with pytest.raises(ValueError,match="mask"):
        raw(row,1)
