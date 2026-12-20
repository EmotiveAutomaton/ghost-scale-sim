"""Check the public release against its own receipts without access to bulk evidence."""
from collections import Counter
from pathlib import Path
import numpy as np
import pytest

from ghostscale.validation.soundingline.v36.protocol import read,sha,encode,PACKET
from runners.report_v36_reserve import crossed, FIELDS
from runners.reserve_v36 import roster

BASE=Path(__file__).resolve().parents[1]
ROOT=BASE/"results/v36/reserve"


def test_group_membership():
    manifest=read(ROOT/"INDEX.json")
    assert manifest["packet"]==PACKET and manifest["excluded"]==21
    assert sha(ROOT/"RECEIPTS.json")==manifest["receipt_sha"]
    records=read(ROOT/"RECEIPTS.json")["records"]
    assert [x["id"] for x in records]==[x["id"] for x in roster(manifest["token"],"primary")]
    assert len(set(x["id"] for x in records))==1536
    assert len(set(x["bound"] for x in records))==1536
    assert all(x["worlds"]==1600 and x["cpu"]>0 for x in records)
    counts=Counter(x["group"] for x in records)
    assert set(counts)==set(FIELDS)==set(manifest["groups"])
    assert sum(r["conditions"] for r in manifest["groups"].values())==1518
    for group,m in manifest["groups"].items():
        assert m["jobs"]==counts[group]
        file=ROOT/m["file"]
        assert sha(file)==m["sha256"]
        data=read(file)
        assert data["fields"]==FIELDS[group]
        assert len({(tuple(r["levels"]),r["condition"]) for r in data["cells"]})==m["conditions"]
        for r in data["cells"]:
            assert set(r["results"])=={"graph","roles"}
            for x in r["results"].values():
                assert len(x["mean"])==len(data["fields"])
                assert 0<=x["eligible"]<=x["paired"]==12800
                if x["eligible"]==0:
                    assert group=="R5-I" and "-none-" in r["condition"] and x["gain"] is None
                else:
                    assert x["gain"]==pytest.approx(x["rival"]-x["candidate"],abs=1e-10)
                    assert x["ci95"][0]<=x["ci95"][1]
        if group.startswith("R6"):
            lookup={(tuple(c["levels"]),c["condition"]):c["results"] for c in data["cells"]}
            for (levels,label),cells in lookup.items():
                if label.endswith("restore"):
                    assert cells==lookup[levels,label.replace("restore","intact")]


def test_support_weighted_contrast():
    a=np.zeros((16,2,16,3))
    a[:,0,:,:]=[.1,.3,.5]
    r=crossed(a,"R5-I",True)
    assert r["graph"]["eligible"]==6400 and r["roles"]["gain"] is None
    assert r["graph"]["gain"]==pytest.approx(.4)
    assert r["graph"]["ci95"]==pytest.approx([.4,.4])
    a[0,0,0,0]=np.nan
    with pytest.raises(ValueError):
        crossed(a,"R5-I",True)


def test_unchanged_evidence_and_claims():
    status=read(ROOT.parent/"CURRENT_STATUS.json")
    assert status["finished"]==status["registered"]==357
    assert status["first_reserve"]["verified"]==1536
    claims=read(BASE/"docs/theory/CLAIMS.json")["claims"]
    for row in claims:
        if row["id"].startswith("G-V36-"):
            assert sha(BASE/row["source_file"])==row["source_sha256"]
    assert read(ROOT.parent/"J_VALIDITY.json")["stage"]=="SEALED"
