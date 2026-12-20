"""Offline checks for V36 second reserve and its empty or missing contrasts."""
from collections import Counter
from pathlib import Path
import pytest
import numpy as np

from runners.audit_v36_late import COUNTS,control,labels
from runners.late_v36 import jobs
from runners.report_v36_late import estimate
from ghostscale.validation.soundingline.v36.protocol import PACKET,read,sha
from ghostscale.validation.soundingline.v36.late_r4 import G_FIELDS

ROOT=Path(__file__).resolve().parents[1]/"results/v36"
PUBLIC=ROOT/"second-reserve"


def test_source_and_receipt_roster():
    reg=read(ROOT/"SECOND_RESERVE_MANIFEST.json")
    index=read(PUBLIC/"INDEX.json")
    proof=read(PUBLIC/"RECEIPTS.json")
    assert sha(PUBLIC/"RECEIPTS.json")==index["receipt_sha"]
    assert index["registration"]==proof["registration"]==reg["registration"]
    assert index["packet"]==proof["packet"]==reg["packet"]==PACKET
    assert index["token"]==proof["token"]==reg["token"]
    assert Counter(x["group"] for x in proof["records"])==COUNTS
    assert proof["attempts"]=={"verified":720}
    for stage,records,count,worlds in (("primary",proof["records"],720,1600),("pilot",proof["excluded"],12,80)):
        assert [j["id"] for j in jobs(reg["token"],stage)]==[r["id"] for r in records]
        assert len({r["bound"] for r in records})==len({r["receipt"] for r in records})==count
        assert all(r["worlds"]==worlds and r["cpu"]>0 for r in records)
    assert index["total_slices"]==684
    assert read(ROOT/"J_VALIDITY.json")["stage"]=="SEALED"


@pytest.mark.parametrize("family",list("DEFG"))
def test_all_public_conditions(family):
    index=read(PUBLIC/"INDEX.json")
    meta=index["files"][family]
    path=PUBLIC/meta["file"]
    assert sha(path)==meta["sha256"]
    table=read(path)
    rows=table["cells"]
    assert len(rows)==meta["conditions"]==dict(D=36,E=324,F=216,G=108)[family]
    kind="D" if family=="E" else family
    expected={(tuple(j["levels"]),key) for j in jobs(index["token"],"primary") if j["family"]==kind
              for key in (["shared"] if family=="D" else labels(kind))}
    assert {(tuple(r["levels"]),r["condition"]) for r in rows}==expected
    empty=0
    for r in rows:
        assert set(r["results"])=={"graph","roles"}
        for x in r["results"].values():
            m=x["means"]
            assert (x["fits"],x["blocks"],x["worlds"],x["paired"])==(16,16,800,12800)
            assert set(x["contrasts"])==set(table["comparisons"])
            for k,(a,b) in table["comparisons"].items():
                v=x["contrasts"][k]
                assert [v["candidate"],v["rival"],v["gain"]]==pytest.approx([m[a],m[b],m[b]-m[a]],abs=1e-10)
                for key in ("ci95","fit95","block95"):
                    assert np.isfinite(v[key]).all() and v[key][0]<=v[key][1]
            if family=="D":
                num,_,hold=r["levels"]
                assert m["secondary_misses"]==(min(8,hold) if num==2 else 0)
                assert m["free_restored"]==m["release_count"]
            if family=="E":
                assert m["boundary_violations"]==0 and m["eligible"]==12
                if not r["condition"].startswith("q0.9-"):
                    assert m["questions"]==x["contrasts"]["net_question"]["gain"]==0
            if family=="F":
                assert m["reinstated"]==m["evolve"]
            if family=="G":
                assert x["eligible_help"]+x["missing_help"]==12800
                if not x["eligible_help"]:
                    empty+=1
                    assert m["help_time"] is None and m["neutral_help_time"] is None and m["help_censored"] is None
    if family=="G":
        assert empty==36


def test_gate_rejects_broken_restoration_or_unpriced_question():
    x=[0.]*18
    x[11]=.5
    with pytest.raises(ValueError,match="reinstatement"):
        control({"family":"F"},"normal-w1-q0.9",x,x)
    y=[0.]*25
    y[9],y[20],y[21],y[7]=12,8,8,1
    with pytest.raises(ValueError,match="independent answer"):
        control({"family":"D","levels":[0,"stable",1]},"q0.5-none",y,y)


def test_missing_help_is_never_a_256_step_result():
    x=np.zeros((16,2,16,len(G_FIELDS)))
    x[:,:,:,19:21]=256
    x[:,0,:8,22]=1
    x[:,0,:8,19]=5
    y=estimate(x,G_FIELDS,"G",{"prediction":("examples","neutral_examples")})
    assert y["graph"]["eligible_help"]==6400 and y["graph"]["means"]["help_time"]==5
    assert y["roles"]["eligible_help"]==0 and y["roles"]["means"]["help_time"] is None
