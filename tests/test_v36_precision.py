"""Eligibility, stream boundaries, interrupted work and reporting for precision1."""
from collections import Counter
from copy import deepcopy
import pytest

from runners.precision_v36 import ORDER, VARIANT, eligibility, roster, tasks, validate_roster
from ghostscale.validation.soundingline.v36.protocol import (
    BUDGET, START, LIMIT, FLOOR, admit, encode, digest, seed, read, save)
from ghostscale.validation.soundingline.v36.shard import run_one
from runners.check_v36 import verify_files


def design():
    b=dict(sources={f:f*64 for f in ORDER})
    return dict(binding=b,jobs=list(roster(b)))


def test_frozen_original_intervals_and_new_roster():
    got={f:[t for t,s in v["tests"].items() if s["crosses"]] for f,v in eligibility().items() if v["eligible"]}
    assert got=={"B":["graph","roles"],"F":["roles"],"G":["graph","roles"],"I":["roles"]}
    jobs=design()["jobs"]
    assert len(jobs)==len({a["id"] for a in jobs})==132
    assert Counter(a["family"] for a in jobs[:4])=={f:1 for f in ORDER}
    for f in ORDER:
        primary=[a for a in jobs if a["stage"]=="primary" and a["family"]==f]
        assert [a["rep"] for a in primary]==list(range(32))
        assert all(a["blocks"]==16 and a["n"]==50 and a["variant"]==VARIANT for a in primary)
        assert seed(f,"primary:"+VARIANT,"graph","held:world",0)!=seed(f,"primary:core","graph","held:world",0)


def test_no_old_work_or_held_work_and_reject_drift():
    reg=design()
    plan=reg["jobs"]
    x=plan[4]
    a=dict(job=x,identity=digest(encode(x)),state="verified",receipt_sha="sealed")
    ledger=dict(registrations=reg["binding"]["sources"],finished={x["id"]:a},
                held={"G":True},attempts=[a])
    validate_roster(reg,ledger)
    ready=tasks(plan,ledger,[dict(job=plan[5])],False)
    assert len(ready)==94 and ready[0]["family"]=="I"
    assert not any(j["family"]=="G" or j["stage"]=="pilot" or j==x for j in ready)
    for change in ("duplicate","unknown","identity"):
        wrong=deepcopy(ledger)
        if change=="duplicate":
            wrong["attempts"].append(a)
        elif change=="unknown":
            wrong["attempts"][0]["job"]["id"]="not-registered"
        else:
            wrong["attempts"][0]["identity"]="stale"
        with pytest.raises(ValueError):
            validate_roster(reg,wrong)
    with pytest.raises(ValueError,match="clock"):
        admit(START,dict(science=1,protected=1),dict(science=5,protected=5),FLOOR+LIMIT,0,2)
    with pytest.raises(ValueError,match="budget"):
        admit(START-50,BUDGET,dict(science=5,protected=5),FLOOR+LIMIT,0,2)


def test_excluded_resume_and_payload_corruption(tmp_path):
    # A separate fixture namespace never enters the scientific run.
    job=dict(design()["jobs"][2],variant="precision-fixture")
    def interrupt(count):
        if count==1:
            raise InterruptedError
    with pytest.raises(InterruptedError):
        run_one(job,tmp_path/"fit",interrupt)
    run_one(job,tmp_path/"fit")
    run_one(job,tmp_path/"replay")
    identity=digest(encode(job))
    assert verify_files(tmp_path,identity)["n"]==80
    with pytest.raises(ValueError,match="stale"):
        verify_files(tmp_path,"wrong")
    p=tmp_path/"replay/payload.json"
    data=read(p)
    data["rows"][0]["means"]["rival"]+=1
    save(p,data)
    with pytest.raises(ValueError,match="nonidentical"):
        verify_files(tmp_path,identity)
    save(tmp_path/"fit/payload.json",data)
    with pytest.raises(ValueError,match="reconstruction"):
        verify_files(tmp_path,identity)
