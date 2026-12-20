"""Known answers and offline independent checks on the precision publication."""
from collections import Counter
import json
from pathlib import Path
import zlib

import numpy as np
import pytest

from ghostscale.validation.soundingline.v36.protocol import read, sha
from runners.audit_v36_precision import controls
from runners.report_v36_precision import crossed

ROOT=Path(__file__).resolve().parents[1]/"results/v36"
OUT=ROOT/"precision"


def test_known_gain_inert_transfer_and_axis_isolation():
    x=np.zeros((32,2,16,2))
    x[:,0,:,1]=.25
    y=crossed(x,"B")
    assert y["graph"]["simultaneous95"]==[.25,.25]
    assert y["roles"]["ci95"]==[0,0]
    x[:,0,:,1]=np.arange(32)[:,None]
    x[:,1,:,1]=np.arange(16)[None,:]
    y=crossed(x,"I")
    assert y["graph"]["world95"]==[15.5,15.5] and y["roles"]["fit95"]==[7.5,7.5]
    with pytest.raises(ValueError):
        crossed(x[:16],"B")
    x[0,1,0,0]=np.nan
    with pytest.raises(ValueError):
        crossed(x,"G")


def test_wrong_censor_and_bad_twin_fail():
    tr={k:[256] for k in ("evade","neutral","scratch","candidate","rival")}
    tr.update({k+"_censored":[True] for k in ("evade","neutral","scratch")})
    controls("G",dict(trace=tr),{})
    tr["candidate"]=tr["evade"]=[4]
    with pytest.raises(ValueError,match="censor"):
        controls("G",dict(trace=tr),{})
    with pytest.raises(ValueError,match="twin"):
        controls("I",dict(trace=dict(free=[1],none_free=[0],twin=[1])),{})


def test_receipts_and_samples():
    index=read(OUT/"INDEX.json")
    proof=read(OUT/"RECEIPTS.json")
    assert sha(OUT/"RECEIPTS.json")==index["receipt_sha"]
    assert index["registration"]==read(ROOT/"PRECISION_MANIFEST.json")["registration"]==proof["registration"]
    assert len(proof["records"])==len({a["payload"] for a in proof["records"]})==140
    assert Counter((a["family"],a["stage"],a["n"]) for a in proof["records"])=={
        (f,stage,n):count for f in "BFGI" for stage,n,count in [("pilot",80,3),("primary",1600,32)]}
    assert read(ROOT/"CURRENT_STATUS.json")["precision"]["verified"]==128


@pytest.mark.parametrize("family",list("BFGI"))
def test_independent_crossed_intervals(family):
    meta=read(OUT/"INDEX.json")["files"][family]
    assert sha(OUT/meta["path"])==meta["sha256"]
    assert sha(ROOT/(family+"_CELLS.json"))==meta["opening"]
    table=read(OUT/meta["path"])
    receipts={x["id"]:x for x in read(OUT/"RECEIPTS.json")["records"] if x["stage"]=="primary"}
    assert [x["rep"] for x in table["fits"]]==list(range(32))
    for x in table["fits"]:
        r=receipts[x["id"]]
        assert [r[k] for k in ("family","rep","model","payload")]==[family,x["rep"],x["model"],x["payload"]]
    pair=np.asarray([x["pairs"] for x in table["fits"]])
    assert pair.shape==(32,2,16,2)
    key=json.dumps(["V36",family,"primary:precision1","both","bootstrap",0],separators=(",",":"))
    gen=np.random.default_rng(zlib.crc32(key.encode()))
    a=gen.multinomial(32,[1/32]*32,2000)
    b=gen.multinomial(16,[1/16]*16,2000)
    weights=(a[:,:,None]*b[:,None,:]).reshape(2000,512)
    delta=(pair[:,:,:,1]-pair[:,:,:,0]).transpose(1,0,2)
    means=delta.mean(axis=(1,2))
    boot=weights@delta.reshape(2,512).T/512
    radius=np.percentile(np.max(np.abs(boot-means),axis=1),95)
    for j,t in enumerate(("graph","roles")):
        x=table["summary"][t]
        assert (x["paired"],x["worlds"],x["fits"],x["blocks"])==(25600,800,32,16)
        assert x["gain"]==pytest.approx(means[j],abs=1e-10)
        np.testing.assert_allclose([x["candidate"],x["rival"]],pair[:,j].mean((0,1)),atol=1e-10,rtol=0)
        for k,values in (("ci95",boot[:,j]),("fit95",a@delta[j].mean(1)/32),
                         ("world95",b@delta[j].mean(0)/16)):
            np.testing.assert_allclose(x[k],np.percentile(values,[2.5,97.5]),atol=1e-10,rtol=0)
        np.testing.assert_allclose(x["simultaneous95"],[means[j]-radius,means[j]+radius],atol=1e-10,rtol=0)


def test_sunday_inventory_matches_tables_and_rejects_corruption(tmp_path):
    import shutil
    from runners.bind_v36 import validate_inventory
    folder=ROOT.parents[1]/"docs/exchange/NS1/G/dec19c/02-sunday"
    manifest=read(folder/"manifest.json")
    assert manifest["source"]==sha(OUT/"INDEX.json")
    for field,src in (("operator","report"),("independent","audit")):
        assert manifest[field]==sha(ROOT.parents[1]/f"runners/{src}_v36_precision.py")
    seen=validate_inventory(folder)
    assert len(seen)==16 and seen==validate_inventory(folder)
    for (_,to,name,_),raw in seen.items():
        f,t=name.split("-")[-2:]
        x=read(OUT/(f+".json"))["summary"][t]
        r=json.loads(raw)
        assert r["to"]==to and r["n"]==32 and r["estimate"]==x["gain"] and r["interval"]==x["simultaneous95"]
    copy=shutil.copytree(folder,tmp_path/"bad")
    body=copy/"to-S.jsonl"
    body.write_bytes(body.read_bytes().replace(b'"to":"S"',b'"to":"T"',1))
    with pytest.raises(ValueError):
        validate_inventory(copy)
