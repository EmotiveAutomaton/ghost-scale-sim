"""This is a demonstration in a made world, not evidence about people."""
import numpy as np
import pytest
from ghostscale.validation.soundingline.v37 import e, z
from ghostscale.validation.soundingline.v37.base import ROOT, OUT, DOC, PACKET, digest, encode, read, sha


def test_identity():
    assert sha(DOC/"PACKET.md")==PACKET==read(OUT/"MANIFEST.json")["packet"]
    claim=next(c for c in read(ROOT/"docs/theory/CLAIMS.json")["claims"] if c["id"]=="G-V37-Z-1")
    assert sha(ROOT/claim["source_file"])==claim["source_sha256"]
    assert len(read(OUT/"MANIFEST.json")["units"])==32
    a=read(OUT/"A0.json")["result"]
    assert [round(a["rates"][k]["graph_roles"][0],2) for k in
            ("rate1","core","rate3","rate4","rate0")]==[2.48,1.42,.57,.39,-.28]


def test_paired():
    r=read(OUT/"Z1.json")["result"]
    assert len({a["payload"] for a in r["proofs"]})==114
    assert sum(a["stage"]=="primary" for a in r["proofs"])==96
    u,v=z.draws()
    for k,h in r["evidence"].items():
        p=OUT/"Z"/(k+".json")
        assert sha(p)==h
        rows=[b for fit in read(p) for b in fit["rows"]]
        assert len(rows)==512
        den=np.array([x["mask"].count("1")/50 for x in rows]).reshape(16,2,16)
        def sample(mat):
            return np.stack([((u@a)*v).sum(1) for a in mat.transpose(1,0,2)],1)
        for name in rows[0]["means"]:
            means=np.array([x["means"][name] for x in rows])
            assert np.array_equal(means[:,0],means[:,2])
            num=(means[:,4]-means[:,3]).reshape(16,2,16)
            pt=num.sum((0,2))/den.sum((0,2))
            boot=sample(num)/sample(den)
            width=np.quantile(np.max(abs(boot-pt),1),.95)
            for j,t in enumerate(("graph","roles")):
                q=r["groups"][k]["estimates"][name][t]
                np.testing.assert_allclose([pt[j]-width,pt[j]+width],q["simultaneous"],atol=1e-12)
                np.testing.assert_allclose(np.quantile(boot[:,j],[.025,.975]),q["ci"],atol=1e-12)


def test_known_and_missing():
    assert e.exact()["direct"]==-.75
    with pytest.raises(ValueError):
        e.generate(dict(world="unknown",writers=10,incidents=20),np.random.default_rng(0))
    assert z.ratio(np.zeros((16,2,16)),np.zeros((16,2,16)),z.draws())["graph"]["value"] is None
    assert len(list(e.cells()))==954
    assert read(OUT/"E0.json")["pilot"]["finished"]==280
