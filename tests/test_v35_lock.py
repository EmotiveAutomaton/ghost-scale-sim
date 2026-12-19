"""Reconcile the immutable pre-interpretation record against portable artifacts."""
from importlib import import_module
from runners.freeze_v35 import LOCK, SECOND, DOC, checked, digest, read, report


def test_discovery_lock():
    z = read(LOCK)
    assert z["verified_jobs"] == 45 and len(z["sources"]) == 90
    assert all(digest(p)==h and "probes_" not in p for p,h in z["sources"].items())
    assert z["maker"] == digest("runners/freeze_v35.py")
    assert z["report"] == digest(DOC/"RIVALS.md")
    results = {key:checked(key) for key in SECOND}
    assert z["frozen"] == results["readiness"]
    assert z["models"] == results["benchmark"]["models"]
    assert report(results) == (DOC/"RIVALS.md").read_bytes()
    for name in SECOND:
        module = import_module("ghostscale.validation.soundingline.v35."+name)
        assert module.controls() and module.verify(results[name])


def test_rival_directions():
    z = checked("benchmark")
    assert len(z["rules"]) == 4 and z["layouts"] == 12
    assert sum(r["gain"]["mean"] < 0 for r in z["rows"]) == 7
    assert all(r["gain"]["interval"][0] < 0 < r["gain"]["interval"][1] for r in z["interactions"])
    assert checked("precision")["n"] == 400
    rates = checked("reciprocity")["rows"]
    assert rates[0]["rates"]["replay"] == 0 and rates[1]["rates"]["replay"] == 1
