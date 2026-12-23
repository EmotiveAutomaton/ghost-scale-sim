"""This is a demonstration in a made world, not evidence about people."""
import json
import numpy as np
import pytest
from ghostscale.validation.soundingline.v37 import control_repairs as r, d, follow as p
from ghostscale.validation.soundingline.v37.base import encode, KEYS, TRANSFERS


def test_randomization_has_real_empty_and_broken_cases():
    rng = np.random.default_rng(123)
    labels = np.arange(24) < 12
    points = np.full(24, 3600)
    old, new = r.intervals(points, labels, rng)
    assert not np.any(old) and not np.any(new)
    points[labels] += 200
    old, new = r.intervals(points, labels, rng)
    assert np.allclose(old, 1) and 0 < new[0] < 1 < new[1]
    with pytest.raises(ValueError, match="balanced"):
        r.intervals(points, np.ones(24), rng)


def test_forecast_uses_earlier_choices_only():
    x = np.array([[1, 1, 3, 1]])
    w = np.array([[2., 3., 1., 1.]])
    for a in r.PRIOR:
        known = -np.log([.2, (a+2)/(5*a+2), a/(5*a+5), (a+5)/(5*a+6)])
        assert np.allclose(r.loss(x, w, a), known) and np.allclose(r.direct(x, w, a), known)
    assert np.array_equal(r.loss(x, w, 1.), d.forecast(x, w))
    rows = [dict(risk=[2., 1., 1., 2., 3., 4., 5., 6.], cutoff=list(range(8)), surprise=2.)]*40
    assert r.lock_stable(rows)["prior"] == .5
    with pytest.raises(ValueError, match="stable panels"):
        r.lock_stable(rows[:-1])
    with pytest.raises(ValueError):
        r.loss(x, -w, 1.)


def fixture(k, stage, c, locks):
    cell = dict(c, fixture="exact-control-test", namespace=0)
    def one():
        KEYS.clear()
        v = r.run(k, stage, cell, 0, locks)
        assert KEYS == p.index(p.addresses(k, stage, cell, 0))
        return encode(v)
    raw = one()
    assert raw == one()
    return cell, json.loads(raw)


def test_truthful_labels_roundtrip():
    c, = [c for c, n in p.roster("H", "pilot") if c["world"] == "labels"]
    cell, raw = fixture("H", "pilot", c, {})
    t = r.summarize("H", "pilot", cell, [raw], {})
    assert t["panels"] == 1 and t["repaired_calls"] in (0, 1)
    raw["null_ci"][0] += .25
    with pytest.raises(ValueError, match="label interval"):
        r.summarize("H", "pilot", cell, [raw], {})


@pytest.mark.parametrize("transfer", TRANSFERS)
def test_reconstruction_and_dose(transfer):
    cell = dict(transfer=transfer, life=60)
    _, cut = fixture("D", "cut", cell, {})
    locks = {"cut": {transfer: r.lock_stable([cut]*40)}}
    _, pilot = fixture("D", "pilot", cell, locks)
    locks["pilot"] = {transfer: {w: d.lock([pilot[w]]*40) for w in d.WORLDS}}
    c, raw = fixture("D", "screen", cell, locks)
    result = r.summarize("D", "screen", c, [raw], locks)
    assert all(v.shape == (1, 4, 7) for v in result.values())
    raw[0]["none"]["scores"]["free"][0] += 1.
    with pytest.raises(ValueError, match="six forecasts"):
        r.summarize("D", "screen", c, [raw], locks)
    c, raw = fixture("D3", "pilot", dict(transfer=transfer, users=80, count=2), locks)
    assert r.summarize("D3", "pilot", c, [raw], locks)["n"] == 1
    raw["observed"][0] += 1
    with pytest.raises(ValueError, match="D3"):
        r.summarize("D3", "pilot", c, [raw], locks)


def test_repair_admission_requires_verified_parent(tmp_path, monkeypatch):
    from runners import repair_v37_controls as runner
    monkeypatch.setattr(runner, "RESULTS", tmp_path)
    with pytest.raises(FileNotFoundError):
        runner.admission("H48", "test")
    runner.proof("H").parent.mkdir(parents=True)
    runner.proof("H").write_bytes(encode(dict(registration="test", unit="H", state="INSTRUMENT FAILED")))
    runner.output("H").write_bytes(encode(dict(state="INSTRUMENT FAILED")))
    with pytest.raises(ValueError, match="unqualified"):
        runner.admission("H48", "test")


def test_archived_stage_replay_detects_damage(monkeypatch, tmp_path):
    from runners import repair_v37_controls as runner
    from ghostscale.validation.soundingline.v37.base import PACKET, digest
    monkeypatch.setattr(runner, "WORK", tmp_path/"work")
    monkeypatch.setattr(runner, "RESULTS", tmp_path/"receipt")
    monkeypatch.setattr(runner, "archive", lambda: tmp_path/"archive")
    monkeypatch.setattr(runner, "capacity", lambda: None)
    layout, = [c for c, n in p.roster("H", "pilot") if c["world"] == "labels"]
    cell = dict(layout, namespace=0, fixture="test-only")
    keys = {str(k): digest(v) for k, v in p.index(p.addresses("H", "pilot", cell, 0)).items()}
    spec = dict(packet=PACKET, pins={}, plans={"H": dict(stages=dict(pilot=[(cell, 1)]))})
    inputs = ("H", "pilot", spec, runner.q.seal(spec), keys, {}, "fixture")
    saved, _ = runner.stage_run(*inputs, False)
    rebuilt, proof = runner.stage_run(*inputs, True)
    assert saved == rebuilt and proof["count"] == 1
    archive, = (tmp_path/"archive").rglob("replay.z")
    archive.write_bytes(b"broken")
    with pytest.raises(ValueError, match="replay"):
        runner.stage_run(*inputs, True)
