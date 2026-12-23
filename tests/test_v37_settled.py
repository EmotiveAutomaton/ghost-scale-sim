"""This is a demonstration in a made world, not evidence about people."""
import json
import pytest
from runners import audit_v37_follow as audit


def test_joint_requires_real_comparison(tmp_path, monkeypatch):
    monkeypatch.setattr(audit.m, "LOCAL", tmp_path)
    monkeypatch.setattr(audit, "OUT", tmp_path)
    path = tmp_path / "result.json"
    monkeypatch.setattr(audit.m, "file", lambda unit: path)
    pending = {"holm": None}
    result = {"holm": {"adjusted": True}}
    audit.verify_joint(pending.copy(), pending)
    path.write_text(json.dumps({"state": "diagnose"}))
    audit.verify_joint(pending.copy(), pending)
    for bad in ({}, result, {"holm": False}):
        with pytest.raises(ValueError, match="Holm prerequisites"):
            audit.verify_joint(pending.copy(), bad)
    path.write_text(json.dumps({"state": "verified", "outcome": {}}))
    local = tmp_path / "D/primary/settled.json"
    local.parent.mkdir(parents=True)
    local.write_text(json.dumps({"sha": "wrong"}))
    with pytest.raises(ValueError, match="D settlement"):
        audit.verify_joint(pending.copy(), result)
    local.write_text(json.dumps({"sha": audit.sha(path)}))
    (tmp_path / "A1_PRIMARY.json").write_text(json.dumps({"outcome": {}}))
    monkeypatch.setattr(audit.scores.comparisons, "holm", lambda *args: result["holm"])
    with pytest.raises(ValueError, match="Holm reconstruction"):
        audit.verify_joint(pending.copy(), pending)
    final = pending.copy()
    audit.verify_joint(final, result)
    assert final == result


def test_checked_documents_and_aggregate_only_inventory():
    from runners import file_v37_settled as f
    inventory = f.validate_inventory(f.LEAF)
    manifest = f.read(f.LEAF / "manifest.json")
    for key in f.GROUPS:
        report = f.DOC / (key + ".md")
        if key not in manifest and not report.is_file():
            continue
        expected, checks = f.document(key)
        assert report.read_bytes() == expected
        assert expected.decode().splitlines()[0] == f.CAVEAT
        if key.endswith("DIAGNOSIS"):
            assert key not in manifest
            assert checks[0][0]["state"] == "diagnose"
            continue
        assert manifest[key]["report"] == f.sha(report)
        for dest in ("S", "T"):
            for row in f.rows(dest, key, checks):
                assert row["scope"] == "synthetic"
                assert not ({"raw", "lives", "choices", "actions"} & set(row))
                assert inventory["G", dest, row["id"], 1] == f.encode(row)
    assert all(k in manifest for k in ("F", "B", "A4"))
    assert f.checked("B")[0]["outcome"]["holm"] is None


def test_invalid_primary_digest_is_rejected(tmp_path, monkeypatch):
    from runners import file_v37_settled as f
    original = f.read
    def corrupt(path):
        data = original(path)
        if path.name == "B_FOLLOW_AUDIT.json":
            data["stages"]["primary"]["sha"] = "tampered"
        return data
    monkeypatch.setattr(f, "read", corrupt)
    with pytest.raises(ValueError, match="stage receipt"):
        f.checked("B")


def test_claim_bindings_and_coverage():
    from runners import file_v37_settled as f
    claims = f.read(f.ROOT / "docs/theory/CLAIMS.json")["claims"]
    ids = [c["id"] for c in claims if c["id"].startswith("G-V37-")]
    assert len(ids) == len(set(ids))
    for item in claims:
        if item["id"] not in ids:
            continue
        path = f.ROOT / item["source_file"]
        assert item["source_sha256"] == f.sha(path)
        if path.stem in f.GROUPS:
            assert item["allowed_wording"] in path.read_text(encoding="utf-8").splitlines()[item["source_line"]-1]
    assert {"G-V37-F-1", "G-V37-A-4", "G-V37-B-1"} <= set(ids)


def test_precision_preserves_conditioning_and_controls():
    from runners import file_v37_settled as f
    x = f.checked("C100")[0]["outcome"]
    assert "2,304 of 2,400" in f.precision(x)[0]
    common = list(f.readings("C100", x, "S"))
    full = list(f.readings("C100", x, "T"))
    assert len(common) == 144 and len(full) == 216
    assert [r for r in full if r[1] == "mode detection"] == common
    controls = [r for r in common if r[0]["world"] in ("smooth", "none")]
    assert len(controls) == 72 and all(r[3:5] == (0, 100) for r in controls)
    conditional = [r for r in full if r[1] == "correct conditional panels"]
    assert all(r[4] == r[6]["features"][2]["n"] for r in conditional)
    sparse = [r for r in conditional if r[0]["stride"] == 40]
    assert sum(r[4] for r in sparse) == 2304
    assert all(r[3] == (0 if r[0]["world"] == "own" else r[4]) for r in sparse)
    x["tables"][0]["counts"]["crowd"]["positive"] = 101
    with pytest.raises(ValueError, match="precision counts"):
        f.precision(x)
    x["tables"][0] = x["tables"][1]
    with pytest.raises(ValueError, match="precision grid"):
        f.precision(x)


def test_e_repair_gate_keeps_all_denominators_and_closes_on_a_second_miss():
    from runners import file_v37_settled as f
    from runners import file_v37_incidents as e
    roster = f.read(f.OUT / "plans/CONTINUATION.json")["plans"]["Erepair"]["stages"]["primary"]
    tables = []
    for c, n in roster:
        counts = {k: dict(available=n, positive=0) for k in e.ENDPOINTS}
        if c["world"] in ("state", "style"):
            counts["shift"]["positive"] = int(160*c["size"])
        if c["world"] == "state":
            counts["band"]["positive"] = int(120*c["size"])
        tables.append(dict(cell=c, n=n, counts=counts, rejected=dict.fromkeys(e.ENDPOINTS[:-1], 0)))
    x = dict(tables=tables, gates=e.cal.gates("E", tables), gate=True)
    assert sum(s.startswith("|") for s in e.report(x)) == 108 + 954 + 4 + 6 + 3 + 7 + 6
    obj = dict(outcome=x, worker_cpu=1)
    assert not list(f.rows("S", "E_REPAIR", [(obj, {})]))
    rows = list(f.rows("T", "E_REPAIR", [(obj, {})]))
    assert len(rows) == 954*7 and all(r["status"] == "DESCRIPTIVE ONLY" for r in rows)
    cell = next(t for t in tables if t["cell"]["world"] == "direct")
    cell["counts"]["direct"]["available"] = 199
    with pytest.raises(ValueError, match="repair gate"):
        e.report(x)
    for available, positive in [(199, 0), (200, 21)]:
        cell["counts"]["direct"].update(available=available, positive=positive)
        x.update(gates=e.cal.gates("E", tables), gate=False)
        lines = e.report(x)
        assert ("199 of 200 required" if available < 200 else "missed 1 check.") in lines[0]
        assert not any("Smallest shift" in s for s in lines)
        failure, = f.rows("T", "E_REPAIR", [(obj, {})])
        assert (failure["status"], failure["estimate"], failure["n"]) == ("INSTRUMENT FAILED", positive, available)
    cell["counts"]["direct"]["positive"] = 201
    with pytest.raises(ValueError, match="denominators"):
        e.report(x)


def test_e_repair_reports_support_failure_only():
    from runners import file_v37_settled as f
    body, checks = f.document("E_REPAIR")
    obj, proof = checks[0]
    x = obj["outcome"]
    assert obj["state"] == "INSTRUMENT FAILED"
    assert (proof["stages"]["pilot"]["count"], proof["stages"]["primary"]["count"]) == (320, 190800)
    assert body.decode().splitlines()[4].startswith("**INSTRUMENT FAILED.**")
    assert b"Smallest shift" not in body
    assert len(x["tables"]) == 954
    missed = x["gates"]["failures"]
    assert [(v["index"], v["positive"], v["available"]) for v in missed] == [(869, 7, 198), (870, 9, 198)]
    controls = [t["counts"][k] for t in x["tables"] for w, k in f.incidents.CONTROLS if t["cell"]["world"] == w]
    assert len(controls) == 324 and sum(v["available"] == 200 for v in controls) == 322
    assert max(v["positive"] for v in controls) <= 20
    assert not list(f.rows("S", "E_REPAIR", checks))
    rows = list(f.rows("T", "E_REPAIR", checks))
    assert len(rows) == 2
    assert all(r["status"] == obj["state"] and r["missing"] == 2 and r["required"] == 200 for r in rows)


def test_failed_repair_holds_mixture_without_releasing_live_g():
    from runners import continue_v37 as m
    from ghostscale.validation.soundingline.v38 import runtime as rt
    states = {k: "verified" for k in m.p.UNITS}
    states.update(A2="diagnose", D="diagnose", D3="pending", H="diagnose", H48="pending",
                  Erepair="INSTRUMENT FAILED", Emix="pending", G100="running")
    assert not m.ready({"G100": 1}, states, lambda k: True)
    done = dict(registration=rt.PREVIOUS, state="settled or held", states=states)
    assert rt.blocked(done, states, False)
    states["G100"] = "verified"
    assert rt.blocked(done, states, True)
    assert rt.blocked(done, states, False) is None
    states["Erepair"] = "verified"
    assert m.ready({}, states, lambda k: True) == ["Emix"]
    assert rt.blocked(done, states, False)


def test_repair_bindings_and_conditional_eligibility():
    from runners import file_v37_settled as f
    for key in ("H_REPAIR", "D_REPAIR", "H_48", "D3"):
        if not (f.DOC/(key+".md")).exists():
            continue
        _, checks = f.document(key)
        primary, proof = checks[0]
        assert primary["state"] == proof["state"]
        assert primary["complete"] == {"H_REPAIR":6200, "D_REPAIR":32, "H_48":1000, "D3":6000}[key]
        if key in ("H_48", "D3"):
            parent = "Hrepair" if key == "H_48" else "Drepair"
            assert f.checked(parent)[0]["state"] == "verified"
            assert primary["state"] == "verified"
        if key == "D_REPAIR":
            assert bool(primary["outcome"]["holm"]) == primary["outcome"]["gate"]
        if key == "D3":
            assert not list(f.rows("T", key, checks))
            assert len(list(f.rows("S", key, checks))) == 30
