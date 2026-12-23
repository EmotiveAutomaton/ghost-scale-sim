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
