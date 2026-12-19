"""Portable checks for the V35 final aggregate and post-freeze comparisons."""
import json
import re
from pathlib import Path

from ghostscale.validation.soundingline.v35.protocol import IDS, NOTICE, LIMIT
from ghostscale.validation.soundingline.v35 import probes
from runners.close_v35 import DOC, HERE, RELEASE, STATUS, checked, read, digest, interpretation


def test_ledger_and_delivery():
    z = read(STATUS)
    assert set(z["units"]) == set(IDS) and z["units"]["I-names"].startswith("post-freeze")
    assert len(set(z["verified_jobs"])) == z["receipts"]["replay"] == 46
    assert len(z["held_pilots"]) == 12 and not z["pending"]
    assert all(v <= LIMIT[k]*3600 for k,v in z["charged_cpu_seconds"].items())
    assert z["cost_records"]["failed"] == 13
    assert not z["historical_claims_changed"] and z["active_workers"] == 0
    m = read(RELEASE/"manifest.json")
    assert all(digest(p)==h for p,h in m["source_and_operator_pins"].items())
    for p,v in m["files"].items():
        assert Path(p).resolve().is_relative_to(Path.cwd())
        assert digest(p)==v["sha256"] and Path(p).stat().st_size==v["bytes"]
    for target in ("S","T"):
        paths = [root/f"to-{target}.jsonl" for root in (RELEASE.parent,RELEASE)]
        keys = set()
        for path in paths:
            for line in path.read_bytes().splitlines():
                r = json.loads(line)
                key = (r["from"],r["to"],r["id"],r["revision"])
                assert key not in keys and key[:2]==("G",target)
                assert (path.parent/r["report"]).is_file()
                keys.add(key)


def test_postfreeze():
    z = checked("probes")
    assert z["lock"] == digest(DOC/"DISCOVERY_LOCK.json") == read(STATUS)["lock"]
    assert probes.controls() and probes.verify(z)
    assert all(r["fee_only"] == 0 for r in z["rows"])
    assert digest(HERE/"probes_CELLS.json") == read(STATUS)["probe_hash"]
    assert interpretation(z) == (DOC/"PROBES.md").read_bytes()


def test_report_links():
    for path in [DOC/f for f in ("WEEKEND_RETURN.md","RIVALS.md","PROBES.md")] + [RELEASE/"INDEX.md"]:
        text = path.read_text(encoding="utf-8")
        assert text.splitlines()[0] == NOTICE
        for link in re.findall(r"\]\(([^)]+)\)",text):
            if not link.startswith("https:"):
                assert (path.parent/link).is_file()
