"""V35 instruments, recovery and portable checks of the local opening return."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

from ghostscale.validation.soundingline.v35 import a
from ghostscale.validation.soundingline.v35.protocol import CUTOFF, IDS, admit, digest, seed, write
from runners.run_v35 import receipt, slot


def test_first_checks():
    assert a.controls()["library"]["maximum_error"] < 1e-10
    assert a.envelope(17,.55,.001)["mismatches"] == 0


def test_order_and_cutoff():
    import re
    packet=Path("docs/versions/v35-search-and-control/PACKET.md").read_text(encoding="utf-8")
    assert len(IDS)==len(set(IDS))==24
    assert set(IDS)==set(re.findall(r"`([A-I]-[a-z]+)`",packet))
    assert seed("A","pilot",0,"s") != seed("A","primary",0,"s")
    for when, prior, free in ((CUTOFF["starts"],{},40), (0,{"ABC":36*3600},40),(0,{},31)):
        with pytest.raises(RuntimeError):
            admit(when,60,prior,"ABC","primary", free*2**30)
    assert admit(0,60,{},"ABC","primary",40*2**30)


def test_killed_shard_resume(tmp_path):
    path=tmp_path/"source"
    path.mkdir()
    write(tmp_path/"pins.json",{})
    with slot(tmp_path):
        with pytest.raises(OSError):
            with slot(tmp_path):
                pass
    # A killed, isolated dummy worker leaves only an uncommitted fragment.
    arg = "from pathlib import Path; import time; Path('incomplete.part').write_bytes(b'bad'); print('ready',flush=True); time.sleep(60)"
    child=subprocess.Popen([sys.executable,"-B","-c",arg],cwd=path,stdout=subprocess.PIPE)
    try:
        assert child.stdout.readline().strip()==b"ready"
    finally:
        child.terminate()
        child.wait(timeout=10)
    assert receipt(tmp_path,"pilot") is None
    write(path/"data.json",dict(known=1),new=True)
    r=dict(id="source",phase="pilot",pins=digest(tmp_path/"pins.json"),aggregate=digest(path/"data.json"))
    write(tmp_path/"pilot.json",r,new=True)
    assert receipt(tmp_path,"pilot")==r
    with pytest.raises(FileExistsError):
        write(tmp_path/"pilot.json",r,new=True)
    write(path/"data.json",dict(known=2))
    with pytest.raises(AssertionError):
        receipt(tmp_path,"pilot")


def test_paired_physics_and_temporal_controls():
    import numpy as np
    from ghostscale.validation.soundingline.v35 import persistence, world
    assert persistence.controls()["rank_tie_rejected"]
    x = np.array([[-1.25001, 0.], [-1.25, 0.], [1.25001, 0.]])
    free = np.array([True, False, True])
    zero = np.zeros_like(x)
    u = zero.copy()
    u[:, 1] = .3
    linear, cost, hazard = world.step(x, u, np.eye(2), np.eye(2), zero, free, False)
    assert np.allclose(linear, x+u) and cost[0] == cost[2] and hazard.sum() == 0
    changed, cost, hazard = world.step(x, u, np.eye(2), np.eye(2), zero, free, True)
    assert hazard.tolist() == [8., 0., 0.] and changed[:, 1].tolist() == [.3, 0., .3]
    assert cost[1] > world.distance(x)[1] + .02
    assert np.all(np.diag(world.transition_matrix(5, False, "topology")) == .85)
    assert set(np.diag(world.transition_matrix(5, True, "topology"))) == {.55, .95}


def test_opening_evidence():
    from ghostscale.validation.soundingline.v35.protocol import OUT, UNITS, read
    from runners.report_v35 import load
    from runners.return_v35 import extensions, summarize
    if not (OUT / "extensions/SUMMARY.json").exists():
        pytest.skip("combined opening has not been filed")
    status = read(OUT / "CURRENT_STATUS.json")
    families = {f:load(f)[0] for f in UNITS}
    q, diag, series, restored, selected, profile, learned = extensions()
    assert status["gear"] == status["worker_limit"] == status["thread_limit"] == 1
    assert status["gpu"] is False and not status["historical_claims_changed"]
    assert set(IDS) == set(status["units"]) and status["units"]["I-names"].startswith("sealed")
    assert set(status["held_pilots"]) == set(q["held"]) and not q["pending"]
    assert len(q["held"]) == 12 and len(series) == 24 and len(learned["rows"]) == 8
    assert set(status["verified_extensions"]) == set(q["verified"]) | {"selection", "persistence"}
    assert status["units"]["D-return"] == restored["units"]["D-return"]
    assert all(abs(r["formula"]["mean"]) < 1e-10 for r in restored["rows"])
    assert all(r["phase"] == "pilot" for r in q["held"].values()) and diag["target"] == 1.
    assert selected["max_rate_error"] < 1e-4 and abs(learned["bits"]-1) < 1e-4
    assert len(profile) == 8 and len({r["coefficient_bytes"] for r in profile}) == 1
    summary = read(OUT / "extensions/SUMMARY.json")
    assert summarize(series) == summary["layouts"]
    assert summary["independent"]["remapping_max_error"] < 1e-10
    assert summary["independent"]["first_attempt"] == 15
    assert all(digest(p) == h for p, h in summary["sources"].items())
    assert sum(status["charged_cpu_seconds"].values()) < 144 * 3600
    for f in "DEHI":
        data = families[f]
        assert all(name in json.dumps(data) for name in ("World-Iso", "World-BioRegime"))
    for cell in families["I"]["assistance"]:
        assert all(row["ask"] <= .2 and row["limit_breaks"] == 0 for row in cell["rows"].values())


def test_local_return_manifest():
    from ghostscale.validation.soundingline.v35.protocol import DOC, NOTICE, OUT, read
    from runners.report_v35 import BASE
    if not (OUT / "extensions/SUMMARY.json").exists():
        pytest.skip("combined opening has not been filed")
    m = read(BASE / "manifest.json")
    assert m["release_class"] == "prepared" and m["registration_commit"] is None
    for path, binding in m["files"].items():
        item = Path(path)
        assert item.resolve().is_relative_to(Path.cwd()) and item.stat().st_size == binding["bytes"]
        assert digest(item) == binding["sha256"]
    for target in ("S", "T"):
        rows = [json.loads(line) for line in (BASE/f"to-{target}.jsonl").read_bytes().splitlines()]
        assert len({(r["id"], r["revision"]) for r in rows}) == len(rows) == 5
        assert all(r["from"] == "G" and r["to"] == target and r["schema"] == "NS1.1" for r in rows)
        assert all((BASE / r["report"]).resolve().is_relative_to(DOC.resolve()) and
                   (BASE / r["report"]).is_file() for r in rows)
    for f in (*"ABCDEFGHI", "THEORY_RETURN", "ROBUSTNESS", "REPRODUCTION"):
        assert (DOC / (f+".md")).read_text(encoding="utf-8").splitlines()[0] == NOTICE
    assert "Onysk, Chen & Huys (2026)" in (DOC / "THEORY_RETURN.md").read_text(encoding="utf-8")
