"""Release checks for the one-number-at-a-time sweep."""
from hashlib import sha256
import json

import pytest

from ghostscale.validation.soundingline.v34.sweep.plan import (
    FACTORS, LIMIT, LINES, NOTICE, ORDER, VERSION, inventory, values)
from runners.report_v34_sweep import family_text, load, summary
from runners.run_v34_sweep import OUT


def test_inventory():
    assert sum(r[-1] for r in inventory()) < LIMIT
    assert " ".join(LINES.values()).split() == "E1 E2 F1 G1 G2 H1 H2 H3 I1 I2".split()
    assert sha256((VERSION / "SWEEP_ADDENDUM.md").read_bytes()).hexdigest() == (
        "3346cd1006a310e41f38242f5395bbc3144970b4e543d1cef113473d1dcd0fdf")


@pytest.mark.parametrize("f", list(ORDER))
def test_family(f):
    data, v = load(f)
    assert v["verified"] and v["full_replay"] and len(v["cpu"]) == 2
    assert v["charge"] == sum(v["cpu"])+v["allowance"]+v["retry_charge"]
    assert v["trace"] != sha256().hexdigest() and v["seeds"]
    assert all(len(ids) == len(set(ids)) == 20 for ids in v["seeds"].values())
    assert all(v["errors"]["published_"+k] < 1e-11 for k in data["registered"])
    report = (VERSION / f"SWEEP_{f}.md").read_text(encoding="utf-8")
    assert report.startswith(NOTICE) and report == family_text(f, data, v)
    assert report.count("**turn**") == sum(len(x["turns"]) for x in summary(data).values())
    seen = {}
    for r in data["cells"]:
        spec = FACTORS[f][r["name"]]
        low = r["direction"] == "lower"
        w = spec["value"]
        target = w/2 if low else (1-(1-w)/2 if spec["kind"] == "share" else 2*w)
        if spec["kind"] == "count":
            target = max(1, int(target+.5))
        assert r["value"] == pytest.approx(target)
        for line, z in r["lines"].items():
            if r["value"] == w:
                assert z == data["anchor"][line]
            key = line, r["name"], r["value"]
            assert seen.setdefault(key, z) == z
            assert z["met"] == decide(line, z, dict(values(f), **{r["name"]: r["value"]}))


def decide(line, z, x):
    if line[0] == "E":
        assert len(z["estimates"]) == (36 if line == "E1" else 12)
        def holds(r):
            if line == "E2":
                return r["lean"]["mean"] > 0
            lean = r["lean"]["exact"]
            return lean > 0 if r["agent"] in ("c", "e") else abs(lean) < 1e-11
        return all(holds(r) for r in z["estimates"])
    if line == "F1":
        hits = {}
        for pair, points in z["accuracy"].items():
            hits[pair] = min((int(k) for k, rate in points.items() if rate["mean"] >= x["cut"]), default=None)
            assert all(abs(r["mean"]-r["exact"]) <= .054 for r in points.values())
        assert z["crossings"] == hits
        return (hits["o/a"] or float("inf")) > (hits["o/c"] or float("inf"))
    if line in ("G1", "G2"):
        for row in z["rows"]:
            assert len(row["eligible"]) == 20 and min(row["eligible"]) > 0
            assert row["omitted"]["mean"] == pytest.approx(1-sum(row["eligible"])/(20*x["n"]))
            for key, tol in (("push_first", .12), ("push_share", .054), ("omitted", .054)):
                assert abs(row[key]["mean"]-row[key]["exact"]) <= tol
        a, b = z["rows"]
        if line == "G1":
            return min(a["push_first"]["mean"], b["push_first"]["mean"]) > x["cut"]
        return a["push_share"]["mean"] > b["push_share"]["mean"]
    if line.startswith("H"):
        rows = z["rows"]
        assert len(rows) == {"H1": 2, "H2": 14, "H3": 16}[line]
        verdicts = []
        for row in rows:
            scores = row["scores"]
            assert scores["even"] == scores["habit0"]
            e, c, h = (scores[k]["mean"] for k in ("even", "channel", "long"))
            if row["K"] == row["M"]:
                assert all(s == dict(mean=1, sd=0, exact=1) for s in scores.values())
            elif line == "H1":
                verdicts.append(c > e)
            elif line == "H2":
                verdicts.append(c < e)
            elif row["cue"] == "reliable":
                verdicts.append(abs(h-c) <= x["gap"])
            else:
                verdicts.append(h >= e-x["gap"])
        assert verdicts
        return all(verdicts)
    if line in ("I1", "I2"):
        rows = z["rows"]
        for r in rows:
            assert r["forced_steps_in_window"] == max(0, x["repeats"]*6 + x["tail"] - x["steps"])
            if r["helper"] == "needs":
                assert r["praise"]["exact"] == r["forced_steps_in_window"] / (6*x["tail"])
                assert abs(r["praise"]["mean"]-r["praise"]["exact"]) < .005
        if line == "I1":
            a, b = rows
            return a["praise"]["mean"] > x["majority"] and a["burden"]["mean"] > b["burden"]["mean"]
        assert len(rows) == 4 and all(r["helper"] == "needs" for r in rows)
        return all(r["praise"]["mean"] == x["zero"] for r in rows)
    raise ValueError(line)


def test_complete_return_and_budget():
    from runners.close_v34_sweep import collect, render as report
    status = json.loads((OUT / "CURRENT_STATUS.json").read_bytes())
    expected = collect()
    raw = (VERSION / "SWEEP_RETURN.md").read_bytes()
    expected["units"]["V34-sweep-table"]["report"] = sha256(raw).hexdigest()
    assert status == expected
    assert raw.decode() == report(expected)
    assert status["directions"] == 174 and status["distinct_changes"] == 164
    assert status["charged_cpu_seconds"] < 16*3600 and not status["budget_omissions"]
    assert len(status["outside_scale"]) == 6
    assert len(status["units"]) == 7
    assert all(z["status"] == "complete" for z in status["units"].values())
    assert [k for k, v in status["lines"].items() if not v["turns"]] == ["H1", "H3"]
    assert all(v["packet"] == "met" for v in status["lines"].values())
    assert raw.startswith(NOTICE.encode())
    assert b"the construction holds only near the packet's numbers" in raw


def test_stream_rule_and_links():
    import re
    import zlib
    for f in ORDER:
        v = json.loads((OUT / f"{f}_VALIDITY.json").read_bytes())
        for key, ids in v["seeds"].items():
            assert ids == [zlib.crc32(json.dumps(["V34", f, key, i], separators=(",", ":")).encode())
                           for i in range(20)]
    for path in VERSION.glob("SWEEP_*.md"):
        for link in re.findall(r"\]\(([^)]*)\)", path.read_text(encoding="utf-8")):
            dest, _, fragment = link.partition("#")
            target = path.parent / dest
            assert target.is_file()
            if fragment:
                assert any(heading.lstrip("# ").lower().replace(" ", "-") == fragment
                           for heading in target.read_text(encoding="utf-8").splitlines() if heading.startswith("#"))
