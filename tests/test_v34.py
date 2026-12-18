"""Check the five releases against their sources, counts and decision rules."""
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import pytest

from runners.report_v34 import DOC, LIMIT, OUT, load


def test_source_receipts_and_return():
    status = json.loads((OUT / "CURRENT_STATUS.json").read_bytes())
    assert list(status["families"]) == list("EFGHI")
    charge = 0
    for family in "EFGHI":
        data, receipt = load(family)
        assert receipt["full_replay"] and len(receipt["cpu"]) == 2
        assert len(receipt["trace"]) == 64
        assert all(len(set(v)) == 20 for v in receipt["seeds"].values())
        charge += receipt["charge"]
        report = (DOC / (family+".md")).read_bytes()
        assert report.startswith(LIMIT.encode())
        assert sha256(report).hexdigest() == status["families"][family]["report"]
        for label, passed in data["registrations"].items():
            assert (label + (" met" if passed else " not met")).encode() in report
        for name, pin in receipt["source"].items():
            source = Path(name).read_bytes()
            # The decisions for each later family were added before it opened.
            if name.endswith("README.md") and family != "I":
                next_section = dict(E="G", F="G", G="H", H="I")[family]
                source = (source.split(b"## Decisions before "+next_section.encode())[0]
                          + b"## Evidence" + source.split(b"## Evidence")[1])
            assert sha256(source).hexdigest() == pin
    assert charge == status["charged_cpu_seconds"] < 28800
    text = (DOC / "THEORY_RETURN.md").read_text(encoding="utf-8")
    block = text.split("~~~text\n")[1].split("~~~")[0].splitlines()
    assert text.splitlines()[0] == block[0] == block[-1] == LIMIT
    assert len(block) <= 12


def test_e_empty_and_paid_histories():
    data, _ = load("E")
    assert len(data["rows"]) == 144
    for z in data["rows"]:
        assert list(z["at"]) == ["1", "5", "10", "20", "40"]
        for p in z["at"].values():
            fractions = p["shares"]["mean"]
            assert sum(fractions) == pytest.approx(1)
            i = "RS".index(z["arm"])
            assert fractions[i] - fractions[1-i] == pytest.approx(p["lean"]["mean"])
        if z["U"] == 0:
            assert (z["at"]["1"]["lean"]["exact"] > 0) == (z["agent"] in ("c", "e"))
        if z["agent"] in ("c", "e"):
            assert z["at"]["1"]["shares"]["exact"] == z["at"]["40"]["shares"]["exact"]
        if z["U"] == 80 and z["agent"] in ("f1", "f2"):
            assert z["at"]["1"]["lean"]["mean"] > 0
            if z["agent"] == "f2":
                assert z["half_ci"][1] < 0
    assert len(data["nearest"]) == 6


def test_f_pairwise_and_confusion():
    data, _ = load("F")
    assert len(data["rows"]) == 12
    for point in data["rows"]:
        m = point["confusion"]["mean"]
        assert all(sum(v) == pytest.approx(1) for v in m)
        assert sum(m[i][i] for i in range(6))/6 == pytest.approx(point["accuracy"]["mean"])
        i, j = max(combinations(range(6), 2), key=lambda z: m[z[0]][z[1]]+m[z[1]][z[0]])
        assert point["confused"] == [data["agents"][i], data["agents"][j]]
    for bonus, pairs in data["crossings"].items():
        assert len(pairs) == 15
        for key, crossing in pairs.items():
            hits = [r["n"] for r in data["rows"] if r["bonus"] == float(bonus)
                    and r["binary"][key]["mean"] >= .8]
            assert crossing == min(hits, default=None)


def test_g_all_strata_and_weighting():
    data, _ = load("G")
    assert len(data["rows"]) == 1944 and len(data["contrasts"]) == 270
    amounts = {}
    keys = ["chance", "bonus", "close", "r"]
    for z in data["rows"]:
        assert z["cue"] == z["truth"] or z["r"] < 1
        assert z["no_push"] <= z["omitted_count"] < 4000
        assert z["omitted"]["mean"]*4000 == pytest.approx(z["omitted_count"])
        assert z["net"]["mean"] == pytest.approx(z["levels"]["mean"]-z["cost"]["mean"])
        w = .5*(z["r"] if z["cue"] == z["truth"] else 1-z["r"])
        for kind in ("mean", "exact"):
            key = tuple(z[k] for k in keys)+(z["agent"], kind)
            amounts[key] = amounts.get(key, 0) + w*z["net"][kind]
    for z in data["contrasts"]:
        for kind in ("mean", "exact"):
            prefix = tuple(z[k] for k in keys)
            assert z["net"][kind] == pytest.approx(amounts[prefix+(z["agent"], kind)]
                                                   - amounts[prefix+(z["base"], kind)])


def test_h_full_tie_and_initial_trace():
    data, receipt = load("H")
    earlier = json.loads((OUT / "diagnostics/H_initial_VALIDITY.json").read_bytes())
    assert earlier["trace"] == receipt["trace"]
    assert earlier["aggregate"] == sha256((OUT / "diagnostics/H_initial_CELLS.json").read_bytes()).hexdigest()
    assert len(data["rows"]) == 32
    for z in data["rows"]:
        assert z["even"] == z["habit0"]
        if z["M"] == z["K"]:
            for k in ("even", "habit0", "habit20", "habit200", "channel", "full"):
                assert z[k] == dict(mean=1, sd=0, exact=1)
        else:
            assert ([z["M"], z["K"], z["rho"]] in data["below"]) == (z["channel"]["mean"] < z["even"]["mean"])


def test_i_praise_cannot_change_unpriced_help():
    data, receipt = load("I")
    assert len(data["rows"]) == 12
    needs = [z for z in data["rows"] if z["helper"] == "needs"]
    assert len({r["burden"]["mean"] for r in needs}) == 1
    assert all(r["praise"] == dict(mean=0, sd=0, exact=0) for r in needs)
    assert receipt["errors"]["least_squares"] < 1e-11
