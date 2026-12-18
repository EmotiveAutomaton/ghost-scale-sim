"""Check the five releases against their sources, counts and decision rules."""
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import pytest

from runners.report_v34 import DOC, LIMIT, OUT, load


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
