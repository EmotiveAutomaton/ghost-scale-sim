"""Small answer-key checks for the diary reader and V33 D return."""
from hashlib import sha256
import json
from pathlib import Path

import pytest

pytest.importorskip("pandas")
from ghostscale.validation.soundingline.v33.diaries import maker as m, row, bind
from runners.audit_v33_d import check_reading, decisions, ordered_values, signs
from runners.report_v33_d import load


def test_public_copies_and_real_fit():
    for name, expected in m.BINDING["modules"].items():
        assert sha256(Path(m.__file__).with_name(name).read_bytes()).hexdigest() == expected
    assert m.BINDING["complete"] == dict(pairs=20905, people=1678)
    for part in m.BINDING["real"].values():
        for data in part.values():
            ordered_values(data, real=True)
    real = m.BINDING["real"]
    assert real["clean"]["int_angry"]["ordered"]["difference"]["hi"] < 0
    assert all(z["ordered"]["difference"]["lo"] < 0 < z["ordered"]["difference"]["hi"]
               for z in real["all"].values())


def test_no_effect_and_no_day_bridge():
    key = m.seed("D0", 0, "test")
    f = m.make("D0", key)
    assert f.equals(m.make("D2 .00", key))
    assert f.equals(m.make("D5", key, friction=0))
    assert max(m.check_frame(f, "D0").values()) < .005
    pair = bind.adjacent(f)[1]
    source = f.index % 3 != 2
    target = f.index % 3 != 0
    for k in row.F + list(m.FEEL):
        assert (pair["a_" + k].to_numpy() == f.loc[source, k].to_numpy()).all()
        assert (pair["b_" + k].to_numpy() == f.loc[target, k].to_numpy()).all()
    for side, (piece, names, cols, feeling) in zip(("b_", "a_"), row.split(pair, m.FEEL[0], "clean", m.FLOORS)):
        assert feeling == side + m.FEEL[0]
        assert piece.equals(pair[pair[[side + k for k in row.F[2:]]].max(axis=1) == 1])
        assert len(names) == len(cols) == 8


def fake_fit(lo, hi, a=.05, b=.1, unavailable=False):
    main = dict(completed=200, forward=dict(est=a), mirror=dict(est=b),
                difference=dict(est=a-b, lo=lo, hi=hi))
    if unavailable:
        main.update(completed=199, unavailable="Incomplete")
    def side(v):
        return dict(coef=dict(src_criticised=dict(est=v), src_ignored=dict(est=0)))
    return dict(requested=200, forward=side(a), mirror=side(b),
                contrasts={key: {"ordered": main} for key in row.LEGS})


@pytest.mark.parametrize("a,b,word", [
    (.1, -.1, "double reversal"), (.1, 0, "leg 1 only"), (0, -.1, "leg 2 only"), (0, 0, "neither")
])
def test_strict_endpoint_and_void(a, b, word):
    cells = {m.FEEL[0]: fake_fit(a, 1), m.FEEL[1]: fake_fit(-1, b)}
    assert check_reading(dict(cells=cells, reading=row.reading(cells))) == word
    cells[m.FEEL[1]] = fake_fit(-1, -.1, unavailable=True)
    assert check_reading(dict(cells=cells, reading=row.reading(cells))) == "not estimable"


def test_signs_use_two_different_cuts():
    one = {cut: {"cells": {m.FEEL[0]: fake_fit(-1, 1)}} for cut in ["all", "clean"]}
    assert signs({"cuts": one})
    one["clean"]["cells"][m.FEEL[0]] = fake_fit(-1, 1, .2, .1)
    assert not signs({"cuts": one})


def test_ordered_thresholds():
    def cell(hits):
        return {"all": {"n": 20, "readings": {"double reversal": hits}}}
    z = decisions({"D0": cell(1), "D1": cell(2), "D3": cell(0),
                   "D2 .30": cell(16), "D2 .20": cell(15), "D2 .40": cell(20)})
    assert z["unsafe"] == {"D1": 2}
    assert z["detectable"] == "D2 .30"


@pytest.mark.parametrize("first", [True, False])
def test_sealed_tables(first):
    if not (Path("results/v33") / ("D_FIRST_VALIDITY.json" if first else "D_VALIDITY.json")).exists():
        pytest.skip("Awaiting the corresponding checkpoint")
    data, receipt, _ = load(first)
    for name, cell in data["cells"].items():
        for cut in ("all", "clean"):
            part = cell[cut]
            assert sum(part["readings"].values()) == part["n"]
            assert part["n"] == 10 if cut == "clean" else part["n"] in (10, 20)
        assert cell["post_hoc"]["total"] == cell["clean"]["n"]
    assert receipt["charged_cpu_seconds"] <= 86400
    if not first:
        initial, _, _ = load(True)
        for name, cell in initial["cells"].items():
            assert cell == data["cells"][name]
        status = json.loads(Path("results/v33/CURRENT_STATUS.json").read_bytes())
        assert status["D"]["charged_cpu_seconds"] == receipt["charged_cpu_seconds"]
