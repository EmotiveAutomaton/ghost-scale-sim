"""Verify sealed AQ2 fits and reconstruct the V33 D tables from the coefficient rows."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import statistics as stats

from runners.fit_v33_d import ROOT, m, row, digest, pins
from runners.run_v33_d import done, charge, read, LIMIT

DEST = Path("results/v33")
DOC = Path("docs/versions/v33-two-agents")
WORDS = ("double reversal", "leg 1 only", "leg 2 only", "neither", "not estimable")
METRICS = ("forward_criticism", "mirror_criticism", "forward", "mirror", "difference")


def ordered_values(z, real=False):
    primary = z["ordered"] if real else z["contrasts"][row.PRIMARY]["ordered"]
    figures = []
    for side in ("forward", "mirror"):
        coefs = z[side] if real else {k: v["est"] for k, v in z[side]["coef"].items()}
        if not coefs:
            assert primary[side]["est"] is None
            figures.append((None, None))
            continue
        a = coefs["src_criticised"]
        contrast = a - coefs["src_ignored"]
        assert math.isclose(contrast, primary[side]["est"], abs_tol=1e-12)
        figures.append((a, contrast))
    (a, f), (b, g) = figures
    delta = None if f is None or g is None else f - g
    if delta is not None:
        assert math.isclose(delta, primary["difference"]["est"], abs_tol=1e-12)
    return [a, b, f, g, delta]


def check_reading(cut):
    legs = []
    for i, k in enumerate(m.FEEL):
        z = cut["cells"][k]
        assert z["requested"] == 200
        v = z["contrasts"][row.PRIMARY]["ordered"]
        if v["completed"] != 200 or "unavailable" in v:
            assert "unavailable" in v
            legs.append(None)
        else:
            interval = v["difference"]
            assert interval["lo"] <= interval["hi"]
            legs.append(interval["hi"] < 0 if i else interval["lo"] > 0)
        ordered_values(z)
    word = WORDS[4] if None in legs else WORDS[(0 if legs[0] else 2) + (0 if legs[1] else 1)]
    assert word == cut["reading"]["primary"].split(" for ")[0]
    assert cut["reading"] == row.reading(cut["cells"])
    return word


def summary(values):
    numbers = [v for v in values if v is not None]
    return dict(n=len(numbers), mean=stats.fmean(numbers) if numbers else None,
                sd=stats.stdev(numbers) if len(numbers) > 1 else None)


def trial_checks(cells):
    checks = []
    for line in (DOC / "ADDENDUM_D.md").read_text(encoding="utf-8").splitlines():
        if not line.startswith(("| D0 |", "| D2 ")):
            continue
        cell, k, *items = [s.strip().strip(chr(96)) for s in line.strip("|").split("|")]
        if cell not in cells:
            continue
        for key, text in zip(METRICS[2:], items[:3]):
            avg, sd = (float(s.strip("()")) for s in text.replace("minus ", "-").split())
            actual = cells[cell]["all"]["feelings"][k][key]["mean"]
            bar = 3 * sd / math.sqrt(20)
            checks.append(dict(cell=cell, feeling=k, metric=key, trial=avg, observed=actual, limit=bar,
                               differs=actual is None or abs(actual - avg) > bar))
    assert len(checks) == 6 * sum(c == "D0" or c.startswith("D2") for c in cells)
    return checks


def signs(entry):
    a, b = ordered_values(entry["cuts"]["all"]["cells"][m.FEEL[0]])[:2]
    delta = ordered_values(entry["cuts"]["clean"]["cells"][m.FEEL[0]])[-1]
    return None if None in (a, b, delta) else abs(a) <= .05 and b > 0 and delta < 0


def collect(entries, cut):
    subset = [r["cuts"][cut] for r in entries if cut in r["cuts"]]
    words = Counter(check_reading(data) for data in subset)
    feelings = {}
    for k in m.FEEL:
        vectors = [ordered_values(data["cells"][k]) for data in subset]
        real = ordered_values(m.BINDING["real"][cut][k], real=True)
        feelings[k] = {key: dict(real=reference, **summary(column))
                       for key, reference, column in zip(METRICS, real, zip(*vectors))}
        feelings[k]["people"] = summary([data["cells"][k]["forward"]["counts"]["clusters_in_pairs"]
                                          for data in subset])
    return dict(n=len(subset), readings={w: words[w] for w in WORDS}, feelings=feelings)


def d6_intervals(entries):
    return [dict(diary=r["index"] + 1, cut=cut,
                 **{k: z["contrasts"][row.PRIMARY]["ordered"]["forward"]
                    for k, z in data["cells"].items()})
            for r in entries for cut, data in r["cuts"].items()]


def above(cell, name, k="int_angry", direction=1):
    stat = cell["all"]["feelings"][k][name]
    return stat["sd"] is not None and direction * stat["mean"] > 2 * stat["sd"] / math.sqrt(stat["n"])


def decisions(cells):
    doubles = {k: x["all"]["readings"][WORDS[0]] for k, x in cells.items()}
    unsafe = {k: doubles[k] for k in ("D0", "D1", "D3") if k in cells and doubles[k] >= 2}
    result = dict(double_reversals=doubles, unsafe=unsafe)
    if "D6" in cells:
        result["hiding"] = doubles["D2 .20"] - doubles["D6"] >= 5
        result["d6_forward_both"] = sum(
            i["int_angry"].get("lo", -1) > 0 and i["int_excluded"].get("hi", 1) < 0
            for i in cells["D6"]["forward_intervals"] if i["cut"] == "all")
    if "D8" in cells:
        result["form_check"] = {k: {key: above(cells[k], key) for key in ("forward", "difference")}
                                for k in ("D8", "D6")}
        result["each_fooled"] = all(z["forward"] and not z["difference"]
                                    for z in result["form_check"].values())
    tested = sorted(k for k in cells if k.startswith("D2") and cells[k]["all"]["n"] == 20)
    result["tested_doses"] = tested
    result["detectable"] = next((k for k in tested if doubles[k] >= 16), None)
    return result


def audit(stage):
    if not __debug__:
        raise ValueError("Checks disabled")
    receipt = read(ROOT / (stage + ".closed"))
    rows = {j: r for j, r in done().items() if j in receipt["completed"]}
    assert receipt["charged"] == charge(rows) <= LIMIT
    assert pins() == read(ROOT / "pins.json")
    plan = read(ROOT / "plan.json")
    n = {"first": 3, "standard": 12, "dense": 14}[stage]
    counts = plan["counts"][:n]
    assert sorted(rows) == [20*i+j for i, size in enumerate(counts) for j in range(size)]
    assert len({r["seed"] for r in rows.values()}) == len(rows)
    controls = read(ROOT / "controls.json")
    assert controls["operator_selftest"] and controls["clock"] and controls["zero_effect_identities"] == 20
    assert controls["target"] == [998, 622] and controls["spreads"] == list(m.SPREADS)
    for i, target in enumerate(controls["target"]):
        value = stats.mean(t["values"]["all"][i] for t in controls["tuning"])
        assert value == controls["people"][i] and abs(value / target - 1) <= .10
    for cut in ("all", "clean"):
        for i in range(2):
            values = [r["values"][cut][i] for r in controls["zero"]]
            assert len(values) == 20 and abs(stats.mean(values)) <= 2 * stats.stdev(values) / math.sqrt(20)
    cells = {}
    proofs = []
    for i, count in enumerate(counts):
        if not count:
            continue
        cell = m.CELLS[i]
        entries = [rows[20*i+j] for j in range(count)]
        for j, r in enumerate(entries):
            assert (r["cell"], r["index"], r["seed"]) == (cell, j, m.seed(cell, j))
            assert set(r["cuts"]) == ({"all", "clean"} if j < 10 else {"all"})
            assert r["point_replay"] and len(r["replay_sha256"]) == 64
            assert r["pairs"] * 3 == 2 * r["reports"]
            assert set(r["errors"]) == set(row.F).union(m.FEEL) and max(r["errors"].values()) <= .005
            assert r["output_sha256"] == digest(r["cuts"])
            for k in m.FEEL:
                for side in ("forward", "mirror"):
                    assert r["cuts"]["all"]["cells"][k][side]["counts"]["rows"] == r["pairs"]
            proofs.append([r["seed"], r["replay_sha256"], r["output_sha256"]])
        paired = [signs(r) for r in entries if "clean" in r["cuts"]]
        cells[cell] = {c: collect(entries, c) for c in ("all", "clean")}
        cells[cell]["post_hoc"] = dict(matches=paired.count(True), total=len(paired), missing=paired.count(None))
        cells[cell]["pairs"] = summary([r["pairs"] for r in entries])
        if cell == "D6":
            cells[cell]["forward_intervals"] = d6_intervals(entries)
    checks = trial_checks(cells)
    result = dict(cells=cells, decisions=decisions(cells), trial=checks)
    summary_bytes = (json.dumps(result, indent=2, allow_nan=False) + "\n").encode()
    validity = dict(verified=True, stage=stage, diaries=len(rows), cuts=sum(len(r["cuts"]) for r in rows.values()),
                    draws_per_feeling=200, controls={k: v for k, v in controls.items() if k not in ("tuning", "zero")},
                    source=pins(), forecast=plan["forecast"], ceiling_cpu_seconds=LIMIT,
                    charged_cpu_seconds=charge(rows), fit_and_worker_seconds=sum(r["cpu_seconds"] for r in rows.values()),
                    max_share_error=max(max(r["errors"].values()) for r in rows.values()),
                    all_points_replayed=True, all_frames_replayed=True, all_readings_reconstructed=True,
                    trial_flags=sum(t["differs"] for t in checks), evidence_sha256=digest(proofs),
                    summary_sha256=sha256(summary_bytes).hexdigest())
    stem = {"first": "D_FIRST", "standard": "D_STANDARD", "dense": "D"}[stage]
    folder = ROOT if stage == "standard" else DEST
    for suffix, data in [("CELLS", summary_bytes), ("VALIDITY", (json.dumps(validity, indent=2) + "\n").encode())]:
        path = folder / f"{stem}_{suffix}.json"
        if path.exists():
            assert path.read_bytes() == data
        else:
            with path.open("xb") as f:
                f.write(data)
    checked = ROOT / (stage + ".checked")
    if not checked.exists():
        checked.write_text(validity["summary_sha256"])
    assert checked.read_text() == validity["summary_sha256"]
    print(stage, validity["diaries"], validity["cuts"], "checked. Trial flags", validity["trial_flags"],
          "CPU charged", charge(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["first", "standard", "dense"])
    audit(parser.parse_args().stage)
