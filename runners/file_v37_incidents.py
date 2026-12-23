"""This is a demonstration in a made world, not evidence about people."""
from ghostscale.validation.soundingline.v37 import calibrate as cal
from ghostscale.validation.soundingline.v37.base import OUT, read, require
from runners.tables_v37 import count, incident_tables

ENDPOINTS = ("shift", "omitted", "band", "common", "direct", "direct_common", "style")
CONTROLS = (("none", "shift"), ("terse", "shift"), ("variable", "shift"),
            ("variable", "band"), ("style", "band"), ("direct", "direct"))


def check(x):
    roster = read(OUT / "plans/CONTINUATION.json")["plans"]["Erepair"]["stages"]["primary"]
    require(len(roster) == len(x["tables"]) == 954, "E repair grid")
    for t, (c, n) in zip(x["tables"], roster, strict=True):
        require(t["cell"] == c and t["n"] == n == 200 and c["repair"] == 1 and not c["mixture"],
                "E repair roster")
        require(set(t["counts"]) == set(ENDPOINTS) and
                all(0 <= v["positive"] <= v["available"] <= n for v in t["counts"].values()),
                "E repair denominators")
        require(set(t["rejected"]) == set(ENDPOINTS) - {"style"} and
                all(type(v) is int and v >= 0 for v in t["rejected"].values()), "E rejected draws")
    gates = cal.gates("E", x["tables"])
    require(gates == x["gates"] and x["gate"] == gates["passed"], "E repair gate")
    return gates


def combined(tables, world, endpoint, **setting):
    parts = [t["counts"][endpoint] for t in tables if t["cell"]["world"] == world
             and all(t["cell"][k] == v for k, v in setting.items())]
    require(parts, "empty E group")
    return {k: sum(p[k] for p in parts) for k in ("positive", "available")}


def report(x):
    gates = check(x)
    tables = x["tables"]
    failures = gates["failures"]
    state, complete = incident_tables(tables)
    if failures:
        title = (f"The single repair missed {len(failures)} {'check' if len(failures) == 1 else 'checks'}. "
                 "E1, E2 and E3 close here. No calibration or mixed-gap reserve is admitted.")
        if all(v["world"] == v["endpoint"] == "direct" and v["available"] < 200
               and v["positive"] <= 20 for v in failures):
            available = {v["available"] for v in failures}
            if len(available) == 1:
                title = (f"The single repair left {len(failures)} direct-reply "
                         f"{'control' if len(failures) == 1 else 'controls'} with {available.pop()} "
                         "of 200 required estimates. No control exceeded 20 false calls. "
                         "E1, E2 and E3 close without a calibration.")
    else:
        unrestricted = combined(tables, "direct", "band")
        restricted = combined(tables, "direct", "direct")
        title = (f"With constant shortening confined to direct replies, the reader called fading in "
                 f"{count(unrestricted)} panels using all replies and {count(restricted)} "
                 "using only direct replies.")
    lines = [title, "", "## Single repair and original controls", "",
             "The [first attempt](E_INITIAL.md) lacked complete support in 28 controls. "
             "The [repair](E_DIAGNOSIS.md) excluded 320 new pilots and retained 200 fresh panels "
             "in each of 954 settings. Intervals use the first 2,000 full-rank whole-writer draws "
             "for each supported fit. A rank-deficient original stays missing. These intervals "
             "condition on estimability.", "",
             "Every control setting requires 200 usable estimates and at most 20 calls. The last two "
             "columns are separate counts of settings. A setting can miss both requirements.", "",
             "| World | Endpoint | Settings | Least available | Most calls | Incomplete | Above 20 |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for w, endpoint in CONTROLS:
        cells = [t["counts"][endpoint] for t in tables if t["cell"]["world"] == w]
        a = [c["available"] for c in cells]
        b = [c["positive"] for c in cells]
        lines.append(f"|{w}|{endpoint}|{len(a)}|{min(a)}|{max(b)}|{sum(n < 200 for n in a)}|"
                     f"{sum(n > 20 for n in b)}|")
    lines += ["", "Recovery must never decrease across sizes and must end above its starting rate. "
              "The denominator counts available estimates at each size.", "",
              "| World | Endpoint | .25 | .5 | 1 |", "|---|---|---:|---:|---:|"]
    for name, rates in gates["recovery"].items():
        w, endpoint = name.split("_")
        cells = [combined(tables, w, endpoint, size=size) for size in (.25, .5, 1.)]
        require(rates == [v["positive"]/v["available"] if v["available"] else -1 for v in cells],
                "E recovery denominators")
        lines.append(f"|{w}|{endpoint}|" + "|".join(map(count, cells)) + "|")
    if failures:
        lines += ["", "### Missed checks", "",
                  "Indices start at zero in the primary file. A missing estimate cannot count as a negative "
                  "call. The mixed-gap reserve requires a qualified E instrument and remains closed.", ""]
        for v in failures:
            if "index" in v:
                c = tables[v["index"]]["cell"]
                lines.append(f"- Cell {v['index']} in the {v['world']} world had {count(v)} calls for "
                             f"{v['endpoint']} and {200-v['available']} missing estimates. "
                             f"It had {c['writers']:,} writers, {c['incidents']:,} incidents, "
                             f"a median gap of {c['median']} h, mirroring {c['mirror']} and size {c['size']}.")
            else:
                lines.append(f"- {v['world']} · {v['endpoint']} · {v['reason']}.")
    lines += ["", "## Missing estimates and rejected draws", "",
              "The style call uses the shift and fading fits together. A rejected draw counts once per fit. "
              "Each missing panel counts once per endpoint.", "",
              "| Endpoint | Missing panels | Rejected draws |", "|---|---:|---:|"]
    for key in ENDPOINTS:
        missing = sum(t["n"] - t["counts"][key]["available"] for t in tables)
        rejected = sum(t["rejected"][key] for t in tables) if key != "style" else "—"
        lines.append(f"|{key}|{missing}|{rejected}|")
    lines += ["", "## What follows from the build", "",
              "The state effect decays. A style effect stays constant. In the direct-only world the "
              "fraction of direct replies falls from .8 to .3 as gaps lengthen. That change in composition "
              "can mimic fading across all replies even though the effect within direct replies is fixed.", ""]
    if not failures:
        lines += ["## Reading the generated calibration", "",
                  "- **Shift.** Match writers, incidents, median gap, mirroring and half-life before reading "
                  "the first size with at least 160 calls out of 200. A dash means no size qualified.",
                  "- **Half-life.** Compare the last three columns at the same size across half-lives. "
                  "Each compares gaps below an hour with gaps above a day.",
                  "- **Direct replies.** Compare Fade and Direct in the direct-only and state rows to see "
                  "how the restriction changes false calls and recovery.",
                  "- **Mirroring.** Compare Fade with Common in the variable rows to check the cost of "
                  "imposing one reply-length slope when mirroring varies with gap.", "",
                  "These descriptive crossings exclude the engine's additional split and multiplicity rules.",
                  "", "|Writers|Incidents|Median h|Mirror|Half-life h|Smallest shift|Fades .25|Fades .5|Fades 1|",
                  "|---:|---:|---:|---:|---:|---:|---:|---:|---:|", *state, ""]
    return lines + ["Each count is calls over available panels. A dash marks an empty denominator or an "
                    "inapplicable half-life. Shift requires a negative within-writer estimate with its interval below zero. "
                    "Omit leaves out reply length. Fade fits a separate reply-length slope per gap band. "
                    "Common pools the slope. The two Direct columns restrict those fits to direct replies. "
                    "Style requires a shift and a fading interval inside half the shift magnitude.", "",
                    *complete]
