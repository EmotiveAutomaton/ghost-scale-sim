"""Render the first checkpoint and final Family D return from checked aggregates."""
from hashlib import sha256
import json
from pathlib import Path

RESULTS = Path("results/v33")
DOC = Path("docs/versions/v33-two-agents")
BIND = Path("ghostscale/validation/soundingline/v33/diaries/binding.json")
OPEN = "This is a demonstration in a made world, not evidence about people."
LABELS = {"int_angry": "Anger", "int_excluded": "Exclusion"}
TITLES = {"D0": "Plain", "D1": "One number", "D3": "Moved floors", "D4": "Shared friction",
          "D5": "Typed friction", "D6": "Carry .20 and typed friction", "D8": "Hidden day setting",
          "D7 2x": "Carry .10, twice the days", "D7 4x": "Carry .10, four times the days"}
KEYS = ["forward_criticism", "mirror_criticism", "forward", "mirror", "difference"]


def load(first):
    stem = "D_FIRST" if first else "D"
    raw = (RESULTS / f"{stem}_CELLS.json").read_bytes()
    receipt = json.loads((RESULTS / f"{stem}_VALIDITY.json").read_bytes())
    if not receipt["verified"] or sha256(raw).hexdigest() != receipt["summary_sha256"]:
        raise ValueError("Unverified aggregate")
    if sha256(BIND.read_bytes()).hexdigest() != receipt["source"]["binding.json"]:
        raise ValueError("Public binding changed")
    return json.loads(raw), receipt, json.loads(BIND.read_bytes())


def num(value):
    return "—" if value is None else f"{value:+.3f}".replace("-", "−")


def band(entry):
    if "lo" not in entry:
        return "unavailable"
    return f"{num(entry['est'])} [{num(entry['lo'])}, {num(entry['hi'])}]"


def table(headers, rows):
    def line(items):
        return "| " + " | ".join(map(str, items)) + " |"
    return "\n".join([line(headers), line(["---"] * len(headers)), *[line(r) for r in rows]])


def count_table(cells):
    rows = []
    for name, x in cells.items():
        row = [name, TITLES.get(name, "Typed carry"), f"{x['pairs']['mean']:,.0f}"]
        for cut in ("all", "clean"):
            row.append(" / ".join(map(str, x[cut]["readings"].values())))
        z = x["post_hoc"]
        row.append(f"{z['matches']}/{z['total']}" + (f" ({z['missing']} missing)" if z["missing"] else ""))
        rows.append(row)
    return table(["Cell", "Added to plain", "Mean pairs", "All", "Clean", "Three signs"], rows)


def estimates(cells, cut):
    rows = []
    for k, label in LABELS.items():
        real = next(iter(cells.values()))[cut]["feelings"][k]
        rows.append(["**Real**", label, *[f"**{num(real[key]['real'])}**" for key in KEYS]])
        for name, x in cells.items():
            def field(key):
                v = x[cut]["feelings"][k][key]
                extra = "" if v["n"] == x[cut]["n"] else f" n={v['n']}"
                return f"{num(v['mean'])} ({v['sd']:.3f}){extra}" if v["sd"] is not None else "—"
            rows.append([name, label, *map(field, KEYS)])
    return table(["Diary", "Feeling", "Criticism →", "Criticism ←", "Contrast →", "Contrast ←", "Difference"], rows)


def readings(data, first):
    result = []
    cells, dec = data["cells"], data["decisions"]
    d = dec["double_reversals"]
    neg = [k for k in ("D0", "D1", "D3") if k in cells]
    counts = ", ".join(f"{k} {d[k]}/{cells[k]['all']['n']}" for k in neg)
    if dec["unsafe"]:
        safety = "The rule is unsafe on a diary of this shape under the specified two-alarm test."
    elif all(cells[k]["all"]["n"] == 20 for k in neg):
        safety = "No tested control reached the two-alarm threshold."
    else:
        safety = "No tested control reached two alarms. A shortened control cannot clear the twenty-diary check."
    result.append(f"**False alarms.** {counts}. {safety}")
    if first:
        result.append(f"**First check.** Both legs cleared zero in {d['D2 .20']}/20 diaries at .20 "
                      f"and {d['D2 .30']}/20 at .30. The remaining sizes are outside this checkpoint.")
        return result
    doses = dec["tested_doses"]
    observed = ", ".join(f"{k[3:]} ({d[k]}/20)" for k in doses)
    threshold = dec["detectable"]
    if threshold:
        size = threshold[3:]
        conclusion = (f"The real row’s “neither” speaks against a typed leftover of {size} or larger "
                      "across the gaps this diary has, and says nothing about a smaller one.")
        if len(doses) < 5:
            conclusion = "Some sizes lack twenty diaries. This is the smallest qualifying size among complete cells only."
        result.append(f"**What the row could see.** {observed}. The first size to reach 16 of 20 was {size}. "
                      + conclusion)
    elif len(doses) == 5:
        result.append(f"**What the row could see.** {observed}. No size reached 16 of 20. The real row’s "
                      f"“neither” carries no weight under this rule, with {d['D2 .40']}/20 at .40.")
    else:
        result.append(f"**What the row could see.** {observed}. The dose series is incomplete.")
    if "D6" in cells:
        conclusion = ("Typed friction can hide a typed leftover in this form." if dec["hiding"] else
                      "The fall did not reach five diaries.")
        result.append(f"**Hiding.** Adding typed friction to a .20 leftover changed the double count from "
                      f"{d['D2 .20']} to {d['D6']}. {conclusion} The two forward intervals alone cleared "
                      f"zero in the planted directions in {dec['d6_forward_both']} of {cells['D6']['all']['n']} D6 diaries.")
    if "D8" in cells:
        form = ("Each form has a world that fools it, with an unmeasured typed day setting misleading the "
                "forward contrast and typed friction alongside a genuine leftover misleading the difference." if dec["each_fooled"]
                else "The two worlds did not jointly meet the specified test for misleading forms.")
        details = []
        for name in ("D8", "D6"):
            s = cells[name]["all"]["feelings"]["int_angry"]
            pair = " and ".join(f"{num(s[key]['mean'])} ({s[key]['sd']/s[key]['n']**.5:.3f})"
                                for key in ("forward", "difference"))
            details.append(f"{name} gave {pair}")
        result.append("**Which form to trust.** " + form + " For anger, the forward contrast and difference "
                      "respectively are means with standard errors in parentheses. " + ". ".join(details) + ".")
    return result


def render(first=False):
    data, v, binding = load(first)
    cells = data["cells"]
    ctrl = v["controls"]
    text = ["## D · How large a leftover could the diary rule see?",
            "A typed leftover means that criticism in one report adds to anger in the next, while being "
            "ignored adds to exclusion. The real row gave neither leg across 20,905 pairs from 1,678 people. "
            "When the target report was quiet, the anger difference was negative. These simulations were "
            "designed with those results in view.",
            *readings(data, first),
            "### Readings on the made diaries",
            "Each row describes one maker. The pair count averages whole diaries. Each group of five counts "
            "gives **both legs / anger only / exclusion only / neither / not estimable**. Anger must clear "
            "zero upwards and exclusion downwards. All uses every pair. Clean keeps pairs with all four "
            "unpleasant features at 1 on the target side in each direction, for the first ten diaries.",
            "**After the fact.** The last column counts diaries with all three real signs together. On all "
            "pairs the forward anger coefficient for criticism is within .05 of zero and its mirror is "
            "positive. On clean pairs the anger difference is negative. These counts show compatibility. "
            "They do not select a maker.", count_table(cells)]
    for cut, label in (("all", "All pairs"), ("clean", "Quiet target reports")):
        text.extend([f"### {label}",
                     "Bold rows give the saved real estimates. Each made entry gives the mean and sample standard "
                     "deviation in parentheses on the ordered scale. The arrows indicate earlier to later (→) "
                     "and later to earlier (←). Criticism is its source coefficient. Contrast subtracts the "
                     "source coefficient for being ignored. Difference subtracts the mirror contrast from the "
                     "forward contrast. The counts above give the denominators.",
                     estimates(cells, cut)])
    if "D6" in cells:
        text.extend(["### D6 · Forward contrast alone",
                     "Each row gives one diary and cut. Brackets give the operator’s 95% interval for "
                     "criticism less being ignored, without mirror subtraction.",
                     table(["Diary", "Cut", "Anger", "Exclusion"],
                           [[i["diary"], i["cut"], *[band(i[k]) for k in LABELS]]
                            for i in cells["D6"]["forward_intervals"]])])
    text.extend(["### Checks and source",
                 f"At spreads {ctrl['spreads'][0]} and {ctrl['spreads'][1]}, twenty plain calibration diaries "
                 f"averaged {ctrl['people'][0]:.2f} and {ctrl['people'][1]:.2f} contributing people for anger "
                 "and exclusion, against 998 and 622. Both are within a tenth. The spreads then stayed fixed. "
                 "On twenty common seeds, zero typed carry and zero typed friction each reproduced plain exactly.",
                 "With all weights zero, each mean difference was within two standard errors of zero. "
                 "The four rows give twenty independent diagnostic diaries per cut, paired across cuts.",
                 table(["Cut", "Feeling", "Mean difference", "Standard error"],
                       [[cut, label, num(z["mean"][i]), f"{z['se'][i]:.4f}"]
                        for cut, z in ctrl["null"].items() for i, label in enumerate(LABELS.values())]),
                 f"All {v['diaries']} diary hashes and ordered point fits replayed. The {v['cuts']} diary cuts "
                 "used 200 paired draws per feeling. All reading words were checked independently. "
                 f"The largest absolute share error was {v['max_share_error']:.6f} against .005. "
                 "This covers six features and two generated feelings. The twelve fixed feelings stay at 1. "
                 "D3 deliberately moves anger’s floor share from .775 to .60 and exclusion’s from .851 to .95. "
                 "Its check uses those moved targets." if "D3" in cells else
                 f"All {v['diaries']} diary hashes and point fits replayed. All {v['cuts']} cuts used 200 paired "
                 f"draws per feeling. Maximum share error across eight active columns was {v['max_share_error']:.6f}."])
    flags = [t for t in data["trial"] if t["differs"]]
    if flags:
        text.extend(["**Different maker under the trial rule.** These all-pair lines differ by more than three "
                     "of the trial’s printed spreads divided by the square root of twenty. The final column "
                     "is the permitted absolute difference. No parameters were retuned.",
                     table(["Cell", "Feeling", "Quantity", "Trial", "Made", "Limit"],
                           [[t["cell"], LABELS[t["feeling"]], t["metric"], num(t["trial"]),
                             num(t["observed"]), f"{t['limit']:.4f}"] for t in flags])])
    else:
        text.append(f"All {len(data['trial'])} D0 and D2 contrast comparisons stayed within three trial "
                    "spreads divided by the square root of twenty.")
    src = [[name, ", ".join(k for k in keys if k.islower()) or "Column definitions", binding["sha256"][name]]
           for name, keys in binding["copied"].items()]
    src.append(["op_pairs.py", "Entire operator", binding["modules"]["op_pairs.py"]])
    src.extend([[f"AQ2-{k}.json", "Released aggregate", binding["sha256"][f"AQ2-{k}.json"]]
                for k in ("bind", "all", "clean")])
    base = "D_FIRST" if first else "D"
    text.extend([f"Sounding Line revision {binding['revision']}. Each digest covers the complete source file. "
                 "The operator digest covers the extracted member. The functions are unchanged.",
                 table(["Source", "Functions or input", "SHA-256"], src),
                 f"Charged {v['charged_cpu_seconds']/3600:.3f} of 24 CPU-hours, including setup and checking "
                 f"allowances. [Aggregate](../../../results/v33/{base}_CELLS.json) · "
                 f"[Checks](../../../results/v33/{base}_VALIDITY.json) · [Design](ADDENDUM_D.md)",
                 "A made diary is one way a diary could be, and nine cells are a small corner of the ways "
                 "the real one can differ from them. The friction cells were added after the real row was read."])
    return "\n\n".join(text) + "\n"


if __name__ == "__main__":
    (DOC / "D_FIRST.md").write_text(OPEN + "\n\n" + render(True), encoding="utf-8", newline="\n")
