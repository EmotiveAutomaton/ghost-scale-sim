"""Combine the five checked tables without opening or changing a registration."""
import json

from ghostscale.validation.soundingline.v34.sweep.plan import (
    FACTORS, LIMIT, NOTICE, ORDER, VERSION, endpoints)
from runners.report_v34_sweep import counts, family_text, load, summary, turning
from runners.run_v34_sweep import OUT, digest

QUESTIONS = {
    "E1": "Only the channel rules lean at first meeting",
    "E2": "Both learners lean after paid practice",
    "F1": "Plain versus confidence takes more observations than plain versus channel",
    "G1": "Plain pushes before calling in over three quarters of eligible runs",
    "G2": "Channel spends more steps pushing than plain",
    "H1": "Reliable cues help limited search",
    "H2": "Misleading cues hurt limited search and full searches tie",
    "H3": "Experienced habit stays within the stated margins",
    "I1": "One-number help mostly praises and leaves more need unmet",
    "I2": "Needs-based help gives no late praise",
}
EXPLANATIONS = {
    "E1": "Unequal prices favored the cheaper response, and just one paid episode gave both learners a preference.",
    "E2": "Doubling either price reversed the value learner’s preference for the expensive act at the smallest bonus.",
    "F1": "The pairs tied at 80 choices with the smaller bonus and at one choice with the 40% accuracy cutoff.",
    "G1": "Plain fell below the three-quarter threshold when either cue became less reliable, pushing succeeded less often in contestable losses, or calling worked more often.",
    "G2": "Raising the closing threshold to 0.55 cut pushing to 26.74% of steps for the channel agent against 31.40% for plain.",
    "H2": "When the formerly misleading cue was right half the time, following it helped limited search and every full search still tied.",
    "I1": "Starting every need at its ceiling left both helpers with zero final shortfall despite 91.40% praise by the one-number helper.",
    "I2": "A 30-step horizon put two forced steps in the final twenty and produced 1.605% praise, while changing the equality target to 50% changed only the question.",
}


def collect():
    units = {"V34-sweep-list": dict(status="complete", report=digest(VERSION / "SWEEP_LIST.md"))}
    lines = {}
    cpu, charged, cells, distinct = 0., 0., 0, 0
    outside = []
    for f in ORDER:
        data, receipt = load(f)
        path = VERSION / f"SWEEP_{f}.md"
        assert path.read_text(encoding="utf-8") == family_text(f, data, receipt)
        assert all(receipt["errors"]["published_"+line] < 1e-11 for line in data["registered"])
        units["V34-sweep-"+f] = dict(
            status="complete", cells=len(data["cells"]), replay=receipt["full_replay"],
            aggregate=receipt["aggregate"], receipt=digest(OUT / f"{f}_VALIDITY.json"),
            report=digest(path), cpu=receipt["cpu"], charge=receipt["charge"])
        cpu += sum(receipt["cpu"])
        charged += receipt["charge"]
        cells += len(data["cells"])
        distinct += len({(r["name"], r["value"]) for r in data["cells"]
                         if r["value"] != FACTORS[f][r["name"]]["value"]})
        lines.update(summary(data))
        for name, spec in FACTORS[f].items():
            for direction, value, ok in endpoints(spec):
                if not ok:
                    outside.append(dict(family=f, name=name, direction=direction, value=value))
    assert list(lines) == list(QUESTIONS)
    assert list(EXPLANATIONS) == [k for k, s in lines.items() if s["turns"]]
    assert cpu <= charged < LIMIT
    units["V34-sweep-table"] = dict(status="complete", rows=len(lines))
    return dict(units=units, lines=lines, worlds_per_cell=20, directions=cells,
                distinct_changes=distinct, outside_scale=outside, budget_omissions=[],
                measured_cpu_seconds=cpu, charged_cpu_seconds=charged, ceiling_cpu_seconds=LIMIT)


def render(status):
    out = [NOTICE, "", "# V34 sweep · Which conclusions survive a change of one number?", "",
           "Only two of the ten sentences held at every setting tested. A reliable cue still helped "
           "when search was limited (H1), and an experienced habit stayed within the comparison margins (H3). "
           "The other eight each changed somewhere. All ten original V34 words remain **met**.", "",
           "## Unit status", "",
           "Each family link opens every tested setting, the estimate there and the checks. "
           "The charge covers both passes and 180 CPU-seconds per family for setup and verification, "
           "including the inventory and this table.", "",
           "| Unit | Status | Directions | Charged CPU-seconds |", "|---|---|---:|---:|",
           "| [V34-sweep-list](SWEEP_LIST.md) | Complete | — | Included |"]
    for f in ORDER:
        z = status["units"]["V34-sweep-"+f]
        out.append(f"| [V34-sweep-{f}](SWEEP_{f}.md) | Checked and replayed | {z['cells']} | {z['charge']:.3f} |")
    out += ["| V34-sweep-table | Complete, ten lines | — | Included |", "",
            f"The {status['directions']} directions include {status['distinct_changes']} distinct changes. "
            f"Each used twenty worlds with the original seed rule. The two passes together used "
            f"{status['measured_cpu_seconds']:.3f} CPU-seconds. The total charge was "
            f"{status['charged_cpu_seconds']:.3f} CPU-seconds ({status['charged_cpu_seconds']/3600:.3f} of 16 CPU-hours). "
            "No setting was dropped for time. In E, F and G a doubled starting level of six is outside "
            "the scale, and a four-level loss from three would go below zero. These six impossible "
            "directions are listed separately and excluded from both fractions.", "",
            "## Sweep table", "",
            "Each row compares one registered sentence with its answer at the packet values. "
            "The first fraction counts directions that kept the answer, including rounded repeats. "
            "The second removes unchanged settings and duplicate values of the same input. "
            "Only inputs entering that sentence count. Several sentences can use the same cell. "
            "These fractions describe this grid and have no population interpretation.", "",
            "| Line and original comparison | Packet | Same answer | Distinct changes | Changes that turn the answer |",
            "|---|---|---:|---:|---|"]
    for line, s in status["lines"].items():
        a, b = counts(s)
        out.append(f"| [{line}](SWEEP_{line[0]}.md#{line.lower()}) · {QUESTIONS[line]} | "
                   f"{s['packet']} | {a} | {b} | {turning(line, s)} |")
    out += ["", "## Where the answer changed", ""]
    out += [f"- **{line}** {text}" for line, text in EXPLANATIONS.items()]
    out += ["", "For I1 and I2, the construction holds only near the packet's numbers. "
            "The needs helper never chose praise freely. The shorter run brings compulsory training into the final window. "
            "With the original zero target held fixed, the overlap with training was the sole exception to I2.", "",
            "## Scope and evidence", "",
            "Push and call prices move separately. The count floor turns both attempts to change zero "
            "upbringing into one episode. The last twenty steps move with the endpoint unless the window "
            "length itself is varied. The [inventory](SWEEP_LIST.md) gives every rule and exclusion. "
            "The fractions cannot say what happens when two numbers move together.", "",
            "The [addendum](SWEEP_ADDENDUM.md) names ten lines. E3 remains in the [original return](THEORY_RETURN.md). "
            "X2.3 belongs to Sounding Line. No claim or original registration was revised.", "",
            "[Recorded status and evidence hashes](../../../results/v34/sweep/CURRENT_STATUS.json) · "
            "[Reproduction](REPRODUCTION.md#the-december-18-sweep)", ""]
    return "\n".join(out)


if __name__ == "__main__":
    status = collect()
    path = VERSION / "SWEEP_RETURN.md"
    path.write_text(render(status), encoding="utf-8", newline="\n")
    status["units"]["V34-sweep-table"]["report"] = digest(path)
    (OUT / "CURRENT_STATUS.json").write_text(json.dumps(status, indent=2, allow_nan=False)+"\n",
                                              encoding="utf-8", newline="\n")
    print(status["directions"], status["distinct_changes"], status["charged_cpu_seconds"])
