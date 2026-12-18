"""Render descriptive family tables from verified aggregates. Never reassign a V34 word."""
import json
import sys

from ghostscale.validation.soundingline.v34.sweep.plan import (
    FACTORS, LINES, NOTICE, ORDER, VERSION, grid, render, values)
from runners.run_v34_sweep import OUT, digest, registered, sources

TITLES = dict(E="First meetings and learned choices", F="Telling two rules apart",
              G="Pushing after a misleading cue", H="Searching a menu", I="Praise and help")
READ = {
    "E": "Lean is the matching act’s share less the other paid act’s share, in percentage points. "
         "For each row see one failing component, or the smallest lean required to be positive when all pass. "
         "R means push, S means call. The number following the arm is the bonus. "
         "The zero test uses exact probabilities, including a sum over all possible first updates when one choice precedes the read.",
    "F": "Counts give the earliest tested number of choices at which each pair reaches the accuracy cutoff. "
         "A missing crossing ranks after all tested counts. Both missing or equal counts fail the strict comparison. "
         "Each pair uses the same observed acts and equal prior odds. Full accuracies and multinomial sums are in the cells.",
    "G": "G1 gives the plain agent’s push-before-call percentages at the two cue reliabilities, excluding runs missing either act. "
         "G2 gives the channel and plain percentages of steps spent pushing. The cue opens RAGE before the first choice. "
         "Apply the closing threshold after each choice as in V34. The exact column integrates every reachable history.",
    "H": "Worth is divided by mean full-search worth. Show the tightest comparison, with menu size, search budget and cue probability. "
         "For H1 and H2 the difference is channel minus even. For H3 it is habit minus channel at the reliable cue, "
         "habit minus even at the other cue. All full searches are checked separately for ties.",
    "I": "I1 gives the one-number helper’s praise percentage and the final weighted squared shortfalls for that helper and the needs helper. "
         "I2 gives the highest needs-helper praise share across all four prices, with the equality target. "
         "The exact share integrates the forced training permutations and excludes praise after training."
}


def load(f):
    v = json.loads((OUT / f"{f}_VALIDITY.json").read_bytes())
    path = OUT / f"{f}_CELLS.json"
    assert v["full_replay"] and v["verified"] and v["aggregate"] == digest(path) and v["source"] == sources(f)
    data = json.loads(path.read_bytes())
    assert data["family"] == f and data["worlds"] == 20
    old = registered(f)
    assert data["registered"] == {k: old["registrations"][k] for k in LINES[f].split()}
    assert list(grid(f)) == [(r["name"], r["direction"], r["value"], list(r["lines"])) for r in data["cells"]]
    assert (VERSION / "SWEEP_LIST.md").read_text(encoding="utf-8") == render()
    return data, v


def word(z):
    return "met" if z else "not met"


def summary(data):
    family = data["family"]
    result = {}
    for line, original in data["registered"].items():
        rows = [r for r in data["cells"] if line in r["lines"]]
        distinct = {(r["name"], r["value"]): r for r in rows if r["value"] != values(family)[r["name"]]}
        def held(r):
            return r["lines"][line]["met"] == original
        turns = [r for r in rows if not held(r)]
        result[line] = dict(packet=word(original), held=sum(map(held, rows)), total=len(rows),
                            distinct_held=sum(map(held, distinct.values())), distinct_total=len(distinct),
                            turns=[{k: r[k] for k in ("name", "direction", "value")} for r in turns])
    return result


def counts(s):
    return (f"{s['held']}/{s['total']} ({s['held']/s['total']:.1%})",
            f"{s['distinct_held']}/{s['distinct_total']} ({s['distinct_held']/s['distinct_total']:.1%})")


def turning(line, s):
    return ", ".join(dict.fromkeys(
        f"{FACTORS[line[0]][r['name']]['label']} → {r['value']:g}" for r in s["turns"])) or "None"


def detail(line, z):
    if line.startswith("E"):
        r = next((a for a in z["estimates"] if not a["met"]), None)
        if r is None:
            r = min((a for a in z["estimates"] if line == "E2" or a["agent"] in ("c", "e")),
                    key=lambda a: a["lean"].get("exact", a["lean"]["mean"]))
        x = r["lean"]
        theoretical = f"{100*x['exact']:.3f}" if "exact" in x else "—"
        return (f"{r['agent']} {r['arm']} {r['bonus']:g} · {100*x['mean']:.3f} ({100*x['sd']:.3f})", theoretical)
    return z["sample"], z["reference"]


def family_text(f, data, v):
    result = summary(data)
    out = [NOTICE, "", f"# V34-sweep-{f} · {TITLES[f]}", "", READ[f], "",
           "The first fraction counts all prescribed directions. The second counts only distinct changes "
           "as defined in the [inventory](SWEEP_LIST.md). The packet column stays fixed.", "",
           "| Line | Packet | Same word | Distinct changes | Inputs that turn the word |",
           "|---|---|---:|---:|---|"]
    for line, s in result.items():
        a, b = counts(s)
        out.append(f"| {line} | {s['packet']} | {a} | {b} | {turning(line, s)} |")
    if f == "I" and any(s["turns"] for s in result.values()):
        out += ["", "For I1 and I2, the construction holds only near the packet's numbers. "
                "When all needs start full, both helpers finish with zero shortfall. "
                "The shorter horizon includes two forced training steps in the final twenty. "
                "Changing the equality target alone changes the question. "
                "The needs helper never picks praise freely in any of these runs."]
    out += ["", "## Measurements", "",
            "Each line starts with the published setting reproduced from its seeds. A turn means that the "
            "sentence has a different answer with that one change. Parentheses after sampled estimates give "
            "the standard deviation across twenty worlds. A dash means no closed form is used.", ""]
    for line, original in data["registered"].items():
        out += [f"### {line}", "", "| Input | Direction | Value | Comparison | Sample | Exact |",
                "|---|---|---:|---|---|---|"]
        a, b = detail(line, data["anchor"][line])
        out.append(f"| Packet | — | — | {word(original)} | {a} | {b} |")
        for row in data["cells"]:
            if line not in row["lines"]:
                continue
            key = row["name"]
            s = row["lines"][line]
            a, b = detail(line, s)
            label = FACTORS[f][key]["label"]
            turn = "same" if s["met"] == original else "**turn**"
            out.append(f"| {label} | {row['direction']} | {row['value']:g} | {turn} | {a} | {b} |")
        out.append("")
    out += ["## Checks and cost", "",
            f"The anchor reproduced the original estimates. All {len(data['cells'])} directions passed "
            "the independent checks and a fresh-process replay of samples, aggregates and controls. "
            f"The two passes took {v['cpu'][0]:g} and {v['cpu'][1]:g} CPU-seconds. "
            f"The charge including setup, checks and retries was {v['charge']:g} CPU-seconds.", "",
            f"[All components](../../../results/v34/sweep/{f}_CELLS.json) · "
            f"[Seeds, checks and hashes](../../../results/v34/sweep/{f}_VALIDITY.json) · "
            f"[Original family]({f}.md)", ""]
    return "\n".join(out)


if __name__ == "__main__":
    letter = sys.argv[1]
    assert letter in ORDER and len(letter) == 1
    data, receipt = load(letter)
    report = family_text(letter, data, receipt)
    (VERSION / f"SWEEP_{letter}.md").write_text(report, encoding="utf-8", newline="\n")
    print(summary(data))
