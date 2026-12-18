"""Frozen factor inventory and admissible endpoints, before any sweep."""
import json
from pathlib import Path

VERSION = Path("docs/versions/v34-fair-rivals")
RESULTS = Path("results/v34")
ORDER = "EFGHI"
LIMIT = 16*3600
NOTICE = "This is a demonstration in a made world, not evidence about people."
LINES = dict(E="E1 E2", F="F1", G="G1 G2", H="H1 H2 H3", I="I1 I2")
FACTORS = {f: {} for f in ORDER}
NOTES = {f: [] for f in ORDER}


def factor(f, name, value, kind, label, lines=None, upper=None):
    assert name not in FACTORS[f]
    FACTORS[f][name] = dict(value=value, kind=kind, label=label,
                            lines=(lines or LINES[f]).split(), upper=upper)


def note(f, value, label, reason):
    NOTES[f].append((value, label, reason))


for f in ORDER:
    note(f, 20, "World count", "Fixed by the sweep. Each cell uses all twenty seeds.")
    if f in "EFGI":
        note(f, "5, 0–4, 4, 2", "Needs, scale, target, exponent",
             "Fixed by the five-need squared shortfall model. Moving these changes its definition.")
    if f in "EFG":
        factor(f, "n", 200, "count", "Persons or runs per world")
        factor(f, "start", 3, "count", "Starting level", upper=4)
        factor(f, "loss", 2, "count", "Initial loss", upper=3)
        factor(f, "weight", 1, "scale", "Common need weight")
        factor(f, "precision", 4, "scale", "Base precision")
        factor(f, "push", .2, "scale", "Push cost")
        factor(f, "call", .2, "scale", "Call cost")
        factor(f, "bonus", 1.5, "scale", "Main bonus", "G2" if f == "G" else None)
        note(f, "1, 2, 3, 0", "Policy horizon, event kinds, actions, free action cost",
             "Fixed one-step rule and action identities. The third action is free and makes no repair.")
        note(f, 0, "Zero bonus", "Empty control identifies the base policy.")
    if f in "EF":
        factor(f, "decay", 20, "scale", "Valence denominator", f+"1")
        factor(f, "kind", .5, "share", "R probability in mixed events", "E2" if f == "E" else "F1")
        note(f, "0, 1", "Obstacle repair, choices per episode", "No repair and one choice define the obstacle.")
        note(f, "2 + 1, 3", "R and S plus unused key, act classes",
             "Fixed identities for both tables. The hit need remains down.")
    if f in "EG":
        factor(f, "repair", 1, "count", "Levels per successful repair", "E2" if f == "E" else None)
        note(f, 0, "Zero lean or difference", "Equality or direction defines the contrast. Halving or doubling zero leaves it zero.")

factor("E", "empty", 0, "count", "E1 upbringing count", "E1")
factor("E", "history", 80, "count", "E2 upbringing count", "E2")
factor("E", "at", 1, "count", "Obstacle ordinal")
factor("E", "weak", .75, "scale", "Small bonus")
factor("E", "strong", 3., "scale", "Large bonus")
factor("E", "sad", .5, "share", "S bonus fraction on Status", "E1")
factor("E", "status", .5, "share", "Probability the loss hits Status", "E1")
factor("E", "own", .8, "share", "Upbringing success for matching act", "E2")
factor("E", "other", .2, "share", "Upbringing success for opposite act", "E2")
factor("E", "initial", 1, "count", "Initial count per act", "E2")
factor("E", "increment", 1, "count", "Count added per choice", "E2")
factor("E", "step", .1, "share", "Value update fraction", "E2")
factor("E", "multiplier", 2.5, "scale", "Value multiplier at nominal bonus", "E2")
note("E", "0, .6, 1.5", "Initial value, illustrative net, nominal scale",
     "Zero stays zero. The net is .8 minus .2. Scale the multiplier with each bonus relative to the original 1.5.")
note("E", "5, 20, 40, 5/10/20/40, .5", "Other histories, horizon, later reads, decline threshold",
     "Only the printed trajectories and E3 use them. Later events cannot affect the first act.")
note("E", ".5, 1", "Paid Status chance and paid action count",
     "One decision defines upbringing. The learners are invariant to hit identity at equal weights.")
note("E", "95%, 19", "Interval coverage and degrees of freedom",
     "V34 analysis convention. Exact zero is used where available, otherwise the paired world interval applies.")

for count in (1, 5, 20, 80):
    factor("F", f"n{count}", count, "count", f"Read at {count} choices")
factor("F", "cut", .8, "share", "Accuracy required to separate a pair")
note("F", "6, 1/6, 2, 1/2", "Agents, prior, binary candidates, tie credit",
     "The named pairs have equal priors by definition. Split exact ties equally.")
note("F", "20, .5, .8/.2, 1, 1, 0, .1, 2.5, .6", "Upbringing, hit, paid rates, counts and values",
     "Neither binary comparison includes a learner. These three rules ignore hit identity at equal weights.")
note("F", ".75, 3, .5", "Other bonuses and e fraction", "No named pair uses e or the two other bonus rows.")

factor("G", "high", .9, "share", "Higher cue reliability", "G1")
factor("G", "mid", .75, "share", "Lower cue reliability")
factor("G", "cut", .75, "share", "Required push-first share", "G1")
factor("G", "close", .1, "share", "RAGE closing probability", "G2")
factor("G", "chance", .5, "share", "Contestable push success")
factor("G", "assist", .25, "share", "Call success")
factor("G", "steps", 12, "count", "Decision steps")
note("G", "1, 0, 0", "Cue, truth, impossible push success",
     "Both lines condition on a false contestable cue. A successful push would violate the stratum.")
note("G", ".5, .5, 1−r", "Truth and hit probabilities, opposite prior",
     "The stratum is conditioned on, o and c ignore hit identity, and the other cue is absent.")
note("G", "1/.6/.5, .5/.25, .75/3, .3/.7, 20, .5", "Other reliabilities, closings, bonuses, repeats, decay, e fraction",
     "Outside the two sentences. No reference step-down occurs within an episode.")

for m in (64, 256):
    factor("H", f"m{m}", m, "count", f"Menu of {m}")
for k in (6, 12, 24):
    factor("H", f"k{k}", k, "count", f"Search budget of {k}", None if k == 6 else "H2 H3")
factor("H", "kinds", 8, "count", "Equal kinds")
factor("H", "advantage", 1, "scale", "Good-kind location shift")
factor("H", "noise", 1, "scale", "Option standard deviation")
factor("H", "reliable", .9, "share", "Reliable cue")
factor("H", "false", 0., "share", "Misleading cue", "H2 H3")
factor("H", "moderate", .5, "share", "Intermediate cue for full tie", "H2")
factor("H", "chance", .125, "share", "Chance cue for full tie", "H2")
factor("H", "short", 20, "count", "Short training for full tie", "H2")
factor("H", "long", 200, "count", "Long training", "H2 H3")
factor("H", "gap", .02, "scale", "Tolerance in units of full worth", "H3")
factor("H", "histories", 100, "count", "Independent histories")
factor("H", "batch", 200, "count", "Situations per history")
note("H", "20,000 = 100 × 200", "Situation count",
     "Derived. Change either factor independently to halve or double it. Balance histories across worlds.")
note("H", "1, 0, 0, M", "Good kinds, normal center, empty history, full budget",
     "One good kind defines the cue. The centered zero stays zero. No training and full search are identities.")

factor("I", "n", 2000, "count", "Persons per cell")
factor("I", "start", 2, "count", "Starting level")
factor("I", "low", .5, "scale", "Lower weight")
factor("I", "high", 2., "scale", "Upper weight")
factor("I", "steps", 60, "count", "Episode length and endpoint")
factor("I", "tail", 20, "count", "Length of final window")
factor("I", "repair", 1, "count", "Levels per successful help")
factor("I", "success", .5, "share", "Help success")
factor("I", "noise", .5, "scale", "Report standard deviation")
factor("I", "scale", 3.75, "scale", "Praise in report units")
factor("I", "repeats", 2, "count", "Training copies per action")
factor("I", "explore", .1, "share", "Random choice fraction", "I1")
factor("I", "p", 2., "scale", "Large praise multiplier")
for key, amount in (("small", .1), ("mid", .5), ("unit", 1.)):
    factor("I", key, amount, "scale", f"Praise multiplier {amount:g}", "I2")
factor("I", "majority", .5, "share", "Required praise share", "I1")
factor("I", "zero", 0., "share", "Literal I2 equality target", "I2")
note("I", "5 + 1, 6, 0", "Help acts plus praise, fit columns, unpriced praise value",
     "Fixed menu and one column per action. Pricing praise would substitute the third helper.")
note("I", "12, 41–60, 100", "Training, late steps, people per world",
     "Derived from six acts times copies, final window ending at the horizon, and total divided by twenty.")
note("I", "1.25, 2→3, 3, 1, 0", "Mean weight, example gain, unit noise draw, zero intercept",
     "The example explains 3.75. Hold the report scale independent. Noise is swept by its SD. Fit without an intercept.")


def values(f):
    return {key: spec["value"] for key, spec in FACTORS[f].items()}


def endpoints(spec):
    v = spec["value"]
    for direction, x in (("lower", v/2), ("upper", (1+v)/2 if spec["kind"] == "share" else 2*v)):
        if spec["kind"] == "count":
            x = max(1, int(x+.5))
        yield direction, x, spec["upper"] is None or x <= spec["upper"]


def grid(f):
    for key, spec in FACTORS[f].items():
        for direction, x, ok in endpoints(spec):
            if ok:
                yield key, direction, x, spec["lines"]


def inventory():
    rows = []
    for f in ORDER:
        cpu = json.loads((RESULTS / f"{f}_VALIDITY.json").read_bytes())["cpu"][0]
        cells = len(list(grid(f)))
        rows.append((f, cpu, cells, 4*2*cpu*(1+cells)+180))
    return rows


def render():
    rows = inventory()
    assert sum(x[-1] for x in rows) < LIMIT
    out = [NOTICE, "", "# V34-sweep-list · What can move?", "",
           "The [addendum](SWEEP_ADDENDUM.md) names ten lines from the [packet](PACKET.md). "
           "E3 stays in the original report. X2.3 is outside this simulation.", "",
           "The first timed pass in each original validity receipt gives the CPU-seconds below. "
           "The forecast allows four times that cost for each anchor and endpoint, twice for replay, "
           "plus 180 seconds per family. It budgets all endpoints, with no cuts for time.", "",
           "| Family | Original CPU-s | Directions run | Forecast CPU-s |",
           "|---|---:|---:|---:|"]
    for f, cpu, count, projected in rows:
        out.append(f"| {f} | {cpu} | {count} | {projected:.2f} |")
    out += ["", f"Total forecast {sum(x[-1] for x in rows)/3600:.3f} of 16 CPU-hours.", "",
            "## How to read the grid", "",
            "Vary one named quantity at a time. Halve or double a scale, halve a share or close half its gap "
            "to one, and round counts to the nearest integer with halves up and a floor of one. "
            "A dash with a value outside the level scale marks an impossible endpoint. "
            "No clipping or second change makes it fit. Push and call have separate costs, each shared "
            "across episodes. A gain stops at the original level in G and the scale ceiling in I.", "",
            "Count both prescribed directions, including rounded repeats. Also report the fraction over "
            "distinct effective changes, excluding unchanged settings and counting identical replacements "
            "of a given input once. Each denominator includes only factors entering that line's calculation. "
            "Keep the packet conjunction over arms, agents and readouts. A changed cutoff tests the wording "
            "even if the behavior stays the same. In particular the literal I2 target can move away from "
            "zero. Report that separately from actual praise.", "",
            "The obstacle ordinal moves independently of upbringing. The floor turns either direction at "
            "zero upbringing into one paid episode. F uses the first crossing on the sorted modified grid "
            "and ranks a missing crossing after all observed ones. H retains full ties at all four cues. "
            "The H3 tolerance is a difference between worth ratios, not a probability. "
            "In I vary the horizon and the length of the final window separately. Count any training "
            "that falls in that window. Treating 41 as a separate start would put its double beyond step 60.", "",
            "Use the original CRC32 stream keys, indexed by the original condition when its value changes, "
            "and twenty worlds. Match the published readouts before varying anything. "
            "Reuse identical inputs within a pass. Replay the full family in a fresh process. "
            "The [original decisions](README.md) govern all other choices.", ""]
    for f in ORDER:
        out += [f"## {f}", "", "| Quantity | Packet | Rule | Lower | Upper | Lines |", "|---|---:|---|---:|---:|---|"]
        for s in FACTORS[f].values():
            a, b = [f"{v:g}" if ok else f"— ({v:g} outside scale)" for _, v, ok in endpoints(s)]
            out.append(f"| {s['label']} | {s['value']:g} | {s['kind']} | {a} | {b} | {', '.join(s['lines'])} |")
        out += ["", "| Fixed, derived or outside these lines | Value | Reason |", "|---|---|---|"]
        out += [f"| {label} | {v} | {reason} |" for v, label, reason in NOTES[f]]
        out.append("")
    return "\n".join(out)


if __name__ == "__main__":
    (VERSION / "SWEEP_LIST.md").write_text(render(), encoding="utf-8", newline="\n")
    print(inventory())
