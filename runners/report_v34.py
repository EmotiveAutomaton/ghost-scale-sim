"""File each released family immediately, then assemble the short return."""
from hashlib import sha256
import json
from pathlib import Path
import sys

DOC = Path("docs/versions/v34-fair-rivals")
OUT = Path("results/v34")
LIMIT = "This is a demonstration in a made world, not evidence about people."
TITLES = {"E": "First meeting and unpaid repetition", "F": "Naming the account",
          "G": "When the cue is wrong", "H": "A menu too large to search",
          "I": "Praise and help · an illustration beyond the original question"}


def load(letter):
    b = (OUT / f"{letter}_CELLS.json").read_bytes()
    v = json.loads((OUT / f"{letter}_VALIDITY.json").read_bytes())
    if not (v["verified"] and v["full_replay"] and sha256(b).hexdigest() == v["aggregate"]):
        raise ValueError(letter)
    return json.loads(b), v


def grid(header, rows):
    def line(items):
        return "| " + " | ".join(map(str, items)) + " |"
    return "\n".join([line(header), line(["---"]*len(header)), *map(line, rows)])


def fmt(value, factor=100, places=2):
    if isinstance(value, list):
        return " / ".join(fmt(v, factor, places) for v in value)
    return "—" if value is None else f"{value*factor:.{places}f}"


def pair(value, factor=100, places=2):
    return f"{fmt(value['mean'],factor,places)} ({fmt(value['sd'],factor,places)})"


def exact(value, factor=100, places=2):
    return fmt(value.get("exact"),factor,places)


def section_e(data):
    rows = []
    for z in data["rows"]:
        for step, s in z["at"].items():
            rows.append([z["agent"], z["bonus"], z["U"], z["arm"], step, pair(s["shares"]), exact(s["shares"]),
                         pair(s["lean"]), exact(s["lean"]), pair(z["total_cost"], 1) if step == "40" else "",
                         exact(z["total_cost"], 1) if step == "40" else ""])
    return [
        "Can learning make a channel look like a habit? Before any experience, the two channel rules "
        "already favor pushing after R and calling after S. The plain, confidence and two learning rules "
        "give the costed acts equal chances. With 80 paid episodes behind them, both learners favor the paid act.",
        "At bonus 1.5 after R, the value learner’s lead after 80 paid episodes shrank from 44.625 to 5.150 "
        "percentage points across the unpaid choices. The habit learner’s lead went from 89.925 to 86.675 "
        "points. A habit reinforces whatever the agent chooses, even going round. The channel rules kept "
        "the same exact probabilities.",
        "E1 tests the first choice without training. E2 tests both learners after 80 paid episodes. E3 tests "
        "constant channel probabilities and a loss of more than half the value learner’s lead by choice 40. "
        "All apply to both arms and all three bonuses. The habit trajectory was unregistered.",
        "Closest first-choice habit and event-only channel leads on the tested grid. Each row gives "
        "the number of earlier paid episodes and the absolute gap in percentage points.",
        grid(["Bonus", "Arm", "Earlier episodes", "Gap"], [[x["bonus"], x["arm"], x["U"], fmt(x["gap"])]
                                                        for x in data["nearest"]]),
        "Action percentages list push / call / go round, followed by their across-world standard deviations "
        "in parentheses. Lead is push less call for R and call less push for S, in points. Cost is the mean "
        "total over all forty choices, printed on the last line. Each condition uses 20 worlds of 200 people. "
        "Dashes indicate a learned distribution without a fixed policy. The exact first share is available "
        "for each untrained learner.",
        grid(["Rule", "Bonus", "Earlier episodes", "Arm", "Choice", "Sample (%)", "Exact (%)", "Lead", "Exact lead",
              "Cost", "Exact cost"], rows),
        "A learner with habits keyed by the kind of event can be made to choose as a channel does once she "
        "has a history. What parts them here is the first meeting, which no adult diary can show, and the "
        "family cannot say which account holds of people."]


def file(letter):
    data, v = load(letter)
    registrations = " · ".join(f"**{k} {'met' if value else 'not met'}**"
                                for k, value in data["registrations"].items())
    parts = [LIMIT, f"# {letter} · {TITLES[letter]}", registrations, *globals()["section_"+letter.lower()](data)]
    if letter in "EFG":
        parts.append("The shared one-step library scores agree with expected gain less cost plus binary "
                     f"entropy to {v['errors']['library_scores']:.2g} in absolute units. At zero bonus c "
                     "matches plain and e matches confidence." + (" Empty learners match plain before any "
                     "experience. The first paid and unpaid updates were checked separately." if letter in "EF" else ""))
    parts.append("Full seed replay gave identical sampled traces, checks and tables. "
                 f"Charged {v['charge']:.2f} CPU-seconds including allowances. "
                 f"[Numbers](../../../results/v34/{letter}_CELLS.json) · [Checks](../../../results/v34/{letter}_VALIDITY.json)"
                 " · [Design](README.md)")
    (DOC / f"{letter}.md").write_text("\n\n".join(parts)+"\n", encoding="utf-8", newline="\n")
    status = dict(ceiling_cpu_seconds=28800, charged_cpu_seconds=0, families={})
    for code in TITLES:
        if (DOC / f"{code}.md").exists():
            d, receipt = load(code)
            status["charged_cpu_seconds"] += receipt["charge"]
            status["families"][code] = dict(checked=True, registrations=d["registrations"],
                aggregate=receipt["aggregate"], report=sha256((DOC/f"{code}.md").read_bytes()).hexdigest())
    (OUT/"CURRENT_STATUS.json").write_text(json.dumps(status, indent=2)+"\n", encoding="utf-8", newline="\n")
    print(letter, registrations, status["charged_cpu_seconds"])


if __name__ == "__main__":
    file(sys.argv[1])
