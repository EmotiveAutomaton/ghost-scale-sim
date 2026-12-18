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


def section_f(data):
    rules = data["agents"]
    first = json.loads((OUT / "F_FIRST.json").read_bytes())
    rows, matrices, details = [], [], []
    for r in data["rows"]:
        b, n = r["bonus"], r["n"]
        rows.append([b, n, pair(r["accuracy"]), exact(r["accuracy"]), " and ".join(r["confused"])])
        arr = r["confusion"]
        for i, a in enumerate(rules):
            values = [{k: v[i][j] for k, v in arr.items()} for j in range(6)]
            matrices.append([b, n, a, *[pair(z)+(" · "+exact(z) if n == 1 else "") for z in values]])
        for key, v in r["binary"].items():
            ref = fmt(first[str(b)][key]) if n == 1 else exact(v)
            details.append([b, n, key, pair(v), ref])
    return ["How many choices identify the rule? At bonus 1.5 the two-way observer first reached 80% "
            "for plain versus confidence at 80 choices, compared with 20 for plain versus the event-only "
            "channel. Even 80 choices did not separate the two channel rules at that threshold. "
            "F1 compares the first two crossings.",
            "The observer knows the kind of each fresh event, each rule and its starting table after 20 "
            "upbringing episodes. It averages over the hidden need, then updates both learning candidates "
            "on the observed acts. The six priors are equal and ties split credit. Chance is one in six.",
            "Correct identification among six rules, in percent with standard deviations across 20 worlds "
            "of 200 people per true rule. The most confused pair has the largest sum of opposite errors. "
            "The one-choice exact result averages all kinds and acts conditional on starting tables.",
            grid(["Bonus", "Choices", "Correct (%)", "Exact (%)", "Most confused"], rows),
            "First tested choice count at 80% correct or better when restricted to the two named rules. "
            "None means the pair did not reach that mark on the grid.",
            grid(["Pair", *data["crossings"].keys()],
                 [[key, *[bank[key] or "none" for bank in data["crossings"].values()]]
                  for key in sorted(data["crossings"]["1.5"])]),
            "Each row is the true rule. Each column gives the percentage named as that rule. Parentheses "
            "give world standard deviations. At one choice the number after the dot is exact conditional "
            "on the starting tables.",
            grid(["Bonus", "Choices", "True", *rules], matrices),
            "Two-way accuracy in percent. At one choice the [independent reconstruction](../../../results/v34/F_FIRST.json) "
            "integrates over all possible acts and event kinds given the initial tables, including both learners. "
            "For fixed policies at longer lengths the exact column sums the larger of the two "
            "joint likelihoods over action counts conditional on the number of R cues. History-dependent "
            "sequences use the exact sequential posterior and sampled accuracy.",
            grid(["Bonus", "Choices", "Pair", "Correct (%)", "Exact (%)"], details),
            "The observer knows each agent’s rule exactly. A person’s rule is not known, so these counts "
            "are floors for a study of people."]


def section_g(data):
    rows, net = [], []
    for x in data["rows"]:
        rows.append([x["chance"], x["bonus"], x["close"], x["r"], "R" if x["cue"] else "S",
                     "yes" if x["truth"] else "no", x["agent"],
                     *[pair(x[k], scale, 3)+" · "+exact(x[k], scale, 3) for k, scale in
                       (("levels", 1), ("cost", 1), ("push_share", 100), ("last_push", 1), ("push_first", 100))],
                     x["omitted_count"], x["no_push"]])
    for x in data["contrasts"]:
        v = x["net"]
        net.append([x["chance"], x["bonus"], x["close"], x["r"], x["agent"]+" less "+x["base"],
                    f"{v['mean']:+.5f} ({v['sd']:.5f})", f"{v['exact']:+.5f}"])
    def get(a, r, cut):
        return next(z for z in data["rows"] if z["agent"] == a and z["r"] == r and z["close"] == cut
                    and z["chance"] == .5 and z["bonus"] == 1.5 and z["cue"] and not z["truth"])
    a, b = [get("o", r, .1) for r in (.9, .75)]
    c, d = [get("c", .75, cut) for cut in (.1, .5)]
    return [f"Can a plain agent push first and then call? With a misleading contestable cue, the plain agent "
            f"pushed first in {fmt(a['push_first']['mean'])}% and {fmt(b['push_first']['mean'])}% of runs "
            "with both acts at reliability .9 and .75 respectively (G1). A failed push lowers the belief "
            "that another push will help.",
            f"At reliability .75, bonus 1.5 and a .5 chance of a successful push on a contestable loss, "
            f"plain spent {fmt(b['push_share']['mean'])}% of steps pushing. The event-only channel spent "
            f"{fmt(c['push_share']['mean'])}% at a closing threshold of .1 (G2) and "
            f"{fmt(d['push_share']['mean'])}% at .5. Only .1 is registered for G2.",
            "In the first table a positive sign means the channel gained more net levels than its base. "
            "Net levels subtract all twelve steps’ costs from restored levels. Each comparison weights "
            "the four possible cue and truth combinations by their probabilities at that reliability. "
            "Chance is the success probability of a push on a contestable loss. Close is the belief below "
            "which RAGE gives way to SADNESS. Parentheses give standard deviations across 20 worlds.",
            grid(["Chance", "Bonus", "Close", "Reliability", "Rules", "Net difference", "Exact"], net),
            "The detailed table conditions on the cue (R means contestable) and whether a contest was really "
            "possible. There are 4,000 runs per possible combination. Each estimate is followed by its world "
            "standard deviation and then the exact finite-state calculation. Last push excludes runs with no "
            "push. Push first excludes runs missing either act. The final columns count those excluded from "
            "push first and those without a push respectively. Impossible combinations are absent.",
            grid(["Chance", "Bonus", "Close", "Reliability", "Cue", "Contestable", "Rule", "Restored", "Cost",
                  "Push (%)", "Last push", "Push first (%)", "Missing either", "No push"], rows),
            "The chances, costs and three closing thresholds are design choices. The net comparisons move "
            "with them. Every rule updates the same belief. A channel that alters belief is outside this design."]


def section_h(data):
    old = json.loads((OUT / "diagnostics/H_initial_VALIDITY.json").read_bytes())
    _, checked = load("H")
    assert old["trace"] == checked["trace"]
    below = []
    for m in (64, 256):
        for k in (6, 12, 24, m):
            losses = [str(r) for size, n, r in data["below"] if (size, n) == (m, k)]
            below.append([m, k, ", ".join(losses) or "none"])
    names = ("even", "channel", "habit0", "habit20", "habit200", "full")
    return ["Does a cue help when the whole menu cannot be searched? With 64 options, six inspections "
            "and a cue right 90% of the time, searching its kind first returned 81.36% of the mean full "
            "value, against 55.60% for even search. When the cue always misled, those figures were 47.67% "
            "and 55.06%. Learning from 200 full menus let the habit searcher avoid that loss.",
            "H1 compares the reliable cue with even search at six inspections. H2 tests every limited "
            "search with an always-wrong cue and all full-menu ties. H3 compares the trained habit with "
            "the channel at .9 and with even search at zero, with a .02 allowance.",
            "Each row uses 20,000 situations. The numbers give mean attained worth divided by mean full "
            "worth, with standard deviation over twenty groups of five independent histories, followed by "
            "the integrated expectation. Each history serves 200 situations. Habit columns give the number "
            "of earlier full menus. No expected free energy enters this search.",
            grid(["Menu", "Inspected", "Cue accuracy", "Even", "Channel", "Habit 0", "Habit 20", "Habit 200", "Full"],
                 [[x["M"], x["K"], x["rho"], *[pair(x[k], 1, 4)+" · "+exact(x[k], 1, 4) for k in names]]
                  for x in data["rows"]]),
            "Cue accuracies at which channel search returned less than even search in the sample. At .125 "
            "the named kind is random. Concentrating the search can still reduce the chance of seeing a "
            "good option compared with sampling across kinds.",
            grid(["Menu", "Inspected", "Channel below even"], below),
            "The untrained habit matched even search exactly. Every full-menu maximum matched. "
            "The [initial arithmetic check](../../../results/v34/diagnostics/H_initial_CELLS.json) used two "
            "summation orders for the same mean and failed exact equality by at most four parts in 10¹⁶. "
            "Using one common vector of means restored the identity. The sampled trace hash was unchanged.",
            "The idea that a channel specifies where to search first is an interpretation. The book gives "
            "no such rule and the curator has not ruled on it."]


def section_i(data):
    return ["What happens if praise improves the report and leaves every need unchanged? At the largest "
            "praise term, the one-number helper chose praise on 91.40% of the last twenty steps. The final "
            "weighted shortfall was 6.55, compared with 0.10 under the needs helper (I1). The needs helper "
            "never praised after training (I2). When allowed to count reported praise as a benefit, the "
            "third helper selected praise throughout those late steps at the three larger payments.",
            "Each row uses 2,000 people. The praise term multiplies 3.75. Late praise is the share of acts "
            "at steps 41–60. The final score sums the five weighted squared gaps from 4 at step 60, with "
            "lower values better. Parentheses give standard deviations over twenty groups of 100 people. "
            "The needs helper’s zero is exact by design. Other shares depend on the sampled history.",
            grid(["Praise multiplier", "Helper", "Late praise (%)", "Exact (%)", "Final score"],
                 [[x["p"], x["helper"], pair(x["praise"]), exact(x["praise"]), pair(x["burden"], 1, 4)]
                  for x in data["rows"]]),
            "All helpers tried each act twice before choosing freely. The incremental estimates agreed "
            "with a direct least-squares fit at every step on the checked histories. At zero praise value "
            "the two fitted rules gave identical help values. A need at 4 cannot rise further.",
            "The needs helper is told that praise is worth nothing, so the result is the assumption shown, "
            "not found. These helpers use no expected free energy."]


def combined():
    data = {k: load(k)[0] for k in TITLES}
    status = json.loads((OUT / "CURRENT_STATUS.json").read_bytes())
    assert list(status["families"]) == list(TITLES)
    parts = [LIMIT, "# V34 · Fair rivals",
             "A habit can produce the same favorite act as a channel. A first meeting separates them "
             "in this world. With experience, even an observer who knows the rules sometimes needs "
             "dozens of choices. A misleading cue can make the channel costly.",
             "## What each rule remembers",
             "Status, Belonging, Knowledge, Nest and the body have a target level of 4. In E–G each starts "
             "at 3. A two-level loss hits Status or Belonging. R is an act that can be contested at its "
             "source. S is an absence that another must undo. Push and call each cost .2. Waiting or "
             "going round is free. In E and F every obstacle action succeeds and repairs nothing.",
             "- **o** remembers no bias. Precision is 4.\n"
             "- **a** uses total weighted squared shortfall to set precision to four times the exponential "
             "of minus that score divided by twenty.\n"
             "- **c** keeps the event channel. RAGE favors push and SADNESS favors call. The bonus enters "
             "the log prior until closure.\n"
             "- **e** combines a’s precision with the channel and hit need. SADNESS after a Status loss "
             "gives half the bonus. All other open channels use the full bonus.\n"
             "- **f1** counts its own acts separately under R, S and no active event. Each count begins "
             "at one. Its prior is the fraction for each act under the current key.\n"
             "- **f2** starts at zero and moves the chosen value one tenth toward restoration less cost. "
             "At bonus 1.5 the log prior is 2.5 times that value, scaled in proportion at other bonuses.",
             "In G all four agents also keep the same Bayesian belief about control. H remembers the "
             "returns to searching the cued kind and the other kinds. I compares mean reported pleasure "
             "with two rules that estimate a separate weight for each need. Neither H nor I uses the "
             "one-step policy model. The drive and two need-keyed variants from V33 are outside these rosters.",
             "## Tables and decisions",
             "Each link opens the full table, including repeat settings and checks. Here parentheses give "
             "standard deviations across twenty worlds. E–G have 200 people or runs per world and condition. "
             "A dash marks a learned distribution without a fixed exact share."]

    def head(k):
        verdict = " · ".join(key + (" met" if passed else " not met")
                             for key, passed in data[k]["registrations"].items())
        return f"### [{k} · {TITLES[k]}]({k}.md) — {verdict}"

    parts.extend([head("E"),
                  "At a first meeting only c and e favor the channel act. Both learners acquire a lead after "
                  "80 paid episodes. The value learner loses more than half of it without payment while "
                  "the channel rules remain fixed. The table gives push less call in points after R, at "
                  "bonus 1.5 and 80 paid episodes. The training world pays push after R and call after S.",
                  grid(["Rule", "First", "Exact", "Fortieth", "Exact", "Total cost", "Exact"],
                       [[z["agent"], *[v for step in ("1", "40") for v in
                         (pair(z["at"][step]["lean"]), exact(z["at"][step]["lean"]))],
                         pair(z["total_cost"], 1), exact(z["total_cost"], 1)]
                        for z in data["E"]["rows"] if z["bonus"] == 1.5 and z["arm"] == "R" and z["U"] == 80]),
                  head("F"),
                  "At bonus 1.5 a two-rule observer reached 80% for o against c at 20 choices and for o "
                  "against a at 80. The table instead asks for a name among all six after 20 paid episodes. "
                  "Accuracy is in percent. The observer knows the starting tables and each event kind. "
                  "The one-choice exact column integrates over kinds and acts given the starting tables.",
                  grid(["Choices", "Six-way correct (%)", "Exact (%)", "Most confused"],
                       [[x["n"], pair(x["accuracy"]), exact(x["accuracy"]), " and ".join(x["confused"])]
                        for x in data["F"]["rows"] if x["bonus"] == 1.5]),
                  head("G"),
                  "Even plain usually pushed before calling when a contestable cue was wrong. At .75 "
                  "reliability the channel raised the push share at a closing threshold of .1 and lowered "
                  "it at .5. Rows show misleading R cues at the middle bonus and a .5 push chance. "
                  "Push first excludes runs missing either act. Both measures are percentages.",
                  grid(["Rule", "Reliability", "Close", "Push first", "Exact", "Push share", "Exact", "Omitted"],
                       [[x["agent"], x["r"], x["close"], pair(x["push_first"]), exact(x["push_first"]),
                         pair(x["push_share"]), exact(x["push_share"]), x["omitted_count"]]
                        for x in data["G"]["rows"] if x["bonus"] == 1.5 and x["chance"] == .5 and x["cue"]
                        and not x["truth"] and x["r"] in (.9, .75) and x["agent"] in ("o", "c")
                        and x["close"] in (.1, .5)]),
                  "A case where the channel lost comes from the repeat with a .3 push chance. At chance-level "
                  "cues, bonus 3 and closure at .1, e restored 0.152 fewer net levels than a after costs. "
                  "The independent calculation gives a loss of 0.148. These sizes depend on the chosen costs and chances.",
                  head("H"),
                  "Searching the cued kind first helps at .9 reliability and hurts at zero. All searchers "
                  "tie with a full menu. Each row gives worth relative to full search for 20,000 situations, "
                  "with six inspections out of 64. The habit has seen 200 earlier full menus.",
                  grid(["Cue accuracy", "Even", "Exact", "Channel", "Exact", "Habit", "Exact"],
                       [[x["rho"], *[v for k in ("even", "channel", "habit200") for v in
                         (pair(x[k], 1, 4), exact(x[k], 1, 4))]]
                        for x in data["H"]["rows"] if x["M"] == 64 and x["K"] == 6]),
                  head("I"),
                  "At the largest praise payment the one-number helper kept praising while unmet needs "
                  "remained. The needs helper assigns praise zero worth by instruction. Rows give late "
                  "praise percentages and final weighted shortfall for 2,000 people per helper. Lower scores are better.",
                  grid(["Helper", "Praise at steps 41–60 (%)", "Exact (%)", "Final score"],
                       [[x["helper"], pair(x["praise"]), exact(x["praise"]), pair(x["burden"], 1, 3)]
                        for x in data["I"]["rows"] if x["p"] == 2]),
                  "## Checks and limits",
                  f"All five families replayed identically. The charge including allowances was "
                  f"{status['charged_cpu_seconds']:.2f} CPU-seconds out of 28,800. "
                  "Zero bonus made c match o and e match a. Untrained learners matched plain. "
                  "The independent calculation matched the one-step scores within 1e-11. "
                  "The empty search history matched even search. Needs at their ceiling had no remaining "
                  "gain. The full-menu arithmetic correction and unchanged trace are recorded with H.",
                  "Every difference was put there. Which rule people use, whether a channel directs search, "
                  "and what could be learned under a different upbringing remain open. The observer has "
                  "more information than a real study would. [Design and choices](README.md) · "
                  "[Checked families](../../../results/v34/CURRENT_STATUS.json)",
                  "## For an outside reader",
                  "~~~text\n"+LIMIT+"\n"
                  "Two agents can favor the same act for different reasons.\n"
                  "One starts with a response to the event. The other learns from its own history.\n"
                  "Seeing just the favorite act after training cannot tell us which happened.\n"
                  "At a first meeting only the built-in response gives one paid act an edge.\n"
                  "A learner that counts rewards soon loses that edge when the rewards stop.\n"
                  "A learner that counts its own choices can keep it.\n"
                  "Even without a channel, failed attempts can turn pushing into asking for help.\n"
                  "When a cue misleads, following it can cost more than it earns.\n"
                  "With limited search, looking in the wrong place first can also lower the payoff.\n"
                  +LIMIT+"\n~~~"])
    (DOC / "THEORY_RETURN.md").write_text("\n\n".join(parts)+"\n", encoding="utf-8", newline="\n")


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
    if sys.argv[1] == "all":
        combined()
    else:
        file(sys.argv[1])
