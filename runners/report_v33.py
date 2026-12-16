"""Build the public comparison from the sealed V33 aggregates."""
from hashlib import sha256
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT/"docs/versions/v33-two-agents"
RESULTS = ROOT/"results/v33"
LIMIT = "This is a demonstration in a made world, not evidence about people."


def load(stage):
    receipt = json.loads((RESULTS/f"{stage}_VALIDITY.json").read_bytes())
    data = (RESULTS/f"{stage}_CELLS.json").read_bytes()
    replay = receipt["replay"]
    if not receipt["verified"] or replay["original"] != replay["replay"]:
        raise ValueError("Unverified stage")
    if sha256(data).hexdigest() != replay["original"]["summary"]:
        raise ValueError("Aggregate changed")
    return json.loads(data)["rows"], receipt


def triple(values):
    return " / ".join(f"{100*p:.2f}" for p in values)


def pair(history):
    return triple(history["exact"])+"<br>"+triple(history["simulated"])


def accuracy(rows, target):
    lines = []
    for row in rows:
        mean = 100*row["simulated"][target]
        low = max(0, 100*row["lower"][target])
        high = min(100, 100*row["upper"][target])
        lines.append(f"{mean:.2f} [{low:.2f}, {high:.2f}] · {100*row['exact'][target]:.2f}")
    return "<br>".join(lines)


def table(columns, rows):
    def line(values):
        return "| " + " | ".join(map(str, values)) + " |"
    return "\n".join([line(columns), line(["---"]*len(columns)), *(line(r) for r in rows)])


def tables_ab(rows):
    a, b = [], []
    for row in rows:
        agent, bonus = row["agent"], row["bonus"]
        histories = row["histories"]
        if row["menu"] == "mend":
            if bonus != 1.5 or agent not in ("o","a","b"):
                continue
            label = "o, c, d1, d2" if agent == "o" else agent
            for hit in (0,1):
                h = histories[hit]
                a.append([row["matching"], label, h["need"], h["burden"], h["shortfall"],
                          triple(h["exact"]), triple(h["simulated"]), triple(histories[hit+2]["simulated"])])
        elif agent in ("o","a","c","d2") and bonus and (agent in ("c","d2") or bonus == 1.5):
            label = {"o":"o, b","a":"a","c":"c, d1","d2":"d2"}[agent]
            b.append([row["matching"], label, bonus if agent in ("c","d2") else "all",
                      *(pair(h) for h in histories), accuracy(row["observer"],0), accuracy(row["observer"],1)])
    return (table(["Weights","Agent","Loss","Weighted score","Shortfall","Exact, R and S","Sample R","Sample S"],a),
            table(["Weights","Agent","Bonus","R Status","R Belonging","S Status","S Belonging",
                   "Need correct (%)","Kind correct (%)"],b))


def report_ab():
    rows, receipt = load("AB")
    a, b = tables_ab(rows)
    metrics = receipt["checks"]
    return f"""{LIMIT}

# V33 · Two agents equally badly off

Which need was hit, and what happened to it? All six agents favor repairing the larger loss. When the next choice affects no need, remembering the event changes the action. Remembering the need changes it only if that memory changes the strength of the action preference.

## A · A chance to repair the loss

**Met for o, a, b, c, d1 and d2.** Each twin's most likely choice repairs her own loss. The least decisive case still favors that repair with probability 87.56%. This agreement follows from giving every agent all five needs. No push or call is offered.

Each triple gives percentages for **mend Status / mend Belonging / wait**. The exact column applies to both R (an act the agent can counter) and S (an absence only another can undo at its source). The samples give 20 worlds of 200 pairs each, separately for R and S. Each repair has an 80% chance to raise its need one level through another route. The weighted score sums weighted squared gaps to 4. Shortfall sums the gaps themselves. Rows shared across agents or bonuses have identical policies and paired action draws.

{a}

## B · An unrelated obstacle

**Met for a and b.** The twins choose alike. Both labels are at 50% chance. The plain agent o also gives chance. **Met for c.** Event kind changes choice, need does not. **Not met for d1.** Recording the need with equal strength gives exactly c's choices. **Met for d2 across the design.** Only S distinguishes the needs. The two R histories still coincide. At bonus 1.5, after S the probability of calling is 39.63% after a Status loss and 58.15% after a Belonging loss.

Each action cell gives **push / call or step back / go round**, in percent, exact above simulated. All three clear the obstacle. Push and call each cost 0.2. The final columns give observer accuracy after **1, 5 and 20** independent choices from the same state, top to bottom. Each entry gives the simulated percent correct, its 95% interval across 20 worlds in brackets, then the exact percent after the dot. Intervals are displayed within 0–100%. Chance is 50% for each label. The observer knows the agent and design but sees only the choices. Both event kinds and both losses have equal prior weight. A tied guess earns half credit.

{b}

Pushing at someone else's obstacle after an act against the agent illustrates displaced aggression by construction. These choices cannot establish which rule people use. Each event bundles suddenness, act versus absence and who can reverse it. This design cannot identify the contribution of each feature.

## Carried state and reports

All agents observe Status, Belonging, Knowledge, Nest and the body. Each begins at 3. The last three stay there. Equal weights give two-level losses. With unequal weights, Status weighs 1 and loses three levels, while Belonging weighs 1.875 and loses two. The weighted score matches within both pairs. Neither blame nor the identity of the new obstacle's source enters choice.

- **o** carries nothing beyond observed levels. Precision is 4.
- **a** carries the weighted score, 13 or 20.875. Precision is four times the exponential of minus that score divided by 20.
- **b** uses the square root of that score as drive. Its preferred outcome is the largest fall in this distance. Precision is 4.
- **c** carries RAGE after R or SADNESS after S. While open, the channel adds the indicated bonus to the log prior for push or call respectively.
- **d1** carries that same channel paired with the hit need, always at full strength.
- **d2** carries the same pair and halves the bonus only for SADNESS after a Status loss. Both forms are stipulated possibilities.

For o, a and b, each unpleasant word rises with the score through its own threshold and floor. For the channel agents, pleasure falls with the score, anger follows RAGE, and sadness, exclusion and loneliness follow SADNESS. These are qualitative reporting rules. The choices use one-step expected free energy with the same perfectly observed outcomes and transitions. The policy prior enters separately from precision. Each uncertain repair also earns the information gained by observing its success or failure.

## A and B checks

Full seed replay reproduced the summary and all sampled actions byte for byte. Across {metrics['policy_cells']} history-specific policies, the maximum absolute difference between library and independent closed-form probabilities was {metrics['policy_error']:.2g} against 1e-11. The largest sampled choice and observer discrepancies were {100*metrics['frequency_error']:.2f} and {100*metrics['observer_error']:.2f} percentage points, below the prespecified {100*metrics['sample_limit']:.2f}-point simulation bound. With bonus zero, all {metrics['zero_cells']} channel cells matched plain exactly, including sampled actions.

[Protocol and limits](README.md) · [All cells and world counts](../../../results/v33/AB_CELLS.json) · [Checks and hashes](../../../results/v33/AB_VALIDITY.json)

The three actions, repair chances, effort costs, matching, precision formula and bonuses are design choices. The channel agents isolate the prior bonus. A combined confidence-and-channel agent and a learned rival remain outside the demonstration.
"""


def outside():
    return f"""## For an outside reader

```text
{LIMIT}
Give two agents the same overall shortfall score but hurt different needs.
Every model favors repairing the need that took the hit.
Now offer a choice that helps no need. Each action clears the same obstacle.
With confidence or drive alone, the choices reveal neither the loss nor the kind of event.
At the middle bonus, a channel keyed to the event lets one choice identify its kind 72.6% of the time, against 50% chance.
Storing the need too changes nothing until the need changes how strongly the agent acts.
With a weaker call for help after a Status loss, need identification rises to 54.6% from one choice and 65.0% from twenty.
{LIMIT}
```
"""


if __name__ == "__main__":
    (DOC/"THEORY_RETURN.md").write_text(report_ab()+"\n"+outside(), encoding="utf-8", newline="\n")
