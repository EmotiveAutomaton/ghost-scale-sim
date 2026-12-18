This is a demonstration in a made world, not evidence about people.

# V34 sweep · Which conclusions survive a change of one number?

Only two of the ten sentences held at every setting tested. A reliable cue still helped when search was limited (H1), and an experienced habit stayed within the comparison margins (H3). The other eight each changed somewhere. All ten original V34 words remain **met**.

## Unit status

Each family link opens every tested setting, the estimate there and the checks. The charge covers both passes and 180 CPU-seconds per family for setup and verification, including the inventory and this table.

| Unit | Status | Directions | Charged CPU-seconds |
|---|---|---:|---:|
| [V34-sweep-list](SWEEP_LIST.md) | Complete | — | Included |
| [V34-sweep-E](SWEEP_E.md) | Checked and replayed | 46 | 201.219 |
| [V34-sweep-F](SWEEP_F.md) | Checked and replayed | 28 | 189.422 |
| [V34-sweep-G](SWEEP_G.md) | Checked and replayed | 30 | 186.406 |
| [V34-sweep-H](SWEEP_H.md) | Checked and replayed | 34 | 288.219 |
| [V34-sweep-I](SWEEP_I.md) | Checked and replayed | 36 | 200.031 |
| V34-sweep-table | Complete, ten lines | — | Included |

The 174 directions include 164 distinct changes. Each used twenty worlds with the original seed rule. The two passes together used 165.297 CPU-seconds. The total charge was 1065.297 CPU-seconds (0.296 of 16 CPU-hours). No setting was dropped for time. In E, F and G a doubled starting level of six is outside the scale, and a four-level loss from three would go below zero. These six impossible directions are listed separately and excluded from both fractions.

## Sweep table

Each row compares one registered sentence with its answer at the packet values. The first fraction counts directions that kept the answer, including rounded repeats. The second removes unchanged settings and duplicate values of the same input. Only inputs entering that sentence count. Several sentences can use the same cell. These fractions describe this grid and have no population interpretation.

| Line and original comparison | Packet | Same answer | Distinct changes | Changes that turn the answer |
|---|---|---:|---:|---|
| [E1](SWEEP_E.md#e1) · Only the channel rules lean at first meeting | met | 22/28 (78.6%) | 21/26 (80.8%) | Push cost → 0.1, Push cost → 0.4, Call cost → 0.1, Call cost → 0.4, E1 upbringing count → 1 |
| [E2](SWEEP_E.md#e2) · Both learners lean after paid practice | met | 36/38 (94.7%) | 32/34 (94.1%) | Push cost → 0.4, Call cost → 0.4 |
| [F1](SWEEP_F.md#f1) · Plain versus confidence takes more observations than plain versus channel | met | 26/28 (92.9%) | 25/27 (92.6%) | Main bonus → 0.75, Accuracy required to separate a pair → 0.4 |
| [G1](SWEEP_G.md#g1) · Plain pushes before calling in over three quarters of eligible runs | met | 22/26 (84.6%) | 21/25 (84.0%) | Higher cue reliability → 0.45, Lower cue reliability → 0.375, Contestable push success → 0.25, Call success → 0.625 |
| [G2](SWEEP_G.md#g2) · Channel spends more steps pushing than plain | met | 25/26 (96.2%) | 24/25 (96.0%) | RAGE closing probability → 0.55 |
| [H1](SWEEP_H.md#h1) · Reliable cues help limited search | met | 18/18 (100.0%) | 18/18 (100.0%) | None |
| [H2](SWEEP_H.md#h2) · Misleading cues hurt limited search and full searches tie | met | 31/32 (96.9%) | 30/31 (96.8%) | Misleading cue → 0.5 |
| [H3](SWEEP_H.md#h3) · Experienced habit stays within the stated margins | met | 28/28 (100.0%) | 27/27 (100.0%) | None |
| [I1](SWEEP_I.md#i1) · One-number help mostly praises and leaves more need unmet | met | 27/28 (96.4%) | 26/27 (96.3%) | Starting level → 4 |
| [I2](SWEEP_I.md#i2) · Needs-based help gives no late praise | met | 30/32 (93.8%) | 28/30 (93.3%) | Episode length and endpoint → 30, Literal I2 equality target → 0.5 |

## Where the answer changed

- **E1** Unequal prices favored the cheaper response, and just one paid episode gave both learners a preference.
- **E2** Doubling either price reversed the value learner’s preference for the expensive act at the smallest bonus.
- **F1** The pairs tied at 80 choices with the smaller bonus and at one choice with the 40% accuracy cutoff.
- **G1** Plain fell below the three-quarter threshold when either cue became less reliable, pushing succeeded less often in contestable losses, or calling worked more often.
- **G2** Raising the closing threshold to 0.55 cut pushing to 26.74% of steps for the channel agent against 31.40% for plain.
- **H2** When the formerly misleading cue was right half the time, following it helped limited search and every full search still tied.
- **I1** Starting every need at its ceiling left both helpers with zero final shortfall despite 91.40% praise by the one-number helper.
- **I2** A 30-step horizon put two forced steps in the final twenty and produced 1.605% praise, while changing the equality target to 50% changed only the question.

For I1 and I2, the construction holds only near the packet's numbers. The needs helper never chose praise freely. The shorter run brings compulsory training into the final window. With the original zero target held fixed, the overlap with training was the sole exception to I2.

## Scope and evidence

Push and call prices move separately. The count floor turns both attempts to change zero upbringing into one episode. The last twenty steps move with the endpoint unless the window length itself is varied. The [inventory](SWEEP_LIST.md) gives every rule and exclusion. The fractions cannot say what happens when two numbers move together.

The [addendum](SWEEP_ADDENDUM.md) names ten lines. E3 remains in the [original return](THEORY_RETURN.md). X2.3 belongs to Sounding Line. No claim or original registration was revised.

[Recorded status and evidence hashes](../../../results/v34/sweep/CURRENT_STATUS.json) · [Reproduction](REPRODUCTION.md#the-december-18-sweep)
