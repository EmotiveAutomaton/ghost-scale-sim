This is a demonstration in a made world, not evidence about people.

# V36 · When does it pay to ask?

**G-V36-RESERVE-2 · descriptive method.** At 90% reliability the simulated reader saved log loss by asking a question, even after paying for refusals. At 50% and 65% it never bought an answer. The stronger direct reader still predicted the current move more accurately. In the transfer study, changing what a movement meant mattered less to a destination predictor than changing the law that produced the destination.

## R3 · One question about the next move

Suppose a carrier agrees to keep a tray level for four steps. The path changes and then turns back. A question about the carrier's next movement could reduce uncertainty. The answer cannot cancel the agreement. The simulation gives the reader twelve chances to ask across sixty decisions. Each attempt costs .05 nats. The comparison below uses one commitment, a four-step hold and a returning disturbance.

|Answer and refusal rule|Graph transfer, net saving per decision [95% interval]|Role transfer, net saving per decision [95% interval]|
|---|---:|---:|
|50% or 65%, any refusal rule|0 [0, 0]|0 [0, 0]|
|90%, no refusal|.0178 [.0130, .0245]|.0482 [.0424, .0537]|
|90%, conflict-dependent refusal|.0166 [.0120, .0229]|.0448 [.0395, .0499]|

With no refusal the reader asked 3.53 and 7.19 times per life at 90%. At 65%, even the most informative binary split supplies at most .0457 nats before refusals. The fee alone explains the cutoff. In all 108 settings with 90% reliability the estimated net saving was positive on each transfer. These settings share observations. In the no-refusal illustration the question reduced loss to 3.075 and 3.840 nats per decision. The direct comparator without questions scored 1.369 and 2.250. No predicted move crossed the supplied boundary. The experiment does not establish what a person wanted or how an offer changes a later decision. [E table](../../../results/v36/second-reserve/E.json)

**Pursuit OPENED · Warrant DESCRIPTIVE ONLY.** Test the same channel on the stronger reader before attributing any benefit to the joint representation.

## R3 · What a single slot can retain

Without a commitment the stored slot and the free rule tied. With one commitment active for four steps, storing it cost exactly .60 more than direct retention on each transfer, the stipulated four fees. With two simultaneous commitments the slot missed the second on all four steps. In the returning example, the additional cost against the development-selected rival was 8.16 [7.90, 8.42] and 10.20 [9.67, 10.82]. After release every unbound step restored the ordinary proposal. The eight-step task truncates the twelve-step hold. These are consequences of a known constraint and a capacity limit. [D table](../../../results/v36/second-reserve/D.json)

**Pursuit STALLED · Warrant DESCRIPTIVE ONLY.** Directly supplied bounds leave no evidence here for a privileged storage mechanism.

## R4 · What transfers to a new task?

The table shows target examples saved by evasion pretraining to reach 80% of the development accuracy gap. A failure counts through 256 examples. Each comparison uses the same held episodes. Changing the motor mapping leaves the destination score invariant by construction. The neutral predictor learned from equal exposure.

|New task and comparator|Graph transfer [95% interval]|Role transfer [95% interval]|
|---|---:|---:|
|Remapped movement versus scratch|13.12 [7.24, 19.77]|23.80 [15.46, 33.57]|
|Remapped movement versus neutral|.07 [−.30, .46]|−.09 [−.47, .30]|
|Changed dynamics versus scratch|−36.83 [−47.42, −25.04]|−40.99 [−50.24, −31.20]|
|Changed dynamics versus neutral|2.68 [−2.07, 6.49]|2.17 [−1.20, 5.83]|

Under changed dynamics the evasion predictor missed criterion through the horizon in 2.09% and 1.08% of paired evaluations, versus 2.17% and 1.14% for neutral. With partner weight 1 and 90% assessment reliability, the first delivery gains over neutral were .0109 [−.0057, .0277] and .0156 [−.0078, .0368]. Eighteen of 108 settings per transfer had no positive payoff gap. Their time-to-help and censoring estimates are missing. Prediction and profitable delivery have different denominators. [G table](../../../results/v36/second-reserve/G.json)

**Pursuit OPENED · Warrant DESCRIPTIVE ONLY.** The choice of comparator changes the transfer story. The changing dynamics penalized both pretrained readers relative to a fresh start.

## R4 · Does a larger population help?

For an evasion source with the normal target law, weight 1 and 90% reliability, the small population's first-use advantage was −.0355 [−.0513, −.0200] on the graph and +.0166 [.0066, .0286] on the role transfer. The expanded population yielded −.1452 [−.1652, −.1245] and +.0449 [.0213, .0670]. Reinstating the removed row restored the original cost throughout. No common advantage follows across layouts. [F table](../../../results/v36/second-reserve/F.json)

**Implementation limit.** The registration describes a fixed or local rival. The frozen implementation selected the lowest development loss among fixed, neural, independent search and local arms. These estimates retain that four-way comparison. They cannot establish a separate two-arm result. The source and target phases also change the opportunities for practice. A row surviving selection does not by itself identify inheritance.

**Pursuit OPENED · Warrant DESCRIPTIVE ONLY.** Keep the first response and later adaptation separate.

## Accounting and release

The [registration](SECOND_RESERVE.md) and [qualification record](../../../results/v36/SECOND_RESERVE_MANIFEST.json) preceded the held scores. All 720 Gear 1 jobs settled without failure. The 12 excluded pilot measurements are separate. The audit matched every original and replay panel, source and model binding, ledger receipt, indexed stream, and the retained first-block sums for both transfers. The released tables contain 36 D, 324 E, 108 G and 216 F settings. D and E share 576 jobs. G has 48 and F has 48 per population schedule. Worker CPU including replay was 822.55 seconds for D/E, 421.05 for G and 74.92 and 88.50 for small and expanded F. The independent audit took 157.83 seconds of elapsed time on one slot.

Each setting crosses 16 fit seeds with 16 shared blocks of 50 worlds per transfer, giving 12,800 paired evaluations on 800 worlds. Descriptive 95% intervals use 2,000 paired draws over both axes. Positive gains subtract the candidate's loss from the rival's. The 684 settings are correlated and the examples are illustrative. A second calculation from the saved blocks reproduced all 5,760 contrast estimates and crossed intervals. No pooled confirmation, named interpretation or recipient replay is claimed. J remains sealed.

[Table index](../../../results/v36/second-reserve/INDEX.json) · [Receipts](../../../results/v36/second-reserve/RECEIPTS.json) · [Reproduction](REPRODUCTION.md) · [First reserve](RESERVE_RETURN.md) · [Opening comparisons](PRIMARY_RETURN.md)
