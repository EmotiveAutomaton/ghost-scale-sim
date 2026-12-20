This is a demonstration in a made world, not evidence about people.

# V36 · Which results held up on fresh simulations?

**G-V36-PRECISION-1 · descriptive method.** Seeing where the agent looked improved prediction after a role change. The result was uncertain on a new graph. Evasion training showed no clear advantage over equal neutral practice.

The [registration](PRECISION.md) chose four comparisons because an opening interval crossed its practical margin. We ran each once on 32 new fit seeds and 800 fresh worlds per transfer. All 128 jobs passed replay and reconstruction. The 12 pilot measurements are excluded. These replications do not extend the opening sample.

## What an observer can learn

Imagine watching a person check two doors before choosing a route. The number of checks is visible to both predictors. Only one sees which door was checked. When the movement roles changed, that extra clue reduced forecast loss by **.0348 nats per first free choice** [.0198, .0497]. The whole interval cleared the .005 margin. On a different graph the saving was .0074 [−.0076, .0223]. Graph noise sometimes reverses the clue. A pair of opposite choices given identical information stayed at 50% accuracy. Where there was no release, there was no free choice to score.

The simulator supplies an association between attention and choice. The reader cannot establish who caused a decision. Separate balanced calibration pairs gave 6 to 19 point estimates above .005 per 200 refitted shuffles across the 32 fits. That is a check on the calibration task, not a randomization test of the ordinary held histories. The two transfers together used 20.53 worker CPU seconds with replay. **Pursuit PROMISING · Warrant DESCRIPTIVE ONLY.** Check whether the clue survives less reliable observations. [I data](../../../results/v36/precision/I.json)

## When prior learning gets in the way

A player anticipates a rival's next destination and later tries to assist a partner. After a change in dynamics, the evasion reader needed **70.94** target examples on average to reach criterion. Neutral practice needed **68.95** and a fresh start needed **35.58**. Evasion cost 35.35 additional examples against a fresh start [26.19, 44.52]. With only the motor roles changed, it saved 22.18 [13.01, 31.35] against a fresh start. Equal neutral practice accounted for nearly all of that apparent advantage.

Both pretrained readers received 256 source examples. The score measures the first tested sample size reaching 80% of the development accuracy gap, capped at 256. On the changed graph 1.50% of evasion cases and 1.29% of neutral cases failed to reach it. On the role transfer both figures were .20%. Evasion inverts a movement readout on the same underlying prediction problem. The contrast says little about actual helpful behavior. The comparison used 33.34 worker CPU seconds. **Pursuit STALLED · Warrant DESCRIPTIVE ONLY.** Require an advantage over neutral prediction before crediting competition. [G data](../../../results/v36/precision/G.json)

## Removing a learned adjustment and relearning with less capacity

In the coupled graph task, removing the development-selected row from an eight-row controller raised cost from 8.78 to 17.75. Putting it back restored 8.78. Training a new seven-row controller gave 8.88. The disruption of one trained solution greatly exceeded the price of adapting without that capacity. Neither transfer resolved a larger refit penalty in the coupled world. This is a comparison of separately trained capacities. It cannot show that one particular row is indispensable. The comparison used 831.38 worker CPU seconds. **Pursuit OPENED · Warrant DESCRIPTIVE ONLY.** Test whether the same intervention responses can be recovered across interchangeable solutions. [B data](../../../results/v36/precision/B.json)

## All registered comparisons

The graph transfer changes the environment. The role transfer changes the movement mapping. Each gain is the rival quantity minus the candidate quantity, so positive favors the stated prediction. Brackets give simultaneous 95% intervals over the two transfers within a family. The opening column reports the original 16-fit estimate for comparison. Each new row represents 25,600 paired evaluations on 800 worlds. The CPU costs above and below include both transfers and replay once.

|Study and transfer|Candidate|Rival|Opening gain|Independent gain [95% interval]|
|---|---:|---:|---:|---:|
|B · graph, refit penalty|.1162|.1051|.0193|−.0111 [−.0968, .0746]|
|B · roles, refit penalty|.1240|.1105|.0154|−.0135 [−.0992, .0722]|
|F · graph, first-use cost|−1.4914|−1.5041|−.0165|−.0128 [−.0304, .0049]|
|F · roles, first-use cost|−1.2152|−1.1967|−.0033|.0185 [.0009, .0362]|
|G · graph, examples|70.937|68.950|1.857|−1.987 [−6.201, 2.226]|
|G · roles, examples|.839|.798|−.365|−.040 [−4.254, 4.173]|
|I · graph, nats|.6750|.6823|.0278|.0074 [−.0076, .0223]|
|I · roles, nats|.6574|.6921|.0247|.0348 [.0198, .0497]|

B subtracts the first world's seven-versus-eight refit cost from the coupled world's. F compares an evolvable mixture with the development winner among fixed, neural, local and independent search populations. G compares evasion with neutral practice. I compares inspection destinations with the same visible history without destinations.

For F, imagine a new partner responding to an unfamiliar gesture. The population could change the number of responses it kept. The role-transfer gain of .0185 fell short of the .02 practical margin, even though the simultaneous interval excluded zero. On the graph, the direction favored the rival. The development selection chose fixed 19 times, neural 10, search twice and local once. Restoring the deleted row recovered the original cost. This comparison used 30.34 worker CPU seconds. It cannot separate inheritance from the effects of the training schedule. **Pursuit OPENED · Warrant DESCRIPTIVE ONLY.** Examine stability under matched perturbations. [F data](../../../results/v36/precision/F.json)

## Verification and remaining limits

All observations are generated. Training, development and evaluation use a fresh stream namespace. Shared exogenous blocks keep the comparisons paired within each transfer. We independently resampled 32 fit seeds and 16 blocks of 50 worlds, sharing the draw indices across transfers. For each of 2,000 draws we retained the largest absolute centered deviation across the two transfers. The 95th percentile gives the common half-width. The files also give ordinary percentile, fit-only and block-only intervals. There is no adjustment across families or diagnostic rivals.

The audit matched original and replay payload hashes, the registered operators and model identities, stream keys, denominators, raw sums, timing and charges. A second calculation from the published block pairs reproduced all eight main gains and intervals. No failed attempt or held precision job was omitted. No additional precision pass is authorized. The separate anonymous recovery and intervention gates still precede J.

[Opening results](PRIMARY_RETURN.md) · [Qualification](../../../results/v36/PRECISION_MANIFEST.json) · [Tables](../../../results/v36/precision/INDEX.json) · [Receipts](../../../results/v36/precision/RECEIPTS.json) · [Reproduction](REPRODUCTION.md) · [Family scope](SCOPE.md)
