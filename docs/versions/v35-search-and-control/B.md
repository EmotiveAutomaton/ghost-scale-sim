This is a demonstration in a made world, not evidence about people.

# V35 · B

## Can a learned preference move to the new source?

Both rules receive the same paid introductions and 8,192 training examples per seed. The role rule is given the remapping. The location rule keeps its original indices. The comparison tests using a given mapping. It cannot establish discovery of the roles.

Rows show free payoff after swapping positions. Brackets give 95% crossed bootstrap intervals over eight training seeds and eight blocks of 25 evaluation worlds. The last column compares using old history with choosing the archive after an independent redraw.

| Forced pairs | Forced cost | Role | Location | Paired gain | Redraw gain |
|---:|---:|---:|---:|---|---|
| 0 | 0.00 | 0.78075 | 0.74125 | 0.039500 [0.016250, 0.068000] | 0.000000 [0.000000, 0.000000] |
| 1 | 0.02 | 0.78160 | 0.74040 | 0.041200 [0.004090, 0.077300] | -0.008150 [-0.016100, -0.000900] |
| 4 | 0.08 | 0.78930 | 0.74770 | 0.041600 [0.013991, 0.068103] | -0.007950 [-0.026158, 0.008156] |
| 16 | 0.32 | 0.78830 | 0.75770 | 0.030600 [0.011799, 0.051757] | -0.011950 [-0.032201, 0.006600] |
| 64 | 1.28 | 0.78830 | 0.75770 | 0.030600 [0.012099, 0.050006] | -0.011950 [-0.032701, 0.007402] |

## What follows a reversal?

After 16 forced pairs and 32 voluntary trials, the following eight choices are free. Numbers are fractions using the previously optimal source. The final column gives the gate’s mean excess error over the change-point policy.

| Announcement | Learned gate, first eight | Change-point rule, first eight | Excess |
|---|---|---|---|
| reliable | 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000 | 0.470, 0.470, 0.470, 0.470, 0.470, 0.470, 0.470, 0.470 | -0.470000 [-0.540000, -0.400000] |
| silent | 1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000 | 0.470, 0.470, 0.470, 0.470, 0.470, 0.470, 0.470, 0.470 | 0.530000 [0.465000, 0.600000] |
| unreliable | 0.470, 0.470, 0.470, 0.470, 0.470, 0.470, 0.470, 0.470 | 0.470, 0.470, 0.470, 0.470, 0.470, 0.470, 0.470, 0.470 | 0.000000 [0.000000, 0.000000] |

A fixed-regime posterior can stick at zero after one disagreement. Choosing the archive can prevent later evidence about copying. Excess lag here need not imply caching. No forced act contributes to the free payoff. The .0077 one-trial disclosure value does not bound comparisons with an actively misdirected habit.

## Evidence

The original and replay matched byte for byte. Pilot outcomes are excluded. These comparisons carry no historical verdict or family-wide significance claim.

[Cells](../../../results/v35/B_CELLS.json) · [Checks](../../../results/v35/B_VALIDITY.json) · [Design](README.md)
