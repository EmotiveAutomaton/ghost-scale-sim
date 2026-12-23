This is a demonstration in a made world, not evidence about people.

# A2 · First smooth-control miss and one repair

**Hold the first run.** Both labels used the same continuous rule in the smooth world. Their estimated errors differed by more than .02 after two acts on a new graph, four after a role change and 16 on the graph. Nine of 12 absolute differences met the tolerance. Every interval included zero. The criterion still applies to the estimates. Here is private minus shared squared prediction error, with 95% crossed intervals.

|Acts seen|New graph|Changed roles|
|---:|---:|---:|
|1|0.00853 [−0.01811, 0.03432]|−0.01149 [−0.03946, 0.01454]|
|2|0.02765 [−0.01815, 0.07441]|−0.00688 [−0.05044, 0.03587]|
|4|0.01218 [−0.04007, 0.06981]|−0.02209 [−0.08487, 0.04129]|
|8|−0.00541 [−0.06028, 0.04450]|−0.01295 [−0.11053, 0.05717]|
|16|−0.02141 [−0.05143, 0.00964]|−0.00211 [−0.02806, 0.02348]|
|64|−0.00763 [−0.02044, 0.00375]|−0.00750 [−0.02003, 0.00480]|

[First registration](../../../results/v37/plans/CONTINUATION.json) · [Pilot](../../../results/v37/continuation/A2/pilot.json) · [Screen](../../../results/v37/continuation/A2/screen.json) · [Primary](../../../results/v37/continuation/A2/primary.json) · [Reconstruction](../../../results/v37/A2_FOLLOW_AUDIT.json)

All 80 pilot, eight screen and 32 primary fit pairs reproduced. The Windows [status conflict](CONTINUATION_IO.md) left the numerical evidence intact. The first run charged 175.9375 CPU seconds for the fits including replays, 4.234375 in stage overhead and 1.78125 in separate reconstruction. The 31 retained pilot pairs are included. The two arms first got within .02 of their own best errors at the final tested prefix in every setting. Preserve this boundary observation without interpreting a comparison from the failed control.

## Repair fixed before new pilots

The two control arms draw independent private angles from the same distribution. One population of angles per fit persists across the held blocks. A fit-specific imbalance can therefore persist even across many held decisions. Exchanging the labels must reverse a contrast. The original intervals and exact symmetry of the laws point to imprecision as a plausible cause. No individual discrepancy has been proved to be a sampling error.

Retain [the original design](A_FOLLOW_PLAN.md), full crossed counts, .02 bound on every control mean, independent draws in both control arms and all five command worlds. Change only the numerical averaging of the smooth comparison. At each actor draw 64 independent private angles **per arm** on the same external conditions, with each angle fixed over the life. Take the mean of their 64 errors before aggregating actors. The repeats integrate out the private angle, without multiplying the number of fits or blocks. Do not equate the two angles or exchange the two samples to force a tie. Check that a single replicate gives the original calculation, that switching the two labels reverses the sign and that a planted broken control fails. Keep 40 fresh excluded fits per transfer, then the screen and primary. Every address is fresh relative to the earlier plans. A second miss closes A2 as INSTRUMENT FAILED.

## Separate descriptive test of the prediction target

The first design changed the test decision along with training length. Multiples of eight predict at the start of a new physical block. Test all the same fitted rules on decision 65 alone. Use 0, 1, 2, 4, 8, 16, 32 and 64 examples. Zero means the prior prediction without fitted residuals. Only the first n decisions may supply the correction. Verify equality with the ordinary prediction at 64 and verify that later examples cannot influence an earlier fit. Predict that using a common target will change at least one first-near-best prefix on the six original lengths. Report both the matched six and the extended grid, including the prior. Show every mean, first prefix and paired contrast. The common-target reading is exploratory. It cannot rescue the registered gate. Require the same .02 tolerance at all eight smooth prefixes to interpret that additional reading. No further changes follow the results.
