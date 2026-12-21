This is a demonstration in a made world, not evidence about people.

# V37 · Exact checks and measured projections

The eight checks below test implementations. They establish no findings. [Machine record](../../../results/v37/EXACT.json) · [All 32 units](STATUS.md) · [Existing direction study](Z.md)

|Unit|Hand case or saved input|Required answer and replay|
|---|---|---|
|C0|Hit the third need by one, then the first by two.|On step two the first and third readings are 1.2 and 1.375 under own, 2 and .575 under crowd. Under fixed innovations the continuous and independent controls give 1.4 and 1 on step two. Passed.|
|E0|Balanced writers, with decrements of 1, .5 and .25.|Overall shift −7/12 words, early less late −.75, zero with no decrement. Passed.|
|G0|Positive diary with three trait levels and known current and earlier cue slopes.|Both estimators recover .25 and −.125. A floor observation at the threshold has probability .5. Passed.|
|A0|Five old rates, 80 stored fits, both transfers.|All 2,560 blocks matched the two saved model costs within 1e-10. The four messages belong to the two-bit encoder. [A0](../../../results/v37/A0.json) passed.|
|F0|Regret probability .5, loss 1, accuracy .8, immediate share .75, fee .1, no push-back.|For a route the three expected scores are .55, .75 and 4.5. For asking they are .9, .775 and 4.65. Passed.|
|H0|Orders 543 against 543, 534 and 345 with lexicographic ties.|Allocations 032, 130, 310 yield 18/18, 17/22, 19/23. Across all true and submitted orders the smallest true payoff is 13. Passed.|
|D0|Three decisions, a priority reversal, a callout on the second and horizon opportunity on the third.|After the second decision the attended habit is −.5, the horizon habit stays −1, and no change leaves it at −1. Passed.|
|B0|Given strength .6, conflicting learned strength .8 and scale .1.|Probabilities .11920, .99753 and .73106 for one layer, two stages and flat. Passed.|

## How much work do the maps imply?

On 40 excluded panels per term with a true increase of .25 and error-free traits, the same-report likelihood estimate averaged .24685 with standard error of the mean .00247. Its intervals covered .25 in 38 of 40. The lagged estimate averaged .24846 with standard error .00332 and coverage 40 of 40. Both [qualification checks](../../../results/v37/G_PILOTS.json) passed. These estimates qualify the implementation only.

The first C pair took 8.576 elapsed seconds and 8.406 CPU seconds, including its independent replay. Scaling by scored transitions and three frozen fits versus 16 pilot fits gives **1.37 worker-hours** for C2's 2,880 panels. The first G pair took 1.938 elapsed seconds and 1.828 CPU seconds. Scaling by diary length and pricing even simple-only panels at the full pair rate gives **14.47 worker-hours** for G2's 5,760 panels, of which 2,880 include the likelihood. The figures concern the main maps only. Setup, compilation, short-series overhead and the changing mix of fits make these extrapolations uncertain. They are neither limits nor end dates. The reserve retains its full counts.

The exact runner reads the original checks and the first excluded timings. No pilot score enters a comparison. The G likelihood uses seven quadrature nodes per random effect, known generating variance components and inverse marginal observed information. Its reference anchors give baseline latent intercepts −1.094 and −1.442. Pilot recovery and rival-world calls are separate gates.
