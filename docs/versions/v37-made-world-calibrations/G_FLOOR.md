This is a demonstration in a made world, not evidence about people.

# G follow-up · What the measurement floor changes

**Exploratory method check.** With the same generated diaries and a level change alone, clipping negative readings to zero raised false slope calls from 8 to 131 in 200 panels. The floor added 129 calls and removed six. With nothing planted the net change was one call. These are fresh panels, separate from the [original comparison](G.md).

## What changed

A constant addition to one writer’s reports leaves a fitted slope with an intercept unchanged. Clipping breaks that identity. A higher starting level lets more of the same cue response appear above zero. In this simulation that can turn variation in starting level into apparent variation in the response to a cue.

Each row compares the same 200 panels before and after clipping. Within each panel the three rows share the same people, noise, cues and 2,000 whole-person resamples. Gained and lost count panels that switched their ruling. The slopes are the estimated change in the current cue coefficient per unit of **measured** trait. The last column gives the mean share of readings at the floor.

|What the trait changed|Calls before|Calls after|Gained|Lost|Slope before|Slope after|Change|At floor|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Nothing|8|9|5|4|−0.00017|−0.00152|−0.00136|77.48%|
|Level only|8|131|129|6|−0.00017|0.01969|0.01986|77.20%|
|Slope only|199|197|0|2|0.10435|0.03157|−0.07278|77.45%|

Both no-change counts were below the limit of 20. Before clipping, the no-change and level-only slopes agreed in every panel to numerical precision. In the slope-only world, clipping reduced the estimated size even though detection stayed high. The floor was sufficient to generate the false calls in this design. This check cannot assign a cause to any single call in the earlier sample or a human diary. It covers the first outcome, the current cue and the two-step reader only.

## Evidence

The [plan](G_FLOOR_PLAN.md) and [registration](../../../results/v37/plans/G_FLOOR.json) fixed 480 fresh streams. Each panel included 1,678 simulated writers at reliability .7. An average of 1,429.05 writers had sufficient within-writer variation. We checked the clipped values against the G generator, the slopes by a second calculation and the resampled slopes in [40 excluded pilots](../../../results/v37/G_FLOOR_PILOT.json). The [200 primary panels](../../../results/v37/G_FLOOR_PRIMARY.json) passed the null check. [Archive audit](../../../results/v37/G_FLOOR_FOLLOW_AUDIT.json) covers the 26 original and replay batches, their admissions, costs and the two tails of each interval.

The first excluded pair took 1.25 seconds, projecting 50.1 seconds for the pilots. The first primary pair took 1.42 seconds, projecting 283.6 seconds. Summed batch times were 30.9 and 78.4 seconds respectively. The worker used 75.406 CPU seconds for pairs, 8.109 for in-run checks and overhead and 1.781 for the independent audit.
