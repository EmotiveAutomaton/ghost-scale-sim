This is a demonstration in a made world, not evidence about people.

# A3 follow-up · Does it matter which way the sectors point?

**Exploratory method check.** Matching the learner’s sectors to the command directions increased mean seed savings by .0139 per decision on a new graph and .0138 after a role change. Both point estimates fell below the packet’s .02 cost margin. The paired intervals excluded zero but included .02. The seed also helped in the smooth world, where no command dictionary exists.

## The paired comparison

The learner and its seed turned together through 45 degrees. In the four-command world, the target directions turned independently. This gives two matches and two mismatches. The alignment row subtracts the average saving in the two mismatches from the average saving in the two matches. The smooth row subtracts saving with the original learner from saving with the rotated learner. Each estimate uses 2,000 paired crossed draws over the fits and held blocks. Brackets show central 95% intervals.

|Change in savings|New graph|Changed roles|
|---|---:|---:|
|Alignment|0.0139 [0.0025, 0.0256]|0.0138 [0.0014, 0.0261]|
|Smooth rotation|0.0012 [−0.0190, 0.0231]|−0.0119 [−0.0367, 0.0103]|

The positive average did not hold in every orientation. After a role change, when the target itself was turned 45 degrees, the matched reader saved .1461 and the mismatched reader saved .1490. The smooth comparison ranged from .1642 to .1781 in absolute savings, much larger than the orientation contrast. A useful prior in this learner therefore has limited value for identifying discrete targets. The experiment changes the cue sectors and initial directions together. It does not separate their effects or remove the physical price of moving in different directions.

## All six settings on each transfer

Each cost triple gives physical cost, sensing and target error per decision. Saving is cold minus seeded total cost. Each actor lived for 32 decisions without reversal. The twelve arms within each block used the same external inputs and feedback errors.

|Transfer|Target|Learner|Cold components|Seeded components|Saving|
|---|---|---:|---|---|---:|
|graph|smooth|0°|1.2517, 0.0125, 0.6182|1.1348, 0.0125, 0.5582|0.1769 [0.1575, 0.1937]|
|graph|smooth|45°|1.2305, 0.0125, 0.6198|1.1240, 0.0125, 0.5482|0.1781 [0.1640, 0.1936]|
|graph|0°|0°|1.2798, 0.0125, 0.6735|1.1357, 0.0125, 0.6067|0.2109 [0.1923, 0.2294]|
|graph|0°|45°|1.2699, 0.0125, 0.7008|1.1204, 0.0125, 0.6520|0.1983 [0.1809, 0.2164]|
|graph|45°|0°|1.2739, 0.0125, 0.6589|1.1316, 0.0125, 0.6429|0.1582 [0.1371, 0.1792]|
|graph|45°|45°|1.2441, 0.0125, 0.6402|1.1220, 0.0125, 0.5890|0.1734 [0.1585, 0.1878]|
|roles|smooth|0°|1.2997, 0.0125, 0.6148|1.1841, 0.0125, 0.5543|0.1761 [0.1582, 0.1958]|
|roles|smooth|45°|1.2608, 0.0125, 0.6148|1.1617, 0.0125, 0.5498|0.1642 [0.1501, 0.1787]|
|roles|0°|0°|1.3239, 0.0125, 0.6708|1.1839, 0.0125, 0.6056|0.2051 [0.1861, 0.2266]|
|roles|0°|45°|1.2914, 0.0125, 0.6991|1.1599, 0.0125, 0.6558|0.1747 [0.1545, 0.1936]|
|roles|45°|0°|1.3083, 0.0125, 0.6562|1.1773, 0.0125, 0.6383|0.1490 [0.1318, 0.1674]|
|roles|45°|45°|1.2631, 0.0125, 0.6308|1.1596, 0.0125, 0.5882|0.1461 [0.1290, 0.1634]|

## Verification

[Original comparison](A3.md) · [Follow-up plan](A3_ALIGNMENT_PLAN.md) · [Registration](../../../results/v37/plans/A3_ALIGNMENT.json) · [Archive check](../../../results/v37/A3_ALIGNMENT_AUDIT.json)

The 80 excluded pilots reproduced the original unrotated costs and decision paths. The screen did not choose settings. Each transfer used 16 primary fits by 16 blocks of 50 worlds. Replays matched. The independent check reconstructed costs from decision paths, then compared assignment contrasts and crossed intervals with the component calculation. The first pair in each stage gave the timing projection. Batch time excludes queue checks. CPU includes replay and stage overhead.

|Stage|Pairs|First seconds|Projected seconds|Batch seconds|CPU seconds|
|---|---:|---:|---:|---:|---:|
|[pilot](../../../results/v37/A3_ALIGNMENT_PILOT.json)|80|0.25|19.94|22.61|28.359|
|[screen](../../../results/v37/A3_ALIGNMENT_SCREEN.json)|8|0.47|3.75|4.03|5.203|
|[primary](../../../results/v37/A3_ALIGNMENT_PRIMARY.json)|32|2.24|71.60|61.23|58.438|

The separate reconstruction used 1.219 CPU seconds.
