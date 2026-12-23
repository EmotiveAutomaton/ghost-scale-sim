This is a demonstration in a made world, not evidence about people.

# Fast and slow restoration

**DESCRIPTIVE ONLY.** Across the 36 settings, the reader detected modes in 610 of 1,440 planted panels at restoration .5 and 1,249 of 1,440 at restoration .05.

## What follows from the build

Restoration changes the duration of the planted mode. Slow restoration can also accumulate unmet needs. The difference cannot be attributed to duration alone. Smooth and empty rivals remain separate. These panels are independent of the original speed and the precision map.

## Restoration 0.5 per step

Each column counts detections among 20 panels. See the linked primary tables for conditional handover, entry entropy and fragile-stay means and their denominators.

| Noise | Spacing | Readings | Own | Crowd | Smooth | None |
|---:|---:|---:|---:|---:|---:|---:|
|0.5|1|20|20|20|0|0|
|0.5|1|40|20|20|0|0|
|0.5|1|80|20|20|0|0|
|0.5|1|200|20|20|0|0|
|0.5|10|20|13|15|0|0|
|0.5|10|40|17|20|0|0|
|0.5|10|80|20|20|0|0|
|0.5|10|200|20|20|0|0|
|0.5|40|20|0|4|0|0|
|0.5|40|40|2|3|0|0|
|0.5|40|80|0|1|0|0|
|0.5|40|200|0|0|0|0|
|1|1|20|19|20|0|0|
|1|1|40|20|20|0|0|
|1|1|80|20|20|0|0|
|1|1|200|20|20|0|0|
|1|10|20|2|8|0|0|
|1|10|40|15|17|0|0|
|1|10|80|20|20|0|0|
|1|10|200|20|20|0|0|
|1|40|20|0|2|0|0|
|1|40|40|4|3|0|0|
|1|40|80|2|2|0|0|
|1|40|200|0|0|0|0|
|2|1|20|0|0|0|0|
|2|1|40|0|0|0|0|
|2|1|80|0|0|0|0|
|2|1|200|0|0|0|0|
|2|10|20|1|0|0|0|
|2|10|40|0|0|0|0|
|2|10|80|0|0|0|0|
|2|10|200|0|0|0|0|
|2|40|20|0|0|0|0|
|2|40|40|0|0|0|0|
|2|40|80|0|0|0|0|
|2|40|200|0|0|0|0|

## Restoration 0.05 per step

Each column counts detections among 20 panels. See the linked primary tables for conditional handover, entry entropy and fragile-stay means and their denominators.

| Noise | Spacing | Readings | Own | Crowd | Smooth | None |
|---:|---:|---:|---:|---:|---:|---:|
|0.5|1|20|4|19|0|0|
|0.5|1|40|7|19|0|0|
|0.5|1|80|18|20|0|0|
|0.5|1|200|20|20|0|0|
|0.5|10|20|20|20|0|0|
|0.5|10|40|20|20|0|0|
|0.5|10|80|20|20|0|0|
|0.5|10|200|20|20|0|0|
|0.5|40|20|17|20|0|0|
|0.5|40|40|20|20|0|0|
|0.5|40|80|20|20|0|0|
|0.5|40|200|20|20|0|0|
|1|1|20|19|19|0|0|
|1|1|40|20|20|0|0|
|1|1|80|20|19|0|0|
|1|1|200|20|20|0|0|
|1|10|20|7|8|0|0|
|1|10|40|18|17|0|0|
|1|10|80|19|19|0|0|
|1|10|200|5|19|0|0|
|1|40|20|4|9|0|0|
|1|40|40|20|15|0|0|
|1|40|80|10|20|0|0|
|1|40|200|4|20|0|0|
|2|1|20|20|20|0|0|
|2|1|40|20|20|0|0|
|2|1|80|20|20|0|0|
|2|1|200|20|20|0|0|
|2|10|20|20|20|0|0|
|2|10|40|20|20|0|0|
|2|10|80|20|20|0|0|
|2|10|200|20|20|0|0|
|2|40|20|17|5|0|0|
|2|40|40|20|13|0|0|
|2|40|80|20|20|0|0|
|2|40|200|0|19|0|0|


## Evidence and costs

The archive check compared each original with its replay and reconstructed the cell summaries. All comparisons are conditional on the [registered continuation](CONTINUATION.md). The CPU column includes replay. Audit time is separate.

| Evidence | Stage | Units | Worker CPU s | Overhead s | Audit CPU s |
|---|---|---:|---:|---:|---:|
|[Cfast](../../../results/v37/Cfast_FOLLOW_AUDIT.json)|[moments](../../../results/v37/continuation/Cfast/moments.json)|40|1.594|0.188|0.078|
|[Cfast](../../../results/v37/Cfast_FOLLOW_AUDIT.json)|[pilot](../../../results/v37/continuation/Cfast/pilot.json)|160|123.891|1.562|1.297|
|[Cfast](../../../results/v37/Cfast_FOLLOW_AUDIT.json)|[primary](../../../results/v37/continuation/Cfast/primary.json)|2880|2740.875|28.234|21.969|
|[Cslow](../../../results/v37/Cslow_FOLLOW_AUDIT.json)|[moments](../../../results/v37/continuation/Cslow/moments.json)|40|1.531|0.234|0.031|
|[Cslow](../../../results/v37/Cslow_FOLLOW_AUDIT.json)|[pilot](../../../results/v37/continuation/Cslow/pilot.json)|160|120.906|1.734|1.234|
|[Cslow](../../../results/v37/Cslow_FOLLOW_AUDIT.json)|[primary](../../../results/v37/continuation/Cslow/primary.json)|2880|2827.656|28.562|21.828|

Only generated aggregates enter the [exchange inventory](../../exchange/NS1/G/dec21a/01-bind/INDEX.md).
