This is a demonstration in a made world, not evidence about people.

# Attention and earlier choices

**INSTRUMENT FAILED.** In the no-switch control on changed roles, the label-free reader saved 0.00965 nats per decision, exceeding the .005 limit. D3 and the joint Holm decision remain closed.

## D1 · Baseline and controls

The [original no-switch check](D_DIAGNOSIS.md) missed the margin on changed roles. The [single repair](CONTROL_REPAIRS.md) gave every reader the same symmetric starting counts, chosen on 40 stable panels per transfer. Another 40 panels per transfer set the reader weights. Every forecast uses only earlier choices. These are held-half log losses on the stable panels.

| Transfer | Initial count per move | Loss at one | Selected loss | Label-free cutoff |
|---|---:|---:|---:|---:|
|graph|0.25000|0.93661|0.91870|2.52057|
|roles|0.50000|1.22585|1.22404|2.63853|

Each saving is plain loss less reader loss in nats per choice. Increment is callout loss less combined loss. Intervals use 2,000 paired draws of the 16 fits and 16 held blocks. The no-switch check requires each mean saving against plain to be at most .005 on each transfer. The two other comparisons require a saving above .005 with a positive lower limit on both transfers.

| Generator | Reader | New graph, 95% | Changed roles, 95% |
|---|---|---|---|
|attended|callout|0.02907 [0.02426, 0.03399]|0.01188 [0.01041, 0.01326]|
|attended|combined|0.02907 [0.02426, 0.03399]|0.01379 [0.01180, 0.01579]|
|attended|label-free|0.29961 [0.28799, 0.31137]|0.13479 [0.12720, 0.14238]|
|attended|horizon|0.00000 [0.00000, 0.00000]|0.00226 [0.00077, 0.00382]|
|attended|increment|0.00000 [0.00000, 0.00000]|0.00192 [0.00042, 0.00344]|
|attended|oracle|0.09115 [0.08576, 0.09642]|0.04124 [0.03775, 0.04437]|
|horizon|callout|0.00000 [0.00000, 0.00000]|0.00000 [0.00000, 0.00000]|
|horizon|combined|0.00000 [0.00000, 0.00000]|-0.00004 [-0.00166, 0.00161]|
|horizon|label-free|0.40311 [0.39389, 0.41228]|0.25274 [0.24338, 0.26203]|
|horizon|horizon|0.00000 [0.00000, 0.00000]|-0.00004 [-0.00166, 0.00161]|
|horizon|increment|0.00000 [0.00000, 0.00000]|-0.00004 [-0.00166, 0.00161]|
|horizon|oracle|0.31051 [0.30312, 0.31765]|0.12161 [0.11408, 0.12899]|
|none|callout|0.00000 [0.00000, 0.00000]|0.00000 [0.00000, 0.00000]|
|none|combined|0.00000 [0.00000, 0.00000]|0.00000 [0.00000, 0.00000]|
|none|label-free|0.00000 [0.00000, 0.00000]|0.00965 [0.00788, 0.01152]|
|none|horizon|0.00000 [0.00000, 0.00000]|0.00000 [0.00000, 0.00000]|
|none|increment|0.00000 [0.00000, 0.00000]|0.00000 [0.00000, 0.00000]|
|none|oracle|0.00000 [0.00000, 0.00000]|0.00000 [0.00000, 0.00000]|

All ten no-switch comparisons are retained as diagnostics. The other counts and estimates have no qualified interpretation. D2 cannot establish an oracle share. The one repair is exhausted. The original A1 and B1 records keep their separate results.

## What follows from the build

Callouts increase the chance of attending in the attended generator. The horizon rival ignores them. These rules leave open how much of the forecast gain a reader can recover.

## Evidence and costs

The archive check compared each original with its replay and reconstructed the cell summaries. All comparisons are conditional on the [registered continuation](CONTINUATION.md). The CPU column includes replay. Audit time is separate.

| Evidence | Stage | Units | Worker CPU s | Overhead s | Audit CPU s |
|---|---|---:|---:|---:|---:|
|[Drepair](../../../results/v37/control-repairs/D/audit.json)|[cut](../../../results/v37/control-repairs/D/cut.json)|80|2.391|1.109|0.562|
|[Drepair](../../../results/v37/control-repairs/D/audit.json)|[pilot](../../../results/v37/control-repairs/D/pilot.json)|80|7.703|0.812|0.312|
|[Drepair](../../../results/v37/control-repairs/D/audit.json)|[screen](../../../results/v37/control-repairs/D/screen.json)|8|1.391|0.328|0.234|
|[Drepair](../../../results/v37/control-repairs/D/audit.json)|[primary](../../../results/v37/control-repairs/D/primary.json)|32|28.109|5.656|5.547|

Only generated aggregates enter the [exchange inventory](../../exchange/NS1/G/dec21a/01-bind/INDEX.md).
