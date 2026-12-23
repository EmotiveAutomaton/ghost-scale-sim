This is a demonstration in a made world, not evidence about people.

# Shared games and random labels

**DESCRIPTIVE ONLY.** Reassigning balanced labels on the same 24-user games gave 12 false calls in 200 truthful panels. The independent group bootstrap gave 17 on those same panels.

## H3 · Random labels

The [original check](H_DIAGNOSIS.md) had 25 calls in 200. The [one repair](CONTROL_REPAIRS.md) holds every payoff and pairing fixed and reassigns twelve labels 2,000 times per panel. Of 40 excluded null pilots, the new and original tests called 3 and 3. The primary limit is 20 of 200. The earlier 25 calls came from different panels. Only the two calculations on the same fresh panels isolate the effect of changing the interval.

## Shares and memory

Each setting uses 200 panels of 200 rounds after 40 excluded pilots. A mediating assistant submits the true ranking. A partisan uses the most profitable ranking against past submissions. M and P give points per user per round. The two shortfall rates count individual scores below 18. Joint gives total points per pair. Temptation compares partisan points against a mediator with mediator points in mediator pairs. Missing comparisons have a dash.

| Orders | M share | Memory | M | P | M short | P short | Joint | Temptation | M less P, 95% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
|random|0|0|—|19.74848|—|0.11840|39.49695|—|—|
|random|0|1|—|19.75275|—|0.11590|39.50550|—|—|
|random|0|5|—|19.76506|—|0.11618|39.53011|—|—|
|random|0|20|—|19.75541|—|0.11654|39.51083|—|—|
|random|0.25|0|19.80575|19.78029|0.08534|0.11320|39.57330|-0.02418|[0.00345, 0.04839]|
|random|0.25|1|19.76230|19.75538|0.08405|0.11475|39.51423|-0.08867|[-0.01543, 0.02940]|
|random|0.25|5|19.69272|19.72827|0.07741|0.11070|39.43876|-0.18499|[-0.05852, -0.01286]|
|random|0.25|20|19.54950|19.68247|0.07308|0.10788|39.29845|-0.36046|[-0.15563, -0.11030]|
|random|0.5|0|19.81424|19.78284|0.08392|0.11422|39.59708|-0.03817|[0.01091, 0.05062]|
|random|0.5|1|19.79095|19.75016|0.08528|0.11309|39.54111|-0.09440|[0.02205, 0.05970]|
|random|0.5|5|19.71113|19.68715|0.08121|0.10641|39.39829|-0.18763|[0.00430, 0.04254]|
|random|0.5|20|19.62435|19.58168|0.07616|0.10228|39.20603|-0.38201|[0.02452, 0.06018]|
|random|0.75|0|19.81747|19.79614|0.08525|0.11293|39.62427|-0.02009|[0.00032, 0.04078]|
|random|0.75|1|19.81255|19.75813|0.08360|0.10813|39.59789|-0.06876|[0.03378, 0.07621]|
|random|0.75|5|19.77250|19.62525|0.08184|0.10454|39.47137|-0.23477|[0.12481, 0.16928]|
|random|0.75|20|19.72686|19.46862|0.07880|0.09157|39.32460|-0.42015|[0.23205, 0.28361]|
|random|1|0|19.83006|—|0.08272|—|39.66012|—|—|
|random|1|1|19.83315|—|0.08365|—|39.66630|—|—|
|random|1|5|19.83492|—|0.08194|—|39.66983|—|—|
|random|1|20|19.83189|—|0.08362|—|39.66378|—|—|
|common|0|0|—|18.00000|—|0.00576|36.00000|—|—|
|common|0.25|0|18.00772|17.99743|0.00223|0.00483|36.00000|-0.00988|[0.00943, 0.01123]|
|common|0.5|0|18.00516|17.99484|0.00175|0.00439|36.00000|-0.00990|[0.00958, 0.01108]|
|common|0.75|0|18.00262|17.99214|0.00084|0.00386|36.00000|-0.01001|[0.00975, 0.01123]|
|common|1|0|18.00000|—|0.00000|—|36.00000|—|—|
|opposite|0|0|—|20.47780|—|0.12855|40.95560|—|—|
|opposite|0.25|0|19.46285|21.48712|0.00163|0.00548|41.96210|1.96559|[-2.03532, -2.01436]|
|opposite|0.5|0|19.97001|22.02898|0.00006|0.00015|41.99898|1.97835|[-2.07373, -2.04444]|
|opposite|0.75|0|20.48566|22.54292|0.00000|0.00001|41.99994|1.98021|[-2.07508, -2.04118]|
|opposite|1|0|21.00000|—|0.00000|—|42.00000|—|—|

## First tested share within the margin

The lower limit of 2,000 whole-panel draws must exceed minus 2% of partisan points. The endpoints cannot supply a comparison. A dash means no tested share qualified.

| Remembered rounds | Share |
|---:|---:|
|0|0.25000|
|1|0.25000|
|5|0.25000|
|20|0.25000|

## What follows from the build

With a common order every split gives 36 points jointly. Disclosure and refusal use the chosen rules. They determine who can decline a round without fixing the observed gaps.

## Evidence and costs

The archive check compared each original with its replay and reconstructed the cell summaries. All comparisons are conditional on the [registered continuation](CONTINUATION.md). The CPU column includes replay. Audit time is separate.

| Evidence | Stage | Units | Worker CPU s | Overhead s | Audit CPU s |
|---|---|---:|---:|---:|---:|
|[Hrepair](../../../results/v37/control-repairs/H/audit.json)|[pilot](../../../results/v37/control-repairs/H/pilot.json)|1240|3.562|0.875|0.781|
|[Hrepair](../../../results/v37/control-repairs/H/audit.json)|[primary](../../../results/v37/control-repairs/H/primary.json)|6200|12.328|3.578|2.484|

Only generated aggregates enter the [exchange inventory](../../exchange/NS1/G/dec21a/01-bind/INDEX.md).
