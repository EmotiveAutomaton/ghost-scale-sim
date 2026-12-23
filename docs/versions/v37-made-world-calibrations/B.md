This is a demonstration in a made world, not evidence about people.

# Choice rules on conflict trials

**DESCRIPTIVE ONLY.** At choice noise .25 both transfers first reached 160 correct selections in 200 agents at 16 trials for the one-layer generator and one trial for the two-stage generator.

## B1 · Paired savings in nats per decision

For each structured world a positive value favors its own model. On flat choices a positive value favors one layer. Intervals use paired draws of fits and blocks. The four structured comparisons clear .005 separately. The joint Holm decision still requires a qualified D1.

| World | Graph | Roles |
|---|---:|---:|
|one|0.08315 [0.07948, 0.08659]|0.08771 [0.08487, 0.09066]|
|two|0.20677 [0.20229, 0.21086]|0.20434 [0.19917, 0.20897]|
|flat|-0.00962 [-0.01117, -0.00805]|-0.00739 [-0.00909, -0.00568]|

## B2 · How much history was needed?

Each triple gives one-layer selections, two-stage selections and exact ties out of 200. Flat has no correct label. Prefixes share the same agents.

|World|Transfer|Noise|First|1|2|4|8|16|32|64|128|256|
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|one|graph|0.1|1|172/28/0|174/26/0|172/28/0|183/17/0|192/8/0|198/2/0|200/0/0|200/0/0|200/0/0|
|one|graph|0.25|16|140/60/0|143/57/0|148/52/0|156/44/0|175/25/0|184/16/0|189/11/0|199/1/0|200/0/0|
|one|graph|0.5|64|115/85/0|118/82/0|130/70/0|133/67/0|140/60/0|149/51/0|170/30/0|188/12/0|193/7/0|
|two|graph|0.1|1|7/193/0|9/191/0|11/189/0|10/190/0|2/198/0|0/200/0|0/200/0|0/200/0|0/200/0|
|two|graph|0.25|1|22/178/0|37/163/0|49/151/0|30/170/0|20/180/0|6/194/0|0/200/0|0/200/0|0/200/0|
|two|graph|0.5|16|61/139/0|68/132/0|66/134/0|63/137/0|39/161/0|21/179/0|10/190/0|2/198/0|0/200/0|
|flat|graph|0.1|—|86/114/0|92/108/0|87/113/0|76/124/0|72/128/0|67/133/0|37/163/0|25/175/0|7/193/0|
|flat|graph|0.25|—|92/108/0|106/94/0|101/99/0|101/99/0|100/100/0|99/101/0|91/109/0|69/131/0|52/148/0|
|flat|graph|0.5|—|92/108/0|95/105/0|90/110/0|88/112/0|93/107/0|95/105/0|85/115/0|85/115/0|74/126/0|
|one|roles|0.1|1|163/37/0|149/51/0|159/41/0|166/34/0|184/16/0|196/4/0|200/0/0|200/0/0|200/0/0|
|one|roles|0.25|16|141/59/0|150/50/0|144/56/0|151/49/0|168/32/0|180/20/0|197/3/0|199/1/0|199/1/0|
|one|roles|0.5|64|118/82/0|114/86/0|112/88/0|125/75/0|137/63/0|156/44/0|172/28/0|186/14/0|193/7/0|
|two|roles|0.1|1|5/195/0|10/190/0|16/184/0|11/189/0|4/196/0|0/200/0|0/200/0|0/200/0|0/200/0|
|two|roles|0.25|1|20/180/0|36/164/0|44/156/0|43/157/0|23/177/0|4/196/0|2/198/0|0/200/0|0/200/0|
|two|roles|0.5|16|56/144/0|63/137/0|64/136/0|57/143/0|35/165/0|18/182/0|8/192/0|1/199/0|0/200/0|
|flat|roles|0.1|—|107/93/0|100/100/0|97/103/0|85/115/0|77/123/0|72/128/0|47/153/0|24/176/0|14/186/0|
|flat|roles|0.25|—|110/90/0|106/94/0|111/89/0|109/91/0|97/103/0|86/114/0|64/136/0|61/139/0|39/161/0|
|flat|roles|0.5|—|95/105/0|101/99/0|106/94/0|106/94/0|98/102/0|102/98/0|84/116/0|81/119/0|76/124/0|

## What follows from the build

Both fits have one free inverse noise parameter. Flat choices use a different continuous law. The direction of their error shows which approximation worked better here. No flat trial supplies evidence for a true layer count.

## Evidence and costs

The archive check compared each original with its replay and reconstructed the cell summaries. All comparisons are conditional on the [registered continuation](CONTINUATION.md). The CPU column includes replay. Audit time is separate.

| Evidence | Stage | Units | Worker CPU s | Overhead s | Audit CPU s |
|---|---|---:|---:|---:|---:|
|[B](../../../results/v37/B_FOLLOW_AUDIT.json)|[pilot](../../../results/v37/continuation/B/pilot.json)|80|5.469|1.469|0.469|
|[B](../../../results/v37/B_FOLLOW_AUDIT.json)|[screen](../../../results/v37/continuation/B/screen.json)|8|1.516|0.109|0.047|
|[B](../../../results/v37/B_FOLLOW_AUDIT.json)|[primary](../../../results/v37/continuation/B/primary.json)|32|26.047|1.031|0.594|
|[B2](../../../results/v37/B2_FOLLOW_AUDIT.json)|[pilot](../../../results/v37/continuation/B2/pilot.json)|720|11.656|0.781|0.219|
|[B2](../../../results/v37/B2_FOLLOW_AUDIT.json)|[primary](../../../results/v37/continuation/B2/primary.json)|3600|57.797|3.172|1.250|

Only generated aggregates enter the [exchange inventory](../../exchange/NS1/G/dec21a/01-bind/INDEX.md).
