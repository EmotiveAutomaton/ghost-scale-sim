This is a demonstration in a made world, not evidence about people.

# V37 · Unit status

**23 December · Active.** The [follow-up queue](CONTINUATION.md) is registered, including the [ordered reserve](../../../results/v37/plans/CONTINUATION.json). [G](G.md) passed the independent check of all 8,960 reference and map panels. The [paired floor check](G_FLOOR.md) adds 200 exploratory panels. The original E audit confirmed the control miss. The [single repair](E_REPAIR.md) finished 320 excluded pilots and 190,800 primary panels. Two controls each had 198 of 200 estimates. The family closed as INSTRUMENT FAILED. The [power interruption](RECOVERY.md) did not change either design. All 506 saved E cell summaries matched. The [recovery audit](../../../results/v37/E_RECOVERY.json) checked 101,260 E panels through the interruption. The missing raw values in 13 batches were regenerated. They cannot be compared individually with the lost originals.

[Eight exact checks passed](EXACT.md). [Z](Z.md), [C](C.md) and [A1](A1.md) are filed. The C reference and 36-setting map cover 3,680 panels. A1's control passed with one call in 20. The predicted increase in savings was absent. The [D1 failure](D_REPAIR.md) precludes a joint Holm calculation. The [archive check](../../../results/v37/CHECKED_ARCHIVES.json) covers 520 original calibration pilots, C1 and all 2,600 A1 fit pairs. The first A1 registration stopped before any draw. Its corrected layout and the original remain separate.

The [first G1](G1_DIAGNOSIS.md) missed the node control with 21 lagged calls against a limit of 20 in 200. The [fresh repair pilots](../../../results/v37/Gpilot_REPAIR.json) passed. For true .25, the same-report mean was .25184 with standard error .00283 and coverage 40/40. The lagged mean was .25360 with standard error .00303 and coverage 39/40. The first excluded pair took 4.24 seconds including compilation. At that rate the projections were 339 seconds for all pilots, 3.77 hours for G1 and 31.64 hours for G2 if every map panel cost a full fit scaled by days. The pilots actually took 187 seconds. Half the map uses the simple fit alone. No time projection gates work.

26 of 32 registered units are filed. 5 closed as INSTRUMENT FAILED. D3 closed without a run because D1 missed its control. G2 precision is the remaining active reserve. The [continuation](CONTINUATION.md) binds the comparisons, the E repair and the nine reserve grids to 736,374 new random streams. The [operating notes](REPRODUCTION.md) distinguish admission, review and filing.

The [first E check](E_INITIAL.md) confirmed 28 incomplete control cells, all at 5,000 incidents. The original availability requirement stays in force. [Diagnosis and single repair](E_DIAGNOSIS.md). The A2 and A3 status write conflicts left [31](../../../results/v37/CONTINUATION_IO.json) and [236](../../../results/v37/A3_IO.json) verified pilot pairs intact. These counts enter their stage totals once. A2 missed the smooth tie at three of 12 prefixes. The [single repair](A2.md) cleared all 12 controls. The separate [orientation check](A3_ALIGNMENT.md) and [paired floor study](G_FLOOR.md) are exploratory.

Every row names one registered unit, its state and the next dependency or evidence. Running includes active construction. Blocked items retain their full counts.

|Unit|State|Evidence or owner and dependency|
|---|---|---|
|Z1|landed|[Z return](Z.md)|
|C0|landed|[Unit test passed](EXACT.md)|
|C1|landed|[Reference and independent audit](C1.md) · 800 panels · both false-call gates passed|
|C2|landed|[Grid](C.md) · all 2,880 panels and independent replay checks|
|C3|landed|[Ending rules](C.md) · classifications conditional on detection, with denominators|
|E0|landed|[Unit test passed](EXACT.md)|
|E1|INSTRUMENT FAILED|[Shift and power](E_REPAIR.md) · 954 shared settings on the single repair|
|E2|INSTRUMENT FAILED|[Fading and style](E_REPAIR.md) · 954 shared settings on the single repair|
|E3|INSTRUMENT FAILED|[Direct replies](E_REPAIR.md) · 954 shared settings on the single repair|
|G0|landed|[Unit test passed](EXACT.md)|
|G1|landed|[Reference](G.md) · 3,200 panels, all 12 checks passed on the single repair|
|G2|landed|[Map](G.md) · 5,760 panels, [archive check](../../../results/v37/G_REPAIR_AUDIT.json) and [aggregate rows](../../exchange/NS1/G/dec21a/01-bind/INDEX.md)|
|A0|landed|[Unit test passed](EXACT.md)|
|A1|landed|[Paired command sweep](A1.md) · 1,200 excluded pairs, 280 screens and 1,120 primaries|
|A2|landed|[Strangers](A2.md) · 12/12 original-grid ties on the one [repair](A2_DIAGNOSIS.md), 16/16 on the extra check|
|A3|landed|[Learning and reversal](A3.md) · [600 independent pair checks](../../../results/v37/A3_FOLLOW_AUDIT.json) · [A overview](A.md)|
|A4|landed|[Wide priors](A4.md) · recovery beyond 64 post-change decisions in all ten comparisons|
|F0|landed|[Unit test passed](EXACT.md)|
|F1|landed|[Break-even map](F.md) · 7,776 settings and 1,296 accuracy thresholds per delayed score|
|F2|landed|[Control counts](F.md) · 1,944 zero-regret and 243 perfect-reading checks passed|
|F3|landed|[One question](F.md) · all three scores by fee|
|H0|landed|[Unit test passed](EXACT.md)|
|H1|landed|[Shares](H_REPAIR.md) · [original control](H_DIAGNOSIS.md) retained|
|H2|landed|[Memory](H_REPAIR.md) · [original control](H_DIAGNOSIS.md) retained|
|H3|landed|[Common and opposite orders and the null](H_REPAIR.md) · [original control](H_DIAGNOSIS.md) retained|
|D0|landed|[Unit test passed](EXACT.md)|
|D1|INSTRUMENT FAILED|[No-switch and attended comparisons](D_REPAIR.md) · [original control](D_DIAGNOSIS.md) retained|
|D2|INSTRUMENT FAILED|[Oracle shares](D_REPAIR.md) · [original control](D_DIAGNOSIS.md) retained|
|D3|closed|[Closed by D1 failure](D_REPAIR.md)|
|B0|landed|[Unit test passed](EXACT.md)|
|B1|landed|[Conflict choices](B.md) · [no joint decision after D failure](D_REPAIR.md)|
|B2|landed|[Trial counts](B.md) · 3,600 independent agents with nested prefixes|

## Ordered reserve

The first column identifies the follow-up. The second gives its registered primary size and the third lists what must happen first. The reserve follows the main sequence. The total for F counts settings, each with 200 lives.

|Study|Size|Dependency|
|---|---:|---|
|A4 wide priors|32 fit rows|[Filed](A4.md) after A3|
|C2 fast restoration|2,880 panels|[Filed](C_SPEED.md) after A4|
|C2 slow restoration|2,880 panels|[Filed](C_SPEED.md) after the fast map|
|F1 renewed stress|7,776 settings|[Filed](F_RENEW.md) · all exact prices and break-even settings matched F|
|H1 with 48 users|1,000 panels|[Filed](H_48.md) · all five shares, zero memory|
|E2 mixed gaps|97,200 panels|Closed by the [failed E repair](E_REPAIR.md). No mixture admitted.|
|G2 correlated traits|5,760 panels|[Filed](G_TWO.md) · both estimators, including null and level-only counts|
|C2 precision|14,400 panels|[Filed](C_PRECISION.md) · 160 pilots excluded, all 144 primary cells independently reconstructed|
|G2 precision|14,400 panels|[80 excluded pilots](../../../results/v37/continuation/G100/pilot.json) verified, primary running|

## Readiness and timing

The [48-user reserve](H_48.md) took 1.362 seconds for the first pilot including compilation, projecting 272.3 seconds for the pilot grid. The first 20 primary panels took .102 seconds, projecting 5.1 seconds of batch time. Both include replay.

For the [D repair](D_REPAIR.md), the first stable panel took .126 seconds and the first reader pilot took .147 seconds, projecting 10.1 and 11.7 seconds respectively. The first screen fit took .243 seconds and the first primary fit took .974 seconds, projecting 1.9 and 31.2 seconds. These batch times include replay.

For the [H repair](H_REPAIR.md), the first pilot took 1.318 seconds with compilation and replay, projecting 1,634.8 seconds for the pilot grid. The first 20 primary panels took .097 seconds with replay, projecting 30.0 seconds of batch time.

The first F pair projected 829 seconds for the full grid at the pilot rate. The first primary setting projected 1,046 seconds of batch time. The first E repair pilot pair took .276 seconds, projecting 88 seconds for 320 pilots and 14.62 worker-hours for the primary grid. The first 20 primary pairs took 4.49 seconds, equivalent to 11.89 worker-hours across the grid at that rate. The sparse and dense fits need different amounts of computation. A2’s replacement first pair projected 192 seconds for 80 pilots. A3’s first pair projected 460 seconds for 400 pilots. Each primary uses 16 blocks per fit, compared to one in each pilot. The short first life in A3 makes the first primary pair an underestimate for longer lives.

An overnight gap in verification left ready work beside idle capacity. This was a queue fault. E finished at 03:07:28 Pacific on 22 December. Independent review started at 06:40:50, a gap of 3.39 worker-hours. G finished at 03:24:03 and its review began at 06:41:48, a gap of 3.30 worker-hours. These are parallel gaps, 6.69 worker-hours in all. They exclude the earlier power interruption and do not count as scientific CPU use. The review, construction, archive checks and handovers that followed are separate activities.

## Optional remaps

Only the public aggregate exchange leaves were checked. The engine reports the number of writers who reach a message threshold. The talk incident count and sequence length distribution are still missing. Sounding Line reports lag coefficients and their uncertainty, without the required between-person slope spread. Its prompted edits and owner totals do not give a per-editor distribution of callouts over 160 decisions. Those remaps stay conditional on comparable inputs. They do not delay the generated studies.
