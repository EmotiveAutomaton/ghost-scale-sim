This is a demonstration in a made world, not evidence about people.

# V37 · Unit status

On 21 December after the [power interruption](RECOVERY.md), 13 units had landed, four were running across two workers and 15 awaited admission or a dependency. All 506 saved E cell summaries matched. The [recovery audit](../../../results/v37/E_RECOVERY.json) checked 101,260 E panels through the interruption. The missing raw values in 13 batches were regenerated. They cannot be compared individually with the lost originals.

[Eight exact checks passed](EXACT.md). [Z](Z.md), [C](C.md) and [A1](A1.md) are filed. The C reference and 36-setting map cover 3,680 panels. A1's control passed with one call in 20. The predicted increase in savings was absent. D1 and B1 are needed for the joint Holm calculation. The [archive check](../../../results/v37/CHECKED_ARCHIVES.json) covers 520 original calibration pilots, C1 and all 2,600 A1 fit pairs. The first A1 registration stopped before any draw. Its corrected layout and the original remain separate.

The [first G1](G1_DIAGNOSIS.md) missed the node control with 21 lagged calls against a limit of 20 in 200. The [fresh repair pilots](../../../results/v37/Gpilot_REPAIR.json) passed. For true .25, the same-report mean was .25184 with standard error .00283 and coverage 40/40. The lagged mean was .25360 with standard error .00303 and coverage 39/40. The first excluded pair took 4.24 seconds including compilation. At that rate the projections were 339 seconds for all pilots, 3.77 hours for G1 and 31.64 hours for G2 if every map panel cost a full fit scaled by days. The pilots actually took 187 seconds. Half the map uses the simple fit alone. No time projection gates work.

The [status and reproduction notes](REPRODUCTION.md) distinguish frozen runs from fixture tests. The remaining A, F, H, D and B modules have passed targeted examples. They still need production integration, registration, pilot qualification, replay, verification and returns. A4 retains first position in the reserve.

Every row names one registered unit, its state and the next dependency or evidence. Running includes active construction. Blocked items retain their full counts.

|Unit|State|Evidence or owner and dependency|
|---|---|---|
|Z1|landed|[Z return](Z.md)|
|C0|landed|[Unit test passed](EXACT.md)|
|C1|landed|[Reference and independent audit](C1.md) · 800 panels · both false-call gates passed|
|C2|landed|[Grid](C.md) · all 2,880 panels and independent replay checks|
|C3|landed|[Ending rules](C.md) · classifications conditional on detection, with denominators|
|E0|landed|[Unit test passed](EXACT.md)|
|E1|running|[Shared E grid](../../../results/v37/plans/E.json) · 190,800 panels across the three questions|
|E2|running|[Shared E grid](../../../results/v37/plans/E.json) · 190,800 panels across the three questions|
|E3|running|[Shared E grid](../../../results/v37/plans/E.json) · 190,800 panels across the three questions|
|G0|landed|[Unit test passed](EXACT.md)|
|G1|running|[One repair](../../../results/v37/plans/G_REPAIR.json) · 3,200 new reference panels after fresh qualification|
|G2|blocked|Ghost · 5,760 fresh panels require the repaired G1 gate. The original map stays sealed.|
|A0|landed|[Unit test passed](EXACT.md)|
|A1|landed|[Paired command sweep](A1.md) · 1,200 excluded pairs, 280 screens and 1,120 primaries|
|A2|blocked|Ghost · [stranger protocol](A_FOLLOW_PLAN.md) · A1 checked, awaits worker integration, registration and pilots|
|A3|blocked|Ghost · [learning protocol](A_FOLLOW_PLAN.md) · A1 checked, awaits worker integration, registration and pilots|
|A4|blocked|Ghost · [wide priors](A_FOLLOW_PLAN.md) · first in the ordered reserve|
|F0|landed|[Unit test passed](EXACT.md)|
|F1|blocked|Ghost · [score rules and controls](F_PLAN.md) implemented · admission and pilots follow A|
|F2|blocked|Ghost · F1 and dependencies|
|F3|blocked|Ghost · F1 and dependencies|
|H0|landed|[Unit test passed](EXACT.md)|
|H1|blocked|Ghost · [bargaining rules](H_PLAN.md) implemented · admission and pilots follow F|
|H2|blocked|Ghost · H1 and dependencies|
|H3|blocked|Ghost · H1 and dependencies|
|D0|landed|[Unit test passed](EXACT.md)|
|D1|blocked|Ghost · [reader design](D_PLAN.md) · full admission and pilots follow H|
|D2|blocked|Ghost · D1 and dependencies|
|D3|blocked|Ghost · D1 and dependencies|
|B0|landed|[Unit test passed](EXACT.md)|
|B1|blocked|Ghost · [conflict design](B_PLAN.md) · full admission and pilots follow D|
|B2|blocked|Ghost · B1 and dependencies|

Reserve order follows section 5, starting with A4 and ending with fresh 100-panel C2 and G2 maps. External remaps await the engine’s incident and sequence counts or Sounding Line’s ARROW and CALLOUT rows. None delays the generated grids.
