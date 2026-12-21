This is a demonstration in a made world, not evidence about people.

# V37 · Unit status

[All eight checks passed](EXACT.md). Z is filed. [E’s 280 excluded pairs](../../../results/v37/E_PILOTS.json) and [G’s 80 excluded pairs](../../../results/v37/G_PILOTS.json) passed the archive audit. C is fitting excluded panels. Initial map forecasts are 1.37 worker-hours for C2 and 14.47 for G2. No CPU or elapsed-time limit applies.

Every row names one registered unit, its state and the next dependency or evidence. Running includes active construction. Blocked items retain their full counts.

|Unit|State|Evidence or owner and dependency|
|---|---|---|
|Z1|landed|[Z return](Z.md)|
|C0|landed|[Unit test passed](EXACT.md)|
|C1|running|Ghost · excluded model qualification|
|C2|blocked|Ghost · C1 and dependencies|
|C3|blocked|Ghost · C1 and dependencies|
|E0|landed|[Unit test passed](EXACT.md)|
|E1|running|Ghost · pilot audit passed, preparing primary admission|
|E2|blocked|Ghost · E1 and dependencies|
|E3|blocked|Ghost · E1 and dependencies|
|G0|landed|[Unit test passed](EXACT.md)|
|G1|running|Ghost · pilot audit passed, preparing primary admission|
|G2|blocked|Ghost · G1 and dependencies|
|A0|landed|[Unit test passed](EXACT.md)|
|A1|blocked|Ghost · full implementation and pilot verification after reference admissions|
|A2|blocked|Ghost · A1 and dependencies|
|A3|blocked|Ghost · A1 and dependencies|
|A4|blocked|Ghost · ordered reserve|
|F0|landed|[Unit test passed](EXACT.md)|
|F1|blocked|Ghost · full implementation and pilot verification after reference admissions|
|F2|blocked|Ghost · F1 and dependencies|
|F3|blocked|Ghost · F1 and dependencies|
|H0|landed|[Unit test passed](EXACT.md)|
|H1|blocked|Ghost · full implementation and pilot verification after reference admissions|
|H2|blocked|Ghost · H1 and dependencies|
|H3|blocked|Ghost · H1 and dependencies|
|D0|landed|[Unit test passed](EXACT.md)|
|D1|blocked|Ghost · full implementation and pilot verification after reference admissions|
|D2|blocked|Ghost · D1 and dependencies|
|D3|blocked|Ghost · D1 and dependencies|
|B0|landed|[Unit test passed](EXACT.md)|
|B1|blocked|Ghost · full implementation and pilot verification after reference admissions|
|B2|blocked|Ghost · B1 and dependencies|

Reserve order follows section 5, starting with A4 and ending with fresh 100-panel C2 and G2 maps. External remaps await the engine’s incident and sequence counts or Sounding Line’s ARROW and CALLOUT rows. None delays the generated grids.
