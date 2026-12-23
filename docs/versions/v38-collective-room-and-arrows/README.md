This is a demonstration in a made world, not evidence about people.

# V38 · Collective room and arrows

[Packet](PACKET.md) · [Frozen design](DESIGN_CHECK.md) · [Unit status](STATUS.md) · [Run manifest](../../../results/v38/MANIFEST.json)

V38 is the successor to the [V37 continuation](../v37-made-world-calibrations/CONTINUATION.md). Registration reserves the roster. The start of the experiment is the separate T0 receipt. The status table distinguishes a queued launch, a running unit, a landed check and a dependency hold.

| Family | Question | Main units | Intended readers |
|---|---|---|---|
| P | Can static weights and directed updates be distinguished after choice and censoring? | P1 structural comparison, P2 schedules, P3 correlated noise | W16-PERSON and PersonProfile |
| M | What does a structured veto check add to trading cycles? | M1 room size, M2 disclosure memory, M3 public observability | W16-ROOM and TP249 |
| R | Where do the ballot, calm and lifetime scores disagree? | R1 repair policies, R2 crossover, R3 menu width | W16-REPAIR and TP247–248 |
| S | How do compression and interference affect control? | S1 shared templates, S2 surprise and search width | Both transfer readers |

## Order and admission

1. Wait outside the worker pool until V37 releases both slots. Check its identity, active processes, ready work, operator holds, terminal state and receipt hashes. Recheck under the existing owner lock.
2. Record T0. Replay P0, M0, R0 and S0. File the opening with one timed P1 and P2 excluded panel each. Each is reused as the first of its 40 pilots.
3. Run P1, M1, R1, S1, P2, P3, M2, M3, R2, R3 and S2. Each cell receives 40 excluded pilots before 200 primary panels. A stage cannot advance on process exit alone.
4. Run P-reserve-100, M-reserve-N8, R-reserve-stress-decay and S-reserve-from-scratch, in order. Missing external layout rows cannot delay these four.
5. Validate the closing exchange inventory and issue the dated theory return. Only then is the autonomous queue empty.

There are two below-normal CPU slots, one numerical thread each and no accelerator. Maintain 30 GiB free on both volumes with an additional write buffer. No date, elapsed duration or CPU budget cuts the roster. The first-panel extrapolations do not determine admission.

## Evidence and recovery

The [launcher](../../../runners/run_v38.py) supports `--status` and `--wait` through the repository interpreter and module `runners.run_v38`. Use the latter for a checked restart only after inspecting the current processes and heartbeat. One private waiter lock prevents duplicates. A missing process alone cannot release V37. Never clear a predecessor lock or edit its receipts.

The [implementation](../../../ghostscale/validation/soundingline/v38/) freezes both attempts before sampling. The supervisor sends alternating cells of one stage to the two slots. Each writes disjoint receipts and a private heartbeat. A fresh pass reopens original and replay evidence, verifies the contributing units and recomputes each cell. Incomplete attempts stay in place. An integrity fault is held for diagnosis. A missed scientific prediction remains a result.

The first NS1.2 inventory at `docs/exchange/NS1/G/dec22a/01-bind` grows with verified aggregates. The opening carries exact checks and timing only. `02-close` is reserved for terminal coverage. Each family page, the cell aggregates, both leaves and the closing return are generated locally. The leaves carry no individual histories. The generated results do not settle the empirical questions of either recipient.
