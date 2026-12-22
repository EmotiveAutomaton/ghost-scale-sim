This is a demonstration in a made world, not evidence about people.

# V37 · Power interruption on 21 December 2026

**Recovery verified through 101,260 E panels.** This is a checkpoint during a 190,800-panel run. The [recovery receipt](../../../results/v37/E_RECOVERY.json) covers 5,063 original and replay pairs. There is one accepted result for each panel through the interruption. All 506 complete cell summaries from before the outage agree byte for byte. The raw bytes of the damaged groups could not be recovered.

## What survived

The last published worker checkpoint counted 101,220 panels. A pending status write at 21:31:36 UTC counted 101,240. The last intact evidence ended at 100,980. The next 13 groups of 20 had empty files. In one further group an empty identity file was the only evidence of a start. The retained inventory contains 52 empty files across these 14 attempts. Power loss is consistent with this pattern. The inventory cannot establish when each write reached durable storage.

The ledger and evidence were preserved before resuming. Thirteen empty completion markers were renamed in their original attempts so the normal resume logic could distinguish them from valid receipts. The other files remain in place. Each affected group was regenerated in a separate attempt with the existing source, registration and random streams. The interruption did not create a new replication or change a sample size.

|E panels, counted once|Count|Comparison available|
|---|---:|---|
|Original evidence retained|100,980|Original and replay hashes, lease, indices and decisions|
|Regenerated within complete cells|220|New replay and original cell counts|
|Regenerated in the last incomplete cell|40|New replay only, no original cell total|
|First interrupted batch completed|20|New replay only, no previous completion|
|Verified prefix|101,260|5,063 groups of 20|

[The independent check](../../../runners/check_v37_recovery.py) verified both copies of the registration and seed ledger, the archived attempt inventory, one matching receipt per group, replay equality and decisions reconstructed from numerical results. It compared all earlier completed cells to the saved summaries. Matching totals cannot establish the missing individual values. The full E gate and final audit remain due after the last panel.

## Continuity and cost

The last pre-interruption timestamp and the first new controller start at 02:29:54 UTC on 22 December are about 4.97 hours apart. This is a gap in recorded service with E ready, including restart checks. The exact duration of the electrical outage is unknown. E resumed without a second dispatcher. The last old status accounts for 24,443.53125 CPU seconds, of which 24,413.09375 have surviving receipts. Retain the 30.4375-second difference alongside the resumed worker ledger, which already includes the 34.8125 seconds for new attempts. The interrupted start had no reliable final timing. The independent prefix check took 38.15625 CPU seconds.

[The archive audit](../../../results/v37/CHECKED_ARCHIVES.json) also verified the 520 excluded calibration panels, 800 C1 panels and all 2,600 A1 fit pairs. Reopening the fitted weights reproduced the development and held costs and the selection and comparison tables. The [C2](../../../results/v37/C2_AUDIT.json) and [initial G1](../../../results/v37/G1_AUDIT.json) checks covered 2,880 and 3,200 panels. The [G1 control miss](G1_DIAGNOSIS.md) preceded the interruption and remains on record. No completed comparison was replaced.
