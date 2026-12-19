This is a demonstration in a made world, not evidence about people.

# First operating account

At 11:09 UTC on December 19 the dispatcher had verified 26 seed jobs and was running A and B. This was the first set of measured full-cost fits, before admission of C, D, E, H and I. The two next executable blocks were G and F primary seed 02. Gear 2 used two CPU workers, each with one numerical thread and below-normal priority. No accelerator or borrowed slot was used.

Each row below shows an excluded first fit and two warm fits in seconds. Each includes two 40-world transfer samples, persisted checkpoints, a fresh replay and independent aggregation. The last column covers all three fits, their replays and metadata, in bytes.

|Study|First|Warm 1|Warm 2|Peak committed bytes|Retained bytes|
|---|---:|---:|---:|---:|---:|
|G|0.511|0.469|0.435|57,896,960|933,899|
|F|0.503|0.460|0.413|57,044,992|558,569|
|A|1.012|0.946|0.876|57,032,704|1,361,859|
|B|1.164|1.099|1.183|57,380,864|1,574,605|

The first full B seed used 34.17 measured CPU seconds inside a 40.07-second job. The first measured ready work was just 0.303 worker-hours against a 144 worker-hour coverage target. Eight ready groups had no class-specific estimate yet. Blocked and unmeasured work was assigned zero coverage credit. The finite bank lists 1,458 candidate settings. Counting those as executed hours would overstate coverage. The [status](../../../results/v36/CURRENT_STATUS.json) supersedes this time-stamped opening observation.

The first empirical table uses independent screens only. Later full runs remain separate. G and F reached the opening pilot before A and B finished setup. No patient, writer or other person was observed.

## Reserve handoff at 11:23 UTC

The two CPU slots are shared by training, checks and any numerical preparation. The 11:14 UTC screen snapshot records one dispatcher slot while the other reconstructed the table. With two slots the 24-hour coverage target is 144 worker-hours. The temporary one-slot reading explains the 72-hour figure in that snapshot.

All seven reserve classes passed an excluded first run and two warm runs on the external volume. The [reserve manifest](../../../results/v36/RESERVE_MANIFEST.json) records fit and replay times, bytes, peak commit and 1,536 registered seed jobs. The next owner waits for opening exit, a clean drain and the exclusive lock. Its handoff is armed. Full-size reserve timings and actual takeover remain unobserved. The [reserve design](RESERVE.md) separates shift tests from new fits. R3 and R4 remain outside the executable queue.

At the independent launch audit, 165 measured shards covering 172,560 paired evaluations passed replay and reconstruction. This count includes three excluded samples per pilot job. The independent audit and the nine-family table use different clocks. The targeted test suite passed 134 checks with eight skips.
