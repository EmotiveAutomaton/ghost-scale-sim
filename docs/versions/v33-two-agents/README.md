# V33 · Two agents equally badly off

This is a demonstration in a made world, not evidence about people.

The [packet](PACKET.md) fixes the agents, costs, matched pairs and order of work.
The theory addendum supplies context for AQ1. A–C closed under their original
two-hour allocation. The [replacement for D](ADDENDUM_D.md) follows the public
W11-AQ2-bind report and gives D its own 24 CPU-hours.

## Decisions fixed before the first simulation

Status and Belonging are the two possible losses. Knowledge, Nest and the body
stay at 3. The last named list in V31 had six entries, with two separate social
descriptions. We use V33's single Status label and the three unaffected names
from that list. The matching is within each event kind, with 200 independent
pairs per world and 20 worlds per cell. Each event kind is equally likely in
the observer's test. Both twins receive the same event kind.

The library scores one-step policies from perfectly observed joint outcomes.
In A the two uncertain repairs each confer the information gain of seeing the
outcome of an 80% chance of success. Waiting and the actions in B resolve no
uncertainty. In B, call includes stepping back. Each obstacle attempt starts
from the same state after the event. The observer sees independent choices
given that state, with no intervening time, repair or reference shift.

Report first-choice frequencies and analytic probabilities in action order.
Common random numbers pair agents and bonus settings within a world. Separate
seed streams identify the matching, event kind, twin and world, using CRC32 of
canonical versioned JSON. Excluded fixtures have their own streams. A and B
use distinct streams. The observer knows the model, matching and bonus, sees
only the chosen actions and gives both possible losses and both event kinds
equal prior probability. Integrate over the unobserved label **after**
forming each entire sequence likelihood. Give a posterior tie half credit.
Compute 95% Student intervals over the 20 independent world accuracies.

For each policy compare the library with a direct closed-form calculation
to 1e-11 absolute probability. Independently enumerate multinomial counts
for exact observer accuracy. Check sampled frequencies against the analytic
values with a simultaneous Hoeffding bound for up to 4,096 proportions,
total error probability 1e-6, using at least 4,000 independent observations
per proportion. Compare zero-bonus channel agents to plain on every cell,
including identical sampled actions. Recreate every scientific trace and
summary on full seed replay. These are checks on implementation. No target
choice share or observer accuracy is required for a scientific conclusion.

The one-step worlds are small. The combined raw choices for original and replay
fit within a 64 MiB local allowance, with a separate 5 GiB free-space floor.
The version keeps compact world-level counts, the source and trace hashes and
the checks alongside the tables. Each stage runs once from its own source
snapshot with a single below-normal CPU process and one numerical thread.

## D · Calibration after the real row

Use the public revision and file digests in
[the binding](../../../ghostscale/validation/soundingline/v33/diaries/binding.json).
The public clock, interval helper and column lists are dependencies of the
unchanged row. Only the two primary feelings are fit. The other twelve
feeling fields and all partner fields are constant at 1. Check all six
features both overall and by report position, and both active feelings
overall, against the released shares to .005. For D3 only, test its two
deliberately moved feeling distributions against the specified new targets.
Also report their departure from the original floors.

Use independent CRC32 seeds of compact JSON arrays containing version,
family, lane, cell and zero-based index. Use twenty excluded D0 seeds to
check the proposed spreads against mean contributing people, then freeze
them. Use twenty independent zero-weight diaries on both cuts for the
two-standard-error check. These diagnostics use ordered point fits.
For production, generate each full diary twice, check its SHA-256 and
adjacent pairs, and check both point fits by hash. Use 200 paired draws
per feeling and cut, with the original row's random stream. The first ten
diaries also receive the clean cut. Keep the two cuts paired by diary.
The sample spread is the standard deviation with one degree of freedom
removed. Compare the three all-pair contrast means in each D0 and D2
row with the printed trial means using the trial spreads.

Read the rules on all pairs. For the form comparison use anger's mean
forward contrast and mean difference against two standard errors in D8
and D6. Also show both directional forward intervals in D6. The three-sign
check uses the two all-pair criticism coefficients and the clean difference,
with the .05 boundary included. It is an after-the-fact check.

Keep compact fit receipts and hashes locally under a 64 MiB allowance
above a 5 GiB free-space floor. Regenerate the made frames from seeds.
No individual reports enter the repository. Budget one numerical thread
per below-normal diary process, with a separate CPU reservation for each,
two seconds for teardown and 450 seconds shared for setup and checking.
Project density costs with squared day multipliers for within-person pairs.
Use the first timed D0 diary once in the main set.

### Reproduction order

Use a clean, isolated checkout with a fresh evidence directory for a
new run. The reviewed public copies and binding are included. To check
them against the originals, place the section 0 files and the three
imported helper modules listed in the return together by basename under
`../.local/v33/D/inputs`, with the public revision in `ref.txt`.
Run `runners.bind_v33_d` to compare the files byte for byte. The source
check does not contact the other project.

Use the scientific interpreter with `-B -m` for each following module.
The controls must pass before the first timed diary. The first stage
includes that diary, and each later stage requires a recorded check
of its predecessor. Keep the original checked summaries safe elsewhere
when replicating. Receipt times depend on the run.

1. Run `runners.check_v33_d`, then `runners.prepare_v33_d`.
2. Run `runners.run_v33_d first`, `runners.audit_v33_d first` and
   `runners.report_v33_d` for the [first checkpoint](D_FIRST.md).
3. Run `runners.run_v33_d standard` and `runners.audit_v33_d standard`.
4. Run `runners.run_v33_d dense` and `runners.audit_v33_d dense`.
5. Run `runners.report_v33` to rebuild the [combined report](THEORY_RETURN.md)
   from the checked aggregates, including the existing A–C receipts.
