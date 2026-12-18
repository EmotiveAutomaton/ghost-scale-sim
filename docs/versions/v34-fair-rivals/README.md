# V34 · Fair rivals

This is a demonstration in a made world, not evidence about people.

The [packet](PACKET.md) defines this separate eight-CPU-hour demonstration.
It leaves V33 D in force. No V34 result enters the claims ledger.

## Decisions before E and F

Use equal weights. A fresh episode starts with a new two-level loss.
Use the V33 one-step library calculation on perfectly observed joint
outcomes. Cache the negative expected free energies of the three policies.
A repair raises the hit level by one, so its value at level 1 is five.
The two costed choices pay even on failure. The independent calculation
adds the binary entropy of each repair chance to expected gain less cost.
Precision scales these scores only. The prior enters separately.

Use CRC32 on compact JSON arrays of version, family, stream and world
index. Pair histories and choice uniforms across rules and bonuses within
a family. Use independent streams for events, hit needs, acts and outcomes.
An episode's act is learned after choosing. A current key is never reset
within a trial and a new person's tables always start empty. For E, nest
the four upbringing lengths in one history and start each obstacle arm
from a separate copy. Compare the first and fortieth obstacles. Report
the nearest first lean for each arm and bonus. Use a paired 95% Student
interval over twenty worlds for changes without a fixed exact share.

In F the observer sees the event kind and the act. The hit need is hidden
and independently averaged out at each fresh event. Every candidate gets
its own initial table from the matched upbringing. This prevents knowing
the existence of a table from disclosing the true identity. Each candidate
then updates on the observed sequence. Use equal prior mass, splitting
ties evenly. Rank confusions by the sum of the two off-diagonal rates.
Use 200 matched people per true rule per world. Pair accuracies average
the two equally likely identities. A missing crossing means above 80
choices on the tested grid or no crossing.

## Decisions before G

Use 200 runs per world in each possible cue and truth stratum, then
weight the two correct strata by r/2 each and the two wrong ones by
(1−r)/2 each. Impossible strata have zero weight and no observations.
The cue selects the initial channel. Once RAGE has changed to SADNESS
it stays there until restoration. Apply the half bonus for SADNESS
after Status even when it follows a change of channel. The event and
hit need persist for twelve steps. Both costed actions can still be
taken and charged after restoration, with zero gain or information.
Use first occurrences to order acts. Count missing acts separately.
Compute the last push only among runs with a push. Compare sampled
conditional means with an independent finite-state calculation that
integrates over need, act and outcome. G1 and G2 use the main push
chance of .5. Show the other two chances as sensitivity checks.

## Decisions before H

By symmetry name the cued kind first. A wrong cue leaves the good kind
uniform among the seven others. Use a common uniform random ordering,
then move the favored kinds ahead in that order. With the whole menu
available, take its maximum regardless of history. Group 100 independent
histories in twenty worlds of five histories, each covering 200 situations.
Compute ratios of mean worth to mean full worth. For an independent check,
integrate the maximum of a mixture of shifted and ordinary normals given
the number of good options. Average over hypergeometric counts and, for
habit, the binomial number of correct training cues and the normal
difference between training means.

## Decisions before I

Use twenty worlds of 100 people per condition. Pair initial weights,
training order, outcome draws and report noise across the three helpers
and four praise terms. A level stops at 4. The training schedule is a
uniform permutation of two copies of every act. Use no intercept. One
column at most changes on a step, so updating the six diagonal sums of
squares and cross-products gives a new least-squares fit at every step.
Use the minimum-norm zero for an unobserved coefficient and verify the
calculation against direct least squares. Uniform random tie breaks are
independent of success and report noise. Exploration belongs to the
one-number rule only. Evaluate the final weighted shortfall with the
person's actual weights.

## Evidence

For every family, use independent original and replay processes, single
numerical threads, and hash all generated choices or search outcomes and
the complete deterministic aggregate. Retain small summaries, seeds and
proof hashes. Regenerate the arrays instead of writing bulk trajectories.
Allow 128 MiB locally above a 5 GiB free-space floor. Charge setup, both
passes and an allowance for checks against 28,800 CPU-seconds. Rebuild
one family at a time with the project interpreter in module form and an
isolated clean output directory. The checked family files stand on their
own, with the combined return as an index.
