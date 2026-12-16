# V33 · Two agents equally badly off

This is a demonstration in a made world, not evidence about people.

The [packet](PACKET.md) fixes the agents, costs, matched pairs and order of work.
The theory addendum supplies context for AQ1. The allocated six CPU-hours split
into two for A–C and four reserved for D. Only the public diary binding can open D.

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
