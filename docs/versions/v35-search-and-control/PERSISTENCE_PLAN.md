# D and E · Learn a controller directly from the cost of acting

This is a demonstration in a made world, not evidence about people.

The first comparison used teacher commands. The layout test changed sign
at higher noise in D. The command selection study tied some decoder rows.
None tested whether experience with the actual barrier and the blocked
actuator rewards retaining a discrete choice over time. This is the third
exploratory follow-up to the opening rate comparison. Leave its earlier
fits, held pilots and scores unchanged.

## Controlled comparison

At the original 0.5 sensor noise and eight free steps, learn a projection
from five noisy readings. Convert its rank in the current unlabelled batch
to one of equally spaced quantiles between −2 and 2. Require distinct
projections. Send the rank through the original 16-interval stochastic
kernel, calibrated once per batch size to one bit. Its conditional law is
piecewise uniform, so the interval index carries all its information.
Ranks form a permutation. Reordering the channel rows leaves the empirical
information unchanged. This measures the current message per step, without
conditioning on earlier received messages. Ranking requires a shared batch.
It is a different channel from the first test. Do not use it to replace a
held low-noise pilot or claim a streaming rate.

Learn four scalar centers and four five-dimensional command vectors.
Both decoders compute the same squared distances, add the learned
persistence coefficient times the preceding weights for E, and compute
both a winner and a normalized exponential mixture. D sets carryover to
zero. The hard rule selects the winner. The smooth rule retains the
mixture. Only these weights persist. No generator state or actuator
regime crosses the interface. The common actuator inverse is supplied to
both policies and charged as a shared operation. The menu size is supplied.
Test the value of acting discretely at this capacity and record persistence,
without treating a winning command or a long run as a discovered mechanism.

## Search, checks and scoring

Use common random starts and mutations. Initialize centers evenly and
initialize commands to oppose the projected observation with jitter.
All 31 parameters, including projection, sharpness and persistence, can
change. Search directly on observed cumulative cost. For twelve generations
score 24 candidates on 80 fresh common episodes, carry the best six,
and perturb the rest. Select on a separate development batch of 200.
For the excluded pilot use eight candidates, three generations, 40 episodes
and two seeds. Use eight primary seeds. Hold out the new topology and
permuted columns. Share all exogenous draws across comparisons and physics.
Fit separately in each physics. Include a zero action and a test that resets
both learned recurrences at every step. A reset can change subsequent
observations and measures a total policy effect.

Lead with smooth minus hard cumulative cost in each world and the excess
of this gain in World-BioRegime over World-Iso. Also report reset minus
intact cost in E. Greater benefit in the harder world with no corresponding
Iso benefit would favor the prediction. Use the original crossed intervals
from eight seeds and eight blocks of 25 worlds, and retain both held tests.
Keep results descriptive. Check the channel by entropy subtraction, test a
sticky versus neutral state and a zero-command fixture, reject a tied rank
and replay the complete search. Do not tune on held outcomes. Training,
evaluation, replay and recovery use the single Gear 1 slot and the original
clock. Reserve 600 seconds per phase. No accelerator or additional lane.
