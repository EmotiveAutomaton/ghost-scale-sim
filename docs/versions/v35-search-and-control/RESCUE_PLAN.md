# E-rescue · Does a learned recency response survive matching?

Fit a five-weight linear probability predictor on 8,192 independent histories
per seed with a symmetric two-state target that stays with probability
.2, .6 or .95. Four noisy votes have accuracy .75. Use centered signed
votes, a constant and ordinary least squares. The first three contributions
form the memory field. The fourth is current. Ask for a fifth vote when
the calibrated probability lies between .15 and .85. A fifth vote copies
the current one with probability 0, .1, .16, .2, .5 or 1. Otherwise it
is a fresh .75 vote. Integrate the copying law in the posterior and charge
.002 per voluntary check. A correct act earns 1, a wrong act 0 and fallback .85.

The held target is constant within the four-vote window. Include both signs
of the last vote and both nontrivial counts of the first three. Permutations
of the first three then have identical true belief, target distribution,
last vote, menu, time and exact next-vote law. Select each original permutation
uniformly. Replace its fitted memory with the farthest other representation
or an equally sized random other permutation. Restore the saved scalar.
Hold the fifth observation back, then release it on matched tapes. Test whether
the targeted swap changes more terminal acts than the random one, especially
at .95 persistence with fresh evidence. Predict that supplying a new vote
can reduce some of the immediate changes. A correct exact observer must
be invariant. Reject unsupported permutations. Compare both new action
codings by relabeling the final act, without counting a relabeling as a new sample.

Lead with the targeted minus random change rate at .95 and zero copying with
evidence available. Report zero-cost original/restored identity, stopping,
switches, payoff and full grid. Use 40 excluded trials and the eight by eight
crossed design. The held constant target deliberately tests transfer from
a changing training law. A causal conclusion applies only to the learned
scalar in that transfer. It cannot identify an autonomous option.
