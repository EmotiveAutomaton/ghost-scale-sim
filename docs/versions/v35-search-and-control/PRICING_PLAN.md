# F-body · When should an agent buy better observation?

An agent can pay once before a lifetime to halve sensor noise. Use prices
.01, .05, .10 and .20. Compare a rule that can prepare with an equally
trained rule without preparation, charging the actual fee. For each,
choose a continuous feedback gain from 0, .15, .30, .45, .60 and .75
on a development sample only. The zero gain is a do-nothing alternative.
Use a regularized inverse of the visible action map with ridge .10.
Keep the same physical energy, barrier and transition law in both arms.
Choose the cheaper action on equal development cost, including any fee.
A resource price is per lifetime. Both policies have the same observation
count and training tapes. The prepared policy can choose not to buy.

Lead with World-Iso and World-BioRegime separately, five dimensions, eight
actuators, noise SD .5, eight steps and .05 fee. Predict a smaller benefit
at higher price. Train on diagonal dynamics and evaluate on the new graph
and action-role test. Use eight training seeds and eight held blocks of
25 worlds. Pair all disturbances within the comparison. Average twelve
independent actuator draws per graph inside each block before estimating
uncertainty. Keep the layout gains. Nested 4, 8 and 16 step scores share
prefixes. Reuse the action menu across prices. This avoids rerunning an
identical policy at several prices. At five by eight vary unprepared
sensor SD to .25 and 1. At SD .5 separately vary dimension to 3 and 9
or actuator count to 4 and 16. Run the lead first, with a separate
40-world pilot and a measured time guard. These are sensitivity results.
No rescue of an unsupported D/E rate cell is attempted.
