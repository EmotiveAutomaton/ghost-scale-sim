This is a demonstration in a made world, not evidence about people.

# G1 · Initial control miss and single repair

**Gate missed on the initial reference.** The ceiling called a lagged effect on 21 of 200 node panels. The maximum is 20. The miss occurred before the power interruption. The independent check retrieved all 3,200 pairs, reproduced every call and found the same miss. G2 cannot use this fit. Retain the [original audit](../../../results/v37/G1_AUDIT.json), SHA-256 `fd161bae03329561b11e950798706ff33341ebe4325ebd4ffb79d77b61043859`. The control outcome is separate from any later attempt.

Every entry below is a count out of 200. Size is a proportion of the latent same-report slope. The specificity contrast compares the two outcomes.

|World|Size|Ceiling now|Lag|Specific|Two-step now|Lag|Specific|
|---|---:|---:|---:|---:|---:|---:|---:|
|none|0|11|11|11|10|10|11|
|node|0|11|21|5|131|8|95|
|exposure|0|9|14|5|7|13|7|
|carry|0|10|7|4|9|7|4|
|general|0.1|131|11|6|76|8|9|
|general|0.25|200|9|6|192|12|30|
|general|0.5|200|12|6|200|15|94|
|general|1|200|11|6|200|18|162|
|arrow|0.1|136|13|78|70|7|48|
|arrow|0.25|200|16|197|194|13|171|
|arrow|0.5|200|10|200|200|12|200|
|arrow|1|200|9|200|200|20|200|
|lagged|0.1|12|110|4|7|53|7|
|lagged|0.25|11|200|4|12|174|6|
|lagged|0.5|15|200|5|24|200|18|
|lagged|1|10|200|5|39|200|30|

## Diagnosis recorded before repair pilots, 21 December 2026

The node control changes the intercept with the true trait. The fitted model conditions on a noisy measurement. It held the intercept SD fixed at .65, which is the conditional spread given the true trait. With reliability .7, the true trait retains variance .3 after conditioning on the measured trait. Its coefficient .3 × .65 adds (.3 × .65)² × .3 to the conditional intercept variance. The conditional SD is therefore about .659. This mismatch is identifiable from the construction. The extra false call could also reflect finite panel variation. No causal attribution to this variance difference follows from the count.

## One prospective change

Estimate the random intercept SD by the same censored marginal likelihood for both outcomes in every world. Use a log SD parameter initialized at log(.65) and the full joint observed information matrix, retaining the SD of the slope and residual at their design values. This gives the estimator no generator label or true trait. The original fixed-parameter blocks must reproduce the old integrator at the same SD. Compare the augmented gradient and information against independent Gaussian calculations on a small uncensored example and check the censored case by finite differences. Keep the original generator, seven-node adaptive quadrature per axis, measured trait, intervals, simple estimator, transfer of gate rules and all counts. Keep the original operator and all registrations intact.

Use fresh nonoverlapping streams. Requalify the two terms on 40 excluded error-free panels each with size .5. Each mean must be within two standard errors of .25 and coverage at least 34/40. Include a separate timed original and replay in that excluded set. Then repeat all 16 reference cells at 200 panels each. Check all original gates and ordered-size recovery before admitting the corresponding fresh G2 map. No pooling with the first attempt and no second repair. Another failed qualification or gate closes the instrument as INSTRUMENT FAILED. Only a verified, passing reference permits the 5,760-panel map.
