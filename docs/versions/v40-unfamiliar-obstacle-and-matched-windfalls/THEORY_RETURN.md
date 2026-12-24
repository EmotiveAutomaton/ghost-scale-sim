This is a demonstration in a made world, not evidence about people.

# V40 · THEORY RETURN

DESCRIPTIVE ONLY

## What follows from the build

An unconstrained state-and-event learner with unlimited rewarded practice in every cell can match a stationary one-step feature policy. Need-indexed closure and slot permutation are specified operations. Finite-practice transfer, noisy histories and welfare are separate tests.

## Outside reader

~~~text
This is a demonstration in a made world, not evidence about people.
We gave the agents the same information and the same chances to learn.
We changed which button produced each outcome.
One gain fixed the original problem. The other put the same value somewhere else.
The burden-only rule changed its choices by 0.0% between these gains.
The source-specific rule changed its choices by 46.5%.
Asking for help and leaving alone counted as separate choices.
After five choices, an observer identified the affected need 92.9% of the time.
After twenty choices that figure was 99.9%.
After repair it was 33.3%.
A rule can learn every practiced case and still miss a new combination.
This is a demonstration in a made world, not evidence about people.
~~~

## Design and calibration

Each primary layout contains 200 panels of 200 generated participants. Forty excluded panels precede every layout. R1 uses 500 primary panels. All intervals below use 2,000 participant resamples.

Zero bonus called 0/200 and fungible truth called 14/200. The pool was 14/400 against 35. The per-bank limit was 20.

| Bonus | Gain over a, nats | Five-choice need accuracy | Three-way estimate | Panels above .005 |
|---:|---:|---:|---:|---:|
| 0.50000 | 0.05387 | 0.68042 | 0.01157 | 1.00000 |
| 1.00000 | 0.25842 | 0.85562 | 0.02974 | 1.00000 |
| 1.50000 | 0.61211 | 0.95787 | 0.04504 | 1.00000 |
| 3.00000 | 1.56967 | 0.99978 | 0.03144 | 1.00000 |

## Unfamiliar obstacles

Total variation uses the full three-need grid and 200 training examples. Scores use W-D elsewhere and all four obstacles. Lower log loss, Brier score and calibration error are better. Expected log loss uses the exact option law. Noisy scores use the independent synthetic mixture.

| Model | W-D | W-L1 | W-BOTH | Expected nats | Sample nats | Brier | ECE | Noisy nats |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| o | 0.00000 | 0.00000 | 0.00000 | 1.65893 | 1.65885 | 0.82692 | 0.15498 | 1.66109 |
| a | 0.00000 | 0.11405 | 0.00000 | 1.75264 | 1.75271 | 0.88190 | 0.26089 | 1.75646 |
| b | 0.00000 | 0.00000 | 0.00000 | 1.65893 | 1.65882 | 0.82692 | 0.15501 | 1.66131 |
| z_scalar_event_act | 0.00000 | 0.12518 | 0.00000 | 1.75264 | 1.75247 | 0.88183 | 0.26090 | 1.75630 |
| z_scalar_event_feat | 0.00000 | 0.21530 | 0.00000 | 1.75264 | 1.75213 | 0.88158 | 0.26040 | 1.75602 |
| z_state_act | 0.41457 | 0.33156 | 0.39846 | 2.43741 | 2.43957 | 1.18762 | 0.53862 | 2.40697 |
| z_state_feat | 0.42036 | 0.36186 | 0.39972 | 1.15488 | 1.15598 | 0.58351 | 0.04488 | 1.28495 |
| z_state_feat_additive | 0.21493 | 0.33117 | 0.34564 | 1.21260 | 1.21268 | 0.61558 | 0.11692 | 1.31701 |
| option-channel-pomdp | 0.46526 | 0.39703 | 0.44292 | 1.15052 | 1.14837 | 0.57908 | 0.00146 | 1.29281 |

W-L1 equates the raw sum of gaps. Quadratic costs end at 20 and 28. The gamma and urgency formulas use quadratic cost, so the conjectured invariance in this column does not follow. The raw-gap comparison appears in R3.

For help after a Belonging loss, the independent elsewhere-minus-repair estimate was 0.48140. The separate common-draw sensitivity was 0.47802.

The help interaction on the small grid was 0.04692 with 95% interval [0.04176, 0.05216]. It subtracts the R contrast from S, the Status contrast from Belonging, and repair from elsewhere.

| Needs | Gain | Need at 1 | At 5 | At 20 | Event at 1 | At 5 | At 20 |
|---|---|---:|---:|---:|---:|---:|---:|
| 2 | none | 69.181% | 86.282% | 98.668% | 61.610% | 73.755% | 82.595% |
| 2 | elsewhere | 78.766% | 95.787% | 99.970% | 66.753% | 79.232% | 85.126% |
| 2 | repair | 50.000% | 50.000% | 50.000% | 50.000% | 50.000% | 50.000% |
| 3 | none | 56.346% | 77.815% | 97.157% | 57.941% | 67.875% | 76.512% |
| 3 | elsewhere | 69.440% | 92.884% | 99.931% | 61.534% | 72.804% | 79.904% |
| 3 | repair | 33.333% | 33.333% | 33.333% | 50.000% | 50.000% | 50.000% |

## Transfer, extinction and inversion

The first four numerical columns are excess expected loss at 200 examples, in nats per trial. The interval column gives sampled mean loss and a 95% participant interval over all twenty turns for the held Status obstruction on Obs-B without a windfall. Welfare is the inverted-world net reward after effort, averaged across needs and layouts.

| Reader | Missing 1 | Missing 20 | Practiced 1 | Practiced 20 | Twenty turns | Net welfare |
|---|---:|---:|---:|---:|---|---:|
| o | 0.23706 | 0.23706 | 0.23706 | 0.23706 | 1.6443 [1.6436, 1.6451] | -0.2869 |
| a | 0.23706 | 0.23706 | 0.23706 | 0.23706 | 1.6434 [1.6426, 1.6441] | -0.2869 |
| b | 0.23706 | 0.23706 | 0.23706 | 0.23706 | 1.6434 [1.6426, 1.6442] | -0.2869 |
| z_scalar_event_act | 0.29434 | 0.23637 | 0.30105 | 0.24142 | 1.6128 [1.6120, 1.6137] | -0.4499 |
| z_scalar_event_feat | 0.35581 | 0.24452 | 0.16700 | 0.22259 | 1.6322 [1.6316, 1.6328] | 0.3417 |
| z_state_act | 0.23706 | 0.23706 | 0.54800 | 0.25498 | 1.6443 [1.6435, 1.6451] | -0.4428 |
| z_state_feat | 0.23706 | 0.23706 | 0.00016 | 0.18255 | 1.6445 [1.6438, 1.6453] | 0.3209 |
| z_state_feat_additive | 0.14857 | 0.20247 | 0.00556 | 0.18453 | 1.6414 [1.6408, 1.6420] | 0.2231 |
| option-channel-pomdp | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 1.3953 [1.3938, 1.3967] | -0.5791 |

## Six noisy steps

For the Status obstruction with a matched gain elsewhere, control, free energy and cumulative handover are reported after each reading. Step one precedes noisy evidence. Prefix decoding uses two disjoint participant folds across all six pairs.

| Policy | Turn | Control | Free energy | Handover | Need decoding | Event decoding |
|---|---:|---:|---:|---:|---:|---:|
| Flat | 1 | 0.82000 | 0.00000 | 0.00000 | 0.69440 | 0.61571 |
| Flat | 2 | 0.64966 | 1.46230 | 0.00000 | 0.78863 | 0.65579 |
| Flat | 3 | 0.52957 | 1.37650 | 0.32914 | 0.84021 | 0.67880 |
| Flat | 4 | 0.44669 | 1.32796 | 0.45246 | 0.87644 | 0.69281 |
| Flat | 5 | 0.39029 | 1.29526 | 0.59616 | 0.89901 | 0.70132 |
| Flat | 6 | 0.35126 | 1.27587 | 0.66863 | 0.91472 | 0.70670 |
| Option | 1 | 0.82000 | 0.00000 | 0.00000 | 0.69401 | 0.61522 |
| Option | 2 | 0.54804 | 1.53641 | 0.37791 | 0.77241 | 0.64934 |
| Option | 3 | 0.43339 | 1.39330 | 0.53915 | 0.80664 | 0.69736 |
| Option | 4 | 0.36524 | 1.35016 | 0.68747 | 0.82570 | 0.72749 |
| Option | 5 | 0.32631 | 1.31644 | 0.75398 | 0.83755 | 0.75004 |
| Option | 6 | 0.30503 | 1.30097 | 0.80077 | 0.84510 | 0.76929 |

## Reserve

102 of 105 settings cleared .005 nats in at least 80% of 500 panels. Across the six partial repair doses the source stayed open in the sequence [True, True, True, True, False, False]. At 150% the elsewhere intervention uses a second reserve gap.

| Measurement SD | Source flip | Linear gate | Scalar help difference | Option help difference |
|---:|---:|---|---:|---:|
| 0.0 | 0.0 | False | 0.00000 | 0.43162 |
| 0.0 | 0.0 | True | 0.00000 | 0.30210 |
| 0.0 | 0.1 | False | 0.00000 | 0.34476 |
| 0.0 | 0.1 | True | 0.00000 | 0.24263 |
| 0.0 | 0.25 | False | 0.00000 | 0.21362 |
| 0.0 | 0.25 | True | 0.00000 | 0.15310 |
| 0.0 | 0.5 | False | 0.00000 | -0.00031 |
| 0.0 | 0.5 | True | 0.00000 | 0.00037 |
| 1.0 | 0.0 | False | -0.00011 | 0.43201 |
| 1.0 | 0.0 | True | -0.00002 | 0.30248 |
| 1.0 | 0.1 | False | 0.00006 | 0.34644 |
| 1.0 | 0.1 | True | 0.00016 | 0.24177 |
| 1.0 | 0.25 | False | -0.00001 | 0.21565 |
| 1.0 | 0.25 | True | -0.00007 | 0.14977 |
| 1.0 | 0.5 | False | -0.00004 | 0.00240 |
| 1.0 | 0.5 | True | 0.00012 | -0.00097 |
| 3.0 | 0.0 | False | -0.00004 | 0.43490 |
| 3.0 | 0.0 | True | -0.00027 | 0.30529 |
| 3.0 | 0.1 | False | 0.00013 | 0.34728 |
| 3.0 | 0.1 | True | -0.00010 | 0.24356 |
| 3.0 | 0.25 | False | -0.00004 | 0.21722 |
| 3.0 | 0.25 | True | 0.00025 | 0.15157 |
| 3.0 | 0.5 | False | 0.00019 | 0.00180 |
| 3.0 | 0.5 | True | 0.00002 | 0.00050 |
| 6.0 | 0.0 | False | 0.00005 | 0.44227 |
| 6.0 | 0.0 | True | -0.00019 | 0.31543 |
| 6.0 | 0.1 | False | 0.00012 | 0.35373 |
| 6.0 | 0.1 | True | -0.00024 | 0.25242 |
| 6.0 | 0.25 | False | -0.00037 | 0.22221 |
| 6.0 | 0.25 | True | -0.00007 | 0.15697 |
| 6.0 | 0.5 | False | 0.00013 | -0.00277 |
| 6.0 | 0.5 | True | -0.00032 | -0.00010 |

## Reads to S and T

W17-NONFUNG-1, -3 and -4 can compare equalized endpoints, distinct help and withdrawal, and action remapping. For ToMpathy the useful comparison is with a feature learner at matched exposure. The inverted setting tests vulnerability to errors in the assumed rewards. No choice rule here has been established for people.

## Verification

Standard-library maximum absolute discrepancy 3.864e-14.

~~~text
python ghostscale/validation/soundingline/v40/reproduce_v40.py results/v40/J1_CELLS.json results/v40/J2_TRANSFER.json
~~~

Registration `19f545bb54a757ff13ae1d62b4a4e79b26ddf2ea623c495792cb9d0f7f547a11`. SHA-256 original and replay digests follow.

- J1 · `305c5551b399e4a537a4842f1ac076a91e1e6b1e1abc4b7eb88d50010439a974` and `305c5551b399e4a537a4842f1ac076a91e1e6b1e1abc4b7eb88d50010439a974`
- J2 · `697dda091fa1426c04ee83793ca2a7be728f1acc4527133c45e5b2b2d55cc470` and `697dda091fa1426c04ee83793ca2a7be728f1acc4527133c45e5b2b2d55cc470`
- J3 · `5468d7920cbab4cfc596af3fd63f4a7c8b89b47aab68a0b9dfb4875f51d5eba0` and `5468d7920cbab4cfc596af3fd63f4a7c8b89b47aab68a0b9dfb4875f51d5eba0`
- J4 · `68986956d1500a2d740bd75d4ca952711604e06964325c84b4cb017546764505` and `68986956d1500a2d740bd75d4ca952711604e06964325c84b4cb017546764505`
- R1 · `9efc9abc47769855b0e6e18405191994861166beb071ae66f9c5e0f1c53ceb8b` and `9efc9abc47769855b0e6e18405191994861166beb071ae66f9c5e0f1c53ceb8b`
- R2 · `52ec16c7255f2f0240ebd4d4419e4ed27f73fa4da8e75a733e27cdb7d8a50bc5` and `52ec16c7255f2f0240ebd4d4419e4ed27f73fa4da8e75a733e27cdb7d8a50bc5`
- R3 · `f1c660bd0881cfd01037cff2ead2724eab828fc851a7bc78efba67a77922c3e3` and `f1c660bd0881cfd01037cff2ead2724eab828fc851a7bc78efba67a77922c3e3`

## Unit status

| Unit | Description | Status | Max analytic discrepancy | Warrant |
|---|---|---|---:|---|
| J0 | Legacy recursion and arithmetic | stdlib-verified | 7.77e-16 | UNIT TEST |
| J1 | Matched unfamiliar transfers | stdlib-verified | 1.69e-14 | DESCRIPTIVE ONLY |
| J2 | Held pairs and extinction | stdlib-verified | 3.86e-14 | DESCRIPTIVE ONLY |
| J3 | Noisy trajectories | replayed | 4.44e-16 | DESCRIPTIVE ONLY |
| J4 | Inverted payoffs | replayed | — | DESCRIPTIVE ONLY |
| R1 | Bonus, cost and precision | replayed | — | DESCRIPTIVE ONLY |
| R2 | Partial gains | replayed | — | DESCRIPTIVE ONLY |
| R3 | Reading errors | replayed | — | DESCRIPTIVE ONLY |

The V40 sidecar emptied at 2026-12-24T01:55:55.358575+00:00 UTC and 2026-12-23T17:55:55.358575-08:00 Pacific.
