This is a demonstration in a made world, not evidence about people.

# V40 · Which need does one choice reveal?

DESCRIPTIVE ONLY

Can an observer identify the original need on an unfamiliar obstacle after a gain elsewhere? After a W-D gain elsewhere on a held-out pair, the option rule reached **77.36% / 69.44%** and the additive learner **70.85% / 61.12%**. The state table and both scalar rules were at chance. Repair brought the option rule back to chance.

## What follows from the build

This compares mechanisms after finite practice. An unrestricted learner with unlimited rewarded practice in every state and event can match a stationary one-step feature policy. The option rule explicitly switches off after repair.

## One-choice accuracy

Each pair gives **percent correct for two needs / three needs**. The first comparison covers Status and Belonging. The second adds Competence. Chance is 50% / 33.33%. All rows use 200 practice examples and bonus 1.5. W-D matches the drop in quadratic burden between a gain elsewhere and repair of the original need. W-BOTH also matches the drop in total shortfall. Each has its own no-gain control.

| Study | Regime | Gain | Scalar slot | Scalar feature | State table | Additive | Option |
|---|---|---|---:|---:|---:|---:|---:|
| J1 | W-D | No gain | 50.00 / 33.33 | 50.00 / 33.33 | 67.96 / 54.07 | 64.99 / 50.95 | 69.18 / 56.35 |
| J1 | W-D | Elsewhere | 50.00 / 33.33 | 50.00 / 33.33 | 77.07 / 65.96 | 73.72 / 62.05 | 78.77 / 69.44 |
| J1 | W-D | Repair | 50.00 / 33.33 | 50.00 / 33.33 | 50.00 / 33.33 | 58.96 / 44.53 | 50.00 / 33.33 |
| J1 | W-BOTH | No gain | 50.00 / 33.33 | 50.00 / 33.33 | 67.96 / 54.07 | 67.59 / 50.09 | 69.18 / 56.35 |
| J1 | W-BOTH | Elsewhere | 50.00 / 33.33 | 50.00 / 33.33 | 75.95 / 64.45 | 75.30 / 58.60 | 77.61 / 67.81 |
| J1 | W-BOTH | Repair | 50.00 / 33.33 | 50.00 / 33.33 | 50.00 / 33.33 | 50.00 / 38.89 | 50.00 / 33.33 |
| J2 | W-D | No gain | 57.66 / 39.39 | 56.50 / 38.01 | 50.00 / 33.33 | 63.96 / 51.94 | 67.34 / 56.35 |
| J2 | W-D | Elsewhere | 50.00 / 33.33 | 50.00 / 33.33 | 50.00 / 33.33 | 70.85 / 61.12 | 77.36 / 69.44 |
| J2 | W-D | Repair | 50.00 / 33.33 | 50.00 / 33.33 | 50.00 / 33.33 | 58.94 / 45.25 | 50.00 / 33.33 |

The five columns follow the locked model order for this comparison. Scalar slot and scalar feature learn event biases (`z_scalar_event_act`, `z_scalar_event_feat`). State table and additive use the full state (`z_state_feat`, `z_state_feat_additive`). Option is `option-channel-pomdp`.

The observer knows the model, obstacle and gain condition. Each need and event pair is equally likely. For every possible choice, sum its probabilities over the two hidden events for each need, then take the largest sum. Add across choices and divide by twice the number of needs. Average the four resulting accuracies equally across Obs-A to Obs-D.

[J1](../../../results/v40/J1_CELLS.json) uses its original four- and five-action menus. [J2](../../../results/v40/J2_TRANSFER.json) contains only W-D with five actions. Its two-need slice restricts the possible needs and keeps all actions. Each candidate pair uses that model's first choice after training without that pair or any gains. The observer never sees the training split, practiced neighbor or later choices. The scalar edge at no gain can arise because omitting different pairs changes the training mix. It does not establish need sensitivity within a fixed scalar policy.

## Turn-one expected utility

Each J2 pair gives **net reward for two needs / three needs** under the same prior and obstacle average. Weight the [normal payoff matrix](../../../ghostscale/validation/soundingline/v40/matched_windfalls.py) by each learner's own choices after subtracting the rotated effort costs. Hold payoffs fixed even after repair. This counterfactual shares the training incentives and uses no reference policy as ground truth. [J4](../../../results/v40/J4_INVERTED.json) published the inverted case. Its 432 net scores check the action mapping and costs.

| Study | Regime | Gain | Scalar slot | Scalar feature | State table | Additive | Option |
|---|---|---|---:|---:|---:|---:|---:|
| J2 | W-D | No gain | 0.0626 / 0.0667 | 0.0143 / 0.0169 | 0.0496 / 0.0543 | 0.1452 / 0.1931 | 0.3155 / 0.3174 |
| J2 | W-D | Elsewhere | 0.0429 / 0.0469 | 0.0429 / 0.0469 | 0.0429 / 0.0469 | 0.1813 / 0.2494 | 0.4582 / 0.4579 |
| J2 | W-D | Repair | 0.0429 / 0.0469 | 0.0429 / 0.0469 | 0.0429 / 0.0469 | 0.1143 / 0.1512 | 0.0429 / 0.0469 |

## Reproduction

Run `python runners/observer_summary_v40.py` from the repository root. The [standard-library helper](../../../runners/observer_summary_v40.py) checks the [locked tables](../../../results/v40/VERIFY.json), J1 scores and J4 payoffs. Use `--json` for unrounded accuracy by obstacle. The other shared budgets are `--practice 20` and `--practice 80`. Repeated JSON output was byte-identical. An independent enumeration of every deterministic choice-to-need rule agreed within $2 \times 10^{-14}$ percentage points across 1,080 checks.
