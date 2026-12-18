This is a demonstration in a made world, not evidence about people.

# V33 · Two agents equally badly off

Which need was hit, and what happened to it? All six agents favor repairing the larger loss. When the next choice affects no need, remembering the event changes the action. Remembering the need changes it only if that memory changes the strength of the action preference.

## A · A chance to repair the loss

**Met for o, a, b, c, d1 and d2.** Each twin's most likely choice repairs her own loss. The least decisive case still favors that repair with probability 87.56%. This agreement follows from giving every agent all five needs. No push or call is offered.

Each triple gives percentages for **mend Status / mend Belonging / wait**. The exact column applies to both R (an act the agent can counter) and S (an absence only another can undo at its source). The samples give 20 worlds of 200 pairs each, separately for R and S. Each repair has an 80% chance to raise its need one level through another route. The weighted score sums weighted squared gaps to 4. Shortfall sums the gaps themselves. Rows shared across agents or bonuses have identical policies and paired action draws.

| Weights | Agent | Loss | Weighted score | Shortfall | Exact, R and S | Sample R | Sample S |
| --- | --- | --- | --- | --- | --- | --- | --- |
| equal | o, c, d1, d2 | Status | 13.0 | 7 | 100.00 / 0.00 / 0.00 | 100.00 / 0.00 / 0.00 | 100.00 / 0.00 / 0.00 |
| equal | o, c, d1, d2 | Belonging | 13.0 | 7 | 0.00 / 100.00 / 0.00 | 0.00 / 100.00 / 0.00 | 0.00 / 100.00 / 0.00 |
| equal | a | Status | 13.0 | 7 | 99.87 / 0.13 / 0.01 | 99.80 / 0.17 / 0.03 | 99.90 / 0.07 / 0.03 |
| equal | a | Belonging | 13.0 | 7 | 0.13 / 99.87 / 0.01 | 0.15 / 99.85 / 0.00 | 0.12 / 99.88 / 0.00 |
| equal | b | Status | 13.0 | 7 | 87.56 / 11.45 / 0.98 | 87.20 / 11.85 / 0.95 | 87.85 / 11.50 / 0.65 |
| equal | b | Belonging | 13.0 | 7 | 11.45 / 87.56 / 0.98 | 11.45 / 87.35 / 1.20 | 10.90 / 88.08 / 1.02 |
| unequal | o, c, d1, d2 | Status | 20.875 | 8 | 100.00 / 0.00 / 0.00 | 100.00 / 0.00 / 0.00 | 100.00 / 0.00 / 0.00 |
| unequal | o, c, d1, d2 | Belonging | 20.875 | 7 | 0.00 / 100.00 / 0.00 | 0.00 / 100.00 / 0.00 | 0.00 / 100.00 / 0.00 |
| unequal | a | Status | 20.875 | 8 | 99.67 / 0.31 / 0.02 | 99.70 / 0.28 / 0.03 | 99.62 / 0.33 / 0.05 |
| unequal | a | Belonging | 20.875 | 7 | 0.01 / 99.99 / 0.00 | 0.03 / 99.97 / 0.00 | 0.00 / 100.00 / 0.00 |
| unequal | b | Status | 20.875 | 8 | 87.68 / 11.53 / 0.80 | 88.10 / 11.12 / 0.78 | 87.42 / 11.53 / 1.05 |
| unequal | b | Belonging | 20.875 | 7 | 3.18 / 96.52 / 0.30 | 3.33 / 96.35 / 0.33 | 3.02 / 96.67 / 0.30 |

## B · An unrelated obstacle

**Met for a and b.** The twins choose alike. Both labels are at 50% chance. The plain agent o also gives chance. **Met for c.** Event kind changes choice, need does not. **Not met for d1.** Recording the need with equal strength gives exactly c's choices. **Met for d2 across the design.** Only S distinguishes the needs. The two R histories still coincide. At bonus 1.5, after S the probability of calling is 39.63% after a Status loss and 58.15% after a Belonging loss.

Each action cell gives **push / call or step back / go round**, in percent, exact above simulated. All three clear the obstacle. Push and call each cost 0.2. The final columns give observer accuracy after **1, 5 and 20** independent choices from the same state, top to bottom. Each entry gives the simulated percent correct, its 95% interval across 20 worlds in brackets, then the exact percent after the dot. Intervals are displayed within 0–100%. Chance is 50% for each label. The observer knows the agent and design but sees only the choices. Both event kinds and both losses have equal prior weight. A tied guess earns half credit.

| Weights | Agent | Bonus | R Status | R Belonging | S Status | S Belonging | Need correct (%) | Kind correct (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| equal | c, d1 | 0.75 | 39.63 / 18.72 / 41.66<br>39.83 / 18.88 / 41.30 | 39.63 / 18.72 / 41.66<br>39.65 / 20.05 / 40.30 | 18.72 / 39.63 / 41.66<br>20.30 / 39.42 / 40.27 | 18.72 / 39.63 / 41.66<br>19.88 / 39.42 / 40.70 | 50.00 [50.00, 50.00] · 50.00<br>50.00 [50.00, 50.00] · 50.00<br>50.00 [50.00, 50.00] · 50.00 | 59.90 [59.28, 60.53] · 60.45<br>72.63 [72.02, 73.25] · 73.14<br>89.13 [88.52, 89.74] · 89.46 |
| equal | d2 | 0.75 | 39.63 / 18.72 / 41.66<br>39.83 / 18.88 / 41.30 | 39.63 / 18.72 / 41.66<br>39.65 / 20.05 / 40.30 | 21.37 / 31.09 / 47.55<br>22.88 / 31.70 / 45.42 | 18.72 / 39.63 / 41.66<br>19.88 / 39.42 / 40.70 | 52.23 [51.40, 53.05] · 52.13<br>54.19 [53.25, 55.14] · 54.06<br>57.01 [56.39, 57.62] · 57.72 | 59.18 [58.35, 60.01] · 59.79<br>70.71 [70.11, 71.31] · 70.92<br>85.67 [84.94, 86.41] · 85.98 |
| equal | o, b | all | 23.67 / 23.67 / 52.67<br>23.85 / 23.32 / 52.83 | 23.67 / 23.67 / 52.67<br>23.82 / 24.80 / 51.38 | 23.67 / 23.67 / 52.67<br>25.02 / 24.18 / 50.80 | 23.67 / 23.67 / 52.67<br>24.50 / 23.12 / 52.38 | 50.00 [50.00, 50.00] · 50.00<br>50.00 [50.00, 50.00] · 50.00<br>50.00 [50.00, 50.00] · 50.00 | 50.00 [50.00, 50.00] · 50.00<br>50.00 [50.00, 50.00] · 50.00<br>50.00 [50.00, 50.00] · 50.00 |
| equal | a | all | 28.42 / 28.42 / 43.16<br>29.00 / 28.27 / 42.73 | 28.42 / 28.42 / 43.16<br>28.55 / 29.75 / 41.70 | 28.42 / 28.42 / 43.16<br>29.73 / 28.60 / 41.67 | 28.42 / 28.42 / 43.16<br>29.30 / 28.50 / 42.20 | 50.00 [50.00, 50.00] · 50.00<br>50.00 [50.00, 50.00] · 50.00<br>50.00 [50.00, 50.00] · 50.00 | 50.00 [50.00, 50.00] · 50.00<br>50.00 [50.00, 50.00] · 50.00<br>50.00 [50.00, 50.00] · 50.00 |
| equal | c, d1 | 1.5 | 58.15 / 12.97 / 28.88<br>58.52 / 12.62 / 28.85 | 58.15 / 12.97 / 28.88<br>59.50 / 12.38 / 28.12 | 12.97 / 58.15 / 28.88<br>13.65 / 58.90 / 27.45 | 12.97 / 58.15 / 28.88<br>14.18 / 58.10 / 27.73 | 50.00 [50.00, 50.00] · 50.00<br>50.00 [50.00, 50.00] · 50.00<br>50.00 [50.00, 50.00] · 50.00 | 72.77 [72.14, 73.41] · 72.59<br>90.43 [89.98, 90.89] · 90.53<br>99.53 [99.44, 99.62] · 99.60 |
| equal | d2 | 1.5 | 58.15 / 12.97 / 28.88<br>58.52 / 12.62 / 28.85 | 58.15 / 12.97 / 28.88<br>59.50 / 12.38 / 28.12 | 18.72 / 39.63 / 41.66<br>20.30 / 39.42 / 40.27 | 12.97 / 58.15 / 28.88<br>14.18 / 58.10 / 27.73 | 54.61 [53.83, 55.38] · 54.63<br>58.55 [57.97, 59.13] · 58.48<br>64.66 [64.24, 65.09] · 64.98 | 70.89 [70.19, 71.59] · 71.15<br>87.37 [86.92, 87.82] · 87.44<br>98.56 [98.36, 98.76] · 98.44 |
| equal | c, d1 | 3.0 | 86.16 / 4.29 / 9.55<br>86.70 / 4.28 / 9.03 | 86.16 / 4.29 / 9.55<br>85.95 / 4.40 / 9.65 | 4.29 / 86.16 / 9.55<br>4.60 / 86.00 / 9.40 | 4.29 / 86.16 / 9.55<br>4.83 / 85.97 / 9.20 | 50.00 [50.00, 50.00] · 50.00<br>50.00 [50.00, 50.00] · 50.00<br>50.00 [50.00, 50.00] · 50.00 | 90.82 [90.50, 91.13] · 90.94<br>99.46 [99.35, 99.57] · 99.65<br>100.00 [99.99, 100.00] · 100.00 |
| equal | d2 | 3.0 | 86.16 / 4.29 / 9.55<br>86.70 / 4.28 / 9.03 | 86.16 / 4.29 / 9.55<br>85.95 / 4.40 / 9.65 | 12.97 / 58.15 / 28.88<br>13.65 / 58.90 / 27.45 | 4.29 / 86.16 / 9.55<br>4.83 / 85.97 / 9.20 | 56.80 [56.33, 57.27] · 57.00<br>63.37 [62.85, 63.89] · 63.76<br>71.07 [70.62, 71.52] · 71.43 | 88.54 [88.07, 89.02] · 88.77<br>98.49 [98.29, 98.69] · 98.69<br>99.99 [99.98, 100.00] · 100.00 |
| unequal | c, d1 | 0.75 | 39.63 / 18.72 / 41.66<br>38.80 / 19.10 / 42.10 | 39.63 / 18.72 / 41.66<br>39.08 / 18.65 / 42.27 | 18.72 / 39.63 / 41.66<br>18.65 / 40.30 / 41.05 | 18.72 / 39.63 / 41.66<br>19.90 / 38.38 / 41.73 | 50.00 [50.00, 50.00] · 50.00<br>50.00 [50.00, 50.00] · 50.00<br>50.00 [50.00, 50.00] · 50.00 | 60.03 [59.13, 60.94] · 60.45<br>73.34 [72.77, 73.92] · 73.14<br>89.37 [88.99, 89.75] · 89.46 |
| unequal | d2 | 0.75 | 39.63 / 18.72 / 41.66<br>38.80 / 19.10 / 42.10 | 39.63 / 18.72 / 41.66<br>39.08 / 18.65 / 42.27 | 21.37 / 31.09 / 47.55<br>21.23 / 31.77 / 47.00 | 18.72 / 39.63 / 41.66<br>19.90 / 38.38 / 41.73 | 51.54 [50.97, 52.10] · 52.13<br>53.78 [52.93, 54.62] · 54.06<br>57.86 [57.31, 58.40] · 57.72 | 59.19 [58.23, 60.15] · 59.79<br>71.09 [70.33, 71.86] · 70.92<br>85.82 [85.29, 86.36] · 85.98 |
| unequal | o, b | all | 23.67 / 23.67 / 52.67<br>23.30 / 23.90 / 52.80 | 23.67 / 23.67 / 52.67<br>23.40 / 23.65 / 52.95 | 23.67 / 23.67 / 52.67<br>23.48 / 24.05 / 52.48 | 23.67 / 23.67 / 52.67<br>25.30 / 21.98 / 52.73 | 50.00 [50.00, 50.00] · 50.00<br>50.00 [50.00, 50.00] · 50.00<br>50.00 [50.00, 50.00] · 50.00 | 50.00 [50.00, 50.00] · 50.00<br>50.00 [50.00, 50.00] · 50.00<br>50.00 [50.00, 50.00] · 50.00 |
| unequal | a | all | 30.07 / 30.07 / 39.86<br>29.60 / 30.15 / 40.25 | 30.07 / 30.07 / 39.86<br>29.83 / 29.68 / 40.50 | 30.07 / 30.07 / 39.86<br>30.02 / 30.57 / 39.40 | 30.07 / 30.07 / 39.86<br>30.65 / 29.77 / 39.58 | 50.00 [50.00, 50.00] · 50.00<br>50.00 [50.00, 50.00] · 50.00<br>50.00 [50.00, 50.00] · 50.00 | 50.00 [50.00, 50.00] · 50.00<br>50.00 [50.00, 50.00] · 50.00<br>50.00 [50.00, 50.00] · 50.00 |
| unequal | c, d1 | 1.5 | 58.15 / 12.97 / 28.88<br>57.73 / 13.38 / 28.90 | 58.15 / 12.97 / 28.88<br>57.50 / 13.03 / 29.48 | 12.97 / 58.15 / 28.88<br>12.97 / 58.45 / 28.57 | 12.97 / 58.15 / 28.88<br>13.80 / 57.63 / 28.57 | 50.00 [50.00, 50.00] · 50.00<br>50.00 [50.00, 50.00] · 50.00<br>50.00 [50.00, 50.00] · 50.00 | 72.27 [71.59, 72.94] · 72.59<br>90.64 [90.26, 91.02] · 90.53<br>99.55 [99.44, 99.66] · 99.60 |
| unequal | d2 | 1.5 | 58.15 / 12.97 / 28.88<br>57.73 / 13.38 / 28.90 | 58.15 / 12.97 / 28.88<br>57.50 / 13.03 / 29.48 | 18.72 / 39.63 / 41.66<br>18.65 / 40.30 / 41.05 | 12.97 / 58.15 / 28.88<br>13.80 / 57.63 / 28.57 | 54.24 [53.49, 55.00] · 54.63<br>58.39 [57.84, 58.95] · 58.48<br>65.34 [64.87, 65.81] · 64.98 | 70.69 [69.91, 71.48] · 71.15<br>87.72 [87.20, 88.23] · 87.44<br>98.44 [98.27, 98.62] · 98.44 |
| unequal | c, d1 | 3.0 | 86.16 / 4.29 / 9.55<br>86.42 / 4.30 / 9.28 | 86.16 / 4.29 / 9.55<br>85.62 / 4.88 / 9.50 | 4.29 / 86.16 / 9.55<br>4.33 / 86.15 / 9.53 | 4.29 / 86.16 / 9.55<br>4.55 / 85.80 / 9.65 | 50.00 [50.00, 50.00] · 50.00<br>50.00 [50.00, 50.00] · 50.00<br>50.00 [50.00, 50.00] · 50.00 | 90.74 [90.35, 91.14] · 90.94<br>99.63 [99.54, 99.72] · 99.65<br>100.00 [100.00, 100.00] · 100.00 |
| unequal | d2 | 3.0 | 86.16 / 4.29 / 9.55<br>86.42 / 4.30 / 9.28 | 86.16 / 4.29 / 9.55<br>85.62 / 4.88 / 9.50 | 12.97 / 58.15 / 28.88<br>12.97 / 58.45 / 28.57 | 4.29 / 86.16 / 9.55<br>4.55 / 85.80 / 9.65 | 56.98 [56.50, 57.46] · 57.00<br>63.53 [63.05, 64.01] · 63.76<br>71.20 [70.81, 71.60] · 71.43 | 88.63 [88.15, 89.11] · 88.77<br>98.71 [98.54, 98.87] · 98.69<br>100.00 [100.00, 100.00] · 100.00 |

Pushing at someone else's obstacle after an act against the agent illustrates displaced aggression by construction. These choices cannot establish which rule people use. Each event bundles suddenness, act versus absence and who can reverse it. This design cannot identify the contribution of each feature.

## Carried state and reports

All agents observe Status, Belonging, Knowledge, Nest and the body. Each begins at 3. The last three stay there. Equal weights give two-level losses. With unequal weights, Status weighs 1 and loses three levels, while Belonging weighs 1.875 and loses two. The weighted score matches within both pairs. Neither blame nor the identity of the new obstacle's source enters choice.

- **o** carries nothing beyond observed levels. Precision is 4.
- **a** carries the weighted score, 13 or 20.875. Precision is four times the exponential of minus that score divided by 20.
- **b** uses the square root of that score as drive. Its preferred outcome is the largest fall in this distance. Precision is 4.
- **c** carries RAGE after R or SADNESS after S. While open, the channel adds the indicated bonus to the log prior for push or call respectively.
- **d1** carries that same channel paired with the hit need, always at full strength.
- **d2** carries the same pair and halves the bonus only for SADNESS after a Status loss. Both forms are stipulated possibilities.

For o, a and b, each unpleasant word rises with the score through its own threshold and floor. For the channel agents, pleasure falls with the score, anger follows RAGE, and sadness, exclusion and loneliness follow SADNESS. These are qualitative reporting rules. The choices use one-step expected free energy with the same perfectly observed outcomes and transitions. The policy prior enters separately from precision. Each uncertain repair also earns the information gained by observing its success or failure.

## A and B checks

Full seed replay reproduced the summary and all sampled actions byte for byte. Across 384 history-specific policies, the maximum absolute difference between library and independent closed-form probabilities was 3.3e-16 against 1e-11. The largest sampled choice and observer discrepancies were 2.12 and 0.71 percentage points, below the prespecified 5.34-point simulation bound. With bonus zero, all 48 channel cells matched plain exactly, including sampled actions.

[Protocol and limits](README.md) · [All cells and world counts](../../../results/v33/AB_CELLS.json) · [Checks and hashes](../../../results/v33/AB_VALIDITY.json)

The three actions, repair chances, effort costs, matching, precision formula and bonuses are design choices. The channel agents isolate the prior bonus. A combined confidence-and-channel agent and a learned rival remain outside the demonstration.

## C · Which windfall changes the next choice?

**Met for a.** The confidence agent becomes more likely to take the cost-free route. Improving the other need raises its probability by 0.53 percentage points with equal weights. With unequal weights the increase is 0.67 points after a Status loss and 0.35 after a Belonging loss. Restoring the original loss raises it by 5.09 and 7.73 points under equal and unequal weights respectively.

**Not met for b.** Both windfalls lower drive. Every obstacle action leaves needs where it found them, so the fall in drive from choosing any of them is zero. The probability of going round stays at 52.67%, a change of zero points. The plain agent o gives the same shares.

**Met for c, d1 and d2.** A gain elsewhere leaves the channel open and the policy unchanged. Restoring the hit need to its earlier level of 3 closes the channel and restores plain choice. At full strength and bonus 1.5, the probability of the favored act falls from 58.15% to 23.67%. All R and S cases end before a reference step. Whether unrelated good news leaves such a response intact in people remains an open question.

Rows pair the original B choice with two separate windfalls. **Other need** raises the untouched need to 4. **Restored** returns the hit need to 3. The two arrows in each score column list the original and those two alternatives in that order. Each choice cell gives **push / call or step back / go round** in percent, exact above simulated. The comparison reuses the original random draws. Equal probabilities therefore give identical observed counts.

| Weights | Agent | Bonus | Loss | Score | Shortfall | Before | Other need | Restored |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| equal | c, d1 | 0.75 | R Status | 13.0 → 12 → 5 | 7 → 6 → 5 | 39.63 / 18.72 / 41.66<br>39.83 / 18.88 / 41.30 | 39.63 / 18.72 / 41.66<br>39.83 / 18.88 / 41.30 | 23.67 / 23.67 / 52.67<br>23.85 / 23.32 / 52.83 |
| equal | c, d1 | 0.75 | R Belonging | 13.0 → 12 → 5 | 7 → 6 → 5 | 39.63 / 18.72 / 41.66<br>39.65 / 20.05 / 40.30 | 39.63 / 18.72 / 41.66<br>39.65 / 20.05 / 40.30 | 23.67 / 23.67 / 52.67<br>23.82 / 24.80 / 51.38 |
| equal | c, d1 | 0.75 | S Status | 13.0 → 12 → 5 | 7 → 6 → 5 | 18.72 / 39.63 / 41.66<br>20.30 / 39.42 / 40.27 | 18.72 / 39.63 / 41.66<br>20.30 / 39.42 / 40.27 | 23.67 / 23.67 / 52.67<br>25.02 / 24.18 / 50.80 |
| equal | c, d1 | 0.75 | S Belonging | 13.0 → 12 → 5 | 7 → 6 → 5 | 18.72 / 39.63 / 41.66<br>19.88 / 39.42 / 40.70 | 18.72 / 39.63 / 41.66<br>19.88 / 39.42 / 40.70 | 23.67 / 23.67 / 52.67<br>24.50 / 23.12 / 52.38 |
| equal | d2 | 0.75 | R Status | 13.0 → 12 → 5 | 7 → 6 → 5 | 39.63 / 18.72 / 41.66<br>39.83 / 18.88 / 41.30 | 39.63 / 18.72 / 41.66<br>39.83 / 18.88 / 41.30 | 23.67 / 23.67 / 52.67<br>23.85 / 23.32 / 52.83 |
| equal | d2 | 0.75 | R Belonging | 13.0 → 12 → 5 | 7 → 6 → 5 | 39.63 / 18.72 / 41.66<br>39.65 / 20.05 / 40.30 | 39.63 / 18.72 / 41.66<br>39.65 / 20.05 / 40.30 | 23.67 / 23.67 / 52.67<br>23.82 / 24.80 / 51.38 |
| equal | d2 | 0.75 | S Status | 13.0 → 12 → 5 | 7 → 6 → 5 | 21.37 / 31.09 / 47.55<br>22.88 / 31.70 / 45.42 | 21.37 / 31.09 / 47.55<br>22.88 / 31.70 / 45.42 | 23.67 / 23.67 / 52.67<br>25.02 / 24.18 / 50.80 |
| equal | d2 | 0.75 | S Belonging | 13.0 → 12 → 5 | 7 → 6 → 5 | 18.72 / 39.63 / 41.66<br>19.88 / 39.42 / 40.70 | 18.72 / 39.63 / 41.66<br>19.88 / 39.42 / 40.70 | 23.67 / 23.67 / 52.67<br>24.50 / 23.12 / 52.38 |
| equal | o, b | all | R Status | 13.0 → 12 → 5 | 7 → 6 → 5 | 23.67 / 23.67 / 52.67<br>23.85 / 23.32 / 52.83 | 23.67 / 23.67 / 52.67<br>23.85 / 23.32 / 52.83 | 23.67 / 23.67 / 52.67<br>23.85 / 23.32 / 52.83 |
| equal | o, b | all | R Belonging | 13.0 → 12 → 5 | 7 → 6 → 5 | 23.67 / 23.67 / 52.67<br>23.82 / 24.80 / 51.38 | 23.67 / 23.67 / 52.67<br>23.82 / 24.80 / 51.38 | 23.67 / 23.67 / 52.67<br>23.82 / 24.80 / 51.38 |
| equal | o, b | all | S Status | 13.0 → 12 → 5 | 7 → 6 → 5 | 23.67 / 23.67 / 52.67<br>25.02 / 24.18 / 50.80 | 23.67 / 23.67 / 52.67<br>25.02 / 24.18 / 50.80 | 23.67 / 23.67 / 52.67<br>25.02 / 24.18 / 50.80 |
| equal | o, b | all | S Belonging | 13.0 → 12 → 5 | 7 → 6 → 5 | 23.67 / 23.67 / 52.67<br>24.50 / 23.12 / 52.38 | 23.67 / 23.67 / 52.67<br>24.50 / 23.12 / 52.38 | 23.67 / 23.67 / 52.67<br>24.50 / 23.12 / 52.38 |
| equal | a | all | R Status | 13.0 → 12 → 5 | 7 → 6 → 5 | 28.42 / 28.42 / 43.16<br>29.00 / 28.27 / 42.73 | 28.16 / 28.16 / 43.68<br>28.75 / 28.05 / 43.20 | 25.88 / 25.88 / 48.25<br>26.48 / 25.65 / 47.88 |
| equal | a | all | R Belonging | 13.0 → 12 → 5 | 7 → 6 → 5 | 28.42 / 28.42 / 43.16<br>28.55 / 29.75 / 41.70 | 28.16 / 28.16 / 43.68<br>28.40 / 29.53 / 42.08 | 25.88 / 25.88 / 48.25<br>26.02 / 26.82 / 47.15 |
| equal | a | all | S Status | 13.0 → 12 → 5 | 7 → 6 → 5 | 28.42 / 28.42 / 43.16<br>29.73 / 28.60 / 41.67 | 28.16 / 28.16 / 43.68<br>29.35 / 28.55 / 42.10 | 25.88 / 25.88 / 48.25<br>27.25 / 26.62 / 46.12 |
| equal | a | all | S Belonging | 13.0 → 12 → 5 | 7 → 6 → 5 | 28.42 / 28.42 / 43.16<br>29.30 / 28.50 / 42.20 | 28.16 / 28.16 / 43.68<br>29.05 / 28.27 / 42.67 | 25.88 / 25.88 / 48.25<br>26.70 / 25.82 / 47.48 |
| equal | c, d1 | 1.5 | R Status | 13.0 → 12 → 5 | 7 → 6 → 5 | 58.15 / 12.97 / 28.88<br>58.52 / 12.62 / 28.85 | 58.15 / 12.97 / 28.88<br>58.52 / 12.62 / 28.85 | 23.67 / 23.67 / 52.67<br>23.85 / 23.32 / 52.83 |
| equal | c, d1 | 1.5 | R Belonging | 13.0 → 12 → 5 | 7 → 6 → 5 | 58.15 / 12.97 / 28.88<br>59.50 / 12.38 / 28.12 | 58.15 / 12.97 / 28.88<br>59.50 / 12.38 / 28.12 | 23.67 / 23.67 / 52.67<br>23.82 / 24.80 / 51.38 |
| equal | c, d1 | 1.5 | S Status | 13.0 → 12 → 5 | 7 → 6 → 5 | 12.97 / 58.15 / 28.88<br>13.65 / 58.90 / 27.45 | 12.97 / 58.15 / 28.88<br>13.65 / 58.90 / 27.45 | 23.67 / 23.67 / 52.67<br>25.02 / 24.18 / 50.80 |
| equal | c, d1 | 1.5 | S Belonging | 13.0 → 12 → 5 | 7 → 6 → 5 | 12.97 / 58.15 / 28.88<br>14.18 / 58.10 / 27.73 | 12.97 / 58.15 / 28.88<br>14.18 / 58.10 / 27.73 | 23.67 / 23.67 / 52.67<br>24.50 / 23.12 / 52.38 |
| equal | d2 | 1.5 | R Status | 13.0 → 12 → 5 | 7 → 6 → 5 | 58.15 / 12.97 / 28.88<br>58.52 / 12.62 / 28.85 | 58.15 / 12.97 / 28.88<br>58.52 / 12.62 / 28.85 | 23.67 / 23.67 / 52.67<br>23.85 / 23.32 / 52.83 |
| equal | d2 | 1.5 | R Belonging | 13.0 → 12 → 5 | 7 → 6 → 5 | 58.15 / 12.97 / 28.88<br>59.50 / 12.38 / 28.12 | 58.15 / 12.97 / 28.88<br>59.50 / 12.38 / 28.12 | 23.67 / 23.67 / 52.67<br>23.82 / 24.80 / 51.38 |
| equal | d2 | 1.5 | S Status | 13.0 → 12 → 5 | 7 → 6 → 5 | 18.72 / 39.63 / 41.66<br>20.30 / 39.42 / 40.27 | 18.72 / 39.63 / 41.66<br>20.30 / 39.42 / 40.27 | 23.67 / 23.67 / 52.67<br>25.02 / 24.18 / 50.80 |
| equal | d2 | 1.5 | S Belonging | 13.0 → 12 → 5 | 7 → 6 → 5 | 12.97 / 58.15 / 28.88<br>14.18 / 58.10 / 27.73 | 12.97 / 58.15 / 28.88<br>14.18 / 58.10 / 27.73 | 23.67 / 23.67 / 52.67<br>24.50 / 23.12 / 52.38 |
| equal | c, d1 | 3.0 | R Status | 13.0 → 12 → 5 | 7 → 6 → 5 | 86.16 / 4.29 / 9.55<br>86.70 / 4.28 / 9.03 | 86.16 / 4.29 / 9.55<br>86.70 / 4.28 / 9.03 | 23.67 / 23.67 / 52.67<br>23.85 / 23.32 / 52.83 |
| equal | c, d1 | 3.0 | R Belonging | 13.0 → 12 → 5 | 7 → 6 → 5 | 86.16 / 4.29 / 9.55<br>85.95 / 4.40 / 9.65 | 86.16 / 4.29 / 9.55<br>85.95 / 4.40 / 9.65 | 23.67 / 23.67 / 52.67<br>23.82 / 24.80 / 51.38 |
| equal | c, d1 | 3.0 | S Status | 13.0 → 12 → 5 | 7 → 6 → 5 | 4.29 / 86.16 / 9.55<br>4.60 / 86.00 / 9.40 | 4.29 / 86.16 / 9.55<br>4.60 / 86.00 / 9.40 | 23.67 / 23.67 / 52.67<br>25.02 / 24.18 / 50.80 |
| equal | c, d1 | 3.0 | S Belonging | 13.0 → 12 → 5 | 7 → 6 → 5 | 4.29 / 86.16 / 9.55<br>4.83 / 85.97 / 9.20 | 4.29 / 86.16 / 9.55<br>4.83 / 85.97 / 9.20 | 23.67 / 23.67 / 52.67<br>24.50 / 23.12 / 52.38 |
| equal | d2 | 3.0 | R Status | 13.0 → 12 → 5 | 7 → 6 → 5 | 86.16 / 4.29 / 9.55<br>86.70 / 4.28 / 9.03 | 86.16 / 4.29 / 9.55<br>86.70 / 4.28 / 9.03 | 23.67 / 23.67 / 52.67<br>23.85 / 23.32 / 52.83 |
| equal | d2 | 3.0 | R Belonging | 13.0 → 12 → 5 | 7 → 6 → 5 | 86.16 / 4.29 / 9.55<br>85.95 / 4.40 / 9.65 | 86.16 / 4.29 / 9.55<br>85.95 / 4.40 / 9.65 | 23.67 / 23.67 / 52.67<br>23.82 / 24.80 / 51.38 |
| equal | d2 | 3.0 | S Status | 13.0 → 12 → 5 | 7 → 6 → 5 | 12.97 / 58.15 / 28.88<br>13.65 / 58.90 / 27.45 | 12.97 / 58.15 / 28.88<br>13.65 / 58.90 / 27.45 | 23.67 / 23.67 / 52.67<br>25.02 / 24.18 / 50.80 |
| equal | d2 | 3.0 | S Belonging | 13.0 → 12 → 5 | 7 → 6 → 5 | 4.29 / 86.16 / 9.55<br>4.83 / 85.97 / 9.20 | 4.29 / 86.16 / 9.55<br>4.83 / 85.97 / 9.20 | 23.67 / 23.67 / 52.67<br>24.50 / 23.12 / 52.38 |
| unequal | c, d1 | 0.75 | R Status | 20.875 → 19 → 5.875 | 8 → 7 → 5 | 39.63 / 18.72 / 41.66<br>38.80 / 19.10 / 42.10 | 39.63 / 18.72 / 41.66<br>38.80 / 19.10 / 42.10 | 23.67 / 23.67 / 52.67<br>23.30 / 23.90 / 52.80 |
| unequal | c, d1 | 0.75 | R Belonging | 20.875 → 19.875 → 5.875 | 7 → 6 → 5 | 39.63 / 18.72 / 41.66<br>39.08 / 18.65 / 42.27 | 39.63 / 18.72 / 41.66<br>39.08 / 18.65 / 42.27 | 23.67 / 23.67 / 52.67<br>23.40 / 23.65 / 52.95 |
| unequal | c, d1 | 0.75 | S Status | 20.875 → 19 → 5.875 | 8 → 7 → 5 | 18.72 / 39.63 / 41.66<br>18.65 / 40.30 / 41.05 | 18.72 / 39.63 / 41.66<br>18.65 / 40.30 / 41.05 | 23.67 / 23.67 / 52.67<br>23.48 / 24.05 / 52.48 |
| unequal | c, d1 | 0.75 | S Belonging | 20.875 → 19.875 → 5.875 | 7 → 6 → 5 | 18.72 / 39.63 / 41.66<br>19.90 / 38.38 / 41.73 | 18.72 / 39.63 / 41.66<br>19.90 / 38.38 / 41.73 | 23.67 / 23.67 / 52.67<br>25.30 / 21.98 / 52.73 |
| unequal | d2 | 0.75 | R Status | 20.875 → 19 → 5.875 | 8 → 7 → 5 | 39.63 / 18.72 / 41.66<br>38.80 / 19.10 / 42.10 | 39.63 / 18.72 / 41.66<br>38.80 / 19.10 / 42.10 | 23.67 / 23.67 / 52.67<br>23.30 / 23.90 / 52.80 |
| unequal | d2 | 0.75 | R Belonging | 20.875 → 19.875 → 5.875 | 7 → 6 → 5 | 39.63 / 18.72 / 41.66<br>39.08 / 18.65 / 42.27 | 39.63 / 18.72 / 41.66<br>39.08 / 18.65 / 42.27 | 23.67 / 23.67 / 52.67<br>23.40 / 23.65 / 52.95 |
| unequal | d2 | 0.75 | S Status | 20.875 → 19 → 5.875 | 8 → 7 → 5 | 21.37 / 31.09 / 47.55<br>21.23 / 31.77 / 47.00 | 21.37 / 31.09 / 47.55<br>21.23 / 31.77 / 47.00 | 23.67 / 23.67 / 52.67<br>23.48 / 24.05 / 52.48 |
| unequal | d2 | 0.75 | S Belonging | 20.875 → 19.875 → 5.875 | 7 → 6 → 5 | 18.72 / 39.63 / 41.66<br>19.90 / 38.38 / 41.73 | 18.72 / 39.63 / 41.66<br>19.90 / 38.38 / 41.73 | 23.67 / 23.67 / 52.67<br>25.30 / 21.98 / 52.73 |
| unequal | o, b | all | R Status | 20.875 → 19 → 5.875 | 8 → 7 → 5 | 23.67 / 23.67 / 52.67<br>23.30 / 23.90 / 52.80 | 23.67 / 23.67 / 52.67<br>23.30 / 23.90 / 52.80 | 23.67 / 23.67 / 52.67<br>23.30 / 23.90 / 52.80 |
| unequal | o, b | all | R Belonging | 20.875 → 19.875 → 5.875 | 7 → 6 → 5 | 23.67 / 23.67 / 52.67<br>23.40 / 23.65 / 52.95 | 23.67 / 23.67 / 52.67<br>23.40 / 23.65 / 52.95 | 23.67 / 23.67 / 52.67<br>23.40 / 23.65 / 52.95 |
| unequal | o, b | all | S Status | 20.875 → 19 → 5.875 | 8 → 7 → 5 | 23.67 / 23.67 / 52.67<br>23.48 / 24.05 / 52.48 | 23.67 / 23.67 / 52.67<br>23.48 / 24.05 / 52.48 | 23.67 / 23.67 / 52.67<br>23.48 / 24.05 / 52.48 |
| unequal | o, b | all | S Belonging | 20.875 → 19.875 → 5.875 | 7 → 6 → 5 | 23.67 / 23.67 / 52.67<br>25.30 / 21.98 / 52.73 | 23.67 / 23.67 / 52.67<br>25.30 / 21.98 / 52.73 | 23.67 / 23.67 / 52.67<br>25.30 / 21.98 / 52.73 |
| unequal | a | all | R Status | 20.875 → 19 → 5.875 | 8 → 7 → 5 | 30.07 / 30.07 / 39.86<br>29.60 / 30.15 / 40.25 | 29.74 / 29.74 / 40.52<br>29.15 / 29.80 / 41.05 | 26.21 / 26.21 / 47.58<br>25.68 / 26.42 / 47.90 |
| unequal | a | all | R Belonging | 20.875 → 19.875 → 5.875 | 7 → 6 → 5 | 30.07 / 30.07 / 39.86<br>29.83 / 29.68 / 40.50 | 29.90 / 29.90 / 40.20<br>29.65 / 29.60 / 40.75 | 26.21 / 26.21 / 47.58<br>25.90 / 26.27 / 47.83 |
| unequal | a | all | S Status | 20.875 → 19 → 5.875 | 8 → 7 → 5 | 30.07 / 30.07 / 39.86<br>30.02 / 30.57 / 39.40 | 29.74 / 29.74 / 40.52<br>29.73 / 30.25 / 40.02 | 26.21 / 26.21 / 47.58<br>26.12 / 26.85 / 47.02 |
| unequal | a | all | S Belonging | 20.875 → 19.875 → 5.875 | 7 → 6 → 5 | 30.07 / 30.07 / 39.86<br>30.65 / 29.77 / 39.58 | 29.90 / 29.90 / 40.20<br>30.52 / 29.55 / 39.92 | 26.21 / 26.21 / 47.58<br>27.30 / 25.15 / 47.55 |
| unequal | c, d1 | 1.5 | R Status | 20.875 → 19 → 5.875 | 8 → 7 → 5 | 58.15 / 12.97 / 28.88<br>57.73 / 13.38 / 28.90 | 58.15 / 12.97 / 28.88<br>57.73 / 13.38 / 28.90 | 23.67 / 23.67 / 52.67<br>23.30 / 23.90 / 52.80 |
| unequal | c, d1 | 1.5 | R Belonging | 20.875 → 19.875 → 5.875 | 7 → 6 → 5 | 58.15 / 12.97 / 28.88<br>57.50 / 13.03 / 29.48 | 58.15 / 12.97 / 28.88<br>57.50 / 13.03 / 29.48 | 23.67 / 23.67 / 52.67<br>23.40 / 23.65 / 52.95 |
| unequal | c, d1 | 1.5 | S Status | 20.875 → 19 → 5.875 | 8 → 7 → 5 | 12.97 / 58.15 / 28.88<br>12.97 / 58.45 / 28.57 | 12.97 / 58.15 / 28.88<br>12.97 / 58.45 / 28.57 | 23.67 / 23.67 / 52.67<br>23.48 / 24.05 / 52.48 |
| unequal | c, d1 | 1.5 | S Belonging | 20.875 → 19.875 → 5.875 | 7 → 6 → 5 | 12.97 / 58.15 / 28.88<br>13.80 / 57.63 / 28.57 | 12.97 / 58.15 / 28.88<br>13.80 / 57.63 / 28.57 | 23.67 / 23.67 / 52.67<br>25.30 / 21.98 / 52.73 |
| unequal | d2 | 1.5 | R Status | 20.875 → 19 → 5.875 | 8 → 7 → 5 | 58.15 / 12.97 / 28.88<br>57.73 / 13.38 / 28.90 | 58.15 / 12.97 / 28.88<br>57.73 / 13.38 / 28.90 | 23.67 / 23.67 / 52.67<br>23.30 / 23.90 / 52.80 |
| unequal | d2 | 1.5 | R Belonging | 20.875 → 19.875 → 5.875 | 7 → 6 → 5 | 58.15 / 12.97 / 28.88<br>57.50 / 13.03 / 29.48 | 58.15 / 12.97 / 28.88<br>57.50 / 13.03 / 29.48 | 23.67 / 23.67 / 52.67<br>23.40 / 23.65 / 52.95 |
| unequal | d2 | 1.5 | S Status | 20.875 → 19 → 5.875 | 8 → 7 → 5 | 18.72 / 39.63 / 41.66<br>18.65 / 40.30 / 41.05 | 18.72 / 39.63 / 41.66<br>18.65 / 40.30 / 41.05 | 23.67 / 23.67 / 52.67<br>23.48 / 24.05 / 52.48 |
| unequal | d2 | 1.5 | S Belonging | 20.875 → 19.875 → 5.875 | 7 → 6 → 5 | 12.97 / 58.15 / 28.88<br>13.80 / 57.63 / 28.57 | 12.97 / 58.15 / 28.88<br>13.80 / 57.63 / 28.57 | 23.67 / 23.67 / 52.67<br>25.30 / 21.98 / 52.73 |
| unequal | c, d1 | 3.0 | R Status | 20.875 → 19 → 5.875 | 8 → 7 → 5 | 86.16 / 4.29 / 9.55<br>86.42 / 4.30 / 9.28 | 86.16 / 4.29 / 9.55<br>86.42 / 4.30 / 9.28 | 23.67 / 23.67 / 52.67<br>23.30 / 23.90 / 52.80 |
| unequal | c, d1 | 3.0 | R Belonging | 20.875 → 19.875 → 5.875 | 7 → 6 → 5 | 86.16 / 4.29 / 9.55<br>85.62 / 4.88 / 9.50 | 86.16 / 4.29 / 9.55<br>85.62 / 4.88 / 9.50 | 23.67 / 23.67 / 52.67<br>23.40 / 23.65 / 52.95 |
| unequal | c, d1 | 3.0 | S Status | 20.875 → 19 → 5.875 | 8 → 7 → 5 | 4.29 / 86.16 / 9.55<br>4.33 / 86.15 / 9.53 | 4.29 / 86.16 / 9.55<br>4.33 / 86.15 / 9.53 | 23.67 / 23.67 / 52.67<br>23.48 / 24.05 / 52.48 |
| unequal | c, d1 | 3.0 | S Belonging | 20.875 → 19.875 → 5.875 | 7 → 6 → 5 | 4.29 / 86.16 / 9.55<br>4.55 / 85.80 / 9.65 | 4.29 / 86.16 / 9.55<br>4.55 / 85.80 / 9.65 | 23.67 / 23.67 / 52.67<br>25.30 / 21.98 / 52.73 |
| unequal | d2 | 3.0 | R Status | 20.875 → 19 → 5.875 | 8 → 7 → 5 | 86.16 / 4.29 / 9.55<br>86.42 / 4.30 / 9.28 | 86.16 / 4.29 / 9.55<br>86.42 / 4.30 / 9.28 | 23.67 / 23.67 / 52.67<br>23.30 / 23.90 / 52.80 |
| unequal | d2 | 3.0 | R Belonging | 20.875 → 19.875 → 5.875 | 7 → 6 → 5 | 86.16 / 4.29 / 9.55<br>85.62 / 4.88 / 9.50 | 86.16 / 4.29 / 9.55<br>85.62 / 4.88 / 9.50 | 23.67 / 23.67 / 52.67<br>23.40 / 23.65 / 52.95 |
| unequal | d2 | 3.0 | S Status | 20.875 → 19 → 5.875 | 8 → 7 → 5 | 12.97 / 58.15 / 28.88<br>12.97 / 58.45 / 28.57 | 12.97 / 58.15 / 28.88<br>12.97 / 58.45 / 28.57 | 23.67 / 23.67 / 52.67<br>23.48 / 24.05 / 52.48 |
| unequal | d2 | 3.0 | S Belonging | 20.875 → 19.875 → 5.875 | 7 → 6 → 5 | 4.29 / 86.16 / 9.55<br>4.55 / 85.80 / 9.65 | 4.29 / 86.16 / 9.55<br>4.55 / 85.80 / 9.65 | 23.67 / 23.67 / 52.67<br>25.30 / 21.98 / 52.73 |

Full seed replay reproduced both windfalls byte for byte. The independent calculation agreed to 2.2e-16 in absolute probability over 384 policies. The largest difference between sampled and exact shares was 2.12 percentage points. All 48 zero-bonus channel cases matched plain exactly. The measured runs and setup allowance for A–C total 17.30 CPU-seconds against the two-hour allocation.

[Paired windfall cells](../../../results/v33/C_CELLS.json) · [Checks and hashes](../../../results/v33/C_VALIDITY.json)

## D · How large a leftover could the diary rule see?

A typed leftover means that criticism in one report adds to anger in the next, while being ignored adds to exclusion. The real row gave neither leg across 20,905 pairs from 1,678 people. When the target report was quiet, the anger difference was negative. These simulations were designed with those results in view.

**False alarms.** D0 0/20, D1 0/20, D3 0/20. No tested control reached the two-alarm threshold.

**What the row could see.** .05 (1/20), .10 (3/20), .20 (13/20), .30 (20/20), .40 (20/20). The first size to reach 16 of 20 was .30. The real row’s “neither” speaks against a typed leftover of .30 or larger across the gaps this diary has, and says nothing about a smaller one.

**Hiding.** Adding typed friction to a .20 leftover changed the double count from 13 to 0. Typed friction can hide a typed leftover in this form. The two forward intervals alone cleared zero in the planted directions in 20 of 20 D6 diaries.

**Which form to trust.** Each form has a world that fools it, with an unmeasured typed day setting misleading the forward contrast and typed friction alongside a genuine leftover misleading the difference. For anger, the forward contrast and difference respectively are means with standard errors in parentheses. D8 gave +0.133 (0.010) and −0.014 (0.011). D6 gave +0.202 (0.009) and −0.073 (0.010).

### Readings on the made diaries

Each row describes one maker. The pair count averages whole diaries. Each group of five counts gives **both legs / anger only / exclusion only / neither / not estimable**. Anger must clear zero upwards and exclusion downwards. All uses every pair. Clean keeps pairs with all four unpleasant features at 1 on the target side in each direction, for the first ten diaries.

**After the fact.** The last column counts diaries with all three real signs together. On all pairs the forward anger coefficient for criticism is within .05 of zero and its mirror is positive. On clean pairs the anger difference is negative. These counts show compatibility. They do not select a maker.

| Cell | Added to plain | Mean pairs | All | Clean | Three signs |
| --- | --- | --- | --- | --- | --- |
| D0 | Plain | 20,869 | 0 / 1 / 2 / 17 / 0 | 0 / 0 / 0 / 10 / 0 | 5/10 |
| D2 .20 | Typed carry | 21,092 | 13 / 6 / 1 / 0 / 0 | 1 / 3 / 0 / 6 / 0 | 0/10 |
| D2 .30 | Typed carry | 20,861 | 20 / 0 / 0 / 0 / 0 | 4 / 2 / 3 / 1 / 0 | 0/10 |
| D5 | Typed friction | 20,824 | 0 / 0 / 0 / 20 / 0 | 0 / 0 / 0 / 10 / 0 | 10/10 |
| D6 | Carry .20 and typed friction | 20,887 | 0 / 0 / 0 / 20 / 0 | 0 / 0 / 0 / 10 / 0 | 0/10 |
| D8 | Hidden day setting | 20,827 | 0 / 0 / 0 / 20 / 0 | 0 / 0 / 2 / 8 / 0 | 0/10 |
| D1 | One number | 20,834 | 0 / 0 / 0 / 20 / 0 | 0 / 1 / 0 / 9 / 0 | 0/10 |
| D4 | Shared friction | 20,911 | 0 / 0 / 1 / 19 / 0 | 0 / 1 / 1 / 8 / 0 | 5/10 |
| D3 | Moved floors | 21,010 | 0 / 4 / 1 / 15 / 0 | 0 / 2 / 1 / 7 / 0 | 1/10 |
| D2 .10 | Typed carry | 20,830 | 3 / 4 / 4 / 9 / 0 | 1 / 2 / 3 / 4 / 0 | 1/10 |
| D2 .05 | Typed carry | 20,927 | 1 / 4 / 2 / 13 / 0 | 0 / 2 / 1 / 7 / 0 | 2/10 |
| D2 .40 | Typed carry | 20,988 | 20 / 0 / 0 / 0 / 0 | 8 / 1 / 1 / 0 / 0 | 0/10 |
| D7 2x | Carry .10, twice the days | 42,008 | 4 / 4 / 2 / 0 / 0 | 0 / 3 / 2 / 5 / 0 | 0/10 |
| D7 4x | Carry .10, four times the days | 83,399 | 8 / 1 / 1 / 0 / 0 | 4 / 1 / 2 / 3 / 0 | 0/10 |

### All pairs

Bold rows give the saved real estimates. Each made entry gives the mean and sample standard deviation in parentheses on the ordered scale. The arrows indicate earlier to later (→) and later to earlier (←). Criticism is its source coefficient. Contrast subtracts the source coefficient for being ignored. Difference subtracts the mirror contrast from the forward contrast. The counts above give the denominators.

| Diary | Feeling | Criticism → | Criticism ← | Contrast → | Contrast ← | Difference |
| --- | --- | --- | --- | --- | --- | --- |
| **Real** | Anger | **−0.029** | **+0.074** | **−0.067** | **+0.062** | **−0.130** |
| D0 | Anger | −0.002 (0.031) | +0.008 (0.026) | −0.008 (0.043) | +0.002 (0.045) | −0.010 (0.064) |
| D2 .20 | Anger | +0.203 (0.022) | +0.005 (0.022) | +0.199 (0.033) | +0.005 (0.036) | +0.194 (0.043) |
| D2 .30 | Anger | +0.307 (0.022) | +0.030 (0.022) | +0.303 (0.037) | +0.027 (0.042) | +0.276 (0.052) |
| D5 | Anger | +0.012 (0.026) | +0.236 (0.033) | +0.007 (0.048) | +0.255 (0.046) | −0.247 (0.069) |
| D6 | Anger | +0.206 (0.020) | +0.251 (0.023) | +0.202 (0.039) | +0.274 (0.029) | −0.073 (0.043) |
| D8 | Anger | +0.135 (0.028) | +0.135 (0.029) | +0.133 (0.043) | +0.147 (0.036) | −0.014 (0.049) |
| D1 | Anger | +0.059 (0.025) | +0.005 (0.029) | +0.039 (0.040) | +0.017 (0.042) | +0.023 (0.038) |
| D4 | Anger | −0.011 (0.026) | +0.126 (0.033) | −0.007 (0.034) | +0.004 (0.056) | −0.011 (0.058) |
| D3 | Anger | +0.064 (0.018) | −0.002 (0.016) | +0.035 (0.030) | −0.004 (0.037) | +0.039 (0.051) |
| D2 .10 | Anger | +0.094 (0.032) | +0.008 (0.028) | +0.088 (0.049) | +0.002 (0.048) | +0.087 (0.076) |
| D2 .05 | Anger | +0.047 (0.034) | +0.005 (0.025) | +0.047 (0.054) | −0.006 (0.044) | +0.053 (0.081) |
| D2 .40 | Anger | +0.396 (0.022) | +0.042 (0.024) | +0.398 (0.041) | +0.050 (0.045) | +0.349 (0.064) |
| D7 2x | Anger | +0.093 (0.021) | +0.007 (0.010) | +0.103 (0.035) | +0.014 (0.020) | +0.089 (0.038) |
| D7 4x | Anger | +0.102 (0.012) | +0.007 (0.013) | +0.102 (0.015) | +0.002 (0.022) | +0.100 (0.034) |
| **Real** | Exclusion | **+0.018** | **+0.045** | **−0.027** | **−0.034** | **+0.007** |
| D0 | Exclusion | +0.002 (0.043) | +0.002 (0.041) | +0.011 (0.058) | +0.004 (0.057) | +0.006 (0.080) |
| D2 .20 | Exclusion | +0.010 (0.039) | −0.002 (0.032) | −0.186 (0.055) | −0.029 (0.043) | −0.156 (0.079) |
| D2 .30 | Exclusion | −0.004 (0.039) | −0.008 (0.022) | −0.312 (0.056) | −0.042 (0.035) | −0.271 (0.065) |
| D5 | Exclusion | −0.003 (0.032) | −0.025 (0.031) | −0.004 (0.040) | −0.275 (0.047) | +0.271 (0.062) |
| D6 | Exclusion | +0.004 (0.027) | −0.025 (0.039) | −0.205 (0.053) | −0.299 (0.053) | +0.093 (0.056) |
| D8 | Exclusion | −0.008 (0.030) | +0.007 (0.033) | −0.141 (0.047) | −0.125 (0.059) | −0.016 (0.074) |
| D1 | Exclusion | +0.134 (0.030) | +0.016 (0.030) | +0.083 (0.046) | +0.018 (0.044) | +0.065 (0.054) |
| D4 | Exclusion | −0.004 (0.044) | +0.140 (0.028) | −0.002 (0.066) | +0.018 (0.051) | −0.020 (0.085) |
| D3 | Exclusion | +0.126 (0.062) | +0.007 (0.053) | +0.071 (0.104) | +0.008 (0.079) | +0.063 (0.117) |
| D2 .10 | Exclusion | +0.011 (0.032) | +0.006 (0.040) | −0.102 (0.047) | −0.005 (0.048) | −0.097 (0.061) |
| D2 .05 | Exclusion | −0.011 (0.032) | +0.004 (0.035) | −0.058 (0.047) | −0.008 (0.053) | −0.050 (0.083) |
| D2 .40 | Exclusion | +0.000 (0.032) | −0.009 (0.030) | −0.399 (0.040) | −0.056 (0.040) | −0.343 (0.065) |
| D7 2x | Exclusion | −0.002 (0.023) | +0.009 (0.023) | −0.095 (0.041) | +0.003 (0.038) | −0.098 (0.034) |
| D7 4x | Exclusion | +0.001 (0.015) | −0.005 (0.013) | −0.112 (0.028) | −0.015 (0.021) | −0.097 (0.022) |

### Quiet target reports

Bold rows give the saved real estimates. Each made entry gives the mean and sample standard deviation in parentheses on the ordered scale. The arrows indicate earlier to later (→) and later to earlier (←). Criticism is its source coefficient. Contrast subtracts the source coefficient for being ignored. Difference subtracts the mirror contrast from the forward contrast. The counts above give the denominators.

| Diary | Feeling | Criticism → | Criticism ← | Contrast → | Contrast ← | Difference |
| --- | --- | --- | --- | --- | --- | --- |
| **Real** | Anger | **−0.021** | **+0.086** | **−0.097** | **+0.122** | **−0.219** |
| D0 | Anger | −0.003 (0.061) | +0.012 (0.056) | −0.000 (0.098) | +0.038 (0.104) | −0.038 (0.139) |
| D2 .20 | Anger | +0.198 (0.024) | +0.032 (0.059) | +0.166 (0.063) | +0.033 (0.078) | +0.133 (0.108) |
| D2 .30 | Anger | +0.273 (0.057) | +0.035 (0.051) | +0.261 (0.075) | +0.053 (0.098) | +0.208 (0.123) |
| D5 | Anger | −0.000 (0.045) | +0.277 (0.052) | +0.004 (0.113) | +0.308 (0.043) | −0.304 (0.117) |
| D6 | Anger | +0.206 (0.038) | +0.303 (0.066) | +0.224 (0.080) | +0.333 (0.090) | −0.109 (0.126) |
| D8 | Anger | +0.188 (0.061) | +0.161 (0.052) | +0.171 (0.081) | +0.190 (0.081) | −0.019 (0.094) |
| D1 | Anger | +0.060 (0.049) | −0.010 (0.061) | +0.043 (0.074) | −0.014 (0.091) | +0.057 (0.105) |
| D4 | Anger | −0.009 (0.068) | +0.150 (0.057) | +0.021 (0.110) | −0.013 (0.079) | +0.034 (0.130) |
| D3 | Anger | +0.050 (0.035) | −0.023 (0.021) | −0.003 (0.062) | −0.034 (0.055) | +0.032 (0.093) |
| D2 .10 | Anger | +0.119 (0.052) | −0.001 (0.052) | +0.133 (0.078) | −0.005 (0.111) | +0.138 (0.126) |
| D2 .05 | Anger | +0.040 (0.078) | +0.008 (0.050) | +0.028 (0.113) | −0.016 (0.086) | +0.044 (0.148) |
| D2 .40 | Anger | +0.397 (0.029) | +0.035 (0.037) | +0.404 (0.053) | +0.053 (0.085) | +0.351 (0.105) |
| D7 2x | Anger | +0.086 (0.042) | +0.010 (0.022) | +0.109 (0.071) | +0.024 (0.026) | +0.085 (0.071) |
| D7 4x | Anger | +0.094 (0.029) | +0.001 (0.022) | +0.096 (0.032) | −0.008 (0.029) | +0.104 (0.046) |
| **Real** | Exclusion | **−0.018** | **+0.026** | **+0.013** | **−0.025** | **+0.038** |
| D0 | Exclusion | +0.019 (0.047) | −0.002 (0.073) | +0.012 (0.082) | +0.016 (0.122) | −0.004 (0.123) |
| D2 .20 | Exclusion | +0.070 (0.077) | −0.021 (0.066) | −0.119 (0.142) | −0.075 (0.112) | −0.044 (0.157) |
| D2 .30 | Exclusion | −0.049 (0.055) | −0.014 (0.041) | −0.332 (0.103) | −0.025 (0.065) | −0.307 (0.105) |
| D5 | Exclusion | −0.009 (0.045) | −0.060 (0.052) | −0.003 (0.048) | −0.337 (0.087) | +0.334 (0.089) |
| D6 | Exclusion | +0.023 (0.066) | −0.012 (0.068) | −0.182 (0.126) | −0.317 (0.117) | +0.136 (0.099) |
| D8 | Exclusion | −0.047 (0.061) | +0.030 (0.046) | −0.228 (0.085) | −0.123 (0.076) | −0.105 (0.110) |
| D1 | Exclusion | +0.137 (0.056) | +0.014 (0.037) | +0.069 (0.097) | +0.053 (0.075) | +0.016 (0.128) |
| D4 | Exclusion | −0.008 (0.076) | +0.143 (0.064) | +0.001 (0.104) | −0.035 (0.128) | +0.036 (0.175) |
| D3 | Exclusion | +0.148 (0.147) | −0.014 (0.103) | +0.136 (0.209) | +0.018 (0.209) | +0.119 (0.322) |
| D2 .10 | Exclusion | +0.005 (0.085) | +0.032 (0.081) | −0.115 (0.128) | +0.032 (0.120) | −0.148 (0.172) |
| D2 .05 | Exclusion | −0.008 (0.076) | −0.010 (0.067) | −0.038 (0.076) | −0.009 (0.104) | −0.029 (0.148) |
| D2 .40 | Exclusion | −0.009 (0.052) | −0.009 (0.082) | −0.418 (0.072) | −0.052 (0.111) | −0.366 (0.112) |
| D7 2x | Exclusion | +0.002 (0.073) | −0.011 (0.037) | −0.095 (0.098) | −0.029 (0.058) | −0.066 (0.094) |
| D7 4x | Exclusion | +0.002 (0.021) | −0.002 (0.020) | −0.112 (0.041) | −0.006 (0.037) | −0.106 (0.040) |

### D6 · Forward contrast alone

Each row gives one diary and cut. Brackets give the operator’s 95% interval for criticism less being ignored, without mirror subtraction.

| Diary | Cut | Anger | Exclusion |
| --- | --- | --- | --- |
| 1 | all | +0.156 [+0.076, +0.236] | −0.237 [−0.330, −0.144] |
| 1 | clean | +0.197 [+0.043, +0.351] | −0.183 [−0.361, −0.005] |
| 2 | all | +0.224 [+0.142, +0.307] | −0.182 [−0.279, −0.084] |
| 2 | clean | +0.220 [+0.075, +0.365] | −0.173 [−0.373, +0.027] |
| 3 | all | +0.248 [+0.172, +0.324] | −0.174 [−0.262, −0.086] |
| 3 | clean | +0.364 [+0.201, +0.527] | −0.088 [−0.257, +0.082] |
| 4 | all | +0.208 [+0.127, +0.289] | −0.230 [−0.325, −0.134] |
| 4 | clean | +0.216 [+0.054, +0.378] | −0.169 [−0.357, +0.020] |
| 5 | all | +0.218 [+0.133, +0.303] | −0.329 [−0.430, −0.227] |
| 5 | clean | +0.309 [+0.147, +0.472] | −0.298 [−0.480, −0.115] |
| 6 | all | +0.172 [+0.094, +0.250] | −0.213 [−0.313, −0.113] |
| 6 | clean | +0.158 [+0.001, +0.314] | −0.371 [−0.545, −0.198] |
| 7 | all | +0.173 [+0.095, +0.250] | −0.217 [−0.317, −0.117] |
| 7 | clean | +0.101 [−0.064, +0.267] | −0.087 [−0.279, +0.106] |
| 8 | all | +0.188 [+0.108, +0.269] | −0.234 [−0.335, −0.134] |
| 8 | clean | +0.198 [+0.026, +0.370] | −0.020 [−0.218, +0.178] |
| 9 | all | +0.245 [+0.159, +0.331] | −0.143 [−0.246, −0.041] |
| 9 | clean | +0.309 [+0.142, +0.476] | −0.061 [−0.242, +0.121] |
| 10 | all | +0.208 [+0.133, +0.283] | −0.295 [−0.391, −0.198] |
| 10 | clean | +0.169 [−0.001, +0.339] | −0.370 [−0.563, −0.177] |
| 11 | all | +0.265 [+0.187, +0.344] | −0.137 [−0.231, −0.044] |
| 12 | all | +0.149 [+0.075, +0.224] | −0.238 [−0.331, −0.145] |
| 13 | all | +0.195 [+0.116, +0.273] | −0.200 [−0.296, −0.103] |
| 14 | all | +0.251 [+0.175, +0.326] | −0.259 [−0.354, −0.164] |
| 15 | all | +0.182 [+0.101, +0.262] | −0.172 [−0.268, −0.076] |
| 16 | all | +0.251 [+0.175, +0.327] | −0.172 [−0.270, −0.074] |
| 17 | all | +0.219 [+0.139, +0.298] | −0.171 [−0.266, −0.076] |
| 18 | all | +0.138 [+0.054, +0.222] | −0.109 [−0.206, −0.011] |
| 19 | all | +0.148 [+0.072, +0.224] | −0.192 [−0.284, −0.100] |
| 20 | all | +0.197 [+0.119, +0.275] | −0.203 [−0.290, −0.117] |

### Checks and source

At spreads 2.1 and 3.3, twenty plain calibration diaries averaged 1012.95 and 620.40 contributing people for anger and exclusion, against 998 and 622. Both are within a tenth. The spreads then stayed fixed. On twenty common seeds, zero typed carry and zero typed friction each reproduced plain exactly.

With all weights zero, each mean difference was within two standard errors of zero. The four rows give twenty independent diagnostic diaries per cut, paired across cuts.

| Cut | Feeling | Mean difference | Standard error |
| --- | --- | --- | --- |
| all | Anger | +0.017 | 0.0119 |
| all | Exclusion | −0.006 | 0.0188 |
| clean | Anger | −0.002 | 0.0242 |
| clean | Exclusion | −0.001 | 0.0314 |

All 260 diary hashes and ordered point fits replayed. The 400 diary cuts used 200 paired draws per feeling. All reading words were checked independently. The largest absolute share error was 0.000110 against .005. This covers six features and two generated feelings. The twelve fixed feelings stay at 1. D3 deliberately moves anger’s floor share from .775 to .60 and exclusion’s from .851 to .95. Its check uses those moved targets.

All 36 D0 and D2 contrast comparisons stayed within three trial spreads divided by the square root of twenty.

Sounding Line revision ad42ea2fbf05be3b1909fad853aa72dcbeb629fa. Each digest covers the complete source file. The operator digest covers the extracted member. The functions are unchanged.

| Source | Functions or input | SHA-256 |
| --- | --- | --- |
| week11_topup_diary.py | Column definitions | 770d33936ed624de1648768b456d984e3114086645072f4a205a8c27f423e7e3 |
| week11_r44_clock.py | pairs | aea098378d0e5b9712253161cdeff1695addceff6352fa18403ae2a5bdd493a1 |
| week11_r44_aq2_bind.py | adjacent, clean, other | 209c526911c59acb16fb0dccc2c9fa60f1c323601fe29fdb7aa67556e4b81a53 |
| week11_r44_common.py | interval | 07ce5b7640b11fa31cb8b924f987cd2bf823832acf06dd87538899293bbe0503 |
| week11_r44_aq2.py | split, matrices, draw, linear_only, fit, compare, reading, invented | ecc3f6a671a7bc619ebdbb7fb9b44ecfa895b974ce243855c160410b8eae058c |
| op_pairs.py | Entire operator | dc7750ce313349b89eddaf29e0a1d989efc4a3e7ec8cd885a5c5ddfe22e5d79c |
| AQ2-bind.json | Released aggregate | 36a5c5fe9c590bc04a739baff11b7514db654963b0af34d58e324ef653ae243a |
| AQ2-all.json | Released aggregate | d16f5a546b4f9e907f03751a7266e4e604111d1c3a63624488fa2305825c3380 |
| AQ2-clean.json | Released aggregate | fff168447b3d72cac778ca7bc826fe6582b136bfc7609b7e69507f8254959f77 |

Charged 23.066 of 24 CPU-hours, including setup and checking allowances. [Aggregate](../../../results/v33/D_CELLS.json) · [Checks](../../../results/v33/D_VALIDITY.json) · [Design](ADDENDUM_D.md)

A made diary is one way a diary could be, and nine cells are a small corner of the ways the real one can differ from them. The friction cells were added after the real row was read.

## For an outside reader

```text
This is a demonstration in a made world, not evidence about people.
Give two agents the same overall shortfall score but hurt different needs.
Every model favors repairing the need that took the hit.
Now offer a choice that helps no need. Each action clears the same obstacle.
With confidence or drive alone, the choices reveal neither the loss nor the kind of event.
If the event leaves a bias to push or call, one choice identifies its kind 72.6% of the time at the middle bonus, against 50% chance.
Storing the need too changes nothing until the need changes how strongly the agent acts.
With a weaker call for help after a Status loss, need identification rises to 54.6% from one choice and 65.0% from twenty.
A gain elsewhere slightly shifts the confidence agent’s choice. Drive alone gives no shift.
The bias to push or call survives a gain elsewhere and ends when the original loss is repaired.
This is a demonstration in a made world, not evidence about people.
```
