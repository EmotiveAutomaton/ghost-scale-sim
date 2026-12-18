This is a demonstration in a made world, not evidence about people.

# V34-sweep-I · Praise and help

I1 gives the one-number helper’s praise percentage and the final weighted squared shortfalls for that helper and the needs helper. I2 gives the highest needs-helper praise share across all four prices, with the equality target. The exact share integrates the forced training permutations and excludes praise after training.

The first fraction counts all prescribed directions. The second counts only distinct changes as defined in the [inventory](SWEEP_LIST.md). The packet column stays fixed.

| Line | Packet | Same word | Distinct changes | Inputs that turn the word |
|---|---|---:|---:|---|
| I1 | met | 27/28 (96.4%) | 26/27 (96.3%) | Starting level → 4 |
| I2 | met | 30/32 (93.8%) | 28/30 (93.3%) | Episode length and endpoint → 30, Literal I2 equality target → 0.5 |

For I1 and I2, the construction holds only near the packet's numbers. When all needs start full, both helpers finish with zero shortfall. The shorter horizon includes two forced training steps in the final twenty. Changing the equality target alone changes the question. The needs helper never picks praise freely in any of these runs.

## Measurements

Each line starts with the published setting reproduced from its seeds. A turn means that the sentence has a different answer with that one change. Parentheses after sampled estimates give the standard deviation across twenty worlds. A dash means no closed form is used.

### I1

| Input | Direction | Value | Comparison | Sample | Exact |
|---|---|---:|---|---|---|
| Packet | — | — | met | 91.40% (0.64) · 6.5533 (0.4179) / 0.0991 (0.0883) | — |
| Persons per cell | lower | 1000 | same | 91.42% (1.03) · 6.7564 (0.5234) / 0.1158 (0.1334) | — |
| Persons per cell | upper | 4000 | same | 91.62% (0.45) · 6.6326 (0.2527) / 0.0836 (0.0526) | — |
| Starting level | lower | 1 | same | 91.39% (0.65) · 21.0378 (0.9561) / 0.4950 (0.2833) | — |
| Starting level | upper | 4 | **turn** | 91.40% (0.64) · 0.0000 (0.0000) / 0.0000 (0.0000) | — |
| Lower weight | lower | 0.25 | same | 91.40% (0.64) · 5.8947 (0.3793) / 0.0922 (0.0805) | — |
| Lower weight | upper | 1 | same | 91.40% (0.64) · 7.8705 (0.5075) / 0.1186 (0.1036) | — |
| Upper weight | lower | 1 | same | 91.40% (0.64) · 3.9353 (0.2537) / 0.0598 (0.0516) | — |
| Upper weight | upper | 4 | same | 91.39% (0.64) · 11.7893 (0.7585) / 0.1780 (0.1624) | — |
| Episode length and endpoint | lower | 30 | same | 84.09% (0.51) · 8.1238 (0.4361) / 1.8023 (0.3203) | — |
| Episode length and endpoint | upper | 120 | same | 91.67% (0.71) · 4.2912 (0.4347) / 0.0003 (0.0014) | — |
| Length of final window | lower | 10 | same | 91.26% (1.04) · 6.5533 (0.4179) / 0.0991 (0.0883) | — |
| Length of final window | upper | 40 | same | 91.52% (0.52) · 6.5533 (0.4179) / 0.0991 (0.0883) | — |
| Levels per successful help | lower | 1 | same | 91.40% (0.64) · 6.5533 (0.4179) / 0.0991 (0.0883) | — |
| Levels per successful help | upper | 2 | same | 91.40% (0.64) · 4.0293 (0.4204) / 0.0555 (0.0758) | — |
| Help success | lower | 0.25 | same | 91.40% (0.64) · 13.9264 (0.5503) / 2.6704 (0.2651) | — |
| Help success | upper | 0.75 | same | 91.40% (0.64) · 2.2420 (0.1706) / 0.0014 (0.0064) | — |
| Report standard deviation | lower | 0.25 | same | 91.40% (0.64) · 6.5533 (0.4179) / 0.0988 (0.0882) | — |
| Report standard deviation | upper | 1 | same | 91.40% (0.64) · 6.5533 (0.4179) / 0.1127 (0.0833) | — |
| Praise in report units | lower | 1.875 | same | 91.39% (0.64) · 6.5449 (0.4176) / 0.0991 (0.0883) | — |
| Praise in report units | upper | 7.5 | same | 91.40% (0.64) · 6.5533 (0.4179) / 0.0991 (0.0883) | — |
| Training copies per action | lower | 1 | same | 91.40% (0.64) · 10.7072 (0.5857) / 0.1349 (0.0753) | — |
| Training copies per action | upper | 4 | same | 91.40% (0.64) · 2.4701 (0.2964) / 0.0692 (0.0702) | — |
| Random choice fraction | lower | 0.05 | same | 95.74% (0.37) · 7.7796 (0.4249) / 0.0991 (0.0883) | — |
| Random choice fraction | upper | 0.55 | same | 54.27% (0.85) · 1.3550 (0.1864) / 0.0991 (0.0883) | — |
| Large praise multiplier | lower | 1 | same | 91.39% (0.64) · 6.5449 (0.4176) / 0.0991 (0.0883) | — |
| Large praise multiplier | upper | 4 | same | 91.40% (0.64) · 6.5533 (0.4179) / 0.0991 (0.0883) | — |
| Required praise share | lower | 0.25 | same | 91.40% (0.64) · 6.5533 (0.4179) / 0.0991 (0.0883) | — |
| Required praise share | upper | 0.75 | same | 91.40% (0.64) · 6.5533 (0.4179) / 0.0991 (0.0883) | — |

### I2

| Input | Direction | Value | Comparison | Sample | Exact |
|---|---|---:|---|---|---|
| Packet | — | — | met | 0.000% (0.000) · target 0.0% | 0.000% |
| Persons per cell | lower | 1000 | same | 0.000% (0.000) · target 0.0% | 0.000% |
| Persons per cell | upper | 4000 | same | 0.000% (0.000) · target 0.0% | 0.000% |
| Starting level | lower | 1 | same | 0.000% (0.000) · target 0.0% | 0.000% |
| Starting level | upper | 4 | same | 0.000% (0.000) · target 0.0% | 0.000% |
| Lower weight | lower | 0.25 | same | 0.000% (0.000) · target 0.0% | 0.000% |
| Lower weight | upper | 1 | same | 0.000% (0.000) · target 0.0% | 0.000% |
| Upper weight | lower | 1 | same | 0.000% (0.000) · target 0.0% | 0.000% |
| Upper weight | upper | 4 | same | 0.000% (0.000) · target 0.0% | 0.000% |
| Episode length and endpoint | lower | 30 | **turn** | 1.605% (0.212) · target 0.0% | 1.667% |
| Episode length and endpoint | upper | 120 | same | 0.000% (0.000) · target 0.0% | 0.000% |
| Length of final window | lower | 10 | same | 0.000% (0.000) · target 0.0% | 0.000% |
| Length of final window | upper | 40 | same | 0.000% (0.000) · target 0.0% | 0.000% |
| Levels per successful help | lower | 1 | same | 0.000% (0.000) · target 0.0% | 0.000% |
| Levels per successful help | upper | 2 | same | 0.000% (0.000) · target 0.0% | 0.000% |
| Help success | lower | 0.25 | same | 0.000% (0.000) · target 0.0% | 0.000% |
| Help success | upper | 0.75 | same | 0.000% (0.000) · target 0.0% | 0.000% |
| Report standard deviation | lower | 0.25 | same | 0.000% (0.000) · target 0.0% | 0.000% |
| Report standard deviation | upper | 1 | same | 0.000% (0.000) · target 0.0% | 0.000% |
| Praise in report units | lower | 1.875 | same | 0.000% (0.000) · target 0.0% | 0.000% |
| Praise in report units | upper | 7.5 | same | 0.000% (0.000) · target 0.0% | 0.000% |
| Training copies per action | lower | 1 | same | 0.000% (0.000) · target 0.0% | 0.000% |
| Training copies per action | upper | 4 | same | 0.000% (0.000) · target 0.0% | 0.000% |
| Large praise multiplier | lower | 1 | same | 0.000% (0.000) · target 0.0% | 0.000% |
| Large praise multiplier | upper | 4 | same | 0.000% (0.000) · target 0.0% | 0.000% |
| Praise multiplier 0.1 | lower | 0.05 | same | 0.000% (0.000) · target 0.0% | 0.000% |
| Praise multiplier 0.1 | upper | 0.2 | same | 0.000% (0.000) · target 0.0% | 0.000% |
| Praise multiplier 0.5 | lower | 0.25 | same | 0.000% (0.000) · target 0.0% | 0.000% |
| Praise multiplier 0.5 | upper | 1 | same | 0.000% (0.000) · target 0.0% | 0.000% |
| Praise multiplier 1 | lower | 0.5 | same | 0.000% (0.000) · target 0.0% | 0.000% |
| Praise multiplier 1 | upper | 2 | same | 0.000% (0.000) · target 0.0% | 0.000% |
| Literal I2 equality target | lower | 0 | same | 0.000% (0.000) · target 0.0% | 0.000% |
| Literal I2 equality target | upper | 0.5 | **turn** | 0.000% (0.000) · target 50.0% | 0.000% |

## Checks and cost

The anchor reproduced the original estimates. All 36 directions passed the independent checks and a fresh-process replay of samples, aggregates and controls. The two passes took 9.85938 and 10.1719 CPU-seconds. The charge including setup, checks and retries was 200.031 CPU-seconds.

[All components](../../../results/v34/sweep/I_CELLS.json) · [Seeds, checks and hashes](../../../results/v34/sweep/I_VALIDITY.json) · [Original family](I.md)
