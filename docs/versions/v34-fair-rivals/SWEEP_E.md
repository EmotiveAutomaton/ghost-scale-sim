This is a demonstration in a made world, not evidence about people.

# V34-sweep-E · First meetings and learned choices

Lean is the matching act’s share less the other paid act’s share, in percentage points. For each row see one failing component, or the smallest lean required to be positive when all pass. R means push, S means call. The number following the arm is the bonus. The zero test uses exact probabilities, including a sum over all possible first updates when one choice precedes the read.

The first fraction counts all prescribed directions. The second counts only distinct changes as defined in the [inventory](SWEEP_LIST.md). The packet column stays fixed.

| Line | Packet | Same word | Distinct changes | Inputs that turn the word |
|---|---|---:|---:|---|
| E1 | met | 22/28 (78.6%) | 21/26 (80.8%) | Push cost → 0.1, Push cost → 0.4, Call cost → 0.1, Call cost → 0.4, E1 upbringing count → 1 |
| E2 | met | 36/38 (94.7%) | 32/34 (94.1%) | Push cost → 0.4, Call cost → 0.4 |

## Measurements

Each line starts with the published setting reproduced from its seeds. A turn means that the sentence has a different answer with that one change. Parentheses after sampled estimates give the standard deviation across twenty worlds. A dash means no closed form is used.

### E1

| Input | Direction | Value | Comparison | Sample | Exact |
|---|---|---:|---|---|---|
| Packet | — | — | met | e S 0.75 · 21.425 (6.685) | 17.774 |
| Persons or runs per world | lower | 100 | same | e S 0.75 · 23.550 (7.280) | 17.774 |
| Persons or runs per world | upper | 400 | same | e S 0.75 · 19.950 (4.874) | 17.774 |
| Starting level | lower | 2 | same | e S 0.75 · 21.675 (7.044) | 19.278 |
| Initial loss | lower | 1 | same | e S 0.75 · 20.125 (6.215) | 17.034 |
| Common need weight | lower | 0.5 | same | e S 0.75 · 19.475 (5.852) | 16.768 |
| Common need weight | upper | 2 | same | e S 0.75 · 21.575 (7.175) | 18.959 |
| Base precision | lower | 2 | same | e S 0.75 · 21.675 (7.275) | 19.011 |
| Base precision | upper | 8 | same | c R 0.75 · 12.075 (5.437) | 13.841 |
| Push cost | lower | 0.1 | **turn** | o R 1.5 · 8.675 (5.456) | 10.426 |
| Push cost | upper | 0.4 | **turn** | o R 1.5 · -16.575 (5.383) | -14.985 |
| Call cost | lower | 0.1 | **turn** | o R 1.5 · -13.325 (5.133) | -10.426 |
| Call cost | upper | 0.4 | **turn** | o R 1.5 · 13.275 (5.235) | 14.985 |
| Main bonus | lower | 0.75 | same | e S 0.75 · 21.425 (6.685) | 17.774 |
| Main bonus | upper | 3 | same | e S 0.75 · 21.425 (6.685) | 17.774 |
| Valence denominator | lower | 10 | same | e S 0.75 · 21.575 (7.175) | 18.959 |
| Valence denominator | upper | 40 | same | e S 0.75 · 19.475 (5.852) | 16.768 |
| E1 upbringing count | lower | 1 | **turn** | f1 R 1.5 · 7.700 (6.042) | 9.568 |
| E1 upbringing count | upper | 1 | **turn** | f1 R 1.5 · 7.700 (6.042) | 9.568 |
| Obstacle ordinal | lower | 1 | same | e S 0.75 · 21.425 (6.685) | 17.774 |
| Obstacle ordinal | upper | 2 | same | e S 0.75 · 19.500 (3.815) | 17.774 |
| Small bonus | lower | 0.375 | same | e S 0.375 · 10.650 (6.420) | 8.494 |
| Small bonus | upper | 1.5 | same | e S 1.5 · 39.400 (6.025) | 36.918 |
| Large bonus | lower | 1.5 | same | e S 0.75 · 21.425 (6.685) | 17.774 |
| Large bonus | upper | 6 | same | e S 0.75 · 21.425 (6.685) | 17.774 |
| S bonus fraction on Status | lower | 0.25 | same | e S 0.75 · 18.625 (5.967) | 14.817 |
| S bonus fraction on Status | upper | 0.75 | same | e S 0.75 · 23.700 (6.576) | 20.883 |
| Probability the loss hits Status | lower | 0.25 | same | c R 0.75 · 19.975 (5.457) | 20.908 |
| Probability the loss hits Status | upper | 0.75 | same | e S 0.75 · 17.700 (7.027) | 14.613 |

### E2

| Input | Direction | Value | Comparison | Sample | Exact |
|---|---|---:|---|---|---|
| Packet | — | — | met | f2 R 0.75 · 19.250 (5.888) | — |
| Persons or runs per world | lower | 100 | same | f2 R 0.75 · 18.200 (8.618) | — |
| Persons or runs per world | upper | 400 | same | f2 R 0.75 · 19.087 (3.701) | — |
| Starting level | lower | 2 | same | f2 R 0.75 · 19.250 (5.888) | — |
| Initial loss | lower | 1 | same | f2 R 0.75 · 19.300 (5.841) | — |
| Common need weight | lower | 0.5 | same | f2 R 0.75 · 19.250 (5.857) | — |
| Common need weight | upper | 2 | same | f2 R 0.75 · 19.250 (5.888) | — |
| Base precision | lower | 2 | same | f2 R 0.75 · 23.350 (6.509) | — |
| Base precision | upper | 8 | same | f2 R 0.75 · 11.475 (5.614) | — |
| Push cost | lower | 0.1 | same | f2 S 0.75 · 12.800 (7.068) | — |
| Push cost | upper | 0.4 | **turn** | f2 R 0.75 · -8.750 (4.854) | — |
| Call cost | lower | 0.1 | same | f2 R 0.75 · 9.825 (5.823) | — |
| Call cost | upper | 0.4 | **turn** | f2 S 0.75 · -4.750 (5.609) | — |
| Main bonus | lower | 0.75 | same | f2 R 0.75 · 19.250 (5.888) | — |
| Main bonus | upper | 3 | same | f2 R 0.75 · 19.250 (5.888) | — |
| R probability in mixed events | lower | 0.25 | same | f2 R 0.75 · 16.375 (5.373) | — |
| R probability in mixed events | upper | 0.75 | same | f2 R 0.75 · 19.950 (5.889) | — |
| Levels per successful repair | lower | 1 | same | f2 R 0.75 · 19.250 (5.888) | — |
| Levels per successful repair | upper | 2 | same | f2 R 0.75 · 52.525 (5.118) | — |
| E2 upbringing count | lower | 40 | same | f2 R 0.75 · 16.850 (5.634) | — |
| E2 upbringing count | upper | 160 | same | f2 R 0.75 · 19.850 (6.171) | — |
| Obstacle ordinal | lower | 1 | same | f2 R 0.75 · 19.250 (5.888) | — |
| Obstacle ordinal | upper | 2 | same | f2 R 0.75 · 18.875 (5.254) | — |
| Small bonus | lower | 0.375 | same | f2 R 0.375 · 8.175 (5.492) | — |
| Small bonus | upper | 1.5 | same | f2 R 1.5 · 44.625 (4.853) | — |
| Large bonus | lower | 1.5 | same | f2 R 0.75 · 19.250 (5.888) | — |
| Large bonus | upper | 6 | same | f2 R 0.75 · 19.250 (5.888) | — |
| Upbringing success for matching act | lower | 0.4 | same | f2 R 0.75 · 4.225 (6.576) | — |
| Upbringing success for matching act | upper | 0.9 | same | f2 R 0.75 · 23.925 (5.364) | — |
| Upbringing success for opposite act | lower | 0.1 | same | f2 R 0.75 · 19.250 (5.888) | — |
| Upbringing success for opposite act | upper | 0.6 | same | f2 R 0.75 · 18.150 (5.696) | — |
| Initial count per act | lower | 1 | same | f2 R 0.75 · 19.250 (5.888) | — |
| Initial count per act | upper | 2 | same | f2 R 0.75 · 19.250 (5.888) | — |
| Count added per choice | lower | 1 | same | f2 R 0.75 · 19.250 (5.888) | — |
| Count added per choice | upper | 2 | same | f2 R 0.75 · 19.250 (5.888) | — |
| Value update fraction | lower | 0.05 | same | f2 R 0.75 · 16.750 (5.886) | — |
| Value update fraction | upper | 0.55 | same | f2 R 0.75 · 19.800 (4.584) | — |
| Value multiplier at nominal bonus | lower | 1.25 | same | f2 R 0.75 · 8.175 (5.492) | — |
| Value multiplier at nominal bonus | upper | 5 | same | f2 R 0.75 · 44.625 (4.853) | — |

## Checks and cost

The anchor reproduced the original estimates. All 46 directions passed the independent checks and a fresh-process replay of samples, aggregates and controls. The two passes took 9.96875 and 11.25 CPU-seconds. The charge including setup, checks and retries was 201.219 CPU-seconds.

[All components](../../../results/v34/sweep/E_CELLS.json) · [Seeds, checks and hashes](../../../results/v34/sweep/E_VALIDITY.json) · [Original family](E.md)
