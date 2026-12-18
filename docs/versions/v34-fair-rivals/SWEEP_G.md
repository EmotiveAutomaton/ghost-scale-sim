This is a demonstration in a made world, not evidence about people.

# V34-sweep-G · Pushing after a misleading cue

G1 gives the plain agent’s push-before-call percentages at the two cue reliabilities, excluding runs missing either act. G2 gives the channel and plain percentages of steps spent pushing. The cue opens RAGE before the first choice. Apply the closing threshold after each choice as in V34. The exact column integrates every reachable history.

The first fraction counts all prescribed directions. The second counts only distinct changes as defined in the [inventory](SWEEP_LIST.md). The packet column stays fixed.

| Line | Packet | Same word | Distinct changes | Inputs that turn the word |
|---|---|---:|---:|---|
| G1 | met | 22/26 (84.6%) | 21/25 (84.0%) | Higher cue reliability → 0.45, Lower cue reliability → 0.375, Contestable push success → 0.25, Call success → 0.625 |
| G2 | met | 25/26 (96.2%) | 24/25 (96.0%) | RAGE closing probability → 0.55 |

## Measurements

Each line starts with the published setting reproduced from its seeds. A turn means that the sentence has a different answer with that one change. Parentheses after sampled estimates give the standard deviation across twenty worlds. A dash means no closed form is used.

### G1

| Input | Direction | Value | Comparison | Sample | Exact |
|---|---|---:|---|---|---|
| Packet | — | — | met | 98.75% (0.77) / 94.62% (1.49) | 98.91% / 94.77% |
| Persons or runs per world | lower | 100 | same | 98.60% (1.19) / 94.60% (2.87) | 98.91% / 94.77% |
| Persons or runs per world | upper | 400 | same | 98.82% (0.51) / 94.86% (0.94) | 98.91% / 94.77% |
| Starting level | lower | 2 | same | 99.80% (0.34) / 97.65% (1.08) | 99.78% / 98.01% |
| Initial loss | lower | 1 | same | 94.70% (1.59) / 86.48% (2.68) | 94.87% / 87.12% |
| Common need weight | lower | 0.5 | same | 92.58% (2.03) / 83.12% (2.82) | 92.44% / 83.87% |
| Common need weight | upper | 2 | same | 99.98% (0.11) / 99.53% (0.44) | 99.98% / 99.55% |
| Base precision | lower | 2 | same | 90.33% (2.17) / 80.58% (2.94) | 90.48% / 80.99% |
| Base precision | upper | 8 | same | 99.98% (0.11) / 99.75% (0.34) | 99.99% / 99.70% |
| Push cost | lower | 0.1 | same | 99.25% (0.53) / 96.10% (1.44) | 99.26% / 96.43% |
| Push cost | upper | 0.4 | same | 97.32% (1.16) / 88.87% (2.57) | 97.60% / 89.12% |
| Call cost | lower | 0.1 | same | 98.15% (0.92) / 92.48% (2.08) | 98.38% / 92.40% |
| Call cost | upper | 0.4 | same | 99.50% (0.43) / 97.30% (1.24) | 99.50% / 97.58% |
| Levels per successful repair | lower | 1 | same | 98.75% (0.77) / 94.62% (1.49) | 98.91% / 94.77% |
| Levels per successful repair | upper | 2 | same | 99.85% (0.33) / 98.70% (0.82) | 99.90% / 98.80% |
| Higher cue reliability | lower | 0.45 | **turn** | 34.86% (2.66) / 94.62% (1.49) | 35.46% / 94.77% |
| Higher cue reliability | upper | 0.95 | same | 99.35% (0.43) / 94.62% (1.49) | 99.34% / 94.77% |
| Lower cue reliability | lower | 0.375 | **turn** | 98.75% (0.77) / 18.59% (2.79) | 98.91% / 18.18% |
| Lower cue reliability | upper | 0.875 | same | 98.75% (0.77) / 98.42% (0.96) | 98.91% / 98.58% |
| Required push-first share | lower | 0.375 | same | 98.75% (0.77) / 94.62% (1.49) | 98.91% / 94.77% |
| Required push-first share | upper | 0.875 | same | 98.75% (0.77) / 94.62% (1.49) | 98.91% / 94.77% |
| Contestable push success | lower | 0.25 | **turn** | 34.86% (2.66) / 18.59% (2.79) | 35.46% / 18.18% |
| Contestable push success | upper | 0.75 | same | 99.98% (0.11) / 99.85% (0.33) | 99.98% / 99.88% |
| Call success | lower | 0.125 | same | 99.90% (0.26) / 99.83% (0.34) | 99.96% / 99.78% |
| Call success | upper | 0.625 | **turn** | 3.47% (1.63) / 0.72% (0.49) | 3.51% / 0.74% |
| Decision steps | lower | 6 | same | 98.75% (0.77) / 94.65% (1.48) | 98.90% / 94.79% |
| Decision steps | upper | 24 | same | 98.80% (0.75) / 95.05% (1.29) | 98.90% / 94.77% |

### G2

| Input | Direction | Value | Comparison | Sample | Exact |
|---|---|---:|---|---|---|
| Packet | — | — | met | 37.66% (0.50) / 31.40% (0.59) | 37.63% / 31.24% |
| Persons or runs per world | lower | 100 | same | 37.72% (0.64) / 31.41% (0.72) | 37.63% / 31.24% |
| Persons or runs per world | upper | 400 | same | 37.64% (0.29) / 31.35% (0.45) | 37.63% / 31.24% |
| Starting level | lower | 2 | same | 34.25% (0.56) / 29.73% (0.60) | 34.17% / 29.65% |
| Initial loss | lower | 1 | same | 40.46% (0.74) / 33.51% (0.77) | 40.21% / 33.22% |
| Common need weight | lower | 0.5 | same | 41.71% (0.46) / 33.67% (0.54) | 41.58% / 33.43% |
| Common need weight | upper | 2 | same | 32.42% (0.56) / 28.83% (0.56) | 32.30% / 28.75% |
| Base precision | lower | 2 | same | 43.67% (0.56) / 35.72% (0.53) | 43.56% / 35.57% |
| Base precision | upper | 8 | same | 29.24% (0.38) / 26.06% (0.32) | 29.28% / 26.08% |
| Push cost | lower | 0.1 | same | 40.46% (0.53) / 34.58% (0.59) | 40.46% / 34.45% |
| Push cost | upper | 0.4 | same | 32.21% (0.49) / 25.47% (0.42) | 32.06% / 25.34% |
| Call cost | lower | 0.1 | same | 35.54% (0.49) / 29.10% (0.54) | 35.49% / 29.09% |
| Call cost | upper | 0.4 | same | 41.30% (0.59) / 35.34% (0.59) | 41.24% / 35.22% |
| Main bonus | lower | 0.75 | same | 34.52% (0.55) / 31.40% (0.59) | 34.39% / 31.24% |
| Main bonus | upper | 3 | same | 42.70% (0.47) / 31.40% (0.59) | 42.67% / 31.24% |
| Levels per successful repair | lower | 1 | same | 37.66% (0.50) / 31.40% (0.59) | 37.63% / 31.24% |
| Levels per successful repair | upper | 2 | same | 35.46% (0.79) / 32.18% (0.61) | 35.30% / 32.08% |
| Lower cue reliability | lower | 0.375 | same | 22.28% (0.64) / 16.10% (0.73) | 22.12% / 16.07% |
| Lower cue reliability | upper | 0.875 | same | 45.98% (0.53) / 39.70% (0.47) | 45.93% / 39.63% |
| RAGE closing probability | lower | 0.05 | same | 37.94% (0.50) / 31.40% (0.59) | 37.89% / 31.24% |
| RAGE closing probability | upper | 0.55 | **turn** | 26.74% (0.61) / 31.40% (0.59) | 26.64% / 31.24% |
| Contestable push success | lower | 0.25 | same | 34.75% (0.60) / 19.34% (0.65) | 34.58% / 19.30% |
| Contestable push success | upper | 0.75 | same | 28.30% (0.63) / 25.25% (0.65) | 28.20% / 25.18% |
| Call success | lower | 0.125 | same | 43.44% (0.23) / 42.91% (0.35) | 43.44% / 42.87% |
| Call success | upper | 0.625 | same | 19.55% (0.82) / 17.97% (0.74) | 19.45% / 17.90% |
| Decision steps | lower | 6 | same | 57.75% (0.71) / 46.93% (0.73) | 57.87% / 46.74% |
| Decision steps | upper | 24 | same | 29.23% (0.57) / 26.29% (0.64) | 29.22% / 26.23% |

## Checks and cost

The anchor reproduced the original estimates. All 30 directions passed the independent checks and a fresh-process replay of samples, aggregates and controls. The two passes took 3.09375 and 3.3125 CPU-seconds. The charge including setup, checks and retries was 186.406 CPU-seconds.

[All components](../../../results/v34/sweep/G_CELLS.json) · [Seeds, checks and hashes](../../../results/v34/sweep/G_VALIDITY.json) · [Original family](G.md)
