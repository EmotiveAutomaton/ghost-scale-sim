This is a demonstration in a made world, not evidence about people.

# V34-sweep-F · Telling two rules apart

Counts give the earliest tested number of choices at which each pair reaches the accuracy cutoff. A missing crossing ranks after all tested counts. Both missing or equal counts fail the strict comparison. Each pair uses the same observed acts and equal prior odds. Full accuracies and multinomial sums are in the cells.

The first fraction counts all prescribed directions. The second counts only distinct changes as defined in the [inventory](SWEEP_LIST.md). The packet column stays fixed.

| Line | Packet | Same word | Distinct changes | Inputs that turn the word |
|---|---|---:|---:|---|
| F1 | met | 26/28 (92.9%) | 25/27 (92.6%) | Main bonus → 0.75, Accuracy required to separate a pair → 0.4 |

## Measurements

Each line starts with the published setting reproduced from its seeds. A turn means that the sentence has a different answer with that one change. Parentheses after sampled estimates give the standard deviation across twenty worlds. A dash means no closed form is used.

### F1

| Input | Direction | Value | Comparison | Sample | Exact |
|---|---|---:|---|---|---|
| Packet | — | — | met | o/a 80 · o/c 20 | o/a 80 · o/c 20 |
| Persons or runs per world | lower | 100 | same | o/a 80 · o/c 20 | o/a 80 · o/c 20 |
| Persons or runs per world | upper | 400 | same | o/a 80 · o/c 20 | o/a 80 · o/c 20 |
| Starting level | lower | 2 | same | o/a 80 · o/c 20 | o/a 80 · o/c 20 |
| Initial loss | lower | 1 | same | o/a none · o/c 20 | o/a none · o/c 20 |
| Common need weight | lower | 0.5 | same | o/a none · o/c 20 | o/a none · o/c 20 |
| Common need weight | upper | 2 | same | o/a 80 · o/c 20 | o/a 80 · o/c 20 |
| Base precision | lower | 2 | same | o/a none · o/c 5 | o/a none · o/c 5 |
| Base precision | upper | 8 | same | o/a 80 · o/c 20 | o/a 80 · o/c 20 |
| Push cost | lower | 0.1 | same | o/a none · o/c 20 | o/a none · o/c 20 |
| Push cost | upper | 0.4 | same | o/a 80 · o/c 20 | o/a 80 · o/c 20 |
| Call cost | lower | 0.1 | same | o/a none · o/c 20 | o/a none · o/c 20 |
| Call cost | upper | 0.4 | same | o/a 80 · o/c 20 | o/a 80 · o/c 20 |
| Main bonus | lower | 0.75 | **turn** | o/a 80 · o/c 80 | o/a 80 · o/c 80 |
| Main bonus | upper | 3 | same | o/a 80 · o/c 1 | o/a 80 · o/c 1 |
| Valence denominator | lower | 10 | same | o/a 80 · o/c 20 | o/a 80 · o/c 20 |
| Valence denominator | upper | 40 | same | o/a none · o/c 20 | o/a none · o/c 20 |
| R probability in mixed events | lower | 0.25 | same | o/a 80 · o/c 20 | o/a 80 · o/c 20 |
| R probability in mixed events | upper | 0.75 | same | o/a 80 · o/c 20 | o/a 80 · o/c 20 |
| Read at 1 choices | lower | 1 | same | o/a 80 · o/c 20 | o/a 80 · o/c 20 |
| Read at 1 choices | upper | 2 | same | o/a 80 · o/c 20 | o/a 80 · o/c 20 |
| Read at 5 choices | lower | 3 | same | o/a 80 · o/c 20 | o/a 80 · o/c 20 |
| Read at 5 choices | upper | 10 | same | o/a 80 · o/c 10 | o/a 80 · o/c 10 |
| Read at 20 choices | lower | 10 | same | o/a 80 · o/c 10 | o/a 80 · o/c 10 |
| Read at 20 choices | upper | 40 | same | o/a 80 · o/c 40 | o/a 80 · o/c 40 |
| Read at 80 choices | lower | 40 | same | o/a none · o/c 20 | o/a none · o/c 20 |
| Read at 80 choices | upper | 160 | same | o/a 160 · o/c 20 | o/a 160 · o/c 20 |
| Accuracy required to separate a pair | lower | 0.4 | **turn** | o/a 1 · o/c 1 | o/a 1 · o/c 1 |
| Accuracy required to separate a pair | upper | 0.9 | same | o/a none · o/c 20 | o/a none · o/c 20 |

## Checks and cost

The anchor reproduced the original estimates. All 28 directions passed the independent checks and a fresh-process replay of samples, aggregates and controls. The two passes took 5.125 and 4.29688 CPU-seconds. The charge including setup, checks and retries was 189.422 CPU-seconds.

[All components](../../../results/v34/sweep/F_CELLS.json) · [Seeds, checks and hashes](../../../results/v34/sweep/F_VALIDITY.json) · [Original family](F.md)
