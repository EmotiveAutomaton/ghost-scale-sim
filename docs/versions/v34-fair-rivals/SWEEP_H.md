This is a demonstration in a made world, not evidence about people.

# V34-sweep-H · Searching a menu

Worth is divided by mean full-search worth. Show the tightest comparison, with menu size, search budget and cue probability. For H1 and H2 the difference is channel minus even. For H3 it is habit minus channel at the reliable cue, habit minus even at the other cue. All full searches are checked separately for ties.

The first fraction counts all prescribed directions. The second counts only distinct changes as defined in the [inventory](SWEEP_LIST.md). The packet column stays fixed.

| Line | Packet | Same word | Distinct changes | Inputs that turn the word |
|---|---|---:|---:|---|
| H1 | met | 18/18 (100.0%) | 18/18 (100.0%) | None |
| H2 | met | 31/32 (96.9%) | 30/31 (96.8%) | Misleading cue → 0.5 |
| H3 | met | 28/28 (100.0%) | 27/27 (100.0%) | None |

## Measurements

Each line starts with the published setting reproduced from its seeds. A turn means that the sentence has a different answer with that one change. Parentheses after sampled estimates give the standard deviation across twenty worlds. A dash means no closed form is used.

### H1

| Input | Direction | Value | Comparison | Sample | Exact |
|---|---|---:|---|---|---|
| Packet | — | — | met | M 256, K 6, ρ 0.9 · +0.21675 (0.00720) | +0.21701 |
| Menu of 64 | lower | 32 | same | M 256, K 6, ρ 0.9 · +0.21675 (0.00720) | +0.21701 |
| Menu of 64 | upper | 128 | same | M 256, K 6, ρ 0.9 · +0.21675 (0.00720) | +0.21701 |
| Menu of 256 | lower | 128 | same | M 128, K 6, ρ 0.9 · +0.23978 (0.00941) | +0.23590 |
| Menu of 256 | upper | 512 | same | M 512, K 6, ρ 0.9 · +0.20245 (0.00775) | +0.20183 |
| Search budget of 6 | lower | 3 | same | M 256, K 3, ρ 0.9 · +0.22563 (0.00780) | +0.22715 |
| Search budget of 6 | upper | 12 | same | M 64, K 12, ρ 0.9 · +0.18935 (0.00775) | +0.19122 |
| Equal kinds | lower | 4 | same | M 256, K 6, ρ 0.9 · +0.15590 (0.00971) | +0.15365 |
| Equal kinds | upper | 16 | same | M 64, K 6, ρ 0.9 · +0.24389 (0.01178) | +0.24590 |
| Good-kind location shift | lower | 0.5 | same | M 256, K 6, ρ 0.9 · +0.12612 (0.00777) | +0.12529 |
| Good-kind location shift | upper | 2 | same | M 256, K 6, ρ 0.9 · +0.29714 (0.00649) | +0.29889 |
| Option standard deviation | lower | 0.5 | same | M 256, K 6, ρ 0.9 · +0.29714 (0.00649) | +0.29889 |
| Option standard deviation | upper | 2 | same | M 256, K 6, ρ 0.9 · +0.12612 (0.00777) | +0.12529 |
| Reliable cue | lower | 0.45 | same | M 256, K 6, ρ 0.45 · +0.07561 (0.00996) | +0.07638 |
| Reliable cue | upper | 0.95 | same | M 256, K 6, ρ 0.95 · +0.23269 (0.00818) | +0.23263 |
| Independent histories | lower | 50 | same | M 256, K 6, ρ 0.9 · +0.21539 (0.01058) | +0.21701 |
| Independent histories | upper | 200 | same | M 256, K 6, ρ 0.9 · +0.21849 (0.00432) | +0.21701 |
| Situations per history | lower | 100 | same | M 256, K 6, ρ 0.9 · +0.21725 (0.01039) | +0.21701 |
| Situations per history | upper | 400 | same | M 256, K 6, ρ 0.9 · +0.21702 (0.00546) | +0.21701 |

### H2

| Input | Direction | Value | Comparison | Sample | Exact |
|---|---|---:|---|---|---|
| Packet | — | — | met | M 64, K 24, ρ 0 · -0.02097 (0.00460) | -0.02128 |
| Menu of 64 | lower | 32 | same | M 32, K 24, ρ 0 · -0.00456 (0.00341) | -0.00478 |
| Menu of 64 | upper | 128 | same | M 128, K 24, ρ 0 · -0.05222 (0.00421) | -0.05312 |
| Menu of 256 | lower | 128 | same | M 64, K 24, ρ 0 · -0.02097 (0.00460) | -0.02128 |
| Menu of 256 | upper | 512 | same | M 64, K 24, ρ 0 · -0.02097 (0.00460) | -0.02128 |
| Search budget of 6 | lower | 3 | same | M 64, K 24, ρ 0 · -0.02097 (0.00460) | -0.02128 |
| Search budget of 6 | upper | 12 | same | M 64, K 24, ρ 0 · -0.02097 (0.00460) | -0.02128 |
| Search budget of 12 | lower | 6 | same | M 64, K 24, ρ 0 · -0.02097 (0.00460) | -0.02128 |
| Search budget of 12 | upper | 24 | same | M 64, K 24, ρ 0 · -0.02097 (0.00460) | -0.02128 |
| Search budget of 24 | lower | 12 | same | M 64, K 12, ρ 0 · -0.05402 (0.00809) | -0.05307 |
| Search budget of 24 | upper | 48 | same | M 64, K 48, ρ 0 · -0.00434 (0.00169) | -0.00437 |
| Equal kinds | lower | 4 | same | M 64, K 24, ρ 0 · -0.07707 (0.00725) | -0.07604 |
| Equal kinds | upper | 16 | same | M 64, K 24, ρ 0 · -0.00500 (0.00278) | -0.00615 |
| Good-kind location shift | lower | 0.5 | same | M 64, K 24, ρ 0 · -0.00842 (0.00511) | -0.00873 |
| Good-kind location shift | upper | 2 | same | M 64, K 24, ρ 0 · -0.04198 (0.00412) | -0.04322 |
| Option standard deviation | lower | 0.5 | same | M 64, K 24, ρ 0 · -0.04198 (0.00412) | -0.04322 |
| Option standard deviation | upper | 2 | same | M 64, K 24, ρ 0 · -0.00842 (0.00511) | -0.00873 |
| Reliable cue | lower | 0.45 | same | M 64, K 24, ρ 0 · -0.02097 (0.00460) | -0.02128 |
| Reliable cue | upper | 0.95 | same | M 64, K 24, ρ 0 · -0.02097 (0.00460) | -0.02128 |
| Misleading cue | lower | 0 | same | M 64, K 24, ρ 0 · -0.02097 (0.00460) | -0.02128 |
| Misleading cue | upper | 0.5 | **turn** | M 64, K 6, ρ 0.5 · +0.11062 (0.01036) | +0.10999 |
| Intermediate cue for full tie | lower | 0.25 | same | M 64, K 24, ρ 0 · -0.02097 (0.00460) | -0.02128 |
| Intermediate cue for full tie | upper | 0.75 | same | M 64, K 24, ρ 0 · -0.02097 (0.00460) | -0.02128 |
| Chance cue for full tie | lower | 0.0625 | same | M 64, K 24, ρ 0 · -0.02097 (0.00460) | -0.02128 |
| Chance cue for full tie | upper | 0.5625 | same | M 64, K 24, ρ 0 · -0.02097 (0.00460) | -0.02128 |
| Short training for full tie | lower | 10 | same | M 64, K 24, ρ 0 · -0.02097 (0.00460) | -0.02128 |
| Short training for full tie | upper | 40 | same | M 64, K 24, ρ 0 · -0.02097 (0.00460) | -0.02128 |
| Long training | lower | 100 | same | M 64, K 24, ρ 0 · -0.02097 (0.00460) | -0.02128 |
| Long training | upper | 400 | same | M 64, K 24, ρ 0 · -0.02284 (0.00404) | -0.02128 |
| Independent histories | lower | 50 | same | M 64, K 24, ρ 0 · -0.01966 (0.00472) | -0.02128 |
| Independent histories | upper | 200 | same | M 64, K 24, ρ 0 · -0.02221 (0.00209) | -0.02128 |
| Situations per history | lower | 100 | same | M 64, K 24, ρ 0 · -0.02208 (0.00597) | -0.02128 |
| Situations per history | upper | 400 | same | M 64, K 24, ρ 0 · -0.02158 (0.00325) | -0.02128 |

### H3

| Input | Direction | Value | Comparison | Sample | Exact |
|---|---|---:|---|---|---|
| Packet | — | — | met | M 64, K 6, ρ 0.9 · +0.00000 (0.00000) | +0.00000 |
| Menu of 64 | lower | 32 | same | M 32, K 6, ρ 0.9 · +0.00000 (0.00000) | +0.00000 |
| Menu of 64 | upper | 128 | same | M 128, K 6, ρ 0.9 · +0.00000 (0.00000) | +0.00000 |
| Menu of 256 | lower | 128 | same | M 64, K 6, ρ 0.9 · +0.00000 (0.00000) | +0.00000 |
| Menu of 256 | upper | 512 | same | M 64, K 6, ρ 0.9 · +0.00000 (0.00000) | +0.00000 |
| Search budget of 6 | lower | 3 | same | M 64, K 3, ρ 0.9 · +0.00000 (0.00000) | +0.00000 |
| Search budget of 6 | upper | 12 | same | M 64, K 12, ρ 0.9 · +0.00000 (0.00000) | +0.00000 |
| Search budget of 12 | lower | 6 | same | M 64, K 6, ρ 0.9 · +0.00000 (0.00000) | +0.00000 |
| Search budget of 12 | upper | 24 | same | M 64, K 6, ρ 0.9 · +0.00000 (0.00000) | +0.00000 |
| Search budget of 24 | lower | 12 | same | M 64, K 6, ρ 0.9 · +0.00000 (0.00000) | +0.00000 |
| Search budget of 24 | upper | 48 | same | M 64, K 6, ρ 0.9 · +0.00000 (0.00000) | +0.00000 |
| Equal kinds | lower | 4 | same | M 64, K 6, ρ 0.9 · +0.00000 (0.00000) | +0.00000 |
| Equal kinds | upper | 16 | same | M 64, K 6, ρ 0.9 · +0.00000 (0.00000) | +0.00000 |
| Good-kind location shift | lower | 0.5 | same | M 64, K 6, ρ 0.9 · +0.00000 (0.00000) | +0.00000 |
| Good-kind location shift | upper | 2 | same | M 64, K 6, ρ 0.9 · +0.00000 (0.00000) | +0.00000 |
| Option standard deviation | lower | 0.5 | same | M 64, K 6, ρ 0.9 · +0.00000 (0.00000) | +0.00000 |
| Option standard deviation | upper | 2 | same | M 64, K 6, ρ 0.9 · +0.00000 (0.00000) | +0.00000 |
| Reliable cue | lower | 0.45 | same | M 64, K 6, ρ 0.45 · +0.00000 (0.00000) | -0.00000 |
| Reliable cue | upper | 0.95 | same | M 64, K 6, ρ 0.95 · +0.00000 (0.00000) | -0.00000 |
| Misleading cue | lower | 0 | same | M 64, K 6, ρ 0.9 · +0.00000 (0.00000) | +0.00000 |
| Misleading cue | upper | 0.5 | same | M 64, K 6, ρ 0.9 · +0.00000 (0.00000) | +0.00000 |
| Long training | lower | 100 | same | M 64, K 6, ρ 0.9 · +0.00000 (0.00000) | -0.00000 |
| Long training | upper | 400 | same | M 64, K 6, ρ 0.9 · +0.00000 (0.00000) | -0.00000 |
| Tolerance in units of full worth | lower | 0.01 | same | M 64, K 6, ρ 0.9 · +0.00000 (0.00000) | +0.00000 |
| Tolerance in units of full worth | upper | 0.04 | same | M 64, K 6, ρ 0.9 · +0.00000 (0.00000) | +0.00000 |
| Independent histories | lower | 50 | same | M 64, K 6, ρ 0.9 · +0.00000 (0.00000) | +0.00000 |
| Independent histories | upper | 200 | same | M 64, K 6, ρ 0.9 · +0.00000 (0.00000) | +0.00000 |
| Situations per history | lower | 100 | same | M 64, K 6, ρ 0.9 · +0.00000 (0.00000) | +0.00000 |
| Situations per history | upper | 400 | same | M 64, K 6, ρ 0.9 · +0.00000 (0.00000) | +0.00000 |

## Checks and cost

The anchor reproduced the original estimates. All 34 directions passed the independent checks and a fresh-process replay of samples, aggregates and controls. The two passes took 52.2188 and 56 CPU-seconds. The charge including setup, checks and retries was 288.219 CPU-seconds.

[All components](../../../results/v34/sweep/H_CELLS.json) · [Seeds, checks and hashes](../../../results/v34/sweep/H_VALIDITY.json) · [Original family](H.md)
