This is a demonstration in a made world, not evidence about people.

# V35 · How much did discrete control buy?

## The same decoder across twelve new layouts

Each gain is smooth cost minus hard cost over eight voluntary steps at one bit per step. The difference subtracts the Iso gain from the BioRegime gain. Positive values favor the predicted direction. The range is across layouts. Each layout uses eight training seeds and eight blocks of 25 worlds. The seeds recur across layouts. The measurements at four, eight and sixteen steps share prefixes. These are descriptive averages.

| Noise SD | Family | Unseen structure | Iso | BioRegime | Difference | Positive layouts | Range |
|---:|---|---|---:|---:|---:|---:|---|
| 0.5 | D | roles | 0.01148 | 0.04576 | 0.03428 | 10/12 | -0.03795 to 0.10735 |
| 0.5 | D | topology | 0.01935 | 0.02673 | 0.00738 | 6/12 | -0.09820 to 0.10027 |
| 0.5 | E | roles | 0.00807 | 0.04867 | 0.04060 | 10/12 | -0.01290 to 0.09742 |
| 0.5 | E | topology | 0.01272 | 0.03757 | 0.02485 | 10/12 | -0.01727 to 0.08472 |
| 1.0 | D | roles | -0.00105 | -0.03025 | -0.02920 | 5/12 | -0.16899 to 0.07376 |
| 1.0 | D | topology | -0.00486 | -0.06022 | -0.05535 | 3/12 | -0.18985 to 0.06011 |
| 1.0 | E | roles | -0.00120 | 0.00250 | 0.00370 | 8/12 | -0.08487 to 0.07392 |
| 1.0 | E | topology | 0.00273 | 0.00612 | 0.00339 | 8/12 | -0.16094 to 0.11593 |

At ordinary noise the average advantage increased in all four rows, including a small edge for hard decoding in Iso itself. Every range crossed zero. At twice the noise the D ordering reversed and the E difference was small.

All 12 lower-noise pilots (SD 0.25) stopped before scoring. In the first diagnosis the 40 excluded histories occupied two nearest bins, 19 and 21. The largest information value in the extended search was 0.9981959 bits. This is a limitation of the tested channel and batch. These cells have no effect estimate. Only the first failure received the extended search.

[All horizons](../../../results/v35/extensions/SUMMARY.json) · [Queue](../../../results/v35/extensions/QUEUE.json) · [Held cells](../../../results/v35/extensions/HELD.json) · [Excluded diagnostic](../../../results/v35/extensions/RATE_DIAGNOSTIC.json)

## How many commands did development select?

A split of a command table pays 0.001 per free command vector. Each cell counts the winners over eight training seeds at the same one-bit rate. The held comparison uses the best discrete candidate selected on development against the smooth alternative. Reported held costs exclude the development penalty. The 95% intervals cross seeds and world blocks.

| Family | World | Unpriced winners | With price | Topology gain | Roles gain |
|---|---|---|---|---|---|
| D | World-Iso | 8 × 3, 16 × 3, smooth × 2 | 8 × 3, 16 × 3, smooth × 2 | 0.004764 [-0.029230, 0.028275] | -0.003826 [-0.030430, 0.027255] |
| D | World-BioRegime | 4 × 1, 8 × 2, 16 × 2, smooth × 3 | 4 × 1, 8 × 3, 16 × 2, smooth × 2 | -0.013948 [-0.196336, 0.227700] | -0.090390 [-0.304595, 0.057189] |
| E | World-Iso | 8 × 5, 16 × 2, smooth × 1 | 8 × 7, smooth × 1 | -0.015473 [-0.048073, 0.012259] | 0.012027 [-0.024319, 0.045247] |
| E | World-BioRegime | 8 × 6, smooth × 2 | 8 × 6, smooth × 2 | 0.041637 [-0.146671, 0.250352] | 0.033140 [-0.147523, 0.216628] |

All eight intervals include zero. The response counter recovered each planted count in 200 of 200 panels and called the smooth control single. Two overlapping binary components produced three response levels in every panel. Counting levels cannot identify their generating mechanisms.

[Selection plan](SPLIT_PLAN.md) · [Scores](../../../results/v35/extensions/selection_CELLS.json) · [Checks](../../../results/v35/extensions/selection_VALIDITY.json) · [Profile](../../../results/v35/extensions/selection_PROFILE.json)

## Does a learned commitment improve the return?

The separate direct search achieved 0.99999961 empirical bits per step using a ranked batch of 200. Each competitor had 31 parameters, four available commands and the same cost observations, search, memory allocation and arithmetic. The hard rule selects one command. The smooth rule weights all four continuously. E can carry the previous weights. D starts afresh. The last two columns subtract intact cost from the cost of resetting memory at every step. A positive value favors persistence.

| Family | World | Test | Zero | Hard | Smooth | Gain and 95% interval | Hard reset | Smooth reset |
|---|---|---|---:|---:|---:|---|---|---|
| D | World-Iso | topology | 6.8140 | 6.0420 | 6.0711 | 0.029095 [-0.177496, 0.208664] | — | — |
| D | World-Iso | roles | 6.9320 | 6.1875 | 6.1601 | -0.027403 [-0.179186, 0.113764] | — | — |
| D | World-BioRegime | topology | 15.8531 | 9.0539 | 8.9362 | -0.117642 [-0.463410, 0.239759] | — | — |
| D | World-BioRegime | roles | 16.4927 | 9.5604 | 9.3786 | -0.181778 [-0.637603, 0.225628] | — | — |
| E | World-Iso | topology | 6.8140 | 6.0513 | 6.0601 | 0.008738 [-0.145615, 0.197204] | 0.005219 [-0.013922, 0.025880] | -0.000384 [-0.003494, 0.002803] |
| E | World-Iso | roles | 6.9320 | 6.2111 | 6.1849 | -0.026181 [-0.140747, 0.111784] | -0.012738 [-0.028879, 0.003595] | 0.001258 [-0.002410, 0.005034] |
| E | World-BioRegime | topology | 15.8531 | 9.2579 | 9.0054 | -0.252516 [-0.581417, 0.073144] | -0.073705 [-0.184438, 0.017680] | -0.005593 [-0.042170, 0.035278] |
| E | World-BioRegime | roles | 16.4927 | 9.6813 | 9.3884 | -0.292872 [-0.645600, 0.067090] | 0.006337 [-0.098707, 0.094898] | -0.012479 [-0.047529, 0.017056] |

The paired difference in discrete advantage between BioRegime and Iso was

| Family | Test | Extra gain in BioRegime and 95% interval |
|---|---|---|
| D | topology | -0.146737 [-0.544515, 0.300133] |
| D | roles | -0.154375 [-0.659088, 0.297756] |
| E | topology | -0.261255 [-0.681781, 0.149656] |
| E | roles | -0.266691 [-0.694769, 0.121520] |

The smooth controller had lower mean cost in all four BioRegime comparisons. All four interaction intervals and all memory-reset intervals include zero. The experiment does not establish a benefit or rule one out. The shared rank calibration uses the current batch. Earlier messages can still inform E. The bit comparison is per step, without conditioning on past messages.

[Search plan](PERSISTENCE_PLAN.md) · [Seed results](../../../results/v35/extensions/persistence_CELLS.json) · [Checks](../../../results/v35/extensions/persistence_VALIDITY.json)

## D-return · Is a separate lookup necessary?

Development estimates a price per use that would erase the gain from conditioning the choice on observed context. The held gain compares separate choices to one fixed choice. The last column compares separate choices to a single regression on estimated copying. Both arms receive the context mapping and the same terminal decision rule.

| Contrast | Transfer | Exact gain | Development price | Held gain and 95% interval | Over regression |
|---|---|---:|---:|---|---:|
| independent contrast | position | 0.00770 | 0.00793 | 0.008250 [-0.003702, 0.022100] | 0.00000 |
| independent contrast | coding | 0.00770 | 0.00793 | 0.020750 [-0.000501, 0.045705] | 0.00000 |
| removed | position | 0.00000 | 0.00000 | 0.000000 [0.000000, 0.000000] | 0.00000 |
| removed | coding | 0.00000 | 0.00000 | 0.000000 [0.000000, 0.000000] | 0.00000 |
| restored | position | 0.00770 | 0.00784 | 0.008650 [-0.016751, 0.027756] | 0.00000 |
| restored | coding | 0.00770 | 0.00784 | 0.000000 [-0.012801, 0.013852] | 0.00000 |

The regression matched the separate choices throughout. The exact benefit of context disappeared on removal and returned on restoration. Conditioning the choice does not require separate procedures here.

[Design](EXTENSIONS.md) · [Scores](../../../results/v35/extensions/D-return_CELLS.json) · [Checks](../../../results/v35/extensions/D-return_VALIDITY.json)

## What did the equal-size decoder comparison cost?

These timings cover the four-command and smooth split-study models only. Each batch has 200 episodes of eight steps. Warm estimates use twelve repetitions after the first. The reported fit time covers the common candidate set. The final columns give microseconds per step including the fit spread over the stated number of uses. No speed claim follows.

| Family | World | Rule | Bytes | Fit ms | Cold ms | Warm ms | p95 ms | 100 | 10,000 | 1,000,000 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| D | World-Iso | 4 | 688 | 34.977 | 16.133 | 16.690 | 18.865 | 360.205 | 13.929 | 10.467 |
| D | World-Iso | smooth | 688 | 34.977 | 17.472 | 16.416 | 17.315 | 360.033 | 13.758 | 10.295 |
| D | World-BioRegime | 4 | 688 | 27.233 | 16.006 | 15.893 | 16.694 | 282.263 | 12.656 | 9.960 |
| D | World-BioRegime | smooth | 688 | 27.233 | 16.364 | 18.224 | 20.140 | 283.720 | 14.114 | 11.418 |
| E | World-Iso | 4 | 688 | 31.008 | 16.342 | 16.152 | 17.755 | 320.173 | 13.196 | 10.126 |
| E | World-Iso | smooth | 688 | 31.008 | 16.177 | 15.551 | 16.304 | 319.797 | 12.820 | 9.750 |
| E | World-BioRegime | 4 | 688 | 28.086 | 16.354 | 15.901 | 16.382 | 290.801 | 12.747 | 9.966 |
| E | World-BioRegime | smooth | 688 | 28.086 | 16.118 | 16.460 | 17.291 | 291.151 | 13.096 | 10.316 |

The full results preserve the individual layout estimates, block variation, residuals and failure records where measured. Shared operation counts and coefficient sizes do not certify equal latency. These are exploratory tests. No family-wide decision or estimate of the number of procedures follows.
