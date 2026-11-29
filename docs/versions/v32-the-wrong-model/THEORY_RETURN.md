# V32 · What a wrong model costs

Codex ran the two unchanged fits in Gear 2 using the approved one-rating-per-day rule. All 52 cells passed full replay and independent reconstruction in 0.72 of the 16 CPU-hours. With 14 days, no shared prompt noise and two thirds of ratings at the floor, the pooled-slopes reader’s rank correlation with true usual level fell from 0.87 in the benchmark to 0.21. At 30 occasions, both fits tracked true reaction strength (rank correlations 0.80–0.81). Their association with exposure averaged -0.51 across maker types and was at most 0.10 within either type. In these simulated diaries, watching matched a question of reliability 0.6 by day 14 for usual level in all six conditions and by day 56 for need share in all six. Asking about reaction strength still beat 120 days of watching in both heavy-floor conditions.

## Study and limits

How well do the two supplied readers recover a person's settings when the diary follows V31’s equations, and how many observations match one noisy answer? The 52 cells passed full seed replay and independent summary reconstruction. XA and XB used 560 independent maker worlds of 300 people. XC reused all 480 XA worlds. The build, checks, queue and final evidence audit used 0.716 CPU-hours under the 16-hour ceiling. The comparison uses 20 worlds per cell here. The supplied pooled-slopes reference used 30 worlds of 500 people, and the supplied inverted-model reference used 12 worlds of 300 people, dropping to eight worlds at 120 days. The approved one-rating export selected a response independently at each occasion and labeled its event. Each method saw the same selected ratings. Results describe the readers on these constructed populations. The changed observation rule, events, floors and signal-to-noise ratio all contribute to the benchmark difference. The tested reliability and mapping from reactivities to a dial and share are assumptions. Recovery in people remains open. [Protocol](README.md) · [Validity receipt](../../../results/v32/FINAL_VALIDITY.json) · [Complete summaries and denominators](../../../results/v32/CELL_SUMMARIES.json).

## XA · Diary recovery

XA found 12 reader–setting comparisons where the supplied mean met 0.70 and the V31 diary fell below it. These crossings flag the corresponding observation counts for caution in real diaries.

Each row is a floor, shared-noise standard deviation, diary length, reader and target. Recovery is the mean within-world Spearman rank correlation between the fitted and planted setting. Difference is here minus the matched middle-spread diary. The last two columns give the count out of 20 reaching 0.70 here and the corresponding fraction in the supplied worlds.

| Floor | Noise SD | Days | Reader | Target | Here | Bundle | Difference | At bar here | Bundle fraction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| none | 0.0 | 14 | Inverted model | Usual level | 0.953 | 0.906 | 0.047 | 20/20 | 1.000 |
| none | 0.0 | 14 | Inverted model | Reaction dial | 0.764 | 0.438 | 0.326 | 20/20 | 0.000 |
| none | 0.0 | 14 | Inverted model | First need’s share | 0.797 | 0.275 | 0.522 | 20/20 | 0.000 |
| none | 0.0 | 14 | Pooled slopes | Usual level | 0.875 | 0.871 | 0.004 | 20/20 | 1.000 |
| none | 0.0 | 14 | Pooled slopes | Reaction dial | 0.712 | 0.329 | 0.383 | 12/20 | 0.000 |
| none | 0.0 | 14 | Pooled slopes | First need’s share | 0.776 | 0.217 | 0.559 | 20/20 | 0.000 |
| none | 0.0 | 30 | Inverted model | Usual level | 0.974 | 0.932 | 0.042 | 20/20 | 1.000 |
| none | 0.0 | 30 | Inverted model | Reaction dial | 0.882 | 0.553 | 0.329 | 20/20 | 0.000 |
| none | 0.0 | 30 | Inverted model | First need’s share | 0.893 | 0.401 | 0.492 | 20/20 | 0.000 |
| none | 0.0 | 30 | Pooled slopes | Usual level | 0.926 | 0.926 | -0.000 | 20/20 | 1.000 |
| none | 0.0 | 30 | Pooled slopes | Reaction dial | 0.836 | 0.486 | 0.351 | 20/20 | 0.000 |
| none | 0.0 | 30 | Pooled slopes | First need’s share | 0.862 | 0.352 | 0.510 | 20/20 | 0.000 |
| none | 0.0 | 56 | Inverted model | Usual level | 0.986 | 0.948 | 0.038 | 20/20 | 1.000 |
| none | 0.0 | 56 | Inverted model | Reaction dial | 0.932 | 0.663 | 0.269 | 20/20 | 0.083 |
| none | 0.0 | 56 | Inverted model | First need’s share | 0.940 | 0.493 | 0.448 | 20/20 | 0.000 |
| none | 0.0 | 56 | Pooled slopes | Usual level | 0.952 | 0.944 | 0.008 | 20/20 | 1.000 |
| none | 0.0 | 56 | Pooled slopes | Reaction dial | 0.905 | 0.599 | 0.306 | 20/20 | 0.000 |
| none | 0.0 | 56 | Pooled slopes | First need’s share | 0.918 | 0.480 | 0.438 | 20/20 | 0.000 |
| none | 0.0 | 120 | Inverted model | Usual level | 0.992 | 0.962 | 0.031 | 20/20 | 1.000 |
| none | 0.0 | 120 | Inverted model | Reaction dial | 0.965 | 0.804 | 0.161 | 20/20 | 1.000 |
| none | 0.0 | 120 | Inverted model | First need’s share | 0.967 | 0.672 | 0.295 | 20/20 | 0.250 |
| none | 0.0 | 120 | Pooled slopes | Usual level | 0.966 | 0.951 | 0.015 | 20/20 | 1.000 |
| none | 0.0 | 120 | Pooled slopes | Reaction dial | 0.950 | 0.693 | 0.258 | 20/20 | 0.400 |
| none | 0.0 | 120 | Pooled slopes | First need’s share | 0.956 | 0.633 | 0.323 | 20/20 | 0.000 |
| none | 0.5 | 14 | Inverted model | Usual level | 0.903 | 0.906 | -0.003 | 20/20 | 1.000 |
| none | 0.5 | 14 | Inverted model | Reaction dial | 0.676 | 0.438 | 0.238 | 6/20 | 0.000 |
| none | 0.5 | 14 | Inverted model | First need’s share | 0.702 | 0.275 | 0.427 | 12/20 | 0.000 |
| none | 0.5 | 14 | Pooled slopes | Usual level | 0.781 | 0.871 | -0.090 | 20/20 | 1.000 |
| none | 0.5 | 14 | Pooled slopes | Reaction dial | 0.601 | 0.329 | 0.272 | 0/20 | 0.000 |
| none | 0.5 | 14 | Pooled slopes | First need’s share | 0.676 | 0.217 | 0.458 | 7/20 | 0.000 |
| none | 0.5 | 30 | Inverted model | Usual level | 0.950 | 0.932 | 0.018 | 20/20 | 1.000 |
| none | 0.5 | 30 | Inverted model | Reaction dial | 0.802 | 0.553 | 0.249 | 20/20 | 0.000 |
| none | 0.5 | 30 | Inverted model | First need’s share | 0.825 | 0.401 | 0.425 | 20/20 | 0.000 |
| none | 0.5 | 30 | Pooled slopes | Usual level | 0.888 | 0.926 | -0.038 | 20/20 | 1.000 |
| none | 0.5 | 30 | Pooled slopes | Reaction dial | 0.745 | 0.486 | 0.259 | 19/20 | 0.000 |
| none | 0.5 | 30 | Pooled slopes | First need’s share | 0.786 | 0.352 | 0.434 | 20/20 | 0.000 |
| none | 0.5 | 56 | Inverted model | Usual level | 0.972 | 0.948 | 0.024 | 20/20 | 1.000 |
| none | 0.5 | 56 | Inverted model | Reaction dial | 0.876 | 0.663 | 0.213 | 20/20 | 0.083 |
| none | 0.5 | 56 | Inverted model | First need’s share | 0.885 | 0.493 | 0.392 | 20/20 | 0.000 |
| none | 0.5 | 56 | Pooled slopes | Usual level | 0.929 | 0.944 | -0.015 | 20/20 | 1.000 |
| none | 0.5 | 56 | Pooled slopes | Reaction dial | 0.838 | 0.599 | 0.239 | 20/20 | 0.000 |
| none | 0.5 | 56 | Pooled slopes | First need’s share | 0.852 | 0.480 | 0.372 | 20/20 | 0.000 |
| none | 0.5 | 120 | Inverted model | Usual level | 0.984 | 0.962 | 0.022 | 20/20 | 1.000 |
| none | 0.5 | 120 | Inverted model | Reaction dial | 0.930 | 0.804 | 0.126 | 20/20 | 1.000 |
| none | 0.5 | 120 | Inverted model | First need’s share | 0.939 | 0.672 | 0.267 | 20/20 | 0.250 |
| none | 0.5 | 120 | Pooled slopes | Usual level | 0.952 | 0.951 | 0.001 | 20/20 | 1.000 |
| none | 0.5 | 120 | Pooled slopes | Reaction dial | 0.909 | 0.693 | 0.216 | 20/20 | 0.400 |
| none | 0.5 | 120 | Pooled slopes | First need’s share | 0.920 | 0.633 | 0.288 | 20/20 | 0.000 |
| third | 0.0 | 14 | Inverted model | Usual level | 0.905 | 0.906 | -0.001 | 20/20 | 1.000 |
| third | 0.0 | 14 | Inverted model | Reaction dial | 0.675 | 0.438 | 0.236 | 5/20 | 0.000 |
| third | 0.0 | 14 | Inverted model | First need’s share | 0.763 | 0.275 | 0.488 | 19/20 | 0.000 |
| third | 0.0 | 14 | Pooled slopes | Usual level | 0.647 | 0.871 | -0.223 | 2/20 | 1.000 |
| third | 0.0 | 14 | Pooled slopes | Reaction dial | 0.690 | 0.329 | 0.362 | 9/20 | 0.000 |
| third | 0.0 | 14 | Pooled slopes | First need’s share | 0.754 | 0.217 | 0.537 | 19/20 | 0.000 |
| third | 0.0 | 30 | Inverted model | Usual level | 0.950 | 0.932 | 0.018 | 20/20 | 1.000 |
| third | 0.0 | 30 | Inverted model | Reaction dial | 0.749 | 0.553 | 0.196 | 19/20 | 0.000 |
| third | 0.0 | 30 | Inverted model | First need’s share | 0.868 | 0.401 | 0.467 | 20/20 | 0.000 |
| third | 0.0 | 30 | Pooled slopes | Usual level | 0.771 | 0.926 | -0.155 | 19/20 | 1.000 |
| third | 0.0 | 30 | Pooled slopes | Reaction dial | 0.745 | 0.486 | 0.259 | 18/20 | 0.000 |
| third | 0.0 | 30 | Pooled slopes | First need’s share | 0.840 | 0.352 | 0.488 | 20/20 | 0.000 |
| third | 0.0 | 56 | Inverted model | Usual level | 0.971 | 0.948 | 0.023 | 20/20 | 1.000 |
| third | 0.0 | 56 | Inverted model | Reaction dial | 0.796 | 0.663 | 0.133 | 20/20 | 0.083 |
| third | 0.0 | 56 | Inverted model | First need’s share | 0.920 | 0.493 | 0.428 | 20/20 | 0.000 |
| third | 0.0 | 56 | Pooled slopes | Usual level | 0.817 | 0.944 | -0.127 | 20/20 | 1.000 |
| third | 0.0 | 56 | Pooled slopes | Reaction dial | 0.793 | 0.599 | 0.194 | 20/20 | 0.000 |
| third | 0.0 | 56 | Pooled slopes | First need’s share | 0.902 | 0.480 | 0.422 | 20/20 | 0.000 |
| third | 0.0 | 120 | Inverted model | Usual level | 0.985 | 0.962 | 0.023 | 20/20 | 1.000 |
| third | 0.0 | 120 | Inverted model | Reaction dial | 0.810 | 0.804 | 0.006 | 20/20 | 1.000 |
| third | 0.0 | 120 | Inverted model | First need’s share | 0.953 | 0.672 | 0.281 | 20/20 | 0.250 |
| third | 0.0 | 120 | Pooled slopes | Usual level | 0.857 | 0.951 | -0.094 | 20/20 | 1.000 |
| third | 0.0 | 120 | Pooled slopes | Reaction dial | 0.808 | 0.693 | 0.115 | 20/20 | 0.400 |
| third | 0.0 | 120 | Pooled slopes | First need’s share | 0.943 | 0.633 | 0.311 | 20/20 | 0.000 |
| third | 0.5 | 14 | Inverted model | Usual level | 0.869 | 0.906 | -0.036 | 20/20 | 1.000 |
| third | 0.5 | 14 | Inverted model | Reaction dial | 0.599 | 0.438 | 0.161 | 0/20 | 0.000 |
| third | 0.5 | 14 | Inverted model | First need’s share | 0.676 | 0.275 | 0.401 | 4/20 | 0.000 |
| third | 0.5 | 14 | Pooled slopes | Usual level | 0.633 | 0.871 | -0.238 | 0/20 | 1.000 |
| third | 0.5 | 14 | Pooled slopes | Reaction dial | 0.604 | 0.329 | 0.276 | 1/20 | 0.000 |
| third | 0.5 | 14 | Pooled slopes | First need’s share | 0.664 | 0.217 | 0.447 | 4/20 | 0.000 |
| third | 0.5 | 30 | Inverted model | Usual level | 0.930 | 0.932 | -0.002 | 20/20 | 1.000 |
| third | 0.5 | 30 | Inverted model | Reaction dial | 0.730 | 0.553 | 0.177 | 17/20 | 0.000 |
| third | 0.5 | 30 | Inverted model | First need’s share | 0.799 | 0.401 | 0.398 | 20/20 | 0.000 |
| third | 0.5 | 30 | Pooled slopes | Usual level | 0.761 | 0.926 | -0.165 | 20/20 | 1.000 |
| third | 0.5 | 30 | Pooled slopes | Reaction dial | 0.726 | 0.486 | 0.240 | 19/20 | 0.000 |
| third | 0.5 | 30 | Pooled slopes | First need’s share | 0.765 | 0.352 | 0.413 | 20/20 | 0.000 |
| third | 0.5 | 56 | Inverted model | Usual level | 0.954 | 0.948 | 0.006 | 20/20 | 1.000 |
| third | 0.5 | 56 | Inverted model | Reaction dial | 0.783 | 0.663 | 0.120 | 20/20 | 0.083 |
| third | 0.5 | 56 | Inverted model | First need’s share | 0.872 | 0.493 | 0.379 | 20/20 | 0.000 |
| third | 0.5 | 56 | Pooled slopes | Usual level | 0.816 | 0.944 | -0.128 | 20/20 | 1.000 |
| third | 0.5 | 56 | Pooled slopes | Reaction dial | 0.781 | 0.599 | 0.182 | 20/20 | 0.000 |
| third | 0.5 | 56 | Pooled slopes | First need’s share | 0.844 | 0.480 | 0.364 | 20/20 | 0.000 |
| third | 0.5 | 120 | Inverted model | Usual level | 0.979 | 0.962 | 0.017 | 20/20 | 1.000 |
| third | 0.5 | 120 | Inverted model | Reaction dial | 0.808 | 0.804 | 0.004 | 20/20 | 1.000 |
| third | 0.5 | 120 | Inverted model | First need’s share | 0.930 | 0.672 | 0.258 | 20/20 | 0.250 |
| third | 0.5 | 120 | Pooled slopes | Usual level | 0.865 | 0.951 | -0.086 | 20/20 | 1.000 |
| third | 0.5 | 120 | Pooled slopes | Reaction dial | 0.809 | 0.693 | 0.116 | 20/20 | 0.400 |
| third | 0.5 | 120 | Pooled slopes | First need’s share | 0.912 | 0.633 | 0.279 | 20/20 | 0.000 |
| two-thirds | 0.0 | 14 | Inverted model | Usual level | 0.772 | 0.906 | -0.134 | 20/20 | 1.000 |
| two-thirds | 0.0 | 14 | Inverted model | Reaction dial | 0.594 | 0.438 | 0.156 | 0/20 | 0.000 |
| two-thirds | 0.0 | 14 | Inverted model | First need’s share | 0.698 | 0.275 | 0.424 | 11/20 | 0.000 |
| two-thirds | 0.0 | 14 | Pooled slopes | Usual level | 0.215 | 0.871 | -0.656 | 0/20 | 1.000 |
| two-thirds | 0.0 | 14 | Pooled slopes | Reaction dial | 0.642 | 0.329 | 0.314 | 2/20 | 0.000 |
| two-thirds | 0.0 | 14 | Pooled slopes | First need’s share | 0.700 | 0.217 | 0.483 | 13/20 | 0.000 |
| two-thirds | 0.0 | 30 | Inverted model | Usual level | 0.854 | 0.932 | -0.078 | 20/20 | 1.000 |
| two-thirds | 0.0 | 30 | Inverted model | Reaction dial | 0.666 | 0.553 | 0.113 | 3/20 | 0.000 |
| two-thirds | 0.0 | 30 | Inverted model | First need’s share | 0.824 | 0.401 | 0.424 | 20/20 | 0.000 |
| two-thirds | 0.0 | 30 | Pooled slopes | Usual level | 0.273 | 0.926 | -0.653 | 0/20 | 1.000 |
| two-thirds | 0.0 | 30 | Pooled slopes | Reaction dial | 0.680 | 0.486 | 0.195 | 8/20 | 0.000 |
| two-thirds | 0.0 | 30 | Pooled slopes | First need’s share | 0.791 | 0.352 | 0.439 | 20/20 | 0.000 |
| two-thirds | 0.0 | 56 | Inverted model | Usual level | 0.899 | 0.948 | -0.049 | 20/20 | 1.000 |
| two-thirds | 0.0 | 56 | Inverted model | Reaction dial | 0.681 | 0.663 | 0.018 | 3/20 | 0.083 |
| two-thirds | 0.0 | 56 | Inverted model | First need’s share | 0.884 | 0.493 | 0.391 | 20/20 | 0.000 |
| two-thirds | 0.0 | 56 | Pooled slopes | Usual level | 0.311 | 0.944 | -0.633 | 0/20 | 1.000 |
| two-thirds | 0.0 | 56 | Pooled slopes | Reaction dial | 0.693 | 0.599 | 0.093 | 8/20 | 0.000 |
| two-thirds | 0.0 | 56 | Pooled slopes | First need’s share | 0.857 | 0.480 | 0.377 | 20/20 | 0.000 |
| two-thirds | 0.0 | 120 | Inverted model | Usual level | 0.943 | 0.962 | -0.019 | 20/20 | 1.000 |
| two-thirds | 0.0 | 120 | Inverted model | Reaction dial | 0.688 | 0.804 | -0.116 | 8/20 | 1.000 |
| two-thirds | 0.0 | 120 | Inverted model | First need’s share | 0.929 | 0.672 | 0.256 | 20/20 | 0.250 |
| two-thirds | 0.0 | 120 | Pooled slopes | Usual level | 0.362 | 0.951 | -0.589 | 0/20 | 1.000 |
| two-thirds | 0.0 | 120 | Pooled slopes | Reaction dial | 0.691 | 0.693 | -0.002 | 9/20 | 0.400 |
| two-thirds | 0.0 | 120 | Pooled slopes | First need’s share | 0.912 | 0.633 | 0.279 | 20/20 | 0.000 |
| two-thirds | 0.5 | 14 | Inverted model | Usual level | 0.766 | 0.906 | -0.139 | 20/20 | 1.000 |
| two-thirds | 0.5 | 14 | Inverted model | Reaction dial | 0.526 | 0.438 | 0.088 | 0/20 | 0.000 |
| two-thirds | 0.5 | 14 | Inverted model | First need’s share | 0.638 | 0.275 | 0.363 | 0/20 | 0.000 |
| two-thirds | 0.5 | 14 | Pooled slopes | Usual level | 0.324 | 0.871 | -0.546 | 0/20 | 1.000 |
| two-thirds | 0.5 | 14 | Pooled slopes | Reaction dial | 0.561 | 0.329 | 0.233 | 0/20 | 0.000 |
| two-thirds | 0.5 | 14 | Pooled slopes | First need’s share | 0.630 | 0.217 | 0.412 | 1/20 | 0.000 |
| two-thirds | 0.5 | 30 | Inverted model | Usual level | 0.841 | 0.932 | -0.091 | 20/20 | 1.000 |
| two-thirds | 0.5 | 30 | Inverted model | Reaction dial | 0.600 | 0.553 | 0.047 | 0/20 | 0.000 |
| two-thirds | 0.5 | 30 | Inverted model | First need’s share | 0.750 | 0.401 | 0.349 | 19/20 | 0.000 |
| two-thirds | 0.5 | 30 | Pooled slopes | Usual level | 0.373 | 0.926 | -0.554 | 0/20 | 1.000 |
| two-thirds | 0.5 | 30 | Pooled slopes | Reaction dial | 0.632 | 0.486 | 0.146 | 0/20 | 0.000 |
| two-thirds | 0.5 | 30 | Pooled slopes | First need’s share | 0.722 | 0.352 | 0.370 | 16/20 | 0.000 |
| two-thirds | 0.5 | 56 | Inverted model | Usual level | 0.903 | 0.948 | -0.045 | 20/20 | 1.000 |
| two-thirds | 0.5 | 56 | Inverted model | Reaction dial | 0.675 | 0.663 | 0.012 | 8/20 | 0.083 |
| two-thirds | 0.5 | 56 | Inverted model | First need’s share | 0.832 | 0.493 | 0.340 | 20/20 | 0.000 |
| two-thirds | 0.5 | 56 | Pooled slopes | Usual level | 0.440 | 0.944 | -0.504 | 0/20 | 1.000 |
| two-thirds | 0.5 | 56 | Pooled slopes | Reaction dial | 0.696 | 0.599 | 0.096 | 13/20 | 0.000 |
| two-thirds | 0.5 | 56 | Pooled slopes | First need’s share | 0.806 | 0.480 | 0.326 | 20/20 | 0.000 |
| two-thirds | 0.5 | 120 | Inverted model | Usual level | 0.945 | 0.962 | -0.017 | 20/20 | 1.000 |
| two-thirds | 0.5 | 120 | Inverted model | Reaction dial | 0.694 | 0.804 | -0.110 | 10/20 | 1.000 |
| two-thirds | 0.5 | 120 | Inverted model | First need’s share | 0.897 | 0.672 | 0.225 | 20/20 | 0.250 |
| two-thirds | 0.5 | 120 | Pooled slopes | Usual level | 0.495 | 0.951 | -0.456 | 0/20 | 1.000 |
| two-thirds | 0.5 | 120 | Pooled slopes | Reaction dial | 0.704 | 0.693 | 0.011 | 11/20 | 0.400 |
| two-thirds | 0.5 | 120 | Pooled slopes | First need’s share | 0.875 | 0.633 | 0.243 | 20/20 | 0.000 |

## XB · Exposure and reaction

At 30 occasions in XB’s equal mixture, reaction and exposure correlated with the fitted dial at 0.809 and -0.506 for pooled slopes, and 0.801 and -0.520 for the inverted model. The within-type rows show how much of the pooled association survives within each population.

Rows separate the mixed population and each maker type. The target is the true exposure rate or reaction strength, and the estimate is always the fitted dial. The bundle’s dial recovery is a contextual comparison for reaction. A dash marks the missing exposure comparator.

| Occasions | Population | Reader | Dial against | Here | Bundle | Difference | At bar here |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 14 | exposed | Inverted model | exposure | -0.059 | — | — | 0/20 |
| 14 | exposed | Inverted model | reaction | 0.383 | 0.438 | -0.055 | 0/20 |
| 14 | exposed | Pooled slopes | exposure | 0.044 | — | — | 0/20 |
| 14 | exposed | Pooled slopes | reaction | 0.479 | 0.329 | 0.151 | 0/20 |
| 14 | mixed | Inverted model | exposure | -0.454 | — | — | 0/20 |
| 14 | mixed | Inverted model | reaction | 0.671 | 0.438 | 0.233 | 2/20 |
| 14 | mixed | Pooled slopes | exposure | -0.455 | — | — | 0/20 |
| 14 | mixed | Pooled slopes | reaction | 0.755 | 0.329 | 0.426 | 16/20 |
| 14 | reactive | Inverted model | exposure | 0.112 | — | — | 0/20 |
| 14 | reactive | Inverted model | reaction | 0.332 | 0.438 | -0.107 | 0/20 |
| 14 | reactive | Pooled slopes | exposure | 0.025 | — | — | 0/20 |
| 14 | reactive | Pooled slopes | reaction | 0.495 | 0.329 | 0.166 | 0/20 |
| 30 | exposed | Inverted model | exposure | 0.015 | — | — | 0/20 |
| 30 | exposed | Inverted model | reaction | 0.543 | 0.553 | -0.010 | 0/20 |
| 30 | exposed | Pooled slopes | exposure | 0.044 | — | — | 0/20 |
| 30 | exposed | Pooled slopes | reaction | 0.549 | 0.486 | 0.063 | 0/20 |
| 30 | mixed | Inverted model | exposure | -0.520 | — | — | 0/20 |
| 30 | mixed | Inverted model | reaction | 0.801 | 0.553 | 0.248 | 20/20 |
| 30 | mixed | Pooled slopes | exposure | -0.506 | — | — | 0/20 |
| 30 | mixed | Pooled slopes | reaction | 0.809 | 0.486 | 0.323 | 20/20 |
| 30 | reactive | Inverted model | exposure | 0.098 | — | — | 0/20 |
| 30 | reactive | Inverted model | reaction | 0.492 | 0.553 | -0.061 | 0/20 |
| 30 | reactive | Pooled slopes | exposure | 0.044 | — | — | 0/20 |
| 30 | reactive | Pooled slopes | reaction | 0.568 | 0.486 | 0.082 | 0/20 |
| 56 | exposed | Inverted model | exposure | 0.044 | — | — | 0/20 |
| 56 | exposed | Inverted model | reaction | 0.679 | 0.663 | 0.016 | 7/20 |
| 56 | exposed | Pooled slopes | exposure | 0.049 | — | — | 0/20 |
| 56 | exposed | Pooled slopes | reaction | 0.657 | 0.599 | 0.058 | 3/20 |
| 56 | mixed | Inverted model | exposure | -0.556 | — | — | 0/20 |
| 56 | mixed | Inverted model | reaction | 0.872 | 0.663 | 0.209 | 20/20 |
| 56 | mixed | Pooled slopes | exposure | -0.551 | — | — | 0/20 |
| 56 | mixed | Pooled slopes | reaction | 0.869 | 0.599 | 0.270 | 20/20 |
| 56 | reactive | Inverted model | exposure | 0.063 | — | — | 0/20 |
| 56 | reactive | Inverted model | reaction | 0.603 | 0.663 | -0.060 | 1/20 |
| 56 | reactive | Pooled slopes | exposure | 0.041 | — | — | 0/20 |
| 56 | reactive | Pooled slopes | reaction | 0.604 | 0.599 | 0.005 | 1/20 |
| 120 | exposed | Inverted model | exposure | 0.068 | — | — | 0/20 |
| 120 | exposed | Inverted model | reaction | 0.796 | 0.804 | -0.008 | 20/20 |
| 120 | exposed | Pooled slopes | exposure | 0.058 | — | — | 0/20 |
| 120 | exposed | Pooled slopes | reaction | 0.772 | 0.693 | 0.079 | 20/20 |
| 120 | mixed | Inverted model | exposure | -0.594 | — | — | 0/20 |
| 120 | mixed | Inverted model | reaction | 0.932 | 0.804 | 0.128 | 20/20 |
| 120 | mixed | Pooled slopes | exposure | -0.591 | — | — | 0/20 |
| 120 | mixed | Pooled slopes | reaction | 0.923 | 0.693 | 0.231 | 20/20 |
| 120 | reactive | Inverted model | exposure | 0.078 | — | — | 0/20 |
| 120 | reactive | Inverted model | reaction | 0.750 | 0.804 | -0.054 | 19/20 |
| 120 | reactive | Pooled slopes | exposure | 0.075 | — | — | 0/20 |
| 120 | reactive | Pooled slopes | reaction | 0.732 | 0.693 | 0.040 | 18/20 |

## XC · One question versus watching

At reliability 0.6, watching still trailed asking about the first need’s share at every sampled count in 0 of six floor/noise settings. Watching had caught up on usual level by the first 14-day measurement in 6 of six. Where the comparison stays right-censored, asking remains the more accurate option through the observed diary lengths.

Each row compares the answer alone, the inverted fit alone and their precision-weighted combination in the same XA world. The reference and difference apply only to watching. Counts at 0.70 are shown in ask/watch/combined order, each out of 20 worlds. The last column brackets the first sampled match using the mean correlations. A later reversal means watching fell below asking again. The bundle contains no question or combination benchmark.

| Floor | Noise SD | Days | Reliability | Target | Ask | Watch | Combined | Bundle watch | Watch difference | At bar A/W/C | Days to match |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| none | 0.0 | 14 | 0.4 | Usual level | 0.637 | 0.953 | 0.956 | 0.906 | 0.047 | 1/20/20 | ≤14 |
| none | 0.0 | 14 | 0.4 | Reaction dial | 0.573 | 0.764 | 0.807 | 0.438 | 0.326 | 0/20/20 | ≤14 |
| none | 0.0 | 14 | 0.4 | First need’s share | 0.617 | 0.797 | 0.847 | 0.275 | 0.522 | 0/20/20 | ≤14 |
| none | 0.0 | 14 | 0.6 | Usual level | 0.775 | 0.953 | 0.959 | 0.906 | 0.047 | 20/20/20 | ≤14 |
| none | 0.0 | 14 | 0.6 | Reaction dial | 0.719 | 0.764 | 0.843 | 0.438 | 0.326 | 14/20/20 | ≤14 |
| none | 0.0 | 14 | 0.6 | First need’s share | 0.763 | 0.797 | 0.881 | 0.275 | 0.522 | 20/20/20 | ≤14 |
| none | 0.0 | 14 | 0.8 | Usual level | 0.893 | 0.953 | 0.966 | 0.906 | 0.047 | 20/20/20 | ≤14 |
| none | 0.0 | 14 | 0.8 | Reaction dial | 0.855 | 0.764 | 0.897 | 0.438 | 0.326 | 20/20/20 | (14, 30] |
| none | 0.0 | 14 | 0.8 | First need’s share | 0.889 | 0.797 | 0.926 | 0.275 | 0.522 | 20/20/20 | (14, 30] |
| none | 0.0 | 14 | 0.6-pulled | Usual level | 0.775 | 0.953 | 0.959 | 0.906 | 0.047 | 20/20/20 | ≤14 |
| none | 0.0 | 14 | 0.6-pulled | Reaction dial | 0.719 | 0.764 | 0.842 | 0.438 | 0.326 | 14/20/20 | ≤14 |
| none | 0.0 | 14 | 0.6-pulled | First need’s share | 0.763 | 0.797 | 0.880 | 0.275 | 0.522 | 20/20/20 | ≤14 |
| none | 0.0 | 30 | 0.4 | Usual level | 0.588 | 0.974 | 0.975 | 0.932 | 0.042 | 0/20/20 | ≤14 |
| none | 0.0 | 30 | 0.4 | Reaction dial | 0.576 | 0.882 | 0.895 | 0.553 | 0.329 | 0/20/20 | ≤14 |
| none | 0.0 | 30 | 0.4 | First need’s share | 0.622 | 0.893 | 0.909 | 0.401 | 0.492 | 0/20/20 | ≤14 |
| none | 0.0 | 30 | 0.6 | Usual level | 0.741 | 0.974 | 0.976 | 0.932 | 0.042 | 17/20/20 | ≤14 |
| none | 0.0 | 30 | 0.6 | Reaction dial | 0.720 | 0.882 | 0.907 | 0.553 | 0.329 | 15/20/20 | ≤14 |
| none | 0.0 | 30 | 0.6 | First need’s share | 0.769 | 0.893 | 0.923 | 0.401 | 0.492 | 20/20/20 | ≤14 |
| none | 0.0 | 30 | 0.8 | Usual level | 0.876 | 0.974 | 0.978 | 0.932 | 0.042 | 20/20/20 | ≤14 |
| none | 0.0 | 30 | 0.8 | Reaction dial | 0.855 | 0.882 | 0.929 | 0.553 | 0.329 | 20/20/20 | (14, 30] |
| none | 0.0 | 30 | 0.8 | First need’s share | 0.892 | 0.893 | 0.947 | 0.401 | 0.492 | 20/20/20 | (14, 30] |
| none | 0.0 | 30 | 0.6-pulled | Usual level | 0.741 | 0.974 | 0.976 | 0.932 | 0.042 | 17/20/20 | ≤14 |
| none | 0.0 | 30 | 0.6-pulled | Reaction dial | 0.720 | 0.882 | 0.907 | 0.553 | 0.329 | 15/20/20 | ≤14 |
| none | 0.0 | 30 | 0.6-pulled | First need’s share | 0.769 | 0.893 | 0.924 | 0.401 | 0.492 | 20/20/20 | ≤14 |
| none | 0.0 | 56 | 0.4 | Usual level | 0.632 | 0.986 | 0.986 | 0.948 | 0.038 | 0/20/20 | ≤14 |
| none | 0.0 | 56 | 0.4 | Reaction dial | 0.581 | 0.932 | 0.937 | 0.663 | 0.269 | 0/20/20 | ≤14 |
| none | 0.0 | 56 | 0.4 | First need’s share | 0.631 | 0.940 | 0.947 | 0.493 | 0.448 | 0/20/20 | ≤14 |
| none | 0.0 | 56 | 0.6 | Usual level | 0.770 | 0.986 | 0.986 | 0.948 | 0.038 | 20/20/20 | ≤14 |
| none | 0.0 | 56 | 0.6 | Reaction dial | 0.722 | 0.932 | 0.941 | 0.663 | 0.269 | 15/20/20 | ≤14 |
| none | 0.0 | 56 | 0.6 | First need’s share | 0.774 | 0.940 | 0.952 | 0.493 | 0.448 | 20/20/20 | ≤14 |
| none | 0.0 | 56 | 0.8 | Usual level | 0.891 | 0.986 | 0.987 | 0.948 | 0.038 | 20/20/20 | ≤14 |
| none | 0.0 | 56 | 0.8 | Reaction dial | 0.858 | 0.932 | 0.951 | 0.663 | 0.269 | 20/20/20 | (14, 30] |
| none | 0.0 | 56 | 0.8 | First need’s share | 0.894 | 0.940 | 0.963 | 0.493 | 0.448 | 20/20/20 | (14, 30] |
| none | 0.0 | 56 | 0.6-pulled | Usual level | 0.770 | 0.986 | 0.986 | 0.948 | 0.038 | 20/20/20 | ≤14 |
| none | 0.0 | 56 | 0.6-pulled | Reaction dial | 0.722 | 0.932 | 0.941 | 0.663 | 0.269 | 15/20/20 | ≤14 |
| none | 0.0 | 56 | 0.6-pulled | First need’s share | 0.774 | 0.940 | 0.953 | 0.493 | 0.448 | 20/20/20 | ≤14 |
| none | 0.0 | 120 | 0.4 | Usual level | 0.614 | 0.992 | 0.993 | 0.962 | 0.031 | 0/20/20 | ≤14 |
| none | 0.0 | 120 | 0.4 | Reaction dial | 0.583 | 0.965 | 0.965 | 0.804 | 0.161 | 0/20/20 | ≤14 |
| none | 0.0 | 120 | 0.4 | First need’s share | 0.633 | 0.967 | 0.969 | 0.672 | 0.295 | 0/20/20 | ≤14 |
| none | 0.0 | 120 | 0.6 | Usual level | 0.757 | 0.992 | 0.993 | 0.962 | 0.031 | 20/20/20 | ≤14 |
| none | 0.0 | 120 | 0.6 | Reaction dial | 0.721 | 0.965 | 0.967 | 0.804 | 0.161 | 15/20/20 | ≤14 |
| none | 0.0 | 120 | 0.6 | First need’s share | 0.776 | 0.967 | 0.971 | 0.672 | 0.295 | 20/20/20 | ≤14 |
| none | 0.0 | 120 | 0.8 | Usual level | 0.883 | 0.992 | 0.993 | 0.962 | 0.031 | 20/20/20 | ≤14 |
| none | 0.0 | 120 | 0.8 | Reaction dial | 0.854 | 0.965 | 0.970 | 0.804 | 0.161 | 20/20/20 | (14, 30] |
| none | 0.0 | 120 | 0.8 | First need’s share | 0.895 | 0.967 | 0.976 | 0.672 | 0.295 | 20/20/20 | (14, 30] |
| none | 0.0 | 120 | 0.6-pulled | Usual level | 0.757 | 0.992 | 0.993 | 0.962 | 0.031 | 20/20/20 | ≤14 |
| none | 0.0 | 120 | 0.6-pulled | Reaction dial | 0.721 | 0.965 | 0.967 | 0.804 | 0.161 | 15/20/20 | ≤14 |
| none | 0.0 | 120 | 0.6-pulled | First need’s share | 0.776 | 0.967 | 0.972 | 0.672 | 0.295 | 20/20/20 | ≤14 |
| none | 0.5 | 14 | 0.4 | Usual level | 0.602 | 0.903 | 0.914 | 0.906 | -0.003 | 0/20/20 | ≤14 |
| none | 0.5 | 14 | 0.4 | Reaction dial | 0.561 | 0.676 | 0.744 | 0.438 | 0.238 | 0/6/20 | ≤14 |
| none | 0.5 | 14 | 0.4 | First need’s share | 0.616 | 0.702 | 0.791 | 0.275 | 0.427 | 1/12/20 | ≤14 |
| none | 0.5 | 14 | 0.6 | Usual level | 0.752 | 0.903 | 0.923 | 0.906 | -0.003 | 20/20/20 | ≤14 |
| none | 0.5 | 14 | 0.6 | Reaction dial | 0.709 | 0.676 | 0.801 | 0.438 | 0.238 | 10/6/20 | (14, 30] |
| none | 0.5 | 14 | 0.6 | First need’s share | 0.764 | 0.702 | 0.845 | 0.275 | 0.427 | 20/12/20 | (14, 30] |
| none | 0.5 | 14 | 0.8 | Usual level | 0.881 | 0.903 | 0.943 | 0.906 | -0.003 | 20/20/20 | ≤14 |
| none | 0.5 | 14 | 0.8 | Reaction dial | 0.852 | 0.676 | 0.879 | 0.438 | 0.238 | 20/6/20 | (30, 56] |
| none | 0.5 | 14 | 0.8 | First need’s share | 0.889 | 0.702 | 0.912 | 0.275 | 0.427 | 20/12/20 | (56, 120] |
| none | 0.5 | 14 | 0.6-pulled | Usual level | 0.752 | 0.903 | 0.923 | 0.906 | -0.003 | 20/20/20 | ≤14 |
| none | 0.5 | 14 | 0.6-pulled | Reaction dial | 0.709 | 0.676 | 0.800 | 0.438 | 0.238 | 10/6/20 | (14, 30] |
| none | 0.5 | 14 | 0.6-pulled | First need’s share | 0.764 | 0.702 | 0.844 | 0.275 | 0.427 | 20/12/20 | (14, 30] |
| none | 0.5 | 30 | 0.4 | Usual level | 0.618 | 0.950 | 0.953 | 0.932 | 0.018 | 0/20/20 | ≤14 |
| none | 0.5 | 30 | 0.4 | Reaction dial | 0.589 | 0.802 | 0.837 | 0.553 | 0.249 | 0/20/20 | ≤14 |
| none | 0.5 | 30 | 0.4 | First need’s share | 0.632 | 0.825 | 0.864 | 0.401 | 0.425 | 0/20/20 | ≤14 |
| none | 0.5 | 30 | 0.6 | Usual level | 0.759 | 0.950 | 0.956 | 0.932 | 0.018 | 20/20/20 | ≤14 |
| none | 0.5 | 30 | 0.6 | Reaction dial | 0.729 | 0.802 | 0.864 | 0.553 | 0.249 | 16/20/20 | (14, 30] |
| none | 0.5 | 30 | 0.6 | First need’s share | 0.778 | 0.825 | 0.893 | 0.401 | 0.425 | 20/20/20 | (14, 30] |
| none | 0.5 | 30 | 0.8 | Usual level | 0.883 | 0.950 | 0.963 | 0.932 | 0.018 | 20/20/20 | ≤14 |
| none | 0.5 | 30 | 0.8 | Reaction dial | 0.861 | 0.802 | 0.907 | 0.553 | 0.249 | 20/20/20 | (30, 56] |
| none | 0.5 | 30 | 0.8 | First need’s share | 0.898 | 0.825 | 0.933 | 0.401 | 0.425 | 20/20/20 | (56, 120] |
| none | 0.5 | 30 | 0.6-pulled | Usual level | 0.759 | 0.950 | 0.956 | 0.932 | 0.018 | 20/20/20 | ≤14 |
| none | 0.5 | 30 | 0.6-pulled | Reaction dial | 0.729 | 0.802 | 0.862 | 0.553 | 0.249 | 16/20/20 | (14, 30] |
| none | 0.5 | 30 | 0.6-pulled | First need’s share | 0.778 | 0.825 | 0.892 | 0.401 | 0.425 | 20/20/20 | (14, 30] |
| none | 0.5 | 56 | 0.4 | Usual level | 0.619 | 0.972 | 0.973 | 0.948 | 0.024 | 0/20/20 | ≤14 |
| none | 0.5 | 56 | 0.4 | Reaction dial | 0.588 | 0.876 | 0.889 | 0.663 | 0.213 | 0/20/20 | ≤14 |
| none | 0.5 | 56 | 0.4 | First need’s share | 0.606 | 0.885 | 0.903 | 0.493 | 0.392 | 0/20/20 | ≤14 |
| none | 0.5 | 56 | 0.6 | Usual level | 0.760 | 0.972 | 0.974 | 0.948 | 0.024 | 20/20/20 | ≤14 |
| none | 0.5 | 56 | 0.6 | Reaction dial | 0.728 | 0.876 | 0.902 | 0.663 | 0.213 | 16/20/20 | (14, 30] |
| none | 0.5 | 56 | 0.6 | First need’s share | 0.758 | 0.885 | 0.918 | 0.493 | 0.392 | 20/20/20 | (14, 30] |
| none | 0.5 | 56 | 0.8 | Usual level | 0.885 | 0.972 | 0.977 | 0.948 | 0.024 | 20/20/20 | ≤14 |
| none | 0.5 | 56 | 0.8 | Reaction dial | 0.860 | 0.876 | 0.926 | 0.663 | 0.213 | 20/20/20 | (30, 56] |
| none | 0.5 | 56 | 0.8 | First need’s share | 0.887 | 0.885 | 0.943 | 0.493 | 0.392 | 20/20/20 | (56, 120] |
| none | 0.5 | 56 | 0.6-pulled | Usual level | 0.760 | 0.972 | 0.974 | 0.948 | 0.024 | 20/20/20 | ≤14 |
| none | 0.5 | 56 | 0.6-pulled | Reaction dial | 0.728 | 0.876 | 0.901 | 0.663 | 0.213 | 16/20/20 | (14, 30] |
| none | 0.5 | 56 | 0.6-pulled | First need’s share | 0.758 | 0.885 | 0.918 | 0.493 | 0.392 | 20/20/20 | (14, 30] |
| none | 0.5 | 120 | 0.4 | Usual level | 0.612 | 0.984 | 0.985 | 0.962 | 0.022 | 0/20/20 | ≤14 |
| none | 0.5 | 120 | 0.4 | Reaction dial | 0.578 | 0.930 | 0.934 | 0.804 | 0.126 | 0/20/20 | ≤14 |
| none | 0.5 | 120 | 0.4 | First need’s share | 0.617 | 0.939 | 0.945 | 0.672 | 0.267 | 0/20/20 | ≤14 |
| none | 0.5 | 120 | 0.6 | Usual level | 0.757 | 0.984 | 0.985 | 0.962 | 0.022 | 19/20/20 | ≤14 |
| none | 0.5 | 120 | 0.6 | Reaction dial | 0.720 | 0.930 | 0.939 | 0.804 | 0.126 | 17/20/20 | (14, 30] |
| none | 0.5 | 120 | 0.6 | First need’s share | 0.769 | 0.939 | 0.951 | 0.672 | 0.267 | 20/20/20 | (14, 30] |
| none | 0.5 | 120 | 0.8 | Usual level | 0.884 | 0.984 | 0.986 | 0.962 | 0.022 | 20/20/20 | ≤14 |
| none | 0.5 | 120 | 0.8 | Reaction dial | 0.856 | 0.930 | 0.949 | 0.804 | 0.126 | 20/20/20 | (30, 56] |
| none | 0.5 | 120 | 0.8 | First need’s share | 0.894 | 0.939 | 0.962 | 0.672 | 0.267 | 20/20/20 | (56, 120] |
| none | 0.5 | 120 | 0.6-pulled | Usual level | 0.757 | 0.984 | 0.985 | 0.962 | 0.022 | 19/20/20 | ≤14 |
| none | 0.5 | 120 | 0.6-pulled | Reaction dial | 0.720 | 0.930 | 0.938 | 0.804 | 0.126 | 17/20/20 | (14, 30] |
| none | 0.5 | 120 | 0.6-pulled | First need’s share | 0.769 | 0.939 | 0.952 | 0.672 | 0.267 | 20/20/20 | (14, 30] |
| third | 0.0 | 14 | 0.4 | Usual level | 0.620 | 0.905 | 0.913 | 0.906 | -0.001 | 0/20/20 | ≤14 |
| third | 0.0 | 14 | 0.4 | Reaction dial | 0.591 | 0.675 | 0.725 | 0.438 | 0.236 | 0/5/17 | ≤14 |
| third | 0.0 | 14 | 0.4 | First need’s share | 0.614 | 0.763 | 0.823 | 0.275 | 0.488 | 0/19/20 | ≤14 |
| third | 0.0 | 14 | 0.6 | Usual level | 0.762 | 0.905 | 0.923 | 0.906 | -0.001 | 20/20/20 | ≤14 |
| third | 0.0 | 14 | 0.6 | Reaction dial | 0.731 | 0.675 | 0.765 | 0.438 | 0.236 | 18/5/20 | (14, 30] |
| third | 0.0 | 14 | 0.6 | First need’s share | 0.763 | 0.763 | 0.866 | 0.275 | 0.488 | 20/19/20 | ≤14 |
| third | 0.0 | 14 | 0.8 | Usual level | 0.886 | 0.905 | 0.941 | 0.906 | -0.001 | 20/20/20 | ≤14 |
| third | 0.0 | 14 | 0.8 | Reaction dial | 0.863 | 0.675 | 0.839 | 0.438 | 0.236 | 20/5/20 | >120 |
| third | 0.0 | 14 | 0.8 | First need’s share | 0.889 | 0.763 | 0.920 | 0.275 | 0.488 | 20/19/20 | (30, 56] |
| third | 0.0 | 14 | 0.6-pulled | Usual level | 0.762 | 0.905 | 0.920 | 0.906 | -0.001 | 20/20/20 | ≤14 |
| third | 0.0 | 14 | 0.6-pulled | Reaction dial | 0.731 | 0.675 | 0.745 | 0.438 | 0.236 | 18/5/18 | (14, 30] |
| third | 0.0 | 14 | 0.6-pulled | First need’s share | 0.763 | 0.763 | 0.863 | 0.275 | 0.488 | 20/19/20 | ≤14 |
| third | 0.0 | 30 | 0.4 | Usual level | 0.613 | 0.950 | 0.954 | 0.932 | 0.018 | 0/20/20 | ≤14 |
| third | 0.0 | 30 | 0.4 | Reaction dial | 0.574 | 0.749 | 0.771 | 0.553 | 0.196 | 0/19/20 | ≤14 |
| third | 0.0 | 30 | 0.4 | First need’s share | 0.628 | 0.868 | 0.892 | 0.401 | 0.467 | 0/20/20 | ≤14 |
| third | 0.0 | 30 | 0.6 | Usual level | 0.758 | 0.950 | 0.956 | 0.932 | 0.018 | 19/20/20 | ≤14 |
| third | 0.0 | 30 | 0.6 | Reaction dial | 0.715 | 0.749 | 0.793 | 0.553 | 0.196 | 14/19/20 | (14, 30] |
| third | 0.0 | 30 | 0.6 | First need’s share | 0.774 | 0.868 | 0.912 | 0.401 | 0.467 | 20/20/20 | ≤14 |
| third | 0.0 | 30 | 0.8 | Usual level | 0.885 | 0.950 | 0.963 | 0.932 | 0.018 | 20/20/20 | ≤14 |
| third | 0.0 | 30 | 0.8 | Reaction dial | 0.851 | 0.749 | 0.839 | 0.553 | 0.196 | 20/19/20 | >120 |
| third | 0.0 | 30 | 0.8 | First need’s share | 0.895 | 0.868 | 0.941 | 0.401 | 0.467 | 20/20/20 | (30, 56] |
| third | 0.0 | 30 | 0.6-pulled | Usual level | 0.758 | 0.950 | 0.956 | 0.932 | 0.018 | 19/20/20 | ≤14 |
| third | 0.0 | 30 | 0.6-pulled | Reaction dial | 0.715 | 0.749 | 0.783 | 0.553 | 0.196 | 14/19/20 | (14, 30] |
| third | 0.0 | 30 | 0.6-pulled | First need’s share | 0.774 | 0.868 | 0.911 | 0.401 | 0.467 | 20/20/20 | ≤14 |
| third | 0.0 | 56 | 0.4 | Usual level | 0.621 | 0.971 | 0.972 | 0.948 | 0.023 | 0/20/20 | ≤14 |
| third | 0.0 | 56 | 0.4 | Reaction dial | 0.570 | 0.796 | 0.807 | 0.663 | 0.133 | 0/20/20 | ≤14 |
| third | 0.0 | 56 | 0.4 | First need’s share | 0.634 | 0.920 | 0.927 | 0.493 | 0.428 | 0/20/20 | ≤14 |
| third | 0.0 | 56 | 0.6 | Usual level | 0.762 | 0.971 | 0.973 | 0.948 | 0.023 | 20/20/20 | ≤14 |
| third | 0.0 | 56 | 0.6 | Reaction dial | 0.717 | 0.796 | 0.819 | 0.663 | 0.133 | 14/20/20 | (14, 30] |
| third | 0.0 | 56 | 0.6 | First need’s share | 0.777 | 0.920 | 0.937 | 0.493 | 0.428 | 20/20/20 | ≤14 |
| third | 0.0 | 56 | 0.8 | Usual level | 0.885 | 0.971 | 0.975 | 0.948 | 0.023 | 20/20/20 | ≤14 |
| third | 0.0 | 56 | 0.8 | Reaction dial | 0.856 | 0.796 | 0.848 | 0.663 | 0.133 | 20/20/20 | >120 |
| third | 0.0 | 56 | 0.8 | First need’s share | 0.897 | 0.920 | 0.954 | 0.493 | 0.428 | 20/20/20 | (30, 56] |
| third | 0.0 | 56 | 0.6-pulled | Usual level | 0.762 | 0.971 | 0.972 | 0.948 | 0.023 | 20/20/20 | ≤14 |
| third | 0.0 | 56 | 0.6-pulled | Reaction dial | 0.717 | 0.796 | 0.813 | 0.663 | 0.133 | 14/20/20 | (14, 30] |
| third | 0.0 | 56 | 0.6-pulled | First need’s share | 0.777 | 0.920 | 0.939 | 0.493 | 0.428 | 20/20/20 | ≤14 |
| third | 0.0 | 120 | 0.4 | Usual level | 0.618 | 0.985 | 0.985 | 0.962 | 0.023 | 1/20/20 | ≤14 |
| third | 0.0 | 120 | 0.4 | Reaction dial | 0.566 | 0.810 | 0.814 | 0.804 | 0.006 | 0/20/20 | ≤14 |
| third | 0.0 | 120 | 0.4 | First need’s share | 0.607 | 0.953 | 0.955 | 0.672 | 0.281 | 0/20/20 | ≤14 |
| third | 0.0 | 120 | 0.6 | Usual level | 0.763 | 0.985 | 0.985 | 0.962 | 0.023 | 20/20/20 | ≤14 |
| third | 0.0 | 120 | 0.6 | Reaction dial | 0.710 | 0.810 | 0.820 | 0.804 | 0.006 | 13/20/20 | (14, 30] |
| third | 0.0 | 120 | 0.6 | First need’s share | 0.760 | 0.953 | 0.959 | 0.672 | 0.281 | 19/20/20 | ≤14 |
| third | 0.0 | 120 | 0.8 | Usual level | 0.886 | 0.985 | 0.986 | 0.962 | 0.023 | 20/20/20 | ≤14 |
| third | 0.0 | 120 | 0.8 | Reaction dial | 0.849 | 0.810 | 0.837 | 0.804 | 0.006 | 20/20/20 | >120 |
| third | 0.0 | 120 | 0.8 | First need’s share | 0.888 | 0.953 | 0.967 | 0.672 | 0.281 | 20/20/20 | (30, 56] |
| third | 0.0 | 120 | 0.6-pulled | Usual level | 0.763 | 0.985 | 0.985 | 0.962 | 0.023 | 20/20/20 | ≤14 |
| third | 0.0 | 120 | 0.6-pulled | Reaction dial | 0.710 | 0.810 | 0.818 | 0.804 | 0.006 | 13/20/20 | (14, 30] |
| third | 0.0 | 120 | 0.6-pulled | First need’s share | 0.760 | 0.953 | 0.960 | 0.672 | 0.281 | 19/20/20 | ≤14 |
| third | 0.5 | 14 | 0.4 | Usual level | 0.616 | 0.869 | 0.886 | 0.906 | -0.036 | 0/20/20 | ≤14 |
| third | 0.5 | 14 | 0.4 | Reaction dial | 0.580 | 0.599 | 0.687 | 0.438 | 0.161 | 0/0/8 | ≤14 |
| third | 0.5 | 14 | 0.4 | First need’s share | 0.626 | 0.676 | 0.778 | 0.275 | 0.401 | 0/4/20 | ≤14 |
| third | 0.5 | 14 | 0.6 | Usual level | 0.759 | 0.869 | 0.902 | 0.906 | -0.036 | 20/20/20 | ≤14 |
| third | 0.5 | 14 | 0.6 | Reaction dial | 0.723 | 0.599 | 0.749 | 0.438 | 0.161 | 16/0/20 | (14, 30] |
| third | 0.5 | 14 | 0.6 | First need’s share | 0.772 | 0.676 | 0.840 | 0.275 | 0.401 | 20/4/20 | (14, 30] |
| third | 0.5 | 14 | 0.8 | Usual level | 0.884 | 0.869 | 0.930 | 0.906 | -0.036 | 20/20/20 | (14, 30] |
| third | 0.5 | 14 | 0.8 | Reaction dial | 0.859 | 0.599 | 0.847 | 0.438 | 0.161 | 20/0/20 | >120 |
| third | 0.5 | 14 | 0.8 | First need’s share | 0.893 | 0.676 | 0.911 | 0.275 | 0.401 | 20/4/20 | (56, 120] |
| third | 0.5 | 14 | 0.6-pulled | Usual level | 0.759 | 0.869 | 0.899 | 0.906 | -0.036 | 20/20/20 | ≤14 |
| third | 0.5 | 14 | 0.6-pulled | Reaction dial | 0.723 | 0.599 | 0.728 | 0.438 | 0.161 | 16/0/16 | (14, 30] |
| third | 0.5 | 14 | 0.6-pulled | First need’s share | 0.772 | 0.676 | 0.834 | 0.275 | 0.401 | 20/4/20 | (14, 30] |
| third | 0.5 | 30 | 0.4 | Usual level | 0.612 | 0.930 | 0.936 | 0.932 | -0.002 | 0/20/20 | ≤14 |
| third | 0.5 | 30 | 0.4 | Reaction dial | 0.571 | 0.730 | 0.764 | 0.553 | 0.177 | 0/17/20 | ≤14 |
| third | 0.5 | 30 | 0.4 | First need’s share | 0.626 | 0.799 | 0.845 | 0.401 | 0.398 | 0/20/20 | ≤14 |
| third | 0.5 | 30 | 0.6 | Usual level | 0.758 | 0.930 | 0.942 | 0.932 | -0.002 | 20/20/20 | ≤14 |
| third | 0.5 | 30 | 0.6 | Reaction dial | 0.717 | 0.730 | 0.797 | 0.553 | 0.177 | 13/17/20 | (14, 30] |
| third | 0.5 | 30 | 0.6 | First need’s share | 0.770 | 0.799 | 0.878 | 0.401 | 0.398 | 20/20/20 | (14, 30] |
| third | 0.5 | 30 | 0.8 | Usual level | 0.885 | 0.930 | 0.954 | 0.932 | -0.002 | 20/20/20 | (14, 30] |
| third | 0.5 | 30 | 0.8 | Reaction dial | 0.855 | 0.730 | 0.859 | 0.553 | 0.177 | 20/17/20 | >120 |
| third | 0.5 | 30 | 0.8 | First need’s share | 0.891 | 0.799 | 0.924 | 0.401 | 0.398 | 20/20/20 | (56, 120] |
| third | 0.5 | 30 | 0.6-pulled | Usual level | 0.758 | 0.930 | 0.941 | 0.932 | -0.002 | 20/20/20 | ≤14 |
| third | 0.5 | 30 | 0.6-pulled | Reaction dial | 0.717 | 0.730 | 0.785 | 0.553 | 0.177 | 13/17/20 | (14, 30] |
| third | 0.5 | 30 | 0.6-pulled | First need’s share | 0.770 | 0.799 | 0.876 | 0.401 | 0.398 | 20/20/20 | (14, 30] |
| third | 0.5 | 56 | 0.4 | Usual level | 0.612 | 0.954 | 0.956 | 0.948 | 0.006 | 0/20/20 | ≤14 |
| third | 0.5 | 56 | 0.4 | Reaction dial | 0.579 | 0.783 | 0.800 | 0.663 | 0.120 | 0/20/20 | ≤14 |
| third | 0.5 | 56 | 0.4 | First need’s share | 0.623 | 0.872 | 0.893 | 0.493 | 0.379 | 0/20/20 | ≤14 |
| third | 0.5 | 56 | 0.6 | Usual level | 0.756 | 0.954 | 0.958 | 0.948 | 0.006 | 20/20/20 | ≤14 |
| third | 0.5 | 56 | 0.6 | Reaction dial | 0.726 | 0.783 | 0.819 | 0.663 | 0.120 | 18/20/20 | (14, 30] |
| third | 0.5 | 56 | 0.6 | First need’s share | 0.770 | 0.872 | 0.911 | 0.493 | 0.379 | 20/20/20 | (14, 30] |
| third | 0.5 | 56 | 0.8 | Usual level | 0.882 | 0.954 | 0.964 | 0.948 | 0.006 | 20/20/20 | (14, 30] |
| third | 0.5 | 56 | 0.8 | Reaction dial | 0.861 | 0.783 | 0.861 | 0.663 | 0.120 | 20/20/20 | >120 |
| third | 0.5 | 56 | 0.8 | First need’s share | 0.893 | 0.872 | 0.940 | 0.493 | 0.379 | 20/20/20 | (56, 120] |
| third | 0.5 | 56 | 0.6-pulled | Usual level | 0.756 | 0.954 | 0.958 | 0.948 | 0.006 | 20/20/20 | ≤14 |
| third | 0.5 | 56 | 0.6-pulled | Reaction dial | 0.726 | 0.783 | 0.812 | 0.663 | 0.120 | 18/20/20 | (14, 30] |
| third | 0.5 | 56 | 0.6-pulled | First need’s share | 0.770 | 0.872 | 0.911 | 0.493 | 0.379 | 20/20/20 | (14, 30] |
| third | 0.5 | 120 | 0.4 | Usual level | 0.627 | 0.979 | 0.979 | 0.962 | 0.017 | 1/20/20 | ≤14 |
| third | 0.5 | 120 | 0.4 | Reaction dial | 0.563 | 0.808 | 0.817 | 0.804 | 0.004 | 0/20/20 | ≤14 |
| third | 0.5 | 120 | 0.4 | First need’s share | 0.622 | 0.930 | 0.935 | 0.672 | 0.258 | 1/20/20 | ≤14 |
| third | 0.5 | 120 | 0.6 | Usual level | 0.769 | 0.979 | 0.980 | 0.962 | 0.017 | 20/20/20 | ≤14 |
| third | 0.5 | 120 | 0.6 | Reaction dial | 0.710 | 0.808 | 0.827 | 0.804 | 0.004 | 10/20/20 | (14, 30] |
| third | 0.5 | 120 | 0.6 | First need’s share | 0.766 | 0.930 | 0.943 | 0.672 | 0.258 | 20/20/20 | (14, 30] |
| third | 0.5 | 120 | 0.8 | Usual level | 0.890 | 0.979 | 0.982 | 0.962 | 0.017 | 20/20/20 | (14, 30] |
| third | 0.5 | 120 | 0.8 | Reaction dial | 0.850 | 0.808 | 0.852 | 0.804 | 0.004 | 20/20/20 | >120 |
| third | 0.5 | 120 | 0.8 | First need’s share | 0.890 | 0.930 | 0.957 | 0.672 | 0.258 | 20/20/20 | (56, 120] |
| third | 0.5 | 120 | 0.6-pulled | Usual level | 0.769 | 0.979 | 0.980 | 0.962 | 0.017 | 20/20/20 | ≤14 |
| third | 0.5 | 120 | 0.6-pulled | Reaction dial | 0.710 | 0.808 | 0.823 | 0.804 | 0.004 | 10/20/20 | (14, 30] |
| third | 0.5 | 120 | 0.6-pulled | First need’s share | 0.766 | 0.930 | 0.944 | 0.672 | 0.258 | 20/20/20 | (14, 30] |
| two-thirds | 0.0 | 14 | 0.4 | Usual level | 0.619 | 0.772 | 0.814 | 0.906 | -0.134 | 1/20/20 | ≤14 |
| two-thirds | 0.0 | 14 | 0.4 | Reaction dial | 0.595 | 0.594 | 0.624 | 0.438 | 0.156 | 0/0/1 | (14, 30] |
| two-thirds | 0.0 | 14 | 0.4 | First need’s share | 0.637 | 0.698 | 0.791 | 0.275 | 0.424 | 1/11/20 | ≤14 |
| two-thirds | 0.0 | 14 | 0.6 | Usual level | 0.764 | 0.772 | 0.849 | 0.906 | -0.134 | 20/20/20 | ≤14 |
| two-thirds | 0.0 | 14 | 0.6 | Reaction dial | 0.734 | 0.594 | 0.644 | 0.438 | 0.156 | 19/0/2 | >120 |
| two-thirds | 0.0 | 14 | 0.6 | First need’s share | 0.779 | 0.698 | 0.847 | 0.275 | 0.424 | 20/11/20 | (14, 30] |
| two-thirds | 0.0 | 14 | 0.8 | Usual level | 0.887 | 0.772 | 0.904 | 0.906 | -0.134 | 20/20/20 | (30, 56] |
| two-thirds | 0.0 | 14 | 0.8 | Reaction dial | 0.865 | 0.594 | 0.689 | 0.438 | 0.156 | 20/0/5 | >120 |
| two-thirds | 0.0 | 14 | 0.8 | First need’s share | 0.896 | 0.698 | 0.911 | 0.275 | 0.424 | 20/11/20 | (56, 120] |
| two-thirds | 0.0 | 14 | 0.6-pulled | Usual level | 0.764 | 0.772 | 0.839 | 0.906 | -0.134 | 20/20/20 | ≤14 |
| two-thirds | 0.0 | 14 | 0.6-pulled | Reaction dial | 0.734 | 0.594 | 0.610 | 0.438 | 0.156 | 19/0/1 | >120 |
| two-thirds | 0.0 | 14 | 0.6-pulled | First need’s share | 0.779 | 0.698 | 0.840 | 0.275 | 0.424 | 20/11/20 | (14, 30] |
| two-thirds | 0.0 | 30 | 0.4 | Usual level | 0.609 | 0.854 | 0.873 | 0.932 | -0.078 | 0/20/20 | ≤14 |
| two-thirds | 0.0 | 30 | 0.4 | Reaction dial | 0.584 | 0.666 | 0.679 | 0.553 | 0.113 | 0/3/6 | (14, 30] |
| two-thirds | 0.0 | 30 | 0.4 | First need’s share | 0.633 | 0.824 | 0.861 | 0.401 | 0.424 | 0/20/20 | ≤14 |
| two-thirds | 0.0 | 30 | 0.6 | Usual level | 0.757 | 0.854 | 0.891 | 0.932 | -0.078 | 20/20/20 | ≤14 |
| two-thirds | 0.0 | 30 | 0.6 | Reaction dial | 0.730 | 0.666 | 0.694 | 0.553 | 0.113 | 19/3/11 | >120 |
| two-thirds | 0.0 | 30 | 0.6 | First need’s share | 0.778 | 0.824 | 0.892 | 0.401 | 0.424 | 20/20/20 | (14, 30] |
| two-thirds | 0.0 | 30 | 0.8 | Usual level | 0.885 | 0.854 | 0.921 | 0.932 | -0.078 | 20/20/20 | (30, 56] |
| two-thirds | 0.0 | 30 | 0.8 | Reaction dial | 0.863 | 0.666 | 0.730 | 0.553 | 0.113 | 20/3/16 | >120 |
| two-thirds | 0.0 | 30 | 0.8 | First need’s share | 0.897 | 0.824 | 0.932 | 0.401 | 0.424 | 20/20/20 | (56, 120] |
| two-thirds | 0.0 | 30 | 0.6-pulled | Usual level | 0.757 | 0.854 | 0.885 | 0.932 | -0.078 | 20/20/20 | ≤14 |
| two-thirds | 0.0 | 30 | 0.6-pulled | Reaction dial | 0.730 | 0.666 | 0.682 | 0.553 | 0.113 | 19/3/8 | >120 |
| two-thirds | 0.0 | 30 | 0.6-pulled | First need’s share | 0.778 | 0.824 | 0.889 | 0.401 | 0.424 | 20/20/20 | (14, 30] |
| two-thirds | 0.0 | 56 | 0.4 | Usual level | 0.609 | 0.899 | 0.908 | 0.948 | -0.049 | 0/20/20 | ≤14 |
| two-thirds | 0.0 | 56 | 0.4 | Reaction dial | 0.584 | 0.681 | 0.690 | 0.663 | 0.018 | 0/3/6 | (14, 30] |
| two-thirds | 0.0 | 56 | 0.4 | First need’s share | 0.636 | 0.884 | 0.896 | 0.493 | 0.391 | 0/20/20 | ≤14 |
| two-thirds | 0.0 | 56 | 0.6 | Usual level | 0.752 | 0.899 | 0.916 | 0.948 | -0.049 | 19/20/20 | ≤14 |
| two-thirds | 0.0 | 56 | 0.6 | Reaction dial | 0.725 | 0.681 | 0.699 | 0.663 | 0.018 | 17/3/12 | >120 |
| two-thirds | 0.0 | 56 | 0.6 | First need’s share | 0.776 | 0.884 | 0.915 | 0.493 | 0.391 | 20/20/20 | (14, 30] |
| two-thirds | 0.0 | 56 | 0.8 | Usual level | 0.880 | 0.899 | 0.934 | 0.948 | -0.049 | 20/20/20 | (30, 56] |
| two-thirds | 0.0 | 56 | 0.8 | Reaction dial | 0.858 | 0.681 | 0.722 | 0.663 | 0.018 | 20/3/18 | >120 |
| two-thirds | 0.0 | 56 | 0.8 | First need’s share | 0.895 | 0.884 | 0.942 | 0.493 | 0.391 | 20/20/20 | (56, 120] |
| two-thirds | 0.0 | 56 | 0.6-pulled | Usual level | 0.752 | 0.899 | 0.913 | 0.948 | -0.049 | 19/20/20 | ≤14 |
| two-thirds | 0.0 | 56 | 0.6-pulled | Reaction dial | 0.725 | 0.681 | 0.692 | 0.663 | 0.018 | 17/3/8 | >120 |
| two-thirds | 0.0 | 56 | 0.6-pulled | First need’s share | 0.776 | 0.884 | 0.913 | 0.493 | 0.391 | 20/20/20 | (14, 30] |
| two-thirds | 0.0 | 120 | 0.4 | Usual level | 0.614 | 0.943 | 0.947 | 0.962 | -0.019 | 2/20/20 | ≤14 |
| two-thirds | 0.0 | 120 | 0.4 | Reaction dial | 0.573 | 0.688 | 0.692 | 0.804 | -0.116 | 0/8/8 | (14, 30] |
| two-thirds | 0.0 | 120 | 0.4 | First need’s share | 0.623 | 0.929 | 0.930 | 0.672 | 0.256 | 0/20/20 | ≤14 |
| two-thirds | 0.0 | 120 | 0.6 | Usual level | 0.761 | 0.943 | 0.950 | 0.962 | -0.019 | 19/20/20 | ≤14 |
| two-thirds | 0.0 | 120 | 0.6 | Reaction dial | 0.716 | 0.688 | 0.698 | 0.804 | -0.116 | 15/8/9 | >120 |
| two-thirds | 0.0 | 120 | 0.6 | First need’s share | 0.767 | 0.929 | 0.940 | 0.672 | 0.256 | 20/20/20 | (14, 30] |
| two-thirds | 0.0 | 120 | 0.8 | Usual level | 0.886 | 0.943 | 0.959 | 0.962 | -0.019 | 20/20/20 | (30, 56] |
| two-thirds | 0.0 | 120 | 0.8 | Reaction dial | 0.852 | 0.688 | 0.713 | 0.804 | -0.116 | 20/8/13 | >120 |
| two-thirds | 0.0 | 120 | 0.8 | First need’s share | 0.890 | 0.929 | 0.956 | 0.672 | 0.256 | 20/20/20 | (56, 120] |
| two-thirds | 0.0 | 120 | 0.6-pulled | Usual level | 0.761 | 0.943 | 0.949 | 0.962 | -0.019 | 19/20/20 | ≤14 |
| two-thirds | 0.0 | 120 | 0.6-pulled | Reaction dial | 0.716 | 0.688 | 0.695 | 0.804 | -0.116 | 15/8/9 | >120 |
| two-thirds | 0.0 | 120 | 0.6-pulled | First need’s share | 0.767 | 0.929 | 0.940 | 0.672 | 0.256 | 20/20/20 | (14, 30] |
| two-thirds | 0.5 | 14 | 0.4 | Usual level | 0.622 | 0.766 | 0.810 | 0.906 | -0.139 | 0/20/20 | ≤14 |
| two-thirds | 0.5 | 14 | 0.4 | Reaction dial | 0.589 | 0.526 | 0.575 | 0.438 | 0.088 | 0/0/0 | (14, 30] |
| two-thirds | 0.5 | 14 | 0.4 | First need’s share | 0.610 | 0.638 | 0.750 | 0.275 | 0.363 | 0/0/18 | ≤14 |
| two-thirds | 0.5 | 14 | 0.6 | Usual level | 0.765 | 0.766 | 0.846 | 0.906 | -0.139 | 20/20/20 | ≤14 |
| two-thirds | 0.5 | 14 | 0.6 | Reaction dial | 0.729 | 0.526 | 0.609 | 0.438 | 0.088 | 17/0/1 | >120 |
| two-thirds | 0.5 | 14 | 0.6 | First need’s share | 0.761 | 0.638 | 0.820 | 0.275 | 0.363 | 20/0/20 | (30, 56] |
| two-thirds | 0.5 | 14 | 0.8 | Usual level | 0.887 | 0.766 | 0.903 | 0.906 | -0.139 | 20/20/20 | (30, 56] |
| two-thirds | 0.5 | 14 | 0.8 | Reaction dial | 0.860 | 0.526 | 0.678 | 0.438 | 0.088 | 20/0/6 | >120 |
| two-thirds | 0.5 | 14 | 0.8 | First need’s share | 0.889 | 0.638 | 0.900 | 0.275 | 0.363 | 20/0/20 | (56, 120] |
| two-thirds | 0.5 | 14 | 0.6-pulled | Usual level | 0.765 | 0.766 | 0.838 | 0.906 | -0.139 | 20/20/20 | ≤14 |
| two-thirds | 0.5 | 14 | 0.6-pulled | Reaction dial | 0.729 | 0.526 | 0.570 | 0.438 | 0.088 | 17/0/0 | >120 |
| two-thirds | 0.5 | 14 | 0.6-pulled | First need’s share | 0.761 | 0.638 | 0.813 | 0.275 | 0.363 | 20/0/20 | (30, 56] |
| two-thirds | 0.5 | 30 | 0.4 | Usual level | 0.616 | 0.841 | 0.863 | 0.932 | -0.091 | 0/20/20 | ≤14 |
| two-thirds | 0.5 | 30 | 0.4 | Reaction dial | 0.575 | 0.600 | 0.627 | 0.553 | 0.047 | 0/0/0 | (14, 30] |
| two-thirds | 0.5 | 30 | 0.4 | First need’s share | 0.632 | 0.750 | 0.813 | 0.401 | 0.349 | 0/19/20 | ≤14 |
| two-thirds | 0.5 | 30 | 0.6 | Usual level | 0.759 | 0.841 | 0.882 | 0.932 | -0.091 | 20/20/20 | ≤14 |
| two-thirds | 0.5 | 30 | 0.6 | Reaction dial | 0.718 | 0.600 | 0.653 | 0.553 | 0.047 | 14/0/1 | >120 |
| two-thirds | 0.5 | 30 | 0.6 | First need’s share | 0.773 | 0.750 | 0.858 | 0.401 | 0.349 | 20/19/20 | (30, 56] |
| two-thirds | 0.5 | 30 | 0.8 | Usual level | 0.883 | 0.841 | 0.916 | 0.932 | -0.091 | 20/20/20 | (30, 56] |
| two-thirds | 0.5 | 30 | 0.8 | Reaction dial | 0.853 | 0.600 | 0.710 | 0.553 | 0.047 | 20/0/13 | >120 |
| two-thirds | 0.5 | 30 | 0.8 | First need’s share | 0.893 | 0.750 | 0.914 | 0.401 | 0.349 | 20/19/20 | (56, 120] |
| two-thirds | 0.5 | 30 | 0.6-pulled | Usual level | 0.759 | 0.841 | 0.876 | 0.932 | -0.091 | 20/20/20 | ≤14 |
| two-thirds | 0.5 | 30 | 0.6-pulled | Reaction dial | 0.718 | 0.600 | 0.635 | 0.553 | 0.047 | 14/0/0 | >120 |
| two-thirds | 0.5 | 30 | 0.6-pulled | First need’s share | 0.773 | 0.750 | 0.852 | 0.401 | 0.349 | 20/19/20 | (30, 56] |
| two-thirds | 0.5 | 56 | 0.4 | Usual level | 0.619 | 0.903 | 0.912 | 0.948 | -0.045 | 0/20/20 | ≤14 |
| two-thirds | 0.5 | 56 | 0.4 | Reaction dial | 0.573 | 0.675 | 0.687 | 0.663 | 0.012 | 0/8/10 | (14, 30] |
| two-thirds | 0.5 | 56 | 0.4 | First need’s share | 0.633 | 0.832 | 0.861 | 0.493 | 0.340 | 1/20/20 | ≤14 |
| two-thirds | 0.5 | 56 | 0.6 | Usual level | 0.763 | 0.903 | 0.921 | 0.948 | -0.045 | 19/20/20 | ≤14 |
| two-thirds | 0.5 | 56 | 0.6 | Reaction dial | 0.718 | 0.675 | 0.702 | 0.663 | 0.012 | 15/8/12 | >120 |
| two-thirds | 0.5 | 56 | 0.6 | First need’s share | 0.775 | 0.832 | 0.890 | 0.493 | 0.340 | 20/20/20 | (30, 56] |
| two-thirds | 0.5 | 56 | 0.8 | Usual level | 0.887 | 0.903 | 0.939 | 0.948 | -0.045 | 20/20/20 | (30, 56] |
| two-thirds | 0.5 | 56 | 0.8 | Reaction dial | 0.855 | 0.675 | 0.738 | 0.663 | 0.012 | 20/8/17 | >120 |
| two-thirds | 0.5 | 56 | 0.8 | First need’s share | 0.895 | 0.832 | 0.930 | 0.493 | 0.340 | 20/20/20 | (56, 120] |
| two-thirds | 0.5 | 56 | 0.6-pulled | Usual level | 0.763 | 0.903 | 0.917 | 0.948 | -0.045 | 19/20/20 | ≤14 |
| two-thirds | 0.5 | 56 | 0.6-pulled | Reaction dial | 0.718 | 0.675 | 0.693 | 0.663 | 0.012 | 15/8/10 | >120 |
| two-thirds | 0.5 | 56 | 0.6-pulled | First need’s share | 0.775 | 0.832 | 0.887 | 0.493 | 0.340 | 20/20/20 | (30, 56] |
| two-thirds | 0.5 | 120 | 0.4 | Usual level | 0.623 | 0.945 | 0.948 | 0.962 | -0.017 | 0/20/20 | ≤14 |
| two-thirds | 0.5 | 120 | 0.4 | Reaction dial | 0.582 | 0.694 | 0.702 | 0.804 | -0.110 | 0/10/12 | (14, 30] |
| two-thirds | 0.5 | 120 | 0.4 | First need’s share | 0.620 | 0.897 | 0.905 | 0.672 | 0.225 | 0/20/20 | ≤14 |
| two-thirds | 0.5 | 120 | 0.6 | Usual level | 0.763 | 0.945 | 0.951 | 0.962 | -0.017 | 19/20/20 | ≤14 |
| two-thirds | 0.5 | 120 | 0.6 | Reaction dial | 0.724 | 0.694 | 0.711 | 0.804 | -0.110 | 17/10/14 | >120 |
| two-thirds | 0.5 | 120 | 0.6 | First need’s share | 0.768 | 0.897 | 0.921 | 0.672 | 0.225 | 20/20/20 | (30, 56] |
| two-thirds | 0.5 | 120 | 0.8 | Usual level | 0.886 | 0.945 | 0.959 | 0.962 | -0.017 | 20/20/20 | (30, 56] |
| two-thirds | 0.5 | 120 | 0.8 | Reaction dial | 0.858 | 0.694 | 0.737 | 0.804 | -0.110 | 20/10/17 | >120 |
| two-thirds | 0.5 | 120 | 0.8 | First need’s share | 0.892 | 0.897 | 0.945 | 0.672 | 0.225 | 20/20/20 | (56, 120] |
| two-thirds | 0.5 | 120 | 0.6-pulled | Usual level | 0.763 | 0.945 | 0.950 | 0.962 | -0.017 | 19/20/20 | ≤14 |
| two-thirds | 0.5 | 120 | 0.6-pulled | Reaction dial | 0.724 | 0.694 | 0.707 | 0.804 | -0.110 | 17/10/13 | >120 |
| two-thirds | 0.5 | 120 | 0.6-pulled | First need’s share | 0.768 | 0.897 | 0.919 | 0.672 | 0.225 | 20/20/20 | (30, 56] |
