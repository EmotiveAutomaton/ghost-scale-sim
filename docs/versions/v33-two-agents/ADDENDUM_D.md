# Ghost Scale: addendum to the V33 packet of 16 December 2026 (family D, the made diaries, starts now)

Written by the analyst on 16 December 2026, morning Pacific. The V33 packet of 16 December stays current. This file replaces its family D. A packet for V34 follows today. It carries no questions for the curator. Read at this repository's head `512b7f06f` and at Sounding Line's public head `ad42ea2fb`.

## 0. Read first

**What happened.** Family D waited on Sounding Line's report W11-AQ2-bind. That report was committed at 02:58 Pacific, a few minutes after this repository's last look, so family D never began. Everything it needs is public now.

**What changed.** Row AQ2 has returned. On all 20,905 adjacent pairs the rule read neither leg, and on the cut to quiet later reports the anger leg came out on the far side of zero. Family D was written to guard a double reversal. Its job is now different: to say what size of typed leftover the row could have seen, and what kinds of made diary print the signs the real row printed. Every figure it returns is read after the real row, and the report says so.

**Where things are, in Sounding Line's public repository.**
- The binding: `docs/exchange/r48/W11-AQ2-bind.md` and `.csv`. The same counts by code: `results/phase_2_4_stage_15/WEEK11/AQ2-bind.json`, under `aggregate`, `cells`, `levels`, which holds for each of the six features and for `int_angry`, `int_excluded` and `int_lonely` the six level counts and shares.
- The real row's fits: `results/phase_2_4_stage_15/WEEK11/AQ2-all.json` and `AQ2-clean.json`, under `aggregate`, `cells`, then the feeling, then `forward` or `mirror`, then `coef`.
- The row's own code: `runners/drive/cards/week11_r44_aq2.py` (`split`, `compare`, `reading`, and a small maker named `invented` that shows the form of a frame) and `week11_r44_aq2_bind.py` (`adjacent`, `clean`).
- The operator: `docs/design/stage-15/week11/PREFLIGHT_2026-12-15_SL.zip`, member `PREFLIGHT_2026-12-15_SL/ops/op_pairs.py`, whose sha256 begins `dc7750ce313349b8`.

**Size, measured.** The real unit W11-AQ2-all cost 126.7 CPU-seconds and W11-AQ2-clean 42.5, each with 200 paired draws on two feelings. The cells below come to about 300 made diaries' worth of fitting at the real diary's size, near thirteen CPU-hours in all. The ceiling for family D rises from 4 to 24 CPU-hours (the analyst's figure). Made diaries are independent of each other and run side by side on every free core.

## 1. Build rule

The functions `split`, `matrices`, `draw`, `linear_only`, `fit`, `compare` and `reading` of the row's runner, `adjacent` and `clean` of its binding module, and the operator are copied unchanged, each named in the report with the hash of the file it came from. Nothing about the fit is rebuilt. A made diary is a frame in the form `invented` returns before its last line, and it goes through `adjacent`, `split`, `compare` and `reading` exactly as the real rows did: `compare(operator, split(frame, k, cut, floors), 200)` for `k` in `int_angry` and `int_excluded`, with `cut` equal to `all` or `clean` and every floor equal to 1.

## 2. The maker (the analyst's; it replaces the packet's "`d_diary.py`'s row form")

- **People and reports.** 1,678 made people. Each has a number of days drawn from a geometric distribution on 1, 2, 3 and up with mean 6.23, and three interaction reports in a row on each day, which is two adjacent pairs a day and about 20,900 pairs a diary.
- **Features.** The six of the runner, in its order. For feature f at a report, a latent amount z = root(.3) times a person part, plus root(.2) times a day part, plus root(.5) times a report part. Each part is l times c plus root(1 minus l squared) times e, where c is one standard normal draw shared by the six features of that part, e is a standard normal draw of the feature's own, and l is minus .5 for `status_respected` and `comfort` and .5 for the four others.
- **Feelings.** `int_angry` and `int_excluded`. The other twelve columns are filled with 1, as `invented` does. For feeling k at a report, a latent amount h = a + the sum over features of w times (level minus 1) + what is carried in + a standard logistic draw. Here a is the person's own level, a normal draw of her own with spread s, and the weights w are the real row's six `held_` coefficients for that feeling, read by code from `AQ2-all.json` (`forward`, `coef`).
- **Cut points.** A feature is read through cut points set at the quantiles of its latent amount over the reports of the same place in the day (first, second or third) in that made diary, at the cumulative shares the binding prints for it. A feeling is read through cut points set at the quantiles of its latent amount over all reports of that made diary, once every report is built. Every made diary therefore has the real diary's level shares, and what is carried or added between reports always works on latent amounts and on feature levels, never on a feeling's answer.
- **Tuning, on the plain cell only, before any other cell is built.** The spread s of each feeling is set so that the people who enter its forward fit number within a tenth of the real row's: 998 for `int_angry` and 622 for `int_excluded`. The analyst's trial found 2.1 and 3.3. The report prints the two spreads. They are then fixed.
- **Order inside a day.** Features of the first report, then its feelings, then the features of the second report, then its feelings, then the third likewise. What is carried in at a report, and what friction adds to its features, comes from the report before it on the same day. The first report of a day receives nothing.

## 3. The cells

Each cell adds one thing to the plain cell. D6 adds two.

- **D0, plain.** Nothing is carried and there is no friction. Settings repeat through the person and day parts.
- **D1, one number.** The one number at a report is B, the mean over the two feelings of the sum of w times (level minus 1). What is carried into the next report is g times B, with g = .15 for `int_angry` and .30 for `int_excluded`: one number, two gains.
- **D2, typed, at five sizes** d = .05, .10, .20, .30 and .40. What is carried into the next report's `int_angry` is d times (the earlier `status_criticised` minus 1), and into its `int_excluded` d times (the earlier `status_ignored` minus 1).
- **D3, one number with moved floors.** D1, with the cut points of `int_excluded` set so that .95 of its answers sit at the floor and those of `int_angry` so that .60 do, the remaining levels keeping their proportions.
- **D4, friction without type.** At the next report the latent amount of each of the four bad features gains .15 times m, where m is the mean over the two feelings of (h minus a) at the earlier report, brought to mean 0 and spread 1 over the reports of that place in the day.
- **D5, typed friction.** At the next report the latent amount of `status_criticised` gains .15 times the earlier (h minus a) of `int_angry`, and that of `status_ignored` gains .15 times the earlier (h minus a) of `int_excluded`, each brought to mean 0 and spread 1 over the reports of that place in the day.
- **D6, typed leftover with typed friction.** D2 at d = .20 together with D5.
- **D7, more pairs.** D2 at d = .10 with twice and with four times the mean number of days a person.
- **D8, a typed setting that no column sees.** Nothing is carried and there is no friction. Each made day has a standard normal draw u of its own. At every report of that day, .5 times u is added to the latent amount of `status_criticised` and .5 times u to the latent amount h of `int_angry`. A second draw of the day's own does the same for `status_ignored` and `int_excluded`. This is the kind of world the mirror was put in the rule to guard against.

**Counts.** Twenty made diaries a cell for D0, D1, D3, D4, D5, D6 and D8, twenty at each size of D2, and ten at each density of D7. The `all` cut runs on every made diary and the `clean` cut on the first ten of each cell. The 200 paired draws are never cut. If the projection from the first timed diary passes the ceiling, the order below says what runs first, and a cell drops to ten diaries before any cell is dropped.

**Order.** D0, D2 at .20 and .30, D5, D6, D8, D1, D4, D3, D2 at .10, .05 and .40, D7.

## 4. What is printed

For each cell and cut: in how many made diaries the rule says double reversal, leg 1 only, leg 2 only, neither or not estimable. For each of the two feelings, the mean and spread over the made diaries of five figures in the ordered form: the forward `src_criticised`, the mirror `src_criticised`, the forward contrast of criticised less ignored, the mirror contrast, and their difference. Beside each, the real row's figure, read by code from the two saved results.

## 5. Readings, fixed before the run

- **False alarm.** If the rule says double reversal in two or more of the twenty made diaries of D0, of D1 or of D3, the rule is reported as unsafe on a diary of this shape, with the count.
- **What the row could see.** The smallest d at which the rule says double reversal in at least 16 of 20 made diaries is the size the row could see. The report then says in one sentence: the real row's neither speaks against a typed leftover of that size or larger across the gaps this diary has, and says nothing about a smaller one. If no size reaches 16 of 20, the report says that the real row's neither carries no weight, and gives the share at .40.
- **Hiding.** If D6 has five or more fewer double reversals than D2 at .20, the form is reported as one in which typed friction can hide a typed leftover, and the forward contrast alone is printed with its interval for each made diary of D6.
- **Which form to trust.** The forward contrast alone is printed beside the difference for every cell. If in D8 the forward contrast for `int_angry` has a mean more than two of its standard errors above zero while the difference does not, and in D6 the difference misses a leftover that the forward contrast shows, the report says in one sentence that each form has a world that fools it, and names the two worlds.
- **After the fact, and labelled so.** For each cell, among the made diaries that ran both cuts, the number that print the real row's three signs together: the forward `src_criticised` of `int_angry` within .05 of zero, its mirror `src_criticised` above zero, and the `clean` cut's difference for `int_angry` below zero. This says which makers are compatible with what the diary printed. It names no winner.

## 6. The analyst's trial of the maker

The analyst built this maker and ran the row's fit on twenty made diaries a cell, seeds 1000 to 1019, spreads 2.1 for `int_angry` and 3.3 for `int_excluded`. Point fits only: no paired draws were made, so no reading word was produced, and the `clean` cut and D7 were not run. The contrast is criticised less ignored in the ordered form. Each entry is the mean over the twenty made diaries with their spread in brackets. The table is built by code from the analyst's saved table of those fits (`GHOST_V33_FAMILY_D_TRIAL_2026-12-16.csv` on the project shelf).

| Cell | Feeling | Forward contrast | Mirror contrast | Difference | People in the fit |
|---|---|---|---|---|---|
| D0 | `int_angry` | minus .002 (.045) | minus .003 (.053) | .001 (.060) | 1017 |
| D0 | `int_excluded` | minus .018 (.058) | minus .002 (.051) | minus .016 (.076) | 618 |
| D1 | `int_angry` | .033 (.047) | .001 (.050) | .032 (.063) | 1008 |
| D1 | `int_excluded` | .057 (.056) | .002 (.055) | .055 (.084) | 607 |
| D2 .05 | `int_angry` | .048 (.046) | minus .001 (.052) | .049 (.062) | 1019 |
| D2 .05 | `int_excluded` | minus .067 (.062) | minus .005 (.052) | minus .063 (.081) | 619 |
| D2 .10 | `int_angry` | .097 (.046) | .003 (.052) | .094 (.060) | 1020 |
| D2 .10 | `int_excluded` | minus .117 (.058) | minus .008 (.054) | minus .108 (.079) | 620 |
| D2 .20 | `int_angry` | .196 (.040) | .009 (.049) | .186 (.056) | 1022 |
| D2 .20 | `int_excluded` | minus .214 (.056) | minus .016 (.056) | minus .198 (.080) | 622 |
| D2 .30 | `int_angry` | .296 (.039) | .019 (.048) | .278 (.056) | 1026 |
| D2 .30 | `int_excluded` | minus .313 (.054) | minus .024 (.056) | minus .289 (.081) | 626 |
| D2 .40 | `int_angry` | .399 (.040) | .028 (.049) | .371 (.058) | 1028 |
| D2 .40 | `int_excluded` | minus .410 (.054) | minus .031 (.059) | minus .378 (.081) | 630 |
| D3 | `int_angry` | .031 (.026) | minus .005 (.046) | .036 (.045) | 1290 |
| D3 | `int_excluded` | .047 (.081) | .013 (.072) | .034 (.105) | 274 |
| D4 | `int_angry` | minus .006 (.046) | .010 (.052) | minus .016 (.061) | 1011 |
| D4 | `int_excluded` | minus .011 (.060) | .013 (.039) | minus .024 (.073) | 616 |
| D5 | `int_angry` | .001 (.049) | .255 (.052) | minus .255 (.064) | 1014 |
| D5 | `int_excluded` | minus .020 (.063) | minus .265 (.045) | .246 (.083) | 617 |
| D6 | `int_angry` | .199 (.044) | .265 (.049) | minus .066 (.063) | 1020 |
| D6 | `int_excluded` | minus .215 (.061) | minus .281 (.050) | .066 (.083) | 622 |
| D8 | `int_angry` | .142 (.032) | .145 (.037) | minus .003 (.051) | 1030 |
| D8 | `int_excluded` | minus .154 (.067) | minus .149 (.040) | minus .005 (.072) | 625 |

What the trial suggests, for the full run to confirm or correct:

- The plain cell's difference is centred on zero, and its spread over made diaries is close to the standard error the real row's intervals imply (about .07 for each feeling). The maker is of the right size.
- A typed leftover comes back at its planted size. Read through a normal approximation, both legs clear zero in about one made diary in ten at d = .10, about six in ten at .20 and more than nine in ten at .30. The two-leg rule could therefore see a typed leftover of roughly .3 on the latent scale, which is over four tenths of the real row's same-moment weight of criticism on anger (.689).
- Typed friction alone prints the far side of both legs. With a typed leftover of .20 beside it (D6), the forward contrast still shows the leftover and the difference does not.
- The typed setting that no column sees (D8) prints a forward contrast that looks like a leftover and a difference near zero.
- Of these cells, typed friction is the only one that prints the real row's signs for `int_angry`: a forward contrast near zero, a mirror contrast above zero and a difference below zero. For `int_excluded` the real row shows no such thing.

A build whose D0 or D2 means differ from this table by more than three of the bracketed spreads divided by root 20 has a different maker, and the report says which line differs.

## 7. Checks

Seed replay by hash. D2 at d = 0 and D5 at friction 0 must return D0 exactly on the same seeds. Level shares of every column within .005 of the binding's. A made diary with every weight set to zero must print differences whose mean over twenty diaries lies within two standard errors of zero.

## 8. The return

The table of section 4 and the readings of section 5, in the report for V33, committed when family D ends. The first three cells are committed as soon as they are checked. No name of a person outside the project, and no machine, network or storage name, appears anywhere.

## 9. Limit sentence

A made diary is one way a diary could be, and nine cells are a small corner of the ways the real one can differ from them. The friction cells were added after the real row was read.
