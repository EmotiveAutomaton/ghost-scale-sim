# Ghost Scale Sim, V32: the wrong model (optional; packet of 29 November 2026)

*Repository path: `docs/versions/v32-the-wrong-model/PACKET.md`. This is a spec sheet. It carries no questions for the curator. It is optional: the curator sends it or does not, and nothing in the other two repositories' sheets waits on it. Syntheses marked "the analyst's" are the implementation thread's. Read at this repository's head `fe7b22f69`.*

## 0. Read first

- **What it is for.** This week the other two repositories try to read a person as a few settings: a dial for how hard a miss lands, shares for her needs, two fading rates and a baseline. The fits that do it (`ops/op_person_slopes.py` and `ops/op_settings_inv.py` in `PREFLIGHT_2026-11-29_GHOST.zip`, whose `ghost/` folder is copied to this version's `preflight/` folder) were tried on made people who react by the fit's own lines. At the middle spread of made people, against a bar of 0.70: the baseline came back from one play, from two weeks of diary and from a dozen texts. The dial came back from four plays of the game (0.78) and from a hundred marked texts (0.78). In a diary of 56 days it reached 0.67, 0.66 and 0.67 with one, two and four needs (all short of the bar), and at 120 days 0.79, 0.80 and 0.79 (all past it). With two needs a share reached 0.49 at 56 days and 0.67 at 120. A fading rate reached 0.56 at best (`pf_slopes.py`, `pf_settings.py`, `pf_slopes_ext.py`, `pf_settings_ext.py`). Real people will not react by those lines. This repository holds made people who react by other lines, verified in V31. V32 asks two things no other repository can: what a fit costs when its model is wrong, and how many days of watching one question to the person is worth.
- **What V31 left.** `ghostscale/validation/soundingline/v31/d_diary.py` (a diary maker with a usual level, two reactivities, an event rate, shared prompt noise, three items and a floor; 5,184 settings verified) and `d_carry.py` (exposed, reactive and sticky makers; 144 settings verified). The analyst's reading of V31's D report (`D_COMPLETE_REPORT_20261117.md`) is that a floor makes estimators mistake one dial for several.
- **Size.** Three families under a ceiling of 16 CPU-hours, which is set here and not measured, one build session and one closing session. No particles, no new reader, no GPU.
- **The wake, for this version only.** The curator's ruling of 29 November (R52): "set up such that the systems build out six hours in advance, insofar as it's possible, and then set themselves to wake only after that long queue has been completed, or at the end of six hours." So amendment H's check-in every sixty minutes does not apply once the queue is built: one check-in at the queue's expected end, and one at six hours if it has not ended.
- **Build rule.** The bundle's two fits are imported unchanged. This repository writes the export of its makers into the fits' arrays, and the scoring. Since `d_diary.py`'s makers return each person's sufficient statistics and not her rows, a row-level form of each maker is allowed, written for this version and checked against the maker's own sufficient statistics on the same seed before any fit.

## 1. What the theory asks

The theory threads' record (the thread state file) names four setups for the engine. The first is settings from events (the model inverted), the second her own slopes, the fourth is to ask her. The curator's expectation of the first: "I'm expecting it to be some clever bit of math that is derived from the overall model and extracts what we think are these relative weightings." If the real-data rows fail this week, the question will be whether people have no stable settings or the model's lines are wrong for them. A made person on other lines, with her true settings known, separates the two.

## 2. Method common to the three families

- **Export.** For each made person: `y` (the diary's rating at each prompt), `X` (one column for each kind of event, signed), `person`, and `half` (the parity of the day). For `ops/op_settings_inv.py`: `x` with K = 2, `reset` false.
- **Counts.** Days 14, 30, 56 and 120, at one rating a day, with K = 2 needs. 300 made people a world, 20 worlds a cell, seeds by the repository's own rule.
- **Truth.** From the maker's own parameters: her usual level (the fit's baseline), the sum of her two reactivities (the dial), and the first reactivity's part of that sum (a share).
- **Score.** The rank correlation of each fitted setting with its truth, its mean over worlds and the share of worlds at 0.7 or more, set beside the bundle's row for the same count at the middle spread, like with like: her own slopes beside `pf_slopes_ext.txt` (a diary, K = 2, the pooled recovery) and the model inverted beside `pf_settings_ext.txt`. The difference is the price of the wrong model. The bundle's rows rest on 30 runs for the slopes and 12 or 8 for the inverted model, against this version's 20; the return says so.
- **Checks, as V30 and V31 had them.** Replay, and an independent reconstruction of each summary from saved points.

## 3. The families

### XA. Diary makers under the engine's fit (the analyst's)

- **World.** `d_diary.py`'s makers, at three floors (none; a third of ratings at the floor; two thirds) and two levels of shared prompt noise.
- **Guess (the analyst's).** At 30 days and more, the level and the dial are recovered within 0.10 of the bundle's own figure. The share loses more than 0.10. With two thirds of ratings at the floor the dial fails at every count.
- **Tell.** A setting that the bundle's table passes at a count and that this family fails there is not fitted on real people at that count without a caution in its report.
- **Limit sentence.** Three floors and two levels of prompt noise are a small corner of the ways a real diary can depart from the fit's lines.
- **Prior art.** No search was made; the family is not called new.

### XB. Exposure is not a dial (the analyst's)

- **World.** `d_carry.py`'s exposed and reactive makers: one meets more events, one reacts more to each. Equal numbers of each. The sticky maker is not used, and its carry is not mapped onto a fading rate. A maker's occasions are taken in order as the fit's steps, whatever the gap between them, and the count is occasions.
- **Ask.** Does the fit keep exposure out of the dial? The dial's estimate against each maker's event rate and reaction.
- **Guess (the analyst's).** The dial follows reaction (rank correlation above 0.7 at 30 days) and not exposure (inside plus or minus 0.10).
- **Tell.** If exposure passes as a dial here, a person with a harder week would read as a more reactive person in every diary row.
- **Limit sentence.** Each made person differs in one way only; a real person can meet more events and react more at once.
- **Prior art.** No search was made; the family is not called new.

### XC. Asking against watching (the analyst's; the fourth setup in the theory threads' record)

- **World.** XA's makers. Each also answers one question about each of her settings: her true setting plus noise, at reliabilities 0.4, 0.6 and 0.8, and once with her answers pulled halfway toward the average person's.
- **Ask.** For each setting and reliability: the accuracy of the answer alone, of the fit alone at each count, and of the two together (each weighted by its precision). The weight of the fit alone is the inverse square of the posterior SD that `ops/op_settings_inv.py` returns for the setting (`posterior(...)`); `ops/op_person_slopes.py` gives no per-person standard error and is not used for the weight. The count at which watching alone matches asking alone is filed as the days one question is worth.
- **Guess (the analyst's).** At reliability 0.6 one question is worth more than 56 days for a share and fewer than 14 for the level.
- **Tell.** The engine's design note on asking: where a question is worth more days than any diary has, the display should ask.
- **Limit sentence.** A made answer is her true setting plus noise; a real answer can lean in ways no reliability figure describes.
- **Prior art.** No search was made; the family is not called new.

## 4. Order, and when blocked

XA, then XB, then XC, which reuses XA's worlds. A family that fails its replay is healed once and then closed with its record, as now. Nothing here contacts the curator. If the bundle's fits fail their own self-tests on this machine, the version stops with that as its return.

## 5. The return

`docs/versions/v32-the-wrong-model/THEORY_RETURN.md`: one table a family (cell, setting, recovery here, the bundle's recovery, the difference), the three tells answered in a sentence each, CPU-hours used, and one paragraph for the curator.

## 6. Limits

- These are made people of another kind, and still made. The result says what a wrong model of this kind costs, and nothing about people.
- A maker's "usual level" and "reactivity" are mapped to the fit's baseline and dial by the analyst. A poor recovery can be a poor mapping.
- All findings are descriptive miniature results, as this repository's own reports say.
