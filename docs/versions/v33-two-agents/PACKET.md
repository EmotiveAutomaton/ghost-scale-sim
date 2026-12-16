# Ghost Scale Sim, V33: two agents equally badly off (interrupt; packet of 16 December 2026)

*Repository path: `docs/versions/v33-two-agents/PACKET.md`. This is a spec sheet. It carries no questions for the curator. It answers one line (AQ1) of the results thread's note `THEORY_HANDOFF_2026-12-16_ADDENDUM.md`, and nothing in the other two repositories waits on it. Syntheses marked "the analyst's" are the implementation thread's. Read at this repository's head `0dc614b465`.*

## 0. Read first

- **What it is for.** An outside reader who works in active inference has put a question to the curator. In the results thread's paraphrase: two agents are equally badly off overall and differ in which need is unmet. What does each do next, would a model that tracks all five needs and keeps one number for valence choose the same, and what in human data would tell the two accounts apart? This version builds the two agents and their rivals in a made world and shows where the accounts choose alike and where they part.
- **What it is not.** The differences follow from what each agent is given. The run is a demonstration and a design tool, not evidence about people, and its return says so in its first line. No target share is registered.
- **What V32 left.** The wrong-model families of 29 November. `ghostscale/validation/soundingline/v31/d_diary.py` is the diary maker that family D reuses. The expected-free-energy agents under `ghostscale/` (`creators.py`, `observer.py`, `generative_model.py`, `exact.py`) and the pinned `inferactively-pymdp==1.0.2` are what families A to C build on. The analyst knows these files through a helper's digest of 15 December and has not read them first hand.
- **Size.** Four families under a ceiling of 6 CPU-hours, which is set here and not measured: 2 for families A to C and 4 for family D. The worlds of A to C are tiny, and the analyst expects minutes of compute there. Family D is the heavy one: each made diary takes about 800 fits of twelve columns, which nobody has timed. The cost is otherwise the build: one build session and one closing session. No particles, no reader, no GPU.
- **The wake.** One sitting. The first table (families A and B) is committed as soon as it is checked and is not held for C and D.
- **Build rule.** One world model, shared by every agent, and one policy rule: the library's expected free energy over one-step policies, the policy posterior being the softmax of the log prior over policies minus precision times expected free energy. The agents differ only in what they carry from one episode to the next and where it enters that rule. Nothing else may differ, and the report prints each agent's carried state.

## 1. What the theory asks

The claim, in the theory's terms as the results thread reads them: a channel is an option. An event opens it, it stays open until its own end condition, and while open it tilts what she does even where no need is at stake. The curator's ruling of 14 December has a channel as one object with three parts, in the sense reinforcement learning gives the word option.

The rival as the outside reader states it keeps five needs and one number for valence. In print that number enters choice in two ways, and both are built: as confidence, the summed error setting one precision over policies ([Hesp and others 2021](https://doi.org/10.1162/neco_a_01341)), and as drive, the needs folded into one distance from their set points ([Keramati and Gutkin 2014](https://doi.org/10.7554/elife.04811)).

## 2. Method common to the families

- **Needs.** Five, each a level from 0 to 4 that the agent observes without error. Status and Belonging are the two that an event lowers. The other three never move, so no result depends on their names: the agent uses this repository's current need list and prints the names it used. Every need starts one level under its set point of 4, so that a windfall has room to help.
- **The event of episode 1.** It lowers Status or Belonging. It comes in two kinds. Kind R is the results note's wording for RAGE, "an act against me, more than an absence": the drop is sudden, someone did it, and she has an act that can push it back. (In the book that wording stands as a rewording put to the curator. The entry's trigger line reads "a sudden drop in anything", and a ruling of 22 November adds that suddenness is not RAGE's own.) Kind S is the note's wording for SADNESS, "a drop that happened, only someone else can undo": the drop is found already there, it is an absence, and no act of hers aimed at its source undoes it. Each kind bundles three features on purpose (sudden or not, an act or an absence, hers to undo at its source or not). Which of the three does the work is not asked here. After either kind she can still mend a need slowly from elsewhere, which is family A's option and is not the undoing that kind S rules out.
- **The one number.** The weighted sum of her five squared shortfalls from the set points. Her preference over a need's level is minus its weight times its squared shortfall, so a deeper shortfall pulls harder. That holds in every agent but (b), which orders outcomes by the square root of the same number.
- **Twins.** Two agents of the same type, same kind of event, different need. Two matchings. Equal weights: every need weighs 1 and the hit need drops two levels, so the one number and the total shortfall both match. Unequal weights: Status weighs 1 and drops three levels, Belonging weighs 1.875 and drops two, the other three needs weigh 1, which makes the one number equal for the twins (16 plus 1.875 against 1 plus 16.875, the other three needs being the same) while the total shortfall is 8 levels against 7. Both figures are printed for every twin.
- **Agents.** All track five needs and choose as the build rule says.
 (o) Plain. A fixed precision of 4 and nothing carried. Every other agent is this one with one thing added, and is set beside it.
 (a) One number as confidence. The one number sets the precision: 4 times the exponential of minus one twentieth of it. Nothing else is carried.
 (b) One number as drive. Her preference over outcomes is the fall in one distance from the set points, the square root of the one number. The exponents are fixed at 2 here; the paper's own are free, by the analyst's memory of it, which was not checked today. Nothing else is carried. If this agent costs more than an hour to build, it is dropped and the report says so.
 (c) Channels keyed by the kind of event alone, which the results note calls print's reading. The plain agent plus the open channel. An event of kind R opens RAGE and one of kind S opens SADNESS, whichever need was hit.
 (d) Channels keyed by the kind of event and by which need, which is the theory's own claim (handoff line U2.3, open with the curator, not ruled). The open channel is a pair, the channel and the need. The book's entries give RAGE's trigger as "a sudden drop in anything" and SADNESS's as "Belonging first; a drop that already happened and only someone else can undo", and record the curator's Round 27 statement that sadness needs only the loss. For a drop of kind S on Status the entries leave two readings, so (d) is built in two forms and both are reported: (d1) SADNESS opens on Status at the strength it has on Belonging; (d2) it opens on Status at half that strength. Neither is preferred, and no result here is read as settling one against the other.
- **What an open channel does.** It adds a fixed bonus to the log prior of its own kind of act wherever that kind of act is on offer. This is the results note's smallest rule, used because the book's entries say what each channel does in words and give no numbers. RAGE's kind of act is to push ("push until it stops"). SADNESS's kind of act is to hide or call for someone ("protest, then hiding; calling for someone"). The bonus is 1.5 in log units, and half of it for the half strength of (d2). The table is repeated at bonuses of 0.75 and 3, with (d2) at half of each.
- **When a channel closes.** RAGE, by the curator's correction of 9 December: it ends "when you return to the original state, whatever that is." Here: when the need that was hit is back at the level it had before the event. SADNESS, by the results note's reading of the book: the gap closes or the reference comes down. Here: the reference is the level the need had before the event. The channel closes when the need is back at that level, or when the reference has stepped down to meet the need, one level every three episodes (the rate is the analyst's). Families A to C end within three episodes, so the step down acts only in family D. Blame opens nothing and closes nothing: who she holds responsible is in no trigger.
- **What she would report feeling.** Every agent has a rule, since without one it cannot be set against a diary. Under (a) and (b) each unpleasant feeling word rises with the one number, through that word's own floor and threshold. Under (c) and (d) pleasure falls with the one number, which she can compute from the needs she tracks and does not carry, anger is reported while RAGE is open, and sadness, feeling excluded and loneliness while SADNESS is open.
- **Counts and seeds.** 200 pairs of twins a world, 20 worlds a cell, seeds by the repository's own rule.
- **Checks, as V30 to V32 had them.** A full seed replay with identical output, and an independent reconstruction: each cell's choice shares computed in closed form from the build rule, without the agent library, and set beside the simulated shares.
- **The cell with nothing in it.** With the bonus set to 0, agents (c) and (d) must give the plain agent's shares in every cell, to the reconstruction's tolerance. If they do not, something besides the channel differs and the build is wrong.

## 3. The families

### A. The next choice, where the options bear on the needs (the note's sequel 1)

- **World.** Three options: mend Status, mend Belonging (each raises its need one level with a chance of 0.8), or wait. No channel's kind of act is on offer.
- **Registered, the results note's.** All agents agree: each twin goes after her own unmet need.
- **Printed.** Choice shares by agent, need, kind of event and matching.
- **Limit sentence.** Agreement here is built in: every agent tracks the five needs.

### B. A choice that bears on no need (sequels 2 and 4)

- **World.** A small new obstacle from someone uninvolved. Three options: push at it, call for someone or step back, or go round it. All three clear it and none changes any need. They differ only in a small effort cost that is no need's: go round costs nothing, and push and call each cost 0.2 in the units of the preference.
- **Registered, the results note's.** Under (a) and (b) the twins choose alike and an observer sits on chance. Under (c) they differ by the kind of event and not by need. Under (d) by both.
- **The analyst's caution on that registration.** On the book's entries the analyst finds a difference by need only in form (d2), through SADNESS's "Belonging first". Form (d1) should choose as (c) does here. The report prints which forms differ by need and does not smooth this over.
- **The observer.** It sees only a twin's choices in this family, 1, 5 or 20 of them, and guesses which need was hit and, separately, which kind of event. It is the exact posterior given each cell's true choice shares. Printed: its share correct, with an interval over worlds, beside chance (one half).
- **Limit sentence.** An agent pushing at an uninvolved obstacle after an act against her is what print calls displaced aggression ([Marcus-Newhall and others 2000](https://doi.org/10.1037/0022-3514.78.4.670), found in an index today, not read). The made world shows what each account predicts there. It does not show which account people follow.

### C. A windfall (sequel 3)

- **World.** After the event, a windfall raises the other need one level, to its set point. Then family B's choice again. A second form, the analyst's addition: the windfall restores the need that was hit to the level it had before the event, then family B's choice.
- **Registered, the results note's.** Under (a) and (b) the windfall moves the one number and the choice with it. Under (c) and (d) the choice does not move until the channel's end condition is met.
- **The analyst's correction for (b).** A choice that changes no need earns nothing from a fall in drive, so under (b) as built the windfall should move the number and leave this choice where it was. Under (a) the windfall raises the precision and the choice sharpens toward the cheapest option, by a small amount, since one level on one need moves the one number little. The report prints the size for both and says which registration each agent met.
- **Printed.** Family B's shares before and after each windfall. Under (c) and (d): unchanged after a windfall on the other need, and back to the plain agent's shares after the one that restores the need hit.
- **Limit sentence.** Whether a channel in a person stays open through good news elsewhere is the claim itself. This family shows what the claim predicts, and no more.

### D. Made diaries for row AQ2 (opens when Sounding Line's report W11-AQ2-bind lands)

- **World.** `d_diary.py`'s row form at diary 0057's size, with the people and pairs that W11-AQ2-bind prints for the twelve feature columns (W11-U28-mirror's count for comfort and sadness is 20,905 pairs from 1,678 people). Criticism is the event of kind R and being ignored the event of kind S. The other four features and every level share come from W11-AQ2-bind's printed shares. Three cells, the results note's: one number carries, with real floors and thresholds that differ by feeling (agent a); a typed leftover at the guessed size (agent c), which is a first leg near .06 in the straight-line form's units, the results note's rough product; settings that repeat with nothing carried (the plain agent).
- **Fit.** Sounding Line's `ops/op_pairs.py`, copied by hash from that repository's Round 44 bundle and unchanged, with row AQ2's call and reading rule exactly as the interrupt sheet of 16 December writes them.
- **Counts.** The paired draws run for the two feelings of the rule only (`int_angry` and `int_excluded`), 200 draws as in the real row. The agent times one made diary first and prints the projected total. Ten made diaries a cell at the diary's size, or twenty if the projection fits inside family D's 4 CPU-hours. If ten do not fit, the number of diaries is cut, to no fewer than five, and never the number of draws. Larger diaries (two and four times as many pairs a person) run for the second cell only, and only in what time is left.
- **Printed.** In how many made diaries of each cell the rule says double reversal, leg 1 only, leg 2 only, neither or not estimable.
- **Tell.** If the rule says double reversal in two or more diaries of the first or the third cell, a double reversal in the real diary is not reported as one without that figure beside it. The share in the second cell is the rule's power at the guessed size.
- **Limit sentence.** Three cells are a small corner of the ways a diary can depart from these makers.

## 4. Order, and when blocked

A, B, C, then D. D waits on one public report of the other repository and counts as zero hours until it lands. If the build runs long, the drop order is: agent (b), then family C's second form, then family C. Families A and B with agents (o), (a), (c) and (d) are never dropped.

## 5. The return

First line: this is a demonstration in a made world, not evidence about people. Then one table for each family, the two checks, the cell with nothing in it, each agent's carried state, and for each registration above the word met or not met. Then a block of at most twelve plain lines that could be sent to an outside reader as it stands: where the accounts choose alike, where they part, what an observer can tell from a choice that bears on no need, and the first line again. No name of a person outside the project, and no machine, network or storage name, appears anywhere.

## 6. Limits

- Every difference between agents here was put there. The run can show that an account is coherent and what it predicts. It cannot favor one.
- The bonus, the half strength of (d2), the rate at which SADNESS's reference steps down, the two matchings, the precision's two constants, the chance of mending and the effort cost are the analyst's numbers.
- Agents (c) and (d) are given no use for the one number in choice, so that what a channel does is seen alone. The theory keeps valence as well as channels. An agent with both would show agent (a)'s movement added to the channel's tilt, and is not built here. The table at three bonuses shows how much rests on the first of them.
- The acts on offer are three. A person has more, and the book's entries say more about what each channel does than a bonus on one act can carry.
- A fifth agent with no channels that learns to tell kinds of situation apart is named in the results note for later, and is not built here.
- Prior art. The two rivals are from the papers cited in section 1, as the results note gives them. No search was made for this packet, and nothing in it is called new.
