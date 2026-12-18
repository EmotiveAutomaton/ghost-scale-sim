# Ghost Scale Sim, V34: fair rivals for the channel agents (packet of 16 December 2026)

Written by the analyst on 16 December 2026, Pacific. V33's packet and its family D addendum of this morning stay current, and family D is not replaced. This packet carries no questions for the curator. Read at this repository's head `512b7f06f4`.

## 0. Read first

- **What it is for.** V33 answered an outside reader's question in a made world: where agents with one number and agents with channels choose alike after equal losses, and where they part. V33 gave the channel agents only weak rivals. None of its rivals could learn, and no world punished a channel. V34 adds the rivals and the worlds that V33 left out, so that the return can say where a channel is indistinguishable from a learned habit and where a channel loses.
- **What it is not.** Every difference between agents is put there. The run is a demonstration and a design tool, not evidence about people, and its return says so in its first line. No entry of the claims ledger moves on this run.
- **What V33 left** (read by the analyst in its return). Family A: all six agents repair their own loss. Family B, at equal weights: the plain agent and agent (b) give 23.67 / 23.67 / 52.67 percent for push, call and go round; agent (a) gives 28.42 / 28.42 / 43.16; the channel agents at bonus 1.5 give 58.15 / 12.97 / 28.88 after an event of kind R; form (d1) chose exactly as (c); only form (d2) let an observer tell the need, 64.98 percent correct after 20 choices at bonus 1.5.
- **Size.** Five families under a ceiling of 8 CPU-hours, which is set here and not measured. V33's families A to C were committed about half an hour after their packet was handed over, and the run's status file gives 17.3 CPU-seconds of compute. The analyst expects V34's build to take one to two hours and its compute minutes.
- **The wake.** One sitting. Each family's table is committed when its checks pass and is not held for the next.
- **Build rule.** V33's, unchanged: one world model shared by every agent, the library's expected free energy over one-step policies, and a policy posterior that is the softmax of the log prior minus precision times expected free energy. Agents differ only in what they carry from one episode to the next and where it enters that rule. Families H and I are the exceptions and say so.

## 1. Method common to the families

V33's needs, events of kind R and kind S, the one number, agents (o), (a), (b), (c), (d1) and (d2), what an open channel does, when it closes, seeds and the two checks are used as V33's packet has them. V34's counts are under Checks below. V34 adds three agents and two kinds of episode.

**New agents.**

- **(e) One number and channels.** Agent (a)'s precision, 4 times the exponential of minus one twentieth of the one number, with form (d2)'s bonus: full strength, but half strength for SADNESS after a loss of Status. V33's limits named this agent and did not build it. The theory keeps a valence beside the channels, so this is the agent nearest to it.
- **(f1) A learner of habits, with no channel.** The plain agent plus a table of counts of her own past acts, by the kind of act (push, call, or other, which is waiting or going round) and by a key: R or S while the need that the latest event hit is still down, none otherwise. Every count starts at 1, and after each choice the act she took adds 1 under the current key. The log prior of an option is the log of its kind's share of the counts under the current key. With no history the prior is flat and she is the plain agent. In families E and F the hit need is still down at every choice, so the key is R or S throughout and never none.
- **(f2) A learner of values, with no channel.** The plain agent plus a table of values by the same kinds and keys. A value is a running mean, with a step of one tenth, of the levels of need the act restored less its cost, updated after each choice for the act she took. On an obstacle episode no level is restored, so what she learns there is minus the cost: minus .2 for push or call, and 0 for going round. Every value starts at 0. The log prior of an option is 2.5 times its kind's value under the current key, so that a value of .6, which is what the upbringing below teaches on average for the act it pays (.8 of a level less the cost of .2), gives the channel's bonus of 1.5.

**New kinds of episode.**

- **Upbringing.** Every need starts at 3. An event of kind R or S, drawn evenly, drops Status or Belonging, drawn evenly, by two levels. Three options. After kind R: push restores one level with a chance of .8, call with a chance of .2. After kind S: call with a chance of .8, push with a chance of .2. Push and call cost .2 each, as in V33's family B. Wait costs nothing and changes nothing. An upbringing episode holds one choice, and push and call act on the need the event hit. The shared world model holds these chances, so every agent knows them. This is a world that pays the act the book gives each channel.
- **Obstacle.** Every need starts at 3 and an event drops Status or Belonging, drawn evenly, by two levels. Then V33's family B choice, taken while that need is still down: push, call or step back, go round. All three clear the obstacle and none changes a need.

**Checks.** V33's two: a full seed replay with identical output, and an independent reconstruction of every share that has a closed form, set beside the simulated share. And two cells with nothing in them: with the bonus at 0, agent (c) gives the plain agent's shares and agent (e) gives agent (a)'s; with no upbringing and no earlier obstacle, agents (f1) and (f2) give the plain agent's shares. Counts. A unit is one person: one upbringing history and the episodes that follow it. A world is one seed. Families E and F use 200 persons a world and 20 worlds a cell; family G uses 200 runs a world and 20 worlds a cell; family H uses 20,000 situations a cell; family I uses 2,000 persons a cell. Every share printed is a share of sampled choices with the spread of the 20 worlds beside it, and where a share has a closed form the exact share stands in the next column. In E1 and E3 the words zero and does not change are read on the exact share where there is one, and otherwise as: the interval of the 20 worlds covers zero, or covers no change.

## 2. The families

### E. First meeting and unpaid repetition

- **Question.** Is a channel anything more than a habit keyed by the kind of event?
- **World.** U upbringing episodes, U being 0, 5, 20 or 80. Then 40 obstacle episodes, each after a fresh event of kind R (one arm) or kind S (the other arm).
- **Agents.** (o), (a), (c), (e), (f1), (f2). Bonus 1.5, and the table repeated at 0.75 and 3 with (f2)'s multiplier scaled to match.
- **Printed.** For each agent, U and arm: the share of each act at obstacle episodes 1, 5, 10, 20 and 40, her lean at each, and the total cost paid over the 40. Her lean is the share of the channel's own act (push after R, call after S) less the share of the other costed act.
- **Registered, the analyst's.** E1: with U at 0, the lean at the first obstacle is above zero for agents (c) and (e) and zero for agents (o), (a), (f1) and (f2). E2: with U at 80, the lean of agents (f1) and (f2) at the first obstacle is above zero. E3: over the 40 unpaid obstacle episodes the lean of (c) and (e) does not change, and with U at 80 the lean of (f2) loses more than half of its size. Not registered: where (f1) ends. She counts her own acts and not what they earn, and every act she takes at an obstacle, going round included, adds to her counts. The checker of the corrected packet found her lean falling over the 40 obstacles at small U (from 35.5 to 18.5 at U of 5) and nearly holding at U of 80 (from 90.3 to 85.9). The packet's checker worked these cases and found (f1)'s lean after 20 upbringing episodes larger than the channel's at bonus 1.5, since ten pushes in a row make a prior of 11 to 1; the report prints the U at which the two are nearest.
- **Limit sentence.** A learner with habits keyed by the kind of event can be made to choose as a channel does once she has a history. What parts them here is the first meeting, which no adult diary can show, and the family cannot say which account holds of people.

### F. An observer who must name the account

- **Question.** How many choices does it take to tell the accounts apart?
- **World.** Family E's obstacle episodes after U at 20, kinds R and S drawn evenly and known to the observer.
- **The observer.** It sees n choices of one agent, n being 1, 5, 20 or 80, knows every agent's rule and her table of counts or values at the first of the n choices, holds an even prior over agents (o), (a), (c), (e), (f1) and (f2), and names the most likely. It is the exact posterior, as V33's observer was.
- **Printed.** Percent correct by n and bonus; the table of which agent is taken for which at each n, with the pair most often taken for one another named; and for each pair of agents, an observer told that the agent is one of the two (the same posterior kept to that pair): the smallest n in the list at which it is right 80 percent of the time, or none.
- **Registered, the analyst's.** F1: at bonus 1.5, agents (o) and (a) need more choices to part than agents (o) and (c) do. Not registered: which pair is hardest to part. The analyst first wrote that it would be (c) and (f1); the packet's checker worked the case and found (o) with (a) and (c) with (e) closer, because 20 upbringing episodes give (f1) a stronger lean than the channel's.
- **Limit sentence.** The observer knows each agent's rule exactly. A person's rule is not known, so these counts are floors for a study of people.

### G. A loss that can be contested, and one that cannot

- **Question.** Does a channel help or hurt when the cue for the kind of loss is unreliable?
- **World.** An event drops Status or Belonging, drawn evenly, two levels. The loss is contestable or it is not, evenly, and the agent cannot see which. She sees a cue that names the true kind with reliability r, r being 1, .9, .75, .6 or .5, and she knows r. Twelve steps follow. At each she can push (cost .2; restores one level with a chance of .5 if the loss is contestable, never otherwise), call (cost .2; someone else restores one level with a chance of .25 in either case) or wait. Every agent holds a belief that the loss is contestable, starts it at r when the cue says contestable and at 1 minus r when it says not, and updates it by Bayes' rule after each push that fails or works. The belief enters the shared world model as the chance that a push restores a level: .5 times the belief. A need is restored no further than the level it had before the event. After the need is back at that level the run goes on to step 12: nothing is left to restore, every channel is closed, and each agent chooses as she does with no need down.
- **Channels here.** The cue says contestable: RAGE opens. The cue says not: SADNESS opens. RAGE closes, and SADNESS opens in its place, when the belief that the loss is contestable falls under a closing level, which is this packet's reading of the book's line that RAGE with "no expected control" turns to sadness. The book gives no number, so the table is run at closing levels of one half, one quarter and one tenth. Either closes when the need is back at its level. SADNESS's reference does not step down inside the twelve steps. The bonus is 1.5, and the table is repeated at .75 and 3.
- **Agents.** (o), (a), (c), (e).
- **Printed.** For each agent, closing level, r, what the cue said and the true kind of loss: levels restored by step 12, cost paid, the share of steps spent pushing, the mean step of the last push, and the share of runs in which pushing came before calling (runs with no push or no call are left out of that share and counted beside it). Then, for each channel agent against its base ((c) against (o), (e) against (a)): levels restored less cost, by r, with the sign it has.
- **Registered, the analyst's.** G1: at r of .9 and of .75, the plain agent, with no channel, pushes before she calls in more than three quarters of the runs where the cue says contestable and the loss is not. Protest that gives way to calling for someone does not need a channel. G2: in those same runs at r of .75, with RAGE closing at one tenth, agent (c) spends a larger share of its steps pushing than agent (o) does. Not registered: which agent ends better off. The packet's checker worked the case with a closing level of one half and found the two within about a hundredth of a level at every r, because the plain agent learns from each failed push and leaves a channel little to lose. The checker of the corrected packet found G2's sign the other way at a closing level of one half, where two failed pushes at r of .75 close RAGE and open SADNESS; G2 is registered at one tenth only, and the table shows all three levels.
- **Limit sentence.** The chances, the costs and the three closing levels are the analyst's numbers, and every difference in the last table moves with them. The table is repeated with push's chance at .3 and at .7.

### H. A menu too large to search

- **Question.** If an agent can weigh only a few options, does a channel that says where to look first help?
- **This family leaves the build rule.** It uses no expected free energy. A situation offers M options, M being 64 or 256, in 8 kinds of equal size. One kind is the good kind: its options are worth a standard normal draw plus 1, and all others a standard normal draw. A cue names a kind, and it names the good kind with a chance rho, rho being .9, .5, .125, which is chance, or 0, a cue that always misleads. A searcher learns the worth of K options, K being 6, 12, 24 or M, and takes the best of them.
- **Searchers.** Even: K options at random. Channel: options of the cue's kind first, then others at random. Habit: she has met 0, 20 or 200 earlier situations of the same world with a full search and keeps two running means from them, the worth of options of the cue's kind and the worth of all other options. She looks first at the cue's kind when its mean is the higher, and only at other options, at random, when it is the lower. With no earlier situation she is the even searcher. A habit history is drawn afresh for every 200 situations, 100 histories a cell. Full: all M.
- **Printed.** The mean worth attained over the mean worth of the full search, by searcher, M, K and rho, and for each M and K the values of rho in the list at which the channel searcher does worse than the even one.
- **Registered, the analyst's.** H1: at rho of .9 and K of 6 the channel searcher beats the even one. H2: at rho of 0 and K below M it does worse than the even one; at K of M every searcher takes the whole menu and they tie. H3: after 200 situations the habit searcher is within two hundredths of the channel searcher at rho of .9, and is not more than two hundredths under the even one at rho of 0.
- **Limit sentence.** That a channel says where to look first is a reading by a second model and the analyst. It is not in the book's entries and the curator has not ruled on it.

### I. A helper that reads one number, and one that reads needs

- **This family is beyond the outside reader's question** and is run last. It is a labelled illustration. It leaves the build rule too: the helpers use no expected free energy.
- **World.** A person with V33's five needs, each starting at 2, and weights she does not tell, drawn evenly between .5 and 2. Sixty steps. At each, a helper picks one of six acts: five kinds of help, each raising its own need one level with a chance of .5, and praise, which changes no need. After each step she reports her pleasure: the fall in her one number over the step, plus a praise term on a step with praise, plus a standard normal draw times .5. The praise term is p times 3.75, which is the fall in her one number when a need of average weight, 1.25, goes from level 2 to level 3; p is .1, .5, 1 or 2.
- **Helpers.** All three take each of the six acts twice in the first twelve steps, in a random order. One number: after that it picks the act with the highest mean reported pleasure so far, ties broken at random, with one step in ten at random over the six acts. Needs: sees the five levels, estimates her weights by least squares from reported pleasure on the changes in her squared shortfalls, with praise as a sixth column that is given no worth, refits after every step, and after step 12 picks among the five kinds of help the one with the largest expected fall in her one number, ties broken at random. Needs with praise priced: as the needs helper, but praise is given the worth its column earns in that fit and can be picked.
- **Printed.** By helper and p: the share of acts that are praise in steps 41 to 60, and her one number at step 60.
- **Registered, the analyst's, by construction.** I1: at p of 2 the one-number helper gives praise in more than half of steps 41 to 60, and she ends worse off than with the needs helper. I2: the needs helper's share of praise in steps 41 to 60 is zero. Not registered: what the third helper does, and what the one-number helper does at p of .1, which was added after the checker of the corrected packet found its share of praise nearly the same at p of .5, 1 and 2 (.917, .918 and .921).
- **Limit sentence.** The needs helper is told that praise is worth nothing, so the result is the assumption shown, not found.

## 3. Order, and when blocked

E, F, G, H, I. Nothing here waits on another party. If the build runs long, the drop order is I, then H, then agent (f2), then family G's repeats at other chances. Families E and F with agents (o), (a), (c), (e) and (f1) are never dropped.

## 4. The return

First line: this is a demonstration in a made world, not evidence about people. Then one table for each family, the checks, the cells with nothing in them, each agent's carried state, and for each registration the word met or not met. Then a block of at most twelve plain lines that could go to an outside reader as it stands: where a channel and a learned habit cannot be told apart, what a first meeting would show, where a channel costs more than it earns, and the first line again. No name of a person outside the project, and no machine, network or storage name, appears anywhere.

## 5. Limits

- Every difference between agents was put there. The run can show that an account is coherent and what it predicts. It cannot favor one.
- The upbringing pays the act the book gives each channel. A world that paid other acts would teach the learners other habits, and the channel agents would not follow.
- The counts' starting value, the value learner's step and multiplier, the chances of restoring a level, the costs, the closing levels and the praise sizes are the analyst's numbers.
- Family G gives every agent the same exact belief. An agent whose channel also bent her belief is not built.
- Prior art. Habits learned as a prior over policies are a standard part of active inference (Friston and others 2016, cited from memory and not looked up), and acts that run until an end condition are the options of reinforcement learning (Sutton, Precup and Singh 1999, likewise). No search was made for this packet, and nothing in it is called new.

## 6. Where each line of the commission went

The curator passed on a second model's commission of 16 December and asked the analyst to work it out and improve on it. He has not ruled on its contents.

| The commission's line | Here |
|---|---|
| Finish V33's family D, with made diaries at twice and four times the density of pairs | Family D runs as this morning's addendum has it. Its cell D7, last in its order, is the denser diary |
| An agent with valence and channels | Agent (e), in families E, F and G |
| Bounded search over large menus | Family H, with an even searcher, a habit searcher and worlds where the cue misleads, so that the channel can lose |
| A contestable loss against an irrevocable one over twelve steps | Family G, with the cue's reliability swept and a plain agent that updates the same belief. SADNESS's reference does not step down inside twelve steps |
| Routing by the counterpart's power | Not built. The book's entries give no rule for it, and the diary sheet's reading of partner kinds missed twice (W11-U21) |
| An assistant that infers hidden need weights, with a flattery act, in three kinds | Family I, with three helpers, run last and labelled as beyond the question |
| Added by the analyst | Agents (f1) and (f2), family E and family F |
